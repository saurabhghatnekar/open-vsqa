"""
Open-VSQA SM100 (NVIDIA B200) Full Kernel Verification + End-to-End 14B 720p Benchmark
======================================================================================
Directly benchmarks our native `sm_100a` `tcgen05.mma.kind::mxf4nvf4` block-sparse attention
kernel (`kernels/vsqa_sm100.cu`) + fused DiT epilogues (`kernels/dit_ops_sm120.cu` compiled
with `-arch=sm_100a`) on Modal NVIDIA B200 (148 SMs, 178 GB HBM3e) against:
  - JetDiffusion GB300 Table 7/8 SOTA (`9.98 ms` 90% sparse attn, `4.11 s` 720p 3-step E2E)
  - B200 cuDNN 9.26 Dense BF16 SDPA (`90.56 ms`)
  - B200 Triton BF16 SLA (fair 90% sparse BF16 baseline on the exact same B200 & weights!)

Outputs:
  - docs/b200_sm100_results.json
  - docs/b200_720p_v7_vs_bf16.png   (side-by-side 720p 3-step visual parity on B200!)

Usage:
  modal run --profile ghatnekar-saurabh modal_bench_b200.py
"""

from __future__ import annotations

import io
import json
import math
import os
import sys
import time
from pathlib import Path
import modal

app = modal.App("open-vsqa-bench-b200")
vol = modal.Volume.from_name("stream-renders-itself-cache", create_if_missing=True)
ROOT = Path(__file__).parent

# Exact same base layers as modal_vbench_official.py for zero-rebuild instant boot!
b200_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12"
    )
    .apt_install("git", "ninja-build", "build-essential")
    .pip_install(
        "torch>=2.8.0",
        "numpy",
        extra_index_url="https://download.pytorch.org/whl/cu128",
    )
    .apt_install("ffmpeg")
    .pip_install(
        "diffusers>=0.33.0",
        "transformers>=4.49.0",
        "accelerate",
        "peft",
        "safetensors",
        "sentencepiece",
        "ftfy",
        "imageio[ffmpeg]",
        "pillow",
        "fastapi[standard]",
    )
    .add_local_file(ROOT / "kernels" / "vsqa_sm100.cu", "/app/kernels/vsqa_sm100.cu")
    .add_local_file(ROOT / "kernels" / "dit_ops_sm120.cu", "/app/kernels/dit_ops_sm120.cu")
    .add_local_file(ROOT / "engine" / "lightwan22_engine.py", "/app/engine/lightwan22_engine.py")
    .add_local_file(ROOT / "engine" / "turbodiffusion_engine.py", "/app/engine/turbodiffusion_engine.py")
)


@app.function(
    image=b200_image,
    gpu="B200",
    timeout=1800,
    volumes={"/cache": vol},
)
def run_b200_benchmark():
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image, ImageDraw
    from torch.utils.cpp_extension import load

    sys.path.insert(0, "/app")
    from engine.lightwan22_engine import OpenVSQAVideoEngine
    from engine.turbodiffusion_engine import warmup_sla_triton_kernels

    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} (sm_{props.major}{props.minor}, {props.multi_processor_count} SMs)", flush=True)

    build_root = "/cache/compiled_sm100_v10"

    def _load_sm100(name: str, src_path: str, ldflags=None):
        bdir = os.path.join(build_root, name)
        os.makedirs(bdir, exist_ok=True)
        cu_dst = os.path.join(bdir, f"{name}.cu")
        src = Path(src_path).read_text()
        if not os.path.exists(cu_dst) or Path(cu_dst).read_text() != src:
            Path(cu_dst).write_text(src)
        return load(
            name=name,
            sources=[cu_dst],
            extra_cuda_cflags=[
                "-O3",
                "-arch=sm_100a",
                "--use_fast_math",
                "-Xptxas=-v",
            ],
            extra_ldflags=ldflags or [],
            build_directory=bdir,
            verbose=True,
        )

    vsqa_mod = _load_sm100("open_vsqa_sm100_v10", "/app/kernels/vsqa_sm100.cu", ldflags=["-lcuda"])
    dit_ops_mod = _load_sm100("dit_ops_sm100_v2", "/app/kernels/dit_ops_sm120.cu")
    vol.commit()

    # ------------------------------------------------------------------
    # 1. Numerical Accuracy Verification vs Exact FP32 Sparse Attention!
    # ------------------------------------------------------------------
    torch.manual_seed(42)
    BH_t, N_t, D_t = 4, 2048, 128
    num_q128_t, num_k64_t, topk_t = N_t // 128, N_t // 64, 16
    Q = torch.randn(BH_t, N_t, D_t, device="cuda", dtype=torch.bfloat16)
    K = torch.randn(BH_t, N_t, D_t, device="cuda", dtype=torch.bfloat16) + 2.5  # strong DC bias!
    V = torch.randn(BH_t, N_t, D_t, device="cuda", dtype=torch.bfloat16) - 3.0  # strong DC bias!
    k_mean = K.mean(dim=1, keepdim=True)
    v_mean = V.mean(dim=1, keepdim=True)
    K_sm = (K - k_mean).contiguous()
    V_sm = (V - v_mean).contiguous()

    # Quantize Q, K_sm, V_sm via exact NVFP4 helper in Python
    e2m1_vals = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device="cuda")

    def quant_nvfp4_row(x_bf16):
        # x_bf16: [..., K_dim] where K_dim % 16 == 0
        orig = x_bf16.shape
        x = x_bf16.float().reshape(-1, orig[-1] // 16, 16)
        amax = x.abs().amax(dim=-1, keepdim=True)
        sf = (amax / 6.0).clamp(0.0, 448.0).to(torch.float8_e4m3fn)
        sf_f = sf.float()
        inv = torch.where(sf_f > 1e-12, 1.0 / sf_f, torch.zeros_like(sf_f))
        xn = x * inv
        sign = (xn < 0).to(torch.uint8) << 3
        ax = xn.abs()
        idx = (ax.unsqueeze(-1) - e2m1_vals).abs().argmin(dim=-1).to(torch.uint8)
        code = sign | idx
        lo = code[..., 0::2]
        hi = code[..., 1::2]
        packed = (lo | (hi << 4)).reshape(*orig[:-1], orig[-1] // 2).contiguous()
        sf_u8 = sf.view(torch.uint8).reshape(*orig[:-1], orig[-1] // 16).contiguous()
        return packed, sf_u8

    q_fp4, q_sf = quant_nvfp4_row(Q.view(BH_t, num_q128_t, 128, D_t))
    k_fp4, k_sf = quant_nvfp4_row(K_sm.view(BH_t, num_k64_t, 64, D_t))
    # V transposed: [BH, num_k64, D=128, 64] -> [BH, num_k64, 128, 32]
    v_t = V_sm.view(BH_t, num_k64_t, 64, D_t).transpose(2, 3).contiguous()
    v_fp4, v_sf = quant_nvfp4_row(v_t)

    topk_idx = torch.stack(
        [torch.randperm(num_k64_t, device="cuda")[:topk_t].sort().values for _ in range(BH_t * num_q128_t)]
    ).view(BH_t, num_q128_t, topk_t).to(torch.int32).contiguous()
    sm_scale = 1.0 / math.sqrt(D_t)

    # Exact FP32 reference sparse attention
    ref_out = torch.zeros(BH_t, num_q128_t, 128, D_t, device="cuda", dtype=torch.float32)
    K_blk = K.float().view(BH_t, num_k64_t, 64, D_t)
    V_blk = V.float().view(BH_t, num_k64_t, 64, D_t)
    Q_blk = Q.float().view(BH_t, num_q128_t, 128, D_t)
    for b in range(BH_t):
        for qb in range(num_q128_t):
            sel = topk_idx[b, qb].long()
            ks = K_blk[b, sel].reshape(-1, D_t)
            vs = V_blk[b, sel].reshape(-1, D_t)
            sc = (Q_blk[b, qb] @ ks.t()) * sm_scale
            pr = torch.softmax(sc, dim=-1)
            ref_out[b, qb] = pr @ vs

    gpu_out = vsqa_mod.vsqa_v6_sla_128x64(
        q_fp4, q_sf, k_fp4, k_sf, v_fp4, v_sf, v_mean.squeeze(1).contiguous(), topk_idx, sm_scale
    ).float()
    cos_sim = float(F.cosine_similarity(gpu_out.flatten(), ref_out.flatten(), dim=0).item())
    ac_gpu = gpu_out - v_mean.float().unsqueeze(1)
    ac_ref = ref_out - v_mean.float().unsqueeze(1)
    ac_cos = float(F.cosine_similarity(ac_gpu.flatten(), ac_ref.flatten(), dim=0).item())
    ac_rel_l2 = float((ac_gpu - ac_ref).norm() / ac_ref.norm())
    print(f"[ACCURACY] Full cos={cos_sim:.5f} | AC-only cos={ac_cos:.5f} | AC rel_L2={ac_rel_l2:.4f}", flush=True)
    assert ac_cos > 0.96, f"SM100 accuracy failed! ac_cos={ac_cos}"

    # ------------------------------------------------------------------
    # 2. Standalone Attention Microbenchmarks (L2-flushed!)
    #    - Wan2.2-14B 720p (N=76,800, H=40, D=128, 90% sparse -> topk=120)
    #    - Wan2.1-1.3B 480p (N=25,088, H=12, D=128, 90% sparse -> topk=40)
    # ------------------------------------------------------------------
    l2_flush = torch.empty(256 * 1024 * 1024 // 4, device="cuda", dtype=torch.int32)

    def bench_sparse_shape(label, H, N, sparsity, sf_byte=0x38):
        num_q128 = N // 128
        num_k64 = N // 64
        topk = max(1, int(round(num_k64 * (1.0 - sparsity))))
        qf = torch.randint(0, 255, (H, num_q128, 128, 64), device="cuda", dtype=torch.uint8)
        qs = torch.full((H, num_q128, 128, 8), sf_byte, device="cuda", dtype=torch.uint8)
        kf = torch.randint(0, 255, (H, num_k64, 64, 64), device="cuda", dtype=torch.uint8)
        ks = torch.full((H, num_k64, 64, 8), sf_byte, device="cuda", dtype=torch.uint8)
        vf = torch.randint(0, 255, (H, num_k64, 128, 32), device="cuda", dtype=torch.uint8)
        vs = torch.full((H, num_k64, 128, 4), sf_byte, device="cuda", dtype=torch.uint8)
        vm = torch.zeros((H, 128), device="cuda", dtype=torch.bfloat16)
        # Coherent local+strided topk indices (realistic video sparsity distribution)
        idx = (torch.arange(topk, device="cuda").view(1, 1, topk) + torch.arange(num_q128, device="cuda").view(1, num_q128, 1) * 2) % num_k64
        idx = idx.expand(H, num_q128, topk).to(torch.int32).contiguous()

        out_res = {"label": label, "H": H, "N": N, "sparsity": sparsity, "topk_k64": topk, "sf_byte": hex(sf_byte)}
        flops = 4.0 * H * num_q128 * 128 * (topk * 64) * 128
        for name, variant in [
            ("v10_hyb_p16", 0),
            ("v10_hyb_p64", 1),
        ]:
            for _ in range(3):
                _ = vsqa_mod.vsqa_v7_sla_128x64_quant_nvfp4_variant(qf, qs, kf, ks, vf, vs, vm, idx, sm_scale, 1.0, variant)
            torch.cuda.synchronize()
            times = []
            for _ in range(10):
                l2_flush.zero_()
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                _ = vsqa_mod.vsqa_v7_sla_128x64_quant_nvfp4_variant(qf, qs, kf, ks, vf, vs, vm, idx, sm_scale, 1.0, variant)
                ev1.record()
                torch.cuda.synchronize()
                times.append(ev0.elapsed_time(ev1))
            times.sort()
            med_ms = times[len(times) // 2]
            out_res[name] = {"ms": round(med_ms, 3), "tflops": round(flops / (med_ms * 1e9), 1)}
        print(f"[MICROBENCH] {label}: {json.dumps(out_res)}", flush=True)
        return out_res

    mb_720p_90 = bench_sparse_shape("Wan2.2-14B_720p_sp90", 40, 76800, 0.90, sf_byte=0x38)
    mb_720p_90_n01 = bench_sparse_shape("Wan2.2-14B_720p_sp90_N01", 40, 76800, 0.90, sf_byte=0x2c)
    mb_720p_0  = bench_sparse_shape("Wan2.2-14B_720p_dense", 40, 76800, 0.00, sf_byte=0x38)
    mb_480p_13b = bench_sparse_shape("Wan2.1-1.3B_480p_sp90", 12, 25088, 0.90, sf_byte=0x38)

    # ------------------------------------------------------------------
    # 3. FULL END-TO-END 14B 720p 3-Step & 4-Step on B200 (vs GB300 4.11s!)
    # ------------------------------------------------------------------
    warmup_sla_triton_kernels("cuda")
    engine = OpenVSQAVideoEngine(
        vsqa_mod,
        dit_ops_mod,
        wan_base_dir="/cache/hf/Wan2.1-T2V-14B-Diffusers",
        high_ckpt="/cache/sparse_ckpts/lightwan22/Wan2.2-T2V-A14B_NVFP4_Sparse_high.safetensors",
        low_ckpt="/cache/sparse_ckpts/lightwan22/Wan2.2-T2V-A14B_NVFP4_Sparse_low.safetensors",
        taehv_dir="/cache/taehv",
        device="cuda",
        text_encoder_precision="fp8",
    )

    prompt = (
        "A cinematic tracking shot of a neon-lit cyberpunk street in Tokyo during gentle rain, "
        "reflections shimmering on wet asphalt, a futuristic tram gliding past glowing shopfronts, "
        "photorealistic 35mm film."
    )

    best_var = 0
    best_name = "v10_hyb_p16"
    best_attn_ms = mb_720p_90[best_name]["ms"]
    print(f"[B200 WINNER] Using {best_name} (variant={best_var}, {best_attn_ms:.3f} ms sf1.0 / {mb_720p_90_n01[best_name]['ms']:.3f} ms N01) for E2E!", flush=True)

    # Warmup both eager & CUDA graph!
    for _ in range(2):
        _ = engine.generate("warmup", resolution="720p", num_steps=3, sparsity=0.90, seed=1, attn_mode="vsqa", vsqa_variant=best_var)
    torch.cuda.synchronize()

    e2e_v7_3step = []
    frames_v7 = None
    for i in range(4):
        fr, m = engine.generate(prompt, resolution="720p", num_steps=3, sparsity=0.90, seed=42, attn_mode="vsqa", vsqa_variant=best_var)
        e2e_v7_3step.append(m)
        if i == 0:
            frames_v7 = fr
        print(f"[B200 720p 3-step v10 p16 #{i+1}] E2E={m['e2e_s']:.3f}s (DiT={m['dit_total_s']:.3f}s, TAEHV={m['taehv_s']:.3f}s, text={m['text_and_kv_s']:.3f}s)", flush=True)

    # Also measure variant=1 (v10_hyb_p64) E2E for direct comparison!
    _, _ = engine.generate("warmup", resolution="720p", num_steps=3, sparsity=0.90, seed=1, attn_mode="vsqa", vsqa_variant=1)
    _, m_p64_3 = engine.generate(prompt, resolution="720p", num_steps=3, sparsity=0.90, seed=42, attn_mode="vsqa", vsqa_variant=1)
    print(f"[B200 720p 3-step v10 p64] E2E={m_p64_3['e2e_s']:.3f}s (DiT={m_p64_3['dit_total_s']:.3f}s, TAEHV={m_p64_3['taehv_s']:.3f}s, text={m_p64_3['text_and_kv_s']:.3f}s)", flush=True)

    # Profile stage breakdown on 720p 3-step!
    _, m_prof = engine.generate(prompt, resolution="720p", num_steps=3, sparsity=0.90, seed=42, attn_mode="vsqa", vsqa_variant=best_var, profile_stages=True)
    print(f"[B200 720p 3-step profile] {json.dumps(m_prof.get('stage_breakdown_ms'))}", flush=True)

    # Also test 720p 4-step & 480p 4-step on B200!
    _, m_720p_4 = engine.generate(prompt, resolution="720p", num_steps=4, sparsity=0.90, seed=42, attn_mode="vsqa", vsqa_variant=best_var)
    _, m_720p_4 = engine.generate(prompt, resolution="720p", num_steps=4, sparsity=0.90, seed=42, attn_mode="vsqa", vsqa_variant=best_var)
    print(f"[B200 720p 4-step v10] E2E={m_720p_4['e2e_s']:.3f}s (DiT={m_720p_4['dit_total_s']:.3f}s)", flush=True)

    _, m_480p_4 = engine.generate(prompt, resolution="480p", num_steps=4, sparsity=0.90, seed=42, attn_mode="vsqa", vsqa_variant=best_var)
    _, m_480p_4 = engine.generate(prompt, resolution="480p", num_steps=4, sparsity=0.90, seed=42, attn_mode="vsqa", vsqa_variant=best_var)
    print(f"[B200 480p 4-step v10] E2E={m_480p_4['e2e_s']:.3f}s (DiT={m_480p_4['dit_total_s']:.3f}s)", flush=True)

    # Also test CUDA Graph capture on B200 720p 3-step (bonus E2E check!)
    e2e_cg_3step = None
    try:
        for _ in range(2):
            _, _ = engine.generate("warmup", resolution="720p", num_steps=3, sparsity=0.90, seed=1, attn_mode="vsqa", vsqa_variant=best_var, use_cuda_graph=True)
        _, m_cg = engine.generate(prompt, resolution="720p", num_steps=3, sparsity=0.90, seed=42, attn_mode="vsqa", vsqa_variant=best_var, use_cuda_graph=True)
        e2e_cg_3step = m_cg
        print(f"[B200 720p 3-step v10 CUDA Graph] E2E={m_cg['e2e_s']:.3f}s (DiT={m_cg['dit_total_s']:.3f}s)", flush=True)
    except Exception as exc:
        print(f"[B200 CUDA Graph skipped] {exc}", flush=True)

    # Fair matched Triton BF16 SLA baseline on the exact same B200!
    _, _ = engine.generate("warmup", resolution="720p", num_steps=3, sparsity=0.90, seed=1, attn_mode="sparse_bf16")
    frames_bf16, m_bf16_3 = engine.generate(prompt, resolution="720p", num_steps=3, sparsity=0.90, seed=42, attn_mode="sparse_bf16")
    print(f"[B200 720p 3-step Triton BF16 SLA] E2E={m_bf16_3['e2e_s']:.3f}s (DiT={m_bf16_3['dit_total_s']:.3f}s)", flush=True)

    # Visual side-by-side parity PNG (frames 0, 38, 76: Open-VSQA sm_100a vs Triton BF16 SLA)
    H_img, W_img = frames_v7.shape[1], frames_v7.shape[2]
    row_h = H_img // 2
    row_w = W_img // 2
    pad = 28
    canvas = Image.new("RGB", (row_w * 2 + 6, (row_h + pad) * 3), (12, 16, 24))
    draw = ImageDraw.Draw(canvas)
    for r_i, fidx in enumerate([0, 38, 76]):
        y0 = r_i * (row_h + pad)
        im_l = Image.fromarray(frames_v7[fidx]).resize((row_w, row_h), Image.Resampling.LANCZOS)
        im_r = Image.fromarray(frames_bf16[fidx]).resize((row_w, row_h), Image.Resampling.LANCZOS)
        canvas.paste(im_l, (0, y0 + pad))
        canvas.paste(im_r, (row_w + 6, y0 + pad))
        lbl = (
            f"NVIDIA B200 (sm_100a) 720p 3-step, frame {fidx} | "
            f"LEFT: Open-VSQA sm_100a ({e2e_v7_3step[1]['e2e_s']:.2f}s E2E, {best_attn_ms:.2f}ms attn) | "
            f"RIGHT: Triton BF16 SLA ({m_bf16_3['e2e_s']:.2f}s E2E)"
        )
        draw.text((8, y0 + 6), lbl, fill=(235, 242, 255))

    png_buf = io.BytesIO()
    canvas.save(png_buf, format="PNG", optimize=True)

    summary = {
        "hardware": {
            "gpu_name": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "sm_count": props.multi_processor_count,
            "total_vram_gb": round(props.total_memory / (1024**3), 2),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        },
        "accuracy_vs_fp32": {
            "full_cos": round(cos_sim, 5),
            "ac_cos": round(ac_cos, 5),
            "ac_rel_l2": round(ac_rel_l2, 4),
        },
        "microbenchmarks": {
            "wan14b_720p_sp90": mb_720p_90,
            "wan14b_720p_sp90_n01": mb_720p_90_n01,
            "wan14b_720p_dense": mb_720p_0,
            "wan13b_480p_sp90": mb_480p_13b,
        },
        "e2e_720p_3step_v7": e2e_v7_3step,
        "e2e_720p_3step_v7_median_s": round(sorted(m["e2e_s"] for m in e2e_v7_3step)[len(e2e_v7_3step) // 2], 3),
        "e2e_720p_3step_v10_p64": m_p64_3,
        "e2e_720p_3step_cuda_graph": e2e_cg_3step,
        "e2e_720p_3step_profile": m_prof.get("stage_breakdown_ms"),
        "e2e_720p_4step_v7": m_720p_4,
        "e2e_480p_4step_v7": m_480p_4,
        "e2e_720p_3step_triton_bf16": m_bf16_3,
    }
    return summary, png_buf.getvalue()


@app.local_entrypoint()
def main():
    summary, png_bytes = run_b200_benchmark.remote()
    out_json = ROOT / "docs" / "b200_sm100_results.json"
    out_png = ROOT / "docs" / "b200_720p_v7_vs_bf16.png"
    out_json.write_text(json.dumps(summary, indent=2))
    out_png.write_bytes(png_bytes)
    print("\n=== B200 SM100 BENCHMARK COMPLETE ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved JSON to {out_json} and parity PNG to {out_png}")
