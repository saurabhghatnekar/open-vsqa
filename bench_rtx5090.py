"""
Standalone Physical NVIDIA GeForce RTX 5090 (32 GB, 170 SMs, sm_120a) Benchmark Harness.

Downloads only the minimal required open weights (~27.5 GB total, skipping 28 GB Wan2.1 BF16 DiT),
compiles Open-VSQA v7 (`vsqa_sm120.cu`) + DiT epilogues (`dit_ops_sm120.cu`) for `sm_120a`,
and measures exact apples-to-apples wall-clock timings on physical RTX 5090 silicon:
  - 720p 3-step (exact JetDiffusion Table 8 comparison): Open-VSQA v7 (3 runs + 120-layer stage breakdown)
    vs Fair Native Triton BF16 Block-Sparse SLA (2 runs)
  - 720p 4-step (max quality): Open-VSQA v7 (2 runs)
  - 480p 4-step & 480p 3-step: Open-VSQA v7 vs Fair Native Triton BF16 SLA
  - VSQA v7 kernel microbenchmark on exact 720p shape (40x600x128, topk=120) -> TFLOPS + cosine
  - Side-by-side 720p 3-step visual parity grid (`rtx5090_720p_v7_vs_bf16.png`)
  - Full JSON report (`rtx5090_bench_results.json`)

VRAM Management for 32 GB RTX 5090:
  - Both 14B NVFP4 experts (`high` + `low`, ~16.3 GB) + `TAEHV` (~0.05 GB) stay 100% GPU-resident
    so DiT + VAE run with ZERO expert swapping and ~10 GB free headroom for 720p activations.
  - `UMT5-XXL` (~11.4 GB BF16) is timed once on GPU before loading the DiT experts (for reference),
    then kept on CPU for exact active-token execution (`text_encoder_device="cpu"`) on <48 GB GPUs.
  - Both real CPU-text E2E AND GPU-text-equivalent E2E + pure DiT+TAEHV latency are reported transparently.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import requests
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.cpp_extension import load

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0a")

PROMPT_MAIN = (
    "A cinematic tracking shot of a neon-lit cyberpunk street in Tokyo during gentle rain, "
    "reflections shimmering on wet asphalt, a futuristic tram gliding past glowing shopfronts, "
    "photorealistic 35mm film."
)


def download_minimal_weights(cache_root: str):
    from huggingface_hub import hf_hub_download, snapshot_download

    wan_dir = os.path.join(cache_root, "hf", "Wan2.1-T2V-14B-Diffusers")
    lw_dir = os.path.join(cache_root, "sparse_ckpts", "lightwan22")
    taehv_dir = os.path.join(cache_root, "taehv")
    os.makedirs(wan_dir, exist_ok=True)
    os.makedirs(lw_dir, exist_ok=True)
    os.makedirs(taehv_dir, exist_ok=True)

    # 1. TAEHV (~10 MB)
    for fname, url in {
        "taehv.py": "https://raw.githubusercontent.com/madebyollin/taehv/main/taehv.py",
        "taew2_1.pth": "https://github.com/madebyollin/taehv/raw/main/taew2_1.pth",
    }.items():
        dst = os.path.join(taehv_dir, fname)
        if not os.path.exists(dst):
            print(f"[download] {url} -> {dst}", flush=True)
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            with open(dst, "wb") as f:
                f.write(r.content)

    # 2. LightWan2.2-A14B NVFP4 Sparse Experts (~16 GB total)
    for fname in [
        "Wan2.2-T2V-A14B_NVFP4_Sparse_high.safetensors",
        "Wan2.2-T2V-A14B_NVFP4_Sparse_low.safetensors",
    ]:
        dst = os.path.join(lw_dir, fname)
        if not os.path.exists(dst):
            print(f"[download] lightx2v/LightWan2.2-A14B/{fname} ...", flush=True)
            hf_hub_download(repo_id="lightx2v/LightWan2.2-A14B", filename=fname, local_dir=lw_dir)
        print(f"  ready: {dst} ({os.path.getsize(dst) / (1024**3):.2f} GB)", flush=True)

    # 3. UMT5-XXL tokenizer + text_encoder ONLY (~11.4 GB, skips 28 GB Wan2.1 DiT!)
    print("[download] Wan-AI/Wan2.1-T2V-14B-Diffusers (tokenizer + text_encoder only) ...", flush=True)
    snapshot_download(
        repo_id="Wan-AI/Wan2.1-T2V-14B-Diffusers",
        local_dir=wan_dir,
        allow_patterns=["tokenizer/*", "text_encoder/*", "model_index.json"],
        ignore_patterns=["*.bin", "*.msgpack", "*.onnx"],
    )
    print("[download] All required weights ready!", flush=True)
    return wan_dir, os.path.join(lw_dir, "Wan2.2-T2V-A14B_NVFP4_Sparse_high.safetensors"), os.path.join(lw_dir, "Wan2.2-T2V-A14B_NVFP4_Sparse_low.safetensors"), taehv_dir


def compile_extensions(repo_root: Path, build_root: str):
    os.makedirs(build_root, exist_ok=True)

    def load_ext(name: str, src_path: Path):
        bdir = os.path.join(build_root, name)
        os.makedirs(bdir, exist_ok=True)
        cu_dst = os.path.join(bdir, f"{name}.cu")
        src = src_path.read_text()
        if not os.path.exists(cu_dst) or Path(cu_dst).read_text() != src:
            Path(cu_dst).write_text(src)
        t0 = time.perf_counter()
        mod = load(
            name=name,
            sources=[cu_dst],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_120a,code=sm_120a", "--use_fast_math"],
            build_directory=bdir,
            verbose=False,
        )
        print(f"[compile] {name} ready in {time.perf_counter() - t0:.2f}s", flush=True)
        return mod

    vsqa_mod = load_ext("open_vsqa_rtx5090", repo_root / "kernels" / "vsqa_sm120.cu")
    dit_ops_mod = load_ext("dit_ops_rtx5090", repo_root / "kernels" / "dit_ops_sm120.cu")
    return vsqa_mod, dit_ops_mod


def bench_vsqa_microkernel(vsqa_mod):
    """Benchmark Open-VSQA v7 (v0 per-16 P and v5 per-64 P) on exact 720p shape (40x600x128, topk=120)."""
    num_q128, num_k64, topk = 600, 1200, 120
    torch.manual_seed(0)
    q_fp4 = torch.randint(0, 256, (40, num_q128, 128, 64), device="cuda", dtype=torch.uint8)
    q_sf = torch.randint(24, 72, (40, num_q128, 128, 8), device="cuda", dtype=torch.uint8)
    k_fp4 = torch.randint(0, 256, (40, num_k64, 64, 64), device="cuda", dtype=torch.uint8)
    k_sf = torch.randint(24, 72, (40, num_k64, 64, 8), device="cuda", dtype=torch.uint8)
    v_fp4 = torch.randint(0, 256, (40, num_k64, 128, 32), device="cuda", dtype=torch.uint8)
    v_sf = torch.randint(24, 72, (40, num_k64, 128, 4), device="cuda", dtype=torch.uint8)
    v_mean = torch.randn(40, 128, device="cuda", dtype=torch.bfloat16) * 0.2
    topk_idx = torch.randint(0, num_k64, (40, num_q128, topk), device="cuda", dtype=torch.int32)
    sm_scale = 128.0 ** -0.5

    # Exact flops: 4 * H * (num_q128 * 128) * (topk * 64) * D
    flops = 4.0 * 40 * (num_q128 * 128) * (topk * 64) * 128

    results = {}
    for variant, label in [(0, "v0_4w2q_3stg_p16"), (5, "v5_4w2q_3stg_p64")]:
        for _ in range(5):
            o_fp4, o_sf = vsqa_mod.vsqa_v7_sla_128x64_quant_nvfp4_variant(
                q_fp4, q_sf, k_fp4, k_sf, v_fp4, v_sf, v_mean, topk_idx, sm_scale, 1.5, variant
            )
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        iters = 20
        ev0.record()
        for _ in range(iters):
            o_fp4, o_sf = vsqa_mod.vsqa_v7_sla_128x64_quant_nvfp4_variant(
                q_fp4, q_sf, k_fp4, k_sf, v_fp4, v_sf, v_mean, topk_idx, sm_scale, 1.5, variant
            )
        ev1.record()
        torch.cuda.synchronize()
        ms = ev0.elapsed_time(ev1) / iters
        tflops = flops / (ms * 1e-3) / 1e12
        results[label] = {
            "ms_per_layer": round(ms, 3),
            "ms_120layers": round(ms * 120.0, 1),
            "tflops": round(tflops, 1),
        }
        print(f"[microbench 720p] {label:18s}: {ms:.3f} ms/layer ({ms*120:.1f} ms/3step) -> {tflops:.1f} TFLOPS", flush=True)

    del q_fp4, q_sf, k_fp4, k_sf, v_fp4, v_sf, v_mean, topk_idx, o_fp4, o_sf
    torch.cuda.empty_cache()
    return results


def measure_umt5_gpu_reference(wan_dir: str, prompt: str) -> float:
    """Measure UMT5-XXL BF16 GPU prompt-encoding time once before loading the 16 GB DiT experts."""
    import html
    import re
    import ftfy
    from transformers import AutoTokenizer, UMT5EncoderModel

    tok = AutoTokenizer.from_pretrained(wan_dir, subfolder="tokenizer")
    enc = UMT5EncoderModel.from_pretrained(wan_dir, subfolder="text_encoder", torch_dtype=torch.bfloat16).to("cuda").eval()
    text = re.sub(r"\s+", " ", html.unescape(html.unescape(ftfy.fix_text(prompt)))).strip()
    t = tok([text], padding="max_length", max_length=512, truncation=True, add_special_tokens=True, return_attention_mask=True, return_tensors="pt")
    ids = t.input_ids.to("cuda")
    mask = t.attention_mask.to("cuda")
    with torch.no_grad():
        for _ in range(2):
            _ = enc(ids, mask).last_hidden_state
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = enc(ids, mask).last_hidden_state
        torch.cuda.synchronize()
        gpu_s = time.perf_counter() - t0
    del enc, ids, mask
    torch.cuda.empty_cache()
    print(f"[umt5_gpu_ref] UMT5-XXL BF16 on RTX 5090 GPU: {gpu_s:.4f}s", flush=True)
    return round(gpu_s, 4)


def get_nvidia_smi_info():
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,power.limit,clocks.max.sm,clocks.max.mem,temperature.gpu,power.draw",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()
        return out
    except Exception as e:
        return f"nvidia-smi error: {e}"


def bench_baselines_5090(vsqa_mod):
    """
    Head-to-head Blackwell sm_120a attention benchmarks on physical RTX 5090:
      - Open-VSQA v7 (v5 Per-64 P & v0 Per-16 P, fused SWIZZLE_32_4_4 epilogue)
      - Official SageAttention3 (sageattn3_blackwell, Blackwell dense FP4) if installed
      - Official SageAttention2 (sageattn, INT8/FP8) if installed
      - Fair Native Triton BF16 Block-Sparse SLA (_sla_attn_fwd)
      - PyTorch Dense FlashAttention-2 / cuDNN SDPA (BF16)
    Sweeps sparsity (0%, 50%, 75%, 90%, 95%) at 720p + cross-arch geometries (Wan 1.3B, HunyuanVideo, Wan 14B).
    """
    import torch.nn.functional as F
    from engine.turbodiffusion_engine import _sla_attn_fwd

    sage3_fn = None
    try:
        from sageattn3 import sageattn3_blackwell
        sage3_fn = sageattn3_blackwell
        print("[baselines] Found official SageAttention3 (sageattn3_blackwell)!", flush=True)
    except Exception as e:
        print(f"[baselines] SageAttention3 not installed ({e}); skipping sage3.", flush=True)

    sage2_fn = None
    try:
        from sageattention import sageattn
        sage2_fn = sageattn
        print("[baselines] Found official SageAttention2 (sageattn)!", flush=True)
    except Exception as e:
        print(f"[baselines] SageAttention2 not installed ({e}); skipping sage2.", flush=True)

    l2_flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device="cuda")

    def _time_ms(fn, warmup=3, iters=12):
        for _ in range(warmup):
            l2_flush.zero_()
            fn()
        torch.cuda.synchronize()
        st = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ed = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            l2_flush.zero_()
            st[i].record()
            fn()
            ed[i].record()
        torch.cuda.synchronize()
        return sum(s.elapsed_time(e) for s, e in zip(st, ed)) / iters

    cases = [
        ("Wan2.2-14B_720p_sp0",  40, 76800, 0.00, True),
        ("Wan2.2-14B_720p_sp50", 40, 76800, 0.50, False),
        ("Wan2.2-14B_720p_sp75", 40, 76800, 0.75, False),
        ("Wan2.2-14B_720p_sp90", 40, 76800, 0.90, True),
        ("Wan2.2-14B_720p_sp95", 40, 76800, 0.95, False),
        ("Wan2.2-14B_480p_sp90", 40, 25088, 0.90, True),
        ("Wan2.1-1.3B_480p_sp90", 12, 25088, 0.90, True),
        ("Wan2.1-1.3B_720p_sp90", 12, 76800, 0.90, True),
        ("HunyuanVideo_720p_sp90", 24, 76800, 0.90, True),
    ]
    rows = []
    d = 128
    sm_scale = 1.0 / math.sqrt(d)
    for label, H, N, sp, run_dense in cases:
        num_q128 = N // 128
        num_k64 = N // 64
        topk_k64 = max(1, min(num_k64, int(round((1.0 - sp) * num_k64))))
        flops_sp = 4.0 * H * N * (topk_k64 * 64) * d
        flops_dn = 4.0 * H * N * N * d

        q_fp4 = torch.randint(0, 256, (H, num_q128, 128, 64), dtype=torch.uint8, device="cuda")
        q_sf = torch.full((H, num_q128, 128, 8), 0x38, dtype=torch.uint8, device="cuda")
        k_fp4 = torch.randint(0, 256, (H, num_k64, 64, 64), dtype=torch.uint8, device="cuda")
        k_sf = torch.full((H, num_k64, 64, 8), 0x38, dtype=torch.uint8, device="cuda")
        v_fp4 = torch.randint(0, 256, (H, num_k64, 128, 32), dtype=torch.uint8, device="cuda")
        v_sf = torch.full((H, num_k64, 128, 4), 0x38, dtype=torch.uint8, device="cuda")
        v_mean = torch.zeros((H, 128), dtype=torch.bfloat16, device="cuda")
        topk_idx = torch.randint(0, num_k64, (H, num_q128, topk_k64), dtype=torch.int32, device="cuda")

        ms_v5 = _time_ms(lambda: vsqa_mod.vsqa_v7_sla_128x64_quant_nvfp4_variant(
            q_fp4, q_sf, k_fp4, k_sf, v_fp4, v_sf, v_mean, topk_idx, sm_scale, 1.0, 5
        ), warmup=3, iters=10)
        ms_v0 = _time_ms(lambda: vsqa_mod.vsqa_v7_sla_128x64_quant_nvfp4_variant(
            q_fp4, q_sf, k_fp4, k_sf, v_fp4, v_sf, v_mean, topk_idx, sm_scale, 1.0, 0
        ), warmup=3, iters=10)
        del q_fp4, q_sf, k_fp4, k_sf, v_fp4, v_sf, v_mean
        torch.cuda.empty_cache()

        q_bf = torch.randn((1, H, N, d), dtype=torch.bfloat16, device="cuda")
        k_bf = torch.randn((1, H, N, d), dtype=torch.bfloat16, device="cuda")
        v_bf = torch.randn((1, H, N, d), dtype=torch.bfloat16, device="cuda")
        lut = topk_idx.unsqueeze(0).contiguous()
        o_tr = torch.empty_like(q_bf)
        ms_triton = _time_ms(lambda: _sla_attn_fwd[(num_q128, H)](
            q_bf, k_bf, v_bf, sm_scale, topk_k64, lut, o_tr,
            L=N, M_BLOCKS=num_q128, D=d, BLOCK_M=128, BLOCK_N=64,
            num_warps=8, num_stages=3,
        ), warmup=3, iters=8)

        ms_fa2 = _time_ms(lambda: F.scaled_dot_product_attention(q_bf, k_bf, v_bf), warmup=2, iters=5) if run_dense else None
        # Apples-to-apples BF16-in/BF16-out dense NVFP4 (includes online Smooth-K/V + FP4 quant, matching Sage3)
        ms_vsqa_bf16_p16, ms_vsqa_bf16_p64 = None, None
        if run_dense and hasattr(vsqa_mod, "open_vsqa_forward_bf16"):
            ms_vsqa_bf16_p16 = _time_ms(
                lambda: vsqa_mod.open_vsqa_forward_bf16(q_bf, k_bf, v_bf, None, sm_scale, False, True, True, 16, False),
                warmup=3, iters=8,
            )
            ms_vsqa_bf16_p64 = _time_ms(
                lambda: vsqa_mod.open_vsqa_forward_bf16(q_bf, k_bf, v_bf, None, sm_scale, False, True, True, 64, False),
                warmup=3, iters=8,
            )
        ms_sage3 = None
        if run_dense and sage3_fn is not None:
            try:
                ms_sage3 = _time_ms(lambda: sage3_fn(q_bf, k_bf, v_bf, is_causal=False), warmup=3, iters=8)
            except Exception as e:
                print(f"  [sage3 err on {label}]: {e}", flush=True)
        ms_sage2 = None
        if run_dense and sage2_fn is not None:
            try:
                ms_sage2 = _time_ms(lambda: sage2_fn(q_bf, k_bf, v_bf, tensor_layout="HND", is_causal=False), warmup=3, iters=8)
            except Exception as e:
                print(f"  [sage2 err on {label}]: {e}", flush=True)

        rec = {
            "label": label, "H": H, "N": N, "sparsity": sp, "topk_k64": topk_k64,
            "vsqa_prequant_v5_ms": round(ms_v5, 3), "vsqa_prequant_v5_tflops": round(flops_sp / (ms_v5 * 1e9), 1),
            "vsqa_prequant_v0_ms": round(ms_v0, 3), "vsqa_prequant_v0_tflops": round(flops_sp / (ms_v0 * 1e9), 1),
            "vsqa_bf16_e2e_p16_ms": round(ms_vsqa_bf16_p16, 3) if ms_vsqa_bf16_p16 else None,
            "vsqa_bf16_e2e_p16_tflops": round(flops_dn / (ms_vsqa_bf16_p16 * 1e9), 1) if ms_vsqa_bf16_p16 else None,
            "vsqa_bf16_e2e_p64_ms": round(ms_vsqa_bf16_p64, 3) if ms_vsqa_bf16_p64 else None,
            "vsqa_bf16_e2e_p64_tflops": round(flops_dn / (ms_vsqa_bf16_p64 * 1e9), 1) if ms_vsqa_bf16_p64 else None,
            "triton_bf16_sla_ms": round(ms_triton, 3), "triton_bf16_sla_tflops": round(flops_sp / (ms_triton * 1e9), 1),
            "speedup_prequant_v5_vs_triton_sla": round(ms_triton / ms_v5, 2),
            "dense_fa2_ms": round(ms_fa2, 3) if ms_fa2 else None,
            "dense_fa2_tflops": round(flops_dn / (ms_fa2 * 1e9), 1) if ms_fa2 else None,
            "sage3_fp4_dense_ms": round(ms_sage3, 3) if ms_sage3 else None,
            "sage3_fp4_dense_tflops": round(flops_dn / (ms_sage3 * 1e9), 1) if ms_sage3 else None,
            "speedup_bf16_p16_vs_sage3_dense": round(ms_sage3 / ms_vsqa_bf16_p16, 2) if (ms_sage3 and ms_vsqa_bf16_p16) else None,
            "speedup_bf16_p64_vs_sage3_dense": round(ms_sage3 / ms_vsqa_bf16_p64, 2) if (ms_sage3 and ms_vsqa_bf16_p64) else None,
            "sage2_dense_ms": round(ms_sage2, 3) if ms_sage2 else None,
            "sage2_dense_tflops": round(flops_dn / (ms_sage2 * 1e9), 1) if ms_sage2 else None,
        }
        rows.append(rec)
        print(
            f"[5090 baseline] {label:23s} | prequant_v5={rec['vsqa_prequant_v5_ms']:6.3f}ms ({rec['vsqa_prequant_v5_tflops']:5.1f}T) | "
            f"bf16_p16={rec['vsqa_bf16_e2e_p16_ms']}ms | bf16_p64={rec['vsqa_bf16_e2e_p64_ms']}ms | "
            f"TritonSLA={rec['triton_bf16_sla_ms']:6.3f}ms | Sage3={rec['sage3_fp4_dense_ms']}ms | FA2={rec['dense_fa2_ms']}ms",
            flush=True,
        )
        del topk_idx, q_bf, k_bf, v_bf, lut, o_tr
        torch.cuda.empty_cache()
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default="/workspace/cache")
    parser.add_argument("--out-dir", default="/workspace/results_rtx5090")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--text-precision", default="fp8", choices=["fp8", "bf16"],
                        help="fp8 keeps UMT5-XXL 100% GPU-resident (~5.7GB) on 32GB RTX 5090; bf16 offloads to CPU on <48GB")
    parser.add_argument("--text-device", default=None, choices=[None, "cuda", "cpu"])
    parser.add_argument("--run-baselines", action="store_true",
                        help="Run full Blackwell scaling + SageAttention3/2/FA2/Triton head-to-head baselines")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    sys.path.insert(0, str(repo_root))
    os.makedirs(args.out_dir, exist_ok=True)

    props = torch.cuda.get_device_properties(0)
    total_vram_gb = props.total_memory / (1024 ** 3)
    hw_info = {
        "gpu_name": props.name,
        "sm_count": props.multi_processor_count,
        "compute_capability": f"{props.major}.{props.minor}",
        "total_vram_gb": round(total_vram_gb, 2),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "nvidia_smi_start": get_nvidia_smi_info(),
    }
    print("=== HARDWARE INFO ===", flush=True)
    print(json.dumps(hw_info, indent=2), flush=True)

    wan_dir, high_ckpt, low_ckpt, taehv_dir = download_minimal_weights(args.cache_dir)
    vsqa_mod, dit_ops_mod = compile_extensions(repo_root, os.path.join(args.cache_dir, "compiled_sm120_rtx5090"))

    micro_res = bench_vsqa_microkernel(vsqa_mod)
    baseline_rows = bench_baselines_5090(vsqa_mod) if args.run_baselines else None

    if args.text_device is not None:
        text_dev = args.text_device
    elif args.text_precision == "fp8":
        text_dev = "cuda"  # Zero-offload 100% GPU-resident FP8 UMT5-XXL (~5.7 GB)!
    else:
        text_dev = "cpu" if total_vram_gb < 48.0 else "cuda"
    umt5_gpu_ref_s = measure_umt5_gpu_reference(wan_dir, PROMPT_MAIN) if text_dev == "cpu" else None

    from engine.lightwan22_engine import OpenVSQAVideoEngine
    from engine.turbodiffusion_engine import warmup_sla_triton_kernels

    engine = OpenVSQAVideoEngine(
        vsqa_mod,
        dit_ops_mod,
        wan_base_dir=wan_dir,
        high_ckpt=high_ckpt,
        low_ckpt=low_ckpt,
        taehv_dir=taehv_dir,
        device="cuda",
        text_encoder_device=text_dev,
        text_encoder_precision=args.text_precision,
    )
    static_vram_gb = torch.cuda.memory_allocated() / (1024 ** 3)
    print(
        f"[vram] Static GPU memory (dual 14B + UMT5[{text_dev}/{args.text_precision}] + TAEHV): "
        f"{static_vram_gb:.2f} GB / {total_vram_gb:.2f} GB",
        flush=True,
    )

    t_jit = warmup_sla_triton_kernels("cuda")
    print(f"[warmup] Pre-warmed all 5 Triton SLA kernels in {t_jit:.2f}s", flush=True)

    # Warmup Open-VSQA v7 once at 480p and once at 720p so cuBLASLt workspaces are hot
    print("[warmup] Running 1x 480p + 1x 720p warmup...", flush=True)
    engine.generate("warmup scene", resolution="480p", num_steps=3, sparsity=0.90, seed=1, attn_mode="vsqa")
    engine.generate("warmup scene", resolution="720p", num_steps=3, sparsity=0.90, seed=1, attn_mode="vsqa")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    def run_timed(label: str, resolution: str, num_steps: int, attn_mode: str, n_runs: int, profile_last: bool = False):
        runs = []
        last_frames = None
        for r in range(n_runs):
            prof = profile_last and (r == n_runs - 1)
            frames, m = engine.generate(
                PROMPT_MAIN,
                resolution=resolution,
                num_steps=num_steps,
                sparsity=0.90,
                seed=42,
                attn_mode=attn_mode,
                profile_stages=prof,
            )
            m["dit_plus_taehv_s"] = round(m["dit_total_s"] + m["taehv_s"], 3)
            if umt5_gpu_ref_s is not None:
                m["e2e_gpu_text_equiv_s"] = round(umt5_gpu_ref_s + 0.02 + m["dit_total_s"] + m["taehv_s"], 3)
            runs.append(m)
            last_frames = frames
            print(
                f"[{label} run {r+1}/{n_runs}] E2E={m['e2e_s']:.3f}s | DiT={m['dit_total_s']:.3f}s "
                f"({m['dit_per_step_s']}) | TAEHV={m['taehv_s']:.3f}s | Text+KV={m['text_and_kv_s']:.3f}s | "
                f"DiT+VAE={m['dit_plus_taehv_s']:.3f}s"
                + (f" | E2E(gpu-txt-eq)={m['e2e_gpu_text_equiv_s']:.3f}s" if "e2e_gpu_text_equiv_s" in m else ""),
                flush=True,
            )
        return runs, last_frames

    print("\n=== 1. Open-VSQA v7 (100% GPU-Resident Zero-Offload!) ===", flush=True)
    r_720_3_v7, f_720_v7 = run_timed("720p_3step_vsqa_v7", "720p", 3, "vsqa", n_runs=3, profile_last=True)
    r_720_4_v7, _ = run_timed("720p_4step_vsqa_v7", "720p", 4, "vsqa", n_runs=2, profile_last=False)
    r_480_4_v7, _ = run_timed("480p_4step_vsqa_v7", "480p", 4, "vsqa", n_runs=3, profile_last=False)
    r_480_3_v7, _ = run_timed("480p_3step_vsqa_v7", "480p", 3, "vsqa", n_runs=2, profile_last=False)
    peak_vsqa_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"[vram] Peak 720p VRAM (Open-VSQA v7, 100% GPU-resident): {peak_vsqa_gb:.2f} GB / {total_vram_gb:.2f} GB", flush=True)

    print("\n=== 2. Fair Native Triton BF16 SLA Baseline (+ Official SageAttention3 E2E if installed) ===", flush=True)
    # On 32GB GPUs, unfused sparse_bf16 allocates extra BF16 Q/K/V/O buffers; keep text_encoder on GPU if it fits,
    # otherwise note gracefully if sparse_bf16 requires offloading UMT5 (an extra VRAM win of Open-VSQA v7!).
    import gc
    r_720_3_bf, f_720_bf = [], None
    r_480_4_bf = []
    bf_oom = False
    try:
        r_720_3_bf, f_720_bf = run_timed("720p_3step_triton_bf16", "720p", 3, "sparse_bf16", n_runs=2, profile_last=False)
        r_480_4_bf, _ = run_timed("480p_4step_triton_bf16", "480p", 4, "sparse_bf16", n_runs=2, profile_last=False)
        hw_info["sparse_bf16_fit_all_gpu"] = True
    except torch.cuda.OutOfMemoryError:
        bf_oom = True

    if bf_oom:
        print("[vram] Unfused sparse_bf16 OOMed 32GB with FP8 UMT5 GPU-resident -> caching prompt embedding & freeing UMT5 for sparse_bf16/sage3 only!", flush=True)
        # Encode PROMPT_MAIN once on GPU (identical embedding!) before freeing UMT5 from VRAM so sparse_bf16/sage3 fit cleanly on 32GB
        cached_ctx, cached_seq_len = engine.encode_prompt_with_len(PROMPT_MAIN)
        del engine.text_encoder
        engine.text_encoder = None
        engine.encode_prompt_with_len = lambda prompt, max_seq_len=512: (cached_ctx, cached_seq_len)
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[vram] After freeing UMT5 from GPU: {torch.cuda.memory_allocated() / (1024**3):.2f} GB allocated", flush=True)
        r_720_3_bf, f_720_bf = run_timed("720p_3step_triton_bf16", "720p", 3, "sparse_bf16", n_runs=2, profile_last=False)
        r_480_4_bf, _ = run_timed("480p_4step_triton_bf16", "480p", 4, "sparse_bf16", n_runs=2, profile_last=False)
        hw_info["sparse_bf16_fit_all_gpu"] = False

    r_720_3_s3, r_480_4_s3 = [], []
    try:
        from sageattn3 import sageattn3_blackwell  # noqa: F401
        print("\n=== 3. Official SageAttention3 (Blackwell Dense FP4) E2E on Physical RTX 5090 ===", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        r_480_4_s3, _ = run_timed("480p_4step_sage3_fp4", "480p", 4, "sage3", n_runs=2, profile_last=False)
        r_720_3_s3, _ = run_timed("720p_3step_sage3_fp4", "720p", 3, "sage3", n_runs=2, profile_last=False)
    except Exception as e:
        print(f"[sage3 e2e skipped/err]: {e}", flush=True)

    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    hw_info["static_vram_gb"] = round(static_vram_gb, 2)
    hw_info["peak_vsqa_vram_gb"] = round(peak_vsqa_gb, 2)
    hw_info["peak_vram_gb"] = round(peak_vram_gb, 2)
    hw_info["text_encoder_device"] = text_dev
    hw_info["text_encoder_precision"] = args.text_precision
    hw_info["umt5_gpu_ref_s"] = umt5_gpu_ref_s
    hw_info["nvidia_smi_end"] = get_nvidia_smi_info()

    # Save visual 720p side-by-side proof (frames 0, 38, 76 -> 3 rows x 2 cols)
    idxs = [0, len(f_720_v7) // 2, len(f_720_v7) - 1]
    rows = []
    for fi in idxs:
        l_img = Image.fromarray(f_720_v7[fi]).resize((640, 360))
        r_img = Image.fromarray(f_720_bf[fi]).resize((640, 360))
        bar = Image.new("RGB", (1284, 24), (16, 20, 28))
        d = ImageDraw.Draw(bar)
        d.text(
            (10, 6),
            f"Physical RTX 5090 (720p 3-step, frame {fi}) | LEFT: Open-VSQA v7 ({r_720_3_v7[0]['dit_total_s']:.2f}s DiT) | RIGHT: Triton BF16 SLA ({r_720_3_bf[0]['dit_total_s']:.2f}s DiT)",
            fill=(235, 240, 250),
        )
        row = Image.new("RGB", (1284, 384), (16, 20, 28))
        row.paste(bar, (0, 0))
        row.paste(l_img, (0, 24))
        row.paste(r_img, (644, 24))
        rows.append(row)
    grid = Image.new("RGB", (1284, 384 * 3 + 12), (10, 12, 18))
    for i, row in enumerate(rows):
        grid.paste(row, (0, i * 390))
    grid_path = os.path.join(args.out_dir, "rtx5090_720p_v7_vs_bf16.png")
    grid.save(grid_path)

    report = {
        "hardware": hw_info,
        "microbench_720p": micro_res,
        "baselines_5090": baseline_rows,
        "720p_3step_vsqa_v7": r_720_3_v7,
        "720p_3step_triton_bf16": r_720_3_bf,
        "720p_4step_vsqa_v7": r_720_4_v7,
        "480p_4step_vsqa_v7": r_480_4_v7,
        "480p_4step_triton_bf16": r_480_4_bf,
        "480p_3step_vsqa_v7": r_480_3_v7,
        "720p_3step_sage3_fp4": r_720_3_s3,
        "480p_4step_sage3_fp4": r_480_4_s3,
    }
    json_path = os.path.join(args.out_dir, "rtx5090_bench_results.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    print("\n=== PHYSICAL RTX 5090 BENCHMARK COMPLETE ===", flush=True)
    print(f"Saved JSON: {json_path}", flush=True)
    print(f"Saved PNG:  {grid_path}", flush=True)
    print(f"Peak VRAM:  {peak_vram_gb:.2f} GB / {total_vram_gb:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
