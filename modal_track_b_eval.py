"""
Track B Publication Experiments on Modal (1x RTX-PRO-6000 Blackwell, --profile ghatnekar-saurabh):
  --phase b1b2 :
    B1: Zero-offload FP8 UMT5-XXL accuracy, latency, 32GB VRAM headroom check, and 720p E2E video parity.
    B2: Blackwell sm_120a attention scaling sweeps (N, sparsity), cross-architecture DiT geometries
        (Wan2.1-1.3B, HunyuanVideo/FLUX H=24, Wan2.2-14B H=40), and pad-folded CA prompt-length scaling.
  --phase b3 :
    B3: 4-point Pareto Frontier (Triton BF16 SLA vs Open-VSQA v0 Per-16 vs v3 Per-32 vs v5 Per-64)
        across 30 diverse prompts @ 480p 4-step (120 full 14B videos) with multi-dimension VBench metrics
        (DINOv2 Subject Consistency, CLIP-B/32 Background Consistency, CLIP-L/14 T2I & I2I, VBench Flicker,
        Motion Dynamic Degree, Laplacian & Tenengrad Sharpness).
"""

import json
import math
import os
import sys
import time
from pathlib import Path
import modal

app = modal.App("open-vsqa-track-b")
vol = modal.Volume.from_name("stream-renders-itself-cache", create_if_missing=True)
ROOT = Path(__file__).parent

# Exact same base image layers as modal_stream_app.py so Modal reuses cached layers immediately!
image = (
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
    .add_local_file(ROOT / "kernels" / "vsqa_sm120.cu", "/app/kernels/vsqa_sm120.cu")
    .add_local_file(ROOT / "kernels" / "dit_ops_sm120.cu", "/app/kernels/dit_ops_sm120.cu")
    .add_local_file(ROOT / "engine" / "lightwan22_engine.py", "/app/engine/lightwan22_engine.py")
    .add_local_file(ROOT / "engine" / "turbodiffusion_engine.py", "/app/engine/turbodiffusion_engine.py")
    .add_local_file(ROOT / "modal_quality_eval.py", "/app/modal_quality_eval.py")
)


def _load_extensions():
    from torch.utils.cpp_extension import load

    build_root = "/cache/compiled_sm120_exp720"
    os.makedirs(build_root, exist_ok=True)

    def _load(name: str, src_path: str):
        bdir = os.path.join(build_root, name)
        os.makedirs(bdir, exist_ok=True)
        cu_dst = os.path.join(bdir, f"{name}.cu")
        src = open(src_path).read()
        if not os.path.exists(cu_dst) or open(cu_dst).read() != src:
            with open(cu_dst, "w") as f:
                f.write(src)
        return load(
            name=name,
            sources=[cu_dst],
            extra_cuda_cflags=["-O3", "-arch=sm_120a", "--use_fast_math"],
            build_directory=bdir,
            verbose=False,
        )

    vsqa_mod = _load("open_vsqa_exp720", "/app/kernels/vsqa_sm120.cu")
    dit_ops_mod = _load("dit_ops_exp720", "/app/kernels/dit_ops_sm120.cu")
    return vsqa_mod, dit_ops_mod


def _bench_cuda_ms(fn, warmup: int = 5, iters: int = 20) -> float:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    st = torch.cuda.Event(enable_timing=True)
    ed = torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(iters):
        fn()
    ed.record()
    torch.cuda.synchronize()
    return st.elapsed_time(ed) / iters


@app.function(
    image=image,
    gpu="RTX-PRO-6000",
    timeout=1800,
    volumes={"/cache": vol},
)
def run_b1_b2():
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, UMT5EncoderModel, CLIPModel, CLIPProcessor
    from PIL import Image

    sys.path.insert(0, "/app")
    vsqa_mod, dit_ops_mod = _load_extensions()
    from engine.lightwan22_engine import (
        OpenVSQAVideoEngine,
        quantize_umt5_to_fp8,
    )
    from engine.turbodiffusion_engine import warmup_sla_triton_kernels, _sla_attn_fwd

    props = torch.cuda.get_device_properties(0)
    out = {
        "hardware": {
            "gpu_name": props.name,
            "sm_count": props.multi_processor_count,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        },
        "b1_fp8_umt5": {},
        "b2_seq_scaling": [],
        "b2_sparsity_scaling": [],
        "b2_cross_arch": [],
        "b2_padfold_ca_scaling": [],
    }

    # =========================================================================
    # EXPERIMENT B1: ZERO-OFFLOAD FP8 UMT5-XXL AUDIT
    # =========================================================================
    print("\n=== B1: Zero-Offload FP8 UMT5-XXL Audit ===", flush=True)
    wan_dir = "/cache/hf/Wan2.1-T2V-14B-Diffusers"
    test_prompts = [
        ("short_tram", "A vintage yellow tram gliding through rain-slicked Lisbon cobblestone streets at sunset, warm glowing lanterns, shallow depth of field, 35mm cinema film."),
        ("short_ocean", "Cinematic aerial drone shot flying low over turquoise ocean waves crashing onto volcanic black sand cliffs at golden hour."),
        ("short_owl", "Close-up of a snowy white owl spreading its wings and taking flight in slow motion through falling snow in a pine forest."),
        ("long_alpine_130", "An expansive golden-hour helicopter tracking shot sweeping over a picturesque Swiss alpine village nestled in a lush emerald valley surrounded by jagged snow-capped mountain peaks, wooden chalets with warm glowing amber windows and chimney smoke curling gently upward into the crisp evening air, a winding crystal-clear turquoise glacial river reflecting dramatic rose-gold clouds, cows grazing along terraced wildflower meadows beside narrow stone footbridges, soft volumetric sunbeams breaking through high mountain passes, ultra-detailed 35mm anamorphic cinematography with natural film grain, subtle atmospheric haze, and rich dynamic range."),
        ("long_tokyo_126", "A slow handheld tracking shot moving through a bustling rain-drenched Tokyo alleyway at midnight, vibrant vertical neon signs in Japanese kanji reflecting in shimmering puddles on dark asphalt, steam rising dramatically from a tiny street-side ramen stall where a chef in a white headband ladles rich golden broth into ceramic bowls, pedestrians holding translucent plastic umbrellas passing under glowing red paper lanterns, glistening water droplets clinging to awnings and bicycle handlebars, moody teal-and-amber color grading, crisp shallow depth of field, cinematic 35mm film aesthetic with realistic motion blur."),
    ]

    tok = AutoTokenizer.from_pretrained(wan_dir, subfolder="tokenizer")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    bf16_te = UMT5EncoderModel.from_pretrained(wan_dir, subfolder="text_encoder", torch_dtype=torch.bfloat16).to("cuda").eval()
    bf16_vram_gb = torch.cuda.memory_allocated() / (1024 ** 3)

    bf16_full_embs = {}
    bf16_act_embs = {}
    bf16_lat = []
    with torch.no_grad():
        for name, p in test_prompts:
            t = tok([p], padding="max_length", max_length=512, truncation=True, add_special_tokens=True, return_attention_mask=True, return_tensors="pt")
            seq_len = int(t.attention_mask.sum().item())
            ids_512 = t.input_ids.to("cuda")
            msk_512 = t.attention_mask.to("cuda")
            e512 = bf16_te(ids_512, msk_512).last_hidden_state
            e512[:, seq_len:, :] = 0.0
            bf16_full_embs[name] = (e512.cpu(), seq_len)

            ids_act = t.input_ids[:, :seq_len].to("cuda")
            msk_act = t.attention_mask[:, :seq_len].to("cuda")
            ms_full = _bench_cuda_ms(lambda: bf16_te(ids_512, msk_512), warmup=2, iters=10)
            ms_act = _bench_cuda_ms(lambda: bf16_te(ids_act, msk_act), warmup=2, iters=10)
            e_act = bf16_te(ids_act, msk_act).last_hidden_state
            bf16_act_embs[name] = e_act.cpu()
            bf16_lat.append({"name": name, "seq_len": seq_len, "bf16_512_ms": round(ms_full, 2), "bf16_active_ms": round(ms_act, 2)})

    del bf16_te
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # Quantize UMT5-XXL layer-by-layer from CPU -> FP8 on GPU!
    t_q0 = time.perf_counter()
    te_cpu = UMT5EncoderModel.from_pretrained(wan_dir, subfolder="text_encoder", torch_dtype=torch.bfloat16).eval()
    fp8_te = quantize_umt5_to_fp8(te_cpu, device="cuda")
    del te_cpu
    quant_s = time.perf_counter() - t_q0
    fp8_vram_gb = torch.cuda.memory_allocated() / (1024 ** 3)
    fp8_peak_load_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

    fp8_prompt_checks = []
    with torch.no_grad():
        for idx, (name, p) in enumerate(test_prompts):
            t = tok([p], padding="max_length", max_length=512, truncation=True, add_special_tokens=True, return_attention_mask=True, return_tensors="pt")
            seq_len = int(t.attention_mask.sum().item())
            ids_act = t.input_ids[:, :seq_len].to("cuda")
            msk_act = t.attention_mask[:, :seq_len].to("cuda")
            ms_fp8 = _bench_cuda_ms(lambda: fp8_te(ids_act, msk_act), warmup=2, iters=10)
            e_fp8 = fp8_te(ids_act, msk_act).last_hidden_state.float().cpu()
            e_ref = bf16_full_embs[name][0][:, :seq_len, :].float()
            e_act_ref = bf16_act_embs[name].float()

            cos_act_vs_512 = F.cosine_similarity(e_act_ref.reshape(-1), e_ref.reshape(-1), dim=0).item()
            cos_fp8_vs_bf16 = F.cosine_similarity(e_fp8.reshape(-1), e_ref.reshape(-1), dim=0).item()
            rel_l2 = (e_fp8 - e_ref).norm().item() / (e_ref.norm().item() + 1e-8)
            row = {
                **bf16_lat[idx],
                "fp8_active_ms": round(ms_fp8, 2),
                "cos_bf16_active_vs_512": round(cos_act_vs_512, 6),
                "cos_fp8_vs_bf16": round(cos_fp8_vs_bf16, 6),
                "fp8_rel_l2": round(rel_l2, 5),
            }
            fp8_prompt_checks.append(row)
            print(f"  [B1 UMT5] {name:16s} (L={seq_len:3d}): BF16_512={row['bf16_512_ms']:5.2f}ms | BF16_act={row['bf16_active_ms']:5.2f}ms | FP8_act={row['fp8_active_ms']:5.2f}ms | cos_fp8={row['cos_fp8_vs_bf16']:.6f}", flush=True)

    del fp8_te
    torch.cuda.empty_cache()

    # Check FULL 14B 720p peak VRAM & video parity with FP8 UMT5-XXL 100% GPU-resident + streaming TAEHV (exact 32GB simulation!)
    print("\n--- B1b: 100% GPU-Resident Dual-14B + FP8 UMT5-XXL + Streaming TAEHV Peak VRAM & Parity ---", flush=True)
    torch.cuda.reset_peak_memory_stats()
    eng_fp8 = OpenVSQAVideoEngine(vsqa_mod, dit_ops_mod, text_encoder_device="cuda", text_encoder_precision="fp8")
    eng_fp8.taehv_parallel = False  # Simulate 32GB RTX 5090 streaming TAEHV
    static_fp8_all_gpu_gb = torch.cuda.memory_allocated() / (1024 ** 3)
    # Warmup once
    _, _ = eng_fp8.generate(test_prompts[0][1], resolution="480p", num_steps=3, seed=42)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    vid_fp8, m_fp8 = eng_fp8.generate(test_prompts[0][1], resolution="720p", num_steps=3, seed=42)
    peak_vsqa_fp8_720p_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"  [B1 32GB Sim] Static(Dual-14B+FP8-UMT5+TAEHV)={static_fp8_all_gpu_gb:.2f} GB | Peak 720p Open-VSQA v7={peak_vsqa_fp8_720p_gb:.2f} GB (< 31.36 GB? {peak_vsqa_fp8_720p_gb < 31.36})", flush=True)
    print(f"  [B1 720p FP8-UMT5] text_and_kv={m_fp8['text_and_kv_s']}s | dit={m_fp8['dit_total_s']}s | taehv={m_fp8['taehv_s']}s | E2E={m_fp8['e2e_s']}s", flush=True)

    # Swap in BF16 UMT5 on the same engine to render paired exact-BF16-text 720p reference!
    del eng_fp8.text_encoder
    torch.cuda.empty_cache()
    eng_fp8.text_encoder = UMT5EncoderModel.from_pretrained(wan_dir, subfolder="text_encoder", torch_dtype=torch.bfloat16).to("cuda").eval()
    vid_bf16_txt, m_bf16_txt = eng_fp8.generate(test_prompts[0][1], resolution="720p", num_steps=3, seed=42)
    del eng_fp8
    torch.cuda.empty_cache()

    # Score video parity with FP32 CLIP ViT-L/14
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14", torch_dtype=torch.float32).to("cuda").eval()
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    sample_idx = np.linspace(0, len(vid_fp8) - 1, 8, dtype=int)
    imgs_fp8 = [Image.fromarray(vid_fp8[i]) for i in sample_idx]
    imgs_bf16 = [Image.fromarray(vid_bf16_txt[i]) for i in sample_idx]
    with torch.no_grad():
        inp_a = clip_proc(text=[test_prompts[0][1]], images=imgs_fp8, return_tensors="pt", padding=True, truncation=True).to("cuda")
        out_a = clip_model(**inp_a)
        emb_a = F.normalize(out_a.image_embeds.float(), dim=-1)
        emb_t = F.normalize(out_a.text_embeds.float(), dim=-1)
        inp_b = clip_proc(images=imgs_bf16, return_tensors="pt").to("cuda")
        emb_b = F.normalize(clip_model.get_image_features(**inp_b).float() if hasattr(clip_model, "get_image_features") and isinstance(clip_model.get_image_features(**inp_b), torch.Tensor) else clip_model(**clip_proc(text=["a"], images=imgs_bf16, return_tensors="pt", padding=True).to("cuda")).image_embeds.float(), dim=-1)
        t2i_fp8 = (emb_a @ emb_t.T).mean().item() * 100.0
        t2i_bf16 = (emb_b @ emb_t.T).mean().item() * 100.0
        i2i_fp8_vs_bf16 = (emb_a * emb_b).sum(dim=-1).mean().item() * 100.0
    mse = float(np.mean((vid_fp8.astype(np.float32) - vid_bf16_txt.astype(np.float32)) ** 2))
    psnr = 10.0 * math.log10((255.0 ** 2) / max(mse, 1e-8))
    print(f"  [B1 Video Parity] CLIP I2I (FP8 vs BF16 UMT5) = {i2i_fp8_vs_bf16:.2f} | T2I: {t2i_fp8:.2f} vs {t2i_bf16:.2f} | PSNR={psnr:.2f} dB", flush=True)
    del clip_model, clip_proc, vid_fp8, vid_bf16_txt
    torch.cuda.empty_cache()

    out["b1_fp8_umt5"] = {
        "bf16_umt5_vram_gb": round(bf16_vram_gb, 3),
        "fp8_umt5_vram_gb": round(fp8_vram_gb, 3),
        "fp8_quant_load_s": round(quant_s, 2),
        "fp8_load_peak_vram_gb": round(fp8_peak_load_gb, 3),
        "static_dual14b_fp8_umt5_taehv_gb": round(static_fp8_all_gpu_gb, 3),
        "peak_720p_vsqa_all_gpu_gb": round(peak_vsqa_fp8_720p_gb, 3),
        "fits_32gb_rtx5090_zero_offload": bool(peak_vsqa_fp8_720p_gb < 31.0),
        "prompt_checks": fp8_prompt_checks,
        "video_720p_fp8_metrics": m_fp8,
        "video_720p_bf16_metrics": m_bf16_txt,
        "video_clip_i2i_fp8_vs_bf16": round(i2i_fp8_vs_bf16, 3),
        "video_clip_t2i_fp8": round(t2i_fp8, 3),
        "video_clip_t2i_bf16": round(t2i_bf16, 3),
        "video_psnr_db": round(psnr, 2),
    }

    # =========================================================================
    # EXPERIMENT B2: SCALING SWEEPS & CROSS-ARCHITECTURE MICROBENCHMARKS
    # =========================================================================
    print("\n=== B2: Blackwell sm_120a Scaling Sweeps & Cross-Arch Microbenchmarks ===", flush=True)
    warmup_sla_triton_kernels("cuda")

    def bench_attn_shape(label: str, H: int, N: int, sparsity: float, run_dense: bool = True):
        num_q128 = N // 128
        num_k64 = N // 64
        topk_k64 = max(1, min(num_k64, int(round((1.0 - sparsity) * num_k64))))
        d = 128
        sm_scale = 1.0 / math.sqrt(d)

        # Open-VSQA NVFP4 inputs
        q_fp4 = torch.randint(0, 256, (H, num_q128, 128, 64), dtype=torch.uint8, device="cuda")
        q_sf = torch.full((H, num_q128, 128, 8), 0x38, dtype=torch.uint8, device="cuda")
        k_fp4 = torch.randint(0, 256, (H, num_k64, 64, 64), dtype=torch.uint8, device="cuda")
        k_sf = torch.full((H, num_k64, 64, 8), 0x38, dtype=torch.uint8, device="cuda")
        v_fp4 = torch.randint(0, 256, (H, num_k64, 128, 32), dtype=torch.uint8, device="cuda")
        v_sf = torch.full((H, num_k64, 128, 4), 0x38, dtype=torch.uint8, device="cuda")
        v_mean = torch.zeros((H, 128), dtype=torch.bfloat16, device="cuda")
        topk_idx = torch.randint(0, num_k64, (H, num_q128, topk_k64), dtype=torch.int32, device="cuda")

        # Only fused SWIZZLE_32_4_4 epilogue when H % 1 == 0 and H*8 % 4 == 0 (always true since H*8 is mult of 8!)
        o_fp4 = torch.empty((N, H * 64), dtype=torch.uint8, device="cuda")
        o_sf = torch.empty((N, H * 8), dtype=torch.uint8, device="cuda")

        flops_sparse = 4.0 * H * N * (topk_k64 * 64) * d
        flops_dense = 4.0 * H * N * N * d

        ms_v5 = _bench_cuda_ms(lambda: vsqa_mod.vsqa_v7_sla_128x64_quant_nvfp4_variant(
            q_fp4, q_sf, k_fp4, k_sf, v_fp4, v_sf, v_mean, topk_idx, sm_scale, 1.0, 5
        ), warmup=3, iters=12)
        ms_v0 = _bench_cuda_ms(lambda: vsqa_mod.vsqa_v7_sla_128x64_quant_nvfp4_variant(
            q_fp4, q_sf, k_fp4, k_sf, v_fp4, v_sf, v_mean, topk_idx, sm_scale, 1.0, 0
        ), warmup=3, iters=12)

        # Fair native Triton BF16 SLA + Dense FA2 on identical (1, H, N, 128)
        q_bf = torch.randn((1, H, N, d), dtype=torch.bfloat16, device="cuda")
        k_bf = torch.randn((1, H, N, d), dtype=torch.bfloat16, device="cuda")
        v_bf = torch.randn((1, H, N, d), dtype=torch.bfloat16, device="cuda")
        lut = topk_idx.unsqueeze(0).contiguous()  # [1, H, num_q128, topk_k64]
        o_tr = torch.empty_like(q_bf)
        grid = (num_q128, H)
        ms_triton = _bench_cuda_ms(lambda: _sla_attn_fwd[grid](
            q_bf, k_bf, v_bf,
            sm_scale, topk_k64,
            lut, o_tr,
            L=N, M_BLOCKS=num_q128, D=d,
            BLOCK_M=128, BLOCK_N=64,
            num_warps=8, num_stages=3,
        ), warmup=3, iters=10)

        ms_fa2 = None
        if run_dense and N <= 76800:
            ms_fa2 = _bench_cuda_ms(lambda: F.scaled_dot_product_attention(q_bf, k_bf, v_bf), warmup=2, iters=5)

        rec = {
            "label": label, "H": H, "N": N, "sparsity": sparsity, "topk_k64": topk_k64,
            "vsqa_v5_ms": round(ms_v5, 3),
            "vsqa_v5_tflops": round(flops_sparse / (ms_v5 * 1e9), 1),
            "vsqa_v0_ms": round(ms_v0, 3),
            "vsqa_v0_tflops": round(flops_sparse / (ms_v0 * 1e9), 1),
            "triton_bf16_sla_ms": round(ms_triton, 3),
            "triton_bf16_sla_tflops": round(flops_sparse / (ms_triton * 1e9), 1),
            "speedup_v5_vs_triton_sla": round(ms_triton / ms_v5, 2),
            "dense_fa2_ms": round(ms_fa2, 3) if ms_fa2 is not None else None,
            "dense_fa2_tflops": round(flops_dense / (ms_fa2 * 1e9), 1) if ms_fa2 is not None else None,
            "speedup_v5_vs_dense_fa2": round(ms_fa2 / ms_v5, 2) if ms_fa2 is not None else None,
        }
        print(
            f"  [{label:20s}] H={H:2d} N={N:6d} sp={sparsity*100:4.0f}% | "
            f"v5={rec['vsqa_v5_ms']:6.3f}ms ({rec['vsqa_v5_tflops']:5.1f}T) | "
            f"v0={rec['vsqa_v0_ms']:6.3f}ms | TritonSLA={rec['triton_bf16_sla_ms']:6.3f}ms ({rec['speedup_v5_vs_triton_sla']:.2f}x) | "
            f"FA2={rec['dense_fa2_ms']}ms",
            flush=True,
        )
        del q_fp4, q_sf, k_fp4, k_sf, v_fp4, v_sf, v_mean, topk_idx, o_fp4, o_sf, q_bf, k_bf, v_bf, lut, o_tr
        torch.cuda.empty_cache()
        return rec

    # 2A: Sequence length sweep (H=40, 90% sparse)
    print("\n--- B2A: Sequence Length Scaling (H=40, 90% sparse) ---", flush=True)
    for N_val in [8192, 16384, 25088, 49152, 76800, 114688]:
        out["b2_seq_scaling"].append(bench_attn_shape(f"seq_{N_val}", 40, N_val, 0.90, run_dense=(N_val <= 76800)))

    # 2B: Sparsity sweep (720p N=76,800, H=40)
    print("\n--- B2B: Sparsity Scaling (720p N=76,800, H=40) ---", flush=True)
    for sp in [0.00, 0.50, 0.75, 0.85, 0.90, 0.95]:
        out["b2_sparsity_scaling"].append(bench_attn_shape(f"sp_{int(sp*100)}", 40, 76800, sp, run_dense=(sp == 0.00)))

    # 2C: Cross-architecture DiT geometries (Wan 1.3B, HunyuanVideo/FLUX H=24, Wan 14B H=40)
    print("\n--- B2C: Cross-Architecture DiT Geometries (90% sparse) ---", flush=True)
    arch_shapes = [
        ("Wan2.1-1.3B_480p", 12, 25088, 0.90),
        ("Wan2.1-1.3B_720p", 12, 76800, 0.90),
        ("HunyuanVideo_720p", 24, 76800, 0.90),
        ("HunyuanVideo_1080p", 24, 114688, 0.90),
        ("FLUX_4K_seq32K", 24, 32768, 0.90),
        ("Wan2.2-14B_720p", 40, 76800, 0.90),
    ]
    for lbl, h_c, n_c, sp_c in arch_shapes:
        out["b2_cross_arch"].append(bench_attn_shape(lbl, h_c, n_c, sp_c, run_dense=(n_c <= 76800)))

    # 2D: Pad-Folded Cross-Attention prompt-length scaling (N=76,800, H=40)
    print("\n--- B2D: Pad-Folded Cross-Attention Prompt-Length Scaling (720p N=76,800) ---", flush=True)
    N = 76800
    cq_raw = torch.randn((N, 5120), dtype=torch.bfloat16, device="cuda")
    q_bias = torch.randn((5120,), dtype=torch.bfloat16, device="cuda")
    q_norm_w = torch.ones((5120,), dtype=torch.bfloat16, device="cuda")
    k_512 = torch.randn((1, 40, 512, 128), dtype=torch.bfloat16, device="cuda")
    v_512 = torch.randn((1, 40, 512, 128), dtype=torch.bfloat16, device="cuda")
    q_512_ref = cq_raw.view(1, N, 40, 128).transpose(1, 2).contiguous()
    ms_ca_fa2_512 = _bench_cuda_ms(lambda: F.scaled_dot_product_attention(q_512_ref, k_512, v_512), warmup=3, iters=12)

    for seq_len in [16, 36, 62, 126, 254, 511]:
        L_eff = min(512, seq_len + 1)
        pad_idx = seq_len if seq_len < 512 else -1
        pad_log = math.log(max(1, 512 - seq_len)) if seq_len < 512 else 0.0
        L_pad = 64 if L_eff <= 64 else (128 if L_eff <= 128 else (256 if L_eff <= 256 else 512))
        k_txt = torch.randn((40, L_pad, 128), dtype=torch.bfloat16, device="cuda")
        v_txt_t = torch.randn((40, 128, L_pad), dtype=torch.bfloat16, device="cuda")
        pad_meta = torch.tensor([L_eff, pad_idx], dtype=torch.int32, device="cuda")
        pad_log_t = torch.tensor([pad_log], dtype=torch.float32, device="cuda")
        ms_pf = _bench_cuda_ms(lambda: dit_ops_mod.fused_cross_attn_rmsnorm_padfold_quant_nvfp4_dev(
            cq_raw, q_bias, q_norm_w, 1.0, 1e-6, k_txt, v_txt_t, pad_meta, pad_log_t, 1.0 / math.sqrt(128.0), 1.0
        ), warmup=3, iters=15)
        rec_ca = {
            "seq_len": seq_len,
            "L_eff": L_eff,
            "L_pad": L_pad,
            "padfold_fused_ms": round(ms_pf, 3),
            "fa2_512_only_ms": round(ms_ca_fa2_512, 3),
            "speedup_vs_fa2_512": round(ms_ca_fa2_512 / ms_pf, 2),
        }
        out["b2_padfold_ca_scaling"].append(rec_ca)
        print(f"  [PadFold CA] seq={seq_len:3d} -> L_pad={L_pad:3d} | fused_padfold+QNorm+FP4={ms_pf:.3f}ms vs FA2_512_only={ms_ca_fa2_512:.3f}ms ({rec_ca['speedup_vs_fa2_512']:.2f}x)", flush=True)

    return out


@app.function(
    image=image,
    gpu="RTX-PRO-6000",
    timeout=3600,
    volumes={"/cache": vol},
)
def run_b3_pareto():
    """
    4-Point Precision-Latency Pareto Frontier + Multi-Dimension VBench Quality Evaluation:
      Triton BF16 SLA vs Open-VSQA v0 (Per-16 P) vs v3 (Per-32 P) vs v5 (Per-64 P)
      across 30 diverse prompts @ 480p 4-step (120 full 14B videos).
    """
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

    sys.path.insert(0, "/app")
    vsqa_mod, dit_ops_mod = _load_extensions()
    from engine.lightwan22_engine import OpenVSQAVideoEngine
    from engine.turbodiffusion_engine import warmup_sla_triton_kernels
    from modal_quality_eval import PROMPTS_30

    print("\n=== B3: 4-Point Pareto Frontier + Multi-Dimension VBench Quality Suite ===", flush=True)
    warmup_sla_triton_kernels("cuda")
    eng = OpenVSQAVideoEngine(vsqa_mod, dit_ops_mod)
    # Warmup all 4 configs once
    for mode, var in [("vsqa", 5), ("vsqa", 3), ("vsqa", 0), ("sparse_bf16", 5)]:
        _, _ = eng.generate("warmup scene", resolution="480p", num_steps=4, seed=1, attn_mode=mode, vsqa_variant=var)

    # Load 3 independent vision backbones for VBench-aligned multi-dimension scoring:
    # 1. DINOv2 ViT-B/14 (Subject Consistency — VBench dim #1)
    # 2. CLIP ViT-B/32   (Background Consistency — VBench dim #2)
    # 3. CLIP ViT-L/14   (Text-Video Alignment + Semantic I2I — VBench dim #16)
    print("Loading DINOv2-base, CLIP ViT-B/32, and CLIP ViT-L/14 (FP32)...", flush=True)
    dino_proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    dino_model = AutoModel.from_pretrained("facebook/dinov2-base", torch_dtype=torch.float32).to("cuda").eval()
    clip_b32_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    clip_b32 = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", torch_dtype=torch.float32).to("cuda").eval()
    clip_l14_proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    clip_l14 = CLIPModel.from_pretrained("openai/clip-vit-large-patch14", torch_dtype=torch.float32).to("cuda").eval()

    def score_vbench_dims(frames_u8: np.ndarray, prompt: str):
        # Sample 12 evenly spaced frames across the 61-frame clip
        idx = np.linspace(0, len(frames_u8) - 1, 12, dtype=int)
        pil_imgs = [Image.fromarray(frames_u8[i]) for i in idx]
        with torch.no_grad():
            # 1. DINOv2 Subject Consistency (VBench formula: mean(0.5*(cos(f_t, f_0) + cos(f_t, f_{t-1}))))
            di = dino_proc(images=pil_imgs, return_tensors="pt").to("cuda")
            d_feat = F.normalize(dino_model(**di).last_hidden_state[:, 0, :].float(), dim=-1)
            d_adj = (d_feat[:-1] * d_feat[1:]).sum(dim=-1)
            d_anc = (d_feat[0:1] * d_feat[1:]).sum(dim=-1)
            vbench_subject = (0.5 * (d_adj + d_anc)).mean().item() * 100.0

            # 2. CLIP ViT-B/32 Background Consistency (VBench formula)
            bi = clip_b32_proc(text=["a"], images=pil_imgs, return_tensors="pt", padding=True).to("cuda")
            b_feat = F.normalize(clip_b32(**bi).image_embeds.float(), dim=-1)
            b_adj = (b_feat[:-1] * b_feat[1:]).sum(dim=-1)
            b_anc = (b_feat[0:1] * b_feat[1:]).sum(dim=-1)
            vbench_bg = (0.5 * (b_adj + b_anc)).mean().item() * 100.0

            # 3. CLIP ViT-L/14 Text-Video Alignment
            li = clip_l14_proc(text=[prompt], images=pil_imgs, return_tensors="pt", padding=True, truncation=True).to("cuda")
            l_out = clip_l14(**li)
            l_img = F.normalize(l_out.image_embeds.float(), dim=-1)
            l_txt = F.normalize(l_out.text_embeds.float(), dim=-1)
            clip_t2i = (l_img @ l_txt.T).mean().item() * 100.0

        # 4. Signal metrics on GPU: VBench Static Flicker (1 - MAE/255)*100, Dynamic Motion Energy, Tenengrad + Laplacian Sharpness
        x = torch.from_numpy(frames_u8).to(device="cuda", dtype=torch.float32)  # [T, H, W, 3]
        gray = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]  # [T, H, W]
        mae_adj = (x[1:] - x[:-1]).abs().mean().item()
        vbench_flicker_score = (1.0 - mae_adj / 255.0) * 100.0
        # 2nd finite difference flicker (lower is smoother)
        flicker_d2 = (x[2:] - 2.0 * x[1:-1] + x[:-2]).abs().mean().item()
        # Laplacian sharpness variance
        g4 = gray.unsqueeze(1)
        lap_k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], device="cuda").view(1, 1, 3, 3)
        lap_var = F.conv2d(g4, lap_k).var(dim=(1, 2, 3)).mean().item()
        # Tenengrad Sobel gradient energy
        sx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device="cuda").view(1, 1, 3, 3)
        sy = sx.transpose(2, 3)
        tenengrad = (F.conv2d(g4, sx) ** 2 + F.conv2d(g4, sy) ** 2).mean().item()

        return {
            "vbench_subject_dino": round(vbench_subject, 3),
            "vbench_bg_clipb32": round(vbench_bg, 3),
            "clip_l14_t2i": round(clip_t2i, 3),
            "vbench_flicker_score": round(vbench_flicker_score, 3),
            "flicker_d2": round(flicker_d2, 3),
            "motion_mae_dynamic": round(mae_adj, 3),
            "laplacian_var": round(lap_var, 2),
            "tenengrad_energy": round(tenengrad, 2),
        }, l_img

    configs = [
        ("bf16_sla", "sparse_bf16", 5),
        ("v0_per16", "vsqa", 0),
        ("v3_per32", "vsqa", 3),
        ("v5_per64", "vsqa", 5),
    ]
    per_prompt = []
    for p_idx, item in enumerate(PROMPTS_30):
        # Support both (cat, name, prompt) and dict entries from PROMPTS_30
        if isinstance(item, dict):
            pid, cat, prompt = item["id"], item["category"], item["prompt"]
        elif len(item) == 2:
            pid, prompt = item
            cat = pid.split("_")[0]
        else:
            pid, cat, prompt = item[0], item[1], item[2]
        seed = 1000 + p_idx
        row = {"id": pid, "category": cat, "seed": seed, "configs": {}}
        ref_l_img = None
        ref_lap = None
        ref_ten = None
        for cname, mode, var in configs:
            vid, met = eng.generate(prompt, resolution="480p", num_steps=4, seed=seed, attn_mode=mode, vsqa_variant=var)
            scores, l_img = score_vbench_dims(vid, prompt)
            if cname == "bf16_sla":
                ref_l_img = l_img
                ref_lap = scores["laplacian_var"]
                ref_ten = scores["tenengrad_energy"]
                scores["clip_l14_i2i_vs_bf16"] = 100.0
                scores["lap_ratio_vs_bf16"] = 1.0
                scores["ten_ratio_vs_bf16"] = 1.0
            else:
                scores["clip_l14_i2i_vs_bf16"] = round((l_img * ref_l_img).sum(dim=-1).mean().item() * 100.0, 3)
                scores["lap_ratio_vs_bf16"] = round(scores["laplacian_var"] / max(ref_lap, 1e-6), 4)
                scores["ten_ratio_vs_bf16"] = round(scores["tenengrad_energy"] / max(ref_ten, 1e-6), 4)
            row["configs"][cname] = {
                "e2e_s": met["e2e_s"],
                "dit_total_s": met["dit_total_s"],
                **scores,
            }
            del vid
        per_prompt.append(row)
        print(
            f"[{p_idx+1:2d}/30 {pid:20s}] "
            f"BF16={row['configs']['bf16_sla']['e2e_s']:.2f}s | "
            f"v0={row['configs']['v0_per16']['e2e_s']:.2f}s (lap={row['configs']['v0_per16']['lap_ratio_vs_bf16']:.3f}, subj={row['configs']['v0_per16']['vbench_subject_dino']:.2f}) | "
            f"v3={row['configs']['v3_per32']['e2e_s']:.2f}s (lap={row['configs']['v3_per32']['lap_ratio_vs_bf16']:.3f}) | "
            f"v5={row['configs']['v5_per64']['e2e_s']:.2f}s (lap={row['configs']['v5_per64']['lap_ratio_vs_bf16']:.3f})",
            flush=True,
        )

    # Aggregate paired statistics with 95% CIs & paired t-stats vs bf16_sla!
    def summarize_pair(cname: str, metric: str):
        vals = np.array([r["configs"][cname][metric] for r in per_prompt], dtype=np.float64)
        refs = np.array([r["configs"]["bf16_sla"][metric] for r in per_prompt], dtype=np.float64)
        diff = vals - refs
        n = len(vals)
        mean_v = float(vals.mean())
        ci_v = float(1.96 * vals.std(ddof=1) / math.sqrt(n))
        mean_d = float(diff.mean())
        sd_d = float(diff.std(ddof=1))
        ci_d = float(1.96 * sd_d / math.sqrt(n))
        t_stat = float(mean_d / (sd_d / math.sqrt(n) + 1e-12)) if sd_d > 1e-12 else 0.0
        return {"mean": round(mean_v, 4), "ci95": round(ci_v, 4), "delta_vs_bf16": round(mean_d, 4), "delta_ci95": round(ci_d, 4), "t_stat": round(t_stat, 2)}

    metrics_list = [
        "e2e_s", "dit_total_s", "vbench_subject_dino", "vbench_bg_clipb32",
        "clip_l14_t2i", "clip_l14_i2i_vs_bf16", "vbench_flicker_score",
        "flicker_d2", "motion_mae_dynamic", "lap_ratio_vs_bf16", "ten_ratio_vs_bf16",
    ]
    summary = {}
    for cname, _, _ in configs:
        summary[cname] = {m: summarize_pair(cname, m) for m in metrics_list}
        bf_e2e = summary["bf16_sla"]["e2e_s"]["mean"]
        bf_dit = summary["bf16_sla"]["dit_total_s"]["mean"]
        summary[cname]["e2e_speedup_vs_bf16"] = round(bf_e2e / summary[cname]["e2e_s"]["mean"], 3)
        summary[cname]["dit_speedup_vs_bf16"] = round(bf_dit / summary[cname]["dit_total_s"]["mean"], 3)

    print("\n=== B3 PARETO SUMMARY (30 PROMPTS x 4 CONFIGS = 120 VIDEOS) ===", flush=True)
    for cname, _, _ in configs:
        s = summary[cname]
        print(
            f"  {cname:10s}: E2E={s['e2e_s']['mean']:.3f}s ({s['e2e_speedup_vs_bf16']:.3f}x) | "
            f"Subj(DINO)={s['vbench_subject_dino']['mean']:.2f} (t={s['vbench_subject_dino']['t_stat']:+.2f}) | "
            f"Bg(CLIP-B)={s['vbench_bg_clipb32']['mean']:.2f} (t={s['vbench_bg_clipb32']['t_stat']:+.2f}) | "
            f"T2I(CLIP-L)={s['clip_l14_t2i']['mean']:.2f} (t={s['clip_l14_t2i']['t_stat']:+.2f}) | "
            f"I2I={s['clip_l14_i2i_vs_bf16']['mean']:.2f} | "
            f"LapRatio={s['lap_ratio_vs_bf16']['mean']:.4f} (t={s['lap_ratio_vs_bf16']['t_stat']:+.2f}) | "
            f"TenRatio={s['ten_ratio_vs_bf16']['mean']:.4f} (t={s['ten_ratio_vs_bf16']['t_stat']:+.2f})",
            flush=True,
        )

    return {"n_prompts": len(per_prompt), "summary": summary, "per_prompt": per_prompt}


@app.local_entrypoint()
def main(phase: str = "b1b2"):
    if phase in ("b1b2", "all"):
        res_12 = run_b1_b2.remote()
        out_path = ROOT / "docs" / "track_b_fp8_and_scaling.json"
        with open(out_path, "w") as f:
            json.dump(res_12, f, indent=2)
        print(f"Saved B1+B2 results to {out_path}")

    if phase in ("b3", "all"):
        res_3 = run_b3_pareto.remote()
        out_path = ROOT / "docs" / "track_b_pareto_vbench.json"
        with open(out_path, "w") as f:
            json.dump(res_3, f, indent=2)
        print(f"Saved B3 Pareto results to {out_path}")
