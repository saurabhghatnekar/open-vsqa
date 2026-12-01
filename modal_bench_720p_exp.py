"""
Isolated 720p optimization benchmark & quality parity harness on branch `exp/720p-cross-attn-speedup`.
Uses a completely separate Modal App (`stream-renders-itself-exp-720p`) and separate `.so` cache
(`/cache/compiled_sm120_exp720`) so `main` and the live deployed app are 100% untouched.

Measures:
  - Exact stage-by-stage GPU breakdown at 720p 3-step (120 layers)
  - Steady-state unprofiled 720p 3-step & 720p 4-step E2E latency
  - Pixel-level PSNR & latent cosine vs baseline `Open-VSQA v6` (must stay >= 35+ dB / visually identical!)
"""

from pathlib import Path
import modal

app = modal.App("stream-renders-itself-exp-720p")
vol = modal.Volume.from_name("stream-renders-itself-cache", create_if_missing=True)
ROOT = Path(__file__).parent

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
)


@app.function(
    image=image,
    gpu="RTX-PRO-6000",
    timeout=900,
    volumes={"/cache": vol},
)
def run_exp_benchmark(save_ref: bool = False, check_ref: bool = False, run_480p: bool = False, use_v5_cache: bool = False):
    import json
    import os
    import sys
    import time
    import numpy as np
    import torch
    from torch.utils.cpp_extension import load

    sys.path.insert(0, "/app")
    if use_v5_cache:
        build_root = "/cache/compiled_sm120_v5"
        vsqa_name, dit_name = "open_vsqa_v6", "dit_ops_sm120_v3"
    else:
        build_root = "/cache/compiled_sm120_exp720"
        vsqa_name, dit_name = "open_vsqa_exp720", "dit_ops_exp720"
    os.makedirs(build_root, exist_ok=True)

    def load_ext(name: str, src_path: str):
        bdir = os.path.join(build_root, name)
        os.makedirs(bdir, exist_ok=True)
        cu_dst = os.path.join(bdir, f"{name}.cu")
        src = open(src_path).read()
        if not use_v5_cache and (not os.path.exists(cu_dst) or open(cu_dst).read() != src):
            with open(cu_dst, "w") as f:
                f.write(src)
        return load(
            name=name,
            sources=[cu_dst],
            extra_cuda_cflags=["-O3", "-arch=sm_120a", "--use_fast_math"],
            build_directory=bdir,
            verbose=False,
        )

    t0 = time.perf_counter()
    vsqa_mod = load_ext(vsqa_name, "/app/kernels/vsqa_sm120.cu")
    dit_ops_mod = load_ext(dit_name, "/app/kernels/dit_ops_sm120.cu")
    print(f"Loaded/compiled exp extensions in {time.perf_counter() - t0:.2f}s")
    if not use_v5_cache:
        vol.commit()

    # Quick inline kernel parity + 8-variant VSQA v7 microbenchmark before full 14B load!
    vsqa_race = {}
    best_variant = 0
    if not use_v5_cache:
        import math
        import torch.nn.functional as F
        torch.manual_seed(0)
        N_t = 1024
        w_bf16 = torch.randn(5120, 5120, device="cuda", dtype=torch.bfloat16) * 0.02
        w_fp4, w_sf = dit_ops_mod.quant_bf16_to_nvfp4_swizzled(w_bf16, None, 1.0, 1.0, False)

        # 1. Verify fused_cross_attn_rmsnorm_padfold_quant_nvfp4_dev vs separate RMSNorm + FA2(512) + quant
        q_bias = torch.randn(5120, device="cuda", dtype=torch.bfloat16) * 0.1
        q_norm = torch.randn(5120, device="cuda", dtype=torch.bfloat16) + 1.0
        for seq_l in (36, 80):
            cq_raw = torch.randn(N_t, 5120, device="cuda", dtype=torch.bfloat16)
            q_ref = dit_ops_mod.fused_alpha_bias_rmsnorm_bf16(cq_raw, q_bias, q_norm, 0.42, 1e-6)
            k_full = torch.randn(1, 40, 512, 128, device="cuda", dtype=torch.bfloat16)
            v_full = torch.randn(1, 40, 512, 128, device="cuda", dtype=torch.bfloat16)
            k_full[:, :, seq_l:, :] = k_full[:, :, seq_l:seq_l + 1, :]
            v_full[:, :, seq_l:, :] = v_full[:, :, seq_l:seq_l + 1, :]
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
                ca_h = F.scaled_dot_product_attention(q_ref.view(1, N_t, 40, 128).transpose(1, 2), k_full, v_full)
            ca_fp4_ref, ca_sf_ref = dit_ops_mod.quant_bf16_to_nvfp4_swizzled(
                ca_h.transpose(1, 2).contiguous().view(N_t, 5120), None, 1.0, 1.5, False
            )
            L_eff = seq_l + 1
            L_pad = 64 if L_eff <= 64 else 128
            k_pad = torch.zeros(40, L_pad, 128, device="cuda", dtype=torch.bfloat16)
            v_pad = torch.zeros(40, L_pad, 128, device="cuda", dtype=torch.bfloat16)
            k_pad[:, :L_eff, :] = k_full[0, :, :L_eff, :]
            v_pad[:, :L_eff, :] = v_full[0, :, :L_eff, :]
            v_t_pad = v_pad.transpose(1, 2).contiguous()
            pad_meta = torch.tensor([L_eff, seq_l], device="cuda", dtype=torch.int32)
            pad_log = torch.tensor([math.log(512 - seq_l)], device="cuda", dtype=torch.float32)
            ca_fp4_new, ca_sf_new = dit_ops_mod.fused_cross_attn_rmsnorm_padfold_quant_nvfp4_dev(
                cq_raw, q_bias, q_norm, 0.42, 1e-6, k_pad, v_t_pad, pad_meta, pad_log, 128.0 ** -0.5, 1.5
            )
            cy_ref = torch._scaled_mm(ca_fp4_ref, w_fp4.T, scale_a=ca_sf_ref, scale_b=w_sf, out_dtype=torch.bfloat16).float()
            cy_new = torch._scaled_mm(ca_fp4_new, w_fp4.T, scale_a=ca_sf_new, scale_b=w_sf, out_dtype=torch.bfloat16).float()
            cos3 = float(F.cosine_similarity(cy_ref.flatten(), cy_new.flatten(), dim=0))
            print(f"[INLINE TEST ca_rmsnorm_padfold seq_len={seq_l} L_pad={L_pad}] mm_cos={cos3:.6f} std={float(cy_ref.std()):.4f}/{float(cy_new.std()):.4f}")
            assert cos3 > 0.999, f"Cross-attn parity failed: {cos3}"

        # 2. Race ALL 8 VSQA v7 variants on EXACT 720p shape (40 heads, N=76800, topk=120) + cosine vs v6 ref!
        num_q128, num_k64, topk = 600, 1200, 120
        q_fp4 = torch.randint(0, 256, (40, num_q128, 128, 64), device="cuda", dtype=torch.uint8)
        q_sf  = torch.randint(24, 72, (40, num_q128, 128, 8), device="cuda", dtype=torch.uint8)
        k_fp4 = torch.randint(0, 256, (40, num_k64, 64, 64), device="cuda", dtype=torch.uint8)
        k_sf  = torch.randint(24, 72, (40, num_k64, 64, 8), device="cuda", dtype=torch.uint8)
        v_fp4 = torch.randint(0, 256, (40, num_k64, 128, 32), device="cuda", dtype=torch.uint8)
        v_sf  = torch.randint(24, 72, (40, num_k64, 128, 4), device="cuda", dtype=torch.uint8)
        v_mean = torch.randn(40, 128, device="cuda", dtype=torch.bfloat16) * 0.2
        topk_idx = torch.randint(0, num_k64, (40, num_q128, topk), device="cuda", dtype=torch.int32)
        sm_scale = 128.0 ** -0.5

        # Reference output on small slice (first 8 q_blks) for cosine parity
        o_ref_h = vsqa_mod.vsqa_v6_sla_128x64(
            q_fp4[:, :8].contiguous(), q_sf[:, :8].contiguous(),
            k_fp4, k_sf, v_fp4, v_sf, v_mean, topk_idx[:, :8].contiguous(), sm_scale
        )
        o_ref_fp4, o_ref_sf = dit_ops_mod.fused_head_transpose_quant_nvfp4(o_ref_h, 1.5)
        y_ref_v = torch._scaled_mm(o_ref_fp4, w_fp4.T, scale_a=o_ref_sf, scale_b=w_sf, out_dtype=torch.bfloat16).float()

        variant_names = {
            0: "4w2q_3stg_p16",
            1: "4w2q_4stg_p16",
            2: "8w1q_3stg_p16",
            3: "4w2q_3stg_p32",
            4: "8w1q_3stg_p32",
            5: "4w2q_3stg_p64",
            6: "8w1q_3stg_p64",
            7: "4w2q_4stg_p64",
        }
        flops_per_layer = 4.0 * 40 * (num_q128 * 128) * (topk * 64) * 128
        best_ms = 1e9
        for v_id, v_name in variant_names.items():
            # Cosine parity check on 8 q_blks
            ofp4_s, osf_s = vsqa_mod.vsqa_v7_sla_128x64_quant_nvfp4_variant(
                q_fp4[:, :8].contiguous(), q_sf[:, :8].contiguous(),
                k_fp4, k_sf, v_fp4, v_sf, v_mean, topk_idx[:, :8].contiguous(), sm_scale, 1.5, v_id
            )
            yv = torch._scaled_mm(ofp4_s, w_fp4.T, scale_a=osf_s, scale_b=w_sf, out_dtype=torch.bfloat16).float()
            cos_v = float(F.cosine_similarity(y_ref_v.flatten(), yv.flatten(), dim=0))

            # Full 720p timing (3 warmup + 10 timed iters)
            for _ in range(3):
                _ = vsqa_mod.vsqa_v7_sla_128x64_quant_nvfp4_variant(
                    q_fp4, q_sf, k_fp4, k_sf, v_fp4, v_sf, v_mean, topk_idx, sm_scale, 1.5, v_id
                )
            torch.cuda.synchronize()
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(10):
                _ = vsqa_mod.vsqa_v7_sla_128x64_quant_nvfp4_variant(
                    q_fp4, q_sf, k_fp4, k_sf, v_fp4, v_sf, v_mean, topk_idx, sm_scale, 1.5, v_id
                )
            ev1.record()
            torch.cuda.synchronize()
            ms_layer = ev0.elapsed_time(ev1) / 10.0
            tflops = (flops_per_layer / (ms_layer * 1e-3)) / 1e12
            vsqa_race[f"v{v_id}_{v_name}"] = {
                "ms_layer": round(ms_layer, 3),
                "ms_120layers": round(ms_layer * 120.0, 1),
                "tflops": round(tflops, 1),
                "mm_cos": round(cos_v, 6),
            }
            print(f"[VSQA RACE] v{v_id} {v_name:14s}: {ms_layer:.3f} ms/layer ({ms_layer*120:.1f} ms/3step) | {tflops:.1f} TFLOPS | cos={cos_v:.6f}")
            if cos_v >= 0.9985 and ms_layer < best_ms:
                best_ms = ms_layer
                best_variant = v_id

        print(f"[VSQA WINNER] variant={best_variant} ({variant_names[best_variant]}), {best_ms:.3f} ms/layer")
        del w_bf16, w_fp4, w_sf, q_bias, q_norm, cq_raw, q_ref, k_full, v_full, ca_h
        del ca_fp4_ref, ca_sf_ref, ca_fp4_new, ca_sf_new, cy_ref, cy_new
        del q_fp4, q_sf, k_fp4, k_sf, v_fp4, v_sf, v_mean, topk_idx, o_ref_h, o_ref_fp4, o_ref_sf, y_ref_v, ofp4_s, osf_s, yv
        torch.cuda.empty_cache()

    from engine.lightwan22_engine import OpenVSQAVideoEngine

    engine = OpenVSQAVideoEngine(vsqa_mod, dit_ops_mod)
    prompt = (
        "A cinematic tracking shot of a neon-lit cyberpunk street in Tokyo during gentle rain, "
        "reflections shimmering on wet asphalt, a futuristic tram gliding past glowing shopfronts, "
        "photorealistic 35mm film."
    )

    # Warmup 720p eager (cuBLASLt + cuDNN benchmark autotune)
    t_warm = time.perf_counter()
    engine.generate("warmup", resolution="720p", num_steps=3, sparsity=0.90, seed=1, vsqa_variant=best_variant)
    print(f"720p warmup finished in {time.perf_counter() - t_warm:.2f}s")

    # 1. Steady-state unprofiled 720p 3-step (2 runs) with winning VSQA v7 variant
    frames_3s, m_720_3s = engine.generate(
        prompt, resolution="720p", num_steps=3, sparsity=0.90, seed=42, vsqa_variant=best_variant
    )
    frames_3s_2, m_720_3s_2 = engine.generate(
        prompt, resolution="720p", num_steps=3, sparsity=0.90, seed=42, vsqa_variant=best_variant
    )

    # 2. Steady-state unprofiled 720p 4-step
    frames_4s, m_720_4s = engine.generate(
        prompt, resolution="720p", num_steps=4, sparsity=0.90, seed=42, vsqa_variant=best_variant
    )

    # 3. Detailed stage breakdown at 720p 3-step
    _, m_prof = engine.generate(
        prompt, resolution="720p", num_steps=3, sparsity=0.90, seed=42, profile_stages=True, vsqa_variant=best_variant
    )

    ref_dir = "/cache/exp720_ref"
    os.makedirs(ref_dir, exist_ok=True)
    quality = {"selected_vsqa_variant": best_variant}
    if save_ref:
        np.save(os.path.join(ref_dir, "v6_720p_3s_mid.npy"), frames_3s_2[::15])
        np.save(os.path.join(ref_dir, "v6_720p_4s_mid.npy"), frames_4s[::15])
        vol.commit()
        quality["saved_ref"] = True

    if check_ref:
        for tag, arr, fname in [
            ("720p_3s", frames_3s_2[::15], "v6_720p_3s_mid.npy"),
            ("720p_4s", frames_4s[::15], "v6_720p_4s_mid.npy"),
        ]:
            rp = os.path.join(ref_dir, fname)
            if os.path.exists(rp):
                ref = np.load(rp).astype(np.float32)
                cur = arr.astype(np.float32)
                mse = float(np.mean((ref - cur) ** 2))
                psnr = 99.0 if mse < 1e-9 else float(10.0 * np.log10((255.0 ** 2) / mse))
                max_diff = float(np.max(np.abs(ref - cur)))
                quality[tag] = {
                    "psnr_db": round(psnr, 2),
                    "max_abs_diff": round(max_diff, 1),
                    "ref_mean_std": [round(float(ref.mean()), 1), round(float(ref.std()), 1)],
                    "cur_mean_std": [round(float(cur.mean()), 1), round(float(cur.std()), 1)],
                }
        # Save side-by-side middle frame PNG (ref vs exp) for visual verification!
        from PIL import Image
        ref3 = np.load(os.path.join(ref_dir, "v6_720p_3s_mid.npy"))[2]
        cur3 = frames_3s_2[::15][2]
        ref4 = np.load(os.path.join(ref_dir, "v6_720p_4s_mid.npy"))[2]
        cur4 = frames_4s[::15][2]
        top = np.concatenate([ref3, cur3], axis=1)
        bot = np.concatenate([ref4, cur4], axis=1)
        sheet = np.concatenate([top, bot], axis=0)
        Image.fromarray(sheet).resize((1280, 768)).save(os.path.join(ref_dir, "compare_v6_vs_exp.png"))

    out = {
        "gpu": torch.cuda.get_device_name(0),
        "vsqa_v7_race_720p": vsqa_race,
        "selected_vsqa_variant": best_variant,
        "720p_3step_run1": m_720_3s,
        "720p_3step_run2": m_720_3s_2,
        "720p_4step": m_720_4s,
        "720p_3step_profile_ms": m_prof["stage_breakdown_ms"],
        "quality_vs_v6_ref": quality,
    }
    if run_480p:
        engine.generate("warmup", resolution="480p", num_steps=3, sparsity=0.90, seed=1, vsqa_variant=best_variant)
        _, m_480_4s = engine.generate(prompt, resolution="480p", num_steps=4, sparsity=0.90, seed=42, vsqa_variant=best_variant)
        _, m_480_3s = engine.generate(prompt, resolution="480p", num_steps=3, sparsity=0.90, seed=42, vsqa_variant=best_variant)
        out["480p_4step"] = m_480_4s
        out["480p_3step"] = m_480_3s

    vol.commit()
    print("\n=== EXP 720p BENCHMARK SUMMARY ===")
    print(json.dumps(out, indent=2))
    return out


@app.function(
    image=image,
    gpu="RTX-PRO-6000",
    timeout=300,
    volumes={"/cache": vol},
)
def run_unit_tests():
    import math
    import os
    import sys
    import torch
    import torch.nn.functional as F
    from torch.utils.cpp_extension import load

    sys.path.insert(0, "/app")
    build_root = "/cache/compiled_sm120_exp720"
    vsqa_mod = load(
        name="open_vsqa_exp720",
        sources=[os.path.join(build_root, "open_vsqa_exp720", "open_vsqa_exp720.cu")],
        extra_cuda_cflags=["-O3", "-arch=sm_120a", "--use_fast_math"],
        build_directory=os.path.join(build_root, "open_vsqa_exp720"),
        verbose=False,
    )
    dit_ops_mod = load(
        name="dit_ops_exp720",
        sources=[os.path.join(build_root, "dit_ops_exp720", "dit_ops_exp720.cu")],
        extra_cuda_cflags=["-O3", "-arch=sm_120a", "--use_fast_math"],
        build_directory=os.path.join(build_root, "dit_ops_exp720"),
        verbose=False,
    )

    torch.manual_seed(0)
    N = 1024

    # Test 1: fused_residual_adaln_quant_nvfp4 vs separate residual + adaln_quant
    x1 = torch.randn(N, 5120, device="cuda", dtype=torch.bfloat16)
    x2 = x1.clone()
    y = torch.randn(N, 5120, device="cuda", dtype=torch.bfloat16)
    yb = torch.randn(5120, device="cuda", dtype=torch.bfloat16)
    yg = torch.randn(5120, device="cuda", dtype=torch.bfloat16)
    nsh = torch.randn(5120, device="cuda", dtype=torch.bfloat16)
    nsc = torch.randn(5120, device="cuda", dtype=torch.bfloat16)
    dit_ops_mod.fused_alpha_bias_gate_residual(x1, y, yb, yg, 0.37)
    fp4_ref, sf_ref = dit_ops_mod.fused_adaln_quant_nvfp4(x1, nsh, nsc, 1e-6, 1.5, True)
    fp4_new, sf_new = dit_ops_mod.fused_residual_adaln_quant_nvfp4(x2, y, yb, yg, 0.37, nsh, nsc, 1e-6, 1.5, True)
    print(
        "[TEST 1 residual+adaln] x_eq=", torch.equal(x1, x2),
        "fp4_match%=", float((fp4_ref.view(torch.uint8) == fp4_new.view(torch.uint8)).float().mean() * 100),
        "sf_match%=", float((sf_ref.view(torch.uint8) == sf_new.view(torch.uint8)).float().mean() * 100),
    )

    # Test 2: vsqa_v6_sla_128x64_quant_nvfp4 vs vsqa_v6_sla_128x64 + fused_head_transpose_quant_nvfp4
    num_q128, num_k64, topk = N // 128, N // 64, 4
    q_fp4 = torch.randint(0, 256, (40, num_q128, 128, 64), device="cuda", dtype=torch.uint8)
    q_sf  = torch.randint(16, 80, (40, num_q128, 128, 8), device="cuda", dtype=torch.uint8)
    k_fp4 = torch.randint(0, 256, (40, num_k64, 64, 64), device="cuda", dtype=torch.uint8)
    k_sf  = torch.randint(16, 80, (40, num_k64, 64, 8), device="cuda", dtype=torch.uint8)
    v_fp4 = torch.randint(0, 256, (40, num_k64, 128, 32), device="cuda", dtype=torch.uint8)
    v_sf  = torch.randint(16, 80, (40, num_k64, 128, 4), device="cuda", dtype=torch.uint8)
    v_mean = torch.randn(40, 128, device="cuda", dtype=torch.bfloat16) * 0.2
    topk_idx = torch.randint(0, num_k64, (40, num_q128, topk), device="cuda", dtype=torch.int32)
    o_heads = vsqa_mod.vsqa_v6_sla_128x64(q_fp4, q_sf, k_fp4, k_sf, v_fp4, v_sf, v_mean, topk_idx, 128.0 ** -0.5)
    o_fp4_ref, o_sf_ref = dit_ops_mod.fused_head_transpose_quant_nvfp4(o_heads, 1.5)
    o_fp4_new, o_sf_new = vsqa_mod.vsqa_v6_sla_128x64_quant_nvfp4(
        q_fp4, q_sf, k_fp4, k_sf, v_fp4, v_sf, v_mean, topk_idx, 128.0 ** -0.5, 1.5
    )
    # Also test via _scaled_mm against an identity-like random NVFP4 matrix!
    w_bf16 = torch.randn(5120, 5120, device="cuda", dtype=torch.bfloat16) * 0.02
    w_fp4, w_sf = dit_ops_mod.quant_bf16_to_nvfp4_swizzled(w_bf16, None, 1.0, 1.0, False)
    y_ref = torch._scaled_mm(o_fp4_ref, w_fp4.T, scale_a=o_sf_ref, scale_b=w_sf, out_dtype=torch.bfloat16).float()
    y_new = torch._scaled_mm(o_fp4_new, w_fp4.T, scale_a=o_sf_new, scale_b=w_sf, out_dtype=torch.bfloat16).float()
    cos2 = float(F.cosine_similarity(y_ref.flatten(), y_new.flatten(), dim=0))
    print(
        "[TEST 2 vsqa_quant] fp4_match%=", float((o_fp4_ref.view(torch.uint8) == o_fp4_new.view(torch.uint8)).float().mean() * 100),
        "sf_match%=", float((o_sf_ref.view(torch.uint8) == o_sf_new.view(torch.uint8)).float().mean() * 100),
        "mm_cos=", round(cos2, 6),
    )

    # Test 3: fused_cross_attn_padfold_quant_nvfp4 (_dev) for BOTH L_pad=64 (SINGLE_KTILE) & L_pad=128 (multi-tile)!
    for seq_len in (36, 80):
        q_ca = torch.randn(N, 5120, device="cuda", dtype=torch.bfloat16)
        k_full = torch.randn(1, 40, 512, 128, device="cuda", dtype=torch.bfloat16)
        v_full = torch.randn(1, 40, 512, 128, device="cuda", dtype=torch.bfloat16)
        k_full[:, :, seq_len:, :] = k_full[:, :, seq_len:seq_len + 1, :]
        v_full[:, :, seq_len:, :] = v_full[:, :, seq_len:seq_len + 1, :]

        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
            ca_h = F.scaled_dot_product_attention(q_ca.view(1, N, 40, 128).transpose(1, 2), k_full, v_full)
        ca_flat = ca_h.transpose(1, 2).contiguous().view(N, 5120)
        ca_fp4_ref, ca_sf_ref = dit_ops_mod.quant_bf16_to_nvfp4_swizzled(ca_flat, None, 1.0, 1.5, False)

        L_eff = seq_len + 1
        L_pad = 64 if L_eff <= 64 else 128
        k_pad = torch.zeros(40, L_pad, 128, device="cuda", dtype=torch.bfloat16)
        v_pad = torch.zeros(40, L_pad, 128, device="cuda", dtype=torch.bfloat16)
        k_pad[:, :L_eff, :] = k_full[0, :, :L_eff, :]
        v_pad[:, :L_eff, :] = v_full[0, :, :L_eff, :]
        v_t_pad = v_pad.transpose(1, 2).contiguous()
        pad_meta = torch.tensor([L_eff, seq_len], device="cuda", dtype=torch.int32)
        pad_log = torch.tensor([math.log(512 - seq_len)], device="cuda", dtype=torch.float32)
        ca_fp4_new, ca_sf_new = dit_ops_mod.fused_cross_attn_padfold_quant_nvfp4_dev(
            q_ca, k_pad, v_t_pad, pad_meta, pad_log, 128.0 ** -0.5, 1.5
        )
        cy_ref = torch._scaled_mm(ca_fp4_ref, w_fp4.T, scale_a=ca_sf_ref, scale_b=w_sf, out_dtype=torch.bfloat16).float()
        cy_new = torch._scaled_mm(ca_fp4_new, w_fp4.T, scale_a=ca_sf_new, scale_b=w_sf, out_dtype=torch.bfloat16).float()
        cos3 = float(F.cosine_similarity(cy_ref.flatten(), cy_new.flatten(), dim=0))
        print(
            f"[TEST 3 cross_attn_padfold seq_len={seq_len} L_pad={L_pad}]",
            "fp4_match%=", round(float((ca_fp4_ref.view(torch.uint8) == ca_fp4_new.view(torch.uint8)).float().mean() * 100), 2),
            "sf_match%=", round(float((ca_sf_ref.view(torch.uint8) == ca_sf_new.view(torch.uint8)).float().mean() * 100), 2),
            "mm_cos=", round(cos3, 6),
            "ref_std=", round(float(cy_ref.std()), 4), "new_std=", round(float(cy_new.std()), 4),
        )


@app.function(
    image=image,
    gpu="RTX-PRO-6000",
    timeout=900,
    volumes={"/cache": vol},
)
def run_fairness_verify():
    import json
    import os
    import sys
    import time
    import numpy as np
    import torch
    from torch.utils.cpp_extension import load

    sys.path.insert(0, "/app")
    build_root = "/cache/compiled_sm120_exp720"
    os.makedirs(build_root, exist_ok=True)

    def load_ext(name: str, src_path: str):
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

    t0 = time.perf_counter()
    vsqa_mod = load_ext("open_vsqa_exp720", "/app/kernels/vsqa_sm120.cu")
    dit_ops_mod = load_ext("dit_ops_exp720", "/app/kernels/dit_ops_sm120.cu")
    print(f"Loaded/compiled extensions in {time.perf_counter() - t0:.2f}s")
    vol.commit()

    from engine.lightwan22_engine import OpenVSQAVideoEngine
    from engine.turbodiffusion_engine import TurboDiffusion14BEngine, warmup_sla_triton_kernels

    engine = OpenVSQAVideoEngine(vsqa_mod, dit_ops_mod)
    turbo = TurboDiffusion14BEngine(engine)

    prompt = (
        "A cinematic tracking shot of a neon-lit cyberpunk street in Tokyo during gentle rain, "
        "reflections shimmering on wet asphalt, a futuristic tram gliding past glowing shopfronts, "
        "photorealistic 35mm film."
    )

    # 1. Pre-warm Triton SLA kernels ONCE (as in startup / prepare_turbo)
    t_jit = warmup_sla_triton_kernels("cuda")
    print(f"Pre-warmed all Triton SLA (480p+720p, 90%+85%) in {t_jit:.2f}s")

    # Warmup Open-VSQA v7 at 480p
    engine.generate("warmup", resolution="480p", num_steps=3, seed=1)

    # 2. Fair BF16 Block-Sparse SLA (native Triton _sla_attn_fwd, ZERO torch.gather!): Run 1 vs Run 2
    f_v7_480, m_v7_480 = engine.generate(prompt, resolution="480p", num_steps=4, sparsity=0.90, seed=42, attn_mode="vsqa")
    f_sp_480_1, m_sp_480_1 = engine.generate(prompt, resolution="480p", num_steps=4, sparsity=0.90, seed=42, attn_mode="sparse_bf16")
    f_sp_480_2, m_sp_480_2 = engine.generate(prompt, resolution="480p", num_steps=4, sparsity=0.90, seed=42, attn_mode="sparse_bf16")

    # 720p 3-step comparison: Open-VSQA v7 vs Fair Triton BF16 Block-Sparse SLA
    f_v7_720, m_v7_720 = engine.generate(prompt, resolution="720p", num_steps=3, sparsity=0.90, seed=42, attn_mode="vsqa")
    f_sp_720, m_sp_720 = engine.generate(prompt, resolution="720p", num_steps=3, sparsity=0.90, seed=42, attn_mode="sparse_bf16")

    # 3. TurboDiffusion-14B: load weights + pre-warmed Triton, verify Run 1 == Run 2 (ZERO JIT penalty!)
    turbo.ensure_loaded()
    f_tb_480_1, m_tb_480_1 = turbo.generate(prompt, resolution="480p", num_steps=4, sparsity=0.90, seed=42)
    f_tb_480_2, m_tb_480_2 = turbo.generate(prompt, resolution="480p", num_steps=4, sparsity=0.90, seed=42)
    _, m_tb_720_3 = turbo.generate(prompt, resolution="720p", num_steps=3, sparsity=0.90, seed=42)

    # Save visual check (v7 vs Triton sparse_bf16 at 480p & 720p)
    from PIL import Image
    ref_dir = "/cache/exp720_ref"
    os.makedirs(ref_dir, exist_ok=True)
    sheet_480 = np.concatenate([f_v7_480[30], f_sp_480_2[30]], axis=1)
    Image.fromarray(sheet_480).save(os.path.join(ref_dir, "fair_v7_vs_triton_sparse_bf16_480p.png"))
    sheet_720 = np.concatenate([f_v7_720[38], f_sp_720[38]], axis=1)
    Image.fromarray(sheet_720).resize((1280, 384)).save(os.path.join(ref_dir, "fair_v7_vs_triton_sparse_bf16_720p.png"))
    vol.commit()

    out = {
        "gpu": torch.cuda.get_device_name(0),
        "triton_prewarm_s": round(t_jit, 2),
        "480p_4step_vsqa_v7": m_v7_480,
        "480p_4step_sparse_bf16_triton_run1": m_sp_480_1,
        "480p_4step_sparse_bf16_triton_run2": m_sp_480_2,
        "720p_3step_vsqa_v7": m_v7_720,
        "720p_3step_sparse_bf16_triton": m_sp_720,
        "480p_4step_turbo_run1": m_tb_480_1,
        "480p_4step_turbo_run2": m_tb_480_2,
        "720p_3step_turbo": m_tb_720_3,
        "sparse_bf16_480p_mean_std": [round(float(f_sp_480_2.mean()), 1), round(float(f_sp_480_2.std()), 1)],
        "v7_480p_mean_std": [round(float(f_v7_480.mean()), 1), round(float(f_v7_480.std()), 1)],
        "sparse_bf16_720p_mean_std": [round(float(f_sp_720.mean()), 1), round(float(f_sp_720.std()), 1)],
        "v7_720p_mean_std": [round(float(f_v7_720.mean()), 1), round(float(f_v7_720.std()), 1)],
    }
    print("\n=== FAIRNESS VERIFICATION SUMMARY ===")
    print(json.dumps(out, indent=2))
    return out


@app.local_entrypoint()
def main(save_ref: bool = False, check_ref: bool = False, run_480p: bool = False, use_v5_cache: bool = False, unit_test: bool = False, test_fairness: bool = False):
    if test_fairness:
        run_fairness_verify.remote()
        return
    if unit_test:
        run_unit_tests.remote()
        return
    run_exp_benchmark.remote(save_ref=save_ref, check_ref=check_ref, run_480p=run_480p, use_v5_cache=use_v5_cache)
