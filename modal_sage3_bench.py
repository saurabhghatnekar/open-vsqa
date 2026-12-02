"""
Track B — Official Blackwell FP4 Head-to-Head Baseline Benchmark on Modal (1x RTX-PRO-6000 sm_120a):
Compares on identical physical Blackwell silicon:
  1. Open-VSQA v7 (v5 Per-64 P & v0 Per-16 P, fused SWIZZLE_32_4_4 epilogue) at 0% (dense) & 90% sparse
     — reporting BOTH fused-pipeline kernel latency AND standalone BF16-in/BF16-out (Smooth-K/V + Quant + Attn) latency!
  2. Official SageAttention3 (`thu-ml/SageAttention/sageattention3_blackwell` — Blackwell microscaling FP4!)
  3. Fair Native Triton 3.9 BF16 Block-Sparse SLA (`_sla_attn_fwd`, 90% sparse)
  4. PyTorch Dense FlashAttention-2 / cuDNN SDPA (BF16)
Plus:
  - Numerical accuracy vs FP32 exact SDPA (Gaussian & Wan2.2-like DC-offset K/V outliers)
  - Full End-to-End 14B DiT (`LightWan2.2-A14B`) benchmark at 480p 4-step & 720p 3-step plugging
    official SageAttention3 directly into the identical 14B FP8-UMT5 / NVFP4-DiT / TAEHV engine!
"""

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
import modal

app = modal.App("open-vsqa-sage3-bench")
vol = modal.Volume.from_name("stream-renders-itself-cache", create_if_missing=True)
ROOT = Path(__file__).parent

# Matched CUDA 12.8 toolkit + PyTorch cu128 runtime (required for official SageAttention3 CUTLASS cluster launch!)
image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12"
    )
    .apt_install("git", "ninja-build", "build-essential", "ffmpeg")
    .pip_install(
        "torch",
        index_url="https://download.pytorch.org/whl/cu128",
    )
    .pip_install(
        "numpy",
        "diffusers>=0.33.0",
        "transformers>=4.49.0",
        "accelerate",
        "peft",
        "safetensors",
        "sentencepiece",
        "ftfy",
        "imageio[ffmpeg]",
        "pillow",
        "einops",
        "packaging",
    )
    .add_local_file(ROOT / "kernels" / "vsqa_sm120.cu", "/app/kernels/vsqa_sm120.cu")
    .add_local_file(ROOT / "kernels" / "dit_ops_sm120.cu", "/app/kernels/dit_ops_sm120.cu")
    .add_local_file(ROOT / "engine" / "lightwan22_engine.py", "/app/engine/lightwan22_engine.py")
    .add_local_file(ROOT / "engine" / "turbodiffusion_engine.py", "/app/engine/turbodiffusion_engine.py")
)


def _bench_ms(fn, warmup: int = 3, iters: int = 10) -> float:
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
    timeout=2400,
    volumes={"/cache": vol},
)
def run_sage3_head_to_head():
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.cpp_extension import load

    sys.path.insert(0, "/app")
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} ({props.multi_processor_count} SMs, CC {props.major}.{props.minor}) | Torch {torch.__version__} | CUDA {torch.version.cuda}", flush=True)

    # 1. Load Open-VSQA v7 extensions (isolated cu128 build cache so live cu132 app cache stays untouched!)
    build_root = "/cache/compiled_sm120_cu128"
    def _load(name: str, src_path: str):
        bdir = os.path.join(build_root, name)
        os.makedirs(bdir, exist_ok=True)
        cu_dst = os.path.join(bdir, f"{name}.cu")
        src = open(src_path).read()
        if not os.path.exists(cu_dst) or open(cu_dst).read() != src:
            with open(cu_dst, "w") as f:
                f.write(src)
        return load(
            name=name, sources=[cu_dst],
            extra_cuda_cflags=["-O3", "-arch=sm_120a", "--use_fast_math"],
            build_directory=bdir, verbose=False,
        )

    vsqa_mod = _load("open_vsqa_cu128", "/app/kernels/vsqa_sm120.cu")
    dit_ops_mod = _load("dit_ops_cu128", "/app/kernels/dit_ops_sm120.cu")
    vol.commit()

    # 2. Clone & build official thu-ml/SageAttention sageattention3_blackwell (cached to /cache/sage3_wheels_py312_cu128!)
    sage3_status = "not_installed"
    sage3_fn = None
    sage_repo = "/tmp/SageAttention"
    wheel_cache = "/cache/sage3_wheels_py312_cu128"
    os.makedirs(wheel_cache, exist_ok=True)
    cached_whls = [f for f in os.listdir(wheel_cache) if f.endswith(".whl")]

    # Fix Modal Python 3.12 sysconfig hardcoding clang++ for C++ extension linking
    for src_bin, dst_bin in [("/usr/bin/g++", "/usr/local/bin/clang++"), ("/usr/bin/gcc", "/usr/local/bin/clang")]:
        if os.path.exists(src_bin) and not os.path.exists(dst_bin):
            os.symlink(src_bin, dst_bin)

    env = os.environ.copy()
    env["CUDA_HOME"] = "/usr/local/cuda"
    env["TORCH_CUDA_ARCH_LIST"] = "12.0a"
    env["MAX_JOBS"] = "8"
    env["CC"] = "gcc"
    env["CXX"] = "g++"
    env["LDSHARED"] = "g++ -pthread -shared"
    env["LDCXXSHARED"] = "g++ -pthread -shared"

    if cached_whls:
        print(f"Installing cached SageAttention3 wheel: {cached_whls[0]}", flush=True)
        r = subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", os.path.join(wheel_cache, cached_whls[0])], capture_output=True, text=True)
        print(r.stdout[-400:], r.stderr[-400:], flush=True)
    else:
        print("Cloning thu-ml/SageAttention and building sageattention3_blackwell for sm_120a...", flush=True)
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/thu-ml/SageAttention.git", sage_repo], check=True)
        s3_dir = os.path.join(sage_repo, "sageattention3_blackwell")
        if os.path.exists(s3_dir):
            for cfg in ["setup.py", "pyproject.toml"]:
                p = os.path.join(s3_dir, cfg)
                if os.path.exists(p):
                    txt = open(p).read()
                    if ">=3.13" in txt:
                        txt = txt.replace(">=3.13", ">=3.12")
                        print(f"Relaxed python_requires >=3.13 -> >=3.12 in {cfg}", flush=True)
                    if cfg == "setup.py":
                        patch = (
                            "import torch.utils.cpp_extension as _ce\n"
                            "_ce._check_cuda_version = lambda *a, **k: None\n"
                        )
                        if "_check_cuda_version" not in txt:
                            txt = patch + txt
                            print("Patched setup.py to allow nvcc 12.8 with PyTorch cu132", flush=True)
                    open(p, "w").write(txt)
            t0 = time.perf_counter()
            r = subprocess.run(
                [sys.executable, "-m", "pip", "wheel", "--no-build-isolation", "--no-deps", "-w", wheel_cache, "."],
                cwd=s3_dir, env=env, capture_output=True, text=True,
            )
            print(f"SageAttention3 wheel build exited {r.returncode} in {time.perf_counter()-t0:.1f}s", flush=True)
            if r.returncode != 0:
                print("STDERR tail:\n", r.stderr[-2500:], flush=True)
                print("STDOUT tail:\n", r.stdout[-1500:], flush=True)
            else:
                whls = [f for f in os.listdir(wheel_cache) if f.endswith(".whl")]
                if whls:
                    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", os.path.join(wheel_cache, whls[0])], check=True)
                    vol.commit()

    try:
        from sageattn3 import sageattn3_blackwell
        qt = torch.randn((1, 4, 256, 128), dtype=torch.bfloat16, device="cuda")
        ot = sageattn3_blackwell(qt, qt, qt, is_causal=False)
        torch.cuda.synchronize()
        sage3_fn = sageattn3_blackwell
        sage3_status = f"installed_ok (smoke shape={list(ot.shape)}, dtype={ot.dtype})"
        del qt, ot
    except Exception as e:
        sage3_fn = None
        sage3_status = f"failed: {e}"
    print(f"SageAttention3 status: {sage3_status}", flush=True)

    # Helper: Standalone BF16-in -> BF16-out Open-VSQA (Smooth-K/V + NVFP4 Quant + Attention)
    def run_vsqa_standalone_bf16(q_bf, k_bf, v_bf, topk_idx, sm_scale, smooth=True):
        # q_bf, k_bf, v_bf: [1, H, N, 128] bf16
        _, H_, N_, D_ = q_bf.shape
        nk64 = N_ // 64
        q_c = q_bf[0].view(H_, nk64, 64, D_).contiguous()
        if smooth:
            k_c = (k_bf[0] - k_bf[0].mean(dim=1, keepdim=True)).view(H_, nk64, 64, D_).contiguous()
            v_mean = v_bf[0].mean(dim=1).contiguous()  # [H, 128]
            v_c = (v_bf[0] - v_mean.unsqueeze(1)).view(H_, nk64, 64, D_).contiguous()
        else:
            k_c = k_bf[0].view(H_, nk64, 64, D_).contiguous()
            v_mean = None
            v_c = v_bf[0].view(H_, nk64, 64, D_).contiguous()
        q_fp4, q_sf, _, k_fp4, k_sf, _ = vsqa_mod.fused_pool_quant_qk_pair(q_c, k_c)
        v_fp4, v_sf = vsqa_mod.quant_transpose_v_nvfp4(v_c)
        out = vsqa_mod.vsqa_v6_sla_128x64(
            q_fp4, q_sf, k_fp4, k_sf, v_fp4.squeeze(2), v_sf.squeeze(2), v_mean, topk_idx, sm_scale
        )
        return out.view(1, H_, N_, D_)

    # 3. Head-to-Head Microbenchmarks across key DiT geometries
    from engine.turbodiffusion_engine import _sla_attn_fwd, warmup_sla_triton_kernels
    warmup_sla_triton_kernels("cuda")

    cases = [
        ("Wan2.2-14B_720p_dense",  40, 76800, 0.00),
        ("Wan2.2-14B_720p_sp90",   40, 76800, 0.90),
        ("Wan2.2-14B_480p_dense",  40, 25088, 0.00),
        ("Wan2.2-14B_480p_sp90",   40, 25088, 0.90),
        ("Wan2.1-1.3B_480p_sp90",  12, 25088, 0.90),
        ("HunyuanVideo_720p_sp90", 24, 76800, 0.90),
        ("FLUX_4K_32K_sp90",       24, 32768, 0.90),
    ]
    d = 128
    sm_scale = 1.0 / math.sqrt(d)
    micro_rows = []
    print("\n=== Microbenchmarks (RTX PRO 6000 sm_120a) ===", flush=True)
    for label, H, N, sp in cases:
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
        if sp == 0.0:
            topk_idx = torch.arange(num_k64, dtype=torch.int32, device="cuda").view(1, 1, num_k64).expand(H, num_q128, num_k64).contiguous()
        else:
            topk_idx = torch.randint(0, num_k64, (H, num_q128, topk_k64), dtype=torch.int32, device="cuda")

        ms_v5 = _bench_ms(lambda: vsqa_mod.vsqa_v7_sla_128x64_quant_nvfp4_variant(
            q_fp4, q_sf, k_fp4, k_sf, v_fp4, v_sf, v_mean, topk_idx, sm_scale, 1.0, 5
        ), warmup=3, iters=10)
        ms_v0 = _bench_ms(lambda: vsqa_mod.vsqa_v7_sla_128x64_quant_nvfp4_variant(
            q_fp4, q_sf, k_fp4, k_sf, v_fp4, v_sf, v_mean, topk_idx, sm_scale, 1.0, 0
        ), warmup=3, iters=10)
        ms_v6_bf16 = _bench_ms(lambda: vsqa_mod.vsqa_v6_sla_128x64(
            q_fp4, q_sf, k_fp4, k_sf, v_fp4, v_sf, v_mean, topk_idx, sm_scale
        ), warmup=3, iters=10)
        del q_fp4, q_sf, k_fp4, k_sf, v_fp4, v_sf, v_mean
        torch.cuda.empty_cache()

        q_bf = torch.randn((1, H, N, d), dtype=torch.bfloat16, device="cuda")
        k_bf = torch.randn((1, H, N, d), dtype=torch.bfloat16, device="cuda")
        v_bf = torch.randn((1, H, N, d), dtype=torch.bfloat16, device="cuda")

        ms_vsqa_standalone = _bench_ms(
            lambda: run_vsqa_standalone_bf16(q_bf, k_bf, v_bf, topk_idx, sm_scale, smooth=True),
            warmup=2, iters=8,
        )

        lut = topk_idx.unsqueeze(0).contiguous()
        o_tr = torch.empty_like(q_bf)
        ms_triton = _bench_ms(lambda: _sla_attn_fwd[(num_q128, H)](
            q_bf, k_bf, v_bf, sm_scale, topk_k64, lut, o_tr,
            L=N, M_BLOCKS=num_q128, D=d, BLOCK_M=128, BLOCK_N=64,
            num_warps=8, num_stages=3,
        ), warmup=3, iters=8)
        ms_fa2 = _bench_ms(lambda: F.scaled_dot_product_attention(q_bf, k_bf, v_bf), warmup=2, iters=5)

        ms_s3 = None
        if sage3_fn is not None:
            try:
                ms_s3 = _bench_ms(lambda: sage3_fn(q_bf, k_bf, v_bf, is_causal=False), warmup=3, iters=8)
            except Exception as e:
                print(f"  [sage3 err on {label}]: {e}", flush=True)

        row = {
            "label": label, "H": H, "N": N, "sparsity": sp,
            "vsqa_v5_fused_ms": round(ms_v5, 3), "vsqa_v5_fused_tflops": round(flops_sp / (ms_v5 * 1e9), 1),
            "vsqa_v0_fused_ms": round(ms_v0, 3), "vsqa_v0_fused_tflops": round(flops_sp / (ms_v0 * 1e9), 1),
            "vsqa_v6_bf16_kern_ms": round(ms_v6_bf16, 3),
            "vsqa_standalone_bf16_ms": round(ms_vsqa_standalone, 3),
            "vsqa_standalone_tflops": round(flops_sp / (ms_vsqa_standalone * 1e9), 1),
            "triton_sla_ms": round(ms_triton, 3), "triton_sla_tflops": round(flops_sp / (ms_triton * 1e9), 1),
            "sage3_dense_fp4_ms": round(ms_s3, 3) if ms_s3 else None,
            "sage3_dense_fp4_tflops": round(flops_dn / (ms_s3 * 1e9), 1) if ms_s3 else None,
            "dense_fa2_ms": round(ms_fa2, 3), "dense_fa2_tflops": round(flops_dn / (ms_fa2 * 1e9), 1),
            "v5_vs_sage3_dense_speedup": round(ms_s3 / ms_v5, 2) if ms_s3 else None,
            "standalone_vs_sage3_speedup": round(ms_s3 / ms_vsqa_standalone, 2) if ms_s3 else None,
            "v5_vs_triton_sla_speedup": round(ms_triton / ms_v5, 2),
            "v5_vs_fa2_speedup": round(ms_fa2 / ms_v5, 2),
        }
        micro_rows.append(row)
        print(
            f"  [{label:23s}] v5_fused={row['vsqa_v5_fused_ms']:7.3f}ms ({row['vsqa_v5_fused_tflops']:5.1f}T) | "
            f"vsqa_bf16_e2e={row['vsqa_standalone_bf16_ms']:7.3f}ms | "
            f"Sage3_FP4(dense)={row['sage3_dense_fp4_ms']}ms ({row['sage3_dense_fp4_tflops']}T, v5={row['v5_vs_sage3_dense_speedup']}x, e2e={row['standalone_vs_sage3_speedup']}x) | "
            f"TritonSLA={row['triton_sla_ms']:7.3f}ms | FA2={row['dense_fa2_ms']:7.3f}ms",
            flush=True,
        )
        del topk_idx, q_bf, k_bf, v_bf, lut, o_tr
        torch.cuda.empty_cache()

    # 4. Numerical accuracy check: Dense Open-VSQA (Smooth-K/V vs No-Smooth) vs Official SageAttention3 vs FP32 exact SDPA
    print("\n=== Numerical Accuracy Check vs FP32 Exact SDPA (N=4096, H=8, d=128) ===", flush=True)
    H_a, N_a = 8, 4096
    nk64_a = N_a // 64
    nq128_a = N_a // 128
    dense_idx_a = torch.arange(nk64_a, dtype=torch.int32, device="cuda").view(1, 1, nk64_a).expand(H_a, nq128_a, nk64_a).contiguous()
    acc = {}
    for regime in ["gaussian_zero_mean", "wan22_dc_offset_outliers"]:
        torch.manual_seed(42)
        q_a = torch.randn((1, H_a, N_a, d), dtype=torch.bfloat16, device="cuda") * 1.2
        if regime == "gaussian_zero_mean":
            k_a = torch.randn((1, H_a, N_a, d), dtype=torch.bfloat16, device="cuda") * 1.0
            v_a = torch.randn((1, H_a, N_a, d), dtype=torch.bfloat16, device="cuda") * 1.0
        else:
            k_dc = torch.randn((1, H_a, 1, d), dtype=torch.bfloat16, device="cuda") * 12.0
            v_dc = torch.randn((1, H_a, 1, d), dtype=torch.bfloat16, device="cuda") * 8.0
            k_a = torch.randn((1, H_a, N_a, d), dtype=torch.bfloat16, device="cuda") * 1.0 + k_dc
            v_a = torch.randn((1, H_a, N_a, d), dtype=torch.bfloat16, device="cuda") * 1.0 + v_dc

        ref_f32 = F.scaled_dot_product_attention(q_a.float(), k_a.float(), v_a.float())
        r_dict = {}

        def _score(name, pred):
            pred_f = pred.float()
            cos = F.cosine_similarity(pred_f.reshape(-1), ref_f32.reshape(-1), dim=0).item()
            rel_l2 = (pred_f - ref_f32).norm().item() / ref_f32.norm().item()
            max_err = (pred_f - ref_f32).abs().max().item()
            r_dict[name] = {"cos_vs_fp32": round(cos, 6), "rel_l2": round(rel_l2, 5), "max_abs_err": round(max_err, 5)}
            print(f"  [{regime:24s}] {name:28s}: cos={cos:.6f}, rel_l2={rel_l2:.5f}, max_err={max_err:.5f}", flush=True)

        bf16_out = F.scaled_dot_product_attention(q_a, k_a, v_a)
        _score("bf16_fa2", bf16_out)
        if sage3_fn is not None:
            s3_out = sage3_fn(q_a, k_a, v_a, is_causal=False)
            _score("sage3_dense_fp4", s3_out)
        vsqa_smooth_out = run_vsqa_standalone_bf16(q_a, k_a, v_a, dense_idx_a, sm_scale, smooth=True)
        _score("open_vsqa_dense_smooth_kv", vsqa_smooth_out)
        vsqa_nosmooth_out = run_vsqa_standalone_bf16(q_a, k_a, v_a, dense_idx_a, sm_scale, smooth=False)
        _score("open_vsqa_dense_no_smooth", vsqa_nosmooth_out)
        acc[regime] = r_dict

    # 5. End-to-End 14B DiT (`LightWan2.2-A14B`) Comparison: Open-VSQA v7 vs Official SageAttention3 vs Triton SLA vs Dense FA2
    print("\n=== End-to-End 14B DiT Comparison (LightWan2.2-A14B + FP8 UMT5-XXL + TAEHV) ===", flush=True)
    e2e_results = {}
    if sage3_fn is not None:
        from engine.lightwan22_engine import OpenVSQAVideoEngine
        from transformers import CLIPModel, CLIPProcessor
        from PIL import Image

        engine = OpenVSQAVideoEngine(
            vsqa_mod, dit_ops_mod,
            wan_base_dir="/cache/hf/Wan2.1-T2V-14B-Diffusers",
            high_ckpt="/cache/sparse_ckpts/lightwan22/Wan2.2-T2V-A14B_NVFP4_Sparse_high.safetensors",
            low_ckpt="/cache/sparse_ckpts/lightwan22/Wan2.2-T2V-A14B_NVFP4_Sparse_low.safetensors",
            taehv_dir="/cache/taehv",
            device="cuda",
            text_encoder_precision="fp8",
        )

        prompt = (
            "A glowing neon cyberpunk street in heavy rain at night, reflections of pink and cyan holographic "
            "signs shimmering across wet asphalt, a futuristic sports car cruising slowly past steam vents, "
            "cinematic anamorphic lens flare, 4k photorealistic."
        )
        modes = [
            ("vsqa_v7_sp90",    "vsqa",        0.90, 5),
            ("vsqa_v0_sp90",    "vsqa",        0.90, 0),
            ("sage3_dense_fp4", "sage3",       0.00, 5),
            ("triton_sla_bf16", "sparse_bf16", 0.90, 5),
            ("dense_fa2_bf16",  "dense_fa2",   0.00, 5),
        ]

        stored_frames = {}
        for res_key, res_name, steps in [("480p_4step", "480p", 4), ("720p_3step", "720p", 3)]:
            e2e_results[res_key] = {}
            stored_frames[res_key] = {}
            for m_label, attn_mode, sp_val, v_var in modes:
                # 1 warmup run (compile/cache) + 2 timed runs
                _ = engine.generate(prompt, resolution=res_name, num_steps=steps, sparsity=sp_val, seed=42, attn_mode=attn_mode, vsqa_variant=v_var)
                torch.cuda.synchronize()
                runs = []
                frames_last = None
                for _ in range(2):
                    frames_last, st = engine.generate(prompt, resolution=res_name, num_steps=steps, sparsity=sp_val, seed=42, attn_mode=attn_mode, vsqa_variant=v_var)
                    runs.append(st)
                e2e_avg = sum(r["e2e_s"] for r in runs) / len(runs)
                dit_avg = sum(r["dit_total_s"] for r in runs) / len(runs)
                n_frames = len(frames_last)
                vid_s = n_frames / 16.0
                e2e_results[res_key][m_label] = {
                    "e2e_s": round(e2e_avg, 3),
                    "dit_s": round(dit_avg, 3),
                    "text_kv_s": round(runs[0]["text_and_kv_s"], 3),
                    "taehv_s": round(runs[0]["taehv_s"], 3),
                    "rt_factor": round(vid_s / e2e_avg, 3),
                    "fps": round(n_frames / e2e_avg, 2),
                }
                # Keep 8 evenly spaced frames for CLIP scoring
                idxs = np.linspace(0, len(frames_last) - 1, 8, dtype=int)
                stored_frames[res_key][m_label] = [frames_last[i] for i in idxs]
                print(
                    f"  [E2E {res_key:10s}] {m_label:16s}: E2E={e2e_avg:6.3f}s ({vid_s/e2e_avg:.2f}x RT) | DiT={dit_avg:6.3f}s",
                    flush=True,
                )

        # Free DiT engine before loading CLIP-L/14 for quality parity scoring
        del engine
        torch.cuda.empty_cache()

        clip_dir = "/cache/hf/clip-vit-large-patch14"
        clip_src = clip_dir if os.path.exists(clip_dir) else "openai/clip-vit-large-patch14"
        clip_model = CLIPModel.from_pretrained(clip_src, torch_dtype=torch.float32).to("cuda").eval()
        clip_proc = CLIPProcessor.from_pretrained(clip_src)

        with torch.no_grad():
            t_in = clip_proc(text=[prompt], return_tensors="pt", truncation=True, max_length=77).to("cuda")
            t_out = clip_model.get_text_features(**t_in)
            if not isinstance(t_out, torch.Tensor):
                t_out = t_out.pooler_output
            t_emb = F.normalize(t_out.float(), dim=-1)

            for res_key in stored_frames:
                embs = {}
                for m_label, flist in stored_frames[res_key].items():
                    imgs = [Image.fromarray(f) for f in flist]
                    i_in = clip_proc(images=imgs, return_tensors="pt").to("cuda")
                    i_out = clip_model.get_image_features(**i_in)
                    if not isinstance(i_out, torch.Tensor):
                        i_out = i_out.pooler_output
                    i_emb = F.normalize(i_out.float(), dim=-1)
                    embs[m_label] = i_emb
                    t2i = (i_emb @ t_emb.T).mean().item() * 100.0
                    e2e_results[res_key][m_label]["clip_t2i"] = round(t2i, 2)

                ref_sla = embs["triton_sla_bf16"]
                ref_fa2 = embs["dense_fa2_bf16"]
                for m_label, i_emb in embs.items():
                    i2i_sla = (i_emb * ref_sla).sum(dim=-1).mean().item() * 100.0
                    i2i_fa2 = (i_emb * ref_fa2).sum(dim=-1).mean().item() * 100.0
                    e2e_results[res_key][m_label]["clip_i2i_vs_sla_bf16"] = round(i2i_sla, 2)
                    e2e_results[res_key][m_label]["clip_i2i_vs_dense_fa2"] = round(i2i_fa2, 2)
                    print(
                        f"  [CLIP {res_key:10s}] {m_label:16s}: T2I={e2e_results[res_key][m_label]['clip_t2i']:.2f} | "
                        f"I2I_vs_SLA={i2i_sla:.2f} | I2I_vs_FA2={i2i_fa2:.2f}",
                        flush=True,
                    )

    return {
        "hardware": {"gpu_name": props.name, "sm_count": props.multi_processor_count, "torch": torch.__version__, "cuda": torch.version.cuda},
        "sage3_status": sage3_status,
        "microbenchmarks": micro_rows,
        "accuracy_check": acc,
        "e2e_14b": e2e_results,
    }


@app.local_entrypoint()
def main():
    res = run_sage3_head_to_head.remote()
    out_path = ROOT / "docs" / "track_b_sage3_vs_vsqa.json"
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved SageAttention3 head-to-head results to {out_path}")
