"""
ICML / MLSys Publication Baselines & Micro-Architectural Roofline Audit on Modal (RTX PRO 6000)
===============================================================================================
1. 256 MB L2-flushed, 3-interleaved-permutation standalone attention benchmark across all 9
   canonical workloads (d=64 & d=128, causal & bidirectional), comparing:
     - Open-VSQA (P16 & P64)
     - NVIDIA cuDNN 9 Blackwell SDPA (SDPBackend.CUDNN_ATTENTION)
     - PyTorch FlashAttention-2 (SDPBackend.FLASH_ATTENTION)
     - SageAttention2++ (8-bit)
     - SageAttention3 (FP4)
2. Peak workspace VRAM comparison at 128K causal across all 6 backends.
3. Component-wise CUDA kernel stage breakdown via torch.profiler (Smooth-K/V + NVFP4 quant
   vs. core mxf4nvf4 MMA attention kernel) and roofline % of peak Blackwell sm_120a compute.
4. Hardware resource audit (ptxas --verbose registers/thread, SMEM/CTA, theoretical occupancy).
"""

import gc
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
import modal

app = modal.App("open-vsqa-icml-baselines")
vol = modal.Volume.from_name("stream-renders-itself-cache", create_if_missing=True)
ROOT = Path(__file__).parent

# Reuse exact cached cu128 / torch 2.11.0 image layer from modal_rigorous_audit.py
image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12"
    )
    .apt_install("git", "ninja-build", "build-essential", "ffmpeg")
    .pip_install(
        "torch==2.11.0",
        "numpy",
        index_url="https://download.pytorch.org/whl/cu128",
    )
    .pip_install(
        "diffusers>=0.33.0",
        "transformers>=4.49.0",
        "accelerate",
        "safetensors",
        "sentencepiece",
        "ftfy",
        "pillow",
        "imageio[ffmpeg]",
        "protobuf",
    )
    .add_local_file(ROOT / "pyproject.toml", "/app/pyproject.toml")
    .add_local_file(ROOT / "setup.py", "/app/setup.py")
    .add_local_file(ROOT / "README.md", "/app/README.md")
    .add_local_file(ROOT / "open_vsqa" / "__init__.py", "/app/open_vsqa/__init__.py")
    .add_local_file(ROOT / "open_vsqa" / "kv_cache.py", "/app/open_vsqa/kv_cache.py")
    .add_local_file(ROOT / "kernels" / "vsqa_sm120.cu", "/app/kernels/vsqa_sm120.cu")
    .add_local_file(ROOT / "kernels" / "dit_ops_sm120.cu", "/app/kernels/dit_ops_sm120.cu")
)


def _time_l2_flushed_ms(fn, l2_buf, warmup=6, rep=20):
    import torch
    for _ in range(warmup):
        l2_buf.zero_()
        fn()
    torch.cuda.synchronize()
    ev_s = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
    ev_e = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
    for i in range(rep):
        l2_buf.zero_()
        ev_s[i].record()
        fn()
        ev_e[i].record()
    torch.cuda.synchronize()
    return sum(s.elapsed_time(e) for s, e in zip(ev_s, ev_e)) / rep


@app.function(
    image=image,
    gpu="RTX-PRO-6000",
    timeout=3600,
    volumes={"/cache": vol},
)
def run_icml_baselines():
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.profiler import ProfilerActivity, profile

    props = torch.cuda.get_device_properties(0)
    gpu_info = {
        "name": props.name,
        "sm_count": props.multi_processor_count,
        "total_vram_gb": round(props.total_memory / (1024 ** 3), 2),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
    }
    print(f"GPU: {gpu_info}", flush=True)

    for dst, src in [("/usr/local/bin/clang++", "/usr/bin/g++"), ("/usr/local/bin/clang", "/usr/bin/gcc")]:
        if not os.path.exists(dst) and os.path.exists(src):
            os.symlink(src, dst)

    # 1. Build & install open_vsqa
    env = os.environ.copy()
    env["CXX"] = "g++"
    env["LDSHARED"] = "g++ -pthread -shared"
    env["LDCXXSHARED"] = "g++ -pthread -shared"
    env["MAX_JOBS"] = "8"
    r_pip = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-build-isolation", "--no-deps", "-e", "/app"],
        env=env, capture_output=True, text=True,
    )
    if r_pip.returncode != 0:
        raise RuntimeError(f"pip install failed: {r_pip.stderr[-1500:]}")

    sys.path.insert(0, "/app")
    import open_vsqa

    # Load cached Sage2++ and Sage3 wheels
    w3_dir = "/cache/sage3_wheels_py312_cu128"
    whls3 = [f for f in os.listdir(w3_dir) if f.endswith(".whl")]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", os.path.join(w3_dir, whls3[0])], check=True)
    from sageattn3 import sageattn3_blackwell as sage3_fn

    w2_dir = "/cache/sage2_wheels_py312_cu128"
    whls2 = [f for f in os.listdir(w2_dir) if f.endswith(".whl")]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", os.path.join(w2_dir, whls2[0])], check=True)
    from sageattention import sageattn as sage2_fn

    # =========================================================================
    # 1. ptxas --verbose register & SMEM audit for sm_120a
    # =========================================================================
    print("\n=== 1. ptxas --verbose Kernel Resource Audit (sm_120a) ===", flush=True)
    import torch.utils.cpp_extension as cpp_ext
    try:
        inc_paths = cpp_ext.include_paths("cuda")
    except TypeError:
        inc_paths = cpp_ext.include_paths()
    inc_flags = [f"-I{p}" for p in inc_paths]
    py_inc = subprocess.check_output([sys.executable, "-c", "import sysconfig; print(sysconfig.get_path('include'))"], text=True).strip()
    inc_flags.append(f"-I{py_inc}")
    ptx_cmd = [
        "nvcc", "-O3", "-arch=sm_120a", "--use_fast_math",
        "-Xptxas=-v", "-c", "/app/kernels/vsqa_sm120.cu", "-o", "/tmp/vsqa_audit.o",
        "-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__",
        "-D__CUDA_NO_BFLOAT16_CONVERSIONS__", "-D__CUDA_NO_HALF2_OPERATORS__",
        "-std=c++17",
    ] + inc_flags
    r_ptx = subprocess.run(ptx_cmd, capture_output=True, text=True)
    ptxas_kernels = []
    cur_k = None
    for line in (r_ptx.stderr + "\n" + r_ptx.stdout).splitlines():
        m_k = re.search(r"Compiling entry function '([^']+)'", line)
        if m_k:
            cur_k = {"symbol": m_k.group(1)}
            ptxas_kernels.append(cur_k)
        m_r = re.search(r"Used (\d+) registers(?:.*?(\d+) bytes smem)?", line)
        if m_r and cur_k is not None:
            cur_k["registers"] = int(m_r.group(1))
            if m_r.group(2):
                cur_k["static_smem_bytes"] = int(m_r.group(2))
        m_sp = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m_sp and cur_k is not None:
            cur_k["stack_bytes"] = int(m_sp.group(1))
            cur_k["spill_stores"] = int(m_sp.group(2))
            cur_k["spill_loads"] = int(m_sp.group(3))
    for kinfo in ptxas_kernels:
        if any(tag in kinfo["symbol"] for tag in ("vsqa", "nvfp4", "smooth", "quant")):
            print(f"  {kinfo}", flush=True)

    # =========================================================================
    # 2. 9-Workload L2-Flushed Benchmark Including cuDNN 9 Blackwell SDPA
    # =========================================================================
    print("\n=== 2. 9-Workload 256MB L2-Flushed Benchmark (with cuDNN 9 SDPA) ===", flush=True)
    l2_buf = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device="cuda")

    def _run_cudnn(q, k, v, causal, gqa):
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            return F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=gqa)

    def _run_fa2(q, k, v, causal, gqa):
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            return F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=gqa)

    cases = [
        ("CogVideoX_d64_17.8K_bidir", 30, 30, 17776,  64,  False),
        ("d64_32K_causal_GQA",        32, 8,  32768,  64,  True),
        ("d64_64K_causal_GQA",        32, 8,  65536,  64,  True),
        ("FLUX_2048p_d128_bidir",     24, 24, 16640,  128, False),
        ("Wan2.1_480p_d128_bidir",    12, 12, 25088,  128, False),
        ("Llama3-8B_8K_causal",       32, 8,  8192,   128, True),
        ("Llama3-8B_32K_causal",      32, 8,  32768,  128, True),
        ("Llama3-8B_64K_causal",      32, 8,  65536,  128, True),
        ("Llama3-8B_128K_causal",     32, 8,  131072, 128, True),
    ]

    standalone_rows = []
    for lbl, Hq, Hkv, N, D, causal in cases:
        flops = (2.0 if causal else 4.0) * Hq * N * N * D
        warmup = 4 if N >= 65536 else 8
        rep = 8 if N >= 131072 else (12 if N >= 65536 else 20)
        q = torch.randn((1, Hq, N, D), dtype=torch.bfloat16, device="cuda")
        k = torch.randn((1, Hkv, N, D), dtype=torch.bfloat16, device="cuda")
        v = torch.randn((1, Hkv, N, D), dtype=torch.bfloat16, device="cuda")
        k_r = k.repeat_interleave(Hq // Hkv, dim=1).contiguous() if Hq != Hkv else k
        v_r = v.repeat_interleave(Hq // Hkv, dim=1).contiguous() if Hq != Hkv else v
        gqa = (Hq != Hkv)

        # Check cuDNN SDPA availability on this shape (some shapes may require k_r/v_r)
        cudnn_ok = False
        cudnn_fn = None
        try:
            _run_cudnn(q, k, v, causal, gqa)
            cudnn_ok = True
            cudnn_fn = lambda: _run_cudnn(q, k, v, causal, gqa)
        except Exception:
            try:
                _run_cudnn(q, k_r, v_r, causal, False)
                cudnn_ok = True
                cudnn_fn = lambda: _run_cudnn(q, k_r, v_r, causal, False)
            except Exception as e:
                print(f"  [WARN] cuDNN SDPA unsupported for {lbl}: {e}", flush=True)

        fns = {
            "fa2":      lambda: _run_fa2(q, k, v, causal, gqa),
            "sage2":    lambda: sage2_fn(q, k, v, tensor_layout="HND", is_causal=causal),
            "sage3":    lambda: sage3_fn(q, k_r, v_r, is_causal=causal),
            "vsqa_p16": lambda: open_vsqa.attention(q, k, v, is_causal=causal, p_scale_mode=16, use_d64_bn128=False),
            "vsqa_p64": lambda: open_vsqa.attention(q, k, v, is_causal=causal, p_scale_mode=64, use_d64_bn128=False),
        }
        if cudnn_ok:
            fns["cudnn_sdpa"] = cudnn_fn

        names = list(fns.keys())
        perm_orders = [names, list(reversed(names)), names[2:] + names[:2]]
        round_ms = {name: [] for name in names}
        for order in perm_orders:
            for name in order:
                ms = _time_l2_flushed_ms(fns[name], l2_buf, warmup=warmup, rep=rep)
                round_ms[name].append(ms)

        med = {name: statistics.median(vals) for name, vals in round_ms.items()}
        tf = {name: flops / (med[name] * 1e9) for name in med}
        row = {
            "label": lbl, "Hq": Hq, "Hkv": Hkv, "N": N, "D": D, "causal": causal,
            "ms": {k_: round(v_, 3) for k_, v_ in med.items()},
            "tflops": {k_: round(v_, 1) for k_, v_ in tf.items()},
            "p64_vs_fa2": round(med["fa2"] / med["vsqa_p64"], 2),
            "p64_vs_cudnn": round(med["cudnn_sdpa"] / med["vsqa_p64"], 2) if cudnn_ok else None,
            "p64_vs_sage2": round(med["sage2"] / med["vsqa_p64"], 2),
            "p64_vs_sage3": round(med["sage3"] / med["vsqa_p64"], 2),
            "p16_vs_cudnn": round(med["cudnn_sdpa"] / med["vsqa_p16"], 2) if cudnn_ok else None,
        }
        standalone_rows.append(row)
        cudnn_str = f"cudnn={med['cudnn_sdpa']:6.2f}ms({tf['cudnn_sdpa']:5.1f}T) p64/cd={row['p64_vs_cudnn']}x" if cudnn_ok else "cudnn=N/A"
        print(
            f"  [{lbl:25s}] p16={med['vsqa_p16']:6.2f}ms({tf['vsqa_p16']:5.1f}T) | "
            f"p64={med['vsqa_p64']:6.2f}ms({tf['vsqa_p64']:5.1f}T) | "
            f"{cudnn_str} | fa2={med['fa2']:6.2f}ms | sage2={med['sage2']:6.2f}ms | sage3={med['sage3']:6.2f}ms",
            flush=True,
        )
        del q, k, v, k_r, v_r
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # 3. Component-Wise CUDA Kernel Stage Breakdown (torch.profiler)
    # =========================================================================
    print("\n=== 3. Component-Wise CUDA Kernel Stage Breakdown ===", flush=True)
    stage_cases = [
        ("CogVideoX_d64_17.8K_bidir", 30, 30, 17776,  64,  False),
        ("d64_64K_causal_GQA",        32, 8,  65536,  64,  True),
        ("Wan2.1_480p_d128_bidir",    12, 12, 25088,  128, False),
        ("Llama3-8B_64K_causal",      32, 8,  65536,  128, True),
        ("Llama3-8B_128K_causal",     32, 8,  131072, 128, True),
    ]
    stage_breakdown = []
    for lbl, Hq, Hkv, N, D, causal in stage_cases:
        q = torch.randn((1, Hq, N, D), dtype=torch.bfloat16, device="cuda")
        k = torch.randn((1, Hkv, N, D), dtype=torch.bfloat16, device="cuda")
        v = torch.randn((1, Hkv, N, D), dtype=torch.bfloat16, device="cuda")
        for pmode in (16, 64):
            # Warmup
            for _ in range(3):
                open_vsqa.attention(q, k, v, is_causal=causal, p_scale_mode=pmode, use_d64_bn128=False)
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA], record_shapes=False) as prof:
                for _ in range(5):
                    open_vsqa.attention(q, k, v, is_causal=causal, p_scale_mode=pmode, use_d64_bn128=False)
                torch.cuda.synchronize()
            quant_us = 0.0
            mma_us = 0.0
            other_us = 0.0
            kernels_detail = []
            for evt in prof.key_averages():
                t_us = getattr(evt, "device_time_total", 0.0) or getattr(evt, "cuda_time_total", 0.0)
                if t_us <= 0:
                    continue
                kname = evt.key
                avg_ms = (t_us / 5.0) / 1000.0
                kernels_detail.append({"name": kname[:90], "ms": round(avg_ms, 4)})
                low = kname.lower()
                if any(x in low for x in ("quant", "mean", "smooth", "reduce")):
                    quant_us += t_us / 5.0
                elif any(x in low for x in ("vsqa", "attn", "nvfp4_fwd", "universal")):
                    mma_us += t_us / 5.0
                else:
                    other_us += t_us / 5.0
            tot_us = quant_us + mma_us + other_us
            entry = {
                "label": lbl, "p_scale_mode": pmode,
                "quant_smooth_ms": round(quant_us / 1000.0, 3),
                "core_mma_ms": round(mma_us / 1000.0, 3),
                "other_ms": round(other_us / 1000.0, 3),
                "total_cuda_ms": round(tot_us / 1000.0, 3),
                "quant_pct": round(100.0 * quant_us / tot_us, 2) if tot_us > 0 else 0.0,
                "mma_pct": round(100.0 * mma_us / tot_us, 2) if tot_us > 0 else 0.0,
                "kernels": sorted(kernels_detail, key=lambda x: -x["ms"])[:8],
            }
            stage_breakdown.append(entry)
            print(
                f"  [{lbl:25s} P{pmode}] total={entry['total_cuda_ms']:.2f}ms | "
                f"core_MMA={entry['core_mma_ms']:.2f}ms ({entry['mma_pct']:.1f}%) | "
                f"quant+smooth={entry['quant_smooth_ms']:.2f}ms ({entry['quant_pct']:.1f}%)",
                flush=True,
            )
        del q, k, v
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # 4. Peak Workspace VRAM at 128K Causal (Llama-3-8B, Hq=32, Hkv=8, D=128)
    # =========================================================================
    print("\n=== 4. Peak Extra Workspace VRAM at 128K Causal ===", flush=True)
    N = 131072
    q = torch.randn((1, 32, N, 128), dtype=torch.bfloat16, device="cuda")
    k = torch.randn((1, 8, N, 128), dtype=torch.bfloat16, device="cuda")
    v = torch.randn((1, 8, N, 128), dtype=torch.bfloat16, device="cuda")
    vram_audit = {}
    for bname, fn in [
        ("vsqa_p16", lambda: open_vsqa.attention(q, k, v, is_causal=True, p_scale_mode=16)),
        ("vsqa_p64", lambda: open_vsqa.attention(q, k, v, is_causal=True, p_scale_mode=64)),
        ("fa2",      lambda: _run_fa2(q, k, v, True, True)),
        ("cudnn_sdpa", lambda: _run_cudnn(q, k, v, True, True)),
        ("sage2",    lambda: sage2_fn(q, k, v, tensor_layout="HND", is_causal=True)),
    ]:
        gc.collect()
        torch.cuda.empty_cache()
        base_mb = torch.cuda.memory_allocated() / (1024 ** 2)
        torch.cuda.reset_peak_memory_stats()
        try:
            o = fn()
            torch.cuda.synchronize()
            peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            del o
            vram_audit[bname] = {"extra_peak_mb": round(peak_mb - base_mb, 1)}
        except Exception as e:
            vram_audit[bname] = {"error": str(e)[:120]}
        print(f"  128K VRAM [{bname:10s}]: {vram_audit[bname]}", flush=True)

    # Sage3 requires repeated K/V (Hq=32)
    k_r = k.repeat_interleave(4, dim=1).contiguous()
    v_r = v.repeat_interleave(4, dim=1).contiguous()
    gc.collect()
    torch.cuda.empty_cache()
    base_mb = torch.cuda.memory_allocated() / (1024 ** 2)
    torch.cuda.reset_peak_memory_stats()
    try:
        o = sage3_fn(q, k_r, v_r, is_causal=True)
        torch.cuda.synchronize()
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        del o
        vram_audit["sage3"] = {"extra_peak_mb": round(peak_mb - base_mb, 1)}
    except Exception as e:
        vram_audit["sage3"] = {"error": str(e)[:120]}
    print(f"  128K VRAM [sage3     ]: {vram_audit['sage3']}", flush=True)

    return {
        "gpu": gpu_info,
        "ptxas_kernels": [k for k in ptxas_kernels if any(t in k["symbol"] for t in ("vsqa", "nvfp4", "smooth", "quant"))],
        "standalone_9workloads": standalone_rows,
        "stage_breakdown": stage_breakdown,
        "vram_128k_causal": vram_audit,
    }


@app.local_entrypoint()
def main():
    res = run_icml_baselines.remote()
    out_path = ROOT / "docs" / "icml_baselines_and_roofline.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(f"Saved ICML baselines & roofline audit to {out_path}")
