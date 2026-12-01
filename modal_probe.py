"""
Phase 0: Cheap Blackwell GPU & NVFP4 Probe on Modal (~$0.03 per run).

Verifies:
1. Exact GPU specs on Modal (RTX-PRO-6000 sm_120 or B200 sm_100), CUDA/PyTorch/Triton versions.
2. Native NVFP4 support (PyTorch float4_e2m1fn_x2, nvcc sm_120a / sm_100a PTX compile test).
3. Exact JetDiffusion baseline attention & linear microbenchmarks:
   - Wan2.1-1.3B 480p: B=1, H=12, N=25,088, D=128 (4x4x8 cubes = 196 cubes, top-20 @ 90% sparsity)
   - Wan2.1-14B  720p: B=1, H=40, N=76,800, D=128 (4x8x8 cubes = 300 cubes, top-30 @ 90% sparsity)
   - Routing + cube pooling overhead in PyTorch/Triton
   - Wan2.1-14B DiT linear GEMM shapes (BF16 vs FP8 vs NVFP4 if exposed)

Usage:
  modal run modal_probe.py
  modal run modal_probe.py --gpu b200
"""

import modal

app = modal.App("stream-renders-itself-probe")

# CUDA 12.8 devel image (includes nvcc for sm_120a / sm_100a) + PyTorch cu128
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
)


def _run_probe() -> dict:
    import json
    import subprocess
    import tempfile
    import time
    import torch
    import torch.nn.functional as F

    assert torch.cuda.is_available(), "CUDA not available!"
    props = torch.cuda.get_device_properties(0)
    cc = f"sm_{props.major}{props.minor}"
    print("=" * 72)
    print(f"GPU:        {props.name}")
    print(f"Arch:       {cc} ({props.multi_processor_count} SMs)")
    print(f"VRAM:       {props.total_memory / (1024**3):.1f} GB")
    print(f"PyTorch:    {torch.__version__} | CUDA runtime: {torch.version.cuda}")
    try:
        import triton
        print(f"Triton:     {triton.__version__}")
    except Exception as e:
        print(f"Triton:     unavailable ({e})")

    nvcc_out = subprocess.check_output(["nvcc", "--version"], text=True).strip()
    print(f"nvcc:       {nvcc_out.splitlines()[-1]}")

    # Check PyTorch FP4 / FP8 dtypes and scaled_mm
    has_fp4_dtype = hasattr(torch, "float4_e2m1fn_x2")
    has_fp8_dtype = hasattr(torch, "float8_e4m3fn")
    has_scaled_mm = hasattr(torch, "_scaled_mm")
    print(f"Dtypes:     float4_e2m1fn_x2={has_fp4_dtype}, float8_e4m3fn={has_fp8_dtype}, _scaled_mm={has_scaled_mm}")

    # Test compiling a tiny PTX kernel targeting native Blackwell NVFP4 MMA
    nvfp4_compile_ok = False
    nvfp4_msg = ""
    if props.major == 12:
        ptx_test = r'''
#include <cuda_runtime.h>
#include <stdint.h>
__global__ void test_nvfp4_mma(uint32_t *out) {
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    uint32_t b0 = 0, b1 = 0;
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    uint32_t sfa = 0x38383838u, sfb = 0x38383838u;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
        : "=f"(c0), "=f"(c1), "=f"(c2), "=f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3), "r"(sfa), "r"(sfb)
    );
    if (threadIdx.x == 0) out[0] = __float_as_uint(c0);
}
'''
        arch_flag = "-arch=sm_120a"
    else:
        ptx_test = r'''
#include <cuda_runtime.h>
__global__ void test_dummy(float *out) { if (threadIdx.x == 0) out[0] = 1.0f; }
'''
        arch_flag = f"-arch={cc}a" if props.major >= 9 else f"-arch={cc}"

    with tempfile.NamedTemporaryFile(suffix=".cu", mode="w", delete=False) as f:
        f.write(ptx_test)
        cu_path = f.name
    res = subprocess.run(
        ["nvcc", arch_flag, "-cubin", cu_path, "-o", cu_path + ".cubin"],
        capture_output=True, text=True
    )
    nvfp4_compile_ok = res.returncode == 0
    nvfp4_msg = "OK" if nvfp4_compile_ok else (res.stderr.strip()[:300])
    print(f"NVFP4 PTX ({arch_flag}): {nvfp4_compile_ok} ({nvfp4_msg})")
    print("=" * 72)

    def bench_ms(fn, warmup=3, iters=10):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        times = []
        for _ in range(iters):
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
        times.sort()
        return times[len(times) // 2]

    results = {
        "gpu": props.name,
        "arch": cc,
        "sms": props.multi_processor_count,
        "vram_gb": round(props.total_memory / (1024**3), 1),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "nvfp4_ptx_compile": nvfp4_compile_ok,
        "benchmarks": {},
    }

    # --- 1. Exact JetDiffusion Attention Baselines ---
    configs = [
        ("wan1.3b_480p", 1, 12, 25088, 128, 196, 128, 20),  # 16x28x56, 4x4x8 cubes
        ("wan14b_720p",  1, 40, 76800, 128, 300, 256, 30),  # 20x48x80, 4x8x8 cubes
    ]

    for name, B, H, N, D, num_cubes, cube_size, topk in configs:
        q = torch.randn(B, H, N, D, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(B, H, N, D, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(B, H, N, D, device="cuda", dtype=torch.bfloat16)

        # Dense SDPA (FlashAttention backend)
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
            fa_ms = bench_ms(lambda: F.scaled_dot_product_attention(q, k, v), warmup=2, iters=6)

        # Coarse cube pooling + top-k routing (already in cube-major layout)
        def routing_step():
            qc = q.view(B, H, num_cubes, cube_size, D).mean(dim=3)
            kc = k.view(B, H, num_cubes, cube_size, D).mean(dim=3)
            vc = v.view(B, H, num_cubes, cube_size, D).mean(dim=3)
            scores = torch.matmul(qc, kc.transpose(-2, -1)) * (D ** -0.5)
            _, idx = torch.topk(scores, k=topk, dim=-1)
            oc = torch.matmul(torch.softmax(scores, dim=-1).to(vc.dtype), vc)
            return idx, oc

        route_ms = bench_ms(routing_step, warmup=3, iters=10)

        # Lower-bound ideal 10% dense compute (for reference: attending to topk*cube_size tokens)
        k_sub = k[:, :, : topk * cube_size, :].contiguous()
        v_sub = v[:, :, : topk * cube_size, :].contiguous()
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
            sparse_bf16_floor_ms = bench_ms(
                lambda: F.scaled_dot_product_attention(q, k_sub, v_sub), warmup=2, iters=6
            )

        tflops_fa = (4.0 * B * H * N * N * D) / (fa_ms * 1e-3) / 1e12
        print(f"\n[{name}] B={B}, H={H}, N={N}, D={D}, cubes={num_cubes}x{cube_size}, topk={topk}")
        print(f"  Dense SDPA (FA2):         {fa_ms:8.2f} ms  ({tflops_fa:.1f} TFLOPS)")
        print(f"  Ideal 90%-sparse BF16 lb: {sparse_bf16_floor_ms:8.2f} ms  ({fa_ms/sparse_bf16_floor_ms:.2f}x)")
        print(f"  Unfused PyTorch routing:  {route_ms:8.3f} ms")

        results["benchmarks"][name] = {
            "dense_fa2_ms": round(fa_ms, 3),
            "dense_fa2_tflops": round(tflops_fa, 1),
            "sparse_bf16_ideal_floor_ms": round(sparse_bf16_floor_ms, 3),
            "unfused_routing_ms": round(route_ms, 3),
        }
        del q, k, v, k_sub, v_sub
        torch.cuda.empty_cache()

    # --- 2. Wan2.1-14B DiT Linear GEMM Shapes (BF16 vs FP8) ---
    # Wan2.1-14B: hidden=5120, ffn=13824, 40 blocks, N=76,800 tokens
    M = 76800
    gemm_shapes = [
        ("qkv_5120x15360",  M, 5120, 15360),
        ("proj_5120x5120",  M, 5120, 5120),
        ("ffn_up_5120x13824", M, 5120, 13824),
        ("ffn_dn_13824x5120", M, 13824, 5120),
    ]
    print("\n[Wan2.1-14B 720p Linear GEMMs (M=76,800)]")
    gemm_res = {}
    for gname, m, k_dim, n_dim in gemm_shapes:
        a = torch.randn(m, k_dim, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(k_dim, n_dim, device="cuda", dtype=torch.bfloat16)
        bf16_ms = bench_ms(lambda: torch.matmul(a, b), warmup=2, iters=6)
        tflops = (2.0 * m * k_dim * n_dim) / (bf16_ms * 1e-3) / 1e12

        fp8_ms = None
        if has_fp8_dtype and has_scaled_mm:
            try:
                a8 = a.to(torch.float8_e4m3fn)
                b8 = b.t().contiguous().to(torch.float8_e4m3fn).t()
                sa = torch.tensor(1.0, device="cuda", dtype=torch.float32)
                sb = torch.tensor(1.0, device="cuda", dtype=torch.float32)
                fp8_ms = bench_ms(
                    lambda: torch._scaled_mm(a8, b8, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16),
                    warmup=2, iters=6,
                )
            except Exception as e:
                print(f"  ({gname} FP8 scaled_mm err: {e})")

        extra = f" | FP8: {fp8_ms:6.2f} ms ({bf16_ms/fp8_ms:.2f}x)" if fp8_ms else ""
        print(f"  {gname:20s}: BF16 {bf16_ms:6.2f} ms ({tflops:5.1f} TFLOPS){extra}")
        gemm_res[gname] = {
            "bf16_ms": round(bf16_ms, 3),
            "bf16_tflops": round(tflops, 1),
            "fp8_ms": round(fp8_ms, 3) if fp8_ms else None,
        }
        del a, b
        torch.cuda.empty_cache()

    results["benchmarks"]["dit_gemms_720p"] = gemm_res
    print("\nJSON_RESULT_START")
    print(json.dumps(results, indent=2))
    print("JSON_RESULT_END")
    return results


@app.function(image=image, gpu="RTX-PRO-6000", timeout=300)
def probe_rtx_pro_6000() -> dict:
    return _run_probe()


@app.function(image=image, gpu="B200", timeout=300)
def probe_b200() -> dict:
    return _run_probe()


@app.local_entrypoint()
def main(gpu: str = "rtx-pro-6000"):
    if gpu.lower() == "b200":
        res = probe_b200.remote()
    else:
        res = probe_rtx_pro_6000.remote()
    print(f"\nProbe completed on {res['gpu']} ({res['arch']}).")
