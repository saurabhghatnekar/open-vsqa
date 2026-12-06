"""
Fast Modal B200 (sm_100a) Environment, ISA & Baseline Probe for Open-VSQA
=========================================================================
Verifies:
  1. Modal B200 hardware specs (SM count, VRAM, compute capability, driver, CUDA/nvcc).
  2. `nvcc -arch=sm_100a` PTX `tcgen05` / `mxf4nvf4` compilation capability & CUTLASS availability.
  3. Baseline PyTorch cuDNN / SDPA BF16, FlashAttention, and `torch._scaled_mm` NVFP4 GEMM
     throughput on B200 for Wan2.2-14B 720p (N=76,800, H=40, D=128) & 128K LLM shapes.

Usage:
  modal run --profile ghatnekar-saurabh modal_probe_b200.py
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
import modal

app = modal.App("open-vsqa-probe-b200")
vol = modal.Volume.from_name("stream-renders-itself-cache", create_if_missing=True)
ROOT = Path(__file__).parent

probe_image = (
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


@app.function(
    image=probe_image,
    gpu="B200",
    timeout=600,
    volumes={"/cache": vol},
)
def probe_b200() -> dict:
    import time
    import torch
    import torch.nn.functional as F

    props = torch.cuda.get_device_properties(0)
    nvcc_out = subprocess.check_output(["nvcc", "--version"], text=True).strip()
    smi_out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,power.limit,clocks.max.sm",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()

    # Test compiling a tiny sm_100a kernel with tcgen05 PTX probe
    test_cu = Path("/tmp/test_sm100a.cu")
    test_cu.write_text(
        r"""
#include <cuda_runtime.h>
#include <stdint.h>
__global__ void test_tcgen05_probe(uint32_t *out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    __shared__ uint32_t tmem_addr;
    if (threadIdx.x == 0) out[0] = __CUDA_ARCH__;
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 32;" :: "r"((uint32_t)__cvta_generic_to_shared(&tmem_addr)));
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 32;" :: "r"(tmem_addr));
#else
    if (threadIdx.x == 0) out[0] = 0;
#endif
}
"""
    )
    compile_res = subprocess.run(
        ["nvcc", "-O3", "-arch=sm_100a", "-c", str(test_cu), "-o", "/tmp/test_sm100a.o"],
        capture_output=True,
        text=True,
    )

    # Check whether cutlass / triton / flash_attn / cute-dsl are present
    pkg_status = {}
    for mod_name in ["triton", "flash_attn", "cutlass", "transformer_engine", "cudnn"]:
        try:
            m = __import__(mod_name)
            pkg_status[mod_name] = getattr(m, "__version__", "installed")
        except Exception as e:
            pkg_status[mod_name] = f"missing ({type(e).__name__})"

    # Benchmark Wan2.2-14B 720p (N=76,800, H=40, D=128) dense BF16 SDPA (cuDNN / FA2 on B200)
    q = torch.randn(1, 40, 76800, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 40, 76800, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, 40, 76800, 128, device="cuda", dtype=torch.bfloat16)

    def bench_sdpa(backend_name, ctx_mgr):
        try:
            with ctx_mgr:
                for _ in range(2):
                    _ = F.scaled_dot_product_attention(q, k, v)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                iters = 5
                for _ in range(iters):
                    _ = F.scaled_dot_product_attention(q, k, v)
                torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) * 1000.0 / iters
                flops = 4.0 * 40 * 76800 * 76800 * 128
                return {"ms": round(ms, 3), "tflops": round(flops / (ms * 1e9), 1)}
        except Exception as e:
            return {"error": f"{type(e).__name__}: {str(e)[:180]}"}

    from torch.nn.attention import SDPBackend, sdpa_kernel

    sdpa_cudnn = bench_sdpa("cudnn", sdpa_kernel(SDPBackend.CUDNN_ATTENTION))
    sdpa_fa = bench_sdpa("flash", sdpa_kernel(SDPBackend.FLASH_ATTENTION))

    # Benchmark torch._scaled_mm NVFP4 GEMM [76800, 5120] x [15360, 5120]^T (Wan2.2 14B QKV!)
    nvfp4_gemm = {}
    try:
        M, K, N = 76800, 5120, 15360
        a = torch.randint(0, 255, (M, K // 2), device="cuda", dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        b = torch.randint(0, 255, (N, K // 2), device="cuda", dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        # Swizzled 128x4 block-scale layout for K/16 scales
        def _swizzled_sf(rows, k_groups):
            r_pad = ((rows + 127) // 128) * 128
            c_pad = ((k_groups + 3) // 4) * 4
            return torch.full((r_pad, c_pad), 0x38, device="cuda", dtype=torch.uint8).view(torch.float8_e4m3fn)

        sa = _swizzled_sf(M, K // 16)
        sb = _swizzled_sf(N, K // 16)
        for _ in range(3):
            _ = torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            _ = torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / 10
        tflops = (2.0 * M * N * K) / (ms * 1e9)
        nvfp4_gemm = {"shape": f"{M}x{K}x{N}", "ms": round(ms, 3), "tflops": round(tflops, 1)}
    except Exception as e:
        nvfp4_gemm = {"error": f"{type(e).__name__}: {str(e)[:220]}"}

    return {
        "gpu_name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "sm_count": props.multi_processor_count,
        "total_vram_gb": round(props.total_memory / (1024**3), 2),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "nvidia_smi": smi_out,
        "nvcc": nvcc_out.splitlines()[-1] if nvcc_out else "",
        "sm_100a_tcgen05_compile_ok": compile_res.returncode == 0,
        "sm_100a_compile_stderr": compile_res.stderr[:400],
        "packages": pkg_status,
        "wan720p_dense_sdpa_cudnn": sdpa_cudnn,
        "wan720p_dense_sdpa_flash": sdpa_fa,
        "wan720p_qkv_nvfp4_scaled_mm": nvfp4_gemm,
    }


@app.local_entrypoint()
def main():
    res = probe_b200.remote()
    out_path = ROOT / "docs" / "probe_b200.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print(f"Saved B200 probe to {out_path}")
