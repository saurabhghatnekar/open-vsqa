"""
Fixed Correctness & Latency Judge + RSI Variant Racer for Open-VSQA v3 (sm_120a).

Compiles `kernels/vsqa_sm120.cu` with `-Xptxas -v` (printing exact register count & spill bytes!),
judges correctness (uniform + sharp-peaked attention vs exact FP32 reference) for ALL 4 variants,
and benchmarks all 4 variants on exact JetDiffusion workloads (Wan2.1-1.3B 480p & Wan2.1-14B 720p).
"""

from pathlib import Path
import modal

app = modal.App("stream-renders-itself-bench-vsqa")

KERNEL_SRC = Path(__file__).parent / "kernels" / "vsqa_sm120.cu"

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


@app.function(image=image, gpu="RTX-PRO-6000", timeout=300)
def judge_vsqa(kernel_code: str) -> dict:
    import json
    import math
    import os
    import tempfile
    import time
    import torch
    import torch.nn.functional as F
    from torch.utils.cpp_extension import load

    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} (sm_{props.major}{props.minor}, {props.multi_processor_count} SMs)")

    t0 = time.perf_counter()
    build_dir = tempfile.mkdtemp(prefix="vsqa_v3_")
    cu_path = os.path.join(build_dir, "vsqa_sm120.cu")
    with open(cu_path, "w") as f:
        f.write(kernel_code)
    mod = load(
        name="open_vsqa_sm120_v3",
        sources=[cu_path],
        extra_cuda_cflags=[
            "-O3",
            "-arch=sm_120a",
            "--use_fast_math",
            "-Xptxas", "-v",
        ],
        build_directory=build_dir,
        verbose=True,
    )
    print(f"\nCompiled kernels/vsqa_sm120.cu in {time.perf_counter() - t0:.1f}s")

    variant_names = {
        0: "v5A_bm128_4w_3stg_1bar",
        1: "v5B_bm128_4w_4stg_1bar",
        2: "v5C_bm256_8w_3stg_1bar",
        3: "v5D_bm256_8w_4stg_1bar",
    }

    # ------------------------------------------------------------------
    # 1. FIXED CORRECTNESS JUDGE (ALL 4 VARIANTS!)
    # ------------------------------------------------------------------
    torch.manual_seed(42)
    BH_t, C_t, CS_t, D_t, K_t = 4, 32, 128, 128, 6
    q = torch.randn(BH_t, C_t, CS_t, D_t, device="cuda", dtype=torch.bfloat16) * 0.8
    k = torch.randn(BH_t, C_t, CS_t, D_t, device="cuda", dtype=torch.bfloat16) * 0.8
    v = torch.randn(BH_t, C_t, CS_t, D_t, device="cuda", dtype=torch.bfloat16) * 0.8
    sm_scale = 1.0 / math.sqrt(D_t)

    q_fp4, q_sf, q_pool, k_fp4, k_sf, k_pool = mod.fused_pool_quant_qk_pair(q, k)
    v_fp4, v_sf = mod.quant_transpose_v_nvfp4(v)

    coarse_scores = torch.bmm(q_pool.float(), k_pool.float().transpose(-2, -1)) * sm_scale
    _, topk_idx = torch.topk(coarse_scores, k=K_t, dim=-1)
    topk_idx = topk_idx.to(torch.int32).contiguous()

    # Exact FP32 reference
    out_ref = torch.empty_like(q, dtype=torch.float32)
    qf, kf, vf = q.float(), k.float(), v.float()
    for b in range(BH_t):
        for c in range(C_t):
            sel = topk_idx[b, c].long()
            k_sel = kf[b, sel].reshape(K_t * CS_t, D_t)
            v_sel = vf[b, sel].reshape(K_t * CS_t, D_t)
            out_ref[b, c] = torch.softmax((qf[b, c] @ k_sel.T) * sm_scale, dim=-1) @ v_sel

    # Sharp-peaked reference
    q_sharp, k_sharp = q.clone(), k.clone()
    for c in range(C_t):
        k_sharp[:, (c + 1) % C_t, :16, :] = q_sharp[:, c, :16, :] * 3.0
    qs_fp4, qs_sf, qs_pool, ks_fp4, ks_sf, ks_pool = mod.fused_pool_quant_qk_pair(q_sharp, k_sharp)
    _, topk_s = torch.topk(torch.bmm(qs_pool.float(), ks_pool.float().transpose(-2, -1)) * sm_scale, k=K_t, dim=-1)
    topk_s = topk_s.to(torch.int32).contiguous()
    out_s_ref = torch.empty_like(out_ref)
    qsf, ksf = q_sharp.float(), k_sharp.float()
    for b in range(BH_t):
        for c in range(C_t):
            sel = topk_s[b, c].long()
            k_sel = ksf[b, sel].reshape(K_t * CS_t, D_t)
            v_sel = vf[b, sel].reshape(K_t * CS_t, D_t)
            out_s_ref[b, c] = torch.softmax((qsf[b, c] @ k_sel.T) * sm_scale, dim=-1) @ v_sel

    correctness = {}
    print("\n" + "=" * 76)
    print("CORRECTNESS JUDGE (ALL 4 VARIANTS)")
    print("=" * 76)
    for vid, vname in variant_names.items():
        ou = mod.vsqa_fine_nvfp4_variant(q_fp4, q_sf, k_fp4, k_sf, v_fp4, v_sf, topk_idx, sm_scale, vid).float()
        os_ = mod.vsqa_fine_nvfp4_variant(qs_fp4, qs_sf, ks_fp4, ks_sf, v_fp4, v_sf, topk_s, sm_scale, vid).float()
        cu = F.cosine_similarity(ou.flatten(), out_ref.flatten(), dim=0).item()
        cs = F.cosine_similarity(os_.flatten(), out_s_ref.flatten(), dim=0).item()
        nan = torch.isnan(ou).any().item() or torch.isnan(os_).any().item()
        ok = (not nan) and (cu > 0.98) and (cs > 0.98)
        correctness[vname] = {"uniform_cos": round(cu, 5), "sharp_cos": round(cs, 5), "pass": ok}
        print(f"  {vname:24s} | uniform_cos={cu:.5f} | sharp_cos={cs:.5f} | PASS={ok}")

    # ------------------------------------------------------------------
    # 2. LATENCY BENCHMARK RACE ON WAN2.1-1.3B (480p) & WAN2.1-14B (720p)
    # ------------------------------------------------------------------
    def bench_ms(fn, warmup=5, iters=15):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        ts = []
        for _ in range(iters):
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            ts.append(s.elapsed_time(e))
        ts.sort()
        return ts[len(ts) // 2]

    workloads = [
        ("wan1.3b_480p", 12, 196, 128, 20),
        ("wan14b_720p",  40, 300, 256, 30),
    ]

    bench_results = {}
    for wname, bh, num_cubes, cube_size, topk in workloads:
        N = num_cubes * cube_size
        q_b = torch.randn(bh, num_cubes, cube_size, 128, device="cuda", dtype=torch.bfloat16)
        k_b = torch.randn(bh, num_cubes, cube_size, 128, device="cuda", dtype=torch.bfloat16)
        v_b = torch.randn(bh, num_cubes, cube_size, 128, device="cuda", dtype=torch.bfloat16)

        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
            fa2_ms = bench_ms(
                lambda: F.scaled_dot_product_attention(
                    q_b.view(1, bh, N, 128), k_b.view(1, bh, N, 128), v_b.view(1, bh, N, 128)
                ),
                warmup=2, iters=6,
            )

        q_fp4, q_sf, q_pool, k_fp4, k_sf, k_pool = mod.fused_pool_quant_qk_pair(q_b, k_b)
        v_fp4, v_sf = mod.quant_transpose_v_nvfp4(v_b)

        def do_route():
            sc = torch.bmm(q_pool, k_pool.transpose(-2, -1)) * sm_scale
            _, idx = torch.topk(sc, k=topk, dim=-1)
            return idx.to(torch.int32)

        topk_i = do_route().contiguous()
        prep_ms = bench_ms(lambda: (mod.fused_pool_quant_qk_pair(q_b, k_b), mod.quant_transpose_v_nvfp4(v_b)))
        route_ms = bench_ms(do_route)

        print(f"\n[{wname}] Dense FA2 = {fa2_ms:.3f} ms | Prep = {prep_ms:.3f} ms | Route = {route_ms:.3f} ms")
        wres = {"fa2_ms": round(fa2_ms, 3), "prep_ms": round(prep_ms, 3), "route_ms": round(route_ms, 3), "variants": {}}
        for vid, vname in variant_names.items():
            fine_ms = bench_ms(
                lambda: mod.vsqa_fine_nvfp4_variant(q_fp4, q_sf, k_fp4, k_sf, v_fp4, v_sf, topk_i, sm_scale, vid)
            )
            tot_ms = prep_ms + route_ms + fine_ms
            spd = fa2_ms / tot_ms
            tflops = (0.10 * 4.0 * bh * N * N * 128) / (fine_ms * 1e-3) / 1e12
            print(f"  {vname:24s} | fine={fine_ms:7.3f} ms ({tflops:6.1f} TFLOPS) | total={tot_ms:7.3f} ms ({spd:5.2f}x vs FA2)")
            wres["variants"][vname] = {
                "fine_ms": round(fine_ms, 3),
                "tflops": round(tflops, 1),
                "total_ms": round(tot_ms, 3),
                "speedup_vs_fa2": round(spd, 2),
            }
        bench_results[wname] = wres
        del q_b, k_b, v_b, q_fp4, q_sf, k_fp4, k_sf, v_fp4, v_sf
        torch.cuda.empty_cache()

    out = {"correctness": correctness, "benchmarks": bench_results}
    print("\nJUDGE_V3_JSON_START")
    print(json.dumps(out, indent=2))
    print("JUDGE_V3_JSON_END")
    return out


@app.local_entrypoint()
def main():
    judge_vsqa.remote(KERNEL_SRC.read_text())
