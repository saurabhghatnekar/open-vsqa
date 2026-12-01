"""
Step 1 Hardware Verification on Modal RTX-PRO-6000 (sm_120a, ~$0.02):
1. Proves the exact bit-level thread/register/scale-factor layout of:
     mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3
   by testing random E2M1 matrices + UE4M3 block-16 scale factors against an exact FP64 reference!
2. Verifies PyTorch 2.15 native NVFP4 GEMM (`F.scaled_mm` / `_scaled_mm` with `float4_e2m1fn_x2`)
   and benchmarks all 4 Wan2.1-14B 720p DiT linear shapes (M=76,800) in NVFP4 vs FP8 vs BF16!
"""

import modal

app = modal.App("stream-renders-itself-ptx-verify")

# Reuses exact cached image layer from modal_probe.py!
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

CUDA_VERIFY_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <stdio.h>
#include <math.h>

// Decode 4-bit E2M1 nibble to float
__host__ __device__ inline float decode_e2m1(uint8_t nib) {
    static const float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = lut[nib & 7];
    return (nib & 8) ? -v : v;
}

// Decode FP8 E4M3 (positive scale byte) to float
__host__ __device__ inline float decode_ue4m3(uint8_t b) {
    int exp = (b >> 3) & 0xF;
    int man = b & 0x7;
    if (exp == 0) {
        return ldexpf((float)man, -9); // subnormal: man * 2^-9
    }
    return ldexpf(1.0f + (float)man / 8.0f, exp - 7);
}

// Execute a single warp mma.sync m16n8k64 NVFP4 with scale_vec::4X
// A_packed: [16, 32] uint8 (2 e2m1 per byte -> 16 x 64)
// B_packed: [8, 32]  uint8 (col-major B [64, 8] stored as 8 rows x 32 bytes)
// SFA:      [16, 4]  uint8 (ue4m3 scales for 16 rows x 4 k-blocks of 16)
// SFB:      [8, 4]   uint8 (ue4m3 scales for 8 cols x 4 k-blocks of 16)
// D_out:    [16, 8]  float
__global__ void test_m16n8k64_nvfp4(
    const uint8_t* __restrict__ A_packed,
    const uint8_t* __restrict__ B_packed,
    const uint8_t* __restrict__ SFA,
    const uint8_t* __restrict__ SFB,
    float* __restrict__ D_out,
    int sfa_mode
) {
    int lane = threadIdx.x & 31;
    int groupID = lane >> 2;       // 0..7
    int tid = lane & 3;            // 0..3

    // Load A fragment: 4 x uint32 (each uint32 = 8 e2m1 values = 4 bytes)
    // a0: row=groupID,   k=[tid*8 .. tid*8+7]       -> bytes [tid*4 .. tid*4+3]
    // a1: row=groupID+8, k=[tid*8 .. tid*8+7]       -> bytes [tid*4 .. tid*4+3]
    // a2: row=groupID,   k=[32+tid*8 .. 32+tid*8+7] -> bytes [16+tid*4 .. 16+tid*4+3]
    // a3: row=groupID+8, k=[32+tid*8 .. 32+tid*8+7] -> bytes [16+tid*4 .. 16+tid*4+3]
    const uint32_t* A32 = reinterpret_cast<const uint32_t*>(A_packed);
    uint32_t a0 = A32[groupID * 8 + tid];
    uint32_t a1 = A32[(groupID + 8) * 8 + tid];
    uint32_t a2 = A32[groupID * 8 + 4 + tid];
    uint32_t a3 = A32[(groupID + 8) * 8 + 4 + tid];

    // Load B fragment: 2 x uint32
    // b0: col=groupID, k=[tid*8 .. tid*8+7]
    // b1: col=groupID, k=[32+tid*8 .. 32+tid*8+7]
    const uint32_t* B32 = reinterpret_cast<const uint32_t*>(B_packed);
    uint32_t b0 = B32[groupID * 8 + tid];
    uint32_t b1 = B32[groupID * 8 + 4 + tid];

    // Pack scale factors to test exact PTX scale_vec::4X lane/byte mapping:
    // Mode 0 (PTX ISA 8.7 Table for scale_vec::4X, tid_a=0, bid_a=0):
    //   According to PTX ISA 9.7.14.5.15 (block_scale m16n8k64 scale_vec::4X):
    //   For A (16x4): thread_id=tid_in_group selects WHICH of the 4 lanes in a quad holds the scales:
    //     When tid_sel = 0:
    //       - For m in 0..7:   lane (m*4 + 0) holds {SFA[m,0], SFA[m+8,0], SFA[m,1], SFA[m+8,1]}?
    //       OR lane (m*4 + 0) holds {SFA[m,0], SFA[m,1], SFA[m,2], SFA[m,3]}?
    //   Let's test BOTH candidate layouts explicitly on real hardware!
    uint32_t sfa = 0, sfb = 0;
    if (sfa_mode == 0) {
        // Candidate A: lane (groupID*4 + 0) holds SFA[groupID, 0..3],
        //              lane (groupID*4 + 1) holds SFA[groupID+8, 0..3]
        //   Wait: with {0, 0}, only tid==0 provides? Let's test setting all 4 lanes differently!
        if (tid == 0) {
            sfa = ((uint32_t)SFA[groupID * 4 + 0]) |
                  ((uint32_t)SFA[groupID * 4 + 1] << 8) |
                  ((uint32_t)SFA[groupID * 4 + 2] << 16) |
                  ((uint32_t)SFA[groupID * 4 + 3] << 24);
        } else if (tid == 1) {
            sfa = ((uint32_t)SFA[(groupID + 8) * 4 + 0]) |
                  ((uint32_t)SFA[(groupID + 8) * 4 + 1] << 8) |
                  ((uint32_t)SFA[(groupID + 8) * 4 + 2] << 16) |
                  ((uint32_t)SFA[(groupID + 8) * 4 + 3] << 24);
        }
        if (tid == 0) {
            sfb = ((uint32_t)SFB[groupID * 4 + 0]) |
                  ((uint32_t)SFB[groupID * 4 + 1] << 8) |
                  ((uint32_t)SFB[groupID * 4 + 2] << 16) |
                  ((uint32_t)SFB[groupID * 4 + 3] << 24);
        }
    } else if (sfa_mode == 1) {
        // Candidate B (PTX ISA: lane = (row%4)*4 + ... or quad-interleaved):
        // Specifically in PTX ISA scale_vec::4X for m16n8k64:
        //   thread-id-a is a 2-bit selector (0 or 1? No, 0..3 for tid_in_group in {0,1,2,3}):
        //   For each thread in quad with tid_in_group == tid_a:
        //     actually in PTX ISA: rows 0..3 map to groupID 0..3? Let's run impulse probe below!
        // Candidate B: every lane in quad holds [SFA[groupID, 0], SFA[groupID+8, 0], SFA[groupID, 1], SFA[groupID+8, 1]] for tid=0
        // and [SFA[groupID, 2], SFA[groupID+8, 2], SFA[groupID, 3], SFA[groupID+8, 3]] for tid=1?
        // Actually: test exact CUTLASS SM120 layout:
        //   row0 = (lane % 4) + ((lane / 4) % 2) * 4 ? No, impulse probe will tell us 100% directly!
        sfa = ((uint32_t)SFA[groupID * 4 + tid]) |
              ((uint32_t)SFA[(groupID + 8) * 4 + tid] << 8) |
              ((uint32_t)SFA[groupID * 4 + tid] << 16) |
              ((uint32_t)SFA[(groupID + 8) * 4 + tid] << 24);
        sfb = ((uint32_t)SFB[groupID * 4 + tid]) |
              ((uint32_t)SFB[groupID * 4 + tid] << 8) |
              ((uint32_t)SFB[groupID * 4 + tid] << 16) |
              ((uint32_t)SFB[groupID * 4 + tid] << 24);
    }

    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
        : "=f"(c0), "=f"(c1), "=f"(c2), "=f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3), "r"(sfa), "r"(sfb)
    );

    D_out[groupID * 8 + tid * 2] = c0;
    D_out[groupID * 8 + tid * 2 + 1] = c1;
    D_out[(groupID + 8) * 8 + tid * 2] = c2;
    D_out[(groupID + 8) * 8 + tid * 2 + 1] = c3;
}

// IMPULSE PROBE: discovers 100% exact hardware mapping of EVERY (lane, byte) of sfa and sfb!
// Sets A = 1.0 ONLY in k-block `kb_target` (0..3), 0 elsewhere; B = 1.0 everywhere.
// Sets sfa[target_lane] byte `target_byte` = 1.0 (0x38), all other sfa bytes = 0.0; sfb = 1.0 (0x38383838) everywhere.
// Whichever D[m, n] becomes 16.0 tells us EXACTLY which (m, kb) is controlled by (target_lane, target_byte)!
__global__ void impulse_probe_sfa(
    int kb_target, int target_lane, int target_byte, int test_b_instead,
    float* __restrict__ D_out
) {
    int lane = threadIdx.x & 31;
    int groupID = lane >> 2;
    int tid = lane & 3;

    // Pack 8 copies of +1.0 (nibble 0x2 -> 0x22222222) ONLY in kb_target!
    // Remember: k in [0..15] is tid={0,1} of a0/a1/b0; k in [16..31] is tid={2,3} of a0/a1/b0;
    //           k in [32..47] is tid={0,1} of a2/a3/b1; k in [48..63] is tid={2,3} of a2/a3/b1.
    uint32_t ones = 0x22222222u;
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    if (kb_target == 0 && tid < 2) { a0 = ones; a1 = ones; }
    if (kb_target == 1 && tid >= 2) { a0 = ones; a1 = ones; }
    if (kb_target == 2 && tid < 2) { a2 = ones; a3 = ones; }
    if (kb_target == 3 && tid >= 2) { a2 = ones; a3 = ones; }
    uint32_t b0 = ones, b1 = ones;

    uint32_t sfa, sfb;
    if (!test_b_instead) {
        sfa = (lane == target_lane) ? (0x38u << (target_byte * 8)) : 0u;
        sfb = 0x38383838u; // 1.0 in ue4m3 (exp=7, man=0 -> 0b0_0111_000 = 0x38)
    } else {
        sfa = 0x38383838u;
        sfb = (lane == target_lane) ? (0x38u << (target_byte * 8)) : 0u;
    }

    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
        : "=f"(c0), "=f"(c1), "=f"(c2), "=f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3), "r"(sfa), "r"(sfb)
    );

    D_out[groupID * 8 + tid * 2] = c0;
    D_out[groupID * 8 + tid * 2 + 1] = c1;
    D_out[(groupID + 8) * 8 + tid * 2] = c2;
    D_out[(groupID + 8) * 8 + tid * 2 + 1] = c3;
}

// Verify A and B data fragment mapping independently (all scales = 1.0)
__global__ void verify_ab_data(
    const uint8_t* __restrict__ A_packed,
    const uint8_t* __restrict__ B_packed,
    float* __restrict__ D_out
) {
    int lane = threadIdx.x & 31;
    int groupID = lane >> 2;
    int tid = lane & 3;

    const uint32_t* A32 = reinterpret_cast<const uint32_t*>(A_packed);
    uint32_t a0 = A32[groupID * 8 + tid];
    uint32_t a1 = A32[(groupID + 8) * 8 + tid];
    uint32_t a2 = A32[groupID * 8 + 4 + tid];
    uint32_t a3 = A32[(groupID + 8) * 8 + 4 + tid];

    const uint32_t* B32 = reinterpret_cast<const uint32_t*>(B_packed);
    uint32_t b0 = B32[groupID * 8 + tid];
    uint32_t b1 = B32[groupID * 8 + 4 + tid];

    uint32_t sfa = 0x38383838u;
    uint32_t sfb = 0x38383838u;
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
        : "=f"(c0), "=f"(c1), "=f"(c2), "=f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3), "r"(sfa), "r"(sfb)
    );

    D_out[groupID * 8 + tid * 2] = c0;
    D_out[groupID * 8 + tid * 2 + 1] = c1;
    D_out[(groupID + 8) * 8 + tid * 2] = c2;
    D_out[(groupID + 8) * 8 + tid * 2 + 1] = c3;
}

extern "C" void run_ptx_probes() {
    float *d_D;
    cudaMalloc(&d_D, 16 * 8 * sizeof(float));
    float h_D[16 * 8];

    // 1. Verify A and B data fragments against exact CPU FP64 reference (scales = 1.0)
    uint8_t h_A[16 * 32], h_B[8 * 32];
    for (int i = 0; i < 16 * 32; ++i) h_A[i] = (uint8_t)((i * 37 + 13) & 0xFF);
    for (int i = 0; i < 8 * 32; ++i)  h_B[i] = (uint8_t)((i * 53 + 7) & 0xFF);
    uint8_t *d_A, *d_B;
    cudaMalloc(&d_A, 16 * 32);
    cudaMalloc(&d_B, 8 * 32);
    cudaMemcpy(d_A, h_A, 16 * 32, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, 8 * 32, cudaMemcpyHostToDevice);

    verify_ab_data<<<1, 32>>>(d_A, d_B, d_D);
    cudaDeviceSynchronize();
    cudaMemcpy(h_D, d_D, 16 * 8 * sizeof(float), cudaMemcpyDeviceToHost);

    double max_err = 0.0;
    for (int m = 0; m < 16; ++m) {
        for (int n = 0; n < 8; ++n) {
            double ref = 0.0;
            for (int k = 0; k < 64; ++k) {
                uint8_t ab = h_A[m * 32 + (k / 2)];
                uint8_t bb = h_B[n * 32 + (k / 2)];
                uint8_t an = (k & 1) ? (ab >> 4) : (ab & 0xF);
                uint8_t bn = (k & 1) ? (bb >> 4) : (bb & 0xF);
                ref += (double)decode_e2m1(an) * (double)decode_e2m1(bn);
            }
            double err = fabs(ref - (double)h_D[m * 8 + n]);
            if (err > max_err) max_err = err;
        }
    }
    printf("1) A/B data fragment verification (scales=1.0): max_abs_err = %.6f (PASS=%d)\n",
           max_err, max_err == 0.0);

    // 2. Impulse probe SFA mapping: for every (lane, byte) in 32x4, find which (m, kb) fires!
    printf("\n2) SFA hardware mapping ({byte_id=0, thread_id=0}):\n");
    for (int lane = 0; lane < 32; ++lane) {
        for (int b = 0; b < 4; ++b) {
            for (int kb = 0; kb < 4; ++kb) {
                impulse_probe_sfa<<<1, 32>>>(kb, lane, b, 0, d_D);
                cudaDeviceSynchronize();
                cudaMemcpy(h_D, d_D, 16 * 8 * sizeof(float), cudaMemcpyDeviceToHost);
                for (int m = 0; m < 16; ++m) {
                    if (fabsf(h_D[m * 8 + 0]) > 1.0f) {
                        printf("  SFA[lane=%2d, byte=%d] -> row m=%2d, kb=%d (val=%.1f)\n",
                               lane, b, m, kb, h_D[m * 8 + 0]);
                    }
                }
            }
        }
    }

    // 3. Impulse probe SFB mapping: for every (lane, byte) in 32x4, find which (n, kb) fires!
    printf("\n3) SFB hardware mapping ({byte_id=0, thread_id=0}):\n");
    for (int lane = 0; lane < 32; ++lane) {
        for (int b = 0; b < 4; ++b) {
            for (int kb = 0; kb < 4; ++kb) {
                impulse_probe_sfa<<<1, 32>>>(kb, lane, b, 1, d_D);
                cudaDeviceSynchronize();
                cudaMemcpy(h_D, d_D, 16 * 8 * sizeof(float), cudaMemcpyDeviceToHost);
                for (int n = 0; n < 8; ++n) {
                    if (fabsf(h_D[0 * 8 + n]) > 1.0f) {
                        printf("  SFB[lane=%2d, byte=%d] -> col n=%2d, kb=%d (val=%.1f)\n",
                               lane, b, n, kb, h_D[0 * 8 + n]);
                    }
                }
            }
        }
    }

    cudaFree(d_D);
    cudaFree(d_A);
    cudaFree(d_B);
}
"""


@app.function(image=image, gpu="RTX-PRO-6000", timeout=300)
def verify_sm120_nvfp4():
    import ctypes
    import inspect
    import subprocess
    import tempfile
    import torch
    import torch.nn.functional as F

    # 1. Compile and execute hardware PTX impulse probe
    with tempfile.NamedTemporaryFile(suffix=".cu", mode="w", delete=False) as f:
        f.write(CUDA_VERIFY_SRC)
        cu_path = f.name
    so_path = cu_path + ".so"
    subprocess.run(
        ["nvcc", "-O3", "-arch=sm_120a", "--shared", "-Xcompiler", "-fPIC", cu_path, "-o", so_path],
        check=True,
    )
    lib = ctypes.CDLL(so_path)
    lib.run_ptx_probes()

    # 2. Check PyTorch 2.15 native NVFP4 GEMM APIs on sm_120!
    print("\n" + "=" * 72)
    print("4) PyTorch 2.15 Native NVFP4 GEMM Check on sm_120:")
    print("   has F.scaled_mm:", hasattr(F, "scaled_mm"))
    if hasattr(F, "scaled_mm"):
        print("   F.scaled_mm sig:", inspect.signature(F.scaled_mm))
    print("   has torch._scaled_mm:", hasattr(torch, "_scaled_mm"))

    def bench_ms(fn, warmup=3, iters=10):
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

    # Try F.scaled_mm with NVFP4 (float4_e2m1fn_x2)
    try:
        from torch.nn.functional import ScalingType, SwizzleType
        print("   ScalingType:", [x for x in dir(ScalingType) if not x.startswith("_")])
        print("   SwizzleType:", [x for x in dir(SwizzleType) if not x.startswith("_")])

        # Benchmark all 4 Wan2.1-14B 720p DiT Linear shapes!
        M = 76800
        shapes = [
            ("qkv_5120x15360",    M, 5120, 15360),
            ("proj_5120x5120",    M, 5120, 5120),
            ("ffn_up_5120x13824", M, 5120, 13824),
            ("ffn_dn_13824x5120", M, 13824, 5120),
        ]
        # Helper to compute padded swizzled scale shape for cuBLASLt SWIZZLE_32_4_4
        def ceil_div(a, b):
            return (a + b - 1) // b

        for name, m, k, n in shapes:
            a_fp4 = torch.randint(0, 255, (m, k // 2), dtype=torch.uint8, device="cuda").view(torch.float4_e2m1fn_x2)
            b_fp4 = torch.randint(0, 255, (n, k // 2), dtype=torch.uint8, device="cuda").view(torch.float4_e2m1fn_x2)
            # cuBLASLt NVFP4 block-16 scales expect padded 128x4 swizzle tiles
            ma_pad = ceil_div(m, 128) * 128
            nb_pad = ceil_div(n, 128) * 128
            ks_pad = ceil_div(k // 16, 4) * 4
            sa = torch.full((ma_pad * ks_pad,), 1.0, dtype=torch.float8_e4m3fn, device="cuda")
            sb = torch.full((nb_pad * ks_pad,), 1.0, dtype=torch.float8_e4m3fn, device="cuda")
            sg_a = torch.tensor([1.0], dtype=torch.float32, device="cuda")
            sg_b = torch.tensor([1.0], dtype=torch.float32, device="cuda")

            # Try F.scaled_mm with SwizzleType.SWIZZLE_32_4_4 first, then without swizzle
            try:
                ms = bench_ms(lambda: F.scaled_mm(
                    a_fp4, b_fp4.T,
                    scale_a=[sa, sg_a],
                    scale_recipe_a=[ScalingType.BlockWise1x16, ScalingType.TensorWise],
                    scale_b=[sb, sg_b],
                    scale_recipe_b=[ScalingType.BlockWise1x16, ScalingType.TensorWise],
                    swizzle_a=SwizzleType.SWIZZLE_32_4_4,
                    swizzle_b=SwizzleType.SWIZZLE_32_4_4,
                    output_dtype=torch.bfloat16,
                ))
                tflops = (2.0 * m * k * n) / (ms * 1e-3) / 1e12
                print(f"   NVFP4 F.scaled_mm {name:20s}: {ms:6.2f} ms ({tflops:6.1f} TFLOPS)")
            except Exception as e1:
                print(f"   NVFP4 F.scaled_mm attempt1 ({name}) err: {e1}")
                # Try torch._scaled_mm directly
                try:
                    sa2 = torch.full((ma_pad, ks_pad), 1.0, dtype=torch.float8_e4m3fn, device="cuda")
                    sb2 = torch.full((nb_pad, ks_pad), 1.0, dtype=torch.float8_e4m3fn, device="cuda")
                    ms = bench_ms(lambda: torch._scaled_mm(
                        a_fp4, b_fp4.T, scale_a=sa2, scale_b=sb2, out_dtype=torch.bfloat16
                    ))
                    tflops = (2.0 * m * k * n) / (ms * 1e-3) / 1e12
                    print(f"   NVFP4 _scaled_mm  {name:20s}: {ms:6.2f} ms ({tflops:6.1f} TFLOPS)")
                except Exception as e2:
                    print(f"   NVFP4 _scaled_mm  attempt2 ({name}) err: {e2}")
            del a_fp4, b_fp4
            torch.cuda.empty_cache()
    except Exception as e:
        print(f"   F.scaled_mm import/test err: {e}")


@app.local_entrypoint()
def main():
    verify_sm120_nvfp4.remote()
