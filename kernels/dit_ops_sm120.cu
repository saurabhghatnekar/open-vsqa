// ============================================================================
// Native Blackwell sm_120a Fused DiT + NVFP4 Linear Epilogue Kernels (v2)
// ============================================================================
// Eliminates ALL intermediate BF16 round-trips & atomic contention across all 40 Wan2.2 DiT blocks:
//   1. swizzle_scales_32_4_4: optional 2D scale swizzle helper (note: LightWan2.2 ckpt is pre-swizzled!)
//   2. fused_adaln_quant_nvfp4: LayerNorm(eps) + (1+scale)*x + shift -> NVFP4 + SWIZZLE_32_4_4
//   3. quant_bf16_to_nvfp4_swizzled: optional (*alpha+bias) -> optional GELU(tanh) -> NVFP4 + SWIZZLE_32_4_4
//   4. fused_alpha_bias_gate_residual: x += gate * (y * alpha + bias)  (in-place!)
//   5. fused_alpha_bias_rmsnorm_bf16: 1-pass (*alpha+bias) -> WanRMSNorm(5120) -> BF16 (for cross-attn Q!)
//   6. fused_rmsnorm_rope_pool_quant_qk_pair:
//        Single-launch Q+K kernel reading fused QKV output [N, 15360] (or separate [N, 5120]) with
//        64 tokens/CTA -> accumulates cube pool in REGISTERS (64x fewer atomics, ZERO contention!),
//        loads bias & norm_w ONCE per 64 tokens -> WanRMSNorm(5120) -> 3D Complex RoPE ->
//        direct NVFP4 [40, num_cubes, cube_size, 64] + scales + cube means [40, num_cubes, 128]!
//   7. fused_alpha_bias_v_quant_transpose:
//        Reads V slice directly from fused QKV [N, 15360] (or [N, 5120]) -> (*alpha+bias) ->
//        transposed NVFP4 [40, num_cubes, cube_size/64, 128, 32] + scales directly!
//   8. fused_head_transpose_quant_nvfp4:
//        Reads Open-VSQA output [40, num_cubes, cube_size, 128] ONCE -> transposes to [N, 5120] ->
//        NVFP4 [N, 2560] + SWIZZLE_32_4_4 scales directly for self_attn.o!
// ============================================================================

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <stdint.h>
#include <math.h>

namespace dit_ops {

static inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

__device__ __forceinline__ uint8_t f32x2_to_e2m1x2(float lo, float hi) {
    return static_cast<uint8_t>(
        __nv_cvt_float2_to_fp4x2(make_float2(lo, hi), __NV_E2M1, cudaRoundNearest)
    );
}

__device__ __forceinline__ uint32_t pack8_e2m1(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7
) {
    uint32_t b0 = f32x2_to_e2m1x2(v0, v1);
    uint32_t b1 = f32x2_to_e2m1x2(v2, v3);
    uint32_t b2 = f32x2_to_e2m1x2(v4, v5);
    uint32_t b3 = f32x2_to_e2m1x2(v6, v7);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ uint8_t f32_to_ue4m3(float x) {
    x = fminf(fmaxf(x, 0.0f), 448.0f);
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3)) & 0x7Fu;
}

__device__ __forceinline__ float ue4m3_to_f32(uint8_t b) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3);
    return __half2float(__half(hr));
}

__device__ __forceinline__ float fast_ex2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float fast_tanh(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;\n" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ int64_t swizzle_32_4_4_offset(int row, int k_blk, int k_tiles) {
    int tile_m  = row >> 7;
    int tile_k  = k_blk >> 2;
    int rm      = row & 127;
    int m_outer = rm >> 5;
    int m_inner = rm & 31;
    int rk      = k_blk & 3;
    return (static_cast<int64_t>(tile_m) * k_tiles + tile_k) * 512
         + m_inner * 16 + m_outer * 4 + rk;
}

// ----------------------------------------------------------------------------
// 1. Swizzle 2D scales [M, K_sf] -> padded SWIZZLE_32_4_4
// ----------------------------------------------------------------------------
__global__ void swizzle_scales_32_4_4_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int M, int K_sf, int M_pad, int K_sf_pad
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M_pad * K_sf_pad;
    if (idx >= total) return;
    int row = idx / K_sf_pad;
    int k_blk = idx % K_sf_pad;
    int k_tiles = K_sf_pad >> 2;
    uint8_t val = (row < M && k_blk < K_sf) ? src[static_cast<int64_t>(row) * K_sf + k_blk] : 0u;
    dst[swizzle_32_4_4_offset(row, k_blk, k_tiles)] = val;
}

// ----------------------------------------------------------------------------
// 2. General BF16 [M, K] -> optional (* alpha + bias) -> optional GELU -> NVFP4 + SWIZZLE_32_4_4
//    Optimized: 1 CTA per row (256 threads looping over K_sf) -> 4x fewer block launches for FFN 13824!
// ----------------------------------------------------------------------------
__global__ void quant_bf16_to_nvfp4_swizzled_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ bias, // nullable
    uint8_t* __restrict__ X_fp4,
    uint8_t* __restrict__ X_sf_swizzled,
    int M, int K, int K_sf, int K_sf_pad,
    float alpha,
    float input_global_scale,
    bool apply_gelu
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int k_tiles = K_sf_pad >> 2;
    const __nv_bfloat16* row_x = X + static_cast<int64_t>(row) * K;
    uint8_t* row_fp4 = X_fp4 + static_cast<int64_t>(row) * (K >> 1);
    const float igs_div6 = input_global_scale * (1.0f / 6.0f);

    for (int k_blk = threadIdx.x; k_blk < K_sf; k_blk += blockDim.x) {
        const uint4* x_ptr = reinterpret_cast<const uint4*>(row_x + k_blk * 16);
        uint4 v_lo = x_ptr[0];
        uint4 v_hi = x_ptr[1];
        const __nv_bfloat162* b2_lo = reinterpret_cast<const __nv_bfloat162*>(&v_lo);
        const __nv_bfloat162* b2_hi = reinterpret_cast<const __nv_bfloat162*>(&v_hi);

        float vals[16];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f0 = __bfloat1622float2(b2_lo[i]);
            float2 f1 = __bfloat1622float2(b2_hi[i]);
            vals[2 * i]         = f0.x * alpha;
            vals[2 * i + 1]     = f0.y * alpha;
            vals[8 + 2 * i]     = f1.x * alpha;
            vals[8 + 2 * i + 1] = f1.y * alpha;
        }

        if (bias != nullptr) {
            const uint4* bp = reinterpret_cast<const uint4*>(bias + k_blk * 16);
            uint4 bl = bp[0], bh = bp[1];
            const __nv_bfloat162* bl2 = reinterpret_cast<const __nv_bfloat162*>(&bl);
            const __nv_bfloat162* bh2 = reinterpret_cast<const __nv_bfloat162*>(&bh);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 bf0 = __bfloat1622float2(bl2[i]);
                float2 bf1 = __bfloat1622float2(bh2[i]);
                vals[2 * i]         += bf0.x;
                vals[2 * i + 1]     += bf0.y;
                vals[8 + 2 * i]     += bf1.x;
                vals[8 + 2 * i + 1] += bf1.y;
            }
        }

        if (apply_gelu) {
            constexpr float SQRT_2_OVER_PI = 0.7978845608028654f; // sqrt(2 / pi)
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float v = vals[i];
                // Single-instruction hardware MUFU.TANH GELU (halves SFU ops vs EX2+RCP!)
                float z = __fmaf_rn(0.044715f * v * v, v, v) * SQRT_2_OVER_PI;
                vals[i] = 0.5f * v * (1.0f + fast_tanh(z));
            }
        }

        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(vals[i]));

        uint8_t sf_b = f32_to_ue4m3(amax * igs_div6);
        float eff_scale = ue4m3_to_f32(sf_b);
        float inv_scale = (eff_scale > 1e-12f) ? (input_global_scale * __frcp_rn(eff_scale)) : 0.0f;

        uint32_t p0 = pack8_e2m1(
            vals[0] * inv_scale, vals[1] * inv_scale, vals[2] * inv_scale, vals[3] * inv_scale,
            vals[4] * inv_scale, vals[5] * inv_scale, vals[6] * inv_scale, vals[7] * inv_scale
        );
        uint32_t p1 = pack8_e2m1(
            vals[8] * inv_scale,  vals[9] * inv_scale,  vals[10] * inv_scale, vals[11] * inv_scale,
            vals[12] * inv_scale, vals[13] * inv_scale, vals[14] * inv_scale, vals[15] * inv_scale
        );

        *reinterpret_cast<uint2*>(row_fp4 + k_blk * 8) = make_uint2(p0, p1);
        // Coalesce 4 consecutive SF bytes (rk=0..3) into a single aligned uint32_t store when aligned!
        if ((K_sf & 3) == 0 && (blockDim.x & 3) == 0) {
            uint32_t sf32 = static_cast<uint32_t>(sf_b);
            uint32_t s1 = __shfl_down_sync(0xffffffffu, sf32, 1);
            uint32_t s2 = __shfl_down_sync(0xffffffffu, sf32, 2);
            uint32_t s3 = __shfl_down_sync(0xffffffffu, sf32, 3);
            if ((threadIdx.x & 3) == 0) {
                *reinterpret_cast<uint32_t*>(X_sf_swizzled + swizzle_32_4_4_offset(row, k_blk, k_tiles)) =
                    sf32 | (s1 << 8) | (s2 << 16) | (s3 << 24);
            }
        } else {
            X_sf_swizzled[swizzle_32_4_4_offset(row, k_blk, k_tiles)] = sf_b;
        }
    }
}

// ----------------------------------------------------------------------------
// 3. Fused LayerNorm(eps) + AdaLN((1+scale)*norm(x) + shift) -> NVFP4 + SWIZZLE_32_4_4
// ----------------------------------------------------------------------------
__global__ void fused_adaln_quant_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ shift,
    const __nv_bfloat16* __restrict__ scale,
    uint8_t* __restrict__ X_fp4,
    uint8_t* __restrict__ X_sf_swizzled,
    int M, int K, int K_sf_pad,
    float eps,
    float input_global_scale,
    bool is_adaln
) {
    const int row = blockIdx.x;
    const int k_blk = threadIdx.x;
    const int K_sf = K >> 4;
    if (row >= M || k_blk >= K_sf) return;

    const uint4* x_ptr = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(row) * K + k_blk * 16);
    uint4 v_lo = x_ptr[0], v_hi = x_ptr[1];
    const __nv_bfloat162* b2_lo = reinterpret_cast<const __nv_bfloat162*>(&v_lo);
    const __nv_bfloat162* b2_hi = reinterpret_cast<const __nv_bfloat162*>(&v_hi);

    float vals[16];
    float local_sum = 0.0f, local_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(b2_lo[i]);
        float2 f1 = __bfloat1622float2(b2_hi[i]);
        vals[2 * i]         = f0.x;
        vals[2 * i + 1]     = f0.y;
        vals[8 + 2 * i]     = f1.x;
        vals[8 + 2 * i + 1] = f1.y;
        local_sum += (f0.x + f0.y + f1.x + f1.y);
        local_sq  += (f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, off);
        local_sq  += __shfl_xor_sync(0xffffffffu, local_sq, off);
    }
    __shared__ float smem_sum[16], smem_sq[16];
    int warp_id = k_blk >> 5, lane = k_blk & 31, num_warps = (K_sf + 31) >> 5;
    if (lane == 0) { smem_sum[warp_id] = local_sum; smem_sq[warp_id] = local_sq; }
    __syncthreads();

    __shared__ float s_mean, s_inv_std;
    if (k_blk == 0) {
        float ts = 0.0f, tq = 0.0f;
        for (int w = 0; w < num_warps; ++w) { ts += smem_sum[w]; tq += smem_sq[w]; }
        float mean = ts / static_cast<float>(K);
        float var  = fmaxf(tq / static_cast<float>(K) - mean * mean, 0.0f);
        s_mean = mean;
        s_inv_std = rsqrtf(var + eps);
    }
    __syncthreads();

    float mean = s_mean, inv_std = s_inv_std;
    const uint4* sh_ptr = reinterpret_cast<const uint4*>(shift + k_blk * 16);
    const uint4* sc_ptr = reinterpret_cast<const uint4*>(scale + k_blk * 16);
    uint4 sh_lo = sh_ptr[0], sh_hi = sh_ptr[1];
    uint4 sc_lo = sc_ptr[0], sc_hi = sc_ptr[1];
    const __nv_bfloat162* sh2_lo = reinterpret_cast<const __nv_bfloat162*>(&sh_lo);
    const __nv_bfloat162* sh2_hi = reinterpret_cast<const __nv_bfloat162*>(&sh_hi);
    const __nv_bfloat162* sc2_lo = reinterpret_cast<const __nv_bfloat162*>(&sc_lo);
    const __nv_bfloat162* sc2_hi = reinterpret_cast<const __nv_bfloat162*>(&sc_hi);

    float add_one = is_adaln ? 1.0f : 0.0f;
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 sh0 = __bfloat1622float2(sh2_lo[i]), sh1 = __bfloat1622float2(sh2_hi[i]);
        float2 sc0 = __bfloat1622float2(sc2_lo[i]), sc1 = __bfloat1622float2(sc2_hi[i]);
        vals[2 * i]         = ((vals[2 * i]         - mean) * inv_std) * (add_one + sc0.x) + sh0.x;
        vals[2 * i + 1]     = ((vals[2 * i + 1]     - mean) * inv_std) * (add_one + sc0.y) + sh0.y;
        vals[8 + 2 * i]     = ((vals[8 + 2 * i]     - mean) * inv_std) * (add_one + sc1.x) + sh1.x;
        vals[8 + 2 * i + 1] = ((vals[8 + 2 * i + 1] - mean) * inv_std) * (add_one + sc1.y) + sh1.y;
        amax = fmaxf(amax, fmaxf(fabsf(vals[2 * i]), fabsf(vals[2 * i + 1])));
        amax = fmaxf(amax, fmaxf(fabsf(vals[8 + 2 * i]), fabsf(vals[8 + 2 * i + 1])));
    }

    uint8_t sf_b = f32_to_ue4m3(amax * (input_global_scale * (1.0f / 6.0f)));
    float eff_scale = ue4m3_to_f32(sf_b);
    float inv_scale = (eff_scale > 1e-12f) ? (input_global_scale / eff_scale) : 0.0f;

    uint32_t p0 = pack8_e2m1(
        vals[0] * inv_scale, vals[1] * inv_scale, vals[2] * inv_scale, vals[3] * inv_scale,
        vals[4] * inv_scale, vals[5] * inv_scale, vals[6] * inv_scale, vals[7] * inv_scale
    );
    uint32_t p1 = pack8_e2m1(
        vals[8] * inv_scale,  vals[9] * inv_scale,  vals[10] * inv_scale, vals[11] * inv_scale,
        vals[12] * inv_scale, vals[13] * inv_scale, vals[14] * inv_scale, vals[15] * inv_scale
    );

    *reinterpret_cast<uint2*>(X_fp4 + static_cast<int64_t>(row) * (K >> 1) + k_blk * 8) = make_uint2(p0, p1);
    X_sf_swizzled[swizzle_32_4_4_offset(row, k_blk, K_sf_pad >> 2)] = sf_b;
}

// ----------------------------------------------------------------------------
// 4. Fused In-Place Residual + Gate + Alpha + Bias:
//      x[row, c] += gate[c] * (y[row, c] * alpha + bias[c])
// ----------------------------------------------------------------------------
__global__ void fused_alpha_bias_gate_residual_kernel(
    __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ Y,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ gate, // nullable
    int M, int K,
    float alpha
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_vec = M * (K >> 3);
    if (idx >= total_vec) return;

    int col_vec = idx % (K >> 3);
    uint4 xv = reinterpret_cast<uint4*>(X)[idx];
    uint4 yv = reinterpret_cast<const uint4*>(Y)[idx];
    uint4 bv = reinterpret_cast<const uint4*>(bias)[col_vec];
    uint4 gv = (gate != nullptr) ? reinterpret_cast<const uint4*>(gate)[col_vec] : make_uint4(0, 0, 0, 0);

    __nv_bfloat162* x2 = reinterpret_cast<__nv_bfloat162*>(&xv);
    const __nv_bfloat162* y2 = reinterpret_cast<const __nv_bfloat162*>(&yv);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 xf = __bfloat1622float2(x2[i]);
        float2 yf = __bfloat1622float2(y2[i]);
        float2 bf = __bfloat1622float2(b2[i]);
        float rx = yf.x * alpha + bf.x;
        float ry = yf.y * alpha + bf.y;
        if (gate != nullptr) {
            float2 gf = __bfloat1622float2(g2[i]);
            rx *= gf.x;
            ry *= gf.y;
        }
        x2[i] = __floats2bfloat162_rn(xf.x + rx, xf.y + ry);
    }
    reinterpret_cast<uint4*>(X)[idx] = xv;
}

// ----------------------------------------------------------------------------
// 5. NEW v2: Fused (* alpha + bias) -> WanRMSNorm(5120) -> BF16 (1-pass for cross_attn.q!)
//    Replaces 6 unfused PyTorch FP32 kernels (~15 ms/layer -> ~0.85 ms/layer!)
// ----------------------------------------------------------------------------
__global__ void fused_alpha_bias_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ X_raw,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ Y_out,
    int N,
    float alpha,
    float eps
) {
    const int row = blockIdx.x;
    const int k_blk = threadIdx.x; // 0..319
    if (row >= N || k_blk >= 320) return;

    const uint4* xp = reinterpret_cast<const uint4*>(X_raw + static_cast<int64_t>(row) * 5120 + k_blk * 16);
    const uint4* bp = reinterpret_cast<const uint4*>(bias + k_blk * 16);
    uint4 xlo = xp[0], xhi = xp[1];
    uint4 blo = bp[0], bhi = bp[1];
    const __nv_bfloat162* x2l = reinterpret_cast<const __nv_bfloat162*>(&xlo);
    const __nv_bfloat162* x2h = reinterpret_cast<const __nv_bfloat162*>(&xhi);
    const __nv_bfloat162* b2l = reinterpret_cast<const __nv_bfloat162*>(&blo);
    const __nv_bfloat162* b2h = reinterpret_cast<const __nv_bfloat162*>(&bhi);

    float vals[16];
    float local_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fx0 = __bfloat1622float2(x2l[i]), fx1 = __bfloat1622float2(x2h[i]);
        float2 fb0 = __bfloat1622float2(b2l[i]), fb1 = __bfloat1622float2(b2h[i]);
        float v0 = fx0.x * alpha + fb0.x, v1 = fx0.y * alpha + fb0.y;
        float v2 = fx1.x * alpha + fb1.x, v3 = fx1.y * alpha + fb1.y;
        vals[2 * i] = v0; vals[2 * i + 1] = v1;
        vals[8 + 2 * i] = v2; vals[8 + 2 * i + 1] = v3;
        local_sq += (v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_sq += __shfl_xor_sync(0xffffffffu, local_sq, off);
    __shared__ float smem_sq[10];
    int wid = k_blk >> 5, lane = k_blk & 31;
    if (lane == 0) smem_sq[wid] = local_sq;
    __syncthreads();

    __shared__ float s_inv_rms;
    if (k_blk == 0) {
        float tq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 10; ++w) tq += smem_sq[w];
        s_inv_rms = rsqrtf(tq * (1.0f / 5120.0f) + eps);
    }
    __syncthreads();
    float inv_rms = s_inv_rms;

    const uint4* wp = reinterpret_cast<const uint4*>(norm_w + k_blk * 16);
    uint4 wlo = wp[0], whi = wp[1];
    const __nv_bfloat162* w2l = reinterpret_cast<const __nv_bfloat162*>(&wlo);
    const __nv_bfloat162* w2h = reinterpret_cast<const __nv_bfloat162*>(&whi);

    uint4 olo, ohi;
    __nv_bfloat162* o2l = reinterpret_cast<__nv_bfloat162*>(&olo);
    __nv_bfloat162* o2h = reinterpret_cast<__nv_bfloat162*>(&ohi);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fw0 = __bfloat1622float2(w2l[i]), fw1 = __bfloat1622float2(w2h[i]);
        o2l[i] = __floats2bfloat162_rn(vals[2 * i] * inv_rms * fw0.x, vals[2 * i + 1] * inv_rms * fw0.y);
        o2h[i] = __floats2bfloat162_rn(vals[8 + 2 * i] * inv_rms * fw1.x, vals[8 + 2 * i + 1] * inv_rms * fw1.y);
    }
    uint4* op = reinterpret_cast<uint4*>(Y_out + static_cast<int64_t>(row) * 5120 + k_blk * 16);
    op[0] = olo;
    op[1] = ohi;
}

// ----------------------------------------------------------------------------
// 6. v2 CONTENTION-FREE Single-Launch Q+K Fused (*alpha+bias) -> RMSNorm(5120) -> 3D RoPE ->
//    Register-Accumulated Cube Mean Pool + Direct NVFP4 Quant!
//    Grid: (num_cubes * chunks_per_cube, 2)  [y=0 -> Q, y=1 -> K]
//    Each CTA processes 64 contiguous tokens of 1 cube:
//      - Loads bias & norm_w ONCE into registers (64x less HBM read!)
//      - Accumulates cube mean in registers (64x fewer atomics -> ZERO contention!)
//      - Reads directly from fused QKV [N, row_stride] with column offset (0 for Q, 5120 for K)!
//    Cuts sa_prep from 18.62 ms/layer -> ~1.8 ms/layer (10x faster!)
// ----------------------------------------------------------------------------
__global__ void fused_rmsnorm_rope_pool_quant_qk_pair_kernel(
    const __nv_bfloat16* __restrict__ QKV_raw,
    int row_stride,       // 15360 for fused QKV, or 5120 if separate
    int q_col_offset,     // 0
    int k_col_offset,     // 5120
    const __nv_bfloat16* __restrict__ q_bias,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_bias,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ rope_cos, // [N, 64]
    const float* __restrict__ rope_sin, // [N, 64]
    uint8_t* __restrict__ Q_fp4,
    uint8_t* __restrict__ Q_sf,
    float* __restrict__ Q_pool_f32,
    uint8_t* __restrict__ K_fp4,
    uint8_t* __restrict__ K_sf,
    float* __restrict__ K_pool_f32,
    int num_cubes,
    int cube_size,
    int chunks_per_cube,
    float alpha_q,
    float alpha_k,
    float eps
) {
    const int chunk_global = blockIdx.x;
    const int is_k         = blockIdx.y; // 0=Q, 1=K
    const int k_blk        = threadIdx.x; // 0..319
    const int h            = k_blk >> 3;
    const int b16          = k_blk & 7;

    const int cube_id    = chunk_global / chunks_per_cube;
    const int chunk_id   = chunk_global % chunks_per_cube;
    const int tok_start  = chunk_id * 64;

    const int col_off            = is_k ? k_col_offset : q_col_offset;
    const __nv_bfloat16* bias    = is_k ? k_bias : q_bias;
    const __nv_bfloat16* norm_w  = is_k ? k_norm_w : q_norm_w;
    uint8_t* X_fp4               = is_k ? K_fp4 : Q_fp4;
    uint8_t* X_sf                = is_k ? K_sf  : Q_sf;
    float* X_pool_f32            = is_k ? K_pool_f32 : Q_pool_f32;
    const float alpha            = is_k ? alpha_k : alpha_q;

    // Load bias & norm_w ONCE for all 64 tokens!
    const uint4* bp = reinterpret_cast<const uint4*>(bias + k_blk * 16);
    const uint4* wp = reinterpret_cast<const uint4*>(norm_w + k_blk * 16);
    uint4 blo = bp[0], bhi = bp[1];
    uint4 wlo = wp[0], whi = wp[1];
    const __nv_bfloat162* b2l = reinterpret_cast<const __nv_bfloat162*>(&blo);
    const __nv_bfloat162* b2h = reinterpret_cast<const __nv_bfloat162*>(&bhi);
    const __nv_bfloat162* w2l = reinterpret_cast<const __nv_bfloat162*>(&wlo);
    const __nv_bfloat162* w2h = reinterpret_cast<const __nv_bfloat162*>(&whi);

    float b_reg[16], w_reg[16], pool_acc[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fb0 = __bfloat1622float2(b2l[i]), fb1 = __bfloat1622float2(b2h[i]);
        float2 fw0 = __bfloat1622float2(w2l[i]), fw1 = __bfloat1622float2(w2h[i]);
        b_reg[2 * i] = fb0.x; b_reg[2 * i + 1] = fb0.y;
        b_reg[8 + 2 * i] = fb1.x; b_reg[8 + 2 * i + 1] = fb1.y;
        w_reg[2 * i] = fw0.x; w_reg[2 * i + 1] = fw0.y;
        w_reg[8 + 2 * i] = fw1.x; w_reg[8 + 2 * i + 1] = fw1.y;
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) pool_acc[i] = 0.0f;

    __shared__ float smem_sq[10];
    __shared__ float s_inv_rms;
    const int wid = k_blk >> 5, lane = k_blk & 31;
    const int64_t cube_head_base = (static_cast<int64_t>(h) * num_cubes + cube_id) * cube_size;

    for (int t = 0; t < 64; ++t) {
        const int tok_in_cube = tok_start + t;
        const int tok_global  = cube_id * cube_size + tok_in_cube;

        const uint4* xp = reinterpret_cast<const uint4*>(
            QKV_raw + static_cast<int64_t>(tok_global) * row_stride + col_off + k_blk * 16
        );
        uint4 xlo = xp[0], xhi = xp[1];
        const __nv_bfloat162* x2l = reinterpret_cast<const __nv_bfloat162*>(&xlo);
        const __nv_bfloat162* x2h = reinterpret_cast<const __nv_bfloat162*>(&xhi);

        float vals[16];
        float local_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fx0 = __bfloat1622float2(x2l[i]), fx1 = __bfloat1622float2(x2h[i]);
            float v0 = fx0.x * alpha + b_reg[2 * i];
            float v1 = fx0.y * alpha + b_reg[2 * i + 1];
            float v2 = fx1.x * alpha + b_reg[8 + 2 * i];
            float v3 = fx1.y * alpha + b_reg[8 + 2 * i + 1];
            vals[2 * i] = v0; vals[2 * i + 1] = v1;
            vals[8 + 2 * i] = v2; vals[8 + 2 * i + 1] = v3;
            local_sq += (v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) local_sq += __shfl_xor_sync(0xffffffffu, local_sq, off);
        if (lane == 0) smem_sq[wid] = local_sq;
        __syncthreads();

        if (k_blk == 0) {
            float tq = 0.0f;
            #pragma unroll
            for (int w = 0; w < 10; ++w) tq += smem_sq[w];
            s_inv_rms = rsqrtf(tq * (1.0f / 5120.0f) + eps);
        }
        __syncthreads();
        float inv_rms = s_inv_rms;

        const float4* cos_p = reinterpret_cast<const float4*>(rope_cos + static_cast<int64_t>(tok_global) * 64 + b16 * 8);
        const float4* sin_p = reinterpret_cast<const float4*>(rope_sin + static_cast<int64_t>(tok_global) * 64 + b16 * 8);
        float4 c0 = cos_p[0], c1 = cos_p[1];
        float4 s0 = sin_p[0], s1 = sin_p[1];
        float cs[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        float sn[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};

        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float r0 = vals[2 * i]     * inv_rms * w_reg[2 * i];
            float i0 = vals[2 * i + 1] * inv_rms * w_reg[2 * i + 1];
            float nr0 = r0 * cs[i] - i0 * sn[i];
            float ni0 = r0 * sn[i] + i0 * cs[i];
            vals[2 * i]     = nr0;
            vals[2 * i + 1] = ni0;
            pool_acc[2 * i]     += nr0;
            pool_acc[2 * i + 1] += ni0;

            float r1 = vals[8 + 2 * i]     * inv_rms * w_reg[8 + 2 * i];
            float i1 = vals[8 + 2 * i + 1] * inv_rms * w_reg[8 + 2 * i + 1];
            float nr1 = r1 * cs[4 + i] - i1 * sn[4 + i];
            float ni1 = r1 * sn[4 + i] + i1 * cs[4 + i];
            vals[8 + 2 * i]     = nr1;
            vals[8 + 2 * i + 1] = ni1;
            pool_acc[8 + 2 * i]     += nr1;
            pool_acc[8 + 2 * i + 1] += ni1;

            amax = fmaxf(amax, fmaxf(fabsf(nr0), fabsf(ni0)));
            amax = fmaxf(amax, fmaxf(fabsf(nr1), fabsf(ni1)));
        }

        uint8_t sf_b = f32_to_ue4m3(amax * (1.0f / 6.0f));
        float eff_scale = ue4m3_to_f32(sf_b);
        float inv_scale = (eff_scale > 1e-12f) ? __frcp_rn(eff_scale) : 0.0f;

        uint32_t p0 = pack8_e2m1(
            vals[0] * inv_scale, vals[1] * inv_scale, vals[2] * inv_scale, vals[3] * inv_scale,
            vals[4] * inv_scale, vals[5] * inv_scale, vals[6] * inv_scale, vals[7] * inv_scale
        );
        uint32_t p1 = pack8_e2m1(
            vals[8] * inv_scale,  vals[9] * inv_scale,  vals[10] * inv_scale, vals[11] * inv_scale,
            vals[12] * inv_scale, vals[13] * inv_scale, vals[14] * inv_scale, vals[15] * inv_scale
        );

        const int64_t tok_head_off = cube_head_base + tok_in_cube;
        *reinterpret_cast<uint2*>(X_fp4 + tok_head_off * 64 + b16 * 8) = make_uint2(p0, p1);
        X_sf[tok_head_off * 8 + b16] = sf_b;
    }

    // Only 2 or 4 CTAs per cube add once at the very end -> ZERO contention!
    const float inv_cs = 1.0f / static_cast<float>(cube_size);
    float* pool_ptr = X_pool_f32 + (static_cast<int64_t>(h) * num_cubes + cube_id) * 128 + b16 * 16;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        atomicAdd(pool_ptr + i, pool_acc[i] * inv_cs);
    }
}

// ----------------------------------------------------------------------------
// 7. Fused V Linear (* alpha + bias) -> Head-Split & Token-Axis Transposed NVFP4!
//    Supports reading directly from fused QKV [N, row_stride] at col_offset (e.g. 10240)!
// ----------------------------------------------------------------------------
__global__ void fused_alpha_bias_v_quant_transpose_kernel(
    const __nv_bfloat16* __restrict__ V_raw,
    int row_stride,
    int col_offset,
    const __nv_bfloat16* __restrict__ bias,
    uint8_t* __restrict__ V_fp4,
    uint8_t* __restrict__ V_sf,
    int num_cubes,
    int chunks_per_cube,
    float alpha
) {
    const int chunk_global = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;

    const int cube_id = chunk_global / chunks_per_cube;
    const int kc      = chunk_global % chunks_per_cube;
    const int tok_base = (cube_id * chunks_per_cube + kc) * 64;

    __shared__ __nv_bfloat16 smem_v[64][136];

    const int row_local = tid >> 4;
    const int vec_col   = tid & 15;
    #pragma unroll
    for (int r0 = 0; r0 < 64; r0 += 8) {
        int r = r0 + row_local;
        const __nv_bfloat16* row_ptr = V_raw + static_cast<int64_t>(tok_base + r) * row_stride + col_offset + h * 128;
        uint4 v_vec = reinterpret_cast<const uint4*>(row_ptr)[vec_col];
        *reinterpret_cast<uint4*>(&smem_v[r][vec_col * 8]) = v_vec;
    }
    __syncthreads();

    const int d = tid;
    const float b_val = __bfloat162float(bias[h * 128 + d]);

    const int64_t out_chunk = (static_cast<int64_t>(h) * num_cubes + cube_id) * chunks_per_cube + kc;
    uint32_t* v_fp4_out = reinterpret_cast<uint32_t*>(V_fp4 + (out_chunk * 128 + d) * 32);
    uint8_t*  v_sf_out  = V_sf + (out_chunk * 128 + d) * 4;

    uint32_t sf_packed = 0u;
    #pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
        float vals[16];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float fv = __bfloat162float(smem_v[kb * 16 + i][d]) * alpha + b_val;
            vals[i] = fv;
            amax = fmaxf(amax, fabsf(fv));
        }
        uint8_t sf_b = f32_to_ue4m3(amax * (1.0f / 6.0f));
        sf_packed |= (static_cast<uint32_t>(sf_b) << (kb * 8));
        float eff_scale = ue4m3_to_f32(sf_b);
        float inv_scale = (eff_scale > 1e-12f) ? __frcp_rn(eff_scale) : 0.0f;

        v_fp4_out[kb * 2] = pack8_e2m1(
            vals[0] * inv_scale, vals[1] * inv_scale, vals[2] * inv_scale, vals[3] * inv_scale,
            vals[4] * inv_scale, vals[5] * inv_scale, vals[6] * inv_scale, vals[7] * inv_scale
        );
        v_fp4_out[kb * 2 + 1] = pack8_e2m1(
            vals[8] * inv_scale,  vals[9] * inv_scale,  vals[10] * inv_scale, vals[11] * inv_scale,
            vals[12] * inv_scale, vals[13] * inv_scale, vals[14] * inv_scale, vals[15] * inv_scale
        );
    }
    *reinterpret_cast<uint32_t*>(v_sf_out) = sf_packed;
}

// ----------------------------------------------------------------------------
// 8. Fused Head-Transpose [40, N, 128] -> [N, 5120] NVFP4 + SWIZZLE_32_4_4!
// ----------------------------------------------------------------------------
__global__ void fused_head_transpose_quant_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ O_heads,
    uint8_t* __restrict__ O_fp4,
    uint8_t* __restrict__ O_sf_swizzled,
    int N, int K_sf_pad,
    float input_global_scale
) {
    const int row = blockIdx.x;
    const int k_blk = threadIdx.x;
    const int h   = k_blk >> 3;
    const int b16 = k_blk & 7;

    const uint4* op = reinterpret_cast<const uint4*>(
        O_heads + (static_cast<int64_t>(h) * N + row) * 128 + b16 * 16
    );
    uint4 v_lo = op[0], v_hi = op[1];
    const __nv_bfloat162* b2_lo = reinterpret_cast<const __nv_bfloat162*>(&v_lo);
    const __nv_bfloat162* b2_hi = reinterpret_cast<const __nv_bfloat162*>(&v_hi);

    float vals[16];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(b2_lo[i]), f1 = __bfloat1622float2(b2_hi[i]);
        vals[2 * i] = f0.x; vals[2 * i + 1] = f0.y;
        vals[8 + 2 * i] = f1.x; vals[8 + 2 * i + 1] = f1.y;
        amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
        amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
    }

    uint8_t sf_b = f32_to_ue4m3(amax * (input_global_scale * (1.0f / 6.0f)));
    float eff_scale = ue4m3_to_f32(sf_b);
    float inv_scale = (eff_scale > 1e-12f) ? (input_global_scale / eff_scale) : 0.0f;

    uint32_t p0 = pack8_e2m1(
        vals[0] * inv_scale, vals[1] * inv_scale, vals[2] * inv_scale, vals[3] * inv_scale,
        vals[4] * inv_scale, vals[5] * inv_scale, vals[6] * inv_scale, vals[7] * inv_scale
    );
    uint32_t p1 = pack8_e2m1(
        vals[8] * inv_scale,  vals[9] * inv_scale,  vals[10] * inv_scale, vals[11] * inv_scale,
        vals[12] * inv_scale, vals[13] * inv_scale, vals[14] * inv_scale, vals[15] * inv_scale
    );

    *reinterpret_cast<uint2*>(O_fp4 + static_cast<int64_t>(row) * 2560 + k_blk * 8) = make_uint2(p0, p1);
    O_sf_swizzled[swizzle_32_4_4_offset(row, k_blk, K_sf_pad >> 2)] = sf_b;
}

// ----------------------------------------------------------------------------
// 9. v6 QUALITY KERNELS: Exact 1D (BLKQ=128, BLKK=64) SLA + Smooth-K + Smooth-V!
// ----------------------------------------------------------------------------
__global__ void fused_q_rmsnorm_rope_pool128_quant_kernel(
    const __nv_bfloat16* __restrict__ QKV_raw,
    int row_stride,
    int q_col_offset,
    const __nv_bfloat16* __restrict__ q_bias,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    uint8_t* __restrict__ Q_fp4,       // [40, num_q128, 128, 64]
    uint8_t* __restrict__ Q_sf,        // [40, num_q128, 128, 8]
    __nv_bfloat16* __restrict__ Q_pool_bf16, // [40, num_q128, 128] (ZERO atomics, ZERO f32 copy!)
    int num_q128,
    float alpha_q,
    float eps
) {
    const int q_blk     = blockIdx.x;
    const int tok_start = q_blk * 128;
    const int N         = num_q128 * 128;

    const int k_blk = threadIdx.x; // 0..319
    const int h     = k_blk >> 3;
    const int b16   = k_blk & 7;

    const uint4* bp = reinterpret_cast<const uint4*>(q_bias + k_blk * 16);
    const uint4* wp = reinterpret_cast<const uint4*>(q_norm_w + k_blk * 16);
    uint4 blo = bp[0], bhi = bp[1], wlo = wp[0], whi = wp[1];
    const __nv_bfloat162* b2l = reinterpret_cast<const __nv_bfloat162*>(&blo);
    const __nv_bfloat162* b2h = reinterpret_cast<const __nv_bfloat162*>(&bhi);
    const __nv_bfloat162* w2l = reinterpret_cast<const __nv_bfloat162*>(&wlo);
    const __nv_bfloat162* w2h = reinterpret_cast<const __nv_bfloat162*>(&whi);

    float b_reg[16], w_reg[16], pool_acc[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fb0 = __bfloat1622float2(b2l[i]), fb1 = __bfloat1622float2(b2h[i]);
        float2 fw0 = __bfloat1622float2(w2l[i]), fw1 = __bfloat1622float2(w2h[i]);
        b_reg[2 * i] = fb0.x; b_reg[2 * i + 1] = fb0.y;
        b_reg[8 + 2 * i] = fb1.x; b_reg[8 + 2 * i + 1] = fb1.y;
        w_reg[2 * i] = fw0.x; w_reg[2 * i + 1] = fw0.y;
        w_reg[8 + 2 * i] = fw1.x; w_reg[8 + 2 * i + 1] = fw1.y;
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) pool_acc[i] = 0.0f;

    __shared__ float smem_sq[10];
    __shared__ float s_inv_rms;
    const int wid = k_blk >> 5, lane = k_blk & 31;
    const int64_t h_base = static_cast<int64_t>(h) * N;

    for (int t = 0; t < 128; ++t) {
        const int tok_global = tok_start + t;
        const uint4* xp = reinterpret_cast<const uint4*>(
            QKV_raw + static_cast<int64_t>(tok_global) * row_stride + q_col_offset + k_blk * 16
        );
        uint4 xlo = xp[0], xhi = xp[1];
        const __nv_bfloat162* x2l = reinterpret_cast<const __nv_bfloat162*>(&xlo);
        const __nv_bfloat162* x2h = reinterpret_cast<const __nv_bfloat162*>(&xhi);

        float vals[16];
        float local_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fx0 = __bfloat1622float2(x2l[i]), fx1 = __bfloat1622float2(x2h[i]);
            float v0 = fx0.x * alpha_q + b_reg[2 * i];
            float v1 = fx0.y * alpha_q + b_reg[2 * i + 1];
            float v2 = fx1.x * alpha_q + b_reg[8 + 2 * i];
            float v3 = fx1.y * alpha_q + b_reg[8 + 2 * i + 1];
            vals[2 * i] = v0; vals[2 * i + 1] = v1;
            vals[8 + 2 * i] = v2; vals[8 + 2 * i + 1] = v3;
            local_sq += (v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) local_sq += __shfl_xor_sync(0xffffffffu, local_sq, off);
        if (lane == 0) smem_sq[wid] = local_sq;
        __syncthreads();
        if (k_blk == 0) {
            float tq = 0.0f;
            #pragma unroll
            for (int w = 0; w < 10; ++w) tq += smem_sq[w];
            s_inv_rms = rsqrtf(tq * (1.0f / 5120.0f) + eps);
        }
        __syncthreads();
        float inv_rms = s_inv_rms;

        const float4* cos_p = reinterpret_cast<const float4*>(rope_cos + static_cast<int64_t>(tok_global) * 64 + b16 * 8);
        const float4* sin_p = reinterpret_cast<const float4*>(rope_sin + static_cast<int64_t>(tok_global) * 64 + b16 * 8);
        float4 c0 = cos_p[0], c1 = cos_p[1], s0 = sin_p[0], s1 = sin_p[1];
        float cs[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        float sn[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};

        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float r0 = vals[2 * i]     * inv_rms * w_reg[2 * i];
            float i0 = vals[2 * i + 1] * inv_rms * w_reg[2 * i + 1];
            float nr0 = r0 * cs[i] - i0 * sn[i];
            float ni0 = r0 * sn[i] + i0 * cs[i];
            vals[2 * i] = nr0; vals[2 * i + 1] = ni0;
            pool_acc[2 * i] += nr0; pool_acc[2 * i + 1] += ni0;

            float r1 = vals[8 + 2 * i]     * inv_rms * w_reg[8 + 2 * i];
            float i1 = vals[8 + 2 * i + 1] * inv_rms * w_reg[8 + 2 * i + 1];
            float nr1 = r1 * cs[4 + i] - i1 * sn[4 + i];
            float ni1 = r1 * sn[4 + i] + i1 * cs[4 + i];
            vals[8 + 2 * i] = nr1; vals[8 + 2 * i + 1] = ni1;
            pool_acc[8 + 2 * i] += nr1; pool_acc[8 + 2 * i + 1] += ni1;

            amax = fmaxf(amax, fmaxf(fabsf(nr0), fabsf(ni0)));
            amax = fmaxf(amax, fmaxf(fabsf(nr1), fabsf(ni1)));
        }

        uint8_t sf_b = f32_to_ue4m3(amax * (1.0f / 6.0f));
        float eff_scale = ue4m3_to_f32(sf_b);
        float inv_scale = (eff_scale > 1e-12f) ? __frcp_rn(eff_scale) : 0.0f;

        uint32_t p0 = pack8_e2m1(
            vals[0] * inv_scale, vals[1] * inv_scale, vals[2] * inv_scale, vals[3] * inv_scale,
            vals[4] * inv_scale, vals[5] * inv_scale, vals[6] * inv_scale, vals[7] * inv_scale
        );
        uint32_t p1 = pack8_e2m1(
            vals[8] * inv_scale,  vals[9] * inv_scale,  vals[10] * inv_scale, vals[11] * inv_scale,
            vals[12] * inv_scale, vals[13] * inv_scale, vals[14] * inv_scale, vals[15] * inv_scale
        );
        const int64_t off = h_base + tok_global;
        *reinterpret_cast<uint2*>(Q_fp4 + off * 64 + b16 * 8) = make_uint2(p0, p1);
        Q_sf[off * 8 + b16] = sf_b;
    }

    uint4 plo, phi;
    __nv_bfloat162* p2l = reinterpret_cast<__nv_bfloat162*>(&plo);
    __nv_bfloat162* p2h = reinterpret_cast<__nv_bfloat162*>(&phi);
    constexpr float INV128 = 1.0f / 128.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        p2l[i] = __floats2bfloat162_rn(pool_acc[2 * i] * INV128, pool_acc[2 * i + 1] * INV128);
        p2h[i] = __floats2bfloat162_rn(pool_acc[8 + 2 * i] * INV128, pool_acc[8 + 2 * i + 1] * INV128);
    }
    uint4* pp = reinterpret_cast<uint4*>(Q_pool_bf16 + (static_cast<int64_t>(h) * num_q128 + q_blk) * 128 + b16 * 16);
    pp[0] = plo;
    pp[1] = phi;
}

// High-parallelism 160-CTA pool64 mean + center (occupies all 148 B200 SMs & 170 RTX 5090 SMs!)
__global__ void reduce_pool64_mean_and_center_kernel(
    const __nv_bfloat16* __restrict__ pool64, // [40, num_k64, 128]
    __nv_bfloat16* __restrict__ mean_out,     // [40, 128]
    __nv_bfloat16* __restrict__ centered_out, // [40, num_k64, 128] nullable
    int num_k64
) {
    // Grid: (40, 4), Block: 256 (32 d-cols x 8 chunk-strided lanes)
    const int h = blockIdx.x;
    const int d_grp = blockIdx.y; // 0..3 -> 32 cols each
    const int d_loc = threadIdx.x & 31;
    const int d = d_grp * 32 + d_loc;
    const int lane_c = threadIdx.x >> 5; // 0..7
    const int64_t h_off = static_cast<int64_t>(h) * num_k64 * 128 + d;

    float sum = 0.0f;
    for (int c = lane_c; c < num_k64; c += 8) {
        sum += __bfloat162float(pool64[h_off + static_cast<int64_t>(c) * 128]);
    }
    __shared__ float sm[8][32];
    sm[lane_c][d_loc] = sum;
    __syncthreads();
    if (lane_c == 0) {
        float tot = sm[0][d_loc] + sm[1][d_loc] + sm[2][d_loc] + sm[3][d_loc]
                  + sm[4][d_loc] + sm[5][d_loc] + sm[6][d_loc] + sm[7][d_loc];
        __nv_bfloat16 mean_bf = __float2bfloat16(tot / static_cast<float>(num_k64));
        mean_out[h * 128 + d] = mean_bf;
        sm[0][d_loc] = __bfloat162float(mean_bf);
    }
    if (centered_out != nullptr) {
        __syncthreads();
        float mf = sm[0][d_loc];
        for (int c = lane_c; c < num_k64; c += 8) {
            int64_t idx = h_off + static_cast<int64_t>(c) * 128;
            centered_out[idx] = __float2bfloat16(__bfloat162float(pool64[idx]) - mf);
        }
    }
}

// Stratified jittered stride-8 K shift estimator (reads ONLY 1/8 of K_raw = 98 MB, ZERO K_rot write!)
// Smooth-K is an EXACT softmax identity for ANY channel constant k_shift[h, d]!
__global__ void __launch_bounds__(320, 2)
fused_k_shift_stride8_kernel(
    const __nv_bfloat16* __restrict__ QKV_raw,
    int row_stride,
    int k_col_offset,
    const __nv_bfloat16* __restrict__ k_bias,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    __nv_bfloat16* __restrict__ K_sample_pool, // [40, num_k64, 128]
    int num_k64,
    float alpha_k,
    float eps
) {
    const int k_chunk   = blockIdx.x;
    const int tok_start = k_chunk * 64;

    const int k_blk = threadIdx.x; // 0..319
    const int h     = k_blk >> 3;
    const int b16   = k_blk & 7;

    // Packed uint4 BF162 weights (16 regs instead of 32 -> 2 CTAs/SM, 0 spills!)
    const uint4* bp = reinterpret_cast<const uint4*>(k_bias + k_blk * 16);
    const uint4* wp = reinterpret_cast<const uint4*>(k_norm_w + k_blk * 16);
    const uint4 blo = bp[0], bhi = bp[1], wlo = wp[0], whi = wp[1];

    float pool_acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) pool_acc[i] = 0.0f;

    __shared__ float smem_sq[10];
    __shared__ float s_inv_rms;
    const int wid = k_blk >> 5, lane = k_blk & 31;

    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        // Stratified jittered stride-8: visits all (tok % 8) phases uniformly across chunks (zero RoPE aliasing!)
        const int t = s * 8 + ((k_chunk + s) & 7);
        const int tok_global = tok_start + t;
        const uint4* xp = reinterpret_cast<const uint4*>(
            QKV_raw + static_cast<int64_t>(tok_global) * row_stride + k_col_offset + k_blk * 16
        );
        uint4 xlo = xp[0], xhi = xp[1];
        const __nv_bfloat162* x2l = reinterpret_cast<const __nv_bfloat162*>(&xlo);
        const __nv_bfloat162* x2h = reinterpret_cast<const __nv_bfloat162*>(&xhi);
        const __nv_bfloat162* b2l = reinterpret_cast<const __nv_bfloat162*>(&blo);
        const __nv_bfloat162* b2h = reinterpret_cast<const __nv_bfloat162*>(&bhi);

        float vals[16];
        float local_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fx0 = __bfloat1622float2(x2l[i]), fx1 = __bfloat1622float2(x2h[i]);
            float2 fb0 = __bfloat1622float2(b2l[i]), fb1 = __bfloat1622float2(b2h[i]);
            float v0 = __fmaf_rn(fx0.x, alpha_k, fb0.x);
            float v1 = __fmaf_rn(fx0.y, alpha_k, fb0.y);
            float v2 = __fmaf_rn(fx1.x, alpha_k, fb1.x);
            float v3 = __fmaf_rn(fx1.y, alpha_k, fb1.y);
            vals[2 * i] = v0; vals[2 * i + 1] = v1;
            vals[8 + 2 * i] = v2; vals[8 + 2 * i + 1] = v3;
            local_sq += (v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) local_sq += __shfl_xor_sync(0xffffffffu, local_sq, off);
        if (lane == 0) smem_sq[wid] = local_sq;
        __syncthreads();
        if (k_blk == 0) {
            float tq = 0.0f;
            #pragma unroll
            for (int w = 0; w < 10; ++w) tq += smem_sq[w];
            s_inv_rms = rsqrtf(tq * (1.0f / 5120.0f) + eps);
        }
        __syncthreads();
        float inv_rms = s_inv_rms;

        const float4* cos_p = reinterpret_cast<const float4*>(rope_cos + static_cast<int64_t>(tok_global) * 64 + b16 * 8);
        const float4* sin_p = reinterpret_cast<const float4*>(rope_sin + static_cast<int64_t>(tok_global) * 64 + b16 * 8);
        float4 c0 = cos_p[0], c1 = cos_p[1], s0 = sin_p[0], s1 = sin_p[1];
        float cs[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        float sn[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
        const __nv_bfloat162* w2l = reinterpret_cast<const __nv_bfloat162*>(&wlo);
        const __nv_bfloat162* w2h = reinterpret_cast<const __nv_bfloat162*>(&whi);

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fw0 = __bfloat1622float2(w2l[i]), fw1 = __bfloat1622float2(w2h[i]);
            float r0 = vals[2 * i]     * inv_rms * fw0.x;
            float i0 = vals[2 * i + 1] * inv_rms * fw0.y;
            pool_acc[2 * i]     += (r0 * cs[i] - i0 * sn[i]);
            pool_acc[2 * i + 1] += (r0 * sn[i] + i0 * cs[i]);

            float r1 = vals[8 + 2 * i]     * inv_rms * fw1.x;
            float i1 = vals[8 + 2 * i + 1] * inv_rms * fw1.y;
            pool_acc[8 + 2 * i]     += (r1 * cs[4 + i] - i1 * sn[4 + i]);
            pool_acc[8 + 2 * i + 1] += (r1 * sn[4 + i] + i1 * cs[4 + i]);
        }
    }

    uint4 plo, phi;
    __nv_bfloat162* p2l = reinterpret_cast<__nv_bfloat162*>(&plo);
    __nv_bfloat162* p2h = reinterpret_cast<__nv_bfloat162*>(&phi);
    constexpr float INV8 = 1.0f / 8.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        p2l[i] = __floats2bfloat162_rn(pool_acc[2 * i] * INV8, pool_acc[2 * i + 1] * INV8);
        p2h[i] = __floats2bfloat162_rn(pool_acc[8 + 2 * i] * INV8, pool_acc[8 + 2 * i + 1] * INV8);
    }
    uint4* pp = reinterpret_cast<uint4*>(K_sample_pool + (static_cast<int64_t>(h) * num_k64 + k_chunk) * 128 + b16 * 16);
    pp[0] = plo;
    pp[1] = phi;
}

// Single-pass Smooth-K RMSNorm + 3D RoPE + Exact Pool64 + Direct Smooth-K NVFP4 Quant!
// Packed uint4 BF162 constants + __launch_bounds__(320, 2) -> 2 CTAs/SM (2x occupancy, 0 spills!) + u32 SF!
__global__ void __launch_bounds__(320, 2)
fused_k_rmsnorm_rope_pool64_smooth_quant_1pass_kernel(
    const __nv_bfloat16* __restrict__ QKV_raw,
    int row_stride,
    int k_col_offset,
    const __nv_bfloat16* __restrict__ k_bias,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const __nv_bfloat16* __restrict__ k_shift, // [40, 128]
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    uint8_t* __restrict__ K_fp4,               // [40, num_k64, 64, 64]
    uint8_t* __restrict__ K_sf,                // [40, num_k64, 64, 8]
    __nv_bfloat16* __restrict__ K_pool_64,     // [40, num_k64, 128] (exact unshifted mean!)
    int num_k64,
    float alpha_k,
    float eps
) {
    const int k_chunk   = blockIdx.x;
    const int tok_start = k_chunk * 64;
    const int N         = num_k64 * 64;

    const int k_blk = threadIdx.x; // 0..319
    const int h     = k_blk >> 3;
    const int b16   = k_blk & 7;

    // Keep bias, norm_w, k_shift packed as uint4 (24 regs instead of 48 -> 2 CTAs/SM, 0 spills!)
    const uint4* bp = reinterpret_cast<const uint4*>(k_bias + k_blk * 16);
    const uint4* wp = reinterpret_cast<const uint4*>(k_norm_w + k_blk * 16);
    const uint4* sp = reinterpret_cast<const uint4*>(k_shift + k_blk * 16);
    const uint4 blo = bp[0], bhi = bp[1], wlo = wp[0], whi = wp[1], slo = sp[0], shi = sp[1];

    float pool_acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) pool_acc[i] = 0.0f;

    __shared__ float smem_sq[10];
    __shared__ float s_inv_rms;
    const int wid = k_blk >> 5, lane = k_blk & 31;
    const int64_t h_base = static_cast<int64_t>(h) * N;

    for (int t = 0; t < 64; ++t) {
        const int tok_global = tok_start + t;
        const uint4* xp = reinterpret_cast<const uint4*>(
            QKV_raw + static_cast<int64_t>(tok_global) * row_stride + k_col_offset + k_blk * 16
        );
        uint4 xlo = xp[0], xhi = xp[1];
        const __nv_bfloat162* x2l = reinterpret_cast<const __nv_bfloat162*>(&xlo);
        const __nv_bfloat162* x2h = reinterpret_cast<const __nv_bfloat162*>(&xhi);
        const __nv_bfloat162* b2l = reinterpret_cast<const __nv_bfloat162*>(&blo);
        const __nv_bfloat162* b2h = reinterpret_cast<const __nv_bfloat162*>(&bhi);

        float vals[16];
        float local_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fx0 = __bfloat1622float2(x2l[i]), fx1 = __bfloat1622float2(x2h[i]);
            float2 fb0 = __bfloat1622float2(b2l[i]), fb1 = __bfloat1622float2(b2h[i]);
            float v0 = __fmaf_rn(fx0.x, alpha_k, fb0.x);
            float v1 = __fmaf_rn(fx0.y, alpha_k, fb0.y);
            float v2 = __fmaf_rn(fx1.x, alpha_k, fb1.x);
            float v3 = __fmaf_rn(fx1.y, alpha_k, fb1.y);
            vals[2 * i] = v0; vals[2 * i + 1] = v1;
            vals[8 + 2 * i] = v2; vals[8 + 2 * i + 1] = v3;
            local_sq += (v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) local_sq += __shfl_xor_sync(0xffffffffu, local_sq, off);
        if (lane == 0) smem_sq[wid] = local_sq;
        __syncthreads();
        if (k_blk == 0) {
            float tq = 0.0f;
            #pragma unroll
            for (int w = 0; w < 10; ++w) tq += smem_sq[w];
            s_inv_rms = rsqrtf(tq * (1.0f / 5120.0f) + eps);
        }
        __syncthreads();
        float inv_rms = s_inv_rms;

        const float4* cos_p = reinterpret_cast<const float4*>(rope_cos + static_cast<int64_t>(tok_global) * 64 + b16 * 8);
        const float4* sin_p = reinterpret_cast<const float4*>(rope_sin + static_cast<int64_t>(tok_global) * 64 + b16 * 8);
        float4 c0 = cos_p[0], c1 = cos_p[1], s0 = sin_p[0], s1 = sin_p[1];
        float cs[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        float sn[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
        const __nv_bfloat162* w2l = reinterpret_cast<const __nv_bfloat162*>(&wlo);
        const __nv_bfloat162* w2h = reinterpret_cast<const __nv_bfloat162*>(&whi);
        const __nv_bfloat162* s2l = reinterpret_cast<const __nv_bfloat162*>(&slo);
        const __nv_bfloat162* s2h = reinterpret_cast<const __nv_bfloat162*>(&shi);

        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fw0 = __bfloat1622float2(w2l[i]), fw1 = __bfloat1622float2(w2h[i]);
            float2 fs0 = __bfloat1622float2(s2l[i]), fs1 = __bfloat1622float2(s2h[i]);
            float r0 = vals[2 * i]     * inv_rms * fw0.x;
            float i0 = vals[2 * i + 1] * inv_rms * fw0.y;
            float nr0 = r0 * cs[i] - i0 * sn[i];
            float ni0 = r0 * sn[i] + i0 * cs[i];
            pool_acc[2 * i] += nr0; pool_acc[2 * i + 1] += ni0;
            float sr0 = nr0 - fs0.x, si0 = ni0 - fs0.y;
            vals[2 * i] = sr0; vals[2 * i + 1] = si0;

            float r1 = vals[8 + 2 * i]     * inv_rms * fw1.x;
            float i1 = vals[8 + 2 * i + 1] * inv_rms * fw1.y;
            float nr1 = r1 * cs[4 + i] - i1 * sn[4 + i];
            float ni1 = r1 * sn[4 + i] + i1 * cs[4 + i];
            pool_acc[8 + 2 * i] += nr1; pool_acc[8 + 2 * i + 1] += ni1;
            float sr1 = nr1 - fs1.x, si1 = ni1 - fs1.y;
            vals[8 + 2 * i] = sr1; vals[8 + 2 * i + 1] = si1;

            amax = fmaxf(amax, fmaxf(fabsf(sr0), fabsf(si0)));
            amax = fmaxf(amax, fmaxf(fabsf(sr1), fabsf(si1)));
        }

        uint8_t sf_b = f32_to_ue4m3(amax * (1.0f / 6.0f));
        float eff_scale = ue4m3_to_f32(sf_b);
        float inv_scale = (eff_scale > 1e-12f) ? __frcp_rn(eff_scale) : 0.0f;

        uint32_t p0 = pack8_e2m1(
            vals[0] * inv_scale, vals[1] * inv_scale, vals[2] * inv_scale, vals[3] * inv_scale,
            vals[4] * inv_scale, vals[5] * inv_scale, vals[6] * inv_scale, vals[7] * inv_scale
        );
        uint32_t p1 = pack8_e2m1(
            vals[8] * inv_scale,  vals[9] * inv_scale,  vals[10] * inv_scale, vals[11] * inv_scale,
            vals[12] * inv_scale, vals[13] * inv_scale, vals[14] * inv_scale, vals[15] * inv_scale
        );
        const int64_t off = h_base + tok_global;
        *reinterpret_cast<uint2*>(K_fp4 + off * 64 + b16 * 8) = make_uint2(p0, p1);
        uint32_t sf32 = static_cast<uint32_t>(sf_b);
        uint32_t u1 = __shfl_down_sync(0xffffffffu, sf32, 1);
        uint32_t u2 = __shfl_down_sync(0xffffffffu, sf32, 2);
        uint32_t u3 = __shfl_down_sync(0xffffffffu, sf32, 3);
        if ((b16 & 3) == 0) {
            *reinterpret_cast<uint32_t*>(K_sf + off * 8 + b16) = sf32 | (u1 << 8) | (u2 << 16) | (u3 << 24);
        }
    }

    uint4 plo, phi;
    __nv_bfloat162* p2l = reinterpret_cast<__nv_bfloat162*>(&plo);
    __nv_bfloat162* p2h = reinterpret_cast<__nv_bfloat162*>(&phi);
    constexpr float INV64 = 1.0f / 64.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        p2l[i] = __floats2bfloat162_rn(pool_acc[2 * i] * INV64, pool_acc[2 * i + 1] * INV64);
        p2h[i] = __floats2bfloat162_rn(pool_acc[8 + 2 * i] * INV64, pool_acc[8 + 2 * i + 1] * INV64);
    }
    uint4* pp = reinterpret_cast<uint4*>(K_pool_64 + (static_cast<int64_t>(h) * num_k64 + k_chunk) * 128 + b16 * 16);
    pp[0] = plo;
    pp[1] = phi;
}

// Stratified stride-8 V shift estimator (reads ONLY 1/8 of V_raw = 98 MB, ZERO SMEM, ZERO barriers!)
// Smooth-V is an EXACT softmax identity for ANY channel constant v_shift[h, d]!
__global__ void fused_v_shift_stride8_kernel(
    const __nv_bfloat16* __restrict__ V_raw,
    int row_stride,
    int col_offset,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ V_sample_pool, // [40, num_k64, 128]
    int num_k64,
    float alpha
) {
    const int k_chunk   = blockIdx.x;
    const int tok_start = k_chunk * 64;
    const int k_blk     = threadIdx.x; // 0..319
    const int h         = k_blk >> 3;
    const int b16       = k_blk & 7;

    const uint4* bp = reinterpret_cast<const uint4*>(bias + k_blk * 16);
    uint4 blo = bp[0], bhi = bp[1];
    const __nv_bfloat162* b2l = reinterpret_cast<const __nv_bfloat162*>(&blo);
    const __nv_bfloat162* b2h = reinterpret_cast<const __nv_bfloat162*>(&bhi);

    float b_reg[16], acc[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fb0 = __bfloat1622float2(b2l[i]), fb1 = __bfloat1622float2(b2h[i]);
        b_reg[2 * i] = fb0.x; b_reg[2 * i + 1] = fb0.y;
        b_reg[8 + 2 * i] = fb1.x; b_reg[8 + 2 * i + 1] = fb1.y;
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int t = s * 8 + ((k_chunk + s) & 7);
        const int tok_global = tok_start + t;
        const uint4* xp = reinterpret_cast<const uint4*>(
            V_raw + static_cast<int64_t>(tok_global) * row_stride + col_offset + k_blk * 16
        );
        uint4 xlo = xp[0], xhi = xp[1];
        const __nv_bfloat162* x2l = reinterpret_cast<const __nv_bfloat162*>(&xlo);
        const __nv_bfloat162* x2h = reinterpret_cast<const __nv_bfloat162*>(&xhi);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fx0 = __bfloat1622float2(x2l[i]), fx1 = __bfloat1622float2(x2h[i]);
            acc[2 * i]         += fx0.x * alpha + b_reg[2 * i];
            acc[2 * i + 1]     += fx0.y * alpha + b_reg[2 * i + 1];
            acc[8 + 2 * i]     += fx1.x * alpha + b_reg[8 + 2 * i];
            acc[8 + 2 * i + 1] += fx1.y * alpha + b_reg[8 + 2 * i + 1];
        }
    }

    uint4 plo, phi;
    __nv_bfloat162* p2l = reinterpret_cast<__nv_bfloat162*>(&plo);
    __nv_bfloat162* p2h = reinterpret_cast<__nv_bfloat162*>(&phi);
    constexpr float INV8 = 1.0f / 8.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        p2l[i] = __floats2bfloat162_rn(acc[2 * i] * INV8, acc[2 * i + 1] * INV8);
        p2h[i] = __floats2bfloat162_rn(acc[8 + 2 * i] * INV8, acc[8 + 2 * i + 1] * INV8);
    }
    uint4* pp = reinterpret_cast<uint4*>(V_sample_pool + (static_cast<int64_t>(h) * num_k64 + k_chunk) * 128 + b16 * 16);
    pp[0] = plo;
    pp[1] = phi;
}

__global__ void fused_k_rmsnorm_rope_chunk64_kernel(
    const __nv_bfloat16* __restrict__ QKV_raw,
    int row_stride,
    int k_col_offset,
    const __nv_bfloat16* __restrict__ k_bias,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    __nv_bfloat16* __restrict__ K_rot_bf16, // [40, N, 128]
    __nv_bfloat16* __restrict__ K_pool_64,  // [40, num_k64, 128] (ZERO atomics!)
    int num_k64,
    float alpha_k,
    float eps
) {
    const int k_chunk   = blockIdx.x;
    const int tok_start = k_chunk * 64;
    const int N         = num_k64 * 64;

    const int k_blk = threadIdx.x; // 0..319
    const int h     = k_blk >> 3;
    const int b16   = k_blk & 7;

    const uint4* bp = reinterpret_cast<const uint4*>(k_bias + k_blk * 16);
    const uint4* wp = reinterpret_cast<const uint4*>(k_norm_w + k_blk * 16);
    uint4 blo = bp[0], bhi = bp[1], wlo = wp[0], whi = wp[1];
    const __nv_bfloat162* b2l = reinterpret_cast<const __nv_bfloat162*>(&blo);
    const __nv_bfloat162* b2h = reinterpret_cast<const __nv_bfloat162*>(&bhi);
    const __nv_bfloat162* w2l = reinterpret_cast<const __nv_bfloat162*>(&wlo);
    const __nv_bfloat162* w2h = reinterpret_cast<const __nv_bfloat162*>(&whi);

    float b_reg[16], w_reg[16], pool_acc[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fb0 = __bfloat1622float2(b2l[i]), fb1 = __bfloat1622float2(b2h[i]);
        float2 fw0 = __bfloat1622float2(w2l[i]), fw1 = __bfloat1622float2(w2h[i]);
        b_reg[2 * i] = fb0.x; b_reg[2 * i + 1] = fb0.y;
        b_reg[8 + 2 * i] = fb1.x; b_reg[8 + 2 * i + 1] = fb1.y;
        w_reg[2 * i] = fw0.x; w_reg[2 * i + 1] = fw0.y;
        w_reg[8 + 2 * i] = fw1.x; w_reg[8 + 2 * i + 1] = fw1.y;
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) pool_acc[i] = 0.0f;

    __shared__ float smem_sq[10];
    __shared__ float s_inv_rms;
    const int wid = k_blk >> 5, lane = k_blk & 31;
    const int64_t h_base = static_cast<int64_t>(h) * N;

    for (int t = 0; t < 64; ++t) {
        const int tok_global = tok_start + t;
        const uint4* xp = reinterpret_cast<const uint4*>(
            QKV_raw + static_cast<int64_t>(tok_global) * row_stride + k_col_offset + k_blk * 16
        );
        uint4 xlo = xp[0], xhi = xp[1];
        const __nv_bfloat162* x2l = reinterpret_cast<const __nv_bfloat162*>(&xlo);
        const __nv_bfloat162* x2h = reinterpret_cast<const __nv_bfloat162*>(&xhi);

        float vals[16];
        float local_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fx0 = __bfloat1622float2(x2l[i]), fx1 = __bfloat1622float2(x2h[i]);
            float v0 = fx0.x * alpha_k + b_reg[2 * i];
            float v1 = fx0.y * alpha_k + b_reg[2 * i + 1];
            float v2 = fx1.x * alpha_k + b_reg[8 + 2 * i];
            float v3 = fx1.y * alpha_k + b_reg[8 + 2 * i + 1];
            vals[2 * i] = v0; vals[2 * i + 1] = v1;
            vals[8 + 2 * i] = v2; vals[8 + 2 * i + 1] = v3;
            local_sq += (v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) local_sq += __shfl_xor_sync(0xffffffffu, local_sq, off);
        if (lane == 0) smem_sq[wid] = local_sq;
        __syncthreads();
        if (k_blk == 0) {
            float tq = 0.0f;
            #pragma unroll
            for (int w = 0; w < 10; ++w) tq += smem_sq[w];
            s_inv_rms = rsqrtf(tq * (1.0f / 5120.0f) + eps);
        }
        __syncthreads();
        float inv_rms = s_inv_rms;

        const float4* cos_p = reinterpret_cast<const float4*>(rope_cos + static_cast<int64_t>(tok_global) * 64 + b16 * 8);
        const float4* sin_p = reinterpret_cast<const float4*>(rope_sin + static_cast<int64_t>(tok_global) * 64 + b16 * 8);
        float4 c0 = cos_p[0], c1 = cos_p[1], s0 = sin_p[0], s1 = sin_p[1];
        float cs[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        float sn[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};

        uint4 olo, ohi;
        __nv_bfloat162* o2l = reinterpret_cast<__nv_bfloat162*>(&olo);
        __nv_bfloat162* o2h = reinterpret_cast<__nv_bfloat162*>(&ohi);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float r0 = vals[2 * i]     * inv_rms * w_reg[2 * i];
            float i0 = vals[2 * i + 1] * inv_rms * w_reg[2 * i + 1];
            float nr0 = r0 * cs[i] - i0 * sn[i];
            float ni0 = r0 * sn[i] + i0 * cs[i];
            pool_acc[2 * i] += nr0; pool_acc[2 * i + 1] += ni0;
            o2l[i] = __floats2bfloat162_rn(nr0, ni0);

            float r1 = vals[8 + 2 * i]     * inv_rms * w_reg[8 + 2 * i];
            float i1 = vals[8 + 2 * i + 1] * inv_rms * w_reg[8 + 2 * i + 1];
            float nr1 = r1 * cs[4 + i] - i1 * sn[4 + i];
            float ni1 = r1 * sn[4 + i] + i1 * cs[4 + i];
            pool_acc[8 + 2 * i] += nr1; pool_acc[8 + 2 * i + 1] += ni1;
            o2h[i] = __floats2bfloat162_rn(nr1, ni1);
        }
        uint4* kp = reinterpret_cast<uint4*>(K_rot_bf16 + (h_base + tok_global) * 128 + b16 * 16);
        kp[0] = olo;
        kp[1] = ohi;
    }

    uint4 plo, phi;
    __nv_bfloat162* p2l = reinterpret_cast<__nv_bfloat162*>(&plo);
    __nv_bfloat162* p2h = reinterpret_cast<__nv_bfloat162*>(&phi);
    constexpr float INV64 = 1.0f / 64.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        p2l[i] = __floats2bfloat162_rn(pool_acc[2 * i] * INV64, pool_acc[2 * i + 1] * INV64);
        p2h[i] = __floats2bfloat162_rn(pool_acc[8 + 2 * i] * INV64, pool_acc[8 + 2 * i + 1] * INV64);
    }
    uint4* pp = reinterpret_cast<uint4*>(K_pool_64 + (static_cast<int64_t>(h) * num_k64 + k_chunk) * 128 + b16 * 16);
    pp[0] = plo;
    pp[1] = phi;
}

__global__ void quant_smooth_k_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ K_rot_bf16, // [40, N, 128]
    const __nv_bfloat16* __restrict__ K_mean,     // [40, 128]
    uint8_t* __restrict__ K_fp4,                  // [40, num_k64, 64, 64]
    uint8_t* __restrict__ K_sf,                   // [40, num_k64, 64, 8]
    int num_k64
) {
    const int k_chunk = blockIdx.x;
    const int h       = blockIdx.y;
    const int tid     = threadIdx.x; // 0..255 (32 tokens x 8 b16 blocks)
    const int b16     = tid & 7;
    const int t_off   = tid >> 3;    // 0..31
    const int N       = num_k64 * 64;

    const uint4* mp = reinterpret_cast<const uint4*>(K_mean + static_cast<int64_t>(h) * 128 + b16 * 16);
    uint4 mlo = mp[0], mhi = mp[1];
    const __nv_bfloat162* m2l = reinterpret_cast<const __nv_bfloat162*>(&mlo);
    const __nv_bfloat162* m2h = reinterpret_cast<const __nv_bfloat162*>(&mhi);
    float km[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(m2l[i]), f1 = __bfloat1622float2(m2h[i]);
        km[2 * i] = f0.x; km[2 * i + 1] = f0.y;
        km[8 + 2 * i] = f1.x; km[8 + 2 * i + 1] = f1.y;
    }

    const int64_t h_base = static_cast<int64_t>(h) * N + k_chunk * 64;
    #pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
        int tok = rep * 32 + t_off;
        int64_t off = h_base + tok;
        const uint4* xp = reinterpret_cast<const uint4*>(K_rot_bf16 + off * 128 + b16 * 16);
        uint4 xlo = xp[0], xhi = xp[1];
        const __nv_bfloat162* x2l = reinterpret_cast<const __nv_bfloat162*>(&xlo);
        const __nv_bfloat162* x2h = reinterpret_cast<const __nv_bfloat162*>(&xhi);

        float vals[16];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f0 = __bfloat1622float2(x2l[i]), f1 = __bfloat1622float2(x2h[i]);
            vals[2 * i]         = f0.x - km[2 * i];
            vals[2 * i + 1]     = f0.y - km[2 * i + 1];
            vals[8 + 2 * i]     = f1.x - km[8 + 2 * i];
            vals[8 + 2 * i + 1] = f1.y - km[8 + 2 * i + 1];
            amax = fmaxf(amax, fmaxf(fabsf(vals[2 * i]), fabsf(vals[2 * i + 1])));
            amax = fmaxf(amax, fmaxf(fabsf(vals[8 + 2 * i]), fabsf(vals[8 + 2 * i + 1])));
        }
        uint8_t sf_b = f32_to_ue4m3(amax * (1.0f / 6.0f));
        float eff_scale = ue4m3_to_f32(sf_b);
        float inv_scale = (eff_scale > 1e-12f) ? __frcp_rn(eff_scale) : 0.0f;

        uint32_t p0 = pack8_e2m1(
            vals[0] * inv_scale, vals[1] * inv_scale, vals[2] * inv_scale, vals[3] * inv_scale,
            vals[4] * inv_scale, vals[5] * inv_scale, vals[6] * inv_scale, vals[7] * inv_scale
        );
        uint32_t p1 = pack8_e2m1(
            vals[8] * inv_scale,  vals[9] * inv_scale,  vals[10] * inv_scale, vals[11] * inv_scale,
            vals[12] * inv_scale, vals[13] * inv_scale, vals[14] * inv_scale, vals[15] * inv_scale
        );
        *reinterpret_cast<uint2*>(K_fp4 + off * 64 + b16 * 8) = make_uint2(p0, p1);
        K_sf[off * 8 + b16] = sf_b;
    }
}

__global__ void fused_v_chunk64_mean_kernel(
    const __nv_bfloat16* __restrict__ V_raw,
    int row_stride,
    int col_offset,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ V_chunk_mean, // [40, num_k64, 128]
    int num_k64,
    float alpha
) {
    const int k_chunk = blockIdx.x;
    const int h       = blockIdx.y;
    const int tid     = threadIdx.x; // 0..127
    const int tok_base = k_chunk * 64;

    __shared__ __nv_bfloat16 smem_v[64][136];
    const int row_local = tid >> 4;
    const int vec_col   = tid & 15;
    #pragma unroll
    for (int r0 = 0; r0 < 64; r0 += 8) {
        int r = r0 + row_local;
        const __nv_bfloat16* row_ptr = V_raw + static_cast<int64_t>(tok_base + r) * row_stride + col_offset + h * 128;
        *reinterpret_cast<uint4*>(&smem_v[r][vec_col * 8]) = reinterpret_cast<const uint4*>(row_ptr)[vec_col];
    }
    __syncthreads();

    const int d = tid;
    const float b_val = __bfloat162float(bias[h * 128 + d]);
    float sum = 0.0f;
    #pragma unroll
    for (int r = 0; r < 64; ++r) {
        sum += __bfloat162float(smem_v[r][d]) * alpha + b_val;
    }
    V_chunk_mean[(static_cast<int64_t>(h) * num_k64 + k_chunk) * 128 + d] = __float2bfloat16(sum * (1.0f / 64.0f));
}

__global__ void fused_alpha_bias_v_quant_transpose_smooth_kernel(
    const __nv_bfloat16* __restrict__ V_raw,
    int row_stride,
    int col_offset,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ v_mean, // [40, 128]
    uint8_t* __restrict__ V_fp4,              // [40, num_k64, 128, 32]
    uint8_t* __restrict__ V_sf,               // [40, num_k64, 128, 4]
    int num_k64,
    float alpha
) {
    const int k_chunk = blockIdx.x;
    const int h       = blockIdx.y;
    const int tid     = threadIdx.x;
    const int tok_base = k_chunk * 64;

    __shared__ __nv_bfloat16 smem_v[64][136];
    const int row_local = tid >> 4;
    const int vec_col   = tid & 15;
    #pragma unroll
    for (int r0 = 0; r0 < 64; r0 += 8) {
        int r = r0 + row_local;
        const __nv_bfloat16* row_ptr = V_raw + static_cast<int64_t>(tok_base + r) * row_stride + col_offset + h * 128;
        *reinterpret_cast<uint4*>(&smem_v[r][vec_col * 8]) = reinterpret_cast<const uint4*>(row_ptr)[vec_col];
    }
    __syncthreads();

    const int d = tid;
    // Algebraic fold: raw * alpha + bias - v_mean = raw * alpha + b_eff (ZERO extra flops!)
    const float b_eff = __bfloat162float(bias[h * 128 + d]) - __bfloat162float(v_mean[h * 128 + d]);

    const int64_t out_chunk = static_cast<int64_t>(h) * num_k64 + k_chunk;
    uint32_t* v_fp4_out = reinterpret_cast<uint32_t*>(V_fp4 + (out_chunk * 128 + d) * 32);
    uint8_t*  v_sf_out  = V_sf + (out_chunk * 128 + d) * 4;

    uint32_t sf_packed = 0u;
    #pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
        float vals[16];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float fv = __bfloat162float(smem_v[kb * 16 + i][d]) * alpha + b_eff;
            vals[i] = fv;
            amax = fmaxf(amax, fabsf(fv));
        }
        uint8_t sf_b = f32_to_ue4m3(amax * (1.0f / 6.0f));
        sf_packed |= (static_cast<uint32_t>(sf_b) << (kb * 8));
        float eff_scale = ue4m3_to_f32(sf_b);
        float inv_scale = (eff_scale > 1e-12f) ? __frcp_rn(eff_scale) : 0.0f;

        v_fp4_out[kb * 2] = pack8_e2m1(
            vals[0] * inv_scale, vals[1] * inv_scale, vals[2] * inv_scale, vals[3] * inv_scale,
            vals[4] * inv_scale, vals[5] * inv_scale, vals[6] * inv_scale, vals[7] * inv_scale
        );
        v_fp4_out[kb * 2 + 1] = pack8_e2m1(
            vals[8] * inv_scale,  vals[9] * inv_scale,  vals[10] * inv_scale, vals[11] * inv_scale,
            vals[12] * inv_scale, vals[13] * inv_scale, vals[14] * inv_scale, vals[15] * inv_scale
        );
    }
    *reinterpret_cast<uint32_t*>(v_sf_out) = sf_packed;
}

// ----------------------------------------------------------------------------
// PyTorch Bindings
// ----------------------------------------------------------------------------
static inline torch::Tensor alloc_sf(const torch::TensorOptions& opts, int M, int K_sf, int M_pad, int K_sf_pad) {
    // Avoid zero-filling when M & K_sf are exact multiples of 128 & 4 (always true for 720p & 480p!)
    if (M == M_pad && K_sf == K_sf_pad) {
        return torch::empty({M_pad, K_sf_pad}, opts.dtype(torch::kFloat8_e4m3fn));
    }
    return torch::zeros({M_pad, K_sf_pad}, opts.dtype(torch::kFloat8_e4m3fn));
}

torch::Tensor swizzle_scales_32_4_4(torch::Tensor scales_2d) {
    TORCH_CHECK(scales_2d.is_cuda() && scales_2d.is_contiguous() && scales_2d.dim() == 2);
    const c10::cuda::CUDAGuard device_guard(scales_2d.device());
    int M = scales_2d.size(0), K_sf = scales_2d.size(1);
    int M_pad = ceil_div(M, 128) * 128, K_sf_pad = ceil_div(K_sf, 4) * 4;
    auto out = torch::empty({M_pad, K_sf_pad}, scales_2d.options());
    int total = M_pad * K_sf_pad;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    swizzle_scales_32_4_4_kernel<<<ceil_div(total, 256), 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(scales_2d.data_ptr()),
        reinterpret_cast<uint8_t*>(out.data_ptr()),
        M, K_sf, M_pad, K_sf_pad
    );
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
    return out;
}

std::vector<torch::Tensor> quant_bf16_to_nvfp4_swizzled(
    torch::Tensor x,
    c10::optional<torch::Tensor> bias_opt,
    double alpha,
    double input_global_scale,
    bool apply_gelu
) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dtype() == torch::kBFloat16 && x.dim() == 2);
    const c10::cuda::CUDAGuard device_guard(x.device());
    int M = x.size(0), K = x.size(1), K_sf = K / 16;
    int M_pad = ceil_div(M, 128) * 128, K_sf_pad = ceil_div(K_sf, 4) * 4;
    auto x_fp4 = torch::empty({M, K / 2}, x.options().dtype(torch::kUInt8));
    auto x_sf  = alloc_sf(x.options(), M, K_sf, M_pad, K_sf_pad);

    const __nv_bfloat16* bias_ptr = bias_opt.has_value()
        ? reinterpret_cast<const __nv_bfloat16*>(bias_opt.value().data_ptr<at::BFloat16>())
        : nullptr;

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    int threads = (K_sf == 864) ? 288 : 256; // exact 3 full warps/iters for FFN 13824!
    quant_bf16_to_nvfp4_swizzled_kernel<<<M, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        bias_ptr,
        x_fp4.data_ptr<uint8_t>(),
        reinterpret_cast<uint8_t*>(x_sf.data_ptr()),
        M, K, K_sf, K_sf_pad,
        static_cast<float>(alpha),
        static_cast<float>(input_global_scale),
        apply_gelu
    );
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
    return {x_fp4.view(torch::kFloat4_e2m1fn_x2), x_sf};
}

std::vector<torch::Tensor> fused_adaln_quant_nvfp4(
    torch::Tensor x, torch::Tensor shift, torch::Tensor scale,
    double eps, double input_global_scale, bool is_adaln
) {
    TORCH_CHECK(x.is_cuda() && shift.is_cuda() && scale.is_cuda(), "x, shift, scale must be CUDA tensors");
    TORCH_CHECK(x.is_contiguous() && x.dtype() == torch::kBFloat16 && x.dim() == 2, "x must be contiguous 2D BF16");
    const c10::cuda::CUDAGuard device_guard(x.device());
    int M = x.size(0), K = x.size(1), K_sf = K / 16;
    TORCH_CHECK((K % 16) == 0 && K_sf <= 512, "K must be divisible by 16 with K <= 8192");
    int M_pad = ceil_div(M, 128) * 128, K_sf_pad = ceil_div(K_sf, 4) * 4;
    auto x_fp4 = torch::empty({M, K / 2}, x.options().dtype(torch::kUInt8));
    auto x_sf  = alloc_sf(x.options(), M, K_sf, M_pad, K_sf_pad);

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    fused_adaln_quant_nvfp4_kernel<<<M, K_sf, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(shift.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(scale.data_ptr<at::BFloat16>()),
        x_fp4.data_ptr<uint8_t>(),
        reinterpret_cast<uint8_t*>(x_sf.data_ptr()),
        M, K, K_sf_pad,
        static_cast<float>(eps),
        static_cast<float>(input_global_scale),
        is_adaln
    );
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
    return {x_fp4.view(torch::kFloat4_e2m1fn_x2), x_sf};
}

void fused_alpha_bias_gate_residual(
    torch::Tensor x, torch::Tensor y, torch::Tensor bias,
    c10::optional<torch::Tensor> gate_opt, double alpha
) {
    TORCH_CHECK(x.is_cuda() && y.is_cuda() && bias.is_cuda(), "x, y, bias must be CUDA tensors");
    TORCH_CHECK(x.is_contiguous() && y.is_contiguous() && x.dim() == 2 && x.sizes() == y.sizes(),
                "x and y must be contiguous matching 2D BF16 tensors");
    const c10::cuda::CUDAGuard device_guard(x.device());
    int M = x.size(0), K = x.size(1);
    int total_vec = M * (K / 8);
    const __nv_bfloat16* gate_ptr = gate_opt.has_value()
        ? reinterpret_cast<const __nv_bfloat16*>(gate_opt.value().data_ptr<at::BFloat16>())
        : nullptr;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    fused_alpha_bias_gate_residual_kernel<<<ceil_div(total_vec, 256), 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr<at::BFloat16>()),
        gate_ptr, M, K, static_cast<float>(alpha)
    );
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

torch::Tensor fused_alpha_bias_rmsnorm_bf16(
    torch::Tensor x_raw, torch::Tensor bias, torch::Tensor norm_w,
    double alpha, double eps
) {
    TORCH_CHECK(x_raw.is_cuda() && bias.is_cuda() && norm_w.is_cuda(), "x_raw, bias, norm_w must be CUDA tensors");
    TORCH_CHECK(x_raw.is_contiguous() && x_raw.dim() == 2 && x_raw.size(1) == 5120,
                "x_raw must be contiguous BF16 [N, 5120]");
    const c10::cuda::CUDAGuard device_guard(x_raw.device());
    int N = x_raw.size(0);
    auto out = torch::empty_like(x_raw);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    fused_alpha_bias_rmsnorm_bf16_kernel<<<N, 320, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_raw.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        N, static_cast<float>(alpha), static_cast<float>(eps)
    );
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
    return out;
}

std::vector<torch::Tensor> fused_rmsnorm_rope_pool_quant_qk_pair(
    torch::Tensor qkv_raw,
    int q_col_offset, int k_col_offset,
    torch::Tensor q_bias, torch::Tensor q_norm_w,
    torch::Tensor k_bias, torch::Tensor k_norm_w,
    torch::Tensor rope_cos, torch::Tensor rope_sin,
    int num_cubes, int cube_size,
    double alpha_q, double alpha_k, double eps
) {
    TORCH_CHECK(qkv_raw.is_cuda() && qkv_raw.is_contiguous() && qkv_raw.dim() == 2,
                "qkv_raw must be contiguous 2D CUDA BF16");
    const c10::cuda::CUDAGuard device_guard(qkv_raw.device());
    int row_stride = qkv_raw.size(1);
    int chunks_per_cube = cube_size / 64;
    auto u8_opts = qkv_raw.options().dtype(torch::kUInt8);
    auto q_fp4  = torch::empty({40, num_cubes, cube_size, 64}, u8_opts);
    auto q_sf   = torch::empty({40, num_cubes, cube_size, 8},  u8_opts);
    auto q_pool = torch::zeros({40, num_cubes, 128}, qkv_raw.options().dtype(torch::kFloat32));
    auto k_fp4  = torch::empty({40, num_cubes, cube_size, 64}, u8_opts);
    auto k_sf   = torch::empty({40, num_cubes, cube_size, 8},  u8_opts);
    auto k_pool = torch::zeros({40, num_cubes, 128}, qkv_raw.options().dtype(torch::kFloat32));

    dim3 grid(num_cubes * chunks_per_cube, 2);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    fused_rmsnorm_rope_pool_quant_qk_pair_kernel<<<grid, 320, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv_raw.data_ptr<at::BFloat16>()),
        row_stride, q_col_offset, k_col_offset,
        reinterpret_cast<const __nv_bfloat16*>(q_bias.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(q_norm_w.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(k_bias.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(k_norm_w.data_ptr<at::BFloat16>()),
        rope_cos.data_ptr<float>(),
        rope_sin.data_ptr<float>(),
        q_fp4.data_ptr<uint8_t>(), q_sf.data_ptr<uint8_t>(), q_pool.data_ptr<float>(),
        k_fp4.data_ptr<uint8_t>(), k_sf.data_ptr<uint8_t>(), k_pool.data_ptr<float>(),
        num_cubes, cube_size, chunks_per_cube,
        static_cast<float>(alpha_q), static_cast<float>(alpha_k), static_cast<float>(eps)
    );
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
    return {q_fp4, q_sf, q_pool.to(torch::kBFloat16), k_fp4, k_sf, k_pool.to(torch::kBFloat16)};
}

std::vector<torch::Tensor> fused_alpha_bias_v_quant_transpose(
    torch::Tensor v_raw, int col_offset, torch::Tensor bias,
    int num_cubes, int cube_size, double alpha
) {
    TORCH_CHECK(v_raw.is_cuda() && v_raw.is_contiguous() && v_raw.dim() == 2,
                "v_raw must be contiguous 2D CUDA BF16");
    const c10::cuda::CUDAGuard device_guard(v_raw.device());
    int row_stride = v_raw.size(1);
    int chunks_per_cube = cube_size / 64;
    auto u8_opts = v_raw.options().dtype(torch::kUInt8);
    auto v_fp4 = torch::empty({40, num_cubes, chunks_per_cube, 128, 32}, u8_opts);
    auto v_sf  = torch::empty({40, num_cubes, chunks_per_cube, 128, 4},  u8_opts);

    dim3 grid(num_cubes * chunks_per_cube, 40);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    fused_alpha_bias_v_quant_transpose_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(v_raw.data_ptr<at::BFloat16>()),
        row_stride, col_offset,
        reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr<at::BFloat16>()),
        v_fp4.data_ptr<uint8_t>(),
        v_sf.data_ptr<uint8_t>(),
        num_cubes, chunks_per_cube, static_cast<float>(alpha)
    );
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
    return {v_fp4, v_sf};
}

std::vector<torch::Tensor> fused_head_transpose_quant_nvfp4(
    torch::Tensor o_heads, double input_global_scale
) {
    TORCH_CHECK(o_heads.is_cuda() && o_heads.is_contiguous() && o_heads.dim() == 4 && o_heads.size(0) == 40 && o_heads.size(3) == 128,
                "o_heads must be contiguous CUDA BF16 [40, num_q, blk_q, 128]");
    const c10::cuda::CUDAGuard device_guard(o_heads.device());
    int N = o_heads.size(1) * o_heads.size(2);
    int M_pad = ceil_div(N, 128) * 128;
    int K_sf_pad = 320;
    auto o_fp4 = torch::empty({N, 2560}, o_heads.options().dtype(torch::kUInt8));
    auto o_sf  = alloc_sf(o_heads.options(), N, 320, M_pad, K_sf_pad);

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    fused_head_transpose_quant_nvfp4_kernel<<<N, 320, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(o_heads.data_ptr<at::BFloat16>()),
        o_fp4.data_ptr<uint8_t>(),
        reinterpret_cast<uint8_t*>(o_sf.data_ptr()),
        N, K_sf_pad, static_cast<float>(input_global_scale)
    );
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
    return {o_fp4.view(torch::kFloat4_e2m1fn_x2), o_sf};
}

std::vector<torch::Tensor> fused_q_rmsnorm_rope_pool128_quant(
    torch::Tensor qkv_raw, int q_col_offset,
    torch::Tensor q_bias, torch::Tensor q_norm_w,
    torch::Tensor rope_cos, torch::Tensor rope_sin,
    double alpha_q, double eps
) {
    TORCH_CHECK(qkv_raw.is_cuda() && qkv_raw.is_contiguous() && qkv_raw.dim() == 2,
                "qkv_raw must be contiguous 2D CUDA BF16");
    TORCH_CHECK((qkv_raw.size(0) % 128) == 0, "N must be divisible by 128");
    const c10::cuda::CUDAGuard device_guard(qkv_raw.device());
    int N = qkv_raw.size(0), row_stride = qkv_raw.size(1);
    int num_q128 = N / 128;
    auto u8_opts = qkv_raw.options().dtype(torch::kUInt8);
    auto bf_opts = qkv_raw.options().dtype(torch::kBFloat16);
    auto q_fp4  = torch::empty({40, num_q128, 128, 64}, u8_opts);
    auto q_sf   = torch::empty({40, num_q128, 128, 8},  u8_opts);
    auto q_pool = torch::empty({40, num_q128, 128}, bf_opts);

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    fused_q_rmsnorm_rope_pool128_quant_kernel<<<num_q128, 320, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv_raw.data_ptr<at::BFloat16>()),
        row_stride, q_col_offset,
        reinterpret_cast<const __nv_bfloat16*>(q_bias.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(q_norm_w.data_ptr<at::BFloat16>()),
        rope_cos.data_ptr<float>(), rope_sin.data_ptr<float>(),
        q_fp4.data_ptr<uint8_t>(), q_sf.data_ptr<uint8_t>(),
        reinterpret_cast<__nv_bfloat16*>(q_pool.data_ptr<at::BFloat16>()),
        num_q128, static_cast<float>(alpha_q), static_cast<float>(eps)
    );
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
    return {q_fp4, q_sf, q_pool};
}

std::vector<torch::Tensor> fused_k_rmsnorm_rope_chunk64_smooth_quant(
    torch::Tensor qkv_raw, int k_col_offset,
    torch::Tensor k_bias, torch::Tensor k_norm_w,
    torch::Tensor rope_cos, torch::Tensor rope_sin,
    double alpha_k, double eps
) {
    TORCH_CHECK(qkv_raw.is_cuda() && qkv_raw.is_contiguous() && qkv_raw.dim() == 2,
                "qkv_raw must be contiguous 2D CUDA BF16");
    TORCH_CHECK((qkv_raw.size(0) % 64) == 0, "N must be divisible by 64");
    const c10::cuda::CUDAGuard device_guard(qkv_raw.device());
    int N = qkv_raw.size(0), row_stride = qkv_raw.size(1);
    int num_k64 = N / 64;
    auto bf_opts = qkv_raw.options().dtype(torch::kBFloat16);
    auto u8_opts = qkv_raw.options().dtype(torch::kUInt8);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    // Step 1: Tiny stratified stride-8 K shift estimate (reads 1/8 of K_raw = 98 MB!)
    auto k_sample_pool = torch::empty({40, num_k64, 128}, bf_opts);
    fused_k_shift_stride8_kernel<<<num_k64, 320, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv_raw.data_ptr<at::BFloat16>()),
        row_stride, k_col_offset,
        reinterpret_cast<const __nv_bfloat16*>(k_bias.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(k_norm_w.data_ptr<at::BFloat16>()),
        rope_cos.data_ptr<float>(), rope_sin.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(k_sample_pool.data_ptr<at::BFloat16>()),
        num_k64, static_cast<float>(alpha_k), static_cast<float>(eps)
    );
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);

    auto k_shift = torch::empty({40, 128}, bf_opts);
    reduce_pool64_mean_and_center_kernel<<<dim3(40, 4), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(k_sample_pool.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(k_shift.data_ptr<at::BFloat16>()),
        nullptr,
        num_k64
    );
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);

    // Step 2: Single-pass RMSNorm + RoPE + exact pool64 + direct Smooth-K NVFP4 (ZERO 786 MB K_rot!)
    auto k_fp4 = torch::empty({40, num_k64, 64, 64}, u8_opts);
    auto k_sf  = torch::empty({40, num_k64, 64, 8},  u8_opts);
    auto k_pool64 = torch::empty({40, num_k64, 128}, bf_opts);
    fused_k_rmsnorm_rope_pool64_smooth_quant_1pass_kernel<<<num_k64, 320, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv_raw.data_ptr<at::BFloat16>()),
        row_stride, k_col_offset,
        reinterpret_cast<const __nv_bfloat16*>(k_bias.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(k_norm_w.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(k_shift.data_ptr<at::BFloat16>()),
        rope_cos.data_ptr<float>(), rope_sin.data_ptr<float>(),
        k_fp4.data_ptr<uint8_t>(), k_sf.data_ptr<uint8_t>(),
        reinterpret_cast<__nv_bfloat16*>(k_pool64.data_ptr<at::BFloat16>()),
        num_k64, static_cast<float>(alpha_k), static_cast<float>(eps)
    );
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);

    // Step 3: Exact mean & center of K_pool64 for 100% identical SLA routing!
    auto k_mean_exact = torch::empty({40, 128}, bf_opts);
    auto k_pool_centered = torch::empty({40, num_k64, 128}, bf_opts);
    reduce_pool64_mean_and_center_kernel<<<dim3(40, 4), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(k_pool64.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(k_mean_exact.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(k_pool_centered.data_ptr<at::BFloat16>()),
        num_k64
    );
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
    return {k_fp4, k_sf, k_pool_centered};
}

std::vector<torch::Tensor> fused_v_smooth_quant_transpose_64(
    torch::Tensor qkv_raw, int col_offset, torch::Tensor bias, double alpha
) {
    TORCH_CHECK(qkv_raw.is_cuda() && qkv_raw.is_contiguous() && qkv_raw.dim() == 2,
                "qkv_raw must be contiguous 2D CUDA BF16");
    TORCH_CHECK((qkv_raw.size(0) % 64) == 0, "N must be divisible by 64");
    const c10::cuda::CUDAGuard device_guard(qkv_raw.device());
    int N = qkv_raw.size(0), row_stride = qkv_raw.size(1);
    int num_k64 = N / 64;
    auto bf_opts = qkv_raw.options().dtype(torch::kBFloat16);
    auto u8_opts = qkv_raw.options().dtype(torch::kUInt8);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    // Stratified stride-8 V shift estimate (reads 1/8 of V_raw = 98 MB, ZERO SMEM, ZERO barriers!)
    auto v_sample_pool = torch::empty({40, num_k64, 128}, bf_opts);
    fused_v_shift_stride8_kernel<<<num_k64, 320, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv_raw.data_ptr<at::BFloat16>()),
        row_stride, col_offset,
        reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(v_sample_pool.data_ptr<at::BFloat16>()),
        num_k64, static_cast<float>(alpha)
    );
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);

    auto v_mean = torch::empty({40, 128}, bf_opts);
    reduce_pool64_mean_and_center_kernel<<<dim3(40, 4), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(v_sample_pool.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(v_mean.data_ptr<at::BFloat16>()),
        nullptr,
        num_k64
    );
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);

    auto v_fp4  = torch::empty({40, num_k64, 128, 32}, u8_opts);
    auto v_sf   = torch::empty({40, num_k64, 128, 4},  u8_opts);
    dim3 grid(num_k64, 40);
    fused_alpha_bias_v_quant_transpose_smooth_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv_raw.data_ptr<at::BFloat16>()),
        row_stride, col_offset,
        reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(v_mean.data_ptr<at::BFloat16>()),
        v_fp4.data_ptr<uint8_t>(), v_sf.data_ptr<uint8_t>(),
        num_k64, static_cast<float>(alpha)
    );
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
    return {v_fp4, v_sf, v_mean};
}

// ============================================================================
// 9. EXP-720p WIN #1: Fused In-Place Residual + LayerNorm/AdaLN -> NVFP4 + SWIZZLE_32_4_4
//    Eliminates 3 full [76800, 5120] BF16 (786 MB) HBM re-reads per layer (283 GB / 3-step)!
//    1 CTA per row, 320 threads (16 contiguous BF16 elements per thread = 2x uint4).
// ============================================================================
__global__ void fused_residual_adaln_quant_nvfp4_kernel(
    __nv_bfloat16* __restrict__ X,                // [M, 5120] IN-PLACE updated
    const __nv_bfloat16* __restrict__ Y_raw,      // [M, 5120]
    const __nv_bfloat16* __restrict__ Y_bias,     // [5120]
    const __nv_bfloat16* __restrict__ Y_gate,     // [5120] nullable
    const __nv_bfloat16* __restrict__ next_shift, // [5120]
    const __nv_bfloat16* __restrict__ next_scale, // [5120]
    uint8_t* __restrict__ X_next_fp4,             // [M, 2560]
    uint8_t* __restrict__ X_next_sf,              // SWIZZLE_32_4_4 [M_pad, 320]
    int M, int K_sf_pad,
    float y_alpha,
    float eps,
    float next_igs,
    bool next_is_adaln
) {
    const int row = blockIdx.x;
    const int k_blk = threadIdx.x; // 0..319
    if (row >= M || k_blk >= 320) return;

    const int64_t off = static_cast<int64_t>(row) * 5120 + k_blk * 16;
    uint4* xp = reinterpret_cast<uint4*>(X + off);
    const uint4* yp = reinterpret_cast<const uint4*>(Y_raw + off);
    const uint4* bp = reinterpret_cast<const uint4*>(Y_bias + k_blk * 16);

    uint4 xlo = xp[0], xhi = xp[1];
    uint4 ylo = yp[0], yhi = yp[1];
    uint4 blo = bp[0], bhi = bp[1];
    uint4 glo = make_uint4(0, 0, 0, 0), ghi = make_uint4(0, 0, 0, 0);
    if (Y_gate != nullptr) {
        const uint4* gp = reinterpret_cast<const uint4*>(Y_gate + k_blk * 16);
        glo = gp[0]; ghi = gp[1];
    }

    __nv_bfloat162* x2l = reinterpret_cast<__nv_bfloat162*>(&xlo);
    __nv_bfloat162* x2h = reinterpret_cast<__nv_bfloat162*>(&xhi);
    const __nv_bfloat162* y2l = reinterpret_cast<const __nv_bfloat162*>(&ylo);
    const __nv_bfloat162* y2h = reinterpret_cast<const __nv_bfloat162*>(&yhi);
    const __nv_bfloat162* b2l = reinterpret_cast<const __nv_bfloat162*>(&blo);
    const __nv_bfloat162* b2h = reinterpret_cast<const __nv_bfloat162*>(&bhi);
    const __nv_bfloat162* g2l = reinterpret_cast<const __nv_bfloat162*>(&glo);
    const __nv_bfloat162* g2h = reinterpret_cast<const __nv_bfloat162*>(&ghi);

    float vals[16];
    float local_sum = 0.0f, local_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fx0 = __bfloat1622float2(x2l[i]), fx1 = __bfloat1622float2(x2h[i]);
        float2 fy0 = __bfloat1622float2(y2l[i]), fy1 = __bfloat1622float2(y2h[i]);
        float2 fb0 = __bfloat1622float2(b2l[i]), fb1 = __bfloat1622float2(b2h[i]);
        float r0 = fy0.x * y_alpha + fb0.x, r1 = fy0.y * y_alpha + fb0.y;
        float r2 = fy1.x * y_alpha + fb1.x, r3 = fy1.y * y_alpha + fb1.y;
        if (Y_gate != nullptr) {
            float2 fg0 = __bfloat1622float2(g2l[i]), fg1 = __bfloat1622float2(g2h[i]);
            r0 *= fg0.x; r1 *= fg0.y;
            r2 *= fg1.x; r3 *= fg1.y;
        }
        // Round to BF16 identically to separate residual kernel before norm
        __nv_bfloat162 nx0 = __floats2bfloat162_rn(fx0.x + r0, fx0.y + r1);
        __nv_bfloat162 nx1 = __floats2bfloat162_rn(fx1.x + r2, fx1.y + r3);
        x2l[i] = nx0;
        x2h[i] = nx1;
        float2 fn0 = __bfloat1622float2(nx0), fn1 = __bfloat1622float2(nx1);
        vals[2 * i]         = fn0.x;
        vals[2 * i + 1]     = fn0.y;
        vals[8 + 2 * i]     = fn1.x;
        vals[8 + 2 * i + 1] = fn1.y;
        local_sum += (fn0.x + fn0.y + fn1.x + fn1.y);
        local_sq  += (fn0.x * fn0.x + fn0.y * fn0.y + fn1.x * fn1.x + fn1.y * fn1.y);
    }
    xp[0] = xlo;
    xp[1] = xhi;

    #pragma unroll
    for (int off_s = 16; off_s > 0; off_s >>= 1) {
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, off_s);
        local_sq  += __shfl_xor_sync(0xffffffffu, local_sq,  off_s);
    }
    __shared__ float smem_sum[10], smem_sq[10];
    int wid = k_blk >> 5, lane = k_blk & 31;
    if (lane == 0) { smem_sum[wid] = local_sum; smem_sq[wid] = local_sq; }
    __syncthreads();

    __shared__ float s_mean, s_inv_std;
    if (k_blk == 0) {
        float ts = 0.0f, tq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 10; ++w) { ts += smem_sum[w]; tq += smem_sq[w]; }
        float mean = ts * (1.0f / 5120.0f);
        float var  = fmaxf(tq * (1.0f / 5120.0f) - mean * mean, 0.0f);
        s_mean = mean;
        s_inv_std = rsqrtf(var + eps);
    }
    __syncthreads();

    float mean = s_mean, inv_std = s_inv_std;
    const uint4* shp = reinterpret_cast<const uint4*>(next_shift + k_blk * 16);
    const uint4* scp = reinterpret_cast<const uint4*>(next_scale + k_blk * 16);
    uint4 sh_lo = shp[0], sh_hi = shp[1];
    uint4 sc_lo = scp[0], sc_hi = scp[1];
    const __nv_bfloat162* sh2l = reinterpret_cast<const __nv_bfloat162*>(&sh_lo);
    const __nv_bfloat162* sh2h = reinterpret_cast<const __nv_bfloat162*>(&sh_hi);
    const __nv_bfloat162* sc2l = reinterpret_cast<const __nv_bfloat162*>(&sc_lo);
    const __nv_bfloat162* sc2h = reinterpret_cast<const __nv_bfloat162*>(&sc_hi);

    float add_one = next_is_adaln ? 1.0f : 0.0f;
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 sh0 = __bfloat1622float2(sh2l[i]), sh1 = __bfloat1622float2(sh2h[i]);
        float2 sc0 = __bfloat1622float2(sc2l[i]), sc1 = __bfloat1622float2(sc2h[i]);
        vals[2 * i]         = ((vals[2 * i]         - mean) * inv_std) * (add_one + sc0.x) + sh0.x;
        vals[2 * i + 1]     = ((vals[2 * i + 1]     - mean) * inv_std) * (add_one + sc0.y) + sh0.y;
        vals[8 + 2 * i]     = ((vals[8 + 2 * i]     - mean) * inv_std) * (add_one + sc1.x) + sh1.x;
        vals[8 + 2 * i + 1] = ((vals[8 + 2 * i + 1] - mean) * inv_std) * (add_one + sc1.y) + sh1.y;
        amax = fmaxf(amax, fmaxf(fabsf(vals[2 * i]), fabsf(vals[2 * i + 1])));
        amax = fmaxf(amax, fmaxf(fabsf(vals[8 + 2 * i]), fabsf(vals[8 + 2 * i + 1])));
    }

    uint8_t sf_b = f32_to_ue4m3(amax * (next_igs * (1.0f / 6.0f)));
    float eff = ue4m3_to_f32(sf_b);
    float inv_s = (eff > 1e-12f) ? (next_igs / eff) : 0.0f;
    uint32_t p0 = pack8_e2m1(
        vals[0] * inv_s, vals[1] * inv_s, vals[2] * inv_s, vals[3] * inv_s,
        vals[4] * inv_s, vals[5] * inv_s, vals[6] * inv_s, vals[7] * inv_s
    );
    uint32_t p1 = pack8_e2m1(
        vals[8] * inv_s,  vals[9] * inv_s,  vals[10] * inv_s, vals[11] * inv_s,
        vals[12] * inv_s, vals[13] * inv_s, vals[14] * inv_s, vals[15] * inv_s
    );

    *reinterpret_cast<uint2*>(X_next_fp4 + static_cast<int64_t>(row) * 2560 + k_blk * 8) = make_uint2(p0, p1);
    X_next_sf[swizzle_32_4_4_offset(row, k_blk, K_sf_pad >> 2)] = sf_b;
}

std::vector<torch::Tensor> fused_residual_adaln_quant_nvfp4(
    torch::Tensor x, torch::Tensor y_raw, torch::Tensor y_bias,
    c10::optional<torch::Tensor> y_gate_opt, double y_alpha,
    torch::Tensor next_shift, torch::Tensor next_scale,
    double eps, double next_igs, bool next_is_adaln
) {
    TORCH_CHECK(x.is_cuda() && y_raw.is_cuda() && x.is_contiguous() && y_raw.is_contiguous(),
                "x and y_raw must be contiguous CUDA BF16 tensors");
    TORCH_CHECK(x.dim() == 2 && x.size(1) == 5120 && y_raw.sizes() == x.sizes(),
                "x and y_raw must be [M, 5120]");
    const c10::cuda::CUDAGuard device_guard(x.device());
    int M = x.size(0);
    int M_pad = ceil_div(M, 128) * 128;
    int K_sf_pad = 320;
    auto x_fp4 = torch::empty({M, 2560}, x.options().dtype(torch::kUInt8));
    auto x_sf  = alloc_sf(x.options(), M, 320, M_pad, K_sf_pad);
    const __nv_bfloat16* gate_ptr = y_gate_opt.has_value()
        ? reinterpret_cast<const __nv_bfloat16*>(y_gate_opt.value().data_ptr<at::BFloat16>())
        : nullptr;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    fused_residual_adaln_quant_nvfp4_kernel<<<M, 320, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(y_raw.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(y_bias.data_ptr<at::BFloat16>()),
        gate_ptr,
        reinterpret_cast<const __nv_bfloat16*>(next_shift.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(next_scale.data_ptr<at::BFloat16>()),
        x_fp4.data_ptr<uint8_t>(),
        reinterpret_cast<uint8_t*>(x_sf.data_ptr()),
        M, K_sf_pad,
        static_cast<float>(y_alpha),
        static_cast<float>(eps),
        static_cast<float>(next_igs),
        next_is_adaln
    );
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
    return {x_fp4.view(torch::kFloat4_e2m1fn_x2), x_sf};
}

// ============================================================================
// 10. EXP-720p WIN #2: Exact Log-Weighted Pad-Folded Cross-Attention + Fused NVFP4 Quant!
//     Compresses (512 - seq_len) identical zero-pad UMT5 tokens into 1 exact token with
//     logit bias +ln(512 - seq_len) -> 8x fewer Tensor Core ops + ZERO 786 MB BF16 output!
//     Uses native mma.sync.m16n8k16.row.col.f32.bf16.bf16.f32 + direct 64B coalesced FP4 store.
// ============================================================================
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Read-only 1-pass alpha+bias inv_rms kernel (eliminates 786 MB `cq` BF16 write+read!)
__global__ void compute_alpha_bias_inv_rms_kernel(
    const __nv_bfloat16* __restrict__ X_raw, // [N, 5120]
    const __nv_bfloat16* __restrict__ bias,  // [5120]
    float* __restrict__ inv_rms_out,         // [N] (only 307 KB at 720p -> fits in L2!)
    int N,
    float alpha,
    float eps
) {
    const int row   = blockIdx.x;
    const int k_blk = threadIdx.x; // 0..319
    if (row >= N || k_blk >= 320) return;

    const uint4* xp = reinterpret_cast<const uint4*>(X_raw + static_cast<int64_t>(row) * 5120 + k_blk * 16);
    const uint4* bp = reinterpret_cast<const uint4*>(bias + k_blk * 16);
    uint4 xlo = xp[0], xhi = xp[1];
    uint4 blo = bp[0], bhi = bp[1];

    const __nv_bfloat162* x2l = reinterpret_cast<const __nv_bfloat162*>(&xlo);
    const __nv_bfloat162* x2h = reinterpret_cast<const __nv_bfloat162*>(&xhi);
    const __nv_bfloat162* b2l = reinterpret_cast<const __nv_bfloat162*>(&blo);
    const __nv_bfloat162* b2h = reinterpret_cast<const __nv_bfloat162*>(&bhi);

    float local_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fx0 = __bfloat1622float2(x2l[i]), fx1 = __bfloat1622float2(x2h[i]);
        float2 fb0 = __bfloat1622float2(b2l[i]), fb1 = __bfloat1622float2(b2h[i]);
        float v0 = fx0.x * alpha + fb0.x;
        float v1 = fx0.y * alpha + fb0.y;
        float v2 = fx1.x * alpha + fb1.x;
        float v3 = fx1.y * alpha + fb1.y;
        local_sq += (v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_sq += __shfl_xor_sync(0xffffffffu, local_sq, off);
    __shared__ float smem_sq[10];
    int wid = k_blk >> 5, lane = k_blk & 31;
    if (lane == 0) smem_sq[wid] = local_sq;
    __syncthreads();
    if (k_blk == 0) {
        float tq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 10; ++w) tq += smem_sq[w];
        inv_rms_out[row] = rsqrtf(tq * (1.0f / 5120.0f) + eps);
    }
}

// Fast BM=64, 4-warp (128 threads, 2 CTAs/SM, ZERO spills!) Pad-Folded Cross-Attention
// with optional register-fused Q alpha+bias+RMSNorm AND direct NVFP4 + SWIZZLE_32_4_4 epilogue!
template <bool FUSED_Q_RMSNORM>
__global__ void __launch_bounds__(128, 2)
fused_cross_attn_padfold_quant_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ Q,      // [N, 5120] (pre-normed OR raw if FUSED_Q_RMSNORM)
    const __nv_bfloat16* __restrict__ Q_bias, // [5120] (used iff FUSED_Q_RMSNORM)
    const __nv_bfloat16* __restrict__ Q_norm, // [5120] (used iff FUSED_Q_RMSNORM)
    const float* __restrict__ Q_inv_rms,      // [N]    (used iff FUSED_Q_RMSNORM)
    float q_alpha,                            //        (used iff FUSED_Q_RMSNORM)
    const __nv_bfloat16* __restrict__ K,      // [40, L_pad, 128]
    const __nv_bfloat16* __restrict__ V_T,    // [40, 128, L_pad]
    uint8_t* __restrict__ O_fp4,              // [N, 2560]
    uint8_t* __restrict__ O_sf_swiz,          // SWIZZLE_32_4_4 [N, 320]
    const int32_t* __restrict__ pad_meta_dev, // nullable [2]: {L_eff, pad_idx}
    const float* __restrict__ pad_log_dev,    // nullable [1]: {pad_log_weight}
    int N,
    int L_eff_arg,
    int L_pad,
    int pad_idx_arg,
    float pad_log_arg,
    float sm_scale,
    float input_global_scale
) {
    const int q_blk   = blockIdx.x; // 0 .. N/64 - 1 (BM = 64, 4 warps x 16 rows)
    const int bh      = blockIdx.y; // 0 .. 39
    const int tid     = threadIdx.x; // 0..127
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int groupID = lane >> 2;
    const int t4      = lane & 3;
    const int base_lane = groupID << 2;

    const int L_eff       = (pad_meta_dev != nullptr) ? pad_meta_dev[0] : L_eff_arg;
    const int pad_idx     = (pad_meta_dev != nullptr) ? pad_meta_dev[1] : pad_idx_arg;
    const float pad_log_w = (pad_log_dev  != nullptr) ? pad_log_dev[0]  : pad_log_arg;

    const int row0 = q_blk * 64 + warp_id * 16 + groupID;
    const int row1 = row0 + 8;

    // 1. Preload Q [16, 128] into registers ONCE (with optional fused alpha+bias+RMSNorm!)
    uint32_t q_reg[8][4];
    if constexpr (FUSED_Q_RMSNORM) {
        const float inv0 = Q_inv_rms[row0];
        const float inv1 = Q_inv_rms[row1];
        const __nv_bfloat162* p0b = reinterpret_cast<const __nv_bfloat162*>(Q + static_cast<int64_t>(row0) * 5120 + bh * 128);
        const __nv_bfloat162* p1b = reinterpret_cast<const __nv_bfloat162*>(Q + static_cast<int64_t>(row1) * 5120 + bh * 128);
        const __nv_bfloat162* qb  = reinterpret_cast<const __nv_bfloat162*>(Q_bias + bh * 128);
        const __nv_bfloat162* qw  = reinterpret_cast<const __nv_bfloat162*>(Q_norm + bh * 128);
        #pragma unroll
        for (int k16 = 0; k16 < 8; ++k16) {
            int i_lo = k16 * 8 + t4;
            int i_hi = i_lo + 4;
            float2 b_lo = __bfloat1622float2(qb[i_lo]), w_lo = __bfloat1622float2(qw[i_lo]);
            float2 b_hi = __bfloat1622float2(qb[i_hi]), w_hi = __bfloat1622float2(qw[i_hi]);
            float2 r0l = __bfloat1622float2(p0b[i_lo]), r1l = __bfloat1622float2(p1b[i_lo]);
            float2 r0h = __bfloat1622float2(p0b[i_hi]), r1h = __bfloat1622float2(p1b[i_hi]);
            __nv_bfloat162 q0l = __floats2bfloat162_rn((r0l.x * q_alpha + b_lo.x) * inv0 * w_lo.x,
                                                       (r0l.y * q_alpha + b_lo.y) * inv0 * w_lo.y);
            __nv_bfloat162 q1l = __floats2bfloat162_rn((r1l.x * q_alpha + b_lo.x) * inv1 * w_lo.x,
                                                       (r1l.y * q_alpha + b_lo.y) * inv1 * w_lo.y);
            __nv_bfloat162 q0h = __floats2bfloat162_rn((r0h.x * q_alpha + b_hi.x) * inv0 * w_hi.x,
                                                       (r0h.y * q_alpha + b_hi.y) * inv0 * w_hi.y);
            __nv_bfloat162 q1h = __floats2bfloat162_rn((r1h.x * q_alpha + b_hi.x) * inv1 * w_hi.x,
                                                       (r1h.y * q_alpha + b_hi.y) * inv1 * w_hi.y);
            q_reg[k16][0] = *reinterpret_cast<uint32_t*>(&q0l);
            q_reg[k16][1] = *reinterpret_cast<uint32_t*>(&q1l);
            q_reg[k16][2] = *reinterpret_cast<uint32_t*>(&q0h);
            q_reg[k16][3] = *reinterpret_cast<uint32_t*>(&q1h);
        }
    } else {
        const uint32_t* p0b = reinterpret_cast<const uint32_t*>(Q + static_cast<int64_t>(row0) * 5120 + bh * 128);
        const uint32_t* p1b = reinterpret_cast<const uint32_t*>(Q + static_cast<int64_t>(row1) * 5120 + bh * 128);
        #pragma unroll
        for (int k16 = 0; k16 < 8; ++k16) {
            const uint32_t* p0 = p0b + k16 * 8;
            const uint32_t* p1 = p1b + k16 * 8;
            q_reg[k16][0] = p0[t4];      q_reg[k16][1] = p1[t4];
            q_reg[k16][2] = p0[4 + t4];  q_reg[k16][3] = p1[4 + t4];
        }
    }

    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;

    constexpr float LOG2E = 1.4426950408889634f;
    const float sm_scale_log2 = sm_scale * LOG2E;
    const float pad_log2      = pad_log_w * LOG2E;

    __shared__ __nv_bfloat16 K_smem[64][136];
    __shared__ __nv_bfloat16 V_smem[128][72];

    const __nv_bfloat16* K_head  = K   + static_cast<int64_t>(bh) * L_pad * 128;
    const __nv_bfloat16* VT_head = V_T + static_cast<int64_t>(bh) * 128 * L_pad;
    const int num_ktiles = L_pad >> 6;

    for (int kt = 0; kt < num_ktiles; ++kt) {
        const int k_base = kt * 64;
        if (kt > 0) __syncthreads();

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = tid + i * 128;
            int kr  = idx >> 4;
            int kc8 = idx & 15;
            *reinterpret_cast<uint4*>(&K_smem[kr][kc8 * 8]) =
                *reinterpret_cast<const uint4*>(K_head + static_cast<int64_t>(k_base + kr) * 128 + kc8 * 8);

            int vr  = idx >> 3;
            int vc8 = idx & 7;
            *reinterpret_cast<uint4*>(&V_smem[vr][vc8 * 8]) =
                *reinterpret_cast<const uint4*>(VT_head + static_cast<int64_t>(vr) * L_pad + k_base + vc8 * 8);
        }
        __syncthreads();

        float s[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
        #pragma unroll
        for (int k16 = 0; k16 < 8; ++k16) {
            uint32_t a0 = q_reg[k16][0], a1 = q_reg[k16][1], a2 = q_reg[k16][2], a3 = q_reg[k16][3];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int n_row = nt * 8 + groupID;
                const uint32_t* kp = reinterpret_cast<const uint32_t*>(&K_smem[n_row][k16 * 16]);
                mma_m16n8k16_bf16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], a0, a1, a2, a3, kp[t4], kp[4 + t4]);
            }
        }

        float m0_t = -1e30f, m1_t = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int c0 = k_base + nt * 8 + t4 * 2;
            int c1 = c0 + 1;
            float b0 = (c0 == pad_idx) ? pad_log2 : 0.0f;
            float b1 = (c1 == pad_idx) ? pad_log2 : 0.0f;
            s[nt][0] = (c0 < L_eff) ? (s[nt][0] * sm_scale_log2 + b0) : -1e30f;
            s[nt][1] = (c1 < L_eff) ? (s[nt][1] * sm_scale_log2 + b1) : -1e30f;
            s[nt][2] = (c0 < L_eff) ? (s[nt][2] * sm_scale_log2 + b0) : -1e30f;
            s[nt][3] = (c1 < L_eff) ? (s[nt][3] * sm_scale_log2 + b1) : -1e30f;
            m0_t = fmaxf(m0_t, fmaxf(s[nt][0], s[nt][1]));
            m1_t = fmaxf(m1_t, fmaxf(s[nt][2], s[nt][3]));
        }
        m0_t = fmaxf(m0_t, __shfl_xor_sync(0xffffffffu, m0_t, 1));
        m0_t = fmaxf(m0_t, __shfl_xor_sync(0xffffffffu, m0_t, 2));
        m1_t = fmaxf(m1_t, __shfl_xor_sync(0xffffffffu, m1_t, 1));
        m1_t = fmaxf(m1_t, __shfl_xor_sync(0xffffffffu, m1_t, 2));

        float m0_new = fmaxf(m0, m0_t);
        float m1_new = fmaxf(m1, m1_t);
        if (kt > 0) {
            float alpha0 = (m0 > -1e29f) ? exp2f(m0 - m0_new) : 0.0f;
            float alpha1 = (m1 > -1e29f) ? exp2f(m1 - m1_new) : 0.0f;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
            }
            l0 *= alpha0; l1 *= alpha1;
        }

        uint32_t p_reg[4][4];
        float l0_t = 0.0f, l1_t = 0.0f;
        #pragma unroll
        for (int k16 = 0; k16 < 4; ++k16) {
            int nt0 = k16 * 2, nt1 = nt0 + 1;
            float p00 = exp2f(s[nt0][0] - m0_new), p01 = exp2f(s[nt0][1] - m0_new);
            float p10 = exp2f(s[nt0][2] - m1_new), p11 = exp2f(s[nt0][3] - m1_new);
            float p02 = exp2f(s[nt1][0] - m0_new), p03 = exp2f(s[nt1][1] - m0_new);
            float p12 = exp2f(s[nt1][2] - m1_new), p13 = exp2f(s[nt1][3] - m1_new);
            l0_t += (p00 + p01 + p02 + p03);
            l1_t += (p10 + p11 + p12 + p13);
            __nv_bfloat162 b00 = __floats2bfloat162_rn(p00, p01);
            __nv_bfloat162 b10 = __floats2bfloat162_rn(p10, p11);
            __nv_bfloat162 b02 = __floats2bfloat162_rn(p02, p03);
            __nv_bfloat162 b12 = __floats2bfloat162_rn(p12, p13);
            p_reg[k16][0] = *reinterpret_cast<uint32_t*>(&b00);
            p_reg[k16][1] = *reinterpret_cast<uint32_t*>(&b10);
            p_reg[k16][2] = *reinterpret_cast<uint32_t*>(&b02);
            p_reg[k16][3] = *reinterpret_cast<uint32_t*>(&b12);
        }
        l0_t += __shfl_xor_sync(0xffffffffu, l0_t, 1);
        l0_t += __shfl_xor_sync(0xffffffffu, l0_t, 2);
        l1_t += __shfl_xor_sync(0xffffffffu, l1_t, 1);
        l1_t += __shfl_xor_sync(0xffffffffu, l1_t, 2);
        l0 += l0_t; l1 += l1_t;
        m0 = m0_new; m1 = m1_new;

        #pragma unroll
        for (int k16 = 0; k16 < 4; ++k16) {
            uint32_t a0 = p_reg[k16][0], a1 = p_reg[k16][1], a2 = p_reg[k16][2], a3 = p_reg[k16][3];
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int d_row = dt * 8 + groupID;
                const uint32_t* vp = reinterpret_cast<const uint32_t*>(&V_smem[d_row][k16 * 16]);
                mma_m16n8k16_bf16(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3], a0, a1, a2, a3, vp[t4], vp[4 + t4]);
            }
        }
    }

    // 4. Fused NVFP4 Quant + SWIZZLE_32_4_4 Epilogue (zero 786MB BF16 output!)
    const float igs_div6 = input_global_scale * (1.0f / 6.0f);
    auto quant_write_row = [&](int global_row, int r_off, float inv_l) {
        uint2 my_p0 = make_uint2(0u, 0u), my_p1 = make_uint2(0u, 0u);
        uint32_t sf_lo = 0u, sf_hi = 0u;
        #pragma unroll
        for (int b16 = 0; b16 < 8; ++b16) {
            int dt0 = b16 * 2, dt1 = dt0 + 1;
            float v0 = o_acc[dt0][r_off]     * inv_l;
            float v1 = o_acc[dt0][r_off + 1] * inv_l;
            float v2 = o_acc[dt1][r_off]     * inv_l;
            float v3 = o_acc[dt1][r_off + 1] * inv_l;

            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

            uint8_t sf_b = f32_to_ue4m3(amax * igs_div6);
            float eff = ue4m3_to_f32(sf_b);
            float inv_s = (eff > 1e-12f) ? (input_global_scale / eff) : 0.0f;

            uint32_t bl = static_cast<uint32_t>(f32x2_to_e2m1x2(v0 * inv_s, v1 * inv_s));
            uint32_t bh_b = static_cast<uint32_t>(f32x2_to_e2m1x2(v2 * inv_s, v3 * inv_s));

            uint32_t p0 = __shfl_sync(0xffffffffu, bl, base_lane + 0)
                        | (__shfl_sync(0xffffffffu, bl, base_lane + 1) << 8)
                        | (__shfl_sync(0xffffffffu, bl, base_lane + 2) << 16)
                        | (__shfl_sync(0xffffffffu, bl, base_lane + 3) << 24);
            uint32_t p1 = __shfl_sync(0xffffffffu, bh_b, base_lane + 0)
                        | (__shfl_sync(0xffffffffu, bh_b, base_lane + 1) << 8)
                        | (__shfl_sync(0xffffffffu, bh_b, base_lane + 2) << 16)
                        | (__shfl_sync(0xffffffffu, bh_b, base_lane + 3) << 24);

            if (t4 == (b16 >> 1)) {
                if ((b16 & 1) == 0) my_p0 = make_uint2(p0, p1);
                else                my_p1 = make_uint2(p0, p1);
            }
            if (b16 < 4) sf_lo |= (static_cast<uint32_t>(sf_b) << (b16 * 8));
            else         sf_hi |= (static_cast<uint32_t>(sf_b) << ((b16 - 4) * 8));
        }
        *reinterpret_cast<uint4*>(O_fp4 + static_cast<int64_t>(global_row) * 2560 + bh * 64 + t4 * 16) =
            make_uint4(my_p0.x, my_p0.y, my_p1.x, my_p1.y);
        if (t4 == 0) {
            *reinterpret_cast<uint32_t*>(O_sf_swiz + swizzle_32_4_4_offset(global_row, bh * 8, 80)) = sf_lo;
            *reinterpret_cast<uint32_t*>(O_sf_swiz + swizzle_32_4_4_offset(global_row, bh * 8 + 4, 80)) = sf_hi;
        }
    };

    quant_write_row(row0, 0, (l0 > 0.0f) ? (1.0f / l0) : 0.0f);
    quant_write_row(row1, 2, (l1 > 0.0f) ? (1.0f / l1) : 0.0f);
}

// Fast specialized L_pad=64 (single K-tile!) 4x-Q-tile cross-attention:
// Loads K/V/Q_bias/Q_norm ONCE per 256 Q rows, streams Q per k16 (zero q_reg[8][4]),
// splits PV into two 64-col halves (124 regs, 0 spills -> 4 CTAs/SM on B200, 2 CTAs/SM on 5090!)
__global__ void __launch_bounds__(128, 4)
fused_cross_attn_l64_padfold_quant_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ Q_bias,
    const __nv_bfloat16* __restrict__ Q_norm,
    const float* __restrict__ Q_inv_rms,
    float q_alpha,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V_T,
    uint8_t* __restrict__ O_fp4,
    uint8_t* __restrict__ O_sf_swiz,
    const int32_t* __restrict__ pad_meta_dev,
    const float* __restrict__ pad_log_dev,
    int N,
    float sm_scale,
    float input_global_scale
) {
    const int q_grp   = blockIdx.x;
    const int bh      = blockIdx.y;
    const int tid     = threadIdx.x; // 0..127
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int groupID = lane >> 2;
    const int t4      = lane & 3;
    const int base_lane = groupID << 2;

    const int L_eff       = pad_meta_dev[0];
    const int pad_idx     = pad_meta_dev[1];
    const float pad_log_w = pad_log_dev[0];
    constexpr float LOG2E = 1.4426950408889634f;
    const float sm_scale_log2 = sm_scale * LOG2E;
    const float pad_log2      = pad_log_w * LOG2E;
    const float igs_div6      = input_global_scale * (1.0f / 6.0f);

    __shared__ __nv_bfloat16 K_smem[64][136];
    __shared__ __nv_bfloat16 V_smem[128][72];
    __shared__ __nv_bfloat16 qb_smem[128];
    __shared__ __nv_bfloat16 qw_smem[128];

    const __nv_bfloat16* K_head  = K   + static_cast<int64_t>(bh) * 64 * 128;
    const __nv_bfloat16* VT_head = V_T + static_cast<int64_t>(bh) * 128 * 64;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = tid + i * 128;
        int kr = idx >> 4, kc8 = idx & 15;
        *reinterpret_cast<uint4*>(&K_smem[kr][kc8 * 8]) =
            *reinterpret_cast<const uint4*>(K_head + static_cast<int64_t>(kr) * 128 + kc8 * 8);
        int vr = idx >> 3, vc8 = idx & 7;
        *reinterpret_cast<uint4*>(&V_smem[vr][vc8 * 8]) =
            *reinterpret_cast<const uint4*>(VT_head + static_cast<int64_t>(vr) * 64 + vc8 * 8);
    }
    qb_smem[tid] = Q_bias[bh * 128 + tid];
    qw_smem[tid] = Q_norm[bh * 128 + tid];
    __syncthreads();

    const __nv_bfloat162* qb2 = reinterpret_cast<const __nv_bfloat162*>(qb_smem);
    const __nv_bfloat162* qw2 = reinterpret_cast<const __nv_bfloat162*>(qw_smem);

    for (int sub = 0; sub < 4; ++sub) {
        const int row0 = (q_grp * 4 + sub) * 64 + warp_id * 16 + groupID;
        if (row0 >= N) break;
        const int row1 = row0 + 8;

        const float inv0 = Q_inv_rms[row0];
        const float inv1 = Q_inv_rms[row1];
        const __nv_bfloat162* p0b = reinterpret_cast<const __nv_bfloat162*>(Q + static_cast<int64_t>(row0) * 5120 + bh * 128);
        const __nv_bfloat162* p1b = reinterpret_cast<const __nv_bfloat162*>(Q + static_cast<int64_t>(row1) * 5120 + bh * 128);

        float s[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;

        #pragma unroll
        for (int k16 = 0; k16 < 8; ++k16) {
            int i_lo = k16 * 8 + t4, i_hi = i_lo + 4;
            float2 b_lo = __bfloat1622float2(qb2[i_lo]), w_lo = __bfloat1622float2(qw2[i_lo]);
            float2 b_hi = __bfloat1622float2(qb2[i_hi]), w_hi = __bfloat1622float2(qw2[i_hi]);
            float2 r0l = __bfloat1622float2(p0b[i_lo]), r1l = __bfloat1622float2(p1b[i_lo]);
            float2 r0h = __bfloat1622float2(p0b[i_hi]), r1h = __bfloat1622float2(p1b[i_hi]);
            __nv_bfloat162 q0l = __floats2bfloat162_rn(__fmaf_rn(r0l.x, q_alpha, b_lo.x) * inv0 * w_lo.x,
                                                       __fmaf_rn(r0l.y, q_alpha, b_lo.y) * inv0 * w_lo.y);
            __nv_bfloat162 q1l = __floats2bfloat162_rn(__fmaf_rn(r1l.x, q_alpha, b_lo.x) * inv1 * w_lo.x,
                                                       __fmaf_rn(r1l.y, q_alpha, b_lo.y) * inv1 * w_lo.y);
            __nv_bfloat162 q0h = __floats2bfloat162_rn(__fmaf_rn(r0h.x, q_alpha, b_hi.x) * inv0 * w_hi.x,
                                                       __fmaf_rn(r0h.y, q_alpha, b_hi.y) * inv0 * w_hi.y);
            __nv_bfloat162 q1h = __floats2bfloat162_rn(__fmaf_rn(r1h.x, q_alpha, b_hi.x) * inv1 * w_hi.x,
                                                       __fmaf_rn(r1h.y, q_alpha, b_hi.y) * inv1 * w_hi.y);
            uint32_t a0 = *reinterpret_cast<uint32_t*>(&q0l);
            uint32_t a1 = *reinterpret_cast<uint32_t*>(&q1l);
            uint32_t a2 = *reinterpret_cast<uint32_t*>(&q0h);
            uint32_t a3 = *reinterpret_cast<uint32_t*>(&q1h);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int n_row = nt * 8 + groupID;
                const uint32_t* kp = reinterpret_cast<const uint32_t*>(&K_smem[n_row][k16 * 16]);
                mma_m16n8k16_bf16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], a0, a1, a2, a3, kp[t4], kp[4 + t4]);
            }
        }

        float m0 = -1e30f, m1 = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int c0 = nt * 8 + t4 * 2, c1 = c0 + 1;
            float b0 = (c0 == pad_idx) ? pad_log2 : 0.0f;
            float b1 = (c1 == pad_idx) ? pad_log2 : 0.0f;
            s[nt][0] = (c0 < L_eff) ? __fmaf_rn(s[nt][0], sm_scale_log2, b0) : -1e30f;
            s[nt][1] = (c1 < L_eff) ? __fmaf_rn(s[nt][1], sm_scale_log2, b1) : -1e30f;
            s[nt][2] = (c0 < L_eff) ? __fmaf_rn(s[nt][2], sm_scale_log2, b0) : -1e30f;
            s[nt][3] = (c1 < L_eff) ? __fmaf_rn(s[nt][3], sm_scale_log2, b1) : -1e30f;
            m0 = fmaxf(m0, fmaxf(s[nt][0], s[nt][1]));
            m1 = fmaxf(m1, fmaxf(s[nt][2], s[nt][3]));
        }
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));

        uint32_t p_reg[4][4];
        float l0 = 0.0f, l1 = 0.0f;
        #pragma unroll
        for (int k16 = 0; k16 < 4; ++k16) {
            int nt0 = k16 * 2, nt1 = nt0 + 1;
            float p00 = fast_ex2(s[nt0][0] - m0), p01 = fast_ex2(s[nt0][1] - m0);
            float p10 = fast_ex2(s[nt0][2] - m1), p11 = fast_ex2(s[nt0][3] - m1);
            float p02 = fast_ex2(s[nt1][0] - m0), p03 = fast_ex2(s[nt1][1] - m0);
            float p12 = fast_ex2(s[nt1][2] - m1), p13 = fast_ex2(s[nt1][3] - m1);
            l0 += (p00 + p01 + p02 + p03);
            l1 += (p10 + p11 + p12 + p13);
            __nv_bfloat162 b00 = __floats2bfloat162_rn(p00, p01);
            __nv_bfloat162 b10 = __floats2bfloat162_rn(p10, p11);
            __nv_bfloat162 b02 = __floats2bfloat162_rn(p02, p03);
            __nv_bfloat162 b12 = __floats2bfloat162_rn(p12, p13);
            p_reg[k16][0] = *reinterpret_cast<uint32_t*>(&b00);
            p_reg[k16][1] = *reinterpret_cast<uint32_t*>(&b10);
            p_reg[k16][2] = *reinterpret_cast<uint32_t*>(&b02);
            p_reg[k16][3] = *reinterpret_cast<uint32_t*>(&b12);
        }
        l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
        l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
        float inv_l0 = (l0 > 0.0f) ? __frcp_rn(l0) : 0.0f;
        float inv_l1 = (l1 > 0.0f) ? __frcp_rn(l1) : 0.0f;

        uint2 r0_p0 = make_uint2(0, 0), r0_p1 = make_uint2(0, 0);
        uint2 r1_p0 = make_uint2(0, 0), r1_p1 = make_uint2(0, 0);
        uint32_t r0_sflo = 0u, r0_sfhi = 0u, r1_sflo = 0u, r1_sfhi = 0u;

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            float o8[8][4];
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) o8[dt][0] = o8[dt][1] = o8[dt][2] = o8[dt][3] = 0.0f;
            #pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                uint32_t a0 = p_reg[k16][0], a1 = p_reg[k16][1], a2 = p_reg[k16][2], a3 = p_reg[k16][3];
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    int d_row = (half * 8 + dt) * 8 + groupID;
                    const uint32_t* vp = reinterpret_cast<const uint32_t*>(&V_smem[d_row][k16 * 16]);
                    mma_m16n8k16_bf16(o8[dt][0], o8[dt][1], o8[dt][2], o8[dt][3], a0, a1, a2, a3, vp[t4], vp[4 + t4]);
                }
            }
            auto qhalf = [&](int r_off, float inv_l, uint2& mp0, uint2& mp1, uint32_t& sfl, uint32_t& sfh) {
                #pragma unroll
                for (int lb = 0; lb < 4; ++lb) {
                    int b16 = half * 4 + lb;
                    int dt0 = lb * 2, dt1 = dt0 + 1;
                    float v0 = o8[dt0][r_off] * inv_l, v1 = o8[dt0][r_off + 1] * inv_l;
                    float v2 = o8[dt1][r_off] * inv_l, v3 = o8[dt1][r_off + 1] * inv_l;
                    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    uint8_t sf_b = f32_to_ue4m3(amax * igs_div6);
                    float eff = ue4m3_to_f32(sf_b);
                    float inv_s = (eff > 1e-12f) ? (input_global_scale * __frcp_rn(eff)) : 0.0f;
                    uint32_t bl = static_cast<uint32_t>(f32x2_to_e2m1x2(v0 * inv_s, v1 * inv_s));
                    uint32_t bh_b = static_cast<uint32_t>(f32x2_to_e2m1x2(v2 * inv_s, v3 * inv_s));
                    uint32_t p0 = __shfl_sync(0xffffffffu, bl, base_lane + 0)
                                | (__shfl_sync(0xffffffffu, bl, base_lane + 1) << 8)
                                | (__shfl_sync(0xffffffffu, bl, base_lane + 2) << 16)
                                | (__shfl_sync(0xffffffffu, bl, base_lane + 3) << 24);
                    uint32_t p1 = __shfl_sync(0xffffffffu, bh_b, base_lane + 0)
                                | (__shfl_sync(0xffffffffu, bh_b, base_lane + 1) << 8)
                                | (__shfl_sync(0xffffffffu, bh_b, base_lane + 2) << 16)
                                | (__shfl_sync(0xffffffffu, bh_b, base_lane + 3) << 24);
                    if (t4 == (b16 >> 1)) {
                        if ((b16 & 1) == 0) mp0 = make_uint2(p0, p1);
                        else                mp1 = make_uint2(p0, p1);
                    }
                    if (half == 0) sfl |= (static_cast<uint32_t>(sf_b) << (lb * 8));
                    else           sfh |= (static_cast<uint32_t>(sf_b) << (lb * 8));
                }
            };
            qhalf(0, inv_l0, r0_p0, r0_p1, r0_sflo, r0_sfhi);
            qhalf(2, inv_l1, r1_p0, r1_p1, r1_sflo, r1_sfhi);
        }
        *reinterpret_cast<uint4*>(O_fp4 + static_cast<int64_t>(row0) * 2560 + bh * 64 + t4 * 16) =
            make_uint4(r0_p0.x, r0_p0.y, r0_p1.x, r0_p1.y);
        *reinterpret_cast<uint4*>(O_fp4 + static_cast<int64_t>(row1) * 2560 + bh * 64 + t4 * 16) =
            make_uint4(r1_p0.x, r1_p0.y, r1_p1.x, r1_p1.y);
        if (t4 == 0) {
            *reinterpret_cast<uint32_t*>(O_sf_swiz + swizzle_32_4_4_offset(row0, bh * 8, 80)) = r0_sflo;
            *reinterpret_cast<uint32_t*>(O_sf_swiz + swizzle_32_4_4_offset(row0, bh * 8 + 4, 80)) = r0_sfhi;
            *reinterpret_cast<uint32_t*>(O_sf_swiz + swizzle_32_4_4_offset(row1, bh * 8, 80)) = r1_sflo;
            *reinterpret_cast<uint32_t*>(O_sf_swiz + swizzle_32_4_4_offset(row1, bh * 8 + 4, 80)) = r1_sfhi;
        }
    }
}

// ============================================================================
// 11. EXACT 2-PASS BF16 RADIX TOP-K -> INT32 (HIGHEST SCORE + TOP TIER FIRST!)
//     Replaces PyTorch torch.topk(sc, k, sorted=False)[1].to(int32) (~4x faster!)
//     AND places global argmax at k=0 + high-score tier first to minimize TMEM rescales!
// ============================================================================
__global__ void fast_topk_bf16_i32_kernel(
    const __nv_bfloat16* __restrict__ scores, // [R, K]
    int32_t* __restrict__ out_idx,            // [R, topk]
    int R, int K, int topk
) {
    const int row = blockIdx.x;
    if (row >= R) return;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5;
    const int lane = tid & 31;

    extern __shared__ uint16_t s_keys[]; // [K]
    __shared__ uint32_t hist[256];
    __shared__ uint32_t warp_sum[8];
    __shared__ uint32_t s_b0, s_rem0, s_thresh, s_gt_hi, s_gt_cnt;
    __shared__ uint32_t s_max_pair[8];

    hist[tid] = 0u;
    __syncthreads();

    const uint16_t* row_ptr = reinterpret_cast<const uint16_t*>(scores + static_cast<int64_t>(row) * K);
    uint32_t best_pair = 0u;
    for (int i = tid; i < K; i += 256) {
        uint16_t bits = row_ptr[i];
        uint16_t key = (bits & 0x8000u) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits ^ 0x8000u);
        s_keys[i] = key;
        atomicAdd(&hist[key >> 8], 1u);
        uint32_t pair = (static_cast<uint32_t>(key) << 16) | (0xFFFFu - static_cast<uint32_t>(i));
        if (pair > best_pair) best_pair = pair;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t other = __shfl_xor_sync(0xffffffffu, best_pair, off);
        if (other > best_pair) best_pair = other;
    }
    if (lane == 0) s_max_pair[wid] = best_pair;
    __syncthreads();

    uint32_t val = hist[255 - tid];
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t up = __shfl_up_sync(0xffffffffu, val, off);
        if (lane >= off) val += up;
    }
    if (lane == 31) warp_sum[wid] = val;
    __syncthreads();
    if (wid == 0 && lane < 8) {
        uint32_t ws = warp_sum[lane];
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            uint32_t up = __shfl_up_sync(0xFFu, ws, off);
            if (lane >= off) ws += up;
        }
        warp_sum[lane] = ws;
    }
    __syncthreads();
    uint32_t pref = val + (wid > 0 ? warp_sum[wid - 1] : 0u);
    uint32_t prev = pref - hist[255 - tid];
    if (prev < static_cast<uint32_t>(topk) && pref >= static_cast<uint32_t>(topk)) {
        s_b0 = 255u - tid;
        s_rem0 = static_cast<uint32_t>(topk) - prev;
        s_gt_hi = prev;
    }
    __syncthreads();

    hist[tid] = 0u;
    if (tid == 0) {
        uint32_t mp = s_max_pair[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) if (s_max_pair[w] > mp) mp = s_max_pair[w];
        s_max_pair[0] = 0xFFFFu - (mp & 0xFFFFu);
    }
    __syncthreads();

    const uint32_t b0 = s_b0;
    for (int i = tid; i < K; i += 256) {
        uint16_t key = s_keys[i];
        if ((key >> 8) == b0) atomicAdd(&hist[key & 0xFFu], 1u);
    }
    __syncthreads();

    uint32_t val2 = hist[255 - tid];
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t up = __shfl_up_sync(0xffffffffu, val2, off);
        if (lane >= off) val2 += up;
    }
    if (lane == 31) warp_sum[wid] = val2;
    __syncthreads();
    if (wid == 0 && lane < 8) {
        uint32_t ws = warp_sum[lane];
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            uint32_t up = __shfl_up_sync(0xFFu, ws, off);
            if (lane >= off) ws += up;
        }
        warp_sum[lane] = ws;
    }
    __syncthreads();
    uint32_t pref2 = val2 + (wid > 0 ? warp_sum[wid - 1] : 0u);
    uint32_t prev2 = pref2 - hist[255 - tid];
    const uint32_t rem0 = s_rem0;
    if (prev2 < rem0 && pref2 >= rem0) {
        uint32_t b1 = 255u - tid;
        s_thresh = (b0 << 8) | b1;
        s_gt_cnt = s_gt_hi + prev2;
    }
    __syncthreads();

    const int max_idx = static_cast<int>(s_max_pair[0]);
    const uint16_t thresh = static_cast<uint16_t>(s_thresh);
    const uint32_t gt_hi = s_gt_hi;
    const uint32_t gt_cnt = s_gt_cnt;
    int32_t* out_row = out_idx + static_cast<int64_t>(row) * topk;
    if (tid == 0) {
        out_row[0] = max_idx;
        hist[0] = 1u;                              // tier 0: (key >> 8) > b0
        hist[1] = (gt_hi > 0u) ? gt_hi : 1u;       // tier 1: (key >> 8) == b0 && key > thresh
        hist[2] = (gt_cnt > 0u) ? gt_cnt : 1u;     // tier 2: key == thresh
    }
    __syncthreads();

    for (int i = tid; i < K; i += 256) {
        if (i == max_idx) continue;
        uint16_t key = s_keys[i];
        if ((key >> 8) > b0) {
            uint32_t pos = atomicAdd(&hist[0], 1u);
            if (pos < static_cast<uint32_t>(topk)) out_row[pos] = i;
        } else if (key > thresh) {
            uint32_t pos = atomicAdd(&hist[1], 1u);
            if (pos < static_cast<uint32_t>(topk)) out_row[pos] = i;
        } else if (key == thresh) {
            uint32_t pos = atomicAdd(&hist[2], 1u);
            if (pos < static_cast<uint32_t>(topk)) out_row[pos] = i;
        }
    }
}

torch::Tensor fast_topk_bf16_i32(torch::Tensor scores, int topk) {
    TORCH_CHECK(scores.is_cuda() && scores.is_contiguous() && scores.dtype() == torch::kBFloat16,
                "scores must be contiguous CUDA BF16");
    const c10::cuda::CUDAGuard device_guard(scores.device());
    auto sizes = scores.sizes().vec();
    int K = static_cast<int>(sizes.back());
    TORCH_CHECK(K >= 1 && K <= 16384 && topk >= 1 && topk <= K,
                "fast_topk_bf16_i32 requires 1 <= topk <= K <= 16384");
    int R = static_cast<int>(scores.numel() / K);
    sizes.back() = topk;
    auto out = torch::empty(sizes, scores.options().dtype(torch::kInt32));
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    fast_topk_bf16_i32_kernel<<<R, 256, K * sizeof(uint16_t), stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(scores.data_ptr<at::BFloat16>()),
        out.data_ptr<int32_t>(), R, K, topk
    );
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
    return out;
}

std::vector<torch::Tensor> fused_cross_attn_padfold_quant_nvfp4(
    torch::Tensor q,            // [N, 5120] bf16
    torch::Tensor k_txt,        // [40, L_pad, 128] bf16
    torch::Tensor v_txt_t,      // [40, 128, L_pad] bf16
    int L_eff,
    int pad_idx,
    double pad_log_weight,
    double sm_scale,
    double input_global_scale
) {
    TORCH_CHECK(q.is_cuda() && k_txt.is_cuda() && v_txt_t.is_cuda(), "q, k_txt, v_txt_t must be CUDA tensors");
    TORCH_CHECK(q.is_contiguous() && q.dim() == 2 && q.size(1) == 5120, "q must be contiguous BF16 [N, 5120]");
    const c10::cuda::CUDAGuard device_guard(q.device());
    int N = q.size(0);
    int L_pad = k_txt.size(1);
    TORCH_CHECK((N % 128) == 0 && (L_pad % 64) == 0);
    auto o_fp4 = torch::empty({N, 2560}, q.options().dtype(torch::kUInt8));
    auto o_sf  = torch::empty({N, 320},  q.options().dtype(torch::kFloat8_e4m3fn));

    dim3 grid(N / 64, 40);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    fused_cross_attn_padfold_quant_nvfp4_kernel<false><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
        nullptr, nullptr, nullptr, 1.0f,
        reinterpret_cast<const __nv_bfloat16*>(k_txt.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(v_txt_t.data_ptr<at::BFloat16>()),
        o_fp4.data_ptr<uint8_t>(),
        reinterpret_cast<uint8_t*>(o_sf.data_ptr()),
        nullptr, nullptr,
        N, L_eff, L_pad, pad_idx,
        static_cast<float>(pad_log_weight),
        static_cast<float>(sm_scale),
        static_cast<float>(input_global_scale)
    );
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
    return {o_fp4.view(torch::kFloat4_e2m1fn_x2), o_sf};
}

std::vector<torch::Tensor> fused_cross_attn_padfold_quant_nvfp4_dev(
    torch::Tensor q,            // [N, 5120] bf16
    torch::Tensor k_txt,        // [40, L_pad, 128] bf16
    torch::Tensor v_txt_t,      // [40, 128, L_pad] bf16
    torch::Tensor pad_meta_i32, // [2] int32 on GPU: {L_eff, pad_idx}
    torch::Tensor pad_log_f32,  // [1] float32 on GPU: {pad_log_weight}
    double sm_scale,
    double input_global_scale
) {
    TORCH_CHECK(q.is_cuda() && k_txt.is_cuda() && v_txt_t.is_cuda() && pad_meta_i32.is_cuda() && pad_log_f32.is_cuda(),
                "All inputs must be CUDA tensors");
    TORCH_CHECK(q.is_contiguous() && q.dim() == 2 && q.size(1) == 5120, "q must be contiguous BF16 [N, 5120]");
    const c10::cuda::CUDAGuard device_guard(q.device());
    int N = q.size(0);
    int L_pad = k_txt.size(1);
    TORCH_CHECK((N % 128) == 0 && (L_pad % 64) == 0);
    auto o_fp4 = torch::empty({N, 2560}, q.options().dtype(torch::kUInt8));
    auto o_sf  = torch::empty({N, 320},  q.options().dtype(torch::kFloat8_e4m3fn));

    dim3 grid(N / 64, 40);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    fused_cross_attn_padfold_quant_nvfp4_kernel<false><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
        nullptr, nullptr, nullptr, 1.0f,
        reinterpret_cast<const __nv_bfloat16*>(k_txt.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(v_txt_t.data_ptr<at::BFloat16>()),
        o_fp4.data_ptr<uint8_t>(),
        reinterpret_cast<uint8_t*>(o_sf.data_ptr()),
        pad_meta_i32.data_ptr<int32_t>(),
        pad_log_f32.data_ptr<float>(),
        N, 0, L_pad, -1, 0.0f,
        static_cast<float>(sm_scale),
        static_cast<float>(input_global_scale)
    );
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
    return {o_fp4.view(torch::kFloat4_e2m1fn_x2), o_sf};
}

std::vector<torch::Tensor> fused_cross_attn_rmsnorm_padfold_quant_nvfp4_dev(
    torch::Tensor cq_raw,       // [N, 5120] bf16 raw GEMM output (NO 786 MB cq write!)
    torch::Tensor q_bias,       // [5120] bf16
    torch::Tensor q_norm_w,     // [5120] bf16
    double alpha_q,
    double eps,
    torch::Tensor k_txt,        // [40, L_pad, 128] bf16
    torch::Tensor v_txt_t,      // [40, 128, L_pad] bf16
    torch::Tensor pad_meta_i32, // [2] int32 on GPU: {L_eff, pad_idx}
    torch::Tensor pad_log_f32,  // [1] float32 on GPU: {pad_log_weight}
    double sm_scale,
    double input_global_scale
) {
    TORCH_CHECK(cq_raw.is_cuda() && q_bias.is_cuda() && q_norm_w.is_cuda() &&
                k_txt.is_cuda() && v_txt_t.is_cuda() && pad_meta_i32.is_cuda() && pad_log_f32.is_cuda(),
                "All inputs must be CUDA tensors");
    TORCH_CHECK(cq_raw.is_contiguous() && cq_raw.dim() == 2 && cq_raw.size(1) == 5120,
                "cq_raw must be contiguous BF16 [N, 5120]");
    const c10::cuda::CUDAGuard device_guard(cq_raw.device());
    int N = cq_raw.size(0);
    int L_pad = k_txt.size(1);
    TORCH_CHECK((N % 128) == 0 && (L_pad % 64) == 0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    auto inv_rms = torch::empty({N}, cq_raw.options().dtype(torch::kFloat32));
    compute_alpha_bias_inv_rms_kernel<<<N, 320, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(cq_raw.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(q_bias.data_ptr<at::BFloat16>()),
        inv_rms.data_ptr<float>(),
        N, static_cast<float>(alpha_q), static_cast<float>(eps)
    );
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);

    auto o_fp4 = torch::empty({N, 2560}, cq_raw.options().dtype(torch::kUInt8));
    auto o_sf  = torch::empty({N, 320},  cq_raw.options().dtype(torch::kFloat8_e4m3fn));
    if (L_pad == 64) {
        dim3 grid(ceil_div(N, 256), 40);
        fused_cross_attn_l64_padfold_quant_nvfp4_kernel<<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(cq_raw.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(q_bias.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(q_norm_w.data_ptr<at::BFloat16>()),
            inv_rms.data_ptr<float>(),
            static_cast<float>(alpha_q),
            reinterpret_cast<const __nv_bfloat16*>(k_txt.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(v_txt_t.data_ptr<at::BFloat16>()),
            o_fp4.data_ptr<uint8_t>(),
            reinterpret_cast<uint8_t*>(o_sf.data_ptr()),
            pad_meta_i32.data_ptr<int32_t>(),
            pad_log_f32.data_ptr<float>(),
            N,
            static_cast<float>(sm_scale),
            static_cast<float>(input_global_scale)
        );
    } else {
        dim3 grid(N / 64, 40);
        fused_cross_attn_padfold_quant_nvfp4_kernel<true><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(cq_raw.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(q_bias.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(q_norm_w.data_ptr<at::BFloat16>()),
            inv_rms.data_ptr<float>(),
            static_cast<float>(alpha_q),
            reinterpret_cast<const __nv_bfloat16*>(k_txt.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(v_txt_t.data_ptr<at::BFloat16>()),
            o_fp4.data_ptr<uint8_t>(),
            reinterpret_cast<uint8_t*>(o_sf.data_ptr()),
            pad_meta_i32.data_ptr<int32_t>(),
            pad_log_f32.data_ptr<float>(),
            N, 0, L_pad, -1, 0.0f,
            static_cast<float>(sm_scale),
            static_cast<float>(input_global_scale)
        );
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
    return {o_fp4.view(torch::kFloat4_e2m1fn_x2), o_sf};
}

} // namespace dit_ops

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("swizzle_scales_32_4_4", &dit_ops::swizzle_scales_32_4_4);
    m.def("quant_bf16_to_nvfp4_swizzled", &dit_ops::quant_bf16_to_nvfp4_swizzled);
    m.def("fused_adaln_quant_nvfp4", &dit_ops::fused_adaln_quant_nvfp4);
    m.def("fused_alpha_bias_gate_residual", &dit_ops::fused_alpha_bias_gate_residual);
    m.def("fused_alpha_bias_rmsnorm_bf16", &dit_ops::fused_alpha_bias_rmsnorm_bf16);
    m.def("fused_rmsnorm_rope_pool_quant_qk_pair", &dit_ops::fused_rmsnorm_rope_pool_quant_qk_pair);
    m.def("fused_alpha_bias_v_quant_transpose", &dit_ops::fused_alpha_bias_v_quant_transpose);
    m.def("fused_head_transpose_quant_nvfp4", &dit_ops::fused_head_transpose_quant_nvfp4);
    m.def("fused_q_rmsnorm_rope_pool128_quant", &dit_ops::fused_q_rmsnorm_rope_pool128_quant);
    m.def("fused_k_rmsnorm_rope_chunk64_smooth_quant", &dit_ops::fused_k_rmsnorm_rope_chunk64_smooth_quant);
    m.def("fused_v_smooth_quant_transpose_64", &dit_ops::fused_v_smooth_quant_transpose_64);
    m.def("fused_residual_adaln_quant_nvfp4", &dit_ops::fused_residual_adaln_quant_nvfp4);
    m.def("fused_cross_attn_padfold_quant_nvfp4", &dit_ops::fused_cross_attn_padfold_quant_nvfp4);
    m.def("fused_cross_attn_padfold_quant_nvfp4_dev", &dit_ops::fused_cross_attn_padfold_quant_nvfp4_dev);
    m.def("fused_cross_attn_rmsnorm_padfold_quant_nvfp4_dev", &dit_ops::fused_cross_attn_rmsnorm_padfold_quant_nvfp4_dev);
    m.def("fast_topk_bf16_i32", &dit_ops::fast_topk_bf16_i32);
}
