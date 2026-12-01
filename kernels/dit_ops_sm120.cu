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
            constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float v = vals[i];
                float t = tanhf(SQRT_2_OVER_PI * (v + 0.044715f * v * v * v));
                vals[i] = 0.5f * v * (1.0f + t);
            }
        }

        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(vals[i]));

        uint8_t sf_b = f32_to_ue4m3(amax * igs_div6);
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

        *reinterpret_cast<uint2*>(row_fp4 + k_blk * 8) = make_uint2(p0, p1);
        X_sf_swizzled[swizzle_32_4_4_offset(row, k_blk, k_tiles)] = sf_b;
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
    float* __restrict__ Q_pool_f32,    // [40, num_q128, 128] (zero-init)
    int num_q128,
    float alpha_q,
    float eps
) {
    const int q_blk     = blockIdx.x >> 1;
    const int half      = blockIdx.x & 1;
    const int tok_start = q_blk * 128 + half * 64;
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

    for (int t = 0; t < 64; ++t) {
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

    float* pool_ptr = Q_pool_f32 + (static_cast<int64_t>(h) * num_q128 + q_blk) * 128 + b16 * 16;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        atomicAdd(pool_ptr + i, pool_acc[i] * (1.0f / 128.0f));
    }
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
    int M = scales_2d.size(0), K_sf = scales_2d.size(1);
    int M_pad = ceil_div(M, 128) * 128, K_sf_pad = ceil_div(K_sf, 4) * 4;
    auto out = torch::empty({M_pad, K_sf_pad}, scales_2d.options());
    int total = M_pad * K_sf_pad;
    swizzle_scales_32_4_4_kernel<<<ceil_div(total, 256), 256>>>(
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
    int M = x.size(0), K = x.size(1), K_sf = K / 16;
    int M_pad = ceil_div(M, 128) * 128, K_sf_pad = ceil_div(K_sf, 4) * 4;
    auto x_fp4 = torch::empty({M, K / 2}, x.options().dtype(torch::kUInt8));
    auto x_sf  = alloc_sf(x.options(), M, K_sf, M_pad, K_sf_pad);

    const __nv_bfloat16* bias_ptr = bias_opt.has_value()
        ? reinterpret_cast<const __nv_bfloat16*>(bias_opt.value().data_ptr<at::BFloat16>())
        : nullptr;

    quant_bf16_to_nvfp4_swizzled_kernel<<<M, 256>>>(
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
    int M = x.size(0), K = x.size(1), K_sf = K / 16;
    int M_pad = ceil_div(M, 128) * 128, K_sf_pad = ceil_div(K_sf, 4) * 4;
    auto x_fp4 = torch::empty({M, K / 2}, x.options().dtype(torch::kUInt8));
    auto x_sf  = alloc_sf(x.options(), M, K_sf, M_pad, K_sf_pad);

    fused_adaln_quant_nvfp4_kernel<<<M, K_sf>>>(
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
    int M = x.size(0), K = x.size(1);
    int total_vec = M * (K / 8);
    const __nv_bfloat16* gate_ptr = gate_opt.has_value()
        ? reinterpret_cast<const __nv_bfloat16*>(gate_opt.value().data_ptr<at::BFloat16>())
        : nullptr;
    fused_alpha_bias_gate_residual_kernel<<<ceil_div(total_vec, 256), 256>>>(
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
    int N = x_raw.size(0);
    auto out = torch::empty_like(x_raw);
    fused_alpha_bias_rmsnorm_bf16_kernel<<<N, 320>>>(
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
    fused_rmsnorm_rope_pool_quant_qk_pair_kernel<<<grid, 320>>>(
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
    int row_stride = v_raw.size(1);
    int chunks_per_cube = cube_size / 64;
    auto u8_opts = v_raw.options().dtype(torch::kUInt8);
    auto v_fp4 = torch::empty({40, num_cubes, chunks_per_cube, 128, 32}, u8_opts);
    auto v_sf  = torch::empty({40, num_cubes, chunks_per_cube, 128, 4},  u8_opts);

    dim3 grid(num_cubes * chunks_per_cube, 40);
    fused_alpha_bias_v_quant_transpose_kernel<<<grid, 128>>>(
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
    int N = o_heads.size(1) * o_heads.size(2);
    int M_pad = ceil_div(N, 128) * 128;
    int K_sf_pad = 320;
    auto o_fp4 = torch::empty({N, 2560}, o_heads.options().dtype(torch::kUInt8));
    auto o_sf  = alloc_sf(o_heads.options(), N, 320, M_pad, K_sf_pad);

    fused_head_transpose_quant_nvfp4_kernel<<<N, 320>>>(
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
    int N = qkv_raw.size(0), row_stride = qkv_raw.size(1);
    int num_q128 = N / 128;
    auto u8_opts = qkv_raw.options().dtype(torch::kUInt8);
    auto q_fp4  = torch::empty({40, num_q128, 128, 64}, u8_opts);
    auto q_sf   = torch::empty({40, num_q128, 128, 8},  u8_opts);
    auto q_pool = torch::zeros({40, num_q128, 128}, qkv_raw.options().dtype(torch::kFloat32));

    fused_q_rmsnorm_rope_pool128_quant_kernel<<<num_q128 * 2, 320>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv_raw.data_ptr<at::BFloat16>()),
        row_stride, q_col_offset,
        reinterpret_cast<const __nv_bfloat16*>(q_bias.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(q_norm_w.data_ptr<at::BFloat16>()),
        rope_cos.data_ptr<float>(), rope_sin.data_ptr<float>(),
        q_fp4.data_ptr<uint8_t>(), q_sf.data_ptr<uint8_t>(), q_pool.data_ptr<float>(),
        num_q128, static_cast<float>(alpha_q), static_cast<float>(eps)
    );
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
    return {q_fp4, q_sf, q_pool.to(torch::kBFloat16)};
}

std::vector<torch::Tensor> fused_k_rmsnorm_rope_chunk64_smooth_quant(
    torch::Tensor qkv_raw, int k_col_offset,
    torch::Tensor k_bias, torch::Tensor k_norm_w,
    torch::Tensor rope_cos, torch::Tensor rope_sin,
    double alpha_k, double eps
) {
    int N = qkv_raw.size(0), row_stride = qkv_raw.size(1);
    int num_k64 = N / 64;
    auto bf_opts = qkv_raw.options().dtype(torch::kBFloat16);
    auto u8_opts = qkv_raw.options().dtype(torch::kUInt8);

    auto k_rot    = torch::empty({40, N, 128}, bf_opts);
    auto k_pool64 = torch::empty({40, num_k64, 128}, bf_opts);
    fused_k_rmsnorm_rope_chunk64_kernel<<<num_k64, 320>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv_raw.data_ptr<at::BFloat16>()),
        row_stride, k_col_offset,
        reinterpret_cast<const __nv_bfloat16*>(k_bias.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(k_norm_w.data_ptr<at::BFloat16>()),
        rope_cos.data_ptr<float>(), rope_sin.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(k_rot.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(k_pool64.data_ptr<at::BFloat16>()),
        num_k64, static_cast<float>(alpha_k), static_cast<float>(eps)
    );
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);

    // Exact global channel mean K_mean [40, 128] + centered routing pool (K_pool64 - K_mean)!
    auto k_mean = k_pool64.to(torch::kFloat32).mean(1).to(torch::kBFloat16).contiguous();
    auto k_pool_centered = (k_pool64 - k_mean.unsqueeze(1)).contiguous();

    auto k_fp4 = torch::empty({40, num_k64, 64, 64}, u8_opts);
    auto k_sf  = torch::empty({40, num_k64, 64, 8},  u8_opts);
    dim3 grid(num_k64, 40);
    quant_smooth_k_nvfp4_kernel<<<grid, 256>>>(
        reinterpret_cast<const __nv_bfloat16*>(k_rot.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(k_mean.data_ptr<at::BFloat16>()),
        k_fp4.data_ptr<uint8_t>(), k_sf.data_ptr<uint8_t>(),
        num_k64
    );
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
    return {k_fp4, k_sf, k_pool_centered};
}

std::vector<torch::Tensor> fused_v_smooth_quant_transpose_64(
    torch::Tensor qkv_raw, int col_offset, torch::Tensor bias, double alpha
) {
    int N = qkv_raw.size(0), row_stride = qkv_raw.size(1);
    int num_k64 = N / 64;
    auto bf_opts = qkv_raw.options().dtype(torch::kBFloat16);
    auto u8_opts = qkv_raw.options().dtype(torch::kUInt8);

    auto v_chunk_mean = torch::empty({40, num_k64, 128}, bf_opts);
    dim3 grid(num_k64, 40);
    fused_v_chunk64_mean_kernel<<<grid, 128>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv_raw.data_ptr<at::BFloat16>()),
        row_stride, col_offset,
        reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(v_chunk_mean.data_ptr<at::BFloat16>()),
        num_k64, static_cast<float>(alpha)
    );
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);

    auto v_mean = v_chunk_mean.to(torch::kFloat32).mean(1).to(torch::kBFloat16).contiguous();
    auto v_fp4  = torch::empty({40, num_k64, 128, 32}, u8_opts);
    auto v_sf   = torch::empty({40, num_k64, 128, 4},  u8_opts);
    fused_alpha_bias_v_quant_transpose_smooth_kernel<<<grid, 128>>>(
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
}
