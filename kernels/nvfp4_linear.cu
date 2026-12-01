// ============================================================================
// Native Blackwell sm_120a Fused NVFP4 Quantization + DiT Epilogue Kernels
// ============================================================================
// Eliminates unfused PyTorch overhead across all 40 Wan2.1 / Wan2.2 DiT layers:
//   1. swizzle_scales_32_4_4: one-time weight scale swizzle for cuBLASLt NVFP4
//   2. quant_bf16_to_nvfp4_swizzled: single-pass BF16 -> e2m1x2 + SWIZZLE_32_4_4
//   3. fused_adaln_quant_nvfp4: LayerNorm(no-affine) + (1+scale)*x + shift -> NVFP4 + SWIZZLE_32_4_4
//   4. fused_gelu_quant_nvfp4:  GELU(tanh-approx) -> NVFP4 + SWIZZLE_32_4_4
// ============================================================================

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <stdint.h>
#include <math.h>

namespace nvfp4_ops {

__device__ __forceinline__ uint8_t f32x2_to_e2m1x2(float lo, float hi) {
    return static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(lo, hi), __NV_E2M1, cudaRoundNearest));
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
    __nv_fp8_storage_t s = __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint8_t>(s) & 0x7Fu;
}

__device__ __forceinline__ float ue4m3_to_f32(uint8_t b) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3);
    return __half2float(__half(hr));
}

// Exact cuBLASLt / CUTLASS SWIZZLE_32_4_4 offset for scale at (row, k_blk)
// Layout: [M_pad/128, K_sf_pad/4, 32, 4, 4]
__device__ __forceinline__ int64_t swizzle_32_4_4_offset(int row, int k_blk, int k_tiles) {
    int tile_m  = row >> 7;
    int tile_k  = k_blk >> 2;
    int rm      = row & 127;
    int m_outer = rm >> 5;   // 0..3
    int m_inner = rm & 31;   // 0..31
    int rk      = k_blk & 3; // 0..3
    return (static_cast<int64_t>(tile_m) * k_tiles + tile_k) * 512
         + m_inner * 16 + m_outer * 4 + rk;
}

// ----------------------------------------------------------------------------
// 1. Swizzle 2D scale matrix [M, K_sf] -> padded SWIZZLE_32_4_4 1D buffer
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
// 2. Single-pass BF16 [M, K] -> NVFP4 [M, K/2] + SWIZZLE_32_4_4 scales
//    Each thread processes ONE 16-element block along K!
//    `inv_global_scale` = 1.0f / global_scale (so block_scale = amax * inv_global_scale / 6.0f)
//    If `global_scale == 1.0f`, block scales hold direct amax/6.0f.
// ----------------------------------------------------------------------------
__global__ void quant_bf16_to_nvfp4_swizzled_kernel(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ X_fp4,
    uint8_t* __restrict__ X_sf_swizzled,
    int M, int K, int K_sf, int K_sf_pad,
    float global_scale,
    bool apply_gelu
) {
    int row = blockIdx.x;
    int k_blk = blockIdx.y * blockDim.x + threadIdx.x;
    if (row >= M || k_blk >= K_sf) return;

    const uint4* x_ptr = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(row) * K + k_blk * 16);
    uint4 v_lo = x_ptr[0];
    uint4 v_hi = x_ptr[1];
    const __nv_bfloat162* b2_lo = reinterpret_cast<const __nv_bfloat162*>(&v_lo);
    const __nv_bfloat162* b2_hi = reinterpret_cast<const __nv_bfloat162*>(&v_hi);

    float vals[16];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(b2_lo[i]);
        float2 f1 = __bfloat1622float2(b2_hi[i]);
        vals[2 * i]         = f0.x;
        vals[2 * i + 1]     = f0.y;
        vals[8 + 2 * i]     = f1.x;
        vals[8 + 2 * i + 1] = f1.y;
    }

    if (apply_gelu) {
        constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float x = vals[i];
            float t = tanhf(SQRT_2_OVER_PI * (x + 0.044715f * x * x * x));
            vals[i] = 0.5f * x * (1.0f + t);
        }
    }

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        amax = fmaxf(amax, fabsf(vals[i]));
    }

    // global_scale: X ≈ X_fp4 * sf_fp8 * global_scale
    // So sf_fp8 = amax / (6.0f * global_scale)
    float denom = 6.0f * global_scale;
    uint8_t sf_b = f32_to_ue4m3(amax / denom);
    float eff_scale = ue4m3_to_f32(sf_b) * global_scale;
    float inv_scale = (eff_scale > 1e-12f) ? (1.0f / eff_scale) : 0.0f;

    uint32_t p0 = pack8_e2m1(
        vals[0] * inv_scale, vals[1] * inv_scale, vals[2] * inv_scale, vals[3] * inv_scale,
        vals[4] * inv_scale, vals[5] * inv_scale, vals[6] * inv_scale, vals[7] * inv_scale
    );
    uint32_t p1 = pack8_e2m1(
        vals[8] * inv_scale,  vals[9] * inv_scale,  vals[10] * inv_scale, vals[11] * inv_scale,
        vals[12] * inv_scale, vals[13] * inv_scale, vals[14] * inv_scale, vals[15] * inv_scale
    );

    uint2* out_fp4 = reinterpret_cast<uint2*>(X_fp4 + static_cast<int64_t>(row) * (K >> 1) + k_blk * 8);
    *out_fp4 = make_uint2(p0, p1);

    int k_tiles = K_sf_pad >> 2;
    X_sf_swizzled[swizzle_32_4_4_offset(row, k_blk, k_tiles)] = sf_b;
}

// ----------------------------------------------------------------------------
// 3. Fused LayerNorm(eps=1e-6) + AdaLN((1 + scale) * norm(x) + shift) -> NVFP4 + SWIZZLE_32_4_4!
//    Designed for Wan2.1/Wan2.2 hidden_dim = 5120 (320 blocks of 16 -> 1 block of 320 threads per token!)
//    ZERO intermediate BF16 global write — reads X once, writes packed NVFP4 + swizzled scales!
// ----------------------------------------------------------------------------
__global__ void fused_adaln_quant_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ X,       // [M, K] (K = 5120 -> 320 threads x 16 elems)
    const __nv_bfloat16* __restrict__ shift,   // [K]
    const __nv_bfloat16* __restrict__ scale,   // [K]
    uint8_t* __restrict__ X_fp4,               // [M, K/2]
    uint8_t* __restrict__ X_sf_swizzled,       // padded SWIZZLE_32_4_4
    int M, int K, int K_sf_pad,
    float eps,
    float global_scale
) {
    const int row = blockIdx.x;
    const int k_blk = threadIdx.x; // 0 .. K/16 - 1 (320 threads for K=5120)
    const int K_sf = K >> 4;
    if (row >= M || k_blk >= K_sf) return;

    // 1. Load 16 bf16 values from X[row, k_blk*16 .. +15]
    const uint4* x_ptr = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(row) * K + k_blk * 16);
    uint4 v_lo = x_ptr[0];
    uint4 v_hi = x_ptr[1];
    const __nv_bfloat162* b2_lo = reinterpret_cast<const __nv_bfloat162*>(&v_lo);
    const __nv_bfloat162* b2_hi = reinterpret_cast<const __nv_bfloat162*>(&v_hi);

    float vals[16];
    float local_sum = 0.0f;
    float local_sq  = 0.0f;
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

    // 2. Block-wide reduction for mean & variance via warp shuffle + SMEM
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, offset);
        local_sq  += __shfl_xor_sync(0xffffffffu, local_sq, offset);
    }
    __shared__ float smem_sum[16];
    __shared__ float smem_sq[16];
    int warp_id = k_blk >> 5;
    int lane = k_blk & 31;
    int num_warps = (K_sf + 31) >> 5;
    if (lane == 0) {
        smem_sum[warp_id] = local_sum;
        smem_sq[warp_id]  = local_sq;
    }
    __syncthreads();

    __shared__ float s_mean, s_inv_std;
    if (k_blk == 0) {
        float tot_sum = 0.0f, tot_sq = 0.0f;
        for (int w = 0; w < num_warps; ++w) {
            tot_sum += smem_sum[w];
            tot_sq  += smem_sq[w];
        }
        float mean = tot_sum / static_cast<float>(K);
        float var  = fmaxf(tot_sq / static_cast<float>(K) - mean * mean, 0.0f);
        s_mean = mean;
        s_inv_std = rsqrtf(var + eps);
    }
    __syncthreads();

    float mean = s_mean;
    float inv_std = s_inv_std;

    // 3. Load 16 shift & scale elements, apply AdaLN, and compute block-16 amax
    const uint4* sh_ptr = reinterpret_cast<const uint4*>(shift + k_blk * 16);
    const uint4* sc_ptr = reinterpret_cast<const uint4*>(scale + k_blk * 16);
    uint4 sh_lo = sh_ptr[0], sh_hi = sh_ptr[1];
    uint4 sc_lo = sc_ptr[0], sc_hi = sc_ptr[1];
    const __nv_bfloat162* sh2_lo = reinterpret_cast<const __nv_bfloat162*>(&sh_lo);
    const __nv_bfloat162* sh2_hi = reinterpret_cast<const __nv_bfloat162*>(&sh_hi);
    const __nv_bfloat162* sc2_lo = reinterpret_cast<const __nv_bfloat162*>(&sc_lo);
    const __nv_bfloat162* sc2_hi = reinterpret_cast<const __nv_bfloat162*>(&sc_hi);

    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 sh0 = __bfloat1622float2(sh2_lo[i]);
        float2 sh1 = __bfloat1622float2(sh2_hi[i]);
        float2 sc0 = __bfloat1622float2(sc2_lo[i]);
        float2 sc1 = __bfloat1622float2(sc2_hi[i]);

        vals[2 * i]         = ((vals[2 * i]         - mean) * inv_std) * (1.0f + sc0.x) + sh0.x;
        vals[2 * i + 1]     = ((vals[2 * i + 1]     - mean) * inv_std) * (1.0f + sc0.y) + sh0.y;
        vals[8 + 2 * i]     = ((vals[8 + 2 * i]     - mean) * inv_std) * (1.0f + sc1.x) + sh1.x;
        vals[8 + 2 * i + 1] = ((vals[8 + 2 * i + 1] - mean) * inv_std) * (1.0f + sc1.y) + sh1.y;

        amax = fmaxf(amax, fabsf(vals[2 * i]));
        amax = fmaxf(amax, fabsf(vals[2 * i + 1]));
        amax = fmaxf(amax, fabsf(vals[8 + 2 * i]));
        amax = fmaxf(amax, fabsf(vals[8 + 2 * i + 1]));
    }

    // 4. Quantize to NVFP4 + write SWIZZLE_32_4_4 scale directly
    uint8_t sf_b = f32_to_ue4m3(amax / (6.0f * global_scale));
    float eff_scale = ue4m3_to_f32(sf_b) * global_scale;
    float inv_scale = (eff_scale > 1e-12f) ? (1.0f / eff_scale) : 0.0f;

    uint32_t p0 = pack8_e2m1(
        vals[0] * inv_scale, vals[1] * inv_scale, vals[2] * inv_scale, vals[3] * inv_scale,
        vals[4] * inv_scale, vals[5] * inv_scale, vals[6] * inv_scale, vals[7] * inv_scale
    );
    uint32_t p1 = pack8_e2m1(
        vals[8] * inv_scale,  vals[9] * inv_scale,  vals[10] * inv_scale, vals[11] * inv_scale,
        vals[12] * inv_scale, vals[13] * inv_scale, vals[14] * inv_scale, vals[15] * inv_scale
    );

    uint2* out_fp4 = reinterpret_cast<uint2*>(X_fp4 + static_cast<int64_t>(row) * (K >> 1) + k_blk * 8);
    *out_fp4 = make_uint2(p0, p1);

    int k_tiles = K_sf_pad >> 2;
    X_sf_swizzled[swizzle_32_4_4_offset(row, k_blk, k_tiles)] = sf_b;
}

// ----------------------------------------------------------------------------
// PyTorch Bindings
// ----------------------------------------------------------------------------
static inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

torch::Tensor swizzle_scales_32_4_4(torch::Tensor scales_2d) {
    TORCH_CHECK(scales_2d.is_cuda() && scales_2d.is_contiguous() && scales_2d.dim() == 2);
    int M = scales_2d.size(0);
    int K_sf = scales_2d.size(1);
    int M_pad = ceil_div(M, 128) * 128;
    int K_sf_pad = ceil_div(K_sf, 4) * 4;
    auto out = torch::empty({M_pad, K_sf_pad}, scales_2d.options());
    int total = M_pad * K_sf_pad;
    int threads = 256;
    int blocks = ceil_div(total, threads);
    swizzle_scales_32_4_4_kernel<<<blocks, threads>>>(
        reinterpret_cast<const uint8_t*>(scales_2d.data_ptr()),
        reinterpret_cast<uint8_t*>(out.data_ptr()),
        M, K_sf, M_pad, K_sf_pad
    );
    return out;
}

std::vector<torch::Tensor> quant_bf16_to_nvfp4_swizzled(
    torch::Tensor x, double global_scale, bool apply_gelu
) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dtype() == torch::kBFloat16 && x.dim() == 2);
    int M = x.size(0);
    int K = x.size(1);
    TORCH_CHECK(K % 16 == 0);
    int K_sf = K / 16;
    int M_pad = ceil_div(M, 128) * 128;
    int K_sf_pad = ceil_div(K_sf, 4) * 4;

    auto x_fp4 = torch::empty({M, K / 2}, x.options().dtype(torch::kUInt8));
    auto x_sf  = torch::zeros({M_pad, K_sf_pad}, x.options().dtype(torch::kFloat8_e4m3fn));

    int threads = 256;
    dim3 grid(M, ceil_div(K_sf, threads));
    quant_bf16_to_nvfp4_swizzled_kernel<<<grid, threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        x_fp4.data_ptr<uint8_t>(),
        reinterpret_cast<uint8_t*>(x_sf.data_ptr()),
        M, K, K_sf, K_sf_pad,
        static_cast<float>(global_scale),
        apply_gelu
    );
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "quant_bf16_to_nvfp4_swizzled_kernel launch failed");
    return {x_fp4.view(torch::kFloat4_e2m1fn_x2), x_sf};
}

std::vector<torch::Tensor> fused_adaln_quant_nvfp4(
    torch::Tensor x, torch::Tensor shift, torch::Tensor scale,
    double eps, double global_scale
) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dtype() == torch::kBFloat16 && x.dim() == 2);
    int M = x.size(0);
    int K = x.size(1);
    int K_sf = K / 16;
    TORCH_CHECK(K % 16 == 0 && K_sf <= 512);
    int M_pad = ceil_div(M, 128) * 128;
    int K_sf_pad = ceil_div(K_sf, 4) * 4;

    auto x_fp4 = torch::empty({M, K / 2}, x.options().dtype(torch::kUInt8));
    auto x_sf  = torch::zeros({M_pad, K_sf_pad}, x.options().dtype(torch::kFloat8_e4m3fn));

    fused_adaln_quant_nvfp4_kernel<<<M, K_sf>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(shift.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(scale.data_ptr<at::BFloat16>()),
        x_fp4.data_ptr<uint8_t>(),
        reinterpret_cast<uint8_t*>(x_sf.data_ptr()),
        M, K, K_sf_pad,
        static_cast<float>(eps),
        static_cast<float>(global_scale)
    );
    return {x_fp4.view(torch::kFloat4_e2m1fn_x2), x_sf};
}

} // namespace nvfp4_ops

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("swizzle_scales_32_4_4", &nvfp4_ops::swizzle_scales_32_4_4, "Swizzle 2D scales to SWIZZLE_32_4_4");
    m.def("quant_bf16_to_nvfp4_swizzled", &nvfp4_ops::quant_bf16_to_nvfp4_swizzled, "BF16 -> NVFP4 + SWIZZLE_32_4_4");
    m.def("fused_adaln_quant_nvfp4", &nvfp4_ops::fused_adaln_quant_nvfp4, "Fused LayerNorm+AdaLN -> NVFP4 + SWIZZLE_32_4_4");
}
