// ============================================================================
// Open-VSQA v5: Blackwell sm_120a NVFP4 Block-Sparse Attention (1000+ TFLOPS Target)
// ============================================================================
// Builds directly on v4B (13.435 ms / 899.1 TFLOPS / 248 regs / 0 spills):
//   1. Single-barrier 3-stage ring buffer: eliminates the 2nd __syncthreads()
//      entirely (120 fewer CTA barriers per head-cube!) by issuing load(step+2)
//      into the now-safe stage right after the single top __syncthreads().
//   2. LOG2(6.0) fusion into score-domain max: `ex2(s - (mt - log2(6)))` gives
//      [0, 6] directly for e2m1x2 (eliminates 64 FMULs/step!) while keeping
//      `l_row` and `sfa_byte` 100% mathematically identical.
//   3. Races BM=128 (4 warps, 2 CTAs/SM) vs BM=256 (8 warps, 1 CTA/SM, 2x less
//      global KV traffic & 1x cp.async/thread!) + persistent cube-major mode.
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

namespace open_vsqa {

static inline void check_sm120_device() {
    int dev_idx = 0;
    TORCH_CHECK(cudaGetDevice(&dev_idx) == cudaSuccess, "Failed to query active CUDA device");
    thread_local int cached_dev = -1;
    if (cached_dev == dev_idx) return;
    int major = 0, minor = 0;
    TORCH_CHECK(
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev_idx) == cudaSuccess &&
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev_idx) == cudaSuccess,
        "Failed to query CUDA compute capability for device ", dev_idx
    );
    TORCH_CHECK(
        major == 12 && minor == 0,
        "open_vsqa sm_120a kernels require a Blackwell sm_120 GPU (e.g., RTX 5090 / RTX PRO 6000), got sm_",
        major, minor
    );
    cached_dev = dev_idx;
}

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

__device__ __forceinline__ uint16_t f32x2_to_ue4m3x2(float lo, float hi) {
    lo = fminf(fmaxf(lo, 0.0f), 448.0f);
    hi = fminf(fmaxf(hi, 0.0f), 448.0f);
    return static_cast<uint16_t>(
        __nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3)
    ) & 0x7F7Fu;
}

__device__ __forceinline__ float ue4m3_to_f32(uint8_t b) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3);
    return __half2float(__half(hr));
}

__device__ __forceinline__ float fast_ex2(float x) {
    float r;
    asm volatile("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

__device__ __forceinline__ void mma_m16n8k64_nvfp4(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "r"(sfb)
    );
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}

__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

__device__ __forceinline__ uint32_t transpose_quad_4bytes(
    uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3,
    int base_lane, uint32_t perm_sel_lo
) {
    uint32_t packed = static_cast<uint32_t>(b0)
                    | (static_cast<uint32_t>(b1) << 8)
                    | (static_cast<uint32_t>(b2) << 16)
                    | (static_cast<uint32_t>(b3) << 24);
    uint32_t r0 = __shfl_sync(0xffffffffu, packed, base_lane + 0);
    uint32_t r1 = __shfl_sync(0xffffffffu, packed, base_lane + 1);
    uint32_t r2 = __shfl_sync(0xffffffffu, packed, base_lane + 2);
    uint32_t r3 = __shfl_sync(0xffffffffu, packed, base_lane + 3);
    uint32_t p01 = __byte_perm(r0, r1, perm_sel_lo);
    uint32_t p23 = __byte_perm(r2, r3, perm_sel_lo);
    return __byte_perm(p01, p23, 0x5410u);
}

// ----------------------------------------------------------------------------
// KERNEL 1A: Single-Launch Fused Cube-Pool + NVFP4 Quant for Q & K
// ----------------------------------------------------------------------------
__global__ void fused_pool_quant_qk_pair_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    uint8_t* __restrict__ Q_fp4,
    uint8_t* __restrict__ Q_sf,
    __nv_bfloat16* __restrict__ Q_pool,
    uint8_t* __restrict__ K_fp4,
    uint8_t* __restrict__ K_sf,
    __nv_bfloat16* __restrict__ K_pool,
    int num_cubes,
    int cube_size
) {
    const int is_k = blockIdx.z;
    const __nv_bfloat16* X = is_k ? K : Q;
    uint8_t* X_fp4         = is_k ? K_fp4 : Q_fp4;
    uint8_t* X_sf          = is_k ? K_sf  : Q_sf;
    __nv_bfloat16* X_pool  = is_k ? K_pool : Q_pool;

    const int cube_id = blockIdx.x;
    const int bh = blockIdx.y;
    const int tid = threadIdx.x;

    const int tok_in_grp = tid >> 3;
    const int blk16 = tid & 7;

    const int64_t cube_base_elem = (static_cast<int64_t>(bh) * num_cubes + cube_id) * cube_size * 128;
    const int64_t fp4_base  = (static_cast<int64_t>(bh) * num_cubes + cube_id) * cube_size * 64;
    const int64_t sf_base   = (static_cast<int64_t>(bh) * num_cubes + cube_id) * cube_size * 8;

    float pool_acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) pool_acc[i] = 0.0f;

    for (int tok = tok_in_grp; tok < cube_size; tok += 32) {
        const uint4* x_ptr = reinterpret_cast<const uint4*>(X + cube_base_elem + tok * 128 + blk16 * 16);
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
            pool_acc[2 * i]         += f0.x;
            pool_acc[2 * i + 1]     += f0.y;
            pool_acc[8 + 2 * i]     += f1.x;
            pool_acc[8 + 2 * i + 1] += f1.y;
            amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
            amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
        }

        uint8_t sf_byte = f32_to_ue4m3(amax * (1.0f / 6.0f));
        float eff_scale = ue4m3_to_f32(sf_byte);
        float inv_scale = (eff_scale > 1e-12f) ? __frcp_rn(eff_scale) : 0.0f;

        uint32_t p0 = pack8_e2m1(
            vals[0] * inv_scale, vals[1] * inv_scale, vals[2] * inv_scale, vals[3] * inv_scale,
            vals[4] * inv_scale, vals[5] * inv_scale, vals[6] * inv_scale, vals[7] * inv_scale
        );
        uint32_t p1 = pack8_e2m1(
            vals[8] * inv_scale,  vals[9] * inv_scale,  vals[10] * inv_scale, vals[11] * inv_scale,
            vals[12] * inv_scale, vals[13] * inv_scale, vals[14] * inv_scale, vals[15] * inv_scale
        );

        *reinterpret_cast<uint2*>(X_fp4 + fp4_base + tok * 64 + blk16 * 8) = make_uint2(p0, p1);
        X_sf[sf_base + tok * 8 + blk16] = sf_byte;
    }

    __shared__ float smem_pool[32][128];
    #pragma unroll
    for (int i = 0; i < 16; ++i) smem_pool[tok_in_grp][blk16 * 16 + i] = pool_acc[i];
    __syncthreads();

    if (tid < 128) {
        float sum = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) sum += smem_pool[r][tid];
        const int64_t pool_idx = (static_cast<int64_t>(bh) * num_cubes + cube_id) * 128 + tid;
        X_pool[pool_idx] = __float2bfloat16(sum * (1.0f / static_cast<float>(cube_size)));
    }
}

// ----------------------------------------------------------------------------
// KERNEL 1B: Transposed NVFP4 Quantize/Pack for V
// ----------------------------------------------------------------------------
__global__ void quant_transpose_v_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ V,
    uint8_t* __restrict__ V_fp4,
    uint8_t* __restrict__ V_sf,
    int num_cubes,
    int chunks_per_cube
) {
    const int chunk_global = blockIdx.x;
    const int bh = blockIdx.y;
    const int tid = threadIdx.x;

    const int cube_id = chunk_global / chunks_per_cube;
    const int kc = chunk_global % chunks_per_cube;

    __shared__ __nv_bfloat16 smem_v[64][136];

    const int64_t v_in_base = (static_cast<int64_t>(bh) * num_cubes + cube_id) * (chunks_per_cube * 64) * 128
                            + static_cast<int64_t>(kc) * 64 * 128;

    const int row_local = tid >> 4;
    const int vec_col   = tid & 15;
    #pragma unroll
    for (int r0 = 0; r0 < 64; r0 += 8) {
        int r = r0 + row_local;
        uint4 v_vec = reinterpret_cast<const uint4*>(V + v_in_base + r * 128)[vec_col];
        *reinterpret_cast<uint4*>(&smem_v[r][vec_col * 8]) = v_vec;
    }
    __syncthreads();

    const int d = tid;
    const int64_t out_chunk = (static_cast<int64_t>(bh) * num_cubes + cube_id) * chunks_per_cube + kc;
    uint32_t* v_fp4_out = reinterpret_cast<uint32_t*>(V_fp4 + (out_chunk * 128 + d) * 32);
    uint8_t*  v_sf_out  = V_sf + (out_chunk * 128 + d) * 4;

    uint32_t sf_packed = 0;
    #pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
        float vals[16];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float fv = __bfloat162float(smem_v[kb * 16 + i][d]);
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
// Shared Bank-Conflict-Free KV Stage (12 KB/stage)
// ----------------------------------------------------------------------------
constexpr int BN = 64;
constexpr int HEAD_DIM = 128;
constexpr int K_STRIDE_B = 80;
constexpr int V_STRIDE_B = 48;
// 1536.0 = 6 * 256: maps peak pm_d6 = 1/6 -> exact power-of-2 256.0 in UE4M3
// (eliminates +3.125% 42.67->44.0 E4M3 peak bias & adds 6x tail dynamic range)
constexpr float P_SCALE_BOOST = 1536.0f;
constexpr float P_SCALE_INV   = 1.0f / 1536.0f;
constexpr float LOG2E         = 1.4426950408889634f;
constexpr float LOG2_6        = 2.584962500721156f;

struct alignas(16) KVStage {
    uint8_t k_fp4[BN * K_STRIDE_B];       // 5,120 B
    uint8_t v_fp4[HEAD_DIM * V_STRIDE_B]; // 6,144 B
    uint8_t k_sf[BN * 8];                 //   512 B
    uint8_t v_sf[HEAD_DIM * 4];           //   512 B
};

template <int NTHREADS>
__device__ __forceinline__ void load_kv_stage_async(
    KVStage& dst,
    const uint8_t* __restrict__ K_fp4_chunk,
    const uint8_t* __restrict__ K_sf_chunk,
    const uint8_t* __restrict__ V_fp4_chunk,
    const uint8_t* __restrict__ V_sf_chunk,
    int tid
) {
    if constexpr (NTHREADS == 256) {
        int k_row = tid >> 2;
        int k_col = (tid & 3) << 4;
        cp_async_cg_16(dst.k_fp4 + k_row * K_STRIDE_B + k_col, K_fp4_chunk + k_row * 64 + k_col);
        int v_row = tid >> 1;
        int v_col = (tid & 1) << 4;
        cp_async_cg_16(dst.v_fp4 + v_row * V_STRIDE_B + v_col, V_fp4_chunk + v_row * 32 + v_col);
    } else {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int idx = tid + p * 128;
            int k_row = idx >> 2;
            int k_col = (idx & 3) << 4;
            cp_async_cg_16(dst.k_fp4 + k_row * K_STRIDE_B + k_col, K_fp4_chunk + k_row * 64 + k_col);
            int v_row = idx >> 1;
            int v_col = (idx & 1) << 4;
            cp_async_cg_16(dst.v_fp4 + v_row * V_STRIDE_B + v_col, V_fp4_chunk + v_row * 32 + v_col);
        }
    }
    if (tid < 32) {
        cp_async_cg_16(dst.k_sf + tid * 16, K_sf_chunk + tid * 16);
    } else if (tid < 64) {
        int t = tid - 32;
        cp_async_cg_16(dst.v_sf + t * 16, V_sf_chunk + t * 16);
    }
    cp_async_commit();
}

// ----------------------------------------------------------------------------
// Open-VSQA v5 Fine Kernel:
//   - Single __syncthreads() per 64-token KV step (3-stage / 4-stage safe ring!)
//   - LOG2(6.0) fused into score-domain softmax (0 extra * 6.0f multiplies!)
//   - ldmatrix.x4 for both K & V + 2x Q-tile/warp KV register reuse!
//   - Templated on NWARPS (4 -> BM=128 2 CTA/SM, 8 -> BM=256 1 CTA/SM!) and NUM_STAGES (3 or 4)
// ----------------------------------------------------------------------------
template <int NWARPS, int NUM_STAGES, int MIN_CTAS>
__global__ void __launch_bounds__(NWARPS * 32, MIN_CTAS)
vsqa_v5_2q_1bar_kernel(
    const uint8_t* __restrict__ Q_fp4,
    const uint8_t* __restrict__ Q_sf,
    const uint8_t* __restrict__ K_fp4,
    const uint8_t* __restrict__ K_sf,
    const uint8_t* __restrict__ V_fp4,
    const uint8_t* __restrict__ V_sf,
    const int32_t* __restrict__ topk_idx,
    __nv_bfloat16* __restrict__ O_out,
    int num_cubes,
    int cube_size,
    int topk,
    float sm_scale
) {
    constexpr int BM_LOC = NWARPS * 32; // 128 (4w) or 256 (8w)
    const int q_blocks_per_cube = (cube_size >= BM_LOC) ? (cube_size / BM_LOC) : 1;
    const int chunks_per_cube   = cube_size >> 6;

    const int q_block_global = blockIdx.x;
    const int bh = blockIdx.y;
    const int q_cube = q_block_global / q_blocks_per_cube;
    const int q_blk  = q_block_global % q_blocks_per_cube;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int groupID = lane >> 2;
    const int t4      = lane & 3;
    const int ldm_mat = lane >> 3;
    const int ldm_row = lane & 7;

    const int qA_tok0 = q_blk * BM_LOC + warp_id * 32 + groupID;
    const int qA_tok1 = qA_tok0 + 8;
    const int qB_tok0 = qA_tok0 + 16;
    const int qB_tok1 = qA_tok0 + 24;
    const bool active_warp = (qA_tok0 < cube_size);

    const int64_t q_cube_fp4_base = (static_cast<int64_t>(bh) * num_cubes + q_cube) * cube_size * 64;
    const int64_t q_cube_sf_base  = (static_cast<int64_t>(bh) * num_cubes + q_cube) * cube_size * 8;

    auto load_q_tile = [&](int tok0, int tok1,
                           uint32_t& a0_0, uint32_t& a1_0, uint32_t& a2_0, uint32_t& a3_0,
                           uint32_t& a0_1, uint32_t& a1_1, uint32_t& a2_1, uint32_t& a3_1,
                           uint32_t& sfa0, uint32_t& sfa1) {
        if (!active_warp) {
            a0_0 = a1_0 = a2_0 = a3_0 = a0_1 = a1_1 = a2_1 = a3_1 = sfa0 = sfa1 = 0u;
            return;
        }
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(Q_fp4 + q_cube_fp4_base + tok0 * 64);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(Q_fp4 + q_cube_fp4_base + tok1 * 64);
        a0_0 = p0[t4];      a1_0 = p1[t4];
        a2_0 = p0[4 + t4];  a3_0 = p1[4 + t4];
        a0_1 = p0[8 + t4];  a1_1 = p1[8 + t4];
        a2_1 = p0[12 + t4]; a3_1 = p1[12 + t4];
        sfa0 = 0u; sfa1 = 0u;
        if (t4 == 0) {
            const uint32_t* sf = reinterpret_cast<const uint32_t*>(Q_sf + q_cube_sf_base + tok0 * 8);
            sfa0 = sf[0]; sfa1 = sf[1];
        } else if (t4 == 1) {
            const uint32_t* sf = reinterpret_cast<const uint32_t*>(Q_sf + q_cube_sf_base + tok1 * 8);
            sfa0 = sf[0]; sfa1 = sf[1];
        }
    };

    uint32_t qA0_0, qA1_0, qA2_0, qA3_0, qA0_1, qA1_1, qA2_1, qA3_1, qA_sf0, qA_sf1;
    uint32_t qB0_0, qB1_0, qB2_0, qB3_0, qB0_1, qB1_1, qB2_1, qB3_1, qB_sf0, qB_sf1;
    load_q_tile(qA_tok0, qA_tok1, qA0_0, qA1_0, qA2_0, qA3_0, qA0_1, qA1_1, qA2_1, qA3_1, qA_sf0, qA_sf1);
    load_q_tile(qB_tok0, qB_tok1, qB0_0, qB1_0, qB2_0, qB3_0, qB0_1, qB1_1, qB2_1, qB3_1, qB_sf0, qB_sf1);

    float oA[16][4], oB[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        oA[i][0] = oA[i][1] = oA[i][2] = oA[i][3] = 0.0f;
        oB[i][0] = oB[i][1] = oB[i][2] = oB[i][3] = 0.0f;
    }

    float mA0 = -1e20f, mA1 = -1e20f, lA0 = 0.0f, lA1 = 0.0f;
    float mB0 = -1e20f, mB1 = -1e20f, lB0 = 0.0f, lB1 = 0.0f;

    const float sm_scale_log2 = sm_scale * LOG2E;
    const uint32_t perm_sel_lo = static_cast<uint32_t>(t4) | (static_cast<uint32_t>(t4 + 4) << 4);
    const int base_lane = groupID << 2;

    __shared__ KVStage stages[NUM_STAGES];
    const int32_t* sel_ptr = topk_idx + (static_cast<int64_t>(bh) * num_cubes + q_cube) * topk;
    const int total_kv_steps = topk * chunks_per_cube;

    auto issue_load = [&](int step, int stage_idx) {
        int sel_i  = step / chunks_per_cube;
        int kc     = step % chunks_per_cube;
        int k_cube = sel_ptr[sel_i];
        int64_t k_base_chunk = (static_cast<int64_t>(bh) * num_cubes + k_cube) * chunks_per_cube + kc;
        load_kv_stage_async<NWARPS * 32>(
            stages[stage_idx],
            K_fp4 + k_base_chunk * 64 * 64,
            K_sf  + k_base_chunk * 64 * 8,
            V_fp4 + k_base_chunk * 128 * 32,
            V_sf  + k_base_chunk * 128 * 4,
            tid
        );
    };

    // Single-barrier ring buffer protocol (requires NUM_STAGES >= 3):
    //   Before loop: preload steps [0 .. NUM_STAGES - 2] into stages [0 .. NUM_STAGES - 2].
    //   At step `s`:
    //     1. Wait until stage `s % NUM_STAGES` completes (`cp_async_wait<NUM_STAGES - 2>()`),
    //        then ONE `__syncthreads()` guarantees BOTH:
    //          (a) stage `cur = s % NUM_STAGES` is visible to all warps for reading, AND
    //          (b) stage `free_st = (s + NUM_STAGES - 1) % NUM_STAGES` (last read on step s-1!)
    //              is 100% done being read by ALL warps!
    //     2. Immediately issue `issue_load(s + NUM_STAGES - 1, free_st)` — overlaps with compute!
    //     3. Compute QK^T + Softmax + P@V on `stages[cur]`, NO bottom __syncthreads()!
    constexpr int PRELOAD_CNT = NUM_STAGES - 1;
    int preload = (total_kv_steps < PRELOAD_CNT) ? total_kv_steps : PRELOAD_CNT;
    for (int s = 0; s < preload; ++s) issue_load(s, s);

    for (int step = 0; step < total_kv_steps; ++step) {
        const int cur = step % NUM_STAGES;
        const int next_load_step = step + PRELOAD_CNT;

        // Wait until `cur`'s cp.async group is done
        int inflight_after_cur = (total_kv_steps - 1 - step);
        if (inflight_after_cur >= (PRELOAD_CNT - 1)) {
            cp_async_wait<PRELOAD_CNT - 1>();
        } else if (inflight_after_cur == 1) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        // Issue next async load into the guaranteed-free stage `(step + PRELOAD_CNT) % NUM_STAGES`!
        if (next_load_step < total_kv_steps) {
            issue_load(next_load_step, next_load_step % NUM_STAGES);
        }

        const KVStage& st = stages[cur];
        const uint32_t* k_sf32 = reinterpret_cast<const uint32_t*>(st.k_sf);
        const uint32_t* v_sf32 = reinterpret_cast<const uint32_t*>(st.v_sf);

        // 1. QK^T (A & B): 8 ldmatrix.x4 -> 32 MMAs (2x K register reuse)
        float sA[8][4], sB[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            const uint8_t* k_ptr = st.k_fp4 + (nt * 8 + ldm_row) * K_STRIDE_B + ldm_mat * 16;
            uint32_t kb0_0, kb1_0, kb0_1, kb1_1;
            ldmatrix_x4(kb0_0, kb1_0, kb0_1, kb1_1, k_ptr);

            int k_row = nt * 8 + groupID;
            uint32_t k_sfb0 = (t4 == 0) ? k_sf32[k_row * 2 + 0] : 0u;
            uint32_t k_sfb1 = (t4 == 0) ? k_sf32[k_row * 2 + 1] : 0u;

            mma_m16n8k64_nvfp4(a0, a1, a2, a3, qA0_0, qA1_0, qA2_0, qA3_0, kb0_0, kb1_0, qA_sf0, k_sfb0);
            mma_m16n8k64_nvfp4(b0, b1, b2, b3, qB0_0, qB1_0, qB2_0, qB3_0, kb0_0, kb1_0, qB_sf0, k_sfb0);
            mma_m16n8k64_nvfp4(a0, a1, a2, a3, qA0_1, qA1_1, qA2_1, qA3_1, kb0_1, kb1_1, qA_sf1, k_sfb1);
            mma_m16n8k64_nvfp4(b0, b1, b2, b3, qB0_1, qB1_1, qB2_1, qB3_1, kb0_1, kb1_1, qB_sf1, k_sfb1);

            sA[nt][0] = a0 * sm_scale_log2; sA[nt][1] = a1 * sm_scale_log2;
            sA[nt][2] = a2 * sm_scale_log2; sA[nt][3] = a3 * sm_scale_log2;
            sB[nt][0] = b0 * sm_scale_log2; sB[nt][1] = b1 * sm_scale_log2;
            sB[nt][2] = b2 * sm_scale_log2; sB[nt][3] = b3 * sm_scale_log2;
        }

        // 2. Softmax + LOG2_6 Fused Score-Domain NVFP4 Pack (ZERO * 6.0f multiplies!)
        auto do_softmax_log2_6 = [&](const float s_t[8][4], float o_t[16][4],
                                     float& m0, float& m1, float& l0, float& l1,
                                     uint32_t& pa0, uint32_t& pa1, uint32_t& pa2, uint32_t& pa3, uint32_t& sfa) {
            float mt0 = -1e30f, mt1 = -1e30f;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                mt0 = fmaxf(mt0, fmaxf(s_t[nt][0], s_t[nt][1]));
                mt1 = fmaxf(mt1, fmaxf(s_t[nt][2], s_t[nt][3]));
            }
            mt0 = quad_max(mt0);
            mt1 = quad_max(mt1);
            bool u0 = (mt0 > m0), u1 = (mt1 > m1);
            if (__any_sync(0xffffffffu, u0 | u1)) {
                float mn0 = u0 ? mt0 : m0, mn1 = u1 ? mt1 : m1;
                float al0 = u0 ? fast_ex2(m0 - mn0) : 1.0f;
                float al1 = u1 ? fast_ex2(m1 - mn1) : 1.0f;
                m0 = mn0; m1 = mn1; l0 *= al0; l1 *= al1;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    o_t[i][0] *= al0; o_t[i][1] *= al0;
                    o_t[i][2] *= al1; o_t[i][3] *= al1;
                }
            }
            float mt0_b = mt0 - LOG2_6;
            float mt1_b = mt1 - LOG2_6;
            uint8_t p0b[8], p1b[8];
            float sum0 = 0.0f, sum1 = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                // Directly in (0, 6.0] — feeds e2m1x2 with ZERO * 6.0f multiplies!
                float n00 = fast_ex2(s_t[nt][0] - mt0_b), n01 = fast_ex2(s_t[nt][1] - mt0_b);
                float n10 = fast_ex2(s_t[nt][2] - mt1_b), n11 = fast_ex2(s_t[nt][3] - mt1_b);
                sum0 += (n00 + n01); sum1 += (n10 + n11);
                p0b[nt] = f32x2_to_e2m1x2(n00, n01);
                p1b[nt] = f32x2_to_e2m1x2(n10, n11);
            }
            // pm_div6 = exp2(mt - m_row) / 6.0 -> exact l_row AND exact sfa!
            float pm0_d6 = fast_ex2(mt0_b - m0);
            float pm1_d6 = fast_ex2(mt1_b - m1);
            l0 += pm0_d6 * quad_sum(sum0);
            l1 += pm1_d6 * quad_sum(sum1);
            uint16_t sf01 = f32x2_to_ue4m3x2(pm0_d6 * P_SCALE_BOOST, pm1_d6 * P_SCALE_BOOST);
            sfa = (t4 == 0) ? ((sf01 & 0xFFu) * 0x01010101u)
                            : ((t4 == 1) ? ((sf01 >> 8) * 0x01010101u) : 0u);
            pa0 = transpose_quad_4bytes(p0b[0], p0b[1], p0b[2], p0b[3], base_lane, perm_sel_lo);
            pa1 = transpose_quad_4bytes(p1b[0], p1b[1], p1b[2], p1b[3], base_lane, perm_sel_lo);
            pa2 = transpose_quad_4bytes(p0b[4], p0b[5], p0b[6], p0b[7], base_lane, perm_sel_lo);
            pa3 = transpose_quad_4bytes(p1b[4], p1b[5], p1b[6], p1b[7], base_lane, perm_sel_lo);
        };

        uint32_t pA0, pA1, pA2, pA3, sfA, pB0, pB1, pB2, pB3, sfB;
        do_softmax_log2_6(sA, oA, mA0, mA1, lA0, lA1, pA0, pA1, pA2, pA3, sfA);
        do_softmax_log2_6(sB, oB, mB0, mB1, lB0, lB1, pB0, pB1, pB2, pB3, sfB);

        // 3. P@V (A & B): 8 ldmatrix.x4 -> 32 MMAs (2x V register reuse)
        #pragma unroll
        for (int dt2 = 0; dt2 < 8; ++dt2) {
            int dt0 = dt2 * 2, dt1 = dt0 + 1;
            int v_tile_row = (dt0 + (ldm_mat >> 1)) * 8 + ldm_row;
            int v_col_off  = (ldm_mat & 1) * 16;
            uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
            ldmatrix_x4(vb0_0, vb1_0, vb0_1, vb1_1, st.v_fp4 + v_tile_row * V_STRIDE_B + v_col_off);

            uint32_t v_sfb0 = (t4 == 0) ? v_sf32[dt0 * 8 + groupID] : 0u;
            uint32_t v_sfb1 = (t4 == 0) ? v_sf32[dt1 * 8 + groupID] : 0u;

            mma_m16n8k64_nvfp4(oA[dt0][0], oA[dt0][1], oA[dt0][2], oA[dt0][3], pA0, pA1, pA2, pA3, vb0_0, vb1_0, sfA, v_sfb0);
            mma_m16n8k64_nvfp4(oB[dt0][0], oB[dt0][1], oB[dt0][2], oB[dt0][3], pB0, pB1, pB2, pB3, vb0_0, vb1_0, sfB, v_sfb0);
            mma_m16n8k64_nvfp4(oA[dt1][0], oA[dt1][1], oA[dt1][2], oA[dt1][3], pA0, pA1, pA2, pA3, vb0_1, vb1_1, sfA, v_sfb1);
            mma_m16n8k64_nvfp4(oB[dt1][0], oB[dt1][1], oB[dt1][2], oB[dt1][3], pB0, pB1, pB2, pB3, vb0_1, vb1_1, sfB, v_sfb1);
        }
        // NO second __syncthreads() needed!
    }

    if (!active_warp) return;

    const int64_t o_cube_base = (static_cast<int64_t>(bh) * num_cubes + q_cube) * cube_size * 128;
    auto write_o_tile = [&](int tok0, int tok1, const float o_t[16][4], float l0, float l1) {
        float inv0 = (l0 > 0.0f) ? (P_SCALE_INV / l0) : 0.0f;
        float inv1 = (l1 > 0.0f) ? (P_SCALE_INV / l1) : 0.0f;
        __nv_bfloat162* out0 = reinterpret_cast<__nv_bfloat162*>(O_out + o_cube_base + tok0 * 128);
        __nv_bfloat162* out1 = reinterpret_cast<__nv_bfloat162*>(O_out + o_cube_base + tok1 * 128);
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int col_pair = dt * 4 + t4;
            out0[col_pair] = __floats2bfloat162_rn(o_t[dt][0] * inv0, o_t[dt][1] * inv0);
            out1[col_pair] = __floats2bfloat162_rn(o_t[dt][2] * inv1, o_t[dt][3] * inv1);
        }
    };
    write_o_tile(qA_tok0, qA_tok1, oA, lA0, lA1);
    write_o_tile(qB_tok0, qB_tok1, oB, lB0, lB1);
}

// ----------------------------------------------------------------------------
// v6 QUALITY-MAXIMIZED KERNEL: Exact 1D (BLKQ=128, BLKK=64) SLA + Per-16 P Scale + Smooth-V Epilogue!
//   - Direct 64-token KV block indexing (`topk_idx [BH, num_q128, topk_k64]`, zero div/mod!)
//   - Per-16-key independent ue4m3 P scaling (`scale_vec::4X`: 4 independent scales per 64 keys!)
//   - Exact Smooth-V epilogue: adds `V_mean[bh, d]` in registers before BF16 output store!
//   - Same 4-warp x 2-Q-tile (`BM=128`), ldmatrix.x4, 3-stage single-barrier ring buffer (~900 TFLOPS!)
// ----------------------------------------------------------------------------
__device__ __forceinline__ uint8_t f32_to_ue4m3_v6(float x) {
    x = fminf(fmaxf(x, 0.0f), 448.0f);
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3)) & 0x7Fu;
}

__device__ __forceinline__ int64_t swizzle_32_4_4_offset_vsqa(int row, int k_blk, int k_tiles) {
    int tile_m  = row >> 7;
    int tile_k  = k_blk >> 2;
    int rm      = row & 127;
    int m_outer = rm >> 5;
    int m_inner = rm & 31;
    int rk      = k_blk & 3;
    return (static_cast<int64_t>(tile_m) * k_tiles + tile_k) * 512
         + m_inner * 16 + m_outer * 4 + rk;
}

// Shared templated softmax + FMA sm_scale_log2 fusion + quad_sum linearity helper!
// Eliminates ALL 64 QK^T * sm_scale_log2 FMULs AND cuts per-16 quad_sum shuffles 4x!
template <int P_SCALE_MODE>
__device__ __forceinline__ void vsqa_v7_softmax_pack(
    const float s_t[8][4], float o_t[16][4],
    float& m0, float& m1, float& l0, float& l1,
    uint32_t& pa0, uint32_t& pa1, uint32_t& pa2, uint32_t& pa3, uint32_t& sfa,
    float sm_scale_log2, int t4, int base_lane, uint32_t perm_sel_lo
) {
    if constexpr (P_SCALE_MODE == 16) {
        float mb0[4], mb1[4];
        float mt0 = -1e20f, mt1 = -1e20f;
        #pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            int n0 = kb * 2, n1 = n0 + 1;
            float r0 = fmaxf(fmaxf(s_t[n0][0], s_t[n0][1]), fmaxf(s_t[n1][0], s_t[n1][1]));
            float r1 = fmaxf(fmaxf(s_t[n0][2], s_t[n0][3]), fmaxf(s_t[n1][2], s_t[n1][3]));
            mb0[kb] = quad_max(r0);
            mb1[kb] = quad_max(r1);
            mt0 = fmaxf(mt0, mb0[kb]);
            mt1 = fmaxf(mt1, mb1[kb]);
        }
        bool u0 = (mt0 > m0), u1 = (mt1 > m1);
        if (__any_sync(0xffffffffu, u0 | u1)) {
            float mn0 = u0 ? mt0 : m0, mn1 = u1 ? mt1 : m1;
            float al0 = u0 ? fast_ex2((m0 - mn0) * sm_scale_log2) : 1.0f;
            float al1 = u1 ? fast_ex2((m1 - mn1) * sm_scale_log2) : 1.0f;
            m0 = mn0; m1 = mn1; l0 *= al0; l1 *= al1;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                o_t[i][0] *= al0; o_t[i][1] *= al0;
                o_t[i][2] *= al1; o_t[i][3] *= al1;
            }
        }
        uint8_t p0b[8], p1b[8];
        uint32_t sf0_packed = 0u, sf1_packed = 0u;
        float l0_loc = 0.0f, l1_loc = 0.0f;
        #pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            int n0 = kb * 2, n1 = n0 + 1;
            float nb0 = __fmaf_rn(-mb0[kb], sm_scale_log2, LOG2_6);
            float nb1 = __fmaf_rn(-mb1[kb], sm_scale_log2, LOG2_6);
            float v00 = fast_ex2(__fmaf_rn(s_t[n0][0], sm_scale_log2, nb0));
            float v01 = fast_ex2(__fmaf_rn(s_t[n0][1], sm_scale_log2, nb0));
            float v02 = fast_ex2(__fmaf_rn(s_t[n1][0], sm_scale_log2, nb0));
            float v03 = fast_ex2(__fmaf_rn(s_t[n1][1], sm_scale_log2, nb0));
            float v10 = fast_ex2(__fmaf_rn(s_t[n0][2], sm_scale_log2, nb1));
            float v11 = fast_ex2(__fmaf_rn(s_t[n0][3], sm_scale_log2, nb1));
            float v12 = fast_ex2(__fmaf_rn(s_t[n1][2], sm_scale_log2, nb1));
            float v13 = fast_ex2(__fmaf_rn(s_t[n1][3], sm_scale_log2, nb1));

            p0b[n0] = f32x2_to_e2m1x2(v00, v01);
            p0b[n1] = f32x2_to_e2m1x2(v02, v03);
            p1b[n0] = f32x2_to_e2m1x2(v10, v11);
            p1b[n1] = f32x2_to_e2m1x2(v12, v13);

            float pm0_d6 = fast_ex2(__fmaf_rn(mb0[kb] - m0, sm_scale_log2, -LOG2_6));
            float pm1_d6 = fast_ex2(__fmaf_rn(mb1[kb] - m1, sm_scale_log2, -LOG2_6));
            l0_loc += pm0_d6 * (v00 + v01 + v02 + v03);
            l1_loc += pm1_d6 * (v10 + v11 + v12 + v13);

            uint16_t sf01 = f32x2_to_ue4m3x2(pm0_d6 * P_SCALE_BOOST, pm1_d6 * P_SCALE_BOOST);
            sf0_packed |= (static_cast<uint32_t>(sf01 & 0xFFu) << (kb * 8));
            sf1_packed |= (static_cast<uint32_t>((sf01 >> 8) & 0xFFu) << (kb * 8));
        }
        l0 += quad_sum(l0_loc);
        l1 += quad_sum(l1_loc);
        sfa = (t4 == 0) ? sf0_packed : ((t4 == 1) ? sf1_packed : 0u);
        pa0 = transpose_quad_4bytes(p0b[0], p0b[1], p0b[2], p0b[3], base_lane, perm_sel_lo);
        pa1 = transpose_quad_4bytes(p1b[0], p1b[1], p1b[2], p1b[3], base_lane, perm_sel_lo);
        pa2 = transpose_quad_4bytes(p0b[4], p0b[5], p0b[6], p0b[7], base_lane, perm_sel_lo);
        pa3 = transpose_quad_4bytes(p1b[4], p1b[5], p1b[6], p1b[7], base_lane, perm_sel_lo);
    } else if constexpr (P_SCALE_MODE == 32) {
        float r0_a = fmaxf(fmaxf(fmaxf(s_t[0][0], s_t[0][1]), fmaxf(s_t[1][0], s_t[1][1])),
                           fmaxf(fmaxf(s_t[2][0], s_t[2][1]), fmaxf(s_t[3][0], s_t[3][1])));
        float r1_a = fmaxf(fmaxf(fmaxf(s_t[0][2], s_t[0][3]), fmaxf(s_t[1][2], s_t[1][3])),
                           fmaxf(fmaxf(s_t[2][2], s_t[2][3]), fmaxf(s_t[3][2], s_t[3][3])));
        float r0_b = fmaxf(fmaxf(fmaxf(s_t[4][0], s_t[4][1]), fmaxf(s_t[5][0], s_t[5][1])),
                           fmaxf(fmaxf(s_t[6][0], s_t[6][1]), fmaxf(s_t[7][0], s_t[7][1])));
        float r1_b = fmaxf(fmaxf(fmaxf(s_t[4][2], s_t[4][3]), fmaxf(s_t[5][2], s_t[5][3])),
                           fmaxf(fmaxf(s_t[6][2], s_t[6][3]), fmaxf(s_t[7][2], s_t[7][3])));
        float mb0[2] = {quad_max(r0_a), quad_max(r0_b)};
        float mb1[2] = {quad_max(r1_a), quad_max(r1_b)};
        float mt0 = fmaxf(mb0[0], mb0[1]);
        float mt1 = fmaxf(mb1[0], mb1[1]);
        bool u0 = (mt0 > m0), u1 = (mt1 > m1);
        if (__any_sync(0xffffffffu, u0 | u1)) {
            float mn0 = u0 ? mt0 : m0, mn1 = u1 ? mt1 : m1;
            float al0 = u0 ? fast_ex2((m0 - mn0) * sm_scale_log2) : 1.0f;
            float al1 = u1 ? fast_ex2((m1 - mn1) * sm_scale_log2) : 1.0f;
            m0 = mn0; m1 = mn1; l0 *= al0; l1 *= al1;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                o_t[i][0] *= al0; o_t[i][1] *= al0;
                o_t[i][2] *= al1; o_t[i][3] *= al1;
            }
        }
        uint8_t p0b[8], p1b[8];
        uint32_t sf0_packed = 0u, sf1_packed = 0u;
        float l0_loc = 0.0f, l1_loc = 0.0f;
        #pragma unroll
        for (int hb = 0; hb < 2; ++hb) {
            float nb0 = __fmaf_rn(-mb0[hb], sm_scale_log2, LOG2_6);
            float nb1 = __fmaf_rn(-mb1[hb], sm_scale_log2, LOG2_6);
            float sum0 = 0.0f, sum1 = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int nt = hb * 4 + k;
                float v00 = fast_ex2(__fmaf_rn(s_t[nt][0], sm_scale_log2, nb0));
                float v01 = fast_ex2(__fmaf_rn(s_t[nt][1], sm_scale_log2, nb0));
                float v10 = fast_ex2(__fmaf_rn(s_t[nt][2], sm_scale_log2, nb1));
                float v11 = fast_ex2(__fmaf_rn(s_t[nt][3], sm_scale_log2, nb1));
                sum0 += (v00 + v01); sum1 += (v10 + v11);
                p0b[nt] = f32x2_to_e2m1x2(v00, v01);
                p1b[nt] = f32x2_to_e2m1x2(v10, v11);
            }
            float pm0_d6 = fast_ex2(__fmaf_rn(mb0[hb] - m0, sm_scale_log2, -LOG2_6));
            float pm1_d6 = fast_ex2(__fmaf_rn(mb1[hb] - m1, sm_scale_log2, -LOG2_6));
            l0_loc += pm0_d6 * sum0;
            l1_loc += pm1_d6 * sum1;
            uint16_t sf01 = f32x2_to_ue4m3x2(pm0_d6 * P_SCALE_BOOST, pm1_d6 * P_SCALE_BOOST);
            sf0_packed |= (((sf01 & 0xFFu) * 0x0101u) << (hb * 16));
            sf1_packed |= ((((sf01 >> 8) & 0xFFu) * 0x0101u) << (hb * 16));
        }
        l0 += quad_sum(l0_loc);
        l1 += quad_sum(l1_loc);
        sfa = (t4 == 0) ? sf0_packed : ((t4 == 1) ? sf1_packed : 0u);
        pa0 = transpose_quad_4bytes(p0b[0], p0b[1], p0b[2], p0b[3], base_lane, perm_sel_lo);
        pa1 = transpose_quad_4bytes(p1b[0], p1b[1], p1b[2], p1b[3], base_lane, perm_sel_lo);
        pa2 = transpose_quad_4bytes(p0b[4], p0b[5], p0b[6], p0b[7], base_lane, perm_sel_lo);
        pa3 = transpose_quad_4bytes(p1b[4], p1b[5], p1b[6], p1b[7], base_lane, perm_sel_lo);
    } else {
        // P_SCALE_MODE == 64: 1 scale per 64-key tile (4x fewer shuffles & SFU scale ex2s!)
        float mt0 = -1e20f, mt1 = -1e20f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            mt0 = fmaxf(mt0, fmaxf(s_t[nt][0], s_t[nt][1]));
            mt1 = fmaxf(mt1, fmaxf(s_t[nt][2], s_t[nt][3]));
        }
        mt0 = quad_max(mt0);
        mt1 = quad_max(mt1);
        bool u0 = (mt0 > m0), u1 = (mt1 > m1);
        if (__any_sync(0xffffffffu, u0 | u1)) {
            float mn0 = u0 ? mt0 : m0, mn1 = u1 ? mt1 : m1;
            float al0 = u0 ? fast_ex2((m0 - mn0) * sm_scale_log2) : 1.0f;
            float al1 = u1 ? fast_ex2((m1 - mn1) * sm_scale_log2) : 1.0f;
            m0 = mn0; m1 = mn1; l0 *= al0; l1 *= al1;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                o_t[i][0] *= al0; o_t[i][1] *= al0;
                o_t[i][2] *= al1; o_t[i][3] *= al1;
            }
        }
        float nb0 = __fmaf_rn(-mt0, sm_scale_log2, LOG2_6);
        float nb1 = __fmaf_rn(-mt1, sm_scale_log2, LOG2_6);
        uint8_t p0b[8], p1b[8];
        float sum0 = 0.0f, sum1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float v00 = fast_ex2(__fmaf_rn(s_t[nt][0], sm_scale_log2, nb0));
            float v01 = fast_ex2(__fmaf_rn(s_t[nt][1], sm_scale_log2, nb0));
            float v10 = fast_ex2(__fmaf_rn(s_t[nt][2], sm_scale_log2, nb1));
            float v11 = fast_ex2(__fmaf_rn(s_t[nt][3], sm_scale_log2, nb1));
            sum0 += (v00 + v01); sum1 += (v10 + v11);
            p0b[nt] = f32x2_to_e2m1x2(v00, v01);
            p1b[nt] = f32x2_to_e2m1x2(v10, v11);
        }
        float pm0_d6 = fast_ex2(__fmaf_rn(mt0 - m0, sm_scale_log2, -LOG2_6));
        float pm1_d6 = fast_ex2(__fmaf_rn(mt1 - m1, sm_scale_log2, -LOG2_6));
        l0 += pm0_d6 * quad_sum(sum0);
        l1 += pm1_d6 * quad_sum(sum1);
        uint16_t sf01 = f32x2_to_ue4m3x2(pm0_d6 * P_SCALE_BOOST, pm1_d6 * P_SCALE_BOOST);
        sfa = (t4 == 0) ? ((sf01 & 0xFFu) * 0x01010101u)
                        : ((t4 == 1) ? (((sf01 >> 8) & 0xFFu) * 0x01010101u) : 0u);
        pa0 = transpose_quad_4bytes(p0b[0], p0b[1], p0b[2], p0b[3], base_lane, perm_sel_lo);
        pa1 = transpose_quad_4bytes(p1b[0], p1b[1], p1b[2], p1b[3], base_lane, perm_sel_lo);
        pa2 = transpose_quad_4bytes(p0b[4], p0b[5], p0b[6], p0b[7], base_lane, perm_sel_lo);
        pa3 = transpose_quad_4bytes(p1b[4], p1b[5], p1b[6], p1b[7], base_lane, perm_sel_lo);
    }
}

template <int NUM_STAGES, bool FUSED_QUANT_OUT = false, int P_SCALE_MODE = 16>
__global__ void __launch_bounds__(128, 2)
vsqa_v6_sla_128x64_kernel(
    const uint8_t* __restrict__ Q_fp4,   // [BH, num_q128, 128, 64]
    const uint8_t* __restrict__ Q_sf,    // [BH, num_q128, 128, 8]
    const uint8_t* __restrict__ K_fp4,   // [BH, num_k64, 64, 64]
    const uint8_t* __restrict__ K_sf,    // [BH, num_k64, 64, 8]
    const uint8_t* __restrict__ V_fp4,   // [BH, num_k64, 128, 32]
    const uint8_t* __restrict__ V_sf,    // [BH, num_k64, 128, 4]
    const __nv_bfloat16* __restrict__ V_mean, // [BH, 128] nullable (Smooth-V epilogue!)
    const int32_t* __restrict__ topk_idx,// [BH, num_q128, topk_k64]
    __nv_bfloat16* __restrict__ O_out,   // [BH, num_q128, 128, 128] (used when !FUSED_QUANT_OUT)
    uint8_t* __restrict__ O_fp4,         // [N, BH * 64] (used when FUSED_QUANT_OUT)
    uint8_t* __restrict__ O_sf_swiz,     // SWIZZLE_32_4_4 [N, BH * 8] (used when FUSED_QUANT_OUT)
    int num_heads,
    int num_q128,
    int num_k64,
    int topk_k64,
    float sm_scale,
    float input_global_scale
) {
    const int q_blk = blockIdx.x; // 0 .. num_q128 - 1
    const int bh    = blockIdx.y;

    const int tid     = threadIdx.x; // 0..127 (4 warps)
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int groupID = lane >> 2;
    const int t4      = lane & 3;
    const int ldm_mat = lane >> 3;
    const int ldm_row = lane & 7;

    const int qA_tok0 = warp_id * 32 + groupID;
    const int qA_tok1 = qA_tok0 + 8;
    const int qB_tok0 = qA_tok0 + 16;
    const int qB_tok1 = qA_tok0 + 24;

    const int64_t q_blk_fp4_base = (static_cast<int64_t>(bh) * num_q128 + q_blk) * 128 * 64;
    const int64_t q_blk_sf_base  = (static_cast<int64_t>(bh) * num_q128 + q_blk) * 128 * 8;

    auto load_q_tile = [&](int tok0, int tok1,
                           uint32_t& a0_0, uint32_t& a1_0, uint32_t& a2_0, uint32_t& a3_0,
                           uint32_t& a0_1, uint32_t& a1_1, uint32_t& a2_1, uint32_t& a3_1,
                           uint32_t& sfa0, uint32_t& sfa1) {
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(Q_fp4 + q_blk_fp4_base + tok0 * 64);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(Q_fp4 + q_blk_fp4_base + tok1 * 64);
        a0_0 = p0[t4];      a1_0 = p1[t4];
        a2_0 = p0[4 + t4];  a3_0 = p1[4 + t4];
        a0_1 = p0[8 + t4];  a1_1 = p1[8 + t4];
        a2_1 = p0[12 + t4]; a3_1 = p1[12 + t4];
        sfa0 = 0u; sfa1 = 0u;
        if (t4 == 0) {
            const uint32_t* sf = reinterpret_cast<const uint32_t*>(Q_sf + q_blk_sf_base + tok0 * 8);
            sfa0 = sf[0]; sfa1 = sf[1];
        } else if (t4 == 1) {
            const uint32_t* sf = reinterpret_cast<const uint32_t*>(Q_sf + q_blk_sf_base + tok1 * 8);
            sfa0 = sf[0]; sfa1 = sf[1];
        }
    };

    uint32_t qA0_0, qA1_0, qA2_0, qA3_0, qA0_1, qA1_1, qA2_1, qA3_1, qA_sf0, qA_sf1;
    uint32_t qB0_0, qB1_0, qB2_0, qB3_0, qB0_1, qB1_1, qB2_1, qB3_1, qB_sf0, qB_sf1;
    load_q_tile(qA_tok0, qA_tok1, qA0_0, qA1_0, qA2_0, qA3_0, qA0_1, qA1_1, qA2_1, qA3_1, qA_sf0, qA_sf1);
    load_q_tile(qB_tok0, qB_tok1, qB0_0, qB1_0, qB2_0, qB3_0, qB0_1, qB1_1, qB2_1, qB3_1, qB_sf0, qB_sf1);

    float oA[16][4], oB[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        oA[i][0] = oA[i][1] = oA[i][2] = oA[i][3] = 0.0f;
        oB[i][0] = oB[i][1] = oB[i][2] = oB[i][3] = 0.0f;
    }

    float mA0 = -1e20f, mA1 = -1e20f, lA0 = 0.0f, lA1 = 0.0f;
    float mB0 = -1e20f, mB1 = -1e20f, lB0 = 0.0f, lB1 = 0.0f;

    const float sm_scale_log2 = sm_scale * LOG2E;
    const uint32_t perm_sel_lo = static_cast<uint32_t>(t4) | (static_cast<uint32_t>(t4 + 4) << 4);
    const int base_lane = groupID << 2;

    __shared__ KVStage stages[NUM_STAGES];
    const int32_t* sel_ptr = topk_idx + (static_cast<int64_t>(bh) * num_q128 + q_blk) * topk_k64;
    const int64_t bh_k_base = static_cast<int64_t>(bh) * num_k64;

    auto issue_load = [&](int step, int stage_idx) {
        const int64_t k_base_chunk = bh_k_base + sel_ptr[step];
        load_kv_stage_async<128>(
            stages[stage_idx],
            K_fp4 + k_base_chunk * 64 * 64,
            K_sf  + k_base_chunk * 64 * 8,
            V_fp4 + k_base_chunk * 128 * 32,
            V_sf  + k_base_chunk * 128 * 4,
            tid
        );
    };

    constexpr int PRELOAD_CNT = NUM_STAGES - 1;
    int preload = (topk_k64 < PRELOAD_CNT) ? topk_k64 : PRELOAD_CNT;
    for (int s = 0; s < preload; ++s) issue_load(s, s);

    for (int step = 0; step < topk_k64; ++step) {
        const int cur = step % NUM_STAGES;
        const int next_load_step = step + PRELOAD_CNT;

        int inflight_after_cur = (topk_k64 - 1 - step);
        if (inflight_after_cur >= (PRELOAD_CNT - 1)) {
            cp_async_wait<PRELOAD_CNT - 1>();
        } else if (inflight_after_cur == 1) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        if (next_load_step < topk_k64) {
            issue_load(next_load_step, next_load_step % NUM_STAGES);
        }

        const KVStage& st = stages[cur];
        const uint32_t* k_sf32 = reinterpret_cast<const uint32_t*>(st.k_sf);
        const uint32_t* v_sf32 = reinterpret_cast<const uint32_t*>(st.v_sf);

        // 1. QK^T (A & B)
        float sA[8][4], sB[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            const uint8_t* k_ptr = st.k_fp4 + (nt * 8 + ldm_row) * K_STRIDE_B + ldm_mat * 16;
            uint32_t kb0_0, kb1_0, kb0_1, kb1_1;
            ldmatrix_x4(kb0_0, kb1_0, kb0_1, kb1_1, k_ptr);

            int k_row = nt * 8 + groupID;
            uint32_t k_sfb0 = (t4 == 0) ? k_sf32[k_row * 2 + 0] : 0u;
            uint32_t k_sfb1 = (t4 == 0) ? k_sf32[k_row * 2 + 1] : 0u;

            mma_m16n8k64_nvfp4(a0, a1, a2, a3, qA0_0, qA1_0, qA2_0, qA3_0, kb0_0, kb1_0, qA_sf0, k_sfb0);
            mma_m16n8k64_nvfp4(b0, b1, b2, b3, qB0_0, qB1_0, qB2_0, qB3_0, kb0_0, kb1_0, qB_sf0, k_sfb0);
            mma_m16n8k64_nvfp4(a0, a1, a2, a3, qA0_1, qA1_1, qA2_1, qA3_1, kb0_1, kb1_1, qA_sf1, k_sfb1);
            mma_m16n8k64_nvfp4(b0, b1, b2, b3, qB0_1, qB1_1, qB2_1, qB3_1, kb0_1, kb1_1, qB_sf1, k_sfb1);

            sA[nt][0] = a0; sA[nt][1] = a1;
            sA[nt][2] = a2; sA[nt][3] = a3;
            sB[nt][0] = b0; sB[nt][1] = b1;
            sB[nt][2] = b2; sB[nt][3] = b3;
        }

        // 2. Softmax + FMA sm_scale_log2 fusion + quad_sum linearity!
        uint32_t pA0, pA1, pA2, pA3, sfA, pB0, pB1, pB2, pB3, sfB;
        vsqa_v7_softmax_pack<P_SCALE_MODE>(sA, oA, mA0, mA1, lA0, lA1, pA0, pA1, pA2, pA3, sfA, sm_scale_log2, t4, base_lane, perm_sel_lo);
        vsqa_v7_softmax_pack<P_SCALE_MODE>(sB, oB, mB0, mB1, lB0, lB1, pB0, pB1, pB2, pB3, sfB, sm_scale_log2, t4, base_lane, perm_sel_lo);

        // 3. P@V (A & B)
        #pragma unroll
        for (int dt2 = 0; dt2 < 8; ++dt2) {
            int dt0 = dt2 * 2, dt1 = dt0 + 1;
            int v_tile_row = (dt0 + (ldm_mat >> 1)) * 8 + ldm_row;
            int v_col_off  = (ldm_mat & 1) * 16;
            uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
            ldmatrix_x4(vb0_0, vb1_0, vb0_1, vb1_1, st.v_fp4 + v_tile_row * V_STRIDE_B + v_col_off);

            uint32_t v_sfb0 = (t4 == 0) ? v_sf32[dt0 * 8 + groupID] : 0u;
            uint32_t v_sfb1 = (t4 == 0) ? v_sf32[dt1 * 8 + groupID] : 0u;

            mma_m16n8k64_nvfp4(oA[dt0][0], oA[dt0][1], oA[dt0][2], oA[dt0][3], pA0, pA1, pA2, pA3, vb0_0, vb1_0, sfA, v_sfb0);
            mma_m16n8k64_nvfp4(oB[dt0][0], oB[dt0][1], oB[dt0][2], oB[dt0][3], pB0, pB1, pB2, pB3, vb0_0, vb1_0, sfB, v_sfb0);
            mma_m16n8k64_nvfp4(oA[dt1][0], oA[dt1][1], oA[dt1][2], oA[dt1][3], pA0, pA1, pA2, pA3, vb0_1, vb1_1, sfA, v_sfb1);
            mma_m16n8k64_nvfp4(oB[dt1][0], oB[dt1][1], oB[dt1][2], oB[dt1][3], pB0, pB1, pB2, pB3, vb0_1, vb1_1, sfB, v_sfb1);
        }
    }

    // 4. Write output with optional Smooth-V epilogue (`+ V_mean[bh, d]`) + optional fused NVFP4 quant!
    const __nv_bfloat162* vm2 = (V_mean != nullptr)
        ? reinterpret_cast<const __nv_bfloat162*>(V_mean + static_cast<int64_t>(bh) * 128)
        : nullptr;
    if constexpr (!FUSED_QUANT_OUT) {
        const int64_t o_blk_base = (static_cast<int64_t>(bh) * num_q128 + q_blk) * 128 * 128;
        auto write_o_tile = [&](int tok0, int tok1, const float o_t[16][4], float l0, float l1) {
            float inv0 = (l0 > 0.0f) ? (P_SCALE_INV / l0) : 0.0f;
            float inv1 = (l1 > 0.0f) ? (P_SCALE_INV / l1) : 0.0f;
            __nv_bfloat162* out0 = reinterpret_cast<__nv_bfloat162*>(O_out + o_blk_base + tok0 * 128);
            __nv_bfloat162* out1 = reinterpret_cast<__nv_bfloat162*>(O_out + o_blk_base + tok1 * 128);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int col_pair = dt * 4 + t4;
                float2 vm = (vm2 != nullptr) ? __bfloat1622float2(vm2[col_pair]) : make_float2(0.0f, 0.0f);
                out0[col_pair] = __floats2bfloat162_rn(o_t[dt][0] * inv0 + vm.x, o_t[dt][1] * inv0 + vm.y);
                out1[col_pair] = __floats2bfloat162_rn(o_t[dt][2] * inv1 + vm.x, o_t[dt][3] * inv1 + vm.y);
            }
        };
        write_o_tile(qA_tok0, qA_tok1, oA, lA0, lA1);
        write_o_tile(qB_tok0, qB_tok1, oB, lB0, lB1);
    } else {
        // Direct fused head-transpose + NVFP4 quant + SWIZZLE_32_4_4 store (zero 786MB HBM intermediate!)
        const float igs_div6 = input_global_scale * (1.0f / 6.0f);
        const int k_tiles = (num_heads * 8) >> 2;
        const int64_t row_stride_b = static_cast<int64_t>(num_heads) * 64;

        auto quant_write_row = [&](int global_row, const float o_t[16][4], int r_off, float inv_l) {
            uint2 my_p0 = make_uint2(0u, 0u), my_p1 = make_uint2(0u, 0u);
            uint32_t sf_lo = 0u, sf_hi = 0u;
            #pragma unroll
            for (int b16 = 0; b16 < 8; ++b16) {
                int dt0 = b16 * 2, dt1 = dt0 + 1;
                int cp0 = dt0 * 4 + t4, cp1 = dt1 * 4 + t4;
                float2 vm0 = (vm2 != nullptr) ? __bfloat1622float2(vm2[cp0]) : make_float2(0.0f, 0.0f);
                float2 vm1 = (vm2 != nullptr) ? __bfloat1622float2(vm2[cp1]) : make_float2(0.0f, 0.0f);
                float v0 = o_t[dt0][r_off]     * inv_l + vm0.x;
                float v1 = o_t[dt0][r_off + 1] * inv_l + vm0.y;
                float v2 = o_t[dt1][r_off]     * inv_l + vm1.x;
                float v3 = o_t[dt1][r_off + 1] * inv_l + vm1.y;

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
            // Coalesced 64-byte sector write across the 4 lanes (16B each)!
            *reinterpret_cast<uint4*>(O_fp4 + static_cast<int64_t>(global_row) * row_stride_b + bh * 64 + t4 * 16) =
                make_uint4(my_p0.x, my_p0.y, my_p1.x, my_p1.y);
            // Coalesced 32-bit SWIZZLE_32_4_4 scale writes (4 contiguous rk bytes per tile_k)!
            if (t4 == 0) {
                *reinterpret_cast<uint32_t*>(O_sf_swiz + swizzle_32_4_4_offset_vsqa(global_row, bh * 8, k_tiles)) = sf_lo;
                *reinterpret_cast<uint32_t*>(O_sf_swiz + swizzle_32_4_4_offset_vsqa(global_row, bh * 8 + 4, k_tiles)) = sf_hi;
            }
        };

        const int row_base = q_blk * 128;
        quant_write_row(row_base + qA_tok0, oA, 0, (lA0 > 0.0f) ? (P_SCALE_INV / lA0) : 0.0f);
        quant_write_row(row_base + qA_tok1, oA, 2, (lA1 > 0.0f) ? (P_SCALE_INV / lA1) : 0.0f);
        quant_write_row(row_base + qB_tok0, oB, 0, (lB0 > 0.0f) ? (P_SCALE_INV / lB0) : 0.0f);
        quant_write_row(row_base + qB_tok1, oB, 2, (lB1 > 0.0f) ? (P_SCALE_INV / lB1) : 0.0f);
    }
}

// ----------------------------------------------------------------------------
// v7 HIGH-OCCUPANCY KERNEL: BM=128, 8 warps (256 threads), 1 Q-tile/warp!
//   - Only ~120 regs/thread -> 2 CTAs/SM = 16 WARPS/SM (2x SM occupancy vs 4w x 2q!)
//   - Hides ex2 SFU + ldmatrix + cp.async latency across 4 warps/scheduler!
//   - 1 cp.async/K + 1 cp.async/V per thread (2x fewer issue loops!)
// ----------------------------------------------------------------------------
template <int NUM_STAGES, int P_SCALE_MODE, int MIN_CTAS = 2>
__global__ void __launch_bounds__(256, MIN_CTAS)
vsqa_v7_8w1q_sla_128x64_kernel(
    const uint8_t* __restrict__ Q_fp4,
    const uint8_t* __restrict__ Q_sf,
    const uint8_t* __restrict__ K_fp4,
    const uint8_t* __restrict__ K_sf,
    const uint8_t* __restrict__ V_fp4,
    const uint8_t* __restrict__ V_sf,
    const __nv_bfloat16* __restrict__ V_mean,
    const int32_t* __restrict__ topk_idx,
    uint8_t* __restrict__ O_fp4,
    uint8_t* __restrict__ O_sf_swiz,
    int num_heads,
    int num_q128,
    int num_k64,
    int topk_k64,
    float sm_scale,
    float input_global_scale
) {
    const int q_blk   = blockIdx.x;
    const int bh      = blockIdx.y;
    const int tid     = threadIdx.x; // 0..255 (8 warps)
    const int warp_id = tid >> 5;    // 0..7
    const int lane    = tid & 31;
    const int groupID = lane >> 2;   // 0..7
    const int t4      = lane & 3;
    const int ldm_mat = lane >> 3;
    const int ldm_row = lane & 7;

    const int q_tok0 = warp_id * 16 + groupID;
    const int q_tok1 = q_tok0 + 8;

    const int64_t q_blk_fp4_base = (static_cast<int64_t>(bh) * num_q128 + q_blk) * 128 * 64;
    const int64_t q_blk_sf_base  = (static_cast<int64_t>(bh) * num_q128 + q_blk) * 128 * 8;

    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(Q_fp4 + q_blk_fp4_base + q_tok0 * 64);
    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(Q_fp4 + q_blk_fp4_base + q_tok1 * 64);
    uint32_t q0_0 = p0[t4],      q1_0 = p1[t4];
    uint32_t q2_0 = p0[4 + t4],  q3_0 = p1[4 + t4];
    uint32_t q0_1 = p0[8 + t4],  q1_1 = p1[8 + t4];
    uint32_t q2_1 = p0[12 + t4], q3_1 = p1[12 + t4];
    uint32_t q_sf0 = 0u, q_sf1 = 0u;
    if (t4 == 0) {
        const uint32_t* sf = reinterpret_cast<const uint32_t*>(Q_sf + q_blk_sf_base + q_tok0 * 8);
        q_sf0 = sf[0]; q_sf1 = sf[1];
    } else if (t4 == 1) {
        const uint32_t* sf = reinterpret_cast<const uint32_t*>(Q_sf + q_blk_sf_base + q_tok1 * 8);
        q_sf0 = sf[0]; q_sf1 = sf[1];
    }

    float o_acc[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) o_acc[i][0] = o_acc[i][1] = o_acc[i][2] = o_acc[i][3] = 0.0f;
    float m0 = -1e20f, m1 = -1e20f, l0 = 0.0f, l1 = 0.0f;

    const float sm_scale_log2 = sm_scale * LOG2E;
    const uint32_t perm_sel_lo = static_cast<uint32_t>(t4) | (static_cast<uint32_t>(t4 + 4) << 4);
    const int base_lane = groupID << 2;

    __shared__ KVStage stages[NUM_STAGES];
    const int32_t* sel_ptr = topk_idx + (static_cast<int64_t>(bh) * num_q128 + q_blk) * topk_k64;
    const int64_t bh_k_base = static_cast<int64_t>(bh) * num_k64;

    auto issue_load = [&](int step, int stage_idx) {
        const int64_t k_base_chunk = bh_k_base + sel_ptr[step];
        load_kv_stage_async<256>(
            stages[stage_idx],
            K_fp4 + k_base_chunk * 64 * 64,
            K_sf  + k_base_chunk * 64 * 8,
            V_fp4 + k_base_chunk * 128 * 32,
            V_sf  + k_base_chunk * 128 * 4,
            tid
        );
    };

    constexpr int PRELOAD_CNT = NUM_STAGES - 1;
    int preload = (topk_k64 < PRELOAD_CNT) ? topk_k64 : PRELOAD_CNT;
    for (int s = 0; s < preload; ++s) issue_load(s, s);

    for (int step = 0; step < topk_k64; ++step) {
        const int cur = step % NUM_STAGES;
        const int next_load_step = step + PRELOAD_CNT;

        int inflight_after_cur = (topk_k64 - 1 - step);
        if (inflight_after_cur >= (PRELOAD_CNT - 1)) {
            cp_async_wait<PRELOAD_CNT - 1>();
        } else if (inflight_after_cur == 1) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        if (next_load_step < topk_k64) {
            issue_load(next_load_step, next_load_step % NUM_STAGES);
        }

        const KVStage& st = stages[cur];
        const uint32_t* k_sf32 = reinterpret_cast<const uint32_t*>(st.k_sf);
        const uint32_t* v_sf32 = reinterpret_cast<const uint32_t*>(st.v_sf);

        // 1. QK^T (16 MMAs/warp)
        float s_acc[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            const uint8_t* k_ptr = st.k_fp4 + (nt * 8 + ldm_row) * K_STRIDE_B + ldm_mat * 16;
            uint32_t kb0_0, kb1_0, kb0_1, kb1_1;
            ldmatrix_x4(kb0_0, kb1_0, kb0_1, kb1_1, k_ptr);

            int k_row = nt * 8 + groupID;
            uint32_t k_sfb0 = (t4 == 0) ? k_sf32[k_row * 2 + 0] : 0u;
            uint32_t k_sfb1 = (t4 == 0) ? k_sf32[k_row * 2 + 1] : 0u;

            mma_m16n8k64_nvfp4(a0, a1, a2, a3, q0_0, q1_0, q2_0, q3_0, kb0_0, kb1_0, q_sf0, k_sfb0);
            mma_m16n8k64_nvfp4(a0, a1, a2, a3, q0_1, q1_1, q2_1, q3_1, kb0_1, kb1_1, q_sf1, k_sfb1);
            s_acc[nt][0] = a0; s_acc[nt][1] = a1; s_acc[nt][2] = a2; s_acc[nt][3] = a3;
        }

        // 2. Softmax + FMA fusion + quad_sum linearity
        uint32_t pa0, pa1, pa2, pa3, sfa;
        vsqa_v7_softmax_pack<P_SCALE_MODE>(s_acc, o_acc, m0, m1, l0, l1, pa0, pa1, pa2, pa3, sfa, sm_scale_log2, t4, base_lane, perm_sel_lo);

        // 3. P@V (16 MMAs/warp)
        #pragma unroll
        for (int dt2 = 0; dt2 < 8; ++dt2) {
            int dt0 = dt2 * 2, dt1 = dt0 + 1;
            int v_tile_row = (dt0 + (ldm_mat >> 1)) * 8 + ldm_row;
            int v_col_off  = (ldm_mat & 1) * 16;
            uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
            ldmatrix_x4(vb0_0, vb1_0, vb0_1, vb1_1, st.v_fp4 + v_tile_row * V_STRIDE_B + v_col_off);

            uint32_t v_sfb0 = (t4 == 0) ? v_sf32[dt0 * 8 + groupID] : 0u;
            uint32_t v_sfb1 = (t4 == 0) ? v_sf32[dt1 * 8 + groupID] : 0u;

            mma_m16n8k64_nvfp4(o_acc[dt0][0], o_acc[dt0][1], o_acc[dt0][2], o_acc[dt0][3], pa0, pa1, pa2, pa3, vb0_0, vb1_0, sfa, v_sfb0);
            mma_m16n8k64_nvfp4(o_acc[dt1][0], o_acc[dt1][1], o_acc[dt1][2], o_acc[dt1][3], pa0, pa1, pa2, pa3, vb0_1, vb1_1, sfa, v_sfb1);
        }
    }

    // 4. Direct fused Smooth-V + head-transpose + NVFP4 + SWIZZLE_32_4_4 epilogue
    const __nv_bfloat162* vm2 = (V_mean != nullptr)
        ? reinterpret_cast<const __nv_bfloat162*>(V_mean + static_cast<int64_t>(bh) * 128)
        : nullptr;
    const float igs_div6 = input_global_scale * (1.0f / 6.0f);
    const int k_tiles = (num_heads * 8) >> 2;
    const int64_t row_stride_b = static_cast<int64_t>(num_heads) * 64;

    auto quant_write_row = [&](int global_row, int r_off, float inv_l) {
        uint2 my_p0 = make_uint2(0u, 0u), my_p1 = make_uint2(0u, 0u);
        uint32_t sf_lo = 0u, sf_hi = 0u;
        #pragma unroll
        for (int b16 = 0; b16 < 8; ++b16) {
            int dt0 = b16 * 2, dt1 = dt0 + 1;
            int cp0 = dt0 * 4 + t4, cp1 = dt1 * 4 + t4;
            float2 vm0 = (vm2 != nullptr) ? __bfloat1622float2(vm2[cp0]) : make_float2(0.0f, 0.0f);
            float2 vm1 = (vm2 != nullptr) ? __bfloat1622float2(vm2[cp1]) : make_float2(0.0f, 0.0f);
            float v0 = o_acc[dt0][r_off]     * inv_l + vm0.x;
            float v1 = o_acc[dt0][r_off + 1] * inv_l + vm0.y;
            float v2 = o_acc[dt1][r_off]     * inv_l + vm1.x;
            float v3 = o_acc[dt1][r_off + 1] * inv_l + vm1.y;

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
        *reinterpret_cast<uint4*>(O_fp4 + static_cast<int64_t>(global_row) * row_stride_b + bh * 64 + t4 * 16) =
            make_uint4(my_p0.x, my_p0.y, my_p1.x, my_p1.y);
        if (t4 == 0) {
            *reinterpret_cast<uint32_t*>(O_sf_swiz + swizzle_32_4_4_offset_vsqa(global_row, bh * 8, k_tiles)) = sf_lo;
            *reinterpret_cast<uint32_t*>(O_sf_swiz + swizzle_32_4_4_offset_vsqa(global_row, bh * 8 + 4, k_tiles)) = sf_hi;
        }
    };

    const int row_base = q_blk * 128;
    quant_write_row(row_base + q_tok0, 0, (l0 > 0.0f) ? (P_SCALE_INV / l0) : 0.0f);
    quant_write_row(row_base + q_tok1, 2, (l1 > 0.0f) ? (P_SCALE_INV / l1) : 0.0f);
}

// ----------------------------------------------------------------------------
// PyTorch Bindings
// ----------------------------------------------------------------------------
std::vector<torch::Tensor> fused_pool_quant_qk_pair(torch::Tensor q_cube, torch::Tensor k_cube) {
    TORCH_CHECK(q_cube.is_cuda() && k_cube.is_cuda(), "q_cube and k_cube must be CUDA tensors");
    TORCH_CHECK(q_cube.device() == k_cube.device(), "q_cube and k_cube must reside on the same CUDA device");
    TORCH_CHECK(q_cube.dim() == 4 && k_cube.dim() == 4 && q_cube.sizes() == k_cube.sizes(),
                "q_cube and k_cube must be matching 4D tensors [BH, num_cubes, cube_size, 128]");
    TORCH_CHECK(q_cube.scalar_type() == torch::kBFloat16 && k_cube.scalar_type() == torch::kBFloat16,
                "q_cube and k_cube must be bfloat16");
    TORCH_CHECK(q_cube.size(3) == 128, "fused_pool_quant_qk_pair requires head_dim == 128");
    const c10::cuda::CUDAGuard device_guard(q_cube.device());
    check_sm120_device();
    q_cube = q_cube.contiguous();
    k_cube = k_cube.contiguous();
    int bh = q_cube.size(0), num_cubes = q_cube.size(1), cube_size = q_cube.size(2);
    auto u8_opts = q_cube.options().dtype(torch::kUInt8);
    auto q_fp4  = torch::empty({bh, num_cubes, cube_size, 64}, u8_opts);
    auto q_sf   = torch::empty({bh, num_cubes, cube_size, 8},  u8_opts);
    auto q_pool = torch::empty({bh, num_cubes, 128}, q_cube.options());
    auto k_fp4  = torch::empty({bh, num_cubes, cube_size, 64}, u8_opts);
    auto k_sf   = torch::empty({bh, num_cubes, cube_size, 8},  u8_opts);
    auto k_pool = torch::empty({bh, num_cubes, 128}, k_cube.options());

    dim3 grid(num_cubes, bh, 2);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    fused_pool_quant_qk_pair_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_cube.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(k_cube.data_ptr<at::BFloat16>()),
        q_fp4.data_ptr<uint8_t>(), q_sf.data_ptr<uint8_t>(),
        reinterpret_cast<__nv_bfloat16*>(q_pool.data_ptr<at::BFloat16>()),
        k_fp4.data_ptr<uint8_t>(), k_sf.data_ptr<uint8_t>(),
        reinterpret_cast<__nv_bfloat16*>(k_pool.data_ptr<at::BFloat16>()),
        num_cubes, cube_size
    );
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "CUDA error: ", cudaGetErrorString(err));
    return {q_fp4, q_sf, q_pool, k_fp4, k_sf, k_pool};
}

std::vector<torch::Tensor> quant_transpose_v_nvfp4(torch::Tensor v_cube) {
    TORCH_CHECK(v_cube.is_cuda(), "v_cube must be a CUDA tensor");
    TORCH_CHECK(v_cube.dim() == 4 && v_cube.size(3) == 128,
                "v_cube must be 4D [BH, num_cubes, cube_size, 128]");
    TORCH_CHECK(v_cube.scalar_type() == torch::kBFloat16, "v_cube must be bfloat16");
    TORCH_CHECK(v_cube.size(2) > 0 && (v_cube.size(2) % 64) == 0,
                "v_cube cube_size must be a positive multiple of 64");
    const c10::cuda::CUDAGuard device_guard(v_cube.device());
    check_sm120_device();
    v_cube = v_cube.contiguous();
    int bh = v_cube.size(0), num_cubes = v_cube.size(1), cube_size = v_cube.size(2);
    int chunks_per_cube = cube_size / 64;
    auto u8_opts = v_cube.options().dtype(torch::kUInt8);
    auto v_fp4 = torch::empty({bh, num_cubes, chunks_per_cube, 128, 32}, u8_opts);
    auto v_sf  = torch::empty({bh, num_cubes, chunks_per_cube, 128, 4},  u8_opts);

    dim3 grid(num_cubes * chunks_per_cube, bh);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    quant_transpose_v_nvfp4_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(v_cube.data_ptr<at::BFloat16>()),
        v_fp4.data_ptr<uint8_t>(), v_sf.data_ptr<uint8_t>(),
        num_cubes, chunks_per_cube
    );
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "CUDA error: ", cudaGetErrorString(err));
    return {v_fp4, v_sf};
}

torch::Tensor vsqa_fine_nvfp4_variant(
    torch::Tensor q_fp4, torch::Tensor q_sf,
    torch::Tensor k_fp4, torch::Tensor k_sf,
    torch::Tensor v_fp4, torch::Tensor v_sf,
    torch::Tensor topk_idx,
    double sm_scale,
    int variant
) {
    TORCH_CHECK(q_fp4.is_cuda() && q_sf.is_cuda() && k_fp4.is_cuda() && k_sf.is_cuda() &&
                v_fp4.is_cuda() && v_sf.is_cuda() && topk_idx.is_cuda(),
                "All inputs to vsqa_fine_nvfp4_variant must be CUDA tensors");
    const c10::cuda::CUDAGuard device_guard(q_fp4.device());
    check_sm120_device();
    int bh = q_fp4.size(0), num_cubes = q_fp4.size(1), cube_size = q_fp4.size(2);
    int topk = topk_idx.size(2);
    auto out = torch::empty({bh, num_cubes, cube_size, 128}, q_fp4.options().dtype(torch::kBFloat16));
    auto o_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    float sc = static_cast<float>(sm_scale);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    if (variant == 0) {
        // v5A: BM=128, 4w, 2 CTA/SM, 3-stage 1-barrier, LOG2_6 fused
        dim3 grid(num_cubes * (cube_size / 128), bh);
        vsqa_v5_2q_1bar_kernel<4, 3, 2><<<grid, 128, 0, stream>>>(
            q_fp4.data_ptr<uint8_t>(), q_sf.data_ptr<uint8_t>(),
            k_fp4.data_ptr<uint8_t>(), k_sf.data_ptr<uint8_t>(),
            v_fp4.data_ptr<uint8_t>(), v_sf.data_ptr<uint8_t>(),
            topk_idx.data_ptr<int32_t>(), o_ptr, num_cubes, cube_size, topk, sc
        );
    } else if (variant == 1) {
        // v5B: BM=128, 4w, 2 CTA/SM, 4-stage 1-barrier (48KB SMEM), LOG2_6 fused
        dim3 grid(num_cubes * (cube_size / 128), bh);
        vsqa_v5_2q_1bar_kernel<4, 4, 2><<<grid, 128, 0, stream>>>(
            q_fp4.data_ptr<uint8_t>(), q_sf.data_ptr<uint8_t>(),
            k_fp4.data_ptr<uint8_t>(), k_sf.data_ptr<uint8_t>(),
            v_fp4.data_ptr<uint8_t>(), v_sf.data_ptr<uint8_t>(),
            topk_idx.data_ptr<int32_t>(), o_ptr, num_cubes, cube_size, topk, sc
        );
    } else if (variant == 2) {
        // v5C: BM=256 (1 CTA/cube for 720p!), 8w, 1 CTA/SM, 3-stage 1-barrier, LOG2_6 fused
        int qb = (cube_size >= 256) ? (cube_size / 256) : 1;
        dim3 grid(num_cubes * qb, bh);
        vsqa_v5_2q_1bar_kernel<8, 3, 1><<<grid, 256, 0, stream>>>(
            q_fp4.data_ptr<uint8_t>(), q_sf.data_ptr<uint8_t>(),
            k_fp4.data_ptr<uint8_t>(), k_sf.data_ptr<uint8_t>(),
            v_fp4.data_ptr<uint8_t>(), v_sf.data_ptr<uint8_t>(),
            topk_idx.data_ptr<int32_t>(), o_ptr, num_cubes, cube_size, topk, sc
        );
    } else {
        // v5D: BM=256 (1 CTA/cube for 720p!), 8w, 1 CTA/SM, 4-stage 1-barrier (48KB SMEM), LOG2_6 fused
        int qb = (cube_size >= 256) ? (cube_size / 256) : 1;
        dim3 grid(num_cubes * qb, bh);
        vsqa_v5_2q_1bar_kernel<8, 4, 1><<<grid, 256, 0, stream>>>(
            q_fp4.data_ptr<uint8_t>(), q_sf.data_ptr<uint8_t>(),
            k_fp4.data_ptr<uint8_t>(), k_sf.data_ptr<uint8_t>(),
            v_fp4.data_ptr<uint8_t>(), v_sf.data_ptr<uint8_t>(),
            topk_idx.data_ptr<int32_t>(), o_ptr, num_cubes, cube_size, topk, sc
        );
    }
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "CUDA error: ", cudaGetErrorString(err));
    return out;
}

torch::Tensor vsqa_v6_sla_128x64(
    torch::Tensor q_fp4,   // [BH, num_q128, 128, 64] or [BH, N, 64]
    torch::Tensor q_sf,    // [BH, num_q128, 128, 8]  or [BH, N, 8]
    torch::Tensor k_fp4,   // [BH, num_k64, 64, 64]   or [BH, N, 64]
    torch::Tensor k_sf,    // [BH, num_k64, 64, 8]    or [BH, N, 8]
    torch::Tensor v_fp4,   // [BH, num_k64, 128, 32]
    torch::Tensor v_sf,    // [BH, num_k64, 128, 4]
    c10::optional<torch::Tensor> v_mean_opt, // [BH, 128] bf16 optional
    torch::Tensor topk_idx,// [BH, num_q128, topk_k64] int32
    double sm_scale
) {
    TORCH_CHECK(q_fp4.is_cuda(), "q_fp4 must be a CUDA tensor");
    const c10::cuda::CUDAGuard device_guard(q_fp4.device());
    check_sm120_device();
    int bh = topk_idx.size(0);
    int num_q128 = topk_idx.size(1);
    int topk_k64 = topk_idx.size(2);
    int num_k64 = v_fp4.size(1);
    auto out = torch::empty({bh, num_q128, 128, 128}, q_fp4.options().dtype(torch::kBFloat16));
    const __nv_bfloat16* vm_ptr = v_mean_opt.has_value()
        ? reinterpret_cast<const __nv_bfloat16*>(v_mean_opt.value().data_ptr<at::BFloat16>())
        : nullptr;

    dim3 grid(num_q128, bh);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    vsqa_v6_sla_128x64_kernel<3, false><<<grid, 128, 0, stream>>>(
        q_fp4.data_ptr<uint8_t>(), q_sf.data_ptr<uint8_t>(),
        k_fp4.data_ptr<uint8_t>(), k_sf.data_ptr<uint8_t>(),
        v_fp4.data_ptr<uint8_t>(), v_sf.data_ptr<uint8_t>(),
        vm_ptr,
        topk_idx.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        nullptr, nullptr,
        bh, num_q128, num_k64, topk_k64, static_cast<float>(sm_scale), 1.0f
    );
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "CUDA error: ", cudaGetErrorString(err));
    return out;
}

std::vector<torch::Tensor> vsqa_v7_sla_128x64_quant_nvfp4_variant(
    torch::Tensor q_fp4,
    torch::Tensor q_sf,
    torch::Tensor k_fp4,
    torch::Tensor k_sf,
    torch::Tensor v_fp4,
    torch::Tensor v_sf,
    c10::optional<torch::Tensor> v_mean_opt,
    torch::Tensor topk_idx,
    double sm_scale,
    double input_global_scale,
    int variant
) {
    TORCH_CHECK(q_fp4.is_cuda(), "q_fp4 must be a CUDA tensor");
    const c10::cuda::CUDAGuard device_guard(q_fp4.device());
    check_sm120_device();
    int bh = topk_idx.size(0);
    int num_q128 = topk_idx.size(1);
    int topk_k64 = topk_idx.size(2);
    int num_k64 = v_fp4.size(1);
    int N = num_q128 * 128;
    int K_sf = bh * 8;
    auto o_fp4 = torch::empty({N, bh * 64}, q_fp4.options().dtype(torch::kUInt8));
    auto o_sf  = torch::empty({N, K_sf}, q_fp4.options().dtype(torch::kFloat8_e4m3fn));
    const __nv_bfloat16* vm_ptr = v_mean_opt.has_value()
        ? reinterpret_cast<const __nv_bfloat16*>(v_mean_opt.value().data_ptr<at::BFloat16>())
        : nullptr;

    dim3 grid(num_q128, bh);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const uint8_t* qp = q_fp4.data_ptr<uint8_t>();
    const uint8_t* qsf = q_sf.data_ptr<uint8_t>();
    const uint8_t* kp = k_fp4.data_ptr<uint8_t>();
    const uint8_t* ksf = k_sf.data_ptr<uint8_t>();
    const uint8_t* vp = v_fp4.data_ptr<uint8_t>();
    const uint8_t* vsf = v_sf.data_ptr<uint8_t>();
    const int32_t* tki = topk_idx.data_ptr<int32_t>();
    uint8_t* op = o_fp4.data_ptr<uint8_t>();
    uint8_t* osf = reinterpret_cast<uint8_t*>(o_sf.data_ptr());
    float sc = static_cast<float>(sm_scale);
    float igs = static_cast<float>(input_global_scale);

    if (variant == 0) {
        vsqa_v6_sla_128x64_kernel<3, true, 16><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki, nullptr, op, osf, bh, num_q128, num_k64, topk_k64, sc, igs);
    } else if (variant == 1) {
        vsqa_v6_sla_128x64_kernel<4, true, 16><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki, nullptr, op, osf, bh, num_q128, num_k64, topk_k64, sc, igs);
    } else if (variant == 2) {
        vsqa_v7_8w1q_sla_128x64_kernel<3, 16, 2><<<grid, 256, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki, op, osf, bh, num_q128, num_k64, topk_k64, sc, igs);
    } else if (variant == 3) {
        vsqa_v6_sla_128x64_kernel<3, true, 32><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki, nullptr, op, osf, bh, num_q128, num_k64, topk_k64, sc, igs);
    } else if (variant == 4) {
        vsqa_v7_8w1q_sla_128x64_kernel<3, 32, 2><<<grid, 256, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki, op, osf, bh, num_q128, num_k64, topk_k64, sc, igs);
    } else if (variant == 5) {
        vsqa_v6_sla_128x64_kernel<3, true, 64><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki, nullptr, op, osf, bh, num_q128, num_k64, topk_k64, sc, igs);
    } else if (variant == 6) {
        vsqa_v7_8w1q_sla_128x64_kernel<3, 64, 2><<<grid, 256, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki, op, osf, bh, num_q128, num_k64, topk_k64, sc, igs);
    } else {
        vsqa_v6_sla_128x64_kernel<4, true, 64><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki, nullptr, op, osf, bh, num_q128, num_k64, topk_k64, sc, igs);
    }
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "CUDA error: ", cudaGetErrorString(err));
    return {o_fp4.view(torch::kFloat4_e2m1fn_x2), o_sf};
}

std::vector<torch::Tensor> vsqa_v6_sla_128x64_quant_nvfp4(
    torch::Tensor q_fp4,
    torch::Tensor q_sf,
    torch::Tensor k_fp4,
    torch::Tensor k_sf,
    torch::Tensor v_fp4,
    torch::Tensor v_sf,
    c10::optional<torch::Tensor> v_mean_opt,
    torch::Tensor topk_idx,
    double sm_scale,
    double input_global_scale
) {
    return vsqa_v7_sla_128x64_quant_nvfp4_variant(
        q_fp4, q_sf, k_fp4, k_sf, v_fp4, v_sf, v_mean_opt, topk_idx, sm_scale, input_global_scale, 5
    );
}

// ============================================================================
// 10. UNIVERSAL BLACKWELL NVFP4 ATTENTION (Track B Tier 1/2):
//     - HEAD_DIM in {64, 128} (Wan, HunyuanVideo, FLUX, CogVideoX, LTX, LLMs)
//     - Causal (is_causal=true with reverse-CTA load balancing & zero-overhead
//       interior blocks) AND Bidirectional (is_causal=false)
//     - Native GQA / MQA (H_q % H_kv == 0, zero KV duplication in HBM!)
//     - Arbitrary seqlen_q, seqlen_k (exact boundary masking, no N%128 limit!)
//     - Dense (topk_idx=None -> zero index HBM reads!) AND Block-Sparse
//     - Exact O(H_kv * D) Smooth-K + register-fused Smooth-V epilogue!
// ============================================================================
template <int D_HEAD>
__global__ void quant_x_universal_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ X,        // [BH, N, D_HEAD]
    const __nv_bfloat16* __restrict__ X_mean,   // [BH, D_HEAD] nullable
    uint8_t* __restrict__ X_fp4,                // [BH, num_blks, BLK_N, D_HEAD/2]
    uint8_t* __restrict__ X_sf,                 // [BH, num_blks, BLK_N, D_HEAD/16]
    int N,
    int num_blks,
    int blk_n
) {
    constexpr int NUM_BLK16 = D_HEAD / 16; // 4 (d=64) or 8 (d=128)
    constexpr int TOK_PER_ITER = 32;
    const int blk_id = blockIdx.x;
    const int bh     = blockIdx.y;
    const int tid    = threadIdx.x; // 0 .. NUM_BLK16*32 - 1

    const int tok_in_grp = tid / NUM_BLK16;
    const int blk16      = tid % NUM_BLK16;

    const int64_t x_bh_base   = static_cast<int64_t>(bh) * N * D_HEAD;
    const int64_t fp4_base    = (static_cast<int64_t>(bh) * num_blks + blk_id) * blk_n * (D_HEAD / 2);
    const int64_t sf_base     = (static_cast<int64_t>(bh) * num_blks + blk_id) * blk_n * NUM_BLK16;

    float mean_vals[16];
    if (X_mean != nullptr) {
        const uint4* mp = reinterpret_cast<const uint4*>(X_mean + static_cast<int64_t>(bh) * D_HEAD + blk16 * 16);
        uint4 mlo = mp[0], mhi = mp[1];
        const __nv_bfloat162* m2l = reinterpret_cast<const __nv_bfloat162*>(&mlo);
        const __nv_bfloat162* m2h = reinterpret_cast<const __nv_bfloat162*>(&mhi);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f0 = __bfloat1622float2(m2l[i]);
            float2 f1 = __bfloat1622float2(m2h[i]);
            mean_vals[2 * i] = f0.x;     mean_vals[2 * i + 1] = f0.y;
            mean_vals[8 + 2 * i] = f1.x; mean_vals[8 + 2 * i + 1] = f1.y;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) mean_vals[i] = 0.0f;
    }

    for (int tok = tok_in_grp; tok < blk_n; tok += TOK_PER_ITER) {
        int g_tok = blk_id * blk_n + tok;
        if (g_tok >= N) {
            *reinterpret_cast<uint2*>(X_fp4 + fp4_base + tok * (D_HEAD / 2) + blk16 * 8) = make_uint2(0u, 0u);
            X_sf[sf_base + tok * NUM_BLK16 + blk16] = 0u;
            continue;
        }
        const uint4* xp = reinterpret_cast<const uint4*>(X + x_bh_base + static_cast<int64_t>(g_tok) * D_HEAD + blk16 * 16);
        uint4 vlo = xp[0], vhi = xp[1];
        const __nv_bfloat162* b2l = reinterpret_cast<const __nv_bfloat162*>(&vlo);
        const __nv_bfloat162* b2h = reinterpret_cast<const __nv_bfloat162*>(&vhi);

        float vals[16];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f0 = __bfloat1622float2(b2l[i]);
            float2 f1 = __bfloat1622float2(b2h[i]);
            vals[2 * i]         = f0.x - mean_vals[2 * i];
            vals[2 * i + 1]     = f0.y - mean_vals[2 * i + 1];
            vals[8 + 2 * i]     = f1.x - mean_vals[8 + 2 * i];
            vals[8 + 2 * i + 1] = f1.y - mean_vals[8 + 2 * i + 1];
            amax = fmaxf(amax, fmaxf(fabsf(vals[2 * i]), fabsf(vals[2 * i + 1])));
            amax = fmaxf(amax, fmaxf(fabsf(vals[8 + 2 * i]), fabsf(vals[8 + 2 * i + 1])));
        }
        uint8_t sf_b = f32_to_ue4m3(amax * (1.0f / 6.0f));
        float eff = ue4m3_to_f32(sf_b);
        float inv_s = (eff > 1e-12f) ? __frcp_rn(eff) : 0.0f;
        uint32_t p0 = pack8_e2m1(
            vals[0] * inv_s, vals[1] * inv_s, vals[2] * inv_s, vals[3] * inv_s,
            vals[4] * inv_s, vals[5] * inv_s, vals[6] * inv_s, vals[7] * inv_s
        );
        uint32_t p1 = pack8_e2m1(
            vals[8] * inv_s,  vals[9] * inv_s,  vals[10] * inv_s, vals[11] * inv_s,
            vals[12] * inv_s, vals[13] * inv_s, vals[14] * inv_s, vals[15] * inv_s
        );
        *reinterpret_cast<uint2*>(X_fp4 + fp4_base + tok * (D_HEAD / 2) + blk16 * 8) = make_uint2(p0, p1);
        X_sf[sf_base + tok * NUM_BLK16 + blk16] = sf_b;
    }
}

template <int D_HEAD>
__global__ void quant_v_transpose_universal_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ V,        // [BH, N_k, D_HEAD]
    const __nv_bfloat16* __restrict__ V_mean,   // [BH, D_HEAD] nullable
    uint8_t* __restrict__ V_fp4,                // [BH, num_k64, D_HEAD, 32]
    uint8_t* __restrict__ V_sf,                 // [BH, num_k64, D_HEAD, 4]
    int N_k,
    int num_k64
) {
    const int k_blk = blockIdx.x;
    const int bh    = blockIdx.y;
    const int tid   = threadIdx.x; // 0 .. D_HEAD - 1

    __shared__ __nv_bfloat16 smem_v[64][D_HEAD + 8];
    const int64_t v_bh_base = static_cast<int64_t>(bh) * N_k * D_HEAD;
    constexpr int VECS_PER_ROW = D_HEAD / 8; // 8 (d=64) or 16 (d=128)
    constexpr int ROWS_PER_STEP = D_HEAD / VECS_PER_ROW; // 8

    const int row_local = tid / VECS_PER_ROW;
    const int vec_col   = tid % VECS_PER_ROW;
    #pragma unroll
    for (int r0 = 0; r0 < 64; r0 += ROWS_PER_STEP) {
        int r = r0 + row_local;
        int g_tok = k_blk * 64 + r;
        uint4 v_vec = make_uint4(0u, 0u, 0u, 0u);
        if (g_tok < N_k) {
            v_vec = reinterpret_cast<const uint4*>(V + v_bh_base + static_cast<int64_t>(g_tok) * D_HEAD)[vec_col];
        }
        *reinterpret_cast<uint4*>(&smem_v[r][vec_col * 8]) = v_vec;
    }
    __syncthreads();

    const int d = tid;
    float vm = (V_mean != nullptr) ? __bfloat162float(V_mean[static_cast<int64_t>(bh) * D_HEAD + d]) : 0.0f;
    const int64_t out_chunk = static_cast<int64_t>(bh) * num_k64 + k_blk;
    uint32_t* v_fp4_out = reinterpret_cast<uint32_t*>(V_fp4 + (out_chunk * D_HEAD + d) * 32);
    uint8_t*  v_sf_out  = V_sf + (out_chunk * D_HEAD + d) * 4;

    uint32_t sf_packed = 0u;
    #pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
        float vals[16];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int g_tok = k_blk * 64 + kb * 16 + i;
            float fv = (g_tok < N_k) ? (__bfloat162float(smem_v[kb * 16 + i][d]) - vm) : 0.0f;
            vals[i] = fv;
            amax = fmaxf(amax, fabsf(fv));
        }
        uint8_t sf_b = f32_to_ue4m3(amax * (1.0f / 6.0f));
        sf_packed |= (static_cast<uint32_t>(sf_b) << (kb * 8));
        float eff = ue4m3_to_f32(sf_b);
        float inv_s = (eff > 1e-12f) ? __frcp_rn(eff) : 0.0f;
        v_fp4_out[kb * 2] = pack8_e2m1(
            vals[0] * inv_s, vals[1] * inv_s, vals[2] * inv_s, vals[3] * inv_s,
            vals[4] * inv_s, vals[5] * inv_s, vals[6] * inv_s, vals[7] * inv_s
        );
        v_fp4_out[kb * 2 + 1] = pack8_e2m1(
            vals[8] * inv_s,  vals[9] * inv_s,  vals[10] * inv_s, vals[11] * inv_s,
            vals[12] * inv_s, vals[13] * inv_s, vals[14] * inv_s, vals[15] * inv_s
        );
    }
    *reinterpret_cast<uint32_t*>(v_sf_out) = sf_packed;
}

template <int D_HEAD>
struct alignas(16) KVStageUniv {
    static constexpr int K_STRIDE = (D_HEAD == 128) ? 80 : 48;
    static constexpr int V_STRIDE = 48;
    static constexpr int K_SF_W   = D_HEAD / 16;
    uint8_t k_fp4[64 * K_STRIDE];
    uint8_t v_fp4[D_HEAD * V_STRIDE];
    uint8_t k_sf[64 * K_SF_W];
    uint8_t v_sf[D_HEAD * 4];
};

template <int D_HEAD>
__device__ __forceinline__ void load_kv_stage_async_univ(
    KVStageUniv<D_HEAD>& dst,
    const uint8_t* __restrict__ K_fp4_chunk,
    const uint8_t* __restrict__ K_sf_chunk,
    const uint8_t* __restrict__ V_fp4_chunk,
    const uint8_t* __restrict__ V_sf_chunk,
    int tid
) {
    constexpr int K_STRIDE = KVStageUniv<D_HEAD>::K_STRIDE;
    constexpr int V_STRIDE = KVStageUniv<D_HEAD>::V_STRIDE;
    if constexpr (D_HEAD == 128) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int idx = tid + p * 128;
            int k_row = idx >> 2;
            int k_col = (idx & 3) << 4;
            cp_async_cg_16(dst.k_fp4 + k_row * K_STRIDE + k_col, K_fp4_chunk + k_row * 64 + k_col);
            int v_row = idx >> 1;
            int v_col = (idx & 1) << 4;
            cp_async_cg_16(dst.v_fp4 + v_row * V_STRIDE + v_col, V_fp4_chunk + v_row * 32 + v_col);
        }
        if (tid < 32) {
            cp_async_cg_16(dst.k_sf + tid * 16, K_sf_chunk + tid * 16);
        } else if (tid < 64) {
            int t = tid - 32;
            cp_async_cg_16(dst.v_sf + t * 16, V_sf_chunk + t * 16);
        }
    } else {
        // D_HEAD == 64: 128x 16B loads for K, 128x 16B loads for V, 16x for K_sf, 16x for V_sf
        int k_row = tid >> 1;
        int k_col = (tid & 1) << 4;
        cp_async_cg_16(dst.k_fp4 + k_row * K_STRIDE + k_col, K_fp4_chunk + k_row * 32 + k_col);
        cp_async_cg_16(dst.v_fp4 + k_row * V_STRIDE + k_col, V_fp4_chunk + k_row * 32 + k_col);
        if (tid < 16) {
            cp_async_cg_16(dst.k_sf + tid * 16, K_sf_chunk + tid * 16);
        } else if (tid < 32) {
            int t = tid - 16;
            cp_async_cg_16(dst.v_sf + t * 16, V_sf_chunk + t * 16);
        }
    }
    cp_async_commit();
}

template <int D_TILES, int P_SCALE_MODE>
__device__ __forceinline__ void vsqa_univ_softmax_pack(
    const float s_t[8][4],
    float o_t[D_TILES][4],
    float& m0, float& m1,
    float& l0, float& l1,
    uint32_t& pa0, uint32_t& pa1, uint32_t& pa2, uint32_t& pa3,
    uint32_t& sfa,
    float sm_scale_log2,
    int t4,
    int base_lane,
    uint32_t perm_sel_lo
) {
    constexpr float MASK_THRESH = -5e8f;
    if constexpr (P_SCALE_MODE == 16) {
        float mb0[4], mb1[4];
        float mt0 = -1e9f, mt1 = -1e9f;
        #pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            int n0 = kb * 2, n1 = n0 + 1;
            float r0 = fmaxf(fmaxf(s_t[n0][0], s_t[n0][1]), fmaxf(s_t[n1][0], s_t[n1][1]));
            float r1 = fmaxf(fmaxf(s_t[n0][2], s_t[n0][3]), fmaxf(s_t[n1][2], s_t[n1][3]));
            mb0[kb] = quad_max(r0);
            mb1[kb] = quad_max(r1);
            mt0 = fmaxf(mt0, mb0[kb]);
            mt1 = fmaxf(mt1, mb1[kb]);
        }
        bool u0 = (mt0 > m0) && (mt0 > MASK_THRESH);
        bool u1 = (mt1 > m1) && (mt1 > MASK_THRESH);
        if (__any_sync(0xffffffffu, u0 | u1)) {
            float mn0 = u0 ? mt0 : m0, mn1 = u1 ? mt1 : m1;
            float al0 = (u0 && m0 > MASK_THRESH) ? fast_ex2((m0 - mn0) * sm_scale_log2) : (u0 ? 0.0f : 1.0f);
            float al1 = (u1 && m1 > MASK_THRESH) ? fast_ex2((m1 - mn1) * sm_scale_log2) : (u1 ? 0.0f : 1.0f);
            m0 = mn0; m1 = mn1; l0 *= al0; l1 *= al1;
            #pragma unroll
            for (int i = 0; i < D_TILES; ++i) {
                o_t[i][0] *= al0; o_t[i][1] *= al0;
                o_t[i][2] *= al1; o_t[i][3] *= al1;
            }
        }
        uint8_t p0b[8], p1b[8];
        uint32_t sf0_packed = 0u, sf1_packed = 0u;
        float l0_loc = 0.0f, l1_loc = 0.0f;
        #pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            int n0 = kb * 2, n1 = n0 + 1;
            bool vld0 = (mb0[kb] > MASK_THRESH);
            bool vld1 = (mb1[kb] > MASK_THRESH);
            float nb0 = vld0 ? __fmaf_rn(-mb0[kb], sm_scale_log2, LOG2_6) : -1e9f;
            float nb1 = vld1 ? __fmaf_rn(-mb1[kb], sm_scale_log2, LOG2_6) : -1e9f;
            float v00 = fast_ex2(__fmaf_rn(s_t[n0][0], sm_scale_log2, nb0));
            float v01 = fast_ex2(__fmaf_rn(s_t[n0][1], sm_scale_log2, nb0));
            float v02 = fast_ex2(__fmaf_rn(s_t[n1][0], sm_scale_log2, nb0));
            float v03 = fast_ex2(__fmaf_rn(s_t[n1][1], sm_scale_log2, nb0));
            float v10 = fast_ex2(__fmaf_rn(s_t[n0][2], sm_scale_log2, nb1));
            float v11 = fast_ex2(__fmaf_rn(s_t[n0][3], sm_scale_log2, nb1));
            float v12 = fast_ex2(__fmaf_rn(s_t[n1][2], sm_scale_log2, nb1));
            float v13 = fast_ex2(__fmaf_rn(s_t[n1][3], sm_scale_log2, nb1));
            float pm0_d6 = vld0 ? fast_ex2(__fmaf_rn(mb0[kb] - m0, sm_scale_log2, -LOG2_6)) : 0.0f;
            float pm1_d6 = vld1 ? fast_ex2(__fmaf_rn(mb1[kb] - m1, sm_scale_log2, -LOG2_6)) : 0.0f;
            l0_loc += pm0_d6 * (v00 + v01 + v02 + v03);
            l1_loc += pm1_d6 * (v10 + v11 + v12 + v13);
            p0b[n0] = f32x2_to_e2m1x2(v00, v01);
            p0b[n1] = f32x2_to_e2m1x2(v02, v03);
            p1b[n0] = f32x2_to_e2m1x2(v10, v11);
            p1b[n1] = f32x2_to_e2m1x2(v12, v13);
            uint16_t sf01 = f32x2_to_ue4m3x2(pm0_d6 * P_SCALE_BOOST, pm1_d6 * P_SCALE_BOOST);
            sf0_packed |= (static_cast<uint32_t>(sf01 & 0xFFu) << (kb * 8));
            sf1_packed |= (static_cast<uint32_t>((sf01 >> 8) & 0xFFu) << (kb * 8));
        }
        l0 += quad_sum(l0_loc);
        l1 += quad_sum(l1_loc);
        sfa = (t4 == 0) ? sf0_packed : ((t4 == 1) ? sf1_packed : 0u);
        pa0 = transpose_quad_4bytes(p0b[0], p0b[1], p0b[2], p0b[3], base_lane, perm_sel_lo);
        pa1 = transpose_quad_4bytes(p1b[0], p1b[1], p1b[2], p1b[3], base_lane, perm_sel_lo);
        pa2 = transpose_quad_4bytes(p0b[4], p0b[5], p0b[6], p0b[7], base_lane, perm_sel_lo);
        pa3 = transpose_quad_4bytes(p1b[4], p1b[5], p1b[6], p1b[7], base_lane, perm_sel_lo);
    } else {
        // P_SCALE_MODE == 64 (branchless ex2 via -1e9f masked bias!)
        float mt0 = -1e9f, mt1 = -1e9f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            mt0 = fmaxf(mt0, fmaxf(s_t[nt][0], s_t[nt][1]));
            mt1 = fmaxf(mt1, fmaxf(s_t[nt][2], s_t[nt][3]));
        }
        mt0 = quad_max(mt0);
        mt1 = quad_max(mt1);
        bool u0 = (mt0 > m0) && (mt0 > MASK_THRESH);
        bool u1 = (mt1 > m1) && (mt1 > MASK_THRESH);
        if (__any_sync(0xffffffffu, u0 | u1)) {
            float mn0 = u0 ? mt0 : m0, mn1 = u1 ? mt1 : m1;
            float al0 = (u0 && m0 > MASK_THRESH) ? fast_ex2((m0 - mn0) * sm_scale_log2) : (u0 ? 0.0f : 1.0f);
            float al1 = (u1 && m1 > MASK_THRESH) ? fast_ex2((m1 - mn1) * sm_scale_log2) : (u1 ? 0.0f : 1.0f);
            m0 = mn0; m1 = mn1; l0 *= al0; l1 *= al1;
            #pragma unroll
            for (int i = 0; i < D_TILES; ++i) {
                o_t[i][0] *= al0; o_t[i][1] *= al0;
                o_t[i][2] *= al1; o_t[i][3] *= al1;
            }
        }
        bool valid0 = (mt0 > MASK_THRESH);
        bool valid1 = (mt1 > MASK_THRESH);
        float nb0 = valid0 ? __fmaf_rn(-mt0, sm_scale_log2, LOG2_6) : -1e9f;
        float nb1 = valid1 ? __fmaf_rn(-mt1, sm_scale_log2, LOG2_6) : -1e9f;
        uint8_t p0b[8], p1b[8];
        float sum0 = 0.0f, sum1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float v00 = fast_ex2(__fmaf_rn(s_t[nt][0], sm_scale_log2, nb0));
            float v01 = fast_ex2(__fmaf_rn(s_t[nt][1], sm_scale_log2, nb0));
            float v10 = fast_ex2(__fmaf_rn(s_t[nt][2], sm_scale_log2, nb1));
            float v11 = fast_ex2(__fmaf_rn(s_t[nt][3], sm_scale_log2, nb1));
            sum0 += (v00 + v01); sum1 += (v10 + v11);
            p0b[nt] = f32x2_to_e2m1x2(v00, v01);
            p1b[nt] = f32x2_to_e2m1x2(v10, v11);
        }
        float pm0_d6 = valid0 ? fast_ex2(__fmaf_rn(mt0 - m0, sm_scale_log2, -LOG2_6)) : 0.0f;
        float pm1_d6 = valid1 ? fast_ex2(__fmaf_rn(mt1 - m1, sm_scale_log2, -LOG2_6)) : 0.0f;
        l0 += pm0_d6 * quad_sum(sum0);
        l1 += pm1_d6 * quad_sum(sum1);
        uint16_t sf01 = f32x2_to_ue4m3x2(pm0_d6 * P_SCALE_BOOST, pm1_d6 * P_SCALE_BOOST);
        sfa = (t4 == 0) ? ((sf01 & 0xFFu) * 0x01010101u)
                        : ((t4 == 1) ? (((sf01 >> 8) & 0xFFu) * 0x01010101u) : 0u);
        pa0 = transpose_quad_4bytes(p0b[0], p0b[1], p0b[2], p0b[3], base_lane, perm_sel_lo);
        pa1 = transpose_quad_4bytes(p1b[0], p1b[1], p1b[2], p1b[3], base_lane, perm_sel_lo);
        pa2 = transpose_quad_4bytes(p0b[4], p0b[5], p0b[6], p0b[7], base_lane, perm_sel_lo);
        pa3 = transpose_quad_4bytes(p1b[4], p1b[5], p1b[6], p1b[7], base_lane, perm_sel_lo);
    }
}

template <int D_HEAD, bool IS_CAUSAL, int P_SCALE_MODE = 16>
__global__ void __launch_bounds__(128, (D_HEAD == 64 ? 3 : 2))
vsqa_universal_nvfp4_kernel(
    const uint8_t* __restrict__ Q_fp4,         // [BH_q, num_q128, 128, D_HEAD/2]
    const uint8_t* __restrict__ Q_sf,          // [BH_q, num_q128, 128, D_HEAD/16]
    const uint8_t* __restrict__ K_fp4,         // [BH_kv, num_k64, 64, D_HEAD/2]
    const uint8_t* __restrict__ K_sf,          // [BH_kv, num_k64, 64, D_HEAD/16]
    const uint8_t* __restrict__ V_fp4,         // [BH_kv, num_k64, D_HEAD, 32]
    const uint8_t* __restrict__ V_sf,          // [BH_kv, num_k64, D_HEAD, 4]
    const __nv_bfloat16* __restrict__ V_mean,  // [BH_kv, D_HEAD] nullable
    const int32_t* __restrict__ topk_idx,      // [BH_q, num_q128, topk_k64] nullable (nullptr => dense!)
    __nv_bfloat16* __restrict__ O_out,         // [BH_q, seqlen_q, D_HEAD]
    int seqlen_q,
    int seqlen_k,
    int num_q128,
    int num_k64,
    int topk_k64,
    int gqa_ratio,
    float sm_scale
) {
    constexpr int NUM_STAGES = 3;
    constexpr int D_TILES    = D_HEAD / 8;
    constexpr int K_ROW_B    = D_HEAD / 2;
    constexpr int K_SF_B     = D_HEAD / 16;
    constexpr int K_STRIDE   = KVStageUniv<D_HEAD>::K_STRIDE;
    constexpr int V_STRIDE   = KVStageUniv<D_HEAD>::V_STRIDE;

    // Reverse CTA scheduling for causal eliminates tail-wave imbalance!
    const int q_blk = IS_CAUSAL ? (num_q128 - 1 - static_cast<int>(blockIdx.x)) : static_cast<int>(blockIdx.x);
    const int bh_q  = blockIdx.y;
    const int bh_kv = bh_q / gqa_ratio;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int groupID = lane >> 2;
    const int t4      = lane & 3;
    const int ldm_mat = lane >> 3;
    const int ldm_row = lane & 7;

    const int qA_tok0 = warp_id * 32 + groupID;
    const int qA_tok1 = qA_tok0 + 8;
    const int qB_tok0 = qA_tok0 + 16;
    const int qB_tok1 = qA_tok0 + 24;
    const int q_start = q_blk * 128;

    const int64_t q_blk_fp4_base = (static_cast<int64_t>(bh_q) * num_q128 + q_blk) * 128 * K_ROW_B;
    const int64_t q_blk_sf_base  = (static_cast<int64_t>(bh_q) * num_q128 + q_blk) * 128 * K_SF_B;

    uint32_t qA0_0, qA1_0, qA2_0, qA3_0, qA0_1 = 0u, qA1_1 = 0u, qA2_1 = 0u, qA3_1 = 0u, qA_sf0 = 0u, qA_sf1 = 0u;
    uint32_t qB0_0, qB1_0, qB2_0, qB3_0, qB0_1 = 0u, qB1_1 = 0u, qB2_1 = 0u, qB3_1 = 0u, qB_sf0 = 0u, qB_sf1 = 0u;

    auto load_q_tile = [&](int tok0, int tok1,
                           uint32_t& a0_0, uint32_t& a1_0, uint32_t& a2_0, uint32_t& a3_0,
                           uint32_t& a0_1, uint32_t& a1_1, uint32_t& a2_1, uint32_t& a3_1,
                           uint32_t& sfa0, uint32_t& sfa1) {
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(Q_fp4 + q_blk_fp4_base + tok0 * K_ROW_B);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(Q_fp4 + q_blk_fp4_base + tok1 * K_ROW_B);
        a0_0 = p0[t4];      a1_0 = p1[t4];
        a2_0 = p0[4 + t4];  a3_0 = p1[4 + t4];
        if constexpr (D_HEAD == 128) {
            a0_1 = p0[8 + t4];  a1_1 = p1[8 + t4];
            a2_1 = p0[12 + t4]; a3_1 = p1[12 + t4];
            if (t4 == 0) {
                const uint32_t* sf = reinterpret_cast<const uint32_t*>(Q_sf + q_blk_sf_base + tok0 * 8);
                sfa0 = sf[0]; sfa1 = sf[1];
            } else if (t4 == 1) {
                const uint32_t* sf = reinterpret_cast<const uint32_t*>(Q_sf + q_blk_sf_base + tok1 * 8);
                sfa0 = sf[0]; sfa1 = sf[1];
            }
        } else {
            if (t4 == 0)      sfa0 = *reinterpret_cast<const uint32_t*>(Q_sf + q_blk_sf_base + tok0 * 4);
            else if (t4 == 1) sfa0 = *reinterpret_cast<const uint32_t*>(Q_sf + q_blk_sf_base + tok1 * 4);
        }
    };
    load_q_tile(qA_tok0, qA_tok1, qA0_0, qA1_0, qA2_0, qA3_0, qA0_1, qA1_1, qA2_1, qA3_1, qA_sf0, qA_sf1);
    load_q_tile(qB_tok0, qB_tok1, qB0_0, qB1_0, qB2_0, qB3_0, qB0_1, qB1_1, qB2_1, qB3_1, qB_sf0, qB_sf1);

    float oA[D_TILES][4], oB[D_TILES][4];
    #pragma unroll
    for (int i = 0; i < D_TILES; ++i) {
        oA[i][0] = oA[i][1] = oA[i][2] = oA[i][3] = 0.0f;
        oB[i][0] = oB[i][1] = oB[i][2] = oB[i][3] = 0.0f;
    }

    float mA0 = -1e9f, mA1 = -1e9f, lA0 = 0.0f, lA1 = 0.0f;
    float mB0 = -1e9f, mB1 = -1e9f, lB0 = 0.0f, lB1 = 0.0f;

    const float sm_scale_log2 = sm_scale * LOG2E;
    const uint32_t perm_sel_lo = static_cast<uint32_t>(t4) | (static_cast<uint32_t>(t4 + 4) << 4);
    const int base_lane = groupID << 2;

    const int32_t* sel_ptr = (topk_idx != nullptr)
        ? (topk_idx + (static_cast<int64_t>(bh_q) * num_q128 + q_blk) * topk_k64)
        : nullptr;
    const int64_t bh_k_base = static_cast<int64_t>(bh_kv) * num_k64;

    const int causal_offset = seqlen_k - seqlen_q;
    int total_steps = 0;
    if (sel_ptr != nullptr) {
        total_steps = topk_k64;
    } else if constexpr (IS_CAUSAL) {
        int max_q = min(seqlen_q - 1, q_start + 127);
        int max_k = min(seqlen_k - 1, max_q + causal_offset);
        total_steps = (max_k >= 0) ? (max_k / 64 + 1) : 0;
    } else {
        total_steps = (seqlen_k + 63) / 64;
    }

    __shared__ KVStageUniv<D_HEAD> stages[NUM_STAGES];
    auto issue_load = [&](int step, int stage_idx) {
        const int raw_id = (sel_ptr != nullptr) ? sel_ptr[step] : step;
        const int k_id = (static_cast<uint32_t>(raw_id) < static_cast<uint32_t>(num_k64)) ? raw_id : 0;
        const int64_t k_base_chunk = bh_k_base + k_id;
        load_kv_stage_async_univ<D_HEAD>(
            stages[stage_idx],
            K_fp4 + k_base_chunk * 64 * K_ROW_B,
            K_sf  + k_base_chunk * 64 * K_SF_B,
            V_fp4 + k_base_chunk * D_HEAD * 32,
            V_sf  + k_base_chunk * D_HEAD * 4,
            tid
        );
    };

    constexpr int PRELOAD_CNT = NUM_STAGES - 1;
    int preload = (total_steps < PRELOAD_CNT) ? total_steps : PRELOAD_CNT;
    for (int s = 0; s < preload; ++s) issue_load(s, s);

    for (int step = 0; step < total_steps; ++step) {
        const int cur = step % NUM_STAGES;
        const int next_load_step = step + PRELOAD_CNT;

        int inflight_after_cur = (total_steps - 1 - step);
        if (inflight_after_cur >= (PRELOAD_CNT - 1)) cp_async_wait<PRELOAD_CNT - 1>();
        else if (inflight_after_cur == 1)            cp_async_wait<1>();
        else                                         cp_async_wait<0>();
        __syncthreads();

        if (next_load_step < total_steps) {
            issue_load(next_load_step, next_load_step % NUM_STAGES);
        }

        const KVStageUniv<D_HEAD>& st = stages[cur];
        const uint32_t* k_sf32 = reinterpret_cast<const uint32_t*>(st.k_sf);
        const uint32_t* v_sf32 = reinterpret_cast<const uint32_t*>(st.v_sf);

        // 1. QK^T (A & B)
        float sA[8][4], sB[8][4];
        if constexpr (D_HEAD == 128) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
                const uint8_t* k_ptr = st.k_fp4 + (nt * 8 + ldm_row) * K_STRIDE + ldm_mat * 16;
                uint32_t kb0_0, kb1_0, kb0_1, kb1_1;
                ldmatrix_x4(kb0_0, kb1_0, kb0_1, kb1_1, k_ptr);
                int k_row = nt * 8 + groupID;
                uint32_t k_sfb0 = (t4 == 0) ? k_sf32[k_row * 2 + 0] : 0u;
                uint32_t k_sfb1 = (t4 == 0) ? k_sf32[k_row * 2 + 1] : 0u;
                mma_m16n8k64_nvfp4(a0, a1, a2, a3, qA0_0, qA1_0, qA2_0, qA3_0, kb0_0, kb1_0, qA_sf0, k_sfb0);
                mma_m16n8k64_nvfp4(b0, b1, b2, b3, qB0_0, qB1_0, qB2_0, qB3_0, kb0_0, kb1_0, qB_sf0, k_sfb0);
                mma_m16n8k64_nvfp4(a0, a1, a2, a3, qA0_1, qA1_1, qA2_1, qA3_1, kb0_1, kb1_1, qA_sf1, k_sfb1);
                mma_m16n8k64_nvfp4(b0, b1, b2, b3, qB0_1, qB1_1, qB2_1, qB3_1, kb0_1, kb1_1, qB_sf1, k_sfb1);
                sA[nt][0] = a0; sA[nt][1] = a1; sA[nt][2] = a2; sA[nt][3] = a3;
                sB[nt][0] = b0; sB[nt][1] = b1; sB[nt][2] = b2; sB[nt][3] = b3;
            }
        } else {
            // D_HEAD == 64: 1 ldmatrix.x4 loads 2 nt tiles (16 rows x 32B) simultaneously!
            #pragma unroll
            for (int nt2 = 0; nt2 < 4; ++nt2) {
                int nt0 = nt2 * 2, nt1 = nt0 + 1;
                int k_tile_row = (nt0 + (ldm_mat >> 1)) * 8 + ldm_row;
                int k_col_off  = (ldm_mat & 1) * 16;
                uint32_t kb0_0, kb1_0, kb0_1, kb1_1;
                ldmatrix_x4(kb0_0, kb1_0, kb0_1, kb1_1, st.k_fp4 + k_tile_row * K_STRIDE + k_col_off);
                uint32_t k_sfb0 = (t4 == 0) ? k_sf32[nt0 * 8 + groupID] : 0u;
                uint32_t k_sfb1 = (t4 == 0) ? k_sf32[nt1 * 8 + groupID] : 0u;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
                mma_m16n8k64_nvfp4(a0, a1, a2, a3, qA0_0, qA1_0, qA2_0, qA3_0, kb0_0, kb1_0, qA_sf0, k_sfb0);
                mma_m16n8k64_nvfp4(b0, b1, b2, b3, qB0_0, qB1_0, qB2_0, qB3_0, kb0_0, kb1_0, qB_sf0, k_sfb0);
                sA[nt0][0] = a0; sA[nt0][1] = a1; sA[nt0][2] = a2; sA[nt0][3] = a3;
                sB[nt0][0] = b0; sB[nt0][1] = b1; sB[nt0][2] = b2; sB[nt0][3] = b3;
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                mma_m16n8k64_nvfp4(c0, c1, c2, c3, qA0_0, qA1_0, qA2_0, qA3_0, kb0_1, kb1_1, qA_sf0, k_sfb1);
                mma_m16n8k64_nvfp4(d0, d1, d2, d3, qB0_0, qB1_0, qB2_0, qB3_0, kb0_1, kb1_1, qB_sf0, k_sfb1);
                sA[nt1][0] = c0; sA[nt1][1] = c1; sA[nt1][2] = c2; sA[nt1][3] = c3;
                sB[nt1][0] = d0; sB[nt1][1] = d1; sB[nt1][2] = d2; sB[nt1][3] = d3;
            }
        }

        // 1b. Exact causal + seqlen_k + OOB topk_idx boundary mask ONLY on boundary/diagonal/OOB tiles
        const int raw_k_id = (sel_ptr != nullptr) ? sel_ptr[step] : step;
        const bool k_oob = (static_cast<uint32_t>(raw_k_id) >= static_cast<uint32_t>(num_k64));
        const int k_start = k_oob ? seqlen_k : (raw_k_id * 64);
        const bool need_mask = k_oob || (k_start + 64 > seqlen_k) || (IS_CAUSAL && (k_start + 63 > q_start + causal_offset));
        if (need_mask) {
            auto mask_tile = [&](float s_t[8][4], int qr0, int qr1) {
                int lim0 = qr0 + causal_offset;
                int lim1 = qr1 + causal_offset;
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    int kc0 = k_start + nt * 8 + t4 * 2;
                    int kc1 = kc0 + 1;
                    if (k_oob || kc0 >= seqlen_k || (IS_CAUSAL && kc0 > lim0)) s_t[nt][0] = -1e9f;
                    if (k_oob || kc1 >= seqlen_k || (IS_CAUSAL && kc1 > lim0)) s_t[nt][1] = -1e9f;
                    if (k_oob || kc0 >= seqlen_k || (IS_CAUSAL && kc0 > lim1)) s_t[nt][2] = -1e9f;
                    if (k_oob || kc1 >= seqlen_k || (IS_CAUSAL && kc1 > lim1)) s_t[nt][3] = -1e9f;
                }
            };
            mask_tile(sA, q_start + qA_tok0, q_start + qA_tok1);
            mask_tile(sB, q_start + qB_tok0, q_start + qB_tok1);
        }

        // 2. Online Softmax + NVFP4 P pack
        uint32_t pA0, pA1, pA2, pA3, sfA, pB0, pB1, pB2, pB3, sfB;
        vsqa_univ_softmax_pack<D_TILES, P_SCALE_MODE>(sA, oA, mA0, mA1, lA0, lA1, pA0, pA1, pA2, pA3, sfA, sm_scale_log2, t4, base_lane, perm_sel_lo);
        vsqa_univ_softmax_pack<D_TILES, P_SCALE_MODE>(sB, oB, mB0, mB1, lB0, lB1, pB0, pB1, pB2, pB3, sfB, sm_scale_log2, t4, base_lane, perm_sel_lo);

        // 3. P@V (A & B)
        #pragma unroll
        for (int dt2 = 0; dt2 < (D_TILES / 2); ++dt2) {
            int dt0 = dt2 * 2, dt1 = dt0 + 1;
            int v_tile_row = (dt0 + (ldm_mat >> 1)) * 8 + ldm_row;
            int v_col_off  = (ldm_mat & 1) * 16;
            uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
            ldmatrix_x4(vb0_0, vb1_0, vb0_1, vb1_1, st.v_fp4 + v_tile_row * V_STRIDE + v_col_off);
            uint32_t v_sfb0 = (t4 == 0) ? v_sf32[dt0 * 8 + groupID] : 0u;
            uint32_t v_sfb1 = (t4 == 0) ? v_sf32[dt1 * 8 + groupID] : 0u;
            mma_m16n8k64_nvfp4(oA[dt0][0], oA[dt0][1], oA[dt0][2], oA[dt0][3], pA0, pA1, pA2, pA3, vb0_0, vb1_0, sfA, v_sfb0);
            mma_m16n8k64_nvfp4(oB[dt0][0], oB[dt0][1], oB[dt0][2], oB[dt0][3], pB0, pB1, pB2, pB3, vb0_0, vb1_0, sfB, v_sfb0);
            mma_m16n8k64_nvfp4(oA[dt1][0], oA[dt1][1], oA[dt1][2], oA[dt1][3], pA0, pA1, pA2, pA3, vb0_1, vb1_1, sfA, v_sfb1);
            mma_m16n8k64_nvfp4(oB[dt1][0], oB[dt1][1], oB[dt1][2], oB[dt1][3], pB0, pB1, pB2, pB3, vb0_1, vb1_1, sfB, v_sfb1);
        }
    }

    // 4. Write BF16 output with register-fused Smooth-V epilogue (`+ V_mean[bh_kv, d]`) & seqlen_q guard
    const __nv_bfloat162* vm2 = (V_mean != nullptr)
        ? reinterpret_cast<const __nv_bfloat162*>(V_mean + static_cast<int64_t>(bh_kv) * D_HEAD)
        : nullptr;
    const int64_t o_bh_base = static_cast<int64_t>(bh_q) * seqlen_q * D_HEAD;

    auto write_tile = [&](int tok0, int tok1, const float o_t[D_TILES][4], float l0, float l1) {
        int g0 = q_start + tok0, g1 = q_start + tok1;
        bool valid0 = (l0 > 0.0f);
        bool valid1 = (l1 > 0.0f);
        float inv0 = valid0 ? (P_SCALE_INV / l0) : 0.0f;
        float inv1 = valid1 ? (P_SCALE_INV / l1) : 0.0f;
        __nv_bfloat162* out0 = (g0 < seqlen_q) ? reinterpret_cast<__nv_bfloat162*>(O_out + o_bh_base + static_cast<int64_t>(g0) * D_HEAD) : nullptr;
        __nv_bfloat162* out1 = (g1 < seqlen_q) ? reinterpret_cast<__nv_bfloat162*>(O_out + o_bh_base + static_cast<int64_t>(g1) * D_HEAD) : nullptr;
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            int col_pair = dt * 4 + t4;
            float2 vm = (vm2 != nullptr) ? __bfloat1622float2(vm2[col_pair]) : make_float2(0.0f, 0.0f);
            float2 vm0 = valid0 ? vm : make_float2(0.0f, 0.0f);
            float2 vm1 = valid1 ? vm : make_float2(0.0f, 0.0f);
            if (out0 != nullptr) out0[col_pair] = __floats2bfloat162_rn(o_t[dt][0] * inv0 + vm0.x, o_t[dt][1] * inv0 + vm0.y);
            if (out1 != nullptr) out1[col_pair] = __floats2bfloat162_rn(o_t[dt][2] * inv1 + vm1.x, o_t[dt][3] * inv1 + vm1.y);
        }
    };
    write_tile(qA_tok0, qA_tok1, oA, lA0, lA1);
    write_tile(qB_tok0, qB_tok1, oB, lB0, lB1);
}

std::vector<torch::Tensor> quant_x_universal_nvfp4(
    torch::Tensor x_bf16,                   // [BH, N, D]
    c10::optional<torch::Tensor> x_mean_opt,// [BH, D] optional
    int blk_n
) {
    TORCH_CHECK(x_bf16.is_cuda(), "x_bf16 must be a CUDA tensor");
    TORCH_CHECK(x_bf16.dim() == 3 && x_bf16.scalar_type() == torch::kBFloat16,
                "x_bf16 must be 3D bfloat16 [BH, N, D]");
    const c10::cuda::CUDAGuard device_guard(x_bf16.device());
    check_sm120_device();
    if (!x_bf16.is_contiguous()) x_bf16 = x_bf16.contiguous();
    int bh = x_bf16.size(0), N = x_bf16.size(1), D = x_bf16.size(2);
    TORCH_CHECK(bh > 0 && bh <= 65535 && N > 0 && blk_n > 0, "bh (<=65535), N, blk_n must be positive");
    TORCH_CHECK(D == 64 || D == 128, "head_dim must be 64 or 128");
    int num_blks = (N + blk_n - 1) / blk_n;
    auto u8_opts = x_bf16.options().dtype(torch::kUInt8);
    auto x_fp4 = torch::empty({bh, num_blks, blk_n, D / 2}, u8_opts);
    auto x_sf  = torch::empty({bh, num_blks, blk_n, D / 16}, u8_opts);
    torch::Tensor xm_c;
    const __nv_bfloat16* xm = nullptr;
    if (x_mean_opt.has_value()) {
        const auto& xmt = x_mean_opt.value();
        TORCH_CHECK(xmt.is_cuda() && xmt.device() == x_bf16.device(), "x_mean must be on the same CUDA device");
        TORCH_CHECK(xmt.scalar_type() == torch::kBFloat16 && xmt.numel() == static_cast<int64_t>(bh) * D,
                    "x_mean must be bfloat16 with BH*D elements");
        xm_c = xmt.contiguous();
        xm = reinterpret_cast<const __nv_bfloat16*>(xm_c.data_ptr<at::BFloat16>());
    }
    dim3 grid(num_blks, bh);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    if (D == 128) {
        quant_x_universal_nvfp4_kernel<128><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr<at::BFloat16>()),
            xm, x_fp4.data_ptr<uint8_t>(), x_sf.data_ptr<uint8_t>(), N, num_blks, blk_n
        );
    } else {
        quant_x_universal_nvfp4_kernel<64><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr<at::BFloat16>()),
            xm, x_fp4.data_ptr<uint8_t>(), x_sf.data_ptr<uint8_t>(), N, num_blks, blk_n
        );
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
    return {x_fp4, x_sf};
}

std::vector<torch::Tensor> quant_v_transpose_universal_nvfp4(
    torch::Tensor v_bf16,                   // [BH, N_k, D]
    c10::optional<torch::Tensor> v_mean_opt // [BH, D] optional
) {
    TORCH_CHECK(v_bf16.is_cuda(), "v_bf16 must be a CUDA tensor");
    TORCH_CHECK(v_bf16.dim() == 3 && v_bf16.scalar_type() == torch::kBFloat16,
                "v_bf16 must be 3D bfloat16 [BH, N_k, D]");
    const c10::cuda::CUDAGuard device_guard(v_bf16.device());
    check_sm120_device();
    if (!v_bf16.is_contiguous()) v_bf16 = v_bf16.contiguous();
    int bh = v_bf16.size(0), N_k = v_bf16.size(1), D = v_bf16.size(2);
    TORCH_CHECK(bh > 0 && bh <= 65535 && N_k > 0, "bh (<=65535) and N_k must be positive");
    TORCH_CHECK(D == 64 || D == 128, "head_dim must be 64 or 128");
    int num_k64 = (N_k + 63) / 64;
    auto u8_opts = v_bf16.options().dtype(torch::kUInt8);
    auto v_fp4 = torch::empty({bh, num_k64, D, 32}, u8_opts);
    auto v_sf  = torch::empty({bh, num_k64, D, 4},  u8_opts);
    torch::Tensor vm_c;
    const __nv_bfloat16* vm = nullptr;
    if (v_mean_opt.has_value()) {
        const auto& vmt = v_mean_opt.value();
        TORCH_CHECK(vmt.is_cuda() && vmt.device() == v_bf16.device(), "v_mean must be on the same CUDA device");
        TORCH_CHECK(vmt.scalar_type() == torch::kBFloat16 && vmt.numel() == static_cast<int64_t>(bh) * D,
                    "v_mean must be bfloat16 with BH*D elements");
        vm_c = vmt.contiguous();
        vm = reinterpret_cast<const __nv_bfloat16*>(vm_c.data_ptr<at::BFloat16>());
    }
    dim3 grid(num_k64, bh);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    if (D == 128) {
        quant_v_transpose_universal_nvfp4_kernel<128><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(v_bf16.data_ptr<at::BFloat16>()),
            vm, v_fp4.data_ptr<uint8_t>(), v_sf.data_ptr<uint8_t>(), N_k, num_k64
        );
    } else {
        quant_v_transpose_universal_nvfp4_kernel<64><<<grid, 64, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(v_bf16.data_ptr<at::BFloat16>()),
            vm, v_fp4.data_ptr<uint8_t>(), v_sf.data_ptr<uint8_t>(), N_k, num_k64
        );
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
    return {v_fp4, v_sf};
}

torch::Tensor vsqa_universal_nvfp4(
    torch::Tensor q_fp4,                       // [BH_q, num_q128, 128, D/2]
    torch::Tensor q_sf,                        // [BH_q, num_q128, 128, D/16]
    torch::Tensor k_fp4,                       // [BH_kv, num_k64, 64, D/2]
    torch::Tensor k_sf,                        // [BH_kv, num_k64, 64, D/16]
    torch::Tensor v_fp4,                       // [BH_kv, num_k64, D, 32]
    torch::Tensor v_sf,                        // [BH_kv, num_k64, D, 4]
    c10::optional<torch::Tensor> v_mean_opt,   // [BH_kv, D] optional
    c10::optional<torch::Tensor> topk_idx_opt, // [BH_q, num_q128, topk_k64] optional (None => dense!)
    int seqlen_q,
    int seqlen_k,
    double sm_scale,
    bool is_causal,
    int p_scale_mode                           // 16 or 64
) {
    TORCH_CHECK(q_fp4.is_cuda() && q_sf.is_cuda() && k_fp4.is_cuda() && k_sf.is_cuda() &&
                v_fp4.is_cuda() && v_sf.is_cuda(), "All quantized Q/K/V tensors must be CUDA tensors");
    TORCH_CHECK(q_fp4.device() == q_sf.device() && q_fp4.device() == k_fp4.device() &&
                q_fp4.device() == k_sf.device() && q_fp4.device() == v_fp4.device() &&
                q_fp4.device() == v_sf.device(), "All tensors must reside on the same CUDA device");
    TORCH_CHECK(q_fp4.dim() == 4 && q_sf.dim() == 4 && k_fp4.dim() == 4 && k_sf.dim() == 4 &&
                v_fp4.dim() == 4 && v_sf.dim() == 4, "Quantized Q/K/V tensors must be 4D");
    TORCH_CHECK(q_fp4.scalar_type() == torch::kUInt8 && q_sf.scalar_type() == torch::kUInt8 &&
                k_fp4.scalar_type() == torch::kUInt8 && k_sf.scalar_type() == torch::kUInt8 &&
                v_fp4.scalar_type() == torch::kUInt8 && v_sf.scalar_type() == torch::kUInt8,
                "Quantized Q/K/V tensors must be uint8");
    const c10::cuda::CUDAGuard device_guard(q_fp4.device());
    check_sm120_device();
    if (!q_fp4.is_contiguous()) q_fp4 = q_fp4.contiguous();
    if (!q_sf.is_contiguous())  q_sf  = q_sf.contiguous();
    if (!k_fp4.is_contiguous()) k_fp4 = k_fp4.contiguous();
    if (!k_sf.is_contiguous())  k_sf  = k_sf.contiguous();
    if (!v_fp4.is_contiguous()) v_fp4 = v_fp4.contiguous();
    if (!v_sf.is_contiguous())  v_sf  = v_sf.contiguous();
    int bh_q     = q_fp4.size(0);
    int num_q128 = q_fp4.size(1);
    int D        = q_fp4.size(3) * 2;
    int bh_kv    = k_fp4.size(0);
    int num_k64  = k_fp4.size(1);
    TORCH_CHECK(D == 64 || D == 128, "head_dim must be 64 or 128");
    TORCH_CHECK(bh_q > 0 && bh_q <= 65535 && bh_kv > 0 && seqlen_q > 0 && seqlen_k > 0,
                "Batch/heads (<=65535) and seqlens must be positive");
    TORCH_CHECK(bh_q % bh_kv == 0, "BH_q must be divisible by BH_kv (GQA)");
    TORCH_CHECK(q_fp4.size(2) == 128 &&
                q_sf.size(0) == bh_q && q_sf.size(1) == num_q128 && q_sf.size(2) == 128 && q_sf.size(3) == D / 16,
                "q_fp4/q_sf shape mismatch");
    TORCH_CHECK(k_fp4.size(2) == 64 && k_fp4.size(3) == D / 2 &&
                k_sf.size(0) == bh_kv && k_sf.size(1) == num_k64 && k_sf.size(2) == 64 && k_sf.size(3) == D / 16,
                "k_fp4/k_sf shape mismatch");
    TORCH_CHECK(v_fp4.size(0) == bh_kv && v_fp4.size(1) == num_k64 && v_fp4.size(2) == D && v_fp4.size(3) == 32 &&
                v_sf.size(0) == bh_kv && v_sf.size(1) == num_k64 && v_sf.size(2) == D && v_sf.size(3) == 4,
                "v_fp4/v_sf shape mismatch");
    TORCH_CHECK((seqlen_q + 127) / 128 <= num_q128 && (seqlen_k + 63) / 64 <= num_k64,
                "seqlen exceeds quantized Q/K/V block counts");
    TORCH_CHECK(p_scale_mode == 16 || p_scale_mode == 64, "p_scale_mode must be 16 or 64");
    int gqa_ratio = bh_q / bh_kv;
    int topk_k64  = num_k64;

    auto out = torch::empty({bh_q, seqlen_q, D}, q_fp4.options().dtype(torch::kBFloat16));
    torch::Tensor vm_c;
    const __nv_bfloat16* vm_ptr = nullptr;
    if (v_mean_opt.has_value()) {
        const auto& vm = v_mean_opt.value();
        TORCH_CHECK(vm.is_cuda() && vm.device() == q_fp4.device(), "v_mean must be on the same CUDA device");
        TORCH_CHECK(vm.scalar_type() == torch::kBFloat16 && vm.numel() == static_cast<int64_t>(bh_kv) * D,
                    "v_mean must be bfloat16 with BH_kv*D elements");
        vm_c = vm.contiguous();
        vm_ptr = reinterpret_cast<const __nv_bfloat16*>(vm_c.data_ptr<at::BFloat16>());
    }
    torch::Tensor tki_c;
    const int32_t* tki_ptr = nullptr;
    if (topk_idx_opt.has_value()) {
        const auto& tki = topk_idx_opt.value();
        TORCH_CHECK(tki.is_cuda() && tki.device() == q_fp4.device(), "topk_idx must be on the same CUDA device");
        TORCH_CHECK(tki.dim() == 3 || tki.dim() == 4, "topk_idx must be 3D or 4D");
        tki_c = tki.to(torch::kInt32).contiguous();
        topk_k64 = tki_c.size(-1);
        TORCH_CHECK(topk_k64 > 0 && tki_c.numel() == static_cast<int64_t>(bh_q) * num_q128 * topk_k64,
                    "topk_idx shape does not match [BH_q, num_q128, K_sel]");
        tki_ptr = tki_c.data_ptr<int32_t>();
    }

    dim3 grid(num_q128, bh_q);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const uint8_t* qp  = q_fp4.data_ptr<uint8_t>();
    const uint8_t* qsf = q_sf.data_ptr<uint8_t>();
    const uint8_t* kp  = k_fp4.data_ptr<uint8_t>();
    const uint8_t* ksf = k_sf.data_ptr<uint8_t>();
    const uint8_t* vp  = v_fp4.data_ptr<uint8_t>();
    const uint8_t* vsf = v_sf.data_ptr<uint8_t>();
    __nv_bfloat16* op  = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    float sc = static_cast<float>(sm_scale);

    if (D == 128) {
        if (is_causal) {
            if (p_scale_mode == 64)
                vsqa_universal_nvfp4_kernel<128, true, 64><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki_ptr, op, seqlen_q, seqlen_k, num_q128, num_k64, topk_k64, gqa_ratio, sc);
            else
                vsqa_universal_nvfp4_kernel<128, true, 16><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki_ptr, op, seqlen_q, seqlen_k, num_q128, num_k64, topk_k64, gqa_ratio, sc);
        } else {
            if (p_scale_mode == 64)
                vsqa_universal_nvfp4_kernel<128, false, 64><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki_ptr, op, seqlen_q, seqlen_k, num_q128, num_k64, topk_k64, gqa_ratio, sc);
            else
                vsqa_universal_nvfp4_kernel<128, false, 16><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki_ptr, op, seqlen_q, seqlen_k, num_q128, num_k64, topk_k64, gqa_ratio, sc);
        }
    } else {
        if (is_causal) {
            if (p_scale_mode == 64)
                vsqa_universal_nvfp4_kernel<64, true, 64><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki_ptr, op, seqlen_q, seqlen_k, num_q128, num_k64, topk_k64, gqa_ratio, sc);
            else
                vsqa_universal_nvfp4_kernel<64, true, 16><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki_ptr, op, seqlen_q, seqlen_k, num_q128, num_k64, topk_k64, gqa_ratio, sc);
        } else {
            if (p_scale_mode == 64)
                vsqa_universal_nvfp4_kernel<64, false, 64><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki_ptr, op, seqlen_q, seqlen_k, num_q128, num_k64, topk_k64, gqa_ratio, sc);
            else
                vsqa_universal_nvfp4_kernel<64, false, 16><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki_ptr, op, seqlen_q, seqlen_k, num_q128, num_k64, topk_k64, gqa_ratio, sc);
        }
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
    return out;
}

// ============================================================================
// 11. HIGH-THROUGHPUT d=64 BN=128 KERNEL + FUSED 1-LAUNCH KV-MEAN & C++ E2E API
// ============================================================================
template <int D_HEAD>
__global__ void fast_kv_mean_universal_kernel(
    const __nv_bfloat16* __restrict__ K,   // [BH_kv, N_k, D_HEAD]
    const __nv_bfloat16* __restrict__ V,   // [BH_kv, N_k, D_HEAD]
    __nv_bfloat16* __restrict__ K_mean,    // [BH_kv, D_HEAD] nullable
    __nv_bfloat16* __restrict__ V_mean,    // [BH_kv, D_HEAD] nullable
    int N_k,
    int stride
) {
    // Grid: (2, BH_kv) where blockIdx.x == 0 -> K, blockIdx.x == 1 -> V
    // Block: 256 threads (each thread handles 1 channel d = tid % D_HEAD across rows)
    const int is_v = blockIdx.x;
    const int bh   = blockIdx.y;
    __nv_bfloat16* out_ptr = is_v ? V_mean : K_mean;
    if (out_ptr == nullptr) return;
    const __nv_bfloat16* src = (is_v ? V : K) + static_cast<int64_t>(bh) * N_k * D_HEAD;

    // 256 threads: rows_grp = 256 / D_HEAD (4 for d=64, 2 for d=128)
    constexpr int ROW_STRIDE_T = 256 / D_HEAD;
    const int tid = threadIdx.x;
    const int d   = tid & (D_HEAD - 1);
    const int r_id = tid / D_HEAD;

    float acc = 0.0f;
    int count = 0;
    const int step = ROW_STRIDE_T * stride;
    // Skip tok=0 for K_mean when N_k > 32 so LLM BOS attention-sink massive key activations don't
    // skew channel shift, while keeping tok=0 in V_mean so heavily-attended sink values stay centered
    // (Smooth-K/V is algebraically exact for ANY constant channel shift vector).
    const int tok0 = (!is_v && N_k > 32) ? 1 : 0;
    for (int tok = tok0 + r_id * stride; tok < N_k; tok += step) {
        acc += __bfloat162float(src[static_cast<int64_t>(tok) * D_HEAD + d]);
        count += 1;
    }

    __shared__ float smem_sum[ROW_STRIDE_T][D_HEAD];
    __shared__ int   smem_cnt[ROW_STRIDE_T];
    smem_sum[r_id][d] = acc;
    if (d == 0) smem_cnt[r_id] = count;
    __syncthreads();

    if (r_id == 0) {
        float tot = smem_sum[0][d];
        int tot_cnt = smem_cnt[0];
        #pragma unroll
        for (int r = 1; r < ROW_STRIDE_T; ++r) {
            tot += smem_sum[r][d];
            tot_cnt += smem_cnt[r];
        }
        float inv = (tot_cnt > 0) ? (1.0f / static_cast<float>(tot_cnt)) : 0.0f;
        out_ptr[static_cast<int64_t>(bh) * D_HEAD + d] = __float2bfloat16(tot * inv);
    }
}

struct alignas(16) KVStageD64x2 {
    static constexpr int STRIDE = 48;
    uint8_t k0_fp4[64 * STRIDE];
    uint8_t k1_fp4[64 * STRIDE];
    uint8_t v0_fp4[64 * STRIDE];
    uint8_t v1_fp4[64 * STRIDE];
    uint8_t k0_sf[256];
    uint8_t k1_sf[256];
    uint8_t v0_sf[256];
    uint8_t v1_sf[256];
};

__device__ __forceinline__ void load_kv_stage_d64x2_async(
    KVStageD64x2& dst,
    const uint8_t* __restrict__ K_fp4_0, const uint8_t* __restrict__ K_sf_0,
    const uint8_t* __restrict__ V_fp4_0, const uint8_t* __restrict__ V_sf_0,
    const uint8_t* __restrict__ K_fp4_1, const uint8_t* __restrict__ K_sf_1,
    const uint8_t* __restrict__ V_fp4_1, const uint8_t* __restrict__ V_sf_1,
    bool has_k1,
    int tid
) {
    constexpr int STR = KVStageD64x2::STRIDE;
    int row = tid >> 1;
    int col = (tid & 1) << 4;
    cp_async_cg_16(dst.k0_fp4 + row * STR + col, K_fp4_0 + row * 32 + col);
    cp_async_cg_16(dst.v0_fp4 + row * STR + col, V_fp4_0 + row * 32 + col);
    if (has_k1) {
        cp_async_cg_16(dst.k1_fp4 + row * STR + col, K_fp4_1 + row * 32 + col);
        cp_async_cg_16(dst.v1_fp4 + row * STR + col, V_fp4_1 + row * 32 + col);
    }
    if (tid < 16) {
        cp_async_cg_16(dst.k0_sf + tid * 16, K_sf_0 + tid * 16);
    } else if (tid < 32) {
        int t = tid - 16;
        cp_async_cg_16(dst.v0_sf + t * 16, V_sf_0 + t * 16);
    } else if (has_k1 && tid < 48) {
        int t = tid - 32;
        cp_async_cg_16(dst.k1_sf + t * 16, K_sf_1 + t * 16);
    } else if (has_k1 && tid < 64) {
        int t = tid - 48;
        cp_async_cg_16(dst.v1_sf + t * 16, V_sf_1 + t * 16);
    }
    cp_async_commit();
}

template <int P_SCALE_MODE>
__device__ __forceinline__ void vsqa_d64_pack_half(
    const float s_t[8][4],
    float m0, float m1,
    float& l0, float& l1,
    uint32_t& pa0, uint32_t& pa1, uint32_t& pa2, uint32_t& pa3,
    uint32_t& sfa,
    float sm_scale_log2,
    int t4, int base_lane, uint32_t perm_sel_lo,
    const float mb0[4], const float mb1[4],
    float mt0, float mt1
) {
    constexpr float MASK_THRESH = -5e8f;
    if constexpr (P_SCALE_MODE == 16) {
        uint8_t p0b[8], p1b[8];
        uint32_t sf0_packed = 0u, sf1_packed = 0u;
        float l0_loc = 0.0f, l1_loc = 0.0f;
        #pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            int n0 = kb * 2, n1 = n0 + 1;
            bool vld0 = (mb0[kb] > MASK_THRESH);
            bool vld1 = (mb1[kb] > MASK_THRESH);
            float nb0 = vld0 ? __fmaf_rn(-mb0[kb], sm_scale_log2, LOG2_6) : -1e9f;
            float nb1 = vld1 ? __fmaf_rn(-mb1[kb], sm_scale_log2, LOG2_6) : -1e9f;
            float v00 = fast_ex2(__fmaf_rn(s_t[n0][0], sm_scale_log2, nb0));
            float v01 = fast_ex2(__fmaf_rn(s_t[n0][1], sm_scale_log2, nb0));
            float v02 = fast_ex2(__fmaf_rn(s_t[n1][0], sm_scale_log2, nb0));
            float v03 = fast_ex2(__fmaf_rn(s_t[n1][1], sm_scale_log2, nb0));
            float v10 = fast_ex2(__fmaf_rn(s_t[n0][2], sm_scale_log2, nb1));
            float v11 = fast_ex2(__fmaf_rn(s_t[n0][3], sm_scale_log2, nb1));
            float v12 = fast_ex2(__fmaf_rn(s_t[n1][2], sm_scale_log2, nb1));
            float v13 = fast_ex2(__fmaf_rn(s_t[n1][3], sm_scale_log2, nb1));
            float pm0_d6 = vld0 ? fast_ex2(__fmaf_rn(mb0[kb] - m0, sm_scale_log2, -LOG2_6)) : 0.0f;
            float pm1_d6 = vld1 ? fast_ex2(__fmaf_rn(mb1[kb] - m1, sm_scale_log2, -LOG2_6)) : 0.0f;
            l0_loc += pm0_d6 * (v00 + v01 + v02 + v03);
            l1_loc += pm1_d6 * (v10 + v11 + v12 + v13);
            p0b[n0] = f32x2_to_e2m1x2(v00, v01);
            p0b[n1] = f32x2_to_e2m1x2(v02, v03);
            p1b[n0] = f32x2_to_e2m1x2(v10, v11);
            p1b[n1] = f32x2_to_e2m1x2(v12, v13);
            uint16_t sf01 = f32x2_to_ue4m3x2(pm0_d6 * P_SCALE_BOOST, pm1_d6 * P_SCALE_BOOST);
            sf0_packed |= (static_cast<uint32_t>(sf01 & 0xFFu) << (kb * 8));
            sf1_packed |= (static_cast<uint32_t>((sf01 >> 8) & 0xFFu) << (kb * 8));
        }
        l0 += quad_sum(l0_loc);
        l1 += quad_sum(l1_loc);
        sfa = (t4 == 0) ? sf0_packed : ((t4 == 1) ? sf1_packed : 0u);
        pa0 = transpose_quad_4bytes(p0b[0], p0b[1], p0b[2], p0b[3], base_lane, perm_sel_lo);
        pa1 = transpose_quad_4bytes(p1b[0], p1b[1], p1b[2], p1b[3], base_lane, perm_sel_lo);
        pa2 = transpose_quad_4bytes(p0b[4], p0b[5], p0b[6], p0b[7], base_lane, perm_sel_lo);
        pa3 = transpose_quad_4bytes(p1b[4], p1b[5], p1b[6], p1b[7], base_lane, perm_sel_lo);
    } else {
        bool vld0 = (mt0 > MASK_THRESH);
        bool vld1 = (mt1 > MASK_THRESH);
        float nb0 = vld0 ? __fmaf_rn(-mt0, sm_scale_log2, LOG2_6) : -1e9f;
        float nb1 = vld1 ? __fmaf_rn(-mt1, sm_scale_log2, LOG2_6) : -1e9f;
        uint8_t p0b[8], p1b[8];
        float sum0 = 0.0f, sum1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float v00 = fast_ex2(__fmaf_rn(s_t[nt][0], sm_scale_log2, nb0));
            float v01 = fast_ex2(__fmaf_rn(s_t[nt][1], sm_scale_log2, nb0));
            float v10 = fast_ex2(__fmaf_rn(s_t[nt][2], sm_scale_log2, nb1));
            float v11 = fast_ex2(__fmaf_rn(s_t[nt][3], sm_scale_log2, nb1));
            sum0 += (v00 + v01); sum1 += (v10 + v11);
            p0b[nt] = f32x2_to_e2m1x2(v00, v01);
            p1b[nt] = f32x2_to_e2m1x2(v10, v11);
        }
        float pm0_d6 = vld0 ? fast_ex2(__fmaf_rn(mt0 - m0, sm_scale_log2, -LOG2_6)) : 0.0f;
        float pm1_d6 = vld1 ? fast_ex2(__fmaf_rn(mt1 - m1, sm_scale_log2, -LOG2_6)) : 0.0f;
        l0 += pm0_d6 * quad_sum(sum0);
        l1 += pm1_d6 * quad_sum(sum1);
        uint16_t sf01 = f32x2_to_ue4m3x2(pm0_d6 * P_SCALE_BOOST, pm1_d6 * P_SCALE_BOOST);
        sfa = (t4 == 0) ? ((sf01 & 0xFFu) * 0x01010101u)
                        : ((t4 == 1) ? (((sf01 >> 8) & 0xFFu) * 0x01010101u) : 0u);
        pa0 = transpose_quad_4bytes(p0b[0], p0b[1], p0b[2], p0b[3], base_lane, perm_sel_lo);
        pa1 = transpose_quad_4bytes(p1b[0], p1b[1], p1b[2], p1b[3], base_lane, perm_sel_lo);
        pa2 = transpose_quad_4bytes(p0b[4], p0b[5], p0b[6], p0b[7], base_lane, perm_sel_lo);
        pa3 = transpose_quad_4bytes(p1b[4], p1b[5], p1b[6], p1b[7], base_lane, perm_sel_lo);
    }
}

template <bool IS_CAUSAL, int P_SCALE_MODE = 16>
__global__ void __launch_bounds__(128, 2)
vsqa_universal_d64_bn128_kernel(
    const uint8_t* __restrict__ Q_fp4,
    const uint8_t* __restrict__ Q_sf,
    const uint8_t* __restrict__ K_fp4,
    const uint8_t* __restrict__ K_sf,
    const uint8_t* __restrict__ V_fp4,
    const uint8_t* __restrict__ V_sf,
    const __nv_bfloat16* __restrict__ V_mean,
    const int32_t* __restrict__ topk_idx,
    __nv_bfloat16* __restrict__ O_out,
    int seqlen_q, int seqlen_k, int num_q128, int num_k64, int topk_k64, int gqa_ratio, float sm_scale
) {
    constexpr int NUM_STAGES = 3;
    constexpr int D_HEAD     = 64;
    constexpr int D_TILES    = 8;
    constexpr int STR        = KVStageD64x2::STRIDE;
    constexpr float MASK_THRESH = -5e8f;

    const int q_blk = IS_CAUSAL ? (num_q128 - 1 - static_cast<int>(blockIdx.x)) : static_cast<int>(blockIdx.x);
    const int bh_q  = blockIdx.y;
    const int bh_kv = bh_q / gqa_ratio;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int groupID = lane >> 2;
    const int t4      = lane & 3;
    const int ldm_mat = lane >> 3;
    const int ldm_row = lane & 7;

    const int qA_tok0 = warp_id * 32 + groupID;
    const int qA_tok1 = qA_tok0 + 8;
    const int qB_tok0 = qA_tok0 + 16;
    const int qB_tok1 = qA_tok0 + 24;
    const int q_start = q_blk * 128;

    const int64_t q_blk_fp4_base = (static_cast<int64_t>(bh_q) * num_q128 + q_blk) * 128 * 32;
    const int64_t q_blk_sf_base  = (static_cast<int64_t>(bh_q) * num_q128 + q_blk) * 128 * 4;

    uint32_t qA0, qA1, qA2, qA3, qA_sf = 0u;
    uint32_t qB0, qB1, qB2, qB3, qB_sf = 0u;
    {
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(Q_fp4 + q_blk_fp4_base + qA_tok0 * 32);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(Q_fp4 + q_blk_fp4_base + qA_tok1 * 32);
        qA0 = p0[t4]; qA1 = p1[t4]; qA2 = p0[4 + t4]; qA3 = p1[4 + t4];
        if (t4 == 0)      qA_sf = *reinterpret_cast<const uint32_t*>(Q_sf + q_blk_sf_base + qA_tok0 * 4);
        else if (t4 == 1) qA_sf = *reinterpret_cast<const uint32_t*>(Q_sf + q_blk_sf_base + qA_tok1 * 4);
    }
    {
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(Q_fp4 + q_blk_fp4_base + qB_tok0 * 32);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(Q_fp4 + q_blk_fp4_base + qB_tok1 * 32);
        qB0 = p0[t4]; qB1 = p1[t4]; qB2 = p0[4 + t4]; qB3 = p1[4 + t4];
        if (t4 == 0)      qB_sf = *reinterpret_cast<const uint32_t*>(Q_sf + q_blk_sf_base + qB_tok0 * 4);
        else if (t4 == 1) qB_sf = *reinterpret_cast<const uint32_t*>(Q_sf + q_blk_sf_base + qB_tok1 * 4);
    }

    float oA[D_TILES][4], oB[D_TILES][4];
    #pragma unroll
    for (int i = 0; i < D_TILES; ++i) {
        oA[i][0] = oA[i][1] = oA[i][2] = oA[i][3] = 0.0f;
        oB[i][0] = oB[i][1] = oB[i][2] = oB[i][3] = 0.0f;
    }
    float mA0 = -1e9f, mA1 = -1e9f, lA0 = 0.0f, lA1 = 0.0f;
    float mB0 = -1e9f, mB1 = -1e9f, lB0 = 0.0f, lB1 = 0.0f;

    const float sm_scale_log2 = sm_scale * LOG2E;
    const uint32_t perm_sel_lo = static_cast<uint32_t>(t4) | (static_cast<uint32_t>(t4 + 4) << 4);
    const int base_lane = groupID << 2;

    const int32_t* sel_ptr = (topk_idx != nullptr)
        ? (topk_idx + (static_cast<int64_t>(bh_q) * num_q128 + q_blk) * topk_k64)
        : nullptr;
    const int64_t bh_k_base = static_cast<int64_t>(bh_kv) * num_k64;
    const int causal_offset = seqlen_k - seqlen_q;

    int total_k64 = 0;
    if (sel_ptr != nullptr) {
        total_k64 = topk_k64;
    } else if constexpr (IS_CAUSAL) {
        int max_q = min(seqlen_q - 1, q_start + 127);
        int max_k = min(seqlen_k - 1, max_q + causal_offset);
        total_k64 = (max_k >= 0) ? (max_k / 64 + 1) : 0;
    } else {
        total_k64 = (seqlen_k + 63) / 64;
    }
    const int num_pairs = (total_k64 + 1) >> 1;

    __shared__ KVStageD64x2 stages[NUM_STAGES];
    auto issue_pair = [&](int p_idx, int st_idx) {
        int s0 = p_idx * 2;
        int s1 = s0 + 1;
        bool has_k1 = (s1 < total_k64);
        int raw0 = (sel_ptr != nullptr) ? sel_ptr[s0] : s0;
        int raw1 = has_k1 ? ((sel_ptr != nullptr) ? sel_ptr[s1] : s1) : raw0;
        int k_id0 = (static_cast<uint32_t>(raw0) < static_cast<uint32_t>(num_k64)) ? raw0 : 0;
        int k_id1 = (static_cast<uint32_t>(raw1) < static_cast<uint32_t>(num_k64)) ? raw1 : 0;
        int64_t c0 = bh_k_base + k_id0;
        int64_t c1 = bh_k_base + k_id1;
        load_kv_stage_d64x2_async(
            stages[st_idx],
            K_fp4 + c0 * 64 * 32, K_sf + c0 * 64 * 4, V_fp4 + c0 * 64 * 32, V_sf + c0 * 64 * 4,
            K_fp4 + c1 * 64 * 32, K_sf + c1 * 64 * 4, V_fp4 + c1 * 64 * 32, V_sf + c1 * 64 * 4,
            has_k1, tid
        );
    };

    constexpr int PRELOAD_CNT = NUM_STAGES - 1;
    int preload = (num_pairs < PRELOAD_CNT) ? num_pairs : PRELOAD_CNT;
    for (int p = 0; p < preload; ++p) issue_pair(p, p);

    for (int p = 0; p < num_pairs; ++p) {
        const int cur = p % NUM_STAGES;
        const int next_p = p + PRELOAD_CNT;
        int inflight = (num_pairs - 1 - p);
        if (inflight >= (PRELOAD_CNT - 1)) cp_async_wait<PRELOAD_CNT - 1>();
        else if (inflight == 1)            cp_async_wait<1>();
        else                               cp_async_wait<0>();
        __syncthreads();
        if (next_p < num_pairs) issue_pair(next_p, next_p % NUM_STAGES);

        const KVStageD64x2& st = stages[cur];
        const int s0_idx = p * 2;
        const int s1_idx = s0_idx + 1;
        const bool has_k1 = (s1_idx < total_k64);

        auto run_qk = [&](const uint8_t* k_fp4_sm, const uint32_t* k_sf32, float sA[8][4], float sB[8][4]) {
            #pragma unroll
            for (int nt2 = 0; nt2 < 4; ++nt2) {
                int nt0 = nt2 * 2, nt1 = nt0 + 1;
                int kr = (nt0 + (ldm_mat >> 1)) * 8 + ldm_row;
                int kc = (ldm_mat & 1) * 16;
                uint32_t kb0_0, kb1_0, kb0_1, kb1_1;
                ldmatrix_x4(kb0_0, kb1_0, kb0_1, kb1_1, k_fp4_sm + kr * STR + kc);
                uint32_t ks0 = (t4 == 0) ? k_sf32[nt0 * 8 + groupID] : 0u;
                uint32_t ks1 = (t4 == 0) ? k_sf32[nt1 * 8 + groupID] : 0u;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
                mma_m16n8k64_nvfp4(a0, a1, a2, a3, qA0, qA1, qA2, qA3, kb0_0, kb1_0, qA_sf, ks0);
                mma_m16n8k64_nvfp4(b0, b1, b2, b3, qB0, qB1, qB2, qB3, kb0_0, kb1_0, qB_sf, ks0);
                sA[nt0][0] = a0; sA[nt0][1] = a1; sA[nt0][2] = a2; sA[nt0][3] = a3;
                sB[nt0][0] = b0; sB[nt0][1] = b1; sB[nt0][2] = b2; sB[nt0][3] = b3;
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                mma_m16n8k64_nvfp4(c0, c1, c2, c3, qA0, qA1, qA2, qA3, kb0_1, kb1_1, qA_sf, ks1);
                mma_m16n8k64_nvfp4(d0, d1, d2, d3, qB0, qB1, qB2, qB3, kb0_1, kb1_1, qB_sf, ks1);
                sA[nt1][0] = c0; sA[nt1][1] = c1; sA[nt1][2] = c2; sA[nt1][3] = c3;
                sB[nt1][0] = d0; sB[nt1][1] = d1; sB[nt1][2] = d2; sB[nt1][3] = d3;
            }
        };

        float sA0[8][4], sB0[8][4], sA1[8][4], sB1[8][4];
        run_qk(st.k0_fp4, reinterpret_cast<const uint32_t*>(st.k0_sf), sA0, sB0);
        if (has_k1) run_qk(st.k1_fp4, reinterpret_cast<const uint32_t*>(st.k1_sf), sA1, sB1);

        auto maybe_mask = [&](int step_i, float sA[8][4], float sB[8][4]) {
            int raw_id = (sel_ptr != nullptr) ? sel_ptr[step_i] : step_i;
            bool k_oob = (static_cast<uint32_t>(raw_id) >= static_cast<uint32_t>(num_k64));
            int k_start = k_oob ? seqlen_k : (raw_id * 64);
            bool need = k_oob || (k_start + 64 > seqlen_k) || (IS_CAUSAL && (k_start + 63 > q_start + causal_offset));
            if (need) {
                auto mt = [&](float s_t[8][4], int qr0, int qr1) {
                    int lim0 = qr0 + causal_offset, lim1 = qr1 + causal_offset;
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        int kc0 = k_start + nt * 8 + t4 * 2, kc1 = kc0 + 1;
                        if (k_oob || kc0 >= seqlen_k || (IS_CAUSAL && kc0 > lim0)) s_t[nt][0] = -1e9f;
                        if (k_oob || kc1 >= seqlen_k || (IS_CAUSAL && kc1 > lim0)) s_t[nt][1] = -1e9f;
                        if (k_oob || kc0 >= seqlen_k || (IS_CAUSAL && kc0 > lim1)) s_t[nt][2] = -1e9f;
                        if (k_oob || kc1 >= seqlen_k || (IS_CAUSAL && kc1 > lim1)) s_t[nt][3] = -1e9f;
                    }
                };
                mt(sA, q_start + qA_tok0, q_start + qA_tok1);
                mt(sB, q_start + qB_tok0, q_start + qB_tok1);
            }
        };
        maybe_mask(s0_idx, sA0, sB0);
        if (has_k1) maybe_mask(s1_idx, sA1, sB1);

        // Combined 1-update online softmax across all 128 keys (halves oA/oB rescales!)
        auto prep_max_and_rescale = [&](
            const float s0[8][4], const float s1[8][4],
            float o_t[D_TILES][4], float& m0, float& m1, float& l0, float& l1,
            float mb0_0[4], float mb1_0[4], float mb0_1[4], float mb1_1[4],
            float& mt0_0, float& mt1_0, float& mt0_1, float& mt1_1
        ) {
            mt0_0 = -1e9f; mt1_0 = -1e9f; mt0_1 = -1e9f; mt1_1 = -1e9f;
            if constexpr (P_SCALE_MODE == 16) {
                #pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    int n0 = kb * 2, n1 = n0 + 1;
                    mb0_0[kb] = quad_max(fmaxf(fmaxf(s0[n0][0], s0[n0][1]), fmaxf(s0[n1][0], s0[n1][1])));
                    mb1_0[kb] = quad_max(fmaxf(fmaxf(s0[n0][2], s0[n0][3]), fmaxf(s0[n1][2], s0[n1][3])));
                    mt0_0 = fmaxf(mt0_0, mb0_0[kb]); mt1_0 = fmaxf(mt1_0, mb1_0[kb]);
                    if (has_k1) {
                        mb0_1[kb] = quad_max(fmaxf(fmaxf(s1[n0][0], s1[n0][1]), fmaxf(s1[n1][0], s1[n1][1])));
                        mb1_1[kb] = quad_max(fmaxf(fmaxf(s1[n0][2], s1[n0][3]), fmaxf(s1[n1][2], s1[n1][3])));
                        mt0_1 = fmaxf(mt0_1, mb0_1[kb]); mt1_1 = fmaxf(mt1_1, mb1_1[kb]);
                    }
                }
            } else {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    mt0_0 = fmaxf(mt0_0, fmaxf(s0[nt][0], s0[nt][1]));
                    mt1_0 = fmaxf(mt1_0, fmaxf(s0[nt][2], s0[nt][3]));
                    if (has_k1) {
                        mt0_1 = fmaxf(mt0_1, fmaxf(s1[nt][0], s1[nt][1]));
                        mt1_1 = fmaxf(mt1_1, fmaxf(s1[nt][2], s1[nt][3]));
                    }
                }
                mt0_0 = quad_max(mt0_0); mt1_0 = quad_max(mt1_0);
                if (has_k1) { mt0_1 = quad_max(mt0_1); mt1_1 = quad_max(mt1_1); }
            }
            float mt0 = fmaxf(mt0_0, mt0_1);
            float mt1 = fmaxf(mt1_0, mt1_1);
            bool u0 = (mt0 > m0) && (mt0 > MASK_THRESH);
            bool u1 = (mt1 > m1) && (mt1 > MASK_THRESH);
            if (__any_sync(0xffffffffu, u0 | u1)) {
                float mn0 = u0 ? mt0 : m0, mn1 = u1 ? mt1 : m1;
                float al0 = (u0 && m0 > MASK_THRESH) ? fast_ex2((m0 - mn0) * sm_scale_log2) : (u0 ? 0.0f : 1.0f);
                float al1 = (u1 && m1 > MASK_THRESH) ? fast_ex2((m1 - mn1) * sm_scale_log2) : (u1 ? 0.0f : 1.0f);
                m0 = mn0; m1 = mn1; l0 *= al0; l1 *= al1;
                #pragma unroll
                for (int i = 0; i < D_TILES; ++i) {
                    o_t[i][0] *= al0; o_t[i][1] *= al0;
                    o_t[i][2] *= al1; o_t[i][3] *= al1;
                }
            }
        };

        float mbA0_0[4], mbA1_0[4], mbA0_1[4], mbA1_1[4], mtA0_0, mtA1_0, mtA0_1, mtA1_1;
        float mbB0_0[4], mbB1_0[4], mbB0_1[4], mbB1_1[4], mtB0_0, mtB1_0, mtB0_1, mtB1_1;
        prep_max_and_rescale(sA0, sA1, oA, mA0, mA1, lA0, lA1, mbA0_0, mbA1_0, mbA0_1, mbA1_1, mtA0_0, mtA1_0, mtA0_1, mtA1_1);
        prep_max_and_rescale(sB0, sB1, oB, mB0, mB1, lB0, lB1, mbB0_0, mbB1_0, mbB0_1, mbB1_1, mtB0_0, mtB1_0, mtB0_1, mtB1_1);

        auto run_pv = [&](const uint8_t* v_fp4_sm, const uint32_t* v_sf32,
                          uint32_t pA0, uint32_t pA1, uint32_t pA2, uint32_t pA3, uint32_t sfA,
                          uint32_t pB0, uint32_t pB1, uint32_t pB2, uint32_t pB3, uint32_t sfB) {
            #pragma unroll
            for (int dt2 = 0; dt2 < 4; ++dt2) {
                int dt0 = dt2 * 2, dt1 = dt0 + 1;
                int vr = (dt0 + (ldm_mat >> 1)) * 8 + ldm_row;
                int vc = (ldm_mat & 1) * 16;
                uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                ldmatrix_x4(vb0_0, vb1_0, vb0_1, vb1_1, v_fp4_sm + vr * STR + vc);
                uint32_t vs0 = (t4 == 0) ? v_sf32[dt0 * 8 + groupID] : 0u;
                uint32_t vs1 = (t4 == 0) ? v_sf32[dt1 * 8 + groupID] : 0u;
                mma_m16n8k64_nvfp4(oA[dt0][0], oA[dt0][1], oA[dt0][2], oA[dt0][3], pA0, pA1, pA2, pA3, vb0_0, vb1_0, sfA, vs0);
                mma_m16n8k64_nvfp4(oB[dt0][0], oB[dt0][1], oB[dt0][2], oB[dt0][3], pB0, pB1, pB2, pB3, vb0_0, vb1_0, sfB, vs0);
                mma_m16n8k64_nvfp4(oA[dt1][0], oA[dt1][1], oA[dt1][2], oA[dt1][3], pA0, pA1, pA2, pA3, vb0_1, vb1_1, sfA, vs1);
                mma_m16n8k64_nvfp4(oB[dt1][0], oB[dt1][1], oB[dt1][2], oB[dt1][3], pB0, pB1, pB2, pB3, vb0_1, vb1_1, sfB, vs1);
            }
        };

        // Pack & MMA half 0
        uint32_t pA0, pA1, pA2, pA3, sfA, pB0, pB1, pB2, pB3, sfB;
        vsqa_d64_pack_half<P_SCALE_MODE>(sA0, mA0, mA1, lA0, lA1, pA0, pA1, pA2, pA3, sfA, sm_scale_log2, t4, base_lane, perm_sel_lo, mbA0_0, mbA1_0, mtA0_0, mtA1_0);
        vsqa_d64_pack_half<P_SCALE_MODE>(sB0, mB0, mB1, lB0, lB1, pB0, pB1, pB2, pB3, sfB, sm_scale_log2, t4, base_lane, perm_sel_lo, mbB0_0, mbB1_0, mtB0_0, mtB1_0);
        run_pv(st.v0_fp4, reinterpret_cast<const uint32_t*>(st.v0_sf), pA0, pA1, pA2, pA3, sfA, pB0, pB1, pB2, pB3, sfB);

        // Pack & MMA half 1
        if (has_k1) {
            vsqa_d64_pack_half<P_SCALE_MODE>(sA1, mA0, mA1, lA0, lA1, pA0, pA1, pA2, pA3, sfA, sm_scale_log2, t4, base_lane, perm_sel_lo, mbA0_1, mbA1_1, mtA0_1, mtA1_1);
            vsqa_d64_pack_half<P_SCALE_MODE>(sB1, mB0, mB1, lB0, lB1, pB0, pB1, pB2, pB3, sfB, sm_scale_log2, t4, base_lane, perm_sel_lo, mbB0_1, mbB1_1, mtB0_1, mtB1_1);
            run_pv(st.v1_fp4, reinterpret_cast<const uint32_t*>(st.v1_sf), pA0, pA1, pA2, pA3, sfA, pB0, pB1, pB2, pB3, sfB);
        }
    }

    const __nv_bfloat162* vm2 = (V_mean != nullptr)
        ? reinterpret_cast<const __nv_bfloat162*>(V_mean + static_cast<int64_t>(bh_kv) * D_HEAD)
        : nullptr;
    const int64_t o_bh_base = static_cast<int64_t>(bh_q) * seqlen_q * D_HEAD;
    auto write_tile = [&](int tok0, int tok1, const float o_t[D_TILES][4], float l0, float l1) {
        int g0 = q_start + tok0, g1 = q_start + tok1;
        bool valid0 = (l0 > 0.0f);
        bool valid1 = (l1 > 0.0f);
        float inv0 = valid0 ? (P_SCALE_INV / l0) : 0.0f;
        float inv1 = valid1 ? (P_SCALE_INV / l1) : 0.0f;
        __nv_bfloat162* out0 = (g0 < seqlen_q) ? reinterpret_cast<__nv_bfloat162*>(O_out + o_bh_base + static_cast<int64_t>(g0) * D_HEAD) : nullptr;
        __nv_bfloat162* out1 = (g1 < seqlen_q) ? reinterpret_cast<__nv_bfloat162*>(O_out + o_bh_base + static_cast<int64_t>(g1) * D_HEAD) : nullptr;
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            int col_pair = dt * 4 + t4;
            float2 vm = (vm2 != nullptr) ? __bfloat1622float2(vm2[col_pair]) : make_float2(0.0f, 0.0f);
            float2 vm0 = valid0 ? vm : make_float2(0.0f, 0.0f);
            float2 vm1 = valid1 ? vm : make_float2(0.0f, 0.0f);
            if (out0 != nullptr) out0[col_pair] = __floats2bfloat162_rn(o_t[dt][0] * inv0 + vm0.x, o_t[dt][1] * inv0 + vm0.y);
            if (out1 != nullptr) out1[col_pair] = __floats2bfloat162_rn(o_t[dt][2] * inv1 + vm1.x, o_t[dt][3] * inv1 + vm1.y);
        }
    };
    write_tile(qA_tok0, qA_tok1, oA, lA0, lA1);
    write_tile(qB_tok0, qB_tok1, oB, lB0, lB1);
}

std::vector<torch::Tensor> open_vsqa_compute_kv_mean(
    torch::Tensor k, // [B, H_kv, N_k, D] BF16
    torch::Tensor v  // [B, H_kv, N_k, D] BF16
) {
    TORCH_CHECK(k.is_cuda() && v.is_cuda(), "k, v must be CUDA tensors");
    TORCH_CHECK(k.device() == v.device(), "k, v must reside on the same CUDA device");
    TORCH_CHECK(k.dim() == 4 && v.dim() == 4, "k, v must be 4D [B, H_kv, N_k, D]");
    TORCH_CHECK(k.sizes() == v.sizes(), "k and v shapes must match");
    TORCH_CHECK(k.dtype() == torch::kBFloat16 && v.dtype() == torch::kBFloat16, "k, v must be BF16");
    const c10::cuda::CUDAGuard device_guard(k.device());
    check_sm120_device();
    if (!k.is_contiguous()) k = k.contiguous();
    if (!v.is_contiguous()) v = v.contiguous();
    const int B = k.size(0), H_kv = k.size(1), N_k = k.size(2), D = k.size(3);
    TORCH_CHECK(B > 0 && H_kv > 0 && N_k > 0, "B, H_kv, N_k must be positive");
    TORCH_CHECK(static_cast<int64_t>(B) * H_kv <= 65535, "B * H_kv exceeds CUDA gridDim.y limit (65535)");
    TORCH_CHECK(D == 64 || D == 128, "head_dim must be 64 or 128");
    const int bh_kv = B * H_kv;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    auto bf_opts = k.options().dtype(torch::kBFloat16);
    auto k_mean = torch::empty({bh_kv, D}, bf_opts);
    auto v_mean = torch::empty({bh_kv, D}, bf_opts);
    int mean_stride = (N_k <= 4096) ? 1 : ((N_k <= 16384) ? 4 : 8);
    dim3 mgrid(2, bh_kv);
    if (D == 128) {
        fast_kv_mean_universal_kernel<128><<<mgrid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(k_mean.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(v_mean.data_ptr<at::BFloat16>()),
            N_k, mean_stride
        );
    } else {
        fast_kv_mean_universal_kernel<64><<<mgrid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(k_mean.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(v_mean.data_ptr<at::BFloat16>()),
            N_k, mean_stride
        );
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
    return {k_mean, v_mean};
}

std::vector<torch::Tensor> open_vsqa_quant_kv_blocks(
    torch::Tensor k_chunk,                       // [B, H_kv, M, D] BF16
    torch::Tensor v_chunk,                       // [B, H_kv, M, D] BF16
    c10::optional<torch::Tensor> k_mean_opt,     // [B*H_kv, D] BF16 nullable
    c10::optional<torch::Tensor> v_mean_opt      // [B*H_kv, D] BF16 nullable
) {
    TORCH_CHECK(k_chunk.is_cuda() && v_chunk.is_cuda(), "k_chunk, v_chunk must be CUDA tensors");
    TORCH_CHECK(k_chunk.device() == v_chunk.device(), "k_chunk, v_chunk must reside on the same CUDA device");
    TORCH_CHECK(k_chunk.dim() == 4 && v_chunk.dim() == 4, "k_chunk, v_chunk must be 4D [B, H_kv, M, D]");
    TORCH_CHECK(k_chunk.sizes() == v_chunk.sizes(), "k_chunk and v_chunk shapes must match");
    TORCH_CHECK(k_chunk.dtype() == torch::kBFloat16 && v_chunk.dtype() == torch::kBFloat16, "k_chunk, v_chunk must be BF16");
    const c10::cuda::CUDAGuard device_guard(k_chunk.device());
    check_sm120_device();
    if (!k_chunk.is_contiguous()) k_chunk = k_chunk.contiguous();
    if (!v_chunk.is_contiguous()) v_chunk = v_chunk.contiguous();
    const int B = k_chunk.size(0), H_kv = k_chunk.size(1), M = k_chunk.size(2), D = k_chunk.size(3);
    TORCH_CHECK(B > 0 && H_kv > 0 && M > 0, "B, H_kv, M must be positive");
    TORCH_CHECK(static_cast<int64_t>(B) * H_kv <= 65535, "B * H_kv exceeds CUDA gridDim.y limit (65535)");
    TORCH_CHECK(D == 64 || D == 128, "head_dim must be 64 or 128");
    const int bh_kv = B * H_kv;
    const int num_k64 = (M + 63) / 64;

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    auto u8_opts = k_chunk.options().dtype(torch::kUInt8);
    auto k_fp4 = torch::empty({bh_kv, num_k64, 64, D / 2},  u8_opts);
    auto k_sf  = torch::empty({bh_kv, num_k64, 64, D / 16}, u8_opts);
    auto v_fp4 = torch::empty({bh_kv, num_k64, D,  32},     u8_opts);
    auto v_sf  = torch::empty({bh_kv, num_k64, D,  4},      u8_opts);

    torch::Tensor km_c, vm_c;
    const __nv_bfloat16* km_ptr = nullptr;
    const __nv_bfloat16* vm_ptr = nullptr;
    if (k_mean_opt.has_value()) {
        const auto& km = k_mean_opt.value();
        TORCH_CHECK(km.is_cuda() && km.device() == k_chunk.device(), "k_mean must be on the same CUDA device");
        TORCH_CHECK(km.scalar_type() == torch::kBFloat16 && km.numel() == static_cast<int64_t>(bh_kv) * D,
                    "k_mean must be bfloat16 with B*H_kv*D elements");
        km_c = km.contiguous();
        km_ptr = reinterpret_cast<const __nv_bfloat16*>(km_c.data_ptr<at::BFloat16>());
    }
    if (v_mean_opt.has_value()) {
        const auto& vm = v_mean_opt.value();
        TORCH_CHECK(vm.is_cuda() && vm.device() == k_chunk.device(), "v_mean must be on the same CUDA device");
        TORCH_CHECK(vm.scalar_type() == torch::kBFloat16 && vm.numel() == static_cast<int64_t>(bh_kv) * D,
                    "v_mean must be bfloat16 with B*H_kv*D elements");
        vm_c = vm.contiguous();
        vm_ptr = reinterpret_cast<const __nv_bfloat16*>(vm_c.data_ptr<at::BFloat16>());
    }

    if (D == 128) {
        quant_x_universal_nvfp4_kernel<128><<<dim3(num_k64, bh_kv), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(k_chunk.data_ptr<at::BFloat16>()), km_ptr,
            k_fp4.data_ptr<uint8_t>(), k_sf.data_ptr<uint8_t>(), M, num_k64, 64);
        quant_v_transpose_universal_nvfp4_kernel<128><<<dim3(num_k64, bh_kv), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(v_chunk.data_ptr<at::BFloat16>()), vm_ptr,
            v_fp4.data_ptr<uint8_t>(), v_sf.data_ptr<uint8_t>(), M, num_k64);
    } else {
        quant_x_universal_nvfp4_kernel<64><<<dim3(num_k64, bh_kv), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(k_chunk.data_ptr<at::BFloat16>()), km_ptr,
            k_fp4.data_ptr<uint8_t>(), k_sf.data_ptr<uint8_t>(), M, num_k64, 64);
        quant_v_transpose_universal_nvfp4_kernel<64><<<dim3(num_k64, bh_kv), 64, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(v_chunk.data_ptr<at::BFloat16>()), vm_ptr,
            v_fp4.data_ptr<uint8_t>(), v_sf.data_ptr<uint8_t>(), M, num_k64);
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
    return {k_fp4, k_sf, v_fp4, v_sf};
}

torch::Tensor open_vsqa_forward_prequant_kv(
    torch::Tensor q,                             // [B, H_q, N_q, D] BF16
    torch::Tensor k_fp4,                         // [B*H_kv, max_k64, 64, D/2] uint8
    torch::Tensor k_sf,                          // [B*H_kv, max_k64, 64, D/16] uint8
    torch::Tensor v_fp4,                         // [B*H_kv, max_k64, D, 32] uint8
    torch::Tensor v_sf,                          // [B*H_kv, max_k64, D, 4] uint8
    c10::optional<torch::Tensor> v_mean_opt,     // [B*H_kv, D] BF16 nullable
    c10::optional<torch::Tensor> topk_idx_opt,
    int seqlen_k,
    double sm_scale,
    bool is_causal,
    int p_scale_mode,
    bool use_d64_bn128
) {
    TORCH_CHECK(q.is_cuda() && k_fp4.is_cuda() && k_sf.is_cuda() && v_fp4.is_cuda() && v_sf.is_cuda(), "All tensors must be CUDA tensors");
    TORCH_CHECK(q.device() == k_fp4.device() && q.device() == k_sf.device() && q.device() == v_fp4.device() && q.device() == v_sf.device(),
                "All tensors must reside on the same CUDA device");
    TORCH_CHECK(q.dim() == 4 && q.dtype() == torch::kBFloat16, "q must be 4D BF16 [B, H_q, N_q, D]");
    TORCH_CHECK(k_fp4.dim() == 4 && k_sf.dim() == 4 && v_fp4.dim() == 4 && v_sf.dim() == 4,
                "k_fp4, k_sf, v_fp4, v_sf must be 4D tensors");
    TORCH_CHECK(k_fp4.scalar_type() == torch::kUInt8 && k_sf.scalar_type() == torch::kUInt8 &&
                v_fp4.scalar_type() == torch::kUInt8 && v_sf.scalar_type() == torch::kUInt8,
                "k_fp4, k_sf, v_fp4, v_sf must be uint8");
    TORCH_CHECK(k_fp4.is_contiguous() && k_sf.is_contiguous() && v_fp4.is_contiguous() && v_sf.is_contiguous(),
                "k_fp4, k_sf, v_fp4, v_sf must be contiguous");
    const c10::cuda::CUDAGuard device_guard(q.device());
    check_sm120_device();
    if (!q.is_contiguous()) q = q.contiguous();
    const int B = q.size(0), H_q = q.size(1), N_q = q.size(2), D = q.size(3);
    TORCH_CHECK(B > 0 && H_q > 0 && N_q > 0 && seqlen_k > 0, "B, H_q, N_q, seqlen_k must be positive");
    TORCH_CHECK(static_cast<int64_t>(B) * H_q <= 65535, "B * H_q exceeds CUDA gridDim.y limit (65535)");
    TORCH_CHECK(D == 64 || D == 128, "head_dim must be 64 or 128");
    TORCH_CHECK(p_scale_mode == 16 || p_scale_mode == 64, "p_scale_mode must be 16 or 64");
    const int bh_q = B * H_q;
    const int bh_kv = k_fp4.size(0);
    const int k_stride_blocks = k_fp4.size(1);
    TORCH_CHECK(bh_kv > 0 && bh_q % bh_kv == 0, "B*H_q must be divisible by B*H_kv");
    TORCH_CHECK(k_fp4.size(2) == 64 && k_fp4.size(3) == D / 2 &&
                k_sf.size(0) == bh_kv && k_sf.size(1) == k_stride_blocks && k_sf.size(2) == 64 && k_sf.size(3) == D / 16 &&
                v_fp4.size(0) == bh_kv && v_fp4.size(1) == k_stride_blocks && v_fp4.size(2) == D && v_fp4.size(3) == 32 &&
                v_sf.size(0) == bh_kv && v_sf.size(1) == k_stride_blocks && v_sf.size(2) == D && v_sf.size(3) == 4,
                "Pre-quantized KV cache tensor shapes do not match [B*H_kv, max_blocks, ...]");
    TORCH_CHECK((seqlen_k + 63) / 64 <= k_stride_blocks, "seqlen_k exceeds preallocated KV cache blocks");
    const int gqa_ratio = bh_q / bh_kv;
    const int num_q128 = (N_q + 127) / 128;

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    auto u8_opts = q.options().dtype(torch::kUInt8);
    auto bf_opts = q.options().dtype(torch::kBFloat16);
    auto q_fp4 = torch::empty({bh_q, num_q128, 128, D / 2},  u8_opts);
    auto q_sf  = torch::empty({bh_q, num_q128, 128, D / 16}, u8_opts);
    if (D == 128) {
        quant_x_universal_nvfp4_kernel<128><<<dim3(num_q128, bh_q), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()), nullptr,
            q_fp4.data_ptr<uint8_t>(), q_sf.data_ptr<uint8_t>(), N_q, num_q128, 128);
    } else {
        quant_x_universal_nvfp4_kernel<64><<<dim3(num_q128, bh_q), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()), nullptr,
            q_fp4.data_ptr<uint8_t>(), q_sf.data_ptr<uint8_t>(), N_q, num_q128, 128);
    }

    torch::Tensor vm_c;
    const __nv_bfloat16* vm_ptr = nullptr;
    if (v_mean_opt.has_value()) {
        const auto& vm = v_mean_opt.value();
        TORCH_CHECK(vm.is_cuda() && vm.device() == q.device(), "v_mean must be on the same CUDA device as q");
        TORCH_CHECK(vm.scalar_type() == torch::kBFloat16, "v_mean must be bfloat16");
        TORCH_CHECK(vm.numel() == bh_kv * D, "v_mean must have B*H_kv*D elements");
        vm_c = vm.contiguous();
        vm_ptr = reinterpret_cast<const __nv_bfloat16*>(vm_c.data_ptr<at::BFloat16>());
    }
    torch::Tensor tki_contig;
    const int32_t* tki_ptr = nullptr;
    int topk_k64 = (seqlen_k + 63) / 64;
    if (topk_idx_opt.has_value()) {
        const auto& tki = topk_idx_opt.value();
        TORCH_CHECK(tki.is_cuda() && tki.device() == q.device(), "topk_idx must be on the same CUDA device as q");
        TORCH_CHECK(tki.dim() == 3 || tki.dim() == 4, "topk_idx must be 3D [B*H_q, num_q128, K] or 4D [B, H_q, num_q128, K]");
        tki_contig = tki.to(torch::kInt32).contiguous();
        topk_k64 = tki_contig.size(-1);
        TORCH_CHECK(topk_k64 > 0 && tki_contig.numel() == static_cast<int64_t>(bh_q) * num_q128 * topk_k64,
                    "topk_idx shape does not match [B, H_q, ceil(N_q/128), K_sel]");
        tki_ptr = tki_contig.data_ptr<int32_t>();
    }

    auto out = torch::empty({B, H_q, N_q, D}, bf_opts);
    dim3 grid(num_q128, bh_q);
    const uint8_t* qp = q_fp4.data_ptr<uint8_t>(), *qsf = q_sf.data_ptr<uint8_t>();
    const uint8_t* kp = k_fp4.data_ptr<uint8_t>(), *ksf = k_sf.data_ptr<uint8_t>();
    const uint8_t* vp = v_fp4.data_ptr<uint8_t>(), *vsf = v_sf.data_ptr<uint8_t>();
    __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    float sc = static_cast<float>(sm_scale);

    if (D == 128) {
        if (is_causal) {
            if (p_scale_mode == 64)
                vsqa_universal_nvfp4_kernel<128, true, 64><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki_ptr, op, N_q, seqlen_k, num_q128, k_stride_blocks, topk_k64, gqa_ratio, sc);
            else
                vsqa_universal_nvfp4_kernel<128, true, 16><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki_ptr, op, N_q, seqlen_k, num_q128, k_stride_blocks, topk_k64, gqa_ratio, sc);
        } else {
            if (p_scale_mode == 64)
                vsqa_universal_nvfp4_kernel<128, false, 64><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki_ptr, op, N_q, seqlen_k, num_q128, k_stride_blocks, topk_k64, gqa_ratio, sc);
            else
                vsqa_universal_nvfp4_kernel<128, false, 16><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki_ptr, op, N_q, seqlen_k, num_q128, k_stride_blocks, topk_k64, gqa_ratio, sc);
        }
    } else if (use_d64_bn128) {
        if (is_causal) {
            if (p_scale_mode == 64)
                vsqa_universal_d64_bn128_kernel<true, 64><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki_ptr, op, N_q, seqlen_k, num_q128, k_stride_blocks, topk_k64, gqa_ratio, sc);
            else
                vsqa_universal_d64_bn128_kernel<true, 16><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki_ptr, op, N_q, seqlen_k, num_q128, k_stride_blocks, topk_k64, gqa_ratio, sc);
        } else {
            if (p_scale_mode == 64)
                vsqa_universal_d64_bn128_kernel<false, 64><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki_ptr, op, N_q, seqlen_k, num_q128, k_stride_blocks, topk_k64, gqa_ratio, sc);
            else
                vsqa_universal_d64_bn128_kernel<false, 16><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki_ptr, op, N_q, seqlen_k, num_q128, k_stride_blocks, topk_k64, gqa_ratio, sc);
        }
    } else {
        if (is_causal) {
            if (p_scale_mode == 64)
                vsqa_universal_nvfp4_kernel<64, true, 64><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki_ptr, op, N_q, seqlen_k, num_q128, k_stride_blocks, topk_k64, gqa_ratio, sc);
            else
                vsqa_universal_nvfp4_kernel<64, true, 16><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki_ptr, op, N_q, seqlen_k, num_q128, k_stride_blocks, topk_k64, gqa_ratio, sc);
        } else {
            if (p_scale_mode == 64)
                vsqa_universal_nvfp4_kernel<64, false, 64><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki_ptr, op, N_q, seqlen_k, num_q128, k_stride_blocks, topk_k64, gqa_ratio, sc);
            else
                vsqa_universal_nvfp4_kernel<64, false, 16><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki_ptr, op, N_q, seqlen_k, num_q128, k_stride_blocks, topk_k64, gqa_ratio, sc);
        }
    }
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "CUDA error: ", cudaGetErrorString(err));
    return out;
}

torch::Tensor open_vsqa_forward_bf16(
    torch::Tensor q,                            // [B, H_q, N_q, D] BF16
    torch::Tensor k,                            // [B, H_kv, N_k, D] BF16
    torch::Tensor v,                            // [B, H_kv, N_k, D] BF16
    c10::optional<torch::Tensor> topk_idx_opt,  // [B, H_q, num_q128, topk_k64] or [B*H_q, ...] optional
    double sm_scale,
    bool is_causal,
    bool smooth_k,
    bool smooth_v,
    int p_scale_mode,
    bool use_d64_bn128
) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "q, k, v must be CUDA tensors");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device(), "q, k, v must reside on the same CUDA device");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "q, k, v must be 4D [B, H, N, D]");
    TORCH_CHECK(q.dtype() == torch::kBFloat16 && k.dtype() == torch::kBFloat16 && v.dtype() == torch::kBFloat16, "q, k, v must be BF16");
    const c10::cuda::CUDAGuard device_guard(q.device());
    check_sm120_device();
    if (!q.is_contiguous()) q = q.contiguous();
    if (!k.is_contiguous()) k = k.contiguous();
    if (!v.is_contiguous()) v = v.contiguous();

    const int B = q.size(0), H_q = q.size(1), N_q = q.size(2), D = q.size(3);
    const int H_kv = k.size(1), N_k = k.size(2);
    TORCH_CHECK(B > 0 && H_q > 0 && H_kv > 0 && N_q > 0 && N_k > 0, "Batch, heads, and sequence lengths must be positive");
    TORCH_CHECK(static_cast<int64_t>(B) * H_q <= 65535, "B * H_q exceeds CUDA gridDim.y limit (65535)");
    TORCH_CHECK(k.size(0) == B && k.size(3) == D && k.sizes() == v.sizes(), "Incompatible q/k/v shapes");
    TORCH_CHECK(D == 64 || D == 128, "head_dim must be 64 or 128");
    TORCH_CHECK(H_q % H_kv == 0, "H_q must be divisible by H_kv (GQA)");
    TORCH_CHECK(p_scale_mode == 16 || p_scale_mode == 64, "p_scale_mode must be 16 or 64");
    const int bh_q = B * H_q, bh_kv = B * H_kv;
    const int gqa_ratio = H_q / H_kv;
    const int num_q128 = (N_q + 127) / 128;
    const int num_k64  = (N_k + 63) / 64;

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    auto u8_opts = q.options().dtype(torch::kUInt8);
    auto bf_opts = q.options().dtype(torch::kBFloat16);

    // 1. Single-launch fast KV mean (exact stride-1 for N_k <= 4096, stride-4/8 for long N_k)
    torch::Tensor k_mean_t, v_mean_t;
    __nv_bfloat16* km_ptr = nullptr;
    __nv_bfloat16* vm_ptr = nullptr;
    if (smooth_k || smooth_v) {
        if (smooth_k) { k_mean_t = torch::empty({bh_kv, D}, bf_opts); km_ptr = reinterpret_cast<__nv_bfloat16*>(k_mean_t.data_ptr<at::BFloat16>()); }
        if (smooth_v) { v_mean_t = torch::empty({bh_kv, D}, bf_opts); vm_ptr = reinterpret_cast<__nv_bfloat16*>(v_mean_t.data_ptr<at::BFloat16>()); }
        int mean_stride = (N_k <= 4096) ? 1 : ((N_k <= 16384) ? 4 : 8);
        dim3 mgrid(2, bh_kv);
        if (D == 128) {
            fast_kv_mean_universal_kernel<128><<<mgrid, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
                km_ptr, vm_ptr, N_k, mean_stride
            );
        } else {
            fast_kv_mean_universal_kernel<64><<<mgrid, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
                km_ptr, vm_ptr, N_k, mean_stride
            );
        }
    }

    // 2. Quantize Q, K (-k_mean), V^T (-v_mean) directly in C++ (zero Python overhead!)
    auto q_fp4 = torch::empty({bh_q,  num_q128, 128, D / 2},  u8_opts);
    auto q_sf  = torch::empty({bh_q,  num_q128, 128, D / 16}, u8_opts);
    auto k_fp4 = torch::empty({bh_kv, num_k64,  64,  D / 2},  u8_opts);
    auto k_sf  = torch::empty({bh_kv, num_k64,  64,  D / 16}, u8_opts);
    auto v_fp4 = torch::empty({bh_kv, num_k64,  D,   32},     u8_opts);
    auto v_sf  = torch::empty({bh_kv, num_k64,  D,   4},      u8_opts);

    if (D == 128) {
        quant_x_universal_nvfp4_kernel<128><<<dim3(num_q128, bh_q), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()), nullptr,
            q_fp4.data_ptr<uint8_t>(), q_sf.data_ptr<uint8_t>(), N_q, num_q128, 128);
        quant_x_universal_nvfp4_kernel<128><<<dim3(num_k64, bh_kv), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()), km_ptr,
            k_fp4.data_ptr<uint8_t>(), k_sf.data_ptr<uint8_t>(), N_k, num_k64, 64);
        quant_v_transpose_universal_nvfp4_kernel<128><<<dim3(num_k64, bh_kv), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()), vm_ptr,
            v_fp4.data_ptr<uint8_t>(), v_sf.data_ptr<uint8_t>(), N_k, num_k64);
    } else {
        quant_x_universal_nvfp4_kernel<64><<<dim3(num_q128, bh_q), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()), nullptr,
            q_fp4.data_ptr<uint8_t>(), q_sf.data_ptr<uint8_t>(), N_q, num_q128, 128);
        quant_x_universal_nvfp4_kernel<64><<<dim3(num_k64, bh_kv), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()), km_ptr,
            k_fp4.data_ptr<uint8_t>(), k_sf.data_ptr<uint8_t>(), N_k, num_k64, 64);
        quant_v_transpose_universal_nvfp4_kernel<64><<<dim3(num_k64, bh_kv), 64, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()), vm_ptr,
            v_fp4.data_ptr<uint8_t>(), v_sf.data_ptr<uint8_t>(), N_k, num_k64);
    }

    // 3. Universal NVFP4 Attention Dispatch
    torch::Tensor tki_contig;
    const int32_t* tki_ptr = nullptr;
    int topk_k64 = num_k64;
    if (topk_idx_opt.has_value()) {
        const auto& tki = topk_idx_opt.value();
        TORCH_CHECK(tki.is_cuda() && tki.device() == q.device(), "topk_idx must be on the same CUDA device as q");
        TORCH_CHECK(tki.dim() == 3 || tki.dim() == 4, "topk_idx must be 3D [B*H_q, num_q128, K] or 4D [B, H_q, num_q128, K]");
        tki_contig = tki.to(torch::kInt32).contiguous();
        topk_k64 = tki_contig.size(-1);
        TORCH_CHECK(topk_k64 > 0 && tki_contig.numel() == static_cast<int64_t>(bh_q) * num_q128 * topk_k64,
                    "topk_idx shape does not match [B, H_q, ceil(N_q/128), K_sel]");
        tki_ptr = tki_contig.data_ptr<int32_t>();
    }

    auto out = torch::empty({B, H_q, N_q, D}, bf_opts);
    dim3 grid(num_q128, bh_q);
    const uint8_t* qp = q_fp4.data_ptr<uint8_t>(), *qsf = q_sf.data_ptr<uint8_t>();
    const uint8_t* kp = k_fp4.data_ptr<uint8_t>(), *ksf = k_sf.data_ptr<uint8_t>();
    const uint8_t* vp = v_fp4.data_ptr<uint8_t>(), *vsf = v_sf.data_ptr<uint8_t>();
    __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    float sc = static_cast<float>(sm_scale);

    if (D == 128) {
        if (is_causal) {
            if (p_scale_mode == 64)
                vsqa_universal_nvfp4_kernel<128, true, 64><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki_ptr, op, N_q, N_k, num_q128, num_k64, topk_k64, gqa_ratio, sc);
            else
                vsqa_universal_nvfp4_kernel<128, true, 16><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki_ptr, op, N_q, N_k, num_q128, num_k64, topk_k64, gqa_ratio, sc);
        } else {
            if (p_scale_mode == 64)
                vsqa_universal_nvfp4_kernel<128, false, 64><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki_ptr, op, N_q, N_k, num_q128, num_k64, topk_k64, gqa_ratio, sc);
            else
                vsqa_universal_nvfp4_kernel<128, false, 16><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki_ptr, op, N_q, N_k, num_q128, num_k64, topk_k64, gqa_ratio, sc);
        }
    } else if (use_d64_bn128) {
        if (is_causal) {
            if (p_scale_mode == 64)
                vsqa_universal_d64_bn128_kernel<true, 64><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki_ptr, op, N_q, N_k, num_q128, num_k64, topk_k64, gqa_ratio, sc);
            else
                vsqa_universal_d64_bn128_kernel<true, 16><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki_ptr, op, N_q, N_k, num_q128, num_k64, topk_k64, gqa_ratio, sc);
        } else {
            if (p_scale_mode == 64)
                vsqa_universal_d64_bn128_kernel<false, 64><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki_ptr, op, N_q, N_k, num_q128, num_k64, topk_k64, gqa_ratio, sc);
            else
                vsqa_universal_d64_bn128_kernel<false, 16><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki_ptr, op, N_q, N_k, num_q128, num_k64, topk_k64, gqa_ratio, sc);
        }
    } else {
        if (is_causal) {
            if (p_scale_mode == 64)
                vsqa_universal_nvfp4_kernel<64, true, 64><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki_ptr, op, N_q, N_k, num_q128, num_k64, topk_k64, gqa_ratio, sc);
            else
                vsqa_universal_nvfp4_kernel<64, true, 16><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki_ptr, op, N_q, N_k, num_q128, num_k64, topk_k64, gqa_ratio, sc);
        } else {
            if (p_scale_mode == 64)
                vsqa_universal_nvfp4_kernel<64, false, 64><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki_ptr, op, N_q, N_k, num_q128, num_k64, topk_k64, gqa_ratio, sc);
            else
                vsqa_universal_nvfp4_kernel<64, false, 16><<<grid, 128, 0, stream>>>(qp, qsf, kp, ksf, vp, vsf, vm_ptr, tki_ptr, op, N_q, N_k, num_q128, num_k64, topk_k64, gqa_ratio, sc);
        }
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
    return out;
}

} // namespace open_vsqa

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_pool_quant_qk_pair", &open_vsqa::fused_pool_quant_qk_pair, "Single-launch Q+K fused cube-pool + NVFP4 quant");
    m.def("quant_transpose_v_nvfp4", &open_vsqa::quant_transpose_v_nvfp4, "Transposed NVFP4 quant/pack for V");
    m.def("vsqa_fine_nvfp4_variant", &open_vsqa::vsqa_fine_nvfp4_variant, "Native sm_120a NVFP4 sparse attention v5 variants");
    m.def("vsqa_v6_sla_128x64", &open_vsqa::vsqa_v6_sla_128x64, "v6 Quality-Maximized 128x64 SLA + Per-16 P Scale + Smooth-V Epilogue");
    m.def("vsqa_v6_sla_128x64_quant_nvfp4", &open_vsqa::vsqa_v6_sla_128x64_quant_nvfp4, "v6 SLA with direct fused head-transpose NVFP4 + SWIZZLE_32_4_4 epilogue");
    m.def("vsqa_v7_sla_128x64_quant_nvfp4_variant", &open_vsqa::vsqa_v7_sla_128x64_quant_nvfp4_variant, "v7 SLA variants (4w2q/8w1q x 3/4-stage x per-16/32/64 P scale)");
    m.def("quant_x_universal_nvfp4", &open_vsqa::quant_x_universal_nvfp4, "Universal NVFP4 quantizer (d=64/128, arbitrary N, fused Smooth-K)");
    m.def("quant_v_transpose_universal_nvfp4", &open_vsqa::quant_v_transpose_universal_nvfp4, "Universal transposed V NVFP4 quantizer (d=64/128, arbitrary N, fused Smooth-V)");
    m.def("vsqa_universal_nvfp4", &open_vsqa::vsqa_universal_nvfp4, "Universal sm_120a NVFP4 attention (d=64/128, causal/bidir, GQA, arbitrary N, dense/sparse)");
    m.def("open_vsqa_forward_bf16", &open_vsqa::open_vsqa_forward_bf16, "Single-call C++ fused Smooth-K/V + NVFP4 quant + universal attention (d=64 BN=128 & d=128)");
    m.def("open_vsqa_compute_kv_mean", &open_vsqa::open_vsqa_compute_kv_mean, "Compute BOS-excluded Smooth-K/V channel anchors [B*H_kv, D]");
    m.def("open_vsqa_quant_kv_blocks", &open_vsqa::open_vsqa_quant_kv_blocks, "Quantize BF16 KV chunk into 64-token NVFP4 cache blocks using frozen Smooth-K/V anchors");
    m.def("open_vsqa_forward_prequant_kv", &open_vsqa::open_vsqa_forward_prequant_kv, "Universal NVFP4 attention directly over persistent pre-quantized NVFP4 KV cache");
}
