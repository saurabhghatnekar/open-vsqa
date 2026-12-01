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
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <stdint.h>
#include <math.h>

namespace open_vsqa {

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
constexpr float P_SCALE_BOOST = 256.0f;
constexpr float P_SCALE_INV   = 1.0f / 256.0f;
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

    float mA0 = -1e30f, mA1 = -1e30f, lA0 = 0.0f, lA1 = 0.0f;
    float mB0 = -1e30f, mB1 = -1e30f, lB0 = 0.0f, lB1 = 0.0f;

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

template <int NUM_STAGES>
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
    __nv_bfloat16* __restrict__ O_out,   // [BH, num_q128, 128, 128]
    int num_q128,
    int num_k64,
    int topk_k64,
    float sm_scale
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

    float mA0 = -1e30f, mA1 = -1e30f, lA0 = 0.0f, lA1 = 0.0f;
    float mB0 = -1e30f, mB1 = -1e30f, lB0 = 0.0f, lB1 = 0.0f;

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

            sA[nt][0] = a0 * sm_scale_log2; sA[nt][1] = a1 * sm_scale_log2;
            sA[nt][2] = a2 * sm_scale_log2; sA[nt][3] = a3 * sm_scale_log2;
            sB[nt][0] = b0 * sm_scale_log2; sB[nt][1] = b1 * sm_scale_log2;
            sB[nt][2] = b2 * sm_scale_log2; sB[nt][3] = b3 * sm_scale_log2;
        }

        // 2. Softmax + EXACT PER-16-KEY NVFP4 SCALE (`scale_vec::4X`: 4 independent scales per 64 keys!)
        auto do_softmax_per16 = [&](const float s_t[8][4], float o_t[16][4],
                                    float& m0, float& m1, float& l0, float& l1,
                                    uint32_t& pa0, uint32_t& pa1, uint32_t& pa2, uint32_t& pa3, uint32_t& sfa) {
            float mb0[4], mb1[4];
            float mt0 = -1e30f, mt1 = -1e30f;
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
                float al0 = u0 ? fast_ex2(m0 - mn0) : 1.0f;
                float al1 = u1 ? fast_ex2(m1 - mn1) : 1.0f;
                m0 = mn0; m1 = mn1; l0 *= al0; l1 *= al1;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    o_t[i][0] *= al0; o_t[i][1] *= al0;
                    o_t[i][2] *= al1; o_t[i][3] *= al1;
                }
            }

            uint8_t p0b[8], p1b[8];
            uint32_t sf0_packed = 0u, sf1_packed = 0u;
            #pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                int n0 = kb * 2, n1 = n0 + 1;
                float b0 = mb0[kb] - LOG2_6;
                float b1 = mb1[kb] - LOG2_6;
                float v00 = fast_ex2(s_t[n0][0] - b0), v01 = fast_ex2(s_t[n0][1] - b0);
                float v02 = fast_ex2(s_t[n1][0] - b0), v03 = fast_ex2(s_t[n1][1] - b0);
                float v10 = fast_ex2(s_t[n0][2] - b1), v11 = fast_ex2(s_t[n0][3] - b1);
                float v12 = fast_ex2(s_t[n1][2] - b1), v13 = fast_ex2(s_t[n1][3] - b1);

                p0b[n0] = f32x2_to_e2m1x2(v00, v01);
                p0b[n1] = f32x2_to_e2m1x2(v02, v03);
                p1b[n0] = f32x2_to_e2m1x2(v10, v11);
                p1b[n1] = f32x2_to_e2m1x2(v12, v13);

                float pm0_d6 = fast_ex2(b0 - m0);
                float pm1_d6 = fast_ex2(b1 - m1);
                l0 += pm0_d6 * quad_sum(v00 + v01 + v02 + v03);
                l1 += pm1_d6 * quad_sum(v10 + v11 + v12 + v13);

                uint16_t sf01 = f32x2_to_ue4m3x2(pm0_d6 * P_SCALE_BOOST, pm1_d6 * P_SCALE_BOOST);
                sf0_packed |= (static_cast<uint32_t>(sf01 & 0xFFu) << (kb * 8));
                sf1_packed |= (static_cast<uint32_t>((sf01 >> 8) & 0xFFu) << (kb * 8));
            }
            sfa = (t4 == 0) ? sf0_packed : ((t4 == 1) ? sf1_packed : 0u);
            pa0 = transpose_quad_4bytes(p0b[0], p0b[1], p0b[2], p0b[3], base_lane, perm_sel_lo);
            pa1 = transpose_quad_4bytes(p1b[0], p1b[1], p1b[2], p1b[3], base_lane, perm_sel_lo);
            pa2 = transpose_quad_4bytes(p0b[4], p0b[5], p0b[6], p0b[7], base_lane, perm_sel_lo);
            pa3 = transpose_quad_4bytes(p1b[4], p1b[5], p1b[6], p1b[7], base_lane, perm_sel_lo);
        };

        uint32_t pA0, pA1, pA2, pA3, sfA, pB0, pB1, pB2, pB3, sfB;
        do_softmax_per16(sA, oA, mA0, mA1, lA0, lA1, pA0, pA1, pA2, pA3, sfA);
        do_softmax_per16(sB, oB, mB0, mB1, lB0, lB1, pB0, pB1, pB2, pB3, sfB);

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

    // 4. Write output with optional Smooth-V epilogue (`+ V_mean[bh, d]`)!
    const int64_t o_blk_base = (static_cast<int64_t>(bh) * num_q128 + q_blk) * 128 * 128;
    const __nv_bfloat162* vm2 = (V_mean != nullptr)
        ? reinterpret_cast<const __nv_bfloat162*>(V_mean + static_cast<int64_t>(bh) * 128)
        : nullptr;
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
}

// ----------------------------------------------------------------------------
// PyTorch Bindings
// ----------------------------------------------------------------------------
std::vector<torch::Tensor> fused_pool_quant_qk_pair(torch::Tensor q_cube, torch::Tensor k_cube) {
    int bh = q_cube.size(0), num_cubes = q_cube.size(1), cube_size = q_cube.size(2);
    auto u8_opts = q_cube.options().dtype(torch::kUInt8);
    auto q_fp4  = torch::empty({bh, num_cubes, cube_size, 64}, u8_opts);
    auto q_sf   = torch::empty({bh, num_cubes, cube_size, 8},  u8_opts);
    auto q_pool = torch::empty({bh, num_cubes, 128}, q_cube.options());
    auto k_fp4  = torch::empty({bh, num_cubes, cube_size, 64}, u8_opts);
    auto k_sf   = torch::empty({bh, num_cubes, cube_size, 8},  u8_opts);
    auto k_pool = torch::empty({bh, num_cubes, 128}, k_cube.options());

    dim3 grid(num_cubes, bh, 2);
    fused_pool_quant_qk_pair_kernel<<<grid, 256>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_cube.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(k_cube.data_ptr<at::BFloat16>()),
        q_fp4.data_ptr<uint8_t>(), q_sf.data_ptr<uint8_t>(),
        reinterpret_cast<__nv_bfloat16*>(q_pool.data_ptr<at::BFloat16>()),
        k_fp4.data_ptr<uint8_t>(), k_sf.data_ptr<uint8_t>(),
        reinterpret_cast<__nv_bfloat16*>(k_pool.data_ptr<at::BFloat16>()),
        num_cubes, cube_size
    );
    return {q_fp4, q_sf, q_pool, k_fp4, k_sf, k_pool};
}

std::vector<torch::Tensor> quant_transpose_v_nvfp4(torch::Tensor v_cube) {
    int bh = v_cube.size(0), num_cubes = v_cube.size(1), cube_size = v_cube.size(2);
    int chunks_per_cube = cube_size / 64;
    auto u8_opts = v_cube.options().dtype(torch::kUInt8);
    auto v_fp4 = torch::empty({bh, num_cubes, chunks_per_cube, 128, 32}, u8_opts);
    auto v_sf  = torch::empty({bh, num_cubes, chunks_per_cube, 128, 4},  u8_opts);

    dim3 grid(num_cubes * chunks_per_cube, bh);
    quant_transpose_v_nvfp4_kernel<<<grid, 128>>>(
        reinterpret_cast<const __nv_bfloat16*>(v_cube.data_ptr<at::BFloat16>()),
        v_fp4.data_ptr<uint8_t>(), v_sf.data_ptr<uint8_t>(),
        num_cubes, chunks_per_cube
    );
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
    int bh = q_fp4.size(0), num_cubes = q_fp4.size(1), cube_size = q_fp4.size(2);
    int topk = topk_idx.size(2);
    auto out = torch::empty({bh, num_cubes, cube_size, 128}, q_fp4.options().dtype(torch::kBFloat16));
    auto o_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    float sc = static_cast<float>(sm_scale);

    if (variant == 0) {
        // v5A: BM=128, 4w, 2 CTA/SM, 3-stage 1-barrier, LOG2_6 fused
        dim3 grid(num_cubes * (cube_size / 128), bh);
        vsqa_v5_2q_1bar_kernel<4, 3, 2><<<grid, 128>>>(
            q_fp4.data_ptr<uint8_t>(), q_sf.data_ptr<uint8_t>(),
            k_fp4.data_ptr<uint8_t>(), k_sf.data_ptr<uint8_t>(),
            v_fp4.data_ptr<uint8_t>(), v_sf.data_ptr<uint8_t>(),
            topk_idx.data_ptr<int32_t>(), o_ptr, num_cubes, cube_size, topk, sc
        );
    } else if (variant == 1) {
        // v5B: BM=128, 4w, 2 CTA/SM, 4-stage 1-barrier (48KB SMEM), LOG2_6 fused
        dim3 grid(num_cubes * (cube_size / 128), bh);
        vsqa_v5_2q_1bar_kernel<4, 4, 2><<<grid, 128>>>(
            q_fp4.data_ptr<uint8_t>(), q_sf.data_ptr<uint8_t>(),
            k_fp4.data_ptr<uint8_t>(), k_sf.data_ptr<uint8_t>(),
            v_fp4.data_ptr<uint8_t>(), v_sf.data_ptr<uint8_t>(),
            topk_idx.data_ptr<int32_t>(), o_ptr, num_cubes, cube_size, topk, sc
        );
    } else if (variant == 2) {
        // v5C: BM=256 (1 CTA/cube for 720p!), 8w, 1 CTA/SM, 3-stage 1-barrier, LOG2_6 fused
        int qb = (cube_size >= 256) ? (cube_size / 256) : 1;
        dim3 grid(num_cubes * qb, bh);
        vsqa_v5_2q_1bar_kernel<8, 3, 1><<<grid, 256>>>(
            q_fp4.data_ptr<uint8_t>(), q_sf.data_ptr<uint8_t>(),
            k_fp4.data_ptr<uint8_t>(), k_sf.data_ptr<uint8_t>(),
            v_fp4.data_ptr<uint8_t>(), v_sf.data_ptr<uint8_t>(),
            topk_idx.data_ptr<int32_t>(), o_ptr, num_cubes, cube_size, topk, sc
        );
    } else {
        // v5D: BM=256 (1 CTA/cube for 720p!), 8w, 1 CTA/SM, 4-stage 1-barrier (48KB SMEM), LOG2_6 fused
        int qb = (cube_size >= 256) ? (cube_size / 256) : 1;
        dim3 grid(num_cubes * qb, bh);
        vsqa_v5_2q_1bar_kernel<8, 4, 1><<<grid, 256>>>(
            q_fp4.data_ptr<uint8_t>(), q_sf.data_ptr<uint8_t>(),
            k_fp4.data_ptr<uint8_t>(), k_sf.data_ptr<uint8_t>(),
            v_fp4.data_ptr<uint8_t>(), v_sf.data_ptr<uint8_t>(),
            topk_idx.data_ptr<int32_t>(), o_ptr, num_cubes, cube_size, topk, sc
        );
    }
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
    int bh = topk_idx.size(0);
    int num_q128 = topk_idx.size(1);
    int topk_k64 = topk_idx.size(2);
    int num_k64 = v_fp4.size(1);
    auto out = torch::empty({bh, num_q128, 128, 128}, q_fp4.options().dtype(torch::kBFloat16));
    const __nv_bfloat16* vm_ptr = v_mean_opt.has_value()
        ? reinterpret_cast<const __nv_bfloat16*>(v_mean_opt.value().data_ptr<at::BFloat16>())
        : nullptr;

    dim3 grid(num_q128, bh);
    vsqa_v6_sla_128x64_kernel<3><<<grid, 128>>>(
        q_fp4.data_ptr<uint8_t>(), q_sf.data_ptr<uint8_t>(),
        k_fp4.data_ptr<uint8_t>(), k_sf.data_ptr<uint8_t>(),
        v_fp4.data_ptr<uint8_t>(), v_sf.data_ptr<uint8_t>(),
        vm_ptr,
        topk_idx.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        num_q128, num_k64, topk_k64, static_cast<float>(sm_scale)
    );
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
    return out;
}

} // namespace open_vsqa

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_pool_quant_qk_pair", &open_vsqa::fused_pool_quant_qk_pair, "Single-launch Q+K fused cube-pool + NVFP4 quant");
    m.def("quant_transpose_v_nvfp4", &open_vsqa::quant_transpose_v_nvfp4, "Transposed NVFP4 quant/pack for V");
    m.def("vsqa_fine_nvfp4_variant", &open_vsqa::vsqa_fine_nvfp4_variant, "Native sm_120a NVFP4 sparse attention v5 variants");
    m.def("vsqa_v6_sla_128x64", &open_vsqa::vsqa_v6_sla_128x64, "v6 Quality-Maximized 128x64 SLA + Per-16 P Scale + Smooth-V Epilogue");
}
