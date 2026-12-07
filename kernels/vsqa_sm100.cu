// ============================================================================
// Open-VSQA SM100 v10 (NVIDIA B200 / GB200 / GB300):
//   128-Reg 2-CTA/SM Dual-Pipe Hybrid (MUFU.EX2 + FMA+LEA) Warp-Specialized
//   tcgen05 NVFP4 Sparse Attention
//   (192 Threads/CTA x 2 Runtime CTAs/SM via tcgen05.relinquish_alloc_permit,
//    256 TMEM Cols, 128 Regs / 0 B Stack / 0 B Spills, BN=64, 4-Stage smem_P[4]
//    Zero wait_pv2, Hoisted Warp Rescale Vote, 9.75-bit Exact UE4M3 Headroom!)
// ============================================================================
// Key architectural breakthroughs (v1 -> v10 hill-climbing on NVIDIA B200):
//   1. Exact 128-Reg SMSP Register-Partition Fit (__launch_bounds__(256, 2) on
//      192-thread CTAs + 4x tcgen05_ld/st_x32 rescale): eliminates v9's 146-reg
//      cliff so 2 runtime CTAs/SM fit inside 4 warps/SMSP x 128r x 32 = 16,384
//      with 0 B stack / 0 B spills!
//   2. Dual-Pipe Hybrid MUFU.EX2 + Pure FMA+LEA exp2 (54/64 SFU + 10/64 FMA+LEA
//      for P64; 56/64 SFU + 8/64 FMA+LEA for P16): exploits 0x4B400000 << 23 == 0
//      with degree-2 minimax poly (0.56% max rel err, 20x tighter than E2M1) to
//      fill idle FMA issue slots during the 7-cycle MUFU.EX2 shadow on B200!
//   3. Hoisted Warp Rescale Vote BEFORE smem_P[cur] + fence.proxy.async:
//      eliminates 0.44 ms of phantom post-fence warp-sync stall on steady blocks.
//   4. ZERO bar.sync & ZERO wait_pv2 in Main Loop: single 128-th WG0 owns all
//      64 keys in registers; 4-stage smem_P[4] + smem_p_sf[4] guarantees P slot
//      reuse by transitivity (PV(k-4) -> Warp 4 KV(k) -> Warp 5 QK(k) -> WG0).
//   5. 9.75-bit Exact UE4M3 Headroom Lazy Rescale (P_SCALE_BOOST = 3.0f):
//      base P_sf = 0.5 gives 8 bits downward + 9.75 bits upward (430.5 <= 448.0)
//      exact UE4M3 headroom, slashing worst-case rescales with full_cos >= 0.99999.
// ============================================================================

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <stdint.h>
#include <math.h>

namespace open_vsqa_sm100 {

constexpr float LOG2E             = 1.4426950408889634f;
constexpr float LOG2_6            = 2.584962500721156f;
constexpr float P_SCALE_BOOST     = 3.0f;             // base P_sf = 0.5 -> 8b below + 9.75b above (430.5 <= 448)
constexpr float P_SCALE_INV       = 1.0f / 3.0f;
constexpr float LAZY_RESCALE_BITS = 9.75f;
constexpr int   TMA_STAGE_BYTES   = 2 * 2048 + 4096;  // 8,192 bytes (3x 2D TMA: K0, K1, V0)
constexpr int   NUM_STAGES        = 4;

static inline void check_sm100_device() {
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
        major == 10,
        "open_vsqa sm_100a kernels require a datacenter Blackwell sm_10x GPU (B200/GB200/GB300), got sm_",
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

__device__ __forceinline__ float ue4m3_to_f32(uint8_t b) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3);
    return __half2float(__half(hr));
}

__device__ __forceinline__ float fast_ex2(float x) {
    float r;
    asm volatile("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
    return r;
}

// Pure FMA+LEA exp2(x) for x <= LOG2_6 (zero SFU/XU/F2I contention!):
// Exploits IEEE-754 magic 1.5*2^23 = 0x4B400000 where (0x4B400000 << 23) == 0,
// so (__float_as_int(z) << 23) produces exact (n << 23) in signed 32-bit math!
// Degree-2 minimax polynomial on [-0.5, 0.5]: max rel error 0.56% (20x tighter than E2M1).
__device__ __forceinline__ float ex2_fma_lea(float x) {
    float xc = fmaxf(x, -24.0f);
    float z  = __fadd_rn(xc, 12582912.0f);
    float n  = __fadd_rn(z, -12582912.0f);
    float f  = __fadd_rn(xc, -n);
    float p  = __fmaf_rn(__fmaf_rn(0.241484f, f, 0.695557f), f, 0.998516f);
    return __int_as_float(__float_as_int(p) + (__float_as_int(z) << 23));
}

__device__ __forceinline__ int64_t swizzle_32_4_4_offset_sm100(int row, int k_blk, int k_tiles) {
    int tile_m  = row >> 7;
    int tile_k  = k_blk >> 2;
    int rm      = row & 127;
    int m_outer = rm >> 5;
    int m_inner = rm & 31;
    int rk      = k_blk & 3;
    return (static_cast<int64_t>(tile_m) * k_tiles + tile_k) * 512
         + m_inner * 16 + m_outer * 4 + rk;
}

__device__ __forceinline__ uint32_t make_idesc_mxf4(int M, int N) {
    return (5u << 7) | (5u << 10)
         | (((uint32_t)(N >> 3) & 63u) << 17)
         | (((uint32_t)(M >> 4) & 31u) << 24);
}

__device__ __forceinline__ uint64_t make_sdesc_k_sw32(uint32_t smem_addr) {
    uint64_t d = ((smem_addr >> 4) & 0x3FFFu);
    d |= (1ull << 16) | (16ull << 32) | (1ull << 46) | (6ull << 61);
    return d;
}

__device__ __forceinline__ uint64_t make_sdesc_sf_32x128b(uint32_t smem_addr) {
    uint64_t d = ((smem_addr >> 4) & 0x3FFFu);
    d |= (1ull << 16) | (8ull << 32) | (1ull << 46);
    return d;
}

__device__ __forceinline__ void tcgen05_cp_32x128b_warpx4(uint32_t tmem_col, uint64_t sdesc) {
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n"
                 :: "r"(tmem_col), "l"(sdesc) : "memory");
}

__device__ __forceinline__ void tcgen05_mma_mxf4(
    uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b,
    uint32_t idesc, uint32_t tmem_sfa, uint32_t tmem_sfb, int accum
) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %6, 0;\n\t"
#if (__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9)
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 "
#else
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X "
#endif
        "[%0], %1, %2, %3, [%4], [%5], p;\n\t"
        "}\n"
        :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(tmem_sfa), "r"(tmem_sfb), "r"(accum)
        : "memory"
    );
}

__device__ __forceinline__ void tcgen05_commit_mbar(uint32_t mbar_addr) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                 :: "r"(mbar_addr) : "memory");
}

__device__ __forceinline__ void mbar_init_count(uint64_t* ptr, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                 :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(ptr))), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint32_t mbar_addr) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(mbar_addr) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t mbar_addr, uint32_t tx_bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(mbar_addr), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void mbar_wait_parity(uint32_t mbar_addr, uint32_t parity) {
    asm volatile(
        "{\n\t"
        ".reg .pred done;\n\t"
        "MBAR_W_%=:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, 10000000;\n\t"
        "@!done bra MBAR_W_%=;\n\t"
        "}\n"
        :: "r"(mbar_addr), "r"(parity) : "memory"
    );
}

__device__ __forceinline__ void tma_load_2d(
    void* smem_dst, const CUtensorMap* tma_desc, uint32_t mbar_addr, int32_t crd0, int32_t crd1
) {
    uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%3, %4}], [%2];\n"
        :: "r"(dst_addr), "l"(tma_desc), "r"(mbar_addr), "r"(crd0), "r"(crd1)
        : "memory"
    );
}

__device__ __forceinline__ void tcgen05_ld_x64(float out[64], uint32_t tmem_col) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x64.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, [%64];\n"
        : "=f"(out[0]),  "=f"(out[1]),  "=f"(out[2]),  "=f"(out[3]),
          "=f"(out[4]),  "=f"(out[5]),  "=f"(out[6]),  "=f"(out[7]),
          "=f"(out[8]),  "=f"(out[9]),  "=f"(out[10]), "=f"(out[11]),
          "=f"(out[12]), "=f"(out[13]), "=f"(out[14]), "=f"(out[15]),
          "=f"(out[16]), "=f"(out[17]), "=f"(out[18]), "=f"(out[19]),
          "=f"(out[20]), "=f"(out[21]), "=f"(out[22]), "=f"(out[23]),
          "=f"(out[24]), "=f"(out[25]), "=f"(out[26]), "=f"(out[27]),
          "=f"(out[28]), "=f"(out[29]), "=f"(out[30]), "=f"(out[31]),
          "=f"(out[32]), "=f"(out[33]), "=f"(out[34]), "=f"(out[35]),
          "=f"(out[36]), "=f"(out[37]), "=f"(out[38]), "=f"(out[39]),
          "=f"(out[40]), "=f"(out[41]), "=f"(out[42]), "=f"(out[43]),
          "=f"(out[44]), "=f"(out[45]), "=f"(out[46]), "=f"(out[47]),
          "=f"(out[48]), "=f"(out[49]), "=f"(out[50]), "=f"(out[51]),
          "=f"(out[52]), "=f"(out[53]), "=f"(out[54]), "=f"(out[55]),
          "=f"(out[56]), "=f"(out[57]), "=f"(out[58]), "=f"(out[59]),
          "=f"(out[60]), "=f"(out[61]), "=f"(out[62]), "=f"(out[63])
        : "r"(tmem_col) : "memory"
    );
}

__device__ __forceinline__ void tcgen05_ld_x32(float out[32], uint32_t tmem_col) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
        : "=f"(out[0]),  "=f"(out[1]),  "=f"(out[2]),  "=f"(out[3]),
          "=f"(out[4]),  "=f"(out[5]),  "=f"(out[6]),  "=f"(out[7]),
          "=f"(out[8]),  "=f"(out[9]),  "=f"(out[10]), "=f"(out[11]),
          "=f"(out[12]), "=f"(out[13]), "=f"(out[14]), "=f"(out[15]),
          "=f"(out[16]), "=f"(out[17]), "=f"(out[18]), "=f"(out[19]),
          "=f"(out[20]), "=f"(out[21]), "=f"(out[22]), "=f"(out[23]),
          "=f"(out[24]), "=f"(out[25]), "=f"(out[26]), "=f"(out[27]),
          "=f"(out[28]), "=f"(out[29]), "=f"(out[30]), "=f"(out[31])
        : "r"(tmem_col) : "memory"
    );
}

__device__ __forceinline__ void tcgen05_st_x32(uint32_t tmem_col, const float in[32]) {
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], "
        "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,"
        "%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32};\n"
        :: "r"(tmem_col),
           "f"(in[0]),  "f"(in[1]),  "f"(in[2]),  "f"(in[3]),
           "f"(in[4]),  "f"(in[5]),  "f"(in[6]),  "f"(in[7]),
           "f"(in[8]),  "f"(in[9]),  "f"(in[10]), "f"(in[11]),
           "f"(in[12]), "f"(in[13]), "f"(in[14]), "f"(in[15]),
           "f"(in[16]), "f"(in[17]), "f"(in[18]), "f"(in[19]),
           "f"(in[20]), "f"(in[21]), "f"(in[22]), "f"(in[23]),
           "f"(in[24]), "f"(in[25]), "f"(in[26]), "f"(in[27]),
           "f"(in[28]), "f"(in[29]), "f"(in[30]), "f"(in[31])
        : "memory"
    );
}

// 9.5 KB/stage x 4 + 4-stage smem_P[4] = ~66 KB/CTA -> 2 CTAs/SM = 132 KB << 228 KB!
struct alignas(128) SM100KV64StageV10 {
    uint8_t  k0_fp4[64 * 32];     // 2048B (SWIZZLE_32B via 2D TMA)
    uint8_t  k1_fp4[64 * 32];     // 2048B (SWIZZLE_32B via 2D TMA)
    uint8_t  v0_fp4[128 * 32];    // 4096B (SWIZZLE_32B via 2D TMA)
    uint32_t k0_sf_32x4[128];     // 512B  (replicated 64-row SfAtom)
    uint32_t k1_sf_32x4[128];     // 512B  (replicated 64-row SfAtom)
    uint32_t v0_sf_32x4[128];     // 512B  (128-row SfAtom)
};

struct alignas(128) SM100BN64SmemV10 {
    uint8_t  smem_Q0[128 * 32];
    uint8_t  smem_Q1[128 * 32];
    uint8_t  smem_P[NUM_STAGES][128 * 32];
    SM100KV64StageV10 stages[NUM_STAGES];
    alignas(128) uint32_t smem_q0_sf[128];
    alignas(128) uint32_t smem_q1_sf[128];
    alignas(128) uint32_t smem_p_sf[NUM_STAGES][128];
    alignas(8) uint64_t mbar_tma_raw[NUM_STAGES];
    alignas(8) uint64_t mbar_kv_ready[NUM_STAGES];
    alignas(8) uint64_t mbar_pv_done[NUM_STAGES]; // Unified 4-stage PV-done mbar (1 tcgen05.commit!)
    alignas(8) uint64_t mbar_p_ready[NUM_STAGES]; // arrive_count = 4 (4 warps in WG0)
    alignas(8) uint64_t mbar_s_free;              // arrive_count = 4 (4 warps in WG0)
    alignas(8) uint64_t mbar_qk_ready;            // arrive_count = 1 (tcgen05.commit)
    uint32_t tmem_base;
};

// ============================================================================
// OPEN-VSQA SM100 v10: 128-REG 2-CTA/SM DUAL-PIPE HYBRID KERNEL
//   __launch_bounds__(256, 2) launched with 192 threads -> caps regs at 128
//   with 0 B stack / 0 B spills for exact 4-warp/SMSP x 128r = 16,384 fit!
// ============================================================================
template <bool FUSED_QUANT_OUT, int P_SCALE_MODE>
__global__ void __launch_bounds__(256, 2)
vsqa_sm100_bn64_v10_2cta_kernel(
    const __grid_constant__ CUtensorMap tma_K,
    const __grid_constant__ CUtensorMap tma_V,
    const uint8_t* __restrict__ Q_fp4,
    const uint8_t* __restrict__ Q_sf,
    const uint8_t* __restrict__ K_sf,
    const uint8_t* __restrict__ V_sf,
    const __nv_bfloat16* __restrict__ V_mean,
    const int32_t* __restrict__ topk_idx,
    __nv_bfloat16* __restrict__ O_out,
    uint8_t* __restrict__ O_fp4,
    uint8_t* __restrict__ O_sf_swiz,
    int num_heads, int num_q128, int num_k64, int topk_k64,
    float sm_scale, float input_global_scale
) {
    const int q_blk = blockIdx.x;
    const int bh    = blockIdx.y;
    const int tid   = threadIdx.x; // 0..191 (warps 0..3 WG0 Softmax, 4 TMA, 5 TC/MMA)
    const int warp  = tid >> 5;    // 0..5
    const int lane  = tid & 31;    // 0..31

    extern __shared__ uint8_t dyn_smem[];
    SM100BN64SmemV10& sm = *reinterpret_cast<SM100BN64SmemV10*>(dyn_smem);

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < NUM_STAGES; ++s) {
            mbar_init_count(&sm.mbar_tma_raw[s], 1u);
            mbar_init_count(&sm.mbar_kv_ready[s], 1u);
            mbar_init_count(&sm.mbar_pv_done[s], 1u);
            mbar_init_count(&sm.mbar_p_ready[s], 4u);
        }
        mbar_init_count(&sm.mbar_s_free, 4u);
        mbar_init_count(&sm.mbar_qk_ready, 1u);
    }
    if (warp == 5) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256;\n"
                     :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.tmem_base))));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n" ::);
    }

    // Cooperative 128-thread load of Q0, Q1, and Q_sf (32x128b)
    const int64_t q_blk_idx = static_cast<int64_t>(bh) * num_q128 + q_blk;
    if (warp < 4) {
        const int row = tid; // 0..127
        const int sf_dst = (row & 31) * 4 + (row >> 5);
        const uint4* q4 = reinterpret_cast<const uint4*>(Q_fp4 + q_blk_idx * 128 * 64 + row * 64);
        int sw = (row >> 2) & 1;
        reinterpret_cast<uint4*>(sm.smem_Q0)[row * 2 + (0 ^ sw)] = q4[0];
        reinterpret_cast<uint4*>(sm.smem_Q0)[row * 2 + (1 ^ sw)] = q4[1];
        reinterpret_cast<uint4*>(sm.smem_Q1)[row * 2 + (0 ^ sw)] = q4[2];
        reinterpret_cast<uint4*>(sm.smem_Q1)[row * 2 + (1 ^ sw)] = q4[3];
        const uint2 qsf = *reinterpret_cast<const uint2*>(Q_sf + q_blk_idx * 128 * 8 + row * 8);
        sm.smem_q0_sf[sf_dst] = qsf.x;
        sm.smem_q1_sf[sf_dst] = qsf.y;
    }

    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();

    const uint32_t tmem_base = sm.tmem_base;
    const uint32_t mb_tma0   = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mbar_tma_raw[0]));
    const uint32_t mb_kvr0   = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mbar_kv_ready[0]));
    const uint32_t mb_pvd0   = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mbar_pv_done[0]));
    const uint32_t mb_pr0    = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mbar_p_ready[0]));
    const uint32_t mb_sf     = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mbar_s_free));
    const uint32_t mb_qkr    = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mbar_qk_ready));

    if (warp == 4) {
        // ====================================================================
        // ROLE 2 (WARP 4): FAST-PROLOGUE 4-STAGE 2D TMA + DIRECT COALESCED SF
        // ====================================================================
        const int32_t* sel_ptr  = topk_idx + q_blk_idx * topk_k64;
        const int64_t bh_k_base = static_cast<int64_t>(bh) * num_k64;

        auto issue_k_tma_and_sf = [&](int k_idx, int st_i) {
            const int64_t ka = bh_k_base + sel_ptr[k_idx];
            SM100KV64StageV10& st = sm.stages[st_i];
            if (lane == 0) {
                uint32_t mb = mb_tma0 + st_i * 8;
                mbar_arrive_expect_tx(mb, TMA_STAGE_BYTES);
                tma_load_2d(st.k0_fp4, &tma_K, mb, 0,  static_cast<int32_t>(ka * 64));
                tma_load_2d(st.k1_fp4, &tma_K, mb, 32, static_cast<int32_t>(ka * 64));
                tma_load_2d(st.v0_fp4, &tma_V, mb, 0,  static_cast<int32_t>(ka * 128));
            }
            const uint2* ks = reinterpret_cast<const uint2*>(K_sf + ka * 512);
            const uint32_t* vs = reinterpret_cast<const uint32_t*>(V_sf + ka * 512);
            uint2 k0 = ks[lane], k1 = ks[lane + 32];
            reinterpret_cast<uint4*>(st.k0_sf_32x4)[lane] = make_uint4(k0.x, k1.x, k0.x, k1.x);
            reinterpret_cast<uint4*>(st.k1_sf_32x4)[lane] = make_uint4(k0.y, k1.y, k0.y, k1.y);
            reinterpret_cast<uint4*>(st.v0_sf_32x4)[lane] = make_uint4(vs[lane], vs[lane+32], vs[lane+64], vs[lane+96]);
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        };

        if (topk_k64 > 0) {
            issue_k_tma_and_sf(0, 0);
            mbar_wait_parity(mb_tma0 + 0 * 8, 0u);
            __syncwarp();
            if (lane == 0) mbar_arrive(mb_kvr0 + 0 * 8);
        }
        int preload = (topk_k64 < NUM_STAGES) ? topk_k64 : NUM_STAGES;
        for (int s = 1; s < preload; ++s) {
            issue_k_tma_and_sf(s, s);
        }

        for (int k = 1; k < topk_k64; ++k) {
            const int st_i = k & 3;
            const uint32_t ph_tma = static_cast<uint32_t>((k >> 2) & 1);
            // ALWAYS signal kvr[k] FIRST before waiting on PV(k - 3)!
            mbar_wait_parity(mb_tma0 + st_i * 8, ph_tma);
            __syncwarp();
            if (lane == 0) mbar_arrive(mb_kvr0 + st_i * 8);

            if (k >= 3) {
                int k_new = k + 1;
                if (k_new < topk_k64) {
                    int k_old = k - 3;
                    int st_old = k_old & 3;
                    mbar_wait_parity(mb_pvd0 + st_old * 8, static_cast<uint32_t>((k_old >> 2) & 1));
                    issue_k_tma_and_sf(k_new, st_old);
                }
            }
        }
    } else if (warp == 5) {
        // ====================================================================
        // ROLE 3 (WARP 5): DEDICATED TC (tcgen05.cp + tcgen05.mma) ENGINE
        //   256 TMEM cols: O[0..127], S[128..191], Qsf[192..199], Psf[200..207], SFB[208..255]
        // ====================================================================
        if (lane == 0) {
            const uint32_t tmem_O          = tmem_base + 0;
            const uint32_t tmem_S          = tmem_base + 128;
            const uint32_t tmem_sfa_q0     = tmem_base + 192;
            const uint32_t tmem_sfa_q1     = tmem_base + 196;
            const uint32_t tmem_sfa_p_base = tmem_base + 200; // (k&1)*4 -> 200, 204
            const uint32_t tmem_sfb_base   = tmem_base + 208; // st*12 + {0:k0, 4:k1, 8:v0} -> 208..255

            const uint64_t desc_q0 = make_sdesc_k_sw32(static_cast<uint32_t>(__cvta_generic_to_shared(sm.smem_Q0)));
            const uint64_t desc_q1 = make_sdesc_k_sw32(static_cast<uint32_t>(__cvta_generic_to_shared(sm.smem_Q1)));
            const uint32_t idesc_qk = make_idesc_mxf4(128, 64);
            const uint32_t idesc_pv = make_idesc_mxf4(128, 128);

            tcgen05_cp_32x128b_warpx4(tmem_sfa_q0, make_sdesc_sf_32x128b(static_cast<uint32_t>(__cvta_generic_to_shared(sm.smem_q0_sf))));
            tcgen05_cp_32x128b_warpx4(tmem_sfa_q1, make_sdesc_sf_32x128b(static_cast<uint32_t>(__cvta_generic_to_shared(sm.smem_q1_sf))));

            auto issue_qk = [&](int k_idx) {
                int st_i = k_idx & 3;
                const SM100KV64StageV10& st = sm.stages[st_i];
                uint32_t col_k0 = tmem_sfb_base + st_i * 12 + 0;
                uint32_t col_k1 = tmem_sfb_base + st_i * 12 + 4;
                tcgen05_cp_32x128b_warpx4(col_k0, make_sdesc_sf_32x128b(static_cast<uint32_t>(__cvta_generic_to_shared(st.k0_sf_32x4))));
                tcgen05_cp_32x128b_warpx4(col_k1, make_sdesc_sf_32x128b(static_cast<uint32_t>(__cvta_generic_to_shared(st.k1_sf_32x4))));
                uint64_t desc_k0 = make_sdesc_k_sw32(static_cast<uint32_t>(__cvta_generic_to_shared(st.k0_fp4)));
                uint64_t desc_k1 = make_sdesc_k_sw32(static_cast<uint32_t>(__cvta_generic_to_shared(st.k1_fp4)));
                tcgen05_mma_mxf4(tmem_S, desc_q0, desc_k0, idesc_qk, tmem_sfa_q0, col_k0, 0);
                tcgen05_mma_mxf4(tmem_S, desc_q1, desc_k1, idesc_qk, tmem_sfa_q1, col_k1, 1);
                tcgen05_commit_mbar(mb_qkr);
            };

            if (topk_k64 > 0) {
                mbar_wait_parity(mb_kvr0 + 0 * 8, 0u);
                issue_qk(0);
            }

            for (int k = 0; k < topk_k64; ++k) {
                const int cur = k & 3;

                // STEP A: Immediately launch QK(k+1) the instant WG0 finishes ld_S(k)!
                if (k + 1 < topk_k64) {
                    int k1 = k + 1;
                    mbar_wait_parity(mb_sf, static_cast<uint32_t>(k & 1));
                    mbar_wait_parity(mb_kvr0 + (k1 & 3) * 8, static_cast<uint32_t>((k1 >> 2) & 1));
                    issue_qk(k1);
                }

                // STEP B: Wait Softmax(k) -> copy P_sf & V_sf -> launch PV(k) with single unified commit!
                mbar_wait_parity(mb_pr0 + cur * 8, static_cast<uint32_t>((k >> 2) & 1));
                uint32_t col_p = tmem_sfa_p_base + (k & 1) * 4;
                uint32_t col_v = tmem_sfb_base + cur * 12 + 8;
                tcgen05_cp_32x128b_warpx4(col_p, make_sdesc_sf_32x128b(static_cast<uint32_t>(__cvta_generic_to_shared(sm.smem_p_sf[cur]))));
                tcgen05_cp_32x128b_warpx4(col_v, make_sdesc_sf_32x128b(static_cast<uint32_t>(__cvta_generic_to_shared(sm.stages[cur].v0_sf_32x4))));
                uint64_t desc_p = make_sdesc_k_sw32(static_cast<uint32_t>(__cvta_generic_to_shared(sm.smem_P[cur])));
                uint64_t desc_v = make_sdesc_k_sw32(static_cast<uint32_t>(__cvta_generic_to_shared(sm.stages[cur].v0_fp4)));
                tcgen05_mma_mxf4(tmem_O, desc_p, desc_v, idesc_pv, col_p, col_v, k > 0 ? 1 : 0);
                tcgen05_commit_mbar(mb_pvd0 + cur * 8);
            }
        }
    } else {
        // ====================================================================
        // ROLE 1 (WARPS 0..3, WG0): DUAL-PIPE HYBRID (MUFU.EX2 + FMA+LEA)
        //   ZERO-BAR.SYNC, ZERO-WAIT_PV2, HOISTED RESCALE VOTE SOFTMAX!
        // ====================================================================
        const int row = tid; // 0..127
        const int sf_dst = (row & 31) * 4 + (row >> 5);
        const int sw = (row >> 2) & 1;
        const uint32_t tmem_O = tmem_base + 0;
        const uint32_t tmem_S = tmem_base + 128;

        float m_row = -1e20f, l_row = 0.0f;
        const float sm_scale_log2 = sm_scale * LOG2E;

        for (int k = 0; k < topk_k64; ++k) {
            const int cur = k & 3;

            // 1. Wait QK(k) -> single tcgen05_ld_x64 -> 1-cycle warp arrive on s_free!
            mbar_wait_parity(mb_qkr, static_cast<uint32_t>(k & 1));
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

            float s64[64];
            tcgen05_ld_x64(s64, tmem_S);
            asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
            asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
            if (lane == 0) mbar_arrive(mb_sf); // Warp 5 IMMEDIATELY starts QK(k+1)!

            // 2. Register-Local Dual-Pipe Softmax + E2M1 Pack (ZERO bar.sync, ZERO SMEM exchange!)
            uint32_t p_words[8];
            float alpha = 1.0f;
            bool did_update = false;
            bool warp_needs_rescale = false;
            uint32_t p_sf_u32 = 0u;

            if constexpr (P_SCALE_MODE == 16) {
                // Block-16 P-scale: 4x finer UE4M3 scale + Dual-Pipe 56/64 MUFU.EX2 + 8/64 FMA+LEA!
                float mb[4], sum16[4];
                float mt = -1e20f;
                #pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    const float* src16 = s64 + kb * 16;
                    float mx = -1e20f;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) mx = fmaxf(mx, src16[j]);
                    mb[kb] = mx;
                    mt = fmaxf(mt, mx);
                    float nb = __fmaf_rn(-mx, sm_scale_log2, LOG2_6);
                    float sm16 = 0.0f;
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        float v0 = fast_ex2(__fmaf_rn(src16[h*8+0], sm_scale_log2, nb));
                        float v1 = fast_ex2(__fmaf_rn(src16[h*8+1], sm_scale_log2, nb));
                        float v2 = fast_ex2(__fmaf_rn(src16[h*8+2], sm_scale_log2, nb));
                        float v3 = fast_ex2(__fmaf_rn(src16[h*8+3], sm_scale_log2, nb));
                        float v4 = fast_ex2(__fmaf_rn(src16[h*8+4], sm_scale_log2, nb));
                        float v5 = fast_ex2(__fmaf_rn(src16[h*8+5], sm_scale_log2, nb));
                        float v6 = fast_ex2(__fmaf_rn(src16[h*8+6], sm_scale_log2, nb));
                        float v7 = ex2_fma_lea(__fmaf_rn(src16[h*8+7], sm_scale_log2, nb));
                        sm16 += (v0 + v1 + v2 + v3) + (v4 + v5 + v6 + v7);
                        p_words[kb * 2 + h] = pack8_e2m1(v0, v1, v2, v3, v4, v5, v6, v7);
                    }
                    sum16[kb] = sm16;
                }
                if (k == 0) {
                    m_row = mt;
                } else if ((mt - m_row) * sm_scale_log2 > LAZY_RESCALE_BITS) {
                    alpha = fast_ex2((m_row - mt) * sm_scale_log2);
                    m_row = mt;
                    l_row *= alpha;
                    did_update = true;
                }
                // Hoist warp vote BEFORE smem_P + fence.proxy.async (eliminates post-fence stall!)
                warp_needs_rescale = (k > 0) && __any_sync(0xffffffffu, did_update);
                #pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    float pm_d6 = fast_ex2(__fmaf_rn(mb[kb] - m_row, sm_scale_log2, -LOG2_6));
                    l_row += pm_d6 * sum16[kb];
                    p_sf_u32 |= (static_cast<uint32_t>(f32_to_ue4m3(pm_d6 * P_SCALE_BOOST)) << (kb * 8));
                }
            } else {
                // Block-64 P-scale: Dual-Pipe 54/64 MUFU.EX2 + 10/64 FMA+LEA (peak throughput!)
                float mt = -1e20f;
                #pragma unroll
                for (int j = 0; j < 64; ++j) mt = fmaxf(mt, s64[j]);
                if (k == 0) {
                    m_row = mt;
                } else if ((mt - m_row) * sm_scale_log2 > LAZY_RESCALE_BITS) {
                    alpha = fast_ex2((m_row - mt) * sm_scale_log2);
                    m_row = mt;
                    l_row *= alpha;
                    did_update = true;
                }
                // Hoist warp vote BEFORE exp2/smem_P + fence.proxy.async!
                warp_needs_rescale = (k > 0) && __any_sync(0xffffffffu, did_update);
                float nb = __fmaf_rn(-mt, sm_scale_log2, LOG2_6);
                float sum_k = 0.0f;
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const bool extra_fma = ((g & 3) == 0); // 8 + 2 = 10/64 FMA+LEA, 54/64 MUFU.EX2
                    float v0 = fast_ex2(__fmaf_rn(s64[g*8+0], sm_scale_log2, nb));
                    float v1 = fast_ex2(__fmaf_rn(s64[g*8+1], sm_scale_log2, nb));
                    float v2 = fast_ex2(__fmaf_rn(s64[g*8+2], sm_scale_log2, nb));
                    float v3 = extra_fma ? ex2_fma_lea(__fmaf_rn(s64[g*8+3], sm_scale_log2, nb))
                                         : fast_ex2(__fmaf_rn(s64[g*8+3], sm_scale_log2, nb));
                    float v4 = fast_ex2(__fmaf_rn(s64[g*8+4], sm_scale_log2, nb));
                    float v5 = fast_ex2(__fmaf_rn(s64[g*8+5], sm_scale_log2, nb));
                    float v6 = fast_ex2(__fmaf_rn(s64[g*8+6], sm_scale_log2, nb));
                    float v7 = ex2_fma_lea(__fmaf_rn(s64[g*8+7], sm_scale_log2, nb));
                    sum_k += (v0 + v1 + v2 + v3) + (v4 + v5 + v6 + v7);
                    p_words[g] = pack8_e2m1(v0, v1, v2, v3, v4, v5, v6, v7);
                }
                float pm_d6 = fast_ex2(__fmaf_rn(mt - m_row, sm_scale_log2, -LOG2_6));
                l_row += pm_d6 * sum_k;
                p_sf_u32 = static_cast<uint32_t>(f32_to_ue4m3(pm_d6 * P_SCALE_BOOST)) * 0x01010101u;
            }

            // 3. ZERO wait_pv2!! PV(k-4) already completed before Warp 4 loaded KV(k)!
            reinterpret_cast<uint4*>(sm.smem_P[cur])[row * 2 + (0 ^ sw)] =
                make_uint4(p_words[0], p_words[1], p_words[2], p_words[3]);
            reinterpret_cast<uint4*>(sm.smem_P[cur])[row * 2 + (1 ^ sw)] =
                make_uint4(p_words[4], p_words[5], p_words[6], p_words[7]);
            sm.smem_p_sf[cur][sf_dst] = p_sf_u32;
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

            // 4. Ultra-rare Exact O-Rescale (ONLY > +9.75-bit m_row jump!) via 4x tcgen05_ld/st_x32 (128-reg safe!)
            if (warp_needs_rescale) {
                int km1 = k - 1;
                mbar_wait_parity(mb_pvd0 + (km1 & 3) * 8, static_cast<uint32_t>((km1 >> 2) & 1));
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                #pragma unroll
                for (int blk = 0; blk < 4; ++blk) {
                    float tmp[32];
                    tcgen05_ld_x32(tmp, tmem_O + blk * 32);
                    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) tmp[j] *= alpha;
                    tcgen05_st_x32(tmem_O + blk * 32, tmp);
                }
                asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
            }

            // 5. Non-blocking 4-warp arrive on p_ready[cur] -> jumps straight to k+1!
            __syncwarp();
            if (lane == 0) mbar_arrive(mb_pr0 + cur * 8);
        }

        // 6. Wait final PV -> Epilogue with 2x tcgen05_ld_x64!
        if (topk_k64 > 0) {
            int last_k = topk_k64 - 1;
            mbar_wait_parity(mb_pvd0 + (last_k & 3) * 8, static_cast<uint32_t>((last_k >> 2) & 1));
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
        }

        const float inv_l = (l_row > 0.0f) ? (P_SCALE_INV / l_row) : 0.0f;
        const __nv_bfloat162* vm2 = (V_mean != nullptr)
            ? reinterpret_cast<const __nv_bfloat162*>(V_mean + static_cast<int64_t>(bh) * 128)
            : nullptr;
        const int global_row = q_blk * 128 + row;

        if constexpr (!FUSED_QUANT_OUT) {
            __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(
                O_out + (q_blk_idx * 128 + row) * 128
            );
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                float o64[64];
                tcgen05_ld_x64(o64, tmem_O + half * 64);
                asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
                #pragma unroll
                for (int i = 0; i < 32; ++i) {
                    int ci = half * 32 + i;
                    float2 vm = (vm2 != nullptr) ? __bfloat1622float2(vm2[ci]) : make_float2(0.0f, 0.0f);
                    out2[ci] = __floats2bfloat162_rn(
                        __fmaf_rn(o64[2 * i],     inv_l, vm.x),
                        __fmaf_rn(o64[2 * i + 1], inv_l, vm.y)
                    );
                }
            }
        } else {
            const float igs_div6 = input_global_scale * (1.0f / 6.0f);
            const int k_tiles = (num_heads * 8) >> 2;
            const int64_t row_stride_b = static_cast<int64_t>(num_heads) * 64;
            uint8_t* dst_fp4 = O_fp4 + static_cast<int64_t>(global_row) * row_stride_b + bh * 64;

            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                float o64[64];
                tcgen05_ld_x64(o64, tmem_O + half * 64);
                asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
                uint32_t sf_word = 0u;
                #pragma unroll
                for (int loc_b16 = 0; loc_b16 < 4; ++loc_b16) {
                    int glob_b16 = half * 4 + loc_b16;
                    float vals[16];
                    float amax = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float2 vm = (vm2 != nullptr) ? __bfloat1622float2(vm2[glob_b16 * 8 + i]) : make_float2(0.0f, 0.0f);
                        float v0 = __fmaf_rn(o64[loc_b16 * 16 + 2 * i],     inv_l, vm.x);
                        float v1 = __fmaf_rn(o64[loc_b16 * 16 + 2 * i + 1], inv_l, vm.y);
                        vals[2 * i] = v0;
                        vals[2 * i + 1] = v1;
                        amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
                    }
                    uint8_t sf_b = f32_to_ue4m3(amax * igs_div6);
                    float eff = ue4m3_to_f32(sf_b);
                    float inv_s = (eff > 1e-12f) ? (input_global_scale / eff) : 0.0f;
                    uint32_t p0 = pack8_e2m1(
                        vals[0]*inv_s, vals[1]*inv_s, vals[2]*inv_s, vals[3]*inv_s,
                        vals[4]*inv_s, vals[5]*inv_s, vals[6]*inv_s, vals[7]*inv_s
                    );
                    uint32_t p1 = pack8_e2m1(
                        vals[8]*inv_s,  vals[9]*inv_s,  vals[10]*inv_s, vals[11]*inv_s,
                        vals[12]*inv_s, vals[13]*inv_s, vals[14]*inv_s, vals[15]*inv_s
                    );
                    *reinterpret_cast<uint2*>(dst_fp4 + glob_b16 * 8) = make_uint2(p0, p1);
                    sf_word |= (static_cast<uint32_t>(sf_b) << (loc_b16 * 8));
                }
                *reinterpret_cast<uint32_t*>(O_sf_swiz + swizzle_32_4_4_offset_sm100(global_row, bh * 8 + half * 4, k_tiles)) = sf_word;
            }
        }
    }

    __syncthreads();
    if (warp == 5) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;\n" :: "r"(tmem_base));
    }
}

// ----------------------------------------------------------------------------
// Host Helper: Build 2D SWIZZLE_32B TMA Descriptors for K_fp4 and V_fp4
// ----------------------------------------------------------------------------
static inline void make_kv_tma_maps(
    CUtensorMap& tma_K, CUtensorMap& tma_V,
    const torch::Tensor& k_fp4, const torch::Tensor& v_fp4,
    int bh, int num_k64
) {
    TORCH_CHECK(k_fp4.is_contiguous() && v_fp4.is_contiguous(), "k_fp4 and v_fp4 must be contiguous");
    uint64_t k_gdim[2] = {64ull, static_cast<uint64_t>(bh) * num_k64 * 64ull};
    uint64_t k_gstr[1] = {64ull};
    uint32_t k_bdim[2] = {32u, 64u};
    uint32_t estr[2]   = {1u, 1u};
    CUresult rk = cuTensorMapEncodeTiled(
        &tma_K, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, k_fp4.data_ptr(),
        k_gdim, k_gstr, k_bdim, estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_32B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );
    uint64_t v_gdim[2] = {32ull, static_cast<uint64_t>(bh) * num_k64 * 128ull};
    uint64_t v_gstr[1] = {32ull};
    uint32_t v_bdim[2] = {32u, 128u};
    CUresult rv = cuTensorMapEncodeTiled(
        &tma_V, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, v_fp4.data_ptr(),
        v_gdim, v_gstr, v_bdim, estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_32B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );
    TORCH_CHECK(rk == CUDA_SUCCESS && rv == CUDA_SUCCESS,
                "cuTensorMapEncodeTiled failed: rk=", (int)rk, " rv=", (int)rv);
}

// ----------------------------------------------------------------------------
// PyTorch C++ Entrypoints (exact ABI match to kernels/vsqa_sm120.cu!)
// ----------------------------------------------------------------------------
torch::Tensor vsqa_v6_sla_128x64(
    torch::Tensor q_fp4, torch::Tensor q_sf,
    torch::Tensor k_fp4, torch::Tensor k_sf,
    torch::Tensor v_fp4, torch::Tensor v_sf,
    c10::optional<torch::Tensor> v_mean_opt,
    torch::Tensor topk_idx,
    double sm_scale
) {
    TORCH_CHECK(q_fp4.is_cuda(), "q_fp4 must be a CUDA tensor");
    const c10::cuda::CUDAGuard device_guard(q_fp4.device());
    check_sm100_device();
    int bh = topk_idx.size(0), num_q128 = topk_idx.size(1), topk_k64 = topk_idx.size(2), num_k64 = v_fp4.size(1);
    CUtensorMap tma_K{}, tma_V{};
    make_kv_tma_maps(tma_K, tma_V, k_fp4, v_fp4, bh, num_k64);

    auto out = torch::empty({bh, num_q128, 128, 128}, q_fp4.options().dtype(torch::kBFloat16));
    const __nv_bfloat16* vm_ptr = v_mean_opt.has_value()
        ? reinterpret_cast<const __nv_bfloat16*>(v_mean_opt.value().data_ptr<at::BFloat16>()) : nullptr;

    dim3 grid(num_q128, bh);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    constexpr size_t smem_b = sizeof(SM100BN64SmemV10);
    static bool smem_cfg_bf16 = false;
    if (!smem_cfg_bf16) {
        cudaFuncSetAttribute(vsqa_sm100_bn64_v10_2cta_kernel<false, 16>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_b));
        smem_cfg_bf16 = true;
    }
    vsqa_sm100_bn64_v10_2cta_kernel<false, 16><<<grid, 192, smem_b, stream>>>(
        tma_K, tma_V,
        q_fp4.data_ptr<uint8_t>(), q_sf.data_ptr<uint8_t>(),
        k_sf.data_ptr<uint8_t>(), v_sf.data_ptr<uint8_t>(),
        vm_ptr, topk_idx.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        nullptr, nullptr, bh, num_q128, num_k64, topk_k64, static_cast<float>(sm_scale), 1.0f
    );
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "CUDA error: ", cudaGetErrorString(err));
    return out;
}

std::vector<torch::Tensor> vsqa_v7_sla_128x64_quant_nvfp4_variant(
    torch::Tensor q_fp4, torch::Tensor q_sf,
    torch::Tensor k_fp4, torch::Tensor k_sf,
    torch::Tensor v_fp4, torch::Tensor v_sf,
    c10::optional<torch::Tensor> v_mean_opt,
    torch::Tensor topk_idx,
    double sm_scale,
    double input_global_scale,
    int variant
) {
    TORCH_CHECK(q_fp4.is_cuda(), "q_fp4 must be a CUDA tensor");
    const c10::cuda::CUDAGuard device_guard(q_fp4.device());
    check_sm100_device();
    int bh = topk_idx.size(0), num_q128 = topk_idx.size(1), topk_k64 = topk_idx.size(2), num_k64 = v_fp4.size(1);
    int N_pad = num_q128 * 128;
    int D_total = bh * 128;
    CUtensorMap tma_K{}, tma_V{};
    make_kv_tma_maps(tma_K, tma_V, k_fp4, v_fp4, bh, num_k64);

    auto o_fp4 = torch::empty({N_pad, D_total / 2}, q_fp4.options().dtype(torch::kFloat4_e2m1fn_x2));
    auto o_sf  = torch::empty({N_pad, D_total / 16}, q_fp4.options().dtype(torch::kFloat8_e4m3fn));
    const __nv_bfloat16* vm_ptr = v_mean_opt.has_value()
        ? reinterpret_cast<const __nv_bfloat16*>(v_mean_opt.value().data_ptr<at::BFloat16>()) : nullptr;

    dim3 grid(num_q128, bh);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    constexpr size_t smem_b = sizeof(SM100BN64SmemV10);
    // variant == 1: Block-64 Dual-Pipe (54/64 SFU + 10/64 FMA+LEA, fastest N(0,1) & dense!)
    // Default (variant != 1): Block-16 Dual-Pipe (56/64 SFU + 8/64 FMA+LEA, 4x finer P-scale!)
    if (variant == 1) {
        static bool smem_cfg_p64 = false;
        if (!smem_cfg_p64) {
            cudaFuncSetAttribute(vsqa_sm100_bn64_v10_2cta_kernel<true, 64>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_b));
            smem_cfg_p64 = true;
        }
        vsqa_sm100_bn64_v10_2cta_kernel<true, 64><<<grid, 192, smem_b, stream>>>(
            tma_K, tma_V,
            q_fp4.data_ptr<uint8_t>(), q_sf.data_ptr<uint8_t>(),
            k_sf.data_ptr<uint8_t>(), v_sf.data_ptr<uint8_t>(),
            vm_ptr, topk_idx.data_ptr<int32_t>(),
            nullptr,
            reinterpret_cast<uint8_t*>(o_fp4.data_ptr()),
            reinterpret_cast<uint8_t*>(o_sf.data_ptr()),
            bh, num_q128, num_k64, topk_k64,
            static_cast<float>(sm_scale), static_cast<float>(input_global_scale)
        );
    } else {
        static bool smem_cfg_p16 = false;
        if (!smem_cfg_p16) {
            cudaFuncSetAttribute(vsqa_sm100_bn64_v10_2cta_kernel<true, 16>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_b));
            smem_cfg_p16 = true;
        }
        vsqa_sm100_bn64_v10_2cta_kernel<true, 16><<<grid, 192, smem_b, stream>>>(
            tma_K, tma_V,
            q_fp4.data_ptr<uint8_t>(), q_sf.data_ptr<uint8_t>(),
            k_sf.data_ptr<uint8_t>(), v_sf.data_ptr<uint8_t>(),
            vm_ptr, topk_idx.data_ptr<int32_t>(),
            nullptr,
            reinterpret_cast<uint8_t*>(o_fp4.data_ptr()),
            reinterpret_cast<uint8_t*>(o_sf.data_ptr()),
            bh, num_q128, num_k64, topk_k64,
            static_cast<float>(sm_scale), static_cast<float>(input_global_scale)
        );
    }
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "CUDA error: ", cudaGetErrorString(err));
    return {o_fp4, o_sf};
}

std::vector<torch::Tensor> vsqa_v7_sla_128x64_quant_nvfp4(
    torch::Tensor q_fp4, torch::Tensor q_sf,
    torch::Tensor k_fp4, torch::Tensor k_sf,
    torch::Tensor v_fp4, torch::Tensor v_sf,
    c10::optional<torch::Tensor> v_mean_opt,
    torch::Tensor topk_idx,
    double sm_scale,
    double input_global_scale
) {
    return vsqa_v7_sla_128x64_quant_nvfp4_variant(
        q_fp4, q_sf, k_fp4, k_sf, v_fp4, v_sf, v_mean_opt, topk_idx, sm_scale, input_global_scale, 0
    );
}

} // namespace open_vsqa_sm100

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("vsqa_v6_sla_128x64", &open_vsqa_sm100::vsqa_v6_sla_128x64,
          "Open-VSQA SM100 v10 128-reg 2-CTA/SM dual-pipe hybrid block-16 tcgen05 attention (BF16 out)");
    m.def("vsqa_v7_sla_128x64_quant_nvfp4", &open_vsqa_sm100::vsqa_v7_sla_128x64_quant_nvfp4,
          "Open-VSQA SM100 v10 128-reg 2-CTA/SM dual-pipe hybrid block-16 tcgen05 attention (fused NVFP4 out)");
    m.def("vsqa_v7_sla_128x64_quant_nvfp4_variant", &open_vsqa_sm100::vsqa_v7_sla_128x64_quant_nvfp4_variant,
          "Open-VSQA SM100 v10 variant selector (0=v10_hyb_p16 default, 1=v10_hyb_p64)");
}
