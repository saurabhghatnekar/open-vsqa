# Formal Verification in Lean 4 (`open-vsqa`)

Machine-checked Lean 4 proofs for the core Blackwell (`sm_120a`) NVFP4/UE4M3 bit-level primitives, Dual-Invariant `Smooth-K/V` algebra, and Streaming Frozen-Anchor KV-Cache invariants in [`kernels/vsqa_sm120.cu`](../kernels/vsqa_sm120.cu) and [`open_vsqa/kv_cache.py`](../open_vsqa/kv_cache.py).

Zero external dependencies (pure Lean 4 standard library), zero `sorry`, and zero custom axioms (`native_decide` is **not** used).

## Verified Modules & Theorems

| Module | Scope | Key Machine-Checked Theorems |
|---|---|---|
| [`OpenVSQAFormal/UE4M3AndE2M1.lean`](OpenVSQAFormal/UE4M3AndE2M1.lean) | OCP FP8 `UE4M3` (`0..448`), `P_SCALE_BOOST = 1536 = 6 * 256`, `E2M1`, and `pack8_e2m1` | `ue4m3_max_eq_448`, `ue4m3_strict_mono_step`, `p_scale_boost_exact` (`256.0 = 0x78` bit-exact), `ue4m3_pow2_exact`, `e2m1_max_eq_six`, `pack8E2M1_roundtrip` |
| [`OpenVSQAFormal/SmoothKV.lean`](OpenVSQAFormal/SmoothKV.lean) | Dual-Invariant `Smooth-K` & register-fused `Smooth-V` for **arbitrary** constant anchors `(c_K, c_V)` | `smoothK_softmax_invariant` (exact softmax shift invariance), `smoothV_exact_cancellation` (exact convex-combination linearity) |
| [`OpenVSQAFormal/KVCacheSafety.lean`](OpenVSQAFormal/KVCacheSafety.lean) | `OpenVSQAKVCache` (`BLOCK_N = 64`) streaming invariants & compression ratio | `appendTokens_preserves_inv`, `appendTokens_prefix_immutable` (zero prefix re-quantization), `kv_compression_exact` (exact `32/9 ≈ 3.5556×` for `D ∈ {64, 128}`) |

## Building & Auditing

```bash
cd formal
lake build
```
