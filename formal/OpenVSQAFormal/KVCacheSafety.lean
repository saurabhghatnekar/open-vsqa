/-!
# Streaming Frozen-Anchor NVFP4 KV-Cache (`OpenVSQAKVCache`) Safety Proofs

Formally verifies the state invariants, prefix immutability, and exact `3.56×`
KV memory compression ratio of `open_vsqa/kv_cache.py` (`BLOCK_N = 64`):

1. **Exact Block + Tail Partition Invariant:**
   `fullBlocks * 64 + tailLen = seqlen` and `tailLen < 64` across arbitrary
   sequences of chunked `prefill` and single-token `append_and_attend` calls.
2. **Zero Prefix Re-Quantization (Immutability of Completed 64-Token Blocks):**
   Every transition only appends to `fullBlocks` (`s.fullBlocks ≤ s'.fullBlocks`)
   and leaves every previously completed block `b < s.fullBlocks` bit-for-bit
   unchanged (`s'.blockAnchor b = s.blockAnchor b`) under the frozen anchor!
3. **Exact `3.56×` Compression Ratio (`0.5625 B/elem` vs `2.0 B/elem` BF16):**
   Proves `perBlockBytes D = 64 * (D/2 + D/16) + D * (32 + 4) = 72 * D`,
   compared to BF16's `256 * D` bytes per 64-token K+V block — an exact rational
   compression factor of `256 / 72 = 32 / 9 ≈ 3.5556×` (for both `D = 64` and `D = 128`).
-/

namespace OpenVSQAFormal.KVCacheSafety

def BLOCK_N : Nat := 64

/-- Abstract state of `OpenVSQAKVCache` tracking sequence length, immutable
    completed 64-token NVFP4 blocks, partial BF16 tail length, and the frozen
    anchor ID associated with each completed block. -/
structure CacheState where
  seqlen : Nat
  fullBlocks : Nat
  tailLen : Nat
  anchorFrozen : Bool
  anchorId : Nat
  blockAnchor : Nat → Nat

/-- Initial empty cache state (`reset()` / `__init__`). -/
def CacheState.init : CacheState where
  seqlen := 0
  fullBlocks := 0
  tailLen := 0
  anchorFrozen := false
  anchorId := 0
  blockAnchor := fun _ => 0

/-- Core structural invariant of `OpenVSQAKVCache`:
    - `fullBlocks * 64 + tailLen = seqlen`
    - `tailLen < 64`
    - Every completed block `b < fullBlocks` was quantized under `anchorId`. -/
def CacheState.Inv (s : CacheState) : Prop :=
  s.fullBlocks * BLOCK_N + s.tailLen = s.seqlen ∧
  s.tailLen < BLOCK_N ∧
  (s.fullBlocks > 0 → s.anchorFrozen = true) ∧
  (∀ b, b < s.fullBlocks → s.blockAnchor b = s.anchorId)

/-- Append `k > 0` new tokens (`prefill` or `append_and_attend`).
    - If `!anchorFrozen`, freezes `anchorId := newAnchor` once.
    - Existing completed blocks `b < s.fullBlocks` are NEVER touched.
    - Newly completed blocks `s.fullBlocks ≤ b < newFull` are quantized under the frozen anchor. -/
def appendTokens (s : CacheState) (k newAnchor : Nat) : CacheState :=
  let aId := if s.anchorFrozen then s.anchorId else newAnchor
  let newSeq := s.seqlen + k
  let newFull := newSeq / BLOCK_N
  let newTail := newSeq % BLOCK_N
  { seqlen := newSeq
    fullBlocks := newFull
    tailLen := newTail
    anchorFrozen := true
    anchorId := aId
    blockAnchor := fun b => if b < s.fullBlocks then s.blockAnchor b else aId }

theorem init_inv : CacheState.init.Inv := by
  unfold CacheState.Inv CacheState.init BLOCK_N
  dsimp only
  refine ⟨by omega, by omega, by intro h; omega, by intro b hb; omega⟩

/-- **Theorem 1 (Block + Tail Invariant & Anchor Consistency Preservation):**
    Appending any number `k` of tokens preserves `fullBlocks * 64 + tailLen = seqlen`,
    `tailLen < 64`, and uniform quantization of every completed block under the
    single frozen anchor `anchorId`. -/
theorem appendTokens_preserves_inv (s : CacheState) (k newAnchor : Nat) (hinv : s.Inv) :
    (appendTokens s k newAnchor).Inv := by
  rcases hinv with ⟨hpart, htail, hfrozen, hblocks⟩
  unfold CacheState.Inv appendTokens
  dsimp only
  have hpos : 0 < BLOCK_N := by unfold BLOCK_N; omega
  refine ⟨?_, Nat.mod_lt _ hpos, fun _ => rfl, ?_⟩
  · have hdm := Nat.div_add_mod (s.seqlen + k) BLOCK_N
    rw [Nat.mul_comm] at hdm
    exact hdm
  · intro b _
    split
    · rename_i hlt
      have hf : s.anchorFrozen = true := hfrozen (by omega)
      simp only [hf, ↓reduceIte]
      exact hblocks b hlt
    · rfl

/-- **Theorem 2 (Prefix Immutability / Zero Prefix Re-Quantization):**
    Appending `k` tokens never shrinks `fullBlocks`, never changes the frozen anchor
    once set, and leaves EVERY prior completed 64-token block `b < s.fullBlocks`
    strictly untouched. -/
theorem appendTokens_prefix_immutable (s : CacheState) (k newAnchor : Nat) (hinv : s.Inv) :
    let s' := appendTokens s k newAnchor
    s.fullBlocks ≤ s'.fullBlocks ∧
    (s.anchorFrozen = true → s'.anchorId = s.anchorId) ∧
    (∀ b, b < s.fullBlocks → s'.blockAnchor b = s.blockAnchor b) := by
  rcases hinv with ⟨hpart, htail, _, _⟩
  intro s'
  refine ⟨?_, ?_, ?_⟩
  · -- s.fullBlocks ≤ (s.seqlen + k) / 64
    change s.fullBlocks ≤ (s.seqlen + k) / BLOCK_N
    have hle : s.fullBlocks * BLOCK_N ≤ s.seqlen + k := by omega
    have hpos : 0 < BLOCK_N := by unfold BLOCK_N; omega
    exact (Nat.le_div_iff_mul_le hpos).mpr hle
  · intro hf
    simp only [s', appendTokens, hf, ↓reduceIte]
  · intro b hb
    simp only [s', appendTokens, hb, ↓reduceIte]

/-- Exact byte size of one 64-token NVFP4+UE4M3 K+V block from `kv_cache.py` line 113:
    `per_block = 64 * (D // 2 + D // 16) + D * (32 + 4)`. -/
def nvfp4BlockBytes (D : Nat) : Nat :=
  64 * (D / 2 + D / 16) + D * (32 + 4)

/-- Exact byte size of one 64-token BF16 K+V block (`2 * 64 * D * 2 = 256 * D`). -/
def bf16BlockBytes (D : Nat) : Nat :=
  2 * 64 * D * 2

/-- **Theorem 3 (Exact `32 / 9 = 3.5556×` KV Compression Ratio for `D ∈ {64, 128}`):**
    For both supported head dimensions (`D = 64` and `D = 128`), `nvfp4BlockBytes D = 72 * D`
    and `9 * bf16BlockBytes D = 32 * nvfp4BlockBytes D` (exact `3.5556×` KV compression,
    `0.5625` bytes/element vs `2.0` bytes/element BF16). -/
theorem kv_compression_exact :
    nvfp4BlockBytes 64 = 72 * 64 ∧
    nvfp4BlockBytes 128 = 72 * 128 ∧
    9 * bf16BlockBytes 64 = 32 * nvfp4BlockBytes 64 ∧
    9 * bf16BlockBytes 128 = 32 * nvfp4BlockBytes 128 := by
  decide

end OpenVSQAFormal.KVCacheSafety
