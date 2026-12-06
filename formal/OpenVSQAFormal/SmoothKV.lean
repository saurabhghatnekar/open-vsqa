/-!
# Dual-Invariant `Smooth-K` & `Smooth-V` Algebraic Exactness (`Open-VSQA`)

Formally proves the two core algebraic identities behind `Open-VSQA`'s
$O(H_{kv} \cdot d)$ Dual-Invariant `Smooth-K/V` and Streaming Frozen-Anchor
KV-Cache (`open_vsqa/kv_cache.py` & `kernels/vsqa_sm120.cu`):

1. **`Smooth-K` Exact Softmax Invariance (Arbitrary Constant Anchor $c_K$):**
   For ANY query $q$, ANY keys $k_0, \dots, k_{N-1}$, and **ANY** constant channel
   anchor $c_K$ (not just the global sequence mean — which is why K-only BOS-skip
   centering and frozen prefill anchors are algebraically exact!), shifting every
   key by $-c_K$ shifts every logit $q^\top k_j$ by the same row constant
   $-\delta = -q^\top c_K$. Under any exponential homomorphism $\phi(x + y) = \phi(x) \cdot \phi(y)$
   with $\phi(x) > 0$, the common factor $\phi(-\delta)$ cancels identically in
   the softmax ratio:
   $$\frac{\phi(q^\top (k_j - c_K))}{\sum_r \phi(q^\top (k_r - c_K))}
     = \frac{\phi(q^\top k_j)}{\sum_r \phi(q^\top k_r)}.$$

2. **`Smooth-V` Exact Convex-Combination Linearity (Arbitrary Constant Anchor $c_V$):**
   For ANY attention weights $p_0, \dots, p_{N-1}$ with $\sum_j p_j = 1$, ANY values
   $v_0, \dots, v_{N-1}$, and **ANY** constant anchor $c_V$:
   $$\sum_j p_j (v_j - c_V) + c_V = \sum_j p_j v_j.$$
   This proves that subtracting $c_V$ before NVFP4 quantization and adding `+ V_mean[bh, d]`
   in registers in the epilogue (`kernels/vsqa_sm120.cu` line 994) is algebraically exact
   for arbitrary frozen anchors.
-/

namespace OpenVSQAFormal.SmoothKV

/-! ## Exact Ordered Ring / Field Interface (Zero Mathlib Dependency) -/

/-- Minimal commutative ring + multiplicative exponential homomorphism interface
    satisfied by `ℝ` (with `exp` or `2^x`) and exact rational approximations. -/
class CommRing (α : Type) where
  zero : α
  one : α
  add : α → α → α
  neg : α → α
  mul : α → α → α
  add_assoc : ∀ a b c, add (add a b) c = add a (add b c)
  add_comm : ∀ a b, add a b = add b a
  zero_add : ∀ a, add zero a = a
  add_neg : ∀ a, add a (neg a) = zero
  mul_assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  mul_comm : ∀ a b, mul a b = mul b a
  one_mul : ∀ a, mul one a = a
  left_distrib : ∀ a b c, mul a (add b c) = add (mul a b) (mul a c)

namespace CommRing

variable {α : Type} [CommRing α]

def sub (a b : α) : α := add a (neg b)

theorem add_zero (a : α) : add a zero = a := by
  rw [add_comm, zero_add]

theorem mul_one (a : α) : mul a one = a := by
  rw [mul_comm, one_mul]

theorem right_distrib (a b c : α) : mul (add a b) c = add (mul a c) (mul b c) := by
  rw [mul_comm, left_distrib, mul_comm c a, mul_comm c b]

theorem mul_zero (a : α) : mul a zero = zero := by
  have h1 : add (mul a zero) (mul a zero) = mul a zero := by
    rw [← left_distrib, zero_add]
  have h2 := congrArg (fun x => add x (neg (mul a zero))) h1
  rw [add_assoc, add_neg, add_zero] at h2
  exact h2

theorem zero_mul (a : α) : mul zero a = zero := by
  rw [mul_comm, mul_zero]

theorem neg_mul (a b : α) : mul (neg a) b = neg (mul a b) := by
  have h1 : add (mul a b) (mul (neg a) b) = zero := by
    rw [← right_distrib, add_neg, zero_mul]
  have h2 := congrArg (fun x => add (neg (mul a b)) x) h1
  rw [← add_assoc, add_comm (neg (mul a b)) (mul a b), add_neg, zero_add, add_zero] at h2
  exact h2

theorem mul_neg (a b : α) : mul a (neg b) = neg (mul a b) := by
  rw [mul_comm, neg_mul, mul_comm]

theorem mul_sub (a b c : α) : mul a (sub b c) = sub (mul a b) (mul a c) := by
  unfold sub
  rw [left_distrib, mul_neg]

theorem sub_add_cancel (a b : α) : add (sub a b) b = a := by
  unfold sub
  rw [add_assoc, add_comm (neg b) b, add_neg, add_zero]

/-- Sum of a list of ring elements. -/
def sumList : List α → α
  | []      => zero
  | x :: xs => add x (sumList xs)

/-- Dot product of two vectors represented as lists. -/
def dot : List α → List α → α
  | [], _             => zero
  | _, []             => zero
  | x :: xs, y :: ys  => add (mul x y) (dot xs ys)

/-- Componentwise vector subtraction `u - v`. -/
def vecSub : List α → List α → List α
  | [], _             => []
  | _, []             => []
  | x :: xs, y :: ys  => sub x y :: vecSub xs ys

/-- **Lemma (Bilinearity of Dot Product under Key Shift):**
    `q · (k - c) = (q · k) - (q · c)` for any vectors `q, k, c` of equal length. -/
theorem dot_vecSub (q k c : List α) (h1 : q.length = k.length) (h2 : k.length = c.length) :
    dot q (vecSub k c) = sub (dot q k) (dot q c) := by
  induction q generalizing k c with
  | nil =>
    cases k with
    | nil =>
      cases c with
      | nil =>
        simp only [dot, sub]
        have hneg0 : neg (zero : α) = zero := by
          have := add_neg (zero : α)
          rw [zero_add] at this
          exact this
        rw [hneg0, zero_add]
      | cons _ _ => simp at h2
    | cons _ _ => simp at h1
  | cons q0 qs ih =>
    cases k with
    | nil => simp at h1
    | cons k0 ks =>
      cases c with
      | nil => simp at h2
      | cons c0 cs =>
        simp only [List.length_cons] at h1 h2
        simp only [vecSub, dot]
        rw [ih ks cs (by omega) (by omega), mul_sub]
        unfold sub
        -- Show: (q0*k0 + -(q0*c0)) + (dot qs ks + -(dot qs cs)) = (q0*k0 + dot qs ks) + -(q0*c0 + dot qs cs)
        have hneg_add : ∀ x y : α, neg (add x y) = add (neg x) (neg y) := by
          intro x y
          have hsum : add (add x y) (add (neg x) (neg y)) = zero := by
            calc add (add x y) (add (neg x) (neg y))
                = add x (add y (add (neg x) (neg y))) := add_assoc _ _ _
              _ = add x (add (neg x) (add y (neg y))) := by
                  rw [← add_assoc y (neg x) (neg y), add_comm y (neg x), add_assoc]
              _ = add x (add (neg x) zero) := by rw [add_neg]
              _ = add x (neg x) := by rw [add_zero]
              _ = zero := add_neg _
          have hstep := congrArg (fun z => add (neg (add x y)) z) hsum
          rw [← add_assoc, add_comm (neg (add x y)) (add x y), add_neg, zero_add, add_zero] at hstep
          exact hstep.symm
        rw [hneg_add]
        calc add (add (mul q0 k0) (neg (mul q0 c0))) (add (dot qs ks) (neg (dot qs cs)))
            = add (mul q0 k0) (add (neg (mul q0 c0)) (add (dot qs ks) (neg (dot qs cs)))) := add_assoc _ _ _
          _ = add (mul q0 k0) (add (dot qs ks) (add (neg (mul q0 c0)) (neg (dot qs cs)))) := by
              rw [← add_assoc (neg (mul q0 c0)), add_comm (neg (mul q0 c0)) (dot qs ks), add_assoc]
          _ = add (add (mul q0 k0) (dot qs ks)) (add (neg (mul q0 c0)) (neg (dot qs cs))) := (add_assoc _ _ _).symm

/-- Factoring a constant multiplier out of `sumList`. -/
theorem sumList_map_mul (c : α) (xs : List α) :
    sumList (xs.map (mul c)) = mul c (sumList xs) := by
  induction xs with
  | nil => simp only [List.map, sumList]; rw [mul_zero]
  | cons x xs ih =>
    simp only [List.map, sumList]
    rw [ih, ← left_distrib]

/-- **Theorem 1 (`Smooth-K` Exact Softmax Invariance — Cross-Multiplied Exact Form):**
    Given any exponential homomorphism `phi : α → α` (`phi (a + b) = phi a * phi b`),
    shifting every key `k_j ↦ k_j - c_K` scales BOTH the numerator `phi(q · (k_j - c_K))`
    and the denominator `∑_r phi(q · (k_r - c_K))` by the identical row factor `phi(-(q · c_K))`.
    Therefore the cross-multiplied softmax ratios are **identically equal**:
    `num_shifted * den_orig = num_orig * den_shifted`. -/
theorem smoothK_softmax_invariant
    (phi : α → α) (hphi : ∀ a b, phi (add a b) = mul (phi a) (phi b))
    (q cK : List α) (keys : List (List α)) (k_j : List α)
    (hql : q.length = cK.length)
    (hkj : k_j.length = cK.length)
    (hkeys : ∀ k ∈ keys, k.length = cK.length) :
    let numShifted := phi (dot q (vecSub k_j cK))
    let denShifted := sumList (keys.map (fun k => phi (dot q (vecSub k cK))))
    let numOrig    := phi (dot q k_j)
    let denOrig    := sumList (keys.map (fun k => phi (dot q k)))
    mul numShifted denOrig = mul numOrig denShifted := by
  intro numShifted denShifted numOrig denOrig
  have hshift_single : ∀ k : List α, k.length = cK.length →
      phi (dot q (vecSub k cK)) = mul (phi (neg (dot q cK))) (phi (dot q k)) := by
    intro k hk
    rw [dot_vecSub q k cK (by omega) hk]
    unfold sub
    rw [hphi, mul_comm]
  have hnum : numShifted = mul (phi (neg (dot q cK))) numOrig := hshift_single k_j hkj
  have hmap : keys.map (fun k => phi (dot q (vecSub k cK))) =
              (keys.map (fun k => phi (dot q k))).map (mul (phi (neg (dot q cK)))) := by
    induction keys with
    | nil => rfl
    | cons k ks ih =>
      simp only [List.map]
      rw [hshift_single k (hkeys k (List.Mem.head ks)),
          ih (fun k' hk' => hkeys k' (List.Mem.tail k hk'))]
  have hden : denShifted = mul (phi (neg (dot q cK))) denOrig := by
    change sumList (keys.map (fun k => phi (dot q (vecSub k cK)))) = _
    rw [hmap, sumList_map_mul]
  rw [hnum, hden]
  calc mul (mul (phi (neg (dot q cK))) numOrig) denOrig
      = mul (phi (neg (dot q cK))) (mul numOrig denOrig) := mul_assoc _ _ _
    _ = mul (mul numOrig (phi (neg (dot q cK)))) denOrig := by
        rw [← mul_assoc, mul_comm (phi (neg (dot q cK))) numOrig]
    _ = mul numOrig (mul (phi (neg (dot q cK))) denOrig) := mul_assoc _ _ _

/-- Weighted attention output `∑_j p_j * v_j` for scalar channel values `v_j`. -/
def weightedSum : List α → List α → α
  | [], _             => zero
  | _, []             => zero
  | p :: ps, v :: vs  => add (mul p v) (weightedSum ps vs)

/-- **Theorem 2 (`Smooth-V` Exact Register-Fused Offset Cancellation):**
    For ANY attention weights `ps` summing to `1` (`sumList ps = one`), ANY values `vs`,
    and **ANY** constant channel anchor `cV` (global mean, BOS-skipped mean, or frozen
    prefill anchor):
    `(∑_j p_j * (v_j - cV)) + cV = ∑_j p_j * v_j`. -/
theorem smoothV_exact_cancellation
    (ps vs : List α) (cV : α)
    (hlen : ps.length = vs.length)
    (hsum : sumList ps = one) :
    add (weightedSum ps (vs.map (fun v => sub v cV))) cV = weightedSum ps vs := by
  have hgen : ∀ (ps' vs' : List α), ps'.length = vs'.length →
      weightedSum ps' (vs'.map (fun v => sub v cV)) =
      sub (weightedSum ps' vs') (mul (sumList ps') cV) := by
    intro ps'
    induction ps' with
    | nil =>
      intro vs' h
      cases vs' with
      | nil =>
        simp only [weightedSum, sumList, sub]
        rw [zero_mul]
        have hneg0 : neg (zero : α) = zero := by
          have := add_neg (zero : α)
          rw [zero_add] at this
          exact this
        rw [hneg0, zero_add]
      | cons _ _ => simp at h
    | cons p ps'' ih =>
      intro vs' h
      cases vs' with
      | nil => simp at h
      | cons v vs'' =>
        simp only [List.length_cons] at h
        simp only [List.map, weightedSum, sumList]
        rw [ih vs'' (by omega), mul_sub, right_distrib]
        unfold sub
        have hneg_add : ∀ x y : α, neg (add x y) = add (neg x) (neg y) := by
          intro x y
          have h0 : add (add x y) (add (neg x) (neg y)) = zero := by
            calc add (add x y) (add (neg x) (neg y))
                = add x (add y (add (neg x) (neg y))) := add_assoc _ _ _
              _ = add x (add (neg x) (add y (neg y))) := by
                  rw [← add_assoc y (neg x) (neg y), add_comm y (neg x), add_assoc]
              _ = add x (add (neg x) zero) := by rw [add_neg]
              _ = add x (neg x) := by rw [add_zero]
              _ = zero := add_neg _
          have hstep := congrArg (fun z => add (neg (add x y)) z) h0
          rw [← add_assoc, add_comm (neg (add x y)) (add x y), add_neg, zero_add, add_zero] at hstep
          exact hstep.symm
        rw [hneg_add]
        calc add (add (mul p v) (neg (mul p cV))) (add (weightedSum ps'' vs'') (neg (mul (sumList ps'') cV)))
            = add (mul p v) (add (neg (mul p cV)) (add (weightedSum ps'' vs'') (neg (mul (sumList ps'') cV)))) := add_assoc _ _ _
          _ = add (mul p v) (add (weightedSum ps'' vs'') (add (neg (mul p cV)) (neg (mul (sumList ps'') cV)))) := by
              rw [← add_assoc (neg (mul p cV)), add_comm (neg (mul p cV)) (weightedSum ps'' vs''), add_assoc]
          _ = add (add (mul p v) (weightedSum ps'' vs'')) (add (neg (mul p cV)) (neg (mul (sumList ps'') cV))) := (add_assoc _ _ _).symm
  rw [hgen ps vs hlen, hsum, one_mul, sub_add_cancel]

end CommRing
end OpenVSQAFormal.SmoothKV
