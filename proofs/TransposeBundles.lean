import Mathlib.Data.ZMod.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.RingTheory.Coprime.Lemmas

/-!
# Two parabolas at one column: the gap-k law, the transpose law, the class rule, the near side

Upper member `N = x^2 - y^2` (`x = 6P + j`) and lower member `N - 2 = x'^2 - y'^2` (`x' = x - k`, `y' = y - t`).

* `gk_relation`: `t (y + y') = k (12P + j + j') - 2` from `u⁺ - u⁻ = 2`.
* `gk_one`: two lower points of one `(k, t)` in the window `|z^2 - 36P^2 - y'^2| ≤ W`, `W < 12P`, coincide.
* `transpose`, `transpose_M2`, `transpose_M`, `factor_shift`, `l1`: the transpose law.
* `l2_zmod`, `l2`: for `j` odd, `y` even: `k ≡ j (y - 1) (mod 4)`.
* `l3_two`, `l3_one`, `l3_five`: the empty near side.
* `corollary`: no divisor of `M(k, j)` in its band for any admissible `k` gives a lower member free of top rows.
-/

namespace TransposeBundles

/-- GK: the relation between two parabolas at one column. -/
theorem gk_relation (P j j' y y' : ℤ)
    (h : (j * (12 * P + j) - y ^ 2) - (j' * (12 * P + j') - y' ^ 2) = 2) :
    (y - y') * (y + y') = (j - j') * (12 * P + j + j') - 2 := by
  linear_combination -h

lemma gk_aux (P W t k c z₁ z₂ y₁ y₂ : ℤ) (ht : 2 ≤ t) (hk1 : k + 2 ≤ t) (hc : 1 ≤ c)
    (hz : z₂ = z₁ + t * c) (hy : y₂ = y₁ + k * c) (hz1 : 6 * P ≤ z₁) (hP : 0 < P)
    (hy1 : 0 ≤ y₁) (hy1' : y₁ ≤ z₁) (hy2 : 0 ≤ y₂) (hy2' : y₂ ≤ z₂)
    (l1 : -W ≤ z₁ ^ 2 - 36 * P ^ 2 - y₁ ^ 2) (u2 : z₂ ^ 2 - 36 * P ^ 2 - y₂ ^ 2 ≤ W)
    (hW : W < 12 * P) : False := by
  have hzz : 0 ≤ z₁ + z₂ := by nlinarith
  have hS : 2 * (z₁ + z₂) ≤ t * (z₁ + z₂) - k * (y₁ + y₂) := by
    rcases le_or_gt 0 k with hk0 | hk0
    · have h1 : 0 ≤ (t - k - 2) * (z₁ + z₂) := mul_nonneg (by linarith) hzz
      have h2 : 0 ≤ k * ((z₁ + z₂) - (y₁ + y₂)) := mul_nonneg hk0 (by linarith)
      linarith
    · have h1 : 0 ≤ (t - 2) * (z₁ + z₂) := mul_nonneg (by linarith) hzz
      have h2 : 0 ≤ (-k) * (y₁ + y₂) := mul_nonneg (by linarith) (by linarith)
      linarith
  have key : (z₂ ^ 2 - y₂ ^ 2) - (z₁ ^ 2 - y₁ ^ 2) = c * (t * (z₁ + z₂) - k * (y₁ + y₂)) := by
    rw [hz, hy]; ring
  have hpos : 0 ≤ 2 * (z₁ + z₂) := by linarith
  have hm : 1 * (2 * (z₁ + z₂)) ≤ c * (t * (z₁ + z₂) - k * (y₁ + y₂)) :=
    mul_le_mul hc hS hpos (by linarith)
  have hz2 : 6 * P ≤ z₂ := by nlinarith
  linarith

/-- GK, step bound: for one `(k, t)` (`t > |k|`, coprime), two lower points in the window coincide. -/
theorem gk_one (P W t k z₁ z₂ y₁ y₂ : ℤ) (ht : 0 < t) (hk1 : k + 2 ≤ t) (hk2 : -k + 2 ≤ t)
    (hcop : IsCoprime t k) (hrel : t * (y₂ - y₁) = k * (z₂ - z₁))
    (hz1 : 6 * P ≤ z₁) (hz2 : 6 * P ≤ z₂) (hP : 0 < P)
    (hy1 : 0 ≤ y₁) (hy1' : y₁ ≤ z₁) (hy2 : 0 ≤ y₂) (hy2' : y₂ ≤ z₂)
    (l1 : -W ≤ z₁ ^ 2 - 36 * P ^ 2 - y₁ ^ 2) (u1 : z₁ ^ 2 - 36 * P ^ 2 - y₁ ^ 2 ≤ W)
    (l2 : -W ≤ z₂ ^ 2 - 36 * P ^ 2 - y₂ ^ 2) (u2 : z₂ ^ 2 - 36 * P ^ 2 - y₂ ^ 2 ≤ W)
    (hW : W < 12 * P) : z₁ = z₂ := by
  have hdvd : t ∣ z₂ - z₁ := hcop.dvd_of_dvd_mul_left ⟨y₂ - y₁, by linarith⟩
  obtain ⟨c, hc⟩ := hdvd
  have hy : y₂ - y₁ = k * c := by
    have : t * (y₂ - y₁) = t * (k * c) := by rw [hrel, hc]; ring
    exact mul_left_cancel₀ (ne_of_gt ht) this
  rcases lt_trichotomy c 0 with hneg | h0 | hpos
  · exfalso
    exact gk_aux P W t k (-c) z₂ z₁ y₂ y₁ (by linarith) hk1 (by linarith) (by linarith) (by linarith)
      hz2 hP hy2 hy2' hy1 hy1' l2 u1 hW
  · rw [h0] at hc; linarith
  · exfalso
    exact gk_aux P W t k c z₁ z₂ y₁ y₂ (by linarith) hk1 (by linarith) (by linarith) (by linarith)
      hz1 hP hy1 hy1' hy2 hy2' l1 u2 hW

/-- The transpose identity: `(N, N - 2)` with `(x, y), (x', y')` is `(M + 2, M)` with `(x, x'), (y, y')`. -/
theorem transpose (x y x' y' : ℤ) :
    (x ^ 2 - y ^ 2) - (x' ^ 2 - y' ^ 2) = 2 ↔ (x ^ 2 - x' ^ 2) - (y ^ 2 - y' ^ 2) = 2 := by
  constructor <;> intro h <;> linarith

/-- `M + 2 = x^2 - x'^2 = k (2x - k)` with `x' = x - k`, and `= k (12P + 2j - k)` at `x = 6P + j`. -/
theorem transpose_M2 (P j k : ℤ) :
    (6 * P + j) ^ 2 - (6 * P + j - k) ^ 2 = k * (2 * (6 * P + j) - k) ∧
      k * (2 * (6 * P + j) - k) = k * (12 * P + 2 * j - k) := by
  constructor <;> ring

/-- `M = y^2 - y'^2 = t (2y - t)` with `y' = y - t`. -/
theorem transpose_M (y t : ℤ) : y ^ 2 - (y - t) ^ 2 = t * (2 * y - t) := by ring

/-- `a' = x' - y' = (x - y) + t - k`. -/
theorem factor_shift (x y k t : ℤ) : (x - k) - (y - t) = (x - y) + t - k := by ring

/-- L1: the lower member `N - 2` is `(x - k)^2 - y'^2` iff `y'^2 = y^2 - M(k, j)`. -/
theorem l1 (P j k y y' : ℤ) :
    ((6 * P + j) ^ 2 - y ^ 2) - 2 = (6 * P + j - k) ^ 2 - y' ^ 2 ↔
      y' ^ 2 = y ^ 2 - (k * (12 * P + 2 * j - k) - 2) := by
  constructor <;> intro h <;> linarith

/-- L2 in `ZMod 8` (`12 P ≡ 4` for `P` odd): `j` odd, `y` even, `t`, `k` odd. -/
theorem l2_zmod : ∀ j y t k : ZMod 8,
    (j = 1 ∨ j = 3 ∨ j = 5 ∨ j = 7) → (y = 0 ∨ y = 2 ∨ y = 4 ∨ y = 6) →
    (t = 1 ∨ t = 3 ∨ t = 5 ∨ t = 7) → (k = 1 ∨ k = 3 ∨ k = 5 ∨ k = 7) →
    t * (2 * y - t) = k * (4 + 2 * j - k) - 2 → (k - j * (y - 1) = 0 ∨ k - j * (y - 1) = 4) := by
  intro j y t k hj hy ht hk
  rcases hj with rfl | rfl | rfl | rfl <;> rcases hy with rfl | rfl | rfl | rfl <;>
    rcases ht with rfl | rfl | rfl | rfl <;> rcases hk with rfl | rfl | rfl | rfl <;> decide

lemma cast_mod8 (z : ℤ) (h : z % 2 = 1) :
    (z : ZMod 8) = 1 ∨ (z : ZMod 8) = 3 ∨ (z : ZMod 8) = 5 ∨ (z : ZMod 8) = 7 := by
  have h8 : z % 8 = 1 ∨ z % 8 = 3 ∨ z % 8 = 5 ∨ z % 8 = 7 := by omega
  have e : (z : ZMod 8) = ((z % 8 : ℤ) : ZMod 8) := (ZMod.intCast_mod z 8).symm
  rcases h8 with h | h | h | h <;> rw [e, h] <;> simp

lemma cast_mod8_even (z : ℤ) (h : z % 2 = 0) :
    (z : ZMod 8) = 0 ∨ (z : ZMod 8) = 2 ∨ (z : ZMod 8) = 4 ∨ (z : ZMod 8) = 6 := by
  have h8 : z % 8 = 0 ∨ z % 8 = 2 ∨ z % 8 = 4 ∨ z % 8 = 6 := by omega
  have e : (z : ZMod 8) = ((z % 8 : ℤ) : ZMod 8) := (ZMod.intCast_mod z 8).symm
  rcases h8 with h | h | h | h <;> rw [e, h] <;> simp

lemma twelve_P (P : ℤ) (hP : P % 2 = 1) : ((12 * P : ℤ) : ZMod 8) = 4 := by
  have : (12 * P) % 8 = 4 := by omega
  have e : ((12 * P : ℤ) : ZMod 8) = (((12 * P) % 8 : ℤ) : ZMod 8) := (ZMod.intCast_mod _ 8).symm
  rw [e, this]; rfl

/-- L2: for `P`, `j`, `t`, `k` odd and `y` even, `t (2y - t) = M(k, j)` forces `4 ∣ k - j (y - 1)`. -/
theorem l2 (P j y t k : ℤ) (hP : P % 2 = 1) (hj : j % 2 = 1) (hy : y % 2 = 0) (ht : t % 2 = 1)
    (hk : k % 2 = 1) (h : t * (2 * y - t) = k * (12 * P + 2 * j - k) - 2) :
    (4 : ℤ) ∣ k - j * (y - 1) := by
  have hc := congrArg (fun z : ℤ => (z : ZMod 8)) h
  simp only [Int.cast_sub, Int.cast_mul, Int.cast_add, Int.cast_ofNat, Int.cast_ofNat] at hc
  have h12 := twelve_P P hP
  push_cast at h12
  have hc' : (t : ZMod 8) * (2 * (y : ZMod 8) - t) = (k : ZMod 8) * (4 + 2 * (j : ZMod 8) - k) - 2 := by
    rw [hc]; rw [show (12 : ZMod 8) * (P : ZMod 8) + 2 * (j : ZMod 8) - (k : ZMod 8)
      = (12 : ZMod 8) * (P : ZMod 8) + (2 * (j : ZMod 8) - (k : ZMod 8)) by ring, h12]; ring
  have hr := l2_zmod _ _ _ _ (cast_mod8 j hj) (cast_mod8_even y hy) (cast_mod8 t ht) (cast_mod8 k hk) hc'
  have hz : ((k - j * (y - 1) : ℤ) : ZMod 8) = 0 ∨ ((k - j * (y - 1) : ℤ) : ZMod 8) = 4 := by
    push_cast; exact hr
  rcases hz with h0 | h4
  · have := (ZMod.intCast_zmod_eq_zero_iff_dvd _ 8).mp h0
    exact dvd_trans (by norm_num) this
  · have h4' : ((k - j * (y - 1) - 4 : ℤ) : ZMod 8) = 0 := by push_cast; rw [← h4]; push_cast; ring
    have := (ZMod.intCast_zmod_eq_zero_iff_dvd _ 8).mp h4'
    obtain ⟨c, hc⟩ := this
    exact ⟨2 * c + 1, by push_cast at hc; linarith⟩

/-- L3, `j = 2`: no odd `k` in `[1, 2]` with `k ≡ 2 (mod 3)`. -/
theorem l3_two (k : ℤ) (h1 : 1 ≤ k) (h2 : k ≤ 2) (hodd : k % 2 = 1) (h3 : k % 3 = 2) : False := by omega

/-- L3, `j = 1`, `y ≡ 0 (mod 4)`: the class rule excludes `k = 1`. -/
theorem l3_one (k y : ℤ) (h1 : 1 ≤ k) (h2 : k ≤ 1) (hy : y % 4 = 0)
    (h4 : (4 : ℤ) ∣ k - 1 * (y - 1)) : False := by omega

/-- L3, `j = 5`, `y ≡ 0 (mod 4)`: the classes mod 3 and mod 4 exclude every `k ∈ [1, 5]`. -/
theorem l3_five (k y : ℤ) (h1 : 1 ≤ k) (h2 : k ≤ 5) (hodd : k % 2 = 1) (h3 : k % 3 = 2) (hy : y % 4 = 0)
    (h4 : (4 : ℤ) ∣ k - 5 * (y - 1)) : False := by omega

/-- The corollary of the transpose law: if no admissible `k` has a divisor `t` of `M(k, j)` in its band
(`y - t ≥ 0`, `a + t - k > 3P - 2`, `j - k ≥ 0`, cofactor `2y - t`), then no top row on the parabola `j - k`
strikes the lower member. -/
theorem corollary (P j y : ℤ) (adm : ℤ → Prop)
    (hnone : ∀ k t, adm k → t * (2 * y - t) = k * (12 * P + 2 * j - k) - 2 → 0 ≤ y - t →
      3 * P - 2 < (6 * P + j - y) + t - k → 0 ≤ j - k → False) :
    ∀ k y', adm k → 0 ≤ y' → 3 * P - 2 < (6 * P + j - k) - y' → 0 ≤ j - k →
      ((6 * P + j) ^ 2 - y ^ 2) - 2 = (6 * P + j - k) ^ 2 - y' ^ 2 → False := by
  intro k y' hk hy' htop hj hN
  apply hnone k (y - y') hk
  · have := (l1 P j k y y').mp hN
    nlinarith
  · linarith
  · linarith
  · exact hj

end TransposeBundles

#print axioms TransposeBundles.gk_relation
#print axioms TransposeBundles.gk_one
#print axioms TransposeBundles.transpose
#print axioms TransposeBundles.transpose_M2
#print axioms TransposeBundles.transpose_M
#print axioms TransposeBundles.factor_shift
#print axioms TransposeBundles.l1
#print axioms TransposeBundles.l2_zmod
#print axioms TransposeBundles.l2
#print axioms TransposeBundles.l3_two
#print axioms TransposeBundles.l3_one
#print axioms TransposeBundles.l3_five
#print axioms TransposeBundles.corollary
