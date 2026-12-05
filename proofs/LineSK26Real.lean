import LineSK1Machine

/-!
# Line S, K26: the facts of the real length `L ≥ q`

* `six_ne_zero`: for a prime `p ≥ 5`, `6 ≠ 0` in `ZMod p`.
* `twin_two_strikes`: two teeth, at `L ≥ p` every phase `f` of the row `p` strikes at least two columns of the
  window `0 .. L - 1`: the column where `p ∣ 6(f + x) - 1` and the column where `p ∣ 6(f + x) + 1`, both
  below `p`, are distinct because `p ∤ 2`.
* `no_rows_above`: at `L ≥ q` no row `p ≤ q` reaches `3L + 2`, so the rest of the split of K21
  (`rest_nonneg`) is empty at the real length.
* `comb_split`: the grouping of the comb sum of C1 by the part of `g` on the rows above `L`:
  `Σ a_j b_j - L α β = c (Σ a_j - L α) + (Σ a_j (b_j - c) - L α (β - c))`, with `a_j = P_A(j)`,
  `b_j = P_B(j)`, `α = d_A²`, `β = d_B²`, `c = c_B`; the first group is `c_B d_A² S_A(L)`.
-/

open Finset

namespace LineS

theorem six_ne_zero (p : ℕ) (hp : p.Prime) (h5 : 5 ≤ p) : (6 : ZMod p) ≠ 0 := by
  intro h
  have h' : ((6 : ℕ) : ZMod p) = 0 := by exact_mod_cast h
  rw [ZMod.natCast_eq_zero_iff] at h'
  have := Nat.le_of_dvd (by norm_num) h'
  interval_cases p
  · norm_num at h'
  · norm_num at hp

theorem two_ne_zero_zmod (p : ℕ) (h5 : 5 ≤ p) : (2 : ZMod p) ≠ 0 := by
  intro h
  have h' : ((2 : ℕ) : ZMod p) = 0 := by exact_mod_cast h
  rw [ZMod.natCast_eq_zero_iff] at h'
  have := Nat.le_of_dvd (by norm_num) h'
  omega

/-- At `L ≥ p` every phase of the row `p` strikes two distinct columns of the window. -/
theorem twin_two_strikes (p : ℕ) (hp : p.Prime) (h5 : 5 ≤ p) (f L : ℕ) (hL : p ≤ L) :
    ∃ x ∈ Finset.Ico (0:ℤ) L, ∃ y ∈ Finset.Ico (0:ℤ) L, x ≠ y ∧
      (twinRow p).hit f x = true ∧ (twinRow p).hit f y = true := by
  have : Fact p.Prime := ⟨hp⟩
  have h6 := six_ne_zero p hp h5
  have h2 := two_ne_zero_zmod p h5
  have hinv : (6 : ZMod p) * 6⁻¹ = 1 := mul_inv_cancel₀ h6
  set a : ZMod p := 6⁻¹ - (f : ZMod p) with ha
  set b : ZMod p := -6⁻¹ - (f : ZMod p) with hb
  have hav := ZMod.val_lt a
  have hbv := ZMod.val_lt b
  refine ⟨(a.val : ℤ), ?_, (b.val : ℤ), ?_, ?_, ?_, ?_⟩
  · simp only [Finset.mem_Ico]
    constructor
    · positivity
    · exact_mod_cast (lt_of_lt_of_le hav hL)
  · simp only [Finset.mem_Ico]
    constructor
    · positivity
    · exact_mod_cast (lt_of_lt_of_le hbv hL)
  · intro hxy
    have hval : a.val = b.val := by exact_mod_cast hxy
    have hab : a = b := ZMod.val_injective p hval
    have : (2 : ZMod p) = 0 := by
      have e : (2 : ZMod p) = 6 * (a - b) := by rw [ha, hb]; linear_combination (-2 : ZMod p) * hinv
      rw [e, hab, sub_self, mul_zero]
    exact h2 this
  · simp only [twinRow, decide_eq_true_eq]
    left
    rw [← ZMod.intCast_zmod_eq_zero_iff_dvd]
    push_cast
    rw [ZMod.natCast_zmod_val, ha]
    linear_combination hinv
  · simp only [twinRow, decide_eq_true_eq]
    right
    rw [← ZMod.intCast_zmod_eq_zero_iff_dvd]
    push_cast
    rw [ZMod.natCast_zmod_val, hb]
    linear_combination (-1 : ZMod p) * hinv

/-- At `L ≥ q` the rows `p ≤ q` all lie below `3L + 2`: the rest of the split is empty. -/
theorem no_rows_above (high : List ℕ) (q L : ℕ) (hq : ∀ p ∈ high, p ≤ q) (hL : q ≤ L) :
    high.filter (fun p => decide (3 * L + 2 ≤ p)) = [] := by
  rw [List.filter_eq_nil_iff]
  intro p hp
  have := hq p hp
  simp only [decide_eq_true_eq]
  omega

/-- The grouping of the comb sum by the part of `g` on the rows above `L`. -/
theorem comb_split (n : ℕ) (a b : ℕ → ℝ) (α β c : ℝ) :
    (∑ j ∈ range n, a j * b j) - n * (α * β)
      = c * ((∑ j ∈ range n, a j) - n * α)
        + ((∑ j ∈ range n, a j * (b j - c)) - n * α * (β - c)) := by
  have e : ∑ j ∈ range n, a j * (b j - c) = (∑ j ∈ range n, a j * b j) - c * ∑ j ∈ range n, a j := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro j _
    ring
  rw [e]
  ring

end LineS
