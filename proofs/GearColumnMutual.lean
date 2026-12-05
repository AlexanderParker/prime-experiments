import Mathlib

/-!
# Mutual strikes between gear columns (clean room node R.1.1, 2026-11-21)

The gear column of a gear `p` is column `p`, the pair `(6p - 1, 6p + 1)`.
Gear `h` strikes column `g` when `h` divides a member: `h ∣ 6g - 1 ∨ h ∣ 6g + 1`.

Law: for primes `5 ≤ h < g`, if `h` strikes column `g` and `g` strikes column `h`,
then `h ≤ 11` and `g ≤ 67`; the pairs are exactly
`(5, 29), (5, 31), (7, 41), (7, 43), (11, 13)`.

Mechanism: `g ∣ 6h + e₂` with `6h + 1 < 6g` gives `g c = 6h + e₂`, `1 ≤ c ≤ 5`;
`h ∣ 6g + e₁` gives `h d = 6g + e₁`; eliminating `g`,
`h (c d - 36) = c e₁ + 6 e₂`, a nonzero integer of absolute value at most 11.
-/

namespace GearColumnMutual

/-- Gear `h` strikes column `n`: it divides a member of `(6n - 1, 6n + 1)`. -/
def StrikesCol (h n : ℕ) : Prop := h ∣ 6 * n - 1 ∨ h ∣ 6 * n + 1

theorem int_form_minus {h n : ℕ} (hn : 1 ≤ n) (hd : h ∣ 6 * n - 1) :
    ∃ d : ℤ, (h : ℤ) * d = 6 * n + (-1) := by
  obtain ⟨d, hd⟩ := hd
  refine ⟨d, ?_⟩
  have : (6 * n - 1 : ℕ) = h * d := hd
  zify [show 1 ≤ 6 * n by omega] at this
  linarith

theorem int_form_plus {h n : ℕ} (hd : h ∣ 6 * n + 1) :
    ∃ d : ℤ, (h : ℤ) * d = 6 * n + 1 := by
  obtain ⟨d, hd⟩ := hd
  exact ⟨d, by exact_mod_cast hd.symm⟩

theorem int_form {h n : ℕ} (hn : 1 ≤ n) (hs : StrikesCol h n) :
    ∃ e : ℤ, (e = 1 ∨ e = -1) ∧ ∃ d : ℤ, (h : ℤ) * d = 6 * n + e := by
  rcases hs with hs | hs
  · exact ⟨-1, Or.inr rfl, int_form_minus hn hs⟩
  · exact ⟨1, Or.inl rfl, int_form_plus hs⟩

/-- The bound: mutual strikes between gear columns need `h ≤ 11` and `g ≤ 67`. -/
theorem mutual_strike_bound {h g : ℕ} (h5 : 5 ≤ h) (hlt : h < g)
    (hs : StrikesCol h g) (gs : StrikesCol g h) : h ≤ 11 ∧ g ≤ 67 := by
  obtain ⟨e1, he1, d, hd⟩ := int_form (by omega) hs
  obtain ⟨e2, he2, c, hc⟩ := int_form (by omega) gs
  have hH : (5 : ℤ) ≤ h := by exact_mod_cast h5
  have hG : (h : ℤ) + 1 ≤ g := by exact_mod_cast hlt
  -- 1 ≤ c ≤ 5
  have hc1 : (1 : ℤ) ≤ c := by
    by_contra hneg
    rw [not_le] at hneg
    rcases he2 with rfl | rfl <;> nlinarith
  have hc5 : c ≤ (5 : ℤ) := by
    by_contra hneg
    rw [not_le] at hneg
    rcases he2 with rfl | rfl <;> nlinarith
  -- the eliminant
  have hX : (h : ℤ) ∣ c * e1 + 6 * e2 :=
    ⟨c * d - 36, by linear_combination (-c) * hd - 6 * hc⟩
  have hsmall : c * e1 + 6 * e2 ≠ 0 ∧ |c * e1 + 6 * e2| ≤ 11 := by
    have hcs : c = 1 ∨ c = 2 ∨ c = 3 ∨ c = 4 ∨ c = 5 := by omega
    rcases he1 with rfl | rfl <;> rcases he2 with rfl | rfl <;>
      rcases hcs with rfl | rfl | rfl | rfl | rfl
    all_goals norm_num
  have hle : (h : ℤ) ≤ |c * e1 + 6 * e2| :=
    Int.le_of_dvd (abs_pos.mpr hsmall.1) ((dvd_abs _ _).mpr hX)
  have hh11 : (h : ℤ) ≤ 11 := le_trans hle hsmall.2
  refine ⟨by exact_mod_cast hh11, ?_⟩
  have : (g : ℤ) ≤ 67 := by
    rcases he2 with rfl | rfl <;> nlinarith
  exact_mod_cast this

/-- The exact list of mutual strikes between gear columns. -/
theorem mutual_strike_list {h g : ℕ} (hh : h.Prime) (hg : g.Prime) (h5 : 5 ≤ h) (hlt : h < g)
    (hs : StrikesCol h g) (gs : StrikesCol g h) :
    (h = 5 ∧ g = 29) ∨ (h = 5 ∧ g = 31) ∨ (h = 7 ∧ g = 41) ∨ (h = 7 ∧ g = 43) ∨
      (h = 11 ∧ g = 13) := by
  obtain ⟨hb, gb⟩ := mutual_strike_bound h5 hlt hs gs
  unfold StrikesCol at hs gs
  interval_cases h <;> interval_cases g <;> revert hh hg hs gs <;> norm_num

/-- Each listed pair is a mutual strike. -/
theorem mutual_strike_list_real :
    (StrikesCol 5 29 ∧ StrikesCol 29 5) ∧ (StrikesCol 5 31 ∧ StrikesCol 31 5) ∧
    (StrikesCol 7 41 ∧ StrikesCol 41 7) ∧ (StrikesCol 7 43 ∧ StrikesCol 43 7) ∧
    (StrikesCol 11 13 ∧ StrikesCol 13 11) := by
  unfold StrikesCol; norm_num

end GearColumnMutual
