import LineSK37Curve

/-!
# Line S, K38: the cubic level in the u-coordinate

`Tc x = x^3 - 3 x`; the right leg of the cubic column is struck where `x^3 - 3x + 1 = 0`, the left where
`x^3 - 3x - 1 = 0` (mod a row `p`).

* `Tc_neg`: the turn `x -> -x` swaps the legs (E1).
* `Tc_S`: `T (y^2 - 2) = (T y)^2 - 2`: the squaring step `S y = y^2 - 2` commutes with `T`, so it maps the struck
  classes of a leg to struck classes of the same leg (E1).
* `S_cycle`: `S (S (S y)) - y = (y - 2)(y + 1)(y^3 + y^2 - 2y - 1)(y^3 - 3y + 1)`: on the struck classes of the right
  leg `S` has period 3 (E1).
* `right_squares`, `left_squares` (E3): at a struck class, `x + 2` and `3 (2 - x)` (right) or `2 - x` and `3 (x + 2)`
  (left) are squares mod `p`.
* `right_type`, `left_type` (E2): at a struck class, `-3 (x^2 - 4)` is a square mod `p`.
* `band` (E4): no row `p ≥ 5` strikes a column with `x = -2, -1, 0, 1, 2 mod p`.
-/

namespace LineS

theorem Tc_neg (x : ℤ) : Tc (-x) = - Tc x := by unfold Tc; ring

theorem Tc_S (y : ℤ) : Tc (y ^ 2 - 2) = (Tc y) ^ 2 - 2 := by unfold Tc; ring

theorem S_cycle (y : ℤ) :
    ((y ^ 2 - 2) ^ 2 - 2) ^ 2 - 2 - y = (y - 2) * (y + 1) * (y ^ 3 + y ^ 2 - 2 * y - 1) * (y ^ 3 - 3 * y + 1) := by
  ring

theorem right_squares {p : ℕ} [Fact p.Prime] (hp3 : (3 : ZMod p) ≠ 0) {x : ZMod p}
    (h : x ^ 3 - 3 * x + 1 = 0) : IsSquare (x + 2) ∧ IsSquare (3 * (2 - x)) := by
  have h1 : x - 1 ≠ 0 := by
    intro h0
    have hx : x = 1 := sub_eq_zero.mp h0
    have e : x ^ 3 - 3 * x + 1 = -1 := by rw [hx]; ring
    rw [e] at h
    exact one_ne_zero (neg_eq_zero.mp h)
  have h2 : x + 1 ≠ 0 := by
    intro h0
    have hx : x = -1 := eq_neg_of_add_eq_zero_left h0
    have e : x ^ 3 - 3 * x + 1 = 3 := by rw [hx]; ring
    rw [e] at h
    exact hp3 h
  have i1 : (x - 1) * (x - 1)⁻¹ = 1 := mul_inv_cancel₀ h1
  have i2 : (x + 1) * (x + 1)⁻¹ = 1 := mul_inv_cancel₀ h2
  have e1 : (x + 2) * (x - 1) ^ 2 = 1 := by linear_combination h
  have e2 : 3 * (2 - x) * (x + 1) ^ 2 = 9 := by linear_combination (-3) * h
  constructor
  · refine ⟨(x - 1)⁻¹, ?_⟩
    calc x + 2 = (x + 2) * ((x - 1) * (x - 1)⁻¹) ^ 2 := by rw [i1]; ring
      _ = ((x + 2) * (x - 1) ^ 2) * ((x - 1)⁻¹ * (x - 1)⁻¹) := by ring
      _ = (x - 1)⁻¹ * (x - 1)⁻¹ := by rw [e1]; ring
  · refine ⟨3 * (x + 1)⁻¹, ?_⟩
    calc 3 * (2 - x) = 3 * (2 - x) * ((x + 1) * (x + 1)⁻¹) ^ 2 := by rw [i2]; ring
      _ = (3 * (2 - x) * (x + 1) ^ 2) * ((x + 1)⁻¹ * (x + 1)⁻¹) := by ring
      _ = 3 * (x + 1)⁻¹ * (3 * (x + 1)⁻¹) := by rw [e2]; ring

theorem left_squares {p : ℕ} [Fact p.Prime] (hp3 : (3 : ZMod p) ≠ 0) {x : ZMod p}
    (h : x ^ 3 - 3 * x - 1 = 0) : IsSquare (2 - x) ∧ IsSquare (3 * (x + 2)) := by
  have h1 : x - 1 ≠ 0 := by
    intro h0
    have hx : x = 1 := sub_eq_zero.mp h0
    have e : x ^ 3 - 3 * x - 1 = -3 := by rw [hx]; ring
    rw [e] at h
    exact hp3 (neg_eq_zero.mp h)
  have h2 : x + 1 ≠ 0 := by
    intro h0
    have hx : x = -1 := eq_neg_of_add_eq_zero_left h0
    have e : x ^ 3 - 3 * x - 1 = 1 := by rw [hx]; ring
    rw [e] at h
    exact one_ne_zero h
  have i1 : (x - 1) * (x - 1)⁻¹ = 1 := mul_inv_cancel₀ h1
  have i2 : (x + 1) * (x + 1)⁻¹ = 1 := mul_inv_cancel₀ h2
  have e1 : (2 - x) * (x + 1) ^ 2 = 1 := by linear_combination (-1) * h
  have e2 : 3 * (x + 2) * (x - 1) ^ 2 = 9 := by linear_combination 3 * h
  constructor
  · refine ⟨(x + 1)⁻¹, ?_⟩
    calc 2 - x = (2 - x) * ((x + 1) * (x + 1)⁻¹) ^ 2 := by rw [i2]; ring
      _ = ((2 - x) * (x + 1) ^ 2) * ((x + 1)⁻¹ * (x + 1)⁻¹) := by ring
      _ = (x + 1)⁻¹ * (x + 1)⁻¹ := by rw [e1]; ring
  · refine ⟨3 * (x - 1)⁻¹, ?_⟩
    calc 3 * (x + 2) = 3 * (x + 2) * ((x - 1) * (x - 1)⁻¹) ^ 2 := by rw [i1]; ring
      _ = (3 * (x + 2) * (x - 1) ^ 2) * ((x - 1)⁻¹ * (x - 1)⁻¹) := by ring
      _ = 3 * (x - 1)⁻¹ * (3 * (x - 1)⁻¹) := by rw [e2]; ring

theorem right_type {p : ℕ} [Fact p.Prime] (hp3 : (3 : ZMod p) ≠ 0) {x : ZMod p}
    (h : x ^ 3 - 3 * x + 1 = 0) : IsSquare (-3 * (x ^ 2 - 4)) := by
  obtain ⟨⟨a, ha⟩, ⟨b, hb⟩⟩ := right_squares hp3 h
  refine ⟨a * b, ?_⟩
  rw [show -3 * (x ^ 2 - 4) = (x + 2) * (3 * (2 - x)) by ring, ha, hb]
  ring

theorem left_type {p : ℕ} [Fact p.Prime] (hp3 : (3 : ZMod p) ≠ 0) {x : ZMod p}
    (h : x ^ 3 - 3 * x - 1 = 0) : IsSquare (-3 * (x ^ 2 - 4)) := by
  obtain ⟨⟨a, ha⟩, ⟨b, hb⟩⟩ := left_squares hp3 h
  refine ⟨a * b, ?_⟩
  rw [show -3 * (x ^ 2 - 4) = (2 - x) * (3 * (x + 2)) by ring, ha, hb]
  ring

/-- E4, the band at home. -/
theorem band {p : ℕ} (h5 : 5 ≤ p) {x c : ℤ} (hc : c = -2 ∨ c = -1 ∨ c = 0 ∨ c = 1 ∨ c = 2)
    (h : x ≡ c [ZMOD p]) : ¬ (p : ℤ) ∣ Tc x - 1 ∧ ¬ (p : ℤ) ∣ Tc x + 1 := by
  have hT := T_modEq h
  have e1 : (p : ℤ) ∣ Tc x - 1 ↔ (p : ℤ) ∣ Tc c - 1 := by
    rw [← Int.modEq_zero_iff_dvd, ← Int.modEq_zero_iff_dvd]
    exact ⟨fun h' => (hT.sub_right 1).symm.trans h', fun h' => (hT.sub_right 1).trans h'⟩
  have e2 : (p : ℤ) ∣ Tc x + 1 ↔ (p : ℤ) ∣ Tc c + 1 := by
    rw [← Int.modEq_zero_iff_dvd, ← Int.modEq_zero_iff_dvd]
    exact ⟨fun h' => (hT.add_right 1).symm.trans h', fun h' => (hT.add_right 1).trans h'⟩
  rw [e1, e2]
  exact ⟨not_dvd_small_int h5 (k := Tc c - 1) (by rcases hc with rfl | rfl | rfl | rfl | rfl <;> norm_num [Tc]),
    not_dvd_small_int h5 (k := Tc c + 1) (by rcases hc with rfl | rfl | rfl | rfl | rfl <;> norm_num [Tc])⟩

end LineS
