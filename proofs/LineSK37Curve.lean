import Mathlib

/-!
# Line S, K37: the cubic step `T` as a carry, and the linear family

`T x = x^3 - 3 x`.  The column of a level is `X / 6`, its numbers `X - 1` and `X + 1`.

* `T_sub_two`, `T_add_two`, `T_sub_one`, `T_add_one` (D5): the factorisations of the step.
* `six_dvd_T`, `six_dvd_T_three`: `6 ∣ T (3 t)`, and `6 ∣ X → 6 ∣ T X`: every level is a column.
* `step_coprime`: a prime `p ≥ 5` dividing `X^2 - 1` divides neither `T X - 1` nor `T X + 1`.
* `T_modEq`, `orbit_neg_two`, `orbit_two`, `orbit_coprime`: along the orbit `X, T X, T (T X), ...` a prime `p ≥ 5`
  divides the numbers of at most one level.
* `linear_live`: in a linear family `a m + b` every prime not dividing `a` strikes (the degree-1 case of the
  trade-off: no silent rows besides the divisors of the modulus).
-/

namespace LineS

/-- The cubic step. -/
def Tc (x : ℤ) : ℤ := x ^ 3 - 3 * x

theorem T_sub_two (x : ℤ) : Tc x - 2 = (x - 2) * (x + 1) ^ 2 := by unfold Tc; ring
theorem T_add_two (x : ℤ) : Tc x + 2 = (x + 2) * (x - 1) ^ 2 := by unfold Tc; ring
theorem T_sub_one (x : ℤ) : Tc x - 1 = (x - 2) * (x + 1) ^ 2 + 1 := by unfold Tc; ring
theorem T_add_one (x : ℤ) : Tc x + 1 = (x + 2) * (x - 1) ^ 2 - 1 := by unfold Tc; ring

theorem six_dvd_T {x : ℤ} (h : 6 ∣ x) : 6 ∣ Tc x := by
  have : Tc x = x * (x ^ 2 - 3) := by unfold Tc; ring
  rw [this]
  exact dvd_mul_of_dvd_left h _

theorem six_dvd_T_three (t : ℤ) : 6 ∣ Tc (3 * t) := by
  have e : Tc (3 * t) = 9 * (t * (3 * t ^ 2 - 1)) := by unfold Tc; ring
  have h2 : 2 ∣ t * (3 * t ^ 2 - 1) := by
    rcases Int.even_or_odd t with ⟨k, hk⟩ | ⟨k, hk⟩
    · exact ⟨k * (3 * t ^ 2 - 1), by rw [hk]; ring⟩
    · exact ⟨t * (6 * k ^ 2 + 6 * k + 1), by rw [hk]; ring⟩
  rw [e]
  obtain ⟨c, hc⟩ := h2
  exact ⟨3 * c, by rw [hc]; ring⟩

theorem not_dvd_small_int {p : ℕ} (h5 : 5 ≤ p) {k : ℤ} (hk : k = 1 ∨ k = -1 ∨ k = 3 ∨ k = -3) :
    ¬ (p : ℤ) ∣ k := by
  intro h
  have h' : p ∣ k.natAbs := Int.natCast_dvd.mp h
  have hk' : k.natAbs = 1 ∨ k.natAbs = 3 := by rcases hk with rfl | rfl | rfl | rfl <;> simp
  rcases hk' with e | e <;> rw [e] at h' <;> have := Nat.le_of_dvd (by norm_num) h' <;> omega

/-- A prime `p ≥ 5` dividing a number of one level divides no number of the next. -/
theorem step_coprime {p : ℕ} (hp : p.Prime) (h5 : 5 ≤ p) {x : ℤ} (hd : (p : ℤ) ∣ x ^ 2 - 1) :
    ¬ (p : ℤ) ∣ Tc x - 1 ∧ ¬ (p : ℤ) ∣ Tc x + 1 := by
  have hP : Prime (p : ℤ) := Nat.prime_iff_prime_int.mp hp
  have hf : x ^ 2 - 1 = (x - 1) * (x + 1) := by ring
  rw [hf] at hd
  rcases hP.dvd_or_dvd hd with h | h
  · have e1 : Tc x - 1 = (x - 1) * (x ^ 2 + x - 2) - 3 := by unfold Tc; ring
    have e2 : Tc x + 1 = (x - 1) * (x ^ 2 + x - 2) - 1 := by unfold Tc; ring
    have hm : (p : ℤ) ∣ (x - 1) * (x ^ 2 + x - 2) := dvd_mul_of_dvd_left h _
    constructor
    · intro hd'
      rw [e1] at hd'
      exact not_dvd_small_int h5 (k := 3) (by norm_num) (by simpa using (dvd_sub_right hm).mp hd')
    · intro hd'
      rw [e2] at hd'
      exact not_dvd_small_int h5 (k := 1) (by norm_num) (by simpa using (dvd_sub_right hm).mp hd')
  · have e1 : Tc x - 1 = (x + 1) * (x ^ 2 - x - 2) + 1 := by unfold Tc; ring
    have e2 : Tc x + 1 = (x + 1) * (x ^ 2 - x - 2) + 3 := by unfold Tc; ring
    have hm : (p : ℤ) ∣ (x + 1) * (x ^ 2 - x - 2) := dvd_mul_of_dvd_left h _
    constructor
    · intro hd'
      rw [e1] at hd'
      exact not_dvd_small_int h5 (k := 1) (by norm_num) ((dvd_add_right hm).mp hd')
    · intro hd'
      rw [e2] at hd'
      exact not_dvd_small_int h5 (k := 3) (by norm_num) ((dvd_add_right hm).mp hd')

theorem T_modEq {n : ℤ} {x y : ℤ} (h : x ≡ y [ZMOD n]) : Tc x ≡ Tc y [ZMOD n] := by
  unfold Tc
  exact Int.ModEq.sub (h.pow 3) (h.mul_left 3)

/-- Once a level is `-2 mod p`, every later level is. -/
theorem orbit_neg_two {n : ℤ} {x : ℤ} (h : x ≡ -2 [ZMOD n]) : ∀ j : ℕ, Tc^[j] x ≡ -2 [ZMOD n] := by
  intro j
  induction j with
  | zero => simpa using h
  | succ j ih =>
      rw [Function.iterate_succ_apply']
      have := T_modEq ih
      have hT : Tc (-2) = -2 := by unfold Tc; norm_num
      rwa [hT] at this

theorem orbit_two {n : ℤ} {x : ℤ} (h : x ≡ 2 [ZMOD n]) : ∀ j : ℕ, Tc^[j] x ≡ 2 [ZMOD n] := by
  intro j
  induction j with
  | zero => simpa using h
  | succ j ih =>
      rw [Function.iterate_succ_apply']
      have := T_modEq ih
      have hT : Tc 2 = 2 := by unfold Tc; norm_num
      rwa [hT] at this

/-- Along the orbit a prime `p ≥ 5` divides the numbers of at most one level. -/
theorem orbit_coprime {p : ℕ} (hp : p.Prime) (h5 : 5 ≤ p) {x : ℤ} (hd : (p : ℤ) ∣ x ^ 2 - 1) (j : ℕ) :
    ¬ (p : ℤ) ∣ Tc^[j + 1] x - 1 ∧ ¬ (p : ℤ) ∣ Tc^[j + 1] x + 1 := by
  have hP : Prime (p : ℤ) := Nat.prime_iff_prime_int.mp hp
  have hf : x ^ 2 - 1 = (x - 1) * (x + 1) := by ring
  rw [hf] at hd
  rw [Function.iterate_succ_apply]
  rcases hP.dvd_or_dvd hd with h | h
  · have hx : x ≡ 1 [ZMOD p] := (Int.ModEq.symm (Int.modEq_iff_dvd.mpr (by simpa using h)))
    have h1 : Tc x ≡ -2 [ZMOD p] := by
      have := T_modEq hx
      have hT : Tc 1 = -2 := by unfold Tc; norm_num
      rwa [hT] at this
    have hj := orbit_neg_two h1 j
    constructor
    · intro hd'
      have : (p : ℤ) ∣ (-2 : ℤ) - 1 := by
        have := (Int.ModEq.sub_right 1 hj)
        exact (Int.ModEq.dvd this.symm |> fun h' => by simpa using (dvd_sub h' hd' |> fun h'' => by
          simpa [sub_sub_sub_cancel_right] using h''))
      exact not_dvd_small_int h5 (k := -3) (by norm_num) (by simpa using this)
    · intro hd'
      have : (p : ℤ) ∣ (-2 : ℤ) + 1 := by
        have := (Int.ModEq.add_right 1 hj)
        exact (Int.ModEq.dvd this.symm |> fun h' => by simpa using (dvd_sub h' hd' |> fun h'' => by
          simpa [add_sub_add_right_eq_sub] using h''))
      exact not_dvd_small_int h5 (k := -1) (by norm_num) (by simpa using this)
  · have hx : x ≡ -1 [ZMOD p] := (Int.ModEq.symm (Int.modEq_iff_dvd.mpr (by simpa using h)))
    have h1 : Tc x ≡ 2 [ZMOD p] := by
      have := T_modEq hx
      have hT : Tc (-1) = 2 := by unfold Tc; norm_num
      rwa [hT] at this
    have hj := orbit_two h1 j
    constructor
    · intro hd'
      have : (p : ℤ) ∣ (2 : ℤ) - 1 := by
        have := (Int.ModEq.sub_right 1 hj)
        exact (Int.ModEq.dvd this.symm |> fun h' => by simpa using (dvd_sub h' hd' |> fun h'' => by
          simpa [sub_sub_sub_cancel_right] using h''))
      exact not_dvd_small_int h5 (k := 1) (by norm_num) (by simpa using this)
    · intro hd'
      have : (p : ℤ) ∣ (2 : ℤ) + 1 := by
        have := (Int.ModEq.add_right 1 hj)
        exact (Int.ModEq.dvd this.symm |> fun h' => by simpa using (dvd_sub h' hd' |> fun h'' => by
          simpa [add_sub_add_right_eq_sub] using h''))
      exact not_dvd_small_int h5 (k := 3) (by norm_num) (by simpa using this)

/-- The linear family: every prime not dividing `a` strikes `a m + b` at some `m`. -/
theorem linear_live {p : ℕ} (hp : p.Prime) {a b : ℤ} (ha : ¬ (p : ℤ) ∣ a) : ∃ m : ℤ, (p : ℤ) ∣ a * m + b := by
  have := Fact.mk hp
  have ha' : (a : ZMod p) ≠ 0 := by
    intro h
    exact ha ((ZMod.intCast_zmod_eq_zero_iff_dvd a p).mp h)
  refine ⟨((-(b : ZMod p)) * (a : ZMod p)⁻¹).val, ?_⟩
  apply (ZMod.intCast_zmod_eq_zero_iff_dvd _ p).mp
  push_cast
  rw [ZMod.natCast_zmod_val]
  field_simp
  ring

end LineS
