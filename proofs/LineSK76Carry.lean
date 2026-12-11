import LineSK75Chain

/-!
# Line S, K76: the carry of mirror-slot factors from one level's rows to the next

A row of a leg: signed value `ps = 1 - 6y`, signed cofactor `1 - 6t`; minus leg `-(Y - 1) = ps (1 - 6t)`, plus leg
`Y + 1 = ps (1 - 6t)`. Its mirror slot is `ps - 2` up to sign.

* `next_leg_L`, `next_leg_R`: the legs of the next level as polynomials in `P = ps (1 - 6t)`.
* `hand_pin_L`, `hand_pin_R`: a divisor `d` of the mirror slot pins the level value at the hand:
  `Y = 12t - 1` (minus leg) or `Y = 1 - 12t` (plus leg) mod `d`.
* `carry_LL`, `carry_LR`, `carry_RL`, `carry_RR`: such a `d` is a pin of every later level `T^j(Y)` with pin value
  `T^j(12t - 1)` or `T^j(1 - 12t)`. It divides the mirror slot of a row `(ps', t')` of a later leg iff `12t'` hits one
  residue mod `d`.
* `row_align_same`, `row_align_cross` (`j = 0`): `d` divides the mirror slots of two rows of the same minus leg iff
  `d ∣ 12(t' - t)`; of a minus-leg row and a plus-leg row of one level iff `d ∣ 12(t + t') - 2`.
-/

namespace LineS

theorem next_leg_L {Y P : ℤ} (h : -(Y - 1) = P) :
    Tc Y - 1 = -P ^ 3 + 3 * P ^ 2 - 3 ∧ Tc Y + 1 = -P ^ 3 + 3 * P ^ 2 - 1 := by
  have e : Y = 1 - P := by linarith
  subst e
  constructor <;> (unfold Tc; ring)

theorem next_leg_R {Y P : ℤ} (h : Y + 1 = P) :
    Tc Y - 1 = P ^ 3 - 3 * P ^ 2 + 1 ∧ Tc Y + 1 = P ^ 3 - 3 * P ^ 2 + 3 := by
  have e : Y = P - 1 := by linarith
  subst e
  constructor <;> (unfold Tc; ring)

theorem hand_pin_L {Y ps t d : ℤ} (hu : -(Y - 1) = ps * (1 - 6 * t)) (hd : d ∣ ps - 2) :
    d ∣ Y - (12 * t - 1) := by
  rw [hand_value hu]
  exact dvd_neg.mpr (dvd_mul_of_dvd_left hd _)

theorem hand_pin_R {Y ps t d : ℤ} (hu : Y + 1 = ps * (1 - 6 * t)) (hd : d ∣ ps - 2) :
    d ∣ Y - (1 - 12 * t) := by
  rw [hand_value' hu]
  exact dvd_mul_of_dvd_left hd _

theorem carry_LL {Y ps t d ps' t' : ℤ} (j : ℕ) (hu : -(Y - 1) = ps * (1 - 6 * t)) (hd : d ∣ ps - 2)
    (hu' : -(Tc^[j] Y - 1) = ps' * (1 - 6 * t')) (hc : IsCoprime d (1 - 6 * t')) :
    d ∣ ps' - 2 ↔ d ∣ 12 * t' - (Tc^[j] (12 * t - 1) + 1) :=
  mirror_pin_L hu' hc (tc_iter_dvd_sub d Y (12 * t - 1) (hand_pin_L hu hd) j)

theorem carry_LR {Y ps t d ps' t' : ℤ} (j : ℕ) (hu : -(Y - 1) = ps * (1 - 6 * t)) (hd : d ∣ ps - 2)
    (hu' : Tc^[j] Y + 1 = ps' * (1 - 6 * t')) (hc : IsCoprime d (1 - 6 * t')) :
    d ∣ ps' - 2 ↔ d ∣ (Tc^[j] (12 * t - 1) - 1) + 12 * t' :=
  mirror_pin_R hu' hc (tc_iter_dvd_sub d Y (12 * t - 1) (hand_pin_L hu hd) j)

theorem carry_RL {Y ps t d ps' t' : ℤ} (j : ℕ) (hu : Y + 1 = ps * (1 - 6 * t)) (hd : d ∣ ps - 2)
    (hu' : -(Tc^[j] Y - 1) = ps' * (1 - 6 * t')) (hc : IsCoprime d (1 - 6 * t')) :
    d ∣ ps' - 2 ↔ d ∣ 12 * t' - (Tc^[j] (1 - 12 * t) + 1) :=
  mirror_pin_L hu' hc (tc_iter_dvd_sub d Y (1 - 12 * t) (hand_pin_R hu hd) j)

theorem carry_RR {Y ps t d ps' t' : ℤ} (j : ℕ) (hu : Y + 1 = ps * (1 - 6 * t)) (hd : d ∣ ps - 2)
    (hu' : Tc^[j] Y + 1 = ps' * (1 - 6 * t')) (hc : IsCoprime d (1 - 6 * t')) :
    d ∣ ps' - 2 ↔ d ∣ (Tc^[j] (1 - 12 * t) - 1) + 12 * t' :=
  mirror_pin_R hu' hc (tc_iter_dvd_sub d Y (1 - 12 * t) (hand_pin_R hu hd) j)

theorem row_align_same {Y ps t d ps' t' : ℤ} (hu : -(Y - 1) = ps * (1 - 6 * t)) (hd : d ∣ ps - 2)
    (hu' : -(Y - 1) = ps' * (1 - 6 * t')) (hc : IsCoprime d (1 - 6 * t')) :
    d ∣ ps' - 2 ↔ d ∣ 12 * (t' - t) := by
  have h := carry_LL 0 hu hd (by rw [Function.iterate_zero_apply]; exact hu') hc
  rw [Function.iterate_zero_apply, show 12 * t' - (12 * t - 1 + 1) = 12 * (t' - t) by ring] at h
  exact h

theorem row_align_cross {Y ps t d ps' t' : ℤ} (hu : -(Y - 1) = ps * (1 - 6 * t)) (hd : d ∣ ps - 2)
    (hu' : Y + 1 = ps' * (1 - 6 * t')) (hc : IsCoprime d (1 - 6 * t')) :
    d ∣ ps' - 2 ↔ d ∣ 12 * (t + t') - 2 := by
  have h := carry_LR 0 hu hd (by rw [Function.iterate_zero_apply]; exact hu') hc
  rw [Function.iterate_zero_apply, show 12 * t - 1 - 1 + 12 * t' = 12 * (t + t') - 2 by ring] at h
  exact h

end LineS
