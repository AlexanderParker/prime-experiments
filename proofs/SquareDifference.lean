import Mathlib.Data.Nat.Prime.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Algebra.Ring.Divisibility.Basic

/-!
# Home rows (F1) and the square difference (SD) at a centre `M = 6 P t`

* `F1`: a divisor `k` of `P` divides `(6 P t)^2 + 6 i + e` exactly when it divides `6 i + e`.
* `SD`: the member `M^2 - a^2 = (M - a)(M + a)` is not prime for `1 ≤ a` and `a + 2 ≤ M`; it is the lower
  member of the column `i = (1 - a^2)/6` (`6 i - 1 = -a^2`) at the centre `M^2`, struck at every `M`.
-/

namespace SquareDifference

/-- F1: the rows of `P` act around `(6 P t)^2` exactly as on `6 i + e`. -/
theorem F1 (P k : ℕ) (hk : k ∣ P) (t i e : ℤ) :
    (k : ℤ) ∣ (6 * P * t) ^ 2 + (6 * i + e) ↔ (k : ℤ) ∣ 6 * i + e := by
  have hkP : (k : ℤ) ∣ (P : ℤ) := Int.natCast_dvd_natCast.mpr hk
  have hd : (k : ℤ) ∣ (6 * P * t) ^ 2 :=
    Dvd.dvd.pow (Dvd.dvd.mul_right (Dvd.dvd.mul_left hkP 6) t) two_ne_zero
  constructor
  · intro h
    have := dvd_sub h hd
    simpa using this
  · intro h
    exact dvd_add hd h

/-- A product `c (c + 2a)` with `2 ≤ c`, `1 ≤ a` is not prime. -/
theorem not_prime_mul_shift (c a : ℕ) (hc : 2 ≤ c) (ha : 1 ≤ a) : ¬ (c * (c + 2 * a)).Prime := by
  intro hp
  rcases hp.eq_one_or_self_of_dvd c (Dvd.intro _ rfl) with h1 | h1
  · omega
  · have h2 : c * 1 = c * (c + 2 * a) := by rw [mul_one]; exact h1
    have h3 : 1 = c + 2 * a := Nat.eq_of_mul_eq_mul_left (by omega) h2
    omega

/-- SD: `y = M^2 - a^2` (given as `y + a^2 = M^2`) is not prime when `1 ≤ a` and `a + 2 ≤ M`. -/
theorem SD (M a y : ℕ) (ha : 1 ≤ a) (haM : a + 2 ≤ M) (hy : y + a * a = M * M) : ¬ y.Prime := by
  obtain ⟨c, rfl⟩ : ∃ c, M = c + a := ⟨M - a, by omega⟩
  have hc : 2 ≤ c := by omega
  have hyc : y = c * (c + 2 * a) := by nlinarith
  rw [hyc]
  exact not_prime_mul_shift c a hc ha

/-- SD at a centre: for every centre `M = 6 P t` with `a + 2 ≤ M`, the member `M^2 - a^2` is composite. -/
theorem SD_centre (P t a y : ℕ) (ha : 1 ≤ a) (haM : a + 2 ≤ 6 * P * t)
    (hy : y + a * a = (6 * P * t) * (6 * P * t)) : ¬ y.Prime :=
  SD (6 * P * t) a y ha haM hy

end SquareDifference
