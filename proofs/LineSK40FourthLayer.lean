import LineSK39CubeLayer

/-!
# Line S, K40: the 4th-power layer

* `D4_unit` (H2): `D_4 (v + 1/v) = v^4 + 1/v^4` with `D_4 z = z^4 - 4 z^2 + 2`: a root `z = v + 1/v` of `D_4 z = x` is a
  4th root `v` of `u` (with `x = u + 1/u`), and back.
* `quartic_split`: `z^4 - 4z^2 + 2 - x = (z^2 - 2)^2 - (x + 2)`: the roots are `z^2 = 2 ± s`, `s^2 = x + 2`.
* `norm_two`: with `s^2 = x + 2`, `(2 + s)(2 - s) = 2 - x`.
* `power_layer` (H1, G2): in `ℤ/(d n)` with `e ∣ d n`, the element `n k` (`k` prime to `e`) is `e` times an element iff
  `e ∣ n`. With `d = 9` (right leg, order 9) and `d = 18` (left leg, order 18) and `e = 2^b`: the 2-part of a struck
  `u_p`.
-/

namespace LineS

theorem D4_unit {F : Type*} [Field F] {v : F} (hv : v ≠ 0) :
    (v + v⁻¹) ^ 4 - 4 * (v + v⁻¹) ^ 2 + 2 = v ^ 4 + (v ^ 4)⁻¹ := by
  field_simp
  ring

theorem quartic_split {R : Type*} [CommRing R] (z x : R) :
    z ^ 4 - 4 * z ^ 2 + 2 - x = (z ^ 2 - 2) ^ 2 - (x + 2) := by ring

theorem norm_two {R : Type*} [CommRing R] {s x : R} (h : s ^ 2 = x + 2) : (2 + s) * (2 - s) = 2 - x := by
  linear_combination (-1 : R) * h

theorem power_layer {e d n k : ℕ} (he : e ∣ d * n) (hk : Nat.Coprime e k) :
    (∃ j : ℕ, e * j ≡ n * k [MOD d * n]) ↔ e ∣ n := by
  constructor
  · rintro ⟨j, hj⟩
    have hj' : e * j % (d * n) = n * k % (d * n) := hj
    have h1 : e ∣ e * j % (d * n) := (Nat.dvd_mod_iff he).mpr (dvd_mul_right e j)
    rw [hj'] at h1
    have h2 : e ∣ n * k := (Nat.dvd_mod_iff he).mp h1
    exact hk.dvd_of_dvd_mul_right h2
  · rintro ⟨c, rfl⟩
    exact ⟨c * k, by unfold Nat.ModEq; rw [show e * (c * k) = e * c * k by ring]⟩

end LineS
