import LineSK38Cubic

/-!
# Line S, K39: the cube layer

* `T_unit` (G1): `T (v + 1/v) = v^3 + 1/v^3` in any field: a root `y = v + 1/v` of `y^3 - 3y = x` is a cube root `v` of
  `u` (with `x = u + 1/u`), and back.
* `cube_layer` (G2): in the cyclic group `ℤ/(d n)` the element `n k` (`k` prime to `3`) is three times an element iff
  `3 ∣ n`. With `d = 9` (order 9, the right leg) and `d = 18` (order 18, the left leg): a struck `u_p` is a cube in `G`
  iff `27 ∣ |G|`.
* `disc_cubic`: the discriminant of `y^3 - 3y - x` is `-27 (x^2 - 4)`.
* `reduced_first`: a row `p` with `4 p^2 ≤ |D|` represented by `(p, b, c)` with `b^2 + |D| = 4 p c` has `p ≤ c`: below
  `sqrt |D| / 2` a row is the first coefficient of a reduced form.
-/

namespace LineS

theorem T_unit {F : Type*} [Field F] {v : F} (hv : v ≠ 0) :
    (v + v⁻¹) ^ 3 - 3 * (v + v⁻¹) = v ^ 3 + (v ^ 3)⁻¹ := by
  field_simp
  ring

theorem cube_layer {d n k : ℕ} (hd : 3 ∣ d) (hk : Nat.Coprime 3 k) :
    (∃ j : ℕ, 3 * j ≡ n * k [MOD d * n]) ↔ 3 ∣ n := by
  constructor
  · rintro ⟨j, hj⟩
    have hj' : 3 * j % (d * n) = n * k % (d * n) := hj
    have h3 : 3 ∣ d * n := dvd_mul_of_dvd_left hd n
    have h1 : 3 ∣ 3 * j % (d * n) := (Nat.dvd_mod_iff h3).mpr (dvd_mul_right 3 j)
    rw [hj'] at h1
    have h2 : 3 ∣ n * k := (Nat.dvd_mod_iff h3).mp h1
    exact hk.dvd_of_dvd_mul_right h2
  · rintro ⟨c, rfl⟩
    exact ⟨c * k, by unfold Nat.ModEq; rw [show 3 * (c * k) = 3 * c * k by ring]⟩

theorem disc_cubic (x : ℤ) : -4 * (-3) ^ 3 - 27 * x ^ 2 = -27 * (x ^ 2 - 4) := by ring

theorem reduced_first {p b c A : ℤ} (hp : 0 < p) (hA : 4 * p ^ 2 ≤ A) (h : b ^ 2 + A = 4 * p * c) : p ≤ c := by
  nlinarith [sq_nonneg b]

end LineS
