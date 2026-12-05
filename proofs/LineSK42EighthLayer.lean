import LineSK41Crossing

/-!
# Line S, K42: the 2-adic conductor of chi_4 and the 8th-power layer

* `D8_unit` (C): `D_8 (v + 1/v) = v^8 + 1/v^8` with `D_8 z = z^8 - 8z^6 + 20z^4 - 16z^2 + 2`.
* `D8_comp`: `D_8 = D_4^2 - 2`; the roots are `z = sqrt(2 + sqrt(2 + sqrt(x + 2)))` and conjugates.
* `comm_eight`, `comm_four` (step 4): in `C8 ⋊ (Z/8)^*` the commutators of `C8` with `a` form `(a - 1) C8`, of size
  4, 2, 4 for `a = 3, 5, 7`; in `C4 ⋊ (Z/4)^*`, of size 2 for `a = 3`.
* `norm_one_two_even`, `norm_one_two_odd`, `norm_one_four` (step 2, large valuations): norms of `1 + 2y` and `1 + 4y`
  mod 8 in `Z_2[sqrt d]`.
-/

namespace LineS

theorem D8_unit {F : Type*} [Field F] {v : F} (hv : v ≠ 0) :
    (v + v⁻¹) ^ 8 - 8 * (v + v⁻¹) ^ 6 + 20 * (v + v⁻¹) ^ 4 - 16 * (v + v⁻¹) ^ 2 + 2 = v ^ 8 + (v ^ 8)⁻¹ := by
  field_simp
  ring

theorem D8_comp {R : Type*} [CommRing R] (z : R) :
    z ^ 8 - 8 * z ^ 6 + 20 * z ^ 4 - 16 * z ^ 2 + 2 = (z ^ 4 - 4 * z ^ 2 + 2) ^ 2 - 2 := by ring

theorem comm_eight :
    (Finset.univ.image (fun k : ZMod 8 => (2 : ZMod 8) * k)).card = 4 ∧
    (Finset.univ.image (fun k : ZMod 8 => (4 : ZMod 8) * k)).card = 2 ∧
    (Finset.univ.image (fun k : ZMod 8 => (6 : ZMod 8) * k)).card = 4 := by decide

theorem comm_four : (Finset.univ.image (fun k : ZMod 4 => (2 : ZMod 4) * k)).card = 2 := by decide

theorem norm_one_two_even : ∀ a b e : ZMod 8, (1 + 2 * a) ^ 2 - 4 * (2 * e) * b ^ 2 = 1 := by decide

theorem norm_one_two_odd : ∀ a d : ZMod 8, d = 3 ∨ d = 7 → (1 + 2 * a) ^ 2 - 4 * d = 5 := by decide

theorem norm_one_four : ∀ a b d : ZMod 8, (1 + 4 * a) ^ 2 - 16 * d * b ^ 2 = 1 := by decide

end LineS
