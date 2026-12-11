import LineSK59Pair

/-!
# Line S, K60: the transfer law at every level, and the tree of a prime as one orbit

`C_a(x) = lucV x a` (K58), the Chebyshev map: `C_a(u + u⁻¹) = u ^ a + u⁻¹ ^ a`.

* `root_complex`, `lucV_comp`: `C_a (C_b x) = C_(a b) x`, through a root in the complex numbers.
* `tc_lucV`, `lucV_tc`, `lucV_level`: `T = C_3`, so `C_a ∘ T^k = T^k ∘ C_a`.
* `lucV_one`, `lucV_neg_one`: `C_a(1) = 1` for `a = ±1 mod 6`, `C_a(-1) = -1` for `3 ∤ a`.
* `lucV_sub_dvd`, `lucV_odd_dvd`, `six_transfer`: `x - z ∣ C_a x - C_a z`; `x ∣ C_a x` for odd `a`;
  `6 ∣ C_a (6n)`.
* `level_transfer`, `gate_transfer`: `T^k x ∓ 1 ∣ T^k (C_a x) ∓ 1` for `a = ±1 mod 6`; so every level-`k` row of
  the base `X` is a level-`k` row of `C_a X`, same side.
* `tree_undo`: if `a` is prime to `orderOf u`, some `C_a'` undoes `C_a` on the class `u + u⁻¹`.
* `layer_shift`, `layer_shift_even`: `ord u = c 3^(i+j)`, `b = 3^i d`, `d` prime to `3c`: `ord u^b = c 3^j`;
  `ord u = 2 3^(i+j)`, `b = 3^i 2 d'`, `d'` prime to 3: `ord u^b = 3^j`.
* `tree_orbit`, `tree_orbit_class`: in a field, `w` of order `N` and `u ^ N = 1` give `u = w ^ b`, `b < N`; so every
  class `u + u⁻¹` is `C_b(s)` for the spine `s = w + w⁻¹`.
* `tower_lower`, `tower_upper`: with `T^k(6n) = 6 m'`, `q ∣ 6M - 1` reads `N_(k+1)(6n)` through `F_1(m', M)` and
  `N'_(k+1)` through `G_1(m', M)`; `q ∣ 6M + 1` swaps the sides.
-/

namespace LineS

theorem root_complex (x : ℤ) : ∃ u : ℂ, u ≠ 0 ∧ u + u⁻¹ = (x : ℂ) := by
  have h2 : (2 : ℂ) ≠ 0 := two_ne_zero
  obtain ⟨s, hs⟩ := IsAlgClosed.exists_eq_mul_self ((x : ℂ) ^ 2 - 4)
  have hu2 : 2 * (((x : ℂ) + s) / 2) = (x : ℂ) + s := by field_simp
  have hprod : ((x + s) / 2) * ((x : ℂ) - (x + s) / 2) = 1 := by
    have h4 : (4 : ℂ) * (((x + s) / 2) * ((x : ℂ) - (x + s) / 2) - 1) = 0 := by
      linear_combination (2 * (x : ℂ) - (2 * ((x + s) / 2) + (x : ℂ) + s)) * hu2 + hs
    rcases mul_eq_zero.1 h4 with h | h
    · norm_num at h
    · exact sub_eq_zero.1 h
  refine ⟨((x : ℂ) + s) / 2, left_ne_zero_of_mul_eq_one hprod, ?_⟩
  rw [inv_eq_of_mul_eq_one_right hprod]; ring

theorem lucV_comp (x : ℤ) (a b : ℕ) : lucV (lucV x b) a = lucV x (a * b) := by
  obtain ⟨u, hu, hX⟩ := root_complex x
  have hw : u ^ b + (u ^ b)⁻¹ = ((lucV x b : ℤ) : ℂ) := by
    rw [lucV_field x u hu hX b, inv_pow]
  apply Int.cast_injective (α := ℂ)
  rw [lucV_field (lucV x b) (u ^ b) (pow_ne_zero _ hu) hw a, lucV_field x u hu hX (a * b),
    inv_pow, inv_pow, ← pow_mul, mul_comm b a]

theorem tc_lucV (x : ℤ) : Tc x = lucV x 3 := by
  have := level_lucas x 1
  simpa using this

theorem lucV_tc (x : ℤ) (a : ℕ) : lucV (Tc x) a = Tc (lucV x a) := by
  rw [tc_lucV, tc_lucV, lucV_comp, lucV_comp, mul_comm]

theorem lucV_level (x : ℤ) (a k : ℕ) : lucV (Tc^[k] x) a = Tc^[k] (lucV x a) := by
  induction k with
  | zero => rfl
  | succ k ih => rw [Function.iterate_succ_apply', Function.iterate_succ_apply', lucV_tc, ih]

theorem lucV_sub_dvd (x z : ℤ) (m : ℕ) : x - z ∣ lucV x m - lucV z m := by
  have key : ∀ m : ℕ, x - z ∣ lucV x m - lucV z m ∧ x - z ∣ lucV x (m + 1) - lucV z (m + 1) := by
    intro m
    induction m with
    | zero =>
      refine ⟨⟨0, by show (2 : ℤ) - 2 = _; ring⟩, ⟨1, by show x - z = _; ring⟩⟩
    | succ m ih =>
      refine ⟨ih.2, ?_⟩
      rw [show m + 1 + 1 = m + 2 by omega, lucV_add_two, lucV_add_two]
      have e : x * lucV x (m + 1) - lucV x m - (z * lucV z (m + 1) - lucV z m) =
          (x - z) * lucV x (m + 1) + z * (lucV x (m + 1) - lucV z (m + 1)) - (lucV x m - lucV z m) := by ring
      rw [e]
      exact dvd_sub (dvd_add (dvd_mul_right _ _) (ih.2.mul_left _)) ih.1
  exact (key m).1

theorem lucV_zero_odd (j : ℕ) : lucV 0 (2 * j + 1) = 0 := by
  induction j with
  | zero => rfl
  | succ j ih =>
    rw [show 2 * (j + 1) + 1 = 2 * j + 1 + 2 by ring, lucV_add_two, ih]; ring

theorem lucV_odd_dvd (x : ℤ) {m : ℕ} (hm : Odd m) : x ∣ lucV x m := by
  obtain ⟨j, rfl⟩ := hm
  have := lucV_sub_dvd x 0 (2 * j + 1)
  rwa [lucV_zero_odd, sub_zero, sub_zero] at this

theorem six_transfer (n : ℤ) {a : ℕ} (ha : Odd a) : 6 ∣ lucV (6 * n) a :=
  (Dvd.intro n rfl).trans (lucV_odd_dvd (6 * n) ha)

theorem lucV_one_three (m : ℕ) : lucV 1 (m + 3) = - lucV 1 m := by
  have h1 := lucV_add_two 1 (m + 1)
  have h0 := lucV_add_two 1 m
  rw [show m + 1 + 2 = m + 3 by ring, show m + 1 + 1 = m + 2 by ring] at h1
  linear_combination h1 + h0

theorem lucV_neg_one_three (m : ℕ) : lucV (-1) (m + 3) = lucV (-1) m := by
  have h1 := lucV_add_two (-1) (m + 1)
  have h0 := lucV_add_two (-1) m
  rw [show m + 1 + 2 = m + 3 by ring, show m + 1 + 1 = m + 2 by ring] at h1
  linear_combination h1 - h0

theorem lucV_one (a : ℕ) (h : a % 6 = 1 ∨ a % 6 = 5) : lucV 1 a = 1 := by
  have per : ∀ j r : ℕ, lucV 1 (r + 6 * j) = lucV 1 r := by
    intro j r
    induction j with
    | zero => rfl
    | succ j ih =>
      rw [show r + 6 * (j + 1) = r + 6 * j + 3 + 3 by ring, lucV_one_three, lucV_one_three, neg_neg, ih]
  rw [← Nat.mod_add_div a 6, per]
  rcases h with h | h <;> rw [h] <;> rfl

theorem lucV_neg_one (a : ℕ) (h : a % 3 = 1 ∨ a % 3 = 2) : lucV (-1) a = -1 := by
  have per : ∀ j r : ℕ, lucV (-1) (r + 3 * j) = lucV (-1) r := by
    intro j r
    induction j with
    | zero => rfl
    | succ j ih => rw [show r + 3 * (j + 1) = r + 3 * j + 3 by ring, lucV_neg_one_three, ih]
  rw [← Nat.mod_add_div a 3, per]
  rcases h with h | h <;> rw [h] <;> rfl

theorem level_transfer (x : ℤ) (a k : ℕ) (h : a % 6 = 1 ∨ a % 6 = 5) :
    Tc^[k] x - 1 ∣ Tc^[k] (lucV x a) - 1 ∧ Tc^[k] x + 1 ∣ Tc^[k] (lucV x a) + 1 := by
  have h3 : a % 3 = 1 ∨ a % 3 = 2 := by omega
  rw [← lucV_level]
  constructor
  · have := lucV_sub_dvd (Tc^[k] x) 1 a
    rwa [lucV_one a h] at this
  · have := lucV_sub_dvd (Tc^[k] x) (-1) a
    rwa [lucV_neg_one a h3, sub_neg_eq_add, sub_neg_eq_add] at this

theorem gate_transfer (q x : ℤ) (a k : ℕ) (h : a % 6 = 1 ∨ a % 6 = 5) :
    (q ∣ Tc^[k] x - 1 → q ∣ Tc^[k] (lucV x a) - 1) ∧ (q ∣ Tc^[k] x + 1 → q ∣ Tc^[k] (lucV x a) + 1) :=
  ⟨fun hq => hq.trans (level_transfer x a k h).1, fun hq => hq.trans (level_transfer x a k h).2⟩

theorem tree_undo {F : Type*} [Field F] (X : ℤ) (u : F) (hu : u ≠ 0) (hX : u + u⁻¹ = (X : F)) (a : ℕ)
    (ha : a.Coprime (orderOf u)) : ∃ a' : ℕ, ((lucV (lucV X a) a' : ℤ) : F) = X := by
  obtain ⟨a', h⟩ := exists_pow_eq_self_of_coprime ha
  refine ⟨a', ?_⟩
  rw [lucV_comp, lucV_field X u hu hX, inv_pow, mul_comm, pow_mul, h, ← hX]

theorem layer_shift {G : Type*} [Monoid G] (u : G) (c i j d : ℕ) (h : orderOf u = c * 3 ^ (i + j))
    (hd : Nat.Coprime d (c * 3)) : orderOf (u ^ (3 ^ i * d)) = c * 3 ^ j := by
  have hb : 3 ^ i * d ≠ 0 := by
    intro h0
    rcases Nat.mul_eq_zero.1 h0 with h1 | h1
    · exact absurd h1 (by positivity)
    · rw [h1, Nat.coprime_zero_left] at hd; omega
  rw [orderOf_pow' u hb, h]
  have hcj : Nat.Coprime (c * 3 ^ j) d := by
    have h1 : Nat.Coprime c d := (Nat.Coprime.coprime_dvd_right (dvd_mul_right c 3) hd).symm
    have h2 : Nat.Coprime 3 d := (Nat.Coprime.coprime_dvd_right (dvd_mul_left 3 c) hd).symm
    exact Nat.Coprime.mul_left h1 (Nat.Coprime.pow_left j h2)
  rw [show c * 3 ^ (i + j) = 3 ^ i * (c * 3 ^ j) by ring, Nat.gcd_mul_left, Nat.Coprime.gcd_eq_one hcj,
    mul_one, Nat.mul_div_cancel_left _ (by positivity)]

theorem layer_shift_even {G : Type*} [Monoid G] (u : G) (i j d : ℕ) (h : orderOf u = 2 * 3 ^ (i + j))
    (hd : Nat.Coprime 3 d) : orderOf (u ^ (3 ^ i * 2 * d)) = 3 ^ j := by
  have hd0 : d ≠ 0 := by
    intro h0; rw [h0, Nat.coprime_zero_right] at hd; omega
  have hb : 3 ^ i * 2 * d ≠ 0 := by positivity
  rw [orderOf_pow' u hb, h]
  rw [show 2 * 3 ^ (i + j) = (3 ^ i * 2) * 3 ^ j by ring, Nat.gcd_mul_left,
    Nat.Coprime.gcd_eq_one (Nat.Coprime.pow_left j hd), mul_one,
    Nat.mul_div_cancel_left _ (by positivity)]

theorem tree_orbit {F : Type*} [Field F] (w u : F) (N : ℕ) (hN : 0 < N) (hw : orderOf w = N)
    (hu : u ^ N = 1) : ∃ b < N, w ^ b = u := by
  have : NeZero N := ⟨by omega⟩
  have hp : IsPrimitiveRoot w N := hw ▸ IsPrimitiveRoot.orderOf w
  exact hp.eq_pow_of_pow_eq_one hu

theorem tree_orbit_class {F : Type*} [Field F] (s : ℤ) (w u : F) (hw0 : w ≠ 0) (hs : w + w⁻¹ = (s : F))
    (N : ℕ) (hN : 0 < N) (hw : orderOf w = N) (hu : u ^ N = 1) :
    ∃ b < N, ((lucV s b : ℤ) : F) = u + u⁻¹ := by
  obtain ⟨b, hb, e⟩ := tree_orbit w u N hN hw hu
  exact ⟨b, hb, by rw [lucV_field s w hw0 hs, inv_pow, e]⟩

theorem tower_lower {q M n m' : ℤ} (k : ℕ) (hm : Tc^[k] (6 * n) = 6 * m') (hq : q ∣ 6 * M - 1) :
    (q ∣ Tc^[k + 1] (6 * n) - 1 ↔ q ∣ pairH 1 m' M - M ^ 3) ∧
    (q ∣ Tc^[k + 1] (6 * n) + 1 ↔ q ∣ pairH 1 m' M + M ^ 3) := by
  have e : Tc^[k + 1] (6 * n) = Tc^[1] (6 * m') := by
    rw [Function.iterate_succ_apply', hm]; rfl
  rw [e]
  have := pair_form_lower (q := q) (m := M) m' 1 hq
  simpa using this

theorem tower_upper {q M n m' : ℤ} (k : ℕ) (hm : Tc^[k] (6 * n) = 6 * m') (hq : q ∣ 6 * M + 1) :
    (q ∣ Tc^[k + 1] (6 * n) + 1 ↔ q ∣ pairH 1 m' M - M ^ 3) ∧
    (q ∣ Tc^[k + 1] (6 * n) - 1 ↔ q ∣ pairH 1 m' M + M ^ 3) := by
  have e : Tc^[k + 1] (6 * n) = Tc^[1] (6 * m') := by
    rw [Function.iterate_succ_apply', hm]; rfl
  rw [e]
  have := pair_form_upper (q := q) (m := M) m' 1 hq
  simpa using this

end LineS
