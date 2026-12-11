import LineSK60Transfer

/-!
# Line S, K61: the gate law in the twin pair's own column

`u` is a root of `z ^ 2 - X z + 1` in the algebraic closure of `ZMod q`.

* `int_pow_card`, `u_ne_pm_one`, `pow_frob_split`, `pow_frob_torus`: integer classes are fixed by the `q`-th power;
  `u ≠ ±1` when `q ∤ X ∓ 2`; `u ^ q = u` iff `u ^ (q - 1) = 1`; `u ^ q = u⁻¹` gives `u ^ (q + 1) = 1`.
* `small_order_exclude`, `gate_iff_pow`: if `q` divides none of `X - 2, X - 1, X + 1, X + 2` and `3^e` is the exact power
  of 3 in `q ^ 2 - 1`, then `q` is a gate of `X` (a level row at some level `k ≥ 1`) iff `u ^ (2 * 3 ^ e) = 1`.
* `above_R_clear`: above `R` (`X + 2 < q`, `6 ≤ X`) the five non-divisibilities hold.
* `split_iff_square`: `u ^ q = u` iff `X ^ 2 - 4` is a square mod `q` (Euler's criterion on `s = 2u - X`).
* `gate_split_mod3`, `gate_character`, `lower_gate_sign`, `upper_gate_sign`: a level row (any level) has `u ^ q = u` iff
  `q = 1 mod 3`; so `X ^ 2 - 4` is a square mod `q` iff `q = 1 mod 3`; a lower member `6M - 1` needs a non-square, an
  upper member `6M + 1` a square.
* `cyclic_dpow`: in a finite cyclic group of order `A * D`, `u ^ A = 1` iff `u` is a `D`-th power.
* `pair_D1_lower`, `pair_D1_upper`: for `M = 3 ^ i` the sign alone decides the gate.
* `zero_class_block`: `q ∣ X` gives `q ∤ T^k(X) ∓ 1` at every level.
-/

namespace LineS

theorem int_pow_card (q : ℕ) [Fact q.Prime] (z : ℤ) :
    ((z : AlgebraicClosure (ZMod q))) ^ q = (z : AlgebraicClosure (ZMod q)) := by
  rw [← map_intCast (algebraMap (ZMod q) (AlgebraicClosure (ZMod q))) z, ← map_pow, ZMod.pow_card]

theorem u_ne_pm_one (q : ℕ) [Fact q.Prime] (X : ℤ) (u : AlgebraicClosure (ZMod q))
    (hX : u + u⁻¹ = (X : AlgebraicClosure (ZMod q)))
    (h2 : ¬ (q : ℤ) ∣ X - 2) (h2' : ¬ (q : ℤ) ∣ X + 2) : u ≠ 1 ∧ u ≠ -1 := by
  constructor
  · intro h1
    apply h2
    rw [← closure_cast_zero q]
    push_cast
    rw [← hX, h1]
    norm_num
  · intro h1
    apply h2'
    rw [← closure_cast_zero q]
    push_cast
    rw [← hX, h1]
    norm_num

theorem pow_frob_split {F : Type*} [Field F] (u : F) (hu : u ≠ 0) (q : ℕ) (hq1 : 1 ≤ q) :
    u ^ q = u ↔ u ^ (q - 1) = 1 := by
  constructor
  · intro h
    apply mul_right_cancel₀ hu
    rw [← pow_succ, Nat.sub_add_cancel hq1, h, one_mul]
  · intro h
    have e : u ^ q = u ^ (q - 1) * u := by rw [← pow_succ, Nat.sub_add_cancel hq1]
    rw [e, h, one_mul]

theorem pow_frob_torus {F : Type*} [Field F] (u : F) (hu : u ≠ 0) (q : ℕ) (h : u ^ q = u⁻¹) :
    u ^ (q + 1) = 1 := by
  rw [pow_succ, h, inv_mul_cancel₀ hu]

theorem small_order_exclude (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) (X : ℤ) (u : AlgebraicClosure (ZMod q))
    (hu : u ≠ 0) (hX : u + u⁻¹ = (X : AlgebraicClosure (ZMod q)))
    (h1 : ¬ (q : ℤ) ∣ X - 1) (h1' : ¬ (q : ℤ) ∣ X + 1) (h2 : ¬ (q : ℤ) ∣ X - 2) (h2' : ¬ (q : ℤ) ∣ X + 2)
    (e : ℕ) (hd : orderOf u ∣ 2 * 3 ^ e) :
    ∃ j, 2 ≤ j ∧ (orderOf u = 2 * 3 ^ j ∨ orderOf u = 3 ^ j) := by
  obtain ⟨hn1, hm1⟩ := u_ne_pm_one q X u hX h2 h2'
  obtain ⟨d1, d2, hd1, hd2, hde⟩ := Nat.dvd_mul.1 hd
  obtain ⟨j, -, rfl⟩ := (Nat.dvd_prime_pow Nat.prime_three).1 hd2
  have ho : orderOf u = d1 * 3 ^ j := hde.symm
  have hz := order_law_zero q h5 X u hu hX
  have hd1' : d1 = 1 ∨ d1 = 2 := (Nat.dvd_prime Nat.prime_two).1 hd1
  by_cases hj : 2 ≤ j
  · refine ⟨j, hj, ?_⟩
    rcases hd1' with rfl | rfl
    · right; rw [ho, one_mul]
    · left; exact ho
  · exfalso
    have hj' : j = 0 ∨ j = 1 := by omega
    rcases hd1' with rfl | rfl <;> rcases hj' with rfl | rfl
    · exact hn1 (orderOf_eq_one_iff.1 (by rw [ho]; norm_num))
    · exact h1' (hz.2.2 (by rw [ho]; norm_num))
    · have h2u : u ^ 2 = 1 := by
        have := pow_orderOf_eq_one u
        rwa [ho, show 2 * 3 ^ 0 = 2 by norm_num] at this
      have hf : (u - 1) * (u + 1) = 0 := by linear_combination h2u
      rcases mul_eq_zero.1 hf with h | h
      · exact hn1 (sub_eq_zero.1 h)
      · exact hm1 (eq_neg_of_add_eq_zero_left h)
    · exact h1 (hz.1.2 (by rw [ho]; norm_num))

theorem gate_iff_pow (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) (X : ℤ) (u : AlgebraicClosure (ZMod q))
    (hu : u ≠ 0) (hX : u + u⁻¹ = (X : AlgebraicClosure (ZMod q)))
    (h1 : ¬ (q : ℤ) ∣ X - 1) (h1' : ¬ (q : ℤ) ∣ X + 1) (h2 : ¬ (q : ℤ) ∣ X - 2) (h2' : ¬ (q : ℤ) ∣ X + 2)
    (e : ℕ) (he : ¬ (3 : ℤ) ^ (e + 1) ∣ (q : ℤ) ^ 2 - 1) :
    (∃ k, 1 ≤ k ∧ ((q : ℤ) ∣ Tc^[k] X - 1 ∨ (q : ℤ) ∣ Tc^[k] X + 1)) ↔ u ^ (2 * 3 ^ e) = 1 := by
  constructor
  · rintro ⟨k, -, h⟩
    have hd := gate_depth q h5 X k h
    have hq2 : (3 : ℤ) ^ (k + 1) ∣ (q : ℤ) ^ 2 - 1 := by
      rw [show (q : ℤ) ^ 2 - 1 = ((q : ℤ) - 1) * ((q : ℤ) + 1) by ring]
      rcases hd with d | d
      · exact d.mul_right _
      · exact d.mul_left _
    have hke : k + 1 ≤ e := by
      by_contra hc
      exact he ((pow_dvd_pow 3 (by omega)).trans hq2)
    rw [← orderOf_dvd_iff_pow_eq_one]
    have h3 : 3 ^ (k + 1) ∣ 3 ^ e := pow_dvd_pow 3 hke
    rcases h with h | h
    · rw [order_law_N q h5 X u hu hX k] at h
      rw [h]
      exact Nat.mul_dvd_mul_left 2 h3
    · rw [order_law_N' q h5 X u hu hX k] at h
      rw [h]
      exact h3.trans (dvd_mul_left _ _)
  · intro hp
    exact (level_row_classify q h5 X u hu hX).2
      (small_order_exclude q h5 X u hu hX h1 h1' h2 h2' e (orderOf_dvd_of_pow_eq_one hp))

theorem above_R_clear (q : ℕ) [Fact q.Prime] (X : ℤ) (h6 : 6 ≤ X) (hq : X + 2 < q) :
    ¬ (q : ℤ) ∣ X - 1 ∧ ¬ (q : ℤ) ∣ X + 1 ∧ ¬ (q : ℤ) ∣ X - 2 ∧ ¬ (q : ℤ) ∣ X + 2 ∧
      ¬ (q : ℤ) ∣ X ^ 2 - 4 := by
  have a : ∀ y : ℤ, 0 < y → y < q → ¬ (q : ℤ) ∣ y := fun y hy hyq h => by
    have := Int.le_of_dvd hy h
    omega
  have b2 := a (X - 2) (by omega) (by omega)
  have b2' := a (X + 2) (by omega) (by omega)
  refine ⟨a _ (by omega) (by omega), a _ (by omega) (by omega), b2, b2', ?_⟩
  rw [show X ^ 2 - 4 = (X - 2) * (X + 2) by ring]
  intro h
  rcases (Nat.prime_iff_prime_int.mp (Fact.out : q.Prime)).dvd_or_dvd h with h | h
  · exact b2 h
  · exact b2' h

theorem split_iff_square (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) (X : ℤ) (u : AlgebraicClosure (ZMod q))
    (hu : u ≠ 0) (hX : u + u⁻¹ = (X : AlgebraicClosure (ZMod q))) (h4 : ¬ (q : ℤ) ∣ X ^ 2 - 4) :
    u ^ q = u ↔ IsSquare (((X ^ 2 - 4 : ℤ) : ZMod q)) := by
  have hi : u * u⁻¹ = 1 := mul_inv_cancel₀ hu
  have h2 : (2 : AlgebraicClosure (ZMod q)) ≠ 0 := (closure_small_ne q h5).1
  have hq1 : 1 ≤ q := by omega
  have hodd : q % 2 = 1 := Nat.odd_iff.1 ((Fact.out : q.Prime).odd_of_ne_two (by omega))
  have hqm : q - 1 = 2 * (q / 2) := by omega
  have hs2 : (2 * u - (X : AlgebraicClosure (ZMod q))) ^ 2 = ((X ^ 2 - 4 : ℤ) : AlgebraicClosure (ZMod q)) := by
    push_cast
    rw [← hX]
    linear_combination (-4 : AlgebraicClosure (ZMod q)) * hi
  have hs0 : 2 * u - (X : AlgebraicClosure (ZMod q)) ≠ 0 := by
    intro h0
    apply h4
    rw [← closure_cast_zero q, ← hs2, h0]
    ring
  have h2q : (2 : AlgebraicClosure (ZMod q)) ^ q = 2 := by
    have := int_pow_card q 2
    push_cast at this
    exact this
  have hsq : (2 * u - (X : AlgebraicClosure (ZMod q))) ^ q = 2 * u ^ q - X := by
    rw [sub_pow_char, mul_pow, h2q, int_pow_card q X]
  have hz : (((X ^ 2 - 4 : ℤ) : ZMod q)) ≠ 0 := by
    rw [Ne, ZMod.intCast_zmod_eq_zero_iff_dvd]
    exact h4
  calc u ^ q = u ↔ (2 * u - (X : AlgebraicClosure (ZMod q))) ^ q = 2 * u - X := by
        rw [hsq]
        constructor
        · intro h; rw [h]
        · intro h
          have h' : 2 * u ^ q = 2 * u := by linear_combination h
          exact mul_left_cancel₀ h2 h'
    _ ↔ (2 * u - (X : AlgebraicClosure (ZMod q))) ^ (q - 1) = 1 := pow_frob_split _ hs0 q hq1
    _ ↔ (((X ^ 2 - 4 : ℤ) : ZMod q)) ^ (q / 2) = 1 := by
        rw [hqm, pow_mul, hs2, ← map_intCast (algebraMap (ZMod q) (AlgebraicClosure (ZMod q))), ← map_pow]
        exact map_eq_one_iff _ (algebraMap (ZMod q) (AlgebraicClosure (ZMod q))).injective
    _ ↔ IsSquare (((X ^ 2 - 4 : ℤ) : ZMod q)) := (ZMod.euler_criterion q hz).symm

theorem gate_split_mod3 (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) (X : ℤ) (u : AlgebraicClosure (ZMod q))
    (hu : u ≠ 0) (hX : u + u⁻¹ = (X : AlgebraicClosure (ZMod q))) (k : ℕ)
    (h : (q : ℤ) ∣ Tc^[k] X - 1 ∨ (q : ℤ) ∣ Tc^[k] X + 1) : u ^ q = u ↔ q % 3 = 1 := by
  have h3 : 3 ∣ orderOf u := by
    rcases h with h | h
    · rw [order_law_N q h5 X u hu hX k] at h
      rw [h]; exact ⟨2 * 3 ^ k, by ring⟩
    · rw [order_law_N' q h5 X u hu hX k] at h
      rw [h]; exact ⟨3 ^ k, by ring⟩
  have hq1 : 1 ≤ q := by omega
  constructor
  · intro hs
    have hd := h3.trans (orderOf_dvd_of_pow_eq_one ((pow_frob_split u hu q hq1).1 hs))
    omega
  · intro hm
    rcases frob_root q X u hu hX with hs | hs
    · exact hs
    · exfalso
      have hd := h3.trans (orderOf_dvd_of_pow_eq_one (pow_frob_torus u hu q hs))
      omega

theorem gate_character (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) (X : ℤ) (u : AlgebraicClosure (ZMod q))
    (hu : u ≠ 0) (hX : u + u⁻¹ = (X : AlgebraicClosure (ZMod q))) (k : ℕ)
    (h : (q : ℤ) ∣ Tc^[k] X - 1 ∨ (q : ℤ) ∣ Tc^[k] X + 1) (h4 : ¬ (q : ℤ) ∣ X ^ 2 - 4) :
    IsSquare (((X ^ 2 - 4 : ℤ) : ZMod q)) ↔ q % 3 = 1 :=
  (split_iff_square q h5 X u hu hX h4).symm.trans (gate_split_mod3 q h5 X u hu hX k h)

theorem lower_gate_sign (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) (X M : ℤ) (hq : (q : ℤ) = 6 * M - 1) (k : ℕ)
    (h : (q : ℤ) ∣ Tc^[k] X - 1 ∨ (q : ℤ) ∣ Tc^[k] X + 1) (h4 : ¬ (q : ℤ) ∣ X ^ 2 - 4) :
    ¬ IsSquare (((X ^ 2 - 4 : ℤ) : ZMod q)) := by
  obtain ⟨u, hu, hX⟩ := root_exists q h5 X
  rw [gate_character q h5 X u hu hX k h h4]
  omega

theorem upper_gate_sign (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) (X M : ℤ) (hq : (q : ℤ) = 6 * M + 1) (k : ℕ)
    (h : (q : ℤ) ∣ Tc^[k] X - 1 ∨ (q : ℤ) ∣ Tc^[k] X + 1) (h4 : ¬ (q : ℤ) ∣ X ^ 2 - 4) :
    IsSquare (((X ^ 2 - 4 : ℤ) : ZMod q)) := by
  obtain ⟨u, hu, hX⟩ := root_exists q h5 X
  rw [gate_character q h5 X u hu hX k h h4]
  omega

theorem cyclic_dpow {G : Type*} [Group G] [Finite G] [IsCyclic G] (A D : ℕ) (hA : 0 < A)
    (hc : Nat.card G = A * D) (u : G) : u ^ A = 1 ↔ ∃ w : G, w ^ D = u := by
  constructor
  · intro h
    obtain ⟨g, hg⟩ := IsCyclic.exists_generator (α := G)
    obtain ⟨i, rfl⟩ := Subgroup.mem_zpowers_iff.1 (hg u)
    have ho : orderOf g = A * D := by rw [orderOf_eq_card_of_forall_mem_zpowers hg, hc]
    have h1 : g ^ (i * (A : ℤ)) = 1 := by rw [zpow_mul, zpow_natCast]; exact h
    have h2 := orderOf_dvd_iff_zpow_eq_one.2 h1
    rw [ho] at h2
    have h3 : (D : ℤ) ∣ i := by
      have h2' : (A : ℤ) * D ∣ (A : ℤ) * i := by
        push_cast at h2
        rwa [mul_comm i] at h2
      exact (mul_dvd_mul_iff_left (by exact_mod_cast hA.ne')).1 h2'
    obtain ⟨c, rfl⟩ := h3
    exact ⟨g ^ c, by rw [← zpow_natCast, ← zpow_mul, mul_comm]⟩
  · rintro ⟨w, rfl⟩
    rw [← pow_mul, mul_comm, ← hc, pow_card_eq_one']

theorem pair_D1_lower (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) (X : ℤ) (u : AlgebraicClosure (ZMod q))
    (hu : u ≠ 0) (hX : u + u⁻¹ = (X : AlgebraicClosure (ZMod q))) (i : ℕ) (hq : (q : ℤ) = 6 * 3 ^ i - 1)
    (h1 : ¬ (q : ℤ) ∣ X - 1) (h1' : ¬ (q : ℤ) ∣ X + 1) (h2 : ¬ (q : ℤ) ∣ X - 2) (h2' : ¬ (q : ℤ) ∣ X + 2)
    (h4 : ¬ (q : ℤ) ∣ X ^ 2 - 4) :
    (∃ k, 1 ≤ k ∧ ((q : ℤ) ∣ Tc^[k] X - 1 ∨ (q : ℤ) ∣ Tc^[k] X + 1)) ↔
      ¬ IsSquare (((X ^ 2 - 4 : ℤ) : ZMod q)) := by
  have he : ¬ (3 : ℤ) ^ (i + 1 + 1) ∣ (q : ℤ) ^ 2 - 1 := by
    rw [hq, (pair_depth ((3 : ℤ) ^ i) (i + 1 + 1)).1,
      show (6 : ℤ) * 3 ^ i = 3 ^ (i + 1) * 2 by ring, pow_succ (3 : ℤ) (i + 1)]
    intro h
    have := (mul_dvd_mul_iff_left (by positivity : (3 : ℤ) ^ (i + 1) ≠ 0)).1 h
    norm_num at this
  rw [gate_iff_pow q h5 X u hu hX h1 h1' h2 h2' (i + 1) he, ← split_iff_square q h5 X u hu hX h4]
  have hq1 : 2 * 3 ^ (i + 1) = q + 1 := by
    have : ((2 * 3 ^ (i + 1) : ℕ) : ℤ) = (q : ℤ) + 1 := by push_cast; rw [hq]; ring
    exact_mod_cast this
  rw [hq1]
  obtain ⟨hn1, hm1⟩ := u_ne_pm_one q X u hX h2 h2'
  constructor
  · intro hp hs
    rw [pow_succ, hs] at hp
    have hf : (u - 1) * (u + 1) = 0 := by linear_combination hp
    rcases mul_eq_zero.1 hf with h | h
    · exact hn1 (sub_eq_zero.1 h)
    · exact hm1 (eq_neg_of_add_eq_zero_left h)
  · intro hs
    rcases frob_root q X u hu hX with h | h
    · exact absurd h hs
    · exact pow_frob_torus u hu q h

theorem pair_D1_upper (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) (X : ℤ) (u : AlgebraicClosure (ZMod q))
    (hu : u ≠ 0) (hX : u + u⁻¹ = (X : AlgebraicClosure (ZMod q))) (i : ℕ) (hq : (q : ℤ) = 6 * 3 ^ i + 1)
    (h1 : ¬ (q : ℤ) ∣ X - 1) (h1' : ¬ (q : ℤ) ∣ X + 1) (h2 : ¬ (q : ℤ) ∣ X - 2) (h2' : ¬ (q : ℤ) ∣ X + 2)
    (h4 : ¬ (q : ℤ) ∣ X ^ 2 - 4) :
    (∃ k, 1 ≤ k ∧ ((q : ℤ) ∣ Tc^[k] X - 1 ∨ (q : ℤ) ∣ Tc^[k] X + 1)) ↔
      IsSquare (((X ^ 2 - 4 : ℤ) : ZMod q)) := by
  have he : ¬ (3 : ℤ) ^ (i + 1 + 1) ∣ (q : ℤ) ^ 2 - 1 := by
    rw [hq, (pair_depth ((3 : ℤ) ^ i) (i + 1 + 1)).2,
      show (6 : ℤ) * 3 ^ i = 3 ^ (i + 1) * 2 by ring, pow_succ (3 : ℤ) (i + 1)]
    intro h
    have := (mul_dvd_mul_iff_left (by positivity : (3 : ℤ) ^ (i + 1) ≠ 0)).1 h
    norm_num at this
  rw [gate_iff_pow q h5 X u hu hX h1 h1' h2 h2' (i + 1) he, ← split_iff_square q h5 X u hu hX h4]
  have hq1 : 2 * 3 ^ (i + 1) = q - 1 := by
    have hq0 : 1 ≤ q := by omega
    have : ((2 * 3 ^ (i + 1) : ℕ) : ℤ) = ((q - 1 : ℕ) : ℤ) := by
      push_cast [Nat.cast_sub hq0]; rw [hq]; ring
    exact_mod_cast this
  rw [hq1]
  exact (pow_frob_split u hu q (by omega)).symm

theorem zero_class_block (q X : ℤ) (hq : 2 ≤ q) (h : q ∣ X) (k : ℕ) :
    ¬ q ∣ Tc^[k] X - 1 ∧ ¬ q ∣ Tc^[k] X + 1 := by
  have hk : q ∣ Tc^[k] X := by
    induction k with
    | zero => exact h
    | succ k ih =>
      rw [Function.iterate_succ_apply', show Tc (Tc^[k] X) = Tc^[k] X * ((Tc^[k] X) ^ 2 - 3) by unfold Tc; ring]
      exact ih.mul_right _
  constructor
  · intro h1
    have := dvd_sub hk h1
    rw [sub_sub_cancel] at this
    have := Int.le_of_dvd one_pos this
    omega
  · intro h1
    have := dvd_sub h1 hk
    rw [add_sub_cancel_left] at this
    have := Int.le_of_dvd one_pos this
    omega

end LineS
