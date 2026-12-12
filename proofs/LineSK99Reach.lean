import LineSK98Slot

/-!
# Line S, K99: the reach of the tower

A row `r` of level `k` reads the leg value `T^k(X) = ∓1` modulo `r`. Every character the tower fixes at its rows comes
from one identity `N = c * y ^ d` modulo `r` with `r ∤ y`: then `N` is a `d`-th power modulo `r` iff `c` is
(`pow_class`, `pow_class_int`).

* Order 2. The tower squares are the products of the lower legs (`tower_add_prod`, `tower_sub_prod`), and at a row
  `X + 2`, `-3 (X - 2)` (leg `+`) and `3 (X + 2)`, `-(X - 2)` (leg `-`) are squares of explicit numbers
  (`sq_plus_add`, `sq_plus_sub`, `sq_minus_add`, `sq_minus_sub`, `leg_square`): the leg law of K98 as the instance
  `d = 2`. The cube identity gives one more fixed square, `y (3y ∓ 1) = (y^2)^2` with `y = T^(k-1)(X)`, whose gears
  change with the level (`shadow_plus`, `shadow_minus`, `shadow_ls_plus`, `shadow_ls_minus`).
* Order 3. `T(y) = y^3 - 3y`, so at a row of level `k + 1`: `3y - 1 = y^3` (leg `+`), `3y + 1 = y^3` (leg `-`)
  (`cube_plus`, `cube_minus`); `3y^2 - 7 = (y^2 - 2)^3` at both legs (`cube_conj`); `9 (y^2 - y - 1) = ((y - 2)(y + 1))^3`
  (leg `+`) and `9 (y^2 + y - 1) = ((y + 2)(y - 1))^3` (leg `-`) (`quot_plus`, `quot_minus`): fixed cubic class of `3`.
* Order `3^j`. `z^(3^j) - T^j(z) ∓ 1` is a `3^j`-th power at every row of level `j + k` with `z = T^k(X)`
  (`pow_level`); the instance `j = 2` written out (`nine_plus`, `nine_minus`).
* The root. In a finite cyclic group an element `a` of order `N` is a `d`-th power (`d` dividing the order of the
  group) iff `N ∣ |G| / d` (`cyc_pow`, `root_depth`); in `(ZMod r)ˣ`, a root `u` of order `3^(k+1)` is a `3^j`-th power
  iff `3^(k+1+j) ∣ r - 1` (`root_three`).
* The slot. `g ∣ 2 - e r` fixes every character of `e r` modulo `g`: it is a `d`-th power modulo `g` iff `2` is
  (`slot_pow`).
-/

namespace LineS

open Finset

theorem tower_add_prod (X : ℤ) (k : ℕ) :
    Tc^[k] X + 2 = (X + 2) * (∏ j ∈ range k, (Tc^[j] X - 1)) ^ 2 := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Function.iterate_succ_apply', T_add_two, ih, prod_range_succ]; ring

theorem tower_sub_prod (X : ℤ) (k : ℕ) :
    Tc^[k] X - 2 = (X - 2) * (∏ j ∈ range k, (Tc^[j] X + 1)) ^ 2 := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Function.iterate_succ_apply', T_sub_two, ih, prod_range_succ]; ring

theorem pow_class {F : Type*} [Field F] {N c y : F} (d : ℕ) (hy : y ≠ 0) (h : N = c * y ^ d) :
    (∃ z, N = z ^ d) ↔ (∃ z, c = z ^ d) := by
  constructor
  · rintro ⟨z, hz⟩
    refine ⟨z / y, ?_⟩
    rw [div_pow, ← hz, h, mul_div_assoc, div_self (pow_ne_zero _ hy), mul_one]
  · rintro ⟨z, hz⟩
    exact ⟨z * y, by rw [h, hz, mul_pow]⟩

theorem pow_class_int (r : ℕ) [Fact r.Prime] {N c y : ℤ} (d : ℕ) (hy : ¬ (r : ℤ) ∣ y)
    (h : (r : ℤ) ∣ N - c * y ^ d) :
    (∃ z : ZMod r, (N : ZMod r) = z ^ d) ↔ (∃ z : ZMod r, (c : ZMod r) = z ^ d) := by
  apply pow_class d
  · rwa [Ne, ZMod.intCast_zmod_eq_zero_iff_dvd]
  · have h0 := (ZMod.intCast_zmod_eq_zero_iff_dvd (N - c * y ^ d) r).2 h
    push_cast at h0
    exact sub_eq_zero.1 h0

theorem sq_plus_add (r : ℤ) (X : ℤ) (k : ℕ) (h : r ∣ Tc^[k] X + 1) :
    r ∣ (X + 2) - ((X + 2) * ∏ j ∈ range k, (Tc^[j] X - 1)) ^ 2 := by
  have e : (X + 2) - ((X + 2) * ∏ j ∈ range k, (Tc^[j] X - 1)) ^ 2
      = -(X + 2) * (Tc^[k] X + 1) := by
    have ht := tower_add_prod X k; linear_combination (X + 2) * ht
  rw [e]; exact dvd_mul_of_dvd_right h _

theorem sq_plus_sub (r : ℤ) (X : ℤ) (k : ℕ) (h : r ∣ Tc^[k] X + 1) :
    r ∣ -3 * (X - 2) - ((X - 2) * ∏ j ∈ range k, (Tc^[j] X + 1)) ^ 2 := by
  have e : -3 * (X - 2) - ((X - 2) * ∏ j ∈ range k, (Tc^[j] X + 1)) ^ 2
      = -(X - 2) * (Tc^[k] X + 1) := by
    have ht := tower_sub_prod X k; linear_combination (X - 2) * ht
  rw [e]; exact dvd_mul_of_dvd_right h _

theorem sq_minus_add (r : ℤ) (X : ℤ) (k : ℕ) (h : r ∣ Tc^[k] X - 1) :
    r ∣ 3 * (X + 2) - ((X + 2) * ∏ j ∈ range k, (Tc^[j] X - 1)) ^ 2 := by
  have e : 3 * (X + 2) - ((X + 2) * ∏ j ∈ range k, (Tc^[j] X - 1)) ^ 2
      = -(X + 2) * (Tc^[k] X - 1) := by
    have ht := tower_add_prod X k; linear_combination (X + 2) * ht
  rw [e]; exact dvd_mul_of_dvd_right h _

theorem sq_minus_sub (r : ℤ) (X : ℤ) (k : ℕ) (h : r ∣ Tc^[k] X - 1) :
    r ∣ -(X - 2) - ((X - 2) * ∏ j ∈ range k, (Tc^[j] X + 1)) ^ 2 := by
  have e : -(X - 2) - ((X - 2) * ∏ j ∈ range k, (Tc^[j] X + 1)) ^ 2
      = -(X - 2) * (Tc^[k] X - 1) := by
    have ht := tower_sub_prod X k; linear_combination (X - 2) * ht
  rw [e]; exact dvd_mul_of_dvd_right h _

/-- The leg law as the instance `d = 2`, `c = 1` of `pow_class_int`: `X + 2` is a square modulo every row of the
leg `T^k(X) + 1`. -/
theorem leg_square (r : ℕ) [Fact r.Prime] (h5 : 5 ≤ r) (X : ℤ) (k : ℕ) (h : (r : ℤ) ∣ Tc^[k] X + 1) :
    ∃ z : ZMod r, ((X + 2 : ℤ) : ZMod r) = z ^ 2 := by
  have h5' : (5 : ℤ) ≤ r := by exact_mod_cast h5
  set W := ∏ j ∈ range k, (Tc^[j] X - 1)
  have hy : ¬ (r : ℤ) ∣ (X + 2) * W := by
    intro hd
    have h2 : (r : ℤ) ∣ Tc^[k] X + 2 := by
      rw [tower_add_prod, sq, ← mul_assoc]; exact dvd_mul_of_dvd_left hd _
    have h1 : (r : ℤ) ∣ 1 := by
      have := dvd_sub h2 h
      rwa [show Tc^[k] X + 2 - (Tc^[k] X + 1) = 1 by ring] at this
    have := Int.le_of_dvd one_pos h1
    omega
  have hc := (pow_class_int r (N := X + 2) (c := 1) 2 hy
    (by rw [one_mul]; exact sq_plus_add (r : ℤ) X k h)).2 ⟨1, by simp⟩
  exact hc

theorem cube_plus (r X : ℤ) (k : ℕ) (h : r ∣ Tc^[k + 1] X + 1) :
    r ∣ (3 * Tc^[k] X - 1) - (Tc^[k] X) ^ 3 := by
  rw [Function.iterate_succ_apply'] at h
  have e : (3 * Tc^[k] X - 1) - (Tc^[k] X) ^ 3 = -(Tc (Tc^[k] X) + 1) := by unfold Tc; ring
  rw [e]; exact dvd_neg.2 h

theorem cube_minus (r X : ℤ) (k : ℕ) (h : r ∣ Tc^[k + 1] X - 1) :
    r ∣ (3 * Tc^[k] X + 1) - (Tc^[k] X) ^ 3 := by
  rw [Function.iterate_succ_apply'] at h
  have e : (3 * Tc^[k] X + 1) - (Tc^[k] X) ^ 3 = -(Tc (Tc^[k] X) - 1) := by unfold Tc; ring
  rw [e]; exact dvd_neg.2 h

theorem cube_conj (r X : ℤ) (k : ℕ) (h : r ∣ Tc^[k + 1] X + 1 ∨ r ∣ Tc^[k + 1] X - 1) :
    r ∣ (3 * (Tc^[k] X) ^ 2 - 7) - ((Tc^[k] X) ^ 2 - 2) ^ 3 := by
  rw [Function.iterate_succ_apply'] at h
  have e : (3 * (Tc^[k] X) ^ 2 - 7) - ((Tc^[k] X) ^ 2 - 2) ^ 3
      = -((Tc (Tc^[k] X) + 1) * (Tc (Tc^[k] X) - 1)) := by unfold Tc; ring
  rw [e]; apply dvd_neg.2
  rcases h with h | h
  · exact dvd_mul_of_dvd_left h _
  · exact dvd_mul_of_dvd_right h _

theorem quot_plus (r X : ℤ) (k : ℕ) (h : r ∣ Tc^[k + 1] X + 1) :
    r ∣ 9 * ((Tc^[k] X) ^ 2 - Tc^[k] X - 1) - ((Tc^[k] X - 2) * (Tc^[k] X + 1)) ^ 3 := by
  rw [Function.iterate_succ_apply'] at h
  have e : 9 * ((Tc^[k] X) ^ 2 - Tc^[k] X - 1) - ((Tc^[k] X - 2) * (Tc^[k] X + 1)) ^ 3
      = (Tc (Tc^[k] X) + 1) * (-(Tc^[k] X) ^ 3 + 3 * (Tc^[k] X) ^ 2 - 1) := by unfold Tc; ring
  rw [e]; exact dvd_mul_of_dvd_left h _

theorem quot_minus (r X : ℤ) (k : ℕ) (h : r ∣ Tc^[k + 1] X - 1) :
    r ∣ 9 * ((Tc^[k] X) ^ 2 + Tc^[k] X - 1) - ((Tc^[k] X + 2) * (Tc^[k] X - 1)) ^ 3 := by
  rw [Function.iterate_succ_apply'] at h
  have e : 9 * ((Tc^[k] X) ^ 2 + Tc^[k] X - 1) - ((Tc^[k] X + 2) * (Tc^[k] X - 1)) ^ 3
      = (Tc (Tc^[k] X) - 1) * (-(Tc^[k] X) ^ 3 - 3 * (Tc^[k] X) ^ 2 + 1) := by unfold Tc; ring
  rw [e]; exact dvd_mul_of_dvd_left h _

theorem shadow_plus (r X : ℤ) (k : ℕ) (h : r ∣ Tc^[k + 1] X + 1) :
    r ∣ Tc^[k] X * (3 * Tc^[k] X - 1) - ((Tc^[k] X) ^ 2) ^ 2 := by
  have e : Tc^[k] X * (3 * Tc^[k] X - 1) - ((Tc^[k] X) ^ 2) ^ 2
      = Tc^[k] X * ((3 * Tc^[k] X - 1) - (Tc^[k] X) ^ 3) := by ring
  rw [e]; exact dvd_mul_of_dvd_right (cube_plus r X k h) _

theorem shadow_minus (r X : ℤ) (k : ℕ) (h : r ∣ Tc^[k + 1] X - 1) :
    r ∣ Tc^[k] X * (3 * Tc^[k] X + 1) - ((Tc^[k] X) ^ 2) ^ 2 := by
  have e : Tc^[k] X * (3 * Tc^[k] X + 1) - ((Tc^[k] X) ^ 2) ^ 2
      = Tc^[k] X * ((3 * Tc^[k] X + 1) - (Tc^[k] X) ^ 3) := by ring
  rw [e]; exact dvd_mul_of_dvd_right (cube_minus r X k h) _

theorem not_dvd_lower (r : ℕ) [Fact r.Prime] (X : ℤ) (k : ℕ)
    (h : (r : ℤ) ∣ Tc^[k + 1] X + 1 ∨ (r : ℤ) ∣ Tc^[k + 1] X - 1) : ¬ (r : ℤ) ∣ Tc^[k] X := by
  intro hd
  have hr : (2 : ℤ) ≤ r := by exact_mod_cast (Fact.out : r.Prime).two_le
  rw [Function.iterate_succ_apply'] at h
  have ht : (r : ℤ) ∣ Tc (Tc^[k] X) := by
    unfold Tc
    exact dvd_sub (dvd_pow hd (by norm_num)) (dvd_mul_of_dvd_right hd _)
  rcases h with h | h
  · have h1 : (r : ℤ) ∣ 1 := by
      have := dvd_sub h ht; rwa [show Tc (Tc^[k] X) + 1 - Tc (Tc^[k] X) = 1 by ring] at this
    have := Int.le_of_dvd one_pos h1
    omega
  · have h1 : (r : ℤ) ∣ 1 := by
      have := dvd_sub ht h; rwa [show Tc (Tc^[k] X) - (Tc (Tc^[k] X) - 1) = 1 by ring] at this
    have := Int.le_of_dvd one_pos h1
    omega

theorem shadow_ls_plus (r : ℕ) [Fact r.Prime] (X : ℤ) (k : ℕ) (h : (r : ℤ) ∣ Tc^[k + 1] X + 1) :
    legendreSym r (Tc^[k] X * (3 * Tc^[k] X - 1)) = 1 := by
  have hy := not_dvd_lower r X k (Or.inl h)
  have hy2 : ((((Tc^[k] X) ^ 2 : ℤ)) : ZMod r) ≠ 0 := by
    rw [Ne, ZMod.intCast_zmod_eq_zero_iff_dvd]
    exact fun hd => hy (Int.Prime.dvd_pow' (Fact.out : r.Prime) hd)
  rw [ls_congr r (shadow_plus (r : ℤ) X k h)]
  exact legendreSym.sq_one' r hy2

theorem shadow_ls_minus (r : ℕ) [Fact r.Prime] (X : ℤ) (k : ℕ) (h : (r : ℤ) ∣ Tc^[k + 1] X - 1) :
    legendreSym r (Tc^[k] X * (3 * Tc^[k] X + 1)) = 1 := by
  have hy := not_dvd_lower r X k (Or.inr h)
  have hy2 : ((((Tc^[k] X) ^ 2 : ℤ)) : ZMod r) ≠ 0 := by
    rw [Ne, ZMod.intCast_zmod_eq_zero_iff_dvd]
    exact fun hd => hy (Int.Prime.dvd_pow' (Fact.out : r.Prime) hd)
  rw [ls_congr r (shadow_minus (r : ℤ) X k h)]
  exact legendreSym.sq_one' r hy2

theorem pow_level (r X : ℤ) (j k : ℕ) (h : r ∣ Tc^[j + k] X + 1) :
    r ∣ ((Tc^[k] X) ^ (3 ^ j) - Tc^[j] (Tc^[k] X) - 1) - (Tc^[k] X) ^ (3 ^ j) := by
  rw [Function.iterate_add_apply] at h
  have e : ((Tc^[k] X) ^ (3 ^ j) - Tc^[j] (Tc^[k] X) - 1) - (Tc^[k] X) ^ (3 ^ j)
      = -(Tc^[j] (Tc^[k] X) + 1) := by ring
  rw [e]; exact dvd_neg.2 h

theorem nine_plus (r X : ℤ) (k : ℕ) (h : r ∣ Tc^[k + 2] X + 1) :
    r ∣ (9 * (Tc^[k] X) ^ 7 - 27 * (Tc^[k] X) ^ 5 + 30 * (Tc^[k] X) ^ 3 - 9 * Tc^[k] X - 1)
      - (Tc^[k] X) ^ 9 := by
  rw [Function.iterate_succ_apply', Function.iterate_succ_apply'] at h
  have e : (9 * (Tc^[k] X) ^ 7 - 27 * (Tc^[k] X) ^ 5 + 30 * (Tc^[k] X) ^ 3 - 9 * Tc^[k] X - 1)
      - (Tc^[k] X) ^ 9 = -(Tc (Tc (Tc^[k] X)) + 1) := by unfold Tc; ring
  rw [e]; exact dvd_neg.2 h

theorem nine_minus (r X : ℤ) (k : ℕ) (h : r ∣ Tc^[k + 2] X - 1) :
    r ∣ (9 * (Tc^[k] X) ^ 7 - 27 * (Tc^[k] X) ^ 5 + 30 * (Tc^[k] X) ^ 3 - 9 * Tc^[k] X + 1)
      - (Tc^[k] X) ^ 9 := by
  rw [Function.iterate_succ_apply', Function.iterate_succ_apply'] at h
  have e : (9 * (Tc^[k] X) ^ 7 - 27 * (Tc^[k] X) ^ 5 + 30 * (Tc^[k] X) ^ 3 - 9 * Tc^[k] X + 1)
      - (Tc^[k] X) ^ 9 = -(Tc (Tc (Tc^[k] X)) - 1) := by unfold Tc; ring
  rw [e]; exact dvd_neg.2 h

theorem cyc_pow {G : Type*} [CommGroup G] [Finite G] [IsCyclic G] {d : ℕ} (hd : d ∣ Nat.card G) (a : G) :
    (∃ b : G, b ^ d = a) ↔ a ^ (Nat.card G / d) = 1 := by
  constructor
  · rintro ⟨b, rfl⟩
    rw [← pow_mul, Nat.mul_div_cancel' hd, pow_card_eq_one']
  · intro h
    obtain ⟨g, hg⟩ := IsCyclic.exists_generator (α := G)
    obtain ⟨i, rfl⟩ := Subgroup.mem_zpowers_iff.1 (hg a)
    have hord : orderOf g = Nat.card G := orderOf_eq_card_of_forall_mem_zpowers hg
    have hpos : 0 < Nat.card G := Nat.card_pos
    have hd0 : 0 < d := Nat.pos_of_ne_zero (by rintro rfl; simp at hd; omega)
    have hq : 0 < Nat.card G / d := Nat.div_pos (Nat.le_of_dvd hpos hd) hd0
    have hm : ((Nat.card G : ℕ) : ℤ) ∣ i * ((Nat.card G / d : ℕ) : ℤ) := by
      have h' := (orderOf_dvd_iff_zpow_eq_one (x := g) (i := i * ((Nat.card G / d : ℕ) : ℤ))).2
        (by rw [zpow_mul, zpow_natCast]; exact h)
      rwa [hord] at h'
    have hm' : ((d : ℤ) * ((Nat.card G / d : ℕ) : ℤ)) ∣ i * ((Nat.card G / d : ℕ) : ℤ) := by
      have : ((Nat.card G : ℕ) : ℤ) = (d : ℤ) * ((Nat.card G / d : ℕ) : ℤ) := by
        rw [← Nat.cast_mul, Nat.mul_div_cancel' hd]
      rwa [this] at hm
    have hdi : (d : ℤ) ∣ i := Int.dvd_of_mul_dvd_mul_right (by exact_mod_cast hq.ne') hm'
    obtain ⟨w, rfl⟩ := hdi
    exact ⟨g ^ w, by rw [← zpow_natCast, ← zpow_mul, mul_comm]⟩

theorem root_depth {G : Type*} [CommGroup G] [Finite G] [IsCyclic G] {d N : ℕ} (hd : d ∣ Nat.card G)
    (a : G) (ha : orderOf a = N) : (∃ b : G, b ^ d = a) ↔ d * N ∣ Nat.card G := by
  rw [cyc_pow hd, ← orderOf_dvd_iff_pow_eq_one, ha, Nat.dvd_div_iff_mul_dvd hd]

/-- The root of the tower: a unit `u` of order `3^(k+1)` modulo `r` (the root `u` with `u + 1/u = X` at a row of
the leg `T^k(X) + 1` on side `+`) is a `3^j`-th power iff `3^(k+1+j) ∣ r - 1`. -/
theorem root_three (r : ℕ) [Fact r.Prime] (k j : ℕ) (u : (ZMod r)ˣ) (hu : orderOf u = 3 ^ (k + 1))
    (hj : 3 ^ j ∣ r - 1) : (∃ b : (ZMod r)ˣ, b ^ (3 ^ j) = u) ↔ 3 ^ (k + 1 + j) ∣ r - 1 := by
  have hc : Nat.card (ZMod r)ˣ = r - 1 := by rw [Nat.card_eq_fintype_card, ZMod.card_units]
  rw [root_depth (by rw [hc]; exact hj) u hu, hc, ← pow_add, Nat.add_comm j]

/-- What the slot carries: `g ∣ 2 - e r` makes `e r` a `d`-th power modulo `g` iff `2` is, for every `d`. -/
theorem slot_pow (g : ℕ) [Fact g.Prime] {e r : ℤ} (d : ℕ) (hs : (g : ℤ) ∣ 2 - e * r) :
    (∃ z : ZMod g, ((e * r : ℤ) : ZMod g) = z ^ d) ↔ (∃ z : ZMod g, ((2 : ℤ) : ZMod g) = z ^ d) := by
  have hy : ¬ (g : ℤ) ∣ 1 := by
    intro h1
    have := Int.le_of_dvd one_pos h1
    have : (2 : ℤ) ≤ g := by exact_mod_cast (Fact.out : g.Prime).two_le
    omega
  apply pow_class_int g d hy
  rw [one_pow, mul_one, show e * r - 2 = -(2 - e * r) by ring]; exact dvd_neg.2 hs

end LineS
