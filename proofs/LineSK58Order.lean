import LineSK57Size

/-!
# Line S, K58: the order law of the level rows, and the classification over all levels

Lucas sequence `lucV a`: `V 0 = 2`, `V 1 = a`, `V (m + 2) = a V (m + 1) - V m`.

* `lucV_prod`, `lucV_triple`, `level_lucas`: `V (n + d) V n = V (2n + d) + V d`; hence `V (3m) = V m ^ 3 - 3 V m`
  and the level orbit is `Tc^[k] X = V (3 ^ k)` (Dickson identity at `a = X`).
* `lucV_field`, `lucV_two_iff`, `lucas_order_dvd`: in any field with `u + u⁻¹ = a`, `V m = u ^ m + u⁻¹ ^ m`,
  and `V m = 2` iff `u ^ m = 1` iff `orderOf u ∣ m`.
* `ord_six_iff`, `ord_three_iff`: with `2 ≠ 0`, `3 ≠ 0`, `w ≠ 0`: `w + w⁻¹ = 1` iff `orderOf w = 6`, and
  `w + w⁻¹ = -1` iff `orderOf w = 3`.
* `div_gcd_three`: `o / gcd o (3 ^ k) = c * 3` iff `o = c * 3 ^ (k + 1)`.
* `level_field`, `order_law_N_field`, `order_law_N'_field`: in such a field, `T_k(X) - 1 = 0` iff
  `orderOf u = 2 * 3 ^ (k + 1)`, and `T_k(X) + 1 = 0` iff `orderOf u = 3 ^ (k + 1)`.
* `closure_cast_zero`, `root_exists`, `order_law_N`, `order_law_N'`, `order_law_zero`: the same for a prime
  `q ≥ 5` and a root `u` of `z ^ 2 - X z + 1` in the algebraic closure of `ZMod q`, read as divisibility by `q`.
* `level_row_classify`: `q` is a level row at some level `k ≥ 1` iff `orderOf u` is `2 * 3 ^ j` or `3 ^ j` with
  `j ≥ 2` (level `j - 1`).
* `level_once`: a prime is a level row at most once per base: one level, one side.
* `cross_arrow_N`, `cross_arrow_N'`: for a row `p` of `N = Y - 1` (`-N = p* (1 - 6t)`) and any `r = 1 - 6 k_r`
  dividing `2 - p*` (an arrow `p → r`), `r ∣ N'` iff `r ∣ t`; the same for a row of `N'`.
-/

namespace LineS

def lucV (a : ℤ) : ℕ → ℤ
  | 0 => 2
  | 1 => a
  | (m + 2) => a * lucV a (m + 1) - lucV a m

theorem lucV_add_two (a : ℤ) (m : ℕ) : lucV a (m + 2) = a * lucV a (m + 1) - lucV a m := by
  rw [lucV]

theorem lucV_prod (a : ℤ) (n d : ℕ) : lucV a (n + d) * lucV a n = lucV a (2 * n + d) + lucV a d := by
  have key : ∀ n : ℕ, (∀ d : ℕ, lucV a (n + d) * lucV a n = lucV a (2 * n + d) + lucV a d) ∧
      (∀ d : ℕ, lucV a (n + 1 + d) * lucV a (n + 1) = lucV a (2 * (n + 1) + d) + lucV a d) := by
    intro n
    induction n with
    | zero =>
      refine ⟨fun d => ?_, fun d => ?_⟩
      · rw [Nat.zero_add]
        have z : lucV a 0 = 2 := rfl
        rw [z]; ring
      · have e1 : 0 + 1 + d = d + 1 := by omega
        have e2 : 2 * (0 + 1) + d = d + 2 := by omega
        rw [e1, e2, lucV_add_two]
        have o : lucV a 1 = a := rfl
        rw [o]; ring
    | succ n ih =>
      refine ⟨ih.2, fun d => ?_⟩
      have h1 := ih.2 (d + 1)
      have h0 := ih.1 (d + 2)
      rw [show n + 1 + (d + 1) = n + d + 2 by omega, show 2 * (n + 1) + (d + 1) = 2 * n + d + 3 by omega] at h1
      rw [show n + (d + 2) = n + d + 2 by omega, show 2 * n + (d + 2) = 2 * n + d + 2 by omega] at h0
      rw [show n + 1 + 1 + d = n + d + 2 by omega, show 2 * (n + 1 + 1) + d = 2 * n + d + 4 by omega,
        show n + 1 + 1 = n + 2 by omega]
      have r1 := lucV_add_two a n
      have r2 : lucV a (2 * n + d + 4) = a * lucV a (2 * n + d + 3) - lucV a (2 * n + d + 2) := by
        rw [show 2 * n + d + 4 = (2 * n + d + 2) + 2 by omega, lucV_add_two]
      have r3 := lucV_add_two a d
      linear_combination lucV a (n + d + 2) * r1 + a * h1 - h0 - r2 - r3
  exact (key n).1 d

theorem lucV_triple (a : ℤ) (m : ℕ) : lucV a (3 * m) = lucV a m ^ 3 - 3 * lucV a m := by
  have h1 := lucV_prod a m m
  have h0 := lucV_prod a m 0
  rw [show m + m = 2 * m by omega, show 2 * m + m = 3 * m by omega] at h1
  rw [show m + 0 = m by omega, show 2 * m + 0 = 2 * m by omega] at h0
  have z : lucV a 0 = 2 := rfl
  linear_combination (-1) * h1 - lucV a m * h0 - lucV a m * z

theorem level_lucas (X : ℤ) (k : ℕ) : Tc^[k] X = lucV X (3 ^ k) := by
  induction k with
  | zero =>
    rw [Function.iterate_zero, id, pow_zero]
    rfl
  | succ k ih =>
    rw [Function.iterate_succ_apply', ih, show 3 ^ (k + 1) = 3 * 3 ^ k by ring, lucV_triple]
    rfl

section Field

variable {F : Type*} [Field F]

theorem lucV_field (a : ℤ) (u : F) (hu : u ≠ 0) (h : u + u⁻¹ = (a : F)) (m : ℕ) :
    ((lucV a m : ℤ) : F) = u ^ m + u⁻¹ ^ m := by
  have hi : u * u⁻¹ = 1 := mul_inv_cancel₀ hu
  have key : ∀ m : ℕ, ((lucV a m : ℤ) : F) = u ^ m + u⁻¹ ^ m ∧
      ((lucV a (m + 1) : ℤ) : F) = u ^ (m + 1) + u⁻¹ ^ (m + 1) := by
    intro m
    induction m with
    | zero =>
      refine ⟨?_, ?_⟩
      · show ((2 : ℤ) : F) = u ^ 0 + u⁻¹ ^ 0
        push_cast; ring
      · show ((a : ℤ) : F) = u ^ (0 + 1) + u⁻¹ ^ (0 + 1)
        rw [← h]; ring
    | succ m ih =>
      refine ⟨ih.2, ?_⟩
      rw [show m + 1 + 1 = m + 2 by omega, lucV_add_two]
      push_cast
      rw [ih.1, ih.2, ← h]
      linear_combination (u⁻¹ ^ m + u ^ m) * hi
  exact (key m).1

theorem lucV_two_iff (a : ℤ) (u : F) (hu : u ≠ 0) (h : u + u⁻¹ = (a : F)) (m : ℕ) :
    ((lucV a m - 2 : ℤ) : F) = 0 ↔ u ^ m = 1 := by
  push_cast
  rw [lucV_field a u hu h m, inv_pow]
  have hw : u ^ m ≠ 0 := pow_ne_zero m hu
  have e : u ^ m + (u ^ m)⁻¹ - 2 = (u ^ m - 1) ^ 2 * (u ^ m)⁻¹ := by field_simp; ring
  rw [e]
  constructor
  · intro h0
    rcases mul_eq_zero.1 h0 with h1 | h1
    · exact sub_eq_zero.1 ((pow_eq_zero_iff two_ne_zero).1 h1)
    · exact absurd h1 (inv_ne_zero hw)
  · intro h1
    rw [h1]; ring

theorem lucas_order_dvd (a : ℤ) (u : F) (hu : u ≠ 0) (h : u + u⁻¹ = (a : F)) (m : ℕ) :
    orderOf u ∣ m ↔ ((lucV a m - 2 : ℤ) : F) = 0 := by
  rw [lucV_two_iff a u hu h m, orderOf_dvd_iff_pow_eq_one]

theorem ord_six_iff (h2 : (2 : F) ≠ 0) (h3 : (3 : F) ≠ 0) (w : F) (hw : w ≠ 0) :
    w + w⁻¹ = 1 ↔ orderOf w = 6 := by
  have e : w + w⁻¹ - 1 = (w ^ 2 - w + 1) * w⁻¹ := by field_simp; ring
  constructor
  · intro h
    have q : w ^ 2 - w + 1 = 0 := by
      have h' : (w ^ 2 - w + 1) * w⁻¹ = 0 := by rw [← e, h]; ring
      rcases mul_eq_zero.1 h' with h'' | h''
      · exact h''
      · exact absurd h'' (inv_ne_zero hw)
    have c : w ^ 3 = -1 := by linear_combination (w + 1) * q
    rw [orderOf_eq_iff (by norm_num)]
    refine ⟨by linear_combination (w ^ 3 - 1) * c, fun m hm hm0 hm1 => ?_⟩
    interval_cases m
    · exact one_ne_zero (by linear_combination q - w * hm1)
    · exact h3 (by linear_combination (w + 2) * q - (w + 1) * hm1)
    · exact h2 (by linear_combination c - hm1)
    · exact h3 (by linear_combination (1 - (w - 2) * w * (w + 1)) * q + (w - 2) * hm1)
    · exact hw (by linear_combination (w ^ 3 + w ^ 2 - 1) * q - hm1)
  · intro ho
    have h6 : w ^ 6 = 1 := by rw [← ho]; exact pow_orderOf_eq_one w
    have hn := ((orderOf_eq_iff (by norm_num)).1 ho).2
    have n3 : w ^ 3 ≠ 1 := hn 3 (by norm_num) (by norm_num)
    have n2 : w ^ 2 ≠ 1 := hn 2 (by norm_num) (by norm_num)
    have c : w ^ 3 + 1 = 0 := by
      have h' : (w ^ 3 - 1) * (w ^ 3 + 1) = 0 := by linear_combination h6
      rcases mul_eq_zero.1 h' with h'' | h''
      · exact absurd (sub_eq_zero.1 h'') n3
      · exact h''
    have q : w ^ 2 - w + 1 = 0 := by
      have h' : (w + 1) * (w ^ 2 - w + 1) = 0 := by linear_combination c
      rcases mul_eq_zero.1 h' with h'' | h''
      · exfalso
        have hw1 : w = -1 := by linear_combination h''
        exact n2 (by rw [hw1]; ring)
      · exact h''
    rw [← sub_eq_zero, e, q, zero_mul]

theorem ord_three_iff (h3 : (3 : F) ≠ 0) (w : F) (hw : w ≠ 0) :
    w + w⁻¹ = -1 ↔ orderOf w = 3 := by
  have e : w + w⁻¹ - -1 = (w ^ 2 + w + 1) * w⁻¹ := by field_simp; ring
  constructor
  · intro h
    have q : w ^ 2 + w + 1 = 0 := by
      have h' : (w ^ 2 + w + 1) * w⁻¹ = 0 := by rw [← e, h]; ring
      rcases mul_eq_zero.1 h' with h'' | h''
      · exact h''
      · exact absurd h'' (inv_ne_zero hw)
    have c : w ^ 3 = 1 := by linear_combination (w - 1) * q
    rw [orderOf_eq_iff (by norm_num)]
    refine ⟨c, fun m hm hm0 hm1 => ?_⟩
    interval_cases m
    · exact h3 (by linear_combination q - (w + 2) * hm1)
    · exact h3 (by linear_combination (w - 1) * hm1 - (w - 2) * q)
  · intro ho
    have hc : w ^ 3 = 1 := by rw [← ho]; exact pow_orderOf_eq_one w
    have n1 : w ^ 1 ≠ 1 := ((orderOf_eq_iff (by norm_num)).1 ho).2 1 (by norm_num) (by norm_num)
    have q : w ^ 2 + w + 1 = 0 := by
      have h' : (w - 1) * (w ^ 2 + w + 1) = 0 := by linear_combination hc
      rcases mul_eq_zero.1 h' with h'' | h''
      · exfalso
        exact n1 (by rw [pow_one]; linear_combination h'')
      · exact h''
    rw [← sub_eq_zero, e, q, zero_mul]

end Field

theorem div_gcd_three (o k c : ℕ) : o / Nat.gcd o (3 ^ k) = c * 3 ↔ o = c * 3 ^ (k + 1) := by
  constructor
  · intro h
    have hg : Nat.gcd o (3 ^ k) ∣ 3 ^ k := Nat.gcd_dvd_right o (3 ^ k)
    obtain ⟨i, hik, hgi⟩ := (Nat.dvd_prime_pow Nat.prime_three).1 hg
    have hgo : Nat.gcd o (3 ^ k) ∣ o := Nat.gcd_dvd_left o (3 ^ k)
    have ho : o = c * 3 ^ (i + 1) := by
      have h' := Nat.div_mul_cancel hgo
      rw [h, hgi] at h'
      rw [← h']; ring
    have hik' : i = k := by
      by_contra hne
      have hlt : i + 1 ≤ k := by omega
      have d1 : 3 ^ (i + 1) ∣ o := ⟨c, by rw [ho]; ring⟩
      have d2 : 3 ^ (i + 1) ∣ 3 ^ k := pow_dvd_pow 3 hlt
      have d3 : 3 ^ (i + 1) ∣ Nat.gcd o (3 ^ k) := Nat.dvd_gcd d1 d2
      rw [hgi, pow_succ] at d3
      have hp : 0 < 3 ^ i := by positivity
      have := Nat.le_of_dvd hp d3
      omega
    rw [ho, hik']
  · intro h
    have hd : 3 ^ k ∣ o := ⟨c * 3, by rw [h]; ring⟩
    rw [Nat.gcd_eq_right hd, h, show c * 3 ^ (k + 1) = c * 3 * 3 ^ k by ring]
    exact Nat.mul_div_cancel _ (by positivity)

section Field

variable {F : Type*} [Field F]

theorem level_field (X : ℤ) (u : F) (hu : u ≠ 0) (hX : u + u⁻¹ = (X : F)) (k : ℕ) :
    ((Tc^[k] X : ℤ) : F) = u ^ (3 ^ k) + (u ^ (3 ^ k))⁻¹ := by
  rw [level_lucas, lucV_field X u hu hX, inv_pow]

theorem order_law_N_field (h2 : (2 : F) ≠ 0) (h3 : (3 : F) ≠ 0) (X : ℤ) (u : F) (hu : u ≠ 0)
    (hX : u + u⁻¹ = (X : F)) (k : ℕ) :
    ((Tc^[k] X - 1 : ℤ) : F) = 0 ↔ orderOf u = 2 * 3 ^ (k + 1) := by
  push_cast
  rw [level_field X u hu hX k, sub_eq_zero, ord_six_iff h2 h3 _ (pow_ne_zero _ hu),
    orderOf_pow' u (pow_ne_zero k (by norm_num : (3 : ℕ) ≠ 0))]
  have e := div_gcd_three (orderOf u) k 2
  rw [show (2 : ℕ) * 3 = 6 by norm_num] at e
  exact e

theorem order_law_N'_field (h3 : (3 : F) ≠ 0) (X : ℤ) (u : F) (hu : u ≠ 0)
    (hX : u + u⁻¹ = (X : F)) (k : ℕ) :
    ((Tc^[k] X + 1 : ℤ) : F) = 0 ↔ orderOf u = 3 ^ (k + 1) := by
  push_cast
  rw [level_field X u hu hX k, add_eq_zero_iff_eq_neg, ord_three_iff h3 _ (pow_ne_zero _ hu),
    orderOf_pow' u (pow_ne_zero k (by norm_num : (3 : ℕ) ≠ 0))]
  have e := div_gcd_three (orderOf u) k 1
  rw [one_mul, one_mul] at e
  exact e

end Field

theorem closure_cast_zero (q : ℕ) [Fact q.Prime] (z : ℤ) :
    ((z : AlgebraicClosure (ZMod q)) = 0) ↔ (q : ℤ) ∣ z := by
  rw [← map_intCast (algebraMap (ZMod q) (AlgebraicClosure (ZMod q))) z,
    map_eq_zero_iff _ (algebraMap (ZMod q) (AlgebraicClosure (ZMod q))).injective,
    ZMod.intCast_zmod_eq_zero_iff_dvd]

theorem closure_small_ne (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) :
    (2 : AlgebraicClosure (ZMod q)) ≠ 0 ∧ (3 : AlgebraicClosure (ZMod q)) ≠ 0 := by
  constructor
  · intro h
    have h' : ((2 : ℤ) : AlgebraicClosure (ZMod q)) = 0 := by exact_mod_cast h
    have hd := Int.le_of_dvd (by norm_num) ((closure_cast_zero q 2).1 h')
    omega
  · intro h
    have h' : ((3 : ℤ) : AlgebraicClosure (ZMod q)) = 0 := by exact_mod_cast h
    have hd := Int.le_of_dvd (by norm_num) ((closure_cast_zero q 3).1 h')
    omega

theorem root_exists (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) (X : ℤ) :
    ∃ u : AlgebraicClosure (ZMod q), u ≠ 0 ∧ u + u⁻¹ = (X : AlgebraicClosure (ZMod q)) := by
  have h2 := (closure_small_ne q h5).1
  obtain ⟨s, hs⟩ := IsAlgClosed.exists_eq_mul_self ((X : AlgebraicClosure (ZMod q)) ^ 2 - 4)
  have hu2 : 2 * (((X : AlgebraicClosure (ZMod q)) + s) / 2) = (X : AlgebraicClosure (ZMod q)) + s := by
    field_simp
  have hprod : ((X + s) / 2) * ((X : AlgebraicClosure (ZMod q)) - (X + s) / 2) = 1 := by
    have h4 : (4 : AlgebraicClosure (ZMod q)) *
        (((X + s) / 2) * ((X : AlgebraicClosure (ZMod q)) - (X + s) / 2) - 1) = 0 := by
      linear_combination (2 * (X : AlgebraicClosure (ZMod q)) -
        (2 * ((X + s) / 2) + (X : AlgebraicClosure (ZMod q)) + s)) * hu2 + hs
    have h4ne : (4 : AlgebraicClosure (ZMod q)) ≠ 0 := by
      rw [show (4 : AlgebraicClosure (ZMod q)) = 2 * 2 by norm_num]; exact mul_ne_zero h2 h2
    rcases mul_eq_zero.1 h4 with h | h
    · exact absurd h h4ne
    · exact sub_eq_zero.1 h
  refine ⟨((X : AlgebraicClosure (ZMod q)) + s) / 2, left_ne_zero_of_mul_eq_one hprod, ?_⟩
  rw [inv_eq_of_mul_eq_one_right hprod]; ring

theorem order_law_N (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) (X : ℤ) (u : AlgebraicClosure (ZMod q))
    (hu : u ≠ 0) (hX : u + u⁻¹ = (X : AlgebraicClosure (ZMod q))) (k : ℕ) :
    (q : ℤ) ∣ Tc^[k] X - 1 ↔ orderOf u = 2 * 3 ^ (k + 1) := by
  rw [← closure_cast_zero q]
  exact order_law_N_field (closure_small_ne q h5).1 (closure_small_ne q h5).2 X u hu hX k

theorem order_law_N' (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) (X : ℤ) (u : AlgebraicClosure (ZMod q))
    (hu : u ≠ 0) (hX : u + u⁻¹ = (X : AlgebraicClosure (ZMod q))) (k : ℕ) :
    (q : ℤ) ∣ Tc^[k] X + 1 ↔ orderOf u = 3 ^ (k + 1) := by
  rw [← closure_cast_zero q]
  exact order_law_N'_field (closure_small_ne q h5).2 X u hu hX k

theorem order_law_zero (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) (X : ℤ) (u : AlgebraicClosure (ZMod q))
    (hu : u ≠ 0) (hX : u + u⁻¹ = (X : AlgebraicClosure (ZMod q))) :
    ((q : ℤ) ∣ X - 1 ↔ orderOf u = 6) ∧ ((q : ℤ) ∣ X + 1 ↔ orderOf u = 3) := by
  have h1 := order_law_N q h5 X u hu hX 0
  have h2 := order_law_N' q h5 X u hu hX 0
  simp only [Function.iterate_zero, id, zero_add, pow_one] at h1 h2
  exact ⟨h1, h2⟩

theorem level_row_classify (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) (X : ℤ) (u : AlgebraicClosure (ZMod q))
    (hu : u ≠ 0) (hX : u + u⁻¹ = (X : AlgebraicClosure (ZMod q))) :
    (∃ k, 1 ≤ k ∧ ((q : ℤ) ∣ Tc^[k] X - 1 ∨ (q : ℤ) ∣ Tc^[k] X + 1)) ↔
      ∃ j, 2 ≤ j ∧ (orderOf u = 2 * 3 ^ j ∨ orderOf u = 3 ^ j) := by
  constructor
  · rintro ⟨k, hk, h⟩
    refine ⟨k + 1, by omega, ?_⟩
    rw [← order_law_N q h5 X u hu hX k, ← order_law_N' q h5 X u hu hX k]
    exact h
  · rintro ⟨j, hj, h⟩
    obtain ⟨k, rfl⟩ : ∃ k, j = k + 1 := ⟨j - 1, by omega⟩
    refine ⟨k, by omega, ?_⟩
    rw [order_law_N q h5 X u hu hX k, order_law_N' q h5 X u hu hX k]
    exact h

theorem level_once (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) (X : ℤ) (k k' : ℕ) :
    ((q : ℤ) ∣ Tc^[k] X - 1 → (q : ℤ) ∣ Tc^[k'] X - 1 → k = k') ∧
    ((q : ℤ) ∣ Tc^[k] X + 1 → (q : ℤ) ∣ Tc^[k'] X + 1 → k = k') ∧
    ¬ ((q : ℤ) ∣ Tc^[k] X - 1 ∧ (q : ℤ) ∣ Tc^[k'] X + 1) := by
  obtain ⟨u, hu, hX⟩ := root_exists q h5 X
  have hN := order_law_N q h5 X u hu hX
  have hN' := order_law_N' q h5 X u hu hX
  have inj : ∀ a b : ℕ, 3 ^ (a + 1) = 3 ^ (b + 1) → a = b := fun a b h => by
    have := Nat.pow_right_injective (by norm_num : 2 ≤ 3) h
    omega
  refine ⟨fun h h' => ?_, fun h h' => ?_, fun ⟨h, h'⟩ => ?_⟩
  · rw [hN] at h h'
    rw [h] at h'
    exact inj _ _ (Nat.eq_of_mul_eq_mul_left (by norm_num) h')
  · rw [hN'] at h h'
    rw [h] at h'
    exact inj _ _ h'
  · rw [hN] at h
    rw [hN', h] at h'
    have hd : 2 ∣ 3 ^ (k' + 1) := Dvd.intro _ h'
    have := Nat.Prime.dvd_of_dvd_pow Nat.prime_two hd
    omega

theorem cross_arrow_N {Y ps t r kr : ℤ} (hk : r = 1 - 6 * kr) (hu : -(Y - 1) = ps * (1 - 6 * t))
    (hd : r ∣ 2 - ps) : r ∣ Y + 1 ↔ r ∣ t := by
  have e : Y + 1 = 12 * t + (2 - ps) * (1 - 6 * t) := by linear_combination (-1) * hu
  have hc : IsCoprime r 12 := by rw [hk]; exact coprime_twelve kr
  rw [e, dvd_add_left (hd.mul_right _)]
  exact ⟨fun h => hc.dvd_of_dvd_mul_left h, fun h => h.mul_left 12⟩

theorem cross_arrow_N' {Y ps t r kr : ℤ} (hk : r = 1 - 6 * kr) (hu : Y + 1 = ps * (1 - 6 * t))
    (hd : r ∣ 2 - ps) : r ∣ Y - 1 ↔ r ∣ t := by
  have e : Y - 1 = -(12 * t + (2 - ps) * (1 - 6 * t)) := by linear_combination hu
  have hc : IsCoprime r 12 := by rw [hk]; exact coprime_twelve kr
  rw [e, dvd_neg, dvd_add_left (hd.mul_right _)]
  exact ⟨fun h => hc.dvd_of_dvd_mul_left h, fun h => h.mul_left 12⟩

end LineS
