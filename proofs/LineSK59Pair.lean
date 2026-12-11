import LineSK58Order

/-!
# Line S, K59: the gate tree of a prime, and the two trees of a twin pair read through one number

* `level_neg`, `side_swap`: `T^k(-x) = -T^k(x)`; so `q ∣ T_k(X) - 1` iff `q ∣ T_k(-X) + 1`.
* `layer_order`, `layer_down`, `cube_field`: `u` of order `c * 3^(j+1)` has `u ^ 3` of order `c * 3^j`, and
  `T(u + u⁻¹) = u³ + u⁻³`: `T` sends layer `j + 1` to layer `j`, keeping the side.
* `frob_root`, `order_frob`, `gate_depth`: over `ZMod q`, `u ^ q = u` or `u ^ q = u⁻¹`; so `orderOf u` divides
  `q - 1` or `q + 1`, and a gate at level `k` has `3^(k+1) ∣ q - 1` or `3^(k+1) ∣ q + 1`.
* `gate_column`: a prime gate of level `k` sits at a column divisible by `3^k` (with K52's `level_own_column`).
* `tc_fiber`, `fiber_field`: `T x - T y = (x - y)(x² + xy + y² - 3)`; `T(zw + (zw)⁻¹) = T(z + z⁻¹)` for `w³ = 1`.
* `pair_depth`, `pair_two_cycle`, `pair_gate_column`: the twin pair `(6m - 1, 6m + 1)`: equal 3-depth `v3(6m)`,
  the arrow 2-cycle with cofactor 1 on columns `m, -m`, and a gate member of level `k` has `3^k ∣ m`.
* `pairH`, `pairH_one`, `pairH_homog`, `pairH_mod`, `pairH_neg`: the homogeneous level form
  `H_k(a, b) = b^(3^k) T^k(a / b)`.
* `pair_form_lower`, `pair_form_upper`, `pair_both`: for `q ∣ 6m - 1`, `q ∣ N_k(6n)` iff `q ∣ F_k(n, m)` and
  `q ∣ N'_k(6n)` iff `q ∣ G_k(n, m)`; for `q ∣ 6m + 1` the sides swap. `F_k = H_k(n, m) - m^(3^k)`,
  `G_k = H_k(n, m) + m^(3^k)`.
* `triangle_one`: `F_1(n, m) = G_1(m, n + m) = -G_1(n + m, n)`.
-/

namespace LineS

theorem level_neg (X : ℤ) (k : ℕ) : Tc^[k] (-X) = - Tc^[k] X := by
  induction k with
  | zero => rfl
  | succ k ih => rw [Function.iterate_succ_apply', Function.iterate_succ_apply', ih, Tc_neg]

theorem side_swap (q X : ℤ) (k : ℕ) : q ∣ Tc^[k] X - 1 ↔ q ∣ Tc^[k] (-X) + 1 := by
  rw [level_neg, show -Tc^[k] X + 1 = -(Tc^[k] X - 1) by ring, dvd_neg]

theorem layer_order {G : Type*} [Monoid G] (u : G) (c j : ℕ) (h : orderOf u = c * 3 ^ (j + 1)) :
    orderOf (u ^ 3) = c * 3 ^ j := by
  have hd : 3 ∣ orderOf u := ⟨c * 3 ^ j, by rw [h]; ring⟩
  rw [orderOf_pow_of_dvd (by norm_num) hd, h, show c * 3 ^ (j + 1) = c * 3 ^ j * 3 by ring]
  exact Nat.mul_div_cancel _ (by norm_num)

theorem layer_down (q X : ℤ) (k : ℕ) :
    (q ∣ Tc^[k + 1] X - 1 ↔ q ∣ Tc^[k] (Tc X) - 1) ∧ (q ∣ Tc^[k + 1] X + 1 ↔ q ∣ Tc^[k] (Tc X) + 1) := by
  rw [Function.iterate_succ_apply]
  exact ⟨Iff.rfl, Iff.rfl⟩

theorem cube_field {F : Type*} [Field F] (u : F) (hu : u ≠ 0) :
    (u + u⁻¹) ^ 3 - 3 * (u + u⁻¹) = u ^ 3 + (u ^ 3)⁻¹ := by
  field_simp
  ring

theorem frob_root (q : ℕ) [Fact q.Prime] (X : ℤ) (u : AlgebraicClosure (ZMod q)) (hu : u ≠ 0)
    (hX : u + u⁻¹ = (X : AlgebraicClosure (ZMod q))) : u ^ q = u ∨ u ^ q = u⁻¹ := by
  have hi : u * u⁻¹ = 1 := mul_inv_cancel₀ hu
  have hq : u * u - (X : AlgebraicClosure (ZMod q)) * u + 1 = 0 := by
    rw [← hX]; linear_combination (-1 : AlgebraicClosure (ZMod q)) * hi
  have hx : (X : AlgebraicClosure (ZMod q)) ^ q = X := by
    rw [← map_intCast (algebraMap (ZMod q) (AlgebraicClosure (ZMod q))) X, ← map_pow, ZMod.pow_card]
  have h0 : (u * u - (X : AlgebraicClosure (ZMod q)) * u + 1) ^ q = 0 := by
    rw [hq, zero_pow (Fact.out : q.Prime).ne_zero]
  rw [add_pow_char, sub_pow_char, mul_pow, mul_pow, one_pow, hx, ← hX] at h0
  have hprod : (u ^ q - u) * (u ^ q - u⁻¹) = 0 := by linear_combination h0 + hi
  rcases mul_eq_zero.1 hprod with h | h
  · exact Or.inl (sub_eq_zero.1 h)
  · exact Or.inr (sub_eq_zero.1 h)

theorem order_frob (q : ℕ) [Fact q.Prime] (X : ℤ) (u : AlgebraicClosure (ZMod q)) (hu : u ≠ 0)
    (hX : u + u⁻¹ = (X : AlgebraicClosure (ZMod q))) : orderOf u ∣ q - 1 ∨ orderOf u ∣ q + 1 := by
  have hq1 : 1 ≤ q := (Fact.out : q.Prime).one_lt.le
  rcases frob_root q X u hu hX with h | h
  · left
    apply orderOf_dvd_of_pow_eq_one
    have e : u ^ (q - 1) * u = u ^ q := by rw [← pow_succ, Nat.sub_add_cancel hq1]
    rw [h] at e
    exact mul_right_cancel₀ hu (by rw [e, one_mul])
  · right
    apply orderOf_dvd_of_pow_eq_one
    rw [pow_succ, h, inv_mul_cancel₀ hu]

theorem gate_depth (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) (X : ℤ) (k : ℕ)
    (h : (q : ℤ) ∣ Tc^[k] X - 1 ∨ (q : ℤ) ∣ Tc^[k] X + 1) :
    (3 : ℤ) ^ (k + 1) ∣ (q : ℤ) - 1 ∨ (3 : ℤ) ^ (k + 1) ∣ (q : ℤ) + 1 := by
  obtain ⟨u, hu, hX⟩ := root_exists q h5 X
  have h3 : 3 ^ (k + 1) ∣ orderOf u := by
    rcases h with h | h
    · rw [order_law_N q h5 X u hu hX k] at h; exact ⟨2, by rw [h]; ring⟩
    · rw [order_law_N' q h5 X u hu hX k] at h; exact ⟨1, by rw [h]; ring⟩
  have hq1 : 1 ≤ q := by omega
  rcases order_frob q X u hu hX with d | d
  · left
    have := Int.natCast_dvd_natCast.mpr (h3.trans d)
    rw [Nat.cast_sub hq1, Nat.cast_pow] at this
    exact_mod_cast this
  · right
    have := Int.natCast_dvd_natCast.mpr (h3.trans d)
    rw [Nat.cast_add, Nat.cast_pow] at this
    exact_mod_cast this

theorem gate_column (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) (X : ℤ) (k : ℕ) {ps kp : ℤ}
    (hs : ps = 1 - 6 * kp) (hq : ps = q ∨ ps = -q)
    (h : (q : ℤ) ∣ Tc^[k] X - 1 ∨ (q : ℤ) ∣ Tc^[k] X + 1) : (3 : ℤ) ^ k ∣ kp := by
  apply level_own_column k hs
  rcases gate_depth q h5 X k h with d | d <;> rcases hq with e | e
  · exact Or.inl (by rw [e]; exact d)
  · exact Or.inr (by rw [e, show -(q : ℤ) + 1 = -((q : ℤ) - 1) by ring, dvd_neg]; exact d)
  · exact Or.inr (by rw [e]; exact d)
  · exact Or.inl (by rw [e, show -(q : ℤ) - 1 = -((q : ℤ) + 1) by ring, dvd_neg]; exact d)

theorem tc_fiber (x y : ℤ) : Tc x - Tc y = (x - y) * (x ^ 2 + x * y + y ^ 2 - 3) := by
  unfold Tc; ring

theorem fiber_field {F : Type*} [Field F] (z w : F) (hz : z ≠ 0) (hw : w ^ 3 = 1) :
    (z * w + (z * w)⁻¹) ^ 3 - 3 * (z * w + (z * w)⁻¹) = (z + z⁻¹) ^ 3 - 3 * (z + z⁻¹) := by
  have hw0 : w ≠ 0 := by
    intro h0; rw [h0] at hw; norm_num at hw
  rw [cube_field (z * w) (mul_ne_zero hz hw0), cube_field z hz, mul_pow, hw, mul_one]

theorem pair_depth (m : ℤ) (j : ℕ) :
    ((3 : ℤ) ^ j ∣ (6 * m - 1) ^ 2 - 1 ↔ (3 : ℤ) ^ j ∣ 6 * m) ∧
    ((3 : ℤ) ^ j ∣ (6 * m + 1) ^ 2 - 1 ↔ (3 : ℤ) ^ j ∣ 6 * m) := by
  have c1 : IsCoprime ((3 : ℤ) ^ j) (6 * m - 2) := IsCoprime.pow_left ⟨-(2 * m - 1), 1, by ring⟩
  have c2 : IsCoprime ((3 : ℤ) ^ j) (6 * m + 2) := IsCoprime.pow_left ⟨2 * m + 1, -1, by ring⟩
  rw [show (6 * m - 1) ^ 2 - 1 = (6 * m - 2) * (6 * m) by ring,
    show (6 * m + 1) ^ 2 - 1 = (6 * m + 2) * (6 * m) by ring]
  exact ⟨⟨fun h => c1.dvd_of_dvd_mul_left h, fun h => h.mul_left _⟩,
    ⟨fun h => c2.dvd_of_dvd_mul_left h, fun h => h.mul_left _⟩⟩

theorem pair_two_cycle (m : ℤ) :
    (1 - 6 * m) - 2 = -(6 * m + 1) ∧ (6 * m + 1) - 2 = 6 * m - 1 ∧
    2 - (1 - 6 * m) = (6 * m + 1) * 1 ∧ 2 - (6 * m + 1) = (1 - 6 * m) * 1 ∧
    6 * m + 1 = 1 - 6 * (-m) ∧ (1 : ℤ) = 1 - 6 * 0 := by
  refine ⟨by ring, by ring, by ring, by ring, by ring, by ring⟩

theorem pair_gate_column (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) (X m : ℤ) (k : ℕ)
    (hq : (q : ℤ) = 6 * m - 1 ∨ (q : ℤ) = 6 * m + 1)
    (h : (q : ℤ) ∣ Tc^[k] X - 1 ∨ (q : ℤ) ∣ Tc^[k] X + 1) : (3 : ℤ) ^ k ∣ m := by
  rcases hq with e | e
  · exact gate_column q h5 X k (ps := 1 - 6 * m) (kp := m) rfl (Or.inr (by rw [e]; ring)) h
  · have := gate_column q h5 X k (ps := 1 - 6 * (-m)) (kp := -m) rfl (Or.inl (by rw [e]; ring)) h
    exact (dvd_neg).1 this

def pairH : ℕ → ℤ → ℤ → ℤ
  | 0, a, _ => a
  | (k + 1), a, b => pairH k a b ^ 3 - 3 * pairH k a b * (b ^ 2) ^ (3 ^ k)

theorem pairH_one (k : ℕ) (a : ℤ) : pairH k a 1 = Tc^[k] a := by
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [Function.iterate_succ_apply', ← ih]
    simp only [pairH, one_pow, mul_one]
    unfold Tc; ring

theorem pairH_homog (k : ℕ) (a b c : ℤ) : pairH k (c * a) (c * b) = c ^ (3 ^ k) * pairH k a b := by
  induction k with
  | zero => simp [pairH]
  | succ k ih =>
    simp only [pairH]
    rw [ih, show (3 : ℕ) ^ (k + 1) = 3 ^ k * 3 by ring, pow_mul,
      show ((c * b) ^ 2) ^ 3 ^ k = (c ^ 3 ^ k) ^ 2 * (b ^ 2) ^ 3 ^ k by
        rw [mul_pow, mul_pow, ← pow_mul, ← pow_mul, mul_comm 2, pow_mul]]
    ring

theorem pairH_mod (k : ℕ) (a b d : ℤ) (h : d ∣ b ^ 2 - 1) : d ∣ pairH k a b - pairH k a 1 := by
  induction k with
  | zero => simp [pairH]
  | succ k ih =>
    have hB : d ∣ (b ^ 2) ^ (3 ^ k) - 1 := by
      have := sub_dvd_pow_sub_pow (b ^ 2) 1 (3 ^ k)
      rw [one_pow] at this
      exact h.trans this
    have e : pairH (k + 1) a b - pairH (k + 1) a 1 =
        (pairH k a b - pairH k a 1) * (pairH k a b ^ 2 + pairH k a b * pairH k a 1 + pairH k a 1 ^ 2 - 3)
        - 3 * pairH k a b * ((b ^ 2) ^ (3 ^ k) - 1) := by
      simp only [pairH, one_pow, mul_one]; ring
    rw [e]
    exact dvd_sub (ih.mul_right _) (hB.mul_left _)

theorem pairH_neg (k : ℕ) (a b : ℤ) : pairH k (-a) b = - pairH k a b := by
  induction k with
  | zero => rfl
  | succ k ih => simp only [pairH]; rw [ih]; ring

theorem pair_core {q m : ℤ} (n : ℤ) (k : ℕ) (h2 : q ∣ (6 * m) ^ 2 - 1) :
    q ∣ Tc^[k] (6 * n) - 6 ^ (3 ^ k) * pairH k n m := by
  have := pairH_mod k (6 * n) (6 * m) q h2
  rw [pairH_homog, pairH_one] at this
  rw [← dvd_neg, neg_sub]
  exact this

theorem pair_form_lower {q m : ℤ} (n : ℤ) (k : ℕ) (hq : q ∣ 6 * m - 1) :
    (q ∣ Tc^[k] (6 * n) - 1 ↔ q ∣ pairH k n m - m ^ (3 ^ k)) ∧
    (q ∣ Tc^[k] (6 * n) + 1 ↔ q ∣ pairH k n m + m ^ (3 ^ k)) := by
  obtain ⟨t, ht⟩ := hq
  have cop : IsCoprime q (6 ^ (3 ^ k)) := IsCoprime.pow_right ⟨-t, m, by linear_combination ht⟩
  have hc := pair_core (q := q) (m := m) n k ⟨t * (6 * m + 1), by linear_combination (6 * m + 1) * ht⟩
  have hp : q ∣ (6 * m) ^ (3 ^ k) - 1 := by
    have := sub_dvd_pow_sub_pow (6 * m) 1 (3 ^ k)
    rw [one_pow] at this
    exact (Dvd.intro t ht.symm).trans this
  constructor
  · have e : Tc^[k] (6 * n) - 1 = (Tc^[k] (6 * n) - 6 ^ (3 ^ k) * pairH k n m) + ((6 * m) ^ (3 ^ k) - 1)
        + 6 ^ (3 ^ k) * (pairH k n m - m ^ (3 ^ k)) := by rw [mul_pow]; ring
    rw [e, dvd_add_right (dvd_add hc hp), ]
    exact ⟨fun h => IsCoprime.dvd_of_dvd_mul_left cop h, fun h => h.mul_left _⟩
  · have e : Tc^[k] (6 * n) + 1 = (Tc^[k] (6 * n) - 6 ^ (3 ^ k) * pairH k n m) - ((6 * m) ^ (3 ^ k) - 1)
        + 6 ^ (3 ^ k) * (pairH k n m + m ^ (3 ^ k)) := by rw [mul_pow]; ring
    rw [e, dvd_add_right (dvd_sub hc hp), ]
    exact ⟨fun h => IsCoprime.dvd_of_dvd_mul_left cop h, fun h => h.mul_left _⟩

theorem pair_form_upper {q m : ℤ} (n : ℤ) (k : ℕ) (hq : q ∣ 6 * m + 1) :
    (q ∣ Tc^[k] (6 * n) + 1 ↔ q ∣ pairH k n m - m ^ (3 ^ k)) ∧
    (q ∣ Tc^[k] (6 * n) - 1 ↔ q ∣ pairH k n m + m ^ (3 ^ k)) := by
  obtain ⟨t, ht⟩ := hq
  have cop : IsCoprime q (6 ^ (3 ^ k)) := IsCoprime.pow_right ⟨t, -m, by linear_combination (-1 : ℤ) * ht⟩
  have hc := pair_core (q := q) (m := m) n k ⟨t * (6 * m - 1), by linear_combination (6 * m - 1) * ht⟩
  have hp : q ∣ (6 * m) ^ (3 ^ k) + 1 := by
    have := Odd.add_dvd_pow_add_pow (6 * m) 1 (Odd.pow (by decide : Odd 3) : Odd (3 ^ k))
    rw [one_pow] at this
    exact (Dvd.intro t ht.symm).trans this
  constructor
  · have e : Tc^[k] (6 * n) + 1 = (Tc^[k] (6 * n) - 6 ^ (3 ^ k) * pairH k n m) + ((6 * m) ^ (3 ^ k) + 1)
        + 6 ^ (3 ^ k) * (pairH k n m - m ^ (3 ^ k)) := by rw [mul_pow]; ring
    rw [e, dvd_add_right (dvd_add hc hp), ]
    exact ⟨fun h => IsCoprime.dvd_of_dvd_mul_left cop h, fun h => h.mul_left _⟩
  · have e : Tc^[k] (6 * n) - 1 = (Tc^[k] (6 * n) - 6 ^ (3 ^ k) * pairH k n m) - ((6 * m) ^ (3 ^ k) + 1)
        + 6 ^ (3 ^ k) * (pairH k n m + m ^ (3 ^ k)) := by rw [mul_pow]; ring
    rw [e, dvd_add_right (dvd_sub hc hp), ]
    exact ⟨fun h => IsCoprime.dvd_of_dvd_mul_left cop h, fun h => h.mul_left _⟩

theorem pair_both (n m : ℤ) (k : ℕ) :
    (6 * m - 1 ∣ Tc^[k] (6 * n) - 1 ∧ 6 * m + 1 ∣ Tc^[k] (6 * n) + 1) ↔
      (6 * m - 1 ∣ pairH k n m - m ^ (3 ^ k) ∧ 6 * m + 1 ∣ pairH k n m - m ^ (3 ^ k)) := by
  rw [(pair_form_lower n k (dvd_refl _)).1, (pair_form_upper n k (dvd_refl _)).1]

theorem triangle_one (n m : ℤ) :
    pairH 1 n m - m ^ (3 ^ 1) = pairH 1 m (n + m) + (n + m) ^ (3 ^ 1) ∧
    pairH 1 n m - m ^ (3 ^ 1) = -(pairH 1 (n + m) n + n ^ (3 ^ 1)) := by
  simp only [pairH, pow_zero, pow_one]
  constructor <;> ring

end LineS
