import LineSK74Legs

/-!
# Line S, K75: the equivalence chain, and the column and pins of a row's mirror slot

A row of level `k` is a prime dividing a leg `T^k(6n) ∓ 1`. Its signed value is `q* = 1 - 6y` (column `y`); its
mirror slot is `2 - q* = 1 + 6y`; the column `y` holds the pair `6|y| ∓ 1`.

* `rowTwinAbove`, `mirrorPrime`, `treeTwin` and `chain_ab`, `chain_bd`, `chain_cd`: for every integer `n`, a row of
  some level `k ≥ 1` that is a twin member above `R = 6n + 2`, a successor edge (K68 `succEdge`), a twin column above
  `n` one step from a leg column of the level-`k` tree, and a signed row with prime mirror slot above `R` are the same
  statement. `twin_column`: `twinBase |y| ↔ Prime (1 - 6y) ∧ Prime (1 + 6y)`.
* `row_column`, `row_column_y`, `mirror_slot_class`: the signed row of level `k` is `1` mod `3^(k+1)`, so its column
  is a multiple of `3^k` and both slots of the column are `1` mod `2 * 3^(k+1)`. `edge_three`: an edge through a row of
  level `k` lands on `n'` with `3^k ∣ n'`.
* `mirror_pin_L`, `mirror_pin_R`: a divisor `d` of `Y - δ` coprime to the cofactor `1 - 6t` divides the mirror slot
  iff it divides `12t - (δ + 1)` (minus leg) or `(δ - 1) + 12t` (plus leg).
-/

namespace LineS

/-- (a) Some row of some level `k ≥ 1` of `n` is a member of a twin pair, the row above `R = 6n + 2`. -/
def rowTwinAbove (n : ℤ) : Prop :=
  ∃ k : ℕ, 1 ≤ k ∧ ∃ q n' : ℤ, (q = 6 * n' - 1 ∨ q = 6 * n' + 1) ∧ twinBase n' ∧ 6 * n + 2 < q ∧
    (q ∣ Tc^[k] (6 * n) - 1 ∨ q ∣ Tc^[k] (6 * n) + 1)

/-- (d) Some signed row `1 - 6y` of some level `k ≥ 1` has prime mirror slot `1 + 6y`, the pair above `R`. -/
def mirrorPrime (n : ℤ) : Prop :=
  ∃ k : ℕ, 1 ≤ k ∧ ∃ y : ℤ, Prime (1 - 6 * y) ∧ Prime (1 + 6 * y) ∧ n < |y| ∧
    ((1 - 6 * y) ∣ Tc^[k] (6 * n) - 1 ∨ (1 - 6 * y) ∣ Tc^[k] (6 * n) + 1)

/-- (c) The tree of the level-`k` column `m` holds a twin column `y` above `n`, one step from a leg column. -/
def treeTwin (n : ℤ) : Prop :=
  ∃ k : ℕ, 1 ≤ k ∧ ∃ m : ℤ, Tc^[k] (6 * n) = 6 * m ∧ ∃ y : ℤ, n < |y| ∧ twinBase |y| ∧
    ((∃ j, cwalk [j] m y) ∨ (∃ j, cwalk [j] (-m) y))

theorem prime_neg_iff' (p : ℤ) : Prime (-p) ↔ Prime p :=
  ⟨fun h => by simpa using h.neg, fun h => h.neg⟩

theorem twin_column (y : ℤ) : twinBase |y| ↔ Prime (1 - 6 * y) ∧ Prime (1 + 6 * y) := by
  unfold twinBase
  rcases le_or_gt 0 y with hy | hy
  · rw [abs_of_nonneg hy, show (1 : ℤ) - 6 * y = -(6 * y - 1) by ring, prime_neg_iff',
      show (1 : ℤ) + 6 * y = 6 * y + 1 by ring]
  · rw [abs_of_neg hy, show (1 : ℤ) + 6 * y = -(6 * -y - 1) by ring, prime_neg_iff',
      show (1 : ℤ) - 6 * y = 6 * -y + 1 by ring]
    exact And.comm

theorem chain_ab (n : ℤ) : rowTwinAbove n ↔ ∃ n', succEdge n n' := by
  constructor
  · rintro ⟨k, hk, q, n', hq, ht, hR, hd⟩
    exact ⟨n', by rcases hq with rfl | rfl <;> omega, ht, k, hk, q, hq, hd⟩
  · rintro ⟨n', hlt, ht, k, hk, q, hq, hd⟩
    exact ⟨k, hk, q, n', hq, ht, by rcases hq with rfl | rfl <;> omega, hd⟩

theorem chain_bd (n : ℤ) : (∃ n', succEdge n n') ↔ mirrorPrime n := by
  constructor
  · rintro ⟨n', hlt, ⟨p1, p2⟩, k, hk, q, hq, hd⟩
    rcases hq with rfl | rfl
    · refine ⟨k, hk, n', ?_, ?_, lt_of_lt_of_le hlt (le_abs_self n'), ?_⟩
      · rw [show (1 : ℤ) - 6 * n' = -(6 * n' - 1) by ring]; exact p1.neg
      · rw [show (1 : ℤ) + 6 * n' = 6 * n' + 1 by ring]; exact p2
      · rw [show (1 : ℤ) - 6 * n' = -(6 * n' - 1) by ring]; simpa only [neg_dvd] using hd
    · refine ⟨k, hk, -n', ?_, ?_, by rw [abs_neg]; exact lt_of_lt_of_le hlt (le_abs_self n'), ?_⟩
      · rw [show (1 : ℤ) - 6 * -n' = 6 * n' + 1 by ring]; exact p2
      · rw [show (1 : ℤ) + 6 * -n' = -(6 * n' - 1) by ring]; exact p1.neg
      · rw [show (1 : ℤ) - 6 * -n' = 6 * n' + 1 by ring]; exact hd
  · rintro ⟨k, hk, y, p1, p2, hlt, hd⟩
    refine ⟨|y|, hlt, (twin_column y).mpr ⟨p1, p2⟩, k, hk, ?_⟩
    rcases le_or_gt 0 y with hy | hy
    · refine ⟨6 * |y| - 1, Or.inl rfl, ?_⟩
      rw [abs_of_nonneg hy, show 6 * y - 1 = -(1 - 6 * y) by ring]
      simpa only [neg_dvd] using hd
    · refine ⟨6 * |y| + 1, Or.inr rfl, ?_⟩
      rw [abs_of_neg hy, show 6 * -y + 1 = 1 - 6 * y by ring]
      exact hd

theorem chain_cd (n : ℤ) : treeTwin n ↔ mirrorPrime n := by
  constructor
  · rintro ⟨k, hk, m, hm, y, hlt, ht, hw⟩
    obtain ⟨p1, p2⟩ := (twin_column y).mp ht
    refine ⟨k, hk, y, p1, p2, hlt, ?_⟩
    rcases hw with hw | hw
    · exact Or.inr ((leg_step_iff hm y).mp hw)
    · exact Or.inl (dvd_neg.mp ((leg_step_iff' hm y).mp hw))
  · rintro ⟨k, hk, y, p1, p2, hlt, hd⟩
    obtain ⟨m6, hm6⟩ := six_tower n k
    obtain ⟨m, hm⟩ : ∃ m, Tc^[k] (6 * n) = 6 * m := ⟨m6, hm6⟩
    refine ⟨k, hk, m, hm, y, hlt, (twin_column y).mpr ⟨p1, p2⟩, ?_⟩
    rcases hd with hd | hd
    · exact Or.inr ((leg_step_iff' hm y).mpr (dvd_neg.mpr hd))
    · exact Or.inl ((leg_step_iff hm y).mpr hd)

theorem row_column (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) (X : ℤ) (k : ℕ) (y : ℤ)
    (hq : (q : ℤ) = 1 - 6 * y ∨ (q : ℤ) = -(1 - 6 * y))
    (h : (q : ℤ) ∣ Tc^[k] X - 1 ∨ (q : ℤ) ∣ Tc^[k] X + 1) : (3 : ℤ) ^ (k + 1) ∣ 6 * y := by
  have h3 : (3 : ℤ) ∣ 3 ^ (k + 1) := dvd_pow_self 3 (Nat.succ_ne_zero k)
  rcases gate_depth q h5 X k h with d | d <;> rcases hq with e | e
  · rw [e, show 1 - 6 * y - 1 = -(6 * y) by ring] at d
    exact dvd_neg.mp d
  · rw [e] at d
    have := h3.trans d
    omega
  · rw [e] at d
    have := h3.trans d
    omega
  · rw [e, show -(1 - 6 * y) + 1 = 6 * y by ring] at d
    exact d

theorem row_column_y (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) (X : ℤ) (k : ℕ) (y : ℤ)
    (hq : (q : ℤ) = 1 - 6 * y ∨ (q : ℤ) = -(1 - 6 * y))
    (h : (q : ℤ) ∣ Tc^[k] X - 1 ∨ (q : ℤ) ∣ Tc^[k] X + 1) : (3 : ℤ) ^ k ∣ y := by
  have d := row_column q h5 X k y hq h
  rw [pow_succ, show 6 * y = 2 * y * 3 by ring] at d
  have d2 := (mul_dvd_mul_iff_right (by norm_num : (3 : ℤ) ≠ 0)).mp d
  have hc : IsCoprime ((3 : ℤ) ^ k) 2 := IsCoprime.pow_left ⟨1, -1, by norm_num⟩
  exact hc.dvd_of_dvd_mul_left d2

theorem mirror_slot_class (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) (X : ℤ) (k : ℕ) (y : ℤ)
    (hq : (q : ℤ) = 1 - 6 * y ∨ (q : ℤ) = -(1 - 6 * y))
    (h : (q : ℤ) ∣ Tc^[k] X - 1 ∨ (q : ℤ) ∣ Tc^[k] X + 1) :
    2 * (3 : ℤ) ^ (k + 1) ∣ (1 + 6 * y) - 1 ∧ 2 * (3 : ℤ) ^ (k + 1) ∣ (1 - 6 * y) - 1 := by
  obtain ⟨w, hw⟩ := row_column_y q h5 X k y hq h
  exact ⟨⟨w, by rw [hw]; ring⟩, ⟨-w, by rw [hw]; ring⟩⟩

theorem edge_three (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) {n' ε : ℤ} (hε : ε = 1 ∨ ε = -1)
    (hq : (q : ℤ) = 6 * n' + ε) (X : ℤ) (k : ℕ)
    (h : (q : ℤ) ∣ Tc^[k] X - 1 ∨ (q : ℤ) ∣ Tc^[k] X + 1) : (3 : ℤ) ^ k ∣ n' := by
  rcases hε with rfl | rfl
  · exact dvd_neg.mp (row_column_y q h5 X k (-n') (Or.inl (by rw [hq]; ring)) h)
  · exact row_column_y q h5 X k n' (Or.inr (by rw [hq]; ring)) h

theorem mirror_pin_L {Y ps t d δ : ℤ} (hu : -(Y - 1) = ps * (1 - 6 * t)) (hc : IsCoprime d (1 - 6 * t))
    (hd : d ∣ Y - δ) : d ∣ ps - 2 ↔ d ∣ 12 * t - (δ + 1) := by
  rw [neighbor_tooth_L hu hc]
  constructor
  · intro h
    have := dvd_add h hd
    rwa [show 12 * t - (Y + 1) + (Y - δ) = 12 * t - (δ + 1) by ring] at this
  · intro h
    have := dvd_sub h hd
    rwa [show 12 * t - (δ + 1) - (Y - δ) = 12 * t - (Y + 1) by ring] at this

theorem mirror_pin_R {Y ps t d δ : ℤ} (hu : Y + 1 = ps * (1 - 6 * t)) (hc : IsCoprime d (1 - 6 * t))
    (hd : d ∣ Y - δ) : d ∣ ps - 2 ↔ d ∣ (δ - 1) + 12 * t := by
  rw [neighbor_tooth_R hu hc]
  constructor
  · intro h
    have := dvd_sub h hd
    rwa [show Y - 1 + 12 * t - (Y - δ) = δ - 1 + 12 * t by ring] at this
  · intro h
    have := dvd_add h hd
    rwa [show δ - 1 + 12 * t + (Y - δ) = Y - 1 + 12 * t by ring] at this

end LineS
