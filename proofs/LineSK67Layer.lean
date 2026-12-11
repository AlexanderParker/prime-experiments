import LineSK66One

/-!
# Line S, K67: the layer law; twin columns whose step row is fixed by the construction

Level value `Y_k = T^k X`, `X = 6n`; the leg rows `-N = 1 - 6m` and `N' = 1 + 6m` (`Y = 6m`). The tree is K66's
`creach`. A step row is the row a column is a step of.

* `leg_step_iff`, `leg_step_iff'`: the steps of a leg row are exactly the signed divisors of the other leg.
* `unit_row_dvd`, `unit_tree`, `top_tree`: a row dividing 1 is the unit row; the tree of the unit column is itself;
  a tree whose two top rows have only the unit row and themselves as row divisors is the top pair and the unit. Read
  for polynomial rows in `n` (the legs are irreducible polynomials), this says the construction-fixed rows of a level's
  tree are the two legs and the unit row.
* `row_size`, `row_above`, `twin_row_above`: a prime row `q >= 5` of level `k` has `3^(k+1) <= q + 1`; at every level
  with `3^(k+1) >= X + 4` every prime row of the level lies above `R = X + 2`, and a twin column one of whose rows is a
  prime row of the level has `|y| > n`. From that level on "above R" holds by construction for every twin column whose
  step row is a leg.
* `neighbor_tooth_R`, `neighbor_tooth_L`: for a split of a leg with row `ps` and cofactor `1 - 6t`, and `r` coprime to
  the cofactor, `r` divides the twin partner `ps - 2` iff `r` divides `(Y - 1) + 12t` (right leg) or `12t - (Y + 1)`
  (left leg): one tooth on the cofactor column.
* `tooth_period`: whether `d` divides `T^k(6n) - c` depends on `n` modulo `d` only. For a prime `q` the bases `n` at
  which `q` is a row of level `k` (`c = 1` or `-1`) are fixed residue classes modulo `q`: the teeth of the gear `q`.
-/

namespace LineS

theorem leg_step_iff {Y m : ℤ} (hY : Y = 6 * m) (z : ℤ) : (∃ k, cwalk [k] m z) ↔ (1 - 6 * z) ∣ Y + 1 := by
  rw [step_iff_dvd, show 1 + 6 * m = Y + 1 by rw [hY]; ring]

theorem leg_step_iff' {Y m : ℤ} (hY : Y = 6 * m) (z : ℤ) :
    (∃ k, cwalk [k] (-m) z) ↔ (1 - 6 * z) ∣ -(Y - 1) := by
  rw [step_iff_dvd, show 1 + 6 * -m = -(Y - 1) by rw [hY]; ring]

theorem unit_row_dvd {z : ℤ} (h : (1 - 6 * z) ∣ 1) : z = 0 := by
  rcases Int.isUnit_iff.mp (isUnit_of_dvd_one h) with e | e <;> omega

theorem unit_tree {y : ℤ} (h : creach 0 y) : y = 0 := by
  refine creach_least (fun y => y = 0) ?_ ?_ rfl h
  · rintro y rfl
    exact neg_zero
  · rintro y y' rfl hd
    exact unit_row_dvd (by simpa using hd)

theorem top_tree {m : ℤ} (hl : ∀ z, (1 - 6 * z) ∣ 1 - 6 * m → z = 0 ∨ z = m)
    (hr : ∀ z, (1 - 6 * z) ∣ 1 + 6 * m → z = 0 ∨ z = -m) {y : ℤ} (h : creach m y) :
    y = m ∨ y = -m ∨ y = 0 := by
  refine creach_least (fun y => y = m ∨ y = -m ∨ y = 0) ?_ ?_ (Or.inl rfl) h
  · intro y hy
    rcases hy with e | e | e
    · exact Or.inr (Or.inl (by rw [e]))
    · exact Or.inl (by rw [e, neg_neg])
    · exact Or.inr (Or.inr (by rw [e, neg_zero]))
  · intro y y' hy hd
    rcases hy with e | e | e
    · rw [e] at hd
      rcases hl y' hd with f | f
      · exact Or.inr (Or.inr f)
      · exact Or.inl f
    · rw [e, show (1 : ℤ) - 6 * -m = 1 + 6 * m by ring] at hd
      rcases hr y' hd with f | f
      · exact Or.inr (Or.inr f)
      · exact Or.inr (Or.inl f)
    · rw [e] at hd
      exact Or.inr (Or.inr (unit_row_dvd (by simpa using hd)))

theorem row_size (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) (X : ℤ) (k : ℕ)
    (h : (q : ℤ) ∣ Tc^[k] X - 1 ∨ (q : ℤ) ∣ Tc^[k] X + 1) : (3 : ℤ) ^ (k + 1) ≤ q + 1 := by
  rcases gate_depth q h5 X k h with d | d
  · have := Int.le_of_dvd (by omega) d
    linarith
  · have := Int.le_of_dvd (by omega) d
    linarith

theorem row_above (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) (X : ℤ) (k : ℕ)
    (h : (q : ℤ) ∣ Tc^[k] X - 1 ∨ (q : ℤ) ∣ Tc^[k] X + 1) (hw : X + 4 ≤ (3 : ℤ) ^ (k + 1)) : X + 2 < q := by
  have := row_size q h5 X k h
  linarith

theorem twin_row_above (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) (n y : ℤ) (k : ℕ)
    (hq : (q : ℤ) = 1 - 6 * y ∨ (q : ℤ) = -(1 - 6 * y) ∨ (q : ℤ) = 1 + 6 * y ∨ (q : ℤ) = -(1 + 6 * y))
    (h : (q : ℤ) ∣ Tc^[k] (6 * n) - 1 ∨ (q : ℤ) ∣ Tc^[k] (6 * n) + 1)
    (hw : 6 * n + 4 ≤ (3 : ℤ) ^ (k + 1)) : n < |y| := by
  have := row_above q h5 (6 * n) k h hw
  rcases abs_cases y with ⟨a, _⟩ | ⟨a, _⟩ <;> rw [a] <;> rcases hq with e | e | e | e <;> omega

theorem neighbor_tooth_R {Y ps t r : ℤ} (hu : Y + 1 = ps * (1 - 6 * t)) (hc : IsCoprime r (1 - 6 * t)) :
    r ∣ ps - 2 ↔ r ∣ (Y - 1) + 12 * t := by
  rw [← gate_cop_iff hc, mirror_offset' hu]

theorem neighbor_tooth_L {Y ps t r : ℤ} (hu : -(Y - 1) = ps * (1 - 6 * t)) (hc : IsCoprime r (1 - 6 * t)) :
    r ∣ ps - 2 ↔ r ∣ 12 * t - (Y + 1) := by
  rw [← gate_cop_iff hc, mirror_offset hu]

theorem tooth_period (d n n' c : ℤ) (h : d ∣ n - n') (k : ℕ) :
    d ∣ Tc^[k] (6 * n) - c ↔ d ∣ Tc^[k] (6 * n') - c := by
  have e := tc_iter_dvd_sub d (6 * n) (6 * n')
    (by rw [show 6 * n - 6 * n' = 6 * (n - n') by ring]; exact h.mul_left 6) k
  rw [show Tc^[k] (6 * n) - c = (Tc^[k] (6 * n) - Tc^[k] (6 * n')) + (Tc^[k] (6 * n') - c) by ring]
  exact dvd_add_right e

end LineS
