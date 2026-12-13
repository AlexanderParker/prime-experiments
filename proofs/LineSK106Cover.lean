import LineSK105Deep

/-!
# Line S, session 145: the covering bound of the full reach tree

`coverTo m c`: the reach tree of column `m` holds every column of size below `c`. The covering bound
`B_k(n)` of the record is the largest such `c` for the leg column of level `k` (the least size of a column the
tree misses).
- `cover_tooth`: the tooth form of a step. A column `z` is in the tree as soon as a column `x` of the tree has a
  member divisible by the member `1 - 6z` (`step_iff_dvd`, `creach_step`, `creach_div`, K66). Read backwards: a
  column outside the tree keeps every column on its teeth outside the tree.
- `miss_factor`: under covering to `c`, every proper factor `1 - 6z` of a member of a column of size `≤ c` is a
  member of a column of the tree. So a column at the covering bound is missed with every proper factor of its members
  inside the tree.
- `cover_link`: a column of any tree of size below the cover of a second tree is in the second tree.
- `cover_deep`, `cover_free`: a twin column of level `≥ k` below the cover of the level-`k` leg tree gives
  `deepSink n k`; at unboundedly many `k` it gives `deepFree n`.
-/

namespace LineS

/-- The reach tree of column `m` holds every column of size below `c`. -/
def coverTo (m c : ℤ) : Prop := ∀ y : ℤ, |y| < c → creach m y

theorem cover_tooth {m x z : ℤ} (hx : creach m x)
    (h : (1 - 6 * z) ∣ 1 + 6 * x ∨ (1 - 6 * z) ∣ 1 - 6 * x) : creach m z := by
  rcases h with h | h
  · exact creach_trans hx (creach_step h)
  · exact creach_trans hx (creach_div h)

theorem miss_factor {m c b z j : ℤ} (hc : coverTo m c) (hb : |b| ≤ c)
    (he : 1 - 6 * b = (1 - 6 * z) * (1 - 6 * j)) (hj : j ≠ 0) : creach m z := by
  apply hc
  have h5 : (5 : ℤ) ≤ |1 - 6 * j| := by
    rcases lt_or_gt_of_ne hj with h | h
    · rw [abs_of_pos (by omega : (0 : ℤ) < 1 - 6 * j)]; omega
    · rw [abs_of_neg (by omega : 1 - 6 * j < 0)]; omega
  have hmul : |1 - 6 * b| = |1 - 6 * z| * |1 - 6 * j| := by rw [he, abs_mul]
  have key : 5 * |1 - 6 * z| ≤ |1 - 6 * b| := by
    rw [hmul]
    nlinarith [mul_nonneg (abs_nonneg (1 - 6 * z)) (sub_nonneg.mpr h5)]
  rcases le_or_gt z 0 with hz | hz
  · rw [abs_of_pos (show (0 : ℤ) < 1 - 6 * z by omega)] at key
    rw [abs_of_nonpos hz]
    rcases le_or_gt b 0 with hb' | hb'
    · rw [abs_of_pos (show (0 : ℤ) < 1 - 6 * b by omega)] at key
      rw [abs_of_nonpos hb'] at hb
      omega
    · rw [abs_of_neg (show 1 - 6 * b < 0 by omega)] at key
      rw [abs_of_pos hb'] at hb
      omega
  · rw [abs_of_neg (show 1 - 6 * z < 0 by omega)] at key
    rw [abs_of_pos hz]
    rcases le_or_gt b 0 with hb' | hb'
    · rw [abs_of_pos (show (0 : ℤ) < 1 - 6 * b by omega)] at key
      rw [abs_of_nonpos hb'] at hb
      omega
    · rw [abs_of_neg (show 1 - 6 * b < 0 by omega)] at key
      rw [abs_of_pos hb'] at hb
      omega

theorem cover_link {m m' c y : ℤ} (hc : coverTo m' c) (_ : creach m y) (hs : |y| < c) : creach m' y :=
  hc y hs

theorem cover_deep {n m c y : ℤ} {k : ℕ} (hm : Tc^[k] (6 * n) = 6 * m) (hc : coverTo m c)
    (hy : sinkCol y) (hd : (3 : ℤ) ^ k ∣ y) (hs : |y| < c) : deepSink n k :=
  ⟨m, hm, y, hy, hc y hs, hd⟩

theorem cover_free {n : ℤ}
    (h : ∀ K : ℕ, ∃ k : ℕ, K ≤ k ∧ ∃ m c, Tc^[k] (6 * n) = 6 * m ∧ coverTo m c ∧
      ∃ y, sinkCol y ∧ (3 : ℤ) ^ k ∣ y ∧ |y| < c) : deepFree n := by
  intro K
  obtain ⟨k, hK, m, c, hm, hc, y, hy, hd, hs⟩ := h K
  exact ⟨k, hK, cover_deep hm hc hy hd hs⟩

end LineS
