import LineSK104Reach

/-!
# Line S, session 144: deep twin columns in the full reach tree of one base

`deepSink n k`: the full reach tree of the leg column of level `k` (every column `y` with `creach m y`,
`T^k(6n) = 6m`) holds a twin column of level `≥ k` (`3^k ∣ y`). `deepFree n`: `deepSink n k` at unboundedly
many `k`.
- `deep_high`: `deepFree n → highSink n`. A twin column of level `≥ k` is nonzero and divisible by `3^k`, so its
  size is at least `3^k`, and `3^k` exceeds every bound for `k` large.
- `level_deep`: `levelFree n → deepFree n`. A twin row of the legs at level `k` has level `≥ k`
  (`int_row_column`, K83) and lies in the leg tree (`leg_rows_reach`, K66).
-/

namespace LineS

/-- The full reach tree of the level-`k` leg column of `n` holds a twin column of level `≥ k`. -/
def deepSink (n : ℤ) (k : ℕ) : Prop :=
  ∃ m, Tc^[k] (6 * n) = 6 * m ∧ ∃ y, sinkCol y ∧ creach m y ∧ (3 : ℤ) ^ k ∣ y

/-- Deep twin columns at unboundedly many levels of one base. -/
def deepFree (n : ℤ) : Prop := ∀ K : ℕ, ∃ k : ℕ, K ≤ k ∧ deepSink n k

theorem deep_size {k : ℕ} {y : ℤ} (hy : y ≠ 0) (hd : (3 : ℤ) ^ k ∣ y) : (3 : ℤ) ^ k ≤ |y| :=
  Int.le_of_dvd (abs_pos.mpr hy) ((dvd_abs _ _).mpr hd)

theorem deep_high {n : ℤ} (h : deepFree n) : highSink n := by
  intro N
  obtain ⟨k, hK, m, hm, y, hy, hr, hd⟩ := h N.toNat
  have hsize : (3 : ℤ) ^ k ≤ |y| := deep_size hy.1 hd
  have hN : N < (3 : ℤ) ^ k := by
    have a := nat_lt_three_pow N.toNat
    have b : (3 : ℤ) ^ N.toNat ≤ 3 ^ k := pow_le_pow_right₀ (by norm_num) hK
    have c : N ≤ (N.toNat : ℤ) := Int.self_le_toNat N
    linarith
  exact ⟨k, m, hm, y, hy, hr, by linarith⟩

theorem level_deep {n : ℤ} (h : levelFree n) : deepFree n := by
  intro K
  obtain ⟨k, hK, -, y, h1, h2, hd⟩ := h K
  obtain ⟨m, hm⟩ := level_six (dvd_mul_right 6 n) k
  have h3 : (3 : ℤ) ^ k ∣ y := int_row_column h1 hd
  have hy : y ≠ 0 := by
    rintro rfl
    exact h1.not_isUnit (by norm_num)
  refine ⟨k, hK, m, hm, y, ⟨hy, h1, h2⟩, ?_, h3⟩
  rw [hm] at hd
  refine (leg_rows_reach (Y := 6 * m) (m := m) (z := y) rfl ?_).1
  rcases hd with hd | hd
  · right; exact (dvd_neg).2 hd
  · left; exact hd

end LineS
