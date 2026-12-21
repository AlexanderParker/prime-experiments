import LineSK110Tooth

/-!
# Line S, K111: the towers against the band (session 168)

The band analog of K89 `window_tower`. With F_j = 6 * 3^j - 1:
- `band_tower`: for X in 3Z with X >= 3 and j >= 1, the tower column T^j(X) lies below F_j^3 exactly when
  j = 1 and X <= 15, or j = 2 and X = 3. So the T-tower, which supplies both depths at level j (`tower_deep`), has no
  column in the band of its level from j = 3 on.
- `band_twist`: the same for the twisted tower S(x) = 3x^3 - 3x (S3T, written): for m >= 2 and j >= 1,
  S^j(m) + 1 < F_j^3 exactly when j = 1 and m <= 11, or j = 2 and m = 2.
- The mechanism in both: from the third step on, the tower value is at least 216 * 27^j = (6 * 3^j)^3, because one
  step multiplies a value of at least 6 by at least 27 (`tc_27`, `sc_27`), while the floor's cube grows by 27 per level.
-/

namespace LineS

theorem tc_27 {y : ℤ} (h : 6 ≤ y) : 27 * y ≤ Tc y := by
  have h1 : 36 ≤ y ^ 2 := by nlinarith
  have h2 : 0 ≤ y * (y ^ 2 - 30) := mul_nonneg (by linarith) (by linarith)
  have e : Tc y - 27 * y = y * (y ^ 2 - 30) := by unfold Tc; ring
  linarith

theorem tower_cube {X : ℤ} (hX : 3 ≤ X) (k : ℕ) : 216 * 27 ^ (k + 3) ≤ Tc^[k + 3] X := by
  induction k with
  | zero =>
    show (216 : ℤ) * 27 ^ (0 + 3) ≤ Tc (Tc (Tc X))
    have h1 : 18 ≤ Tc X := by have := cube_ge (le_refl 3) hX; norm_num at this; linarith
    have h2 : 5778 ≤ Tc (Tc X) := by have := cube_ge (by norm_num) h1; norm_num at this; linarith
    have h3 := cube_ge (by norm_num : (3 : ℤ) ≤ 5778) h2
    norm_num at h3 ⊢
    linarith
  | succ k ih =>
    rw [show k + 1 + 3 = (k + 3) + 1 by omega, Function.iterate_succ_apply']
    have hP : (1 : ℤ) ≤ 27 ^ (k + 3) := by
      have : (0 : ℤ) < 27 ^ (k + 3) := by positivity
      omega
    have h6 : 6 ≤ Tc^[k + 3] X := by linarith
    have h27 := tc_27 h6
    rw [pow_succ]
    linarith

theorem cube_floor_lt (j : ℕ) : (6 * (3 : ℤ) ^ j - 1) ^ 3 < 216 * 27 ^ j := by
  have e : (27 : ℤ) ^ j = (3 ^ j) ^ 3 := by
    rw [show (27 : ℤ) = 3 ^ 3 by norm_num, ← pow_mul, ← pow_mul, mul_comm]
  rw [e]
  have hP : (1 : ℤ) ≤ 3 ^ j := by
    have : (0 : ℤ) < 3 ^ j := by positivity
    omega
  generalize (3 : ℤ) ^ j = t at hP ⊢
  nlinarith [mul_pos (by linarith : (0 : ℤ) < t) (by linarith : (0 : ℤ) < t)]

/-- The band analog of `window_tower`: the T-tower column of level j lies below F_j^3 only at j = 1 (X <= 15)
and at j = 2 (X = 3). -/
theorem band_tower {X : ℤ} (hX3 : 3 ∣ X) (hX : 3 ≤ X) {j : ℕ} (hj : 1 ≤ j) :
    Tc^[j] X + 1 < (6 * 3 ^ j - 1) ^ 3 ↔ (j = 1 ∧ X ≤ 15) ∨ (j = 2 ∧ X = 3) := by
  rcases Nat.lt_or_ge j 3 with hj3 | hj3
  · rcases (by omega : j = 1 ∨ j = 2) with rfl | rfl
    · rw [Function.iterate_one]
      constructor
      · intro h
        left
        refine ⟨rfl, ?_⟩
        by_contra hc
        have h18 : (18 : ℤ) ≤ X := by omega
        have := cube_ge (by norm_num) h18
        norm_num at h this
        linarith
      · rintro (⟨-, h⟩ | ⟨h, -⟩)
        · interval_cases X <;> norm_num [Tc]
        · omega
    · constructor
      · intro h
        right
        refine ⟨rfl, ?_⟩
        by_contra hc
        have h6 : (6 : ℤ) ≤ X := by omega
        have h1 : (198 : ℤ) ≤ Tc X := by have := cube_ge (by norm_num) h6; norm_num at this; linarith
        have h2 := cube_ge (by norm_num) h1
        have e : Tc^[2] X = Tc (Tc X) := rfl
        rw [e] at h
        norm_num at h h2
        linarith
      · rintro (⟨h, -⟩ | ⟨-, rfl⟩)
        · omega
        · show Tc (Tc 3) + 1 < (6 * 3 ^ 2 - 1) ^ 3
          norm_num [Tc]
  · obtain ⟨k, rfl⟩ : ∃ k, j = k + 3 := ⟨j - 3, by omega⟩
    have hb := tower_cube hX k
    have hc := cube_floor_lt (k + 3)
    constructor
    · intro h
      exfalso
      linarith
    · rintro (⟨h, -⟩ | ⟨h, -⟩) <;> omega

/-- The twisted tower map of S151 (S3T): S(x) = 3x^3 - 3x = T(sqrt3 x)/sqrt3. -/
def Sc (x : ℤ) : ℤ := 3 * x ^ 3 - 3 * x

theorem sc_ge {x c : ℤ} (h2 : 2 ≤ c) (h : c ≤ x) : 3 * c ^ 3 - 3 * c ≤ Sc x := by
  unfold Sc
  have h1 : c ^ 2 ≤ x ^ 2 := by nlinarith
  have h3 : c * (c ^ 2 - 1) ≤ x * (x ^ 2 - 1) :=
    mul_le_mul h (by linarith) (by nlinarith) (by linarith)
  nlinarith

theorem sc_27 {y : ℤ} (h : 4 ≤ y) : 27 * y ≤ Sc y := by
  have h1 : 16 ≤ y ^ 2 := by nlinarith
  have h2 : 0 ≤ y * (y ^ 2 - 10) := mul_nonneg (by linarith) (by linarith)
  have e : Sc y - 27 * y = 3 * (y * (y ^ 2 - 10)) := by unfold Sc; ring
  linarith

theorem twist_cube {m : ℤ} (hm : 2 ≤ m) (k : ℕ) : 216 * 27 ^ (k + 3) ≤ Sc^[k + 3] m := by
  induction k with
  | zero =>
    show (216 : ℤ) * 27 ^ (0 + 3) ≤ Sc (Sc (Sc m))
    have h1 : 18 ≤ Sc m := by have := sc_ge (le_refl 2) hm; norm_num at this; linarith
    have h2 : 17442 ≤ Sc (Sc m) := by have := sc_ge (by norm_num) h1; norm_num at this; linarith
    have h3 := sc_ge (by norm_num : (2 : ℤ) ≤ 17442) h2
    norm_num at h3 ⊢
    linarith
  | succ k ih =>
    rw [show k + 1 + 3 = (k + 3) + 1 by omega, Function.iterate_succ_apply']
    have hP : (1 : ℤ) ≤ 27 ^ (k + 3) := by
      have : (0 : ℤ) < 27 ^ (k + 3) := by positivity
      omega
    have h4 : 4 ≤ Sc^[k + 3] m := by linarith
    have h27 := sc_27 h4
    rw [pow_succ]
    linarith

/-- The band analog of `window_tower` for the twisted tower. -/
theorem band_twist {m : ℤ} (hm : 2 ≤ m) {j : ℕ} (hj : 1 ≤ j) :
    Sc^[j] m + 1 < (6 * 3 ^ j - 1) ^ 3 ↔ (j = 1 ∧ m ≤ 11) ∨ (j = 2 ∧ m = 2) := by
  rcases Nat.lt_or_ge j 3 with hj3 | hj3
  · rcases (by omega : j = 1 ∨ j = 2) with rfl | rfl
    · rw [Function.iterate_one]
      constructor
      · intro h
        left
        refine ⟨rfl, ?_⟩
        by_contra hc
        have h12 : (12 : ℤ) ≤ m := by omega
        have := sc_ge (by norm_num) h12
        norm_num at h this
        linarith
      · rintro (⟨-, h⟩ | ⟨h, -⟩)
        · interval_cases m <;> norm_num [Sc]
        · omega
    · constructor
      · intro h
        right
        refine ⟨rfl, ?_⟩
        by_contra hc
        have h3 : (3 : ℤ) ≤ m := by omega
        have h1 : (72 : ℤ) ≤ Sc m := by have := sc_ge (by norm_num) h3; norm_num at this; linarith
        have h2 := sc_ge (by norm_num) h1
        have e : Sc^[2] m = Sc (Sc m) := rfl
        rw [e] at h
        norm_num at h h2
        linarith
      · rintro (⟨h, -⟩ | ⟨-, rfl⟩)
        · omega
        · show Sc (Sc 2) + 1 < (6 * 3 ^ 2 - 1) ^ 3
          norm_num [Sc]
  · obtain ⟨k, rfl⟩ : ∃ k, j = k + 3 := ⟨j - 3, by omega⟩
    have hb := twist_cube hm k
    have hc := cube_floor_lt (k + 3)
    constructor
    · intro h
      exfalso
      linarith
    · rintro (⟨h, -⟩ | ⟨h, -⟩) <;> omega

end LineS
