import LineSK73Tower

/-!
# Line S, K74: the level legs `T^k(6m) ∓ 1` of one base

* `six_tower`: `6 ∣ T^k(6m)`.
* `leg_common_three`: a common divisor of a leg of level `j` and a leg of level `k > j` divides `3`
  (after its level the gear is pinned at `∓2`, K65 `gate_later_N`, `gate_later_N'`).
* `legs_disjoint`: any common divisor of two different legs of one base is a unit: the legs of all levels and both
  sides are pairwise coprime. `gear_one_leg`: a natural `q ≥ 2` divides at most one leg of the whole tower.
* `lucV_grow`, `lucV_lt`: `V_j(x)` is strictly increasing in `j` for `x ≥ 3`.
* `image_not_twin`: for `a > 1` coprime to `6`, no leg `V_(3^k a)(6m) ± 1` of a Lucas image is prime (it is divided by
  the level-`k` leg, K60 `level_transfer`, and is larger). Only the tower points can be twin.
-/

namespace LineS

theorem six_tower (m : ℤ) (k : ℕ) : (6 : ℤ) ∣ Tc^[k] (6 * m) := by
  induction k with
  | zero => exact ⟨m, by simp⟩
  | succ k ih =>
    rw [Function.iterate_succ_apply']
    obtain ⟨w, hw⟩ := ih
    exact ⟨36 * w ^ 3 - 3 * w, by rw [hw]; unfold Tc; ring⟩

theorem leg_common_three {X r s s' : ℤ} {j k : ℕ} (hjk : j < k) (hs : s = 1 ∨ s = -1)
    (hs' : s' = 1 ∨ s' = -1) (h1 : r ∣ Tc^[j] X + s) (h2 : r ∣ Tc^[k] X + s') : r ∣ 3 := by
  obtain ⟨i, rfl⟩ : ∃ i, k = j + 1 + i := ⟨k - j - 1, by omega⟩
  rcases hs with rfl | rfl
  · have g := gate_later_N' r X j h1 i
    have d := dvd_sub h2 g
    rw [show Tc^[j + 1 + i] X + s' - (Tc^[j + 1 + i] X - 2) = s' + 2 by ring] at d
    rcases hs' with rfl | rfl
    · rw [show (1 : ℤ) + 2 = 3 by norm_num] at d; exact d
    · rw [show (-1 : ℤ) + 2 = 1 by norm_num] at d; exact d.trans (one_dvd 3)
  · have h1' : r ∣ Tc^[j] X - 1 := by rw [sub_eq_add_neg]; exact h1
    have g := gate_later_N r X j h1' i
    have d := dvd_sub g h2
    rw [show Tc^[j + 1 + i] X + 2 - (Tc^[j + 1 + i] X + s') = 2 - s' by ring] at d
    rcases hs' with rfl | rfl
    · rw [show (2 : ℤ) - 1 = 1 by norm_num] at d; exact d.trans (one_dvd 3)
    · rw [show (2 : ℤ) - -1 = 3 by norm_num] at d; exact d

theorem leg_unit {r s w c : ℤ} (hs : s = 1 ∨ s = -1) (h : r ∣ 6 * w + s) (hc : r ∣ c) (hc6 : c ∣ 6) :
    IsUnit r := by
  obtain ⟨e, he⟩ := hc6
  have d := dvd_sub h (dvd_mul_of_dvd_right (hc.mul_right e) w)
  rw [← he, show 6 * w + s - w * 6 = s by ring] at d
  rcases hs with rfl | rfl
  · exact isUnit_of_dvd_one d
  · exact isUnit_of_dvd_one (dvd_neg.mp d)

theorem legs_disjoint (m : ℤ) {r s s' : ℤ} {j k : ℕ} (hs : s = 1 ∨ s = -1) (hs' : s' = 1 ∨ s' = -1)
    (h1 : r ∣ Tc^[j] (6 * m) + s) (h2 : r ∣ Tc^[k] (6 * m) + s') : IsUnit r ∨ (j = k ∧ s = s') := by
  obtain ⟨w, hw⟩ := six_tower m j
  have h1w : r ∣ 6 * w + s := by rw [← hw]; exact h1
  rcases lt_trichotomy j k with hjk | rfl | hjk
  · exact Or.inl (leg_unit hs h1w (leg_common_three hjk hs hs' h1 h2) ⟨2, by norm_num⟩)
  · by_cases hss : s = s'
    · exact Or.inr ⟨rfl, hss⟩
    · left
      have d := dvd_sub h1 h2
      rw [show Tc^[j] (6 * m) + s - (Tc^[j] (6 * m) + s') = s - s' by ring] at d
      rcases hs with rfl | rfl <;> rcases hs' with rfl | rfl
      · exact absurd rfl hss
      · rw [show (1 : ℤ) - -1 = 2 by norm_num] at d
        exact leg_unit (Or.inl rfl) h1w d ⟨3, by norm_num⟩
      · rw [show (-1 : ℤ) - 1 = -2 by norm_num] at d
        exact leg_unit (Or.inr rfl) h1w (dvd_neg.mp d) ⟨3, by norm_num⟩
      · exact absurd rfl hss
  · exact Or.inl (leg_unit hs h1w (leg_common_three hjk hs' hs h2 h1) ⟨2, by norm_num⟩)

theorem gear_one_leg (m : ℤ) {q : ℕ} (hq : 2 ≤ q) {s s' : ℤ} {j k : ℕ} (hs : s = 1 ∨ s = -1)
    (hs' : s' = 1 ∨ s' = -1) (h1 : (q : ℤ) ∣ Tc^[j] (6 * m) + s) (h2 : (q : ℤ) ∣ Tc^[k] (6 * m) + s') :
    j = k ∧ s = s' := by
  rcases legs_disjoint m hs hs' h1 h2 with h | h
  · rcases Int.isUnit_iff.mp h with h | h <;> omega
  · exact h

theorem lucV_step (x : ℤ) (m : ℕ) : lucV x (m + 2) = x * lucV x (m + 1) - lucV x m := by
  rw [lucV]

theorem lucV_grow (x : ℤ) (hx : 3 ≤ x) (j : ℕ) : 1 ≤ lucV x j ∧ lucV x j + 1 ≤ lucV x (j + 1) := by
  induction j with
  | zero =>
    constructor <;> simp [lucV]
    omega
  | succ j ih =>
    obtain ⟨h1, h2⟩ := ih
    refine ⟨by omega, ?_⟩
    rw [show j + 1 + 1 = j + 2 by ring, lucV_step]
    nlinarith [mul_nonneg (sub_nonneg.mpr hx) (by omega : (0 : ℤ) ≤ lucV x (j + 1))]

theorem lucV_lt (x : ℤ) (hx : 3 ≤ x) {i j : ℕ} (hij : i < j) : lucV x i < lucV x j := by
  induction j with
  | zero => omega
  | succ j ih =>
    have := (lucV_grow x hx j).2
    rcases Nat.lt_succ_iff_lt_or_eq.mp hij with h | h
    · linarith [ih h]
    · subst h; linarith

theorem image_not_twin {m : ℤ} (hm : 1 ≤ m) (k a : ℕ) (ha : a % 6 = 1 ∨ a % 6 = 5) (ha1 : 1 < a)
    {s : ℤ} (hs : s = 1 ∨ s = -1) : ¬ Prime (lucV (6 * m) (3 ^ k * a) + s) := by
  intro hp
  have e : Tc^[k] (lucV (6 * m) a) = lucV (6 * m) (3 ^ k * a) := by
    rw [level_lucas, lucV_comp]
  have hd : Tc^[k] (6 * m) + s ∣ lucV (6 * m) (3 ^ k * a) + s := by
    rw [← e]
    rcases hs with rfl | rfl
    · exact (level_transfer (6 * m) a k ha).2
    · have := (level_transfer (6 * m) a k ha).1
      rw [← sub_eq_add_neg, ← sub_eq_add_neg]
      exact this
  have hx : (3 : ℤ) ≤ 6 * m := by omega
  have hk1 : 1 ≤ 3 ^ k := Nat.one_le_pow _ _ (by norm_num)
  have hlt : 3 ^ k < 3 ^ k * a := by nlinarith
  have v1 : lucV (6 * m) (3 ^ k) < lucV (6 * m) (3 ^ k * a) := lucV_lt _ hx hlt
  have v0 : 6 * m ≤ lucV (6 * m) (3 ^ k) := by
    rcases Nat.lt_or_ge 1 (3 ^ k) with h | h
    · have := lucV_lt _ hx h
      have e1 : lucV (6 * m) 1 = 6 * m := by simp [lucV]
      rw [e1] at this
      linarith
    · rw [show 3 ^ k = 1 by omega]
      exact le_of_eq rfl
  rw [level_lucas] at hd
  have hpn := Int.prime_iff_natAbs_prime.mp hp
  have hdn := Int.natAbs_dvd_natAbs.mpr hd
  rcases hpn.eq_one_or_self_of_dvd _ hdn with h | h
  · rcases hs with rfl | rfl <;> omega
  · rcases hs with rfl | rfl <;> omega

end LineS
