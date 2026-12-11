import LineSK87Cells

/-!
# Line S, K88: one congruence for the regime, and a covering set of a ray

* `aligned_iff` (S1): for `M = 6 * 3^k * w`, `w ≥ 1`, in the regime (`M + 1 < F_k^2`), some integer `X` has
  `(M^2 - 1) ∣ T^k(X) - M` exactly when `M - 1` and `M + 1` are both prime. One congruence with no prime in its
  statement; the `X` can be taken as `6n`, one base whose left leg holds `M - 1` and whose right leg holds `M + 1`.
* `ray_cover`: for `w ≡ 401 (mod 33215 = 5 * 7 * 13 * 73)`, at every scale `j` one of `5, 7, 13, 73` divides a member
  `6 * 3^j * w ∓ 1` of the ray of `w` (orders of 3: 4, 6, 3, 12; `3^12 ≡ 1 (mod 33215)`). The ray is blocked by
  construction.
-/

namespace LineS

theorem aligned_iff {k : ℕ} {w : ℤ} (hw : 1 ≤ w) (hs : 6 * 3 ^ k * w + 1 < (6 * 3 ^ k - 1) ^ 2) :
    (∃ X : ℤ, (6 * 3 ^ k * w) ^ 2 - 1 ∣ Tc^[k] X - 6 * 3 ^ k * w) ↔
      (Prime (6 * 3 ^ k * w - 1) ∧ Prime (6 * 3 ^ k * w + 1)) := by
  have hP : (1 : ℤ) ≤ 3 ^ k := by
    have : (0 : ℤ) < 3 ^ k := by positivity
    omega
  have hM : 6 ≤ 6 * 3 ^ k * w := by nlinarith
  have e : (6 * 3 ^ k * w) ^ 2 - 1 = (6 * 3 ^ k * w - 1) * (6 * 3 ^ k * w + 1) := by ring
  have huv : (3 * 3 ^ k * w) * (6 * 3 ^ k * w - 1) + (1 - 3 * 3 ^ k * w) * (6 * 3 ^ k * w + 1) = 1 := by ring
  have hn1e : ∀ X : ℤ, 6 * (X * 3 ^ k * w) - X = (6 * 3 ^ k * w - 1) * X := fun X => by ring
  have hn2e : ∀ X : ℤ, 6 * (-(X * 3 ^ k * w)) - X = (6 * 3 ^ k * w + 1) * (-X) := fun X => by ring
  have q2e : (1 : ℤ) + 6 * (3 ^ k * w) = 6 * 3 ^ k * w + 1 := by ring
  have q1e : (1 : ℤ) + 6 * -(3 ^ k * w) = -(6 * 3 ^ k * w - 1) := by ring
  generalize hMdef : 6 * 3 ^ k * w = M at hM e hs huv hn1e hn2e q2e q1e ⊢
  constructor
  · rintro ⟨X, hX⟩
    rw [e] at hX
    have h1 : M - 1 ∣ Tc^[k] X - 1 := by
      have d := dvd_trans (dvd_mul_right (M - 1) (M + 1)) hX
      have r : Tc^[k] X - 1 = (Tc^[k] X - M) + (M - 1) := by ring
      rw [r]
      exact dvd_add d (dvd_refl _)
    have h2 : M + 1 ∣ Tc^[k] X + 1 := by
      have d := dvd_trans (dvd_mul_left (M + 1) (M - 1)) hX
      have r : Tc^[k] X + 1 = (Tc^[k] X - M) + (M + 1) := by ring
      rw [r]
      exact dvd_add d (dvd_refl _)
    have l1 : M - 1 ∣ Tc^[k] (6 * (X * 3 ^ k * w)) - 1 := by
      have d := tc_iter_dvd_sub (M - 1) _ _ ⟨X, hn1e X⟩ k
      have r : Tc^[k] (6 * (X * 3 ^ k * w)) - 1 =
          (Tc^[k] (6 * (X * 3 ^ k * w)) - Tc^[k] X) + (Tc^[k] X - 1) := by ring
      rw [r]
      exact dvd_add d h1
    have l2 : M + 1 ∣ Tc^[k] (6 * (-(X * 3 ^ k * w))) + 1 := by
      have d := tc_iter_dvd_sub (M + 1) _ _ ⟨-X, hn2e X⟩ k
      have r : Tc^[k] (6 * (-(X * 3 ^ k * w))) + 1 =
          (Tc^[k] (6 * (-(X * 3 ^ k * w))) - Tc^[k] X) + (Tc^[k] X + 1) := by ring
      rw [r]
      exact dvd_add d h2
    refine ⟨regime_prime (Or.inl l1) ?_ ?_, regime_prime (Or.inr l2) ?_ ?_⟩
    · rw [abs_of_pos (by linarith)]; linarith
    · rw [abs_of_pos (by linarith)]; linarith
    · rw [abs_of_pos (by linarith)]; linarith
    · rw [abs_of_pos (by linarith)]; linarith
  · rintro ⟨p1, p2⟩
    have hy : (3 : ℤ) ^ k ∣ 3 ^ k * w := dvd_mul_right _ _
    have q2 : Prime (1 + 6 * (3 ^ k * w)) := by rw [q2e]; exact p2
    have q1 : Prime (1 + 6 * -(3 ^ k * w)) := by rw [q1e]; exact p1.neg
    obtain ⟨n2, hn2⟩ := deep_member q2 hy
    obtain ⟨n1, hn1⟩ := deep_member q1 (dvd_neg.mpr hy)
    rw [q2e] at hn2
    rw [q1e, neg_dvd] at hn1
    have a1 : M - 1 ∣ Tc^[k] (-(6 * n1)) - 1 := by
      rw [tc_iter_neg, show -Tc^[k] (6 * n1) - 1 = -(Tc^[k] (6 * n1) + 1) by ring]
      exact dvd_neg.mpr hn1
    obtain ⟨X, c1, c2⟩ := crt_free ⟨_, _, huv⟩ (-(6 * n1)) (6 * n2)
    refine ⟨X, ?_⟩
    have d1 : M - 1 ∣ Tc^[k] X - M := by
      have d := tc_iter_dvd_sub (M - 1) _ _ c1 k
      have r : Tc^[k] X - M = (Tc^[k] X - Tc^[k] (-(6 * n1))) + (Tc^[k] (-(6 * n1)) - 1) - (M - 1) := by ring
      rw [r]
      exact dvd_sub (dvd_add d a1) (dvd_refl _)
    have d2 : M + 1 ∣ Tc^[k] X - M := by
      have d := tc_iter_dvd_sub (M + 1) _ _ c2 k
      have r : Tc^[k] X - M = (Tc^[k] X - Tc^[k] (6 * n2)) + (Tc^[k] (6 * n2) + 1) - (M + 1) := by ring
      rw [r]
      exact dvd_sub (dvd_add d hn2) (dvd_refl _)
    rw [e]
    exact IsCoprime.mul_dvd ⟨_, _, huv⟩ d1 d2

theorem ray_cover {w : ℤ} (hw : w ≡ 401 [ZMOD 33215]) (j : ℕ) :
    (5 : ℤ) ∣ (6 * 3 ^ j * w) ^ 2 - 1 ∨ (7 : ℤ) ∣ (6 * 3 ^ j * w) ^ 2 - 1 ∨
      (13 : ℤ) ∣ (6 * 3 ^ j * w) ^ 2 - 1 ∨ (73 : ℤ) ∣ (6 * 3 ^ j * w) ^ 2 - 1 := by
  have h12 : (3 : ℤ) ^ 12 ≡ 1 [ZMOD 33215] := by unfold Int.ModEq; norm_num
  have hj : (3 : ℤ) ^ j ≡ 3 ^ (j % 12) [ZMOD 33215] := by
    have t := (h12.pow (j / 12)).mul_right (3 ^ (j % 12))
    rw [one_pow, one_mul, ← pow_mul, ← pow_add, Nat.div_add_mod] at t
    exact t
  have hM : (6 * 3 ^ j * w) ^ 2 - 1 ≡ (6 * 3 ^ (j % 12) * 401) ^ 2 - 1 [ZMOD 33215] :=
    (((hj.mul_left 6).mul hw).pow 2).sub_right 1
  have hd := hM.dvd
  have key : ∀ p : ℤ, p ∣ 33215 → p ∣ (6 * 3 ^ (j % 12) * 401) ^ 2 - 1 →
      p ∣ (6 * 3 ^ j * w) ^ 2 - 1 := by
    intro p hp hc
    have t := dvd_sub hc (hp.trans hd)
    rwa [sub_sub_cancel] at t
  have hr : j % 12 < 12 := Nat.mod_lt _ (by norm_num)
  generalize j % 12 = r at hr key
  interval_cases r
  · exact Or.inl (key 5 (by norm_num) (by norm_num))
  · exact Or.inr (Or.inl (key 7 (by norm_num) (by norm_num)))
  · exact Or.inl (key 5 (by norm_num) (by norm_num))
  · exact Or.inr (Or.inr (Or.inl (key 13 (by norm_num) (by norm_num))))
  · exact Or.inl (key 5 (by norm_num) (by norm_num))
  · exact Or.inr (Or.inr (Or.inr (key 73 (by norm_num) (by norm_num))))
  · exact Or.inl (key 5 (by norm_num) (by norm_num))
  · exact Or.inr (Or.inl (key 7 (by norm_num) (by norm_num)))
  · exact Or.inl (key 5 (by norm_num) (by norm_num))
  · exact Or.inr (Or.inr (Or.inl (key 13 (by norm_num) (by norm_num))))
  · exact Or.inl (key 5 (by norm_num) (by norm_num))
  · exact Or.inr (Or.inr (Or.inr (key 73 (by norm_num) (by norm_num))))


end LineS
