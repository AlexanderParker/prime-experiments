import LineSK51Up

/-!
# Line S, K52: the first step down from a level image

* `step_one_arrow`: for `u = p* c` with `c = 1 - 6 t` and a row `r` not on `c`, `r` is an arrow of `p`
  (`r ∣ p* - 2`) iff `r ∣ 12 t - (2 - u)`. Here `t` is the tooth of `p`'s comb that carries the column of `u`.
* `step_one_N_left`, `step_one_N_right`, `step_one_N'_left`, `step_one_N'_right`: at a base `X` with `X ∓ 1` a row,
  for a row of `N = T X - 1` (written `-N = p* c`) or of `N' = T X + 1` (written `N' = s* c`), the base row
  `X - 1` or `X + 1` is an arrow iff `12 t = -1` or `4 t = 1` modulo that row, as in the session 91 table.
* `level_own_column`: a signed row `p* = 1 - 6 k_p` with `p* = ±1 (mod 3^(k+1))` has `3^k ∣ k_p`.
-/

namespace LineS

theorem climb_dvd_iff {r a b : ℤ} (h : r ∣ a - b) : r ∣ a ↔ r ∣ b :=
  ⟨fun ha => by have := dvd_sub ha h; rwa [sub_sub_cancel] at this,
   fun hb => by have := dvd_add h hb; rwa [sub_add_cancel] at this⟩

theorem step_one_arrow {r : ℕ} (hr : r.Prime) {ps c t u : ℤ} (hc : c = 1 - 6 * t) (hu : u = ps * c)
    (hrc : ¬ (r : ℤ) ∣ c) : (r : ℤ) ∣ ps - 2 ↔ (r : ℤ) ∣ 12 * t - (2 - u) := by
  have e : 12 * t - (2 - u) = (ps - 2) * c := by rw [hu, hc]; ring
  rw [e, (Nat.prime_iff_prime_int.mp hr).dvd_mul]
  constructor
  · exact Or.inl
  · rintro (h | h)
    · exact h
    · exact absurd h hrc

theorem climb_three {r : ℕ} (hr : r.Prime) (h5 : 5 ≤ r) (t : ℤ) :
    (r : ℤ) ∣ 12 * t - 3 ↔ (r : ℤ) ∣ 4 * t - 1 := by
  rw [show 12 * t - 3 = 3 * (4 * t - 1) by ring, (Nat.prime_iff_prime_int.mp hr).dvd_mul]
  constructor
  · rintro (h | h)
    · have := Int.le_of_dvd (by norm_num) h
      omega
    · exact h
  · exact Or.inr

theorem step_one_N_left {r : ℕ} (hr : r.Prime) (h5 : 5 ≤ r) {X ps c t : ℤ} (hX : (r : ℤ) = X - 1)
    (hc : c = 1 - 6 * t) (hu : -(Tc X - 1) = ps * c) : (r : ℤ) ∣ ps - 2 ↔ (r : ℤ) ∣ 12 * t + 1 := by
  have hd : (r : ℤ) ∣ X ^ 2 - 1 := ⟨X + 1, by rw [hX]; ring⟩
  have hrc : ¬ (r : ℤ) ∣ c := fun h =>
    (step_coprime hr h5 hd).1 (by rw [show Tc X - 1 = -(ps * c) by rw [← hu]; ring]; exact (dvd_neg).2 (h.mul_left ps))
  rw [step_one_arrow hr hc hu hrc]
  apply climb_dvd_iff
  rw [show 12 * t - (2 - -(Tc X - 1)) - (12 * t + 1) = -((X + 2) * (X - 1) ^ 2) by unfold Tc; ring, ← hX]
  exact (dvd_neg).2 ((dvd_pow_self _ two_ne_zero).mul_left _)

theorem step_one_N_right {r : ℕ} (hr : r.Prime) (h5 : 5 ≤ r) {X ps c t : ℤ} (hX : (r : ℤ) = X + 1)
    (hc : c = 1 - 6 * t) (hu : -(Tc X - 1) = ps * c) : (r : ℤ) ∣ ps - 2 ↔ (r : ℤ) ∣ 4 * t - 1 := by
  have hd : (r : ℤ) ∣ X ^ 2 - 1 := ⟨X - 1, by rw [hX]; ring⟩
  have hrc : ¬ (r : ℤ) ∣ c := fun h =>
    (step_coprime hr h5 hd).1 (by rw [show Tc X - 1 = -(ps * c) by rw [← hu]; ring]; exact (dvd_neg).2 (h.mul_left ps))
  rw [step_one_arrow hr hc hu hrc, ← climb_three hr h5]
  apply climb_dvd_iff
  rw [show 12 * t - (2 - -(Tc X - 1)) - (12 * t - 3) = -((X - 2) * (X + 1) ^ 2) by unfold Tc; ring, ← hX]
  exact (dvd_neg).2 ((dvd_pow_self _ two_ne_zero).mul_left _)

theorem step_one_N'_left {r : ℕ} (hr : r.Prime) (h5 : 5 ≤ r) {X ps c t : ℤ} (hX : (r : ℤ) = X - 1)
    (hc : c = 1 - 6 * t) (hu : Tc X + 1 = ps * c) : (r : ℤ) ∣ ps - 2 ↔ (r : ℤ) ∣ 4 * t - 1 := by
  have hd : (r : ℤ) ∣ X ^ 2 - 1 := ⟨X + 1, by rw [hX]; ring⟩
  have hrc : ¬ (r : ℤ) ∣ c := fun h => (step_coprime hr h5 hd).2 (by rw [hu]; exact h.mul_left ps)
  rw [step_one_arrow hr hc hu hrc, ← climb_three hr h5]
  apply climb_dvd_iff
  rw [show 12 * t - (2 - (Tc X + 1)) - (12 * t - 3) = (X + 2) * (X - 1) ^ 2 by unfold Tc; ring, ← hX]
  exact (dvd_pow_self _ two_ne_zero).mul_left _

theorem step_one_N'_right {r : ℕ} (hr : r.Prime) (h5 : 5 ≤ r) {X ps c t : ℤ} (hX : (r : ℤ) = X + 1)
    (hc : c = 1 - 6 * t) (hu : Tc X + 1 = ps * c) : (r : ℤ) ∣ ps - 2 ↔ (r : ℤ) ∣ 12 * t + 1 := by
  have hd : (r : ℤ) ∣ X ^ 2 - 1 := ⟨X - 1, by rw [hX]; ring⟩
  have hrc : ¬ (r : ℤ) ∣ c := fun h => (step_coprime hr h5 hd).2 (by rw [hu]; exact h.mul_left ps)
  rw [step_one_arrow hr hc hu hrc]
  apply climb_dvd_iff
  rw [show 12 * t - (2 - (Tc X + 1)) - (12 * t + 1) = (X - 2) * (X + 1) ^ 2 by unfold Tc; ring, ← hX]
  exact (dvd_pow_self _ two_ne_zero).mul_left _

theorem level_own_column {ps kp : ℤ} (k : ℕ) (hs : ps = 1 - 6 * kp)
    (h : (3 : ℤ) ^ (k + 1) ∣ ps - 1 ∨ (3 : ℤ) ^ (k + 1) ∣ ps + 1) : (3 : ℤ) ^ k ∣ kp := by
  rcases h with h | h
  · rw [hs, show 1 - 6 * kp - 1 = 3 * (-2 * kp) by ring, pow_succ, mul_comm _ (3 : ℤ)] at h
    have h2 := (mul_dvd_mul_iff_left (by norm_num : (3 : ℤ) ≠ 0)).1 h
    have hc : IsCoprime ((3 : ℤ) ^ k) (-2) :=
      IsCoprime.pow_left ⟨1, 1, by norm_num⟩
    exact hc.dvd_of_dvd_mul_left h2
  · have h3 : (3 : ℤ) ∣ ps + 1 := (dvd_pow_self 3 (Nat.succ_ne_zero k)).trans h
    rw [hs] at h3
    omega

end LineS
