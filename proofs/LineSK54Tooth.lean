import LineSK53Stuck

/-!
# Line S, K54: the partner tooth, the inherited class, the column group of row 5

* `tc_six`, `level_six`: from `6 ∣ X` every level value `T_k X` is divisible by 6.
* `level_arrows_N`, `level_arrows_N'`: for a level value `Y` (`6 ∣ Y`), the arrows of `N = Y - 1` are the rows
  dividing `N' = Y + 1`, and the arrows of `N'` are the rows dividing `N` (F4; no primality needed).
* `dvd_twelve_mul`, `partner_tooth_N`, `partner_tooth_N'`: for a row `p` of `N` with `-N = p* c`, `c = 1 - 6 t`,
  a row `r` of the partner `N'` is an arrow of `p` iff `r ∣ t` (the column of the cofactor); the same for rows of
  `N'` against rows of `N`.
* `arrow_inherit`, `arrow_inherit_column`: if `2 - p* = q* s` with `p*` and `s` at class 1 modulo `M`, then `q*`
  is at class 1 modulo `M`; with `M = 3^(k+1)` the column of `q` is divisible by `3^k`.
* `cube_lift`, `five_lift`, `five_column`: `(1 + 3^(i+1) u)^3 = 1 + 3^(i+2) u'` with `u' = u (mod 3)`; hence
  `(-5)^(3^k) = 1 + 3^(k+1) u` with `3 ∤ u`, and the column of `(-5)^(3^k)` is divisible by `3^k` and not by
  `3^(k+1)`.
-/

namespace LineS

theorem tc_six {X : ℤ} (h : 6 ∣ X) : 6 ∣ Tc X := by
  obtain ⟨a, rfl⟩ := h
  exact ⟨36 * a ^ 3 - 3 * a, by unfold Tc; ring⟩

theorem level_six {X : ℤ} (h : 6 ∣ X) (k : ℕ) : 6 ∣ Tc^[k] X := by
  induction k with
  | zero => simpa using h
  | succ k ih => rw [Function.iterate_succ_apply']; exact tc_six ih

theorem level_arrows_N {Y : ℤ} (hY : 6 ∣ Y) {N r : ℕ} (hN : (N : ℤ) = Y - 1) :
    arrow N r ↔ r.Prime ∧ 5 ≤ r ∧ (r : ℤ) ∣ Y + 1 := by
  have h6 : N % 6 = 5 := by omega
  have e : ((N + 2 : ℕ) : ℤ) = Y + 1 := by push_cast; omega
  unfold arrow
  constructor
  · rintro ⟨hp, h5, (⟨h1, _⟩ | ⟨_, hd⟩)⟩
    · omega
    · exact ⟨hp, h5, by rw [← e]; exact Int.natCast_dvd_natCast.mpr hd⟩
  · rintro ⟨hp, h5, hd⟩
    exact ⟨hp, h5, Or.inr ⟨h6, Int.natCast_dvd_natCast.mp (by rw [e]; exact hd)⟩⟩

theorem level_arrows_N' {Y : ℤ} (hY : 6 ∣ Y) (hY0 : 0 < Y) {N' r : ℕ} (hN : (N' : ℤ) = Y + 1) :
    arrow N' r ↔ r.Prime ∧ 5 ≤ r ∧ (r : ℤ) ∣ Y - 1 := by
  have h6 : N' % 6 = 1 := by omega
  have e : ((N' - 2 : ℕ) : ℤ) = Y - 1 := by omega
  unfold arrow
  constructor
  · rintro ⟨hp, h5, (⟨_, hd⟩ | ⟨h1, _⟩)⟩
    · exact ⟨hp, h5, by rw [← e]; exact Int.natCast_dvd_natCast.mpr hd⟩
    · omega
  · rintro ⟨hp, h5, hd⟩
    exact ⟨hp, h5, Or.inl ⟨h6, Int.natCast_dvd_natCast.mp (by rw [e]; exact hd)⟩⟩

theorem dvd_twelve_mul {r : ℕ} (hr : r.Prime) (h5 : 5 ≤ r) (t : ℤ) : (r : ℤ) ∣ 12 * t ↔ (r : ℤ) ∣ t := by
  have hP := Nat.prime_iff_prime_int.mp hr
  constructor
  · intro h
    rw [show 12 * t = 3 * (4 * t) by ring] at h
    rcases hP.dvd_mul.1 h with h | h
    · have := Int.le_of_dvd (by norm_num) h
      omega
    · rcases hP.dvd_mul.1 h with h | h
      · have := Int.le_of_dvd (by norm_num) h
        omega
      · exact h
  · intro h
    exact h.mul_left 12

theorem partner_tooth_N {r : ℕ} (hr : r.Prime) (h5 : 5 ≤ r) {Y ps c t : ℤ} (hc : c = 1 - 6 * t)
    (hu : -(Y - 1) = ps * c) (hrY : (r : ℤ) ∣ Y + 1) : (r : ℤ) ∣ ps - 2 ↔ (r : ℤ) ∣ t := by
  have hrc : ¬ (r : ℤ) ∣ c := fun h => by
    have h1 : (r : ℤ) ∣ Y - 1 := by
      have := h.mul_left ps
      rw [← hu] at this
      exact (dvd_neg).1 this
    have h2 : (r : ℤ) ∣ 2 := by
      have := dvd_sub hrY h1
      rwa [show Y + 1 - (Y - 1) = 2 by ring] at this
    have := Int.le_of_dvd (by norm_num) h2
    omega
  rw [step_one_arrow hr hc hu hrc, ← dvd_twelve_mul hr h5 t]
  apply climb_dvd_iff
  rw [show 12 * t - (2 - -(Y - 1)) - 12 * t = -(Y + 1) by ring]
  exact (dvd_neg).2 hrY

theorem partner_tooth_N' {r : ℕ} (hr : r.Prime) (h5 : 5 ≤ r) {Y ps c t : ℤ} (hc : c = 1 - 6 * t)
    (hu : Y + 1 = ps * c) (hrY : (r : ℤ) ∣ Y - 1) : (r : ℤ) ∣ ps - 2 ↔ (r : ℤ) ∣ t := by
  have hrc : ¬ (r : ℤ) ∣ c := fun h => by
    have h1 : (r : ℤ) ∣ Y + 1 := by
      have := h.mul_left ps
      rwa [← hu] at this
    have h2 : (r : ℤ) ∣ 2 := by
      have := dvd_sub h1 hrY
      rwa [show Y + 1 - (Y - 1) = 2 by ring] at this
    have := Int.le_of_dvd (by norm_num) h2
    omega
  rw [step_one_arrow hr hc hu hrc, ← dvd_twelve_mul hr h5 t]
  apply climb_dvd_iff
  rw [show 12 * t - (2 - (Y + 1)) - 12 * t = Y - 1 by ring]
  exact hrY

theorem arrow_inherit {M ps qs s : ℤ} (hp : M ∣ ps - 1) (hs : M ∣ s - 1) (he : 2 - ps = qs * s) :
    M ∣ qs - 1 := by
  have e : qs - 1 = -(qs * (s - 1)) - (ps - 1) := by linear_combination (-1 : ℤ) * he
  rw [e]
  exact dvd_sub ((dvd_neg).2 (hs.mul_left qs)) hp

theorem arrow_inherit_column {k : ℕ} {ps qs s kq : ℤ} (hp : (3 : ℤ) ^ (k + 1) ∣ ps - 1)
    (hs : (3 : ℤ) ^ (k + 1) ∣ s - 1) (he : 2 - ps = qs * s) (hq : qs = 1 - 6 * kq) : (3 : ℤ) ^ k ∣ kq :=
  level_own_column k hq (Or.inl (arrow_inherit hp hs he))

theorem cube_lift {x u : ℤ} (i : ℕ) (hx : x = 1 + 3 ^ (i + 1) * u) :
    x ^ 3 = 1 + 3 ^ (i + 2) * (u + 3 * (3 ^ i * u ^ 2 + 3 ^ (2 * i) * u ^ 3)) := by
  subst hx
  ring

theorem five_lift (k : ℕ) : ∃ u : ℤ, (-5 : ℤ) ^ (3 ^ k) = 1 + 3 ^ (k + 1) * u ∧ ¬ (3 : ℤ) ∣ u := by
  induction k with
  | zero => exact ⟨-2, by norm_num, by omega⟩
  | succ k ih =>
    obtain ⟨u, hu, h3⟩ := ih
    refine ⟨u + 3 * (3 ^ k * u ^ 2 + 3 ^ (2 * k) * u ^ 3), ?_, ?_⟩
    · rw [show (3 : ℕ) ^ (k + 1) = 3 ^ k * 3 from pow_succ 3 k, pow_mul, cube_lift k hu]
    · intro h
      exact h3 ((dvd_add_left (dvd_mul_right 3 _)).1 h)

theorem five_column (k : ℕ) :
    ∃ km : ℤ, (-5 : ℤ) ^ (3 ^ k) = 1 - 6 * km ∧ (3 : ℤ) ^ k ∣ km ∧ ¬ (3 : ℤ) ^ (k + 1) ∣ km := by
  obtain ⟨u, hu, h3⟩ := five_lift k
  have hodd : Odd ((-5 : ℤ) ^ (3 ^ k)) := Odd.pow ⟨-3, by norm_num⟩
  obtain ⟨w, hw⟩ := hodd
  have h2 : (2 : ℤ) ∣ u := by
    have hd : (2 : ℤ) ∣ 3 ^ (k + 1) * u := ⟨w, by linarith⟩
    have hc : IsCoprime (2 : ℤ) (3 ^ (k + 1)) := IsCoprime.pow_right ⟨-1, 1, by norm_num⟩
    exact hc.dvd_of_dvd_mul_left hd
  obtain ⟨v, rfl⟩ := h2
  refine ⟨-(3 ^ k * v), by rw [hu]; ring, ⟨-v, by ring⟩, ?_⟩
  intro h
  rw [pow_succ, show -(3 ^ k * v) = 3 ^ k * (-v) by ring] at h
  have h' := (mul_dvd_mul_iff_left (pow_ne_zero k (by norm_num : (3 : ℤ) ≠ 0))).1 h
  exact h3 (dvd_mul_of_dvd_right ((dvd_neg).1 h') 2)

end LineS
