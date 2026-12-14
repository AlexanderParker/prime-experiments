import LineSK108Glue

/-!
# Line S, K109: the window step of the cone law EW (session 151)

EW (<=) after the norm form of the tower's field has supplied "every prime factor of the two
members is +-1 mod N_v": two numbers P, P + 2 whose every prime factor is +-1 mod
N = 2 * 3^(v+1), both below (N - 1)^2, are twin primes and P + 1 = 6y with 3^v | y.
-/

namespace LineS

/-- Every prime factor +-1 mod M and size below (M - 1)^2: prime. -/
theorem cone_window_prime {P M : ℕ} (h1 : 1 < P)
    (hd : ∀ q, q.Prime → q ∣ P → q % M = 1 ∨ q % M = M - 1)
    (hM : 2 ≤ M) (hs : P < (M - 1) ^ 2) : P.Prime := by
  by_contra hP
  have hne : P ≠ 1 := by omega
  have hq := Nat.minFac_prime hne
  have hsq : (Nat.minFac P) ^ 2 ≤ P := Nat.minFac_sq_le_self (by omega) hP
  have hge : M - 1 ≤ Nat.minFac P := by
    rcases hd _ hq (Nat.minFac_dvd P) with h | h
    · have hdm := Nat.div_add_mod (Nat.minFac P) M
      rw [h] at hdm
      have h2 := hq.two_le
      rcases Nat.eq_zero_or_pos (Nat.minFac P / M) with h0 | h0
      · rw [h0] at hdm; omega
      · have h1' : 1 ≤ Nat.minFac P / M := h0
        have hmul := Nat.mul_le_mul (le_refl M) h1'
        generalize M * (Nat.minFac P / M) = s at hdm hmul
        omega
    · rw [← h]; exact Nat.mod_le _ _
  have hp2 : (M - 1) ^ 2 ≤ (Nat.minFac P) ^ 2 := Nat.pow_le_pow_left hge 2
  exact absurd (lt_of_le_of_lt hsq hs) (not_lt.mpr hp2)

/-- The pair form with M = 6t. -/
theorem cone_window_pair {P M t : ℕ} (hMt : M = 6 * t) (ht : 1 ≤ t) (h1 : 1 < P)
    (hd : ∀ q, q.Prime → q ∣ P * (P + 2) → q % M = 1 ∨ q % M = M - 1)
    (hs : P + 2 < (M - 1) ^ 2) :
    P.Prime ∧ (P + 2).Prime ∧ ∃ k : ℕ, P + 1 = 6 * (t * k) := by
  have hM : 6 ≤ M := by omega
  have pP : P.Prime := cone_window_prime h1
    (fun q hq hqd => hd q hq (dvd_mul_of_dvd_left hqd _)) (by omega) (by omega)
  have pP2 : (P + 2).Prime := cone_window_prime (by omega)
    (fun q hq hqd => hd q hq (dvd_mul_of_dvd_right hqd _)) (by omega) hs
  refine ⟨pP, pP2, ?_⟩
  have a := hd P pP (dvd_mul_right P (P + 2))
  have b := hd (P + 2) pP2 (dvd_mul_left (P + 2) P)
  have key : P % M = M - 1 := by
    rcases a with a | a
    · exfalso
      have e : (P + 2) % M = 3 := by
        rw [Nat.add_mod, a, Nat.mod_eq_of_lt (show 2 < M by omega),
          Nat.mod_eq_of_lt (show 1 + 2 < M by omega)]
      rw [e] at b
      omega
    · exact a
  have hk := Nat.div_add_mod P M
  rw [key] at hk
  refine ⟨P / M + 1, ?_⟩
  subst hMt
  generalize P / (6 * t) = k at hk ⊢
  have e : 6 * (t * (k + 1)) = 6 * t * k + 6 * t := by ring
  rw [e]
  generalize 6 * t * k = s at hk ⊢
  omega

/-- K109: two numbers P, P + 2 below F_v^2 = (2 * 3^(v+1) - 1)^2 whose every prime factor is
+-1 mod 2 * 3^(v+1) are twin primes, and P + 1 = 6y with 3^v | y (a twin column of level >= v). -/
theorem deep_window_twin {P v : ℕ} (h1 : 1 < P)
    (hd : ∀ q, q.Prime → q ∣ P * (P + 2) →
      q % (2 * 3 ^ (v + 1)) = 1 ∨ q % (2 * 3 ^ (v + 1)) = 2 * 3 ^ (v + 1) - 1)
    (hs : P + 2 < (2 * 3 ^ (v + 1) - 1) ^ 2) :
    P.Prime ∧ (P + 2).Prime ∧ ∃ y : ℕ, P + 1 = 6 * y ∧ 3 ^ v ∣ y := by
  have hMt : 2 * 3 ^ (v + 1) = 6 * 3 ^ v := by rw [pow_succ]; ring
  obtain ⟨pP, pP2, k, hk⟩ := cone_window_pair hMt (Nat.one_le_pow _ _ (by norm_num)) h1 hd hs
  exact ⟨pP, pP2, 3 ^ v * k, hk, Dvd.intro k rfl⟩

end LineS
