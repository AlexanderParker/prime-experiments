import LineSK113DeepLine
import Mathlib.NumberTheory.Bertrand

/-!
# Line S, K114: the cap law

A construction that controls gears only as the prime divisors of one integer K certifies no column whose
member M satisfies M >= 361 and K < M^2: some gear p with 5 <= p and p * p <= M does not divide K.

The proof: if every prime 5 <= p <= n divides K > 0, then (n + 1)^4 <= K for n >= 19 (`cap_four`, by
halving with Bertrand's postulate). With n = floor (sqrt M) >= 19 this gives K >= (n + 1)^4 > M^2.
-/

namespace LineS

/-- Divisibility by every gear 5..n forces size: for n >= 19, (n + 1)^4 <= K. -/
theorem cap_four : ∀ n : ℕ, 19 ≤ n → ∀ K : ℕ, 0 < K →
    (∀ p : ℕ, p.Prime → 5 ≤ p → p ≤ n → p ∣ K) → (n + 1) ^ 4 ≤ K := by
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro hn K hK hdiv
    by_cases hsmall : n < 38
    · have n5 : 5 ≤ n := by omega
      have n7 : 7 ≤ n := by omega
      have n11 : 11 ≤ n := by omega
      have n13 : 13 ≤ n := by omega
      have n17 : 17 ≤ n := by omega
      have b2 : n + 1 ≤ 38 := by omega
      rcases Nat.lt_or_ge n 23 with h | h
      · have b1 : n + 1 ≤ 23 := h
        have d5 := hdiv 5 (by norm_num) (by norm_num) n5
        have d7 := hdiv 7 (by norm_num) (by norm_num) n7
        have d11 := hdiv 11 (by norm_num) (by norm_num) n11
        have d13 := hdiv 13 (by norm_num) (by norm_num) n13
        have d17 := hdiv 17 (by norm_num) (by norm_num) n17
        have d19 := hdiv 19 (by norm_num) (by norm_num) hn
        have c1 : 35 ∣ K := Nat.Coprime.mul_dvd_of_dvd_of_dvd (m := 5) (n := 7) (by norm_num) d5 d7
        have c2 : 385 ∣ K := Nat.Coprime.mul_dvd_of_dvd_of_dvd (m := 35) (n := 11) (by norm_num) c1 d11
        have c3 : 5005 ∣ K := Nat.Coprime.mul_dvd_of_dvd_of_dvd (m := 385) (n := 13) (by norm_num) c2 d13
        have c4 : 85085 ∣ K := Nat.Coprime.mul_dvd_of_dvd_of_dvd (m := 5005) (n := 17) (by norm_num) c3 d17
        have c5 : 1616615 ∣ K :=
          Nat.Coprime.mul_dvd_of_dvd_of_dvd (m := 85085) (n := 19) (by norm_num) c4 d19
        calc (n + 1) ^ 4 ≤ 23 ^ 4 := Nat.pow_le_pow_left b1 4
          _ ≤ 1616615 := by norm_num
          _ ≤ K := Nat.le_of_dvd hK c5
      · have d5 := hdiv 5 (by norm_num) (by norm_num) n5
        have d7 := hdiv 7 (by norm_num) (by norm_num) n7
        have d11 := hdiv 11 (by norm_num) (by norm_num) n11
        have d13 := hdiv 13 (by norm_num) (by norm_num) n13
        have d17 := hdiv 17 (by norm_num) (by norm_num) n17
        have d19 := hdiv 19 (by norm_num) (by norm_num) hn
        have d23 := hdiv 23 (by norm_num) (by norm_num) h
        have c1 : 35 ∣ K := Nat.Coprime.mul_dvd_of_dvd_of_dvd (m := 5) (n := 7) (by norm_num) d5 d7
        have c2 : 385 ∣ K := Nat.Coprime.mul_dvd_of_dvd_of_dvd (m := 35) (n := 11) (by norm_num) c1 d11
        have c3 : 5005 ∣ K := Nat.Coprime.mul_dvd_of_dvd_of_dvd (m := 385) (n := 13) (by norm_num) c2 d13
        have c4 : 85085 ∣ K := Nat.Coprime.mul_dvd_of_dvd_of_dvd (m := 5005) (n := 17) (by norm_num) c3 d17
        have c5 : 1616615 ∣ K :=
          Nat.Coprime.mul_dvd_of_dvd_of_dvd (m := 85085) (n := 19) (by norm_num) c4 d19
        have c6 : 37182145 ∣ K :=
          Nat.Coprime.mul_dvd_of_dvd_of_dvd (m := 1616615) (n := 23) (by norm_num) c5 d23
        calc (n + 1) ^ 4 ≤ 38 ^ 4 := Nat.pow_le_pow_left b2 4
          _ ≤ 37182145 := by norm_num
          _ ≤ K := Nat.le_of_dvd hK c6
    · set m := n / 2 with hm
      obtain ⟨p, hp, hmp, hp2⟩ := Nat.exists_prime_lt_and_le_two_mul m (by omega)
      have hpK : p ∣ K := hdiv p hp (by omega) (by omega)
      obtain ⟨K', hK'⟩ := hpK
      have hK'0 : 0 < K' := by
        rcases Nat.eq_zero_or_pos K' with h0 | h0
        · rw [h0, Nat.mul_zero] at hK'
          omega
        · exact h0
      have hdiv' : ∀ r : ℕ, r.Prime → 5 ≤ r → r ≤ m → r ∣ K' := by
        intro r hr h5 hrm
        have hrK : r ∣ p * K' := hK' ▸ hdiv r hr h5 (by omega)
        have hc : Nat.Coprime r p := (Nat.coprime_primes hr hp).mpr (by omega)
        exact hc.dvd_of_dvd_mul_left hrK
      have ih' := ih m (by omega) (by omega) K' hK'0 hdiv'
      calc (n + 1) ^ 4 ≤ (2 * (m + 1)) ^ 4 := Nat.pow_le_pow_left (by omega) 4
        _ = 16 * (m + 1) ^ 4 := by ring
        _ ≤ (m + 1) * (m + 1) ^ 4 := Nat.mul_le_mul (by omega) le_rfl
        _ ≤ p * K' := Nat.mul_le_mul (by omega) ih'
        _ = K := hK'.symm

/-- CAP: for M >= 361 and 0 < K < M^2 some gear p (5 <= p, p * p <= M) does not divide K. -/
theorem cap (M K : ℕ) (hM : 361 ≤ M) (hK : 0 < K) (hKM : K < M ^ 2) :
    ∃ p : ℕ, p.Prime ∧ 5 ≤ p ∧ p * p ≤ M ∧ ¬ p ∣ K := by
  by_contra h
  have hall : ∀ p : ℕ, p.Prime → 5 ≤ p → p ≤ Nat.sqrt M → p ∣ K := by
    intro p hp h5 hpx
    by_contra hnd
    exact h ⟨p, hp, h5, le_trans (Nat.mul_le_mul hpx hpx) (Nat.sqrt_le M), hnd⟩
  have hx : 19 ≤ Nat.sqrt M := Nat.le_sqrt.mpr (by omega)
  have h4 := cap_four (Nat.sqrt M) hx K hK hall
  have hlt : M < (Nat.sqrt M + 1) * (Nat.sqrt M + 1) := Nat.lt_succ_sqrt M
  have hsq : M ^ 2 < (Nat.sqrt M + 1) ^ 4 := by
    calc M ^ 2 = M * M := sq M
      _ < ((Nat.sqrt M + 1) * (Nat.sqrt M + 1)) * ((Nat.sqrt M + 1) * (Nat.sqrt M + 1)) :=
          Nat.mul_self_lt_mul_self hlt
      _ = (Nat.sqrt M + 1) ^ 4 := by ring
  exact absurd (lt_trans hKM hsq) (not_lt.mpr h4)

/-- CAP, the divisibility form: if every gear up to sqrt M divides K > 0, then K >= M^2. -/
theorem cap_dvd (M K : ℕ) (hM : 361 ≤ M) (hK : 0 < K)
    (h : ∀ p : ℕ, p.Prime → 5 ≤ p → p * p ≤ M → p ∣ K) : M ^ 2 ≤ K := by
  by_contra hlt
  obtain ⟨p, hp, h5, hpM, hnd⟩ := cap M K hM hK (not_le.mp hlt)
  exact hnd (h p hp h5 hpM)

/-- CAP for a controlled integer at most the member (the images of home: K = M_z, member 18 M_z + 1). -/
theorem cap_le (M K : ℕ) (hM : 361 ≤ M) (hK : 0 < K) (hKM : K ≤ M) :
    ∃ p : ℕ, p.Prime ∧ 5 ≤ p ∧ p * p ≤ M ∧ ¬ p ∣ K := by
  apply cap M K hM hK
  calc K ≤ M := hKM
    _ < M * M := by
        have : 1 * M < M * M := Nat.mul_lt_mul_of_pos_right (by omega) (by omega)
        omega
    _ = M ^ 2 := (sq M).symm

theorem nine_split (k : ℕ) : (9 : ℕ) ^ k = 3 ^ k * 3 ^ k := by
  rw [show (9 : ℕ) = 3 * 3 from rfl, mul_pow]

/-- CAP for the lift: K = 9^k - 1 (k >= 1) against a member M >= 3^k, M >= 361. -/
theorem cap_lift (k M : ℕ) (hk : 1 ≤ k) (hM : 361 ≤ M) (h3 : 3 ^ k ≤ M) :
    ∃ p : ℕ, p.Prime ∧ 5 ≤ p ∧ p * p ≤ M ∧ ¬ p ∣ 9 ^ k - 1 := by
  have h1 : 1 < 9 ^ k := Nat.one_lt_pow (by omega) (by norm_num)
  apply cap M _ hM (by omega)
  have hle : 9 ^ k ≤ M ^ 2 := by
    rw [nine_split, sq]
    exact Nat.mul_le_mul h3 h3
  exact lt_of_lt_of_le (Nat.sub_lt (by omega) one_pos) hle

/-- CAP for the lift composed with a home image: K = A (9^k - 1) against a member M >= A 3^k. -/
theorem cap_union (A k M : ℕ) (hA : 0 < A) (hk : 1 ≤ k) (hM : 361 ≤ M) (hAM : A * 3 ^ k ≤ M) :
    ∃ p : ℕ, p.Prime ∧ 5 ≤ p ∧ p * p ≤ M ∧ ¬ p ∣ A * (9 ^ k - 1) := by
  have h1 : 1 < 9 ^ k := Nat.one_lt_pow (by omega) (by norm_num)
  apply cap M _ hM (Nat.mul_pos hA (by omega))
  have hlt : A * (9 ^ k - 1) < A * 9 ^ k :=
    Nat.mul_lt_mul_of_pos_left (Nat.sub_lt (by omega) one_pos) hA
  have hle : A * 9 ^ k ≤ M ^ 2 := by
    calc A * 9 ^ k ≤ (A * A) * 9 ^ k := Nat.mul_le_mul (Nat.le_mul_self A) le_rfl
      _ = (A * 3 ^ k) * (A * 3 ^ k) := by rw [nine_split]; ring
      _ ≤ M * M := Nat.mul_le_mul hAM hAM
      _ = M ^ 2 := (sq M).symm
  exact lt_of_lt_of_le hlt hle

end LineS
