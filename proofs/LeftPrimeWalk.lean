import Mathlib.NumberTheory.Primorial

/-!
# The left walk, and why the right walk needs the window

Numbers of the form `6n - 1` are the left numbers (`N % 6 = 5`), numbers of the form `6n + 1` the right
numbers (`N % 6 = 1`).  The machine `q`: the rows are the primes `p ≤ q`; a number `N` is open when no
row divides it.

* `left_factor`: if a product is a left number, one of the two factors is a left number.
* `exists_left_prime_factor`: every left number has a left prime factor.
* `first_open_left_prime`: if a left number is open and no smaller left number is open, it is a prime
  above `q`.  No window is used.
* `left_walk_lands`: on every machine the first open left number exists, is at most `6 q# - 1`, and is
  a prime above `q`.
* `left_primes_unbounded`: above every `q` there is a prime of the form `6n - 1`.
* `left_mul_left`: two left numbers multiply to a right number.
* `right_factor_step_fails`: the factor step of the walk fails for right numbers.  On the machine `3`
  the right number `25` is open, is not prime, and has no right factor other than `1` and itself.
* `open_lt_sq_prime`: inside the window (`N < (q + 1)^2`) an open number above `1` is prime.  This is
  what the right walk, and the pair, need in place of the factor step.

For the pair inside the window see `CoreLeftover.twin_of_not_blocked`.

Prior art: Euclid's argument for the primes `6n - 1`; the sieve of Eratosthenes.
-/

namespace LeftPrimeWalk

/-- The number `N` is open on the machine `q`: no prime `p ≤ q` divides `N`. -/
def IsOpen (q N : ℕ) : Prop := ∀ p : ℕ, p.Prime → p ≤ q → ¬ p ∣ N

/-- Two left numbers multiply to a right number. -/
theorem left_mul_left {a b : ℕ} (ha : a % 6 = 5) (hb : b % 6 = 5) : (a * b) % 6 = 1 := by
  rw [Nat.mul_mod, ha, hb]

/-- If a product is a left number, one of the two factors is a left number. -/
theorem left_factor {a b : ℕ} (h : (a * b) % 6 = 5) : a % 6 = 5 ∨ b % 6 = 5 := by
  have key : ∀ x, x < 6 → ∀ y, y < 6 → (x * y) % 6 = 5 → x = 5 ∨ y = 5 := by decide
  have ha : a % 6 < 6 := Nat.mod_lt _ (by norm_num)
  have hb : b % 6 < 6 := Nat.mod_lt _ (by norm_num)
  rw [Nat.mul_mod] at h
  exact key (a % 6) ha (b % 6) hb h

/-- Every left number has a left prime factor. -/
theorem exists_left_prime_factor :
    ∀ N : ℕ, N % 6 = 5 → ∃ r : ℕ, r.Prime ∧ r ∣ N ∧ r % 6 = 5 := by
  intro N
  induction N using Nat.strong_induction_on with
  | _ N ih =>
    intro hN
    by_cases hp : N.Prime
    · exact ⟨N, hp, dvd_refl N, hN⟩
    · have hmf : (N.minFac).Prime := Nat.minFac_prime (by omega)
      have hm2 : 2 ≤ N.minFac := hmf.two_le
      obtain ⟨b, hb⟩ := Nat.minFac_dvd N
      have hNb : (N.minFac * b) % 6 = 5 := by rw [← hb]; exact hN
      have h3 : 2 * b ≤ N.minFac * b := Nat.mul_le_mul_right b hm2
      rcases left_factor hNb with h5 | h5
      · exact ⟨N.minFac, hmf, Nat.minFac_dvd N, h5⟩
      · have hblt : b < N := by omega
        obtain ⟨r, hr, hrb, hr5⟩ := ih b hblt h5
        exact ⟨r, hr, dvd_trans hrb (Dvd.intro_left N.minFac hb.symm), hr5⟩

/-- The first open left number is a prime above `q`.  No window is used: its left prime factor is
itself an open left number that is no larger. -/
theorem first_open_left_prime {q N : ℕ} (hN : N % 6 = 5) (hopen : IsOpen q N)
    (hfirst : ∀ M, M % 6 = 5 → M < N → ¬ IsOpen q M) : N.Prime ∧ q < N := by
  obtain ⟨r, hr, hrN, hr5⟩ := exists_left_prime_factor N hN
  have hqr : q < r := by
    by_contra hcon
    exact hopen r hr (by omega) hrN
  have hropen : IsOpen q r := by
    intro p hp hpq hdvd
    have hpr : p = r := (Nat.prime_dvd_prime_iff_eq hp hr).mp hdvd
    omega
  have hle : r ≤ N := Nat.le_of_dvd (by omega) hrN
  have heq : r = N := by
    rcases Nat.lt_or_ge r N with hlt | hge
    · exact absurd hropen (hfirst r hr5 hlt)
    · omega
  rw [← heq]
  exact ⟨hr, hqr⟩

/-- The left number `6 q# - 1` is open on the machine `q`. -/
theorem top_left_open (q : ℕ) : IsOpen q (6 * primorial q - 1) := by
  intro p hp hpq hdvd
  have h1 : p ∣ 6 * primorial q := Dvd.dvd.mul_left (hp.dvd_primorial_iff.mpr hpq) 6
  have hpos : 0 < primorial q := primorial_pos q
  have h2 : p ∣ 6 * primorial q - (6 * primorial q - 1) := Nat.dvd_sub h1 hdvd
  have h3 : 6 * primorial q - (6 * primorial q - 1) = 1 := by omega
  rw [h3] at h2
  exact hp.one_lt.ne' (Nat.dvd_one.mp h2)

/-- `6 q# - 1` is a left number. -/
theorem top_left_mod (q : ℕ) : (6 * primorial q - 1) % 6 = 5 := by
  have hpos : 0 < primorial q := primorial_pos q
  omega

/-- The left walk lands on every machine: the first open left number exists, is at most `6 q# - 1`,
and is a prime above `q`. -/
theorem left_walk_lands (q : ℕ) :
    ∃ N, N % 6 = 5 ∧ N ≤ 6 * primorial q - 1 ∧ IsOpen q N ∧
      (∀ M, M % 6 = 5 → M < N → ¬ IsOpen q M) ∧ N.Prime ∧ q < N := by
  classical
  have hex : ∃ N, N % 6 = 5 ∧ IsOpen q N :=
    ⟨6 * primorial q - 1, top_left_mod q, top_left_open q⟩
  have hspec := Nat.find_spec hex
  have hmin : ∀ M, M % 6 = 5 → M < Nat.find hex → ¬ IsOpen q M := by
    intro M hM hlt hMo
    exact Nat.find_min hex hlt ⟨hM, hMo⟩
  have hfp := first_open_left_prime hspec.1 hspec.2 hmin
  exact ⟨Nat.find hex, hspec.1, Nat.find_min' hex ⟨top_left_mod q, top_left_open q⟩, hspec.2, hmin,
    hfp.1, hfp.2⟩

/-- Above every `q` there is a prime of the form `6n - 1`. -/
theorem left_primes_unbounded (q : ℕ) : ∃ p : ℕ, p.Prime ∧ q < p ∧ p % 6 = 5 := by
  obtain ⟨N, h5, -, -, -, hp, hq⟩ := left_walk_lands q
  exact ⟨N, hp, hq, h5⟩

/-- The factor step fails for right numbers: on the machine `3` the right number `25` is open, is
not prime, and its only right factors are `1` and `25`. -/
theorem right_factor_step_fails :
    IsOpen 3 25 ∧ 25 % 6 = 1 ∧ ¬ (25 : ℕ).Prime ∧
      ∀ d : ℕ, d ∣ 25 → d % 6 = 1 → d = 1 ∨ d = 25 := by
  have key1 : ∀ p, p ≤ 3 → p ∣ 25 → p ≤ 1 := by decide
  have key2 : ∀ d, d ≤ 25 → d ∣ 25 → d % 6 = 1 → d = 1 ∨ d = 25 := by decide
  refine ⟨?_, by decide, ?_, ?_⟩
  · intro p hp hp3 hdvd
    have h1 := key1 p hp3 hdvd
    have h2 := hp.two_le
    omega
  · intro h
    have h5 := h.eq_one_or_self_of_dvd 5 ⟨5, by norm_num⟩
    omega
  · intro d hd h6
    exact key2 d (Nat.le_of_dvd (by norm_num) hd) hd h6

/-- Inside the window an open number above `1` is prime: its least prime factor is above `q`, and a
number that is not prime is at least the square of its least prime factor. -/
theorem open_lt_sq_prime {q N : ℕ} (h1 : 1 < N) (hopen : IsOpen q N) (hlt : N < (q + 1) ^ 2) :
    N.Prime := by
  by_contra hnp
  have hmf : (N.minFac).Prime := Nat.minFac_prime (by omega)
  have hq : q < N.minFac := by
    by_contra hcon
    exact hopen N.minFac hmf (by omega) (Nat.minFac_dvd N)
  have hsq : N.minFac ^ 2 ≤ N := Nat.minFac_sq_le_self (by omega) hnp
  have hpow : (q + 1) ^ 2 ≤ N.minFac ^ 2 := Nat.pow_le_pow_left (by omega) 2
  exact absurd hlt (not_lt.mpr (le_trans hpow hsq))

end LeftPrimeWalk
