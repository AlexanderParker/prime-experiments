import Mathlib.NumberTheory.Primorial

/-!
# The one-tooth walk

The one-tooth machine `q`: the rows are the primes `p ≤ q`; row `p` strikes column `n` exactly
when `p ∣ n`; the period is `primorial q`.

* `home_open`: column 1 is open on every machine.
* `mirror_open`: column `q# - 1`, the image of column 1 under the flip on the period, is open.
* `first_open_prime`: if `m > 1` is open and no column strictly between 1 and `m` is open, then `m`
  is prime and `m > q`.  No window is used: the least prime factor of `m` is itself an open column
  at most `m`.
* `walk_lands`: for `q ≥ 3` the first open column after 1 exists, is at most `q# - 1`, is prime, is
  above `q`, and is the least prime above `q`.

Prior art: Euclid; the sieve of Eratosthenes.
-/

namespace OnePrimeWalk

/-- Column `n` is open on the machine `q`: no prime `p ≤ q` divides `n`. -/
def IsOpen (q n : ℕ) : Prop := ∀ p : ℕ, p.Prime → p ≤ q → ¬ p ∣ n

/-- Home: column 1 is open on every machine (a row striking it would divide 1). -/
theorem home_open (q : ℕ) : IsOpen q 1 := by
  intro p hp _ hdvd
  exact hp.one_lt.ne' (Nat.dvd_one.mp hdvd)

/-- The mirror of home: column `q# - 1` is open. -/
theorem mirror_open (q : ℕ) : IsOpen q (primorial q - 1) := by
  intro p hp hpq hdvd
  have h1 : p ∣ primorial q := hp.dvd_primorial_iff.mpr hpq
  have hpos : 0 < primorial q := primorial_pos q
  have h2 : p ∣ primorial q - (primorial q - 1) := Nat.dvd_sub h1 hdvd
  have h3 : primorial q - (primorial q - 1) = 1 := by omega
  rw [h3] at h2
  exact hp.one_lt.ne' (Nat.dvd_one.mp h2)

/-- The first open column after home is a prime above `q`.  No window is used. -/
theorem first_open_prime {q m : ℕ} (hm : 1 < m) (hopen : IsOpen q m)
    (hfirst : ∀ k, 1 < k → k < m → ¬ IsOpen q k) : m.Prime ∧ q < m := by
  have hr : (m.minFac).Prime := Nat.minFac_prime (by omega)
  have hrm : m.minFac ∣ m := Nat.minFac_dvd m
  have hropen : IsOpen q m.minFac := by
    intro p hp hpq hdvd
    have hpr : p = m.minFac := (Nat.prime_dvd_prime_iff_eq hp hr).mp hdvd
    apply hopen p hp hpq
    rw [hpr]
    exact hrm
  have hle : m.minFac ≤ m := Nat.minFac_le (by omega)
  have heq : m.minFac = m := by
    rcases Nat.lt_or_ge m.minFac m with hlt | hge
    · exact absurd hropen (hfirst _ hr.one_lt hlt)
    · omega
  have hprime : m.Prime := Nat.prime_def_minFac.mpr ⟨by omega, heq⟩
  refine ⟨hprime, ?_⟩
  by_contra hcon
  exact hopen m hprime (by omega) (dvd_refl m)

/-- The walk from home lands: for `q ≥ 3` the first open column after 1 exists, is at most
`q# - 1`, is prime, is above `q`, and is the least prime above `q`. -/
theorem walk_lands {q : ℕ} (hq : 3 ≤ q) :
    ∃ m, 1 < m ∧ m ≤ primorial q - 1 ∧ IsOpen q m ∧ (∀ k, 1 < k → k < m → ¬ IsOpen q k) ∧
      m.Prime ∧ q < m ∧ ∀ p, p.Prime → q < p → m ≤ p := by
  classical
  have h2 : (2 : ℕ) ∣ primorial q := Nat.prime_two.dvd_primorial_iff.mpr (by omega)
  have h3 : (3 : ℕ) ∣ primorial q := Nat.prime_three.dvd_primorial_iff.mpr hq
  have h6 : 6 ≤ primorial q := by
    have h23 : 2 * 3 ∣ primorial q := Nat.Coprime.mul_dvd_of_dvd_of_dvd (by decide) h2 h3
    exact Nat.le_of_dvd (primorial_pos q) h23
  have hex : ∃ k, 1 < k ∧ IsOpen q k := ⟨primorial q - 1, by omega, mirror_open q⟩
  have hspec := Nat.find_spec hex
  have hmin : ∀ k, 1 < k → k < Nat.find hex → ¬ IsOpen q k := by
    intro k hk1 hkm hko
    exact Nat.find_min hex hkm ⟨hk1, hko⟩
  have hfp := first_open_prime hspec.1 hspec.2 hmin
  refine ⟨Nat.find hex, hspec.1, ?_, hspec.2, hmin, hfp.1, hfp.2, ?_⟩
  · exact Nat.find_min' hex ⟨by omega, mirror_open q⟩
  · intro p hp hqp
    apply Nat.find_min' hex
    refine ⟨hp.one_lt, ?_⟩
    intro r hr hrq hdvd
    have hrp : r = p := (Nat.prime_dvd_prime_iff_eq hr hp).mp hdvd
    omega

end OnePrimeWalk
