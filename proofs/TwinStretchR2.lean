import Mathlib.NumberTheory.Bertrand
import Mathlib.Tactic.Linarith

/-!
# Twin stretches: the chain law R2 and the segment law C7-2

Two-tooth machine. A twin pair is `(y, y + 2)` with both prime. The twin stretch of a prime `h`
with next prime `h'` holds the twin pairs whose upper member lies in `[h * h, h' * h')`
(the columns `c` with `6c + 1` in that range; `y = 6c - 1`).

* `exists_next_prime`: the next prime after `h` exists and is at most `2 * h` (Bertrand).
* `window_of_S2` (law R2): if every twin stretch holds a twin pair, then every window
  `(q, q * q]` with `q ≥ 16` holds a twin pair.
* `member_product`, `member_prime`, `stretch_strike` (law C7-2): in the twin stretch of `h`, a
  column whose members have no prime factor below `h` is struck by row `h` exactly when one member
  is `h * m` with `m` prime, `h ≤ m`, `h * m < h' * h'`; the partner member is then prime.
-/

namespace TwinStretch

/-- `h'` is the prime that follows the prime `h`. -/
def IsNextPrime (h h' : ℕ) : Prop :=
  h.Prime ∧ h'.Prime ∧ h < h' ∧ ∀ p, p.Prime → h < p → h' ≤ p

/-- S2 at `h`: the twin stretch of `h` holds a twin pair. -/
def S2At (h h' : ℕ) : Prop :=
  ∃ y, y.Prime ∧ (y + 2).Prime ∧ h * h ≤ y + 2 ∧ y + 2 < h' * h'

/-- The next prime after a prime `h` exists and is at most `2 * h` (Bertrand's postulate). -/
theorem exists_next_prime (h : ℕ) (hh : h.Prime) : ∃ h', IsNextPrime h h' ∧ h' ≤ 2 * h := by
  classical
  obtain ⟨b, hb, hb1, hb2⟩ := Nat.exists_prime_lt_and_le_two_mul h hh.ne_zero
  have ex : ∃ p, p.Prime ∧ h < p := ⟨b, hb, hb1⟩
  refine ⟨Nat.find ex, ⟨hh, (Nat.find_spec ex).1, (Nat.find_spec ex).2, ?_⟩, ?_⟩
  · intro p hp hlt
    exact Nat.find_min' ex ⟨hp, hlt⟩
  · exact le_trans (Nat.find_min' ex ⟨hb, hb1⟩) hb2

/-- Law R2: twin pairs in every twin stretch give a twin pair in every window `(q, q * q]`,
`q ≥ 16`. The stretch used is that of a Bertrand prime above `sqrt q`. -/
theorem window_of_S2 (hS2 : ∀ h h', IsNextPrime h h' → S2At h h') (q : ℕ) (hq : 16 ≤ q) :
    ∃ y, y.Prime ∧ (y + 2).Prime ∧ q < y ∧ y + 2 ≤ q * q := by
  have hn4 : 4 ≤ Nat.sqrt q := Nat.le_sqrt.mpr (by omega)
  have hnq : Nat.sqrt q * Nat.sqrt q ≤ q := Nat.sqrt_le q
  have hqn : q < (Nat.sqrt q + 1) * (Nat.sqrt q + 1) := Nat.lt_succ_sqrt q
  obtain ⟨p, hp, hp1, hp2⟩ := Nat.exists_prime_lt_and_le_two_mul (Nat.sqrt q) (by omega)
  obtain ⟨p', hnext, hp'2⟩ := exists_next_prime p hp
  obtain ⟨y, hy, hy2, hlo, hhi⟩ := hS2 p p' hnext
  have hpp : (Nat.sqrt q + 1) * (Nat.sqrt q + 1) ≤ p * p := Nat.mul_le_mul hp1 hp1
  have h4n : 4 * Nat.sqrt q ≤ Nat.sqrt q * Nat.sqrt q := Nat.mul_le_mul_right _ hn4
  have hp'q : p' ≤ q := by omega
  have h5 : 5 ≤ p := by omega
  refine ⟨y, hy, hy2, ?_, ?_⟩
  · by_contra hcon
    have hyq : y ≤ q := by omega
    obtain ⟨s, hs⟩ : ∃ s, s = p * p := ⟨_, rfl⟩
    rw [← hs] at hpp hlo
    have hcase : y + 2 = s ∨ y + 2 = s + 1 := by omega
    rcases hcase with he | he
    · -- y + 2 = p * p is not prime
      have hd : p ∣ y + 2 := by rw [he, hs]; exact Dvd.intro p rfl
      rcases hy2.eq_one_or_self_of_dvd p hd with h1 | h1
      · omega
      · have : p * p = p := by rw [← hs, ← he, ← h1]
        nlinarith
    · -- y + 2 = p * p + 1 is even and larger than 2
      have hodd : p % 2 = 1 := by
        rcases hp.eq_two_or_odd with h2 | h2
        · omega
        · exact h2
      have hsodd : s % 2 = 1 := by
        rw [hs, Nat.mul_mod, hodd]
      have hd : 2 ∣ y + 2 := by omega
      rcases hy2.eq_one_or_self_of_dvd 2 hd with h1 | h1
      · omega
      · nlinarith
  · have : p' * p' ≤ q * q := Nat.mul_le_mul hp'q hp'q
    omega

/-- C7-2, the product member: a member divisible by `h`, with no prime factor below `h`, inside the
twin stretch of `h`, is `h * m` with `m` prime and `h ≤ m`. -/
theorem member_product (h h' y : ℕ) (h5 : 5 ≤ h) (hh' : h' ≤ 2 * h)
    (hlo : h * h ≤ y + 2) (hhi : y < h' * h') (rough : ∀ p, p.Prime → p ∣ y → h ≤ p)
    (hd : h ∣ y) : ∃ m, m.Prime ∧ h ≤ m ∧ y = h * m := by
  obtain ⟨m, rfl⟩ := hd
  have hm1 : m ≠ 1 := by
    rintro rfl
    nlinarith
  have hm0 : m ≠ 0 := by
    rintro rfl
    nlinarith
  have hmp : m.Prime := by
    by_contra hnp
    have hmin := Nat.minFac_prime hm1
    have hle : h ≤ m.minFac := rough _ hmin (Dvd.dvd.mul_left (Nat.minFac_dvd m) h)
    have hsq : m.minFac ^ 2 ≤ m := Nat.minFac_sq_le_self (Nat.pos_of_ne_zero hm0) hnp
    have hhm : h * h ≤ m := by nlinarith [Nat.mul_le_mul hle hle]
    nlinarith [Nat.mul_le_mul_left h hhm, Nat.mul_le_mul hh' hh', Nat.mul_le_mul_right (h * h) h5]
  exact ⟨m, hmp, rough m hmp (Dvd.intro_left h rfl), rfl⟩

/-- C7-2, the partner member: a member not divisible by `h`, with no prime factor below `h`, below
`h' * h'`, is prime. -/
theorem member_prime (h h' y : ℕ) (hnext : IsNextPrime h h') (hy2 : 2 ≤ y) (hhi : y < h' * h')
    (rough : ∀ p, p.Prime → p ∣ y → h ≤ p) (hnd : ¬ h ∣ y) : y.Prime := by
  by_contra hnp
  have hy1 : y ≠ 1 := by omega
  have hmin := Nat.minFac_prime hy1
  have hle : h ≤ y.minFac := rough _ hmin (Nat.minFac_dvd y)
  have hne : y.minFac ≠ h := by
    intro he
    apply hnd
    rw [← he]
    exact Nat.minFac_dvd y
  have hlt : h < y.minFac := lt_of_le_of_ne hle (Ne.symm hne)
  have h'le : h' ≤ y.minFac := hnext.2.2.2 _ hmin hlt
  have hsq : y.minFac ^ 2 ≤ y := Nat.minFac_sq_le_self (by omega) hnp
  nlinarith [Nat.mul_le_mul h'le h'le]

/-- Law C7-2: in the twin stretch of `h`, a column whose members `y`, `y + 2` have no prime factor
below `h` is struck by row `h` exactly when one member is `h * m`, `m` prime, `h ≤ m`,
`h * m < h' * h'`; the partner member is then prime. -/
theorem stretch_strike (h h' y : ℕ) (hnext : IsNextPrime h h') (h5 : 5 ≤ h)
    (hh' : h' ≤ 2 * h) (hlo : h * h ≤ y + 2) (hhi : y + 2 < h' * h')
    (rough0 : ∀ p, p.Prime → p ∣ y → h ≤ p) (rough2 : ∀ p, p.Prime → p ∣ y + 2 → h ≤ p) :
    (h ∣ y ∨ h ∣ y + 2) ↔
      ∃ m, m.Prime ∧ h ≤ m ∧ h * m < h' * h' ∧
        ((y = h * m ∧ (y + 2).Prime) ∨ (y + 2 = h * m ∧ y.Prime)) := by
  have hy23 : 23 ≤ y := by nlinarith
  constructor
  · rintro (hd | hd)
    · obtain ⟨m, hm, hhm, rfl⟩ := member_product h h' _ h5 hh' hlo (by omega) rough0 hd
      have hnd : ¬ h ∣ h * m + 2 := by
        intro h2
        have : h ∣ 2 := (Nat.dvd_add_right (Dvd.intro m rfl)).mp h2
        have := Nat.le_of_dvd (by norm_num) this
        omega
      exact ⟨m, hm, hhm, by omega,
        Or.inl ⟨rfl, member_prime h h' _ hnext (by omega) hhi rough2 hnd⟩⟩
    · obtain ⟨m, hm, hhm, he⟩ :=
        member_product h h' (y + 2) h5 hh' (by omega) hhi rough2 hd
      have hnd : ¬ h ∣ y := by
        intro h0
        have : h ∣ 2 := (Nat.dvd_add_right h0).mp hd
        have := Nat.le_of_dvd (by norm_num) this
        omega
      exact ⟨m, hm, hhm, by omega,
        Or.inr ⟨he, member_prime h h' y hnext (by omega) (by omega) rough0 hnd⟩⟩
  · rintro ⟨m, _, _, _, (⟨he, _⟩ | ⟨he, _⟩)⟩
    · exact Or.inl ⟨m, he⟩
    · exact Or.inr ⟨m, he⟩

end TwinStretch
