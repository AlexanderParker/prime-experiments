import Mathlib
import GearColumnRun

/-!
# Pairs of rows (clean room node R.2.2, 2026-11-21)

* `row_no_gap_two`: a row `h ≥ 17` never strikes both `p` and `p + 2`
  (the obstruction is `h ∣ 2, 10, 11, 12, 13` or `14`).
* `row_no_gap_four`: a row `k ≥ 11` strikes both `p - 2` and `p + 2` only for `k = 11, 13, 23`
  (the obstruction is `k ∣ 4, 22, 23, 24, 25` or `26`).
* `pair_run_le_two`: two rows `h, k ≥ 17` never strike three positions in a row.
* `pair_run_two`: two distinct rows strike a run of two, `p` by `h` and `p + 1` by `k`.
-/

namespace GearColumnRun

theorem row_no_gap_two (h : ℕ) [Fact h.Prime] (h17 : 17 ≤ h) (p : ℤ) :
    ¬ (Struck h p ∧ Struck h (p + 2)) := by
  rintro ⟨H1, H2⟩
  rw [struck_zmod] at H1 H2
  push_cast at H2
  set x : ZMod h := (p : ZMod h)
  simp only [mul_eq_zero] at H1 H2
  have s2 := small_ne (h := h) (k := 2) (by norm_num) (by omega)
  have s10 := small_ne (h := h) (k := 10) (by norm_num) (by omega)
  have s11 := small_ne (h := h) (k := 11) (by norm_num) (by omega)
  have s12 := small_ne (h := h) (k := 12) (by norm_num) (by omega)
  have s13 := small_ne (h := h) (k := 13) (by norm_num) (by omega)
  have s14 := small_ne (h := h) (k := 14) (by norm_num) (by omega)
  push_cast at s2 s10 s11 s12 s13 s14
  rcases H1 with (A | A) | A <;> rcases H2 with (B | B) | B
  · exact s2 (by linear_combination B - A)
  · exact s11 (by linear_combination B - 6 * A)
  · exact s13 (by linear_combination B - 6 * A)
  · exact s13 (by linear_combination 6 * B - A)
  · exact s12 (by linear_combination B - A)
  · exact s14 (by linear_combination B - A)
  · exact s11 (by linear_combination 6 * B - A)
  · exact s10 (by linear_combination B - A)
  · exact s12 (by linear_combination B - A)

theorem row_no_gap_four (k : ℕ) [Fact k.Prime] (h11 : 11 ≤ k) (hk : k ≠ 11 ∧ k ≠ 13 ∧ k ≠ 23)
    (p : ℤ) : ¬ (Struck k (p - 2) ∧ Struck k (p + 2)) := by
  rintro ⟨H1, H2⟩
  rw [struck_zmod] at H1 H2
  push_cast at H1 H2
  set x : ZMod k := (p : ZMod k)
  simp only [mul_eq_zero] at H1 H2
  -- the six possible constants
  have c4 : (4 : ZMod k) ≠ 0 := by
    have := small_ne (h := k) (k := 4) (by norm_num) (by omega); push_cast at this; exact this
  have c22 : (22 : ZMod k) ≠ 0 := by
    intro H
    have H' : ((22 : ℕ) : ZMod k) = 0 := by exact_mod_cast H
    rw [ZMod.natCast_eq_zero_iff] at H'
    have hkp : k.Prime := Fact.out
    have : k ∣ 2 * 11 := H'
    rcases (Nat.Prime.dvd_mul hkp).mp this with H2 | H2
    · have := Nat.le_of_dvd (by norm_num) H2; omega
    · exact hk.1 ((Nat.prime_dvd_prime_iff_eq hkp (by norm_num)).mp H2)
  have c23 : (23 : ZMod k) ≠ 0 := by
    intro H
    have H' : ((23 : ℕ) : ZMod k) = 0 := by exact_mod_cast H
    rw [ZMod.natCast_eq_zero_iff] at H'
    exact hk.2.2 ((Nat.prime_dvd_prime_iff_eq Fact.out (by norm_num)).mp H')
  have c24 : (24 : ZMod k) ≠ 0 := by
    intro H
    have H' : ((24 : ℕ) : ZMod k) = 0 := by exact_mod_cast H
    rw [ZMod.natCast_eq_zero_iff] at H'
    have hkp : k.Prime := Fact.out
    have : k ∣ 2 ^ 3 * 3 := H'
    rcases (Nat.Prime.dvd_mul hkp).mp this with H2 | H2
    · have := hkp.dvd_of_dvd_pow H2; have := Nat.le_of_dvd (by norm_num) this; omega
    · have := Nat.le_of_dvd (by norm_num) H2; omega
  have c25 : (25 : ZMod k) ≠ 0 := by
    intro H
    have H' : ((25 : ℕ) : ZMod k) = 0 := by exact_mod_cast H
    rw [ZMod.natCast_eq_zero_iff] at H'
    have hkp : k.Prime := Fact.out
    have : k ∣ 5 ^ 2 := H'
    have := hkp.dvd_of_dvd_pow this; have := Nat.le_of_dvd (by norm_num) this; omega
  have c26 : (26 : ZMod k) ≠ 0 := by
    intro H
    have H' : ((26 : ℕ) : ZMod k) = 0 := by exact_mod_cast H
    rw [ZMod.natCast_eq_zero_iff] at H'
    have hkp : k.Prime := Fact.out
    have : k ∣ 2 * 13 := H'
    rcases (Nat.Prime.dvd_mul hkp).mp this with H2 | H2
    · have := Nat.le_of_dvd (by norm_num) H2; omega
    · exact hk.2.1 ((Nat.prime_dvd_prime_iff_eq hkp (by norm_num)).mp H2)
  rcases H1 with (A | A) | A <;> rcases H2 with (B | B) | B
  · exact c4 (by linear_combination B - A)
  · exact c23 (by linear_combination B - 6 * A)
  · exact c25 (by linear_combination B - 6 * A)
  · exact c25 (by linear_combination 6 * B - A)
  · exact c24 (by linear_combination B - A)
  · exact c26 (by linear_combination B - A)
  · exact c23 (by linear_combination 6 * B - A)
  · exact c22 (by linear_combination B - A)
  · exact c24 (by linear_combination B - A)

/-- Two rows `h, k ≥ 17` never strike three positions in a row. -/
theorem pair_run_le_two (h k : ℕ) [Fact h.Prime] [Fact k.Prime] (hh : 17 ≤ h) (hk : 17 ≤ k)
    (p : ℤ) :
    ¬ ((Struck h p ∨ Struck k p) ∧ (Struck h (p + 1) ∨ Struck k (p + 1)) ∧
      (Struck h (p + 2) ∨ Struck k (p + 2))) := by
  rintro ⟨A, B, C⟩
  have nh1 := row_no_two h (by omega)
  have nk1 := row_no_two k (by omega)
  have nh2 := row_no_gap_two h hh p
  have nk2 := row_no_gap_two k hk p
  have e1 : p + 1 + 1 = p + 2 := by ring
  rcases A with A | A <;> rcases B with B | B
  · exact nh1 p ⟨A, B⟩
  · rcases C with C | C
    · exact nh2 ⟨A, C⟩
    · exact nk1 (p + 1) ⟨B, by rw [e1]; exact C⟩
  · rcases C with C | C
    · exact nh1 (p + 1) ⟨B, by rw [e1]; exact C⟩
    · exact nk2 ⟨A, C⟩
  · exact nk1 p ⟨A, B⟩

/-- Two distinct prime rows strike a run of two: `p` by `h`, `p + 1` by `k`. -/
theorem pair_run_two (h k : ℕ) (hh : h.Prime) (hk : k.Prime) (hne : h ≠ k) :
    ∃ p : ℕ, Struck h p ∧ Struck k ((p : ℤ) + 1) := by
  have hco : Nat.Coprime h k := (Nat.coprime_primes hh hk).mpr hne
  let r := Nat.chineseRemainder hco 0 (k - 1)
  refine ⟨r.1, ?_, ?_⟩
  · have h1 : r.1 % h = 0 := by have := r.2.1; unfold Nat.ModEq at this; rw [this, Nat.zero_mod]
    unfold Struck
    have : (h : ℤ) ∣ (r.1 : ℤ) := Int.natCast_dvd_natCast.mpr (Nat.dvd_of_mod_eq_zero h1)
    exact Dvd.dvd.mul_right (Dvd.dvd.mul_right this _) _
  · have hk1 := hk.one_lt
    have h2 : r.1 % k = (k - 1) % k := r.2.2
    have hdv : k ∣ r.1 + 1 := by
      have : (r.1 + 1) % k = 0 := by
        rw [Nat.add_mod, h2, Nat.mod_eq_of_lt (by omega : k - 1 < k)]
        rw [Nat.mod_eq_of_lt (show 1 < k from hk1)]
        rw [show k - 1 + 1 = k by omega, Nat.mod_self]
      exact Nat.dvd_of_mod_eq_zero this
    unfold Struck
    have : (k : ℤ) ∣ (r.1 : ℤ) + 1 := by exact_mod_cast Int.natCast_dvd_natCast.mpr hdv
    exact Dvd.dvd.mul_right (Dvd.dvd.mul_right this _) _

end GearColumnRun
