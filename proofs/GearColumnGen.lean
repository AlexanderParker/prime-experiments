import Mathlib
import GearColumnRun

/-!
# The generator of struck runs, the stretch length, and the residue form of a stretch
(clean room nodes R.2.4, R.4, 2026-11-21)

* `pair_generator` (law C9): for a prime row `h ≥ 5` and every integer `d`, some `x` has row
  `h` striking `x` and `x + d` exactly when `h ∣ (6d - 2)(6d - 1)(6d)(6d + 1)(6d + 2)`.
* `sparse_row`, `sparse_run`: a row `h > 6d + 2` never strikes `x` and `x + d`; a row
  `h + 4 > 6L` strikes a run of length `L` at most once.
* `sq_sub_one_24`, `stretch_length` (law C10): `24 ∣ h² - 1`; the stretch of row `h` has
  length `(h' - h)(h' + h)/6`, a multiple of 4.
* `struck_iff_triple`, `stretch_row_residue`: row `k ≥ 5` strikes `p` exactly when it divides
  `(6p - 1)(6p)(6p + 1)`; on the stretch, position `s + i` with `6s + 1 = h²` is struck by `k`
  exactly when `k ∣ (h² + 6i - 2)(h² + 6i - 1)(h² + 6i)`.
-/

namespace GearColumnRun

open GearColumnThree

theorem struck_of_cases {h : ℕ} {x : ℤ}
    (H : (x : ZMod h) = 0 ∨ 6 * (x : ZMod h) - 1 = 0 ∨ 6 * (x : ZMod h) + 1 = 0) :
    Struck h x := by
  rw [struck_zmod]
  rcases H with H | H | H <;> simp [H]

/-! ## The generator -/

theorem pair_generator (h : ℕ) [Fact h.Prime] (h5 : 5 ≤ h) (d : ℤ) :
    (∃ x : ℤ, Struck h x ∧ Struck h (x + d)) ↔
      (h : ℤ) ∣ (6 * d - 2) * (6 * d - 1) * (6 * d) * (6 * d + 1) * (6 * d + 2) := by
  have h6 := six_ne_zero h h5
  rw [← ZMod.intCast_zmod_eq_zero_iff_dvd]
  push_cast
  constructor
  · rintro ⟨x, H1, H2⟩
    rw [struck_zmod] at H1 H2
    push_cast at H2
    simp only [mul_eq_zero] at H1 H2
    rcases H1 with (A | A) | A <;> rcases H2 with (B | B) | B
    · have hD : 6 * (d : ZMod h) = 0 := by linear_combination 6 * B - 6 * A
      rw [hD]; ring
    · have hD : 6 * (d : ZMod h) = 1 := by linear_combination B - 6 * A
      rw [hD]; ring
    · have hD : 6 * (d : ZMod h) = -1 := by linear_combination B - 6 * A
      rw [hD]; ring
    · have hD : 6 * (d : ZMod h) = -1 := by linear_combination 6 * B - A
      rw [hD]; ring
    · have hD : 6 * (d : ZMod h) = 0 := by linear_combination B - A
      rw [hD]; ring
    · have hD : 6 * (d : ZMod h) = -2 := by linear_combination B - A
      rw [hD]; ring
    · have hD : 6 * (d : ZMod h) = 1 := by linear_combination 6 * B - A
      rw [hD]; ring
    · have hD : 6 * (d : ZMod h) = 2 := by linear_combination B - A
      rw [hD]; ring
    · have hD : 6 * (d : ZMod h) = 0 := by linear_combination B - A
      rw [hD]; ring
  · intro H
    simp only [mul_eq_zero] at H
    set u : ZMod h := (6 : ZMod h)⁻¹ with hu
    have hu6 : 6 * u = 1 := mul_inv_cancel₀ h6
    have cu : (((u.val : ℕ) : ℤ) : ZMod h) = u := by
      rw [Int.cast_natCast, ZMod.natCast_zmod_val]
    have cnu : ((((-u).val : ℕ) : ℤ) : ZMod h) = -u := by
      rw [Int.cast_natCast, ZMod.natCast_zmod_val]
    rcases H with (((H | H) | H) | H) | H
    · refine ⟨(((-u).val : ℕ) : ℤ), struck_of_cases ?_, struck_of_cases ?_⟩
      · right; right; rw [cnu]; linear_combination (-1 : ZMod h) * hu6
      · push_cast; rw [ZMod.natCast_zmod_val]; right; left
        linear_combination (-1 : ZMod h) * hu6 + H
    · refine ⟨0, struck_of_cases ?_, struck_of_cases ?_⟩
      · left; simp
      · push_cast; right; left; rw [zero_add]; exact H
    · refine ⟨0, struck_of_cases ?_, struck_of_cases ?_⟩
      · left; simp
      · push_cast; left; rw [zero_add]
        rcases H with H' | H'
        · exact absurd H' h6
        · exact H'
    · refine ⟨0, struck_of_cases ?_, struck_of_cases ?_⟩
      · left; simp
      · push_cast; right; right; rw [zero_add]; exact H
    · refine ⟨((u.val : ℕ) : ℤ), struck_of_cases ?_, struck_of_cases ?_⟩
      · right; left; rw [cu]; linear_combination hu6
      · push_cast; rw [ZMod.natCast_zmod_val]; right; right; linear_combination hu6 + H

/-- A row larger than `6d + 2` never strikes two positions at distance `d`. -/
theorem sparse_row (h : ℕ) (hp : h.Prime) (d : ℤ) (hd : 0 < d) (hbig : 6 * d + 2 < h) (x : ℤ) :
    ¬ (Struck h x ∧ Struck h (x + d)) := by
  have : Fact h.Prime := ⟨hp⟩
  have h5 : 5 ≤ h := by omega
  intro H
  have hdv := (pair_generator h h5 d).mp ⟨x, H⟩
  have hpz : Prime (h : ℤ) := Nat.prime_iff_prime_int.mp hp
  have key : ∀ f : ℤ, 0 < f → f < h → ¬ (h : ℤ) ∣ f := fun f h0 h1 hf => by
    have := Int.le_of_dvd h0 hf; omega
  rcases hpz.dvd_mul.mp hdv with H1 | H1
  · rcases hpz.dvd_mul.mp H1 with H2 | H2
    · rcases hpz.dvd_mul.mp H2 with H3 | H3
      · rcases hpz.dvd_mul.mp H3 with H4 | H4
        · exact key _ (by omega) (by omega) H4
        · exact key _ (by omega) (by omega) H4
      · exact key _ (by omega) (by omega) H3
    · exact key _ (by omega) (by omega) H2
  · exact key _ (by omega) (by omega) H1

/-- A row with `6L < h + 4` strikes a run of length `L` at most once. -/
theorem sparse_run (h : ℕ) (hp : h.Prime) (L : ℕ) (hL : 6 * (L : ℤ) < h + 4) (x : ℤ)
    (i j : ℕ) (hij : i < j) (hj : j < L) :
    ¬ (Struck h (x + i) ∧ Struck h (x + j)) := by
  intro H
  have := sparse_row h hp ((j : ℤ) - i) (by omega) (by omega) (x + i)
  apply this
  rw [show x + (i : ℤ) + ((j : ℤ) - i) = x + j by ring]
  exact H

/-! ## The stretch length -/

theorem sq_sub_one_24 {h : ℕ} (hp : h.Prime) (h5 : 5 ≤ h) : 24 ∣ h * h - 1 := by
  have h2 : h % 2 = 1 := by
    by_contra H
    rcases hp.eq_one_or_self_of_dvd 2 (Nat.dvd_of_mod_eq_zero (by omega)) with H' | H' <;> omega
  have h3 : h % 3 ≠ 0 := by
    intro H
    rcases hp.eq_one_or_self_of_dvd 3 (Nat.dvd_of_mod_eq_zero H) with H' | H' <;> omega
  have hr : h * h % 24 = 1 := by
    rw [Nat.mul_mod]
    have : h % 24 < 24 := Nat.mod_lt _ (by norm_num)
    have a2 : h % 24 % 2 = 1 := by omega
    have a3 : h % 24 % 3 ≠ 0 := by omega
    generalize h % 24 = r at this a2 a3
    interval_cases r <;> simp_all
  have : 1 ≤ h * h := by nlinarith
  omega

/-- Law C10: the stretch of row `h` (next prime `h'`) has length `(h' - h)(h' + h)/6`, and the
length is a multiple of 4. -/
theorem stretch_length {h h' : ℕ} (hp : h.Prime) (hp' : h'.Prime) (h5 : 5 ≤ h) (hlt : h < h') :
    6 * ((h' * h' - 1) / 6 - (h * h - 1) / 6) = (h' - h) * (h' + h) ∧
      4 ∣ (h' * h' - 1) / 6 - (h * h - 1) / 6 := by
  obtain ⟨a, ha⟩ := sq_sub_one_24 hp h5
  obtain ⟨b, hb⟩ := sq_sub_one_24 hp' (by omega)
  have hsq : h * h < h' * h' := Nat.mul_self_lt_mul_self hlt
  have e : (h' - h) * (h' + h) = h' * h' - h * h := by
    rw [Nat.mul_self_sub_mul_self_eq, Nat.mul_comm]
  rw [e]
  have h1 : 1 ≤ h * h := by nlinarith
  generalize h * h = X at *
  generalize h' * h' = Y at *
  constructor
  · omega
  · exact ⟨b - a, by omega⟩

/-! ## The residue form of a stretch -/

theorem struck_iff_triple (k : ℕ) [Fact k.Prime] (h5 : 5 ≤ k) (p : ℤ) :
    Struck k p ↔ (k : ℤ) ∣ (6 * p - 1) * (6 * p) * (6 * p + 1) := by
  rw [struck_zmod, ← ZMod.intCast_zmod_eq_zero_iff_dvd]
  push_cast
  rw [show (6 * (p : ZMod k) - 1) * (6 * (p : ZMod k)) * (6 * (p : ZMod k) + 1) =
      6 * ((p : ZMod k) * (6 * (p : ZMod k) - 1) * (6 * (p : ZMod k) + 1)) by ring,
    mul_eq_zero]
  simp [six_ne_zero k h5]

/-- On the stretch of row `h` (start `s`, `6s + 1 = h²`), row `k ≥ 5` strikes position `s + i`
exactly when it divides the three consecutive numbers `h² + 6i - 2, h² + 6i - 1, h² + 6i`. -/
theorem stretch_row_residue (k : ℕ) [Fact k.Prime] (h5 : 5 ≤ k) {s h : ℤ}
    (hs : 6 * s + 1 = h * h) (i : ℤ) :
    Struck k (s + i) ↔
      (k : ℤ) ∣ (h * h + 6 * i - 2) * (h * h + 6 * i - 1) * (h * h + 6 * i) := by
  rw [struck_iff_triple k h5]
  have e1 : 6 * (s + i) - 1 = h * h + 6 * i - 2 := by linarith
  have e2 : 6 * (s + i) = h * h + 6 * i - 1 := by linarith
  have e3 : 6 * (s + i) + 1 = h * h + 6 * i := by linarith
  rw [e1, e3, e2]


end GearColumnRun
