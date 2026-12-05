import Mathlib
import GearColumnRun

/-!
# Exhaustive checks for the pair classes (5, 7) and (11, 13) (clean room node R.2.5, 2026-11-22)

The two finite checks over the periods 35 and 143, kept in their own file. The strike is
evaluated as a Boolean on natural numbers (`strB`) so the kernel computes with its native
natural-number arithmetic; `struck_nat_iff` carries the result back to `Struck`.
-/

namespace GearColumnRun

/-- Row `h` strikes position `p`, as a Boolean on natural numbers. -/
def strB (h p : ℕ) : Bool := p * (6 * p - 1) * (6 * p + 1) % h == 0

theorem struck_nat_iff (h p : ℕ) : Struck h (p : ℤ) ↔ strB h p = true := by
  unfold Struck strB
  rw [beq_iff_eq, ← Nat.dvd_iff_mod_eq_zero]
  rcases Nat.eq_zero_or_pos p with rfl | hp
  · simp
  · have e : ((p * (6 * p - 1) * (6 * p + 1) : ℕ) : ℤ) = (p : ℤ) * (6 * p - 1) * (6 * p + 1) := by
      push_cast [Nat.cast_sub (by omega : 1 ≤ 6 * p)]
      ring
    rw [← e, Int.natCast_dvd_natCast]

theorem pair_5_7_le_bool :
    ∀ r : ℕ, r < 35 → ∃ i : ℕ, i < 9 ∧ strB 5 (r + i) = false ∧ strB 7 (r + i) = false := by
  decide +kernel

theorem pair_11_13_le_bool :
    ∀ r : ℕ, r < 143 → ∃ i : ℕ, i < 7 ∧ strB 11 (r + i) = false ∧ strB 13 (r + i) = false := by
  decide +kernel

theorem pair_5_7_le_nat : ∀ r : ℕ, r < 35 →
    ¬ (∀ i : ℕ, i < 9 → Struck 5 ((r : ℤ) + i) ∨ Struck 7 ((r : ℤ) + i)) := by
  intro r hr H
  obtain ⟨i, hi, a, b⟩ := pair_5_7_le_bool r hr
  have c : ((r + i : ℕ) : ℤ) = (r : ℤ) + i := by push_cast; ring
  rcases H i hi with H' | H'
  · rw [← c, struck_nat_iff] at H'; simp [H'] at a
  · rw [← c, struck_nat_iff] at H'; simp [H'] at b

theorem pair_11_13_le_nat : ∀ r : ℕ, r < 143 →
    ¬ (∀ i : ℕ, i < 7 → Struck 11 ((r : ℤ) + i) ∨ Struck 13 ((r : ℤ) + i)) := by
  intro r hr H
  obtain ⟨i, hi, a, b⟩ := pair_11_13_le_bool r hr
  have c : ((r + i : ℕ) : ℤ) = (r : ℤ) + i := by push_cast; ring
  rcases H i hi with H' | H'
  · rw [← c, struck_nat_iff] at H'; simp [H'] at a
  · rw [← c, struck_nat_iff] at H'; simp [H'] at b

theorem run_of_bool (h k r n : ℕ)
    (hB : ∀ i : ℕ, i < n → strB h (r + i) = true ∨ strB k (r + i) = true) :
    ∀ i : ℕ, i < n → Struck h ((r : ℤ) + i) ∨ Struck k ((r : ℤ) + i) := by
  intro i hi
  have c : ((r + i : ℕ) : ℤ) = (r : ℤ) + i := by push_cast; ring
  rw [← c, struck_nat_iff, struck_nat_iff]
  exact hB i hi

/-- Rows 5 and 7 strike the run of eight `4, ..., 11`. -/
theorem pair_5_7_run : ∀ i : ℕ, i < 8 → Struck 5 ((4 : ℤ) + i) ∨ Struck 7 ((4 : ℤ) + i) := by
  have := run_of_bool 5 7 4 8 (by decide +kernel)
  simpa using this

/-- Rows 11 and 13 strike the run of six `63, ..., 68`. -/
theorem pair_11_13_run :
    ∀ i : ℕ, i < 6 → Struck 11 ((63 : ℤ) + i) ∨ Struck 13 ((63 : ℤ) + i) := by
  have := run_of_bool 11 13 63 6 (by decide +kernel)
  simpa using this

end GearColumnRun
