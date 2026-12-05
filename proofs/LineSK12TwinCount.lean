import LineSK6Band

/-!
# Line S, K12: the four-case count of a band in two teeth (L3 of session 57)

A band `(y1, y2]` with `y1 ≤ y2` and `6 L + 1` below the square of every prime above `y2`.  A column
`n` (`1 ≤ n ≤ L`) is fixed for the band when both `6 n - 1` and `6 n + 1` are band-free.  Each of the
two is either `y1`-smooth (`s`) or a `y1`-smooth number times one prime above `y2` (`t`), never both.

* `bandFree_iff`: band-free iff `s` or `t` (for the numbers `6 n ∓ 1`, `1 ≤ n ≤ L`).
* `four_case`: `C = N(s, s) + N(s, t) + N(t, s) + N(t, t)`.
-/

open Finset

namespace LineS

def SmoothTimesPrime (y1 y2 N : ℕ) : Prop := ∃ s t, N = s * t ∧ Smooth y1 s ∧ t.Prime ∧ y2 < t

theorem bandFree_of_smooth (y1 y2 N : ℕ) (h : Smooth y1 N) : BandFree y1 y2 N := by
  intro p hp hd hb
  have := h p hp hd
  omega

theorem bandFree_of_stp (y1 y2 N : ℕ) (h : SmoothTimesPrime y1 y2 N) : BandFree y1 y2 N := by
  obtain ⟨s, t, rfl, hs, ht, hty⟩ := h
  intro p hp hd hb
  rcases (Nat.Prime.dvd_mul hp).mp hd with h1 | h1
  · have := hs p hp h1; omega
  · have := (Nat.prime_dvd_prime_iff_eq hp ht).mp h1; omega

theorem not_smooth_and_stp (y1 y2 N : ℕ) (hy : y1 ≤ y2) : ¬ (Smooth y1 N ∧ SmoothTimesPrime y1 y2 N) := by
  rintro ⟨h1, ⟨s, t, rfl, _, ht, hty⟩⟩
  exact not_smooth_mul y1 s t ht (by omega) h1

theorem bandFree_iff (y1 y2 L n : ℕ) (hL : ∀ p, p.Prime → y2 < p → 6 * L + 1 < p ^ 2) (hn1 : 1 ≤ n)
    (hnL : n ≤ L) (N : ℕ) (hN : N = 6 * n - 1 ∨ N = 6 * n + 1) :
    BandFree y1 y2 N ↔ Smooth y1 N ∨ SmoothTimesPrime y1 y2 N := by
  constructor
  · intro hb
    exact band_twin y1 y2 L n hL hn1 hnL N hN hb
  · rintro (h | h)
    · exact bandFree_of_smooth y1 y2 N h
    · exact bandFree_of_stp y1 y2 N h

open scoped Classical in
/-- The four-case count. -/
theorem four_case (y1 y2 L : ℕ) (hy : y1 ≤ y2) (hL : ∀ p, p.Prime → y2 < p → 6 * L + 1 < p ^ 2) :
    ((Icc 1 L).filter (fun n => BandFree y1 y2 (6 * n - 1) ∧ BandFree y1 y2 (6 * n + 1))).card
      = ((Icc 1 L).filter (fun n => Smooth y1 (6 * n - 1) ∧ Smooth y1 (6 * n + 1))).card
        + ((Icc 1 L).filter (fun n => Smooth y1 (6 * n - 1) ∧ SmoothTimesPrime y1 y2 (6 * n + 1))).card
        + ((Icc 1 L).filter (fun n => SmoothTimesPrime y1 y2 (6 * n - 1) ∧ Smooth y1 (6 * n + 1))).card
        + ((Icc 1 L).filter (fun n => SmoothTimesPrime y1 y2 (6 * n - 1)
            ∧ SmoothTimesPrime y1 y2 (6 * n + 1))).card := by
  have hfix : (Icc 1 L).filter (fun n => BandFree y1 y2 (6 * n - 1) ∧ BandFree y1 y2 (6 * n + 1))
      = (Icc 1 L).filter (fun n => (Smooth y1 (6 * n - 1) ∨ SmoothTimesPrime y1 y2 (6 * n - 1))
          ∧ (Smooth y1 (6 * n + 1) ∨ SmoothTimesPrime y1 y2 (6 * n + 1))) := by
    apply Finset.filter_congr
    intro n hn
    rw [Finset.mem_Icc] at hn
    rw [bandFree_iff y1 y2 L n hL hn.1 hn.2 _ (Or.inl rfl),
      bandFree_iff y1 y2 L n hL hn.1 hn.2 _ (Or.inr rfl)]
  rw [hfix]
  simp only [Finset.card_filter]
  rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro n _
  have h1 := not_smooth_and_stp y1 y2 (6 * n - 1) hy
  have h2 := not_smooth_and_stp y1 y2 (6 * n + 1) hy
  by_cases ha : Smooth y1 (6 * n - 1) <;> by_cases hb : SmoothTimesPrime y1 y2 (6 * n - 1) <;>
    by_cases hc : Smooth y1 (6 * n + 1) <;> by_cases he : SmoothTimesPrime y1 y2 (6 * n + 1) <;>
    simp_all

end LineS
