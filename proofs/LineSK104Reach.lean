import LineSK103Shallow

/-!
# Line S, session 143: the reach form of `highSink` at one base

`highSink n` (K97) asks for twin columns of unbounded size reached from the leg columns of `n`.
`high_reach`: it is equivalent to its reach form at one base, the form of `twin_iff_reach` (K97) with the column
taken inside the leg trees of `n`: for every `N` some column `x ≠ 0` of a leg tree all of whose reached twin
columns have size above `N`.
-/

namespace LineS

theorem high_reach (n : ℤ) :
    highSink n ↔ ∀ N : ℤ, ∃ k : ℕ, ∃ m, Tc^[k] (6 * n) = 6 * m ∧
      ∃ x, creach m x ∧ x ≠ 0 ∧ ∀ y, creach x y → sinkCol y → N < |y| := by
  constructor
  · intro h N
    obtain ⟨k, m, hm, y, hy, hr, hN⟩ := h N
    refine ⟨k, m, hm, y, hr, hy.1, ?_⟩
    intro y' hr' hy'
    rcases sink_closed hy hr' with e | e | e
    · rw [e]; exact hN
    · rw [e, abs_neg]; exact hN
    · exact absurd e hy'.1
  · intro h N
    obtain ⟨k, m, hm, x, hx, hx0, hall⟩ := h N
    obtain ⟨y, hy, hxy, -⟩ := twin_sink hx0
    exact ⟨k, m, hm, y, hy, creach_trans hx hxy, hall y hxy hy⟩

end LineS
