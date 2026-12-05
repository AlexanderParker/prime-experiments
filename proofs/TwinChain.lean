import Mathlib.Data.Nat.Prime.Basic
import Mathlib.Tactic.NormNum.Prime

/-!
# The twin chain

If for every twin pair `(h, h + 2)` the twin stretch `[h * h, (h + 2) * (h + 2))` holds a twin pair
(upper member in that range), then twin pairs are unbounded: for every `N` there is a twin pair
`(y, y + 2)` with `N < y`.
-/

namespace TwinChain

/-- S2 at the twin rows: every twin pair `(h, h + 2)` has a twin pair in its stretch. -/
def TwinRowStretches : Prop :=
  ∀ h, h.Prime → (h + 2).Prime →
    ∃ y, y.Prime ∧ (y + 2).Prime ∧ h * h ≤ y + 2 ∧ y + 2 < (h + 2) * (h + 2)

/-- The twin chain: S2 at the twin rows gives a twin pair above every bound. -/
theorem twins_unbounded (H : TwinRowStretches) : ∀ N, ∃ y, N < y ∧ y.Prime ∧ (y + 2).Prime := by
  intro N
  induction N with
  | zero => exact ⟨3, by norm_num, by norm_num, by norm_num⟩
  | succ N ih =>
    obtain ⟨y, hNy, hy, hy2⟩ := ih
    have h3 : 3 ≤ y := by
      have h2 := hy.two_le
      rcases Nat.lt_or_ge y 3 with hlt | hge
      · have hy_eq : y = 2 := by omega
        subst hy_eq
        norm_num at hy2
      · exact hge
    obtain ⟨y', hy', hy'2, hlo, _⟩ := H y hy hy2
    have h3y : 3 * y ≤ y * y := Nat.mul_le_mul_right y h3
    exact ⟨y', by omega, hy', hy'2⟩

end TwinChain
