import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Algebra.Ring.Divisibility.Basic

/-!
# Line M: the reach of a window, the walk of one Q, the same object across rungs

Turn `(Q, m)`: the numbers `(mQ, (m + 1)Q]`; column `k` (members `6k - 1`, `6k + 1`) lies in it iff
`mQ ≤ 6k - 2` and `6k - 1 ≤ (m + 1)Q`; its rung is `y` iff `y^2 ≤ (m + 1)Q + 2 < y'^2` (`y'` the next prime).

* `reach` (RE): with `Y = y^2` odd, `Y' = y'^2 ≡ 1 (mod 6)`, `Y ≥ 25`, a window column (`6k + 1 < Y'`) lies in a turn
  of rung `y` iff `Y + 3 ≤ 12k`.
* `wk_shift`, `wk_align`, `wk_join` (WK): turn `m + 1` at local `n` is turn `m` at `n + Q`; the class mod 6 likewise;
  a row joined at `m` stays joined.
* `so_dvd`, `so_align`, `so_open` (SO): divisibility by `p` and the class mod 6 depend on the offset mod `p`, mod 6;
  offsets congruent mod every row of `R`, with the rows of `R'` absorbed, give the same open status.
-/

namespace MapWalk

/-- RE: the reach of a window by the turns of its rung. -/
theorem reach (k Y Y' : ℤ) (hY : Y % 2 = 1) (hY' : Y' % 6 = 1) (hYY : Y < Y') (hY5 : 25 ≤ Y)
    (hk : 1 ≤ k) (hwin : 6 * k + 1 < Y') :
    (∃ Q m : ℤ, 1 ≤ m ∧ m ≤ Q - 1 ∧ m * Q ≤ 6 * k - 2 ∧ 6 * k - 1 ≤ (m + 1) * Q ∧
      Y ≤ (m + 1) * Q + 2 ∧ (m + 1) * Q + 2 < Y') ↔ Y + 3 ≤ 12 * k := by
  constructor
  · rintro ⟨Q, m, hm1, hmQ, h1, h2, h3, h4⟩
    have hQ : Q ≤ m * Q := by nlinarith
    have e : (m + 1) * Q = m * Q + Q := by ring
    omega
  · intro h
    by_cases hc : 2 * (3 * k) + 1 ≤ Y
    · refine ⟨(Y - 1) / 2, 1, le_refl _, ?_, ?_, ?_, ?_, ?_⟩ <;> omega
    · refine ⟨3 * k, 1, le_refl _, ?_, ?_, ?_, ?_, ?_⟩ <;> omega

/-- WK, the shift: row `p` strikes turn `m + 1` at local `n` iff it strikes turn `m` at local `n + Q`. -/
theorem wk_shift (Q m n p : ℤ) : p ∣ (m + 1) * Q + n ↔ p ∣ m * Q + (n + Q) := by
  have : (m + 1) * Q + n = m * Q + (n + Q) := by ring
  rw [this]

/-- WK, the alignment: the class mod 6 of the member moves the same way. -/
theorem wk_align (Q m n : ℤ) : ((m + 1) * Q + n) % 6 = (m * Q + (n + Q)) % 6 := by
  have : (m + 1) * Q + n = m * Q + (n + Q) := by ring
  rw [this]

/-- WK, joining: a row joined at turn `m` (`p^2 ≤ (m + 1)Q + 2`) stays joined at every later turn. -/
theorem wk_join (Q m m' p : ℤ) (hQ : 0 ≤ Q) (hm : m ≤ m') (h : p ^ 2 ≤ (m + 1) * Q + 2) :
    p ^ 2 ≤ (m' + 1) * Q + 2 := by nlinarith

/-- SO: a row acts on `o + n` as on `o' + n` when `p ∣ o - o'`. -/
theorem so_dvd (p o o' n : ℤ) (h : p ∣ o - o') : p ∣ o + n ↔ p ∣ o' + n := by
  have e : o + n = (o' + n) + (o - o') := by ring
  constructor
  · intro h1
    have := dvd_sub h1 h
    have e2 : o + n - (o - o') = o' + n := by ring
    rwa [e2] at this
  · intro h1
    rw [e]; exact dvd_add h1 h

/-- SO: the class mod 6 is that of the offset. -/
theorem so_align (o o' n : ℤ) (h : (6 : ℤ) ∣ o - o') : (o + n) % 6 = (o' + n) % 6 := by omega

/-- Open status of the pair `(N, N + 2)` under a finite set of rows. -/
def OpenAt (R : List ℤ) (N : ℤ) : Prop := ∀ p ∈ R, ¬ p ∣ N ∧ ¬ p ∣ N + 2

/-- SO, the same object: offsets congruent mod every row of `R`, and every row of `R'` striking the second pair
absorbed by a row of `R`, give the same open status under `R` and under `R ++ R'`. -/
theorem so_open (R R' : List ℤ) (o o' n : ℤ) (hcong : ∀ p ∈ R, p ∣ o - o')
    (habs : ∀ p ∈ R', (p ∣ o' + n ∨ p ∣ o' + n + 2) → ∃ r ∈ R, r ∣ o' + n ∨ r ∣ o' + n + 2) :
    OpenAt R (o + n) ↔ OpenAt (R ++ R') (o' + n) := by
  have key : ∀ p ∈ R, (p ∣ o + n ↔ p ∣ o' + n) ∧ (p ∣ o + n + 2 ↔ p ∣ o' + n + 2) := by
    intro p hp
    refine ⟨so_dvd p o o' n (hcong p hp), ?_⟩
    have := so_dvd p o o' (n + 2) (hcong p hp)
    simpa [add_assoc] using this
  constructor
  · intro hA p hp
    rcases List.mem_append.mp hp with hR | hR'
    · have h1 := hA p hR
      exact ⟨fun hd => h1.1 ((key p hR).1.mpr hd), fun hd => h1.2 ((key p hR).2.mpr hd)⟩
    · refine ⟨fun hd => ?_, fun hd => ?_⟩
      · obtain ⟨r, hr, hrd⟩ := habs p hR' (Or.inl hd)
        rcases hrd with h | h
        · exact (hA r hr).1 ((key r hr).1.mpr h)
        · exact (hA r hr).2 ((key r hr).2.mpr h)
      · obtain ⟨r, hr, hrd⟩ := habs p hR' (Or.inr hd)
        rcases hrd with h | h
        · exact (hA r hr).1 ((key r hr).1.mpr h)
        · exact (hA r hr).2 ((key r hr).2.mpr h)
  · intro hB p hp
    have h1 := hB p (List.mem_append.mpr (Or.inl hp))
    exact ⟨fun hd => h1.1 ((key p hp).1.mp hd), fun hd => h1.2 ((key p hp).2.mp hd)⟩

end MapWalk

#print axioms MapWalk.reach
#print axioms MapWalk.wk_shift
#print axioms MapWalk.wk_align
#print axioms MapWalk.wk_join
#print axioms MapWalk.so_dvd
#print axioms MapWalk.so_align
#print axioms MapWalk.so_open
