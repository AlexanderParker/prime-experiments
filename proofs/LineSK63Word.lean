import LineSK62Hand

/-!
# Line S, K63: a whole walk of arrows as one offset and one trace on the level pair

A walk with word `w` from the column `x` of a row `p* = 1 - 6x` of the base (split `-(T^k X - 1) = p* (1 - 6t)`) to the
column `y` has end member `1 + 6y`. Modulo the end member the walk replaces the start row by `wE w` (K57).

* `word_value`, `word_value'`: `T^k X - (1 - wE c) = wsg wS c (1 + 6y)` (side `N`), and
  `T^k X - (wE c - 1) = -(wsg wS c (1 + 6y))` (side `N'`), with `c = 1 - 6t`.
* `word_offset`, `word_offset'`: the end member times `wsg wS c` is the other leg displaced by the walk offset
  `2 - wE c` (side `N`), `wE c - 2` (side `N'`).
* `word_level`, `word_level'`: every divisor of the end member reads every level from `k` up as the levels of the
  walk's trace.
* `word_gate`, `word_gate'`: the whole gate status at a prime of the end member is read from the walk's trace.
* `wE_append`: `wE (w1 ++ w2) = wE w1 + wsg w1 * wS w1 * (wE w2 - 2)`.
* `word_offset_zero`: with nonzero cofactor columns the offset vanishes iff the word is empty and `t = 0`.
* `wE_two_cycle`: `wE [0, 0] = 2` (the pair two-cycle returns to the start).
* `wE_detour`: `wE (w ++ [k, 0]) = wE w`: a step followed by a step onto the whole mirror slot (a two-cycle detour)
  leaves the walk's trace and offset unchanged.
-/

namespace LineS

theorem word_value (w : List ℤ) {x y t Y ps : ℤ} (h : cwalk w x y) (hp : ps = 1 - 6 * x)
    (hu : -(Y - 1) = ps * (1 - 6 * t)) :
    Y - (1 - wE w * (1 - 6 * t)) = wsg w * wS w * (1 - 6 * t) * (1 + 6 * y) := by
  have hs := walk_start_number w x y h
  subst hp
  linear_combination (-1 : ℤ) * hu - (1 - 6 * t) * hs

theorem word_value' (w : List ℤ) {x y t Y ps : ℤ} (h : cwalk w x y) (hp : ps = 1 - 6 * x)
    (hu : Y + 1 = ps * (1 - 6 * t)) :
    Y - (wE w * (1 - 6 * t) - 1) = -(wsg w * wS w * (1 - 6 * t) * (1 + 6 * y)) := by
  have hs := walk_start_number w x y h
  subst hp
  linear_combination hu + (1 - 6 * t) * hs

theorem word_offset (w : List ℤ) {x y t Y ps : ℤ} (h : cwalk w x y) (hp : ps = 1 - 6 * x)
    (hu : -(Y - 1) = ps * (1 - 6 * t)) :
    wsg w * wS w * (1 - 6 * t) * (1 + 6 * y) = (Y + 1) - (2 - wE w * (1 - 6 * t)) := by
  have hs := walk_start_number w x y h
  subst hp
  linear_combination hu + (1 - 6 * t) * hs

theorem word_offset' (w : List ℤ) {x y t Y ps : ℤ} (h : cwalk w x y) (hp : ps = 1 - 6 * x)
    (hu : Y + 1 = ps * (1 - 6 * t)) :
    wsg w * wS w * (1 - 6 * t) * (1 + 6 * y) = (wE w * (1 - 6 * t) - 2) - (Y - 1) := by
  have hs := walk_start_number w x y h
  subst hp
  linear_combination hu + (1 - 6 * t) * hs

theorem word_level (w : List ℤ) (d X x y t ps : ℤ) (k : ℕ) (h : cwalk w x y) (hp : ps = 1 - 6 * x)
    (hu : -(Tc^[k] X - 1) = ps * (1 - 6 * t)) (hd : d ∣ 1 + 6 * y) (j : ℕ) :
    (d ∣ Tc^[k + j] X - 1 ↔ d ∣ Tc^[j] (1 - wE w * (1 - 6 * t)) - 1) ∧
      (d ∣ Tc^[k + j] X + 1 ↔ d ∣ Tc^[j] (1 - wE w * (1 - 6 * t)) + 1) := by
  have h0 : d ∣ Tc^[k] X - (1 - wE w * (1 - 6 * t)) := by
    rw [word_value w h hp hu]
    exact hd.mul_left _
  exact level_read d X _ k h0 j

theorem word_level' (w : List ℤ) (d X x y t ps : ℤ) (k : ℕ) (h : cwalk w x y) (hp : ps = 1 - 6 * x)
    (hu : Tc^[k] X + 1 = ps * (1 - 6 * t)) (hd : d ∣ 1 + 6 * y) (j : ℕ) :
    (d ∣ Tc^[k + j] X - 1 ↔ d ∣ Tc^[j] (wE w * (1 - 6 * t) - 1) - 1) ∧
      (d ∣ Tc^[k + j] X + 1 ↔ d ∣ Tc^[j] (wE w * (1 - 6 * t) - 1) + 1) := by
  have h0 : d ∣ Tc^[k] X - (wE w * (1 - 6 * t) - 1) := by
    rw [word_value' w h hp hu]
    exact dvd_neg.2 (hd.mul_left _)
  exact level_read d X _ k h0 j

theorem word_gate (w : List ℤ) (r : ℕ) (hr : r.Prime) (X x y t ps : ℤ) (k : ℕ) (h : cwalk w x y)
    (hp : ps = 1 - 6 * x) (hu : -(Tc^[k] X - 1) = ps * (1 - 6 * t)) (hd : (r : ℤ) ∣ 1 + 6 * y)
    (h1 : ¬ (r : ℤ) ∣ X - 1) (h1' : ¬ (r : ℤ) ∣ X + 1) (h2 : ¬ (r : ℤ) ∣ X - 2) (h2' : ¬ (r : ℤ) ∣ X + 2) :
    (∃ i, 1 ≤ i ∧ ((r : ℤ) ∣ Tc^[i] X - 1 ∨ (r : ℤ) ∣ Tc^[i] X + 1)) ↔
      ((r : ℤ) ∣ (1 - wE w * (1 - 6 * t)) + 2 ∨ (r : ℤ) ∣ (1 - wE w * (1 - 6 * t)) - 2 ∨
        ∃ j, (r : ℤ) ∣ Tc^[j] (1 - wE w * (1 - 6 * t)) - 1 ∨ (r : ℤ) ∣ Tc^[j] (1 - wE w * (1 - 6 * t)) + 1) := by
  have h0 : (r : ℤ) ∣ Tc^[k] X - (1 - wE w * (1 - 6 * t)) := by
    rw [word_value w h hp hu]
    exact hd.mul_left _
  exact hand_gate r hr X _ k h0 h1 h1' h2 h2'

theorem word_gate' (w : List ℤ) (r : ℕ) (hr : r.Prime) (X x y t ps : ℤ) (k : ℕ) (h : cwalk w x y)
    (hp : ps = 1 - 6 * x) (hu : Tc^[k] X + 1 = ps * (1 - 6 * t)) (hd : (r : ℤ) ∣ 1 + 6 * y)
    (h1 : ¬ (r : ℤ) ∣ X - 1) (h1' : ¬ (r : ℤ) ∣ X + 1) (h2 : ¬ (r : ℤ) ∣ X - 2) (h2' : ¬ (r : ℤ) ∣ X + 2) :
    (∃ i, 1 ≤ i ∧ ((r : ℤ) ∣ Tc^[i] X - 1 ∨ (r : ℤ) ∣ Tc^[i] X + 1)) ↔
      ((r : ℤ) ∣ (wE w * (1 - 6 * t) - 1) + 2 ∨ (r : ℤ) ∣ (wE w * (1 - 6 * t) - 1) - 2 ∨
        ∃ j, (r : ℤ) ∣ Tc^[j] (wE w * (1 - 6 * t) - 1) - 1 ∨ (r : ℤ) ∣ Tc^[j] (wE w * (1 - 6 * t) - 1) + 1) := by
  have h0 : (r : ℤ) ∣ Tc^[k] X - (wE w * (1 - 6 * t) - 1) := by
    rw [word_value' w h hp hu]
    exact dvd_neg.2 (hd.mul_left _)
  exact hand_gate r hr X _ k h0 h1 h1' h2 h2'

theorem wE_append (w1 w2 : List ℤ) : wE (w1 ++ w2) = wE w1 + wsg w1 * wS w1 * (wE w2 - 2) := by
  induction w1 with
  | nil => simp [wE, wsg, wS]
  | cons k w1 ih =>
    simp only [List.cons_append, wE, wsg, wS]
    rw [ih]
    ring

theorem word_offset_zero (w : List ℤ) (t : ℤ) (h0 : ∀ k ∈ w, k ≠ 0) :
    2 - wE w * (1 - 6 * t) = 0 ↔ w = [] ∧ t = 0 := by
  constructor
  · intro h
    exact align_exception_word w t h0 (by linarith)
  · rintro ⟨rfl, rfl⟩
    simp [wE]

theorem wE_two_cycle : wE [0, 0] = 2 := by
  simp [wE]

theorem wE_detour (w : List ℤ) (k : ℤ) : wE (w ++ [k, 0]) = wE w := by
  rw [wE_append]
  simp [wE]

end LineS
