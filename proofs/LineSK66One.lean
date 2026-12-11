import LineSK65Cross

/-!
# Line S, K66: walks through composite rows; the two legs are one tree

A row is a signed number `1 - 6x` (`x` its column); a step `cwalk [k] x z` is `cplus k z = -x`, that is
`(1 - 6k)(1 - 6z) = 1 + 6x`, the mirror slot of the row. No statement here asks a row to be prime.

* `dvd_of_step`, `step_iff_dvd`: a step is exactly a signed divisor `1 - 6z` of the mirror slot `1 + 6x`.
* `mirror_step`, `mirror_cycle`, `div_step`: the mirror slot itself is a step (`k = 0`, column `-x`), the mirror twice
  returns, and a signed divisor of the row itself is reached in two steps. A step is "mirror, then divide".
* `creach` (the composite tree of a column), `creach_refl`, `creach_trans`, `creach_mirror`, `creach_step`,
  `creach_div`, `creach_mirror_iff`, `creach_neg_closed`, `creach_div_closed`, `creach_least`: the tree of `x` is the
  smallest set of columns containing `x` and closed under `y -> -y` and under passing to a signed divisor.
* `legs_one_tree`, `leg_rows_reach`, `meet_iff_reach`, `level_one_tree`: the left leg `-N = 1 - 6m` and the right leg
  `N' = 1 + 6m` (`Y = 6m`) are one mirror pair; their trees are one tree, every signed divisor of either leg is in it,
  and a meet of the two trees on a column with any property is the same as a reach of one tree. At every level.
* `step_shrink`, `step_mirror_or_shrink`, `step_col_bound`, `step_col_le`, `walk_col_le`, `creach_col_le`: a step
  either mirrors (`k = 0`, `z = -x`) or divides the row by `|1 - 6k| >= 5`; the column size never grows along a walk,
  so the tree of a leg lies in the columns `|y| <= m`.
-/

namespace LineS

theorem dvd_of_step {k x z : ℤ} (h : cplus k z = -x) : (1 - 6 * z) ∣ 1 + 6 * x :=
  ⟨1 - 6 * k, by unfold cplus at h; linear_combination 6 * h⟩

theorem step_iff_dvd (x z : ℤ) : (∃ k, cwalk [k] x z) ↔ (1 - 6 * z) ∣ 1 + 6 * x := by
  constructor
  · rintro ⟨k, z', hz, e⟩
    simp only [cwalk] at e
    rw [← e]
    exact dvd_of_step hz
  · exact step_of_dvd

theorem mirror_step (x : ℤ) : cwalk [0] x (-x) := ⟨-x, by unfold cplus; ring, rfl⟩

theorem mirror_cycle (x : ℤ) : cwalk [0, 0] x x := ⟨-x, by unfold cplus; ring, x, by unfold cplus; ring, rfl⟩

theorem div_step {x z : ℤ} (h : (1 - 6 * z) ∣ 1 - 6 * x) : ∃ k, cwalk [0, k] x z := by
  obtain ⟨k, hk⟩ := step_of_dvd (x := -x) (z := z) (by rw [show 1 + 6 * -x = 1 - 6 * x by ring]; exact h)
  exact ⟨k, -x, by unfold cplus; ring, hk⟩

/-- The composite tree of the column `x`: the columns reached by some word. -/
def creach (x y : ℤ) : Prop := ∃ w, cwalk w x y

theorem creach_refl (x : ℤ) : creach x x := ⟨[], rfl⟩

theorem creach_trans {x y z : ℤ} (h1 : creach x y) (h2 : creach y z) : creach x z := by
  obtain ⟨w1, h1⟩ := h1
  obtain ⟨w2, h2⟩ := h2
  exact ⟨w1 ++ w2, (cwalk_append w1 w2 x z).2 ⟨y, h1, h2⟩⟩

theorem creach_mirror (x : ℤ) : creach x (-x) := ⟨[0], mirror_step x⟩

theorem creach_step {x z : ℤ} (h : (1 - 6 * z) ∣ 1 + 6 * x) : creach x z := by
  obtain ⟨k, hk⟩ := step_of_dvd h
  exact ⟨_, hk⟩

theorem creach_div {x z : ℤ} (h : (1 - 6 * z) ∣ 1 - 6 * x) : creach x z := by
  obtain ⟨k, hk⟩ := div_step h
  exact ⟨_, hk⟩

theorem creach_mirror_iff (x y : ℤ) : creach x y ↔ creach (-x) y := by
  constructor
  · intro h
    have hb : creach (-x) x := by simpa using creach_mirror (-x)
    exact creach_trans hb h
  · intro h
    exact creach_trans (creach_mirror x) h

theorem creach_neg_closed {x y : ℤ} (h : creach x y) : creach x (-y) := creach_trans h (creach_mirror y)

theorem creach_div_closed {x y y' : ℤ} (h : creach x y) (hd : (1 - 6 * y') ∣ 1 - 6 * y) : creach x y' :=
  creach_trans h (creach_div hd)

theorem walk_closed (S : ℤ → Prop) (hneg : ∀ y, S y → S (-y))
    (hdiv : ∀ y y', S y → (1 - 6 * y') ∣ 1 - 6 * y → S y') :
    ∀ (w : List ℤ) (x y : ℤ), S x → cwalk w x y → S y := by
  intro w
  induction w with
  | nil =>
    intro x y hx h
    simp only [cwalk] at h
    rw [← h]
    exact hx
  | cons k w ih =>
    intro x y hx h
    simp only [cwalk] at h
    obtain ⟨z, hz, hw⟩ := h
    refine ih z y ?_ hw
    refine hdiv (-x) z (hneg x hx) ?_
    rw [show 1 - 6 * -x = 1 + 6 * x by ring]
    exact dvd_of_step hz

theorem creach_least (S : ℤ → Prop) (hneg : ∀ y, S y → S (-y))
    (hdiv : ∀ y y', S y → (1 - 6 * y') ∣ 1 - 6 * y → S y') {x y : ℤ} (hx : S x) (h : creach x y) : S y := by
  obtain ⟨w, hw⟩ := h
  exact walk_closed S hneg hdiv w x y hx hw

theorem legs_one_tree (m y : ℤ) : creach m y ↔ creach (-m) y := creach_mirror_iff m y

theorem leg_rows_reach {Y m z : ℤ} (hY : Y = 6 * m) (h : (1 - 6 * z) ∣ Y + 1 ∨ (1 - 6 * z) ∣ -(Y - 1)) :
    creach m z ∧ creach (-m) z := by
  rcases h with h | h
  · have hr : creach (-m) z := creach_div (by rw [show 1 - 6 * -m = Y + 1 by rw [hY]; ring]; exact h)
    exact ⟨(legs_one_tree m z).2 hr, hr⟩
  · have hl : creach m z := creach_div (by rw [show 1 - 6 * m = -(Y - 1) by rw [hY]; ring]; exact h)
    exact ⟨hl, (legs_one_tree m z).1 hl⟩

theorem meet_iff_reach (P : ℤ → Prop) (m : ℤ) :
    (∃ y, P y ∧ creach m y ∧ creach (-m) y) ↔ ∃ y, P y ∧ creach m y := by
  constructor
  · rintro ⟨y, hp, h, -⟩
    exact ⟨y, hp, h⟩
  · rintro ⟨y, hp, h⟩
    exact ⟨y, hp, h, (legs_one_tree m y).1 h⟩

theorem level_one_tree {X : ℤ} (h6 : 6 ∣ X) (k : ℕ) :
    ∃ m, Tc^[k] X = 6 * m ∧ ∀ P : ℤ → Prop,
      ((∃ y, P y ∧ creach m y ∧ creach (-m) y) ↔ ∃ y, P y ∧ creach m y) := by
  obtain ⟨m, hm⟩ := level_six h6 k
  exact ⟨m, hm, fun P => meet_iff_reach P m⟩

theorem step_shrink {k x z : ℤ} (h : cplus k z = -x) (hk : k ≠ 0) : 5 * |1 - 6 * z| ≤ |1 + 6 * x| := by
  have e : 1 + 6 * x = (1 - 6 * k) * (1 - 6 * z) := by unfold cplus at h; linear_combination 6 * h
  have h5 : (5 : ℤ) ≤ |1 - 6 * k| := by
    rw [le_abs]
    omega
  rw [e, abs_mul]
  exact mul_le_mul_of_nonneg_right h5 (abs_nonneg _)

theorem step_mirror_or_shrink {k x z : ℤ} (h : cplus k z = -x) :
    (k = 0 ∧ z = -x) ∨ 5 * |1 - 6 * z| ≤ |1 + 6 * x| := by
  by_cases hk : k = 0
  · left
    subst hk
    refine ⟨rfl, ?_⟩
    unfold cplus at h
    linear_combination h
  · exact Or.inr (step_shrink h hk)

theorem step_col_bound {k x z : ℤ} (h : cplus k z = -x) (hk : k ≠ 0) : 5 * |z| ≤ |x| + 1 := by
  have s := step_shrink h hk
  rcases abs_cases (1 - 6 * z) with ⟨a1, _⟩ | ⟨a1, _⟩ <;>
    rcases abs_cases (1 + 6 * x) with ⟨a2, _⟩ | ⟨a2, _⟩ <;>
    rcases abs_cases z with ⟨a3, _⟩ | ⟨a3, _⟩ <;>
    rcases abs_cases x with ⟨a4, _⟩ | ⟨a4, _⟩ <;> omega

theorem step_col_le {k x z : ℤ} (h : cplus k z = -x) : |z| ≤ |x| := by
  rcases step_mirror_or_shrink h with ⟨-, hz⟩ | -
  · rw [hz, abs_neg]
  · by_cases hk : k = 0
    · subst hk
      have hz : z = -x := by unfold cplus at h; linear_combination h
      rw [hz, abs_neg]
    · have b := step_col_bound h hk
      have := abs_nonneg z
      have := abs_nonneg x
      omega

theorem walk_col_le (w : List ℤ) : ∀ x y : ℤ, cwalk w x y → |y| ≤ |x| := by
  induction w with
  | nil =>
    intro x y h
    simp only [cwalk] at h
    subst h
    exact le_refl _
  | cons k w ih =>
    intro x y h
    simp only [cwalk] at h
    obtain ⟨z, hz, hw⟩ := h
    exact le_trans (ih z y hw) (step_col_le hz)

theorem creach_col_le {x y : ℤ} (h : creach x y) : |y| ≤ |x| := by
  obtain ⟨w, hw⟩ := h
  exact walk_col_le w x y hw

end LineS
