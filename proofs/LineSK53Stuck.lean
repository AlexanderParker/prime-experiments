import LineSK52Climb

/-!
# Line S, K53: what blocks a climb

`arrowAbove L a b`: an arrow `a → b` with `b > L`. A walk made of such arrows is an H-walk (every row above `L`).
`stuck L r`: `r` is a row above `L`, not a twin member above `L + 2`, and every arrow of `r` is at most `L`.

* `walk_step_above`, `walk_rows_above`: on any walk ending above `L + 2` (with `L = 5 mod 6`) every row is above
  `L + 2`; so the walk is an H-walk, and a row at most `L + 2` never reaches a twin pair above `L`.
* `climb_iff_high`: a walk to a twin pair above `L` exists iff an H-walk to one exists.
* `high_not_stuck`: no row of a walk to a twin pair above `L` is stuck.
* `high_or_stuck`, `climb_iff_not_stopped`: from a row above `L`, an H-walk reaches a twin pair above `L` iff the
  H-tree is not stopped only at stuck rows.
* `base_upper_stuck`: the upper member `L + 2` of a twin base is stuck (its only arrow is `L`).
* `level_row_size`: a signed row `p* = 1 - 6 k_p` with `3^k ∣ k_p`, `k_p ≠ 0` has `6 * 3^k ≤ |p* - 1|`.
-/

namespace LineS

open Relation

def arrowAbove (L a b : ℕ) : Prop := arrow a b ∧ L < b

def stuck (L r : ℕ) : Prop :=
  r.Prime ∧ 5 ≤ r ∧ L < r ∧ ¬ (twinMember r ∧ L + 2 < r) ∧ ∀ r', arrow r r' → r' ≤ L

theorem above_walk {L a b : ℕ} (h : ReflTransGen (arrowAbove L) a b) : ReflTransGen arrow a b := by
  induction h with
  | refl => exact ReflTransGen.refl
  | tail _ hbc ih => exact ih.tail hbc.1

theorem walk_step_above {L q q' : ℕ} (hL : L % 6 = 5) (hq : q.Prime) (h5 : 5 ≤ q) (ha : arrow q q')
    (hq' : L + 2 < q') : L + 2 < q := by
  rcases row_mod6 hq h5 with h | h
  · have := arrow_down_one ha h h5
    omega
  · rcases arrow_down_five ha h with h' | h'
    · omega
    · have := ha.2.1
      omega

theorem walk_rows_above {L t : ℕ} (hL : L % 6 = 5) (ht : L + 2 < t) {p : ℕ} (hw : ReflTransGen arrow p t) :
    p.Prime → 5 ≤ p → ReflTransGen (arrowAbove L) p t ∧ L + 2 < p := by
  induction hw using Relation.ReflTransGen.head_induction_on with
  | refl => intro _ _; exact ⟨ReflTransGen.refl, ht⟩
  | head hab _ ih =>
    intro ha h5
    obtain ⟨h1, h2⟩ := ih hab.1 hab.2.1
    exact ⟨ReflTransGen.head ⟨hab, by omega⟩ h1, walk_step_above hL ha h5 hab h2⟩

theorem climb_iff_high {L p : ℕ} (hL : L % 6 = 5) (hp : p.Prime) (h5 : 5 ≤ p) :
    (∃ t, ReflTransGen arrow p t ∧ twinMember t ∧ L + 2 < t) ↔
      (∃ t, ReflTransGen (arrowAbove L) p t ∧ twinMember t ∧ L + 2 < t) := by
  constructor
  · rintro ⟨t, hw, htw, ht⟩
    exact ⟨t, (walk_rows_above hL ht hw hp h5).1, htw, ht⟩
  · rintro ⟨t, hw, htw, ht⟩
    exact ⟨t, above_walk hw, htw, ht⟩

theorem high_not_stuck {L p t : ℕ} (hL : L % 6 = 5) (ht : L + 2 < t) (htw : twinMember t)
    (hw : ReflTransGen arrow p t) : ¬ stuck L p := by
  intro hs
  rcases hw.cases_head with rfl | ⟨q, hpq, hqt⟩
  · exact hs.2.2.2.1 ⟨htw, ht⟩
  · have h1 := (walk_rows_above hL ht hqt hpq.1 hpq.2.1).2
    have h2 := hs.2.2.2.2 q hpq
    omega

theorem twin_closed_above {L t : ℕ} (hL : L % 6 = 5) (htw : twinMember t) (ht : L + 2 < t) {s : ℕ}
    (hw : ReflTransGen arrow t s) : twinMember s ∧ L + 2 < s := by
  induction hw with
  | refl => exact ⟨htw, ht⟩
  | @tail a c _ hac ih =>
    obtain ⟨⟨hP, hcase⟩, hlt⟩ := ih
    rcases hcase with ⟨h6, hp2⟩ | ⟨h6, hp2⟩
    · have hc := (twin_arrow_lower h6 hp2).1 hac
      subst hc
      exact ⟨⟨hp2, Or.inr ⟨by omega, by simpa using hP⟩⟩, by omega⟩
    · have e : a - 2 + 2 = a := by omega
      have h5' : 5 ≤ a - 2 := by omega
      rw [← e] at hac
      have hc := (twin_arrow_upper hp2 h5' (by omega)).1 hac
      subst hc
      exact ⟨⟨hp2, Or.inl ⟨by omega, by rw [e]; exact hP⟩⟩, by omega⟩

theorem reach_above_row {L p s : ℕ} (hp : p.Prime) (h5 : 5 ≤ p) (hLp : L < p)
    (hs : ReflTransGen (arrowAbove L) p s) : s.Prime ∧ 5 ≤ s ∧ L < s := by
  induction hs with
  | refl => exact ⟨hp, h5, hLp⟩
  | tail _ h _ => exact ⟨h.1.1, h.1.2.1, h.2⟩

theorem high_or_stuck {L p : ℕ} (hL : L % 6 = 5) (hp : p.Prime) (h5 : 5 ≤ p) (hLp : L < p) :
    (∃ t, ReflTransGen (arrowAbove L) p t ∧ twinMember t ∧ L + 2 < t) ∨
      ∀ s, ReflTransGen (arrowAbove L) p s → ∃ s', ReflTransGen (arrowAbove L) s s' ∧ stuck L s' := by
  by_cases hC : ∃ t, ReflTransGen (arrowAbove L) p t ∧ twinMember t ∧ L + 2 < t
  · exact Or.inl hC
  right
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
    intro hs
    obtain ⟨hsP, hs5, hLs⟩ := reach_above_row hp h5 hLp hs
    by_cases hst : stuck L s
    · exact ⟨s, ReflTransGen.refl, hst⟩
    have hor : (twinMember s ∧ L + 2 < s) ∨ ∃ r', arrow s r' ∧ L < r' := by
      by_contra h
      apply hst
      refine ⟨hsP, hs5, hLs, fun h' => h (Or.inl h'), fun r' ha => ?_⟩
      by_contra h2
      exact h (Or.inr ⟨r', ha, by omega⟩)
    rcases hor with htw | ⟨r', ha, hr'⟩
    · exact absurd ⟨s, hs, htw.1, htw.2⟩ hC
    · have hlt : r' < s := by
        by_cases htw : twinMember s
        · have hs2 : s ≤ L + 2 := by
            by_contra h
            exact hC ⟨s, hs, htw, by omega⟩
          rcases row_mod6 hsP hs5 with h6 | h6
          · have := arrow_down_one ha h6 hs5
            omega
          · omega
        · exact not_twin_down hsP hs5 htw ha
      obtain ⟨s', h1, h2⟩ := ih r' hlt (hs.tail ⟨ha, hr'⟩)
      exact ⟨s', ReflTransGen.head ⟨ha, hr'⟩ h1, h2⟩

theorem climb_iff_not_stopped {L p : ℕ} (hL : L % 6 = 5) (hp : p.Prime) (h5 : 5 ≤ p) (hLp : L < p) :
    (∃ t, ReflTransGen (arrowAbove L) p t ∧ twinMember t ∧ L + 2 < t) ↔
      ¬ ∀ s, ReflTransGen (arrowAbove L) p s → ∃ s', ReflTransGen (arrowAbove L) s s' ∧ stuck L s' := by
  constructor
  · rintro ⟨t, hpt, htw, ht⟩ hall
    obtain ⟨s', hts', hst⟩ := hall t hpt
    exact hst.2.2.2.1 (twin_closed_above hL htw ht (above_walk hts'))
  · intro h
    rcases high_or_stuck hL hp h5 hLp with h1 | h1
    · exact h1
    · exact absurd h1 h

theorem base_upper_stuck {L : ℕ} (hLp : L.Prime) (h5 : 5 ≤ L) (hL : L % 6 = 5) (hR : (L + 2).Prime) :
    stuck L (L + 2) :=
  ⟨hR, by omega, by omega, fun h => by omega, fun r' ha => le_of_eq ((twin_arrow_upper hLp h5 hL).1 ha)⟩

theorem level_row_size {ps kp : ℤ} (k : ℕ) (hs : ps = 1 - 6 * kp) (h3 : (3 : ℤ) ^ k ∣ kp) (hne : kp ≠ 0) :
    6 * 3 ^ k ≤ |ps - 1| := by
  have h1 : (3 : ℤ) ^ k ≤ |kp| := Int.le_of_dvd (abs_pos.mpr hne) ((dvd_abs _ _).mpr h3)
  rw [hs, show 1 - 6 * kp - 1 = -6 * kp by ring, abs_mul]
  norm_num
  linarith

end LineS
