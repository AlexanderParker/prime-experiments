import LineSK30Window

/-!
# Line S, K31: the one-class neighbour's end, and the peaks

* `neighbour_end_ge` (N1 of session 69): a valid tuple striking every fixed column below `e`, with a row pinned
  in one class over those columns, has a valid one-row neighbour `u' ≠ f` that strikes every fixed column below
  `e`; every open fixed column of the neighbour is at `e` or later.
* `IsPeak`: a valid tuple is a peak at `e` when `e` is fixed, the tuple strikes every fixed column below `e`,
  leaves `e` open, and no one-row move keeps the fixed columns below `e` struck and strikes `e`.
* `peak_row_pinned`: every row of a peak has a pin below `e`, and every phase of that row on `e` misses one of
  its pins.  The per-tuple form of `death_row_pinned`.
* `peak_card`: a peak of `m` rows has `m` distinct pins below `e`, so `m ≤ |E|`.
* `exists_peak_above`: when every valid tuple leaves some fixed column open (a finite set of fixed columns, e.g.
  one period), every run end is at most the end of some peak.  The walk along moves that pass `e` terminates: the
  number of fixed columns at or above `e` drops at each move.
* `death_peak`: in a class dying at `c` (`c` fixed), every tuple ending at `c` is a peak, and every run end is at
  most `c`.  So `c` is the largest end over the peaks.
-/

open Finset

namespace LineS

section peaks

variable {β α : Type} [LinearOrder α]

/-- The tuple `l` ends at `e`: `e` is fixed, every fixed column below `e` is struck, `e` is open. -/
def EndsAt (rs : List (Row β α)) (Fx : Finset α) (l : List β) (e : α) : Prop :=
  e ∈ Fx ∧ opn rs l e = true ∧ openSet rs l (Fx.filter (· < e)) = ∅

/-- A peak at `e`: a valid tuple ending at `e` with no one-row move that keeps the fixed columns below `e` struck
and strikes `e`. -/
def IsPeak (rs : List (Row β α)) (Fx : Finset α) (l : List β) (e : α) : Prop :=
  Valid rs l ∧ EndsAt rs Fx l e ∧
    ∀ (i : ℕ) (r : Row β α) (u' : β), rs[i]? = some r → i < l.length → u' ∈ r.Φ → r.hit u' e = true →
      openSet rs (l.set i u') (Fx.filter (· < e)) ≠ ∅

omit [LinearOrder α] in
theorem hit_set_opn (rs : List (Row β α)) (l : List β) (i : ℕ) (r : Row β α) (u' : β) (x : α)
    (hr : rs[i]? = some r) (hi : i < l.length) (hx : r.hit u' x = true) : opn rs (l.set i u') x = false := by
  rw [opn_set_eq rs l i r u' x hr hi, hx]
  rfl

/-- The end of a valid tuple, when it leaves some fixed column open: the least open fixed column. -/
theorem exists_end (rs : List (Row β α)) (Fx : Finset α) (l : List β) (h : ∃ x ∈ Fx, opn rs l x = true) :
    ∃ e, EndsAt rs Fx l e := by
  have hne : (Fx.filter (fun x => opn rs l x = true)).Nonempty := by
    obtain ⟨x, hx, ho⟩ := h
    exact ⟨x, Finset.mem_filter.mpr ⟨hx, ho⟩⟩
  set e := (Fx.filter (fun x => opn rs l x = true)).min' hne with he
  have hmem := Finset.min'_mem _ hne
  rw [← he] at hmem
  obtain ⟨heF, heo⟩ := Finset.mem_filter.mp hmem
  refine ⟨e, heF, heo, ?_⟩
  rw [openSet, Finset.filter_eq_empty_iff]
  intro x hx ho
  obtain ⟨hxF, hxe⟩ := Finset.mem_filter.mp hx
  have := Finset.min'_le (Fx.filter (fun x => opn rs l x = true)) x (Finset.mem_filter.mpr ⟨hxF, ho⟩)
  rw [← he] at this
  exact absurd hxe (not_lt.mpr this)

/-- Every run end is at most the end of some peak. -/
theorem exists_peak_above (rs : List (Row β α)) (Fx : Finset α)
    (hopen : ∀ l, Valid rs l → ∃ x ∈ Fx, opn rs l x = true) :
    ∀ (n : ℕ) (l : List β) (e : α), (Fx.filter (fun x => e ≤ x)).card ≤ n → Valid rs l → EndsAt rs Fx l e →
      ∃ l' e', e ≤ e' ∧ IsPeak rs Fx l' e' := by
  intro n
  induction n with
  | zero =>
      intro l e hc _ he
      have : e ∈ Fx.filter (fun x => e ≤ x) := Finset.mem_filter.mpr ⟨he.1, le_refl e⟩
      have := Finset.card_pos.mpr ⟨e, this⟩
      omega
  | succ n ih =>
      intro l e hc hv he
      by_cases hpk : ∀ (i : ℕ) (r : Row β α) (u' : β), rs[i]? = some r → i < l.length → u' ∈ r.Φ →
          r.hit u' e = true → openSet rs (l.set i u') (Fx.filter (· < e)) ≠ ∅
      · exact ⟨l, e, le_refl e, hv, he, hpk⟩
      · push Not at hpk
        obtain ⟨i, r, u', hr, hi, hu', hhit, hk⟩ := hpk
        have hv2 := valid_set rs l i r u' hv hr hu'
        obtain ⟨e2, he2⟩ := exists_end rs Fx (l.set i u') (hopen _ hv2)
        have hlt : e < e2 := by
          rcases lt_trichotomy e e2 with h | h | h
          · exact h
          · subst h
            have := hit_set_opn rs l i r u' e hr hi hhit
            rw [he2.2.1] at this
            exact absurd this (by decide)
          · have hm : e2 ∈ openSet rs (l.set i u') (Fx.filter (· < e)) :=
              Finset.mem_filter.mpr ⟨Finset.mem_filter.mpr ⟨he2.1, h⟩, he2.2.1⟩
            rw [hk] at hm
            simp at hm
        have hsub : Fx.filter (fun x => e2 ≤ x) ⊂ Fx.filter (fun x => e ≤ x) := by
          refine Finset.ssubset_iff_subset_ne.mpr ⟨?_, ?_⟩
          · intro x hx
            obtain ⟨hxF, hx2⟩ := Finset.mem_filter.mp hx
            exact Finset.mem_filter.mpr ⟨hxF, le_trans hlt.le hx2⟩
          · intro heq
            have : e ∈ Fx.filter (fun x => e ≤ x) := Finset.mem_filter.mpr ⟨he.1, le_refl e⟩
            rw [← heq] at this
            exact absurd (Finset.mem_filter.mp this).2 (not_le.mpr hlt)
        have hc2 := Finset.card_lt_card hsub
        obtain ⟨l', e', h1, h2⟩ := ih (l.set i u') e2 (by omega) hv2 he2
        exact ⟨l', e', le_trans hlt.le h1, h2⟩

/-- In a class dying at `c`: every tuple ending at `c` is a peak, and every run end is at most `c`. -/
theorem death_peak (rs : List (Row β α)) (Fx : Finset α) (c : α) (hcF : c ∈ Fx)
    (hdie : ∀ l, Valid rs l → openSet rs l (Fx.filter (· < c)) = ∅ → opn rs l c = true) :
    (∀ l, Valid rs l → EndsAt rs Fx l c → IsPeak rs Fx l c) ∧
    ∀ l e, Valid rs l → EndsAt rs Fx l e → e ≤ c := by
  refine ⟨fun l hv he => ⟨hv, he, ?_⟩, ?_⟩
  · intro i r u' hr hi hu' hhit hk
    have h1 := hdie _ (valid_set rs l i r u' hv hr hu') hk
    rw [hit_set_opn rs l i r u' c hr hi hhit] at h1
    exact absurd h1 (by decide)
  · intro l e hv he
    by_contra hlt
    push Not at hlt
    have hsub : Fx.filter (· < c) ⊆ Fx.filter (· < e) := by
      intro x hx
      obtain ⟨hxF, hxc⟩ := Finset.mem_filter.mp hx
      exact Finset.mem_filter.mpr ⟨hxF, lt_trans hxc hlt⟩
    have h1 := hdie l hv (alive_mono rs l _ _ hsub he.2.2)
    have hm : c ∈ openSet rs l (Fx.filter (· < e)) :=
      Finset.mem_filter.mpr ⟨Finset.mem_filter.mpr ⟨hcF, hlt⟩, h1⟩
    rw [he.2.2] at hm
    simp at hm

end peaks

/-- The peak law: every row of a peak has a pin below `e`, and every phase of that row on `e` misses one of its
pins. -/
theorem peak_row_pinned (high : List ℕ) (hpr : ∀ p ∈ high, p.Prime ∧ 5 ≤ p) (Fx : Finset ℤ) (l : List ℕ) (e : ℤ)
    (hpk : IsPeak (high.map twinRow) Fx l e) (i p f : ℕ) (hp : high[i]? = some p) (hf : l[i]? = some f) :
    (∃ x ∈ Fx.filter (· < e), opnOff (high.map twinRow) l i x = true ∧ (twinRow p).hit f x = true) ∧
    ∀ u' : ℕ, u' < p → (twinRow p).hit u' e = true →
      ∃ x ∈ Fx.filter (· < e), opnOff (high.map twinRow) l i x = true ∧ (twinRow p).hit f x = true ∧
        (twinRow p).hit u' x = false := by
  obtain ⟨_, ⟨_, _, halive⟩, hno⟩ := hpk
  have hm := hpr p (List.mem_iff_getElem?.mpr ⟨i, hp⟩)
  have hr : (high.map twinRow)[i]? = some (twinRow p) := by simp [hp]
  have hi : i < l.length := lt_of_get l i f hf
  have own : ∀ x ∈ Fx.filter (· < e), opnOff (high.map twinRow) l i x = true → (twinRow p).hit f x = true := by
    intro x hx ho
    have hx' : opn (high.map twinRow) l x = false := by
      by_contra hne
      have : x ∈ openSet (high.map twinRow) l (Fx.filter (· < e)) :=
        Finset.mem_filter.mpr ⟨hx, by simpa using hne⟩
      rw [halive] at this
      simp at this
    have e1 := opn_set_eq (high.map twinRow) l i (twinRow p) f x hr hi
    rw [set_self_of_get l i f hf, hx', ho] at e1
    simpa using e1
  have key : ∀ u' : ℕ, u' < p → (twinRow p).hit u' e = true →
      ∃ x ∈ Fx.filter (· < e), opnOff (high.map twinRow) l i x = true ∧ (twinRow p).hit f x = true ∧
        (twinRow p).hit u' x = false := by
    intro u' hu' hc
    have hk := hno i (twinRow p) u' hr hi (by simp [twinRow, hu']) hc
    rw [Ne, move_keeps_iff (high.map twinRow) l _ i (twinRow p) u' hr hi] at hk
    push Not at hk
    obtain ⟨x, hx, ho, hmiss⟩ := hk
    exact ⟨x, hx, ho, own x hx ho, by simpa using hmiss⟩
  refine ⟨?_, key⟩
  obtain ⟨u', hu', hc⟩ := twin_phase_on p hm.1 hm.2 e
  obtain ⟨x, hx, ho, hfx, -⟩ := key u' hu' hc
  exact ⟨x, hx, ho, hfx⟩

/-- A peak of `m` twin rows has `m` distinct pins below `e` (one per row): `m ≤ |E|`, so `e` is at least the
`(m + 1)`-th fixed column. -/
theorem peak_card (high : List ℕ) (hpr : ∀ p ∈ high, p.Prime ∧ 5 ≤ p) (Fx : Finset ℤ) (l : List ℕ) (e : ℤ)
    (hpk : IsPeak (high.map twinRow) Fx l e) : high.length ≤ (Fx.filter (· < e)).card := by
  classical
  have hl : high.length = l.length := by simpa using valid_length _ _ hpk.1
  have hpin : ∀ i < high.length, ∃ x, x ∈ Fx.filter (· < e) ∧ opnOff (high.map twinRow) l i x = true ∧
      ∃ p f : ℕ, high[i]? = some p ∧ l[i]? = some f ∧ (twinRow p).hit f x = true := by
    intro i hi
    have hp : high[i]? = some high[i] := List.getElem?_eq_getElem hi
    have hf : l[i]? = some (l[i]'(by omega)) := List.getElem?_eq_getElem (by omega)
    obtain ⟨⟨x, hx, ho, hfx⟩, -⟩ := peak_row_pinned high hpr Fx l e hpk i _ _ hp hf
    exact ⟨x, hx, ho, _, _, hp, hf, hfx⟩
  choose! g hg using hpin
  have hc : (range high.length).card = high.length := card_range _
  rw [← hc]
  apply Finset.card_le_card_of_injOn g
  · intro i hi
    exact (hg i (Finset.mem_range.mp hi)).1
  · intro i hi j hj hij
    by_contra hne
    obtain ⟨-, hoi, -⟩ := hg i (Finset.mem_range.mp hi)
    obtain ⟨-, -, p', f', hp', hf', hfj⟩ := hg j (Finset.mem_range.mp hj)
    have hr' : (high.map twinRow)[j]? = some (twinRow p') := by simp [hp']
    have := opnOff_other (high.map twinRow) l i j (twinRow p') f' (g i) (by simpa using hl) hoi (Ne.symm hne)
      hr' hf'
    rw [hij, hfj] at this
    exact absurd this (by decide)

/-- N1: the one-class neighbour of a tuple whose row `i` is pinned in one class over the fixed columns below `e`
is valid, strikes every fixed column below `e`, and leaves open only fixed columns at `e` or later.  The
hypothesis that the tuple itself strikes those columns is not needed: the one-class hypothesis already makes
row `i` strike every column the other rows leave open. -/
theorem neighbour_end_ge (high : List ℕ) (Fx : Finset ℤ) (l : List ℕ) (e : ℤ)
    (hv : Valid (high.map twinRow) l)
    (i p f : ℕ) {h : ℤ} (hp2 : 2 ≤ p) (hp : high[i]? = some p) (hf : l[i]? = some f)
    (hh : (p : ℤ) ∣ 3 * h - 1)
    (hcls : (∀ x ∈ Fx.filter (· < e), opnOff (high.map twinRow) l i x = true →
        (p : ℤ) ∣ 6 * ((f : ℤ) + x) - 1) ∨
      (∀ x ∈ Fx.filter (· < e), opnOff (high.map twinRow) l i x = true → (p : ℤ) ∣ 6 * ((f : ℤ) + x) + 1)) :
    ∃ u' : ℕ, u' < p ∧ u' ≠ f ∧ Valid (high.map twinRow) (l.set i u') ∧
      openSet (high.map twinRow) (l.set i u') (Fx.filter (· < e)) = ∅ ∧
      ∀ x ∈ Fx, opn (high.map twinRow) (l.set i u') x = true → e ≤ x := by
  have hr : (high.map twinRow)[i]? = some (twinRow p) := by simp [hp]
  have hi : i < l.length := lt_of_get l i f hf
  obtain ⟨u', hu', hne, hk⟩ := one_class_neighbour (high.map twinRow) l _ i p f hp2 hr hi hh hcls
  refine ⟨u', hu', hne, valid_set _ l i (twinRow p) u' hv hr (by simp [twinRow, hu']), hk, ?_⟩
  intro x hx ho
  by_contra hlt
  push Not at hlt
  have : x ∈ openSet (high.map twinRow) (l.set i u') (Fx.filter (· < e)) :=
    Finset.mem_filter.mpr ⟨Finset.mem_filter.mpr ⟨hx, hlt⟩, ho⟩
  rw [hk] at this
  simp at this

end LineS
