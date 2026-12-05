import LineSK31Peak

/-!
# Line S, K32: the peak test, and the class death over the pinned tuples

* `hit_zmod`: the twin row's strike in `ZMod p`.
* `one_class_onto`: a phase `u'` on `e` that strikes a column `x` of the `-` class of `f` (while `f` misses `e`)
  puts `e` on the new residue of the move `f - h`; for the `+` class, of the move `f + h`.
* `both_pinned_passes`: a row pinned in both classes has no phase on `e` whose move keeps `E` struck (when its own
  phase misses `e`).
* `exists_shift`: a phase in `[0, p)` congruent to any integer.
* `AllPinned`, `peak_iff`: a valid tuple ending at `e` is a peak iff every row has a pin below `e` and every row
  whose pins all lie in one class has its new residue off `e` (`p ∤ 6 (f - h + e) - 1` for the `-` class,
  `p ∤ 6 (f + h + e) + 1` for the `+` class).
* `peak_local_max`, `no_descent`: a peak is a local maximum of the run end under one-row moves, and a
  one-row neighbour that ends below a tuple's end is never a peak.
* `cstar_pinned`: in a class dying at `c` (with every valid tuple leaving some column of `Fx` open): every run ends
  at `c` or before; every run end lies at or below the end of a tuple with every row pinned, ending at `c` or
  before; every tuple ending at `c` has every row pinned.  So `c` is the largest end of a tuple with every row
  pinned, whenever some tuple ends at `c`.
-/

open Finset

namespace LineS

theorem hit_zmod (p u : ℕ) (x : ℤ) : (twinRow p).hit u x = true ↔
    (6 * ((u : ZMod p) + (x : ZMod p)) - 1 = 0 ∨ 6 * ((u : ZMod p) + (x : ZMod p)) + 1 = 0) := by
  simp only [twinRow, decide_eq_true_eq]
  rw [← ZMod.intCast_zmod_eq_zero_iff_dvd, ← ZMod.intCast_zmod_eq_zero_iff_dvd]
  push_cast
  tauto

theorem one_class_onto (p : ℕ) (hp : p.Prime) (h5 : 5 ≤ p) {h : ℤ} (hh : (p : ℤ) ∣ 3 * h - 1)
    (f u' : ℕ) (x e : ℤ) (hfe : (twinRow p).hit f e = false) (hux : (twinRow p).hit u' x = true)
    (hue : (twinRow p).hit u' e = true) :
    ((p : ℤ) ∣ 6 * ((f : ℤ) + x) - 1 → (p : ℤ) ∣ 6 * ((f : ℤ) - h + e) - 1) ∧
    ((p : ℤ) ∣ 6 * ((f : ℤ) + x) + 1 → (p : ℤ) ∣ 6 * ((f : ℤ) + h + e) + 1) := by
  have : Fact p.Prime := ⟨hp⟩
  have h6 := six_ne_zero p hp h5
  rw [← ZMod.intCast_zmod_eq_zero_iff_dvd] at hh
  push_cast at hh
  rw [hit_zmod] at hux hue
  have hfe' : ¬ (6 * ((f : ZMod p) + (e : ZMod p)) - 1 = 0 ∨ 6 * ((f : ZMod p) + (e : ZMod p)) + 1 = 0) := by
    intro hc
    have := (hit_zmod p f e).mpr hc
    rw [hfe] at this
    exact absurd this (by decide)
  constructor
  · intro hx
    rw [← ZMod.intCast_zmod_eq_zero_iff_dvd] at hx ⊢
    push_cast at hx ⊢
    rcases hux with h1 | h1
    · have hU : (u' : ZMod p) = (f : ZMod p) := mul_left_cancel₀ h6 (by linear_combination h1 - hx)
      rw [hU] at hue
      exact absurd hue hfe'
    · have hU : (u' : ZMod p) = (f : ZMod p) - (h : ZMod p) :=
        mul_left_cancel₀ h6 (by linear_combination h1 - hx + 2 * hh)
      rw [hU] at hue
      rcases hue with h2 | h2
      · linear_combination h2
      · exact absurd (Or.inl (by linear_combination h2 + 2 * hh)) hfe'
  · intro hx
    rw [← ZMod.intCast_zmod_eq_zero_iff_dvd] at hx ⊢
    push_cast at hx ⊢
    rcases hux with h1 | h1
    · have hU : (u' : ZMod p) = (f : ZMod p) + (h : ZMod p) :=
        mul_left_cancel₀ h6 (by linear_combination h1 - hx - 2 * hh)
      rw [hU] at hue
      rcases hue with h2 | h2
      · exact absurd (Or.inr (by linear_combination h2 - 2 * hh)) hfe'
      · linear_combination h2
    · have hU : (u' : ZMod p) = (f : ZMod p) := mul_left_cancel₀ h6 (by linear_combination h1 - hx)
      rw [hU] at hue
      exact absurd hue hfe'

/-- A row pinned in both classes allows no move onto `e` that keeps `E` struck. -/
theorem both_pinned_passes (rs : List (Row ℕ ℤ)) (l : List ℕ) (E : Finset ℤ) (i p f u' : ℕ)
    (hp : p.Prime) (h5 : 5 ≤ p) (hr : rs[i]? = some (twinRow p)) (hi : i < l.length)
    (hf : f < p) (hu' : u' < p) (x y : ℤ) (hxE : x ∈ E) (hyE : y ∈ E)
    (hxo : opnOff rs l i x = true) (hyo : opnOff rs l i y = true)
    (hx : (p : ℤ) ∣ 6 * ((f : ℤ) + x) - 1) (hy : (p : ℤ) ∣ 6 * ((f : ℤ) + y) + 1)
    (e : ℤ) (hfe : (twinRow p).hit f e = false) (hue : (twinRow p).hit u' e = true) :
    openSet rs (l.set i u') E ≠ ∅ := by
  intro hk
  have := rigid_no_move rs l E i p f u' hp h5 hr hi hf hu' x y hxE hyE hxo hyo hx hy hk
  subst this
  rw [hfe] at hue
  exact absurd hue (by decide)

theorem exists_shift (p : ℕ) (hp : 0 < p) (z : ℤ) : ∃ u : ℕ, u < p ∧ (p : ℤ) ∣ (u : ℤ) - z := by
  have hp0 : (p : ℤ) ≠ 0 := by exact_mod_cast hp.ne'
  have hpp : (0 : ℤ) < p := by exact_mod_cast hp
  have h0 := Int.emod_nonneg z hp0
  have h1 := Int.emod_lt_of_pos z hpp
  refine ⟨(z % p).toNat, by omega, ?_⟩
  rw [Int.toNat_of_nonneg h0, Int.emod_def]
  exact ⟨-(z / p), by ring⟩

/-- Every row of the tuple has a pin below `e`. -/
def AllPinned (high : List ℕ) (Fx : Finset ℤ) (l : List ℕ) (e : ℤ) : Prop :=
  ∀ (i p f : ℕ), high[i]? = some p → l[i]? = some f →
    ∃ x ∈ Fx.filter (· < e), opnOff (high.map twinRow) l i x = true ∧ (twinRow p).hit f x = true

/-- The peak test. -/
theorem peak_iff (high : List ℕ) (hpr : ∀ p ∈ high, p.Prime ∧ 5 ≤ p) (hs : ℕ → ℤ)
    (hh : ∀ p ∈ high, (p : ℤ) ∣ 3 * hs p - 1) (Fx : Finset ℤ) (l : List ℕ) (e : ℤ)
    (hv : Valid (high.map twinRow) l) (he : EndsAt (high.map twinRow) Fx l e) :
    IsPeak (high.map twinRow) Fx l e ↔
      AllPinned high Fx l e ∧
      ∀ (i p f : ℕ), high[i]? = some p → l[i]? = some f →
        ((∀ x ∈ Fx.filter (· < e), opnOff (high.map twinRow) l i x = true →
            (p : ℤ) ∣ 6 * ((f : ℤ) + x) - 1) → ¬ (p : ℤ) ∣ 6 * ((f : ℤ) - hs p + e) - 1) ∧
        ((∀ x ∈ Fx.filter (· < e), opnOff (high.map twinRow) l i x = true →
            (p : ℤ) ∣ 6 * ((f : ℤ) + x) + 1) → ¬ (p : ℤ) ∣ 6 * ((f : ℤ) + hs p + e) + 1) := by
  have hl : (high.map twinRow).length = l.length := valid_length _ _ hv
  have hmiss : ∀ (i p f : ℕ), high[i]? = some p → l[i]? = some f → (twinRow p).hit f e = false := by
    intro i p f hp hf
    exact (opn_iff_rows _ l e hl).mp he.2.1 i (twinRow p) f (by simp [hp]) hf
  have own : ∀ (i p f : ℕ), high[i]? = some p → l[i]? = some f → ∀ x ∈ Fx.filter (· < e),
      opnOff (high.map twinRow) l i x = true → (twinRow p).hit f x = true := by
    intro i p f hp hf x hx ho
    have hr : (high.map twinRow)[i]? = some (twinRow p) := by simp [hp]
    have hi : i < l.length := lt_of_get l i f hf
    have hx' : opn (high.map twinRow) l x = false := by
      by_contra hne
      have : x ∈ openSet (high.map twinRow) l (Fx.filter (· < e)) :=
        Finset.mem_filter.mpr ⟨hx, by simpa using hne⟩
      rw [he.2.2] at this
      simp at this
    have e1 := opn_set_eq (high.map twinRow) l i (twinRow p) f x hr hi
    rw [set_self_of_get l i f hf, hx', ho] at e1
    simpa using e1
  constructor
  · intro hpk
    refine ⟨fun i p f hp hf => (peak_row_pinned high hpr Fx l e hpk i p f hp hf).1, ?_⟩
    intro i p f hp hf
    have hm := hpr p (List.mem_iff_getElem?.mpr ⟨i, hp⟩)
    have hr : (high.map twinRow)[i]? = some (twinRow p) := by simp [hp]
    have hi : i < l.length := lt_of_get l i f hf
    have hhp := hh p (List.mem_iff_getElem?.mpr ⟨i, hp⟩)
    obtain ⟨-, -, hno⟩ := hpk
    constructor
    · intro hall hdv
      obtain ⟨u', hu', hd⟩ := exists_shift p (by omega) ((f : ℤ) - hs p)
      have hd' : (p : ℤ) ∣ (u' : ℤ) - f + hs p := by
        rw [show (u' : ℤ) - f + hs p = (u' : ℤ) - ((f : ℤ) - hs p) by ring]; exact hd
      have hk := one_class_move (high.map twinRow) l _ i p f u' hr hi hhp (Or.inl ⟨hall, hd'⟩)
      have hue : (twinRow p).hit u' e = true := by
        simp only [twinRow, decide_eq_true_eq]
        left
        have : 6 * ((u' : ℤ) + e) - 1 = (6 * ((f : ℤ) - hs p + e) - 1) + 6 * ((u' : ℤ) - ((f : ℤ) - hs p)) := by
          ring
        rw [this]; exact dvd_add hdv (dvd_mul_of_dvd_right hd 6)
      exact hno i (twinRow p) u' hr hi (by simp [twinRow, hu']) hue hk
    · intro hall hdv
      obtain ⟨u', hu', hd⟩ := exists_shift p (by omega) ((f : ℤ) + hs p)
      have hd' : (p : ℤ) ∣ (u' : ℤ) - f - hs p := by
        rw [show (u' : ℤ) - f - hs p = (u' : ℤ) - ((f : ℤ) + hs p) by ring]; exact hd
      have hk := one_class_move (high.map twinRow) l _ i p f u' hr hi hhp (Or.inr ⟨hall, hd'⟩)
      have hue : (twinRow p).hit u' e = true := by
        simp only [twinRow, decide_eq_true_eq]
        right
        have : 6 * ((u' : ℤ) + e) + 1 = (6 * ((f : ℤ) + hs p + e) + 1) + 6 * ((u' : ℤ) - ((f : ℤ) + hs p)) := by
          ring
        rw [this]; exact dvd_add hdv (dvd_mul_of_dvd_right hd 6)
      exact hno i (twinRow p) u' hr hi (by simp [twinRow, hu']) hue hk
  · rintro ⟨hpin, hcls⟩
    refine ⟨hv, he, ?_⟩
    intro i r u' hr hi hu' hue hk
    obtain ⟨p, hp, rfl⟩ : ∃ p, high[i]? = some p ∧ r = twinRow p := by
      simp only [List.getElem?_map] at hr
      cases hq : high[i]? with
      | none => simp [hq] at hr
      | some p =>
          simp only [hq, Option.map_some, Option.some.injEq] at hr
          exact ⟨p, rfl, hr.symm⟩
    obtain ⟨f, hf⟩ : ∃ f, l[i]? = some f := ⟨l[i], List.getElem?_eq_getElem hi⟩
    have hm := hpr p (List.mem_iff_getElem?.mpr ⟨i, hp⟩)
    have hhp := hh p (List.mem_iff_getElem?.mpr ⟨i, hp⟩)
    have hfp : f < p := by simpa [twinRow] using valid_mem _ l i (twinRow p) f hv hr hf
    have hu'p : u' < p := by simpa [twinRow] using hu'
    have hfe := hmiss i p f hp hf
    have hk' := (move_keeps_iff _ l _ i (twinRow p) u' hr hi).mp hk
    obtain ⟨x0, hx0, hx0o, -⟩ := hpin i p f hp hf
    have hc := one_class_onto p hm.1 hm.2 hhp f u' x0 e hfe (hk' x0 hx0 hx0o) hue
    obtain ⟨hA, hB⟩ := hcls i p f hp hf
    by_cases hm1 : ∀ x ∈ Fx.filter (· < e), opnOff (high.map twinRow) l i x = true →
        (p : ℤ) ∣ 6 * ((f : ℤ) + x) - 1
    · exact hA hm1 (hc.1 (hm1 x0 hx0 hx0o))
    by_cases hp1 : ∀ x ∈ Fx.filter (· < e), opnOff (high.map twinRow) l i x = true →
        (p : ℤ) ∣ 6 * ((f : ℤ) + x) + 1
    · exact hB hp1 (hc.2 (hp1 x0 hx0 hx0o))
    push Not at hm1 hp1
    obtain ⟨y, hy, hyo, hyn⟩ := hm1
    obtain ⟨x, hx, hxo, hxn⟩ := hp1
    have hyh := own i p f hp hf y hy hyo
    have hxh := own i p f hp hf x hx hxo
    simp only [twinRow, decide_eq_true_eq] at hyh hxh
    exact both_pinned_passes _ l _ i p f u' hm.1 hm.2 hr hi hfp hu'p x y hx hy hxo hyo
      (hxh.resolve_right hxn) (hyh.resolve_left hyn) e hfe hue hk

/-- The class death over the pinned tuples. -/
theorem cstar_pinned (high : List ℕ) (hpr : ∀ p ∈ high, p.Prime ∧ 5 ≤ p) (Fx : Finset ℤ) (c : ℤ)
    (hcF : c ∈ Fx)
    (hopen : ∀ l, Valid (high.map twinRow) l → ∃ x ∈ Fx, opn (high.map twinRow) l x = true)
    (hdie : ∀ l, Valid (high.map twinRow) l → openSet (high.map twinRow) l (Fx.filter (· < c)) = ∅ →
      opn (high.map twinRow) l c = true) :
    (∀ l e, Valid (high.map twinRow) l → EndsAt (high.map twinRow) Fx l e → e ≤ c) ∧
    (∀ l e, Valid (high.map twinRow) l → EndsAt (high.map twinRow) Fx l e →
      ∃ l' e', e ≤ e' ∧ e' ≤ c ∧ Valid (high.map twinRow) l' ∧ EndsAt (high.map twinRow) Fx l' e' ∧
        AllPinned high Fx l' e') ∧
    (∀ l, Valid (high.map twinRow) l → EndsAt (high.map twinRow) Fx l c → AllPinned high Fx l c) := by
  obtain ⟨hpk, hle⟩ := death_peak (high.map twinRow) Fx c hcF hdie
  refine ⟨hle, ?_, ?_⟩
  · intro l e hv he
    obtain ⟨l', e', h1, h2⟩ := exists_peak_above (high.map twinRow) Fx hopen _ l e le_rfl hv he
    exact ⟨l', e', h1, hle l' e' h2.1 h2.2.1, h2.1, h2.2.1,
      fun i p f hp hf => (peak_row_pinned high hpr Fx l' e' h2 i p f hp hf).1⟩
  · intro l hv he i p f hp hf
    exact (peak_row_pinned high hpr Fx l c (hpk l hv he) i p f hp hf).1

section localmax

variable {β α : Type} [LinearOrder α]

omit [LinearOrder α] in
theorem opnOff_of_opn (rs : List (Row β α)) (l : List β) (i : ℕ) (r : Row β α) (f u' : β) (x : α)
    (hr : rs[i]? = some r) (hi : i < l.length) (hf : l[i]? = some f)
    (h : opn rs l x = true ∨ opn rs (l.set i u') x = true) : opnOff rs l i x = true := by
  rcases h with h | h
  · have e1 := opn_set_eq rs l i r f x hr hi
    rw [set_self_of_get l i f hf, h] at e1
    cases hb : opnOff rs l i x
    · rw [hb, Bool.and_false] at e1; exact absurd e1 (by decide)
    · rfl
  · have e1 := opn_set_eq rs l i r u' x hr hi
    rw [h] at e1
    cases hb : opnOff rs l i x
    · rw [hb, Bool.and_false] at e1; exact absurd e1 (by decide)
    · rfl

/-- A peak is a local maximum of the run end: every one-row neighbour that ends, ends at or before `e`. -/
theorem peak_local_max (rs : List (Row β α)) (Fx : Finset α) (l : List β) (e : α)
    (hpk : IsPeak rs Fx l e) (i : ℕ) (r : Row β α) (u' : β) (hr : rs[i]? = some r) (hi : i < l.length)
    (hu' : u' ∈ r.Φ) (e2 : α) (he2 : EndsAt rs Fx (l.set i u') e2) : e2 ≤ e := by
  obtain ⟨_, ⟨heF, heo, _⟩, hno⟩ := hpk
  by_contra hlt
  push Not at hlt
  have hsub : Fx.filter (· < e) ⊆ Fx.filter (· < e2) := by
    intro x hx
    obtain ⟨hxF, hxe⟩ := Finset.mem_filter.mp hx
    exact Finset.mem_filter.mpr ⟨hxF, lt_trans hxe hlt⟩
  have hk := alive_mono rs (l.set i u') _ _ hsub he2.2.2
  have hstruck : opn rs (l.set i u') e = false := by
    by_contra hne
    have : e ∈ openSet rs (l.set i u') (Fx.filter (· < e2)) :=
      Finset.mem_filter.mpr ⟨Finset.mem_filter.mpr ⟨heF, hlt⟩, by simpa using hne⟩
    rw [he2.2.2] at this
    simp at this
  obtain ⟨f, hf⟩ : ∃ f, l[i]? = some f := ⟨l[i], List.getElem?_eq_getElem hi⟩
  have hoff := opnOff_of_opn rs l i r f u' e hr hi hf (Or.inl heo)
  have e1 := opn_set_eq rs l i r u' e hr hi
  rw [hstruck, hoff] at e1
  have hhit : r.hit u' e = true := by
    cases hb : r.hit u' e
    · rw [hb] at e1; exact absurd e1 (by decide)
    · rfl
  exact hno i r u' hr hi hu' hhit hk

/-- No descent by one row: a one-row neighbour of a tuple ending at `e` that ends below `e` is not a peak (the
move back strikes every fixed column below its end, and its end). -/
theorem no_descent (rs : List (Row β α)) (Fx : Finset α) (l : List β) (e : α) (hv : Valid rs l)
    (he : EndsAt rs Fx l e) (i : ℕ) (r : Row β α) (u' : β) (hr : rs[i]? = some r) (hi : i < l.length)
    (e2 : α) (he2 : EndsAt rs Fx (l.set i u') e2) (hlt : e2 < e) : ¬ IsPeak rs Fx (l.set i u') e2 := by
  intro hpk2
  obtain ⟨f, hf⟩ : ∃ f, l[i]? = some f := ⟨l[i], List.getElem?_eq_getElem hi⟩
  have hback : (l.set i u').set i f = l := by
    rw [List.set_set]; exact set_self_of_get l i f hf
  have hsub : Fx.filter (· < e2) ⊆ Fx.filter (· < e) := by
    intro x hx
    obtain ⟨hxF, hxe⟩ := Finset.mem_filter.mp hx
    exact Finset.mem_filter.mpr ⟨hxF, lt_trans hxe hlt⟩
  have hk : openSet rs ((l.set i u').set i f) (Fx.filter (· < e2)) = ∅ := by
    rw [hback]; exact alive_mono rs l _ _ hsub he.2.2
  have hstruck : opn rs l e2 = false := by
    by_contra hne
    have : e2 ∈ openSet rs l (Fx.filter (· < e)) :=
      Finset.mem_filter.mpr ⟨Finset.mem_filter.mpr ⟨he2.1, hlt⟩, by simpa using hne⟩
    rw [he.2.2] at this
    simp at this
  have hoff := opnOff_of_opn rs l i r f u' e2 hr hi hf (Or.inr he2.2.1)
  have e1 := opn_set_eq rs l i r f e2 hr hi
  rw [set_self_of_get l i f hf, hstruck, hoff] at e1
  have hhit : r.hit f e2 = true := by
    cases hb : r.hit f e2
    · rw [hb] at e1; exact absurd e1 (by decide)
    · rfl
  exact hpk2.2.2 i r f hr (by simpa using hi) (valid_mem rs l i r f hv hr hf) hhit hk

end localmax

end LineS
