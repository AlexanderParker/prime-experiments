import LineSK27Death

/-!
# Line S, K28: the death law over tuples, rigid tuples, and where a rigid run ends

* `oldOK_of_old`, `union_twin_old`: K20's `old` (the class of `c` modulo `p` met by a column of `E`) gives
  `OldOK` by definition, so U1 in two teeth holds with no hypothesis beyond the rows.
* `opnOff`, `opn_set_eq`, `move_keeps_iff`: a one-row move of the row `i` to `u'` keeps `E` struck iff `u'`
  strikes every pin of the row (every column of `E` open to the other rows).
* `death_iff`, `death_iff_pins`: a class dies at `c` (every valid alive tuple leaves `c` open) iff no valid alive
  tuple has a one-row move onto `c` keeping `E` struck; iff every such move misses a pin.
* `alive_mono`, `pin_persist`, `rigid_persist`: alive and pins persist as the window grows.
* `twin_hit_pins`, `rigid_phase_unique`, `rigid_no_move`, `rigid_isolated`: two teeth.  With a pin `x` in one
  class of the phase `f` and `y` in the other, the row strikes `c` iff `c ≡ x` or `c ≡ y` mod `p`; the phase is
  the only one in `[0, p)` on both pins; a rigid row has no move keeping `E` struck, a rigid tuple no alive
  one-row neighbour.
* `opn_iff_rows`, `rigid_run`: a tuple with pin pairs `(x_p, y_p)` leaves `c` open iff `c` is congruent to no pin
  modulo its row: its run ends at the first fixed column after `E` congruent to no pin.
-/

open Finset

namespace LineS

/-! ## K20's old marking -/

/-- K20's `old`: the class of `c` modulo `p` is met by a column of `E`. -/
def oldMark (E : Finset ℤ) (c : ℤ) (p : ℕ) : Bool := decide (∃ x ∈ E, (p : ℤ) ∣ x - c)

theorem twin_hit_shift (p f : ℕ) (x c : ℤ) (h : (p : ℤ) ∣ x - c) :
    (twinRow p).hit f c = (twinRow p).hit f x := by
  simp only [twinRow]
  have h6 : (p : ℤ) ∣ 6 * (x - c) := dvd_mul_of_dvd_right h 6
  have e1 : (p : ℤ) ∣ 6 * ((f : ℤ) + c) - 1 ↔ (p : ℤ) ∣ 6 * ((f : ℤ) + x) - 1 := by
    have : 6 * ((f : ℤ) + x) - 1 = (6 * ((f : ℤ) + c) - 1) + 6 * (x - c) := by ring
    rw [this]; exact (dvd_add_left h6).symm
  have e2 : (p : ℤ) ∣ 6 * ((f : ℤ) + c) + 1 ↔ (p : ℤ) ∣ 6 * ((f : ℤ) + x) + 1 := by
    have : 6 * ((f : ℤ) + x) + 1 = (6 * ((f : ℤ) + c) + 1) + 6 * (x - c) := by ring
    rw [this]; exact (dvd_add_left h6).symm
  exact decide_eq_decide.mpr (or_congr e1 e2)

theorem oldOK_of_old (E : Finset ℤ) (c : ℤ) : ∀ high : List ℕ,
    OldOK E c (high.map twinRow) (high.map (oldMark E c))
  | [] => trivial
  | p :: high => by
      simp only [List.map_cons, OldOK]
      refine ⟨?_, oldOK_of_old E c high⟩
      intro ho u _ hu
      simp only [oldMark, decide_eq_true_eq] at ho
      obtain ⟨x, hx, hxc⟩ := ho
      exact ⟨x, hx, by rw [← twin_hit_shift p u x c hxc]; exact hu⟩

/-- U1 in two teeth with K20's old marking: no hypothesis beyond the rows. -/
theorem union_twin_old (high : List ℕ) (hpr : ∀ p ∈ high, p.Prime ∧ 5 ≤ p) (E : Finset ℤ) (c : ℤ) :
    Ex (high.map twinRow) (fun l => prodLev (chainLevs E 2 (high.map twinRow) (high.map (oldMark E c))) l
        * (if openSet (high.map twinRow) l E = ∅ then 1 else 0))
      ≤ Ex (high.map twinRow) (fun l => indO (high.map twinRow) l c
          * (if openSet (high.map twinRow) l E = ∅ then 1 else 0))
        + Ex (high.map twinRow) (fun l => indB ((high.map twinRow).map (jSet E c)) l
          * (if openSet (high.map twinRow) l E = ∅ then 1 else 0)) :=
  union_twin high hpr E c (high.map (oldMark E c)) (by simp) (oldOK_of_old E c high)

/-! ## One-row moves and pins -/

section moves2

variable {β α : Type} [DecidableEq α]

/-- The column `x` is open to every row of `l` except the row `i`. -/
def opnOff : List (Row β α) → List β → ℕ → α → Bool
  | [], _, _, _ => true
  | _ :: _, [], _, _ => true
  | _ :: rs, _ :: l, 0, x => opn rs l x
  | r :: rs, f :: l, i + 1, x => !(r.hit f x) && opnOff rs l i x

omit [DecidableEq α] in
theorem opn_set_eq : ∀ (rs : List (Row β α)) (l : List β) (i : ℕ) (r : Row β α) (u' : β) (x : α),
    rs[i]? = some r → i < l.length → opn rs (l.set i u') x = (!(r.hit u' x) && opnOff rs l i x)
  | [], _, _, _, _, _, hr, _ => by simp at hr
  | _ :: _, [], _, _, _, _, _, hi => by simp at hi
  | r0 :: rs, u :: l, 0, r, u', x, hr, _ => by
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hr
      subst hr
      simp [opn, opnOff]
  | r0 :: rs, u :: l, i + 1, r, u', x, hr, hi => by
      simp only [List.getElem?_cons_succ] at hr
      simp only [List.set_cons_succ, opn, opnOff]
      rw [opn_set_eq rs l i r u' x hr (by simpa using hi)]
      cases r0.hit u x <;> cases r.hit u' x <;> simp

/-- A one-row move keeps `E` struck iff the new phase strikes every pin of the row. -/
theorem move_keeps_iff (rs : List (Row β α)) (l : List β) (E : Finset α) (i : ℕ) (r : Row β α) (u' : β)
    (hr : rs[i]? = some r) (hi : i < l.length) :
    openSet rs (l.set i u') E = ∅ ↔ ∀ x ∈ E, opnOff rs l i x = true → r.hit u' x = true := by
  rw [openSet, Finset.filter_eq_empty_iff]
  constructor
  · intro h x hx hoff
    have := h hx
    rw [opn_set_eq rs l i r u' x hr hi] at this
    cases hh : r.hit u' x
    · rw [hh, hoff] at this; simp at this
    · rfl
  · intro h x hx hopen
    rw [opn_set_eq rs l i r u' x hr hi] at hopen
    simp only [Bool.and_eq_true, Bool.not_eq_true'] at hopen
    have := h x hx hopen.2
    rw [hopen.1] at this
    exact Bool.false_ne_true this

theorem set_self_of_get : ∀ (l : List β) (i : ℕ) (u : β), l[i]? = some u → l.set i u = l
  | [], _, _, h => by simp at h
  | a :: l, 0, u, h => by
      simp only [List.getElem?_cons_zero, Option.some.injEq] at h
      subst h; rfl
  | a :: l, i + 1, u, h => by
      simp only [List.getElem?_cons_succ] at h
      simp [List.set_cons_succ, set_self_of_get l i u h]

omit [DecidableEq α] in
theorem valid_mem : ∀ (rs : List (Row β α)) (l : List β) (i : ℕ) (r : Row β α) (u : β),
    Valid rs l → rs[i]? = some r → l[i]? = some u → u ∈ r.Φ
  | [], _, _, _, _, _, hr, _ => by simp at hr
  | _ :: _, [], _, _, _, _, _, hu => by simp at hu
  | r0 :: rs, u0 :: l, 0, r, u, hv, hr, hu => by
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hr hu
      subst hr; subst hu; exact hv.1
  | r0 :: rs, u0 :: l, i + 1, r, u, hv, hr, hu => by
      simp only [List.getElem?_cons_succ] at hr hu
      exact valid_mem rs l i r u hv.2 hr hu

omit [DecidableEq α] in
theorem valid_length : ∀ (rs : List (Row β α)) (l : List β), Valid rs l → rs.length = l.length
  | [], [], _ => rfl
  | _ :: rs, _ :: l, h => by simp [valid_length rs l h.2]
  | [], _ :: _, h => by simp [Valid] at h
  | _ :: _, [], h => by simp [Valid] at h

theorem lt_of_get {γ : Type} (l : List γ) (i : ℕ) (u : γ) (h : l[i]? = some u) : i < l.length := by
  by_contra hc
  rw [List.getElem?_eq_none (by omega)] at h
  simp at h

/-- The death law over tuples: every valid alive tuple leaves `c` open iff no valid alive tuple has a one-row
move onto `c` that keeps `E` struck. -/
theorem death_iff (rs : List (Row β α)) (E : Finset α) (c : α) :
    (∀ l, Valid rs l → openSet rs l E = ∅ → opn rs l c = true) ↔
    ¬ ∃ (l : List β) (i : ℕ) (r : Row β α) (u' : β), Valid rs l ∧ openSet rs l E = ∅ ∧ rs[i]? = some r ∧
      i < l.length ∧ u' ∈ r.Φ ∧ r.hit u' c = true ∧ openSet rs (l.set i u') E = ∅ := by
  constructor
  · rintro hdead ⟨l, i, r, u', hv, _, hr, hi, hu', hc, hk⟩
    have := hdead (l.set i u') (valid_set rs l i r u' hv hr hu') hk
    rw [opn_set_hit rs l i r u' c hr hi hc] at this
    exact Bool.false_ne_true this
  · intro hno l hv halive
    by_contra hc
    have hc' : opn rs l c = false := by simpa using hc
    obtain ⟨i, r, u, hr, hu, hh⟩ := strike_has_row rs l c hc'
    apply hno
    refine ⟨l, i, r, u, hv, halive, hr, lt_of_get l i u hu, valid_mem rs l i r u hv hr hu, hh, ?_⟩
    rw [set_self_of_get l i u hu]
    exact halive

/-- The death law in pins: the class dies at `c` iff every one-row move of a valid alive tuple onto `c` misses
a pin of the moved row. -/
theorem death_iff_pins (rs : List (Row β α)) (E : Finset α) (c : α) :
    (∀ l, Valid rs l → openSet rs l E = ∅ → opn rs l c = true) ↔
    ∀ (l : List β) (i : ℕ) (r : Row β α) (u' : β), Valid rs l → openSet rs l E = ∅ → rs[i]? = some r →
      i < l.length → u' ∈ r.Φ → r.hit u' c = true →
      ∃ x ∈ E, opnOff rs l i x = true ∧ r.hit u' x = false := by
  rw [death_iff]
  constructor
  · intro hno l i r u' hv ha hr hi hu' hc
    by_contra hx
    push Not at hx
    apply hno
    refine ⟨l, i, r, u', hv, ha, hr, hi, hu', hc, ?_⟩
    rw [move_keeps_iff rs l E i r u' hr hi]
    intro x hxE hoff
    have := hx x hxE hoff
    simpa using this
  · rintro h ⟨l, i, r, u', hv, ha, hr, hi, hu', hc, hk⟩
    obtain ⟨x, hxE, hoff, hmiss⟩ := h l i r u' hv ha hr hi hu' hc
    rw [move_keeps_iff rs l E i r u' hr hi] at hk
    have := hk x hxE hoff
    rw [hmiss] at this
    exact Bool.false_ne_true this

/-- Alive persists downward: a tuple striking `E'` strikes every `E ⊆ E'`. -/
theorem alive_mono (rs : List (Row β α)) (l : List β) (E E' : Finset α) (hE : E ⊆ E')
    (h : openSet rs l E' = ∅) : openSet rs l E = ∅ := by
  rw [openSet, Finset.filter_eq_empty_iff] at h ⊢
  exact fun x hx => h (hE hx)

omit [DecidableEq α] in
/-- A pin over `E` is a pin over every `E' ⊇ E` (the tuple is fixed; the pin keeps its strikes). -/
theorem pin_persist (rs : List (Row β α)) (l : List β) (i : ℕ) (E E' : Finset α) (hE : E ⊆ E') (x : α)
    (h : x ∈ E ∧ opnOff rs l i x = true) : x ∈ E' ∧ opnOff rs l i x = true :=
  ⟨hE h.1, h.2⟩

omit [DecidableEq α] in
theorem opn_iff_rows : ∀ (rs : List (Row β α)) (l : List β) (c : α), rs.length = l.length →
    (opn rs l c = true ↔ ∀ (i : ℕ) (r : Row β α) (u : β), rs[i]? = some r → l[i]? = some u → r.hit u c = false)
  | [], [], c, _ => by simp [opn]
  | [], _ :: _, _, h => by simp at h
  | _ :: _, [], _, h => by simp at h
  | r :: rs, u :: l, c, h => by
      have ih := opn_iff_rows rs l c (by simpa using h)
      simp only [opn, Bool.and_eq_true, Bool.not_eq_true', ih]
      constructor
      · rintro ⟨h0, hrest⟩ i r' u' hr hu
        cases i with
        | zero =>
            simp only [List.getElem?_cons_zero, Option.some.injEq] at hr hu
            subst hr; subst hu; exact h0
        | succ i =>
            simp only [List.getElem?_cons_succ] at hr hu
            exact hrest i r' u' hr hu
      · intro hall
        exact ⟨hall 0 r u (by simp) (by simp),
          fun i r' u' hr hu => hall (i + 1) r' u' (by simpa using hr) (by simpa using hu)⟩

end moves2

/-! ## Two teeth: pins fix the phase and the run -/

/-- With a pin `x` in one class of `f` and `y` in the other, the row strikes `c` iff `c ≡ x` or `c ≡ y`. -/
theorem twin_hit_pins (p : ℕ) (hp : p.Prime) (h5 : 5 ≤ p) (f : ℕ) (x y c : ℤ)
    (hx : (p : ℤ) ∣ 6 * ((f : ℤ) + x) - 1) (hy : (p : ℤ) ∣ 6 * ((f : ℤ) + y) + 1) :
    (twinRow p).hit f c = true ↔ ((p : ℤ) ∣ c - x ∨ (p : ℤ) ∣ c - y) := by
  have : Fact p.Prime := ⟨hp⟩
  have h6 := six_ne_zero p hp h5
  simp only [twinRow, decide_eq_true_eq]
  simp only [← ZMod.intCast_zmod_eq_zero_iff_dvd] at hx hy ⊢
  push_cast at hx hy ⊢
  constructor
  · rintro (h | h)
    · left
      have : (6 : ZMod p) * ((c : ZMod p) - x) = 0 := by linear_combination h - hx
      rcases mul_eq_zero.mp this with h' | h'
      · exact absurd h' h6
      · exact h'
    · right
      have : (6 : ZMod p) * ((c : ZMod p) - y) = 0 := by linear_combination h - hy
      rcases mul_eq_zero.mp this with h' | h'
      · exact absurd h' h6
      · exact h'
  · rintro (h | h)
    · left; linear_combination hx + 6 * h
    · right; linear_combination hy + 6 * h

/-- The phase of a rigid row is the only phase in `[0, p)` striking both of its pins. -/
theorem rigid_phase_unique (p : ℕ) (hp : p.Prime) (h5 : 5 ≤ p) (f f' : ℕ) (hf : f < p) (hf' : f' < p)
    (x y : ℤ) (hx : (p : ℤ) ∣ 6 * ((f : ℤ) + x) - 1) (hy : (p : ℤ) ∣ 6 * ((f : ℤ) + y) + 1)
    (hx' : (twinRow p).hit f' x = true) (hy' : (twinRow p).hit f' y = true) : f' = f := by
  have h := twin_rigid p hp h5 f f' x y hx hy hx' hy'
  have h0 : (f' : ℤ) - f = 0 :=
    Int.eq_zero_of_abs_lt_dvd h (abs_lt.mpr ⟨by omega, by omega⟩)
  omega

/-- A rigid row (pins `x`, `y` in the two classes of its phase `f`) has no move keeping `E` struck. -/
theorem rigid_no_move (rs : List (Row ℕ ℤ)) (l : List ℕ) (E : Finset ℤ) (i p f u' : ℕ)
    (hp : p.Prime) (h5 : 5 ≤ p) (hr : rs[i]? = some (twinRow p)) (hi : i < l.length)
    (hf : f < p) (hu' : u' < p) (x y : ℤ) (hxE : x ∈ E) (hyE : y ∈ E)
    (hxo : opnOff rs l i x = true) (hyo : opnOff rs l i y = true)
    (hx : (p : ℤ) ∣ 6 * ((f : ℤ) + x) - 1) (hy : (p : ℤ) ∣ 6 * ((f : ℤ) + y) + 1)
    (hk : openSet rs (l.set i u') E = ∅) : u' = f := by
  rw [move_keeps_iff rs l E i (twinRow p) u' hr hi] at hk
  exact rigid_phase_unique p hp h5 f u' hf hu' x y hx hy (hk x hxE hxo) (hk y hyE hyo)

/-- Rigidity persists: pins in `E ⊆ E'` forbid every move keeping `E'` struck. -/
theorem rigid_persist (rs : List (Row ℕ ℤ)) (l : List ℕ) (E E' : Finset ℤ) (hE : E ⊆ E') (i p f u' : ℕ)
    (hp : p.Prime) (h5 : 5 ≤ p) (hr : rs[i]? = some (twinRow p)) (hi : i < l.length)
    (hf : f < p) (hu' : u' < p) (x y : ℤ) (hxE : x ∈ E) (hyE : y ∈ E)
    (hxo : opnOff rs l i x = true) (hyo : opnOff rs l i y = true)
    (hx : (p : ℤ) ∣ 6 * ((f : ℤ) + x) - 1) (hy : (p : ℤ) ∣ 6 * ((f : ℤ) + y) + 1)
    (hk : openSet rs (l.set i u') E' = ∅) : u' = f :=
  rigid_no_move rs l E' i p f u' hp h5 hr hi hf hu' x y (hE hxE) (hE hyE) hxo hyo hx hy hk

theorem get_some_of_len {γ δ : Type} (a : List γ) (b : List δ) (i : ℕ) (x : γ) (h : a.length = b.length)
    (hx : a[i]? = some x) : ∃ y, b[i]? = some y := by
  have hi := lt_of_get a i x hx
  exact ⟨b[i]'(by omega), List.getElem?_eq_getElem (by omega)⟩

/-- A rigid tuple has no alive one-row neighbour: every move of a row keeping `E` struck is no move. -/
theorem rigid_isolated (high : List ℕ) (hpr : ∀ p ∈ high, p.Prime ∧ 5 ≤ p) (l : List ℕ) (E : Finset ℤ)
    (hv : Valid (high.map twinRow) l)
    (hrig : ∀ (i p f : ℕ), high[i]? = some p → l[i]? = some f → ∃ x ∈ E, ∃ y ∈ E,
      opnOff (high.map twinRow) l i x = true ∧ opnOff (high.map twinRow) l i y = true ∧
      (p : ℤ) ∣ 6 * ((f : ℤ) + x) - 1 ∧ (p : ℤ) ∣ 6 * ((f : ℤ) + y) + 1)
    (i p u' : ℕ) (hp : high[i]? = some p) (hu' : u' < p)
    (hk : openSet (high.map twinRow) (l.set i u') E = ∅) : l[i]? = some u' := by
  have hm := hpr p (List.mem_iff_getElem?.mpr ⟨i, hp⟩)
  have hr : (high.map twinRow)[i]? = some (twinRow p) := by simp [hp]
  have hlen : high.length = l.length := by simpa using valid_length _ _ hv
  obtain ⟨f, hf⟩ := get_some_of_len high l i p hlen hp
  have hfp : f < p := by
    have := valid_mem _ _ i _ f hv hr hf
    simpa [twinRow] using this
  obtain ⟨x, hxE, y, hyE, hxo, hyo, hx, hy⟩ := hrig i p f hp hf
  have := rigid_no_move _ l E i p f u' hm.1 hm.2 hr (lt_of_get l i f hf) hfp hu' x y hxE hyE hxo hyo hx hy hk
  rw [this]; exact hf

/-- Where a run of pinned rows ends: with the pin pairs `(x_i, y_i)` of the rows (one in each class of the
row's phase), the tuple leaves `c` open iff `c` is congruent to no pin modulo its row. -/
theorem rigid_run (high : List ℕ) (hpr : ∀ p ∈ high, p.Prime ∧ 5 ≤ p) (l : List ℕ) (xs ys : List ℤ)
    (hl : high.length = l.length) (hxl : high.length = xs.length) (hyl : high.length = ys.length)
    (hpin : ∀ (i p f : ℕ) (x y : ℤ), high[i]? = some p → l[i]? = some f → xs[i]? = some x → ys[i]? = some y →
      (p : ℤ) ∣ 6 * ((f : ℤ) + x) - 1 ∧ (p : ℤ) ∣ 6 * ((f : ℤ) + y) + 1) (c : ℤ) :
    opn (high.map twinRow) l c = true ↔
      ∀ (i p : ℕ) (x y : ℤ), high[i]? = some p → xs[i]? = some x → ys[i]? = some y →
        ¬ (p : ℤ) ∣ c - x ∧ ¬ (p : ℤ) ∣ c - y := by
  rw [opn_iff_rows _ l c (by simpa using hl)]
  constructor
  · intro h i p x y hp hxi hyi
    obtain ⟨f, hf⟩ := get_some_of_len high l i p hl hp
    have hpi := hpin i p f x y hp hf hxi hyi
    have hm := hpr p (List.mem_iff_getElem?.mpr ⟨i, hp⟩)
    have h0 := h i (twinRow p) f (by simp [hp]) hf
    rw [← not_or, ← twin_hit_pins p hm.1 hm.2 f x y c hpi.1 hpi.2]
    simp [h0]
  · intro h i r f hr hf
    rw [List.getElem?_map] at hr
    cases hh : high[i]? with
    | none => simp [hh] at hr
    | some p =>
        simp only [hh, Option.map_some, Option.some.injEq] at hr
        subst hr
        obtain ⟨x, hxi⟩ := get_some_of_len high xs i p hxl hh
        obtain ⟨y, hyi⟩ := get_some_of_len high ys i p hyl hh
        have hpi := hpin i p f x y hh hf hxi hyi
        have hm := hpr p (List.mem_iff_getElem?.mpr ⟨i, hh⟩)
        have hn := h i p x y hh hxi hyi
        by_contra hc
        have hc' : (twinRow p).hit f c = true := by simpa using hc
        rcases (twin_hit_pins p hm.1 hm.2 f x y c hpi.1 hpi.2).mp hc' with h1 | h1
        · exact hn.1 h1
        · exact hn.2 h1

end LineS
