import LineSK29Move

/-!
# Line S, K30: the window of a rigid tuple, and the pins at the class death

* `twin_phase_on`: for a prime `p ≥ 5` every column `c` has a phase `u < p` of the twin row that strikes it.
* `death_row_pinned`: at a class death (every valid tuple alive on `E` leaves `c` open), every row of every valid
  tuple alive on `E` has a pin in `E`: a column of `E` struck by that row and by no other.  Each phase of the row
  on `c` misses one of its pins.
* `rigid_window`: section 4, steps 1 to 4, of session 68 in one theorem.  A valid tuple of `m` twin rows, each
  with a pin in each class over `E = {x ∈ Fx | x ≤ r}`, in a class dying at `c` over its window `E_c`: a column is
  open iff it is congruent to no pin modulo its row; the tuple does not strike all of `E_c` and `c`; `2 m ≤ |E|`;
  and every `t` with fewer than `2 m` columns of `Fx` at or below it lies below `r` (so `r` is at least the
  `2 m`-th column of `Fx`).  No hypothesis that the tuple is alive on `E` is needed.
-/

open Finset

namespace LineS

theorem twin_phase_on (p : ℕ) (hp : p.Prime) (h5 : 5 ≤ p) (c : ℤ) :
    ∃ u : ℕ, u < p ∧ (twinRow p).hit u c = true := by
  have : Fact p.Prime := ⟨hp⟩
  have h6 := six_ne_zero p hp h5
  let v : ZMod p := (6 : ZMod p)⁻¹ - (c : ZMod p)
  refine ⟨v.val, ZMod.val_lt v, ?_⟩
  simp only [twinRow, decide_eq_true_eq]
  left
  rw [← ZMod.intCast_zmod_eq_zero_iff_dvd]
  push_cast
  rw [ZMod.natCast_zmod_val]
  simp only [v]
  rw [sub_add_cancel, mul_inv_cancel₀ h6, sub_self]

/-- At a class death every row of every valid alive tuple has a pin, and each phase of that row on `c` misses
one of its pins. -/
theorem death_row_pinned (high : List ℕ) (hpr : ∀ p ∈ high, p.Prime ∧ 5 ≤ p) (E : Finset ℤ) (c : ℤ)
    (hdie : ∀ l, Valid (high.map twinRow) l → openSet (high.map twinRow) l E = ∅ →
      opn (high.map twinRow) l c = true)
    (l : List ℕ) (hv : Valid (high.map twinRow) l) (halive : openSet (high.map twinRow) l E = ∅)
    (i p f : ℕ) (hp : high[i]? = some p) (hf : l[i]? = some f) :
    (∃ x ∈ E, opnOff (high.map twinRow) l i x = true ∧ (twinRow p).hit f x = true) ∧
    ∀ u' : ℕ, u' < p → (twinRow p).hit u' c = true →
      ∃ x ∈ E, opnOff (high.map twinRow) l i x = true ∧ (twinRow p).hit f x = true ∧
        (twinRow p).hit u' x = false := by
  have hm := hpr p (List.mem_iff_getElem?.mpr ⟨i, hp⟩)
  have hr : (high.map twinRow)[i]? = some (twinRow p) := by simp [hp]
  have hi : i < l.length := lt_of_get l i f hf
  -- a pin of the row: open to the others, so struck by the row itself
  have own : ∀ x ∈ E, opnOff (high.map twinRow) l i x = true → (twinRow p).hit f x = true := by
    intro x hx ho
    have hx' : opn (high.map twinRow) l x = false := by
      by_contra hne
      have : x ∈ openSet (high.map twinRow) l E :=
        Finset.mem_filter.mpr ⟨hx, by simpa using hne⟩
      rw [halive] at this
      simp at this
    have e := opn_set_eq (high.map twinRow) l i (twinRow p) f x hr hi
    rw [set_self_of_get l i f hf, hx', ho] at e
    simpa using e
  have key : ∀ u' : ℕ, u' < p → (twinRow p).hit u' c = true →
      ∃ x ∈ E, opnOff (high.map twinRow) l i x = true ∧ (twinRow p).hit f x = true ∧
        (twinRow p).hit u' x = false := by
    intro u' hu' hc
    obtain ⟨x, hx, ho, hmiss⟩ := (death_iff_pins (high.map twinRow) E c).mp hdie l i (twinRow p) u' hv halive
      hr hi (by simp [twinRow, hu']) hc
    exact ⟨x, hx, ho, own x hx ho, hmiss⟩
  refine ⟨?_, key⟩
  obtain ⟨u', hu', hc⟩ := twin_phase_on p hm.1 hm.2 c
  obtain ⟨x, hx, ho, hfx, -⟩ := key u' hu' hc
  exact ⟨x, hx, ho, hfx⟩

/-- Section 4, steps 1 to 4, of session 68: the window of a rigid tuple. -/
theorem rigid_window (high : List ℕ) (hpr : ∀ p ∈ high, p.Prime ∧ 5 ≤ p) (l : List ℕ)
    (hv : Valid (high.map twinRow) l) (Fx : Finset ℤ) (r : ℤ) (xs ys : List ℤ)
    (hxl : high.length = xs.length) (hyl : high.length = ys.length)
    (hpin : ∀ i < high.length, ∃ (p f : ℕ) (x y : ℤ), high[i]? = some p ∧ l[i]? = some f ∧
      xs[i]? = some x ∧ ys[i]? = some y ∧ x ∈ Fx.filter (· ≤ r) ∧ y ∈ Fx.filter (· ≤ r) ∧
      opnOff (high.map twinRow) l i x = true ∧ opnOff (high.map twinRow) l i y = true ∧
      (p : ℤ) ∣ 6 * ((f : ℤ) + x) - 1 ∧ (p : ℤ) ∣ 6 * ((f : ℤ) + y) + 1)
    (Ec : Finset ℤ) (c : ℤ)
    (hdie : ∀ l', Valid (high.map twinRow) l' → openSet (high.map twinRow) l' Ec = ∅ →
      opn (high.map twinRow) l' c = true) :
    (∀ z : ℤ, opn (high.map twinRow) l z = true ↔
      ∀ (i p : ℕ) (x y : ℤ), high[i]? = some p → xs[i]? = some x → ys[i]? = some y →
        ¬ (p : ℤ) ∣ z - x ∧ ¬ (p : ℤ) ∣ z - y) ∧
    openSet (high.map twinRow) l (insert c Ec) ≠ ∅ ∧
    2 * high.length ≤ (Fx.filter (· ≤ r)).card ∧
    ∀ t : ℤ, (Fx.filter (· ≤ t)).card < 2 * high.length → t < r := by
  have hl : high.length = l.length := by simpa using valid_length _ _ hv
  have hcard : 2 * high.length ≤ (Fx.filter (· ≤ r)).card := by
    refine pins_card high hpr l (Fx.filter (· ≤ r)) hl (fun i => xs.getD i 0) (fun i => ys.getD i 0) ?_
    intro i hi
    obtain ⟨p, f, x, y, hp, hf, hx, hy, hxE, hyE, hxo, hyo, h1, h2⟩ := hpin i hi
    have ex : xs.getD i 0 = x := by simp [List.getD_eq_getElem?_getD, hx]
    have ey : ys.getD i 0 = y := by simp [List.getD_eq_getElem?_getD, hy]
    refine ⟨p, f, hp, hf, ?_⟩
    simp only [ex, ey]
    exact ⟨hxE, hyE, hxo, hyo, h1, h2⟩
  refine ⟨fun z => rigid_run high hpr l xs ys hl hxl hyl ?_ z, dies_ends _ Ec c hdie l hv, hcard, ?_⟩
  · intro i p f x y hp hf hx hy
    obtain ⟨p', f', x', y', hp', hf', hx', hy', -, -, -, -, h1, h2⟩ := hpin i (lt_of_get high i p hp)
    rw [hp] at hp'; rw [hf] at hf'; rw [hx] at hx'; rw [hy] at hy'
    simp only [Option.some.injEq] at hp' hf' hx' hy'
    subst hp' hf' hx' hy'
    exact ⟨h1, h2⟩
  · intro t ht
    by_contra hle
    push Not at hle
    have sub : Fx.filter (· ≤ r) ⊆ Fx.filter (· ≤ t) := by
      intro z hz
      simp only [Finset.mem_filter] at hz ⊢
      exact ⟨hz.1, le_trans hz.2 hle⟩
    have := Finset.card_le_card sub
    omega

end LineS
