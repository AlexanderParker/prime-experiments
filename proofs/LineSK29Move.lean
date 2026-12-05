import LineSK28Rigid

/-!
# Line S, K29: the one-class move, the placement law at the pin steps, the pins of a rigid tuple

* `opnOff_other`: a column open to every row except `i` is missed by every row `k ≠ i`.
* `twin_hit_minus_move`, `twin_hit_plus_move`: in two teeth, a column struck in the `-` class of the phase `f`
  is struck in the `+` class of `f - h` (`3 h ≡ 1`), and a column struck in the `+` class of `f` in the `-` class
  of `f + h`.
* `one_class_move`, `one_class_neighbour`: a row whose pins all lie in one class keeps every pin at the
  neighbour phase `f ∓ h`, so the move keeps `E` struck: the tuple has an alive one-row neighbour (`u' ≠ f`).
* `placement_pin_step`: in the order of the rows' first pins, at a step where the first column `g` of `E` left
  open by the placed rows is a pin, the next row (the unplaced row with the least first pin) is the row of that
  pin, its first pin is `g`, and it strikes `g`.
* `pins_card`: a rigid tuple of `m` twin rows has `2 m` distinct pins in `E`, so `2 m ≤ |E|`.
* `dies_ends`: a class dying at `c` (every valid tuple alive on `E` leaves `c` open) has no valid tuple alive on
  `E ∪ {c}`: every run ends at `c` or before.
-/

open Finset

namespace LineS

section moves3

variable {β α : Type}

/-- A column open to every row except `i` is missed by every other row. -/
theorem opnOff_other : ∀ (rs : List (Row β α)) (l : List β) (i k : ℕ) (r : Row β α) (u : β) (x : α),
    rs.length = l.length → opnOff rs l i x = true → k ≠ i → rs[k]? = some r → l[k]? = some u →
    r.hit u x = false
  | [], _, _, _, _, _, _, _, _, _, hr, _ => by simp at hr
  | _ :: _, [], _, _, _, _, _, h, _, _, _, _ => by simp at h
  | r0 :: rs, u0 :: l, 0, k, r, u, x, hlen, ho, hk, hr, hu => by
      cases k with
      | zero => exact absurd rfl hk
      | succ k =>
          simp only [List.getElem?_cons_succ] at hr hu
          simp only [opnOff] at ho
          exact ((opn_iff_rows rs l x (by simpa using hlen)).mp ho) k r u hr hu
  | r0 :: rs, u0 :: l, i + 1, k, r, u, x, hlen, ho, hk, hr, hu => by
      simp only [opnOff, Bool.and_eq_true, Bool.not_eq_true'] at ho
      cases k with
      | zero =>
          simp only [List.getElem?_cons_zero, Option.some.injEq] at hr hu
          subst hr; subst hu; exact ho.1
      | succ k =>
          simp only [List.getElem?_cons_succ] at hr hu
          exact opnOff_other rs l i k r u x (by simpa using hlen) ho.2 (by omega) hr hu

end moves3

/-! ## The one-class move -/

theorem twin_hit_minus_move (p : ℕ) {h : ℤ} (hh : (p : ℤ) ∣ 3 * h - 1) (f u' : ℕ) (x : ℤ)
    (hx : (p : ℤ) ∣ 6 * ((f : ℤ) + x) - 1) (hu : (p : ℤ) ∣ (u' : ℤ) - f + h) :
    (twinRow p).hit u' x = true := by
  simp only [twinRow, decide_eq_true_eq]
  right
  have e : 6 * ((u' : ℤ) + x) + 1 = (6 * ((f : ℤ) + x) - 1) + 6 * ((u' : ℤ) - f + h) - 2 * (3 * h - 1) := by
    ring
  rw [e]
  exact dvd_sub (dvd_add hx (dvd_mul_of_dvd_right hu 6)) (dvd_mul_of_dvd_right hh 2)

theorem twin_hit_plus_move (p : ℕ) {h : ℤ} (hh : (p : ℤ) ∣ 3 * h - 1) (f u' : ℕ) (x : ℤ)
    (hx : (p : ℤ) ∣ 6 * ((f : ℤ) + x) + 1) (hu : (p : ℤ) ∣ (u' : ℤ) - f - h) :
    (twinRow p).hit u' x = true := by
  simp only [twinRow, decide_eq_true_eq]
  left
  have e : 6 * ((u' : ℤ) + x) - 1 = (6 * ((f : ℤ) + x) + 1) + 6 * ((u' : ℤ) - f - h) + 2 * (3 * h - 1) := by
    ring
  rw [e]
  exact dvd_add (dvd_add hx (dvd_mul_of_dvd_right hu 6)) (dvd_mul_of_dvd_right hh 2)

/-- The one-class move: if every pin of the row `i` lies in the `-` class of `f`, the move to `u' ≡ f - h` keeps
`E` struck; if every pin lies in the `+` class, the move to `u' ≡ f + h` does. -/
theorem one_class_move (rs : List (Row ℕ ℤ)) (l : List ℕ) (E : Finset ℤ) (i p f u' : ℕ) {h : ℤ}
    (hr : rs[i]? = some (twinRow p)) (hi : i < l.length) (hh : (p : ℤ) ∣ 3 * h - 1)
    (hcls : ((∀ x ∈ E, opnOff rs l i x = true → (p : ℤ) ∣ 6 * ((f : ℤ) + x) - 1) ∧ (p : ℤ) ∣ (u' : ℤ) - f + h) ∨
      ((∀ x ∈ E, opnOff rs l i x = true → (p : ℤ) ∣ 6 * ((f : ℤ) + x) + 1) ∧ (p : ℤ) ∣ (u' : ℤ) - f - h)) :
    openSet rs (l.set i u') E = ∅ := by
  rw [move_keeps_iff rs l E i (twinRow p) u' hr hi]
  intro x hx ho
  rcases hcls with ⟨hc, hu⟩ | ⟨hc, hu⟩
  · exact twin_hit_minus_move p hh f u' x (hc x hx ho) hu
  · exact twin_hit_plus_move p hh f u' x (hc x hx ho) hu

theorem not_dvd_h {p : ℕ} (hp : 2 ≤ p) {h : ℤ} (hh : (p : ℤ) ∣ 3 * h - 1) : ¬ (p : ℤ) ∣ h := by
  intro hph
  have e : (1 : ℤ) = 3 * h - (3 * h - 1) := by ring
  have h1 : (p : ℤ) ∣ ((1 : ℕ) : ℤ) := by
    rw [Nat.cast_one, e]; exact dvd_sub (dvd_mul_of_dvd_right hph 3) hh
  have := Nat.le_of_dvd one_pos (Int.natCast_dvd_natCast.mp h1)
  omega

/-- The one-class neighbour: a row whose pins all lie in one class has a phase `u' ≠ f` in `[0, p)` whose move
keeps `E` struck.  So a valid alive tuple with such a row has an alive one-row neighbour. -/
theorem one_class_neighbour (rs : List (Row ℕ ℤ)) (l : List ℕ) (E : Finset ℤ) (i p f : ℕ) {h : ℤ}
    (hp : 2 ≤ p) (hr : rs[i]? = some (twinRow p)) (hi : i < l.length) (hh : (p : ℤ) ∣ 3 * h - 1)
    (hcls : (∀ x ∈ E, opnOff rs l i x = true → (p : ℤ) ∣ 6 * ((f : ℤ) + x) - 1) ∨
      (∀ x ∈ E, opnOff rs l i x = true → (p : ℤ) ∣ 6 * ((f : ℤ) + x) + 1)) :
    ∃ u' : ℕ, u' < p ∧ u' ≠ f ∧ openSet rs (l.set i u') E = ∅ := by
  have hp0 : (p : ℤ) ≠ 0 := by exact_mod_cast (show p ≠ 0 by omega)
  have hpp : (0 : ℤ) < p := by exact_mod_cast (show 0 < p by omega)
  have hnh := not_dvd_h hp hh
  rcases hcls with hc | hc
  · set s : ℤ := ((f : ℤ) - h) % (p : ℤ) with hs
    have hs0 : 0 ≤ s := Int.emod_nonneg _ hp0
    have hslt : s < p := Int.emod_lt_of_pos _ hpp
    have hu : ((s.toNat : ℕ) : ℤ) = s := Int.toNat_of_nonneg hs0
    have hd : (p : ℤ) ∣ ((s.toNat : ℕ) : ℤ) - f + h := by
      rw [hu, hs, Int.emod_def]
      exact ⟨-(((f : ℤ) - h) / p), by ring⟩
    refine ⟨s.toNat, by omega, ?_, ?_⟩
    · intro heq
      rw [heq] at hd
      exact hnh (by simpa using hd)
    · exact one_class_move rs l E i p f s.toNat hr hi hh (Or.inl ⟨hc, hd⟩)
  · set s : ℤ := ((f : ℤ) + h) % (p : ℤ) with hs
    have hs0 : 0 ≤ s := Int.emod_nonneg _ hp0
    have hslt : s < p := Int.emod_lt_of_pos _ hpp
    have hu : ((s.toNat : ℕ) : ℤ) = s := Int.toNat_of_nonneg hs0
    have hd : (p : ℤ) ∣ ((s.toNat : ℕ) : ℤ) - f - h := by
      rw [hu, hs, Int.emod_def]
      exact ⟨-(((f : ℤ) + h) / p), by ring⟩
    refine ⟨s.toNat, by omega, ?_, ?_⟩
    · intro heq
      rw [heq] at hd
      exact hnh (by have := dvd_neg.mpr hd; simpa using this)
    · exact one_class_move rs l E i p f s.toNat hr hi hh (Or.inr ⟨hc, hd⟩)

/-! ## The placement law at the pin steps -/

section placement

variable {ι α : Type} [LinearOrder α]

/-- `x` is a pin of the row `j` among the rows `R` over `E`: `j` strikes `x`, no other row of `R` does. -/
def IsPin (R : Finset ι) (st : ι → α → Prop) (E : Finset α) (j : ι) (x : α) : Prop :=
  x ∈ E ∧ st j x ∧ ∀ i ∈ R, i ≠ j → ¬ st i x

/-- The placement law at a pin step.  The placed rows `S ⊆ R` strike every column of `E` before `g` and miss
`g`.  If `g` is a pin of a row `ρ`, then the unplaced row `j` with the least first pin `x_j` is `ρ`, its first
pin is `g`, and it strikes `g`. -/
theorem placement_pin_step (R S : Finset ι) (st : ι → α → Prop) (E : Finset α) (hS : S ⊆ R) (g : α)
    (hbefore : ∀ x ∈ E, x < g → ∃ i ∈ S, st i x) (hgfree : ∀ i ∈ S, ¬ st i g)
    (ρ : ι) (hρ : ρ ∈ R) (hpin : IsPin R st E ρ g)
    (j : ι) (hj : j ∈ R) (hjS : j ∉ S) (xj : α) (hxj : IsPin R st E j xj)
    (hmin : ∀ i ∈ R, i ∉ S → ∀ x, IsPin R st E i x → xj ≤ x) :
    j = ρ ∧ xj = g ∧ st j g := by
  have hρS : ρ ∉ S := fun h => hgfree ρ h hpin.2.1
  have h1 : xj ≤ g := hmin ρ hρ hρS g hpin
  have h2 : g ≤ xj := by
    by_contra hlt
    push Not at hlt
    obtain ⟨i, hiS, hst⟩ := hbefore xj hxj.1 hlt
    have hij : i ≠ j := fun h => hjS (h ▸ hiS)
    exact hxj.2.2 i (hS hiS) hij hst
  have heq : xj = g := le_antisymm h1 h2
  subst heq
  refine ⟨?_, rfl, hxj.2.1⟩
  by_contra hne
  exact hpin.2.2 j hj hne hxj.2.1

end placement

/-! ## The pins of a rigid tuple, and the end of every run -/

/-- A rigid tuple of `m` twin rows (row `i` has a pin `xs i` in the `-` class and a pin `ys i` in the `+` class
of its phase, both in `E`) has `2 m` distinct pins: `2 m ≤ |E|`. -/
theorem pins_card (high : List ℕ) (hpr : ∀ p ∈ high, p.Prime ∧ 5 ≤ p) (l : List ℕ) (E : Finset ℤ)
    (hlen : high.length = l.length) (xs ys : ℕ → ℤ)
    (hpin : ∀ i < high.length, ∃ p f : ℕ, high[i]? = some p ∧ l[i]? = some f ∧
      xs i ∈ E ∧ ys i ∈ E ∧ opnOff (high.map twinRow) l i (xs i) = true ∧
      opnOff (high.map twinRow) l i (ys i) = true ∧
      (p : ℤ) ∣ 6 * ((f : ℤ) + xs i) - 1 ∧ (p : ℤ) ∣ 6 * ((f : ℤ) + ys i) + 1) :
    2 * high.length ≤ E.card := by
  classical
  let F : ℕ × Bool → ℤ := fun a => if a.2 then ys a.1 else xs a.1
  have hrl : (high.map twinRow).length = l.length := by simpa using hlen
  -- every pin is struck by its own row
  have own : ∀ i < high.length, ∀ b : Bool, ∃ p f : ℕ, high[i]? = some p ∧ l[i]? = some f ∧
      F (i, b) ∈ E ∧ opnOff (high.map twinRow) l i (F (i, b)) = true ∧
      (twinRow p).hit f (F (i, b)) = true := by
    intro i hi b
    obtain ⟨p, f, hp, hf, hxE, hyE, hxo, hyo, hx, hy⟩ := hpin i hi
    refine ⟨p, f, hp, hf, ?_⟩
    cases b
    · exact ⟨hxE, hxo, by simp [twinRow, F, hx]⟩
    · exact ⟨hyE, hyo, by simp [twinRow, F, hy]⟩
  have hcard : ((range high.length) ×ˢ (univ : Finset Bool)).card = 2 * high.length := by
    simp [Finset.card_product, mul_comm]
  rw [← hcard]
  apply Finset.card_le_card_of_injOn F
  · intro a ha
    obtain ⟨hi, -⟩ := Finset.mem_product.mp ha
    obtain ⟨p, f, -, -, hE, -, -⟩ := own a.1 (Finset.mem_range.mp hi) a.2
    exact hE
  · intro a ha b hb hab
    have hai := Finset.mem_range.mp (Finset.mem_product.mp ha).1
    have hbi := Finset.mem_range.mp (Finset.mem_product.mp hb).1
    obtain ⟨p, f, hp, hf, -, hao, hah⟩ := own a.1 hai a.2
    obtain ⟨p', f', hp', hf', -, hbo, hbh⟩ := own b.1 hbi b.2
    have hij : a.1 = b.1 := by
      by_contra hne
      have hr' : (high.map twinRow)[b.1]? = some (twinRow p') := by simp [hp']
      have := opnOff_other (high.map twinRow) l a.1 b.1 (twinRow p') f' (F a) hrl hao (Ne.symm hne) hr' hf'
      rw [hab] at this
      rw [hbh] at this
      exact absurd this (by decide)
    have hcls : a.2 = b.2 := by
      by_contra hne
      obtain ⟨q, g, hq, hg, hxE, hyE, hxo, hyo, hx, hy⟩ := hpin a.1 hai
      have hxy : xs a.1 = ys a.1 := by
        obtain ⟨i, ba⟩ := a
        obtain ⟨j, bb⟩ := b
        simp only at hij hne ⊢
        subst hij
        have hab' : (if ba then ys i else xs i) = (if bb then ys i else xs i) := hab
        cases ba <;> cases bb
        · exact absurd rfl hne
        · simpa using hab'
        · simpa using hab'.symm
        · exact absurd rfl hne
      have hm := hpr q (List.mem_iff_getElem?.mpr ⟨a.1, hq⟩)
      rw [hxy] at hx
      have h2 : (q : ℤ) ∣ 2 := by
        have e : (2 : ℤ) = (6 * ((g : ℤ) + ys a.1) + 1) - (6 * ((g : ℤ) + ys a.1) - 1) := by ring
        rw [e]; exact dvd_sub hy hx
      have := Int.le_of_dvd (by norm_num) h2
      have : (5 : ℤ) ≤ q := by exact_mod_cast hm.2
      omega
    exact Prod.ext hij hcls

/-- Every run ends at the death column or before: if every valid tuple alive on `E` leaves `c` open, no valid
tuple strikes all of `E ∪ {c}`. -/
theorem dies_ends {β α : Type} [DecidableEq α] (rs : List (Row β α)) (E : Finset α) (c : α)
    (hdie : ∀ l, Valid rs l → openSet rs l E = ∅ → opn rs l c = true) (l : List β) (hv : Valid rs l) :
    openSet rs l (insert c E) ≠ ∅ := by
  intro h
  have hE := alive_mono rs l E (insert c E) (Finset.subset_insert c E) h
  have hc : c ∈ openSet rs l (insert c E) :=
    Finset.mem_filter.mpr ⟨Finset.mem_insert_self c E, hdie l hv hE⟩
  rw [h] at hc
  simp at hc

end LineS
