import LineSK97Floor
import Mathlib.NumberTheory.LegendreSymbol.JacobiSymbol

/-!
# Line S, K98: the slot law

The tower carries the two numbers `X + 2` and `X - 2` up to squares: `T^k(X) + 2 = (X + 2) W^2` and
`T^k(X) - 2 = (X - 2) V^2` (`tower_add_two`, `tower_sub_two`, from `T_add_two`, `T_sub_two`). A row `p` (a prime
`p ≥ 5` dividing a leg `T^k(X) ± 1`) reads the leg value: on the leg `T^k(X) + 1` the number `T^k(X) + 2` is `1` and
`T^k(X) - 2` is `-3` modulo `p`; on the leg `T^k(X) - 1` they are `3` and `-1`. So the quadratic characters of `X + 2`
and `X - 2` at every row are fixed by its leg (`leg_plus`, `leg_minus`): the leg law.

A gear `g` sits in the slot of a row `r` when `g ∣ 2 - e r` (`e = ±1` the side sign). Then `r = 2e` modulo `g`, and
quadratic reciprocity turns the character of `g` at `r` into the character of `2` at `g` (`slot_one_four`,
`slot_three_four`): the slot law. When a base number `X^2 - 4`, `X + 2` or `X - 2` is one gear times a square, the
two laws together fix the side (`side_cell`, `side_cell_eight`) or exclude a leg (`plus_cell`, `minus_cell`) for
every row with that gear in its slot. Instances: base 3, gear 5 (`base_three_cell`); base 11, gear 17
(`base_eleven_cell`).

* `ls_congr`, `ls_square`: the Legendre symbol reads its argument modulo `p` and ignores a square prime to `p`.
* `side_law`: the product of the leg law, `(X^2 - 4 | p) = (-3 | p)` at every row. `three_char`: `(3 | r) = e (-1 | r)` for
  the side sign `e`. `side_cell_three`: `X^2 - 4` one gear `g = 3 mod 4` times a square fixes `(2 | g)(-1 | r) = 1` for
  every row with `g` in its slot. `minus_leg_three`: `X + 2` one gear `g = 3 mod 8` times a square: no row of the leg
  `T^k(X) - 1` has `g` in its slot.
-/

namespace LineS

theorem tower_add_two (X : ℤ) (k : ℕ) : ∃ W : ℤ, Tc^[k] X + 2 = (X + 2) * W ^ 2 := by
  induction k with
  | zero => exact ⟨1, by simp⟩
  | succ k ih =>
    obtain ⟨W, hW⟩ := ih
    refine ⟨W * (Tc^[k] X - 1), ?_⟩
    rw [Function.iterate_succ_apply', T_add_two, hW]; ring

theorem tower_sub_two (X : ℤ) (k : ℕ) : ∃ V : ℤ, Tc^[k] X - 2 = (X - 2) * V ^ 2 := by
  induction k with
  | zero => exact ⟨1, by simp⟩
  | succ k ih =>
    obtain ⟨V, hV⟩ := ih
    refine ⟨V * (Tc^[k] X + 1), ?_⟩
    rw [Function.iterate_succ_apply', T_sub_two, hV]; ring

theorem ls_congr (p : ℕ) [Fact p.Prime] {a b : ℤ} (h : (p : ℤ) ∣ a - b) :
    legendreSym p a = legendreSym p b := by
  have e : (a : ZMod p) = (b : ZMod p) := by
    rw [ZMod.intCast_eq_intCast_iff_dvd_sub]
    have := dvd_neg.2 h
    rwa [neg_sub] at this
  simp only [legendreSym, e]

theorem ls_square (p : ℕ) [Fact p.Prime] {a W : ℤ} (hW : ¬ (p : ℤ) ∣ W) :
    legendreSym p (a * W ^ 2) = legendreSym p a := by
  have hW' : (W : ZMod p) ≠ 0 := by rwa [Ne, ZMod.intCast_zmod_eq_zero_iff_dvd]
  rw [legendreSym.mul, legendreSym.sq_one' p hW', mul_one]

theorem leg_plus (p : ℕ) [Fact p.Prime] (h5 : 5 ≤ p) (X : ℤ) (k : ℕ) (h : (p : ℤ) ∣ Tc^[k] X + 1) :
    legendreSym p (X + 2) = 1 ∧ legendreSym p (X - 2) = legendreSym p (-3) := by
  have h5' : (5 : ℤ) ≤ p := by exact_mod_cast h5
  obtain ⟨W, hW⟩ := tower_add_two X k
  obtain ⟨V, hV⟩ := tower_sub_two X k
  have hWn : ¬ (p : ℤ) ∣ W := by
    intro hd
    have h2 : (p : ℤ) ∣ Tc^[k] X + 2 := by
      rw [hW]; exact dvd_mul_of_dvd_right (dvd_pow hd two_ne_zero) _
    have h1 : (p : ℤ) ∣ 1 := by
      have := dvd_sub h2 h
      rwa [show Tc^[k] X + 2 - (Tc^[k] X + 1) = 1 by ring] at this
    have := Int.le_of_dvd one_pos h1
    omega
  have hVn : ¬ (p : ℤ) ∣ V := by
    intro hd
    have h2 : (p : ℤ) ∣ Tc^[k] X - 2 := by
      rw [hV]; exact dvd_mul_of_dvd_right (dvd_pow hd two_ne_zero) _
    have h3 : (p : ℤ) ∣ 3 := by
      have := dvd_sub h h2
      rwa [show Tc^[k] X + 1 - (Tc^[k] X - 2) = 3 by ring] at this
    have := Int.le_of_dvd (by norm_num) h3
    omega
  constructor
  · rw [← ls_square p (a := X + 2) hWn, ← hW,
      ls_congr p (a := Tc^[k] X + 2) (b := 1) (by rw [show Tc^[k] X + 2 - 1 = Tc^[k] X + 1 by ring]; exact h),
      legendreSym.at_one]
  · rw [← ls_square p (a := X - 2) hVn, ← hV]
    exact ls_congr p (by rw [show Tc^[k] X - 2 - -3 = Tc^[k] X + 1 by ring]; exact h)

theorem leg_minus (p : ℕ) [Fact p.Prime] (h5 : 5 ≤ p) (X : ℤ) (k : ℕ) (h : (p : ℤ) ∣ Tc^[k] X - 1) :
    legendreSym p (X + 2) = legendreSym p 3 ∧ legendreSym p (X - 2) = legendreSym p (-1) := by
  have h5' : (5 : ℤ) ≤ p := by exact_mod_cast h5
  obtain ⟨W, hW⟩ := tower_add_two X k
  obtain ⟨V, hV⟩ := tower_sub_two X k
  have hWn : ¬ (p : ℤ) ∣ W := by
    intro hd
    have h2 : (p : ℤ) ∣ Tc^[k] X + 2 := by
      rw [hW]; exact dvd_mul_of_dvd_right (dvd_pow hd two_ne_zero) _
    have h3 : (p : ℤ) ∣ 3 := by
      have := dvd_sub h2 h
      rwa [show Tc^[k] X + 2 - (Tc^[k] X - 1) = 3 by ring] at this
    have := Int.le_of_dvd (by norm_num) h3
    omega
  have hVn : ¬ (p : ℤ) ∣ V := by
    intro hd
    have h2 : (p : ℤ) ∣ Tc^[k] X - 2 := by
      rw [hV]; exact dvd_mul_of_dvd_right (dvd_pow hd two_ne_zero) _
    have h1 : (p : ℤ) ∣ 1 := by
      have := dvd_sub h h2
      rwa [show Tc^[k] X - 1 - (Tc^[k] X - 2) = 1 by ring] at this
    have := Int.le_of_dvd one_pos h1
    omega
  constructor
  · rw [← ls_square p (a := X + 2) hWn, ← hW]
    exact ls_congr p (by rw [show Tc^[k] X + 2 - 3 = Tc^[k] X - 1 by ring]; exact h)
  · rw [← ls_square p (a := X - 2) hVn, ← hV]
    exact ls_congr p (by rw [show Tc^[k] X - 2 - -1 = Tc^[k] X - 1 by ring]; exact h)

theorem side_law (p : ℕ) [Fact p.Prime] (h5 : 5 ≤ p) (X : ℤ) (k : ℕ)
    (h : (p : ℤ) ∣ Tc^[k] X - 1 ∨ (p : ℤ) ∣ Tc^[k] X + 1) :
    legendreSym p (X ^ 2 - 4) = legendreSym p (-3) := by
  have e : X ^ 2 - 4 = (X + 2) * (X - 2) := by ring
  rw [e, legendreSym.mul]
  rcases h with h | h
  · obtain ⟨a, b⟩ := leg_minus p h5 X k h
    rw [a, b, ← legendreSym.mul]; norm_num
  · obtain ⟨a, b⟩ := leg_plus p h5 X k h
    rw [a, b, one_mul]

theorem slot_ls (g p : ℕ) [Fact g.Prime] {e : ℤ} (he : e = 1 ∨ e = -1) (hs : (g : ℤ) ∣ 2 - e * p) :
    legendreSym g p = legendreSym g 2 * legendreSym g e := by
  rw [← legendreSym.mul]
  apply ls_congr
  rcases he with rfl | rfl
  · rw [show (p : ℤ) - 2 * 1 = -(2 - 1 * p) by ring]; exact dvd_neg.2 hs
  · rw [show (p : ℤ) - 2 * -1 = 2 - -1 * p by ring]; exact hs

theorem slot_one_four (g p : ℕ) [Fact g.Prime] [Fact p.Prime] (hg4 : g % 4 = 1) (hp2 : p ≠ 2) {e : ℤ}
    (he : e = 1 ∨ e = -1) (hs : (g : ℤ) ∣ 2 - e * p) : legendreSym p g = legendreSym g 2 := by
  have hg2 : g ≠ 2 := by omega
  rw [legendreSym.quadratic_reciprocity_one_mod_four hg4 hp2, slot_ls g p he hs]
  rcases he with rfl | rfl
  · rw [legendreSym.at_one, mul_one]
  · rw [legendreSym.at_neg_one hg2, ZMod.χ₄_nat_one_mod_four hg4, mul_one]

theorem slot_three_four (g p : ℕ) [Fact g.Prime] [Fact p.Prime] (hg4 : g % 4 = 3) (hp2 : p ≠ 2) {e : ℤ}
    (he : e = 1 ∨ e = -1) (hs : (g : ℤ) ∣ 2 - e * p) :
    legendreSym p g = e * legendreSym g 2 * legendreSym p (-1) := by
  have hg2 : g ≠ 2 := by omega
  have hp4 : p % 4 = 1 ∨ p % 4 = 3 := by
    rcases (Fact.out : p.Prime).eq_two_or_odd with h | h
    · exact absurd h hp2
    · omega
  have hlg : legendreSym g e = e := by
    rcases he with rfl | rfl
    · exact legendreSym.at_one g
    · rw [legendreSym.at_neg_one hg2, ZMod.χ₄_nat_three_mod_four hg4]
  rcases hp4 with hp4 | hp4
  · rw [← legendreSym.quadratic_reciprocity_one_mod_four hp4 hg2, slot_ls g p he hs, hlg,
      legendreSym.at_neg_one hp2, ZMod.χ₄_nat_one_mod_four hp4]
    ring
  · rw [legendreSym.quadratic_reciprocity_three_mod_four hg4 hp4, slot_ls g p he hs, hlg,
      legendreSym.at_neg_one hp2, ZMod.χ₄_nat_three_mod_four hp4]
    ring

theorem side_cell (n : ℤ) (g r : ℕ) [Fact g.Prime] [Fact r.Prime] (hr5 : 5 ≤ r) (hg4 : g % 4 = 1) {c : ℤ}
    (hD : (6 * n) ^ 2 - 4 = g * c ^ 2) (k : ℕ)
    (hrow : (r : ℤ) ∣ Tc^[k] (6 * n) - 1 ∨ (r : ℤ) ∣ Tc^[k] (6 * n) + 1) {e : ℤ} (he : e = 1 ∨ e = -1)
    (hs : (g : ℤ) ∣ 2 - e * r) : r % 3 = 1 ↔ legendreSym g 2 = 1 := by
  have h4 : ¬ (r : ℤ) ∣ (6 * n) ^ 2 - 4 := by
    intro h
    have := basin_clear (Fact.out : r.Prime) hr5 (6 * n) h k
    tauto
  have hsq : IsSquare ((((6 * n) ^ 2 - 4 : ℤ)) : ZMod r) ↔ r % 3 = 1 := by
    by_contra hc
    have := side_clear r hr5 (6 * n) h4 hc k
    tauto
  have hc0 : ¬ (r : ℤ) ∣ c := by
    intro hd
    exact h4 (by rw [hD]; exact dvd_mul_of_dvd_right (dvd_pow hd two_ne_zero) _)
  have hne : ((((6 * n) ^ 2 - 4 : ℤ)) : ZMod r) ≠ 0 := by rwa [Ne, ZMod.intCast_zmod_eq_zero_iff_dvd]
  rw [← hsq, ← legendreSym.eq_one_iff r hne, hD, ls_square r hc0, slot_one_four g r hg4 (by omega) he hs]

theorem two_eight (g : ℕ) [Fact g.Prime] (hg4 : g % 4 = 1) :
    (g % 8 = 1 → legendreSym g 2 = 1) ∧ (g % 8 = 5 → legendreSym g 2 = -1) := by
  have h2 := legendreSym.at_two (p := g) (by omega)
  rw [ZMod.χ₈_nat_eq_if_mod_eight] at h2
  have hodd : g % 2 = 1 := by omega
  constructor
  · intro h8; rw [h2]; simp [hodd, h8]
  · intro h8; rw [h2]; simp [hodd, h8]

theorem side_cell_eight (n : ℤ) (g r : ℕ) [Fact g.Prime] [Fact r.Prime] (hr5 : 5 ≤ r) (hg4 : g % 4 = 1)
    {c : ℤ} (hD : (6 * n) ^ 2 - 4 = g * c ^ 2) (k : ℕ)
    (hrow : (r : ℤ) ∣ Tc^[k] (6 * n) - 1 ∨ (r : ℤ) ∣ Tc^[k] (6 * n) + 1) {e : ℤ} (he : e = 1 ∨ e = -1)
    (hs : (g : ℤ) ∣ 2 - e * r) : (g % 8 = 5 → r % 3 = 2) ∧ (g % 8 = 1 → r % 3 = 1) := by
  have h := side_cell n g r hr5 hg4 hD k hrow he hs
  have hr3 : r % 3 = 1 ∨ r % 3 = 2 := by
    have : ¬ 3 ∣ r := fun h3 => by rcases (Fact.out : r.Prime).eq_one_or_self_of_dvd 3 h3 with h | h <;> omega
    omega
  obtain ⟨t1, t5⟩ := two_eight g hg4
  constructor
  · intro h8
    rcases hr3 with h3 | h3
    · have := h.1 h3; rw [t5 h8] at this; norm_num at this
    · exact h3
  · intro h8; exact h.2 (t1 h8)

theorem plus_cell (n : ℤ) (g r : ℕ) [Fact g.Prime] [Fact r.Prime] (hr5 : 5 ≤ r) (hg4 : g % 4 = 1) {c : ℤ}
    (hA : 6 * n + 2 = g * c ^ 2) (k : ℕ) (hrow : (r : ℤ) ∣ Tc^[k] (6 * n) + 1) {e : ℤ}
    (he : e = 1 ∨ e = -1) (hs : (g : ℤ) ∣ 2 - e * r) : legendreSym g 2 = 1 := by
  have h := (leg_plus r hr5 (6 * n) k hrow).1
  have hc0 : ¬ (r : ℤ) ∣ c := by
    intro hd
    have hz : (r : ℤ) ∣ 6 * n + 2 - 0 := by
      rw [sub_zero, hA]; exact dvd_mul_of_dvd_right (dvd_pow hd two_ne_zero) _
    rw [ls_congr r hz, legendreSym.at_zero] at h
    norm_num at h
  rw [hA, ls_square r hc0, slot_one_four g r hg4 (by omega) he hs] at h
  exact h

theorem minus_cell (n : ℤ) (g r : ℕ) [Fact g.Prime] [Fact r.Prime] (hr5 : 5 ≤ r) (hg4 : g % 4 = 1) {c : ℤ}
    (hB : 6 * n - 2 = g * c ^ 2) (k : ℕ) (hrow : (r : ℤ) ∣ Tc^[k] (6 * n) - 1) {e : ℤ}
    (he : e = 1 ∨ e = -1) (hs : (g : ℤ) ∣ 2 - e * r) : legendreSym g 2 = legendreSym r (-1) := by
  have h := (leg_minus r hr5 (6 * n) k hrow).2
  have hc0 : ¬ (r : ℤ) ∣ c := by
    intro hd
    have hz : (r : ℤ) ∣ 6 * n - 2 - 0 := by
      rw [sub_zero, hB]; exact dvd_mul_of_dvd_right (dvd_pow hd two_ne_zero) _
    rw [ls_congr r hz, legendreSym.at_zero] at h
    have hm := legendreSym.eq_one_or_neg_one r (a := -1) (by
      intro h0
      have : ((-1 : ℤ) : ZMod r) = 0 := h0
      rw [ZMod.intCast_zmod_eq_zero_iff_dvd] at this
      have := Int.le_of_dvd one_pos (dvd_neg.1 this)
      omega)
    rw [← h] at hm
    norm_num at hm
  rw [hB, ls_square r hc0, slot_one_four g r hg4 (by omega) he hs] at h
  exact h

theorem base_three_cell (r : ℕ) [Fact r.Prime] (hr5 : 5 ≤ r) (k : ℕ)
    (hrow : (r : ℤ) ∣ Tc^[k] (6 * 3) - 1 ∨ (r : ℤ) ∣ Tc^[k] (6 * 3) + 1) {e : ℤ} (he : e = 1 ∨ e = -1)
    (hs : (5 : ℤ) ∣ 2 - e * r) : r % 3 = 2 := by
  have : Fact (Nat.Prime 5) := ⟨by norm_num⟩
  exact (side_cell_eight 3 5 r hr5 (by norm_num) (c := 8) (by norm_num) k hrow he (by exact_mod_cast hs)).1
    (by norm_num)

theorem base_eleven_cell (r : ℕ) [Fact r.Prime] (hr5 : 5 ≤ r) (k : ℕ)
    (hrow : (r : ℤ) ∣ Tc^[k] (6 * 11) - 1 ∨ (r : ℤ) ∣ Tc^[k] (6 * 11) + 1) {e : ℤ} (he : e = 1 ∨ e = -1)
    (hs : (17 : ℤ) ∣ 2 - e * r) : r % 3 = 1 := by
  have : Fact (Nat.Prime 17) := ⟨by norm_num⟩
  exact (side_cell_eight 11 17 r hr5 (by norm_num) (c := 16) (by norm_num) k hrow he (by exact_mod_cast hs)).2
    (by norm_num)

theorem three_char (r : ℕ) [Fact r.Prime] (hr5 : 5 ≤ r) {e : ℤ}
    (he : (e = 1 ∧ r % 3 = 1) ∨ (e = -1 ∧ r % 3 = 2)) : legendreSym r 3 = e * legendreSym r (-1) := by
  have : Fact (Nat.Prime 3) := ⟨by norm_num⟩
  have hr2 : r ≠ 2 := by omega
  have h3r : legendreSym 3 r = e := by
    rcases he with ⟨rfl, h⟩ | ⟨rfl, h⟩
    · rw [ls_congr 3 (b := 1) (by omega), legendreSym.at_one]
    · rw [ls_congr 3 (b := -1) (by omega), legendreSym.at_neg_one (by norm_num),
        ZMod.χ₄_nat_three_mod_four (by norm_num)]
  have hr4 : r % 4 = 1 ∨ r % 4 = 3 := by
    rcases (Fact.out : r.Prime).eq_two_or_odd with h | h
    · exact absurd h hr2
    · omega
  rw [show (3 : ℤ) = ((3 : ℕ) : ℤ) by norm_num]
  rcases hr4 with h | h
  · rw [← legendreSym.quadratic_reciprocity_one_mod_four h (by norm_num : 3 ≠ 2), h3r,
      legendreSym.at_neg_one hr2, ZMod.χ₄_nat_one_mod_four h, mul_one]
  · rw [legendreSym.quadratic_reciprocity_three_mod_four (by norm_num : 3 % 4 = 3) h, h3r,
      legendreSym.at_neg_one hr2, ZMod.χ₄_nat_three_mod_four h]
    ring

theorem neg_one_sq (r : ℕ) [Fact r.Prime] (hr5 : 5 ≤ r) : legendreSym r (-1) * legendreSym r (-1) = 1 := by
  have h0 : ((-1 : ℤ) : ZMod r) ≠ 0 := by
    intro h0
    rw [ZMod.intCast_zmod_eq_zero_iff_dvd] at h0
    have := Int.le_of_dvd one_pos (dvd_neg.1 h0)
    omega
  rw [← sq]; exact legendreSym.sq_one r h0

theorem side_cell_three (n : ℤ) (g r : ℕ) [Fact g.Prime] [Fact r.Prime] (hr5 : 5 ≤ r) (hg4 : g % 4 = 3)
    {c : ℤ} (hD : (6 * n) ^ 2 - 4 = g * c ^ 2) (k : ℕ)
    (hrow : (r : ℤ) ∣ Tc^[k] (6 * n) - 1 ∨ (r : ℤ) ∣ Tc^[k] (6 * n) + 1) {e : ℤ}
    (he : (e = 1 ∧ r % 3 = 1) ∨ (e = -1 ∧ r % 3 = 2)) (hs : (g : ℤ) ∣ 2 - e * r) :
    legendreSym g 2 * legendreSym r (-1) = 1 := by
  have he' : e = 1 ∨ e = -1 := by rcases he with ⟨h, _⟩ | ⟨h, _⟩ <;> simp [h]
  have he2 : e * e = 1 := by rcases he' with rfl | rfl <;> norm_num
  have h4 : ¬ (r : ℤ) ∣ (6 * n) ^ 2 - 4 := by
    intro h
    have := basin_clear (Fact.out : r.Prime) hr5 (6 * n) h k
    tauto
  have hc0 : ¬ (r : ℤ) ∣ c := by
    intro hd
    exact h4 (by rw [hD]; exact dvd_mul_of_dvd_right (dvd_pow hd two_ne_zero) _)
  have hs3 : legendreSym r (-3) = e := by
    rw [show (-3 : ℤ) = -1 * 3 by norm_num, legendreSym.mul, three_char r hr5 he]
    linear_combination e * neg_one_sq r hr5
  have h := side_law r hr5 (6 * n) k hrow
  rw [hD, ls_square r hc0, slot_three_four g r hg4 (by omega) he' hs, hs3] at h
  calc legendreSym g 2 * legendreSym r (-1) = (e * e) * (legendreSym g 2 * legendreSym r (-1)) := by
        rw [he2, one_mul]
    _ = e * (e * legendreSym g 2 * legendreSym r (-1)) := by ring
    _ = e * e := by rw [h]
    _ = 1 := he2

theorem minus_leg_three (n : ℤ) (g r : ℕ) [Fact g.Prime] [Fact r.Prime] (hr5 : 5 ≤ r) (hg8 : g % 8 = 3)
    {c : ℤ} (hA : 6 * n + 2 = g * c ^ 2) (k : ℕ) (hrow : (r : ℤ) ∣ Tc^[k] (6 * n) - 1) {e : ℤ}
    (he : (e = 1 ∧ r % 3 = 1) ∨ (e = -1 ∧ r % 3 = 2)) (hs : (g : ℤ) ∣ 2 - e * r) : False := by
  have he' : e = 1 ∨ e = -1 := by rcases he with ⟨h, _⟩ | ⟨h, _⟩ <;> simp [h]
  have he2 : e * e = 1 := by rcases he' with rfl | rfl <;> norm_num
  have hn1 := neg_one_sq r hr5
  have h := (leg_minus r hr5 (6 * n) k hrow).1
  rw [three_char r hr5 he] at h
  have hc0 : ¬ (r : ℤ) ∣ c := by
    intro hd
    have hz : (r : ℤ) ∣ 6 * n + 2 - 0 := by
      rw [sub_zero, hA]; exact dvd_mul_of_dvd_right (dvd_pow hd two_ne_zero) _
    rw [ls_congr r hz, legendreSym.at_zero] at h
    have : (e * legendreSym r (-1)) * (e * legendreSym r (-1)) = 1 := by
      linear_combination (legendreSym r (-1) * legendreSym r (-1)) * he2 + hn1
    rw [← h] at this; norm_num at this
  have h2 : legendreSym g 2 = -1 := by
    have h2' := legendreSym.at_two (p := g) (by omega)
    rw [ZMod.χ₈_nat_eq_if_mod_eight] at h2'
    have hodd : g % 2 = 1 := by omega
    rw [h2']; simp [hodd, hg8]
  rw [hA, ls_square r hc0, slot_three_four g r (by omega) (by omega) he' hs, h2] at h
  have : (e * legendreSym r (-1)) * (e * legendreSym r (-1)) = 1 := by
    linear_combination (legendreSym r (-1) * legendreSym r (-1)) * he2 + hn1
  have hz : e * legendreSym r (-1) = 0 := by linarith
  rw [hz] at this; norm_num at this

end LineS