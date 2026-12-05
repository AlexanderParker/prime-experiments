import LineSK44OddLayers

/-!
# Line S, K45: the cut moved; the least deciding prime

* `cut_raise` ((a)): moving a row below the cut removes its struck columns `U ∩ A` from the open set; if the sum of
  the maxima above drops by at least `M ≥ |U ∩ A|`, then `delta` does not rise.
* `hits_mono` ((a)): a row's hits on a subset are at most its hits on the set.
* `count_floor` (step 5): if `s ≥ 1` and the maxima sum to at least `s |U|`, then `S ≥ |U|`.
* `deciding_bound` (Part 2): a prime `l` dividing `m`, not dividing `d`, with `d ∣ m`, satisfies `l ≤ m / d`.
-/

namespace LineS

theorem cut_raise {α : Type*} [DecidableEq α] (U A : Finset α) (S S2 M : ℤ)
    (hA : ((U ∩ A).card : ℤ) ≤ M) (hS : S2 ≤ S - M) :
    S2 - ((U \ A).card : ℤ) ≤ S - U.card := by
  have h' : ((U \ A).card : ℤ) + (U ∩ A).card = U.card := by
    exact_mod_cast Finset.card_sdiff_add_card_inter U A
  linarith

theorem hits_mono {α : Type*} {U V : Finset α} (h : V ⊆ U) (P : α → Prop) [DecidablePred P] :
    (V.filter P).card ≤ (U.filter P).card :=
  Finset.card_le_card (Finset.filter_subset_filter P h)

theorem count_floor (s U S : ℚ) (hU : 0 ≤ U) (hs : 1 ≤ s) (hS : s * U ≤ S) : U ≤ S := by
  nlinarith

theorem deciding_bound {l m d : ℕ} (hl : l.Prime) (hd : ¬ l ∣ d) (hlm : l ∣ m) (hdm : d ∣ m) (hm : 0 < m) :
    l ≤ m / d := by
  obtain ⟨k, rfl⟩ := hdm
  have hd0 : 0 < d := Nat.pos_of_ne_zero (by rintro rfl; simp at hm)
  have hk : 0 < k := Nat.pos_of_ne_zero (by rintro rfl; simp at hm)
  have hc : Nat.Coprime l d := (Nat.Prime.coprime_iff_not_dvd hl).2 hd
  have hlk : l ∣ k := hc.dvd_of_dvd_mul_left hlm
  rw [Nat.mul_div_cancel_left k hd0]
  exact Nat.le_of_dvd hk hlk

end LineS
