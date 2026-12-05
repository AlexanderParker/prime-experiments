import LineSK15Classes

/-!
# Line S, K19: the twin lemma from the five classes of the row 5; the per-class form of FW

The machine `5 :: high` in two teeth, the window `0 .. L - 1`, the low row the row 5 (`[twinRow 5]`), its
five classes `a < 5`; `δ = dTw high`, `d = dTw (5 :: high) = (3/5) δ`.

* `Nwin_row5`: `N(L) / P = (1/5) Σ_(a < 5) c_high(fixed columns of the class a)`.
* `twin_from_row5`: if every class has `c_high(fixed columns) ≤ (1 - δ)^(C_a)` (`D_f ≤ 0`), then
  `N(L) ≤ P (1 - d)^L`.  This composes `F3` (the class average) with `row_five_base` at `z = 1 - δ`.
* `FW_iff_empty`, `classes_empty_iff`, `FW_iff_classes`: when `P (1 - d)^L < 1`, the lemma at `L` is
  `N(L) = 0`, which is every class empty, which is `D_f ≤ 0` at every class.
* `class_left_above`: when `P (1 - d)^L < 1`, a class with a start left has `D_f > 0`: its covering is at
  least `1 / ∏ high = 5 / P` (a count of starts over the period of the free rows), and
  `(1 - δ)^(C_a) ≤ 5 (1 - d)^L < 5 / P` (one class is at most five times the mean of the five, and the mean
  obeys GF by `row_five_base`).
* `FW_classes_C0`: the three statements at `L = W` with `P (1 - d)^W < 1` from `C0_conditional` (the two
  bounds of Rosser and Schoenfeld as its hypotheses, `q ≥ 101`).
-/

open Finset

namespace LineS

theorem dTw_nonneg : ∀ (ps : List ℕ), (∀ p ∈ ps, 2 ≤ p) → 0 ≤ dTw ps
  | [], _ => by simp [dTw]
  | p :: ps, h => by
      have hp : (2:ℝ) ≤ p := by exact_mod_cast h p List.mem_cons_self
      have ih := dTw_nonneg ps (fun x hx => h x (List.mem_cons_of_mem _ hx))
      unfold dTw at *
      rw [List.map_cons, List.prod_cons]
      apply mul_nonneg _ ih
      rw [sub_nonneg, div_le_one (by linarith)]
      exact hp

theorem dTw_le_one : ∀ (ps : List ℕ), (∀ p ∈ ps, 2 ≤ p) → dTw ps ≤ 1
  | [], _ => by simp [dTw]
  | p :: ps, h => by
      have hp : (2:ℝ) ≤ p := by exact_mod_cast h p List.mem_cons_self
      have ih := dTw_le_one ps (fun x hx => h x (List.mem_cons_of_mem _ hx))
      have ih0 := dTw_nonneg ps (fun x hx => h x (List.mem_cons_of_mem _ hx))
      unfold dTw at *
      rw [List.map_cons, List.prod_cons]
      have h2 : 1 - 2 / (p:ℝ) ≤ 1 := by
        have : 0 ≤ 2 / (p:ℝ) := by positivity
        linarith
      calc (1 - 2 / (p:ℝ)) * (ps.map (fun p : ℕ => 1 - 2 / (p : ℝ))).prod ≤ 1 * 1 :=
            mul_le_mul h2 ih ih0 (by norm_num)
        _ = 1 := by norm_num

theorem dTw_five (high : List ℕ) : dTw (5 :: high) = 3 / 5 * dTw high := by
  have h5 : dTw [5] = 3 / 5 := by norm_num [dTw]
  rw [show (5 :: high) = [5] ++ high from rfl, dTw_append, h5]

/-- The class average on the row 5. -/
theorem Nwin_row5 (high : List ℕ) (hprime : ∀ p ∈ 5 :: high, p.Prime) (hnd : (5 :: high).Nodup)
    (V : Finset ℤ) :
    (Nwin twinRow (5 :: high) V : ℝ) / (5 :: high).prod
      = (∑ a ∈ range 5, c (high.map twinRow) (openSet [twinRow 5] [a] V)) / 5 := by
  rw [Nwin_div twinRow (fun p => rfl) (5 :: high) (fun p hp => (hprime p hp).pos)
    (coprime_of_primes _ hprime hnd) V]
  rw [show (5 :: high).map twinRow = [twinRow 5] ++ high.map twinRow from rfl, class_average, Ex_row5]
  congr 1
  apply Finset.sum_congr rfl
  intro a _
  exact exactC_eq_c _ _ V [a] rfl

/-- The twin lemma at `L` from `D_f ≤ 0` at the five classes of the row 5. -/
theorem twin_from_row5 (high : List ℕ) (hprime : ∀ p ∈ 5 :: high, p.Prime) (hnd : (5 :: high).Nodup) (L : ℕ)
    (hD : ∀ a < 5, c (high.map twinRow) (openSet [twinRow 5] [a] (Finset.Ico (0:ℤ) (L:ℤ)))
      ≤ (1 - dTw high) ^ (X [twinRow 5] [a] (Finset.Ico (0:ℤ) (L:ℤ)))) :
    (Nwin twinRow (5 :: high) (Finset.Ico (0:ℤ) (L:ℤ)) : ℝ) / (5 :: high).prod
      ≤ (1 - dTw (5 :: high)) ^ L := by
  have h2 : ∀ p ∈ high, 2 ≤ p := fun p hp => (hprime p (List.mem_cons_of_mem _ hp)).two_le
  have hδ1 := dTw_le_one high h2
  rw [Nwin_row5 high hprime hnd]
  have hGF := row_five_base L (1 - dTw high) (by linarith)
  rw [Ex_row5] at hGF
  rw [dTw_five]
  calc (∑ a ∈ range 5, c (high.map twinRow) (openSet [twinRow 5] [a] (Finset.Ico (0:ℤ) (L:ℤ)))) / 5
      ≤ (∑ a ∈ range 5, (1 - dTw high) ^ (X [twinRow 5] [a] (Finset.Ico (0:ℤ) (L:ℤ)))) / 5 := by
        apply div_le_div_of_nonneg_right _ (by norm_num)
        apply Finset.sum_le_sum
        intro a ha
        exact hD a (Finset.mem_range.mp ha)
    _ ≤ (1 - 3 / 5 + 3 / 5 * (1 - dTw high)) ^ L := hGF
    _ = (1 - 3 / 5 * dTw high) ^ L := by congr 1; ring

/-- Below one start: the lemma at `L` is `N(L) = 0`. -/
theorem FW_iff_empty (high : List ℕ) (hprime : ∀ p ∈ 5 :: high, p.Prime) (L : ℕ) (V : Finset ℤ)
    (hC0 : ((5 :: high).prod : ℝ) * (1 - dTw (5 :: high)) ^ L < 1) :
    (Nwin twinRow (5 :: high) V : ℝ) / (5 :: high).prod ≤ (1 - dTw (5 :: high)) ^ L
      ↔ Nwin twinRow (5 :: high) V = 0 := by
  have hP : (0:ℝ) < (5 :: high).prod := by
    exact_mod_cast List.prod_pos (fun p hp => (hprime p hp).pos)
  have h2 : ∀ p ∈ 5 :: high, 2 ≤ p := fun p hp => (hprime p hp).two_le
  have hd1 := dTw_le_one (5 :: high) h2
  constructor
  · intro h
    rw [div_le_iff₀ hP] at h
    have : (Nwin twinRow (5 :: high) V : ℝ) < 1 := by nlinarith
    exact_mod_cast (show Nwin twinRow (5 :: high) V < 1 by exact_mod_cast this) |> Nat.lt_one_iff.mp
  · intro h
    rw [h]
    simp only [Nat.cast_zero, zero_div]
    exact pow_nonneg (by linarith) L

/-- `N(L) = 0` is every class of the row 5 empty. -/
theorem classes_empty_iff (high : List ℕ) (hprime : ∀ p ∈ 5 :: high, p.Prime) (hnd : (5 :: high).Nodup)
    (V : Finset ℤ) :
    Nwin twinRow (5 :: high) V = 0 ↔ ∀ a < 5, c (high.map twinRow) (openSet [twinRow 5] [a] V) = 0 := by
  have hP : (0:ℝ) < (5 :: high).prod := by
    exact_mod_cast List.prod_pos (fun p hp => (hprime p hp).pos)
  have hN := Nwin_row5 high hprime hnd V
  have hsum : Nwin twinRow (5 :: high) V = 0
      ↔ ∑ a ∈ range 5, c (high.map twinRow) (openSet [twinRow 5] [a] V) = 0 := by
    constructor
    · intro h
      rw [h] at hN
      simp only [Nat.cast_zero, zero_div] at hN
      linarith
    · intro h
      rw [h, zero_div, div_eq_zero_iff] at hN
      rcases hN with hN | hN
      · exact_mod_cast hN
      · linarith
  rw [hsum, Finset.sum_eq_zero_iff_of_nonneg (fun a _ => c_nonneg _ _)]
  simp only [Finset.mem_range]

/-- When `P (1 - d)^L < 1`: the lemma at `L` is `D_f ≤ 0` at the five classes. -/
theorem FW_iff_classes (high : List ℕ) (hprime : ∀ p ∈ 5 :: high, p.Prime) (hnd : (5 :: high).Nodup) (L : ℕ)
    (hC0 : ((5 :: high).prod : ℝ) * (1 - dTw (5 :: high)) ^ L < 1) :
    (Nwin twinRow (5 :: high) (Finset.Ico (0:ℤ) (L:ℤ)) : ℝ) / (5 :: high).prod ≤ (1 - dTw (5 :: high)) ^ L
      ↔ ∀ a < 5, c (high.map twinRow) (openSet [twinRow 5] [a] (Finset.Ico (0:ℤ) (L:ℤ)))
          ≤ (1 - dTw high) ^ (X [twinRow 5] [a] (Finset.Ico (0:ℤ) (L:ℤ))) := by
  have h2 : ∀ p ∈ high, 2 ≤ p := fun p hp => (hprime p (List.mem_cons_of_mem _ hp)).two_le
  have hδ1 := dTw_le_one high h2
  constructor
  · intro h a ha
    have h0 := (classes_empty_iff high hprime hnd _).mp ((FW_iff_empty high hprime L _ hC0).mp h) a ha
    rw [h0]
    exact pow_nonneg (by linarith) _
  · exact twin_from_row5 high hprime hnd L

/-- A count of starts: a positive covering of the free rows is at least `1 / ∏ high`. -/
theorem c_ge_inv (high : List ℕ) (hpos : ∀ p ∈ high, 0 < p) (hcop : high.Pairwise Nat.Coprime)
    (S : Finset ℤ) (h : 0 < c (high.map twinRow) S) : 1 / (high.prod : ℝ) ≤ c (high.map twinRow) S := by
  have e := period_link twinRow (fun p => rfl) high hpos hcop
    (fun l => if openSet (high.map twinRow) l S = ∅ then (1:ℝ) else 0)
  unfold c at h ⊢
  rw [← e] at h ⊢
  rw [Finset.sum_boole] at h ⊢
  have hH : (0:ℝ) < high.prod := by exact_mod_cast List.prod_pos hpos
  set k := ((range high.prod).filter
    (fun s => openSet (high.map twinRow) (high.map (fun p => s % p)) S = ∅)).card with hk
  have hk0 : (0:ℝ) < k := by
    by_contra hc
    push Not at hc
    have : (k : ℝ) / high.prod ≤ 0 := div_nonpos_of_nonpos_of_nonneg hc hH.le
    linarith
  have hk1 : (1:ℝ) ≤ k := by
    have : 0 < k := by exact_mod_cast hk0
    exact_mod_cast this
  exact div_le_div_of_nonneg_right hk1 hH.le

/-- One class is at most five times the mean of the five: `(1 - δ)^(C_a) ≤ 5 (1 - d)^L`. -/
theorem class_pow_le (high : List ℕ) (hprime : ∀ p ∈ 5 :: high, p.Prime) (L : ℕ) (a : ℕ) (ha : a < 5) :
    (1 - dTw high) ^ (X [twinRow 5] [a] (Finset.Ico (0:ℤ) (L:ℤ))) ≤ 5 * (1 - dTw (5 :: high)) ^ L := by
  have h2 : ∀ p ∈ high, 2 ≤ p := fun p hp => (hprime p (List.mem_cons_of_mem _ hp)).two_le
  have hδ1 := dTw_le_one high h2
  have hz : 0 ≤ 1 - dTw high := by linarith
  have hGF := row_five_base L (1 - dTw high) hz
  rw [Ex_row5] at hGF
  have hone : (1 - dTw high) ^ (X [twinRow 5] [a] (Finset.Ico (0:ℤ) (L:ℤ)))
      ≤ ∑ f ∈ range 5, (1 - dTw high) ^ (X [twinRow 5] [f] (Finset.Ico (0:ℤ) (L:ℤ))) :=
    Finset.single_le_sum (f := fun f => (1 - dTw high) ^ (X [twinRow 5] [f] (Finset.Ico (0:ℤ) (L:ℤ))))
      (fun f _ => pow_nonneg hz _) (Finset.mem_range.mpr ha)
  rw [dTw_five]
  have : (1 - 3 / 5 + 3 / 5 * (1 - dTw high)) = 1 - 3 / 5 * dTw high := by ring
  rw [this] at hGF
  linarith

/-- When `P (1 - d)^L < 1`, a class with a start left has `D_f > 0`. -/
theorem class_left_above (high : List ℕ) (hprime : ∀ p ∈ 5 :: high, p.Prime) (hnd : (5 :: high).Nodup)
    (L : ℕ) (hC0 : ((5 :: high).prod : ℝ) * (1 - dTw (5 :: high)) ^ L < 1) (a : ℕ) (ha : a < 5)
    (hpos : 0 < c (high.map twinRow) (openSet [twinRow 5] [a] (Finset.Ico (0:ℤ) (L:ℤ)))) :
    (1 - dTw high) ^ (X [twinRow 5] [a] (Finset.Ico (0:ℤ) (L:ℤ)))
      < c (high.map twinRow) (openSet [twinRow 5] [a] (Finset.Ico (0:ℤ) (L:ℤ))) := by
  have hcop := coprime_of_primes _ hprime hnd
  have hposh : ∀ p ∈ high, 0 < p := fun p hp => (hprime p (List.mem_cons_of_mem _ hp)).pos
  have hcoph : high.Pairwise Nat.Coprime := (List.pairwise_cons.mp hcop).2
  have hge := c_ge_inv high hposh hcoph _ hpos
  have hle := class_pow_le high hprime L a ha
  have hH : (0:ℝ) < high.prod := by exact_mod_cast List.prod_pos hposh
  have hP : ((5 :: high).prod : ℝ) = 5 * high.prod := by simp
  rw [hP] at hC0
  have h5 : 5 * (1 - dTw (5 :: high)) ^ L < 1 / (high.prod : ℝ) := by
    rw [lt_div_iff₀ hH]
    linarith
  linarith

/-- FW at `W` per class, with `P (1 - d)^W < 1` from `C0_conditional`. -/
theorem FW_classes_C0 (high : List ℕ) (hprime : ∀ p ∈ 5 :: high, p.Prime) (hnd : (5 :: high).Nodup)
    (q : ℝ) (W : ℕ) (hq : 101 ≤ q) (hd0 : 0 < dTw (5 :: high)) (hd1 : dTw (5 :: high) < 1)
    (hRS1 : 2.4972 * (1 - 1 / Real.log q ^ 2) ^ 2 / Real.log q ^ 2 ≤ -Real.log (1 - dTw (5 :: high)))
    (hRS2 : Real.log ((5 :: high).prod : ℝ) ≤ 1.01624 * q) (hW : (q ^ 2 - q - 2) / 6 ≤ (W : ℝ)) :
    ((Nwin twinRow (5 :: high) (Finset.Ico (0:ℤ) (W:ℤ)) : ℝ) / (5 :: high).prod
        ≤ (1 - dTw (5 :: high)) ^ W
      ↔ ∀ a < 5, c (high.map twinRow) (openSet [twinRow 5] [a] (Finset.Ico (0:ℤ) (W:ℤ)))
          ≤ (1 - dTw high) ^ (X [twinRow 5] [a] (Finset.Ico (0:ℤ) (W:ℤ))))
    ∧ (Nwin twinRow (5 :: high) (Finset.Ico (0:ℤ) (W:ℤ)) = 0
      ↔ ∀ a < 5, c (high.map twinRow) (openSet [twinRow 5] [a] (Finset.Ico (0:ℤ) (W:ℤ))) = 0)
    ∧ (∀ a < 5, 0 < c (high.map twinRow) (openSet [twinRow 5] [a] (Finset.Ico (0:ℤ) (W:ℤ))) →
        (1 - dTw high) ^ (X [twinRow 5] [a] (Finset.Ico (0:ℤ) (W:ℤ)))
          < c (high.map twinRow) (openSet [twinRow 5] [a] (Finset.Ico (0:ℤ) (W:ℤ)))) := by
  have hP : (0:ℝ) < (5 :: high).prod := by
    exact_mod_cast List.prod_pos (fun p hp => (hprime p hp).pos)
  have hc := (C0_conditional q (dTw (5 :: high)) (Real.log ((5 :: high).prod : ℝ)) W hq hd0 hd1
    hRS1 hRS2 hW).2
  rw [Real.exp_log hP, Real.rpow_natCast] at hc
  exact ⟨FW_iff_classes high hprime hnd W hc, classes_empty_iff high hprime hnd _,
    fun a ha hpos => class_left_above high hprime hnd W hc a ha hpos⟩

end LineS
