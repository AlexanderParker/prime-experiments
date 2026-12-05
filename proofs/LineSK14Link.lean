import LineSK7EasyRow
import LineSK13Check

/-!
# Line S, K14: the link of the integer check to the machine

`LineSK13Check` evaluates the Boolean `osAt ps L` in the kernel.  This file proves what it means.

* `osAt_link`: on the one-tooth machine of pairwise coprime moduli `ps`, if `osAt ps L = true` then
  `T_k ≥ 0` at every `k`: `0 ≤ Ex (ps.map toothRow) (gT L d k X)`, `X` the open columns of the window
  `0 .. L - 1`, `d = ∏ (1 - 1/p)`.  The proof: the period link (`period_link`) turns `Ex` into the mean over
  the starts of one period; `X` at the start `s` is `cntW ps s L` (`X_tooth_eq`); the histogram `histC`
  counts the starts by their openings (`histC_getD`); the openings of a period are `A = d P`
  (`share_tooth`); `P^2 Ex = A s1 - (P - A) s2`, the integer that `osAt` checks.
* `os_2_3_5_machine`, `os_2_7_machine`: OS at every `L ≤ 30` on 2..5 and at every `L ≤ 58` on 2..7, on the
  machine.
-/

open Finset

namespace LineS

theorem foldl_mul_eq (ps : List ℕ) : ∀ a : ℕ, ps.foldl (· * ·) a = a * ps.prod := by
  induction ps with
  | nil => intro a; simp
  | cons p ps ih => intro a; rw [List.foldl_cons, ih, List.prod_cons, mul_assoc]

theorem len_filter_range (g : ℕ → Bool) : ∀ n : ℕ,
    ((List.range n).filter g).length = ((Finset.range n).filter (fun i => g i = true)).card
  | 0 => by simp
  | n + 1 => by
      rw [List.range_succ, List.filter_append, List.length_append, len_filter_range g n,
        Finset.range_add_one, Finset.filter_insert]
      by_cases h : g n = true
      · rw [if_pos h, Finset.card_insert_of_notMem (by simp)]
        simp [h]
      · rw [if_neg h]
        simp [h]

theorem cntW_succ (ps : List ℕ) (s L : ℕ) :
    cntW ps s (L + 1) = cntW ps s L + (if isOpenC ps (s + L) = true then 1 else 0) := by
  unfold cntW
  rw [List.range_succ, List.filter_append, List.length_append]
  by_cases h : isOpenC ps (s + L) = true <;> simp [h]

theorem cntW_le (ps : List ℕ) (s L : ℕ) : cntW ps s L ≤ L := by
  unfold cntW
  exact le_trans (List.length_filter_le _ _) (by simp)

theorem isOpenC_iff (ps : List ℕ) (x : ℕ) : isOpenC ps x = true ↔ ∀ p ∈ ps, ¬ (p : ℤ) ∣ (x : ℤ) := by
  unfold isOpenC
  simp only [List.all_eq_true, bne_iff_ne, ne_eq]
  apply forall_congr'
  intro p
  apply imp_congr_right
  intro _
  rw [Int.natCast_dvd_natCast, Nat.dvd_iff_mod_eq_zero]

theorem Ico_nat_succ (L : ℕ) :
    Finset.Ico (0 : ℤ) ((L + 1 : ℕ) : ℤ) = insert (L : ℤ) (Finset.Ico 0 (L : ℤ)) := by
  ext x
  simp only [Finset.mem_Ico, Finset.mem_insert]
  push_cast
  omega

/-- At the start `s`, `X` on the window `0 .. L - 1` is `cntW ps s L`. -/
theorem X_tooth_eq (ps : List ℕ) (s : ℕ) : ∀ L : ℕ,
    X (ps.map toothRow) (ps.map (fun p => s % p)) (Finset.Ico (0 : ℤ) (L : ℤ)) = cntW ps s L
  | 0 => by simp [X, openSet, cntW]
  | L + 1 => by
      rw [cntW_succ, ← X_tooth_eq ps s L, Ico_nat_succ]
      unfold X openSet
      rw [Finset.filter_insert]
      have hiff : opn (ps.map toothRow) (ps.map (fun p => s % p)) (L : ℤ) = true ↔
          isOpenC ps (s + L) = true := by
        rw [opn_tooth_iff, isOpenC_iff]
        push_cast
        exact Iff.rfl
      by_cases h : isOpenC ps (s + L) = true
      · rw [if_pos (hiff.mpr h), if_pos h, Finset.card_insert_of_notMem]
        intro hm
        have := (Finset.mem_filter.mp hm).1
        simp at this
      · rw [if_neg (fun h' => h (hiff.mp h')), if_neg h, add_zero]

/-! ## The histogram -/

theorem bump_length : ∀ (h : List ℕ) (m : ℕ), (bump h m).length = h.length
  | [], _ => rfl
  | _ :: _, 0 => rfl
  | c :: cs, m + 1 => by simp [bump, bump_length cs m]

theorem bump_getD : ∀ (h : List ℕ) (m j : ℕ), m < h.length →
    (bump h m).getD j 0 = h.getD j 0 + (if j = m then 1 else 0)
  | [], m, j, hm => by simp at hm
  | c :: cs, 0, 0, _ => by simp [bump]
  | c :: cs, 0, j + 1, _ => by simp [bump]
  | c :: cs, m + 1, 0, _ => by simp [bump]
  | c :: cs, m + 1, j + 1, hm => by
      simp only [bump, List.getD_cons_succ]
      rw [bump_getD cs m j (by simp at hm; omega)]
      simp

theorem hist_fold (ps : List ℕ) (L j : ℕ) : ∀ (l : List ℕ) (h0 : List ℕ), h0.length = L + 1 →
    (l.foldl (fun h s => bump h (cntW ps s L)) h0).getD j 0
      = h0.getD j 0 + (l.filter (fun s => cntW ps s L == j)).length
  | [], h0, _ => by simp
  | s :: l, h0, hl => by
      rw [List.foldl_cons, hist_fold ps L j l _ (by rw [bump_length]; exact hl),
        bump_getD h0 _ j (by rw [hl]; have := cntW_le ps s L; omega)]
      by_cases hj : cntW ps s L = j
      · simp [List.filter_cons, hj]
        omega
      · have : ¬ j = cntW ps s L := fun h => hj h.symm
        simp [hj, this]

theorem replicate_getD (n j : ℕ) : (List.replicate n 0).getD j 0 = 0 := by
  rw [List.getD_eq_getElem?_getD, List.getElem?_replicate]
  split_ifs <;> rfl

/-- The histogram counts the starts of one period by their openings. -/
theorem histC_getD (ps : List ℕ) (P L j : ℕ) :
    (histC ps P L).getD j 0 = ((Finset.range P).filter (fun s => cntW ps s L = j)).card := by
  unfold histC
  rw [hist_fold ps L j _ _ (by simp), replicate_getD, zero_add, len_filter_range]
  congr 1
  apply Finset.filter_congr
  intro x _
  simp

theorem foldl_ite_sum (c : ℕ → Prop) [DecidablePred c] (f : ℕ → ℤ) : ∀ n : ℕ,
    (List.range n).foldl (fun acc j => if c j then acc + f j else acc) 0
      = ∑ j ∈ Finset.range n, if c j then f j else 0
  | 0 => by simp
  | n + 1 => by
      rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil, foldl_ite_sum c f n,
        Finset.sum_range_succ]
      split_ifs <;> simp

/-! ## The link -/

/-- The link of the integer check: `osAt ps L = true` gives OS at `L` on the machine. -/
theorem osAt_link (ps : List ℕ) (hpos : ∀ p ∈ ps, 0 < p) (hcop : ps.Pairwise Nat.Coprime) (L : ℕ)
    (h : osAt ps L = true) (k : ℕ) :
    0 ≤ Ex (ps.map toothRow) (fun l => gT L (ps.map (fun p : ℕ => 1 - 1 / (p : ℝ))).prod k
      (X (ps.map toothRow) l (Finset.Ico (0 : ℤ) (L : ℤ)))) := by
  set P := ps.prod with hP
  have hP0 : 0 < P := List.prod_pos (fun p hp => hpos p hp)
  have hPr : (0 : ℝ) < P := by exact_mod_cast hP0
  set A := ((Finset.range P).filter (fun s => isOpenC ps s = true)).card with hA
  have hd : (ps.map (fun p : ℕ => 1 - 1 / (p : ℝ))).prod = (A : ℝ) / P := by
    have h1 := period_link toothRow (fun p => rfl) ps hpos hcop
      (fun l => if opn (ps.map toothRow) l 0 = true then (1:ℝ) else 0)
    rw [Ex_open] at h1
    have hsh : (ps.map toothRow).map (fun r => share r 0) = ps.map (fun p : ℕ => 1 - 1 / (p : ℝ)) := by
      rw [List.map_map]
      apply List.map_congr_left
      intro p hp
      exact share_tooth p (hpos p hp) 0
    rw [hsh] at h1
    rw [← h1, Finset.sum_boole]
    congr 2
    show _ = ((Finset.range ps.prod).filter (fun s => isOpenC ps s = true)).card
    congr 1
    apply Finset.filter_congr
    intro s _
    rw [opn_tooth_iff, isOpenC_iff]
    simp
  rw [hd]
  have hlink := period_link toothRow (fun p => rfl) ps hpos hcop
    (fun l => gT L ((A : ℝ) / P) k (X (ps.map toothRow) l (Finset.Ico (0 : ℤ) (L : ℤ))))
  rw [← hlink]
  simp only [X_tooth_eq]
  apply div_nonneg _ hPr.le
  rcases Nat.lt_or_ge L k with hkL | hkL
  · apply Finset.sum_nonneg
    intro s _
    have := cntW_le ps s L
    unfold gT
    rw [if_neg (by omega), if_neg (by omega)]
    simp
  -- the sum over the starts, by the openings
  set cj : ℕ → ℕ := fun j => ((Finset.range P).filter (fun s => cntW ps s L = j)).card with hcj
  have hfib : ∑ s ∈ Finset.range P, gT L ((A : ℝ) / P) k (cntW ps s L)
      = ∑ j ∈ Finset.range (L + 1), (cj j : ℝ) * gT L ((A : ℝ) / P) k j := by
    rw [← Finset.sum_fiberwise_of_maps_to (s := Finset.range P) (t := Finset.range (L + 1))
      (g := fun s => cntW ps s L) (fun s _ => Finset.mem_range.mpr (by have := cntW_le ps s L; omega))]
    apply Finset.sum_congr rfl
    intro j _
    rw [Finset.sum_congr rfl (fun s hs => by rw [(Finset.mem_filter.mp hs).2]), Finset.sum_const,
      nsmul_eq_mul]
  rw [hfib]
  -- the integer that osAt checks
  simp only [osAt, List.all_eq_true, decide_eq_true_eq] at h
  have hk := h k (List.mem_range.mpr (by omega))
  rw [foldl_ite_sum, foldl_ite_sum, foldl_mul_eq, one_mul, ← hP] at hk
  simp only [histC_getD] at hk
  rw [len_filter_range] at hk
  rw [← hA] at hk
  have key : (P : ℝ) * ∑ j ∈ Finset.range (L + 1), (cj j : ℝ) * gT L ((A : ℝ) / P) k j
      = (((A : ℤ) * (∑ j ∈ Finset.range (L + 1), if k ≤ j then ((L : ℤ) - j) * (cj j : ℤ) else 0)
        - ((P : ℤ) - A) * (∑ j ∈ Finset.range (L + 1), if k + 1 ≤ j then (j : ℤ) * (cj j : ℤ) else 0) : ℤ) : ℝ) := by
    push_cast
    rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro j _
    unfold gT
    split_ifs <;> field_simp <;> ring
  have hnn : (0 : ℝ) ≤ (P : ℝ) * ∑ j ∈ Finset.range (L + 1), (cj j : ℝ) * gT L ((A : ℝ) / P) k j := by
    rw [key]
    exact_mod_cast hk
  exact (mul_nonneg_iff_of_pos_left hPr).mp hnn

/-- OS on 2..5 at every `L ≤ 30`, on the machine. -/
theorem os_2_3_5_machine (L : ℕ) (hL : L ≤ 30) (k : ℕ) :
    0 ≤ Ex ([2, 3, 5].map toothRow) (fun l => gT L ([2, 3, 5].map (fun p : ℕ => 1 - 1 / (p : ℝ))).prod k
      (X ([2, 3, 5].map toothRow) l (Finset.Ico (0 : ℤ) (L : ℤ)))) := by
  have h := os_2_3_5
  unfold osUpTo at h
  rw [List.all_eq_true] at h
  exact osAt_link [2, 3, 5] (by decide) (by decide) L (h L (List.mem_range.mpr (by omega))) k

/-- OS on 2..7 at every `L ≤ 58`, on the machine. -/
theorem os_2_7_machine (L : ℕ) (hL : L ≤ 58) (k : ℕ) :
    0 ≤ Ex ([2, 3, 5, 7].map toothRow) (fun l => gT L ([2, 3, 5, 7].map (fun p : ℕ => 1 - 1 / (p : ℝ))).prod k
      (X ([2, 3, 5, 7].map toothRow) l (Finset.Ico (0 : ℤ) (L : ℤ)))) := by
  have h := os_2_7
  unfold osUpTo at h
  rw [List.all_eq_true] at h
  exact osAt_link [2, 3, 5, 7] (by decide) (by decide) L (h L (List.mem_range.mpr (by omega))) k

end LineS
