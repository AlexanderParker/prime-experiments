import LineSK20Chain
import LineSK22Even

/-!
# Line S, K24: a drop needs a link; T3h gives the prefix bound; the factor 2 of `N(L)` even

## A drop needs a link (`no_link_no_drop`)

The free rows `rs`, the earlier fixed columns `E`, the next fixed column `c`.  If no phase of any row strikes
both `c` and a column of `E` (no shared class, no phase on two classes linking `c` to `E`), then the exact miss
of `c` given `E` struck is at least the independent one:

  `∏ share(c) · P(E struck) ≤ P(c open and E struck)`, i.e. `mu ≥ delta`, `inc ≤ 0` is impossible there.

The proof is the Harris step of `LineSK20Chain`, one row at a time, the row's phases summed, with the exact miss
`[u misses c]` in place of the chain miss: a phase that strikes `c` strikes no column of `E` (no link), so it is
a phase on which the tuples alive are least likely, and Chebyshev's sum inequality on the row applies.

## T3h gives the prefix bound (`t3h_prefix`)

Gains `g`, drops `n`, payments `f j i ≥ 0` only from an earlier column to a later one, each gain paid at most
once in all, each drop paid in full: then `Σ_(k < m) n_k ≤ Σ_(k < m) g_k` at every prefix `m`, the prefix slack is
`≥ 0` at every prefix.  With `exists_class_above`, `row_five_base` and the session 57 instance (machines with
`59.5 ≤ ln q ≤ 93.5` above the twin lemma at `L = 10^9 + 1 < q`), T3h cannot hold at every prefix on those
machines: T3h is FALSE AS STATED as a statement for every machine.

## The factor 2 (`FW_of_lt_two`, `FW_iff_classes_two`, `Nwin_anti`, `FW_two`)

`N(L)` is even (`Nwin_twin_even`), so `N(L) ≤ P (1 - d)^L < 2` gives `N(L) = 0`; and `N` does not increase with
the window, so `N(L) = 0` gives `N(W) = 0` for every `W ≥ L`.  FW needs the lemma at one `L ≤ W` with
`P (1 - d)^L < 2`.
-/

open Finset

namespace LineS

section general

variable {β α : Type} [DecidableEq α]

/-- A drop needs a link. -/
theorem no_link_no_drop (c : α) (E : Finset α) : ∀ (rs : List (Row β α)) (E' : Finset α), E' ⊆ E →
    (∀ r ∈ rs, ∀ u ∈ r.Φ, (∃ x ∈ E, r.hit u x = true) → r.hit u c = false) →
    (rs.map (fun r => share r c)).prod * Ex rs (fun l => if openSet rs l E' = ∅ then 1 else 0)
      ≤ Ex rs (fun l => (if opn rs l c = true then 1 else 0) * (if openSet rs l E' = ∅ then 1 else 0))
  | [], E', _, _ => by simp [Ex, opn]
  | r :: rs, E', hE, hNL => by
      have hNL' : ∀ r' ∈ rs, ∀ u ∈ r'.Φ, (∃ x ∈ E, r'.hit u x = true) → r'.hit u c = false :=
        fun r' h' => hNL r' (List.mem_cons_of_mem _ h')
      set Pr := (rs.map (fun r => share r c)).prod with hPr
      have hP0 : 0 ≤ Pr := by
        apply List.prod_nonneg
        intro x hx
        obtain ⟨r', _, rfl⟩ := List.mem_map.mp hx
        unfold share
        positivity
      set g : β → ℝ := fun u => if r.hit u c = false then 1 else 0 with hg
      set K : β → ℝ := fun u =>
        Ex rs (fun l => if openSet rs l (E'.filter (fun x => r.hit u x = false)) = ∅ then 1 else 0) with hK
      set H : β → ℝ := fun u =>
        Ex rs (fun l => (if opn rs l c = true then 1 else 0)
          * (if openSet rs l (E'.filter (fun x => r.hit u x = false)) = ∅ then 1 else 0)) with hH
      have hIH : ∀ u, Pr * K u ≤ H u := fun u =>
        no_link_no_drop c E rs _ (subset_trans (Finset.filter_subset _ _) hE) hNL'
      have hg0 : ∀ u, 0 ≤ g u := by intro u; simp only [hg]; split_ifs <;> norm_num
      have hR : Ex (r :: rs) (fun l => (if opn (r :: rs) l c = true then 1 else 0)
            * (if openSet (r :: rs) l E' = ∅ then 1 else 0))
          = (∑ u ∈ r.Φ, g u * H u) / r.Φ.card := by
        simp only [Ex]
        congr 1
        apply Finset.sum_congr rfl
        intro u _
        simp only [hH, hg]
        rw [← Ex_smul]
        apply Ex_congr
        intro l _
        rw [openSet_cons]
        simp only [opn]
        by_cases hb : r.hit u c = true
        · simp [hb]
        · have hb' : r.hit u c = false := by simpa using hb
          simp [hb']
      have hL : (List.map (fun r => share r c) (r :: rs)).prod
            * Ex (r :: rs) (fun l => if openSet (r :: rs) l E' = ∅ then 1 else 0)
          = Pr * ((∑ u ∈ r.Φ, g u) * (∑ u ∈ r.Φ, K u)) / ((r.Φ.card : ℝ) * r.Φ.card) := by
        rw [List.map_cons, List.prod_cons]
        simp only [Ex, hK, openSet_cons]
        have hs : share r c = (∑ u ∈ r.Φ, g u) / r.Φ.card := by
          unfold share
          simp only [hg]
          rw [Finset.sum_boole]
        rw [hs]
        ring
      have hmon : MonovaryOn K g (r.Φ : Set β) := by
        intro i hi j hj hij
        have hic : r.hit i c = true := by
          by_contra h
          have h' : r.hit i c = false := by simpa using h
          have e1 : g i = 1 := by simp only [hg, h', if_true]
          have e2 : g j ≤ 1 := by simp only [hg]; split_ifs <;> norm_num
          linarith
        have hiE : ∀ x ∈ E, r.hit i x = false := by
          intro x hx
          by_contra hcon
          have := hNL r List.mem_cons_self i hi ⟨x, hx, by simpa using hcon⟩
          rw [hic] at this
          exact absurd this (by decide)
        have hfi : E'.filter (fun x => r.hit i x = false) = E' :=
          Finset.filter_true_of_mem (fun x hx => hiE x (hE hx))
        simp only [hK, hfi]
        apply Ex_mono
        intro l _
        by_cases h0 : openSet rs l E' = ∅
        · have h1 : openSet rs l (E'.filter (fun x => r.hit j x = false)) = ∅ := by
            apply Finset.subset_empty.mp
            rw [← h0]
            unfold openSet
            exact Finset.filter_subset_filter _ (Finset.filter_subset _ _)
          rw [if_pos h0, if_pos h1]
        · rw [if_neg h0]
          split_ifs <;> norm_num
      have hcheb := hmon.sum_mul_sum_le_card_mul_sum
      rcases Nat.eq_zero_or_pos r.Φ.card with hn | hn
      · have hΦ : r.Φ = ∅ := Finset.card_eq_zero.mp hn
        rw [hL, hR, hΦ]
        simp
      have hn' : (0:ℝ) < r.Φ.card := by exact_mod_cast hn
      have e1 : ∑ u ∈ r.Φ, g u * (Pr * K u) = Pr * ∑ u ∈ r.Φ, K u * g u := by
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro u _
        ring
      rw [hL, hR]
      calc Pr * ((∑ u ∈ r.Φ, g u) * (∑ u ∈ r.Φ, K u)) / ((r.Φ.card : ℝ) * r.Φ.card)
          ≤ Pr * ((r.Φ.card : ℝ) * ∑ u ∈ r.Φ, K u * g u) / ((r.Φ.card : ℝ) * r.Φ.card) := by
            apply div_le_div_of_nonneg_right _ (by positivity)
            apply mul_le_mul_of_nonneg_left _ hP0
            linarith [hcheb]
        _ = (∑ u ∈ r.Φ, g u * (Pr * K u)) / r.Φ.card := by
            rw [e1]
            field_simp
        _ ≤ (∑ u ∈ r.Φ, g u * H u) / r.Φ.card := by
            apply div_le_div_of_nonneg_right _ hn'.le
            exact Finset.sum_le_sum (fun u _ => mul_le_mul_of_nonneg_left (hIH u) (hg0 u))

end general

/-- T3h gives the prefix bound: each gain paid at most once, only forward, every drop paid in full. -/
theorem t3h_prefix (g n : ℕ → ℝ) (f : ℕ → ℕ → ℝ) (hcaus : ∀ j i, i ≤ j → f j i = 0)
    (hpay : ∀ j m, ∑ i ∈ range m, f j i ≤ g j) (hneed : ∀ i, n i ≤ ∑ j ∈ range i, f j i) (m : ℕ) :
    ∑ k ∈ range m, n k ≤ ∑ k ∈ range m, g k := by
  calc ∑ k ∈ range m, n k ≤ ∑ k ∈ range m, ∑ j ∈ range k, f j k := Finset.sum_le_sum (fun k _ => hneed k)
    _ = ∑ k ∈ range m, ∑ j ∈ range m, f j k := by
        apply Finset.sum_congr rfl
        intro k hk
        apply Finset.sum_subset
        · exact Finset.range_subset_range.mpr (le_of_lt (Finset.mem_range.mp hk))
        · intro j hjm hjk
          exact hcaus j k (by simpa using hjk)
    _ = ∑ j ∈ range m, ∑ k ∈ range m, f j k := Finset.sum_comm
    _ ≤ ∑ j ∈ range m, g j := Finset.sum_le_sum (fun j _ => hpay j m)

/-- A longer window has at most as many struck starts. -/
theorem Nwin_anti (rowOf : ℕ → Row ℕ ℤ) (ps : List ℕ) (V V' : Finset ℤ) (h : V ⊆ V') :
    Nwin rowOf ps V' ≤ Nwin rowOf ps V := by
  unfold Nwin
  apply Finset.card_le_card
  intro s hs
  rw [Finset.mem_filter] at hs ⊢
  refine ⟨hs.1, ?_⟩
  unfold Xs X at hs ⊢
  rw [Finset.card_eq_zero] at hs ⊢
  apply Finset.subset_empty.mp
  rw [← hs.2]
  unfold openSet
  exact Finset.filter_subset_filter _ h

/-- The factor 2: `N(L) ≤ P (1 - d)^L < 2` gives `N(L) = 0`. -/
theorem FW_of_lt_two (ps : List ℕ) (h5 : ∀ p ∈ ps, 5 ≤ p) (L : ℕ) (hL : 1 ≤ L)
    (hN : (Nwin twinRow ps (Finset.Ico (0:ℤ) (L:ℤ)) : ℝ) / ps.prod ≤ (1 - dTw ps) ^ L)
    (h2 : (ps.prod : ℝ) * (1 - dTw ps) ^ L < 2) : Nwin twinRow ps (Finset.Ico (0:ℤ) (L:ℤ)) = 0 := by
  have hP : (0:ℝ) < ps.prod := by
    exact_mod_cast List.prod_pos (fun p hp => by have := h5 p hp; omega)
  rw [div_le_iff₀ hP] at hN
  have h1 : (Nwin twinRow ps (Finset.Ico (0:ℤ) (L:ℤ)) : ℝ) < 2 := by nlinarith
  have h1' : Nwin twinRow ps (Finset.Ico (0:ℤ) (L:ℤ)) ≤ 1 := by
    have : Nwin twinRow ps (Finset.Ico (0:ℤ) (L:ℤ)) < 2 := by exact_mod_cast h1
    omega
  exact Nwin_le_one ps h5 L hL h1'

/-- FW from the lemma at one shorter length with `P (1 - d)^L < 2`. -/
theorem FW_two (ps : List ℕ) (h5 : ∀ p ∈ ps, 5 ≤ p) (L W : ℕ) (hL : 1 ≤ L) (hLW : L ≤ W)
    (hN : (Nwin twinRow ps (Finset.Ico (0:ℤ) (L:ℤ)) : ℝ) / ps.prod ≤ (1 - dTw ps) ^ L)
    (h2 : (ps.prod : ℝ) * (1 - dTw ps) ^ L < 2) : Nwin twinRow ps (Finset.Ico (0:ℤ) (W:ℤ)) = 0 := by
  have h0 := FW_of_lt_two ps h5 L hL hN h2
  have := Nwin_anti twinRow ps (Finset.Ico (0:ℤ) (L:ℤ)) (Finset.Ico (0:ℤ) (W:ℤ))
    (Finset.Ico_subset_Ico (le_refl _) (by exact_mod_cast hLW))
  omega

/-- The C0 form with the factor 2: `ln P - ln 2 < L (-ln(1 - d))` gives `P (1 - d)^L < 2`. -/
theorem lt_two_of_rate (P d : ℝ) (L : ℕ) (hP : 0 < P) (hd0 : 0 < 1 - d)
    (h : Real.log P - Real.log 2 < L * (-Real.log (1 - d))) : P * (1 - d) ^ L < 2 := by
  have e : P * (1 - d) ^ L = Real.exp (Real.log P + L * Real.log (1 - d)) := by
    rw [Real.exp_add, Real.exp_log hP, ← Real.log_pow, Real.exp_log (pow_pos hd0 L)]
  rw [e]
  calc Real.exp (Real.log P + L * Real.log (1 - d)) < Real.exp (Real.log 2) :=
        Real.exp_lt_exp.mpr (by linarith)
    _ = 2 := Real.exp_log (by norm_num)

/-- Under `P (1 - d)^L < 2`: the lemma at `L` is `D_f ≤ 0` at the five classes of the row 5. -/
theorem FW_iff_classes_two (high : List ℕ) (hprime : ∀ p ∈ 5 :: high, p.Prime) (hnd : (5 :: high).Nodup)
    (h5 : ∀ p ∈ 5 :: high, 5 ≤ p) (L : ℕ) (hL : 1 ≤ L)
    (h2 : ((5 :: high).prod : ℝ) * (1 - dTw (5 :: high)) ^ L < 2) :
    (Nwin twinRow (5 :: high) (Finset.Ico (0:ℤ) (L:ℤ)) : ℝ) / (5 :: high).prod ≤ (1 - dTw (5 :: high)) ^ L
      ↔ ∀ a < 5, c (high.map twinRow) (openSet [twinRow 5] [a] (Finset.Ico (0:ℤ) (L:ℤ)))
          ≤ (1 - dTw high) ^ (X [twinRow 5] [a] (Finset.Ico (0:ℤ) (L:ℤ))) := by
  have h2' : ∀ p ∈ high, 2 ≤ p := fun p hp => (hprime p (List.mem_cons_of_mem _ hp)).two_le
  have hδ1 := dTw_le_one high h2'
  constructor
  · intro h a ha
    have hN0 := FW_of_lt_two (5 :: high) h5 L hL h h2
    have h0 := (classes_empty_iff high hprime hnd _).mp hN0 a ha
    rw [h0]
    exact pow_nonneg (by linarith) _
  · exact twin_from_row5 high hprime hnd L

end LineS
