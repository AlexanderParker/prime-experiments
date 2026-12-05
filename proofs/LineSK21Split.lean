import LineSK17RunE

/-!
# Line S, K21: the rows above `3L + 1` cover at most independently

Two teeth.  The free rows of a class split into `small` and `big`, every big row a prime `p ≥ 5` with
`p ≥ 3L + 2`; the fixed columns `O` lie in a window of `L + 1` columns.  A phase of a big row strikes at
most one column of the window (`twin_one_each_sharp`), so on every tuple of the small rows the big rows
cover the columns the small rows leave open at most independently (`K_right`):

  `c_(small ++ big)(O) ≤ E_small (1 - δ_b)^(X_small)`,  `δ_b = ∏_big (1 - 2/p)`.

In the split of the prefix slack `s_f(C) = [C ln(1 - δ) - ln E_s z_b^(X_s)] + [ln E_s z_b^(X_s) - ln c_f]`
(`z_b = 1 - δ_b`) this is the second part `≥ 0` (`rest_nonneg`).
-/

open Finset

namespace LineS

theorem good_twin (ps : List ℕ) (hpos : ∀ p ∈ ps, 0 < p) : Good (ps.map twinRow) := by
  intro r hr
  obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hr
  exact ⟨0, Finset.mem_range.mpr (hpos p hp)⟩

theorem prod_share_twin (big : List ℕ) (hb : ∀ p ∈ big, p.Prime ∧ 5 ≤ p) (x : ℤ) :
    ((big.map twinRow).map (fun r => share r x)).prod = (big.map (fun p : ℕ => 1 - 2 / (p:ℝ))).prod := by
  rw [List.map_map]
  congr 1
  apply List.map_congr_left
  intro p hp
  exact share_twin p (hb p hp).1 (hb p hp).2 x

/-- The rest of the split is `≥ 0`: the rows above `3L + 1` cover at most independently. -/
theorem rest_nonneg (small big : List ℕ) (L : ℕ) (hbig : ∀ p ∈ big, p.Prime ∧ 5 ≤ p ∧ 3 * L + 2 ≤ p)
    (a : ℤ) (O : Finset ℤ) (hO : O ⊆ Finset.Ico a (a + L + 1)) :
    c ((small ++ big).map twinRow) O
      ≤ Ex (small.map twinRow)
          (fun l => (1 - (big.map (fun p : ℕ => 1 - 2 / (p:ℝ))).prod) ^ (X (small.map twinRow) l O)) := by
  unfold c
  rw [List.map_append, Ex_append]
  apply Ex_mono
  intro l hl
  have hin : Ex (big.map twinRow)
        (fun l' => if openSet (small.map twinRow ++ big.map twinRow) (l ++ l') O = ∅ then (1:ℝ) else 0)
      = c (big.map twinRow) (openSet (small.map twinRow) l O) := by
    unfold c
    apply Ex_congr
    intro l' _
    rw [openSet_append _ _ l l' O hl]
  rw [hin]
  have hsub : openSet (small.map twinRow) l O ⊆ O := openSet_subset _ _ _
  have hone : OneEach (big.map twinRow) (openSet (small.map twinRow) l O) := by
    intro r hr f _ x hx y hy hfx hfy
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hr
    exact twin_one_each_sharp p L (hbig p hp).1 (hbig p hp).2.1 (hbig p hp).2.2 a f x y
      (hO (hsub hx)) (hO (hsub hy)) hfx hfy
  have h := K_right (big.map twinRow) (good_twin big (fun p hp => (hbig p hp).1.pos)) _ hone
    (big.map (fun p : ℕ => 1 - 2 / (p:ℝ))).prod
    (fun x _ => prod_share_twin big (fun p hp => ⟨(hbig p hp).1, (hbig p hp).2.1⟩) x)
  unfold X
  exact h

end LineS
