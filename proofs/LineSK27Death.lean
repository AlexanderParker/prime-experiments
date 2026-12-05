import LineSK26Real
import LineSK20Chain

/-!
# Line S, K27: the loss at a linked column and the death of a class

* `union_core`, `union_bound`: the chain levels against the exact misses.  With `J` the linking phases of each
  row (phases on `c` and on a column of `E`), `E[∏ lev · 1_alive] ≤ E[1_open(c) · 1_alive] + E[1_B · 1_alive]`,
  `B` = some row on its `J`: in shares, `1 - μ ≤ (1 - μ^U) + β`.  One row at a time: a phase in `J` is bounded
  pointwise, a phase in `T` off `J` misses `c`, and the phases off `T` are averaged (the alive set does not see
  which one is taken, and their mean miss is at least the level `b`).
* `union_twin`: the same for the twin rows with the chain levels of K20 and any marking of the old rows whose
  phases on `c` all strike `E`.
* `death_move`: if every alive tuple leaves `c` open, then moving one row of an alive tuple onto a phase on `c`
  opens a column `x` of `E`; `x` was struck in the tuple by that row alone (a pin), and the new phase misses it.
* `twin_rigid`, `twin_neighbour`: two teeth, a phase of a row is fixed by one struck column in each of its two
  classes; a second phase on one class of `f` is the neighbour `6 (f' - f) = ∓ 2`.
-/

open Finset

namespace LineS

section general

variable {β α : Type} [DecidableEq β] [DecidableEq α]

/-- Some row sits on its set `J`. -/
def onJ : List (Finset β) → List β → Bool
  | [], _ => false
  | _ :: _, [] => false
  | J :: Js, u :: l => decide (u ∈ J) || onJ Js l

noncomputable def indB (Js : List (Finset β)) (l : List β) : ℝ := if onJ Js l = true then 1 else 0

noncomputable def indO (rs : List (Row β α)) (l : List β) (c : α) : ℝ := if opn rs l c = true then 1 else 0

theorem indB_cons (J : Finset β) (Js : List (Finset β)) (u : β) (l : List β) :
    indB (J :: Js) (u :: l) = if u ∈ J then 1 else indB Js l := by
  show (if (decide (u ∈ J) || onJ Js l) = true then (1:ℝ) else 0) = if u ∈ J then 1 else indB Js l
  by_cases h : u ∈ J <;> simp [h, indB]

theorem indO_cons (r : Row β α) (rs : List (Row β α)) (u : β) (l : List β) (c : α) :
    indO (r :: rs) (u :: l) c = (if r.hit u c = false then 1 else 0) * indO rs l c := by
  show (if (!(r.hit u c) && opn rs l c) = true then (1:ℝ) else 0)
    = (if r.hit u c = false then 1 else 0) * indO rs l c
  cases h : r.hit u c <;> simp [indO]

theorem indB_bounds (Js : List (Finset β)) (l : List β) : 0 ≤ indB Js l ∧ indB Js l ≤ 1 := by
  unfold indB; split_ifs <;> norm_num

theorem indO_bounds (rs : List (Row β α)) (l : List β) (c : α) : 0 ≤ indO rs l c ∧ indO rs l c ≤ 1 := by
  unfold indO; split_ifs <;> norm_num

/-- `G` does not see which phase off `T` a row takes. -/
def FreshInv : List (Row β α) → List (Lev β) → (List β → ℝ) → Prop
  | [], _, _ => True
  | _ :: _, [], _ => True
  | r :: rs, g :: gs, G =>
      (∀ l u u', u ∈ r.Φ → u' ∈ r.Φ → u ∉ g.T → u' ∉ g.T → G (u :: l) = G (u' :: l)) ∧
      ∀ u ∈ r.Φ, FreshInv rs gs (fun l => G (u :: l))

/-- The hypotheses on one row. -/
structure RowOK (r : Row β α) (g : Lev β) (J : Finset β) (c : α) : Prop where
  b0 : 0 ≤ g.b
  b1 : g.b ≤ 1
  t0 : 0 ≤ g.t
  t1 : g.t ≤ 1
  JT : J ⊆ g.T
  offJ : ∀ u ∈ r.Φ, u ∈ g.T → u ∉ J → r.hit u c = false
  fresh : g.b * ((r.Φ.filter (fun u => u ∉ g.T)).card : ℝ)
      ≤ ((r.Φ.filter (fun u => u ∉ g.T ∧ r.hit u c = false)).card : ℝ)

def AllOK (c : α) : List (Row β α) → List (Lev β) → List (Finset β) → Prop
  | r :: rs, g :: gs, J :: Js => RowOK r g J c ∧ AllOK c rs gs Js
  | _, _, _ => True

theorem prodLev_bounds (c : α) : ∀ (rs : List (Row β α)) (gs : List (Lev β)) (Js : List (Finset β)) (l : List β),
    rs.length = gs.length → rs.length = Js.length → AllOK c rs gs Js →
    0 ≤ prodLev gs l ∧ prodLev gs l ≤ 1
  | [], [], _, _, _, _, _ => by simp [prodLev]
  | [], _ :: _, _, _, h, _, _ => by simp at h
  | _ :: _, [], _, _, h, _, _ => by simp at h
  | _ :: _, _ :: _, [], _, _, h, _ => by simp at h
  | _ :: _, _ :: _, _ :: _, [], _, _, _ => by simp [prodLev]
  | r :: rs, g :: gs, J :: Js, u :: l, h1, h2, hok => by
      obtain ⟨hr, hrest⟩ := hok
      have ih := prodLev_bounds c rs gs Js l (by simpa using h1) (by simpa using h2) hrest
      have hl : 0 ≤ lev g u ∧ lev g u ≤ 1 := by
        unfold lev
        split_ifs
        · exact ⟨hr.t0, hr.t1⟩
        · exact ⟨hr.b0, hr.b1⟩
      simp only [prodLev]
      refine ⟨mul_nonneg hl.1 ih.1, ?_⟩
      calc lev g u * prodLev gs l ≤ 1 * 1 := mul_le_mul hl.2 ih.2 ih.1 (by norm_num)
        _ = 1 := by norm_num

theorem Ex_nonpos (rs : List (Row β α)) (F : List β → ℝ) (h : ∀ l, l.length = rs.length → F l ≤ 0) :
    Ex rs F ≤ 0 := by
  have := Ex_mono rs F (fun _ => (0 : ℝ)) h
  have h0 := Ex_smul rs 0 (fun _ => (0 : ℝ))
  simp only [zero_mul] at h0
  linarith

/-- The core of the union bound: `E[(∏ lev - 1_open - 1_B) G] ≤ 0`. -/
theorem union_core (c : α) : ∀ (rs : List (Row β α)) (gs : List (Lev β)) (Js : List (Finset β))
    (G : List β → ℝ), rs.length = gs.length → rs.length = Js.length → AllOK c rs gs Js →
    FreshInv rs gs G → (∀ l, 0 ≤ G l) →
    Ex rs (fun l => (prodLev gs l - indO rs l c - indB Js l) * G l) ≤ 0
  | [], [], [], G, _, _, _, _, _ => by simp [Ex, prodLev, indO, indB, opn, onJ]
  | [], _ :: _, _, _, h, _, _, _, _ => by simp at h
  | [], [], _ :: _, _, _, h, _, _, _ => by simp at h
  | _ :: _, [], _, _, h, _, _, _, _ => by simp at h
  | _ :: _, _ :: _, [], _, _, h, _, _, _ => by simp at h
  | r :: rs, g :: gs, J :: Js, G, h1, h2, hok, hF, hG => by
      obtain ⟨hr, hrest⟩ := hok
      obtain ⟨hF1, hF2⟩ := hF
      have h1' : rs.length = gs.length := by simpa using h1
      have h2' : rs.length = Js.length := by simpa using h2
      have hP := fun l => prodLev_bounds c rs gs Js l h1' h2' hrest
      have hO := fun l => indO_bounds rs l c
      have hB := fun l => indB_bounds Js l
      set K : β → ℝ := fun u => Ex rs (fun l => (prodLev (g :: gs) (u :: l) - indO (r :: rs) (u :: l) c
        - indB (J :: Js) (u :: l)) * G (u :: l)) with hK
      have hIH : ∀ u ∈ r.Φ, Ex rs (fun l => (prodLev gs l - indO rs l c - indB Js l) * G (u :: l)) ≤ 0 :=
        fun u hu => union_core c rs gs Js (fun l => G (u :: l)) h1' h2' hrest (hF2 u hu) (fun l => hG _)
      -- the phases in J
      have hJpart : ∀ u ∈ r.Φ.filter (fun u => u ∈ J), K u ≤ 0 := by
        intro u hu
        rw [Finset.mem_filter] at hu
        apply Ex_nonpos
        intro l _
        simp only [prodLev, indO_cons, indB_cons, if_pos hu.2]
        have hl : lev g u ≤ 1 := by unfold lev; split_ifs; exact hr.t1; exact hr.b1
        have hl0 : 0 ≤ lev g u := by unfold lev; split_ifs; exact hr.t0; exact hr.b0
        have hm : 0 ≤ (if r.hit u c = false then (1:ℝ) else 0) := by split_ifs <;> norm_num
        have h3 : lev g u * prodLev gs l ≤ 1 := by nlinarith [(hP l).1, (hP l).2]
        have h4 : 0 ≤ (if r.hit u c = false then (1:ℝ) else 0) * indO rs l c := mul_nonneg hm (hO l).1
        have h5 := hG (u :: l)
        nlinarith
      -- the phases in T off J
      have hTpart : ∀ u ∈ (r.Φ.filter (fun u => u ∉ J)).filter (fun u => u ∈ g.T), K u ≤ 0 := by
        intro u hu
        simp only [Finset.mem_filter] at hu
        have hmiss := hr.offJ u hu.1.1 hu.2 hu.1.2
        calc K u ≤ Ex rs (fun l => (prodLev gs l - indO rs l c - indB Js l) * G (u :: l)) := by
              apply Ex_mono
              intro l _
              simp only [prodLev, indO_cons, indB_cons, if_neg hu.1.2, hmiss, if_true, one_mul]
              have hl : lev g u = g.t := by unfold lev; rw [if_pos hu.2]
              rw [hl]
              have h5 := hG (u :: l)
              have h6 : 0 ≤ (1 - g.t) * prodLev gs l * G (u :: l) :=
                mul_nonneg (mul_nonneg (by linarith [hr.t1]) (hP l).1) h5
              nlinarith
          _ ≤ 0 := hIH u hu.1.1
      -- the phases off T
      have hFpart : ∑ u ∈ (r.Φ.filter (fun u => u ∉ J)).filter (fun u => u ∉ g.T), K u ≤ 0 := by
        set S := (r.Φ.filter (fun u => u ∉ J)).filter (fun u => u ∉ g.T) with hS
        have hSeq : S = r.Φ.filter (fun u => u ∉ g.T) := by
          rw [hS, Finset.filter_filter]
          apply Finset.filter_congr
          intro u _
          constructor
          · exact fun h => h.2
          · exact fun h => ⟨fun hj => h (hr.JT hj), h⟩
        rcases S.eq_empty_or_nonempty with hE | ⟨u0, hu0⟩
        · rw [hE, Finset.sum_empty]
        have hu0' : u0 ∈ r.Φ ∧ u0 ∉ g.T := by
          rw [hSeq, Finset.mem_filter] at hu0; exact hu0
        set G0 : List β → ℝ := fun l => G (u0 :: l) with hG0
        have hKu : ∀ u ∈ S, K u = Ex rs (fun l => (g.b * prodLev gs l
            - (if r.hit u c = false then (1:ℝ) else 0) * indO rs l c - indB Js l) * G0 l) := by
          intro u hu
          rw [hSeq, Finset.mem_filter] at hu
          apply Ex_congr
          intro l _
          have hnJ : u ∉ J := fun hj => hu.2 (hr.JT hj)
          simp only [prodLev, indO_cons, indB_cons, if_neg hnJ, hG0]
          have hl : lev g u = g.b := by unfold lev; rw [if_neg hu.2]
          rw [hl, hF1 l u u0 hu.1 hu0'.1 hu.2 hu0'.2]
        rw [Finset.sum_congr rfl hKu, ← Ex_sum]
        set n : ℝ := (S.card : ℝ) with hn
        set k : ℝ := ((S.filter (fun u => r.hit u c = false)).card : ℝ) with hk
        have hnk : g.b * n ≤ k := by
          have := hr.fresh
          rw [hn, hk, hSeq, Finset.filter_filter]
          exact this
        have hsum : ∀ l, ∑ u ∈ S, (g.b * prodLev gs l - (if r.hit u c = false then (1:ℝ) else 0)
            * indO rs l c - indB Js l) * G0 l
            = (n * g.b * prodLev gs l - k * indO rs l c - n * indB Js l) * G0 l := by
          intro l
          have hk' : ∑ u ∈ S, (if r.hit u c = false then (1:ℝ) else 0) = k := by
            rw [Finset.sum_boole, hk]
          rw [← Finset.sum_mul]
          congr 1
          rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib,
            ← Finset.sum_mul S (fun u => if r.hit u c = false then (1:ℝ) else 0), hk']
          simp only [Finset.sum_const, nsmul_eq_mul]
          rw [hn]
          ring
        calc Ex rs (fun l => ∑ u ∈ S, (g.b * prodLev gs l - (if r.hit u c = false then (1:ℝ) else 0)
              * indO rs l c - indB Js l) * G0 l)
            ≤ Ex rs (fun l => (n * g.b) * ((prodLev gs l - indO rs l c - indB Js l) * G0 l)) := by
              apply Ex_mono
              intro l _
              rw [hsum l]
              have h5 := hG (u0 :: l)
              have hn0 : 0 ≤ n := Nat.cast_nonneg _
              have hb0 := hr.b0
              have hb1 := hr.b1
              have hO0 := (hO l).1
              have hB0 := (hB l).1
              have e1 : k * indO rs l c ≥ g.b * n * indO rs l c := mul_le_mul_of_nonneg_right hnk hO0
              have e2 : n * indB Js l ≥ n * g.b * indB Js l := by
                have : 0 ≤ n * (1 - g.b) * indB Js l :=
                  mul_nonneg (mul_nonneg hn0 (by linarith)) hB0
                nlinarith
              have : (n * g.b * prodLev gs l - k * indO rs l c - n * indB Js l)
                  ≤ (n * g.b) * (prodLev gs l - indO rs l c - indB Js l) := by nlinarith
              calc (n * g.b * prodLev gs l - k * indO rs l c - n * indB Js l) * G0 l
                  ≤ (n * g.b) * (prodLev gs l - indO rs l c - indB Js l) * G0 l :=
                    mul_le_mul_of_nonneg_right this h5
                _ = (n * g.b) * ((prodLev gs l - indO rs l c - indB Js l) * G0 l) := by ring
          _ = (n * g.b) * Ex rs (fun l => (prodLev gs l - indO rs l c - indB Js l) * G0 l) := Ex_smul _ _ _
          _ ≤ 0 := by
              have := hIH u0 hu0'.1
              have hn0 : 0 ≤ n := Nat.cast_nonneg _
              nlinarith [mul_nonneg hn0 hr.b0]
      -- assemble
      simp only [Ex]
      apply div_nonpos_of_nonpos_of_nonneg _ (Nat.cast_nonneg _)
      have hsplit := (Finset.sum_filter_add_sum_filter_not r.Φ (fun u => u ∈ J) K).symm
      have hsplit2 := (Finset.sum_filter_add_sum_filter_not (r.Φ.filter (fun u => u ∉ J))
        (fun u => u ∈ g.T) K).symm
      have e : ∑ u ∈ r.Φ, Ex rs (fun l => (prodLev (g :: gs) (u :: l) - indO (r :: rs) (u :: l) c
          - indB (J :: Js) (u :: l)) * G (u :: l)) = ∑ u ∈ r.Φ, K u := rfl
      rw [e, hsplit, hsplit2]
      have a1 := Finset.sum_nonpos hJpart
      have a2 := Finset.sum_nonpos hTpart
      linarith

/-- The union bound in the form of means. -/
theorem union_bound (c : α) (rs : List (Row β α)) (gs : List (Lev β)) (Js : List (Finset β))
    (G : List β → ℝ) (h1 : rs.length = gs.length) (h2 : rs.length = Js.length) (hok : AllOK c rs gs Js)
    (hF : FreshInv rs gs G) (hG : ∀ l, 0 ≤ G l) :
    Ex rs (fun l => prodLev gs l * G l)
      ≤ Ex rs (fun l => indO rs l c * G l) + Ex rs (fun l => indB Js l * G l) := by
  have h := union_core c rs gs Js G h1 h2 hok hF hG
  have e : Ex rs (fun l => (prodLev gs l - indO rs l c - indB Js l) * G l)
      = Ex rs (fun l => prodLev gs l * G l) - Ex rs (fun l => indO rs l c * G l)
        - Ex rs (fun l => indB Js l * G l) := by
    rw [← Ex_sub, ← Ex_sub]
    apply Ex_congr
    intro l _
    ring
  linarith

/-- The alive indicator does not see which phase off `T` a row takes. -/
theorem freshInv_cover (E : Finset α) : ∀ (rs : List (Row β α)) (gs : List (Lev β)) (E' : Finset α),
    E' ⊆ E → TopOk E rs gs → FreshInv rs gs (fun l => if openSet rs l E' = ∅ then (1:ℝ) else 0)
  | [], _, _, _, _ => by simp [FreshInv]
  | _ :: _, [], _, _, _ => by simp [FreshInv]
  | r :: rs, g :: gs, E', hE, hT => by
      obtain ⟨hT1, hT2⟩ := hT
      refine ⟨?_, ?_⟩
      · intro l u u' hu hu' huT hu'T
        simp only [openSet_cons]
        have h1 : E'.filter (fun x => r.hit u x = false) = E' :=
          Finset.filter_true_of_mem (fun x hx => hT1 u hu huT x (hE hx))
        have h2 : E'.filter (fun x => r.hit u' x = false) = E' :=
          Finset.filter_true_of_mem (fun x hx => hT1 u' hu' hu'T x (hE hx))
        rw [h1, h2]
      · intro u _
        simp only [openSet_cons]
        exact freshInv_cover E rs gs _ (subset_trans (Finset.filter_subset _ _) hE) hT2

/-- The linking phases of a row: on `c` and on a column of `E`. -/
def jSet (E : Finset α) (c : α) (r : Row β α) : Finset β :=
  r.Φ.filter (fun u => (∃ x ∈ E, r.hit u x = true) ∧ r.hit u c = true)

/-- The chain levels of K20 satisfy the row hypotheses, for a row with at most two phases on `c`, and an old
row whose phases on `c` all strike `E`. -/
theorem rowOK_chain (r : Row β α) (E : Finset α) (c : α) (o : Bool)
    (hcard : (r.Φ.filter (fun u => r.hit u c = true)).card ≤ 2) (hp : 2 ≤ r.Φ.card)
    (hold : o = true → ∀ u ∈ r.Φ, r.hit u c = true → ∃ x ∈ E, r.hit u x = true) :
    RowOK r (chainLev r E o 2) (jSet E c r) c := by
  set T := r.Φ.filter (fun u => ∃ x ∈ E, r.hit u x = true) with hT
  have hTd : (chainLev r E o 2).T = T := chainLev_T r E o 2
  have hp' : (2:ℝ) ≤ r.Φ.card := by exact_mod_cast hp
  have hmT : (T.card : ℝ) ≤ r.Φ.card := by exact_mod_cast Finset.card_filter_le _ _
  set F := r.Φ.filter (fun u => u ∉ T) with hF
  have hnm : (F.card : ℝ) + T.card = r.Φ.card := by
    have h := Finset.card_filter_add_card_filter_not (s := r.Φ) (fun u => u ∈ T)
    have e : r.Φ.filter (fun u => u ∈ T) = T := by
      ext u; simp only [Finset.mem_filter, hT]; tauto
    rw [e] at h
    have : F.card + T.card = r.Φ.card := by rw [hF]; omega
    exact_mod_cast this
  have hfresh_eq : r.Φ.filter (fun u => u ∉ (chainLev r E o 2).T ∧ r.hit u c = false)
      = F.filter (fun u => r.hit u c = false) := by
    rw [hTd, hF, Finset.filter_filter]
  have hFT : r.Φ.filter (fun u => u ∉ (chainLev r E o 2).T) = F := by rw [hTd]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · unfold chainLev; cases o
    · exact le_max_left _ _
    · simp only [if_true]
      have : (2:ℝ) / r.Φ.card ≤ 1 := by rw [div_le_one (by linarith)]; exact hp'
      linarith
  · unfold chainLev; cases o
    · simp only [Bool.false_eq_true, if_false]
      apply max_le (by norm_num)
      have : 0 ≤ (2:ℝ) / ((r.Φ.card : ℝ) - T.card) := div_nonneg (by norm_num) (by linarith)
      rw [hT] at this
      linarith
    · simp only [if_true]
      have : 0 ≤ (2:ℝ) / r.Φ.card := div_nonneg (by norm_num) (by linarith)
      linarith
  · unfold chainLev; cases o
    · simp
    · simp only [if_true]
      have : (2:ℝ) / r.Φ.card ≤ 1 := by rw [div_le_one (by linarith)]; exact hp'
      linarith
  · unfold chainLev; cases o
    · simp
    · simp only [if_true]
      have : 0 ≤ (2:ℝ) / r.Φ.card := div_nonneg (by norm_num) (by linarith)
      linarith
  · rw [hTd]
    intro u hu
    simp only [jSet, Finset.mem_filter] at hu
    simp only [hT, Finset.mem_filter]
    exact ⟨hu.1, hu.2.1⟩
  · intro u hu huT hJ
    rw [hTd] at huT
    simp only [hT, Finset.mem_filter] at huT
    simp only [jSet, Finset.mem_filter, not_and] at hJ
    cases h : r.hit u c
    · rfl
    · exact absurd h (hJ hu huT.2)
  · rw [hFT, hfresh_eq]
    -- the fresh phases that strike c are at most 2
    have hsplit := Finset.card_filter_add_card_filter_not (s := F) (fun u => r.hit u c = false)
    have hhit : (F.filter (fun u => ¬ r.hit u c = false)).card ≤ 2 := by
      refine le_trans (Finset.card_le_card ?_) hcard
      intro u hu
      simp only [hF, Finset.mem_filter] at hu ⊢
      refine ⟨hu.1.1, ?_⟩
      cases h : r.hit u c
      · exact absurd h hu.2
      · rfl
    have hk : (F.card : ℝ) ≤ (F.filter (fun u => r.hit u c = false)).card + 2 := by
      have : F.card ≤ (F.filter (fun u => r.hit u c = false)).card + 2 := by omega
      exact_mod_cast this
    have hk0 : (0:ℝ) ≤ (F.filter (fun u => r.hit u c = false)).card := Nat.cast_nonneg _
    unfold chainLev
    cases o
    · simp only [Bool.false_eq_true, if_false]
      rw [← hT]
      have hn : (r.Φ.card : ℝ) - T.card = F.card := by linarith
      rw [hn]
      rcases Nat.eq_zero_or_pos F.card with h0 | hpos
      · rw [h0]; simp
      · have hpos' : (0:ℝ) < F.card := by exact_mod_cast hpos
        rcases le_total (1 - 2 / (F.card : ℝ)) 0 with hle | hge
        · rw [max_eq_left hle]; simp [hk0]
        · rw [max_eq_right hge]
          have : (1 - 2 / (F.card : ℝ)) * F.card = F.card - 2 := by field_simp
          rw [this]; linarith
    · simp only [if_true]
      have hall : F.filter (fun u => r.hit u c = false) = F := by
        apply Finset.filter_true_of_mem
        intro u hu
        simp only [hF, Finset.mem_filter, hT] at hu
        cases h : r.hit u c
        · rfl
        · exfalso
          obtain ⟨x, hx, hxh⟩ := hold rfl u hu.1 h
          exact hu.2 ⟨hu.1, x, hx, hxh⟩
      rw [hall]
      have : 0 ≤ (2:ℝ) / r.Φ.card := div_nonneg (by norm_num) (by linarith)
      have hF0 : (0:ℝ) ≤ F.card := Nat.cast_nonneg _
      nlinarith

end general

/-! ## The twin rows -/

/-- Old rows have their phases on `c` striking `E`. -/
def OldOK (E : Finset ℤ) (c : ℤ) : List (Row ℕ ℤ) → List Bool → Prop
  | r :: rs, o :: os =>
      (o = true → ∀ u ∈ r.Φ, r.hit u c = true → ∃ x ∈ E, r.hit u x = true) ∧ OldOK E c rs os
  | _, _ => True

theorem allOK_twin (E : Finset ℤ) (c : ℤ) : ∀ (high : List ℕ) (os : List Bool),
    (∀ p ∈ high, p.Prime ∧ 5 ≤ p) → os.length = high.length → OldOK E c (high.map twinRow) os →
    AllOK c (high.map twinRow) (chainLevs E 2 (high.map twinRow) os) ((high.map twinRow).map (jSet E c))
  | [], _, _, _, _ => by simp [AllOK]
  | _ :: _, [], _, h, _ => by simp at h
  | p :: high, o :: os, hpr, hlen, hold => by
      obtain ⟨h1, h2⟩ := hold
      have hp := hpr p List.mem_cons_self
      simp only [List.map_cons, chainLevs, AllOK]
      refine ⟨?_, allOK_twin E c high os (fun p' h' => hpr p' (List.mem_cons_of_mem _ h'))
        (by simpa using hlen) h2⟩
      apply rowOK_chain (twinRow p) E c o _ _ h1
      · exact le_of_eq (twin_hit_card p hp.1 hp.2 c)
      · simp only [twinRow, Finset.card_range]; omega

/-- Two teeth, the loss at a linked column: `E[∏ lev · 1_alive] ≤ E[1_open(c) · 1_alive] + E[1_B · 1_alive]`,
that is `1 - μ ≤ (1 - μ^U) + β` after division by the share of the alive tuples. -/
theorem union_twin (high : List ℕ) (hpr : ∀ p ∈ high, p.Prime ∧ 5 ≤ p) (E : Finset ℤ) (c : ℤ)
    (os : List Bool) (hlen : os.length = high.length) (hold : OldOK E c (high.map twinRow) os) :
    Ex (high.map twinRow) (fun l => prodLev (chainLevs E 2 (high.map twinRow) os) l
        * (if openSet (high.map twinRow) l E = ∅ then 1 else 0))
      ≤ Ex (high.map twinRow) (fun l => indO (high.map twinRow) l c
          * (if openSet (high.map twinRow) l E = ∅ then 1 else 0))
        + Ex (high.map twinRow) (fun l => indB ((high.map twinRow).map (jSet E c)) l
          * (if openSet (high.map twinRow) l E = ∅ then 1 else 0)) := by
  apply union_bound
  · exact chainLevs_length E 2 _ os (by simpa using hlen)
  · simp
  · exact allOK_twin E c high os hpr hlen hold
  · exact freshInv_cover E _ _ E (le_refl _) (TopOk_chain E 2 _ os)
  · intro l; split_ifs <;> norm_num

/-! ## The death column: one-row moves -/

section moves

variable {β α : Type} [DecidableEq α]

/-- A phase vector with each phase among its row's phases. -/
def Valid : List (Row β α) → List β → Prop
  | [], [] => True
  | r :: rs, u :: l => u ∈ r.Φ ∧ Valid rs l
  | _, _ => False

theorem valid_set : ∀ (rs : List (Row β α)) (l : List β) (i : ℕ) (r : Row β α) (u' : β),
    Valid rs l → rs[i]? = some r → u' ∈ r.Φ → Valid rs (l.set i u')
  | [], [], _, _, _, _, h, _ => by simp at h
  | r0 :: rs, u :: l, 0, r, u', hv, hr, hu' => by
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hr
      subst hr
      exact ⟨hu', hv.2⟩
  | r0 :: rs, u :: l, i + 1, r, u', hv, hr, hu' => by
      simp only [List.getElem?_cons_succ] at hr
      exact ⟨hv.1, valid_set rs l i r u' hv.2 hr hu'⟩
  | [], _ :: _, _, _, _, hv, _, _ => by simp [Valid] at hv
  | _ :: _, [], _, _, _, hv, _, _ => by simp [Valid] at hv

theorem opn_set_hit : ∀ (rs : List (Row β α)) (l : List β) (i : ℕ) (r : Row β α) (u' : β) (x : α),
    rs[i]? = some r → i < l.length → r.hit u' x = true → opn rs (l.set i u') x = false
  | [], _, _, _, _, _, hr, _, _ => by simp at hr
  | _ :: _, [], _, _, _, _, _, hi, _ => by simp at hi
  | r0 :: rs, u :: l, 0, r, u', x, hr, _, hh => by
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hr
      subst hr
      simp [opn, hh]
  | r0 :: rs, u :: l, i + 1, r, u', x, hr, hi, hh => by
      simp only [List.getElem?_cons_succ] at hr
      simp only [List.set_cons_succ, opn]
      rw [opn_set_hit rs l i r u' x hr (by simpa using hi) hh]
      simp

theorem opn_set_pin : ∀ (rs : List (Row β α)) (l : List β) (i : ℕ) (r : Row β α) (u u' : β) (x : α),
    rs[i]? = some r → l[i]? = some u → opn rs (l.set i u') x = true → opn rs l x = false →
    r.hit u x = true ∧ r.hit u' x = false
  | [], _, _, _, _, _, _, hr, _, _, _ => by simp at hr
  | _ :: _, [], _, _, _, _, _, _, hu, _, _ => by simp at hu
  | r0 :: rs, u0 :: l, 0, r, u, u', x, hr, hu, h1, h2 => by
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hr hu
      subst hr; subst hu
      simp only [List.set_cons_zero, opn, Bool.and_eq_true, Bool.not_eq_true'] at h1
      simp only [opn, h1.2, Bool.and_true, Bool.not_eq_false'] at h2
      exact ⟨h2, h1.1⟩
  | r0 :: rs, u0 :: l, i + 1, r, u, u', x, hr, hu, h1, h2 => by
      simp only [List.getElem?_cons_succ] at hr hu
      simp only [List.set_cons_succ, opn, Bool.and_eq_true, Bool.not_eq_true'] at h1
      simp only [opn, h1.1, Bool.not_false, Bool.true_and] at h2
      exact opn_set_pin rs l i r u u' x hr hu h1.2 h2

/-- The death column: if every alive tuple leaves `c` open, moving one row of an alive tuple onto a phase on
`c` opens a column `x` of `E` that this row alone struck, and the new phase misses `x`. -/
theorem death_move (rs : List (Row β α)) (E : Finset α) (c : α)
    (hdead : ∀ l, Valid rs l → openSet rs l E = ∅ → opn rs l c = true)
    (l : List β) (hv : Valid rs l) (halive : openSet rs l E = ∅)
    (i : ℕ) (r : Row β α) (u u' : β) (hr : rs[i]? = some r) (hu : l[i]? = some u) (hu' : u' ∈ r.Φ)
    (hc : r.hit u' c = true) :
    ∃ x ∈ E, r.hit u x = true ∧ r.hit u' x = false ∧ opn rs (l.set i u') x = true := by
  have hi : i < l.length := by
    by_contra h
    rw [List.getElem?_eq_none (by omega)] at hu
    simp at hu
  have hstruck : ∀ x ∈ E, opn rs l x = false := by
    intro x hx
    have : x ∉ openSet rs l E := by rw [halive]; simp
    simp only [openSet, Finset.mem_filter, not_and] at this
    cases h : opn rs l x
    · rfl
    · exact absurd h (this hx)
  by_contra hno
  push Not at hno
  have hdead' : openSet rs (l.set i u') E = ∅ := by
    apply Finset.filter_eq_empty_iff.mpr
    intro x hx hopen
    have hp := opn_set_pin rs l i r u u' x hr hu hopen (hstruck x hx)
    exact hno x hx hp.1 hp.2 hopen
  have := hdead (l.set i u') (valid_set rs l i r u' hv hr hu') hdead'
  rw [opn_set_hit rs l i r u' c hr hi hc] at this
  exact Bool.false_ne_true this

/-- Conversely, an alive tuple that strikes `c` is its own one-row move onto `c`. -/
theorem strike_has_row : ∀ (rs : List (Row β α)) (l : List β) (c : α), opn rs l c = false →
    ∃ (i : ℕ) (r : Row β α) (u : β), rs[i]? = some r ∧ l[i]? = some u ∧ r.hit u c = true
  | [], _, _, h => by simp [opn] at h
  | _ :: _, [], _, h => by simp [opn] at h
  | r :: rs, u :: l, c, h => by
      cases hh : r.hit u c
      · have h' : opn rs l c = false := by simpa [opn, hh] using h
        obtain ⟨i, r', u', h1, h2, h3⟩ := strike_has_row rs l c h'
        exact ⟨i + 1, r', u', by simpa using h1, by simpa using h2, h3⟩
      · exact ⟨0, r, u, by simp, by simp, hh⟩

end moves

/-! ## Two teeth: a phase is fixed by one column in each of its classes -/

theorem twin_rigid (p : ℕ) (hp : p.Prime) (h5 : 5 ≤ p) (f f' : ℕ) (x y : ℤ)
    (hx : (p : ℤ) ∣ 6 * ((f : ℤ) + x) - 1) (hy : (p : ℤ) ∣ 6 * ((f : ℤ) + y) + 1)
    (hx' : (twinRow p).hit f' x = true) (hy' : (twinRow p).hit f' y = true) : (p : ℤ) ∣ (f' : ℤ) - f := by
  have : Fact p.Prime := ⟨hp⟩
  have h6 := six_ne_zero p hp h5
  have h4 : (4 : ZMod p) ≠ 0 := by
    intro h
    have h' : ((4 : ℕ) : ZMod p) = 0 := by exact_mod_cast h
    rw [ZMod.natCast_eq_zero_iff] at h'
    have := Nat.le_of_dvd (by norm_num) h'
    omega
  simp only [twinRow, decide_eq_true_eq] at hx' hy'
  rw [← ZMod.intCast_zmod_eq_zero_iff_dvd] at hx hy ⊢
  push_cast at hx hy ⊢
  have key : (6 : ZMod p) * ((f' : ZMod p) - f) = 0 := by
    rcases hx' with h1 | h1 <;> rcases hy' with h2 | h2 <;>
      rw [← ZMod.intCast_zmod_eq_zero_iff_dvd] at h1 h2 <;> push_cast at h1 h2
    · linear_combination h1 - hx
    · linear_combination h1 - hx
    · exfalso
      apply h4
      linear_combination hy - h2 + h1 - hx
    · linear_combination h2 - hy
  rcases mul_eq_zero.mp key with h | h
  · exact absurd h h6
  · exact h

theorem twin_neighbour_minus (p : ℕ) (hp : p.Prime) (h5 : 5 ≤ p) (f f' : ℕ) (x : ℤ)
    (hx : (p : ℤ) ∣ 6 * ((f : ℤ) + x) - 1) (hx' : (twinRow p).hit f' x = true)
    (hne : ¬ (p : ℤ) ∣ (f' : ℤ) - f) : (p : ℤ) ∣ 6 * ((f' : ℤ) - f) + 2 := by
  have : Fact p.Prime := ⟨hp⟩
  have h6 := six_ne_zero p hp h5
  simp only [twinRow, decide_eq_true_eq] at hx'
  rw [← ZMod.intCast_zmod_eq_zero_iff_dvd] at hx hne ⊢
  push_cast at hx hne ⊢
  rcases hx' with h1 | h1 <;> rw [← ZMod.intCast_zmod_eq_zero_iff_dvd] at h1 <;> push_cast at h1
  · exfalso
    have : (6 : ZMod p) * ((f' : ZMod p) - f) = 0 := by linear_combination h1 - hx
    rcases mul_eq_zero.mp this with h | h
    · exact h6 h
    · exact hne h
  · linear_combination h1 - hx

theorem twin_neighbour_plus (p : ℕ) (hp : p.Prime) (h5 : 5 ≤ p) (f f' : ℕ) (y : ℤ)
    (hy : (p : ℤ) ∣ 6 * ((f : ℤ) + y) + 1) (hy' : (twinRow p).hit f' y = true)
    (hne : ¬ (p : ℤ) ∣ (f' : ℤ) - f) : (p : ℤ) ∣ 6 * ((f' : ℤ) - f) - 2 := by
  have : Fact p.Prime := ⟨hp⟩
  have h6 := six_ne_zero p hp h5
  simp only [twinRow, decide_eq_true_eq] at hy'
  rw [← ZMod.intCast_zmod_eq_zero_iff_dvd] at hy hne ⊢
  push_cast at hy hne ⊢
  rcases hy' with h1 | h1 <;> rw [← ZMod.intCast_zmod_eq_zero_iff_dvd] at h1 <;> push_cast at h1
  · linear_combination h1 - hy
  · exfalso
    have : (6 : ZMod p) * ((f' : ZMod p) - f) = 0 := by linear_combination h1 - hy
    rcases mul_eq_zero.mp this with h | h
    · exact h6 h
    · exact hne h

end LineS
