import LineSK19Compose

/-!
# Line S, K20: the column chain of a class and `R_i + U_i ≤ 0`

The free rows `rs` of a class, the earlier fixed columns `E` (`c_1 .. c_(i-1)`), the next fixed column
`c_i`.  The tuples alive are those with every column of `E` struck (`openSet rs l E = ∅`); their share is
`c rs E`.  The chain of session 59 replaces, row by row, the miss `1 - k/p` of the column `c_i` (`k` phases
on a column: 2 in two teeth) by:

* a row that struck an earlier column (its phase is in `T`, the phases on a column of `E`), with the class
  of `c_i` new: the miss 1 (the row is used up);
* a row that struck no earlier column, with the class of `c_i` new: the raised share,
  miss `max 0 (1 - k/(p - m))`, `m = |T|`;
* a row with the class of `c_i` old: the miss `1 - k/p`.

`μ^U_i` is the mean of the product of these misses over the tuples alive; `R_i + U_i ≤ 0` is `μ^U_i ≥ δ`,
`δ = ∏ (1 - k/p)`.

* `harris`: a product of level functions (each row: the value `t` on its phases in `T`, `b ≤ t` on the
  others, `0 ≤ b`) against a function `G` that does not decrease when one row moves from a phase outside
  `T` to a phase in `T`: `E[∏ g] E[G] ≤ E[∏ g · G]`.  One row at a time: the induction on the other rows,
  then Chebyshev's sum inequality on the row (`MonovaryOn.sum_mul_sum_le_card_mul_sum`).
* `monP_cover`: the indicator of the tuples alive is such a `G` (a phase outside `T` strikes no column of
  `E`, so moving the row onto `T` can only strike more).
* `Elev_chain_ge`: on each row the mean of the chain miss over all its phases is at least `1 - k/p`
  (equality when `p - m ≥ k`: `m · 1 + (p - m)(1 - k/(p - m)) = p - k`).
* `chain_ge`, `muU_ge`: `∏ (1 - k/p) · c rs E ≤ E[∏ g · 1_alive]`, so `μ^U_i ≥ δ` when a tuple is alive.
* `muU_twin`: two teeth, `δ = dTw high`: `R_i + U_i ≤ 0` at every column of every class, with no
  hypothesis on the rows beyond `p ≥ 2` (primality is not used) and none on the class or the column.

Prior art: the Harris inequality (1960) on a product of independent coordinates, here with a two-level
order on each row; Chebyshev's sum inequality.
-/

open Finset

namespace LineS

section general

variable {β α : Type} [DecidableEq β] [DecidableEq α]

/-- A level function on one row: `t` on `T`, `b` off `T`. -/
structure Lev (β : Type) where
  T : Finset β
  t : ℝ
  b : ℝ

def lev (g : Lev β) (u : β) : ℝ := if u ∈ g.T then g.t else g.b

def prodLev : List (Lev β) → List β → ℝ
  | [], _ => 1
  | _ :: _, [] => 1
  | g :: gs, u :: l => lev g u * prodLev gs l

noncomputable def Elev (r : Row β α) (g : Lev β) : ℝ := (∑ u ∈ r.Φ, lev g u) / r.Φ.card

noncomputable def Elist : List (Row β α) → List (Lev β) → ℝ
  | [], _ => 1
  | _ :: _, [] => 1
  | r :: rs, g :: gs => Elev r g * Elist rs gs

/-- `G` does not decrease when one row moves from a phase off `T` to a phase on `T`. -/
def MonP : List (Row β α) → List (Lev β) → (List β → ℝ) → Prop
  | [], _, _ => True
  | _ :: _, [], _ => True
  | r :: rs, g :: gs, G =>
      (∀ l u u', u ∈ r.Φ → u' ∈ r.Φ → u ∈ g.T → u' ∉ g.T → G (u' :: l) ≤ G (u :: l)) ∧
      ∀ u ∈ r.Φ, MonP rs gs (fun l => G (u :: l))

theorem lev_nonneg (g : Lev β) (hg : 0 ≤ g.b ∧ g.b ≤ g.t) (u : β) : 0 ≤ lev g u := by
  unfold lev
  split_ifs <;> linarith [hg.1, hg.2]

theorem Elist_nonneg : ∀ (rs : List (Row β α)) (gs : List (Lev β)),
    (∀ g ∈ gs, 0 ≤ g.b ∧ g.b ≤ g.t) → 0 ≤ Elist rs gs
  | [], _, _ => by simp [Elist]
  | _ :: _, [], _ => by simp [Elist]
  | r :: rs, g :: gs, hg => by
      simp only [Elist, Elev]
      apply mul_nonneg
      · apply div_nonneg _ (Nat.cast_nonneg _)
        exact Finset.sum_nonneg (fun u _ => lev_nonneg g (hg g List.mem_cons_self) u)
      · exact Elist_nonneg rs gs (fun g' h' => hg g' (List.mem_cons_of_mem _ h'))

/-- The Harris step, row by row. -/
theorem harris : ∀ (rs : List (Row β α)) (gs : List (Lev β)) (G : List β → ℝ),
    rs.length = gs.length → (∀ g ∈ gs, 0 ≤ g.b ∧ g.b ≤ g.t) → MonP rs gs G →
    Elist rs gs * Ex rs G ≤ Ex rs (fun l => prodLev gs l * G l)
  | [], [], G, _, _, _ => by simp [Elist, Ex, prodLev]
  | [], _ :: _, _, h, _, _ => by simp at h
  | _ :: _, [], _, h, _, _ => by simp at h
  | r :: rs, g :: gs, G, hlen, hg, hM => by
      obtain ⟨hM1, hM2⟩ := hM
      have hlen' : rs.length = gs.length := by simpa using hlen
      have hg' : ∀ g' ∈ gs, 0 ≤ g'.b ∧ g'.b ≤ g'.t := fun g' h' => hg g' (List.mem_cons_of_mem _ h')
      have hgb := hg g List.mem_cons_self
      have hP := Elist_nonneg rs gs hg'
      have hlev0 := lev_nonneg g hgb
      set K : β → ℝ := fun u => Ex rs (fun l => G (u :: l)) with hK
      have hIH : ∀ u ∈ r.Φ, Elist rs gs * K u ≤ Ex rs (fun l => prodLev gs l * G (u :: l)) :=
        fun u hu => harris rs gs (fun l => G (u :: l)) hlen' hg' (hM2 u hu)
      have hR : Ex (r :: rs) (fun l => prodLev (g :: gs) l * G l)
          = (∑ u ∈ r.Φ, lev g u * Ex rs (fun l => prodLev gs l * G (u :: l))) / r.Φ.card := by
        simp only [Ex]
        congr 1
        apply Finset.sum_congr rfl
        intro u _
        rw [← Ex_smul]
        apply Ex_congr
        intro l _
        simp only [prodLev]
        ring
      have hL : Elist (r :: rs) (g :: gs) * Ex (r :: rs) G
          = Elist rs gs * ((∑ u ∈ r.Φ, lev g u) * (∑ u ∈ r.Φ, K u)) / ((r.Φ.card : ℝ) * r.Φ.card) := by
        simp only [Elist, Elev, Ex, hK]
        ring
      have hmon : MonovaryOn K (lev g) (r.Φ : Set β) := by
        intro i hi j hj hij
        unfold lev at hij
        by_cases hiT : i ∈ g.T <;> by_cases hjT : j ∈ g.T <;> simp only [hiT, hjT, if_true, if_false] at hij
        · linarith
        · linarith [hgb.2]
        · exact Ex_mono rs _ _ (fun l _ => hM1 l j i hj hi hjT hiT)
        · linarith
      have hcheb := hmon.sum_mul_sum_le_card_mul_sum
      rcases Nat.eq_zero_or_pos r.Φ.card with hn | hn
      · have hΦ : r.Φ = ∅ := Finset.card_eq_zero.mp hn
        rw [hL, hR, hΦ]
        simp
      have hn' : (0:ℝ) < r.Φ.card := by exact_mod_cast hn
      have e1 : ∑ u ∈ r.Φ, lev g u * (Elist rs gs * K u) = Elist rs gs * ∑ u ∈ r.Φ, K u * lev g u := by
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro u _
        ring
      calc Elist (r :: rs) (g :: gs) * Ex (r :: rs) G
          = Elist rs gs * ((∑ u ∈ r.Φ, lev g u) * (∑ u ∈ r.Φ, K u)) / ((r.Φ.card : ℝ) * r.Φ.card) := hL
        _ ≤ Elist rs gs * ((r.Φ.card : ℝ) * ∑ u ∈ r.Φ, K u * lev g u) / ((r.Φ.card : ℝ) * r.Φ.card) := by
            apply div_le_div_of_nonneg_right _ (by positivity)
            apply mul_le_mul_of_nonneg_left _ hP
            linarith [hcheb]
        _ = (∑ u ∈ r.Φ, lev g u * (Elist rs gs * K u)) / r.Φ.card := by
            rw [e1]
            field_simp
        _ ≤ (∑ u ∈ r.Φ, lev g u * Ex rs (fun l => prodLev gs l * G (u :: l))) / r.Φ.card := by
            apply div_le_div_of_nonneg_right _ hn'.le
            exact Finset.sum_le_sum (fun u hu => mul_le_mul_of_nonneg_left (hIH u hu) (hlev0 u))
        _ = Ex (r :: rs) (fun l => prodLev (g :: gs) l * G l) := hR.symm

/-- A phase off `T` strikes no column of `E`. -/
def TopOk (E : Finset α) : List (Row β α) → List (Lev β) → Prop
  | [], _ => True
  | _ :: _, [] => True
  | r :: rs, g :: gs => (∀ u ∈ r.Φ, u ∉ g.T → ∀ x ∈ E, r.hit u x = false) ∧ TopOk E rs gs

/-- The tuples alive (every column of `E' ⊆ E` struck) form a monotone `G`. -/
theorem monP_cover (E : Finset α) : ∀ (rs : List (Row β α)) (gs : List (Lev β)) (E' : Finset α), E' ⊆ E →
    TopOk E rs gs → MonP rs gs (fun l => if openSet rs l E' = ∅ then (1:ℝ) else 0)
  | [], _, _, _, _ => by simp [MonP]
  | _ :: _, [], _, _, _ => by simp [MonP]
  | r :: rs, g :: gs, E', hE, hT => by
      obtain ⟨hT1, hT2⟩ := hT
      refine ⟨?_, ?_⟩
      · intro l u u' _ hu' _ hu'T
        simp only [openSet_cons]
        have hfilt : E'.filter (fun x => r.hit u' x = false) = E' := by
          apply Finset.filter_true_of_mem
          intro x hx
          exact hT1 u' hu' hu'T x (hE hx)
        rw [hfilt]
        by_cases h0 : openSet rs l E' = ∅
        · have h1 : openSet rs l (E'.filter (fun x => r.hit u x = false)) = ∅ := by
            apply Finset.subset_empty.mp
            rw [← h0]
            unfold openSet
            exact Finset.filter_subset_filter _ (Finset.filter_subset _ _)
          rw [if_pos h0, if_pos h1]
        · rw [if_neg h0]
          split_ifs <;> norm_num
      · intro u _
        simp only [openSet_cons]
        exact monP_cover E rs gs _ (subset_trans (Finset.filter_subset _ _) hE) hT2

/-- The chain miss of one row at the next column: `old` the class of `c_i` among the classes of `E`. -/
noncomputable def chainLev (r : Row β α) (E : Finset α) (old : Bool) (k : ℝ) : Lev β :=
  if old then ⟨r.Φ.filter (fun u => ∃ x ∈ E, r.hit u x = true), 1 - k / r.Φ.card, 1 - k / r.Φ.card⟩
  else ⟨r.Φ.filter (fun u => ∃ x ∈ E, r.hit u x = true), 1,
    max 0 (1 - k / ((r.Φ.card : ℝ) - (r.Φ.filter (fun u => ∃ x ∈ E, r.hit u x = true)).card))⟩

noncomputable def chainLevs (E : Finset α) (k : ℝ) : List (Row β α) → List Bool → List (Lev β)
  | [], _ => []
  | _ :: _, [] => []
  | r :: rs, o :: os => chainLev r E o k :: chainLevs E k rs os

theorem chainLev_T (r : Row β α) (E : Finset α) (o : Bool) (k : ℝ) :
    (chainLev r E o k).T = r.Φ.filter (fun u => ∃ x ∈ E, r.hit u x = true) := by
  unfold chainLev; cases o <;> rfl

theorem chainLev_ok (r : Row β α) (E : Finset α) (o : Bool) (k : ℝ) (hk : 0 ≤ k) (hkn : k ≤ r.Φ.card) :
    0 ≤ (chainLev r E o k).b ∧ (chainLev r E o k).b ≤ (chainLev r E o k).t := by
  unfold chainLev
  cases o
  · simp only [Bool.false_eq_true, if_false]
    refine ⟨le_max_left _ _, ?_⟩
    apply max_le (by norm_num)
    have hm : ((r.Φ.filter (fun u => ∃ x ∈ E, r.hit u x = true)).card : ℝ) ≤ r.Φ.card := by
      exact_mod_cast Finset.card_filter_le _ _
    have : 0 ≤ k / ((r.Φ.card : ℝ) - (r.Φ.filter (fun u => ∃ x ∈ E, r.hit u x = true)).card) :=
      div_nonneg hk (by linarith)
    linarith
  · simp only [if_true]
    refine ⟨?_, le_refl _⟩
    rcases Nat.eq_zero_or_pos r.Φ.card with h | h
    · rw [h]; simp
    · have : k / (r.Φ.card : ℝ) ≤ 1 := by
        rw [div_le_one (by exact_mod_cast h)]; exact hkn
      linarith

theorem TopOk_chain (E : Finset α) (k : ℝ) : ∀ (rs : List (Row β α)) (os : List Bool),
    TopOk E rs (chainLevs E k rs os)
  | [], _ => by simp [chainLevs, TopOk]
  | _ :: _, [] => by simp [chainLevs, TopOk]
  | r :: rs, o :: os => by
      refine ⟨?_, TopOk_chain E k rs os⟩
      intro u hu huT x hx
      rw [chainLev_T] at huT
      by_contra hc
      apply huT
      rw [Finset.mem_filter]
      exact ⟨hu, x, hx, by simpa using hc⟩

/-- On each row the mean chain miss over all its phases is at least `1 - k/p`. -/
theorem Elev_chain_ge (r : Row β α) (E : Finset α) (o : Bool) (k : ℝ) (hk : 0 ≤ k) (hn : 0 < r.Φ.card) :
    1 - k / r.Φ.card ≤ Elev r (chainLev r E o k) := by
  have hn' : (0:ℝ) < r.Φ.card := by exact_mod_cast hn
  set T := r.Φ.filter (fun u => ∃ x ∈ E, r.hit u x = true) with hT
  unfold Elev lev
  rw [Finset.sum_ite]
  have hfT : r.Φ.filter (fun u => u ∈ (chainLev r E o k).T) = T := by
    rw [chainLev_T]
    ext u
    simp only [Finset.mem_filter, hT]
    tauto
  have hcard := Finset.card_filter_add_card_filter_not (s := r.Φ)
    (fun u => u ∈ (chainLev r E o k).T)
  rw [hfT] at hcard ⊢
  simp only [Finset.sum_const, nsmul_eq_mul]
  set m := T.card
  set m' := (r.Φ.filter (fun u => ¬ u ∈ (chainLev r E o k).T)).card
  have hmm : (m : ℝ) + m' = r.Φ.card := by exact_mod_cast hcard
  rw [le_div_iff₀ hn']
  unfold chainLev
  cases o
  · simp only [Bool.false_eq_true, if_false]
    rw [← hT]
    have hb := le_max_right (0:ℝ) (1 - k / ((r.Φ.card : ℝ) - m))
    have hb0 := le_max_left (0:ℝ) (1 - k / ((r.Φ.card : ℝ) - m))
    set b := max 0 (1 - k / ((r.Φ.card : ℝ) - m))
    have hm' : (m' : ℝ) = r.Φ.card - m := by linarith
    rw [hm']
    rcases le_or_gt ((r.Φ.card : ℝ) - m) 0 with h | h
    · have : (r.Φ.card : ℝ) - m = 0 := le_antisymm h (by rw [← hm']; exact Nat.cast_nonneg _)
      rw [this]
      have : (m : ℝ) = r.Φ.card := by linarith
      rw [this, sub_mul, div_mul_cancel₀ _ hn'.ne']
      nlinarith
    · have h1 : ((r.Φ.card : ℝ) - m) * (1 - k / ((r.Φ.card : ℝ) - m)) = (r.Φ.card : ℝ) - m - k := by
        field_simp
      have h2 : ((r.Φ.card : ℝ) - m) * (1 - k / ((r.Φ.card : ℝ) - m)) ≤ ((r.Φ.card : ℝ) - m) * b :=
        mul_le_mul_of_nonneg_left hb h.le
      rw [sub_mul, div_mul_cancel₀ _ hn'.ne']
      nlinarith
  · simp only [if_true]
    rw [sub_mul, div_mul_cancel₀ _ hn'.ne']
    have : (m : ℝ) * (1 - k / r.Φ.card) + m' * (1 - k / r.Φ.card) = (m + m') * (1 - k / r.Φ.card) := by ring
    rw [this, hmm, mul_sub, mul_div_cancel₀ _ hn'.ne']
    linarith

theorem prod_le_Elist (E : Finset α) (k : ℝ) (hk : 0 ≤ k) : ∀ (rs : List (Row β α)) (os : List Bool),
    os.length = rs.length → (∀ r ∈ rs, 0 < r.Φ.card ∧ k ≤ r.Φ.card) →
    (rs.map (fun r => 1 - k / r.Φ.card)).prod ≤ Elist rs (chainLevs E k rs os)
  | [], _, _, _ => by simp [Elist]
  | _ :: _, [], h, _ => by simp at h
  | r :: rs, o :: os, hlen, hr => by
      have hr0 := hr r List.mem_cons_self
      have hrs : ∀ r' ∈ rs, 0 < r'.Φ.card ∧ k ≤ r'.Φ.card := fun r' h' => hr r' (List.mem_cons_of_mem _ h')
      simp only [List.map_cons, List.prod_cons, chainLevs, Elist]
      have ih := prod_le_Elist E k hk rs os (by simpa using hlen) hrs
      have h1 := Elev_chain_ge r E o k hk hr0.1
      have h0 : 0 ≤ 1 - k / (r.Φ.card : ℝ) := by
        have : k / (r.Φ.card : ℝ) ≤ 1 := by
          rw [div_le_one (by exact_mod_cast hr0.1)]; exact hr0.2
        linarith
      have hp0 : 0 ≤ (rs.map (fun r => 1 - k / (r.Φ.card : ℝ))).prod := by
        apply List.prod_nonneg
        intro x hx
        obtain ⟨r', hr', rfl⟩ := List.mem_map.mp hx
        have : k / (r'.Φ.card : ℝ) ≤ 1 := by
          rw [div_le_one (by exact_mod_cast (hrs r' hr').1)]; exact (hrs r' hr').2
        linarith
      exact mul_le_mul h1 ih hp0 (h0.trans h1)

theorem chainLevs_ok (E : Finset α) (k : ℝ) (hk : 0 ≤ k) : ∀ (rs : List (Row β α)) (os : List Bool),
    (∀ r ∈ rs, k ≤ r.Φ.card) → ∀ g ∈ chainLevs E k rs os, 0 ≤ g.b ∧ g.b ≤ g.t
  | [], _, _ => by simp [chainLevs]
  | _ :: _, [], _ => by simp [chainLevs]
  | r :: rs, o :: os, hr => by
      intro g hg
      simp only [chainLevs, List.mem_cons] at hg
      rcases hg with rfl | hg
      · exact chainLev_ok r E o k hk (hr r List.mem_cons_self)
      · exact chainLevs_ok E k hk rs os (fun r' h' => hr r' (List.mem_cons_of_mem _ h')) g hg

theorem chainLevs_length (E : Finset α) (k : ℝ) : ∀ (rs : List (Row β α)) (os : List Bool),
    os.length = rs.length → rs.length = (chainLevs E k rs os).length
  | [], _, _ => by simp [chainLevs]
  | _ :: _, [], h => by simp at h
  | r :: rs, o :: os, h => by
      simp only [chainLevs, List.length_cons]
      rw [chainLevs_length E k rs os (by simpa using h)]

/-- The column chain: `∏ (1 - k/p) · c rs E ≤ E[∏ chain misses · 1_alive]`. -/
theorem chain_ge (rs : List (Row β α)) (E : Finset α) (os : List Bool) (k : ℝ) (hk : 0 ≤ k)
    (hlen : os.length = rs.length) (hr : ∀ r ∈ rs, 0 < r.Φ.card ∧ k ≤ r.Φ.card) :
    (rs.map (fun r => 1 - k / r.Φ.card)).prod * c rs E
      ≤ Ex rs (fun l => prodLev (chainLevs E k rs os) l * (if openSet rs l E = ∅ then 1 else 0)) := by
  have hH := harris rs (chainLevs E k rs os) (fun l => if openSet rs l E = ∅ then (1:ℝ) else 0)
    (chainLevs_length E k rs os hlen) (chainLevs_ok E k hk rs os (fun r h => (hr r h).2))
    (monP_cover E rs _ E (le_refl _) (TopOk_chain E k rs os))
  have hE := prod_le_Elist E k hk rs os hlen hr
  exact le_trans (mul_le_mul_of_nonneg_right hE (c_nonneg rs E)) hH

/-- The conditional miss after the raised shares and the used-up rows. -/
noncomputable def muU (rs : List (Row β α)) (E : Finset α) (os : List Bool) (k : ℝ) : ℝ :=
  Ex rs (fun l => prodLev (chainLevs E k rs os) l * (if openSet rs l E = ∅ then 1 else 0)) / c rs E

theorem muU_ge (rs : List (Row β α)) (E : Finset α) (os : List Bool) (k : ℝ) (hk : 0 ≤ k)
    (hlen : os.length = rs.length) (hr : ∀ r ∈ rs, 0 < r.Φ.card ∧ k ≤ r.Φ.card) (hc : 0 < c rs E) :
    (rs.map (fun r => 1 - k / r.Φ.card)).prod ≤ muU rs E os k := by
  unfold muU
  rw [le_div_iff₀ hc]
  exact chain_ge rs E os k hk hlen hr

end general

/-- Two teeth: `R_i + U_i ≤ 0`, i.e. `μ^U_i ≥ δ = dTw high`, at every column of every class. -/
theorem muU_twin (high : List ℕ) (h2 : ∀ p ∈ high, 2 ≤ p) (E : Finset ℤ) (os : List Bool)
    (hlen : os.length = high.length) (hc : 0 < c (high.map twinRow) E) :
    dTw high ≤ muU (high.map twinRow) E os 2 := by
  have h := muU_ge (high.map twinRow) E os 2 (by norm_num) (by simpa using hlen) (by
    intro r hr
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hr
    simp only [twinRow, Finset.card_range]
    have := h2 p hp
    constructor
    · omega
    · exact_mod_cast this) hc
  have e : ((high.map twinRow).map (fun r => 1 - 2 / (r.Φ.card : ℝ))).prod = dTw high := by
    unfold dTw
    rw [List.map_map]
    congr 1
    apply List.map_congr_left
    intro p _
    simp [twinRow]
  rw [e] at h
  exact h

end LineS
