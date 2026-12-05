import LineSK4ThmFZ

/-!
# Line S, K5: the conditional step with shared phases (B6 of session 56)

Columns `H` (the earlier fixed columns `c_1 .. c_(i-1)`) and a column `ci`.  The history `F` is, for
each row `r`, the set `J r` of the columns of `H` that `r` strikes.

* `Ex_prodPh`: the rows are independent: the mean of a product of one factor per row is the product of
  the means.
* `step_joint`, `step_hist`: `P(ci open and F)` and `P(F)` are products over the rows.
* `step_conditional`: `P(ci open | F)` is the product over the rows of
  `#{phases with history J r that miss ci} / #{phases with history J r}`.
* `row_fixed`: one tooth, a row with `J r` not empty (a row of `R`): one phase has this history, and
  the row misses `ci` for certain or strikes it for certain.
* `row_free`: one tooth, a row with `J r = ∅`: `k` the number of classes of the row among the columns
  of `H`; `p - k` phases have this history, and of them `p - k - 1` miss `ci` when the class of `ci`
  is new and `p - k` when it is one of the `k`.  So the share of a strike on `ci` is `1/(p - k)` or `0`.

Prior art: independence of the residues of distinct moduli.
-/

open Finset

namespace LineS

variable {β α : Type} [DecidableEq α]

/-- One factor per row, at the row's phase. -/
def prodPh (g : Row β α → β → ℝ) : List (Row β α) → List β → ℝ
  | [], _ => 1
  | _ :: _, [] => 1
  | r :: rs, f :: l => g r f * prodPh g rs l

theorem Ex_prodPh (g : Row β α → β → ℝ) : ∀ (rs : List (Row β α)),
    Ex rs (prodPh g rs) = (rs.map (fun r => (∑ f ∈ r.Φ, g r f) / r.Φ.card)).prod
  | [] => by simp [Ex, prodPh]
  | r :: rs => by
      simp only [Ex, prodPh, List.map_cons, List.prod_cons]
      rw [Finset.sum_congr rfl (fun f _ => by rw [Ex_smul, Ex_prodPh g rs]), ← Finset.sum_mul]
      ring

/-- The history of the row `r` at the phase `f`: the columns of `H` it strikes. -/
def hist (r : Row β α) (H : Finset α) (f : β) : Finset α := H.filter (fun x => r.hit f x = true)

/-- The indicator of the history `J`. -/
noncomputable def histInd (H : Finset α) (J : Row β α → Finset α) (r : Row β α) (f : β) : ℝ :=
  if hist r H f = J r then 1 else 0

/-- The indicator of the history `J` and a miss of `ci`. -/
noncomputable def histMissInd (H : Finset α) (J : Row β α → Finset α) (ci : α) (r : Row β α) (f : β) : ℝ :=
  if hist r H f = J r ∧ r.hit f ci = false then 1 else 0

theorem open_mul_prodPh (H : Finset α) (J : Row β α → Finset α) (ci : α) :
    ∀ (rs : List (Row β α)) (l : List β), l.length = rs.length →
    (if opn rs l ci = true then (1 : ℝ) else 0) * prodPh (histInd H J) rs l
      = prodPh (histMissInd H J ci) rs l
  | [], [], _ => by simp [opn, prodPh]
  | r :: rs, f :: l, h => by
      simp only [opn, prodPh]
      rw [← open_mul_prodPh H J ci rs l (by simpa using h)]
      unfold histInd histMissInd
      by_cases h1 : hist r H f = J r <;> by_cases h2 : r.hit f ci = true <;> simp [h1, h2]
  | [], _ :: _, h => by simp at h
  | _ :: _, [], h => by simp at h

/-- `P(ci open and F)`. -/
theorem step_joint (H : Finset α) (J : Row β α → Finset α) (ci : α) (rs : List (Row β α)) :
    Ex rs (fun l => (if opn rs l ci = true then (1 : ℝ) else 0) * prodPh (histInd H J) rs l)
      = (rs.map (fun r => ((r.Φ.filter (fun f => hist r H f = J r ∧ r.hit f ci = false)).card : ℝ)
          / r.Φ.card)).prod := by
  rw [Ex_congr rs _ _ (fun l hl => open_mul_prodPh H J ci rs l hl), Ex_prodPh]
  congr 1
  apply List.map_congr_left
  intro r _
  unfold histMissInd
  rw [Finset.sum_boole]

/-- `P(F)`. -/
theorem step_hist (H : Finset α) (J : Row β α → Finset α) (rs : List (Row β α)) :
    Ex rs (prodPh (histInd H J) rs)
      = (rs.map (fun r => ((r.Φ.filter (fun f => hist r H f = J r)).card : ℝ) / r.Φ.card)).prod := by
  rw [Ex_prodPh]
  congr 1
  apply List.map_congr_left
  intro r _
  unfold histInd
  rw [Finset.sum_boole]

theorem list_prod_div (a b : Row β α → ℝ) : ∀ (rs : List (Row β α)),
    (rs.map a).prod / (rs.map b).prod = (rs.map (fun r => a r / b r)).prod
  | [] => by simp
  | r :: rs => by
      simp only [List.map_cons, List.prod_cons]
      rw [← list_prod_div a b rs, div_mul_div_comm]

/-- The conditional step: `P(ci open | F)` is the product over the rows of the share of the phases with
the history `J r` that miss `ci`. -/
theorem step_conditional (H : Finset α) (J : Row β α → Finset α) (ci : α) (rs : List (Row β α))
    (hg : Good rs) (hF : ∀ r ∈ rs, (r.Φ.filter (fun f => hist r H f = J r)).Nonempty) :
    Ex rs (fun l => (if opn rs l ci = true then (1 : ℝ) else 0) * prodPh (histInd H J) rs l)
        / Ex rs (prodPh (histInd H J) rs)
      = (rs.map (fun r => ((r.Φ.filter (fun f => hist r H f = J r ∧ r.hit f ci = false)).card : ℝ)
          / (r.Φ.filter (fun f => hist r H f = J r)).card)).prod := by
  rw [step_joint, step_hist, list_prod_div]
  congr 1
  apply List.map_congr_left
  intro r hr
  have hn : (r.Φ.card : ℝ) ≠ 0 := by exact_mod_cast (hg r hr).card_pos.ne'
  have hm : ((r.Φ.filter (fun f => hist r H f = J r)).card : ℝ) ≠ 0 := by
    exact_mod_cast (hF r hr).card_pos.ne'
  field_simp

/-! ## One tooth: the two kinds of rows -/

/-- The class of the column `x` for the row `p`: the one phase that strikes it. -/
def cls (p : ℕ) (x : ℤ) : ℕ := ((-x) % (p : ℤ)).toNat

theorem tooth_hit_iff (p : ℕ) (hp : 0 < p) (x : ℤ) (f : ℕ) (hf : f < p) :
    (toothRow p).hit f x = true ↔ f = cls p x := by
  have h := tooth_hit_card p hp x
  rw [Finset.card_eq_one] at h
  obtain ⟨a, ha⟩ := h
  have hcls : cls p x ∈ (range p).filter (fun f : ℕ => decide ((p : ℤ) ∣ (f : ℤ) + x) = true) := by
    have hp' : (0 : ℤ) < p := by exact_mod_cast hp
    have h0 : 0 ≤ (-x) % (p : ℤ) := Int.emod_nonneg _ hp'.ne'
    have h1 : (-x) % (p : ℤ) < p := Int.emod_lt_of_pos _ hp'
    have ht : ((cls p x : ℕ) : ℤ) = (-x) % p := Int.toNat_of_nonneg h0
    rw [Finset.mem_filter, Finset.mem_range, decide_eq_true_eq]
    refine ⟨by omega, ?_⟩
    rw [ht, Int.emod_def]
    exact ⟨-((-x) / p), by ring⟩
  rw [ha, Finset.mem_singleton] at hcls
  constructor
  · intro hfx
    have : f ∈ (range p).filter (fun f : ℕ => decide ((p : ℤ) ∣ (f : ℤ) + x) = true) := by
      rw [Finset.mem_filter, Finset.mem_range]; exact ⟨hf, hfx⟩
    rw [ha, Finset.mem_singleton] at this
    rw [this, hcls]
  · intro hfx
    have : cls p x ∈ ({a} : Finset ℕ) := by rw [hcls]; simp
    rw [← ha, Finset.mem_filter] at this
    rw [hfx]; exact this.2

/-- A row with a column of its own among `H` (a row of `R`): exactly one phase has this history, and
at it the row strikes `ci` or misses it, for certain. -/
theorem row_fixed (p : ℕ) (hp : 0 < p) (H : Finset ℤ) (J : Finset ℤ) (hJ : J.Nonempty) (f0 : ℕ)
    (hf0 : f0 < p) (h0 : hist (toothRow p) H f0 = J) (ci : ℤ) :
    ((range p).filter (fun f => hist (toothRow p) H f = J)).card = 1 ∧
      ((range p).filter (fun f => hist (toothRow p) H f = J ∧ (toothRow p).hit f ci = false)).card
        = if (toothRow p).hit f0 ci = true then 0 else 1 := by
  have huniq : ∀ f, f < p → hist (toothRow p) H f = J → f = f0 := by
    intro f hf hfJ
    obtain ⟨j, hj⟩ := hJ
    have h1 : j ∈ hist (toothRow p) H f := by rw [hfJ]; exact hj
    have h2 : j ∈ hist (toothRow p) H f0 := by rw [h0]; exact hj
    unfold hist at h1 h2
    rw [Finset.mem_filter] at h1 h2
    rw [(tooth_hit_iff p hp j f hf).mp h1.2, (tooth_hit_iff p hp j f0 hf0).mp h2.2]
  have hset : (range p).filter (fun f => hist (toothRow p) H f = J) = {f0} := by
    ext f
    simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_singleton]
    constructor
    · rintro ⟨hf, hfJ⟩; exact huniq f hf hfJ
    · rintro rfl; exact ⟨hf0, h0⟩
  refine ⟨by rw [hset]; rfl, ?_⟩
  have : (range p).filter (fun f => hist (toothRow p) H f = J ∧ (toothRow p).hit f ci = false)
      = ({f0} : Finset ℕ).filter (fun f => (toothRow p).hit f ci = false) := by
    rw [← hset, Finset.filter_filter]
  rw [this, Finset.filter_singleton]
  by_cases h : (toothRow p).hit f0 ci = true <;> simp [h]

/-- A row with no column of its own among `H`: `k` classes among the columns of `H`; `p - k` phases
have this history; of them the ones that miss `ci` number `p - k - 1` if the class of `ci` is new, and
`p - k` if it is one of the `k`. -/
theorem row_free (p : ℕ) (hp : 0 < p) (H : Finset ℤ) (ci : ℤ) :
    ((range p).filter (fun f => hist (toothRow p) H f = ∅)).card = p - (H.image (cls p)).card ∧
      ((range p).filter (fun f => hist (toothRow p) H f = ∅ ∧ (toothRow p).hit f ci = false)).card
        = p - (H.image (cls p)).card - (if cls p ci ∈ H.image (cls p) then 0 else 1) := by
  set K := H.image (cls p)
  have hK : K ⊆ range p := by
    intro k hk
    obtain ⟨x, _, rfl⟩ := Finset.mem_image.mp hk
    rw [Finset.mem_range]
    have hp' : (0 : ℤ) < p := by exact_mod_cast hp
    have h0 : 0 ≤ (-x) % (p : ℤ) := Int.emod_nonneg _ hp'.ne'
    have h1 : (-x) % (p : ℤ) < p := Int.emod_lt_of_pos _ hp'
    unfold cls; omega
  have hempty : ∀ f, f < p → (hist (toothRow p) H f = ∅ ↔ f ∉ K) := by
    intro f hf
    unfold hist
    rw [Finset.filter_eq_empty_iff]
    constructor
    · intro h hfK
      obtain ⟨x, hx, hxf⟩ := Finset.mem_image.mp hfK
      exact h hx ((tooth_hit_iff p hp x f hf).mpr hxf.symm)
    · intro h x hx hfx
      exact h (Finset.mem_image.mpr ⟨x, hx, ((tooth_hit_iff p hp x f hf).mp hfx).symm⟩)
  have hcls : cls p ci < p := by
    have hp' : (0 : ℤ) < p := by exact_mod_cast hp
    have h0 : 0 ≤ (-ci) % (p : ℤ) := Int.emod_nonneg _ hp'.ne'
    have h1 : (-ci) % (p : ℤ) < p := Int.emod_lt_of_pos _ hp'
    unfold cls; omega
  have e1 : (range p).filter (fun f => hist (toothRow p) H f = ∅) = range p \ K := by
    ext f
    simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_sdiff]
    constructor
    · rintro ⟨hf, h⟩; exact ⟨hf, (hempty f hf).mp h⟩
    · rintro ⟨hf, h⟩; exact ⟨hf, (hempty f hf).mpr h⟩
  have e2 : (range p).filter (fun f => hist (toothRow p) H f = ∅ ∧ (toothRow p).hit f ci = false)
      = range p \ (insert (cls p ci) K) := by
    ext f
    simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_sdiff, Finset.mem_insert, not_or]
    constructor
    · rintro ⟨hf, h, hm⟩
      refine ⟨hf, fun hfc => ?_, (hempty f hf).mp h⟩
      have := (tooth_hit_iff p hp ci f hf).mpr hfc
      rw [this] at hm; exact absurd hm (by decide)
    · rintro ⟨hf, hfc, hfK⟩
      refine ⟨hf, (hempty f hf).mpr hfK, ?_⟩
      by_contra hm
      exact hfc ((tooth_hit_iff p hp ci f hf).mp (by simpa using hm))
  constructor
  · rw [e1, Finset.card_sdiff_of_subset hK, Finset.card_range]
  · rw [e2, Finset.card_sdiff_of_subset (Finset.insert_subset (Finset.mem_range.mpr hcls) hK),
      Finset.card_range]
    by_cases h : cls p ci ∈ K
    · rw [Finset.insert_eq_of_mem h]; simp [h]
    · rw [Finset.card_insert_of_notMem h]; simp [h]; omega

end LineS
