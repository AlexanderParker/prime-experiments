import LineSK1Machine

/-!
# Line S, K2: the bound of theorem A_R

* `Ex_jensen`: for `z > 0`, the mean of `z ^ g` is at least `z` to the mean of `g` (the tangent of
  `exp` at the mean; Jensen).  No hypothesis `z ≤ 1` is needed.
* `Ex_ge_class`: for `F ≥ 0`, the mean over all phase vectors is at least the share of a class times
  the mean over the class.
* `theorem_A_bound`: theorem A_R.  Every row with the same share at every column of `V`, a class `ps`
  of pinned rows; for `z > 0`, `E z^X ≥ (share of the class) * z ^ (C_R * δ_R)`.
* The machine (rows `0 .. p - 1`, pairwise coprime moduli, starts of one period), the class of the
  starts `s ≡ s0` modulo every row of a set `R`:
  `classShare_pinsOf` (the share is the product of `1/p` over the rows of `R`),
  `freeProd_pinsOf` (the product of the shares of the rows outside `R`),
  `fixedSet_tooth` (one tooth: the fixed columns are the `x` of `V` with no row of `R` dividing
  `s0 + x`), `class_mean` (the mean of `X` over the starts of the class is `C_R δ_R`) and
  `theorem_A_starts` (the mean of `z ^ X` over one period is at least
  `(∏_R 1/p) z ^ (C_R δ_R)`).

Prior art: Jensen's inequality; the Chinese remainder theorem.
-/

open Finset

namespace LineS

variable {β α : Type}

theorem Ex_jensen (rs : List (Row β α)) (hg : Good rs) (z : ℝ) (hz : 0 < z) (g : List β → ℝ) :
    z ^ (Ex rs g) ≤ Ex rs (fun l => z ^ (g l)) := by
  set m := Ex rs g
  have key : ∀ l, z ^ m * (1 + (g l - m) * Real.log z) ≤ z ^ (g l) := by
    intro l
    rw [Real.rpow_def_of_pos hz, Real.rpow_def_of_pos hz]
    have h1 := Real.add_one_le_exp ((g l - m) * Real.log z)
    have h2 : Real.exp (Real.log z * g l) = Real.exp (Real.log z * m) * Real.exp ((g l - m) * Real.log z) := by
      rw [← Real.exp_add]; ring_nf
    rw [h2]
    have h3 : 0 < Real.exp (Real.log z * m) := Real.exp_pos _
    nlinarith
  have hmono := Ex_mono rs _ _ (fun l _ => key l)
  have hlin : Ex rs (fun l => z ^ m * (1 + (g l - m) * Real.log z)) = z ^ m := by
    rw [Ex_smul]
    have : Ex rs (fun l => 1 + (g l - m) * Real.log z) = 1 := by
      rw [Ex_add, Ex_const rs hg]
      have e : Ex rs (fun l => (g l - m) * Real.log z) = Real.log z * (Ex rs g - m) := by
        rw [show (fun l => (g l - m) * Real.log z) = (fun l => Real.log z * (g l - m)) from
          funext (fun l => by ring), Ex_smul, Ex_sub, Ex_const rs hg]
      rw [e]; simp [m]
    rw [this, mul_one]
  linarith

theorem Ex_ge_class [DecidableEq β] (rs : List (Row β α)) (ps : List (Option β)) (hok : PinsOk rs ps)
    (F : List β → ℝ) (hF : ∀ l, 0 ≤ F l) :
    classShare rs ps * Ex (applyPins rs ps) F ≤ Ex rs F := by
  rw [← Ex_class rs ps F hok]
  exact Ex_mono rs _ _ (fun l _ => by split_ifs <;> simp [hF l])

theorem good_applyPins : ∀ (rs : List (Row β α)) (ps : List (Option β)), Good rs → PinsOk rs ps →
    Good (applyPins rs ps)
  | [], _, _, _ => by simp [Good, applyPins]
  | r :: rs, [], h, _ => by simpa [applyPins] using h
  | r :: rs, none :: ps, h, hok => by
      intro r' hr'
      simp only [applyPins, List.mem_cons] at hr'
      rcases hr' with rfl | hr'
      · exact h r' (by simp)
      · exact good_applyPins rs ps (fun r'' h'' => h r'' (by simp [h''])) hok r' hr'
  | r :: rs, some c :: ps, h, hok => by
      intro r' hr'
      simp only [applyPins, List.mem_cons] at hr'
      rcases hr' with rfl | hr'
      · exact ⟨c, by simp [pin]⟩
      · exact good_applyPins rs ps (fun r'' h'' => h r'' (by simp [h''])) hok.2 r' hr'

theorem opn_applyPins : ∀ (rs : List (Row β α)) (ps : List (Option β)) (l : List β) (x : α),
    opn (applyPins rs ps) l x = opn rs l x
  | [], ps, l, x => by cases ps <;> rfl
  | r :: rs, [], l, x => rfl
  | r :: rs, none :: ps, [], x => by simp [applyPins, opn]
  | r :: rs, none :: ps, f :: l, x => by simp [applyPins, opn, opn_applyPins rs ps l x]
  | r :: rs, some c :: ps, [], x => by simp [applyPins, opn]
  | r :: rs, some c :: ps, f :: l, x => by simp [applyPins, opn, pin, opn_applyPins rs ps l x]

theorem X_applyPins [DecidableEq α] (rs : List (Row β α)) (ps : List (Option β)) (l : List β)
    (V : Finset α) : X (applyPins rs ps) l V = X rs l V := by
  unfold X openSet
  congr 1
  exact Finset.filter_congr (fun x _ => by rw [opn_applyPins])

theorem classShare_nonneg : ∀ (rs : List (Row β α)) (ps : List (Option β)), 0 ≤ classShare rs ps
  | [], _ => by simp [classShare]
  | _ :: _, [] => by simp [classShare]
  | _ :: rs, none :: ps => by simpa [classShare] using classShare_nonneg rs ps
  | _ :: rs, some _ :: ps => by
      simp only [classShare]; exact div_nonneg (classShare_nonneg rs ps) (by positivity)

/-- Theorem A_R.  Every row has the same share `σ r` at every column of `V`; `ps` pins a class.
For `z > 0` the mean of `z ^ X` is at least the share of the class times `z ^ (C_R δ_R)`, where
`C_R` is the number of fixed columns and `δ_R` the product of the shares of the free rows. -/
theorem theorem_A_bound [DecidableEq β] [DecidableEq α] (σ : Row β α → ℝ) (rs : List (Row β α))
    (ps : List (Option β)) (V : Finset α) (hg : Good rs) (hok : PinsOk rs ps)
    (h : ∀ r ∈ rs, ∀ x ∈ V, share r x = σ r) (z : ℝ) (hz : 0 < z) :
    classShare rs ps * z ^ (((fixedSet rs ps V).card : ℝ) * freeProd σ rs ps)
      ≤ Ex rs (fun l => z ^ (X rs l V)) := by
  have h1 := Ex_ge_class rs ps hok (fun l => z ^ (X rs l V)) (fun l => by positivity)
  have hj := Ex_jensen (applyPins rs ps) (good_applyPins rs ps hg hok) z hz
    (fun l => (X (applyPins rs ps) l V : ℝ))
  rw [theorem_A_exact σ rs ps V h] at hj
  have hcongr : Ex (applyPins rs ps) (fun l => z ^ (X rs l V))
      = Ex (applyPins rs ps) (fun l => z ^ ((X (applyPins rs ps) l V : ℕ) : ℝ)) := by
    apply Ex_congr
    intro l _
    rw [Real.rpow_natCast, X_applyPins]
  calc classShare rs ps * z ^ (((fixedSet rs ps V).card : ℝ) * freeProd σ rs ps)
      ≤ classShare rs ps * Ex (applyPins rs ps) (fun l => z ^ ((X (applyPins rs ps) l V : ℕ) : ℝ)) :=
        mul_le_mul_of_nonneg_left hj (classShare_nonneg rs ps)
    _ = classShare rs ps * Ex (applyPins rs ps) (fun l => z ^ (X rs l V)) := by rw [hcongr]
    _ ≤ Ex rs (fun l => z ^ (X rs l V)) := h1

/-! ## The machine: the class of the starts `s ≡ s0` modulo every row of `R` -/

/-- The pins of the class of `s0` on the rows of `R`. -/
def pinsOf (R : Finset ℕ) (s0 : ℕ) (ps : List ℕ) : List (Option ℕ) :=
  ps.map (fun p => if p ∈ R then some (s0 % p) else none)

theorem pinsOk_pinsOf (rowOf : ℕ → Row ℕ α) (hΦ : ∀ p, (rowOf p).Φ = range p) (R : Finset ℕ)
    (s0 : ℕ) : ∀ (ps : List ℕ), (∀ p ∈ ps, 0 < p) → PinsOk (ps.map rowOf) (pinsOf R s0 ps)
  | [], _ => by simp [PinsOk, pinsOf]
  | p :: ps, h => by
      have hp := h p (by simp)
      have ih := pinsOk_pinsOf rowOf hΦ R s0 ps (fun q hq => h q (by simp [hq]))
      by_cases hR : p ∈ R
      · simp only [pinsOf, List.map_cons, hR, ite_true, PinsOk, hΦ, Finset.mem_range]
        exact ⟨Nat.mod_lt _ hp, ih⟩
      · simp only [pinsOf, List.map_cons, hR, ite_false, PinsOk]
        exact ih

theorem classShare_pinsOf (rowOf : ℕ → Row ℕ α) (hΦ : ∀ p, (rowOf p).Φ = range p) (R : Finset ℕ)
    (s0 : ℕ) : ∀ (ps : List ℕ),
    classShare (ps.map rowOf) (pinsOf R s0 ps) = (ps.map (fun p => if p ∈ R then 1 / (p : ℝ) else 1)).prod
  | [] => by simp [classShare, pinsOf]
  | p :: ps => by
      have ih := classShare_pinsOf rowOf hΦ R s0 ps
      by_cases hR : p ∈ R
      · simp only [pinsOf, List.map_cons, hR, ite_true, classShare, hΦ, Finset.card_range,
          List.prod_cons]
        rw [← pinsOf, ih]; ring
      · simp only [pinsOf, List.map_cons, hR, ite_false, classShare, List.prod_cons, one_mul]
        rw [← pinsOf, ih]

theorem freeProd_pinsOf (rowOf : ℕ → Row ℕ α) (σ : Row ℕ α → ℝ) (R : Finset ℕ) (s0 : ℕ) :
    ∀ (ps : List ℕ),
    freeProd σ (ps.map rowOf) (pinsOf R s0 ps) = (ps.map (fun p => if p ∈ R then 1 else σ (rowOf p))).prod
  | [] => by simp [freeProd, pinsOf]
  | p :: ps => by
      have ih := freeProd_pinsOf rowOf σ R s0 ps
      by_cases hR : p ∈ R
      · simp only [pinsOf, List.map_cons, hR, ite_true, freeProd, List.prod_cons, one_mul]
        rw [← pinsOf, ih]
      · simp only [pinsOf, List.map_cons, hR, ite_false, freeProd, List.prod_cons]
        rw [← pinsOf, ih]

theorem fixedSet_pinsOf (rowOf : ℕ → Row ℕ ℤ) (R : Finset ℕ) (s0 : ℕ) : ∀ (ps : List ℕ) (V : Finset ℤ),
    fixedSet (ps.map rowOf) (pinsOf R s0 ps) V
      = V.filter (fun x => ∀ p ∈ ps, p ∈ R → (rowOf p).hit (s0 % p) x = false)
  | [], V => by simp [fixedSet, pinsOf]
  | p :: ps, V => by
      by_cases hR : p ∈ R
      · simp only [pinsOf, List.map_cons, hR, ite_true, fixedSet]
        rw [← pinsOf, fixedSet_pinsOf rowOf R s0 ps, Finset.filter_filter]
        apply Finset.filter_congr
        intro x _
        simp only [List.mem_cons, forall_eq_or_imp, hR, true_implies]
      · simp only [pinsOf, List.map_cons, hR, ite_false, fixedSet]
        rw [← pinsOf, fixedSet_pinsOf rowOf R s0 ps]
        apply Finset.filter_congr
        intro x _
        simp only [List.mem_cons, forall_eq_or_imp, hR, false_implies, true_and]

/-- One tooth: the fixed columns of the class of `s0` are the `x` of `V` such that no row of `R`
divides `s0 + x`. -/
theorem fixedSet_tooth (R : Finset ℕ) (s0 : ℕ) (ps : List ℕ) (V : Finset ℤ) :
    fixedSet (ps.map toothRow) (pinsOf R s0 ps) V
      = V.filter (fun x => ∀ p ∈ ps, p ∈ R → ¬ (p : ℤ) ∣ (s0 : ℤ) + x) := by
  rw [fixedSet_pinsOf]
  apply Finset.filter_congr
  intro x _
  simp only [toothRow, decide_eq_false_iff_not, dvd_mod_add_iff]

theorem agree_pinsOf (R : Finset ℕ) (s0 s : ℕ) : ∀ (ps : List ℕ),
    agree (pinsOf R s0 ps) (ps.map (fun p => s % p)) = true ↔ ∀ p ∈ ps, p ∈ R → s % p = s0 % p
  | [] => by simp [agree, pinsOf]
  | p :: ps => by
      have ih := agree_pinsOf R s0 s ps
      by_cases hR : p ∈ R
      · simp only [pinsOf, List.map_cons, hR, ite_true, agree, Bool.and_eq_true, decide_eq_true_eq,
          List.mem_cons, forall_eq_or_imp, true_implies]
        rw [← pinsOf, ih]
      · simp only [pinsOf, List.map_cons, hR, ite_false, agree, List.mem_cons, forall_eq_or_imp,
          false_implies, true_and]
        rw [← pinsOf, ih]

/-- Theorem A_R, exact part, over the starts: the mean of `X` over the starts `s` of one period with
`s ≡ s0` modulo every row of `R` is `C_R` times the product of the shares of the rows outside `R`. -/
theorem class_mean (rowOf : ℕ → Row ℕ ℤ) (hΦ : ∀ p, (rowOf p).Φ = range p) (σ : Row ℕ ℤ → ℝ)
    (ps : List ℕ) (hpos : ∀ p ∈ ps, 0 < p) (hcop : ps.Pairwise Nat.Coprime) (R : Finset ℕ) (s0 : ℕ)
    (V : Finset ℤ) (hshare : ∀ p ∈ ps, ∀ x ∈ V, share (rowOf p) x = σ (rowOf p)) :
    (∑ s ∈ (range ps.prod).filter (fun s => ∀ p ∈ ps, p ∈ R → s % p = s0 % p), (Xs rowOf ps V s : ℝ))
      / ((range ps.prod).filter (fun s => ∀ p ∈ ps, p ∈ R → s % p = s0 % p)).card
      = ((fixedSet (ps.map rowOf) (pinsOf R s0 ps) V).card : ℝ)
        * (ps.map (fun p => if p ∈ R then 1 else σ (rowOf p))).prod := by
  have hok := pinsOk_pinsOf rowOf hΦ R s0 ps hpos
  have hg : Good (ps.map rowOf) := by
    intro r hr
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hr
    rw [hΦ]; exact ⟨0, Finset.mem_range.mpr (hpos p hp)⟩
  have hsh : ∀ r ∈ ps.map rowOf, ∀ x ∈ V, share r x = σ r := by
    intro r hr x hx
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hr
    exact hshare p hp x hx
  have hP : (ps.prod : ℝ) ≠ 0 := by
    have : ps.prod ≠ 0 := by
      rw [Ne, List.prod_eq_zero_iff]; intro h0; exact absurd (hpos 0 h0) (lt_irrefl 0)
    exact_mod_cast this
  have hnum := period_link rowOf hΦ ps hpos hcop
    (fun l => if agree (pinsOf R s0 ps) l = true then (X (ps.map rowOf) l V : ℝ) else 0)
  have hden := period_link rowOf hΦ ps hpos hcop
    (fun l => if agree (pinsOf R s0 ps) l = true then (1 : ℝ) else 0)
  rw [Ex_class _ _ _ hok] at hnum hden
  rw [Ex_const _ (good_applyPins _ _ hg hok), mul_one] at hden
  have hEX : Ex (applyPins (ps.map rowOf) (pinsOf R s0 ps)) (fun l => (X (ps.map rowOf) l V : ℝ))
      = ((fixedSet (ps.map rowOf) (pinsOf R s0 ps) V).card : ℝ)
        * freeProd σ (ps.map rowOf) (pinsOf R s0 ps) := by
    rw [← theorem_A_exact σ _ _ V hsh]
    apply Ex_congr
    intro l _
    rw [X_applyPins]
  rw [hEX, freeProd_pinsOf] at hnum
  simp only [agree_pinsOf] at hnum hden
  rw [Finset.sum_ite, Finset.sum_const_zero, add_zero] at hnum hden
  have hcs : classShare (ps.map rowOf) (pinsOf R s0 ps) ≠ 0 := by
    rw [classShare_pinsOf rowOf hΦ, Ne, List.prod_eq_zero_iff]
    intro h0
    obtain ⟨p, hp, hp0⟩ := List.mem_map.mp h0
    split_ifs at hp0 with hR
    · have : (0 : ℝ) < p := by exact_mod_cast hpos p hp
      have : (1 : ℝ) / p ≠ 0 := by positivity
      exact this hp0
    · exact one_ne_zero hp0
  simp only [Finset.sum_const, nsmul_eq_mul, mul_one] at hden
  unfold Xs
  rw [div_eq_iff hP] at hnum hden
  have hc0 : ((range ps.prod).filter (fun s => ∀ p ∈ ps, p ∈ R → s % p = s0 % p)).card ≠ 0 := by
    intro h0
    rw [h0, Nat.cast_zero] at hden
    have := mul_ne_zero hcs hP
    exact this hden.symm
  rw [div_eq_iff (by exact_mod_cast hc0), hnum, hden]
  ring

/-- Theorem A_R over the starts: the mean of `z ^ X` over one period is at least
`(∏ over R of 1/p) z ^ (C_R δ_R)`, for every `z > 0`. -/
theorem theorem_A_starts (rowOf : ℕ → Row ℕ ℤ) (hΦ : ∀ p, (rowOf p).Φ = range p) (σ : Row ℕ ℤ → ℝ)
    (ps : List ℕ) (hpos : ∀ p ∈ ps, 0 < p) (hcop : ps.Pairwise Nat.Coprime) (R : Finset ℕ) (s0 : ℕ)
    (V : Finset ℤ) (hshare : ∀ p ∈ ps, ∀ x ∈ V, share (rowOf p) x = σ (rowOf p)) (z : ℝ) (hz : 0 < z) :
    (ps.map (fun p => if p ∈ R then 1 / (p : ℝ) else 1)).prod
        * z ^ (((fixedSet (ps.map rowOf) (pinsOf R s0 ps) V).card : ℝ)
          * (ps.map (fun p => if p ∈ R then 1 else σ (rowOf p))).prod)
      ≤ (∑ s ∈ range ps.prod, z ^ (Xs rowOf ps V s)) / ps.prod := by
  have hok := pinsOk_pinsOf rowOf hΦ R s0 ps hpos
  have hg : Good (ps.map rowOf) := by
    intro r hr
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hr
    rw [hΦ]; exact ⟨0, Finset.mem_range.mpr (hpos p hp)⟩
  have hsh : ∀ r ∈ ps.map rowOf, ∀ x ∈ V, share r x = σ r := by
    intro r hr x hx
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hr
    exact hshare p hp x hx
  rw [mean_pow rowOf hΦ ps hpos hcop V z, ← classShare_pinsOf rowOf hΦ R s0 ps,
    ← freeProd_pinsOf rowOf σ R s0 ps]
  exact theorem_A_bound σ _ _ V hg hok hsh z hz

/-- One tooth, the class `s ≡ 0` modulo every row of `R`: the mean of `z ^ X` over one period is at
least `(∏_R 1/p) z ^ (C_R ∏_(p ∉ R) (1 - 1/p))`, with `C_R` the columns of `V` that no row of `R`
divides. -/
theorem theorem_A_tooth (ps : List ℕ) (hprime : ∀ p ∈ ps, p.Prime) (hnd : ps.Nodup) (R : Finset ℕ)
    (V : Finset ℤ) (z : ℝ) (hz : 0 < z) :
    (ps.map (fun p => if p ∈ R then 1 / (p : ℝ) else 1)).prod
        * z ^ (((V.filter (fun x => ∀ p ∈ ps, p ∈ R → ¬ (p : ℤ) ∣ x)).card : ℝ)
          * (ps.map (fun p => if p ∈ R then 1 else 1 - 1 / (p : ℝ))).prod)
      ≤ (∑ s ∈ range ps.prod, z ^ (Xs toothRow ps V s)) / ps.prod := by
  have hpos : ∀ p ∈ ps, 0 < p := fun p hp => (hprime p hp).pos
  have hcop : ps.Pairwise Nat.Coprime := by
    refine List.Pairwise.imp_of_mem ?_ hnd
    intro a b ha hb hab
    exact (Nat.coprime_primes (hprime a ha) (hprime b hb)).mpr hab
  have h := theorem_A_starts toothRow (fun p => rfl) (fun r => 1 - 1 / (r.Φ.card : ℝ)) ps hpos hcop R 0 V
    (fun p hp x _ => by rw [share_tooth p (hpos p hp) x]; simp [toothRow]) z hz
  rw [fixedSet_tooth] at h
  simp only [Nat.cast_zero, zero_add, toothRow, Finset.card_range] at h
  exact h

end LineS
