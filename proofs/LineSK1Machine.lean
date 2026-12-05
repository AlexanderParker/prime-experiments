import Mathlib

/-!
# Line S, K1: the machine as a finite object

A row has a finite set of phases and, at each phase, a set of columns it strikes.  The rows of a
machine are a list; a phase vector is a list with one phase per row.  `Ex rs F` is the mean of `F`
over the phase vectors, taken one row at a time, each row uniform on its phases: the rows are
independent by construction.

* `period_link`: on the machine of a list of pairwise coprime moduli whose rows have the phases
  `0 .. p - 1`, the mean over the starts `s` of one period of a function of the phase vector
  `(s mod p)_p` is `Ex`.  This is the Chinese remainder theorem, one row at a time.
* `opn_tooth_iff`, `opn_twin_iff`: at the start `s` the column `s + x` is open on the one-tooth
  machine iff no row divides `s + x`, on the two-teeth machine iff no row divides
  `6 (s + x) - 1` or `6 (s + x) + 1`.
* `share_tooth`, `share_twin`: the share of a column missed by a row is `1 - 1/p` (one tooth,
  every `p ≥ 1`) and `1 - 2/p` (two teeth, every prime `p ≥ 5`).
* `Ex_X`: the mean of the count `X` of open columns of a set `V` is the sum over `V` of the products
  of the shares.
* `Ex_class`: the mean over the phase vectors of `F` times the indicator of a class (the rows of a set
  pinned at given phases) is the share of the class times the mean of `F` over the class.
* `theorem_A_exact`: theorem A_R, exact part.  The mean of `X` over a class is `C_R` times the product
  of the shares of the free rows, where `C_R` is the number of columns of `V` that no pinned row
  strikes (the fixed columns).

Prior art: the Chinese remainder theorem; linearity of the mean.
-/

open Finset

namespace LineS

/-- A row: its phases and, at each phase, the columns it strikes. -/
structure Row (β α : Type) where
  Φ : Finset β
  hit : β → α → Bool

variable {β α : Type}

/-- The mean over the phase vectors of the rows `rs`, one row at a time, each row uniform on its
phases. -/
noncomputable def Ex : List (Row β α) → (List β → ℝ) → ℝ
  | [], F => F []
  | r :: rs, F => (∑ f ∈ r.Φ, Ex rs (fun l => F (f :: l))) / r.Φ.card

/-- The column `x` is open at the phase vector `l`: no row strikes it. -/
def opn : List (Row β α) → List β → α → Bool
  | [], _, _ => true
  | _ :: _, [], _ => true
  | r :: rs, f :: l, x => !(r.hit f x) && opn rs l x

/-- The open columns of `V`. -/
def openSet [DecidableEq α] (rs : List (Row β α)) (l : List β) (V : Finset α) : Finset α :=
  V.filter (fun x => opn rs l x = true)

/-- The count `X` of open columns of `V`. -/
def X [DecidableEq α] (rs : List (Row β α)) (l : List β) (V : Finset α) : ℕ :=
  (openSet rs l V).card

/-- Every row has at least one phase. -/
def Good (rs : List (Row β α)) : Prop := ∀ r ∈ rs, r.Φ.Nonempty

/-- The share of the phases of `r` that miss the column `x`. -/
noncomputable def share (r : Row β α) (x : α) : ℝ :=
  ((r.Φ.filter (fun f => r.hit f x = false)).card : ℝ) / r.Φ.card

/-! ## The mean `Ex`: linear, monotone, normalised -/

theorem Ex_congr : ∀ (rs : List (Row β α)) (F G : List β → ℝ),
    (∀ l, l.length = rs.length → F l = G l) → Ex rs F = Ex rs G
  | [], F, G, h => by simpa [Ex] using h [] rfl
  | r :: rs, F, G, h => by
      simp only [Ex]
      congr 1
      refine Finset.sum_congr rfl (fun f _ => ?_)
      exact Ex_congr rs _ _ (fun l hl => h (f :: l) (by simp [hl]))

theorem Ex_add : ∀ (rs : List (Row β α)) (F G : List β → ℝ),
    Ex rs (fun l => F l + G l) = Ex rs F + Ex rs G
  | [], F, G => by simp [Ex]
  | r :: rs, F, G => by
      simp only [Ex]
      rw [← add_div, ← Finset.sum_add_distrib]
      congr 1
      exact Finset.sum_congr rfl (fun f _ => Ex_add rs _ _)

theorem Ex_smul : ∀ (rs : List (Row β α)) (c : ℝ) (F : List β → ℝ),
    Ex rs (fun l => c * F l) = c * Ex rs F
  | [], c, F => by simp [Ex]
  | r :: rs, c, F => by
      simp only [Ex]
      rw [mul_div_assoc', Finset.mul_sum]
      congr 1
      exact Finset.sum_congr rfl (fun f _ => Ex_smul rs c _)

theorem Ex_sub (rs : List (Row β α)) (F G : List β → ℝ) :
    Ex rs (fun l => F l - G l) = Ex rs F - Ex rs G := by
  have h := Ex_add rs (fun l => F l - G l) G
  simp only [sub_add_cancel] at h
  linarith

theorem Ex_sum {ι : Type} (s : Finset ι) (rs : List (Row β α)) (F : ι → List β → ℝ) :
    Ex rs (fun l => ∑ i ∈ s, F i l) = ∑ i ∈ s, Ex rs (F i) := by
  classical
  induction s using Finset.induction_on with
  | empty =>
      have := Ex_smul rs 0 (fun _ => (0 : ℝ))
      simpa using this
  | insert a s ha ih =>
      simp only [Finset.sum_insert ha]
      rw [Ex_add, ih]

theorem Ex_mono : ∀ (rs : List (Row β α)) (F G : List β → ℝ),
    (∀ l, l.length = rs.length → F l ≤ G l) → Ex rs F ≤ Ex rs G
  | [], F, G, h => by simpa [Ex] using h [] rfl
  | r :: rs, F, G, h => by
      simp only [Ex]
      apply div_le_div_of_nonneg_right _ (by positivity)
      exact Finset.sum_le_sum (fun f _ => Ex_mono rs _ _ (fun l hl => h (f :: l) (by simp [hl])))

theorem Ex_nonneg (rs : List (Row β α)) (F : List β → ℝ)
    (h : ∀ l, l.length = rs.length → 0 ≤ F l) : 0 ≤ Ex rs F := by
  have := Ex_mono rs (fun _ => (0 : ℝ)) F h
  have h0 := Ex_smul rs 0 (fun _ => (0 : ℝ))
  simp only [zero_mul] at h0
  linarith

theorem Ex_const : ∀ (rs : List (Row β α)), Good rs → ∀ c : ℝ, Ex rs (fun _ => c) = c
  | [], _, c => by simp [Ex]
  | r :: rs, hg, c => by
      simp only [Ex]
      have hr : r.Φ.Nonempty := hg r (by simp)
      have hrs : Good rs := fun r' hr' => hg r' (by simp [hr'])
      simp only [Ex_const rs hrs c, Finset.sum_const, nsmul_eq_mul]
      have : (r.Φ.card : ℝ) ≠ 0 := by exact_mod_cast hr.card_pos.ne'
      field_simp

theorem Ex_append : ∀ (rs ts : List (Row β α)) (F : List β → ℝ),
    Ex (rs ++ ts) F = Ex rs (fun l => Ex ts (fun l' => F (l ++ l')))
  | [], ts, F => by simp [Ex]
  | r :: rs, ts, F => by
      simp only [List.cons_append, Ex]
      congr 1
      exact Finset.sum_congr rfl (fun f _ => by rw [Ex_append rs ts])

theorem opn_append : ∀ (rs ts : List (Row β α)) (l l' : List β) (x : α), l.length = rs.length →
    opn (rs ++ ts) (l ++ l') x = (opn rs l x && opn ts l' x)
  | [], ts, [], l', x, _ => by simp [opn]
  | [], _, _ :: _, _, _, h => by simp at h
  | _ :: _, _, [], _, _, h => by simp at h
  | r :: rs, ts, f :: l, l', x, h => by
      simp only [List.cons_append, opn]
      rw [opn_append rs ts l l' x (by simpa using h), Bool.and_assoc]

/-! ## One column, and the count `X` -/

/-- The mean of the indicator that `x` is open is the product of the shares. -/
theorem Ex_open : ∀ (rs : List (Row β α)) (x : α),
    Ex rs (fun l => if opn rs l x = true then 1 else 0) = (rs.map (fun r => share r x)).prod
  | [], x => by simp [Ex, opn]
  | r :: rs, x => by
      simp only [Ex, List.map_cons, List.prod_cons]
      have key : ∀ f ∈ r.Φ, Ex rs (fun l => if opn (r :: rs) (f :: l) x = true then (1:ℝ) else 0)
          = (if r.hit f x = false then 1 else 0) * (rs.map (fun r => share r x)).prod := by
        intro f _
        simp only [opn]
        by_cases hf : r.hit f x = true
        · simp only [hf, Bool.not_true, Bool.false_and]
          have := Ex_smul rs 0 (fun _ => (0 : ℝ))
          simp only [zero_mul] at this
          simp [this]
        · have hf' : r.hit f x = false := by simpa using hf
          simp only [hf', Bool.not_false, Bool.true_and, ite_true]
          rw [Ex_open rs x]; simp
      rw [Finset.sum_congr rfl key, ← Finset.sum_mul, Finset.sum_boole]
      unfold share
      ring

theorem X_eq_sum [DecidableEq α] (rs : List (Row β α)) (l : List β) (V : Finset α) :
    (X rs l V : ℝ) = ∑ x ∈ V, (if opn rs l x = true then (1:ℝ) else 0) := by
  simp [X, openSet, Finset.sum_boole]

/-- The mean of `X` is the sum over the columns of the products of the shares. -/
theorem Ex_X [DecidableEq α] (rs : List (Row β α)) (V : Finset α) :
    Ex rs (fun l => (X rs l V : ℝ)) = ∑ x ∈ V, (rs.map (fun r => share r x)).prod := by
  simp only [X_eq_sum]
  rw [Ex_sum]
  exact Finset.sum_congr rfl (fun x _ => Ex_open rs x)

/-! ## Classes: rows pinned at given phases -/

/-- The row `r` pinned at the phase `c`. -/
def pin (r : Row β α) (c : β) : Row β α := ⟨{c}, r.hit⟩

/-- Pin the rows that carry `some c`. -/
def applyPins : List (Row β α) → List (Option β) → List (Row β α)
  | [], _ => []
  | r :: rs, [] => r :: rs
  | r :: rs, none :: ps => r :: applyPins rs ps
  | r :: rs, some c :: ps => pin r c :: applyPins rs ps

/-- The phase vector `l` lies in the class: every pinned row is at its pin. -/
def agree [DecidableEq β] : List (Option β) → List β → Bool
  | [], _ => true
  | _ :: _, [] => true
  | none :: ps, _ :: l => agree ps l
  | some c :: ps, f :: l => decide (f = c) && agree ps l

/-- The share of the class: the product of `1 / (number of phases)` over the pinned rows. -/
noncomputable def classShare : List (Row β α) → List (Option β) → ℝ
  | [], _ => 1
  | _ :: _, [] => 1
  | _ :: rs, none :: ps => classShare rs ps
  | r :: rs, some _ :: ps => classShare rs ps / r.Φ.card

/-- The pins are phases of their rows. -/
def PinsOk : List (Row β α) → List (Option β) → Prop
  | [], _ => True
  | _ :: _, [] => True
  | _ :: rs, none :: ps => PinsOk rs ps
  | r :: rs, some c :: ps => c ∈ r.Φ ∧ PinsOk rs ps

theorem Ex_class [DecidableEq β] : ∀ (rs : List (Row β α)) (ps : List (Option β)) (F : List β → ℝ),
    PinsOk rs ps →
    Ex rs (fun l => if agree ps l = true then F l else 0) = classShare rs ps * Ex (applyPins rs ps) F
  | [], ps, F, _ => by
      cases ps <;> simp [Ex, agree, classShare, applyPins]
  | r :: rs, [], F, _ => by
      simp only [agree, ite_true, classShare, applyPins, one_mul]
  | r :: rs, none :: ps, F, h => by
      simp only [Ex, agree, classShare, applyPins]
      rw [mul_div_assoc', Finset.mul_sum]
      congr 1
      exact Finset.sum_congr rfl (fun f _ => Ex_class rs ps _ h)
  | r :: rs, some c :: ps, F, h => by
      obtain ⟨hc, h⟩ := h
      simp only [Ex, classShare, applyPins, pin, Finset.sum_singleton, Finset.card_singleton,
        Nat.cast_one, div_one]
      have key : ∀ f ∈ r.Φ, Ex rs (fun l => if agree (some c :: ps) (f :: l) = true then F (f :: l)
          else 0) = if f = c then classShare rs ps * Ex (applyPins rs ps) (fun l => F (c :: l)) else 0 := by
        intro f _
        simp only [agree]
        by_cases hfc : f = c
        · subst hfc
          simp only [decide_true, Bool.true_and, ite_true]
          exact Ex_class rs ps _ h
        · simp only [hfc, decide_false, Bool.false_and, ite_false]
          have := Ex_smul rs 0 (fun _ => (0 : ℝ))
          simp only [zero_mul] at this
          simpa using this
      rw [Finset.sum_congr rfl key, Finset.sum_ite_eq' r.Φ c, if_pos hc]
      ring

/-- The rows of the class: pinned rows have share `0` or `1` at each column. -/
theorem share_pin [DecidableEq α] (r : Row β α) (c : β) (x : α) :
    share (pin r c) x = if r.hit c x = false then 1 else 0 := by
  unfold share pin
  by_cases h : r.hit c x = false <;> simp [h, Finset.filter_singleton]

/-! ## Theorem A_R, exact part -/

/-- The fixed columns of the class: the columns of `V` that no pinned row strikes. -/
def fixedSet [DecidableEq α] : List (Row β α) → List (Option β) → Finset α → Finset α
  | [], _, V => V
  | _ :: _, [], V => V
  | _ :: rs, none :: ps, V => fixedSet rs ps V
  | r :: rs, some c :: ps, V => fixedSet rs ps (V.filter (fun x => r.hit c x = false))

/-- The product of the shares of the free rows (the rows that are not pinned). -/
noncomputable def freeProd (σ : Row β α → ℝ) : List (Row β α) → List (Option β) → ℝ
  | [], _ => 1
  | r :: rs, [] => ((r :: rs).map σ).prod
  | r :: rs, none :: ps => σ r * freeProd σ rs ps
  | _ :: rs, some _ :: ps => freeProd σ rs ps

theorem sum_pinned_prod [DecidableEq α] (σ : Row β α → ℝ) :
    ∀ (rs : List (Row β α)) (ps : List (Option β)) (V : Finset α),
    (∀ r ∈ rs, ∀ x ∈ V, share r x = σ r) →
    ∑ x ∈ V, ((applyPins rs ps).map (fun r => share r x)).prod
      = ((fixedSet rs ps V).card : ℝ) * freeProd σ rs ps
  | [], ps, V, _ => by cases ps <;> simp [applyPins, fixedSet, freeProd]
  | r :: rs, [], V, h => by
      simp only [applyPins, fixedSet, freeProd]
      rw [Finset.sum_congr rfl (fun x hx => by
        rw [show ((r :: rs).map (fun r => share r x)) = (r :: rs).map σ from
          List.map_congr_left (fun r' hr' => h r' hr' x hx)])]
      simp
  | r :: rs, none :: ps, V, h => by
      simp only [applyPins, fixedSet, freeProd, List.map_cons, List.prod_cons]
      rw [Finset.sum_congr rfl (fun x hx => by rw [h r (by simp) x hx])]
      rw [← Finset.mul_sum, sum_pinned_prod σ rs ps V (fun r' hr' => h r' (by simp [hr']))]
      ring
  | r :: rs, some c :: ps, V, h => by
      simp only [applyPins, fixedSet, freeProd, List.map_cons, List.prod_cons, share_pin]
      rw [← sum_pinned_prod σ rs ps (V.filter (fun x => r.hit c x = false))
        (fun r' hr' x hx => h r' (by simp [hr']) x (Finset.mem_of_mem_filter x hx))]
      rw [Finset.sum_filter]
      exact Finset.sum_congr rfl (fun x _ => by split_ifs <;> simp)

/-- Theorem A_R, exact part.  Rows `rs`, the class `ps` (pinned rows), every row with the same
share `σ r` at every column of `V`.  The mean of `X` over the class is the number of fixed columns
times the product of the shares of the free rows. -/
theorem theorem_A_exact [DecidableEq α] (σ : Row β α → ℝ) (rs : List (Row β α)) (ps : List (Option β))
    (V : Finset α) (h : ∀ r ∈ rs, ∀ x ∈ V, share r x = σ r) :
    Ex (applyPins rs ps) (fun l => (X (applyPins rs ps) l V : ℝ))
      = ((fixedSet rs ps V).card : ℝ) * freeProd σ rs ps := by
  rw [Ex_X]
  exact sum_pinned_prod σ rs ps V h

/-! ## The machine: rows `0 .. p - 1`, starts of one period -/

theorem crt_sum (m n : ℕ) (hm : m ≠ 0) (hn : n ≠ 0) (h : Nat.Coprime m n) (H : ℕ → ℕ → ℝ) :
    ∑ s ∈ range (m * n), H (s % m) (s % n) = ∑ a ∈ range m, ∑ b ∈ range n, H a b := by
  rw [← Finset.sum_product']
  refine Finset.sum_bij (fun s _ => (s % m, s % n)) ?_ ?_ ?_ ?_
  · intro s _
    simp only [Finset.mem_product, Finset.mem_range]
    exact ⟨Nat.mod_lt _ (Nat.pos_of_ne_zero hm), Nat.mod_lt _ (Nat.pos_of_ne_zero hn)⟩
  · intro s hs t ht hst
    simp only [Prod.mk.injEq] at hst
    have h1 : s ≡ t [MOD m * n] := (Nat.modEq_and_modEq_iff_modEq_mul h).mp ⟨hst.1, hst.2⟩
    have hs' := Finset.mem_range.mp hs
    have ht' := Finset.mem_range.mp ht
    unfold Nat.ModEq at h1
    rwa [Nat.mod_eq_of_lt hs', Nat.mod_eq_of_lt ht'] at h1
  · intro ab hab
    simp only [Finset.mem_product, Finset.mem_range] at hab
    have hlt := Nat.chineseRemainder_lt_mul h ab.1 ab.2 hm hn
    have hk := (Nat.chineseRemainder h ab.1 ab.2).prop
    generalize (Nat.chineseRemainder h ab.1 ab.2 : ℕ) = k at hlt hk
    refine ⟨k, Finset.mem_range.mpr hlt, ?_⟩
    obtain ⟨h1, h2⟩ := hk
    unfold Nat.ModEq at h1 h2
    rw [Nat.mod_eq_of_lt hab.1] at h1
    rw [Nat.mod_eq_of_lt hab.2] at h2
    simp [h1, h2]
  · intro s _; rfl

/-- The period link: for pairwise coprime moduli whose rows have the phases `0 .. p - 1`, the mean
over the starts of one period of a function of the phase vector `(s mod p)_p` is `Ex`. -/
theorem period_link (rowOf : ℕ → Row ℕ α) (hΦ : ∀ p, (rowOf p).Φ = range p) :
    ∀ (ps : List ℕ), (∀ p ∈ ps, 0 < p) → ps.Pairwise Nat.Coprime → ∀ F : List ℕ → ℝ,
    (∑ s ∈ range ps.prod, F (ps.map (fun p => s % p))) / ps.prod = Ex (ps.map rowOf) F
  | [], _, _, F => by simp [Ex]
  | p :: ps, hpos, hcop, F => by
      have hp : 0 < p := hpos p (by simp)
      have hpos' : ∀ q ∈ ps, 0 < q := fun q hq => hpos q (by simp [hq])
      have hcop' : ps.Pairwise Nat.Coprime := (List.pairwise_cons.mp hcop).2
      have hcp : Nat.Coprime p ps.prod :=
        Nat.coprime_list_prod_right_iff.mpr (List.pairwise_cons.mp hcop).1
      have hP : ps.prod ≠ 0 := by
        rw [Ne, List.prod_eq_zero_iff]
        intro h0; exact absurd (hpos' 0 h0) (lt_irrefl 0)
      simp only [List.prod_cons, List.map_cons, Ex, hΦ]
      have hmod : ∀ s, ps.map (fun q => s % q) = ps.map (fun q => (s % ps.prod) % q) := by
        intro s
        apply List.map_congr_left
        intro q hq
        exact (Nat.mod_mod_of_dvd s (List.dvd_prod hq)).symm
      rw [Finset.sum_congr rfl (fun s _ => by rw [hmod s])]
      rw [crt_sum p ps.prod hp.ne' hP hcp (fun a b => F (a :: ps.map (fun q => b % q)))]
      have hind : ∀ a, Ex (ps.map rowOf) (fun l => F (a :: l))
          = (∑ b ∈ range ps.prod, F (a :: ps.map (fun q => b % q))) / ps.prod := by
        intro a
        rw [← period_link rowOf hΦ ps hpos' hcop' (fun l => F (a :: l))]
      simp_rw [hind]
      rw [Finset.card_range, ← Finset.sum_div]
      have : (p : ℝ) ≠ 0 := by exact_mod_cast hp.ne'
      have : (ps.prod : ℝ) ≠ 0 := by exact_mod_cast hP
      push_cast
      field_simp

/-! ## The one-tooth and two-teeth rows -/

/-- One tooth: the row `p` at the phase `f` strikes the column `x` iff `p ∣ f + x`. -/
def toothRow (p : ℕ) : Row ℕ ℤ := ⟨range p, fun f x => decide ((p : ℤ) ∣ (f : ℤ) + x)⟩

/-- Two teeth: the row `p` at the phase `f` strikes the column `x` iff `p ∣ 6 (f + x) - 1` or
`p ∣ 6 (f + x) + 1`. -/
def twinRow (p : ℕ) : Row ℕ ℤ :=
  ⟨range p, fun f x => decide ((p : ℤ) ∣ 6 * ((f : ℤ) + x) - 1 ∨ (p : ℤ) ∣ 6 * ((f : ℤ) + x) + 1)⟩

theorem mod_cast_eq (p s : ℕ) : ((s % p : ℕ) : ℤ) = (s : ℤ) - (p : ℤ) * ((s : ℤ) / (p : ℤ)) := by
  rw [Int.natCast_mod, Int.emod_def]

theorem dvd_mod_add_iff (p s : ℕ) (x : ℤ) : (p : ℤ) ∣ ((s % p : ℕ) : ℤ) + x ↔ (p : ℤ) ∣ (s : ℤ) + x := by
  have h : ((s % p : ℕ) : ℤ) + x = ((s : ℤ) + x) - (p : ℤ) * ((s : ℤ) / (p : ℤ)) := by
    rw [mod_cast_eq]; ring
  rw [h, dvd_sub_left (dvd_mul_right _ _)]

theorem dvd_mod_add_iff6 (p s : ℕ) (x e : ℤ) :
    (p : ℤ) ∣ 6 * (((s % p : ℕ) : ℤ) + x) + e ↔ (p : ℤ) ∣ 6 * ((s : ℤ) + x) + e := by
  have h : 6 * (((s % p : ℕ) : ℤ) + x) + e = (6 * ((s : ℤ) + x) + e) - (p : ℤ) * (6 * ((s : ℤ) / (p : ℤ))) := by
    rw [mod_cast_eq]; ring
  rw [h, dvd_sub_left (dvd_mul_right _ _)]

/-- At the start `s` the column `s + x` is open on the one-tooth machine iff no row divides `s + x`. -/
theorem opn_tooth_iff : ∀ (ps : List ℕ) (s : ℕ) (x : ℤ),
    opn (ps.map toothRow) (ps.map (fun p => s % p)) x = true ↔ ∀ p ∈ ps, ¬ (p : ℤ) ∣ (s : ℤ) + x
  | [], s, x => by simp [opn]
  | p :: ps, s, x => by
      simp only [List.map_cons, opn, Bool.and_eq_true, Bool.not_eq_true', toothRow,
        decide_eq_false_iff_not, List.mem_cons, forall_eq_or_imp]
      rw [opn_tooth_iff ps s x, dvd_mod_add_iff]

/-- At the start `s` the column `s + x` is open on the two-teeth machine iff no row divides
`6 (s + x) - 1` or `6 (s + x) + 1`. -/
theorem opn_twin_iff : ∀ (ps : List ℕ) (s : ℕ) (x : ℤ),
    opn (ps.map twinRow) (ps.map (fun p => s % p)) x = true ↔
      ∀ p ∈ ps, ¬ ((p : ℤ) ∣ 6 * ((s : ℤ) + x) - 1 ∨ (p : ℤ) ∣ 6 * ((s : ℤ) + x) + 1)
  | [], s, x => by simp [opn]
  | p :: ps, s, x => by
      simp only [List.map_cons, opn, Bool.and_eq_true, Bool.not_eq_true', twinRow,
        decide_eq_false_iff_not, List.mem_cons, forall_eq_or_imp]
      rw [opn_twin_iff ps s x, sub_eq_add_neg, sub_eq_add_neg, dvd_mod_add_iff6, dvd_mod_add_iff6]

/-- One tooth: a row `p ≥ 1` strikes a given column at exactly one of its `p` phases. -/
theorem tooth_hit_card (p : ℕ) (hp : 0 < p) (x : ℤ) :
    ((range p).filter (fun f : ℕ => decide ((p : ℤ) ∣ (f : ℤ) + x) = true)).card = 1 := by
  rw [Finset.card_eq_one]
  refine ⟨((-x) % (p : ℤ)).toNat, ?_⟩
  ext f
  simp only [Finset.mem_filter, Finset.mem_range, decide_eq_true_eq, Finset.mem_singleton]
  have hp' : (0 : ℤ) < p := by exact_mod_cast hp
  have h0 : 0 ≤ (-x) % (p : ℤ) := Int.emod_nonneg _ hp'.ne'
  have h1 : (-x) % (p : ℤ) < p := Int.emod_lt_of_pos _ hp'
  have ht : ((((-x) % (p : ℤ)).toNat : ℕ) : ℤ) = (-x) % p := Int.toNat_of_nonneg h0
  constructor
  · rintro ⟨hf, hd⟩
    have hmod : (f : ℤ) ≡ -x [ZMOD p] := by
      rw [Int.modEq_iff_dvd]
      have e : -x - (f : ℤ) = -((f : ℤ) + x) := by ring
      rw [e]; exact dvd_neg.mpr hd
    have hf' : (f : ℤ) % p = f := Int.emod_eq_of_lt (Int.natCast_nonneg f) (by exact_mod_cast hf)
    unfold Int.ModEq at hmod
    omega
  · intro hf
    have hfz : (f : ℤ) = (-x) % p := by rw [hf, ht]
    refine ⟨by omega, ?_⟩
    rw [hfz, Int.emod_def]
    exact ⟨-((-x) / p), by ring⟩

theorem share_tooth (p : ℕ) (hp : 0 < p) (x : ℤ) : share (toothRow p) x = 1 - 1 / p := by
  unfold share toothRow
  simp only
  have hsplit := Finset.card_filter_add_card_filter_not
    (s := range p) (fun f : ℕ => decide ((p : ℤ) ∣ (f : ℤ) + x) = true)
  rw [tooth_hit_card p hp x, Finset.card_range] at hsplit
  have hc : ((range p).filter (fun f : ℕ => decide ((p : ℤ) ∣ (f : ℤ) + x) = false)).card = p - 1 := by
    have : ((range p).filter (fun f : ℕ => decide ((p : ℤ) ∣ (f : ℤ) + x) = false))
        = (range p).filter (fun f : ℕ => ¬ decide ((p : ℤ) ∣ (f : ℤ) + x) = true) := by
      ext f; simp
    rw [this]; omega
  rw [hc, Finset.card_range]
  have : (p : ℝ) ≠ 0 := by exact_mod_cast hp.ne'
  rw [Nat.cast_sub (by omega)]
  field_simp
  ring

/-- Two teeth: a prime row `p ≥ 5` strikes a given column at exactly two of its `p` phases. -/
theorem twin_hit_card (p : ℕ) (hp : p.Prime) (h5 : 5 ≤ p) (x : ℤ) :
    ((range p).filter (fun f : ℕ => decide ((p : ℤ) ∣ 6 * ((f : ℤ) + x) - 1 ∨
      (p : ℤ) ∣ 6 * ((f : ℤ) + x) + 1) = true)).card = 2 := by
  have := Fact.mk hp
  have h6 : (6 : ZMod p) ≠ 0 := by
    intro h
    have : (p : ℕ) ∣ 6 := (ZMod.natCast_eq_zero_iff 6 p).mp (by exact_mod_cast h)
    have hle := Nat.le_of_dvd (by norm_num) this
    interval_cases p
    all_goals first | omega | exact absurd hp (by norm_num)
  have h2 : (2 : ZMod p) ≠ 0 := by
    intro h
    have : (p : ℕ) ∣ 2 := (ZMod.natCast_eq_zero_iff 2 p).mp (by exact_mod_cast h)
    have := Nat.le_of_dvd (by norm_num) this
    omega
  set a : ZMod p := (6 : ZMod p)⁻¹ - x
  set b : ZMod p := -(6 : ZMod p)⁻¹ - x
  have hab : a.val ≠ b.val := by
    intro h
    have : a = b := ZMod.val_injective p h
    have : (2 : ZMod p) * (6 : ZMod p)⁻¹ = 0 := by
      simp only [a, b] at this
      linear_combination this
    rcases mul_eq_zero.mp this with h' | h'
    · exact h2 h'
    · exact h6 (inv_eq_zero.mp h')
  rw [Finset.card_eq_two]
  refine ⟨a.val, b.val, hab, ?_⟩
  ext f
  simp only [Finset.mem_filter, Finset.mem_range, decide_eq_true_eq, Finset.mem_insert,
    Finset.mem_singleton]
  have hcast : ∀ e : ℤ, (p : ℤ) ∣ 6 * ((f : ℤ) + x) + e ↔ (6 : ZMod p) * ((f : ZMod p) + x) + e = 0 := by
    intro e
    rw [← ZMod.intCast_zmod_eq_zero_iff_dvd]
    push_cast; rfl
  have hf_iff : ∀ u : ZMod p, f < p → (f = u.val ↔ (f : ZMod p) = u) := by
    intro u hf
    constructor
    · intro h; rw [h]; simp
    · intro h; rw [← h, ZMod.val_natCast, Nat.mod_eq_of_lt hf]
  constructor
  · rintro ⟨hf, hd⟩
    rw [hf_iff a hf, hf_iff b hf]
    rw [sub_eq_add_neg, hcast, hcast] at hd
    rcases hd with hd | hd
    · left
      simp only [a]
      field_simp
      linear_combination hd
    · right
      simp only [b]
      field_simp
      linear_combination hd
  · intro hf
    have hfp : f < p := by
      rcases hf with h | h <;> rw [h] <;> exact ZMod.val_lt _
    refine ⟨hfp, ?_⟩
    rw [hf_iff a hfp, hf_iff b hfp] at hf
    rw [sub_eq_add_neg, hcast, hcast]
    rcases hf with hf | hf
    · left; rw [hf]; simp only [a]; field_simp; ring
    · right; rw [hf]; simp only [b]; field_simp; ring

theorem share_twin (p : ℕ) (hp : p.Prime) (h5 : 5 ≤ p) (x : ℤ) : share (twinRow p) x = 1 - 2 / p := by
  unfold share twinRow
  simp only
  have hsplit := Finset.card_filter_add_card_filter_not (s := range p)
    (fun f : ℕ => decide ((p : ℤ) ∣ 6 * ((f : ℤ) + x) - 1 ∨ (p : ℤ) ∣ 6 * ((f : ℤ) + x) + 1) = true)
  rw [twin_hit_card p hp h5 x, Finset.card_range] at hsplit
  have hc : ((range p).filter (fun f : ℕ => decide ((p : ℤ) ∣ 6 * ((f : ℤ) + x) - 1 ∨
      (p : ℤ) ∣ 6 * ((f : ℤ) + x) + 1) = false)).card = p - 2 := by
    have : ((range p).filter (fun f : ℕ => decide ((p : ℤ) ∣ 6 * ((f : ℤ) + x) - 1 ∨
        (p : ℤ) ∣ 6 * ((f : ℤ) + x) + 1) = false))
        = (range p).filter (fun f : ℕ => ¬ decide ((p : ℤ) ∣ 6 * ((f : ℤ) + x) - 1 ∨
        (p : ℤ) ∣ 6 * ((f : ℤ) + x) + 1) = true) := by
      ext f; simp
    rw [this]; omega
  rw [hc, Finset.card_range]
  have : (p : ℝ) ≠ 0 := by exact_mod_cast (by omega : p ≠ 0)
  rw [Nat.cast_sub (by omega)]
  field_simp
  ring

/-! ## The counts of the machine over one period -/

/-- The count `X` at the start `s` on the machine of the rows `ps` built by `rowOf`. -/
def Xs (rowOf : ℕ → Row ℕ ℤ) (ps : List ℕ) (V : Finset ℤ) (s : ℕ) : ℕ :=
  X (ps.map rowOf) (ps.map (fun p => s % p)) V

/-- `N(V)`: the number of starts of one period at which every column of `V` is struck. -/
def Nwin (rowOf : ℕ → Row ℕ ℤ) (ps : List ℕ) (V : Finset ℤ) : ℕ :=
  ((range ps.prod).filter (fun s => Xs rowOf ps V s = 0)).card

/-- `N(V) / P` is the mean over the phase vectors of the indicator of `X = 0`. -/
theorem Nwin_div (rowOf : ℕ → Row ℕ ℤ) (hΦ : ∀ p, (rowOf p).Φ = range p) (ps : List ℕ)
    (hpos : ∀ p ∈ ps, 0 < p) (hcop : ps.Pairwise Nat.Coprime) (V : Finset ℤ) :
    (Nwin rowOf ps V : ℝ) / ps.prod
      = Ex (ps.map rowOf) (fun l => if X (ps.map rowOf) l V = 0 then 1 else 0) := by
  rw [← period_link rowOf hΦ ps hpos hcop]
  unfold Nwin Xs
  rw [Finset.card_filter]
  push_cast
  rfl

/-- The mean over one period of `z ^ X` is `Ex` of `z ^ X`. -/
theorem mean_pow (rowOf : ℕ → Row ℕ ℤ) (hΦ : ∀ p, (rowOf p).Φ = range p) (ps : List ℕ)
    (hpos : ∀ p ∈ ps, 0 < p) (hcop : ps.Pairwise Nat.Coprime) (V : Finset ℤ) (z : ℝ) :
    (∑ s ∈ range ps.prod, z ^ (Xs rowOf ps V s)) / ps.prod
      = Ex (ps.map rowOf) (fun l => z ^ (X (ps.map rowOf) l V)) := by
  unfold Xs
  exact period_link rowOf hΦ ps hpos hcop (fun l => z ^ (X (ps.map rowOf) l V))

end LineS
