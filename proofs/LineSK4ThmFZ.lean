import LineSK3LemmaK

/-!
# Line S, K4: theorems F and Z from K1 to K3

The rows are split as `low ++ high`.  The high rows each strike every column of the window at the
share `π r` of their phases and have no phase on two columns of it (`HitEach`), with `w r =
-log (1 - π r)`; `δ1` is the product of `1 - π r` over the high rows; `τ` bounds the tail of the
weight `S` of the high rows that strike a set of columns.

* `split_c`: the probability that the window is all struck is the mean over the low rows of the
  probability that the high rows strike every column the low rows leave open.
* `theorem_F`: `G_low(1 - δ1 e^s) - τ ≤ N / P ≤ G_low(1 - δ1)`, `G_low(z)` the mean of `z ^ X` on the
  low rows.
* `theorem_Z`: a class of the low rows (pinned rows), the free low rows with the same share `σ r` at
  every column: `N / P ≥ (share of the class) [(1 - δ1 e^s) ^ (C δ2) - τ]`, `C` the fixed columns,
  `δ2` the product of the shares of the free low rows.
* `theorem_F_tooth`, `theorem_Z_tooth`, `theorem_Z_twin`: the machine, the window of `L` consecutive
  columns, the high rows the primes above `m` (one tooth `m + 1 ≥ L`, `m ≥ 1`; two teeth
  `m ≥ 3 L`, `m ≥ 2`), with the tails of K3.

Prior art: Jensen's inequality; the Chinese remainder theorem.
-/

open Finset

namespace LineS

variable {β α : Type} [DecidableEq α]

/-- The phase vector `l` has a phase of its row at each row. -/
def Supp : List (Row β α) → List β → Prop
  | [], [] => True
  | r :: rs, f :: l => f ∈ r.Φ ∧ Supp rs l
  | _, _ => False

theorem Ex_mono_supp : ∀ (rs : List (Row β α)) (F G : List β → ℝ),
    (∀ l, Supp rs l → F l ≤ G l) → Ex rs F ≤ Ex rs G
  | [], F, G, h => by simpa [Ex] using h [] trivial
  | r :: rs, F, G, h => by
      simp only [Ex]
      apply div_le_div_of_nonneg_right _ (by positivity)
      exact Finset.sum_le_sum (fun f hf => Ex_mono_supp rs _ _ (fun l hl => h (f :: l) ⟨hf, hl⟩))

theorem supp_length : ∀ (rs : List (Row β α)) (l : List β), Supp rs l → l.length = rs.length
  | [], [], _ => rfl
  | r :: rs, f :: l, h => by simp [supp_length rs l h.2]
  | [], _ :: _, h => absurd h (by simp [Supp])
  | _ :: _, [], h => absurd h (by simp [Supp])

theorem openSet_append (rs ts : List (Row β α)) (l l' : List β) (V : Finset α)
    (hl : l.length = rs.length) :
    openSet (rs ++ ts) (l ++ l') V = openSet ts l' (openSet rs l V) := by
  unfold openSet
  rw [Finset.filter_filter]
  apply Finset.filter_congr
  intro x _
  rw [opn_append rs ts l l' x hl, Bool.and_eq_true]

/-- The probability that the window is all struck is the mean over the low rows of the probability
that the high rows strike every column the low rows leave open. -/
theorem split_c (low high : List (Row β α)) (V : Finset α) :
    c (low ++ high) V = Ex low (fun l => c high (openSet low l V)) := by
  unfold c
  rw [Ex_append]
  apply Ex_congr
  intro l hl
  apply Ex_congr
  intro l' _
  rw [openSet_append low high l l' V hl]

theorem share_of_hitEach (π : Row β α → ℝ) (rs : List (Row β α)) (W : Finset α) (hg : Good rs)
    (hH : HitEach π rs W) : ∀ r ∈ rs, ∀ x ∈ W, share r x = 1 - π r := by
  intro r hr x hx
  have hn : (0 : ℝ) < r.Φ.card := by exact_mod_cast (hg r hr).card_pos
  have h := hH.2 r hr x hx
  have hsplit := Finset.card_filter_add_card_filter_not (s := r.Φ) (fun f => r.hit f x = true)
  have e : r.Φ.filter (fun f => ¬ r.hit f x = true) = r.Φ.filter (fun f => r.hit f x = false) :=
    Finset.filter_congr (fun f _ => by simp)
  rw [e] at hsplit
  unfold share
  have : ((r.Φ.filter (fun f => r.hit f x = false)).card : ℝ) = r.Φ.card - π r * r.Φ.card := by
    have := congrArg (fun n : ℕ => (n : ℝ)) hsplit
    push_cast at this
    linarith
  rw [this]
  field_simp

theorem prod_share_of_hitEach (π : Row β α → ℝ) (rs : List (Row β α)) (W : Finset α) (hg : Good rs)
    (hH : HitEach π rs W) : ∀ x ∈ W, (rs.map (fun r => share r x)).prod = delta π rs := by
  intro x hx
  unfold delta
  congr 1
  exact List.map_congr_left (fun r hr => share_of_hitEach π rs W hg hH r hr x hx)

theorem hitEach_subset (π : Row β α → ℝ) (rs : List (Row β α)) (W O : Finset α) (hO : O ⊆ W)
    (hH : HitEach π rs W) : HitEach π rs O :=
  ⟨fun r hr f hf x hx y hy => hH.1 r hr f hf x (hO hx) y (hO hy), fun r hr x hx => hH.2 r hr x (hO hx)⟩

theorem openSet_subset (rs : List (Row β α)) (l : List β) (V : Finset α) : openSet rs l V ⊆ V :=
  Finset.filter_subset _ _

/-- Theorem F. -/
theorem theorem_F (π w : Row β α → ℝ) (low high : List (Row β α)) (V : Finset α) (hgl : Good low)
    (hgh : Good high) (hH : HitEach π high V)
    (hπ : ∀ r ∈ high, 0 ≤ π r ∧ π r < 1 ∧ w r = -Real.log (1 - π r)) (s τ : ℝ)
    (hs : delta π high * Real.exp s ≤ 1)
    (htail : ∀ O ⊆ V, Ex high (fun l => if s < weightHit w high l O then 1 else 0) ≤ τ) :
    Ex low (fun l => (1 - delta π high * Real.exp s) ^ (X low l V)) - τ ≤ c (low ++ high) V ∧
      c (low ++ high) V ≤ Ex low (fun l => (1 - delta π high) ^ (X low l V)) := by
  rw [split_c]
  constructor
  · have h := Ex_mono low (fun l => (1 - delta π high * Real.exp s) ^ (X low l V) - τ)
      (fun l => c high (openSet low l V)) (by
        intro l _
        have hO := openSet_subset low l V
        have hk := K_left π w high (openSet low l V) s hgh (hitEach_subset π high V _ hO hH) hπ hs
        have := htail _ hO
        unfold X; linarith)
    rw [Ex_sub, Ex_const low hgl] at h
    exact h
  · apply Ex_mono
    intro l _
    have hO := openSet_subset low l V
    exact K_right high hgh _ (hitEach_subset π high V _ hO hH).1 (delta π high)
      (fun x hx => prod_share_of_hitEach π high V hgh hH x (hO hx))

theorem fixedSet_mono : ∀ (rs : List (Row β α)) (ps : List (Option β)) (V V' : Finset α), V' ⊆ V →
    fixedSet rs ps V' ⊆ fixedSet rs ps V
  | [], ps, V, V', h => by cases ps <;> simpa [fixedSet] using h
  | r :: rs, [], V, V', h => h
  | r :: rs, none :: ps, V, V', h => fixedSet_mono rs ps V V' h
  | r :: rs, some c :: ps, V, V', h => fixedSet_mono rs ps _ _ (Finset.filter_subset_filter _ h)

theorem openSet_fixed : ∀ (rs : List (Row β α)) (ps : List (Option β)) (l : List β) (V : Finset α),
    Supp (applyPins rs ps) l → openSet rs l V ⊆ fixedSet rs ps V
  | [], ps, l, V, _ => by cases ps <;> exact openSet_subset _ _ _
  | r :: rs, [], l, V, _ => openSet_subset _ _ _
  | r :: rs, none :: ps, [], V, h => by simp [applyPins, Supp] at h
  | r :: rs, none :: ps, f :: l, V, h => by
      simp only [applyPins, Supp] at h
      rw [openSet_cons]
      exact le_trans (openSet_fixed rs ps l _ h.2) (fixedSet_mono rs ps V _ (Finset.filter_subset _ _))
  | r :: rs, some c :: ps, [], V, h => by simp [applyPins, Supp] at h
  | r :: rs, some c :: ps, f :: l, V, h => by
      simp only [applyPins, Supp, pin, Finset.mem_singleton] at h
      obtain ⟨rfl, h⟩ := h
      rw [openSet_cons]
      simp only [fixedSet]
      exact openSet_fixed rs ps l _ h

/-- Theorem Z (abstract).  The low rows carry a class `ps`; the free low rows have the same share
`σ r` at every column of `V`. -/
theorem theorem_Z [DecidableEq β] (π w σ : Row β α → ℝ) (low high : List (Row β α)) (ps : List (Option β))
    (V : Finset α) (hgl : Good low) (hok : PinsOk low ps) (hσ : ∀ r ∈ low, ∀ x ∈ V, share r x = σ r)
    (hgh : Good high) (hH : HitEach π high V)
    (hπ : ∀ r ∈ high, 0 ≤ π r ∧ π r < 1 ∧ w r = -Real.log (1 - π r)) (s τ : ℝ)
    (hs : delta π high * Real.exp s < 1)
    (htail : ∀ O ⊆ fixedSet low ps V, Ex high (fun l => if s < weightHit w high l O then 1 else 0) ≤ τ) :
    classShare low ps * ((1 - delta π high * Real.exp s) ^
        (((fixedSet low ps V).card : ℝ) * freeProd σ low ps) - τ) ≤ c (low ++ high) V := by
  set a := 1 - delta π high * Real.exp s with ha
  have ha0 : 0 < a := by linarith
  rw [split_c]
  have h1 := Ex_ge_class low ps hok (fun l => c high (openSet low l V)) (fun l => c_nonneg _ _)
  have hgp := good_applyPins low ps hgl hok
  have h2 : Ex (applyPins low ps) (fun l => a ^ ((X (applyPins low ps) l V : ℕ) : ℝ)) - τ
      ≤ Ex (applyPins low ps) (fun l => c high (openSet low l V)) := by
    have := Ex_mono_supp (applyPins low ps) (fun l => a ^ ((X (applyPins low ps) l V : ℕ) : ℝ) - τ)
      (fun l => c high (openSet low l V)) (by
        intro l hl
        have hO := openSet_fixed low ps l V hl
        have hOV : openSet low l V ⊆ V := openSet_subset low l V
        have hk := K_left π w high (openSet low l V) s hgh (hitEach_subset π high V _ hOV hH) hπ hs.le
        have ht := htail _ hO
        rw [Real.rpow_natCast, X_applyPins]
        unfold X
        linarith)
    rwa [Ex_sub, Ex_const _ hgp] at this
  have h3 := Ex_jensen (applyPins low ps) hgp a ha0 (fun l => (X (applyPins low ps) l V : ℝ))
  rw [theorem_A_exact σ low ps V hσ] at h3
  have hcs := classShare_nonneg low ps
  calc classShare low ps * (a ^ (((fixedSet low ps V).card : ℝ) * freeProd σ low ps) - τ)
      ≤ classShare low ps * (Ex (applyPins low ps) (fun l => a ^ ((X (applyPins low ps) l V : ℕ) : ℝ)) - τ) :=
        mul_le_mul_of_nonneg_left (by linarith) hcs
    _ ≤ classShare low ps * Ex (applyPins low ps) (fun l => c high (openSet low l V)) :=
        mul_le_mul_of_nonneg_left h2 hcs
    _ ≤ _ := h1

/-! ## The machine -/

theorem coprime_of_primes (ps : List ℕ) (hprime : ∀ p ∈ ps, p.Prime) (hnd : ps.Nodup) :
    ps.Pairwise Nat.Coprime := by
  refine List.Pairwise.imp_of_mem ?_ hnd
  intro a b ha hb hab
  exact (Nat.coprime_primes (hprime a ha) (hprime b hb)).mpr hab

theorem good_map (rowOf : ℕ → Row ℕ ℤ) (hΦ : ∀ p, (rowOf p).Φ = range p) (ps : List ℕ)
    (hpos : ∀ p ∈ ps, 0 < p) : Good (ps.map rowOf) := by
  intro r hr
  obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hr
  rw [hΦ]; exact ⟨0, Finset.mem_range.mpr (hpos p hp)⟩

theorem c_eq_N (rowOf : ℕ → Row ℕ ℤ) (hΦ : ∀ p, (rowOf p).Φ = range p) (ps : List ℕ)
    (hpos : ∀ p ∈ ps, 0 < p) (hcop : ps.Pairwise Nat.Coprime) (V : Finset ℤ) :
    (Nwin rowOf ps V : ℝ) / ps.prod = c (ps.map rowOf) V := by
  rw [Nwin_div rowOf hΦ ps hpos hcop V]
  unfold c X
  apply Ex_congr
  intro l _
  simp [Finset.card_eq_zero]

/-- The high rows of the one-tooth machine above `m ≥ L - 1` strike the window `a .. a + L - 1`
each at `1/p` of their phases, with no phase on two columns. -/
theorem hitEach_tooth (ps : List ℕ) (hpos : ∀ p ∈ ps, 0 < p) (L : ℕ) (hpL : ∀ p ∈ ps, L ≤ p) (a : ℤ) :
    HitEach (fun r => 1 / (r.Φ.card : ℝ)) (ps.map toothRow) (Finset.Ico a (a + L)) := by
  constructor
  · intro r hr f _ x hx y hy hfx hfy
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hr
    exact tooth_one_each p L (hpL p hp) a f x y hx hy hfx hfy
  · intro r hr x _
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hr
    have hc : ((toothRow p).Φ.filter (fun f => (toothRow p).hit f x = true)).card = 1 :=
      tooth_hit_card p (hpos p hp) x
    rw [hc]
    have : (p : ℝ) ≠ 0 := by exact_mod_cast (hpos p hp).ne'
    simp only [toothRow, Finset.card_range]
    push_cast
    field_simp

theorem hitEach_twin (ps : List ℕ) (hprime : ∀ p ∈ ps, p.Prime) (h5 : ∀ p ∈ ps, 5 ≤ p) (L : ℕ)
    (hpL : ∀ p ∈ ps, 3 * L + 1 ≤ p) (a : ℤ) :
    HitEach (fun r => 2 / (r.Φ.card : ℝ)) (ps.map twinRow) (Finset.Ico a (a + L)) := by
  constructor
  · intro r hr f _ x hx y hy hfx hfy
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hr
    exact twin_one_each p L (hprime p hp) (h5 p hp) (hpL p hp) a f x y hx hy hfx hfy
  · intro r hr x _
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hr
    have hc : ((twinRow p).Φ.filter (fun f => (twinRow p).hit f x = true)).card = 2 :=
      twin_hit_card p (hprime p hp) (h5 p hp) x
    rw [hc]
    have : (p : ℝ) ≠ 0 := by exact_mod_cast (hprime p hp).pos.ne'
    simp only [twinRow, Finset.card_range]
    push_cast
    field_simp

theorem delta_tooth (ps : List ℕ) :
    delta (fun r => 1 / (r.Φ.card : ℝ)) (ps.map toothRow) = (ps.map (fun p : ℕ => 1 - 1 / (p : ℝ))).prod := by
  unfold delta
  rw [List.map_map]
  congr 1
  apply List.map_congr_left
  intro p _
  simp [toothRow]

theorem delta_twin (ps : List ℕ) :
    delta (fun r => 2 / (r.Φ.card : ℝ)) (ps.map twinRow) = (ps.map (fun p : ℕ => 1 - 2 / (p : ℝ))).prod := by
  unfold delta
  rw [List.map_map]
  congr 1
  apply List.map_congr_left
  intro p _
  simp [twinRow]

/-- Theorem F, one tooth.  Rows `low ++ high`, distinct primes, the high rows above `m`, `m + 1 ≥ L`,
`m ≥ 1`; the window of `L` consecutive columns; `δ1` the product of `1 - 1/p` over the high rows. -/
theorem theorem_F_tooth (low high : List ℕ) (hprime : ∀ p ∈ low ++ high, p.Prime) (hnd : (low ++ high).Nodup)
    (m L : ℕ) (hm : 1 ≤ m) (hmL : L ≤ m + 1) (hpm : ∀ p ∈ high, m < p) (a : ℤ) (s : ℝ)
    (hs : (high.map (fun p : ℕ => 1 - 1 / (p : ℝ))).prod * Real.exp s ≤ 1) :
    (∑ t ∈ range low.prod, (1 - (high.map (fun p : ℕ => 1 - 1 / (p : ℝ))).prod * Real.exp s) ^
        (Xs toothRow low (Finset.Ico a (a + L)) t)) / low.prod
        - Real.exp (-(m : ℝ) * s + (Real.exp 1 - 1) * L)
      ≤ (Nwin toothRow (low ++ high) (Finset.Ico a (a + L)) : ℝ) / (low ++ high).prod ∧
    (Nwin toothRow (low ++ high) (Finset.Ico a (a + L)) : ℝ) / (low ++ high).prod
      ≤ (∑ t ∈ range low.prod, (1 - (high.map (fun p : ℕ => 1 - 1 / (p : ℝ))).prod) ^
        (Xs toothRow low (Finset.Ico a (a + L)) t)) / low.prod := by
  have hpos : ∀ p ∈ low ++ high, 0 < p := fun p hp => (hprime p hp).pos
  have hposl : ∀ p ∈ low, 0 < p := fun p hp => hpos p (List.mem_append_left _ hp)
  have hposh : ∀ p ∈ high, 0 < p := fun p hp => hpos p (List.mem_append_right _ hp)
  have hcop := coprime_of_primes _ hprime hnd
  have hcopl : low.Pairwise Nat.Coprime :=
    coprime_of_primes low (fun p hp => hprime p (List.mem_append_left _ hp)) (List.Nodup.of_append_left hnd)
  have hndh : high.Nodup := List.Nodup.of_append_right hnd
  rw [c_eq_N toothRow (fun p => rfl) _ hpos hcop, List.map_append,
    mean_pow toothRow (fun p => rfl) low hposl hcopl, mean_pow toothRow (fun p => rfl) low hposl hcopl,
    ← delta_tooth]
  set V := Finset.Ico a (a + L)
  have hH := hitEach_tooth high hposh L (fun p hp => by have := hpm p hp; omega) a
  have hF := theorem_F (fun r => 1 / (r.Φ.card : ℝ)) (fun r => -Real.log (1 - 1 / (r.Φ.card : ℝ)))
    (low.map toothRow) (high.map toothRow) V (good_map toothRow (fun p => rfl) low hposl)
    (good_map toothRow (fun p => rfl) high hposh) hH (by
      intro r hr
      obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hr
      have : (1 : ℝ) < p := by exact_mod_cast (hprime p (List.mem_append_right _ hp)).one_lt
      refine ⟨by simp only [toothRow, Finset.card_range]; positivity,
        by simp only [toothRow, Finset.card_range]; rw [div_lt_one (by linarith)]; exact this, rfl⟩) s
    (Real.exp (-(m : ℝ) * s + (Real.exp 1 - 1) * L)) (by rw [delta_tooth]; exact hs) (by
      intro O hO
      have ht := tail_tooth (fun r => 1 / (r.Φ.card : ℝ)) (fun r => -Real.log (1 - 1 / (r.Φ.card : ℝ)))
        toothRow high hndh m hm hpm O (good_map toothRow (fun p => rfl) high hposh)
        (hitEach_subset _ _ V O hO hH) (fun p _ => by simp [toothRow]) (fun p _ => by simp [toothRow]) s
      refine le_trans ht (Real.exp_le_exp.mpr ?_)
      have hc : (O.card : ℝ) ≤ L := by
        have := Finset.card_le_card hO
        simp only [V, Int.card_Ico, add_sub_cancel_left, Int.toNat_natCast] at this
        exact_mod_cast this
      have he1 : (0 : ℝ) ≤ Real.exp 1 - 1 := by linarith [Real.add_one_le_exp (1:ℝ)]
      nlinarith)
  exact hF

/-- Theorem Z, one tooth.  Rows `low ++ high`, distinct primes; the class of the starts `s ≡ s0`
modulo every row of `R` (rows of `low`); the free low rows and the high rows above `m`, `m + 1 ≥ L`,
`m ≥ 1`; `C` the columns of the window that no row of `R` divides; `δ2` the product of `1 - 1/p` over
the free low rows, `δ1` over the high rows; `δ1 e^s < 1`. -/
theorem theorem_Z_tooth (low high : List ℕ) (hprime : ∀ p ∈ low ++ high, p.Prime)
    (hnd : (low ++ high).Nodup) (R : Finset ℕ) (s0 : ℕ) (m L : ℕ) (hm : 1 ≤ m) (hmL : L ≤ m + 1)
    (hpm : ∀ p ∈ high, m < p) (a : ℤ) (s : ℝ)
    (hs : (high.map (fun p : ℕ => 1 - 1 / (p : ℝ))).prod * Real.exp s < 1) :
    (low.map (fun p => if p ∈ R then 1 / (p : ℝ) else 1)).prod
        * ((1 - (high.map (fun p : ℕ => 1 - 1 / (p : ℝ))).prod * Real.exp s) ^
            ((((Finset.Ico a (a + L)).filter (fun x => ∀ p ∈ low, p ∈ R → ¬ (p : ℤ) ∣ (s0 : ℤ) + x)).card : ℝ)
              * (low.map (fun p => if p ∈ R then 1 else 1 - 1 / (p : ℝ))).prod)
          - Real.exp (-(m : ℝ) * s + (Real.exp 1 - 1)
              * (((Finset.Ico a (a + L)).filter (fun x => ∀ p ∈ low, p ∈ R → ¬ (p : ℤ) ∣ (s0 : ℤ) + x)).card : ℝ)))
      ≤ (Nwin toothRow (low ++ high) (Finset.Ico a (a + L)) : ℝ) / (low ++ high).prod := by
  have hpos : ∀ p ∈ low ++ high, 0 < p := fun p hp => (hprime p hp).pos
  have hposl : ∀ p ∈ low, 0 < p := fun p hp => hpos p (List.mem_append_left _ hp)
  have hposh : ∀ p ∈ high, 0 < p := fun p hp => hpos p (List.mem_append_right _ hp)
  have hcop := coprime_of_primes _ hprime hnd
  have hndh : high.Nodup := List.Nodup.of_append_right hnd
  rw [c_eq_N toothRow (fun p => rfl) _ hpos hcop, List.map_append]
  have hfp : freeProd (fun r => 1 - 1 / (r.Φ.card : ℝ)) (low.map toothRow) (pinsOf R s0 low)
      = (low.map (fun p => if p ∈ R then 1 else 1 - 1 / (p : ℝ))).prod := by
    rw [freeProd_pinsOf]; congr 1; apply List.map_congr_left; intro p _; simp [toothRow]
  · set V := Finset.Ico a (a + L)
    set FS := fixedSet (low.map toothRow) (pinsOf R s0 low) V
    have hH := hitEach_tooth high hposh L (fun p hp => by have := hpm p hp; omega) a
    have hσ : ∀ r ∈ low.map toothRow, ∀ x ∈ V, share r x = 1 - 1 / (r.Φ.card : ℝ) := by
      intro r hr x _
      obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hr
      rw [share_tooth p (hposl p hp) x]; simp [toothRow]
    have hZ := theorem_Z (fun r => 1 / (r.Φ.card : ℝ)) (fun r => -Real.log (1 - 1 / (r.Φ.card : ℝ)))
      (fun r => 1 - 1 / (r.Φ.card : ℝ)) (low.map toothRow) (high.map toothRow) (pinsOf R s0 low) V
      (good_map toothRow (fun p => rfl) low hposl) (pinsOk_pinsOf toothRow (fun p => rfl) R s0 low hposl)
      hσ (good_map toothRow (fun p => rfl) high hposh) hH (by
        intro r hr
        obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hr
        have : (1 : ℝ) < p := by exact_mod_cast (hprime p (List.mem_append_right _ hp)).one_lt
        refine ⟨by simp only [toothRow, Finset.card_range]; positivity,
          by simp only [toothRow, Finset.card_range]; rw [div_lt_one (by linarith)]; exact this, rfl⟩) s
      (Real.exp (-(m : ℝ) * s + (Real.exp 1 - 1) * (FS.card : ℝ))) (by rw [delta_tooth]; exact hs) (by
        intro O hO
        have hOV : O ⊆ V := le_trans hO (by
          rw [fixedSet_tooth]; exact Finset.filter_subset _ _)
        have ht := tail_tooth (fun r => 1 / (r.Φ.card : ℝ)) (fun r => -Real.log (1 - 1 / (r.Φ.card : ℝ)))
          toothRow high hndh m hm hpm O (good_map toothRow (fun p => rfl) high hposh)
          (hitEach_subset _ _ V O hOV hH) (fun p _ => by simp [toothRow]) (fun p _ => by simp [toothRow]) s
        refine le_trans ht (Real.exp_le_exp.mpr ?_)
        have hc : (O.card : ℝ) ≤ FS.card := by exact_mod_cast Finset.card_le_card hO
        have he1 : (0 : ℝ) ≤ Real.exp 1 - 1 := by linarith [Real.add_one_le_exp (1:ℝ)]
        nlinarith)
    rw [classShare_pinsOf toothRow (fun p => rfl) R s0 low, hfp, delta_tooth] at hZ
    simp only [FS] at hZ
    rw [fixedSet_tooth] at hZ
    exact hZ

/-- The fixed columns of the class, two teeth. -/
theorem fixedSet_twin (R : Finset ℕ) (s0 : ℕ) (ps : List ℕ) (V : Finset ℤ) :
    fixedSet (ps.map twinRow) (pinsOf R s0 ps) V
      = V.filter (fun x => ∀ p ∈ ps, p ∈ R →
          ¬ ((p : ℤ) ∣ 6 * ((s0 : ℤ) + x) - 1 ∨ (p : ℤ) ∣ 6 * ((s0 : ℤ) + x) + 1)) := by
  rw [fixedSet_pinsOf]
  apply Finset.filter_congr
  intro x _
  simp only [twinRow, decide_eq_false_iff_not, sub_eq_add_neg, dvd_mod_add_iff6]

/-- Theorem Z2, two teeth.  Rows `low ++ high`, distinct primes `≥ 5`; the class of `s0` on the rows
of `R`; the high rows above `m`, `m ≥ 3 L`, `m ≥ 2`; `δ1` the product of `1 - 2/p` over the high
rows, `δ2` over the free low rows; `δ1 e^s < 1`. -/
theorem theorem_Z_twin (low high : List ℕ) (hprime : ∀ p ∈ low ++ high, p.Prime)
    (h5 : ∀ p ∈ low ++ high, 5 ≤ p) (hnd : (low ++ high).Nodup) (R : Finset ℕ) (s0 : ℕ) (m L : ℕ)
    (hm : 2 ≤ m) (hmL : 3 * L ≤ m) (hpm : ∀ p ∈ high, m < p) (a : ℤ) (s : ℝ)
    (hs : (high.map (fun p : ℕ => 1 - 2 / (p : ℝ))).prod * Real.exp s < 1) :
    (low.map (fun p => if p ∈ R then 1 / (p : ℝ) else 1)).prod
        * ((1 - (high.map (fun p : ℕ => 1 - 2 / (p : ℝ))).prod * Real.exp s) ^
            ((((Finset.Ico a (a + L)).filter (fun x => ∀ p ∈ low, p ∈ R →
                ¬ ((p : ℤ) ∣ 6 * ((s0 : ℤ) + x) - 1 ∨ (p : ℤ) ∣ 6 * ((s0 : ℤ) + x) + 1))).card : ℝ)
              * (low.map (fun p => if p ∈ R then 1 else 1 - 2 / (p : ℝ))).prod)
          - Real.exp (-(((m : ℝ) - 1) / 2) * s + 2 * (Real.exp 1 - 1)
              * (((Finset.Ico a (a + L)).filter (fun x => ∀ p ∈ low, p ∈ R →
                ¬ ((p : ℤ) ∣ 6 * ((s0 : ℤ) + x) - 1 ∨ (p : ℤ) ∣ 6 * ((s0 : ℤ) + x) + 1))).card : ℝ)))
      ≤ (Nwin twinRow (low ++ high) (Finset.Ico a (a + L)) : ℝ) / (low ++ high).prod := by
  have hpos : ∀ p ∈ low ++ high, 0 < p := fun p hp => (hprime p hp).pos
  have hposl : ∀ p ∈ low, 0 < p := fun p hp => hpos p (List.mem_append_left _ hp)
  have hposh : ∀ p ∈ high, 0 < p := fun p hp => hpos p (List.mem_append_right _ hp)
  have hcop := coprime_of_primes _ hprime hnd
  have hndh : high.Nodup := List.Nodup.of_append_right hnd
  rw [c_eq_N twinRow (fun p => rfl) _ hpos hcop, List.map_append]
  have hfp : freeProd (fun r => 1 - 2 / (r.Φ.card : ℝ)) (low.map twinRow) (pinsOf R s0 low)
      = (low.map (fun p => if p ∈ R then 1 else 1 - 2 / (p : ℝ))).prod := by
    rw [freeProd_pinsOf]; congr 1; apply List.map_congr_left; intro p _; simp [twinRow]
  · set V := Finset.Ico a (a + L)
    set FS := fixedSet (low.map twinRow) (pinsOf R s0 low) V
    have hH := hitEach_twin high (fun p hp => hprime p (List.mem_append_right _ hp))
      (fun p hp => h5 p (List.mem_append_right _ hp)) L (fun p hp => by have := hpm p hp; omega) a
    have hσ : ∀ r ∈ low.map twinRow, ∀ x ∈ V, share r x = 1 - 2 / (r.Φ.card : ℝ) := by
      intro r hr x _
      obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hr
      rw [share_twin p (hprime p (List.mem_append_left _ hp)) (h5 p (List.mem_append_left _ hp)) x]
      simp [twinRow]
    have hZ := theorem_Z (fun r => 2 / (r.Φ.card : ℝ)) (fun r => -Real.log (1 - 2 / (r.Φ.card : ℝ)))
      (fun r => 1 - 2 / (r.Φ.card : ℝ)) (low.map twinRow) (high.map twinRow) (pinsOf R s0 low) V
      (good_map twinRow (fun p => rfl) low hposl) (pinsOk_pinsOf twinRow (fun p => rfl) R s0 low hposl)
      hσ (good_map twinRow (fun p => rfl) high hposh) hH (by
        intro r hr
        obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hr
        have : (5 : ℝ) ≤ p := by exact_mod_cast h5 p (List.mem_append_right _ hp)
        refine ⟨by simp only [twinRow, Finset.card_range]; positivity,
          by simp only [twinRow, Finset.card_range]; rw [div_lt_one (by linarith)]; linarith, rfl⟩) s
      (Real.exp (-(((m : ℝ) - 1) / 2) * s + 2 * (Real.exp 1 - 1) * (FS.card : ℝ)))
      (by rw [delta_twin]; exact hs) (by
        intro O hO
        have hOV : O ⊆ V := le_trans hO (by
          rw [fixedSet_twin]; exact Finset.filter_subset _ _)
        have ht := tail_twin (fun r => 2 / (r.Φ.card : ℝ)) (fun r => -Real.log (1 - 2 / (r.Φ.card : ℝ)))
          twinRow high hndh m hm hpm O (good_map twinRow (fun p => rfl) high hposh)
          (hitEach_subset _ _ V O hOV hH) (fun p _ => by simp [twinRow]) (fun p _ => by simp [twinRow]) s
        refine le_trans ht (Real.exp_le_exp.mpr ?_)
        have hc : (O.card : ℝ) ≤ FS.card := by exact_mod_cast Finset.card_le_card hO
        have he1 : (0 : ℝ) ≤ Real.exp 1 - 1 := by linarith [Real.add_one_le_exp (1:ℝ)]
        nlinarith)
    rw [classShare_pinsOf twinRow (fun p => rfl) R s0 low, hfp, delta_twin] at hZ
    simp only [FS] at hZ
    rw [fixedSet_twin] at hZ
    exact hZ

/-! ## The instances in conditional form -/

/-- The instance form of theorem Z, one tooth: on a machine `low ++ high` of distinct primes, if the
explicit lower bound of theorem Z exceeds `(1 - d)^L` (`d` the product of `1 - 1/p` over all the rows),
then `N(L) > P (1 - d)^L`.  The numbers that enter (the count `C`, the products over the rows, `s`)
are hypotheses here; at the instances of sessions 54 and 56 they come from the sieve and from the
bounds of Rosser and Schoenfeld. -/
theorem exceeds_of_Z_tooth (low high : List ℕ) (hprime : ∀ p ∈ low ++ high, p.Prime)
    (hnd : (low ++ high).Nodup) (R : Finset ℕ) (s0 : ℕ) (m L : ℕ) (hm : 1 ≤ m) (hmL : L ≤ m + 1)
    (hpm : ∀ p ∈ high, m < p) (a : ℤ) (s : ℝ)
    (hs : (high.map (fun p : ℕ => 1 - 1 / (p : ℝ))).prod * Real.exp s < 1)
    (hnum : (1 - ((low ++ high).map (fun p : ℕ => 1 - 1 / (p : ℝ))).prod) ^ L
      < (low.map (fun p => if p ∈ R then 1 / (p : ℝ) else 1)).prod
        * ((1 - (high.map (fun p : ℕ => 1 - 1 / (p : ℝ))).prod * Real.exp s) ^
            ((((Finset.Ico a (a + L)).filter (fun x => ∀ p ∈ low, p ∈ R → ¬ (p : ℤ) ∣ (s0 : ℤ) + x)).card : ℝ)
              * (low.map (fun p => if p ∈ R then 1 else 1 - 1 / (p : ℝ))).prod)
          - Real.exp (-(m : ℝ) * s + (Real.exp 1 - 1)
              * (((Finset.Ico a (a + L)).filter (fun x => ∀ p ∈ low, p ∈ R → ¬ (p : ℤ) ∣ (s0 : ℤ) + x)).card : ℝ)))) :
    (1 - ((low ++ high).map (fun p : ℕ => 1 - 1 / (p : ℝ))).prod) ^ L
      < (Nwin toothRow (low ++ high) (Finset.Ico a (a + L)) : ℝ) / (low ++ high).prod :=
  lt_of_lt_of_le hnum (theorem_Z_tooth low high hprime hnd R s0 m L hm hmL hpm a s hs)

/-- The instance form of theorem Z2, two teeth. -/
theorem exceeds_of_Z_twin (low high : List ℕ) (hprime : ∀ p ∈ low ++ high, p.Prime)
    (h5 : ∀ p ∈ low ++ high, 5 ≤ p) (hnd : (low ++ high).Nodup) (R : Finset ℕ) (s0 : ℕ) (m L : ℕ)
    (hm : 2 ≤ m) (hmL : 3 * L ≤ m) (hpm : ∀ p ∈ high, m < p) (a : ℤ) (s : ℝ)
    (hs : (high.map (fun p : ℕ => 1 - 2 / (p : ℝ))).prod * Real.exp s < 1)
    (hnum : (1 - ((low ++ high).map (fun p : ℕ => 1 - 2 / (p : ℝ))).prod) ^ L
      < (low.map (fun p => if p ∈ R then 1 / (p : ℝ) else 1)).prod
        * ((1 - (high.map (fun p : ℕ => 1 - 2 / (p : ℝ))).prod * Real.exp s) ^
            ((((Finset.Ico a (a + L)).filter (fun x => ∀ p ∈ low, p ∈ R →
                ¬ ((p : ℤ) ∣ 6 * ((s0 : ℤ) + x) - 1 ∨ (p : ℤ) ∣ 6 * ((s0 : ℤ) + x) + 1))).card : ℝ)
              * (low.map (fun p => if p ∈ R then 1 else 1 - 2 / (p : ℝ))).prod)
          - Real.exp (-(((m : ℝ) - 1) / 2) * s + 2 * (Real.exp 1 - 1)
              * (((Finset.Ico a (a + L)).filter (fun x => ∀ p ∈ low, p ∈ R →
                ¬ ((p : ℤ) ∣ 6 * ((s0 : ℤ) + x) - 1 ∨ (p : ℤ) ∣ 6 * ((s0 : ℤ) + x) + 1))).card : ℝ)))) :
    (1 - ((low ++ high).map (fun p : ℕ => 1 - 2 / (p : ℝ))).prod) ^ L
      < (Nwin twinRow (low ++ high) (Finset.Ico a (a + L)) : ℝ) / (low ++ high).prod :=
  lt_of_lt_of_le hnum (theorem_Z_twin low high hprime h5 hnd R s0 m L hm hmL hpm a s hs)

end LineS
