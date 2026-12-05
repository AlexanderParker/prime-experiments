import LineSK5Step

/-!
# Line S, K7 (part 2): C3, the row with a shared phase, and C2, the closure

* `pow_drop`: `z^Y - z^(Y+k+1) = (k+1)(1-z) z^(Y+k) + (1-z)^2 Σ_(j<k) (j+1) z^(Y+j)`.
* `C3_window`: one window with `X` openings; the phase `c` of the row strikes `m c ≤ X` of them,
  `Σ m = t X`; with `w = z + t (1 - z)/r`:
  `(1/r) Σ_c z^(X - m_c) = w^X - IS + SH`,
  `IS = w^X - z^X - (t X (1 - z)/r) z^(X-1)`, `SH = ((1-z)^2/r) Σ_c Σ_(j < m_c - 1) (j+1) z^(X - m_c + j)`.
* `IS_nonneg`: `IS ≥ 0` for `z, w ≥ 0` (the tangent of `x^X`); `SH ≥ 0` for `z ≥ 0`; `SH = 0` when
  every `m_c ≤ 1`.
* `C3_mean`: the machine `M ++ [r]`: `E_(M+r) z^X = E_M (w^X - IS + SH)`.
* `C2_le`: the closure for `0 ≤ z ≤ 1`: rows `U` that each strike every column of the window at the share
  `π u` with no phase on two columns: `E_(T ++ U) z^X ≤ E_T (1 - δ_U (1 - z))^(X_T)`.
* `C2_ge`: the same for `z ≥ 1`.

Prior art: negative association (Joag-Dev and Proschan 1983); Bernoulli's inequality.
-/

open Finset

namespace LineS

variable {β α : Type} [DecidableEq α]

theorem pow_drop (z : ℝ) (Y : ℕ) : ∀ k : ℕ,
    z ^ Y - z ^ (Y + k + 1) = ((k : ℝ) + 1) * (1 - z) * z ^ (Y + k)
      + (1 - z) ^ 2 * ∑ j ∈ range k, ((j : ℝ) + 1) * z ^ (Y + j)
  | 0 => by simp; ring
  | k + 1 => by
      have ih := pow_drop z Y k
      rw [Finset.sum_range_succ]
      have e1 : z ^ (Y + (k + 1) + 1) = z ^ (Y + k) * z ^ 2 := by ring
      have e2 : z ^ (Y + (k + 1)) = z ^ (Y + k) * z := by ring
      have e3 : z ^ (Y + k + 1) = z ^ (Y + k) * z := by ring
      rw [e1, e2]
      rw [e3] at ih
      push_cast
      nlinarith [ih]

/-- The one-row identity: `z^(X - m) = z^X + m (1 - z) z^(X - 1) + (1-z)^2 Σ_(j < m - 1) (j+1) z^(X - m + j)`. -/
theorem pow_drop' (z : ℝ) (X m : ℕ) (hm : m ≤ X) :
    z ^ (X - m) = z ^ X + (m : ℝ) * (1 - z) * z ^ (X - 1)
      + (1 - z) ^ 2 * ∑ j ∈ range (m - 1), ((j : ℝ) + 1) * z ^ (X - m + j) := by
  rcases Nat.eq_zero_or_pos m with rfl | hm0
  · simp
  obtain ⟨k, rfl⟩ : ∃ k, m = k + 1 := ⟨m - 1, by omega⟩
  have h := pow_drop z (X - (k + 1)) k
  have e1 : X - (k + 1) + k + 1 = X := by omega
  have e2 : X - (k + 1) + k = X - 1 := by omega
  rw [e1, e2] at h
  simp only [Nat.add_sub_cancel]
  push_cast
  linarith

/-- C3 for one window. -/
theorem C3_window (z t : ℝ) (X : ℕ) (Φ : Finset β) (m : β → ℕ) (hm : ∀ c ∈ Φ, m c ≤ X)
    (hsum : ∑ c ∈ Φ, (m c : ℝ) = t * X) (hr : Φ.card ≠ 0) :
    (∑ c ∈ Φ, z ^ (X - m c)) / Φ.card
      = (z + t * (1 - z) / Φ.card) ^ X
        - ((z + t * (1 - z) / Φ.card) ^ X - z ^ X - t * X * (1 - z) / Φ.card * z ^ (X - 1))
        + (1 - z) ^ 2 / Φ.card * ∑ c ∈ Φ, ∑ j ∈ range (m c - 1), ((j : ℝ) + 1) * z ^ (X - m c + j) := by
  have hr' : (Φ.card : ℝ) ≠ 0 := by exact_mod_cast hr
  rw [Finset.sum_congr rfl (fun c hc => pow_drop' z X (m c) (hm c hc))]
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul,
    ← Finset.sum_mul, ← Finset.sum_mul, hsum, ← Finset.mul_sum]
  field_simp
  ring

/-- The tangent of `x ↦ x^n` at `b ≥ 0` lies below the curve on `[0, ∞)`. -/
theorem pow_tangent (a b : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b) (n : ℕ) :
    b ^ n + n * (a - b) * b ^ (n - 1) ≤ a ^ n := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp
  obtain ⟨k, rfl⟩ : ∃ k, n = k + 1 := ⟨n - 1, by omega⟩
  simp only [Nat.add_sub_cancel]
  push_cast
  have key : ∀ j : ℕ, b ^ (j + 1) + ((j : ℝ) + 1) * (a - b) * b ^ j ≤ a ^ (j + 1) := by
    intro j
    induction j with
    | zero => simp
    | succ j ih =>
        have h1 := mul_le_mul_of_nonneg_left ih ha
        have e : a * b ^ (j + 1) + ((j : ℝ) + 1) * (a - b) * (a * b ^ j)
            - (b ^ (j + 1 + 1) + (((j + 1 : ℕ) : ℝ) + 1) * (a - b) * b ^ (j + 1))
            = ((j : ℝ) + 1) * (a - b) ^ 2 * b ^ j := by push_cast; ring
        have hnn : 0 ≤ ((j : ℝ) + 1) * (a - b) ^ 2 * b ^ j := by positivity
        have e2 : a * (b ^ (j + 1) + ((j : ℝ) + 1) * (a - b) * b ^ j)
            = a * b ^ (j + 1) + ((j : ℝ) + 1) * (a - b) * (a * b ^ j) := by ring
        have e3 : a * a ^ (j + 1) = a ^ (j + 1 + 1) := by ring
        linarith
  exact key k

/-- `IS ≥ 0`. -/
theorem IS_nonneg (z w : ℝ) (hz : 0 ≤ z) (hw : 0 ≤ w) (X : ℕ) :
    0 ≤ w ^ X - z ^ X - X * (w - z) * z ^ (X - 1) := by
  have := pow_tangent w z hw hz X
  linarith

/-- `SH ≥ 0` for `z ≥ 0`. -/
theorem SH_nonneg (z : ℝ) (hz : 0 ≤ z) (n : ℝ) (hn : 0 ≤ n) (X : ℕ) (Φ : Finset β) (m : β → ℕ) :
    0 ≤ (1 - z) ^ 2 / n * ∑ c ∈ Φ, ∑ j ∈ range (m c - 1), ((j : ℝ) + 1) * z ^ (X - m c + j) := by
  apply mul_nonneg (div_nonneg (sq_nonneg _) hn)
  apply Finset.sum_nonneg; intro c _
  apply Finset.sum_nonneg; intro j _
  positivity

/-- `SH = 0` when no phase strikes two openings. -/
theorem SH_zero (z : ℝ) (n : ℝ) (X : ℕ) (Φ : Finset β) (m : β → ℕ) (h : ∀ c ∈ Φ, m c ≤ 1) :
    (1 - z) ^ 2 / n * ∑ c ∈ Φ, ∑ j ∈ range (m c - 1), ((j : ℝ) + 1) * z ^ (X - m c + j) = 0 := by
  rw [Finset.sum_eq_zero (fun c hc => by rw [show m c - 1 = 0 by have := h c hc; omega]; simp)]
  simp

/-- C3 on the machine `M ++ [r]`: the row `r` strikes every column of `V` at `t` of its phases. -/
theorem C3_mean (M : List (Row β α)) (r : Row β α) (V : Finset α) (z t : ℝ) (hr : r.Φ.card ≠ 0)
    (ht : ∀ x ∈ V, ((r.Φ.filter (fun c => r.hit c x = true)).card : ℝ) = t) :
    Ex (M ++ [r]) (fun l => z ^ (X (M ++ [r]) l V))
      = Ex M (fun l =>
          (z + t * (1 - z) / r.Φ.card) ^ (X M l V)
          - ((z + t * (1 - z) / r.Φ.card) ^ (X M l V) - z ^ (X M l V)
              - t * (X M l V) * (1 - z) / r.Φ.card * z ^ (X M l V - 1))
          + (1 - z) ^ 2 / r.Φ.card * ∑ c ∈ r.Φ, ∑ j ∈ range (((openSet M l V).filter
              (fun x => r.hit c x = true)).card - 1),
              ((j : ℝ) + 1) * z ^ (X M l V - ((openSet M l V).filter (fun x => r.hit c x = true)).card + j)) := by
  rw [Ex_append]
  apply Ex_congr
  intro l hl
  set O := openSet M l V
  set m : β → ℕ := fun c => (O.filter (fun x => r.hit c x = true)).card
  have hX : ∀ c, X (M ++ [r]) (l ++ [c]) V = X M l V - m c := by
    intro c
    unfold X
    rw [openSet_append M [r] l [c] V hl]
    have hsplit := Finset.card_filter_add_card_filter_not (s := O) (fun x => r.hit c x = true)
    have e : openSet [r] [c] O = O.filter (fun x => ¬ r.hit c x = true) := by
      unfold openSet; apply Finset.filter_congr; intro x _; simp [opn]
    rw [e]
    simp only [m]
    show (O.filter (fun x => ¬ r.hit c x = true)).card = O.card - (O.filter (fun x => r.hit c x = true)).card
    omega
  have hm : ∀ c ∈ r.Φ, m c ≤ X M l V := fun c _ => Finset.card_filter_le _ _
  have hsum : ∑ c ∈ r.Φ, (m c : ℝ) = t * X M l V := by
    simp only [m]
    have : ∑ c ∈ r.Φ, ((O.filter (fun x => r.hit c x = true)).card : ℝ)
        = ∑ x ∈ O, ((r.Φ.filter (fun c => r.hit c x = true)).card : ℝ) := by
      simp only [← Finset.sum_boole]
      exact Finset.sum_comm
    rw [this, Finset.sum_congr rfl (fun x hx => ht x (openSet_subset M l V hx)), Finset.sum_const,
      nsmul_eq_mul]
    unfold X; ring
  have := C3_window z t (X M l V) r.Φ m hm hsum hr
  simp only [Ex]
  rw [Finset.sum_congr rfl (fun c _ => by rw [hX c])]
  exact this

/-! ## C2, the closure -/

theorem pow_card_open (U : List (Row β α)) (l : List β) (O : Finset α) (z : ℝ) :
    z ^ (openSet U l O).card = ∏ x ∈ O, (z + (1 - z) * (if opn U l x = true then 0 else 1)) := by
  rw [Finset.prod_congr rfl (fun x _ => by
    show z + (1 - z) * (if opn U l x = true then 0 else 1) = if opn U l x = true then z else 1
    split_ifs <;> ring)]
  rw [Finset.prod_ite, Finset.prod_const, Finset.prod_const_one, mul_one]
  rfl

theorem prod_struck (U : List (Row β α)) (l : List β) (S : Finset α) :
    ∏ x ∈ S, (if opn U l x = true then (0 : ℝ) else 1) = if openSet U l S = ∅ then 1 else 0 := by
  by_cases h : openSet U l S = ∅
  · rw [if_pos h]
    apply Finset.prod_eq_one
    intro x hx
    have : x ∉ openSet U l S := by rw [h]; simp
    unfold openSet at this
    rw [Finset.mem_filter] at this
    simp only [hx, true_and] at this
    simp [this]
  · rw [if_neg h]
    obtain ⟨x, hx⟩ := Finset.nonempty_iff_ne_empty.mpr h
    unfold openSet at hx
    rw [Finset.mem_filter] at hx
    exact Finset.prod_eq_zero hx.1 (by simp [hx.2])

/-- C2 for `0 ≤ z ≤ 1`, one set of columns `O`: the rows `U` strike it at most as much as independent
strikes of each column at the share `1 - δ`. -/
theorem C2_inner_le (U : List (Row β α)) (hg : Good U) (O : Finset α) (hO : OneEach U O) (δ : ℝ)
    (hδ : ∀ x ∈ O, (U.map (fun r => share r x)).prod = δ) (z : ℝ) (hz0 : 0 ≤ z) (hz1 : z ≤ 1) :
    Ex U (fun l => z ^ (openSet U l O).card) ≤ (1 - δ * (1 - z)) ^ O.card := by
  have e1 : ∀ l, z ^ (openSet U l O).card = ∑ S ∈ O.powerset, (1 - z) ^ S.card * z ^ (O \ S).card
      * (if openSet U l S = ∅ then 1 else 0) := by
    intro l
    rw [pow_card_open]
    rw [show (∏ x ∈ O, (z + (1 - z) * (if opn U l x = true then (0:ℝ) else 1)))
        = ∏ x ∈ O, ((1 - z) * (if opn U l x = true then (0:ℝ) else 1) + z) from
        Finset.prod_congr rfl (fun x _ => by ring)]
    rw [Finset.prod_add]
    apply Finset.sum_congr rfl
    intro S _
    rw [Finset.prod_mul_distrib, Finset.prod_const, Finset.prod_const, prod_struck]
    ring
  rw [Ex_congr U _ _ (fun l _ => e1 l), Ex_sum]
  have hbound : ∀ S ∈ O.powerset, Ex U (fun l => (1 - z) ^ S.card * z ^ (O \ S).card
      * (if openSet U l S = ∅ then 1 else 0)) ≤ (1 - z) ^ S.card * z ^ (O \ S).card * (1 - δ) ^ S.card := by
    intro S hS
    rw [Finset.mem_powerset] at hS
    rw [Ex_smul]
    apply mul_le_mul_of_nonneg_left _ (by positivity)
    exact K_right U hg S (fun r hr f hf x hx y hy => hO r hr f hf x (hS hx) y (hS hy)) δ
      (fun x hx => hδ x (hS hx))
  refine le_trans (Finset.sum_le_sum hbound) (le_of_eq ?_)
  rw [show (1 - δ * (1 - z)) = (1 - z) * (1 - δ) + z by ring]
  rw [show ((1 - z) * (1 - δ) + z) ^ O.card = ∏ x ∈ O, ((1 - z) * (1 - δ) + z) by rw [Finset.prod_const],
    Finset.prod_add]
  apply Finset.sum_congr rfl
  intro S _
  rw [Finset.prod_const, Finset.prod_const, mul_pow]
  ring

/-- C2 for `0 ≤ z ≤ 1`: `E_(T ++ U) z^X ≤ E_T (1 - δ_U (1 - z))^(X_T)`. -/
theorem C2_le (π : Row β α → ℝ) (T U : List (Row β α)) (V : Finset α) (hgU : Good U)
    (hH : HitEach π U V) (z : ℝ) (hz0 : 0 ≤ z) (hz1 : z ≤ 1) :
    Ex (T ++ U) (fun l => z ^ (X (T ++ U) l V)) ≤ Ex T (fun l => (1 - delta π U * (1 - z)) ^ (X T l V)) := by
  rw [Ex_append]
  apply Ex_mono
  intro l hl
  have hO := openSet_subset T l V
  have h := C2_inner_le U hgU (openSet T l V) (hitEach_subset π U V _ hO hH).1 (delta π U)
    (fun x hx => prod_share_of_hitEach π U V hgU hH x (hO hx)) z hz0 hz1
  refine le_trans (le_of_eq ?_) h
  apply Ex_congr
  intro l' _
  unfold X
  rw [openSet_append T U l l' V hl]

/-! ## C2 above `z = 1` -/

theorem prod_open_prodPh (S : Finset α) : ∀ (U : List (Row β α)) (l : List β), l.length = U.length →
    ∏ x ∈ S, (if opn U l x = true then (1 : ℝ) else 0)
      = prodPh (fun r f => if ∀ x ∈ S, r.hit f x = false then 1 else 0) U l
  | [], [], _ => by simp [opn, prodPh]
  | r :: U, f :: l, h => by
      simp only [opn, prodPh]
      rw [← prod_open_prodPh S U l (by simpa using h)]
      by_cases hS : ∀ x ∈ S, r.hit f x = false
      · rw [if_pos hS, one_mul]
        apply Finset.prod_congr rfl
        intro x hx
        simp [hS x hx]
      · rw [if_neg hS, zero_mul]
        push_neg at hS
        obtain ⟨x, hx, hfx⟩ := hS
        exact Finset.prod_eq_zero hx (by simp [show r.hit f x = true by simpa using hfx])
  | [], _ :: _, h => by simp at h
  | _ :: _, [], h => by simp at h

theorem prod_le_pow_delta (π : Row β α → ℝ) (k : ℕ) : ∀ (U : List (Row β α)),
    (∀ r ∈ U, 0 ≤ π r ∧ π r ≤ 1 ∧ 0 ≤ 1 - π r * k) →
    (U.map (fun r => 1 - π r * k)).prod ≤ (delta π U) ^ k
  | [], _ => by simp [delta]
  | r :: U, h => by
      simp only [List.map_cons, List.prod_cons, delta]
      rw [mul_pow]
      have ih := prod_le_pow_delta π k U (fun r' h' => h r' (by simp [h']))
      obtain ⟨h0, h1, h2⟩ := h r (by simp)
      have hb : 1 - π r * k ≤ (1 - π r) ^ k := by
        have := one_add_mul_le_pow (by linarith : (-2 : ℝ) ≤ -π r) k
        rw [← sub_eq_add_neg] at this
        linarith
      have hn : 0 ≤ (U.map (fun r => 1 - π r * k)).prod := by
        apply List.prod_nonneg
        intro a ha
        obtain ⟨r', hr', rfl⟩ := List.mem_map.mp ha
        exact (h r' (by simp [hr'])).2.2
      exact mul_le_mul hb ih hn (pow_nonneg (by linarith) k)

/-- C2 above `z = 1`, one set of columns `O`. -/
theorem C2_inner_ge (π : Row β α → ℝ) (U : List (Row β α)) (hg : Good U) (O : Finset α)
    (hH : HitEach π U O) (hπ : ∀ r ∈ U, 0 ≤ π r ∧ π r ≤ 1) (z : ℝ) (hz : 1 ≤ z) :
    Ex U (fun l => z ^ (openSet U l O).card) ≤ (1 + (z - 1) * delta π U) ^ O.card := by
  have e1 : ∀ l, l.length = U.length → z ^ (openSet U l O).card = ∑ S ∈ O.powerset, (z - 1) ^ S.card
      * prodPh (fun r f => if ∀ x ∈ S, r.hit f x = false then 1 else 0) U l := by
    intro l hl
    have : z ^ (openSet U l O).card = ∏ x ∈ O, ((z - 1) * (if opn U l x = true then 1 else 0) + 1) := by
      rw [Finset.prod_congr rfl (fun x _ => by
        show (z - 1) * (if opn U l x = true then (1:ℝ) else 0) + 1 = if opn U l x = true then z else 1
        split_ifs <;> ring)]
      rw [Finset.prod_ite, Finset.prod_const, Finset.prod_const_one, mul_one]
      rfl
    rw [this, Finset.prod_add]
    apply Finset.sum_congr rfl
    intro S _
    rw [Finset.prod_mul_distrib, Finset.prod_const, Finset.prod_const_one, mul_one,
      prod_open_prodPh S U l hl]
  rw [Ex_congr U _ _ e1, Ex_sum]
  have hbound : ∀ S ∈ O.powerset, Ex U (fun l => (z - 1) ^ S.card
      * prodPh (fun r f => if ∀ x ∈ S, r.hit f x = false then 1 else 0) U l)
      ≤ (z - 1) ^ S.card * (delta π U) ^ S.card := by
    intro S hS
    rw [Finset.mem_powerset] at hS
    rw [Ex_smul, Ex_prodPh]
    apply mul_le_mul_of_nonneg_left _ (pow_nonneg (by linarith) _)
    have hrow : ∀ r ∈ U, (∑ f ∈ r.Φ, (if ∀ x ∈ S, r.hit f x = false then (1:ℝ) else 0)) / r.Φ.card
        = 1 - π r * S.card := by
      intro r hr
      have hn : (0 : ℝ) < r.Φ.card := by exact_mod_cast (hg r hr).card_pos
      rw [Finset.sum_boole]
      have hc := card_hit_union r (π r) S
        (fun f hf x hx y hy => hH.1 r hr f hf x (hS hx) y (hS hy)) (fun x hx => hH.2 r hr x (hS hx))
      have hsplit := Finset.card_filter_add_card_filter_not (s := r.Φ) (fun f => ∃ x ∈ S, r.hit f x = true)
      have e : r.Φ.filter (fun f => ∀ x ∈ S, r.hit f x = false)
          = r.Φ.filter (fun f => ¬ ∃ x ∈ S, r.hit f x = true) :=
        Finset.filter_congr (fun f _ => by simp)
      rw [e]
      have : ((r.Φ.filter (fun f => ¬ ∃ x ∈ S, r.hit f x = true)).card : ℝ)
          = r.Φ.card - S.card * (π r * r.Φ.card) := by
        have := congrArg (fun n : ℕ => (n : ℝ)) hsplit
        push_cast at this
        linarith
      rw [this]
      field_simp
    rw [List.map_congr_left hrow]
    apply prod_le_pow_delta π S.card U
    intro r hr
    refine ⟨(hπ r hr).1, (hπ r hr).2, ?_⟩
    rw [← hrow r hr]
    apply div_nonneg _ (by positivity)
    apply Finset.sum_nonneg; intro f _; split_ifs <;> norm_num
  refine le_trans (Finset.sum_le_sum hbound) (le_of_eq ?_)
  rw [show (1 + (z - 1) * delta π U) ^ O.card = ∏ x ∈ O, ((z - 1) * delta π U + 1) by
    rw [Finset.prod_const]; ring, Finset.prod_add]
  apply Finset.sum_congr rfl
  intro S _
  rw [Finset.prod_const, Finset.prod_const_one, mul_one, mul_pow]

/-- C2 for `z ≥ 1`: `E_(T ++ U) z^X ≤ E_T (1 - δ_U (1 - z))^(X_T)`. -/
theorem C2_ge (π : Row β α → ℝ) (T U : List (Row β α)) (V : Finset α) (hgU : Good U)
    (hH : HitEach π U V) (hπ : ∀ r ∈ U, 0 ≤ π r ∧ π r ≤ 1) (z : ℝ) (hz : 1 ≤ z) :
    Ex (T ++ U) (fun l => z ^ (X (T ++ U) l V)) ≤ Ex T (fun l => (1 - delta π U * (1 - z)) ^ (X T l V)) := by
  rw [Ex_append]
  apply Ex_mono
  intro l hl
  have hO := openSet_subset T l V
  have h := C2_inner_ge π U hgU (openSet T l V) (hitEach_subset π U V _ hO hH) hπ z hz
  rw [show (1 + (z - 1) * delta π U) = 1 - delta π U * (1 - z) by ring] at h
  refine le_trans (le_of_eq ?_) h
  apply Ex_congr
  intro l' _
  unfold X
  rw [openSet_append T U l l' V hl]

end LineS
