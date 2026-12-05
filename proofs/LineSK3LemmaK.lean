import LineSK2ThmA

/-!
# Line S, K3: D and lemma K

`c rs S` is the probability that every column of `S` is struck.

* `c_cons`: the gear recursion, `c` through one row.
* `c_mono`: fewer columns are struck together at least as often.
* `D_product`: D of session 51.  If no phase of any row strikes both a column of `S1` and a column of
  `S2`, then `c (S1 ∪ S2) ≤ c S1 * c S2`.  No hypothesis on the phase laws beyond one row at one phase;
  rows with no phase are allowed.
* `K_right`: the right side of lemma K.  No phase of a row on two columns of `V`, every column of `V`
  missed with the same probability `δ`: `c V ≤ (1 - δ) ^ |V|`.
* `K_left_union`: the left side of lemma K, in the form the induction on the rows gives.  Every row
  `r` strikes each column of `W` at the share `π r` of its phases, no phase on two columns of `W`,
  `w r = -log (1 - π r)`, `S` the sum of `w r` over the rows that strike a column of `W`.  Then for
  every `U ⊆ W` and every real `s`:
  `P(every column of U struck, or S > s) ≥ max(0, 1 - δ e^s) ^ |U|`.
* `K_left`: the written form, `(1 - δ e^s)^v - P(S > s) ≤ P(every column struck)`, for `δ e^s ≤ 1`.
* `tail_mgf`, `tail_chernoff`: `P(S > s) ≤ exp(-λ s) ∏ (1 + π_r |W| (e^(λ w_r) - 1))`.
* `tail_tooth`: rows `p > m ≥ 1`, distinct, `π = 1/p`: `P(S > s) ≤ exp(-m s + (e - 1) |W|)`.
* `tail_twin`: rows `p > m ≥ 2`, distinct, `π = 2/p`: `P(S > s) ≤ exp(-(m - 1) s / 2 + 2 (e - 1) |W|)`.
* `tooth_one_each`, `twin_one_each`: a row `p ≥ L` (one tooth) and a prime row `p ≥ 3L + 1` (two
  teeth) has no phase on two columns of a window of `L` consecutive columns.

Prior art: negative association of a one-of-`p` choice (Joag-Dev and Proschan 1983); the Chernoff
bound.
-/

open Finset

namespace LineS

variable {β α : Type} [DecidableEq α]

/-- The probability that every column of `S` is struck. -/
noncomputable def c (rs : List (Row β α)) (S : Finset α) : ℝ :=
  Ex rs (fun l => if openSet rs l S = ∅ then 1 else 0)

theorem openSet_cons (r : Row β α) (rs : List (Row β α)) (f : β) (l : List β) (S : Finset α) :
    openSet (r :: rs) (f :: l) S = openSet rs l (S.filter (fun x => r.hit f x = false)) := by
  unfold openSet
  rw [Finset.filter_filter]
  apply Finset.filter_congr
  intro x _
  simp only [opn, Bool.and_eq_true, Bool.not_eq_true']

theorem c_nil (S : Finset α) : c ([] : List (Row β α)) S = if S = ∅ then 1 else 0 := by
  simp [c, Ex, openSet, opn]

theorem c_cons (r : Row β α) (rs : List (Row β α)) (S : Finset α) :
    c (r :: rs) S = (∑ f ∈ r.Φ, c rs (S.filter (fun x => r.hit f x = false))) / r.Φ.card := by
  simp only [c, Ex, openSet_cons]

theorem c_nonneg (rs : List (Row β α)) (S : Finset α) : 0 ≤ c rs S :=
  Ex_nonneg rs _ (fun l _ => by split_ifs <;> norm_num)

theorem c_le_one (rs : List (Row β α)) (hg : Good rs) (S : Finset α) : c rs S ≤ 1 := by
  have := Ex_mono rs (fun l => if openSet rs l S = ∅ then (1:ℝ) else 0) (fun _ => 1)
    (fun l _ => by split_ifs <;> norm_num)
  rwa [Ex_const rs hg] at this

theorem c_mono (rs : List (Row β α)) (S' S : Finset α) (h : S' ⊆ S) : c rs S ≤ c rs S' := by
  apply Ex_mono
  intro l _
  by_cases hS : openSet rs l S = ∅
  · have : openSet rs l S' = ∅ := by
      rw [Finset.eq_empty_iff_forall_notMem] at hS ⊢
      intro x hx
      unfold openSet at hx
      rw [Finset.mem_filter] at hx
      exact hS x (by unfold openSet; exact Finset.mem_filter.mpr ⟨h hx.1, hx.2⟩)
    simp [hS, this]
  · simp only [hS, ite_false]; split_ifs <;> norm_num

/-- No phase of any row strikes both a column of `S1` and a column of `S2`. -/
def NoShare (rs : List (Row β α)) (S1 S2 : Finset α) : Prop :=
  ∀ r ∈ rs, ∀ f ∈ r.Φ, (∀ x ∈ S1, r.hit f x = false) ∨ (∀ y ∈ S2, r.hit f y = false)

theorem avg_prod_le {ι : Type} (s : Finset ι) (a b : ι → ℝ) (x y : ℝ) (ha : ∀ i ∈ s, x ≤ a i)
    (hb : ∀ i ∈ s, y ≤ b i) (hab : ∀ i ∈ s, a i = x ∨ b i = y) :
    (s.card : ℝ) * ∑ i ∈ s, a i * b i ≤ (∑ i ∈ s, a i) * (∑ i ∈ s, b i) := by
  have h1 : ∑ i ∈ s, a i * b i = x * ∑ i ∈ s, b i + y * ∑ i ∈ s, a i - s.card * x * y := by
    have : ∀ i ∈ s, a i * b i = x * b i + y * a i - x * y := by
      intro i hi
      rcases hab i hi with h | h <;> rw [h] <;> ring
    rw [Finset.sum_congr rfl this, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum,
      ← Finset.mul_sum, Finset.sum_const, nsmul_eq_mul]
    ring
  have h2 : (s.card : ℝ) * x ≤ ∑ i ∈ s, a i := by
    have := Finset.card_nsmul_le_sum s a x ha
    simpa [nsmul_eq_mul] using this
  have h3 : (s.card : ℝ) * y ≤ ∑ i ∈ s, b i := by
    have := Finset.card_nsmul_le_sum s b y hb
    simpa [nsmul_eq_mul] using this
  rw [h1]
  nlinarith [mul_nonneg (sub_nonneg.mpr h2) (sub_nonneg.mpr h3)]

/-- D (session 51): sets of columns with no shared phase are struck together at most as often as
independently. -/
theorem D_product : ∀ (rs : List (Row β α)) (S1 S2 : Finset α), NoShare rs S1 S2 →
    c rs (S1 ∪ S2) ≤ c rs S1 * c rs S2
  | [], S1, S2, _ => by
      simp only [c_nil, Finset.union_eq_empty]
      by_cases h1 : S1 = ∅ <;> by_cases h2 : S2 = ∅ <;> simp [h1, h2]
  | r :: rs, S1, S2, h => by
      rw [c_cons, c_cons, c_cons]
      set g : β → Finset α → Finset α := fun f S => S.filter (fun x => r.hit f x = false)
      have hrs : ∀ f, NoShare rs (g f S1) (g f S2) := by
        intro f r' hr' f' hf'
        rcases h r' (by simp [hr']) f' hf' with h' | h'
        · left; intro x hx; exact h' x (Finset.mem_of_mem_filter x hx)
        · right; intro y hy; exact h' y (Finset.mem_of_mem_filter y hy)
      have hstep : ∀ f ∈ r.Φ, c rs ((S1 ∪ S2).filter (fun x => r.hit f x = false))
          ≤ c rs (g f S1) * c rs (g f S2) := by
        intro f _
        rw [Finset.filter_union]
        exact D_product rs _ _ (hrs f)
      have hcard : (0 : ℝ) ≤ r.Φ.card := by positivity
      by_cases hn : r.Φ.card = 0
      · simp [hn]
      have hn' : (0 : ℝ) < r.Φ.card := by exact_mod_cast Nat.pos_of_ne_zero hn
      have hsum := Finset.sum_le_sum hstep
      have hkey := avg_prod_le r.Φ (fun f => c rs (g f S1)) (fun f => c rs (g f S2)) (c rs S1) (c rs S2)
        (fun f _ => c_mono rs _ _ (Finset.filter_subset _ _))
        (fun f _ => c_mono rs _ _ (Finset.filter_subset _ _))
        (by
          intro f hf
          rcases h r (by simp) f hf with h' | h'
          · left
            simp only [g]
            rw [Finset.filter_true_of_mem (fun x hx => h' x hx)]
          · right
            simp only [g]
            rw [Finset.filter_true_of_mem (fun x hx => h' x hx)])
      rw [div_mul_div_comm, le_div_iff₀ (by positivity)]
      calc (∑ f ∈ r.Φ, c rs ((S1 ∪ S2).filter (fun x => r.hit f x = false))) / r.Φ.card
            * (r.Φ.card * r.Φ.card)
          = r.Φ.card * ∑ f ∈ r.Φ, c rs ((S1 ∪ S2).filter (fun x => r.hit f x = false)) := by
            field_simp
        _ ≤ r.Φ.card * ∑ f ∈ r.Φ, c rs (g f S1) * c rs (g f S2) :=
            mul_le_mul_of_nonneg_left hsum hcard
        _ ≤ _ := hkey

/-- The probability that the column `x` is struck is one minus the product of the shares. -/
theorem c_single (rs : List (Row β α)) (hg : Good rs) (x : α) :
    c rs {x} = 1 - (rs.map (fun r => share r x)).prod := by
  have h1 : c rs {x} = Ex rs (fun l => 1 - (if opn rs l x = true then (1:ℝ) else 0)) := by
    apply Ex_congr
    intro l _
    unfold openSet
    by_cases h : opn rs l x = true
    · have : ({x} : Finset α).filter (fun y => opn rs l y = true) = {x} := by
        rw [Finset.filter_singleton]; simp [h]
      simp [this, h]
    · have : ({x} : Finset α).filter (fun y => opn rs l y = true) = ∅ := by
        rw [Finset.filter_singleton]; simp [h]
      simp [this, h]
  rw [h1, Ex_sub rs (fun _ => (1:ℝ)) (fun l => if opn rs l x = true then (1:ℝ) else 0), Ex_const rs hg,
    Ex_open]

/-- No phase of a row strikes two columns of `V`. -/
def OneEach (rs : List (Row β α)) (V : Finset α) : Prop :=
  ∀ r ∈ rs, ∀ f ∈ r.Φ, ∀ x ∈ V, ∀ y ∈ V, r.hit f x = true → r.hit f y = true → x = y

theorem c_le_prod (rs : List (Row β α)) (hg : Good rs) :
    ∀ V : Finset α, OneEach rs V → c rs V ≤ ∏ x ∈ V, c rs {x} := by
  intro V
  induction V using Finset.induction_on with
  | empty =>
      intro _
      simpa using c_le_one rs hg ∅
  | insert a W ha ih =>
      intro h
      have hW : OneEach rs W := fun r hr f hf x hx y hy => h r hr f hf x (by simp [hx]) y (by simp [hy])
      have hns : NoShare rs {a} W := by
        intro r hr f hf
        by_cases hfa : r.hit f a = true
        · right
          intro y hy
          by_contra hy'
          have := h r hr f hf a (by simp) y (by simp [hy]) hfa (by simpa using hy')
          exact ha (this ▸ hy)
        · left
          intro x hx
          rw [Finset.mem_singleton] at hx
          subst hx; simpa using hfa
      rw [Finset.prod_insert ha, Finset.insert_eq]
      calc c rs ({a} ∪ W) ≤ c rs {a} * c rs W := D_product rs {a} W hns
        _ ≤ c rs {a} * ∏ x ∈ W, c rs {x} := mul_le_mul_of_nonneg_left (ih hW) (c_nonneg rs _)

/-- Lemma K, the right side. -/
theorem K_right (rs : List (Row β α)) (hg : Good rs) (V : Finset α) (h : OneEach rs V) (δ : ℝ)
    (hδ : ∀ x ∈ V, (rs.map (fun r => share r x)).prod = δ) : c rs V ≤ (1 - δ) ^ V.card := by
  have := c_le_prod rs hg V h
  rwa [Finset.prod_congr rfl (fun x hx => by rw [c_single rs hg x, hδ x hx]), Finset.prod_const] at this

/-! ## The left side of lemma K -/

/-- The weight of the rows whose phase strikes a column of `W`. -/
noncomputable def weightHit (w : Row β α → ℝ) : List (Row β α) → List β → Finset α → ℝ
  | [], _, _ => 0
  | _ :: _, [], _ => 0
  | r :: rs, f :: l, W => (if ∃ x ∈ W, r.hit f x = true then w r else 0) + weightHit w rs l W

/-- Every row strikes every column of `W` at the share `π r` of its phases, and no phase of a row
strikes two columns of `W`. -/
def HitEach (π : Row β α → ℝ) (rs : List (Row β α)) (W : Finset α) : Prop :=
  OneEach rs W ∧ ∀ r ∈ rs, ∀ x ∈ W, ((r.Φ.filter (fun f => r.hit f x = true)).card : ℝ) = π r * r.Φ.card

/-- `δ`: the product of the misses `1 - π r`. -/
noncomputable def delta (π : Row β α → ℝ) (rs : List (Row β α)) : ℝ := (rs.map (fun r => 1 - π r)).prod

theorem pow_sub_pow_le (A B : ℝ) (hB : 0 ≤ B) (hBA : B ≤ A) :
    ∀ u : ℕ, A ^ (u + 1) - B ^ (u + 1) ≤ (u + 1) * (A - B) * A ^ u
  | 0 => by simp
  | u + 1 => by
      have ih := pow_sub_pow_le A B hB hBA u
      have hA : 0 ≤ A := le_trans hB hBA
      have hpow : B ^ (u + 1) ≤ A ^ (u + 1) := pow_le_pow_left₀ hB hBA _
      have e1 : A ^ (u + 1 + 1) - B ^ (u + 1 + 1) = A * (A ^ (u + 1) - B ^ (u + 1)) + B ^ (u + 1) * (A - B) := by
        ring
      rw [e1]
      have h1 : A * (A ^ (u + 1) - B ^ (u + 1)) ≤ A * ((u + 1) * (A - B) * A ^ u) :=
        mul_le_mul_of_nonneg_left ih hA
      have h2 : B ^ (u + 1) * (A - B) ≤ A ^ (u + 1) * (A - B) :=
        mul_le_mul_of_nonneg_right hpow (sub_nonneg.mpr hBA)
      have e2 : A * ((u + 1) * (A - B) * A ^ u) + A ^ (u + 1) * (A - B)
          = ((u + 1 : ℕ) + 1 : ℝ) * (A - B) * A ^ (u + 1) := by
        push_cast; ring
      linarith

/-- The scalar step of the induction on the rows. -/
theorem scalar_step (π b : ℝ) (u w : ℕ) (hπ0 : 0 ≤ π) (hπ1 : π ≤ 1) (hb : 0 ≤ b) (huw : u ≤ w)
    (hπw : π * w ≤ 1) :
    (max 0 (1 - (1 - π) * b)) ^ u ≤ π * u * (max 0 (1 - (1 - π) * b)) ^ (u - 1)
      + π * ((w : ℝ) - u) * (max 0 (1 - (1 - π) * b)) ^ u + (1 - π * w) * (max 0 (1 - b)) ^ u := by
  set A := max 0 (1 - (1 - π) * b)
  set B := max 0 (1 - b)
  have hB0 : 0 ≤ B := le_max_left _ _
  have hBA : B ≤ A := by
    apply max_le_max (le_refl 0)
    nlinarith
  have hA0 : 0 ≤ A := le_trans hB0 hBA
  have hGAB : B ^ u ≤ A ^ u := pow_le_pow_left₀ hB0 hBA u
  have hwu : (0 : ℝ) ≤ (w : ℝ) - u := sub_nonneg.mpr (by exact_mod_cast huw)
  -- reduce to w = u
  suffices hmain : A ^ u ≤ π * u * A ^ (u - 1) + (1 - π * u) * B ^ u by
    have : π * ((w : ℝ) - u) * (A ^ u - B ^ u) ≥ 0 :=
      mul_nonneg (mul_nonneg hπ0 hwu) (sub_nonneg.mpr hGAB)
    nlinarith
  rcases Nat.eq_zero_or_pos u with hu | hu
  · subst hu; simp
  obtain ⟨k, rfl⟩ : ∃ k, u = k + 1 := ⟨u - 1, by omega⟩
  simp only [Nat.add_sub_cancel]
  push_cast
  by_cases hb1 : b ≤ 1
  · have hBe : B = 1 - b := max_eq_right (by linarith)
    have hAe : A = 1 - (1 - π) * b := max_eq_right (by nlinarith)
    have hAB : A - B = π * b := by rw [hAe, hBe]; ring
    have h1 := pow_sub_pow_le A B hB0 hBA k
    have h2 : B * B ^ k ≤ B * A ^ k := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hB0 hBA k) hB0
    have e : (k + 1 : ℝ) * (A - B) * A ^ k = (k + 1) * π * (A ^ k - B * A ^ k) := by
      rw [hAB, hBe]; ring
    have e2 : B ^ (k + 1) = B * B ^ k := by ring
    have h3 : (k + 1 : ℝ) * π * (A ^ k - B * A ^ k) ≤ (k + 1) * π * (A ^ k - B ^ (k + 1)) :=
      mul_le_mul_of_nonneg_left (by rw [e2]; linarith) (by positivity)
    linarith [h1, e, h3]
  · push_neg at hb1
    have hBe : B = 0 := max_eq_left (by linarith)
    have hAπ : A ≤ π := by
      apply max_le hπ0
      nlinarith
    rw [hBe]
    simp only [ne_eq, Nat.add_eq_zero, one_ne_zero, and_false, not_false_eq_true, zero_pow, mul_zero,
      add_zero]
    have hk : A ^ (k + 1) = A * A ^ k := by ring
    have hAk : 0 ≤ A ^ k := pow_nonneg hA0 k
    have : A * A ^ k ≤ π * A ^ k := mul_le_mul_of_nonneg_right hAπ hAk
    have : π * A ^ k ≤ π * (k + 1) * A ^ k := by
      have : (1 : ℝ) ≤ k + 1 := by linarith [(Nat.cast_nonneg k : (0:ℝ) ≤ k)]
      nlinarith [mul_nonneg hπ0 hAk]
    linarith

theorem delta_nonneg (π : Row β α → ℝ) (rs : List (Row β α)) (h : ∀ r ∈ rs, π r ≤ 1) :
    0 ≤ delta π rs := by
  unfold delta
  apply List.prod_nonneg
  intro a ha
  obtain ⟨r, hr, rfl⟩ := List.mem_map.mp ha
  linarith [h r hr]

theorem card_hit_union (r : Row β α) (π : ℝ) (U : Finset α)
    (h1 : ∀ f ∈ r.Φ, ∀ x ∈ U, ∀ y ∈ U, r.hit f x = true → r.hit f y = true → x = y)
    (h2 : ∀ x ∈ U, ((r.Φ.filter (fun f => r.hit f x = true)).card : ℝ) = π * r.Φ.card) :
    ((r.Φ.filter (fun f => ∃ x ∈ U, r.hit f x = true)).card : ℝ) = U.card * (π * r.Φ.card) := by
  classical
  have heq : r.Φ.filter (fun f => ∃ x ∈ U, r.hit f x = true)
      = U.biUnion (fun x => r.Φ.filter (fun f => r.hit f x = true)) := by
    ext f
    simp only [Finset.mem_filter, Finset.mem_biUnion]
    constructor
    · rintro ⟨hf, x, hx, hfx⟩; exact ⟨x, hx, hf, hfx⟩
    · rintro ⟨x, hx, hf, hfx⟩; exact ⟨hf, x, hx, hfx⟩
  rw [heq, Finset.card_biUnion]
  · push_cast
    rw [Finset.sum_congr rfl h2, Finset.sum_const, nsmul_eq_mul]
  · intro x hx y hy hxy
    simp only [Function.onFun]
    rw [Finset.disjoint_left]
    intro f hfx hfy
    rw [Finset.mem_filter] at hfx hfy
    exact hxy (h1 f hfx.1 x hx y hy hfx.2 hfy.2)

/-- Lemma K, the left side, in the union form given by the induction on the rows. -/
theorem K_left_union (π w : Row β α → ℝ) : ∀ (rs : List (Row β α)) (W U : Finset α) (s : ℝ),
    Good rs → HitEach π rs W → (∀ r ∈ rs, 0 ≤ π r ∧ π r < 1 ∧ w r = -Real.log (1 - π r)) → U ⊆ W →
    (max 0 (1 - delta π rs * Real.exp s)) ^ U.card ≤
      Ex rs (fun l => if (openSet rs l U = ∅ ∨ s < weightHit w rs l W) then 1 else 0)
  | [], W, U, s, _, _, _, _ => by
      simp only [Ex, delta, List.map_nil, List.prod_nil, one_mul, weightHit]
      have hO : openSet ([] : List (Row β α)) [] U = U := by
        unfold openSet; exact Finset.filter_true_of_mem (fun x _ => by simp [opn])
      rw [hO]
      by_cases hU : U = ∅
      · simp [hU]
      · have hc : U.card ≠ 0 := by rwa [Ne, Finset.card_eq_zero]
        by_cases hs : s < 0
        · simp only [hU, hs, or_true, ite_true]
          apply pow_le_one₀ (le_max_left _ _)
          apply max_le (by norm_num)
          linarith [Real.exp_pos s]
        · have hs' : 0 ≤ s := le_of_not_gt hs
          have : max 0 (1 - Real.exp s) = 0 := max_eq_left (by linarith [Real.one_le_exp hs'])
          rw [this, zero_pow hc]
          exact ite_nonneg (by norm_num) (le_refl 0)
  | r :: rs, W, U, s, hg, hH, hπ, hUW => by
      obtain ⟨hπ0, hπ1, hw⟩ := hπ r (by simp)
      have hg' : Good rs := fun r' h' => hg r' (by simp [h'])
      have hH' : HitEach π rs W :=
        ⟨fun r' h' => hH.1 r' (by simp [h']), fun r' h' => hH.2 r' (by simp [h'])⟩
      have hπ' : ∀ r' ∈ rs, 0 ≤ π r' ∧ π r' < 1 ∧ w r' = -Real.log (1 - π r') :=
        fun r' h' => hπ r' (by simp [h'])
      have hn : (0 : ℝ) < r.Φ.card := by exact_mod_cast (hg r (by simp)).card_pos
      have hδ' : 0 ≤ delta π rs := delta_nonneg π rs (fun r' h' => (hπ' r' h').2.1.le)
      set δ' := delta π rs with hδ'def
      set b := δ' * Real.exp s with hbdef
      have hb : 0 ≤ b := mul_nonneg hδ' (Real.exp_pos s).le
      have hdelta : delta π (r :: rs) = (1 - π r) * δ' := by simp [delta, δ']
      have hexpw : Real.exp (-w r) = 1 - π r := by
        rw [hw, neg_neg, Real.exp_log (by linarith)]
      set u := U.card
      set hU : β → Prop := fun f => ∃ x ∈ U, r.hit f x = true
      set hW : β → Prop := fun f => ∃ x ∈ W, r.hit f x = true
      have hexp1 : delta π rs * Real.exp (s - w r) = (1 - π r) * b := by
        rw [hbdef, hδ'def, sub_eq_add_neg, Real.exp_add, hexpw]; ring
      set gA1 := (max 0 (1 - (1 - π r) * b)) ^ (u - 1)
      set gA := (max 0 (1 - (1 - π r) * b)) ^ u
      set gB := (max 0 (1 - b)) ^ u
      -- the bound at each phase
      have hphase : ∀ f ∈ r.Φ, (if hU f then gA1 else if hW f then gA else gB)
          ≤ Ex rs (fun l => if (openSet (r :: rs) (f :: l) U = ∅ ∨ s < weightHit w (r :: rs) (f :: l) W)
              then 1 else 0) := by
        intro f hf
        set Uf := U.filter (fun x => r.hit f x = false)
        set hwf : ℝ := if ∃ x ∈ W, r.hit f x = true then w r else 0 with hwfdef
        have hcongr : Ex rs (fun l => if (openSet (r :: rs) (f :: l) U = ∅ ∨
            s < weightHit w (r :: rs) (f :: l) W) then (1:ℝ) else 0)
            = Ex rs (fun l => if (openSet rs l Uf = ∅ ∨ s - hwf < weightHit w rs l W) then 1 else 0) := by
          apply Ex_congr
          intro l _
          rw [openSet_cons]
          simp only [weightHit]
          have this : (s < hwf + weightHit w rs l W) ↔ (s - hwf < weightHit w rs l W) := by
            constructor <;> intro h <;> linarith
          exact if_congr (or_congr Iff.rfl this) rfl rfl
        rw [hcongr]
        have ih := K_left_union π w rs W Uf (s - hwf) hg' hH' hπ'
          (fun x hx => hUW (Finset.mem_of_mem_filter x hx))
        refine le_trans (le_of_eq ?_) ih
        by_cases hfU : hU f
        · obtain ⟨x, hx, hfx⟩ := hfU
          have hfW : ∃ x ∈ W, r.hit f x = true := ⟨x, hUW hx, hfx⟩
          have hUf : Uf = U.erase x := by
            ext y
            simp only [Uf, Finset.mem_filter, Finset.mem_erase]
            constructor
            · rintro ⟨hy, hfy⟩
              refine ⟨fun hyx => ?_, hy⟩
              rw [hyx] at hfy; rw [hfy] at hfx; exact Bool.false_ne_true hfx
            · rintro ⟨hyx, hy⟩
              refine ⟨hy, ?_⟩
              by_contra hfy
              have : r.hit f y = true := by simpa using hfy
              exact hyx (hH.1 r (by simp) f hf y (hUW hy) x (hUW hx) this hfx)
          have hc : Uf.card = u - 1 := by rw [hUf, Finset.card_erase_of_mem hx]
          simp only [hU, show (∃ x ∈ U, r.hit f x = true) from ⟨x, hx, hfx⟩, ite_true]
          rw [hc]
          have hwf1 : hwf = w r := by rw [hwfdef, if_pos hfW]
          rw [hwf1, hexp1]
        · have hUf : Uf = U := by
            apply Finset.filter_true_of_mem
            intro y hy
            by_contra hfy
            exact hfU ⟨y, hy, by simpa using hfy⟩
          simp only [hfU, ite_false]
          rw [hUf]
          by_cases hfW : hW f
          · simp only [hfW, ite_true]
            have hwf1 : hwf = w r := by rw [hwfdef, if_pos hfW]
            rw [hwf1, hexp1]
          · simp only [hfW, ite_false]
            have hwf0 : hwf = 0 := by rw [hwfdef, if_neg hfW]
            rw [hwf0, sub_zero, ← hδ'def, ← hbdef]
      -- the counts of the phases
      have hcU : ((r.Φ.filter hU).card : ℝ) = u * (π r * r.Φ.card) :=
        card_hit_union r (π r) U (fun f hf x hx y hy => hH.1 r (by simp) f hf x (hUW hx) y (hUW hy))
          (fun x hx => hH.2 r (by simp) x (hUW hx))
      have hcW : ((r.Φ.filter hW).card : ℝ) = W.card * (π r * r.Φ.card) :=
        card_hit_union r (π r) W (hH.1 r (by simp)) (hH.2 r (by simp))
      have hUW' : ∀ f, hU f → hW f := fun f ⟨x, hx, hfx⟩ => ⟨x, hUW hx, hfx⟩
      have hsplit1 := Finset.card_filter_add_card_filter_not (s := r.Φ.filter hW) hU
      rw [Finset.filter_filter, Finset.filter_filter] at hsplit1
      have e1 : r.Φ.filter (fun f => hW f ∧ hU f) = r.Φ.filter hU :=
        Finset.filter_congr (fun f _ => ⟨fun h => h.2, fun h => ⟨hUW' f h, h⟩⟩)
      have e2 : r.Φ.filter (fun f => hW f ∧ ¬ hU f) = r.Φ.filter (fun f => ¬ hU f ∧ hW f) :=
        Finset.filter_congr (fun f _ => ⟨fun h => ⟨h.2, h.1⟩, fun h => ⟨h.2, h.1⟩⟩)
      rw [e1, e2] at hsplit1
      have hsplit2 := Finset.card_filter_add_card_filter_not (s := r.Φ) hW
      have e3 : r.Φ.filter (fun f => ¬ hU f ∧ ¬ hW f) = r.Φ.filter (fun f => ¬ hW f) :=
        Finset.filter_congr (fun f _ => ⟨fun h => h.2, fun h => ⟨fun h' => h (hUW' f h'), h⟩⟩)
      have hsum : ∑ f ∈ r.Φ, (if hU f then gA1 else if hW f then gA else gB)
          = gA1 * (r.Φ.filter hU).card + gA * (r.Φ.filter (fun f => ¬ hU f ∧ hW f)).card
            + gB * (r.Φ.filter (fun f => ¬ hW f)).card := by
        rw [Finset.sum_ite, Finset.sum_ite, Finset.sum_const, Finset.sum_const, Finset.sum_const,
          Finset.filter_filter, Finset.filter_filter, e3]
        simp only [nsmul_eq_mul]
        ring
      have hcard_le : ((r.Φ.filter hW).card : ℝ) ≤ r.Φ.card := by
        exact_mod_cast Finset.card_filter_le _ _
      have hwle : π r * (W.card : ℝ) ≤ 1 := by
        rw [hcW] at hcard_le
        have : π r * W.card * r.Φ.card ≤ 1 * r.Φ.card := by nlinarith
        exact le_of_mul_le_mul_right this hn
      have huw : u ≤ W.card := Finset.card_le_card hUW
      have hscalar := scalar_step (π r) b u W.card hπ0 hπ1.le hb huw hwle
      simp only [Ex]
      rw [hdelta, show (1 - π r) * δ' * Real.exp s = (1 - π r) * b by rw [hbdef]; ring]
      rw [le_div_iff₀ hn]
      calc (max 0 (1 - (1 - π r) * b)) ^ u * r.Φ.card
          ≤ (π r * u * gA1 + π r * ((W.card : ℝ) - u) * gA + (1 - π r * W.card) * gB) * r.Φ.card :=
            mul_le_mul_of_nonneg_right hscalar hn.le
        _ = ∑ f ∈ r.Φ, (if hU f then gA1 else if hW f then gA else gB) := by
            rw [hsum]
            have hA : ((r.Φ.filter (fun f => ¬ hU f ∧ hW f)).card : ℝ)
                = (r.Φ.filter hW).card - (r.Φ.filter hU).card := by
              have := congrArg (fun n : ℕ => (n : ℝ)) hsplit1
              push_cast at this
              linarith
            have hB : ((r.Φ.filter (fun f => ¬ hW f)).card : ℝ) = r.Φ.card - (r.Φ.filter hW).card := by
              have := congrArg (fun n : ℕ => (n : ℝ)) hsplit2
              push_cast at this
              linarith
            rw [hA, hB, hcU, hcW]
            ring
        _ ≤ ∑ f ∈ r.Φ, Ex rs (fun l => if (openSet (r :: rs) (f :: l) U = ∅ ∨
              s < weightHit w (r :: rs) (f :: l) W) then 1 else 0) := Finset.sum_le_sum hphase

/-- Lemma K, the left side as written: `(1 - δ e^s)^v - P(S > s) ≤ P(every column of V struck)`. -/
theorem K_left (π w : Row β α → ℝ) (rs : List (Row β α)) (V : Finset α) (s : ℝ) (hg : Good rs)
    (hH : HitEach π rs V) (hπ : ∀ r ∈ rs, 0 ≤ π r ∧ π r < 1 ∧ w r = -Real.log (1 - π r))
    (hs : delta π rs * Real.exp s ≤ 1) :
    (1 - delta π rs * Real.exp s) ^ V.card - Ex rs (fun l => if s < weightHit w rs l V then 1 else 0)
      ≤ c rs V := by
  have h := K_left_union π w rs V V s hg hH hπ (le_refl V)
  rw [max_eq_right (by linarith)] at h
  have hsum : Ex rs (fun l => if (openSet rs l V = ∅ ∨ s < weightHit w rs l V) then (1:ℝ) else 0)
      ≤ c rs V + Ex rs (fun l => if s < weightHit w rs l V then 1 else 0) := by
    unfold c
    rw [← Ex_add]
    apply Ex_mono
    intro l _
    by_cases h1 : openSet rs l V = ∅ <;> by_cases h2 : s < weightHit w rs l V <;> simp [h1, h2]
  linarith

/-! ## The tail of `S` -/

theorem Ex_exp_weight (π w : Row β α → ℝ) : ∀ (rs : List (Row β α)) (W : Finset α), Good rs →
    HitEach π rs W → ∀ t : ℝ,
    Ex rs (fun l => Real.exp (t * weightHit w rs l W))
      = (rs.map (fun r => 1 + π r * W.card * (Real.exp (t * w r) - 1))).prod
  | [], W, _, _, t => by simp [Ex, weightHit]
  | r :: rs, W, hg, hH, t => by
      have hg' : Good rs := fun r' h' => hg r' (by simp [h'])
      have hH' : HitEach π rs W :=
        ⟨fun r' h' => hH.1 r' (by simp [h']), fun r' h' => hH.2 r' (by simp [h'])⟩
      have hn : (0 : ℝ) < r.Φ.card := by exact_mod_cast (hg r (by simp)).card_pos
      simp only [Ex, List.map_cons, List.prod_cons]
      have key : ∀ f ∈ r.Φ, Ex rs (fun l => Real.exp (t * weightHit w (r :: rs) (f :: l) W))
          = (if ∃ x ∈ W, r.hit f x = true then Real.exp (t * w r) else 1)
            * (rs.map (fun r => 1 + π r * W.card * (Real.exp (t * w r) - 1))).prod := by
        intro f _
        rw [← Ex_exp_weight π w rs W hg' hH' t, ← Ex_smul]
        apply Ex_congr
        intro l _
        simp only [weightHit]
        rw [mul_add, Real.exp_add]
        split_ifs <;> simp
      rw [Finset.sum_congr rfl key, ← Finset.sum_mul, Finset.sum_ite, Finset.sum_const, Finset.sum_const]
      have hcW := card_hit_union r (π r) W (hH.1 r (by simp)) (hH.2 r (by simp))
      have hsplit := Finset.card_filter_add_card_filter_not (s := r.Φ) (fun f => ∃ x ∈ W, r.hit f x = true)
      have hsplit' : ((r.Φ.filter (fun f => ¬ ∃ x ∈ W, r.hit f x = true)).card : ℝ)
          = r.Φ.card - (r.Φ.filter (fun f => ∃ x ∈ W, r.hit f x = true)).card := by
        have := congrArg (fun n : ℕ => (n : ℝ)) hsplit
        push_cast at this
        linarith
      simp only [nsmul_eq_mul, mul_one]
      rw [hsplit', hcW]
      field_simp
      ring

theorem tail_chernoff (w : Row β α → ℝ) (rs : List (Row β α)) (W : Finset α) (s t : ℝ) (ht : 0 ≤ t) :
    Ex rs (fun l => if s < weightHit w rs l W then 1 else 0)
      ≤ Real.exp (-t * s) * Ex rs (fun l => Real.exp (t * weightHit w rs l W)) := by
  rw [← Ex_smul]
  apply Ex_mono
  intro l _
  split_ifs with h
  · rw [← Real.exp_add]
    apply Real.one_le_exp
    nlinarith
  · positivity

theorem prod_le_exp (g : Row β α → ℝ) : ∀ (rs : List (Row β α)), (∀ r ∈ rs, 0 ≤ 1 + g r) →
    (rs.map (fun r => 1 + g r)).prod ≤ Real.exp ((rs.map g).sum)
  | [], _ => by simp
  | r :: rs, h => by
      simp only [List.map_cons, List.prod_cons, List.sum_cons, Real.exp_add]
      have ih := prod_le_exp g rs (fun r' h' => h r' (by simp [h']))
      have h0 : 0 ≤ (rs.map (fun r => 1 + g r)).prod := by
        apply List.prod_nonneg
        intro a ha
        obtain ⟨r', hr', rfl⟩ := List.mem_map.mp ha
        exact h r' (by simp [hr'])
      have h1 : 1 + g r ≤ Real.exp (g r) := by linarith [Real.add_one_le_exp (g r)]
      exact mul_le_mul h1 ih h0 (Real.exp_pos _).le

/-- `P(S > s) ≤ exp(-t s + Σ_r π_r |W| (e^(t w_r) - 1))` for every `t ≥ 0` with `w ≥ 0`. -/
theorem tail_mgf (π w : Row β α → ℝ) (rs : List (Row β α)) (W : Finset α) (hg : Good rs)
    (hH : HitEach π rs W) (hπ : ∀ r ∈ rs, 0 ≤ π r ∧ 0 ≤ w r) (s t : ℝ) (ht : 0 ≤ t) :
    Ex rs (fun l => if s < weightHit w rs l W then 1 else 0)
      ≤ Real.exp (-t * s + (rs.map (fun r => π r * W.card * (Real.exp (t * w r) - 1))).sum) := by
  have h1 := tail_chernoff w rs W s t ht
  rw [Ex_exp_weight π w rs W hg hH t] at h1
  have h2 := prod_le_exp (fun r => π r * W.card * (Real.exp (t * w r) - 1)) rs (by
    intro r hr
    have := hπ r hr
    have : 1 ≤ Real.exp (t * w r) := Real.one_le_exp (mul_nonneg ht this.2)
    have : 0 ≤ π r * W.card * (Real.exp (t * w r) - 1) := by
      apply mul_nonneg (mul_nonneg (hπ r hr).1 (by positivity)); linarith
    linarith)
  rw [Real.exp_add]
  exact le_trans h1 (mul_le_mul_of_nonneg_left h2 (Real.exp_pos _).le)

theorem exp_sub_one_le (t : ℝ) (h0 : 0 ≤ t) (h1 : t ≤ 1) : Real.exp t - 1 ≤ (Real.exp 1 - 1) * t := by
  have := convexOn_exp.2 (Set.mem_univ 1) (Set.mem_univ 0) h0 (by linarith : (0:ℝ) ≤ 1 - t)
    (by ring : t + (1 - t) = 1)
  simp only [smul_eq_mul, mul_one, mul_zero, add_zero, Real.exp_zero] at this
  linarith

theorem neg_log_le (p a : ℝ) (ha : 0 < a) (hap : a < p) :
    0 ≤ -Real.log (1 - a / p) ∧ -Real.log (1 - a / p) ≤ a / (p - a) := by
  have hp : 0 < p := by linarith
  have hy : 0 < 1 - a / p := by rw [sub_pos, div_lt_one hp]; exact hap
  have hap0 : 0 ≤ a / p := by positivity
  have hy1 : 1 - a / p ≤ 1 := by linarith
  constructor
  · have := Real.log_nonpos hy.le hy1; linarith
  · have h := Real.log_le_sub_one_of_pos (inv_pos.mpr hy)
    rw [Real.log_inv] at h
    have e : (1 - a / p)⁻¹ - 1 = a / (p - a) := by
      field_simp
      rw [div_sub_one (by linarith), div_eq_div_iff (by linarith) (by linarith)]
      ring
    linarith

theorem tele_tooth (m : ℕ) (hm : 1 ≤ m) : ∀ k : ℕ,
    ∑ n ∈ Finset.Ico (m + 1) (m + 1 + k), (1 : ℝ) / (n * (n - 1)) = 1 / m - 1 / (m + k)
  | 0 => by simp
  | k + 1 => by
      rw [show m + 1 + (k + 1) = (m + 1 + k) + 1 by ring, Finset.sum_Ico_succ_top (by omega),
        tele_tooth m hm k]
      have hm' : (1 : ℝ) ≤ m := by exact_mod_cast hm
      have hk : (0 : ℝ) ≤ k := Nat.cast_nonneg k
      have d1 : (m : ℝ) + k ≠ 0 := ne_of_gt (by linarith)
      have d2 : (m : ℝ) + 1 + k ≠ 0 := ne_of_gt (by linarith)
      have d3 : (m : ℝ) + (k + 1) ≠ 0 := ne_of_gt (by linarith)
      have d4 : (m : ℝ) ≠ 0 := ne_of_gt (by linarith)
      push_cast
      rw [show (m : ℝ) + 1 + k - 1 = m + k by ring]
      field_simp
      ring

theorem sum_tooth_le (m : ℕ) (hm : 1 ≤ m) (S : Finset ℕ) (hS : ∀ p ∈ S, m < p) :
    ∑ p ∈ S, (1 : ℝ) / (p * (p - 1)) ≤ 1 / m := by
  set k := S.sup id
  have hsub : S ⊆ Finset.Ico (m + 1) (m + 1 + k) := by
    intro p hp
    rw [Finset.mem_Ico]
    have : p ≤ k := Finset.le_sup (f := id) hp
    exact ⟨hS p hp, by omega⟩
  have hnn : ∀ n ∈ Finset.Ico (m + 1) (m + 1 + k), n ∉ S → (0 : ℝ) ≤ 1 / (n * (n - 1)) := by
    intro n hn _
    rw [Finset.mem_Ico] at hn
    have : (1 : ℝ) ≤ n := by exact_mod_cast (by omega : 1 ≤ n)
    apply div_nonneg (by norm_num); nlinarith
  calc ∑ p ∈ S, (1 : ℝ) / (p * (p - 1)) ≤ ∑ n ∈ Finset.Ico (m + 1) (m + 1 + k), (1 : ℝ) / (n * (n - 1)) :=
        Finset.sum_le_sum_of_subset_of_nonneg hsub hnn
    _ = 1 / m - 1 / (m + k) := tele_tooth m hm k
    _ ≤ 1 / m := by
        have : (0 : ℝ) < m + k := by positivity
        have : 0 ≤ 1 / ((m : ℝ) + k) := by positivity
        linarith

theorem tele_twin (m : ℕ) (hm : 2 ≤ m) : ∀ k : ℕ,
    ∑ n ∈ Finset.Ico (m + 1) (m + 1 + k), (2 : ℝ) / (n * (n - 2))
      = 1 / (m - 1) + 1 / m - 1 / (m + k - 1) - 1 / (m + k)
  | 0 => by simp
  | k + 1 => by
      rw [show m + 1 + (k + 1) = (m + 1 + k) + 1 by ring, Finset.sum_Ico_succ_top (by omega),
        tele_twin m hm k]
      have hm' : (2 : ℝ) ≤ m := by exact_mod_cast hm
      have hk : (0 : ℝ) ≤ k := Nat.cast_nonneg k
      have h0 : (m : ℝ) - 1 ≠ 0 := ne_of_gt (by linarith)
      have h1 : (m : ℝ) + k - 1 ≠ 0 := ne_of_gt (by linarith)
      have h2 : (m : ℝ) + k ≠ 0 := ne_of_gt (by linarith)
      have h4 : (m : ℝ) + 1 + k ≠ 0 := ne_of_gt (by linarith)
      have h6 : (m : ℝ) + (k + 1) ≠ 0 := ne_of_gt (by linarith)
      have h7 : (m : ℝ) ≠ 0 := ne_of_gt (by linarith)
      push_cast
      rw [show (m : ℝ) + 1 + k - 2 = m + k - 1 by ring, show (m : ℝ) + (k + 1) - 1 = m + k by ring]
      field_simp
      ring

theorem sum_twin_le (m : ℕ) (hm : 2 ≤ m) (S : Finset ℕ) (hS : ∀ p ∈ S, m < p) :
    ∑ p ∈ S, (2 : ℝ) / (p * (p - 2)) ≤ 1 / (m - 1) + 1 / m := by
  set k := S.sup id
  have hsub : S ⊆ Finset.Ico (m + 1) (m + 1 + k) := by
    intro p hp
    rw [Finset.mem_Ico]
    have : p ≤ k := Finset.le_sup (f := id) hp
    exact ⟨hS p hp, by omega⟩
  have hnn : ∀ n ∈ Finset.Ico (m + 1) (m + 1 + k), n ∉ S → (0 : ℝ) ≤ 2 / (n * (n - 2)) := by
    intro n hn _
    rw [Finset.mem_Ico] at hn
    have : (3 : ℝ) ≤ n := by exact_mod_cast (by omega : 3 ≤ n)
    apply div_nonneg (by norm_num); nlinarith
  have hk : (0 : ℝ) ≤ k := by positivity
  have hm' : (2 : ℝ) ≤ m := by exact_mod_cast hm
  calc ∑ p ∈ S, (2 : ℝ) / (p * (p - 2)) ≤ ∑ n ∈ Finset.Ico (m + 1) (m + 1 + k), (2 : ℝ) / (n * (n - 2)) :=
        Finset.sum_le_sum_of_subset_of_nonneg hsub hnn
    _ = 1 / (m - 1) + 1 / m - 1 / (m + k - 1) - 1 / (m + k) := tele_twin m hm k
    _ ≤ 1 / (m - 1) + 1 / m := by
        have : 0 ≤ 1 / ((m : ℝ) + k - 1) := div_nonneg (by norm_num) (by linarith)
        have : 0 ≤ 1 / ((m : ℝ) + k) := div_nonneg (by norm_num) (by linarith)
        linarith

/-- The tail, one tooth: rows `p > m ≥ 1`, distinct, each striking a column at `1/p` of its phases,
`w = -log(1 - 1/p)`: `P(S > s) ≤ exp(-m s + (e - 1)|W|)`. -/
theorem tail_tooth (π w : Row β α → ℝ) (rowOf : ℕ → Row β α) (ps : List ℕ) (hnd : ps.Nodup) (m : ℕ)
    (hm : 1 ≤ m) (hpm : ∀ p ∈ ps, m < p) (W : Finset α) (hg : Good (ps.map rowOf))
    (hH : HitEach π (ps.map rowOf) W) (hπ : ∀ p ∈ ps, π (rowOf p) = 1 / p)
    (hw : ∀ p ∈ ps, w (rowOf p) = -Real.log (1 - 1 / p)) (s : ℝ) :
    Ex (ps.map rowOf) (fun l => if s < weightHit w (ps.map rowOf) l W then 1 else 0)
      ≤ Real.exp (-(m : ℝ) * s + (Real.exp 1 - 1) * W.card) := by
  have hm' : (1 : ℝ) ≤ m := by exact_mod_cast hm
  have hbd : ∀ p ∈ ps, 0 ≤ -Real.log (1 - 1 / (p : ℝ)) ∧ -Real.log (1 - 1 / (p : ℝ)) ≤ 1 / (p - 1) := by
    intro p hp
    have : (m : ℝ) < p := by exact_mod_cast hpm p hp
    exact neg_log_le p 1 (by norm_num) (by linarith)
  have hmgf := tail_mgf π w (ps.map rowOf) W hg hH (by
    intro r hr
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hr
    rw [hπ p hp, hw p hp]
    exact ⟨by have : (0:ℝ) < p := by have := hpm p hp; exact_mod_cast (by omega : 0 < p)
              positivity, (hbd p hp).1⟩) s m (by positivity)
  refine le_trans hmgf (Real.exp_le_exp.mpr ?_)
  have hsum : ((ps.map rowOf).map (fun r => π r * W.card * (Real.exp (m * w r) - 1))).sum
      ≤ (Real.exp 1 - 1) * W.card := by
    rw [List.map_map]
    have hterm : ∀ p ∈ ps, ((fun r => π r * W.card * (Real.exp (m * w r) - 1)) ∘ rowOf) p
        ≤ (Real.exp 1 - 1) * W.card * m * (1 / (p * (p - 1))) := by
      intro p hp
      simp only [Function.comp, hπ p hp, hw p hp]
      have hpm' : (m : ℝ) + 1 ≤ p := by exact_mod_cast hpm p hp
      have hp1 : (0 : ℝ) < p - 1 := by linarith
      have ht0 : 0 ≤ (m : ℝ) * -Real.log (1 - 1 / p) := mul_nonneg (by positivity) (hbd p hp).1
      have ht1 : (m : ℝ) * -Real.log (1 - 1 / p) ≤ m / (p - 1) := by
        have := mul_le_mul_of_nonneg_left (hbd p hp).2 (by positivity : (0:ℝ) ≤ m)
        rwa [mul_one_div] at this
      have hle1 : (m : ℝ) / (p - 1) ≤ 1 := by rw [div_le_one hp1]; linarith
      have he := exp_sub_one_le _ ht0 (le_trans ht1 hle1)
      have he1 : (0 : ℝ) ≤ Real.exp 1 - 1 := by linarith [Real.add_one_le_exp (1:ℝ)]
      have hW : (0 : ℝ) ≤ W.card := by positivity
      have hp0 : (0 : ℝ) < p := by linarith
      calc 1 / (p : ℝ) * W.card * (Real.exp (m * -Real.log (1 - 1 / p)) - 1)
          ≤ 1 / p * W.card * ((Real.exp 1 - 1) * (m / (p - 1))) := by
            apply mul_le_mul_of_nonneg_left _ (by positivity)
            exact le_trans he (mul_le_mul_of_nonneg_left ht1 he1)
        _ = (Real.exp 1 - 1) * W.card * m * (1 / (p * (p - 1))) := by
            field_simp
    have h1 := List.sum_le_sum (l := ps) hterm
    rw [← List.sum_toFinset _ hnd, ← List.sum_toFinset _ hnd] at h1
    rw [← List.sum_toFinset _ hnd]
    refine le_trans h1 ?_
    rw [← Finset.mul_sum]
    have h2 := sum_tooth_le m hm ps.toFinset (fun p hp => hpm p (List.mem_toFinset.mp hp))
    have he1 : (0 : ℝ) ≤ Real.exp 1 - 1 := by linarith [Real.add_one_le_exp (1:ℝ)]
    have hW : (0 : ℝ) ≤ W.card := by positivity
    calc (Real.exp 1 - 1) * W.card * m * ∑ p ∈ ps.toFinset, (1 : ℝ) / (p * (p - 1))
        ≤ (Real.exp 1 - 1) * W.card * m * (1 / m) :=
          mul_le_mul_of_nonneg_left h2 (by positivity)
      _ = (Real.exp 1 - 1) * W.card := by field_simp
  linarith

/-- The tail, two teeth: rows `p > m ≥ 2`, distinct, each striking a column at `2/p` of its phases,
`w = -log(1 - 2/p)`: `P(S > s) ≤ exp(-(m - 1) s / 2 + 2 (e - 1)|W|)`. -/
theorem tail_twin (π w : Row β α → ℝ) (rowOf : ℕ → Row β α) (ps : List ℕ) (hnd : ps.Nodup) (m : ℕ)
    (hm : 2 ≤ m) (hpm : ∀ p ∈ ps, m < p) (W : Finset α) (hg : Good (ps.map rowOf))
    (hH : HitEach π (ps.map rowOf) W) (hπ : ∀ p ∈ ps, π (rowOf p) = 2 / p)
    (hw : ∀ p ∈ ps, w (rowOf p) = -Real.log (1 - 2 / p)) (s : ℝ) :
    Ex (ps.map rowOf) (fun l => if s < weightHit w (ps.map rowOf) l W then 1 else 0)
      ≤ Real.exp (-(((m : ℝ) - 1) / 2) * s + 2 * (Real.exp 1 - 1) * W.card) := by
  have hm' : (2 : ℝ) ≤ m := by exact_mod_cast hm
  have hbd : ∀ p ∈ ps, 0 ≤ -Real.log (1 - 2 / (p : ℝ)) ∧ -Real.log (1 - 2 / (p : ℝ)) ≤ 2 / (p - 2) := by
    intro p hp
    have : (m : ℝ) + 1 ≤ p := by exact_mod_cast hpm p hp
    exact neg_log_le p 2 (by norm_num) (by linarith)
  have hmgf := tail_mgf π w (ps.map rowOf) W hg hH (by
    intro r hr
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hr
    rw [hπ p hp, hw p hp]
    exact ⟨by have : (0:ℝ) < p := by have := hpm p hp; exact_mod_cast (by omega : 0 < p)
              positivity, (hbd p hp).1⟩) s (((m : ℝ) - 1) / 2) (by linarith)
  refine le_trans hmgf (Real.exp_le_exp.mpr ?_)
  have he1 : (0 : ℝ) ≤ Real.exp 1 - 1 := by linarith [Real.add_one_le_exp (1:ℝ)]
  have hW : (0 : ℝ) ≤ W.card := by positivity
  have hsum : ((ps.map rowOf).map (fun r => π r * W.card * (Real.exp ((((m : ℝ) - 1) / 2) * w r) - 1))).sum
      ≤ 2 * (Real.exp 1 - 1) * W.card := by
    rw [List.map_map]
    have hterm : ∀ p ∈ ps, ((fun r => π r * W.card * (Real.exp ((((m : ℝ) - 1) / 2) * w r) - 1)) ∘ rowOf) p
        ≤ (Real.exp 1 - 1) * W.card * ((m : ℝ) - 1) * (2 / (p * (p - 2))) := by
      intro p hp
      simp only [Function.comp, hπ p hp, hw p hp]
      have hpm' : (m : ℝ) + 1 ≤ p := by exact_mod_cast hpm p hp
      have hp2 : (0 : ℝ) < p - 2 := by linarith
      have ht0 : 0 ≤ (((m : ℝ) - 1) / 2) * -Real.log (1 - 2 / p) :=
        mul_nonneg (by linarith) (hbd p hp).1
      have ht1 : (((m : ℝ) - 1) / 2) * -Real.log (1 - 2 / p) ≤ ((m : ℝ) - 1) / (p - 2) := by
        have := mul_le_mul_of_nonneg_left (hbd p hp).2 (by linarith : (0:ℝ) ≤ ((m : ℝ) - 1) / 2)
        refine le_trans this (le_of_eq ?_)
        field_simp
      have hle1 : ((m : ℝ) - 1) / (p - 2) ≤ 1 := by rw [div_le_one hp2]; linarith
      have he := exp_sub_one_le _ ht0 (le_trans ht1 hle1)
      have hp0 : (0 : ℝ) < p := by linarith
      calc 2 / (p : ℝ) * W.card * (Real.exp ((((m : ℝ) - 1) / 2) * -Real.log (1 - 2 / p)) - 1)
          ≤ 2 / p * W.card * ((Real.exp 1 - 1) * (((m : ℝ) - 1) / (p - 2))) := by
            apply mul_le_mul_of_nonneg_left _ (by positivity)
            exact le_trans he (mul_le_mul_of_nonneg_left ht1 he1)
        _ = (Real.exp 1 - 1) * W.card * ((m : ℝ) - 1) * (2 / (p * (p - 2))) := by
            field_simp
    have h1 := List.sum_le_sum (l := ps) hterm
    rw [← List.sum_toFinset _ hnd, ← List.sum_toFinset _ hnd] at h1
    rw [← List.sum_toFinset _ hnd]
    refine le_trans h1 ?_
    rw [← Finset.mul_sum]
    have h2 := sum_twin_le m hm ps.toFinset (fun p hp => hpm p (List.mem_toFinset.mp hp))
    have hm1 : (0 : ℝ) < (m : ℝ) - 1 := by linarith
    calc (Real.exp 1 - 1) * W.card * ((m : ℝ) - 1) * ∑ p ∈ ps.toFinset, (2 : ℝ) / (p * (p - 2))
        ≤ (Real.exp 1 - 1) * W.card * ((m : ℝ) - 1) * (1 / ((m : ℝ) - 1) + 1 / m) :=
          mul_le_mul_of_nonneg_left h2 (by positivity)
      _ = (Real.exp 1 - 1) * W.card * (1 + ((m : ℝ) - 1) / m) := by field_simp
      _ ≤ 2 * (Real.exp 1 - 1) * W.card := by
          have : ((m : ℝ) - 1) / m ≤ 1 := by rw [div_le_one (by linarith)]; linarith
          nlinarith [mul_nonneg he1 hW]
  linarith

/-! ## Rows with no phase on two columns of a window -/

/-- One tooth: a row `p ≥ L` has no phase on two columns of a window of `L` consecutive columns. -/
theorem tooth_one_each (p L : ℕ) (hpL : L ≤ p) (a : ℤ) (f : ℕ) (x y : ℤ)
    (hx : x ∈ Finset.Ico a (a + L)) (hy : y ∈ Finset.Ico a (a + L))
    (hfx : (toothRow p).hit f x = true) (hfy : (toothRow p).hit f y = true) : x = y := by
  simp only [toothRow, decide_eq_true_eq] at hfx hfy
  rw [Finset.mem_Ico] at hx hy
  have hd : (p : ℤ) ∣ x - y := by
    have := dvd_sub hfx hfy
    rwa [show (f : ℤ) + x - ((f : ℤ) + y) = x - y by ring] at this
  have hlt : |x - y| < p := by
    rw [abs_lt]; constructor <;> push_cast <;> omega
  have := Int.eq_zero_of_abs_lt_dvd hd hlt
  linarith

/-- Two teeth: a prime row `p ≥ 5` with `p ≥ 3L + 1` has no phase on two columns of a window of `L`
consecutive columns. -/
theorem twin_one_each (p L : ℕ) (hp : p.Prime) (h5 : 5 ≤ p) (hpL : 3 * L + 1 ≤ p) (a : ℤ) (f : ℕ) (x y : ℤ)
    (hx : x ∈ Finset.Ico a (a + L)) (hy : y ∈ Finset.Ico a (a + L))
    (hfx : (twinRow p).hit f x = true) (hfy : (twinRow p).hit f y = true) : x = y := by
  simp only [twinRow, decide_eq_true_eq] at hfx hfy
  rw [Finset.mem_Ico] at hx hy
  have hpz : Prime (p : ℤ) := Nat.prime_iff_prime_int.mp hp
  have hpL' : (3 : ℤ) * L + 1 ≤ p := by exact_mod_cast hpL
  have h5' : (5 : ℤ) ≤ p := by exact_mod_cast h5
  set δ := x - y
  have hδ : |δ| < L := by rw [abs_lt]; constructor <;> omega
  have hnd6 : ¬ (p : ℤ) ∣ 6 := by
    intro h; have := Int.le_of_dvd (by norm_num) h
    interval_cases (p : ℤ) <;> omega
  have hnd2 : ¬ (p : ℤ) ∣ 2 := by
    intro h; have := Int.le_of_dvd (by norm_num) h; omega
  -- the difference of the two strike conditions
  have key : (p : ℤ) ∣ 6 * δ ∨ (p : ℤ) ∣ 6 * δ + 2 ∨ (p : ℤ) ∣ 6 * δ - 2 := by
    rcases hfx with h1 | h1 <;> rcases hfy with h2 | h2
    · left; have := dvd_sub h1 h2; rwa [show 6 * ((f : ℤ) + x) - 1 - (6 * ((f : ℤ) + y) - 1) = 6 * δ by ring] at this
    · right; right; have := dvd_sub h1 h2
      rwa [show 6 * ((f : ℤ) + x) - 1 - (6 * ((f : ℤ) + y) + 1) = 6 * δ - 2 by ring] at this
    · right; left; have := dvd_sub h1 h2
      rwa [show 6 * ((f : ℤ) + x) + 1 - (6 * ((f : ℤ) + y) - 1) = 6 * δ + 2 by ring] at this
    · left; have := dvd_sub h1 h2; rwa [show 6 * ((f : ℤ) + x) + 1 - (6 * ((f : ℤ) + y) + 1) = 6 * δ by ring] at this
  rcases key with h | h | h
  · rcases hpz.dvd_or_dvd h with h' | h'
    · exact absurd h' hnd6
    · have := Int.eq_zero_of_abs_lt_dvd h' (by omega)
      omega
  · rw [show 6 * δ + 2 = 2 * (3 * δ + 1) by ring] at h
    rcases hpz.dvd_or_dvd h with h' | h'
    · exact absurd h' hnd2
    · have := Int.eq_zero_of_abs_lt_dvd h' (by rw [abs_lt]; constructor <;> omega)
      omega
  · rw [show 6 * δ - 2 = 2 * (3 * δ - 1) by ring] at h
    rcases hpz.dvd_or_dvd h with h' | h'
    · exact absurd h' hnd2
    · have := Int.eq_zero_of_abs_lt_dvd h' (by rw [abs_lt]; constructor <;> omega)
      omega

end LineS
