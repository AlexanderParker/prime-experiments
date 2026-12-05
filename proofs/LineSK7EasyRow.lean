import LineSK7RowClosure

/-!
# Line S, K7 (part 3): the recursions of T and of D through an easy row

The machine `M ++ [r]`; the window `V` and the next column `y0 ∉ V`.  The row `r` is easy: no phase of
`r` strikes two columns of `V ∪ {y0}`, and every column is struck at `t` of its `n` phases;
`θ = t / n`, `d' = d (1 - θ)`.

* `easy_row`: for every `F`, `E_(M+r) F(X, Y) = E_M [θ X F(X - 1, Y) + θ F(X, 0) + (1 - θ X - θ) F(X, Y)]`
  (`Y` the indicator that `y0` is open).
* `T_point`, `T_recursion`: with `T_k = E[d (L - X) [X ≥ k] - (1 - d) X [X ≥ k + 1]]` and `a_k = P(X = k)`:
  `T'_k = (1 - (k + 1) θ) T_k + k θ T_(k+1) + d θ^2 k [(k + 1) a_(k+1) + (L - k) a_k]`.
* `D_point`, `D_recursion`: with `D_k = P(X ≤ k, Y = 1) - d P(X ≤ k)`:
  `D'_k = (1 - (k + 2) θ) D_k + (k + 1) θ D_(k+1) + d θ^2 (k + 1) a_(k+1)`.
Both recursions hold count by count (`T_point`, `D_point`), for every law of `X`.
-/

open Finset

namespace LineS

variable {β α : Type} [DecidableEq α]

theorem easy_row (M : List (Row β α)) (r : Row β α) (V : Finset α) (y0 : α) (hy0 : y0 ∉ V)
    (hn : r.Φ.card ≠ 0) (t : ℝ)
    (ht : ∀ x ∈ insert y0 V, ((r.Φ.filter (fun c => r.hit c x = true)).card : ℝ) = t)
    (hone : ∀ c ∈ r.Φ, ∀ x ∈ insert y0 V, ∀ y ∈ insert y0 V, r.hit c x = true → r.hit c y = true → x = y)
    (F : ℕ → Bool → ℝ) :
    Ex (M ++ [r]) (fun l => F (X (M ++ [r]) l V) (opn (M ++ [r]) l y0))
      = Ex M (fun l => t / r.Φ.card * (X M l V) * F (X M l V - 1) (opn M l y0)
          + t / r.Φ.card * F (X M l V) false
          + (1 - t / r.Φ.card * (X M l V) - t / r.Φ.card) * F (X M l V) (opn M l y0)) := by
  rw [Ex_append]
  apply Ex_congr
  intro l hl
  have hn' : (0 : ℝ) < r.Φ.card := by exact_mod_cast Nat.pos_of_ne_zero hn
  set O := openSet M l V with hOdef
  set Y := opn M l y0
  set hO : β → Prop := fun c => ∃ x ∈ O, r.hit c x = true
  have hOV : O ⊆ V := openSet_subset M l V
  -- the effect of one phase
  have hX : ∀ c ∈ r.Φ, X (M ++ [r]) (l ++ [c]) V = if hO c then X M l V - 1 else X M l V := by
    intro c hc
    unfold X
    rw [openSet_append M [r] l [c] V hl]
    have e : openSet [r] [c] O = O.filter (fun x => r.hit c x = false) := by
      unfold openSet; apply Finset.filter_congr; intro x _; simp [opn]
    rw [e]
    split_ifs with h
    · obtain ⟨x, hx, hcx⟩ := h
      have : O.filter (fun y => r.hit c y = false) = O.erase x := by
        ext y
        simp only [Finset.mem_filter, Finset.mem_erase]
        constructor
        · rintro ⟨hy, hcy⟩
          refine ⟨fun hyx => ?_, hy⟩
          rw [hyx] at hcy; rw [hcy] at hcx; exact absurd hcx (by decide)
        · rintro ⟨hyx, hy⟩
          refine ⟨hy, ?_⟩
          by_contra hcy
          exact hyx (hone c hc y (Finset.mem_insert_of_mem (hOV hy)) x (Finset.mem_insert_of_mem (hOV hx))
            (by simpa using hcy) hcx)
      rw [this, Finset.card_erase_of_mem hx]
    · congr 1
      apply Finset.filter_true_of_mem
      intro y hy
      by_contra hcy
      exact h ⟨y, hy, by simpa using hcy⟩
  have hY : ∀ c ∈ r.Φ, opn (M ++ [r]) (l ++ [c]) y0 = (Y && !(r.hit c y0)) := by
    intro c _
    rw [opn_append M [r] l [c] y0 hl]
    simp [opn, Y]
  have hdisj : ∀ c ∈ r.Φ, hO c → r.hit c y0 = false := by
    intro c hc ⟨x, hx, hcx⟩
    by_contra h
    have := hone c hc x (Finset.mem_insert_of_mem (hOV hx)) y0 (Finset.mem_insert_self _ _) hcx
      (by simpa using h)
    exact hy0 (this ▸ hOV hx)
  -- the counts of the phases
  have hcO : ((r.Φ.filter hO).card : ℝ) = (X M l V) * t := by
    have := card_hit_union r (t / r.Φ.card) O
      (fun c hc x hx y hy => hone c hc x (Finset.mem_insert_of_mem (hOV hx)) y (Finset.mem_insert_of_mem (hOV hy)))
      (fun x hx => by rw [ht x (Finset.mem_insert_of_mem (hOV hx))]; field_simp)
    rw [this]; unfold X; rw [← hOdef]; field_simp
  have hcy : ((r.Φ.filter (fun c => r.hit c y0 = true)).card : ℝ) = t := ht y0 (Finset.mem_insert_self _ _)
  -- the sum over the phases
  simp only [Ex]
  have hterm : ∀ c ∈ r.Φ, F (X (M ++ [r]) (l ++ [c]) V) (opn (M ++ [r]) (l ++ [c]) y0)
      = (if hO c then F (X M l V - 1) Y else if r.hit c y0 = true then F (X M l V) false
          else F (X M l V) Y) := by
    intro c hc
    rw [hX c hc, hY c hc]
    by_cases h1 : hO c
    · simp only [h1, if_true, hdisj c hc h1, Bool.not_false, Bool.and_true]
    · simp only [h1, if_false]
      by_cases h2 : r.hit c y0 = true <;> simp [h2]
  rw [Finset.sum_congr rfl hterm, Finset.sum_ite, Finset.sum_ite, Finset.sum_const, Finset.sum_const,
    Finset.sum_const, Finset.filter_filter, Finset.filter_filter]
  simp only [nsmul_eq_mul]
  have e1 : r.Φ.filter (fun c => ¬ hO c ∧ r.hit c y0 = true) = r.Φ.filter (fun c => r.hit c y0 = true) :=
    Finset.filter_congr (fun c hc => ⟨fun h => h.2, fun h => ⟨fun h' => by
      rw [hdisj c hc h'] at h; exact absurd h (by decide), h⟩⟩)
  have hsplit1 := Finset.card_filter_add_card_filter_not (s := r.Φ) hO
  have hsplit2 := Finset.card_filter_add_card_filter_not (s := r.Φ.filter (fun c => ¬ hO c))
    (fun c => r.hit c y0 = true)
  rw [Finset.filter_filter, Finset.filter_filter, e1] at hsplit2
  have hA : ((r.Φ.filter (fun c => ¬ hO c ∧ ¬ r.hit c y0 = true)).card : ℝ)
      = r.Φ.card - (X M l V) * t - t := by
    have h1 := congrArg (fun n : ℕ => (n : ℝ)) hsplit1
    have h2 := congrArg (fun n : ℕ => (n : ℝ)) hsplit2
    push_cast at h1 h2
    rw [hcO] at h1; rw [hcy] at h2
    linarith
  rw [e1, hcO, hcy, hA]
  field_simp
  ring

/-! ## The recursion of T -/

/-- The integrand of `T_k`. -/
noncomputable def gT (L : ℕ) (d : ℝ) (k x : ℕ) : ℝ :=
  d * ((L : ℝ) - x) * (if k ≤ x then 1 else 0) - (1 - d) * x * (if k + 1 ≤ x then 1 else 0)

theorem T_point (L : ℕ) (d θ : ℝ) (k x : ℕ) :
    (1 - θ * x) * gT L (d * (1 - θ)) k x + θ * x * gT L (d * (1 - θ)) k (x - 1)
      = (1 - (k + 1) * θ) * gT L d k x + k * θ * gT L d (k + 1) x
        + d * θ ^ 2 * k * ((k + 1) * (if x = k + 1 then 1 else 0) + ((L : ℝ) - k) * (if x = k then 1 else 0)) := by
  unfold gT
  rcases Nat.eq_zero_or_pos x with rfl | hx
  · split_ifs <;> first | (exfalso; omega) | ring1 | (subst_vars; push_cast; ring1) | (obtain rfl : x = k := by omega; push_cast; ring1) | (obtain rfl : x = k + 1 := by omega; push_cast; ring1) | (obtain rfl : k = 0 := by omega; push_cast; ring1) | simp_all
  · have hc : ((x - 1 : ℕ) : ℝ) = (x : ℝ) - 1 := by rw [Nat.cast_sub hx]; simp
    rw [hc]
    split_ifs <;> first | (exfalso; omega) | ring1 | (subst_vars; push_cast; ring1) | (obtain rfl : x = k := by omega; push_cast; ring1) | (obtain rfl : x = k + 1 := by omega; push_cast; ring1) | (obtain rfl : k = 0 := by omega; push_cast; ring1) | simp_all

/-- The recursion of `T` through an easy row. -/
theorem T_recursion (M : List (Row β α)) (r : Row β α) (V : Finset α) (y0 : α) (hy0 : y0 ∉ V)
    (hn : r.Φ.card ≠ 0) (t : ℝ)
    (ht : ∀ x ∈ insert y0 V, ((r.Φ.filter (fun c => r.hit c x = true)).card : ℝ) = t)
    (hone : ∀ c ∈ r.Φ, ∀ x ∈ insert y0 V, ∀ y ∈ insert y0 V, r.hit c x = true → r.hit c y = true → x = y)
    (L k : ℕ) (d : ℝ) :
    Ex (M ++ [r]) (fun l => gT L (d * (1 - t / r.Φ.card)) k (X (M ++ [r]) l V))
      = (1 - (k + 1) * (t / r.Φ.card)) * Ex M (fun l => gT L d k (X M l V))
        + k * (t / r.Φ.card) * Ex M (fun l => gT L d (k + 1) (X M l V))
        + d * (t / r.Φ.card) ^ 2 * k * ((k + 1) * Ex M (fun l => if X M l V = k + 1 then 1 else 0)
            + ((L : ℝ) - k) * Ex M (fun l => if X M l V = k then 1 else 0)) := by
  have h := easy_row M r V y0 hy0 hn t ht hone (fun x _ => gT L (d * (1 - t / r.Φ.card)) k x)
  rw [h]
  set θ := t / r.Φ.card
  rw [← Ex_smul, ← Ex_smul, ← Ex_add, ← Ex_smul, ← Ex_smul, ← Ex_add, ← Ex_smul, ← Ex_add]
  apply Ex_congr
  intro l _
  have := T_point L d θ k (X M l V)
  linarith

/-! ## The recursion of D -/

/-- The integrand of `D_k`. -/
noncomputable def gD (d : ℝ) (k x : ℕ) (y : Bool) : ℝ :=
  (if x ≤ k then 1 else 0) * (if y = true then 1 else 0) - d * (if x ≤ k then 1 else 0)

theorem D_point (d θ : ℝ) (k x : ℕ) (y : Bool) :
    θ * x * gD (d * (1 - θ)) k (x - 1) y + θ * gD (d * (1 - θ)) k x false
        + (1 - θ * x - θ) * gD (d * (1 - θ)) k x y
      = (1 - (k + 2) * θ) * gD d k x y + (k + 1) * θ * gD d (k + 1) x y
        + d * θ ^ 2 * (k + 1) * (if x = k + 1 then 1 else 0) := by
  unfold gD
  cases y <;>
  · rcases Nat.eq_zero_or_pos x with rfl | hx
    · split_ifs <;> first | (exfalso; omega) | ring1 | (subst_vars; push_cast; ring1) | (obtain rfl : x = k := by omega; push_cast; ring1) | (obtain rfl : x = k + 1 := by omega; push_cast; ring1) | (obtain rfl : k = 0 := by omega; push_cast; ring1) | simp_all
    · split_ifs <;> first | (exfalso; omega) | ring1 | (subst_vars; push_cast; ring1) | (obtain rfl : x = k := by omega; push_cast; ring1) | (obtain rfl : x = k + 1 := by omega; push_cast; ring1) | (obtain rfl : k = 0 := by omega; push_cast; ring1) | simp_all

/-- The recursion of `D` through an easy row. -/
theorem D_recursion (M : List (Row β α)) (r : Row β α) (V : Finset α) (y0 : α) (hy0 : y0 ∉ V)
    (hn : r.Φ.card ≠ 0) (t : ℝ)
    (ht : ∀ x ∈ insert y0 V, ((r.Φ.filter (fun c => r.hit c x = true)).card : ℝ) = t)
    (hone : ∀ c ∈ r.Φ, ∀ x ∈ insert y0 V, ∀ y ∈ insert y0 V, r.hit c x = true → r.hit c y = true → x = y)
    (k : ℕ) (d : ℝ) :
    Ex (M ++ [r]) (fun l => gD (d * (1 - t / r.Φ.card)) k (X (M ++ [r]) l V) (opn (M ++ [r]) l y0))
      = (1 - (k + 2) * (t / r.Φ.card)) * Ex M (fun l => gD d k (X M l V) (opn M l y0))
        + (k + 1) * (t / r.Φ.card) * Ex M (fun l => gD d (k + 1) (X M l V) (opn M l y0))
        + d * (t / r.Φ.card) ^ 2 * (k + 1) * Ex M (fun l => if X M l V = k + 1 then 1 else 0) := by
  have h := easy_row M r V y0 hy0 hn t ht hone (fun x y => gD (d * (1 - t / r.Φ.card)) k x y)
  rw [h]
  set θ := t / r.Φ.card
  rw [← Ex_smul, ← Ex_smul, ← Ex_add, ← Ex_smul, ← Ex_add]
  apply Ex_congr
  intro l _
  have := D_point d θ k (X M l V) (opn M l y0)
  linarith

end LineS
