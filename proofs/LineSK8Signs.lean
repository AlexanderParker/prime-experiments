import LineSK7EasyRow
import LineSK7Identities

/-!
# Line S, K8: the sign steps (B1 and B2 of session 53, B3 of session 54)

Machine part (rows as in K1, the easy row as in K7 part 3, `θ = t / n`, `d' = d (1 - θ)`):

* `easy_count`: on an easy row the open columns take `t` phases each, all different, so `θ X ≤ 1`.
* `OS_easy`: OS passes an easy row.  If `T_k ≥ 0` on `M` at every `k`, then `T'_k ≥ 0` on `M ++ [r]`
  at every `k`.  Hypotheses: `0 ≤ d`, and the window has at most `L` columns.
* `DK_easy`: DK passes an easy row.  If `D_k ≥ 0` on `M` at every `k` and the next column is open on `M`
  at the share `d`, then `D'_k ≥ 0` on `M ++ [r]` at every `k`.

Law part (a law `a` on `0..L`, the notation of K7 part 1):

* `OS_gives_SB`: `T_k ≥ 0` gives `U_k ≥ 0` (`U_k = T_k + d k a_k`).
* `TS_gives_GF`: if `Σ T_(k+1) z^k ≥ 0` at every `z ≥ 0`, then `G(z) ≤ (1 - d + d z)^L` at every `z ≥ 0`.
* `SB_gives_exp`: if `Σ U_(k+1) z^k ≥ 0` at every `z ≥ 0`, then `G(z) ≤ exp(-L d (1 - z))` at every `z ≥ 0`.
* `indep_T`: independent strikes in place of a row (the law `b` with `G_b(z) = G_a(θ + (1 - θ) z)`):
  `(1 - z) T_b(z) = (1 - θ)^2 (1 - z) T_a(θ + (1 - θ) z)`; `indep_TS`: TS is kept.
-/

open Finset

namespace LineS

section machine

variable {β α : Type} [DecidableEq α]

/-- On an easy row, `θ |O| ≤ 1` for every set `O` of columns of the window. -/
theorem easy_count (r : Row β α) (V : Finset α) (t : ℝ)
    (ht : ∀ x ∈ V, ((r.Φ.filter (fun c => r.hit c x = true)).card : ℝ) = t)
    (hone : ∀ c ∈ r.Φ, ∀ x ∈ V, ∀ y ∈ V, r.hit c x = true → r.hit c y = true → x = y)
    (hn : r.Φ.card ≠ 0) (O : Finset α) (hO : O ⊆ V) :
    t / r.Φ.card * O.card ≤ 1 := by
  have hn' : (0 : ℝ) < r.Φ.card := by exact_mod_cast Nat.pos_of_ne_zero hn
  have h := card_hit_union r (t / r.Φ.card) O
    (fun c hc x hx y hy => hone c hc x (hO hx) y (hO hy))
    (fun x hx => by rw [ht x (hO hx)]; field_simp)
  have hle : ((r.Φ.filter (fun f => ∃ x ∈ O, r.hit f x = true)).card : ℝ) ≤ r.Φ.card := by
    exact_mod_cast Finset.card_filter_le _ _
  rw [h] at hle
  by_contra hc
  push_neg at hc
  have h2 : (1 : ℝ) * r.Φ.card < t / r.Φ.card * O.card * r.Φ.card := mul_lt_mul_of_pos_right hc hn'
  have h3 : (O.card : ℝ) * (t / r.Φ.card * r.Φ.card) = t / r.Φ.card * O.card * r.Φ.card := by ring
  linarith

theorem theta_le_one (r : Row β α) (x : α) (t : ℝ) (hn : r.Φ.card ≠ 0)
    (ht : ((r.Φ.filter (fun c => r.hit c x = true)).card : ℝ) = t) :
    0 ≤ t / r.Φ.card ∧ t / r.Φ.card ≤ 1 := by
  have hn' : (0 : ℝ) < r.Φ.card := by exact_mod_cast Nat.pos_of_ne_zero hn
  have hle : ((r.Φ.filter (fun c => r.hit c x = true)).card : ℝ) ≤ r.Φ.card := by
    exact_mod_cast Finset.card_filter_le _ _
  rw [ht] at hle
  have ht0 : 0 ≤ t := by rw [← ht]; positivity
  exact ⟨div_nonneg ht0 hn'.le, (div_le_one hn').mpr hle⟩

/-- OS passes an easy row. -/
theorem OS_easy (M : List (Row β α)) (r : Row β α) (V : Finset α) (y0 : α) (hy0 : y0 ∉ V)
    (hn : r.Φ.card ≠ 0) (t : ℝ)
    (ht : ∀ x ∈ insert y0 V, ((r.Φ.filter (fun c => r.hit c x = true)).card : ℝ) = t)
    (hone : ∀ c ∈ r.Φ, ∀ x ∈ insert y0 V, ∀ y ∈ insert y0 V, r.hit c x = true → r.hit c y = true → x = y)
    (L : ℕ) (hL : V.card ≤ L) (d : ℝ) (hd : 0 ≤ d)
    (hOS : ∀ k, 0 ≤ Ex M (fun l => gT L d k (X M l V))) (k : ℕ) :
    0 ≤ Ex (M ++ [r]) (fun l => gT L (d * (1 - t / r.Φ.card)) k (X (M ++ [r]) l V)) := by
  rw [T_recursion M r V y0 hy0 hn t ht hone L k d]
  obtain ⟨hθ0, hθ1⟩ := theta_le_one r y0 t hn (ht y0 (Finset.mem_insert_self _ _))
  have hcount : ∀ l, t / r.Φ.card * (X M l V : ℝ) ≤ 1 := by
    intro l
    exact easy_count r V t (fun x hx => ht x (Finset.mem_insert_of_mem hx))
      (fun c hc x hx y hy => hone c hc x (Finset.mem_insert_of_mem hx) y (Finset.mem_insert_of_mem hy))
      hn (openSet M l V) (openSet_subset M l V)
  have hXL : ∀ l, (X M l V : ℝ) ≤ L := by
    intro l
    unfold X
    exact_mod_cast le_trans (Finset.card_le_card (openSet_subset M l V)) hL
  set θ := t / r.Φ.card with hθ
  have hk0 : (0 : ℝ) ≤ k := Nat.cast_nonneg k
  by_cases hk : ((k : ℝ) + 1) * θ ≤ 1
  · have hA : 0 ≤ Ex M (fun l => if X M l V = k + 1 then (1:ℝ) else 0) :=
      Ex_nonneg _ _ (fun l _ => by split_ifs <;> norm_num)
    have hB : 0 ≤ ((L : ℝ) - k) * Ex M (fun l => if X M l V = k then (1:ℝ) else 0) := by
      rw [← Ex_smul]
      apply Ex_nonneg
      intro l _
      split_ifs with h
      · rw [← h]; linarith [hXL l]
      · simp
    have e1 : 0 ≤ (1 - ((k : ℝ) + 1) * θ) * Ex M (fun l => gT L d k (X M l V)) :=
      mul_nonneg (by linarith) (hOS k)
    have e2 : 0 ≤ (k : ℝ) * θ * Ex M (fun l => gT L d (k + 1) (X M l V)) :=
      mul_nonneg (by positivity) (hOS (k + 1))
    have e3 : 0 ≤ d * θ ^ 2 * k * (((k : ℝ) + 1) * Ex M (fun l => if X M l V = k + 1 then 1 else 0)
        + ((L : ℝ) - k) * Ex M (fun l => if X M l V = k then 1 else 0)) := by
      apply mul_nonneg (by positivity)
      have : 0 ≤ ((k : ℝ) + 1) * Ex M (fun l => if X M l V = k + 1 then (1:ℝ) else 0) :=
        mul_nonneg (by positivity) hA
      linarith
    linarith
  · push_neg at hk
    rw [← Ex_smul, ← Ex_smul, ← Ex_add, ← Ex_smul, ← Ex_smul, ← Ex_add, ← Ex_smul, ← Ex_add]
    apply Ex_nonneg
    intro l _
    have hx := hcount l
    have hxL := hXL l
    have hxk : X M l V ≤ k := by
      by_contra hc
      push_neg at hc
      have h1 : ((k : ℝ) + 1) ≤ X M l V := by exact_mod_cast hc
      have := mul_le_mul_of_nonneg_left h1 hθ0
      linarith
    rcases Nat.lt_or_ge (X M l V) k with hlt | hge
    · unfold gT
      split_ifs <;> first | (exfalso; omega) | simp
    · have hxk' : X M l V = k := le_antisymm hxk hge
      rw [hxk'] at hx hxL ⊢
      have hkθ : 0 ≤ 1 - (k : ℝ) * θ := by linarith
      have hLk : 0 ≤ (L : ℝ) - k := by linarith
      have h1θ : 0 ≤ 1 - θ := by linarith
      unfold gT
      split_ifs <;> first | (exfalso; omega) |
        nlinarith [mul_nonneg (mul_nonneg hd hLk) (mul_nonneg h1θ hkθ)]

/-- The count of the open columns among the window and the next column. -/
theorem card_open_insert (M : List (Row β α)) (l : List β) (V : Finset α) (y0 : α) (hy0 : y0 ∉ V) :
    (openSet M l (insert y0 V)).card = X M l V + (if opn M l y0 = true then 1 else 0) := by
  unfold X openSet
  rw [Finset.filter_insert]
  split_ifs with h
  · rw [Finset.card_insert_of_notMem]
    intro hm
    exact hy0 (Finset.mem_filter.mp hm).1
  · simp

/-- DK passes an easy row. -/
theorem DK_easy (M : List (Row β α)) (hg : Good M) (r : Row β α) (V : Finset α) (y0 : α) (hy0 : y0 ∉ V)
    (hn : r.Φ.card ≠ 0) (t : ℝ)
    (ht : ∀ x ∈ insert y0 V, ((r.Φ.filter (fun c => r.hit c x = true)).card : ℝ) = t)
    (hone : ∀ c ∈ r.Φ, ∀ x ∈ insert y0 V, ∀ y ∈ insert y0 V, r.hit c x = true → r.hit c y = true → x = y)
    (d : ℝ) (hd : 0 ≤ d)
    (hY : Ex M (fun l => if opn M l y0 = true then (1:ℝ) else 0) = d)
    (hDK : ∀ k, 0 ≤ Ex M (fun l => gD d k (X M l V) (opn M l y0))) (k : ℕ) :
    0 ≤ Ex (M ++ [r]) (fun l => gD (d * (1 - t / r.Φ.card)) k (X (M ++ [r]) l V) (opn (M ++ [r]) l y0)) := by
  rw [D_recursion M r V y0 hy0 hn t ht hone k d]
  obtain ⟨hθ0, hθ1⟩ := theta_le_one r y0 t hn (ht y0 (Finset.mem_insert_self _ _))
  have hcount : ∀ l, t / r.Φ.card * ((X M l V : ℝ) + (if opn M l y0 = true then 1 else 0)) ≤ 1 := by
    intro l
    have h := easy_count r (insert y0 V) t ht hone hn (openSet M l (insert y0 V)) (openSet_subset M l _)
    rw [card_open_insert M l V y0 hy0] at h
    push_cast at h
    split_ifs at h ⊢ <;> simpa using h
  set θ := t / r.Φ.card with hθ
  have hk0 : (0 : ℝ) ≤ k := Nat.cast_nonneg k
  by_cases hk : ((k : ℝ) + 2) * θ ≤ 1
  · have hA : 0 ≤ Ex M (fun l => if X M l V = k + 1 then (1:ℝ) else 0) :=
      Ex_nonneg _ _ (fun l _ => by split_ifs <;> norm_num)
    have e1 : 0 ≤ (1 - ((k : ℝ) + 2) * θ) * Ex M (fun l => gD d k (X M l V) (opn M l y0)) :=
      mul_nonneg (by linarith) (hDK k)
    have e2 : 0 ≤ ((k : ℝ) + 1) * θ * Ex M (fun l => gD d (k + 1) (X M l V) (opn M l y0)) :=
      mul_nonneg (by positivity) (hDK (k + 1))
    have e3 : 0 ≤ d * θ ^ 2 * ((k : ℝ) + 1) * Ex M (fun l => if X M l V = k + 1 then 1 else 0) :=
      mul_nonneg (by positivity) hA
    linarith
  · push_neg at hk
    have hrhs : (1 - ((k : ℝ) + 2) * θ) * Ex M (fun l => gD d k (X M l V) (opn M l y0))
        + ((k : ℝ) + 1) * θ * Ex M (fun l => gD d (k + 1) (X M l V) (opn M l y0))
        + d * θ ^ 2 * ((k : ℝ) + 1) * Ex M (fun l => if X M l V = k + 1 then 1 else 0)
        = Ex M (fun l => (1 - θ) * ((if opn M l y0 = true then (1:ℝ) else 0) - d)
            + (1 - θ) * d * (1 - ((k : ℝ) + 1) * θ) * (if X M l V = k + 1 then 1 else 0)) := by
      rw [← Ex_smul, ← Ex_smul, ← Ex_add, ← Ex_smul, ← Ex_add]
      apply Ex_congr
      intro l _
      have hx := hcount l
      have hsum : X M l V + (if opn M l y0 = true then 1 else 0) ≤ k + 1 := by
        by_contra hc
        push_neg at hc
        have h1 : ((k : ℝ) + 2) ≤ (X M l V : ℝ) + (if opn M l y0 = true then 1 else 0) := by
          have : k + 2 ≤ X M l V + (if opn M l y0 = true then 1 else 0) := hc
          split_ifs at this ⊢ <;> push_cast <;> exact_mod_cast this
        have := mul_le_mul_of_nonneg_left h1 hθ0
        linarith
      unfold gD
      cases hy : opn M l y0
      · simp only [hy, Bool.false_eq_true, if_false] at hsum ⊢
        split_ifs <;> first | (exfalso; omega) | ring1
      · simp only [hy, if_true] at hsum ⊢
        split_ifs <;> first | (exfalso; omega) | ring1
    rw [hrhs, Ex_add, Ex_smul, Ex_sub, hY, Ex_const M hg, sub_self, mul_zero, zero_add]
    apply Ex_nonneg
    intro l _
    split_ifs with h
    · have hx := hcount l
      have hx' : θ * ((k : ℝ) + 1) ≤ 1 := by
        have : (X M l V : ℝ) = k + 1 := by exact_mod_cast h
        have h0 : (0 : ℝ) ≤ (if opn M l y0 = true then 1 else 0) := by split_ifs <;> norm_num
        nlinarith
      have : 0 ≤ (1 - θ) * d * (1 - ((k : ℝ) + 1) * θ) :=
        mul_nonneg (mul_nonneg (by linarith) hd) (by linarith)
      linarith
    · simp

end machine

/-! ## The law part: OS, SB, TS, GF, the exponential form -/

section laws

variable (a : ℕ → ℝ) (L : ℕ) (d : ℝ)

theorem Uk_eq_zero_of_lt (k : ℕ) (hk : L < k) : Uk a L d k = 0 := by
  unfold Uk tailP tailE
  rw [Finset.Ico_eq_empty (by omega), Finset.Ico_eq_empty (by omega)]
  simp

theorem Tk_eq_zero_of_lt (k : ℕ) (hk : L < k) : Tk a L d k = 0 := by
  unfold Tk tailE
  rw [Finset.Ico_eq_empty (by omega), Finset.Ico_eq_empty (by omega)]
  simp

/-- OS gives SB. -/
theorem OS_gives_SB (hd : 0 ≤ d) (ha : ∀ k, 0 ≤ a k) (hT : ∀ k, 0 ≤ Tk a L d k) (k : ℕ) :
    0 ≤ Uk a L d k := by
  rcases Nat.lt_or_ge L k with h | h
  · rw [Uk_eq_zero_of_lt a L d k h]
  · have h1 := I1 a L d k h
    have h2 : 0 ≤ d * k * a k := mul_nonneg (mul_nonneg hd (Nat.cast_nonneg k)) (ha k)
    linarith [hT k]

/-- OS gives TS. -/
theorem OS_gives_TS (hT : ∀ k, 0 ≤ Tk a L d k) (z : ℝ) (hz : 0 ≤ z) :
    0 ≤ ∑ k ∈ range (L + 1), Tk a L d (k + 1) * z ^ k :=
  Finset.sum_nonneg (fun k _ => mul_nonneg (hT (k + 1)) (pow_nonneg hz k))

theorem hasDerivAt_Gf (hsupp : a (L + 1) = 0) (z : ℝ) : HasDerivAt (Gf a L) (Gd a L z) z := by
  have h : HasDerivAt (fun y => ∑ k ∈ range (L + 1), a k * y ^ k)
      (∑ k ∈ range (L + 1), a k * ((k : ℝ) * z ^ (k - 1))) z := by
    exact HasDerivAt.fun_sum (fun k _ => (hasDerivAt_pow k z).const_mul (a k))
  have e : ∑ k ∈ range (L + 1), a k * ((k : ℝ) * z ^ (k - 1)) = Gd a L z := by
    unfold Gd
    rw [Finset.sum_range_succ', Finset.sum_range_succ]
    simp only [Nat.cast_zero, zero_mul, mul_zero, add_zero, hsupp]
    apply Finset.sum_congr rfl
    intro k _
    push_cast
    ring
  rw [e] at h
  exact h

/-- A function whose derivative is `(1 - z) g(z)` with `g ≥ 0` on `z ≥ 0` is largest at `1` there. -/
theorem le_at_one (f f' g : ℝ → ℝ) (hf : ∀ z, 0 ≤ z → HasDerivAt f (f' z) z)
    (hf' : ∀ z, 0 ≤ z → f' z = (1 - z) * g z) (hg : ∀ z, 0 ≤ z → 0 ≤ g z) (z : ℝ) (hz : 0 ≤ z) :
    f z ≤ f 1 := by
  rcases lt_trichotomy z 1 with h | h | h
  · have hc : ContinuousOn f (Set.Icc z 1) :=
      fun x hx => (hf x (le_trans hz hx.1)).continuousAt.continuousWithinAt
    obtain ⟨c, hc1, hc2⟩ := exists_hasDerivAt_eq_slope f f' h hc
      (fun x hx => hf x (le_trans hz (le_of_lt hx.1)))
    have hc0 : 0 ≤ c := le_trans hz (le_of_lt hc1.1)
    have hpos : 0 ≤ f' c := by rw [hf' c hc0]; exact mul_nonneg (by linarith [hc1.2]) (hg c hc0)
    rw [hc2] at hpos
    have h1z : 0 < 1 - z := by linarith
    have := (div_nonneg_iff.mp hpos)
    rcases this with ⟨h1, _⟩ | ⟨_, h2⟩
    · linarith
    · linarith
  · rw [h]
  · have hc : ContinuousOn f (Set.Icc 1 z) :=
      fun x hx => (hf x (by linarith [hx.1])).continuousAt.continuousWithinAt
    obtain ⟨c, hc1, hc2⟩ := exists_hasDerivAt_eq_slope f f' h hc
      (fun x hx => hf x (by linarith [hx.1]))
    have hc0 : 0 ≤ c := by linarith [hc1.1]
    have hneg : f' c ≤ 0 := by
      rw [hf' c hc0]
      exact mul_nonpos_of_nonpos_of_nonneg (by linarith [hc1.1]) (hg c hc0)
    rw [hc2] at hneg
    have hz1 : 0 < z - 1 := by linarith
    have : f z - f 1 ≤ 0 := by
      by_contra hcon
      push_neg at hcon
      have := div_pos hcon hz1
      linarith
    linarith

/-- TS gives GF. -/
theorem TS_gives_GF (hsupp : a (L + 1) = 0) (hmean : Uk a L d 0 = 0)
    (htot : ∑ k ∈ range (L + 1), a k = 1) (hd0 : 0 ≤ d) (hd1 : d < 1)
    (hTS : ∀ z, 0 ≤ z → 0 ≤ ∑ k ∈ range (L + 1), Tk a L d (k + 1) * z ^ k) (z : ℝ) (hz : 0 ≤ z) :
    Gf a L z ≤ (1 - d + d * z) ^ L := by
  have hh : ∀ y, 0 ≤ y → 0 < 1 - d + d * y := fun y hy => by nlinarith
  rcases Nat.eq_zero_or_pos L with hL0 | hLpos
  · subst hL0
    unfold Gf
    simp only [zero_add, Finset.sum_range_one, pow_zero, mul_one] at htot ⊢
    rw [htot]
  obtain ⟨n, rfl⟩ : ∃ n, L = n + 1 := ⟨L - 1, by omega⟩
  set h : ℝ → ℝ := fun y => 1 - d + d * y with hhdef
  set f : ℝ → ℝ := fun y => Gf a (n + 1) y / h y ^ (n + 1) with hfdef
  set g : ℝ → ℝ := fun y => (∑ k ∈ range (n + 1 + 1), Tk a (n + 1) d (k + 1) * y ^ k) * h y ^ n
    / (h y ^ (n + 1)) ^ 2 with hgdef
  set f' : ℝ → ℝ := fun y => (Gd a (n + 1) y * h y ^ (n + 1) - Gf a (n + 1) y * (((n + 1 : ℕ) : ℝ) * h y ^ n * d))
    / (h y ^ (n + 1)) ^ 2 with hf'def
  have hderiv : ∀ y, 0 ≤ y → HasDerivAt f (f' y) y := by
    intro y hy
    have h1 := hasDerivAt_Gf a (n + 1) hsupp y
    have h2 : HasDerivAt h d y := by
      have := ((hasDerivAt_id y).const_mul d).const_add (1 - d)
      simpa [hhdef] using this
    have h3 := h2.pow (n + 1)
    simp only [Nat.add_sub_cancel] at h3
    have h4 := h1.div h3 (pow_ne_zero _ (hh y hy).ne')
    exact h4
  have hf'eq : ∀ y, 0 ≤ y → f' y = (1 - y) * g y := by
    intro y hy
    have hI := I1_gen a (n + 1) d hsupp hmean y
    simp only [hf'def, hgdef]
    rw [mul_div_assoc']
    congr 1
    have hpow : h y ^ (n + 1) = h y ^ n * h y := pow_succ _ _
    rw [hpow]
    have : (1 - y) * ((∑ k ∈ range (n + 1 + 1), Tk a (n + 1) d (k + 1) * y ^ k) * h y ^ n)
        = h y ^ n * ((1 - d + d * y) * Gd a (n + 1) y - ((n + 1 : ℕ) : ℝ) * d * Gf a (n + 1) y) := by
      rw [hI]; ring
    rw [this]
    simp only [hhdef]
    push_cast
    ring
  have hgnn : ∀ y, 0 ≤ y → 0 ≤ g y := by
    intro y hy
    simp only [hgdef]
    exact div_nonneg (mul_nonneg (hTS y hy) (pow_nonneg (hh y hy).le n)) (sq_nonneg _)
  have key := le_at_one f f' g hderiv hf'eq hgnn z hz
  have hf1 : f 1 = 1 := by
    simp only [hfdef, hhdef]
    unfold Gf
    simp only [one_pow, mul_one, sub_add_cancel, div_one]
    exact htot
  rw [hf1] at key
  simp only [hfdef] at key
  have hpos : 0 < h z ^ (n + 1) := pow_pos (hh z hz) _
  rw [div_le_one hpos] at key
  simpa [hhdef] using key

/-- SB gives the exponential form. -/
theorem SB_gives_exp (hsupp : a (L + 1) = 0) (hmean : Uk a L d 0 = 0)
    (htot : ∑ k ∈ range (L + 1), a k = 1)
    (hSB : ∀ z, 0 ≤ z → 0 ≤ ∑ k ∈ range (L + 1), Uk a L d (k + 1) * z ^ k) (z : ℝ) (hz : 0 ≤ z) :
    Gf a L z ≤ Real.exp (-(L * d) * (1 - z)) := by
  set f : ℝ → ℝ := fun y => Gf a L y * Real.exp (-(L * d) * y) with hfdef
  set g : ℝ → ℝ := fun y => (∑ k ∈ range (L + 1), Uk a L d (k + 1) * y ^ k) * Real.exp (-(L * d) * y)
    with hgdef
  set f' : ℝ → ℝ := fun y => Gd a L y * Real.exp (-(L * d) * y)
    + Gf a L y * (Real.exp (-(L * d) * y) * (-(L * d))) with hf'def
  have hderiv : ∀ y, 0 ≤ y → HasDerivAt f (f' y) y := by
    intro y _
    have h1 := hasDerivAt_Gf a L hsupp y
    have h2 : HasDerivAt (fun y => Real.exp (-(L * d) * y)) (Real.exp (-(L * d) * y) * (-(L * d))) y := by
      have := ((hasDerivAt_id y).const_mul (-(L * d))).exp
      simpa using this
    exact h1.mul h2
  have hf'eq : ∀ y, 0 ≤ y → f' y = (1 - y) * g y := by
    intro y _
    have hI := I2 a L d hsupp hmean y
    simp only [hf'def, hgdef]
    have : Gd a L y * Real.exp (-(L * d) * y) + Gf a L y * (Real.exp (-(L * d) * y) * (-(L * d)))
        = (Gd a L y - L * d * Gf a L y) * Real.exp (-(L * d) * y) := by ring
    rw [this, hI]
    ring
  have hgnn : ∀ y, 0 ≤ y → 0 ≤ g y := fun y hy =>
    mul_nonneg (hSB y hy) (Real.exp_pos _).le
  have key := le_at_one f f' g hderiv hf'eq hgnn z hz
  have hf1 : f 1 = Real.exp (-(L * d)) := by
    simp only [hfdef]
    unfold Gf
    simp only [one_pow, mul_one]
    rw [htot]; ring
  rw [hf1] at key
  simp only [hfdef] at key
  have hpos : 0 < Real.exp (-(L * d) * z) := Real.exp_pos _
  have : Gf a L z ≤ Real.exp (-(L * d)) / Real.exp (-(L * d) * z) := by
    rw [le_div_iff₀ hpos]; exact key
  rw [← Real.exp_sub] at this
  have e : -(L * d) - -(L * d) * z = -(L * d) * (1 - z) := by ring
  rw [e] at this
  exact this

/-- At `z = 0`: `P(X = 0) = G(0)`. -/
theorem Gf_zero : Gf a L 0 = a 0 := by
  unfold Gf
  rw [Finset.sum_range_succ']
  simp

end laws

/-! ## Independent strikes in place of a row -/

theorem Gd_one (a : ℕ → ℝ) (L : ℕ) (hsupp : a (L + 1) = 0) : Gd a L 1 = tailE a L 1 := by
  unfold Gd tailE
  rw [Finset.sum_range_succ, hsupp, Finset.sum_Ico_eq_sum_range]
  simp only [one_pow, mul_one, mul_zero, add_zero, Nat.add_sub_cancel]
  apply Finset.sum_congr rfl
  intro k _
  push_cast
  ring_nf

theorem Gf_one (a : ℕ → ℝ) (L : ℕ) : Gf a L 1 = tailP a L 0 := by
  unfold Gf tailP
  rw [Finset.range_eq_Ico]
  simp

/-- The law `b` of the count after independent strikes at the share `θ` of each open column:
`G_b(z) = G_a(θ + (1 - θ) z)`.  Then `(1 - z) T_b(z) = (1 - θ)^2 (1 - z) T_a(θ + (1 - θ) z)` with
`d' = d (1 - θ)`, and the mean of `b` is `L d'`. -/
theorem indep_T (a b : ℕ → ℝ) (L : ℕ) (d θ : ℝ) (hsa : a (L + 1) = 0) (hsb : b (L + 1) = 0)
    (hmean : Uk a L d 0 = 0) (hG : ∀ z, Gf b L z = Gf a L (θ + (1 - θ) * z)) :
    Uk b L (d * (1 - θ)) 0 = 0 ∧ ∀ z,
    (1 - z) * ∑ k ∈ range (L + 1), Tk b L (d * (1 - θ)) (k + 1) * z ^ k
      = (1 - θ) ^ 2 * ((1 - z) * ∑ k ∈ range (L + 1), Tk a L d (k + 1) * (θ + (1 - θ) * z) ^ k) := by
  have hfun : Gf b L = fun z => Gf a L (θ + (1 - θ) * z) := funext hG
  have hGd : ∀ z, Gd b L z = (1 - θ) * Gd a L (θ + (1 - θ) * z) := by
    intro z
    have h1 := hasDerivAt_Gf b L hsb z
    have hw : HasDerivAt (fun y => θ + (1 - θ) * y) (1 - θ) z := by
      have := ((hasDerivAt_id z).const_mul (1 - θ)).const_add θ
      simpa using this
    have h2 := (hasDerivAt_Gf a L hsa (θ + (1 - θ) * z)).comp z hw
    rw [hfun] at h1
    have := h1.unique h2
    rw [this]; ring
  have hmeanb : Uk b L (d * (1 - θ)) 0 = 0 := by
    have hma := hmean
    unfold Uk at hma ⊢
    have e1 : tailP b L 0 = tailP a L 0 := by
      rw [← Gf_one, ← Gf_one, hG]; norm_num
    have e2 : tailE b L 1 = (1 - θ) * tailE a L 1 := by
      rw [← Gd_one b L hsb, ← Gd_one a L hsa, hGd]; norm_num
    simp only [zero_add] at hma ⊢
    rw [e1, e2]
    have : tailE a L 1 = L * d * tailP a L 0 := by linarith
    rw [this]; ring
  refine ⟨hmeanb, fun z => ?_⟩
  have hb := I1_gen b L (d * (1 - θ)) hsb hmeanb z
  have ha := I1_gen a L d hsa hmean (θ + (1 - θ) * z)
  rw [← hb, hGd, hG]
  have e : (1 - (θ + (1 - θ) * z)) = (1 - θ) * (1 - z) := by ring
  rw [e] at ha
  have : (1 - d * (1 - θ) + d * (1 - θ) * z) * ((1 - θ) * Gd a L (θ + (1 - θ) * z))
      - L * (d * (1 - θ)) * Gf a L (θ + (1 - θ) * z)
      = (1 - θ) * ((1 - d + d * (θ + (1 - θ) * z)) * Gd a L (θ + (1 - θ) * z)
        - L * d * Gf a L (θ + (1 - θ) * z)) := by ring
  rw [this, ha]
  ring

/-- TS is kept under independent strikes (`0 ≤ θ ≤ 1`). -/
theorem indep_TS (a b : ℕ → ℝ) (L : ℕ) (d θ : ℝ) (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1)
    (hsa : a (L + 1) = 0) (hsb : b (L + 1) = 0)
    (hmean : Uk a L d 0 = 0) (hG : ∀ z, Gf b L z = Gf a L (θ + (1 - θ) * z))
    (hTS : ∀ z, 0 ≤ z → 0 ≤ ∑ k ∈ range (L + 1), Tk a L d (k + 1) * z ^ k) (z : ℝ) (hz : 0 ≤ z) :
    0 ≤ ∑ k ∈ range (L + 1), Tk b L (d * (1 - θ)) (k + 1) * z ^ k := by
  obtain ⟨_, hid⟩ := indep_T a b L d θ hsa hsb hmean hG
  set Tb : ℝ → ℝ := fun y => ∑ k ∈ range (L + 1), Tk b L (d * (1 - θ)) (k + 1) * y ^ k with hTb
  have hne : ∀ y, 0 ≤ y → y ≠ 1 → 0 ≤ Tb y := by
    intro y hy hy1
    have h := hid y
    have h1 : (1 - y) ≠ 0 := sub_ne_zero.mpr (Ne.symm hy1)
    have hw : 0 ≤ θ + (1 - θ) * y := by nlinarith
    have : Tb y = (1 - θ) ^ 2 * ∑ k ∈ range (L + 1), Tk a L d (k + 1) * (θ + (1 - θ) * y) ^ k := by
      apply mul_left_cancel₀ h1
      simp only [hTb]
      rw [h]; ring
    rw [this]
    exact mul_nonneg (sq_nonneg _) (hTS _ hw)
  show 0 ≤ Tb z
  by_cases hz1 : z = 1
  · have hcont : Continuous Tb := by
      simp only [hTb]
      exact continuous_finsetSum _ (fun k _ => continuous_const.mul (continuous_pow k))
    have hclosed : IsClosed {y : ℝ | 0 ≤ Tb y} := isClosed_le continuous_const hcont
    have hsub : Set.Ioi (1 : ℝ) ⊆ {y : ℝ | 0 ≤ Tb y} := by
      intro y hy
      exact hne y (by linarith [Set.mem_Ioi.mp hy]) (ne_of_gt (Set.mem_Ioi.mp hy))
    have hcl := hclosed.closure_subset_iff.mpr hsub
    rw [closure_Ioi] at hcl
    rw [hz1]
    exact hcl (Set.mem_Ici.mpr le_rfl)
  · exact hne z hz hz1

end LineS
