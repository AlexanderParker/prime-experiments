import LineSK7EasyRow

/-!
# Line S, K10: the recursions of T and D through any row (B3 of session 53, B4 of session 54)

The machine `M ++ [r]`, any row `r` with `n` phases, every column of the window `V` (and the next
column `y0` for D) struck at `t` of the phases; `θ = t / n`, `d' = d (1 - θ)`.  At the phase vector `l`
of `M`, the phase `c` of `r` strikes `m_c` of the open columns (`mc`); `Σ_c m_c = t X`.

* `Ex_append_one`, `X_append_one`: `E_(M+r) F(X') = E_M (1/n) Σ_c F(X - m_c)`.
* `taylor`: `f(x - m) = f(x) - m (f(x) - f(x - 1)) + Σ_(i < m - 1) (m - 1 - i) D2f(x - i)` for `m ≤ x`.
* `d2_gT`: the second difference of the integrand of `T_k` lives on the three counts `k, k + 1, k + 2`.
* `T_any_row` (B3): `T'_k = (easy right side) + (1/n) [d'(L - k) V_k - (d'(L - 2k) + k + 1) V_(k+1)
  + k (1 - d') V_(k+2)]`, `V_j = E_M Σ_c Π_c(j)`, `Π_c(j) = Σ_(i < m_c - 1) (m_c - 1 - i) [X - i = j]`.
* `D_any_row` (B4): `D'_k = (easy right side) - (1/n) μ_(k+1) + (1/n) [VY_(k+2) - VY_(k+1) - d'(V_(k+2) - V_(k+1))]`,
  `μ_(k+1) = E_M[Y Σ_(c on y0) m_c; X = k + 1]`, `VY_j = E_M[Y Σ_(c off y0) Π_c(j)]`.
-/

open Finset

namespace LineS

variable {β α : Type} [DecidableEq α]

/-- The number of open columns of `V` that the phase `cc` of `r` strikes. -/
def mc (M : List (Row β α)) (r : Row β α) (l : List β) (V : Finset α) (cc : β) : ℕ :=
  ((openSet M l V).filter (fun x => r.hit cc x = true)).card

theorem Ex_append_one (M : List (Row β α)) (r : Row β α) (F : List β → ℝ) :
    Ex (M ++ [r]) F = Ex M (fun l => (∑ cc ∈ r.Φ, F (l ++ [cc])) / r.Φ.card) := by
  rw [Ex_append]
  simp [Ex]

theorem X_append_one (M : List (Row β α)) (r : Row β α) (l : List β) (V : Finset α) (cc : β)
    (hl : l.length = M.length) :
    X (M ++ [r]) (l ++ [cc]) V = X M l V - mc M r l V cc ∧ mc M r l V cc ≤ X M l V := by
  unfold X mc
  rw [openSet_append M [r] l [cc] V hl]
  have e : openSet [r] [cc] (openSet M l V) = (openSet M l V).filter (fun x => ¬ r.hit cc x = true) := by
    unfold openSet; apply Finset.filter_congr; intro x _; simp [opn]
  rw [e]
  have h := Finset.card_filter_add_card_filter_not (s := openSet M l V) (fun x => r.hit cc x = true)
  constructor
  · omega
  · exact Finset.card_filter_le _ _

theorem sum_mc (M : List (Row β α)) (r : Row β α) (l : List β) (V : Finset α) (t : ℝ)
    (ht : ∀ x ∈ V, ((r.Φ.filter (fun c => r.hit c x = true)).card : ℝ) = t) :
    ∑ cc ∈ r.Φ, (mc M r l V cc : ℝ) = t * X M l V := by
  unfold mc X
  have hO := openSet_subset M l V
  have h1 : ∀ cc ∈ r.Φ, (((openSet M l V).filter (fun x => r.hit cc x = true)).card : ℝ)
      = ∑ x ∈ openSet M l V, (if r.hit cc x = true then (1:ℝ) else 0) := by
    intro cc _
    simp only [Finset.card_filter, Nat.cast_sum, Nat.cast_ite, Nat.cast_one, Nat.cast_zero]
  rw [Finset.sum_congr rfl h1, Finset.sum_comm]
  have h2 : ∀ x ∈ openSet M l V, ∑ cc ∈ r.Φ, (if r.hit cc x = true then (1:ℝ) else 0) = t := by
    intro x hx
    rw [← ht x (hO hx)]
    simp only [Finset.card_filter, Nat.cast_sum, Nat.cast_ite, Nat.cast_one, Nat.cast_zero]
  rw [Finset.sum_congr rfl h2, Finset.sum_const, nsmul_eq_mul]
  ring

noncomputable def d2 (f : ℕ → ℝ) (y : ℕ) : ℝ := f y - 2 * f (y - 1) + f (y - 2)

/-- The discrete Taylor formula. -/
theorem taylor (f : ℕ → ℝ) (x : ℕ) : ∀ m, m ≤ x →
    f (x - m) = f x - m * (f x - f (x - 1))
      + ∑ i ∈ range (m - 1), ((m : ℝ) - 1 - i) * d2 f (x - i)
  | 0, _ => by simp
  | 1, _ => by simp
  | m + 2, h => by
      have ih := taylor f x (m + 1) (by omega)
      set g : ℕ → ℝ := fun i => f (x - i) - f (x - i - 1) with hg
      have hD : ∀ i, d2 f (x - i) = g i - g (i + 1) := by
        intro i
        simp only [hg, d2]
        rw [show x - (i + 1) = x - i - 1 by omega, show x - i - 1 - 1 = x - i - 2 by omega]
        ring
      have htel : ∑ i ∈ range (m + 1), d2 f (x - i) = g 0 - g (m + 1) := by
        rw [Finset.sum_congr rfl (fun i _ => hD i), Finset.sum_range_sub']
      have hS : ∑ i ∈ range (m + 2 - 1), (((m + 2 : ℕ) : ℝ) - 1 - i) * d2 f (x - i)
          = ∑ i ∈ range (m + 1 - 1), (((m + 1 : ℕ) : ℝ) - 1 - i) * d2 f (x - i)
            + ∑ i ∈ range (m + 1), d2 f (x - i) := by
        rw [show m + 2 - 1 = m + 1 by omega, show m + 1 - 1 = m by omega, Finset.sum_range_succ,
          Finset.sum_range_succ (fun i => d2 f (x - i))]
        have : ∑ i ∈ range m, (((m + 2 : ℕ) : ℝ) - 1 - i) * d2 f (x - i)
            = ∑ i ∈ range m, (((m + 1 : ℕ) : ℝ) - 1 - i) * d2 f (x - i) + ∑ i ∈ range m, d2 f (x - i) := by
          rw [← Finset.sum_add_distrib]
          apply Finset.sum_congr rfl
          intro i _
          push_cast; ring
        rw [this]
        push_cast
        ring
      rw [hS, htel]
      have hg0 : g 0 = f x - f (x - 1) := by simp [hg]
      have hgm : g (m + 1) = f (x - (m + 1)) - f (x - (m + 2)) := by
        simp only [hg]
        rw [show x - (m + 1) - 1 = x - (m + 2) by omega]
      rw [hg0, hgm]
      push_cast at ih ⊢
      linarith

/-- The second difference of the integrand of `T_k` at `y ≥ 2`. -/
theorem d2_gT (L : ℕ) (e : ℝ) (k y : ℕ) (hy : 2 ≤ y) :
    d2 (gT L e k) y = e * ((L : ℝ) - k) * (if y = k then 1 else 0)
      - (e * ((L : ℝ) - 2 * k) + k + 1) * (if y = k + 1 then 1 else 0)
      + k * (1 - e) * (if y = k + 2 then 1 else 0) := by
  obtain ⟨z, rfl⟩ : ∃ z, y = z + 2 := ⟨y - 2, by omega⟩
  unfold d2 gT
  rw [show z + 2 - 1 = z + 1 by omega, show z + 2 - 2 = z by omega]
  split_ifs <;> first | (exfalso; omega) | (push_cast; ring1) |
    (obtain rfl : k = z + 2 := by omega
     push_cast; ring1) |
    (obtain rfl : k = z + 1 := by omega
     push_cast; ring1) |
    (obtain rfl : k = z := by omega
     push_cast; ring1)

/-- The second difference of `[x ≤ k]` at `y ≥ 2`. -/
theorem d2_le (k y : ℕ) (hy : 2 ≤ y) :
    d2 (fun x => if x ≤ k then (1:ℝ) else 0) y
      = (if y = k + 2 then 1 else 0) - (if y = k + 1 then 1 else 0) := by
  obtain ⟨z, rfl⟩ : ∃ z, y = z + 2 := ⟨y - 2, by omega⟩
  unfold d2
  simp only
  rw [show z + 2 - 1 = z + 1 by omega, show z + 2 - 2 = z by omega]
  split_ifs <;> first | (exfalso; omega) | ring1

/-- `Π_c(j)`: the shared strikes of a phase with `m` openings, placed at the counts `X - i`. -/
noncomputable def Pi (m x j : ℕ) : ℝ := ∑ i ∈ range (m - 1), ((m : ℝ) - 1 - i) * (if x - i = j then 1 else 0)

/-- The second-order part of the Taylor formula for `gT`, in terms of `Π`. -/
theorem second_gT (L : ℕ) (e : ℝ) (k x m : ℕ) (hm : m ≤ x) :
    ∑ i ∈ range (m - 1), ((m : ℝ) - 1 - i) * d2 (gT L e k) (x - i)
      = e * ((L : ℝ) - k) * Pi m x k - (e * ((L : ℝ) - 2 * k) + k + 1) * Pi m x (k + 1)
        + k * (1 - e) * Pi m x (k + 2) := by
  unfold Pi
  rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i hi
  have hi' : i < m - 1 := Finset.mem_range.mp hi
  rw [d2_gT L e k (x - i) (by omega)]
  ring

theorem second_le (k x m : ℕ) (hm : m ≤ x) :
    ∑ i ∈ range (m - 1), ((m : ℝ) - 1 - i) * d2 (fun x => if x ≤ k then (1:ℝ) else 0) (x - i)
      = Pi m x (k + 2) - Pi m x (k + 1) := by
  unfold Pi
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i hi
  have hi' : i < m - 1 := Finset.mem_range.mp hi
  rw [d2_le k (x - i) (by omega)]
  ring

/-- B3: the recursion of `T` through any row. -/
theorem T_any_row (M : List (Row β α)) (r : Row β α) (V : Finset α) (hn : r.Φ.card ≠ 0) (t : ℝ)
    (ht : ∀ x ∈ V, ((r.Φ.filter (fun c => r.hit c x = true)).card : ℝ) = t) (L k : ℕ) (d : ℝ) :
    Ex (M ++ [r]) (fun l => gT L (d * (1 - t / r.Φ.card)) k (X (M ++ [r]) l V))
      = Ex M (fun l => (1 - (k + 1) * (t / r.Φ.card)) * gT L d k (X M l V)
          + k * (t / r.Φ.card) * gT L d (k + 1) (X M l V)
          + d * (t / r.Φ.card) ^ 2 * k * ((k + 1) * (if X M l V = k + 1 then 1 else 0)
            + ((L : ℝ) - k) * (if X M l V = k then 1 else 0)))
        + 1 / r.Φ.card * ((d * (1 - t / r.Φ.card)) * ((L : ℝ) - k)
            * Ex M (fun l => ∑ cc ∈ r.Φ, Pi (mc M r l V cc) (X M l V) k)
          - ((d * (1 - t / r.Φ.card)) * ((L : ℝ) - 2 * k) + k + 1)
            * Ex M (fun l => ∑ cc ∈ r.Φ, Pi (mc M r l V cc) (X M l V) (k + 1))
          + k * (1 - d * (1 - t / r.Φ.card))
            * Ex M (fun l => ∑ cc ∈ r.Φ, Pi (mc M r l V cc) (X M l V) (k + 2))) := by
  have hn' : (r.Φ.card : ℝ) ≠ 0 := by exact_mod_cast hn
  set θ := t / r.Φ.card with hθ
  set e := d * (1 - θ) with he
  rw [← Ex_smul, ← Ex_smul, ← Ex_smul, ← Ex_sub, ← Ex_add, ← Ex_smul, ← Ex_add, Ex_append_one]
  apply Ex_congr
  intro l hl
  set x := X M l V with hx
  have hterm : ∀ cc ∈ r.Φ, gT L e k (X (M ++ [r]) (l ++ [cc]) V)
      = gT L e k x - (mc M r l V cc : ℝ) * (gT L e k x - gT L e k (x - 1))
        + (e * ((L : ℝ) - k) * Pi (mc M r l V cc) x k
          - (e * ((L : ℝ) - 2 * k) + k + 1) * Pi (mc M r l V cc) x (k + 1)
          + k * (1 - e) * Pi (mc M r l V cc) x (k + 2)) := by
    intro cc _
    obtain ⟨h1, h2⟩ := X_append_one M r l V cc hl
    rw [h1, ← hx]
    rw [← hx] at h2
    rw [taylor (gT L e k) x _ h2, second_gT L e k x _ h2]
  have hm := sum_mc M r l V t ht
  rw [← hx] at hm
  have hS : ∑ cc ∈ r.Φ, gT L e k (X (M ++ [r]) (l ++ [cc]) V)
      = (r.Φ.card : ℝ) * gT L e k x - t * x * (gT L e k x - gT L e k (x - 1))
        + (e * ((L : ℝ) - k) * ∑ cc ∈ r.Φ, Pi (mc M r l V cc) x k
          - (e * ((L : ℝ) - 2 * k) + k + 1) * ∑ cc ∈ r.Φ, Pi (mc M r l V cc) x (k + 1)
          + k * (1 - e) * ∑ cc ∈ r.Φ, Pi (mc M r l V cc) x (k + 2)) := by
    rw [Finset.sum_congr rfl hterm, Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_const,
      nsmul_eq_mul, ← Finset.sum_mul, hm, Finset.sum_add_distrib, Finset.sum_sub_distrib,
      ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum]
  rw [hS]
  have hp := T_point L d θ k x
  rw [← he] at hp
  rw [← hp, hθ]
  field_simp
  ring

/-- The first-order part of B4, count by count. -/
theorem D_first (d θ : ℝ) (k x : ℕ) (Y : Bool) :
    (1 - (k + 2) * θ) * gD d k x Y + (k + 1) * θ * gD d (k + 1) x Y
      + d * θ ^ 2 * (k + 1) * (if x = k + 1 then 1 else 0)
    = (if x ≤ k then (1:ℝ) else 0) * ((1 - θ) * (if Y = true then 1 else 0) - d * (1 - θ))
      + θ * x * (if x = k + 1 then 1 else 0) * ((if Y = true then 1 else 0) - d * (1 - θ)) := by
  unfold gD
  split_ifs <;> first | (exfalso; omega) | ring1 |
    (obtain rfl : x = k + 1 := by omega
     push_cast; ring1)

/-- B4: the recursion of `D` through any row. -/
theorem D_any_row (M : List (Row β α)) (r : Row β α) (V : Finset α) (y0 : α) (hy0 : y0 ∉ V)
    (hn : r.Φ.card ≠ 0) (t : ℝ)
    (ht : ∀ x ∈ insert y0 V, ((r.Φ.filter (fun c => r.hit c x = true)).card : ℝ) = t) (k : ℕ) (d : ℝ) :
    Ex (M ++ [r]) (fun l => gD (d * (1 - t / r.Φ.card)) k (X (M ++ [r]) l V) (opn (M ++ [r]) l y0))
      = Ex M (fun l => (1 - (k + 2) * (t / r.Φ.card)) * gD d k (X M l V) (opn M l y0)
          + (k + 1) * (t / r.Φ.card) * gD d (k + 1) (X M l V) (opn M l y0)
          + d * (t / r.Φ.card) ^ 2 * (k + 1) * (if X M l V = k + 1 then 1 else 0))
        - 1 / r.Φ.card * Ex M (fun l => (if opn M l y0 = true then 1 else 0)
            * (∑ cc ∈ r.Φ.filter (fun c => r.hit c y0 = true), (mc M r l V cc : ℝ))
            * (if X M l V = k + 1 then 1 else 0))
        + 1 / r.Φ.card * (Ex M (fun l => (if opn M l y0 = true then 1 else 0)
            * ∑ cc ∈ r.Φ.filter (fun c => ¬ r.hit c y0 = true),
              (Pi (mc M r l V cc) (X M l V) (k + 2) - Pi (mc M r l V cc) (X M l V) (k + 1)))
          - d * (1 - t / r.Φ.card) * Ex M (fun l => ∑ cc ∈ r.Φ,
              (Pi (mc M r l V cc) (X M l V) (k + 2) - Pi (mc M r l V cc) (X M l V) (k + 1)))) := by
  have hn' : (r.Φ.card : ℝ) ≠ 0 := by exact_mod_cast hn
  have htV : ∀ x ∈ V, ((r.Φ.filter (fun c => r.hit c x = true)).card : ℝ) = t :=
    fun x hx => ht x (Finset.mem_insert_of_mem hx)
  have hty : ((r.Φ.filter (fun c => r.hit c y0 = true)).card : ℝ) = t := ht y0 (Finset.mem_insert_self _ _)
  set θ := t / r.Φ.card with hθ
  set e := d * (1 - θ) with he
  set f : ℕ → ℝ := fun x => if x ≤ k then (1:ℝ) else 0 with hf
  rw [← Ex_smul, ← Ex_sub, ← Ex_smul, ← Ex_sub, ← Ex_smul, ← Ex_add, Ex_append_one]
  apply Ex_congr
  intro l hl
  set x := X M l V with hx
  set Y := opn M l y0 with hY
  have hfx : f x - f (x - 1) = -(if x = k + 1 then 1 else 0) := by
    simp only [hf]
    split_ifs <;> first | (exfalso; omega) | ring1
  -- each phase
  have hexp : ∀ cc ∈ r.Φ, f (X (M ++ [r]) (l ++ [cc]) V)
      = f x + (mc M r l V cc : ℝ) * (if x = k + 1 then 1 else 0)
        + (Pi (mc M r l V cc) x (k + 2) - Pi (mc M r l V cc) x (k + 1)) := by
    intro cc _
    obtain ⟨h1, h2⟩ := X_append_one M r l V cc hl
    rw [h1, ← hx]
    rw [← hx] at h2
    rw [taylor f x _ h2, second_le k x _ h2, hfx]
    ring
  have hterm : ∀ cc ∈ r.Φ, gD e k (X (M ++ [r]) (l ++ [cc]) V) (opn (M ++ [r]) (l ++ [cc]) y0)
      = (if Y = true then 1 else 0) * (if r.hit cc y0 = true then 0 else 1) * f (X (M ++ [r]) (l ++ [cc]) V)
        - e * f (X (M ++ [r]) (l ++ [cc]) V) := by
    intro cc _
    rw [opn_append M [r] l [cc] y0 hl]
    unfold gD
    simp only [hf, opn, Bool.and_true]
    rw [← hY]
    cases Y <;> cases r.hit cc y0 <;> simp
  rw [Finset.sum_congr rfl hterm, Finset.sum_sub_distrib, ← Finset.mul_sum]
  have hsplit : ∑ cc ∈ r.Φ, (if Y = true then (1:ℝ) else 0) * (if r.hit cc y0 = true then 0 else 1)
        * f (X (M ++ [r]) (l ++ [cc]) V)
      = (if Y = true then (1:ℝ) else 0) * ∑ cc ∈ r.Φ.filter (fun c => ¬ r.hit c y0 = true),
          f (X (M ++ [r]) (l ++ [cc]) V) := by
    rw [Finset.mul_sum, Finset.sum_filter]
    apply Finset.sum_congr rfl
    intro cc _
    split_ifs <;> ring
  rw [hsplit]
  have hall := sum_mc M r l V t htV
  rw [← hx] at hall
  have hoff : ∑ cc ∈ r.Φ.filter (fun c => ¬ r.hit c y0 = true), (mc M r l V cc : ℝ)
      = t * x - ∑ cc ∈ r.Φ.filter (fun c => r.hit c y0 = true), (mc M r l V cc : ℝ) := by
    rw [← hall, ← Finset.sum_filter_add_sum_filter_not r.Φ (fun c => r.hit c y0 = true)]
    ring
  have hcard : ((r.Φ.filter (fun c => ¬ r.hit c y0 = true)).card : ℝ) = r.Φ.card - t := by
    have h := Finset.card_filter_add_card_filter_not (s := r.Φ) (fun c => r.hit c y0 = true)
    have h2 := congrArg (fun n : ℕ => (n : ℝ)) h
    push_cast at h2
    linarith
  have hFoff : ∑ cc ∈ r.Φ.filter (fun c => ¬ r.hit c y0 = true), f (X (M ++ [r]) (l ++ [cc]) V)
      = ((r.Φ.card : ℝ) - t) * f x
        + (t * x - ∑ cc ∈ r.Φ.filter (fun c => r.hit c y0 = true), (mc M r l V cc : ℝ))
          * (if x = k + 1 then 1 else 0)
        + ∑ cc ∈ r.Φ.filter (fun c => ¬ r.hit c y0 = true),
            (Pi (mc M r l V cc) x (k + 2) - Pi (mc M r l V cc) x (k + 1)) := by
    rw [Finset.sum_congr rfl (fun cc hc => hexp cc (Finset.mem_of_mem_filter cc hc)),
      Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul, ← Finset.sum_mul,
      hoff, hcard]
  have hFall : ∑ cc ∈ r.Φ, f (X (M ++ [r]) (l ++ [cc]) V)
      = (r.Φ.card : ℝ) * f x + t * x * (if x = k + 1 then 1 else 0)
        + ∑ cc ∈ r.Φ, (Pi (mc M r l V cc) x (k + 2) - Pi (mc M r l V cc) x (k + 1)) := by
    rw [Finset.sum_congr rfl hexp, Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_const,
      nsmul_eq_mul, ← Finset.sum_mul, hall]
  rw [hFoff, hFall]
  have hpt := D_first d θ k x Y
  rw [← he] at hpt
  rw [hpt, hθ]
  simp only [hf]
  field_simp
  ring

end LineS
