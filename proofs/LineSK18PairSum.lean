import LineSK9Pairs

/-!
# Line S, K18: the machine identity `E C(X, 2) = Σ_(1 ≤ j < L) (L - j) P(0, j open)`

Rows `rs` on the window `0 .. L - 1`.

* `X_succ`: `X` on `L + 1` columns is `X` on `L` columns plus the indicator of the column `L`.
* `choose_two_step`: `C(X_(L+1), 2) = C(X_L, 2) + Σ_(x < L) [x open][L open]`: each new open column pairs
  with every open column before it.
* `choose_two_pairs`: `E C(X_L, 2) = Σ_(y < L) Σ_(x < y) P(x, y open)`, any rows.
* `choose_two_mean`: if `P(x, y open) = R(y - x)` for `x < y` (the pair law depends only on the
  distance), then `E C(X_L, 2) = Σ_(1 ≤ j < L) (L - j) R(j)`.
* `choose_two_tooth`: on the one-tooth machine (rows `p > 0`) the pair law is shift invariant
  (`LineSK9Pairs.pair_tooth`), so `E C(X, 2) = Σ (L - j) P(0, j open)`.  This is the identity PAIR(1) used
  as a hypothesis in session 52.
-/

open Finset

namespace LineS

section general

variable {β : Type}

theorem Ico_zero_succ2 (L : ℕ) :
    Finset.Ico (0 : ℤ) ((L + 1 : ℕ) : ℤ) = insert (L : ℤ) (Finset.Ico 0 (L : ℤ)) := by
  ext x
  simp only [Finset.mem_Ico, Finset.mem_insert]
  push_cast
  omega

theorem X_succ (rs : List (Row β ℤ)) (l : List β) (L : ℕ) :
    X rs l (Finset.Ico (0 : ℤ) ((L + 1 : ℕ) : ℤ))
      = X rs l (Finset.Ico (0 : ℤ) (L : ℤ)) + (if opn rs l (L : ℤ) = true then 1 else 0) := by
  rw [Ico_zero_succ2]
  unfold X openSet
  rw [Finset.filter_insert]
  by_cases h : opn rs l (L : ℤ) = true
  · rw [if_pos h, if_pos h, Finset.card_insert_of_notMem]
    intro hm
    have := (Finset.mem_filter.mp hm).1
    simp at this
  · rw [if_neg h, if_neg h, add_zero]

theorem X_as_sum (rs : List (Row β ℤ)) (l : List β) : ∀ L : ℕ,
    (X rs l (Finset.Ico (0 : ℤ) (L : ℤ)) : ℝ) = ∑ x ∈ range L, (if opn rs l (x : ℤ) = true then (1:ℝ) else 0)
  | 0 => by simp [X, openSet]
  | L + 1 => by
      rw [X_succ, Finset.sum_range_succ, ← X_as_sum rs l L]
      push_cast
      split_ifs <;> simp

theorem choose_two_succ (n : ℕ) : ((n + 1).choose 2 : ℝ) = n.choose 2 + n := by
  rw [Nat.choose_succ_succ, Nat.choose_one_right]
  push_cast
  ring

theorem choose_two_step (rs : List (Row β ℤ)) (l : List β) (L : ℕ) :
    ((X rs l (Finset.Ico (0 : ℤ) ((L + 1 : ℕ) : ℤ))).choose 2 : ℝ)
      = (X rs l (Finset.Ico (0 : ℤ) (L : ℤ))).choose 2
        + ∑ x ∈ range L, (if opn rs l (x : ℤ) = true ∧ opn rs l (L : ℤ) = true then (1:ℝ) else 0) := by
  rw [X_succ]
  by_cases h : opn rs l (L : ℤ) = true
  · rw [if_pos h, choose_two_succ, X_as_sum]
    congr 1
    apply Finset.sum_congr rfl
    intro x _
    by_cases hx : opn rs l (x : ℤ) = true <;> simp [hx, h]
  · rw [if_neg h, add_zero]
    simp [h]

theorem choose_two_pairs (rs : List (Row β ℤ)) : ∀ L : ℕ,
    Ex rs (fun l => ((X rs l (Finset.Ico (0 : ℤ) (L : ℤ))).choose 2 : ℝ))
      = ∑ y ∈ range L, ∑ x ∈ range y,
          Ex rs (fun l => if opn rs l (x : ℤ) = true ∧ opn rs l (y : ℤ) = true then (1:ℝ) else 0)
  | 0 => by
      have := Ex_smul rs 0 (fun _ => (0 : ℝ))
      simp only [zero_mul] at this
      simp [X, openSet, this]
  | L + 1 => by
      simp only [choose_two_step]
      rw [Ex_add, choose_two_pairs rs L, Finset.sum_range_succ, Ex_sum]

/-- The pair sum: a pair law that depends only on the distance gives `E C(X, 2) = Σ (L - j) R(j)`. -/
theorem choose_two_mean (rs : List (Row β ℤ)) (R : ℕ → ℝ)
    (hR : ∀ x y : ℕ, x < y →
      Ex rs (fun l => if opn rs l (x : ℤ) = true ∧ opn rs l (y : ℤ) = true then (1:ℝ) else 0) = R (y - x))
    (L : ℕ) :
    Ex rs (fun l => ((X rs l (Finset.Ico (0 : ℤ) (L : ℤ))).choose 2 : ℝ))
      = ∑ j ∈ Finset.Ico 1 L, ((L : ℝ) - j) * R j := by
  rw [choose_two_pairs]
  induction L with
  | zero => simp
  | succ L ih =>
      rw [Finset.sum_range_succ, ih]
      have hin : ∑ x ∈ range L, Ex rs (fun l => if opn rs l (x : ℤ) = true ∧ opn rs l (L : ℤ) = true
          then (1:ℝ) else 0) = ∑ j ∈ Finset.Ico 1 (L + 1), R j := by
        rw [Finset.sum_congr rfl (fun x hx => hR x L (Finset.mem_range.mp hx))]
        rw [Finset.sum_Ico_eq_sum_range, show L + 1 - 1 = L by omega]
        rw [← Finset.sum_range_reflect]
        apply Finset.sum_congr rfl
        intro x hx
        have := Finset.mem_range.mp hx
        congr 1
        omega
      rw [hin]
      rcases Nat.eq_zero_or_pos L with rfl | hL
      · simp
      rw [Finset.sum_Ico_succ_top (by omega), Finset.sum_Ico_succ_top (by omega)]
      push_cast
      have : ∑ j ∈ Finset.Ico 1 L, (((L : ℝ) + 1) - j) * R j
          = ∑ j ∈ Finset.Ico 1 L, ((L : ℝ) - j) * R j + ∑ j ∈ Finset.Ico 1 L, R j := by
        rw [← Finset.sum_add_distrib]
        apply Finset.sum_congr rfl
        intro j _
        ring
      rw [this]
      ring

end general

/-- One tooth: `E C(X, 2) = Σ_(1 ≤ j < L) (L - j) P(0, j open)`. -/
theorem choose_two_tooth (ps : List ℕ) (hpos : ∀ p ∈ ps, 0 < p) (L : ℕ) :
    Ex (ps.map toothRow) (fun l => ((X (ps.map toothRow) l (Finset.Ico (0 : ℤ) (L : ℤ))).choose 2 : ℝ))
      = ∑ j ∈ Finset.Ico 1 L, ((L : ℝ) - j) * Ex (ps.map toothRow)
          (fun l => if opn (ps.map toothRow) l 0 = true ∧ opn (ps.map toothRow) l (j : ℤ) = true
            then (1:ℝ) else 0) := by
  apply choose_two_mean
  intro x y hxy
  have h1 := pair_tooth ps hpos (x : ℤ) ((y : ℤ) - x)
  have h2 := pair_tooth ps hpos 0 (((y - x : ℕ) : ℤ))
  rw [show (x : ℤ) + ((y : ℤ) - x) = y by ring] at h1
  rw [zero_add] at h2
  rw [h1, h2]
  push_cast [Nat.cast_sub hxy.le]
  rfl

end LineS
