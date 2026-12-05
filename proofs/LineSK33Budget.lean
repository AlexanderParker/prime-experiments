import Mathlib

/-!
# Line S, K33: the strike budget of a row on the fixed columns, and the strike identity

The two steps of the session 72 argument that go through for every q.

* `Fixed5 a n`: the column `n` is fixed in the class `a` of row 5, `(n + a) % 5 ∉ {1, 4}`.
* `block_three` (F1): for `p` coprime to 5, any 5 consecutive terms of an arithmetic progression of difference `p`
  hold exactly 3 fixed columns.
* `fixed_ap_blocks`, `fixed_ap_le`: of the first `k` terms, exactly `3 t` are fixed when `k = 5 t`, and at most
  `3 ⌊k / 5⌋ + min 3 (k mod 5)` in general.  A row's strikes in one class in `[1, N]` are such a progression
  (difference `p`, `k ≤ ⌈N / p⌉` terms), so the row strikes at most that many fixed columns in each class.
* `strike_identity` (step 2): if every column of `E` is struck, the strikes of the rows summed equal `|E|` plus
  the sum over `E` of (multiplicity - 1).
-/

open Finset

namespace LineS

/-- The column `n` is fixed in the class `a` of row 5. -/
def Fixed5 (a n : ℕ) : Prop := (n + a) % 5 ≠ 1 ∧ (n + a) % 5 ≠ 4

instance (a n : ℕ) : Decidable (Fixed5 a n) := by unfold Fixed5; infer_instance

theorem block_residue (s t c : ℕ) (hs : s < 5) (ht : t < 5) (hc : c < 5) (hc0 : c ≠ 0) :
    ((range 5).filter (fun j => (s + (t + j) * c) % 5 ≠ 1 ∧ (s + (t + j) * c) % 5 ≠ 4)).card = 3 := by
  interval_cases s <;> interval_cases t <;> interval_cases c <;> first | omega | decide

/-- F1: five consecutive terms of a progression of difference `p` (coprime to 5) hold exactly three fixed
columns. -/
theorem block_three (x0 p a j0 : ℕ) (hp : p % 5 ≠ 0) :
    ((range 5).filter (fun j => Fixed5 a (x0 + (j0 + j) * p))).card = 3 := by
  have key : ∀ j, (x0 + (j0 + j) * p + a) % 5 = ((x0 + a) % 5 + (j0 % 5 + j) * (p % 5)) % 5 := by
    intro j
    have ha : x0 + a ≡ (x0 + a) % 5 [MOD 5] := (Nat.mod_modEq _ _).symm
    have hj : j0 + j ≡ j0 % 5 + j [MOD 5] := Nat.ModEq.add_right j (Nat.mod_modEq j0 5).symm
    have hp' : p ≡ p % 5 [MOD 5] := (Nat.mod_modEq p 5).symm
    have h := Nat.ModEq.add ha (Nat.ModEq.mul hj hp')
    have e : x0 + (j0 + j) * p + a = x0 + a + (j0 + j) * p := by ring
    rw [e]
    exact h
  rw [← block_residue ((x0 + a) % 5) (j0 % 5) (p % 5) (Nat.mod_lt _ (by norm_num))
    (Nat.mod_lt _ (by norm_num)) (Nat.mod_lt _ (by norm_num)) hp]
  congr 1
  apply Finset.filter_congr
  intro j _
  simp only [Fixed5, key j]

theorem fixed_ap_sum_block (x0 p a t : ℕ) (hp : p % 5 ≠ 0) :
    ∑ i ∈ range 5, (if Fixed5 a (x0 + (5 * t + i) * p) then 1 else 0) = 3 := by
  rw [← Finset.card_filter]
  exact block_three x0 p a (5 * t) hp

/-- Of the first `5 t` terms of the progression exactly `3 t` are fixed. -/
theorem fixed_ap_blocks (x0 p a : ℕ) (hp : p % 5 ≠ 0) : ∀ t : ℕ,
    ((range (5 * t)).filter (fun j => Fixed5 a (x0 + j * p))).card = 3 * t := by
  intro t
  rw [Finset.card_filter]
  induction t with
  | zero => simp
  | succ t ih =>
      rw [show 5 * (t + 1) = 5 * t + 5 by ring, Finset.sum_range_add, ih, fixed_ap_sum_block x0 p a t hp]
      ring

/-- F1 with its rounding term: of the first `k` terms at most `3 ⌊k / 5⌋ + min 3 (k mod 5)` are fixed. -/
theorem fixed_ap_le (x0 p a k : ℕ) (hp : p % 5 ≠ 0) :
    ((range k).filter (fun j => Fixed5 a (x0 + j * p))).card ≤ 3 * (k / 5) + min 3 (k % 5) := by
  have hk : k = 5 * (k / 5) + k % 5 := (Nat.div_add_mod k 5).symm
  set t := k / 5
  set r := k % 5
  have hr : r < 5 := Nat.mod_lt _ (by norm_num)
  rw [hk, Finset.card_filter, Finset.sum_range_add]
  have h1 := fixed_ap_blocks x0 p a hp t
  rw [Finset.card_filter] at h1
  rw [h1]
  have hle_r : ∑ i ∈ range r, (if Fixed5 a (x0 + (5 * t + i) * p) then 1 else 0) ≤ r := by
    calc ∑ i ∈ range r, (if Fixed5 a (x0 + (5 * t + i) * p) then 1 else 0)
        ≤ ∑ _i ∈ range r, 1 := Finset.sum_le_sum (fun i _ => by split_ifs <;> omega)
      _ = r := by simp
  have hle_3 : ∑ i ∈ range r, (if Fixed5 a (x0 + (5 * t + i) * p) then 1 else 0) ≤ 3 := by
    rw [← fixed_ap_sum_block x0 p a t hp]
    exact Finset.sum_le_sum_of_subset (Finset.range_subset.mpr (fun x hx => Finset.mem_range.mpr (lt_trans hx hr)))
  have := le_min hle_3 hle_r
  omega

/-- Step 2, the strike identity: when every column of `E` is struck by some row of `R`, the strikes summed over
the rows equal `|E|` plus the sum over `E` of (multiplicity - 1). -/
theorem strike_identity {ι α : Type} (R : Finset ι) (E : Finset α) (st : ι → α → Prop)
    [∀ i x, Decidable (st i x)] (hcov : ∀ x ∈ E, ∃ i ∈ R, st i x) :
    ∑ i ∈ R, (E.filter (st i)).card = E.card + ∑ x ∈ E, ((R.filter (fun i => st i x)).card - 1) := by
  calc ∑ i ∈ R, (E.filter (st i)).card
      = ∑ i ∈ R, ∑ x ∈ E, (if st i x then 1 else 0) := by simp only [Finset.card_filter]
    _ = ∑ x ∈ E, ∑ i ∈ R, (if st i x then 1 else 0) := Finset.sum_comm
    _ = ∑ x ∈ E, (R.filter (fun i => st i x)).card := by simp only [Finset.card_filter]
    _ = ∑ x ∈ E, (1 + ((R.filter (fun i => st i x)).card - 1)) := by
        apply Finset.sum_congr rfl
        intro x hx
        obtain ⟨i, hi, hs⟩ := hcov x hx
        have : 1 ≤ (R.filter (fun i => st i x)).card :=
          Finset.card_pos.mpr ⟨i, Finset.mem_filter.mpr ⟨hi, hs⟩⟩
        omega
    _ = E.card + ∑ x ∈ E, ((R.filter (fun i => st i x)).card - 1) := by
        rw [Finset.sum_add_distrib, Finset.card_eq_sum_ones]

end LineS
