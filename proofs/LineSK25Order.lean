import LineSK3LemmaK

/-!
# Line S, K25: the class covering does not depend on the order of the chain (H1)

Rows `rs` (every row with a phase), a list `cs` of columns taken in any order.  The chain takes the columns
one at a time: the factor at the step `k` is `c(P_(k+1)) / c(P_k)`, `P_k` the set of the first `k` columns
(`1 - mu_k`, `mu_k` the conditional miss of the `k`-th column given the earlier ones struck).

* `c_empty`: `c rs ∅ = 1`.
* `telescope`: `∏_(k < n) f(k + 1)/f(k) = f(n)/f(0)` when `f` has no zero.
* `chainProd_eq`: when every prefix is alive (`c(P_k) ≠ 0`), the product of the chain factors is
  `c rs (cs.toFinset)`, the covering of the set of the columns.
* `chainProd_order`: two orders of the same columns give the same product.  Only the prefixes, and so the
  prefix slacks `k ln(1 - δ) - ln c(P_k)`, depend on the order; the prefix slack is a function of the set `P_k`.
-/

open Finset

namespace LineS

variable {β α : Type} [DecidableEq α]

theorem c_empty (rs : List (Row β α)) (hg : Good rs) : c rs ∅ = 1 := by
  unfold c
  have : ∀ l : List β, openSet rs l (∅ : Finset α) = ∅ := fun l => by simp [openSet]
  simp only [this, if_true]
  exact Ex_const rs hg 1

theorem telescope (f : ℕ → ℝ) (hf : ∀ k, f k ≠ 0) : ∀ n : ℕ,
    ∏ k ∈ range n, f (k + 1) / f k = f n / f 0
  | 0 => by simp [div_self (hf 0)]
  | n + 1 => by
      rw [Finset.prod_range_succ, telescope f hf n]
      field_simp [hf n, hf 0]

/-- The product of the chain factors along the order `cs`. -/
noncomputable def chainProd (rs : List (Row β α)) (cs : List α) : ℝ :=
  ∏ k ∈ range cs.length, c rs (cs.take (k + 1)).toFinset / c rs (cs.take k).toFinset

theorem chainProd_eq (rs : List (Row β α)) (hg : Good rs) (cs : List α)
    (hpos : ∀ k, k ≤ cs.length → c rs (cs.take k).toFinset ≠ 0) :
    chainProd rs cs = c rs cs.toFinset := by
  unfold chainProd
  set f : ℕ → ℝ := fun k => c rs (cs.take (min k cs.length)).toFinset with hf
  have hf0 : ∀ k, f k ≠ 0 := fun k => hpos _ (min_le_right _ _)
  have h1 : ∀ k ∈ range cs.length,
      c rs (cs.take (k + 1)).toFinset / c rs (cs.take k).toFinset = f (k + 1) / f k := by
    intro k hk
    have hk' := Finset.mem_range.mp hk
    simp only [hf, min_eq_left (show k + 1 ≤ cs.length by omega), min_eq_left (show k ≤ cs.length by omega)]
  rw [Finset.prod_congr rfl h1, telescope f hf0]
  simp only [hf, min_self, Nat.zero_min, List.take_zero, List.toFinset_nil, List.take_length]
  rw [c_empty rs hg, div_one]

/-- H1: the class covering does not depend on the order of the chain. -/
theorem chainProd_order (rs : List (Row β α)) (hg : Good rs) (cs ds : List α) (hset : cs.toFinset = ds.toFinset)
    (hc : ∀ k, k ≤ cs.length → c rs (cs.take k).toFinset ≠ 0)
    (hd : ∀ k, k ≤ ds.length → c rs (ds.take k).toFinset ≠ 0) :
    chainProd rs cs = chainProd rs ds := by
  rw [chainProd_eq rs hg cs hc, chainProd_eq rs hg ds hd, hset]

end LineS
