import LineSK42EighthLayer

/-!
# Line S, K43: forced slack is local (test (K) at q = 31)

* `slack_superadd`: the slack (sum of hits minus the size of the union) of two disjoint groups of rows together is at
  least the sum of their slacks: `(s1 - |X|) + (s2 - |Y|) ≤ (s1 + s2) - |X ∪ Y|`.
* `crt_once`: for coprime `p, p'` with `N < p p'`, two columns of `[1, N]` in the same class mod `p` and mod `p'` are
  equal.
* `pair_cap`, `pair_cap4`: one class of row `p` and one class of row `p'` meet in at most one column of `[1, N]`; two
  rows, each striking two classes, share at most 4 columns of `[1, N]`.
-/

namespace LineS

theorem slack_superadd {α : Type*} [DecidableEq α] (s1 s2 : ℤ) (X Y : Finset α) :
    (s1 - X.card) + (s2 - Y.card) ≤ (s1 + s2) - ((X ∪ Y).card : ℤ) := by
  have h : ((X ∪ Y).card : ℤ) ≤ X.card + Y.card := by exact_mod_cast Finset.card_union_le X Y
  linarith

theorem crt_once {p p' N x y : ℕ} (hc : Nat.Coprime p p') (hN : N < p * p') (hx : x ≤ N) (hy : y ≤ N)
    (h1 : x ≡ y [MOD p]) (h2 : x ≡ y [MOD p']) : x = y := by
  have h : x ≡ y [MOD p * p'] := (Nat.modEq_and_modEq_iff_modEq_mul hc).mp ⟨h1, h2⟩
  unfold Nat.ModEq at h
  rwa [Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega)] at h

theorem pair_cap {p p' N : ℕ} (hc : Nat.Coprime p p') (hN : N < p * p') (r r' : ℕ) :
    ((Finset.Icc 1 N).filter (fun x => x % p = r % p ∧ x % p' = r' % p')).card ≤ 1 := by
  rw [Finset.card_le_one]
  intro a ha b hb
  simp only [Finset.mem_filter, Finset.mem_Icc] at ha hb
  exact crt_once hc hN ha.1.2 hb.1.2 (ha.2.1.trans hb.2.1.symm) (ha.2.2.trans hb.2.2.symm)

theorem pair_cap4 {p p' N : ℕ} (hc : Nat.Coprime p p') (hN : N < p * p') (a b c d : ℕ) :
    ((Finset.Icc 1 N).filter (fun x => (x % p = a % p ∨ x % p = b % p) ∧
      (x % p' = c % p' ∨ x % p' = d % p'))).card ≤ 4 := by
  have e : (Finset.Icc 1 N).filter (fun x => (x % p = a % p ∨ x % p = b % p) ∧
      (x % p' = c % p' ∨ x % p' = d % p')) =
      ((Finset.Icc 1 N).filter (fun x => x % p = a % p ∧ x % p' = c % p') ∪
        (Finset.Icc 1 N).filter (fun x => x % p = a % p ∧ x % p' = d % p')) ∪
      ((Finset.Icc 1 N).filter (fun x => x % p = b % p ∧ x % p' = c % p') ∪
        (Finset.Icc 1 N).filter (fun x => x % p = b % p ∧ x % p' = d % p')) := by
    ext x
    simp only [Finset.mem_filter, Finset.mem_union]
    tauto
  rw [e]
  calc _ ≤ _ := Finset.card_union_le _ _
    _ ≤ (1 + 1) + (1 + 1) :=
      add_le_add ((Finset.card_union_le _ _).trans (add_le_add (pair_cap hc hN a c) (pair_cap hc hN a d)))
        ((Finset.card_union_le _ _).trans (add_le_add (pair_cap hc hN b c) (pair_cap hc hN b d)))

end LineS
