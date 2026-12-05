import LineSK34Legs

/-!
# Line S, K35: the real tuple, its window zone, and the descent

The machine `q` of `MirrorLegs`, at the real tuple (the mirror walk).

* `open_of_prime_gt`: a prime above `q` on a leg is open.
* `descent_open`, `descent_aligned`: a column open (aligned) for the smaller machine `z`, with its numbers below
  `(z + 1)^2` and above `q`, is open (aligned) for the machine `q`.  So an aligned column of the machine `z` in a
  window `(t0, N]` with `q < 6 (t0 + 1) - 1` and `6 N + 1 < (z + 1)^2` bounds the first aligned column of `q`.
* `aligned_iff_twin`: in the window zone (`6 n + 1 < (q + 1)^2`), column `n ≥ 1` is aligned iff `6 n - 1` and
  `6 n + 1` are primes above `q`.
* `first_aligned_le`: the descent in the form used by the argument: if the machine `z` has an aligned column `n` with
  `q < 6 n - 1`, `6 n + 1 < (z + 1)^2` and `n ≤ N`, then the machine `q` has an aligned column in `[1, N]`.
-/

namespace MirrorLegs

/-- A prime above `q` on the leg `e` is open on the machine `q`. -/
theorem open_of_prime_gt {e : ℤ} (he : e = 1 ∨ e = -1) {q n : ℕ} (hn : 1 ≤ n)
    (hpr : (leg e n).natAbs.Prime) (hq : (q : ℤ) < leg e n) : IsOpen q (leg e n) := by
  intro p hp hd
  have hm := mem_rows.mp hp
  have hpos : (0 : ℤ) ≤ leg e n := by have := leg_pos he hn; omega
  have habs : ((leg e n).natAbs : ℤ) = leg e n := Int.natAbs_of_nonneg hpos
  have hd' : p ∣ (leg e n).natAbs := Int.natCast_dvd.mp hd
  rcases Nat.Prime.eq_one_or_self_of_dvd hpr p hd' with h | h
  · omega
  · have h1 : (p : ℤ) = leg e n := by rw [h, habs]
    have h2 : (p : ℤ) ≤ (q : ℤ) := by exact_mod_cast hm.2.1
    omega

/-- The descent on one leg. -/
theorem descent_open {e : ℤ} (he : e = 1 ∨ e = -1) {z q n : ℕ} (hn : 1 ≤ n)
    (ho : IsOpen z (leg e n)) (hw : leg e n < ((z : ℤ) + 1) ^ 2) (hq : (q : ℤ) < leg e n) :
    IsOpen q (leg e n) :=
  open_of_prime_gt he hn (window_prime he hn ho hw).1 hq

/-- The descent for an aligned column. -/
theorem descent_aligned {z q n : ℕ} (hn : 1 ≤ n) (ha : Aligned z n)
    (hw : 6 * (n : ℤ) + 1 < ((z : ℤ) + 1) ^ 2) (hq : (q : ℤ) < 6 * (n : ℤ) - 1) : Aligned q n := by
  refine ⟨descent_open (Or.inr rfl) hn ha.1 ?_ ?_, descent_open (Or.inl rfl) hn ha.2 ?_ ?_⟩
  · unfold leg; linarith
  · unfold leg; linarith
  · unfold leg; linarith
  · unfold leg; linarith

/-- In the window zone a column is aligned iff its two numbers are primes above `q`. -/
theorem aligned_iff_twin {q n : ℕ} (hn : 1 ≤ n) (hw : 6 * (n : ℤ) + 1 < ((q : ℤ) + 1) ^ 2) :
    Aligned q n ↔ (leg (-1) n).natAbs.Prime ∧ (leg 1 n).natAbs.Prime ∧ (q : ℤ) < leg (-1) n := by
  constructor
  · intro ha
    have hl := window_prime (Or.inr rfl) hn ha.1 (by unfold leg; linarith)
    have hr := window_prime (Or.inl rfl) hn ha.2 (by unfold leg; linarith)
    exact ⟨hl.1, hr.1, hl.2⟩
  · rintro ⟨hl, hr, hq⟩
    refine ⟨open_of_prime_gt (Or.inr rfl) hn hl hq, open_of_prime_gt (Or.inl rfl) hn hr ?_⟩
    unfold leg at hq ⊢; linarith

/-- The descent as the argument uses it: an aligned column of the smaller machine `z`, with its numbers above `q`
and below `(z + 1)^2`, is an aligned column of the machine `q` at most `N`. -/
theorem first_aligned_le {z q n N : ℕ} (hn : 1 ≤ n) (hnN : n ≤ N) (ha : Aligned z n)
    (hw : 6 * (n : ℤ) + 1 < ((z : ℤ) + 1) ^ 2) (hq : (q : ℤ) < 6 * (n : ℤ) - 1) :
    ∃ m, 1 ≤ m ∧ m ≤ N ∧ Aligned q m :=
  ⟨n, hn, hnN, descent_aligned hn ha hw hq⟩

end MirrorLegs
