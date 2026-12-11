import LineSK61Sign

/-!
# Line S, K62: the hand-down along an arrow

A row `p` of the base at level `k` on side `N` is a split `-(T^k X - 1) = p* (1 - 6t)` (K55). Its mirror slot is
`p* - 2`. Every divisor `d` of the mirror slot reads the levels of the base from level `k` on as the levels of one
integer, the handed-down trace `12t - 1` (side `N'`: `1 - 12t`), and reads the levels below `k` through `12t + 1` and
`12t - 3`.

* `tc_dvd_sub`, `tc_iter_dvd_sub`, `hand_shift`: `T` and its iterates respect congruences.
* `hand_value`, `hand_value'`: `T^k X - (12t - 1) = -(p* - 2)(1 - 6t)` (side `N`), `T^k X - (1 - 12t) = (p* - 2)(1 - 6t)`
  (side `N'`).
* `mirror_offset`, `mirror_offset'`: `(1 - 6t)(p* - 2) = 12t - (T^k X + 1)` (side `N`) and `(T^k X - 1) + 12t`
  (side `N'`): the mirror slot of a row is the other leg displaced by the offset `12t`, divided by the cofactor.
* `hand_column`: the same identity in columns: `6 cplus(k_p, t) - (12t - 1) = -(p* - 2)(1 - 6t)`.
* `level_read`, `hand_level`, `hand_level'`: `d ∣ T^k X - Z` gives `d ∣ T^(k+j) X ∓ 1 ↔ d ∣ T^j Z ∓ 1` for every `j`.
* `tc_iter_plus_two`, `tc_iter_minus_two`: `T^k y + 2 = (y + 2) ∏_{j<k} (T^j y - 1)^2`,
  `T^k y - 2 = (y - 2) ∏_{j<k} (T^j y + 1)^2`.
* `low_levels`, `hand_low`, `hand_low'`: the levels below `k` are read through `Z + 2` and `Z - 2`.
* `hand_gate`: the whole gate status at a prime `r` of the mirror slot is read from the handed-down trace.
-/

namespace LineS

theorem tc_dvd_sub (d a b : ℤ) (h : d ∣ a - b) : d ∣ Tc a - Tc b := by
  have e : Tc a - Tc b = (a - b) * (a ^ 2 + a * b + b ^ 2 - 3) := by unfold Tc; ring
  rw [e]
  exact h.mul_right _

theorem tc_iter_dvd_sub (d a b : ℤ) (h : d ∣ a - b) (j : ℕ) : d ∣ Tc^[j] a - Tc^[j] b := by
  induction j with
  | zero => simpa using h
  | succ j ih =>
    rw [Function.iterate_succ_apply', Function.iterate_succ_apply']
    exact tc_dvd_sub d _ _ ih

theorem hand_shift (d a b c : ℤ) (h : d ∣ a - b) : d ∣ a + c ↔ d ∣ b + c := by
  constructor
  · intro h1
    have := dvd_sub h1 h
    rwa [show a + c - (a - b) = b + c by ring] at this
  · intro h1
    have := dvd_add h1 h
    rwa [show b + c + (a - b) = a + c by ring] at this

theorem hand_value {Y ps t : ℤ} (hu : -(Y - 1) = ps * (1 - 6 * t)) :
    Y - (12 * t - 1) = -((ps - 2) * (1 - 6 * t)) := by
  linear_combination (-1 : ℤ) * hu

theorem hand_value' {Y ps t : ℤ} (hu : Y + 1 = ps * (1 - 6 * t)) :
    Y - (1 - 12 * t) = (ps - 2) * (1 - 6 * t) := by
  linear_combination hu

theorem mirror_offset {Y ps t : ℤ} (hu : -(Y - 1) = ps * (1 - 6 * t)) :
    (1 - 6 * t) * (ps - 2) = 12 * t - (Y + 1) := by
  linear_combination (-1 : ℤ) * hu

theorem mirror_offset' {Y ps t : ℤ} (hu : Y + 1 = ps * (1 - 6 * t)) :
    (1 - 6 * t) * (ps - 2) = (Y - 1) + 12 * t := by
  linear_combination (-1 : ℤ) * hu

theorem hand_column (kp t : ℤ) :
    6 * cplus kp t - (12 * t - 1) = -(((1 - 6 * kp) - 2) * (1 - 6 * t)) := by
  unfold cplus
  ring

theorem level_read (d X Z : ℤ) (k : ℕ) (h0 : d ∣ Tc^[k] X - Z) (j : ℕ) :
    (d ∣ Tc^[k + j] X - 1 ↔ d ∣ Tc^[j] Z - 1) ∧ (d ∣ Tc^[k + j] X + 1 ↔ d ∣ Tc^[j] Z + 1) := by
  have h := tc_iter_dvd_sub d _ _ h0 j
  rw [show k + j = j + k from add_comm k j, Function.iterate_add_apply]
  refine ⟨?_, hand_shift d _ _ 1 h⟩
  rw [sub_eq_add_neg, sub_eq_add_neg]
  exact hand_shift d _ _ (-1) h

theorem hand_level (d X ps t : ℤ) (k : ℕ) (hu : -(Tc^[k] X - 1) = ps * (1 - 6 * t)) (hd : d ∣ ps - 2)
    (j : ℕ) :
    (d ∣ Tc^[k + j] X - 1 ↔ d ∣ Tc^[j] (12 * t - 1) - 1) ∧
      (d ∣ Tc^[k + j] X + 1 ↔ d ∣ Tc^[j] (12 * t - 1) + 1) := by
  have h0 : d ∣ Tc^[k] X - (12 * t - 1) := by
    rw [hand_value hu]
    exact dvd_neg.2 (hd.mul_right _)
  exact level_read d X (12 * t - 1) k h0 j

theorem hand_level' (d X ps t : ℤ) (k : ℕ) (hu : Tc^[k] X + 1 = ps * (1 - 6 * t)) (hd : d ∣ ps - 2)
    (j : ℕ) :
    (d ∣ Tc^[k + j] X - 1 ↔ d ∣ Tc^[j] (1 - 12 * t) - 1) ∧
      (d ∣ Tc^[k + j] X + 1 ↔ d ∣ Tc^[j] (1 - 12 * t) + 1) := by
  have h0 : d ∣ Tc^[k] X - (1 - 12 * t) := by
    rw [hand_value' hu]
    exact hd.mul_right _
  exact level_read d X (1 - 12 * t) k h0 j

theorem tc_iter_plus_two (y : ℤ) (k : ℕ) :
    Tc^[k] y + 2 = (y + 2) * ∏ j ∈ Finset.range k, (Tc^[j] y - 1) ^ 2 := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Finset.prod_range_succ, Function.iterate_succ_apply', ← mul_assoc, ← ih]
    generalize Tc^[k] y = z
    unfold Tc
    ring

theorem tc_iter_minus_two (y : ℤ) (k : ℕ) :
    Tc^[k] y - 2 = (y - 2) * ∏ j ∈ Finset.range k, (Tc^[j] y + 1) ^ 2 := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Finset.prod_range_succ, Function.iterate_succ_apply', ← mul_assoc, ← ih]
    generalize Tc^[k] y = z
    unfold Tc
    ring

theorem low_levels (r : ℕ) (hr : r.Prime) (X Z : ℤ) (k : ℕ) (h0 : (r : ℤ) ∣ Tc^[k] X - Z)
    (h2' : ¬ (r : ℤ) ∣ X + 2) (h2 : ¬ (r : ℤ) ∣ X - 2) :
    ((r : ℤ) ∣ Z + 2 ↔ ∃ j < k, (r : ℤ) ∣ Tc^[j] X - 1) ∧
      ((r : ℤ) ∣ Z - 2 ↔ ∃ j < k, (r : ℤ) ∣ Tc^[j] X + 1) := by
  have hp : Prime (r : ℤ) := Nat.prime_iff_prime_int.mp hr
  constructor
  · rw [← hand_shift _ _ _ 2 h0, tc_iter_plus_two]
    constructor
    · intro h
      rcases hp.dvd_or_dvd h with h | h
      · exact absurd h h2'
      · obtain ⟨j, hj, hj'⟩ := (Prime.dvd_finsetProd_iff hp _).1 h
        exact ⟨j, Finset.mem_range.1 hj, hp.dvd_of_dvd_pow hj'⟩
    · rintro ⟨j, hj, hj'⟩
      exact Dvd.dvd.mul_left ((dvd_pow hj' two_ne_zero).trans
        (Finset.dvd_prod_of_mem (fun j => (Tc^[j] X - 1) ^ 2) (Finset.mem_range.2 hj))) _
  · rw [sub_eq_add_neg Z, ← hand_shift _ _ _ (-2) h0, ← sub_eq_add_neg, tc_iter_minus_two]
    constructor
    · intro h
      rcases hp.dvd_or_dvd h with h | h
      · exact absurd h h2
      · obtain ⟨j, hj, hj'⟩ := (Prime.dvd_finsetProd_iff hp _).1 h
        exact ⟨j, Finset.mem_range.1 hj, hp.dvd_of_dvd_pow hj'⟩
    · rintro ⟨j, hj, hj'⟩
      exact Dvd.dvd.mul_left ((dvd_pow hj' two_ne_zero).trans
        (Finset.dvd_prod_of_mem (fun j => (Tc^[j] X + 1) ^ 2) (Finset.mem_range.2 hj))) _

theorem hand_low (r : ℕ) (hr : r.Prime) (X ps t : ℤ) (k : ℕ) (hu : -(Tc^[k] X - 1) = ps * (1 - 6 * t))
    (hd : (r : ℤ) ∣ ps - 2) (h2 : ¬ (r : ℤ) ∣ X - 2) (h2' : ¬ (r : ℤ) ∣ X + 2) :
    ((r : ℤ) ∣ 12 * t + 1 ↔ ∃ j < k, (r : ℤ) ∣ Tc^[j] X - 1) ∧
      ((r : ℤ) ∣ 12 * t - 3 ↔ ∃ j < k, (r : ℤ) ∣ Tc^[j] X + 1) := by
  have h0 : (r : ℤ) ∣ Tc^[k] X - (12 * t - 1) := by
    rw [hand_value hu]
    exact dvd_neg.2 (hd.mul_right _)
  obtain ⟨a, b⟩ := low_levels r hr X (12 * t - 1) k h0 h2' h2
  rw [show 12 * t - 1 + 2 = 12 * t + 1 by ring] at a
  rw [show 12 * t - 1 - 2 = 12 * t - 3 by ring] at b
  exact ⟨a, b⟩

theorem hand_low' (r : ℕ) (hr : r.Prime) (X ps t : ℤ) (k : ℕ) (hu : Tc^[k] X + 1 = ps * (1 - 6 * t))
    (hd : (r : ℤ) ∣ ps - 2) (h2 : ¬ (r : ℤ) ∣ X - 2) (h2' : ¬ (r : ℤ) ∣ X + 2) :
    ((r : ℤ) ∣ 12 * t - 3 ↔ ∃ j < k, (r : ℤ) ∣ Tc^[j] X - 1) ∧
      ((r : ℤ) ∣ 12 * t + 1 ↔ ∃ j < k, (r : ℤ) ∣ Tc^[j] X + 1) := by
  have h0 : (r : ℤ) ∣ Tc^[k] X - (1 - 12 * t) := by
    rw [hand_value' hu]
    exact hd.mul_right _
  obtain ⟨a, b⟩ := low_levels r hr X (1 - 12 * t) k h0 h2' h2
  rw [show 1 - 12 * t + 2 = -(12 * t - 3) by ring, dvd_neg] at a
  rw [show 1 - 12 * t - 2 = -(12 * t + 1) by ring, dvd_neg] at b
  exact ⟨a, b⟩

theorem hand_gate (r : ℕ) (hr : r.Prime) (X Z : ℤ) (k : ℕ) (h0 : (r : ℤ) ∣ Tc^[k] X - Z)
    (h1 : ¬ (r : ℤ) ∣ X - 1) (h1' : ¬ (r : ℤ) ∣ X + 1) (h2 : ¬ (r : ℤ) ∣ X - 2) (h2' : ¬ (r : ℤ) ∣ X + 2) :
    (∃ i, 1 ≤ i ∧ ((r : ℤ) ∣ Tc^[i] X - 1 ∨ (r : ℤ) ∣ Tc^[i] X + 1)) ↔
      ((r : ℤ) ∣ Z + 2 ∨ (r : ℤ) ∣ Z - 2 ∨ ∃ j, (r : ℤ) ∣ Tc^[j] Z - 1 ∨ (r : ℤ) ∣ Tc^[j] Z + 1) := by
  obtain ⟨lo, lo'⟩ := low_levels r hr X Z k h0 h2' h2
  constructor
  · rintro ⟨i, -, h⟩
    by_cases hik : i < k
    · rcases h with h | h
      · exact Or.inl (lo.2 ⟨i, hik, h⟩)
      · exact Or.inr (Or.inl (lo'.2 ⟨i, hik, h⟩))
    · obtain ⟨j, rfl⟩ : ∃ j, i = k + j := ⟨i - k, by omega⟩
      obtain ⟨a, b⟩ := level_read (r : ℤ) X Z k h0 j
      exact Or.inr (Or.inr ⟨j, h.imp a.1 b.1⟩)
  · rintro (h | h | ⟨j, h⟩)
    · obtain ⟨i, -, h⟩ := lo.1 h
      refine ⟨i, ?_, Or.inl h⟩
      by_contra hc
      rw [show i = 0 by omega, Function.iterate_zero, id_eq] at h
      exact h1 h
    · obtain ⟨i, -, h⟩ := lo'.1 h
      refine ⟨i, ?_, Or.inr h⟩
      by_contra hc
      rw [show i = 0 by omega, Function.iterate_zero, id_eq] at h
      exact h1' h
    · obtain ⟨a, b⟩ := level_read (r : ℤ) X Z k h0 j
      have h' := h.imp a.2 b.2
      refine ⟨k + j, ?_, h'⟩
      by_contra hc
      rw [show k + j = 0 by omega, Function.iterate_zero, id_eq] at h'
      rcases h' with h' | h'
      · exact h1 h'
      · exact h1' h'

end LineS
