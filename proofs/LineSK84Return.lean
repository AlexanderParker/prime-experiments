import LineSK83Free

/-!
# Line S, K84: the orbit of one prime along the levels of one tower, and its return

Fix a prime `d ≥ 5` and an integer `X`. Over the algebraic closure of `ZMod d`, `X = u + u⁻¹` with `u ≠ 0`
(`root_exists`), and `T^k X = u ^ 3^k + u⁻¹ ^ 3^k` (`level_lucas`, `lucV_field`). The order of `u` divides `d - 1` or
`d + 1` (`order_frob`). The tower cubes `u`: once the factor `3^e` of the order is used up, cubing returns after `P`
steps whenever `d ∓ 1 ∣ 3^e (3^P - 1)`. The pair `(e, P)` is fixed by `d` alone.

* `tower_return`: `d - 1 ∣ 3^e (3^P - 1)` and `d + 1 ∣ 3^e (3^P - 1)` give `d ∣ T^(e+r+P) X - T^(e+r) X` for every
  `X` and every `r`.
* `tower_period`: every prime `d ≥ 5` has such a pair with `P ≥ 1` (`3^e` the 3-part of `d^2 - 1`, `P` the totient of
  the rest).
* `hand_return`: a residue held at level `e + r` is held again at every level `e + r + jP`.
* `tc_iter_one`, `tc_iter_neg_one`: `T^(i+1) 1 = -2`, `T^(i+1) (-1) = 2`.
* `return_no_row`: with `P ≥ 1`, `d` is a row of no level `≥ e`, of any base.
* `slot_return`, `slot_return'`: a divisor `d` of the slot `q* - 2` of a row at level `k = e + r` divides
  `T^(k + jP) X - (12t - 1)` (minus side) or `T^(k + jP) X - (1 - 12t)` (plus side) for every `j`.
-/

namespace LineS

theorem tower_return (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) (X : ℤ) {e P : ℕ}
    (h1 : q - 1 ∣ 3 ^ e * (3 ^ P - 1)) (h2 : q + 1 ∣ 3 ^ e * (3 ^ P - 1)) (r : ℕ) :
    (q : ℤ) ∣ Tc^[e + r + P] X - Tc^[e + r] X := by
  obtain ⟨u, hu, hX⟩ := root_exists q h5 X
  have hd : 3 ^ e * (3 ^ P - 1) ∣ 3 ^ (e + r) * (3 ^ P - 1) := by
    rw [pow_add]; exact ⟨3 ^ r, by ring⟩
  have hm : orderOf u ∣ 3 ^ (e + r) * (3 ^ P - 1) := by
    rcases order_frob q X u hu hX with h | h
    · exact (h.trans h1).trans hd
    · exact (h.trans h2).trans hd
  obtain ⟨c, hc⟩ : ∃ c, 3 ^ P = c + 1 := ⟨3 ^ P - 1, by have := Nat.one_le_pow P 3 (by norm_num); omega⟩
  have hcP : 3 ^ P - 1 = c := by omega
  rw [hcP] at hm
  have e1 : 3 ^ (e + r + P) = 3 ^ (e + r) + 3 ^ (e + r) * c := by
    rw [pow_add (3 : ℕ) (e + r) P, hc]; ring
  have hpow : u ^ 3 ^ (e + r + P) = u ^ 3 ^ (e + r) := by
    rw [e1, pow_add, orderOf_dvd_iff_pow_eq_one.mp hm, mul_one]
  have hpow' : u⁻¹ ^ 3 ^ (e + r + P) = u⁻¹ ^ 3 ^ (e + r) := by
    rw [inv_pow, inv_pow, hpow]
  rw [level_lucas X (e + r + P), level_lucas X (e + r)]
  apply (closure_cast_zero q _).1
  push_cast
  rw [lucV_field X u hu hX, lucV_field X u hu hX, hpow, hpow', sub_self]

theorem tower_period (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) :
    ∃ e P : ℕ, 1 ≤ P ∧ ∀ (X : ℤ) (r : ℕ), (q : ℤ) ∣ Tc^[e + r + P] X - Tc^[e + r] X := by
  have hn : (q - 1) * (q + 1) ≠ 0 := Nat.mul_ne_zero (by omega) (by omega)
  obtain ⟨e, M, hM3, hM⟩ := Nat.exists_eq_pow_mul_and_not_dvd hn 3 (by norm_num)
  have hM0 : 0 < M := by
    rcases Nat.eq_zero_or_pos M with h | h
    · rw [h, mul_zero] at hM; exact absurd hM hn
    · exact h
  have hcop : Nat.Coprime 3 M := (Nat.Prime.coprime_iff_not_dvd Nat.prime_three).2 hM3
  have hmod := Nat.ModEq.pow_totient hcop
  have hdvd : M ∣ 3 ^ Nat.totient M - 1 :=
    (Nat.modEq_iff_dvd' (Nat.one_le_pow _ _ (by norm_num))).1 hmod.symm
  have hbig : (q - 1) * (q + 1) ∣ 3 ^ e * (3 ^ Nat.totient M - 1) := by
    rw [hM]; exact Nat.mul_dvd_mul_left _ hdvd
  refine ⟨e, Nat.totient M, Nat.totient_pos.mpr hM0, fun X r => ?_⟩
  exact tower_return q h5 X ((Dvd.intro _ rfl).trans hbig) ((Dvd.intro_left _ rfl).trans hbig) r

theorem hand_return (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) {X Z : ℤ} {e P : ℕ}
    (h1 : q - 1 ∣ 3 ^ e * (3 ^ P - 1)) (h2 : q + 1 ∣ 3 ^ e * (3 ^ P - 1)) {r : ℕ}
    (h0 : (q : ℤ) ∣ Tc^[e + r] X - Z) (j : ℕ) : (q : ℤ) ∣ Tc^[e + r + j * P] X - Z := by
  induction j with
  | zero => simpa using h0
  | succ j ih =>
    have h := tower_return q h5 X h1 h2 (r + j * P)
    have e1 : e + (r + j * P) + P = e + r + (j + 1) * P := by ring
    have e2 : e + (r + j * P) = e + r + j * P := by ring
    rw [e1, e2] at h
    have := dvd_add h ih
    rwa [sub_add_sub_cancel] at this

theorem tc_iter_neg_two (i : ℕ) : Tc^[i] (-2) = -2 := by
  induction i with
  | zero => rfl
  | succ i ih =>
    rw [Function.iterate_succ_apply', ih]; unfold Tc; norm_num

theorem tc_iter_two (i : ℕ) : Tc^[i] 2 = 2 := by
  induction i with
  | zero => rfl
  | succ i ih =>
    rw [Function.iterate_succ_apply', ih]; unfold Tc; norm_num

theorem tc_iter_one (i : ℕ) : Tc^[i + 1] 1 = -2 := by
  rw [Function.iterate_succ_apply]
  have : Tc 1 = -2 := by unfold Tc; norm_num
  rw [this, tc_iter_neg_two]

theorem tc_iter_neg_one (i : ℕ) : Tc^[i + 1] (-1) = 2 := by
  rw [Function.iterate_succ_apply]
  have : Tc (-1) = 2 := by unfold Tc; norm_num
  rw [this, tc_iter_two]

theorem return_no_row (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) (X : ℤ) {e P : ℕ} (hP : 1 ≤ P)
    (h1 : q - 1 ∣ 3 ^ e * (3 ^ P - 1)) (h2 : q + 1 ∣ 3 ^ e * (3 ^ P - 1)) (r : ℕ) :
    ¬ (q : ℤ) ∣ Tc^[e + r] X - 1 ∧ ¬ (q : ℤ) ∣ Tc^[e + r] X + 1 := by
  have hR := tower_return q h5 X h1 h2 r
  obtain ⟨i, hi⟩ : ∃ i, P = i + 1 := ⟨P - 1, by omega⟩
  have hsplit : Tc^[e + r + P] X = Tc^[i + 1] (Tc^[e + r] X) := by
    rw [hi, ← Function.iterate_add_apply]; congr 1; ring
  have hq3 : ¬ (q : ℤ) ∣ 3 := by
    intro h
    have := Int.le_of_dvd (by norm_num) h
    omega
  constructor
  · intro h
    have ht := tc_iter_dvd_sub (q : ℤ) _ 1 h (i + 1)
    rw [tc_iter_one, ← hsplit] at ht
    apply hq3
    have := dvd_sub (dvd_sub ht hR) h
    have e3 : Tc^[e + r + P] X - -2 - (Tc^[e + r + P] X - Tc^[e + r] X) - (Tc^[e + r] X - 1) = 3 := by ring
    rwa [e3] at this
  · intro h
    have h' : (q : ℤ) ∣ Tc^[e + r] X - (-1) := by simpa using h
    have ht := tc_iter_dvd_sub (q : ℤ) _ (-1) h' (i + 1)
    rw [tc_iter_neg_one, ← hsplit] at ht
    apply hq3
    have := dvd_add (dvd_sub hR ht) h
    have e3 : Tc^[e + r + P] X - Tc^[e + r] X - (Tc^[e + r + P] X - 2) + (Tc^[e + r] X + 1) = 3 := by ring
    rwa [e3] at this

theorem slot_return (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) {X ps t : ℤ} {e P r : ℕ}
    (h1 : q - 1 ∣ 3 ^ e * (3 ^ P - 1)) (h2 : q + 1 ∣ 3 ^ e * (3 ^ P - 1))
    (hu : -(Tc^[e + r] X - 1) = ps * (1 - 6 * t)) (hd : (q : ℤ) ∣ ps - 2) (j : ℕ) :
    (q : ℤ) ∣ Tc^[e + r + j * P] X - (12 * t - 1) := by
  apply hand_return q h5 h1 h2 _ j
  rw [hand_value hu]
  exact (dvd_mul_of_dvd_left hd _).neg_right

theorem slot_return' (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) {X ps t : ℤ} {e P r : ℕ}
    (h1 : q - 1 ∣ 3 ^ e * (3 ^ P - 1)) (h2 : q + 1 ∣ 3 ^ e * (3 ^ P - 1))
    (hu : Tc^[e + r] X + 1 = ps * (1 - 6 * t)) (hd : (q : ℤ) ∣ ps - 2) (j : ℕ) :
    (q : ℤ) ∣ Tc^[e + r + j * P] X - (1 - 12 * t) := by
  apply hand_return q h5 h1 h2 _ j
  rw [hand_value' hu]
  exact dvd_mul_of_dvd_left hd _

end LineS
