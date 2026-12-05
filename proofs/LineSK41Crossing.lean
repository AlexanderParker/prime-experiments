import LineSK40FourthLayer

/-!
# Line S, K41: the legs crossing (the certificate control)

* `pock_order`: if `d ∣ M`, `d ∤ M / q` and `q^e ∣ M` (`q` prime, `e ≥ 1`), then `q^e ∣ d`.
* `pock_row` (J4): if `a^M = 1` and `a^(M/q) ≠ 1` in `ZMod p`, and `q^e ∣ M`, then `q^e ∣ p - 1`: a row `p` dividing `N`
  with `M = N - 1` lies in the class `1 mod q^e`.
* `prime_of_large_factors`: if every prime factor of `N ≥ 2` exceeds `F` and `N < (F + 1)^2`, then `N` is prime.
* `size_left`, `size_right` (J1): `x^3 - 3x - 1 < (x + 1)^4` and, for `x ≥ 4`, `x^3 - 3x + 1 < ((x - 1)^2 - 1)^2`: the
  square factor of `N ∓ 1` is above the root.
-/

namespace LineS

theorem pock_order {d M q e : ℕ} (hq : q.Prime) (hM0 : M ≠ 0) (hqM : q ^ e ∣ M) (he : 1 ≤ e) (hd : d ∣ M)
    (hnd : ¬ d ∣ M / q) : q ^ e ∣ d := by
  have hd0 : d ≠ 0 := by
    rintro rfl
    exact hM0 (Nat.eq_zero_of_zero_dvd hd)
  have hqdvd : q ∣ M := dvd_trans (dvd_pow_self q (by omega)) hqM
  have hMq0 : M / q ≠ 0 := by
    have := Nat.div_pos (Nat.le_of_dvd (Nat.pos_of_ne_zero hM0) hqdvd) hq.pos
    omega
  by_contra h
  apply hnd
  have hle : d.factorization ≤ M.factorization := (Nat.factorization_le_iff_dvd hd0 hM0).mpr hd
  have hlt : d.factorization q < e := by
    by_contra h2
    exact h ((hq.pow_dvd_iff_le_factorization hd0).mpr (not_lt.mp h2))
  have heM : e ≤ M.factorization q := (hq.pow_dvd_iff_le_factorization hM0).mp hqM
  rw [← Nat.factorization_le_iff_dvd hd0 hMq0, Nat.factorization_div hqdvd, hq.factorization]
  intro r
  have hr' := hle r
  by_cases hr : r = q
  · subst hr
    simp only [Finsupp.coe_tsub, Pi.sub_apply, Finsupp.single_eq_same]
    omega
  · simp only [Finsupp.coe_tsub, Pi.sub_apply, Finsupp.single_apply, Ne.symm hr, ↓reduceIte]
    omega

theorem pock_row {p M q e : ℕ} [Fact p.Prime] (hq : q.Prime) (hM0 : M ≠ 0) (hqM : q ^ e ∣ M) (he : 1 ≤ e)
    {a : ZMod p} (h1 : a ^ M = 1) (h2 : a ^ (M / q) ≠ 1) : q ^ e ∣ p - 1 := by
  have ha : a ≠ 0 := by
    rintro rfl
    rw [zero_pow hM0] at h1
    exact zero_ne_one h1
  have hd : orderOf a ∣ M := orderOf_dvd_of_pow_eq_one h1
  have hnd : ¬ orderOf a ∣ M / q := fun h => h2 (orderOf_dvd_iff_pow_eq_one.mp h)
  exact dvd_trans (pock_order hq hM0 hqM he hd hnd) (ZMod.orderOf_dvd_card_sub_one ha)

theorem prime_of_large_factors {N F : ℕ} (hN : 2 ≤ N) (h : ∀ p, p.Prime → p ∣ N → F < p)
    (hF : N < (F + 1) ^ 2) : N.Prime := by
  by_contra hc
  have hN1 : N ≠ 1 := by omega
  have hp := Nat.minFac_prime hN1
  have hsq : N.minFac ^ 2 ≤ N := by
    have := Nat.minFac_sq_le_self (by omega) hc
    simpa [sq] using this
  have hgt : F < N.minFac := h _ hp (Nat.minFac_dvd N)
  have : (F + 1) ^ 2 ≤ N.minFac ^ 2 := Nat.pow_le_pow_left (by omega) 2
  omega

theorem size_left {x : ℤ} (hx : 1 ≤ x) : x ^ 3 - 3 * x - 1 < (x + 1) ^ 4 := by
  nlinarith [sq_nonneg (x + 1), sq_nonneg x, mul_pos (by linarith : (0 : ℤ) < x) (by linarith : (0 : ℤ) < x)]

theorem size_right {x : ℤ} (hx : 4 ≤ x) : x ^ 3 - 3 * x + 1 < ((x - 1) ^ 2 - 1) ^ 2 := by
  have h1 : (x - 1) ^ 2 - 1 = x * (x - 2) := by ring
  rw [h1]
  have h2 : 2 * x ≤ x * (x - 2) := by nlinarith
  nlinarith [mul_pos (by linarith : (0 : ℤ) < x) (by linarith : (0 : ℤ) < x)]

end LineS
