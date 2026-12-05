import Mathlib

/-!
# Line S, K7 (part 1): the identities (I1), (I2), (I3) and C0 in conditional form

A count `X` with the law `a k = P(X = k)`, `0 ≤ k ≤ L` (`a k = 0` above `L`); `d` real;
`G z = Σ a_k z^k`, `G' z = Σ k a_k z^(k-1)`.

* `abel`: summation by parts, `Σ_(k≤n) e_k z^k = (1 - z) Σ_(k≤n) D_k z^k + D_n z^(n+1)`, `D` the partial
  sums of `e`.
* `I1`: `T_k = U_k - d k a_k`, with `T_k = d Σ_(j≥k) (L - j) a_j - (1 - d) Σ_(j≥k+1) j a_j` and
  `U_k = L d Σ_(j≥k) a_j - Σ_(j≥k+1) j a_j`.  No hypothesis.
* `I2`: `G'(z) - L d G(z) = (1 - z) Σ_(k≥1) U_k z^(k-1)`.  Hypothesis: `L d Σ a = Σ k a_k` (`U_0 = 0`);
  the total mass is not used.
* `I1_gen`: `(1 - d + d z) G'(z) - L d G(z) = (1 - z) Σ_(k≥1) T_k z^(k-1)`, same hypothesis.
* `I3`: `X` and the next column `Y`; `b k = P(X = k, Y = 1)`, `G_(L+1)(z) = Σ (a_k - b_k) z^k + b_k z^(k+1)`,
  `D_k = Σ_(j≤k) (b_j - d a_j)`: `(1 - d + d z) G_L(z) - G_(L+1)(z) = (1 - z)^2 Σ_(k≤L) D_k z^k`.
  Hypothesis: `Σ b = d Σ a` (`D_L = 0`).
* `C0_conditional`: for a real `q ≥ 101`, from `-log(1 - d) ≥ 2.4972 (1 - 1/ℓ^2)^2 / ℓ^2` (`ℓ = log q`),
  `θ ≤ 1.01624 q` and `W ≥ (q^2 - q - 2)/6`: `W (-log(1 - d)) > θ`, so `e^θ (1 - d)^W < 1`.  The two
  bounds are those of Rosser and Schoenfeld 1962 (for `d = ∏ (1 - 2/p)` and `θ = ln P`); the primes
  `5 ≤ q ≤ 97` are the computed table.

Prior art: Abel summation; Rosser and Schoenfeld 1962.
-/

open Finset

namespace LineS

/-- Summation by parts. -/
theorem abel (e : ℕ → ℝ) (z : ℝ) : ∀ n : ℕ,
    ∑ k ∈ range (n + 1), e k * z ^ k
      = (1 - z) * ∑ k ∈ range (n + 1), (∑ j ∈ range (k + 1), e j) * z ^ k
        + (∑ j ∈ range (n + 1), e j) * z ^ (n + 1)
  | 0 => by simp; ring
  | n + 1 => by
      have ih := abel e z n
      have hD : ∑ j ∈ range (n + 1 + 1), e j = ∑ j ∈ range (n + 1), e j + e (n + 1) :=
        Finset.sum_range_succ _ _
      rw [Finset.sum_range_succ (fun k => e k * z ^ k), ih,
        Finset.sum_range_succ (fun k => (∑ j ∈ range (k + 1), e j) * z ^ k) (n + 1), hD]
      ring

section laws

variable (a : ℕ → ℝ) (L : ℕ) (d : ℝ)

/-- `P(X ≥ k)`. -/
noncomputable def tailP (k : ℕ) : ℝ := ∑ j ∈ Ico k (L + 1), a j
/-- `E[X; X ≥ k]`. -/
noncomputable def tailE (k : ℕ) : ℝ := ∑ j ∈ Ico k (L + 1), (j : ℝ) * a j
/-- `U_k = L d P(X ≥ k) - E[X; X ≥ k + 1]`. -/
noncomputable def Uk (k : ℕ) : ℝ := L * d * tailP a L k - tailE a L (k + 1)
/-- `T_k = d Σ_(j≥k) (L - j) a_j - (1 - d) Σ_(j≥k+1) j a_j`. -/
noncomputable def Tk (k : ℕ) : ℝ :=
  d * ∑ j ∈ Ico k (L + 1), ((L : ℝ) - j) * a j - (1 - d) * tailE a L (k + 1)

noncomputable def Gf (z : ℝ) : ℝ := ∑ k ∈ range (L + 1), a k * z ^ k
noncomputable def Gd (z : ℝ) : ℝ := ∑ k ∈ range (L + 1), ((k : ℝ) + 1) * a (k + 1) * z ^ k

theorem tailE_succ (k : ℕ) (hk : k ≤ L) : tailE a L k = k * a k + tailE a L (k + 1) := by
  unfold tailE
  rw [Finset.sum_eq_sum_Ico_succ_bot (by omega)]

theorem tailP_succ (k : ℕ) (hk : k ≤ L) : tailP a L k = a k + tailP a L (k + 1) := by
  unfold tailP
  rw [Finset.sum_eq_sum_Ico_succ_bot (by omega)]

/-- (I1). -/
theorem I1 (k : ℕ) (hk : k ≤ L) : Tk a L d k = Uk a L d k - d * k * a k := by
  unfold Tk Uk
  have h1 : ∑ j ∈ Ico k (L + 1), ((L : ℝ) - j) * a j = L * tailP a L k - tailE a L k := by
    unfold tailP tailE
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl (fun j _ => by ring)
  rw [h1, tailE_succ a L k hk]
  ring

theorem Uk_succ_sub (k : ℕ) (hk : k ≤ L) (hsupp : a (L + 1) = 0) :
    Uk a L d (k + 1) - Uk a L d k = ((k : ℝ) + 1) * a (k + 1) - L * d * a k := by
  unfold Uk
  rw [tailP_succ a L k hk]
  rcases Nat.lt_or_ge k L with h | h
  · rw [tailE_succ a L (k + 1) (by omega)]
    push_cast; ring
  · have hkL : k = L := by omega
    subst hkL
    have e1 : tailE a k (k + 1 + 1) = 0 := by unfold tailE; rw [Finset.Ico_eq_empty (by omega)]; simp
    have e2 : tailE a k (k + 1) = 0 := by unfold tailE; rw [Finset.Ico_eq_empty (by omega)]; simp
    rw [e1, e2, hsupp]
    ring

/-- (I2).  Hypothesis: `U_0 = 0`, that is `L d Σ a = E X`. -/
theorem I2 (hsupp : a (L + 1) = 0) (hmean : Uk a L d 0 = 0) (z : ℝ) :
    Gd a L z - L * d * Gf a L z = (1 - z) * ∑ k ∈ range (L + 1), Uk a L d (k + 1) * z ^ k := by
  have hU : Uk a L d (L + 1) = 0 := by
    unfold Uk tailP tailE
    rw [Finset.Ico_eq_empty (by omega), Finset.Ico_eq_empty (by omega)]
    simp
  set e : ℕ → ℝ := fun k => Uk a L d (k + 1) - Uk a L d k
  have hD : ∀ k, ∑ j ∈ range (k + 1), e j = Uk a L d (k + 1) := by
    intro k
    rw [Finset.sum_range_sub (fun j => Uk a L d j)]
    simp [hmean]
  have hab := abel e z L
  simp only [hD, hU, zero_mul, add_zero] at hab
  rw [← hab]
  unfold Gd Gf
  rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro k hk
  have hk' : k ≤ L := Nat.lt_succ_iff.mp (Finset.mem_range.mp hk)
  simp only [e]
  rw [Uk_succ_sub a L d k hk' hsupp]
  ring

/-- (I1), generating form.  Same hypothesis. -/
theorem I1_gen (hsupp : a (L + 1) = 0) (hmean : Uk a L d 0 = 0) (z : ℝ) :
    (1 - d + d * z) * Gd a L z - L * d * Gf a L z
      = (1 - z) * ∑ k ∈ range (L + 1), Tk a L d (k + 1) * z ^ k := by
  have h2 := I2 a L d hsupp hmean z
  have hT : ∀ k ∈ range (L + 1), Tk a L d (k + 1) * z ^ k
      = Uk a L d (k + 1) * z ^ k - d * (((k : ℝ) + 1) * a (k + 1) * z ^ k) := by
    intro k hk
    have hk' : k ≤ L := Nat.lt_succ_iff.mp (Finset.mem_range.mp hk)
    rcases Nat.lt_or_ge k L with h | h
    · rw [I1 a L d (k + 1) (by omega)]; push_cast; ring
    · have hkL : k = L := by omega
      subst hkL
      unfold Tk Uk tailP tailE
      rw [Finset.Ico_eq_empty (by omega), Finset.Ico_eq_empty (by omega), hsupp]
      simp
  rw [Finset.sum_congr rfl hT, Finset.sum_sub_distrib, ← Finset.mul_sum]
  unfold Gd at h2 ⊢
  linear_combination h2

end laws

/-- (I3).  `b k = P(X = k, Y = 1)`; hypothesis `Σ b = d Σ a` (`D_L = 0`). -/
theorem I3 (a b : ℕ → ℝ) (L : ℕ) (d z : ℝ)
    (hD : ∑ j ∈ range (L + 1), (b j - d * a j) = 0) :
    (1 - d + d * z) * (∑ k ∈ range (L + 1), a k * z ^ k)
        - ∑ k ∈ range (L + 1), ((a k - b k) * z ^ k + b k * z ^ (k + 1))
      = (1 - z) ^ 2 * ∑ k ∈ range (L + 1), (∑ j ∈ range (k + 1), (b j - d * a j)) * z ^ k := by
  have hab := abel (fun j => b j - d * a j) z L
  rw [hD, zero_mul, add_zero] at hab
  have : (1 - d + d * z) * (∑ k ∈ range (L + 1), a k * z ^ k)
        - ∑ k ∈ range (L + 1), ((a k - b k) * z ^ k + b k * z ^ (k + 1))
      = (1 - z) * ∑ k ∈ range (L + 1), (b k - d * a k) * z ^ k := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro k _
    ring
  rw [this, hab]
  ring

/-! ## C0 in conditional form -/

theorem log_le_div_e (x : ℝ) (hx : 0 < x) : Real.log x ≤ x / Real.exp 1 := by
  have h := Real.log_le_sub_one_of_pos (div_pos hx (Real.exp_pos 1))
  rw [Real.log_div hx.ne' (Real.exp_pos 1).ne', Real.log_exp] at h
  linarith

/-- C0 for `q ≥ 101`, conditional on the two bounds of Rosser and Schoenfeld. -/
theorem C0_conditional (q d θ W : ℝ) (hq : 101 ≤ q) (hd0 : 0 < d) (hd1 : d < 1)
    (hRS1 : 2.4972 * (1 - 1 / Real.log q ^ 2) ^ 2 / Real.log q ^ 2 ≤ -Real.log (1 - d))
    (hRS2 : θ ≤ 1.01624 * q) (hW : (q ^ 2 - q - 2) / 6 ≤ W) :
    θ < W * (-Real.log (1 - d)) ∧ Real.exp θ * (1 - d) ^ W < 1 := by
  set ℓ := Real.log q with hℓ
  have hq0 : 0 < q := by linarith
  have he1 : Real.exp 1 < 2.7182818286 := Real.exp_one_lt_d9
  have he2 : 2.7182818283 < Real.exp 1 := Real.exp_one_gt_d9
  -- ℓ ≥ 2
  have hℓ2 : 2 ≤ ℓ := by
    rw [hℓ, Real.le_log_iff_exp_le hq0]
    have : Real.exp 2 = Real.exp 1 ^ 2 := by rw [← Real.exp_nat_mul]; norm_num
    rw [this]; nlinarith
  -- ℓ ≤ 4 q^(1/4) / e
  set t := q ^ ((1 : ℝ) / 4) with ht
  have ht0 : 0 < t := Real.rpow_pos_of_pos hq0 _
  have ht4 : t ^ 4 = q := by
    rw [ht, ← Real.rpow_natCast, ← Real.rpow_mul hq0.le]; norm_num
  have hℓt : ℓ ≤ 4 * t / Real.exp 1 := by
    have h := log_le_div_e t ht0
    have hlt : Real.log t = ℓ / 4 := by
      rw [ht, Real.log_rpow hq0, hℓ]; ring
    rw [hlt] at h
    have he : 0 < Real.exp 1 := Real.exp_pos 1
    have h' : ℓ / 4 * Real.exp 1 ≤ t := (le_div_iff₀ he).mp h
    rw [le_div_iff₀ he]
    linarith
  have hℓ0 : 0 < ℓ := by linarith
  -- t ≥ 3.17 (3.17^4 = 100.98...)
  have ht317 : 3.17 ≤ t := by
    by_contra h
    push_neg at h
    have : t ^ 4 < 3.17 ^ 4 := by
      apply pow_lt_pow_left₀ h ht0.le (by norm_num)
    rw [ht4] at this
    norm_num at this
    linarith
  -- ℓ^2 ≤ 2.1682 t^2
  have hℓsq : ℓ ^ 2 ≤ 2.1682 * t ^ 2 := by
    have h1 : ℓ ^ 2 ≤ (4 * t / Real.exp 1) ^ 2 := pow_le_pow_left₀ hℓ0.le hℓt 2
    have h2 : (4 * t / Real.exp 1) ^ 2 = 16 * t ^ 2 / Real.exp 1 ^ 2 := by ring
    have h3 : 16 * t ^ 2 / Real.exp 1 ^ 2 ≤ 2.1682 * t ^ 2 := by
      rw [div_le_iff₀ (by positivity)]
      have : 7.389 ≤ Real.exp 1 ^ 2 := by nlinarith
      nlinarith [sq_nonneg t]
    linarith
  -- (1 - 1/ℓ^2)^2 ≥ 9/16
  have hfac : (9 : ℝ) / 16 ≤ (1 - 1 / ℓ ^ 2) ^ 2 := by
    have h4 : 4 ≤ ℓ ^ 2 := by nlinarith
    have h5 : 1 / ℓ ^ 2 ≤ 1 / 4 := by
      rw [div_le_div_iff₀ (by positivity) (by norm_num)]; linarith
    have h6 : 0 ≤ 1 / ℓ ^ 2 := by positivity
    nlinarith
  -- the rate: W (-log(1 - d)) > θ
  have hlogpos : 0 < -Real.log (1 - d) := by
    have : Real.log (1 - d) < 0 := Real.log_neg (by linarith) (by linarith)
    linarith
  have hrate : 1.01624 * q < (q ^ 2 - q - 2) / 6 * (2.4972 * (1 - 1 / ℓ ^ 2) ^ 2 / ℓ ^ 2) := by
    rw [mul_div_assoc', lt_div_iff₀ (by positivity)]
    -- reduce to a polynomial inequality in t
    have hq : q = t ^ 4 := ht4.symm
    have key : 1.01624 * q * ℓ ^ 2 < (q ^ 2 - q - 2) / 6 * (2.4972 * (9 / 16)) := by
      rw [hq]
      have : 1.01624 * t ^ 4 * ℓ ^ 2 ≤ 1.01624 * t ^ 4 * (2.1682 * t ^ 2) :=
        mul_le_mul_of_nonneg_left hℓsq (by positivity)
      have hpoly : 1.01624 * t ^ 4 * (2.1682 * t ^ 2) < ((t ^ 4) ^ 2 - t ^ 4 - 2) / 6 * (2.4972 * (9 / 16)) := by
        have h1 : 3.17 ≤ t := ht317
        nlinarith [pow_le_pow_left₀ (by norm_num : (0:ℝ) ≤ 3.17) h1 2,
          pow_le_pow_left₀ (by norm_num : (0:ℝ) ≤ 3.17) h1 4,
          pow_le_pow_left₀ (by norm_num : (0:ℝ) ≤ 3.17) h1 6, sq_nonneg t, sq_nonneg (t ^ 2),
          sq_nonneg (t ^ 3), mul_pos ht0 ht0]
      linarith
    have hqq : 0 ≤ (q ^ 2 - q - 2) / 6 * 2.4972 := by
      have : 101 ≤ q := hq ▸ (by rw [← hq]; exact (show (101:ℝ) ≤ q from by linarith))
      nlinarith
    have : (q ^ 2 - q - 2) / 6 * (2.4972 * (9 / 16)) ≤ (q ^ 2 - q - 2) / 6 * (2.4972 * (1 - 1 / ℓ ^ 2) ^ 2) := by
      have : (q ^ 2 - q - 2) / 6 * (2.4972 * (1 - 1 / ℓ ^ 2) ^ 2) - (q ^ 2 - q - 2) / 6 * (2.4972 * (9 / 16))
          = (q ^ 2 - q - 2) / 6 * 2.4972 * ((1 - 1 / ℓ ^ 2) ^ 2 - 9 / 16) := by ring
      nlinarith [mul_nonneg hqq (sub_nonneg.mpr hfac)]
    linarith
  have hW0 : 0 ≤ (q ^ 2 - q - 2) / 6 := by nlinarith
  have h1 : θ < W * (-Real.log (1 - d)) := by
    calc θ ≤ 1.01624 * q := hRS2
      _ < (q ^ 2 - q - 2) / 6 * (2.4972 * (1 - 1 / ℓ ^ 2) ^ 2 / ℓ ^ 2) := hrate
      _ ≤ (q ^ 2 - q - 2) / 6 * (-Real.log (1 - d)) := mul_le_mul_of_nonneg_left hRS1 hW0
      _ ≤ W * (-Real.log (1 - d)) := mul_le_mul_of_nonneg_right hW hlogpos.le
  refine ⟨h1, ?_⟩
  have hb : 0 < 1 - d := by linarith
  rw [Real.rpow_def_of_pos hb, ← Real.exp_add]
  rw [Real.exp_lt_one_iff]
  nlinarith [h1]

end LineS
