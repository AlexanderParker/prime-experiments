import LineSK8Signs
import LineSK9Pairs

/-!
# Line S, K11: the gate in closed form, Proposition R, the chain frame, the period and independent
forms, the two-term bound

Gate (session 54, B1; session 55, B1; with any product `d`, so one and two teeth alike):
* `gate_binomial`, `gate_binomial_at`: `a ln z - ln(1 - b + b z) ≤ K(a, b)`, with equality at
  `z* = a (1 - b) / (b (1 - a))`.
* `gate_exp`, `gate_exp_at`: `ρ ln z + (1 - z) ≤ I(ρ)`, equality at `z = ρ`.
* `K_ge_dI`: `K(ρ d, d) ≥ d I(ρ)`.
* `exceed_GF_iff`, `exceed_EXP_iff`: a class of cost `θ` and mean `ρ L d` exceeds GF(κ) (EXP(κ)) at some
  `0 < z ≤ 1` exactly when `ρ < κ` and `L K(ρ d, κ d) > θ` (`L d κ I(ρ/κ) > θ`).
* `Z_LEM_necessary`: the bound of Z exceeds LEM(κ) only when `ρ (1 + x/2) < κ/(1 - κ d) - θ/(L d)`.
Proposition R (session 55, B2):
* `PropR_a`: with `L (-ln(1 - d_y)) ≤ θ`, no class exceeds GF(κ), EXP(κ), LEM(κ).
* `rho_lower`: from the prime-count bounds (hypotheses), `ρ ≥ g(L)`.
* `PropR_b`: if `ρ ≥ κ_+ = κ / ((1 - κ d)(1 + d/2))` and `x ≥ d`, Z does not exceed LEM(κ); if `ρ ≥ κ`,
  GF(κ) and EXP(κ) are not exceeded at any `z ≤ 1`.
Chain frame (session 54, B2):
* `tilt_map`, `tilt_one`: `z_r + (1 - z_r)/r = z_(r-)`, `1 - d_r + d_r z_r = 1 - d_q`.
* `row_two_base`: on the row 2 alone, `E z^X ≤ ((1 + z)/2)^L` for `z ≥ 0` (so `g_2(L) ≤ (1 - d_q)^L`).
* `chain_le`; `delta_chain`: `(1 - d_q) g_r(L) - g_r(L + 1) = (d_q/d_r)^2 Σ D_k z_r^k`.
Period and independent forms:
* `period_T`, `period_TS`: one period further, `(1 - z) T_(L+P)(z) = (1 - z)(z^A T_L(z) + A (1 - d) z^(A-1) G_L(z))`;
  TS at `L` gives TS at `L + P`.
* `indep_NC`, `period_NC`: the NC form at a tilt under independent strikes and one period further.
Two-term bound (session 56, B1):
* `bonferroni_point`, `bonferroni_count`: `C ≤ L - Σ_p ⌊L/p⌋ + Σ_(p<p') ⌊L/(p p')⌋`; `two_term`: the real form
  `C ≤ L (1 - Σ_(p ≤ L) 1/p + Σ_(p p' ≤ L) 1/(p p')) + #B`.
* `abel_blocks`: the partial summation with a step majorant, the error of the bounds entering once at each
  point.
-/

open Finset

namespace LineS

/-! ## The gate -/

noncomputable def Kb (a b : ℝ) : ℝ := a * Real.log (a / b) + (1 - a) * Real.log ((1 - a) / (1 - b))
noncomputable def Ie (ρ : ℝ) : ℝ := 1 - ρ + ρ * Real.log ρ

theorem gate_binomial (a b z : ℝ) (ha : 0 < a) (ha1 : a < 1) (hb : 0 < b) (hb1 : b < 1) (hz : 0 < z) :
    a * Real.log z - Real.log (1 - b + b * z) ≤ Kb a b := by
  have hh : 0 < 1 - b + b * z := by nlinarith
  have h1a : 0 < 1 - a := by linarith
  have h1b : 0 < 1 - b := by linarith
  have e1 : Real.log (z * b / (a * (1 - b + b * z))) = Real.log z - Real.log (1 - b + b * z) - Real.log (a / b) := by
    rw [Real.log_div (by positivity) (by positivity), Real.log_mul hz.ne' hb.ne',
      Real.log_mul ha.ne' hh.ne', Real.log_div ha.ne' hb.ne']
    ring
  have e2 : Real.log ((1 - b) / ((1 - a) * (1 - b + b * z)))
      = -Real.log (1 - b + b * z) - Real.log ((1 - a) / (1 - b)) := by
    rw [Real.log_div h1b.ne' (by positivity), Real.log_mul h1a.ne' hh.ne', Real.log_div h1a.ne' h1b.ne']
    ring
  have l1 := Real.log_le_sub_one_of_pos (show 0 < z * b / (a * (1 - b + b * z)) by positivity)
  have l2 := Real.log_le_sub_one_of_pos (show 0 < (1 - b) / ((1 - a) * (1 - b + b * z)) by positivity)
  rw [e1] at l1
  rw [e2] at l2
  have key : a * (z * b / (a * (1 - b + b * z)) - 1) + (1 - a) * ((1 - b) / ((1 - a) * (1 - b + b * z)) - 1) = 0 := by
    field_simp
    ring
  unfold Kb
  nlinarith [mul_le_mul_of_nonneg_left l1 ha.le, mul_le_mul_of_nonneg_left l2 h1a.le]

theorem gate_binomial_at (a b : ℝ) (ha : 0 < a) (ha1 : a < 1) (hb : 0 < b) (hb1 : b < 1) :
    a * Real.log (a * (1 - b) / (b * (1 - a))) - Real.log (1 - b + b * (a * (1 - b) / (b * (1 - a)))) = Kb a b := by
  have h1a : 0 < 1 - a := by linarith
  have h1b : 0 < 1 - b := by linarith
  have hh : 1 - b + b * (a * (1 - b) / (b * (1 - a))) = (1 - b) / (1 - a) := by
    field_simp
    ring
  rw [hh]
  unfold Kb
  rw [Real.log_div (by positivity) (by positivity), Real.log_mul ha.ne' h1b.ne', Real.log_mul hb.ne' h1a.ne',
    Real.log_div ha.ne' hb.ne', Real.log_div h1a.ne' h1b.ne', Real.log_div h1b.ne' h1a.ne']
  ring

theorem gate_exp (ρ z : ℝ) (hρ : 0 < ρ) (hz : 0 < z) : ρ * Real.log z + (1 - z) ≤ Ie ρ := by
  have l := Real.log_le_sub_one_of_pos (show 0 < z / ρ by positivity)
  rw [Real.log_div hz.ne' hρ.ne'] at l
  have := mul_le_mul_of_nonneg_left l hρ.le
  unfold Ie
  have e : ρ * (z / ρ - 1) = z - ρ := by field_simp
  nlinarith

theorem gate_exp_at (ρ : ℝ) : ρ * Real.log ρ + (1 - ρ) = Ie ρ := by unfold Ie; ring

theorem K_ge_dI (ρ d : ℝ) (hρ : 0 < ρ) (hd : 0 < d) (hd1 : d < 1) (hρd : ρ * d < 1) :
    d * Ie ρ ≤ Kb (ρ * d) d := by
  unfold Kb Ie
  have h1 : 0 < 1 - ρ * d := by linarith
  have h2 : 0 < 1 - d := by linarith
  have e1 : Real.log (ρ * d / d) = Real.log ρ := by rw [mul_div_assoc, div_self hd.ne', mul_one]
  rw [e1]
  have l := Real.one_sub_inv_le_log_of_pos (show 0 < (1 - ρ * d) / (1 - d) by positivity)
  have e2 : (1 - ρ * d) * (1 - ((1 - ρ * d) / (1 - d))⁻¹) = d - ρ * d := by
    rw [inv_div]; field_simp; ring
  nlinarith [mul_le_mul_of_nonneg_left l h1.le]

/-- `ln(1 - b + b z) ≥ b ln z` for `0 ≤ b ≤ 1`, `z > 0` (weighted means). -/
theorem log_mix_ge (b z : ℝ) (hb : 0 ≤ b) (hb1 : b ≤ 1) (hz : 0 < z) :
    b * Real.log z ≤ Real.log (1 - b + b * z) := by
  have h := strictConcaveOn_log_Ioi.concaveOn.2 (Set.mem_Ioi.mpr one_pos) (Set.mem_Ioi.mpr hz)
    (show 0 ≤ 1 - b by linarith) hb (by ring)
  simp only [smul_eq_mul, Real.log_one, mul_zero, zero_add, mul_one] at h
  linarith

/-- B1 (i) of session 55, GF(κ): exceeded at some `0 < z ≤ 1` exactly when `ρ < κ` and
`L K(ρ d, κ d) > θ`.  "Exceeded at `z`": `-θ + ρ L d ln z > L ln(1 - κ d + κ d z)`. -/
theorem exceed_GF_iff (θ ρ L d κ : ℝ) (hθ0 : 0 ≤ θ) (hρ : 0 < ρ) (hL : 0 < L) (hd : 0 < d) (hκ : 0 < κ) (hκd : κ * d < 1)
    (hρd : ρ * d < 1) :
    (∃ z, 0 < z ∧ z ≤ 1 ∧ L * Real.log (1 - κ * d + κ * d * z) < -θ + ρ * L * d * Real.log z)
      ↔ (ρ < κ ∧ θ < L * Kb (ρ * d) (κ * d)) := by
  constructor
  · rintro ⟨z, hz0, hz1, hex⟩
    have hlz : Real.log z ≤ 0 := Real.log_nonpos hz0.le hz1
    by_cases hρκ : ρ < κ
    · refine ⟨hρκ, ?_⟩
      have hg := gate_binomial (ρ * d) (κ * d) z (by positivity) hρd (by positivity) hκd hz0
      have := mul_le_mul_of_nonneg_left hg hL.le
      nlinarith
    · push_neg at hρκ
      exfalso
      have h1 := log_mix_ge (κ * d) z (by positivity) hκd.le hz0
      have h2 : ρ * d * Real.log z ≤ κ * d * Real.log z :=
        mul_le_mul_of_nonpos_right (by nlinarith) hlz
      nlinarith [mul_le_mul_of_nonneg_left h1 hL.le, mul_le_mul_of_nonneg_left h2 hL.le]
  · rintro ⟨hρκ, hθ⟩
    set a := ρ * d
    set b := κ * d
    have hab : a < b := by simp only [a, b]; nlinarith
    have hz := gate_binomial_at a b (by positivity) hρd (by positivity) hκd
    refine ⟨a * (1 - b) / (b * (1 - a)), by
      have : 0 < 1 - a := by linarith
      have : 0 < 1 - b := by linarith
      positivity, ?_, ?_⟩
    · have h1a : 0 < 1 - a := by linarith
      rw [div_le_one (by positivity)]
      nlinarith
    · have e : ρ * L * d = L * a := by simp only [a]; ring
      rw [e]
      have := congrArg (fun u => L * u) hz
      nlinarith

/-- B1 (i) of session 55, EXP(κ): exceeded at some `0 < z ≤ 1` exactly when `ρ < κ` and
`L d κ I(ρ/κ) > θ`.  "Exceeded at `z`": `-θ + ρ L d ln z > -κ L d (1 - z)`. -/
theorem exceed_EXP_iff (θ ρ L d κ : ℝ) (hθ0 : 0 ≤ θ) (hρ : 0 < ρ) (hL : 0 < L) (hd : 0 < d) (hκ : 0 < κ) :
    (∃ z, 0 < z ∧ z ≤ 1 ∧ -(κ * L * d) * (1 - z) < -θ + ρ * L * d * Real.log z)
      ↔ (ρ < κ ∧ θ < L * d * κ * Ie (ρ / κ)) := by
  have hLd : 0 < L * d := by positivity
  constructor
  · rintro ⟨z, hz0, hz1, hex⟩
    by_cases hρκ : ρ < κ
    · refine ⟨hρκ, ?_⟩
      have hg := gate_exp (ρ / κ) z (by positivity) hz0
      have e : ρ * Real.log z + κ * (1 - z) = κ * ((ρ / κ) * Real.log z + (1 - z)) := by field_simp
      have h2 : ρ * Real.log z + κ * (1 - z) ≤ κ * Ie (ρ / κ) := by
        rw [e]; exact mul_le_mul_of_nonneg_left hg hκ.le
      have h3 := mul_le_mul_of_nonneg_left h2 hLd.le
      nlinarith
    · push_neg at hρκ
      exfalso
      have hlz : Real.log z ≤ z - 1 := Real.log_le_sub_one_of_pos hz0
      have hlz0 : Real.log z ≤ 0 := Real.log_nonpos hz0.le hz1
      have h1 : ρ * Real.log z ≤ κ * Real.log z := mul_le_mul_of_nonpos_right hρκ hlz0
      have h2 : κ * Real.log z ≤ κ * (z - 1) := mul_le_mul_of_nonneg_left hlz hκ.le
      have h3 : ρ * Real.log z + κ * (1 - z) ≤ 0 := by linarith
      have := mul_le_mul_of_nonneg_left h3 hLd.le
      nlinarith
  · rintro ⟨hρκ, hθ⟩
    refine ⟨ρ / κ, by positivity, (div_le_one hκ).mpr hρκ.le, ?_⟩
    have h := gate_exp_at (ρ / κ)
    have e : ρ * L * d * Real.log (ρ / κ) + κ * L * d * (1 - ρ / κ) = L * d * κ * Ie (ρ / κ) := by
      rw [← h]; field_simp <;> ring
    nlinarith

theorem log_one_sub_le (x : ℝ) (hx0 : 0 ≤ x) (hx1 : x < 1) : Real.log (1 - x) ≤ -x - x ^ 2 / 2 := by
  have hs := Real.hasSum_pow_div_log_of_abs_lt_one (show |x| < 1 by rw [abs_of_nonneg hx0]; exact hx1)
  have := sum_le_hasSum (range 2) (fun i _ => by positivity) hs
  simp only [Finset.sum_range_succ, Finset.sum_range_zero] at this
  norm_num at this
  linarith

/-- B1 (iii) of session 55: the bound of theorem Z, `e^(-θ) (1 - x)^V` with `V x ≥ ρ L d`, exceeds
LEM(κ) only when `ρ (1 + x/2) < κ/(1 - κ d) - θ/(L d)`. -/
theorem Z_LEM_necessary (θ ρ L d κ x V : ℝ) (hL : 0 < L) (hd : 0 < d) (hκ : 0 ≤ κ) (hκd : κ * d < 1)
    (hx0 : 0 ≤ x) (hx1 : x < 1) (hV : 0 ≤ V) (hVx : ρ * L * d ≤ V * x)
    (hex : L * Real.log (1 - κ * d) < -θ + V * Real.log (1 - x)) :
    ρ * (1 + x / 2) < κ / (1 - κ * d) - θ / (L * d) := by
  have h1 := log_one_sub_le x hx0 hx1
  have h1κ : 0 < 1 - κ * d := by linarith
  have h2 : -(κ * d) / (1 - κ * d) ≤ Real.log (1 - κ * d) := by
    have := Real.one_sub_inv_le_log_of_pos h1κ
    have e : 1 - (1 - κ * d)⁻¹ = -(κ * d) / (1 - κ * d) := by field_simp; ring
    linarith
  have h3 : V * Real.log (1 - x) ≤ -(ρ * L * d) * (1 + x / 2) := by
    have := mul_le_mul_of_nonneg_left h1 hV
    nlinarith
  have hLd : 0 < L * d := by positivity
  have h4 : θ + ρ * L * d * (1 + x / 2) < L * (κ * d) / (1 - κ * d) := by
    have := mul_le_mul_of_nonneg_left h2 hL.le
    have e : L * (-(κ * d) / (1 - κ * d)) = -(L * (κ * d) / (1 - κ * d)) := by ring
    linarith
  have e : (κ / (1 - κ * d) - θ / (L * d)) * (L * d) = L * (κ * d) / (1 - κ * d) - θ := by
    field_simp <;> ring
  have key : ρ * (1 + x / 2) * (L * d) < (κ / (1 - κ * d) - θ / (L * d)) * (L * d) := by
    rw [e]; nlinarith
  exact lt_of_mul_lt_mul_right key hLd.le

/-! ## Proposition R -/

theorem K_le_neglog (a b : ℝ) (ha : 0 ≤ a) (hab : a ≤ b) (hb : 0 < b) (hb1 : b < 1) :
    Kb a b ≤ -Real.log (1 - b) := by
  unfold Kb
  have h1 : a * Real.log (a / b) ≤ 0 :=
    mul_nonpos_of_nonneg_of_nonpos ha (Real.log_nonpos (by positivity) ((div_le_one hb).mpr hab))
  have h1b : 0 < 1 - b := by linarith
  have h1a : 0 < 1 - a := by linarith
  have e : Real.log ((1 - a) / (1 - b)) = Real.log (1 - a) - Real.log (1 - b) := Real.log_div h1a.ne' h1b.ne'
  have hla : Real.log (1 - a) ≤ 0 := Real.log_nonpos h1a.le (by linarith)
  have hlb : 0 ≤ -Real.log (1 - b) := by
    have := Real.log_nonpos h1b.le (by linarith : 1 - b ≤ 1); linarith
  rw [e]
  nlinarith [mul_nonneg h1a.le hlb, mul_nonneg ha hlb, mul_nonpos_of_nonneg_of_nonpos h1a.le hla]

theorem Ie_le_one (x : ℝ) (hx0 : 0 ≤ x) (hx1 : x ≤ 1) : Ie x ≤ 1 := by
  unfold Ie
  have : x * Real.log x ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hx0 (Real.log_nonpos hx0 hx1)
  linarith

/-- Proposition R (a): a class whose length has `L (-ln(1 - d_y)) ≤ θ(y)` exceeds none of GF(κ), EXP(κ),
LEM(κ) (κ ≤ 1, any machine q ≥ y; `ρ ≤ κ` is the case the closed forms leave). -/
theorem PropR_a (θ ρ L dq dy κ : ℝ) (hL : 0 < L) (hdq : 0 < dq) (hqy : dq ≤ dy) (hdy1 : dy < 1)
    (hκ0 : 0 < κ) (hκ1 : κ ≤ 1) (hρ0 : 0 ≤ ρ) (hρκ : ρ ≤ κ)
    (hcost : L * (-Real.log (1 - dy)) ≤ θ) :
    L * Kb (ρ * dq) (κ * dq) ≤ θ ∧ L * dq * κ * Ie (ρ / κ) ≤ θ ∧ -θ ≤ L * Real.log (1 - κ * dq) := by
  have hκq : κ * dq ≤ dy := by nlinarith
  have hκq0 : 0 < κ * dq := by positivity
  have hmono : Real.log (1 - dy) ≤ Real.log (1 - κ * dq) :=
    Real.log_le_log (by linarith) (by linarith)
  refine ⟨?_, ?_, ?_⟩
  · have h1 := K_le_neglog (ρ * dq) (κ * dq) (by positivity) (by nlinarith) hκq0 (by linarith)
    have h2 : L * Kb (ρ * dq) (κ * dq) ≤ L * (-Real.log (1 - κ * dq)) := mul_le_mul_of_nonneg_left h1 hL.le
    nlinarith
  · have hI := Ie_le_one (ρ / κ) (by positivity) ((div_le_one hκ0).mpr hρκ)
    have hdlog : dy ≤ -Real.log (1 - dy) := by
      have := Real.log_le_sub_one_of_pos (show 0 < 1 - dy by linarith); linarith
    have h1 : L * dq * κ * Ie (ρ / κ) ≤ L * dq * κ := by
      have := mul_le_mul_of_nonneg_left hI (show 0 ≤ L * dq * κ by positivity)
      linarith
    nlinarith
  · nlinarith

/-- Proposition R (b), the bound of `ρ` from the prime counts (hypotheses: the counts and the product of
the rows up to `y` with `eg = e^γ`, `ε` the relative error). -/
theorem rho_lower (Φ πL πy L y lnL lny dy eg ε : ℝ) (hL : 0 < L) (hlnL : 0 < lnL) (hlny : 0 < lny)
    (hy : 0 ≤ y) (heg : 0 < eg) (hε0 : 0 ≤ ε) (hε1 : ε < 1)
    (hΦ : πL - πy ≤ Φ)
    (hπL : L / lnL * (1 + 1 / (2 * lnL)) ≤ πL)
    (hπy : πy ≤ y / lny * (1 + 3 / (2 * lny)))
    (hdhi : dy ≤ (1 + ε) / (eg * lny)) (hdlo : (1 - ε) / (eg * lny) ≤ dy) :
    eg * (lny / lnL) * (1 + 1 / (2 * lnL)) / (1 + ε) - eg * (y / L) * (1 + 3 / (2 * lny)) / (1 - ε)
      ≤ Φ / (L * dy) := by
  set A := 1 + 1 / (2 * lnL) with hA
  set B := 1 + 3 / (2 * lny) with hB
  have hA0 : 0 < A := by positivity
  have hB0 : 0 < B := by positivity
  have h1ε : 0 < 1 - ε := by linarith
  have hdy : 0 < dy := lt_of_lt_of_le (by positivity) hdlo
  have hhi : dy * (eg * lny) ≤ 1 + ε := by
    rw [le_div_iff₀ (by positivity)] at hdhi; exact hdhi
  have hlo : 1 - ε ≤ dy * (eg * lny) := by
    rw [div_le_iff₀ (by positivity)] at hdlo; exact hdlo
  have hπL' : L * A ≤ πL * lnL := by
    rw [div_mul_eq_mul_div, div_le_iff₀ hlnL] at hπL; exact hπL
  have hπy' : πy * lny ≤ y * B := by
    rw [div_mul_eq_mul_div, le_div_iff₀ hlny] at hπy; exact hπy
  have hLd : 0 < L * dy := by positivity
  have k1 : eg * (lny / lnL) * A / (1 + ε) ≤ πL / (L * dy) := by
    rw [div_le_div_iff₀ (by positivity) hLd]
    have e : eg * (lny / lnL) * A * (L * dy) = (L * A / lnL) * (dy * (eg * lny)) := by
      field_simp
    rw [e]
    have hπ : L * A / lnL ≤ πL := by rw [div_le_iff₀ hlnL]; linarith
    calc (L * A / lnL) * (dy * (eg * lny)) ≤ (L * A / lnL) * (1 + ε) :=
          mul_le_mul_of_nonneg_left hhi (by positivity)
      _ ≤ πL * (1 + ε) := mul_le_mul_of_nonneg_right hπ (by linarith)
  have k2 : πy / (L * dy) ≤ eg * (y / L) * B / (1 - ε) := by
    rw [div_le_div_iff₀ hLd h1ε]
    have e : eg * (y / L) * B * (L * dy) = (y * B / lny) * (dy * (eg * lny)) := by
      field_simp
    rw [e]
    have hπ : πy ≤ y * B / lny := by rw [le_div_iff₀ hlny]; linarith
    rcases le_or_gt 0 πy with hπ0 | hπ0
    · calc πy * (1 - ε) ≤ (y * B / lny) * (1 - ε) := mul_le_mul_of_nonneg_right hπ h1ε.le
        _ ≤ (y * B / lny) * (dy * (eg * lny)) := mul_le_mul_of_nonneg_left hlo (by positivity)
    · have : 0 ≤ (y * B / lny) * (dy * (eg * lny)) := by positivity
      nlinarith
  have k3 : (πL - πy) / (L * dy) ≤ Φ / (L * dy) := div_le_div_of_nonneg_right hΦ hLd.le
  rw [sub_div] at k3
  linarith

/-- Proposition R (b), the conclusion through Z: with `ρ ≥ κ_+ = κ / ((1 - κ d)(1 + d/2))` and `x ≥ d`,
the bound of Z does not exceed LEM(κ). -/
theorem PropR_b_LEM (θ ρ L d κ x V : ℝ) (hθ : 0 ≤ θ) (hL : 0 < L) (hd : 0 < d) (hκ : 0 ≤ κ) (hκd : κ * d < 1)
    (hx0 : 0 ≤ x) (hx1 : x < 1) (hV : 0 ≤ V) (hVx : ρ * L * d ≤ V * x) (hxd : d ≤ x)
    (hρ : κ / ((1 - κ * d) * (1 + d / 2)) ≤ ρ) :
    ¬ (L * Real.log (1 - κ * d) < -θ + V * Real.log (1 - x)) := by
  intro hex
  have h := Z_LEM_necessary θ ρ L d κ x V hL hd hκ hκd hx0 hx1 hV hVx hex
  have h1κ : 0 < 1 - κ * d := by linarith
  have hρ0 : 0 ≤ ρ := le_trans (by positivity) hρ
  have h2 : κ / (1 - κ * d) ≤ ρ * (1 + d / 2) := by
    have := mul_le_mul_of_nonneg_right hρ (show 0 ≤ 1 + d / 2 by positivity)
    have e : κ / ((1 - κ * d) * (1 + d / 2)) * (1 + d / 2) = κ / (1 - κ * d) := by
      field_simp
    linarith
  have h3 : ρ * (1 + d / 2) ≤ ρ * (1 + x / 2) := mul_le_mul_of_nonneg_left (by linarith) hρ0
  have h4 : 0 ≤ θ / (L * d) := by positivity
  linarith

/-- Proposition R (b), GF and EXP: with `ρ ≥ κ`, no tilt `z ≤ 1` exceeds. -/
theorem PropR_b_GF_EXP (θ ρ L d κ : ℝ) (hθ0 : 0 ≤ θ) (hρ : 0 < ρ) (hL : 0 < L) (hd : 0 < d) (hκ : 0 < κ)
    (hκd : κ * d < 1) (hρd : ρ * d < 1) (hρκ : κ ≤ ρ) :
    ¬ (∃ z, 0 < z ∧ z ≤ 1 ∧ L * Real.log (1 - κ * d + κ * d * z) < -θ + ρ * L * d * Real.log z) ∧
    ¬ (∃ z, 0 < z ∧ z ≤ 1 ∧ -(κ * L * d) * (1 - z) < -θ + ρ * L * d * Real.log z) := by
  constructor
  · intro h
    have := ((exceed_GF_iff θ ρ L d κ hθ0 hρ hL hd hκ hκd hρd).mp h).1
    linarith
  · intro h
    have := ((exceed_EXP_iff θ ρ L d κ hθ0 hρ hL hd hκ).mp h).1
    linarith

/-! ## The chain frame -/

theorem tilt_map (dq dr dr' r : ℝ) (hdr' : dr' ≠ 0) (hr : r ≠ 0) (hrec : dr = dr' * (1 - 1 / r))
    (hdr : dr ≠ 0) :
    (1 - dq / dr) + (1 - (1 - dq / dr)) / r = 1 - dq / dr' := by
  have h1 : 1 - 1 / r ≠ 0 := by
    intro h; apply hdr; rw [hrec, h, mul_zero]
  have hr1 : r - 1 ≠ 0 := by
    intro h; apply h1; rw [show r = 1 by linarith]; norm_num
  subst hrec
  field_simp
  ring

theorem tilt_one (dq dr : ℝ) (hdr : dr ≠ 0) : 1 - dr + dr * (1 - dq / dr) = 1 - dq := by
  field_simp
  ring

theorem chain_le (g : ℕ → ℝ) : ∀ n, (∀ i < n, g (i + 1) ≤ g i) → g n ≤ g 0
  | 0, _ => le_refl _
  | n + 1, h => le_trans (h n (Nat.lt_succ_self n)) (chain_le g n (fun i hi => h i (by omega)))

/-- `Δ_r(L) = (1 - d_q) g_r(L) - g_r(L + 1) = (d_q/d_r)^2 Σ D_k z_r^k` at the tilt `z_r = 1 - d_q/d_r`. -/
theorem delta_chain (a b : ℕ → ℝ) (L : ℕ) (dq dr : ℝ) (hdr : dr ≠ 0)
    (hD : ∑ j ∈ range (L + 1), (b j - dr * a j) = 0) :
    (1 - dq) * (∑ k ∈ range (L + 1), a k * (1 - dq / dr) ^ k)
        - ∑ k ∈ range (L + 1), ((a k - b k) * (1 - dq / dr) ^ k + b k * (1 - dq / dr) ^ (k + 1))
      = (dq / dr) ^ 2 * ∑ k ∈ range (L + 1), (∑ j ∈ range (k + 1), (b j - dr * a j)) * (1 - dq / dr) ^ k := by
  have h := I3 a b L dr (1 - dq / dr) hD
  rw [tilt_one dq dr hdr] at h
  have e2 : (1 - (1 - dq / dr)) ^ 2 = (dq / dr) ^ 2 := by ring
  rw [e2] at h
  exact h

theorem delta_step (g g' : ℕ → ℝ) (dq : ℝ) (L : ℕ) :
    ((1 - dq) * g L - g (L + 1)) - ((1 - dq) * g' L - g' (L + 1))
      = (1 - dq) * (g L - g' L) - (g (L + 1) - g' (L + 1)) := by ring

/-- The count of the open columns of the row 2 at the phase `f` on `L` columns from `a`. -/
noncomputable def cnt2 (f : ℕ) (a : ℤ) (L : ℕ) : ℕ := ((Ico a (a + L)).filter (fun x => ¬ (2 : ℤ) ∣ (f : ℤ) + x)).card

theorem cnt2_add_two (f : ℕ) (a : ℤ) (L : ℕ) : cnt2 f a (L + 2) = cnt2 f a L + 1 := by
  unfold cnt2
  have hsplit : Ico a (a + ((L + 2 : ℕ) : ℤ)) = Ico a (a + L) ∪ Ico (a + L) (a + L + 2) := by
    rw [Finset.Ico_union_Ico_eq_Ico (by omega) (by omega)]
    push_cast; ring_nf
  rw [hsplit, Finset.filter_union, Finset.card_union_of_disjoint
    (Finset.disjoint_filter_filter (Finset.Ico_disjoint_Ico_consecutive _ _ _))]
  congr 1
  have h2 : Ico (a + L) (a + L + 2) = {a + L, a + L + 1} := by
    ext x; simp only [Finset.mem_Ico, Finset.mem_insert, Finset.mem_singleton]; omega
  rw [h2, Finset.filter_insert, Finset.filter_singleton]
  have hpar : (2 : ℤ) ∣ (f : ℤ) + (a + L) ↔ ¬ (2 : ℤ) ∣ (f : ℤ) + (a + L + 1) := by omega
  by_cases h : (2 : ℤ) ∣ (f : ℤ) + (a + L)
  · have h' : ¬ (2 : ℤ) ∣ (f : ℤ) + (a + L + 1) := hpar.mp h
    simp [h, h']
  · have h' : (2 : ℤ) ∣ (f : ℤ) + (a + L + 1) := by
      by_contra hc; exact h (hpar.mpr hc)
    simp [h, h']

theorem cnt2_one (a : ℤ) : cnt2 0 a 1 + cnt2 1 a 1 = 1 := by
  unfold cnt2
  have h1 : Ico a (a + ((1 : ℕ) : ℤ)) = {a} := by
    ext x; simp only [Finset.mem_Ico, Finset.mem_singleton]; push_cast; omega
  rw [h1, Finset.filter_singleton, Finset.filter_singleton]
  by_cases h : (2 : ℤ) ∣ a
  · have h' : ¬ (2 : ℤ) ∣ ((1 : ℕ) : ℤ) + a := by push_cast; omega
    have h0 : ¬ ¬ (2 : ℤ) ∣ ((0 : ℕ) : ℤ) + a := by push_cast; omega
    rw [if_neg h0, if_pos h']
    simp
  · have h' : ¬ ¬ (2 : ℤ) ∣ ((1 : ℕ) : ℤ) + a := by push_cast; omega
    have h0 : ¬ (2 : ℤ) ∣ ((0 : ℕ) : ℤ) + a := by push_cast; omega
    rw [if_pos h0, if_neg h']
    simp

theorem cnt2_even (f : ℕ) (a : ℤ) : ∀ m, cnt2 f a (2 * m) = m
  | 0 => by simp [cnt2]
  | m + 1 => by rw [show 2 * (m + 1) = 2 * m + 2 by ring, cnt2_add_two, cnt2_even f a m]

theorem cnt2_odd (f : ℕ) (a : ℤ) : ∀ m, cnt2 f a (2 * m + 1) = m + cnt2 f a 1
  | 0 => by simp
  | m + 1 => by
      rw [show 2 * (m + 1) + 1 = (2 * m + 1) + 2 by ring, cnt2_add_two, cnt2_odd f a m]
      ring

theorem amgm_pow (z : ℝ) (hz : 0 ≤ z) (m : ℕ) : z ^ m ≤ ((1 + z) / 2) ^ (2 * m) := by
  rw [pow_mul]
  apply pow_le_pow_left₀ hz
  nlinarith [sq_nonneg (1 - z)]

/-- The base of the chain: on the row 2 alone, `E z^X ≤ ((1 + z)/2)^L` at every `z ≥ 0`. -/
theorem row_two_base (a : ℤ) (L : ℕ) (z : ℝ) (hz : 0 ≤ z) :
    Ex [toothRow 2] (fun l => z ^ (X [toothRow 2] l (Ico a (a + L)))) ≤ ((1 + z) / 2) ^ L := by
  have hX : ∀ f : ℕ, X [toothRow 2] [f] (Ico a (a + L)) = cnt2 f a L := by
    intro f
    unfold X openSet cnt2
    congr 1
    apply Finset.filter_congr
    intro x _
    simp [opn, toothRow]
  have hE : Ex [toothRow 2] (fun l => z ^ (X [toothRow 2] l (Ico a (a + L))))
      = (z ^ cnt2 0 a L + z ^ cnt2 1 a L) / 2 := by
    simp only [Ex, toothRow]
    rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_zero]
    simp only [zero_add, Finset.card_range]
    rw [← hX 0, ← hX 1]
    simp [toothRow]
  rw [hE]
  rcases Nat.even_or_odd L with ⟨m, hm⟩ | ⟨m, hm⟩
  · have hL : L = 2 * m := by omega
    rw [hL, cnt2_even, cnt2_even]
    have := amgm_pow z hz m
    linarith
  · rw [hm, cnt2_odd, cnt2_odd]
    have h1 := cnt2_one a
    have hp : ((1 + z) / 2) ^ (2 * m + 1) = ((1 + z) / 2) ^ (2 * m) * ((1 + z) / 2) := pow_succ _ _
    have hA := amgm_pow z hz m
    have hzm : 0 ≤ z ^ m := pow_nonneg hz m
    rcases Nat.eq_zero_or_pos (cnt2 0 a 1) with h0 | h0
    · have h1' : cnt2 1 a 1 = 1 := by omega
      rw [h0, h1', hp]
      simp only [add_zero, pow_succ]
      nlinarith
    · have h0' : cnt2 0 a 1 = 1 := by omega
      have h1' : cnt2 1 a 1 = 0 := by omega
      rw [h0', h1', hp]
      simp only [add_zero, pow_succ]
      nlinarith

/-! ## One period further, independent strikes: the generating forms -/

/-- One period further (`P` columns more, `A = d P` openings more): `G_(L+P)(z) = z^A G_L(z)`. Then the
mean of the longer law is `(L + P) d` and `(1 - z) T_(L+P)(z) = (1 - z) (z^A T_L(z) + A (1 - d) z^(A-1) G_L(z))`. -/
theorem period_T (a b : ℕ → ℝ) (L P A : ℕ) (d : ℝ) (hA1 : 1 ≤ A) (hAd : (A : ℝ) = d * P)
    (hsa : a (L + 1) = 0) (hsb : b (L + P + 1) = 0) (hmean : Uk a L d 0 = 0)
    (hG : ∀ z, Gf b (L + P) z = z ^ A * Gf a L z) :
    Uk b (L + P) d 0 = 0 ∧ ∀ z, (1 - z) * ∑ k ∈ range (L + P + 1), Tk b (L + P) d (k + 1) * z ^ k
      = (1 - z) * (z ^ A * ∑ k ∈ range (L + 1), Tk a L d (k + 1) * z ^ k
          + A * (1 - d) * z ^ (A - 1) * Gf a L z) := by
  have hfun : Gf b (L + P) = fun z => z ^ A * Gf a L z := funext hG
  have hGd : ∀ z, Gd b (L + P) z = A * z ^ (A - 1) * Gf a L z + z ^ A * Gd a L z := by
    intro z
    have h1 := hasDerivAt_Gf b (L + P) hsb z
    have h2 := (hasDerivAt_pow A z).mul (hasDerivAt_Gf a L hsa z)
    rw [hfun] at h1
    exact h1.unique h2
  have hmeanb : Uk b (L + P) d 0 = 0 := by
    have hma := hmean
    unfold Uk at hma ⊢
    have e1 : tailP b (L + P) 0 = tailP a L 0 := by
      rw [← Gf_one, ← Gf_one, hG]; norm_num
    have e2 : tailE b (L + P) 1 = A * tailP a L 0 + tailE a L 1 := by
      rw [← Gd_one b (L + P) hsb, ← Gd_one a L hsa, hGd, ← Gf_one]; norm_num
    simp only [zero_add] at hma ⊢
    rw [e1, e2]
    have : tailE a L 1 = L * d * tailP a L 0 := by linarith
    rw [this, hAd]
    push_cast
    ring
  refine ⟨hmeanb, fun z => ?_⟩
  have hb := I1_gen b (L + P) d hsb hmeanb z
  have ha := I1_gen a L d hsa hmean z
  rw [← hb, hGd, hG]
  obtain ⟨B, rfl⟩ : ∃ B, A = B + 1 := ⟨A - 1, by omega⟩
  simp only [Nat.add_sub_cancel] at *
  rw [pow_succ]
  push_cast at hAd ⊢
  linear_combination (z ^ B * z) * ha + (z ^ B * z * Gf a L z) * hAd

/-- TS one period further: TS at `L` gives TS at `L + P` (`a ≥ 0`, `d ≤ 1`). -/
theorem period_TS (a b : ℕ → ℝ) (L P A : ℕ) (d : ℝ) (hA1 : 1 ≤ A) (hAd : (A : ℝ) = d * P) (hd1 : d ≤ 1)
    (ha0 : ∀ k, 0 ≤ a k) (hsa : a (L + 1) = 0) (hsb : b (L + P + 1) = 0) (hmean : Uk a L d 0 = 0)
    (hG : ∀ z, Gf b (L + P) z = z ^ A * Gf a L z)
    (hTS : ∀ z, 0 ≤ z → 0 ≤ ∑ k ∈ range (L + 1), Tk a L d (k + 1) * z ^ k) (z : ℝ) (hz : 0 ≤ z) :
    0 ≤ ∑ k ∈ range (L + P + 1), Tk b (L + P) d (k + 1) * z ^ k := by
  obtain ⟨_, hid⟩ := period_T a b L P A d hA1 hAd hsa hsb hmean hG
  set Tb : ℝ → ℝ := fun y => ∑ k ∈ range (L + P + 1), Tk b (L + P) d (k + 1) * y ^ k with hTb
  have hGnn : ∀ y, 0 ≤ y → 0 ≤ Gf a L y := fun y hy =>
    Finset.sum_nonneg (fun k _ => mul_nonneg (ha0 k) (pow_nonneg hy k))
  have hne : ∀ y, 0 ≤ y → y ≠ 1 → 0 ≤ Tb y := by
    intro y hy hy1
    have h := hid y
    have h1 : (1 - y) ≠ 0 := sub_ne_zero.mpr (Ne.symm hy1)
    have : Tb y = y ^ A * ∑ k ∈ range (L + 1), Tk a L d (k + 1) * y ^ k + A * (1 - d) * y ^ (A - 1) * Gf a L y := by
      apply mul_left_cancel₀ h1
      simp only [hTb]
      rw [h]
    rw [this]
    have hA0 : (0 : ℝ) ≤ A := Nat.cast_nonneg A
    have : 0 ≤ (A : ℝ) * (1 - d) * y ^ (A - 1) * Gf a L y :=
      mul_nonneg (mul_nonneg (mul_nonneg hA0 (by linarith)) (pow_nonneg hy _)) (hGnn y hy)
    have : 0 ≤ y ^ A * ∑ k ∈ range (L + 1), Tk a L d (k + 1) * y ^ k := mul_nonneg (pow_nonneg hy _) (hTS y hy)
    linarith
  show 0 ≤ Tb z
  by_cases hz1 : z = 1
  · have hcont : Continuous Tb := by
      simp only [hTb]
      exact continuous_finsetSum _ (fun k _ => continuous_const.mul (continuous_pow k))
    have hclosed : IsClosed {y : ℝ | 0 ≤ Tb y} := isClosed_le continuous_const hcont
    have hsub : Set.Ioi (1 : ℝ) ⊆ {y : ℝ | 0 ≤ Tb y} := by
      intro y hy
      exact hne y (by linarith [Set.mem_Ioi.mp hy]) (ne_of_gt (Set.mem_Ioi.mp hy))
    have hcl := hclosed.closure_subset_iff.mpr hsub
    rw [closure_Ioi] at hcl
    rw [hz1]
    exact hcl (Set.mem_Ici.mpr le_rfl)
  · exact hne z hz hz1

/-- The NC form at a tilt, `Q(z) = (1 - d + d z) G_L(z) - G_(L+1)(z)`, under independent strikes at the
share `θ`: `Q_new(z) = Q(θ + (1 - θ) z)`; with (I3) on both laws, `Σ D'_k z^k = (1 - θ)^2 Σ D_k w^k` for
`z ≠ 1`. -/
theorem indep_NC (GaL GaL1 GbL GbL1 : ℝ → ℝ) (d θ : ℝ)
    (h1 : ∀ z, GbL z = GaL (θ + (1 - θ) * z)) (h2 : ∀ z, GbL1 z = GaL1 (θ + (1 - θ) * z)) (z : ℝ) :
    (1 - d * (1 - θ) + d * (1 - θ) * z) * GbL z - GbL1 z
      = (1 - d + d * (θ + (1 - θ) * z)) * GaL (θ + (1 - θ) * z) - GaL1 (θ + (1 - θ) * z) := by
  rw [h1, h2]; ring

theorem indep_D (a b a' b' : ℕ → ℝ) (L : ℕ) (d θ : ℝ)
    (hDa : ∑ j ∈ range (L + 1), (b j - d * a j) = 0)
    (hDb : ∑ j ∈ range (L + 1), (b' j - d * (1 - θ) * a' j) = 0)
    (h1 : ∀ z, ∑ k ∈ range (L + 1), a' k * z ^ k = ∑ k ∈ range (L + 1), a k * (θ + (1 - θ) * z) ^ k)
    (h2 : ∀ z, ∑ k ∈ range (L + 1), ((a' k - b' k) * z ^ k + b' k * z ^ (k + 1))
      = ∑ k ∈ range (L + 1), ((a k - b k) * (θ + (1 - θ) * z) ^ k + b k * (θ + (1 - θ) * z) ^ (k + 1)))
    (z : ℝ) :
    (1 - z) ^ 2 * ∑ k ∈ range (L + 1), (∑ j ∈ range (k + 1), (b' j - d * (1 - θ) * a' j)) * z ^ k
      = (1 - θ) ^ 2 * ((1 - z) ^ 2
        * ∑ k ∈ range (L + 1), (∑ j ∈ range (k + 1), (b j - d * a j)) * (θ + (1 - θ) * z) ^ k) := by
  have hb := I3 a' b' L (d * (1 - θ)) z hDb
  have ha := I3 a b L d (θ + (1 - θ) * z) hDa
  rw [← hb, h1, h2]
  have e : (1 - (θ + (1 - θ) * z)) ^ 2 = (1 - θ) ^ 2 * (1 - z) ^ 2 := by ring
  rw [e] at ha
  rw [← mul_assoc, ← ha]
  ring

/-- One period further for NC: `Q_(L+P)(z) = z^A Q_L(z)`. -/
theorem period_NC (G0 G1 H0 H1 : ℝ → ℝ) (d : ℝ) (A : ℕ)
    (h1 : ∀ z, H0 z = z ^ A * G0 z) (h2 : ∀ z, H1 z = z ^ A * G1 z) (z : ℝ) :
    (1 - d + d * z) * H0 z - H1 z = z ^ A * ((1 - d + d * z) * G0 z - G1 z) := by
  rw [h1, h2]; ring

/-! ## The two-term bound -/

theorem bonferroni_point (k : ℕ) : (if k = 0 then (1:ℝ) else 0) ≤ 1 - k + (k.choose 2 : ℝ) := by
  rw [Nat.cast_choose_two]
  rcases k with _ | _ | k
  · simp
  · simp
  · rw [if_neg (by omega)]
    push_cast
    nlinarith

theorem count_dvd_all (s : Finset ℕ) (hs : ∀ p ∈ s, p.Prime) (L : ℕ) :
    ((Ioc 0 L).filter (fun n => ∀ p ∈ s, p ∣ n)).card = L / ∏ p ∈ s, p := by
  rw [← Nat.Ioc_filter_dvd_card_eq_div]
  congr 1
  exact Finset.filter_congr (fun n _ => all_dvd_iff s hs n)

/-- Bonferroni cut after the pairs, the count of the band-free numbers `n ≤ L`. -/
theorem bonferroni_count (B : Finset ℕ) (hB : ∀ p ∈ B, p.Prime) (L : ℕ) :
    (((Ioc 0 L).filter (fun n => ∀ p ∈ B, ¬ p ∣ n)).card : ℝ)
      ≤ L - ∑ p ∈ B, ((L / p : ℕ) : ℝ) + ∑ s ∈ B.powersetCard 2, ((L / ∏ p ∈ s, p : ℕ) : ℝ) := by
  set D : ℕ → Finset ℕ := fun n => B.filter (fun p => p ∣ n) with hD
  have hpt : ∀ n, (if ∀ p ∈ B, ¬ p ∣ n then (1:ℝ) else 0)
      ≤ 1 - (D n).card + (((D n).powersetCard 2).card : ℝ) := by
    intro n
    rw [Finset.card_powersetCard]
    have := bonferroni_point (D n).card
    have e : (∀ p ∈ B, ¬ p ∣ n) ↔ (D n).card = 0 := by
      simp only [hD, Finset.card_eq_zero, Finset.filter_eq_empty_iff]
    by_cases h : ∀ p ∈ B, ¬ p ∣ n
    · rw [if_pos h, if_pos (e.mp h)] at *; linarith
    · rw [if_neg h]; rw [if_neg (fun h' => h (e.mpr h'))] at this; linarith
  have hsum := Finset.sum_le_sum (fun n (_ : n ∈ Ioc 0 L) => hpt n)
  rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul, mul_one] at hsum
  -- the three sums
  have s1 : ∑ n ∈ Ioc 0 L, (1:ℝ) = L := by simp
  have s2 : ∑ n ∈ Ioc 0 L, ((D n).card : ℝ) = ∑ p ∈ B, ((L / p : ℕ) : ℝ) := by
    simp only [hD, Finset.card_filter]
    push_cast
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro p _
    rw [← Nat.Ioc_filter_dvd_card_eq_div, Finset.card_filter]
    push_cast; rfl
  have hpow : ∀ n, (D n).powersetCard 2 = (B.powersetCard 2).filter (fun s => ∀ p ∈ s, p ∣ n) := by
    intro n
    ext s
    simp only [hD, Finset.mem_powersetCard, Finset.mem_filter, Finset.subset_iff]
    constructor
    · rintro ⟨h1, h2⟩
      exact ⟨⟨fun p hp => (h1 hp).1, h2⟩, fun p hp => (h1 hp).2⟩
    · rintro ⟨⟨h1, h2⟩, h3⟩
      exact ⟨fun p hp => ⟨h1 hp, h3 p hp⟩, h2⟩
  have s3 : ∑ n ∈ Ioc 0 L, (((D n).powersetCard 2).card : ℝ)
      = ∑ s ∈ B.powersetCard 2, ((L / ∏ p ∈ s, p : ℕ) : ℝ) := by
    simp only [hpow, Finset.card_filter]
    push_cast
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro s hs
    have hsB : s ⊆ B := (Finset.mem_powersetCard.mp hs).1
    rw [← count_dvd_all s (fun p hp => hB p (hsB hp)) L, Finset.card_filter]
    push_cast; rfl
  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, s1, s2, s3] at hsum
  exact hsum

theorem floor_ge (L p : ℕ) (hp : 0 < p) : (L : ℝ) / p - 1 ≤ ((L / p : ℕ) : ℝ) := by
  have h := Nat.div_add_mod L p
  have hm := Nat.mod_lt L hp
  have hp' : (0 : ℝ) < p := by exact_mod_cast hp
  rw [div_sub_one hp'.ne', div_le_iff₀ hp']
  have h2 : (L : ℝ) = p * ((L / p : ℕ) : ℝ) + ((L % p : ℕ) : ℝ) := by exact_mod_cast h.symm
  have h3 : ((L % p : ℕ) : ℝ) < p := by exact_mod_cast hm
  nlinarith

/-- The two-term bound in real form. -/
theorem two_term (B : Finset ℕ) (hB : ∀ p ∈ B, p.Prime) (L : ℕ) :
    (((Ioc 0 L).filter (fun n => ∀ p ∈ B, ¬ p ∣ n)).card : ℝ)
      ≤ L * (1 - ∑ p ∈ B.filter (fun p => p ≤ L), 1 / (p : ℝ)
          + ∑ s ∈ (B.powersetCard 2).filter (fun s => ∏ p ∈ s, p ≤ L), 1 / ((∏ p ∈ s, p : ℕ) : ℝ))
        + B.card := by
  have h := bonferroni_count B hB L
  have h1 : ∑ p ∈ B.filter (fun p => p ≤ L), ((L : ℝ) / p - 1) ≤ ∑ p ∈ B, ((L / p : ℕ) : ℝ) := by
    calc ∑ p ∈ B.filter (fun p => p ≤ L), ((L : ℝ) / p - 1)
        ≤ ∑ p ∈ B.filter (fun p => p ≤ L), ((L / p : ℕ) : ℝ) :=
          Finset.sum_le_sum (fun p hp => floor_ge L p (hB p (Finset.mem_filter.mp hp).1).pos)
      _ ≤ ∑ p ∈ B, ((L / p : ℕ) : ℝ) :=
          Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _) (fun _ _ _ => Nat.cast_nonneg _)
  have h2 : ∑ s ∈ B.powersetCard 2, ((L / ∏ p ∈ s, p : ℕ) : ℝ)
      ≤ ∑ s ∈ (B.powersetCard 2).filter (fun s => ∏ p ∈ s, p ≤ L), (L : ℝ) / ((∏ p ∈ s, p : ℕ) : ℝ) := by
    rw [← Finset.sum_filter_add_sum_filter_not (B.powersetCard 2) (fun s => ∏ p ∈ s, p ≤ L)]
    have hz : ∑ s ∈ (B.powersetCard 2).filter (fun s => ¬ ∏ p ∈ s, p ≤ L), ((L / ∏ p ∈ s, p : ℕ) : ℝ) = 0 := by
      apply Finset.sum_eq_zero
      intro s hs
      rw [Nat.div_eq_of_lt (by push_neg at hs; exact (Finset.mem_filter.mp hs).2 |> fun h => by omega)]
      simp
    rw [hz, add_zero]
    exact Finset.sum_le_sum (fun s _ => Nat.cast_div_le)
  have h3 : ((B.filter (fun p => p ≤ L)).card : ℝ) ≤ B.card := by
    exact_mod_cast Finset.card_filter_le _ _
  have e1 : ∑ p ∈ B.filter (fun p => p ≤ L), ((L : ℝ) / p - 1)
      = L * ∑ p ∈ B.filter (fun p => p ≤ L), 1 / (p : ℝ) - (B.filter (fun p => p ≤ L)).card := by
    rw [Finset.sum_sub_distrib, Finset.mul_sum, Finset.sum_const, nsmul_eq_mul, mul_one]
    congr 1
    apply Finset.sum_congr rfl
    intro p _
    ring
  have e2 : ∑ s ∈ (B.powersetCard 2).filter (fun s => ∏ p ∈ s, p ≤ L), (L : ℝ) / ((∏ p ∈ s, p : ℕ) : ℝ)
      = L * ∑ s ∈ (B.powersetCard 2).filter (fun s => ∏ p ∈ s, p ≤ L), 1 / ((∏ p ∈ s, p : ℕ) : ℝ) := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro s _
    ring
  rw [e1] at h1
  rw [e2] at h2
  nlinarith

/-- Summation by parts over blocks. -/
theorem abel_blocks (g s : ℕ → ℝ) : ∀ K : ℕ,
    ∑ k ∈ range (K + 1), g k * s k
      = g K * ∑ j ∈ range (K + 1), s j + ∑ k ∈ range K, (∑ j ∈ range (k + 1), s j) * (g k - g (k + 1))
  | 0 => by simp
  | K + 1 => by
      rw [Finset.sum_range_succ, abel_blocks g s K, Finset.sum_range_succ (fun k => (∑ j ∈ range (k + 1), s j) * (g k - g (k + 1))),
        Finset.sum_range_succ s (K + 1)]
      ring

/-- The partial summation with a step majorant: with `g` non-increasing and `g_K ≥ 0`, upper bounds
`U k` of the partial sums enter once at each point. -/
theorem abel_bound (g s U : ℕ → ℝ) (K : ℕ) (hgK : 0 ≤ g K) (hmono : ∀ k < K, g (k + 1) ≤ g k)
    (hU : ∀ k ≤ K, ∑ j ∈ range (k + 1), s j ≤ U k) :
    ∑ k ∈ range (K + 1), g k * s k ≤ g K * U K + ∑ k ∈ range K, U k * (g k - g (k + 1)) := by
  rw [abel_blocks g s K]
  have h1 : g K * ∑ j ∈ range (K + 1), s j ≤ g K * U K := mul_le_mul_of_nonneg_left (hU K le_rfl) hgK
  have h2 : ∑ k ∈ range K, (∑ j ∈ range (k + 1), s j) * (g k - g (k + 1))
      ≤ ∑ k ∈ range K, U k * (g k - g (k + 1)) := by
    apply Finset.sum_le_sum
    intro k hk
    have hk' := Finset.mem_range.mp hk
    exact mul_le_mul_of_nonneg_right (hU k (by omega)) (by linarith [hmono k hk'])
  linarith

/-- The majorant on a block: `G(p) ≤ g_k` on the block gives `Σ G(p)/p ≤ g_k Σ 1/p`. -/
theorem block_majorant (blk : Finset ℕ) (G : ℕ → ℝ) (gk : ℝ) (hG : ∀ p ∈ blk, G p ≤ gk) :
    ∑ p ∈ blk, G p / p ≤ gk * ∑ p ∈ blk, 1 / (p : ℝ) := by
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro p hp
  have h0 : (0:ℝ) ≤ 1 / (p:ℝ) := by positivity
  rw [div_eq_mul_one_div]
  nlinarith [mul_le_mul_of_nonneg_right (hG p hp) h0]

end LineS
