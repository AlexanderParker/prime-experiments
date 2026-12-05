import LineSK15Classes

/-!
# Line S, K23: the closed form of `Delta_2`; the step of `rho`

## `Delta_2`

One tooth, the row 2 alone on the window `0 .. L - 1`: at the phase 0 the open columns are the odd ones
(`X = ⌊L/2⌋`), at the phase 1 the even ones (`X = ⌊(L + 1)/2⌋`).  With `1 - d_2 + d_2 z = (1 + z)/2`:

  `Delta_2(L) = (1 - d_2 + d_2 z) E z^(X_L) - E z^(X_(L+1)) = (1 - z)^2/4 · z^((L-1)/2)` for `L` odd, `0` for
  `L` even (`delta_two`).

At the tilt of the chain, `z_2 = 1 - d_q/d_2 = 1 - 2 d_q`, this is `d_q^2 z_2^((L-1)/2)` (`delta_two_tilt`).

## The step of `rho`

`Phi(L, ps)` counts `1 ≤ n ≤ L` with no factor in `ps`.  Adding a prime row `r` not in `ps`:
`Phi(L, r :: ps) = Phi(L, ps) - Phi(⌊L/r⌋, ps)` (`Phi_step`: the multiples of `r` with no factor in `ps` are
`r m`, `m ≤ L/r` with no factor in `ps`).  With `rho(L, ps) = Phi(L, ps) / (L ∏ (1 - 1/p))` and the band
factor `beta_r = r Phi(⌊L/r⌋, ps) / Phi(L, ps)`:

  `rho(L, r :: ps) = rho(L, ps) (1 - beta_r / r) / (1 - 1/r)` (`rho_step`).

Prior art: Legendre's recursion for `Phi`.
-/

open Finset

namespace LineS

/-! ## Delta_2 -/

theorem tooth2_hit (f : ℕ) (x : ℤ) : (toothRow 2).hit f x = decide ((2:ℤ) ∣ (f:ℤ) + x) := rfl

theorem X2_eq (f : ℕ) : ∀ L : ℕ, X [toothRow 2] [f] (Finset.Ico (0 : ℤ) (L : ℤ)) = (L + f % 2) / 2
  | 0 => by
      simp [X, openSet]
  | L + 1 => by
      have ih := X2_eq f L
      rw [Ico_zero_succ]
      unfold X openSet at ih ⊢
      rw [Finset.filter_insert]
      have hopn : opn [toothRow 2] [f] (L : ℤ) = !decide ((2:ℤ) ∣ (f:ℤ) + L) := by
        simp [opn, toothRow]
      by_cases h : (2:ℤ) ∣ (f:ℤ) + L
      · rw [if_neg (by rw [hopn]; simp [h]), ih]
        omega
      · rw [if_pos (by rw [hopn]; simp [h]), Finset.card_insert_of_notMem, ih]
        · omega
        · intro hm
          have := (Finset.mem_filter.mp hm).1
          simp at this

theorem X2_zero (L : ℕ) : X [toothRow 2] [0] (Finset.Ico (0 : ℤ) (L : ℤ)) = L / 2 := by
  rw [X2_eq]; omega

theorem X2_one (L : ℕ) : X [toothRow 2] [1] (Finset.Ico (0 : ℤ) (L : ℤ)) = (L + 1) / 2 :=
  X2_eq 1 L

theorem Ex_row2 (F : List ℕ → ℝ) : Ex [toothRow 2] F = (F [0] + F [1]) / 2 := by
  simp [Ex, toothRow, Finset.sum_range_succ]

/-- The closed form of `Delta_2`. -/
theorem delta_two (L : ℕ) (z : ℝ) :
    (1 - 1 / 2 + 1 / 2 * z) * Ex [toothRow 2] (fun l => z ^ (X [toothRow 2] l (Finset.Ico (0 : ℤ) (L : ℤ))))
      - Ex [toothRow 2] (fun l => z ^ (X [toothRow 2] l (Finset.Ico (0 : ℤ) ((L + 1 : ℕ) : ℤ))))
      = if L % 2 = 1 then (1 - z) ^ 2 / 4 * z ^ (L / 2) else 0 := by
  rw [Ex_row2, Ex_row2]
  simp only [X2_zero, X2_one]
  obtain ⟨m, rfl | rfl⟩ := Nat.even_or_odd' L
  · rw [if_neg (by omega), show 2 * m / 2 = m by omega, show (2 * m + 1) / 2 = m by omega,
      show (2 * m + 1 + 1) / 2 = m + 1 by omega]
    ring
  · rw [if_pos (by omega), show (2 * m + 1) / 2 = m by omega, show (2 * m + 1 + 1) / 2 = m + 1 by omega,
      show (2 * m + 1 + 1 + 1) / 2 = m + 1 by omega]
    ring

/-- At the tilt `z_2 = 1 - 2 d_q`: `Delta_2(L) = d_q^2 z_2^((L-1)/2)` for `L` odd, `0` for `L` even. -/
theorem delta_two_tilt (L : ℕ) (dq : ℝ) :
    (1 - dq) * Ex [toothRow 2] (fun l => (1 - 2 * dq) ^ (X [toothRow 2] l (Finset.Ico (0 : ℤ) (L : ℤ))))
      - Ex [toothRow 2] (fun l => (1 - 2 * dq) ^ (X [toothRow 2] l (Finset.Ico (0 : ℤ) ((L + 1 : ℕ) : ℤ))))
      = if L % 2 = 1 then dq ^ 2 * (1 - 2 * dq) ^ (L / 2) else 0 := by
  have h := delta_two L (1 - 2 * dq)
  rw [show (1 - 1 / 2 + 1 / 2 * (1 - 2 * dq) : ℝ) = 1 - dq by ring] at h
  rw [h]
  split_ifs
  · ring
  · rfl

/-! ## The step of rho -/

/-- `Phi(L, ps)`: the `1 ≤ n ≤ L` with no factor in `ps`. -/
def Phi (L : ℕ) (ps : List ℕ) : ℕ := ((Finset.Icc 1 L).filter (fun n => ∀ p ∈ ps, ¬ p ∣ n)).card

theorem Phi_step (ps : List ℕ) (r : ℕ) (hr : r.Prime) (hps : ∀ p ∈ ps, p.Prime ∧ p ≠ r) (L : ℕ) :
    Phi L (r :: ps) + Phi (L / r) ps = Phi L ps := by
  unfold Phi
  set A := (Finset.Icc 1 L).filter (fun n => ∀ p ∈ ps, ¬ p ∣ n) with hA
  have h1 : (Finset.Icc 1 L).filter (fun n => ∀ p ∈ r :: ps, ¬ p ∣ n) = A.filter (fun n => ¬ r ∣ n) := by
    ext n
    simp only [hA, Finset.mem_filter, List.mem_cons, forall_eq_or_imp]
    tauto
  have h2 : Finset.image (fun m => r * m) ((Finset.Icc 1 (L / r)).filter (fun n => ∀ p ∈ ps, ¬ p ∣ n))
      = A.filter (fun n => r ∣ n) := by
    ext n
    simp only [Finset.mem_image, hA, Finset.mem_filter, Finset.mem_Icc]
    constructor
    · rintro ⟨m, ⟨⟨hm1, hm2⟩, hmp⟩, rfl⟩
      refine ⟨⟨⟨?_, ?_⟩, ?_⟩, dvd_mul_right r m⟩
      · exact Nat.one_le_iff_ne_zero.mpr (Nat.mul_ne_zero hr.ne_zero (by omega))
      · exact (Nat.le_div_iff_mul_le hr.pos).mp hm2 |> fun h => by linarith [mul_comm m r]
      · intro p hp hpd
        have hpr := (hps p hp).1
        rcases (Nat.Prime.dvd_mul hpr).mp hpd with h | h
        · exact (hps p hp).2 ((Nat.prime_dvd_prime_iff_eq hpr hr).mp h)
        · exact hmp p hp h
    · rintro ⟨⟨⟨hn1, hn2⟩, hnp⟩, ⟨m, rfl⟩⟩
      refine ⟨m, ⟨⟨?_, ?_⟩, ?_⟩, rfl⟩
      · rcases Nat.eq_zero_or_pos m with h | h
        · subst h; simp at hn1
        · exact h
      · rw [Nat.le_div_iff_mul_le hr.pos]; linarith [mul_comm m r]
      · intro p hp hpd
        exact hnp p hp (dvd_mul_of_dvd_right hpd r)
  have hinj : Function.Injective (fun m : ℕ => r * m) := fun a b h => Nat.eq_of_mul_eq_mul_left hr.pos h
  rw [h1, ← Finset.card_image_of_injective ((Finset.Icc 1 (L / r)).filter (fun n => ∀ p ∈ ps, ¬ p ∣ n)) hinj,
    h2]
  have := Finset.card_filter_add_card_filter_not (s := A) (fun n => r ∣ n)
  omega

noncomputable def dOne (ps : List ℕ) : ℝ := (ps.map (fun p : ℕ => 1 - 1 / (p : ℝ))).prod

noncomputable def rho (L : ℕ) (ps : List ℕ) : ℝ := (Phi L ps : ℝ) / (L * dOne ps)

/-- The step of `rho` is the band factor. -/
theorem rho_step (ps : List ℕ) (r : ℕ) (hr : r.Prime) (hps : ∀ p ∈ ps, p.Prime ∧ p ≠ r) (L : ℕ)
    (hL : 0 < L) (hd : dOne ps ≠ 0) (hPhi : Phi L ps ≠ 0) :
    rho L (r :: ps) = rho L ps * (1 - (r * (Phi (L / r) ps : ℝ) / Phi L ps) / r) / (1 - 1 / r) := by
  have hstep := Phi_step ps r hr hps L
  have hr2 : (2:ℝ) ≤ r := by exact_mod_cast hr.two_le
  have hr0 : (r:ℝ) ≠ 0 := by positivity
  have hr1 : (1 - 1 / (r:ℝ)) ≠ 0 := by
    have : 1 / (r:ℝ) ≤ 1 / 2 := by
      rw [div_le_div_iff₀ (by positivity) (by norm_num)]; linarith
    intro h; linarith
  have hL0 : (L:ℝ) ≠ 0 := by exact_mod_cast hL.ne'
  have hP0 : (Phi L ps : ℝ) ≠ 0 := by exact_mod_cast hPhi
  have hcast : (Phi L (r :: ps) : ℝ) = Phi L ps - Phi (L / r) ps := by
    have : (Phi L (r :: ps) : ℝ) + Phi (L / r) ps = Phi L ps := by exact_mod_cast hstep
    linarith
  unfold rho dOne
  rw [List.map_cons, List.prod_cons, hcast]
  unfold dOne at hd
  field_simp

end LineS
