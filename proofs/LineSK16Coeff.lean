import LineSK11Gate

/-!
# Line S, K16: the coefficient forms of one period and of independent strikes (OS and DK)

The notation of K7 part 1: a law `a` on `0..L`, `T_k`, `U_k`; for DK, `b_j = P(X = j, Y = 1)` and
`D_k = Σ_(j ≤ k) (b_j - d a_j)`.

* One period further, in coefficients.  The window `L + P` has `A = d P` openings more at every start, so the
  law of the longer window is `a` moved up by `A`: `b_(j + A) = a_j`, `b_j = 0` for `j < A`.
  `period_Tk`: `T_k(b) = T_(k-A)(a) + A (1 - d) a_(k-A)` for `k ≥ A`, and `T_k(b) = U_0(a) = 0` for `k < A`.
  `period_OS`: OS at `L` gives OS at `L + P` (`a ≥ 0`, `d ≤ 1`).
  `period_Dk`: `D_k(L + P) = D_(k-A)(L)` (`0` below `A`); `period_DK`: DK is kept.
* Independent strikes, in coefficients.  `coeff_nonneg_of_tilt`: if
  `(1 - z)^m Σ c_k z^k = κ (1 - z)^m Σ e_k (θ + (1 - θ) z)^k` at every real `z`, with `e ≥ 0`, `κ ≥ 0`,
  `0 ≤ θ ≤ 1`, then every `c_i ≥ 0`.  The proof: the two sides agree as polynomials off `z = 1`, hence
  everywhere (an infinite set of agreement); the coefficients of `(θ + (1 - θ) X)^k` are `≥ 0`.
  `indep_OS`: OS of `a` gives OS of the thinned law `b` (`G_b(z) = G_a(θ + (1 - θ) z)`, share `d (1 - θ)`).
  `indep_DK`: DK of `(a, b)` gives DK of the thinned pair, from `indep_D`.
-/

open Finset Polynomial

namespace LineS

theorem Ico_sum_eq (g : ℕ → ℝ) (k N : ℕ) :
    ∑ j ∈ Ico k N, g j = ∑ j ∈ range N, if k ≤ j then g j else 0 := by
  rw [← Finset.sum_filter]
  congr 1
  ext j
  simp only [Finset.mem_Ico, Finset.mem_filter, Finset.mem_range]
  omega

/-- The sum against a law moved up by `A`. -/
theorem shift_sum (a b : ℕ → ℝ) (L P A : ℕ) (hAP : A ≤ P) (hsa : ∀ j, L < j → a j = 0)
    (hb : ∀ j, b (j + A) = a j) (hb0 : ∀ j < A, b j = 0) (G : ℕ → ℝ) :
    ∑ j ∈ range (L + P + 1), G j * b j = ∑ i ∈ range (L + 1), G (i + A) * a i := by
  have e1 : L + P + 1 = A + ((L + 1) + (P - A)) := by omega
  rw [e1, Finset.sum_range_add, Finset.sum_range_add]
  have z1 : ∑ j ∈ range A, G j * b j = 0 :=
    Finset.sum_eq_zero (fun j hj => by rw [hb0 j (Finset.mem_range.mp hj), mul_zero])
  have z2 : ∑ x ∈ range (P - A), G (A + (L + 1 + x)) * b (A + (L + 1 + x)) = 0 := by
    apply Finset.sum_eq_zero
    intro x _
    rw [add_comm A, hb, hsa _ (by omega), mul_zero]
  rw [z1, z2, zero_add, add_zero]
  apply Finset.sum_congr rfl
  intro i _
  rw [add_comm A i, hb]

theorem Tk_as_sum (a : ℕ → ℝ) (L : ℕ) (d : ℝ) (k : ℕ) :
    Tk a L d k = ∑ j ∈ range (L + 1),
      ((if k ≤ j then d * ((L : ℝ) - j) else 0) - (if k + 1 ≤ j then (1 - d) * j else 0)) * a j := by
  unfold Tk tailE
  rw [Ico_sum_eq, Ico_sum_eq, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro j _
  split_ifs <;> ring

/-- One period further, the coefficients of `T`. -/
theorem period_Tk (a b : ℕ → ℝ) (L P A : ℕ) (d : ℝ) (hAd : (A : ℝ) = d * P) (hAP : A ≤ P)
    (hsa : ∀ j, L < j → a j = 0) (hb : ∀ j, b (j + A) = a j) (hb0 : ∀ j < A, b j = 0)
    (hmean : Uk a L d 0 = 0) (k : ℕ) :
    Tk b (L + P) d k = if A ≤ k then Tk a L d (k - A) + A * (1 - d) * a (k - A) else 0 := by
  rw [Tk_as_sum, shift_sum a b L P A hAP hsa hb hb0]
  split_ifs with hk
  · rw [Tk_as_sum]
    have ha : A * (1 - d) * a (k - A) = ∑ i ∈ range (L + 1), (if i = k - A then A * (1 - d) else 0) * a i := by
      simp only [ite_mul, zero_mul]
      rw [Finset.sum_ite_eq']
      split_ifs with h
      · rfl
      · rw [hsa (k - A) (by simp at h; omega), mul_zero]
    rw [ha, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i _
    rw [← add_mul]
    congr 1
    push_cast
    split_ifs <;> first | (exfalso; omega) | ring1 | linear_combination (-1 : ℝ) * hAd
  · -- below `A`: the mean
    have hU : Uk a L d 0 = ∑ i ∈ range (L + 1), ((L : ℝ) * d - i) * a i := by
      unfold Uk tailP tailE
      rw [Ico_sum_eq, Ico_sum_eq, Finset.mul_sum, ← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl
      intro i _
      split_ifs <;> first | (exfalso; omega) | ring1 | (obtain rfl : i = 0 := (by omega); simp)
    refine (Finset.sum_congr rfl ?_).trans (hU.symm.trans hmean)
    intro i _
    rw [if_pos (by omega), if_pos (by omega)]
    push_cast
    linear_combination (-(a i)) * hAd

/-- OS one period further, in coefficients. -/
theorem period_OS (a b : ℕ → ℝ) (L P A : ℕ) (d : ℝ) (hAd : (A : ℝ) = d * P) (hAP : A ≤ P) (hd1 : d ≤ 1)
    (ha0 : ∀ j, 0 ≤ a j) (hsa : ∀ j, L < j → a j = 0) (hb : ∀ j, b (j + A) = a j)
    (hb0 : ∀ j < A, b j = 0) (hmean : Uk a L d 0 = 0) (hOS : ∀ k, 0 ≤ Tk a L d k) (k : ℕ) :
    0 ≤ Tk b (L + P) d k := by
  rw [period_Tk a b L P A d hAd hAP hsa hb hb0 hmean k]
  split_ifs
  · have := hOS (k - A)
    have : 0 ≤ (A : ℝ) * (1 - d) * a (k - A) :=
      mul_nonneg (mul_nonneg (Nat.cast_nonneg A) (by linarith)) (ha0 _)
    linarith
  · exact le_rfl

/-- `D_k = Σ_(j ≤ k) (b_j - d a_j)`. -/
noncomputable def Dk (a b : ℕ → ℝ) (d : ℝ) (k : ℕ) : ℝ := ∑ j ∈ range (k + 1), (b j - d * a j)

/-- One period further, the coefficients of `D`. -/
theorem period_Dk (a b a' b' : ℕ → ℝ) (A : ℕ) (d : ℝ) (ha : ∀ j, a' (j + A) = a j) (hb : ∀ j, b' (j + A) = b j)
    (ha0 : ∀ j < A, a' j = 0) (hb0 : ∀ j < A, b' j = 0) (k : ℕ) :
    Dk a' b' d k = if A ≤ k then Dk a b d (k - A) else 0 := by
  unfold Dk
  split_ifs with hk
  · rw [show k + 1 = A + (k - A + 1) by omega, Finset.sum_range_add]
    rw [Finset.sum_eq_zero (fun j hj => by
      rw [ha0 j (Finset.mem_range.mp hj), hb0 j (Finset.mem_range.mp hj)]; ring), zero_add]
    apply Finset.sum_congr rfl
    intro i _
    rw [add_comm A i, ha, hb]
  · apply Finset.sum_eq_zero
    intro j hj
    rw [ha0 j (by simp at hj; omega), hb0 j (by simp at hj; omega)]
    ring

theorem period_DK (a b a' b' : ℕ → ℝ) (A : ℕ) (d : ℝ) (ha : ∀ j, a' (j + A) = a j) (hb : ∀ j, b' (j + A) = b j)
    (ha0 : ∀ j < A, a' j = 0) (hb0 : ∀ j < A, b' j = 0) (hDK : ∀ k, 0 ≤ Dk a b d k) (k : ℕ) :
    0 ≤ Dk a' b' d k := by
  rw [period_Dk a b a' b' A d ha hb ha0 hb0 k]
  split_ifs
  · exact hDK _
  · exact le_rfl

/-! ## Independent strikes: the identity theorem for polynomials -/

/-- A polynomial with every coefficient `≥ 0`. -/
def NonnegCoeff (p : ℝ[X]) : Prop := ∀ n, 0 ≤ p.coeff n

theorem nonnegCoeff_C (a : ℝ) (ha : 0 ≤ a) : NonnegCoeff (C a) := by
  intro n; rw [coeff_C]; split_ifs <;> simp [ha]

theorem nonnegCoeff_X : NonnegCoeff (Polynomial.X : ℝ[X]) := by
  intro n; rw [coeff_X]; split_ifs <;> norm_num

theorem nonnegCoeff_add (p q : ℝ[X]) (hp : NonnegCoeff p) (hq : NonnegCoeff q) : NonnegCoeff (p + q) := by
  intro n; rw [coeff_add]; exact add_nonneg (hp n) (hq n)

theorem nonnegCoeff_mul (p q : ℝ[X]) (hp : NonnegCoeff p) (hq : NonnegCoeff q) : NonnegCoeff (p * q) := by
  intro n; rw [coeff_mul]; exact Finset.sum_nonneg (fun x _ => mul_nonneg (hp _) (hq _))

theorem nonnegCoeff_pow (p : ℝ[X]) (hp : NonnegCoeff p) : ∀ k : ℕ, NonnegCoeff (p ^ k)
  | 0 => by rw [pow_zero]; exact nonnegCoeff_C 1 (by norm_num)
  | k + 1 => by rw [pow_succ]; exact nonnegCoeff_mul _ _ (nonnegCoeff_pow p hp k) hp

theorem nonnegCoeff_sum (s : Finset ℕ) (F : ℕ → ℝ[X]) (h : ∀ k ∈ s, NonnegCoeff (F k)) :
    NonnegCoeff (∑ k ∈ s, F k) := by
  intro n; rw [finset_sum_coeff]; exact Finset.sum_nonneg (fun k hk => h k hk n)

/-- The coefficient form of a tilted identity. -/
theorem coeff_nonneg_of_tilt (c e : ℕ → ℝ) (L m : ℕ) (θ κ : ℝ) (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1) (hκ : 0 ≤ κ)
    (he : ∀ k ≤ L, 0 ≤ e k)
    (h : ∀ z : ℝ, (1 - z) ^ m * ∑ k ∈ range (L + 1), c k * z ^ k
      = κ * ((1 - z) ^ m * ∑ k ∈ range (L + 1), e k * (θ + (1 - θ) * z) ^ k)) :
    ∀ i ≤ L, 0 ≤ c i := by
  set p : ℝ[X] := ∑ k ∈ range (L + 1), C (c k) * Polynomial.X ^ k with hp
  set q : ℝ[X] := C κ * ∑ k ∈ range (L + 1), C (e k) * (C θ + C (1 - θ) * Polynomial.X) ^ k with hq
  have hpe : ∀ z, p.eval z = ∑ k ∈ range (L + 1), c k * z ^ k := by
    intro z; simp [hp, eval_finset_sum]
  have hqe : ∀ z, q.eval z = κ * ∑ k ∈ range (L + 1), e k * (θ + (1 - θ) * z) ^ k := by
    intro z; simp [hq, eval_finset_sum]
  have hpq : p = q := by
    apply Polynomial.eq_of_infinite_eval_eq
    apply Set.Infinite.mono (s := {1}ᶜ)
    · intro z hz
      simp only [Set.mem_compl_iff, Set.mem_singleton_iff] at hz
      show p.eval z = q.eval z
      have h1 : (1 - z) ^ m ≠ 0 := pow_ne_zero _ (sub_ne_zero.mpr (Ne.symm hz))
      rw [hpe, hqe]
      apply mul_left_cancel₀ h1
      rw [h z]
      ring
    · exact (Set.finite_singleton (1 : ℝ)).infinite_compl
  intro i hi
  have hci : p.coeff i = c i := by
    rw [hp, finset_sum_coeff]
    simp only [coeff_C_mul_X_pow]
    rw [Finset.sum_ite_eq]
    rw [if_pos (Finset.mem_range.mpr (by omega))]
  rw [← hci, hpq]
  apply nonnegCoeff_mul _ _ (nonnegCoeff_C κ hκ)
  apply nonnegCoeff_sum
  intro k hk
  apply nonnegCoeff_mul _ _ (nonnegCoeff_C _ (he k (by simp at hk; omega)))
  apply nonnegCoeff_pow
  exact nonnegCoeff_add _ _ (nonnegCoeff_C θ hθ0)
    (nonnegCoeff_mul _ _ (nonnegCoeff_C _ (by linarith)) nonnegCoeff_X)

/-- OS under independent strikes, in coefficients. -/
theorem indep_OS (a b : ℕ → ℝ) (L : ℕ) (d θ : ℝ) (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1)
    (hsa : a (L + 1) = 0) (hsb : b (L + 1) = 0)
    (hmean : Uk a L d 0 = 0) (hG : ∀ z, Gf b L z = Gf a L (θ + (1 - θ) * z))
    (hOS : ∀ k, 0 ≤ Tk a L d k) (k : ℕ) :
    0 ≤ Tk b L (d * (1 - θ)) k := by
  obtain ⟨hmb, hid⟩ := indep_T a b L d θ hsa hsb hmean hG
  rcases Nat.eq_zero_or_pos k with rfl | hk
  · rw [I1 b L _ 0 (Nat.zero_le _), hmb]; simp
  rcases Nat.lt_or_ge L k with hkL | hkL
  · rw [Tk_eq_zero_of_lt b L _ k hkL]
  obtain ⟨i, rfl⟩ : ∃ i, k = i + 1 := ⟨k - 1, by omega⟩
  exact coeff_nonneg_of_tilt (fun k => Tk b L (d * (1 - θ)) (k + 1)) (fun k => Tk a L d (k + 1)) L 1 θ
    ((1 - θ) ^ 2) hθ0 hθ1 (sq_nonneg _) (fun k _ => hOS (k + 1))
    (fun z => by simpa using hid z) i (by omega)

/-- DK under independent strikes, in coefficients. -/
theorem indep_DK (a b a' b' : ℕ → ℝ) (L : ℕ) (d θ : ℝ) (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1)
    (hDa : ∑ j ∈ range (L + 1), (b j - d * a j) = 0)
    (hDb : ∑ j ∈ range (L + 1), (b' j - d * (1 - θ) * a' j) = 0)
    (h1 : ∀ z, ∑ k ∈ range (L + 1), a' k * z ^ k = ∑ k ∈ range (L + 1), a k * (θ + (1 - θ) * z) ^ k)
    (h2 : ∀ z, ∑ k ∈ range (L + 1), ((a' k - b' k) * z ^ k + b' k * z ^ (k + 1))
      = ∑ k ∈ range (L + 1), ((a k - b k) * (θ + (1 - θ) * z) ^ k + b k * (θ + (1 - θ) * z) ^ (k + 1)))
    (hDK : ∀ k ≤ L, 0 ≤ Dk a b d k) :
    ∀ k ≤ L, 0 ≤ Dk a' b' (d * (1 - θ)) k := by
  intro k hk
  have := coeff_nonneg_of_tilt (fun k => Dk a' b' (d * (1 - θ)) k) (fun k => Dk a b d k) L 2 θ ((1 - θ) ^ 2)
    hθ0 hθ1 (sq_nonneg _) hDK (fun z => by
      have := indep_D a b a' b' L d θ hDa hDb h1 h2 z
      unfold Dk
      simp only [mul_assoc] at this ⊢
      linear_combination this) k hk
  exact this

end LineS
