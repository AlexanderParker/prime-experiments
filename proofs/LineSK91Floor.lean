import LineSK90Base

/-!
# Line S, K91: the located part at one base; the order form and the floor primes

`winRow n j`: some prime `p < F_j^2` divides a level-`j` leg of the base `n`. `locFree n`: `winRow n j` at unboundedly
many levels `j ≥ 1` (the located statement).

* N1. `window_order`: with `u + 1/u = X` over the algebraic closure of `ZMod q`, `q` is a window row at level `k` iff
  `orderOf u` is `2 * 3^(k+1)` or `3^(k+1)` and `q < F_k^2` (from `order_law_N`, `order_law_N'`, K58).
* N3. Floor primes `q = 6 * 3^j + ε`: `floor_cap` (rows only at levels `k ≤ j`); `floor_side` (a row forces
  `36n^2 - 4`-type discriminant `X^2 - 4` to be a square mod `q` exactly when `ε = 1`, from `gate_character`, K61);
  `floor_window` (`q < F_k^2` iff `j ≤ 2k + 1`).
* N4. `cert_row_win`, `cert_loc`: `certFree n` gives `locFree n`.
* Record. `finite_rows_pos`: the base of `finite_rows` can be taken `≥ 1`.
-/

namespace LineS

def winRow (n : ℤ) (j : ℕ) : Prop :=
  ∃ p : ℕ, p.Prime ∧ (p : ℤ) < (6 * 3 ^ j - 1) ^ 2 ∧ ((p : ℤ) ∣ Tc^[j] (6 * n) - 1 ∨ (p : ℤ) ∣ Tc^[j] (6 * n) + 1)

def locFree (n : ℤ) : Prop := ∀ J : ℕ, ∃ j : ℕ, J ≤ j ∧ 1 ≤ j ∧ winRow n j

theorem window_order (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) (X : ℤ) (u : AlgebraicClosure (ZMod q))
    (hu : u ≠ 0) (hX : u + u⁻¹ = (X : AlgebraicClosure (ZMod q))) (k : ℕ) :
    (((q : ℤ) ∣ Tc^[k] X - 1 ∨ (q : ℤ) ∣ Tc^[k] X + 1) ∧ (q : ℤ) < (6 * 3 ^ k - 1) ^ 2) ↔
      ((orderOf u = 2 * 3 ^ (k + 1) ∨ orderOf u = 3 ^ (k + 1)) ∧ (q : ℤ) < (6 * 3 ^ k - 1) ^ 2) := by
  rw [order_law_N q h5 X u hu hX k, order_law_N' q h5 X u hu hX k]

theorem floor_cap (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) {j : ℕ} {ε : ℤ} (hε : ε = 1 ∨ ε = -1)
    (hq : (q : ℤ) = 6 * 3 ^ j + ε) (X : ℤ) (k : ℕ)
    (h : (q : ℤ) ∣ Tc^[k] X - 1 ∨ (q : ℤ) ∣ Tc^[k] X + 1) : k ≤ j := by
  have hg := gate_depth q h5 X k h
  have h3 : (3 : ℤ) ∣ (3 : ℤ) ^ (k + 1) := dvd_pow_self 3 (Nat.succ_ne_zero k)
  have key : (3 : ℤ) ^ (k + 1) ∣ 2 * 3 ^ (j + 1) → k ≤ j := by
    intro hd
    have h1 : (3 : ℤ) ^ (k + 1) ∣ 3 ^ (j + 1) :=
      (IsCoprime.pow_left ⟨1, -1, by norm_num⟩ : IsCoprime ((3 : ℤ) ^ (k + 1)) 2).dvd_of_dvd_mul_left hd
    have h2 : (3 ^ (k + 1) : ℕ) ∣ 3 ^ (j + 1) := by exact_mod_cast h1
    have := (Nat.pow_dvd_pow_iff_le_right (by norm_num : 1 < 3)).mp h2
    omega
  have e : (2 : ℤ) * 3 ^ (j + 1) = 6 * 3 ^ j := by rw [pow_succ]; ring
  rcases hε with rfl | rfl <;> rcases hg with hg | hg
  · exact key (by rw [e, show (6 : ℤ) * 3 ^ j = q - 1 by rw [hq]; ring]; exact hg)
  · exfalso
    have := h3.trans hg
    rw [hq] at this
    omega
  · exfalso
    have := h3.trans hg
    rw [hq] at this
    omega
  · exact key (by rw [e, show (6 : ℤ) * 3 ^ j = q + 1 by rw [hq]; ring]; exact hg)

theorem floor_side (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) {j : ℕ} {ε : ℤ} (hε : ε = 1 ∨ ε = -1)
    (hq : (q : ℤ) = 6 * 3 ^ j + ε) (X : ℤ) (k : ℕ)
    (h : (q : ℤ) ∣ Tc^[k] X - 1 ∨ (q : ℤ) ∣ Tc^[k] X + 1) (h4 : ¬ (q : ℤ) ∣ X ^ 2 - 4) :
    IsSquare (((X ^ 2 - 4 : ℤ) : ZMod q)) ↔ ε = 1 := by
  obtain ⟨u, hu, hX⟩ := root_exists q h5 X
  rw [gate_character q h5 X u hu hX k h h4]
  have hP : (0 : ℤ) < 3 ^ j := by positivity
  rcases hε with rfl | rfl
  · simp only [iff_true]
    omega
  · constructor
    · intro h; omega
    · intro h; norm_num at h

theorem floor_window (j k : ℕ) {ε : ℤ} (hε : ε = 1 ∨ ε = -1) :
    6 * 3 ^ j + ε < (6 * 3 ^ k - 1) ^ 2 ↔ j ≤ 2 * k + 1 := by
  have ha : (1 : ℤ) ≤ 3 ^ k := by
    have : (0 : ℤ) < 3 ^ k := by positivity
    omega
  have hε' : -1 ≤ ε ∧ ε ≤ 1 := by rcases hε with rfl | rfl <;> norm_num
  constructor
  · intro h
    by_contra hc
    obtain ⟨d, rfl⟩ : ∃ d, j = 2 * k + 2 + d := ⟨j - (2 * k + 2), by omega⟩
    have hd : (1 : ℤ) ≤ 3 ^ d := by
      have : (0 : ℤ) < 3 ^ d := by positivity
      omega
    have e : (3 : ℤ) ^ (2 * k + 2 + d) = 9 * (3 ^ k) ^ 2 * 3 ^ d := by
      rw [pow_add, pow_add, pow_mul']; ring
    rw [e] at h
    have h2 : 9 * (3 ^ k) ^ 2 ≤ 9 * (3 ^ k) ^ 2 * (3 : ℤ) ^ d := by nlinarith
    nlinarith
  · intro h
    obtain ⟨d, hd⟩ : ∃ d, 2 * k + 1 = j + d := ⟨2 * k + 1 - j, by omega⟩
    have hd1 : (1 : ℤ) ≤ 3 ^ d := by
      have : (0 : ℤ) < 3 ^ d := by positivity
      omega
    have e : (3 : ℤ) ^ j * 3 ^ d = 3 * (3 ^ k) ^ 2 := by
      rw [← pow_add, ← hd, pow_succ, pow_mul']; ring
    have hb : (3 : ℤ) ^ j ≤ 3 * (3 ^ k) ^ 2 := by
      have : (0 : ℤ) < 3 ^ j := by positivity
      nlinarith
    nlinarith

theorem cert_row_win {n : ℤ} {j : ℕ} (h : certRow n j) : winRow n j := by
  obtain ⟨y, hy, s1, -, h1, -⟩ := h
  have hp := regime_prime h1 (member_gt hy).1 s1
  refine ⟨(1 - 6 * y).natAbs, Int.prime_iff_natAbs_prime.mp hp, ?_, ?_⟩
  · rw [Int.natCast_natAbs]; exact s1
  · exact h1.imp (fun d => Int.natAbs_dvd.mpr d) (fun d => Int.natAbs_dvd.mpr d)

theorem cert_loc {n : ℤ} (h : certFree n) : locFree n := by
  intro J
  obtain ⟨k, hk, hk1, hc⟩ := h J
  exact ⟨k, hk, hk1, cert_row_win hc⟩

theorem finite_rows_pos (L : List (ℕ × ℤ)) (hnd : (L.map Prod.snd).Nodup) (h : ∀ c ∈ L, twinCol c.1 c.2) :
    ∃ n : ℤ, 1 ≤ n ∧ ∀ c ∈ L, certRow n c.1 := by
  obtain ⟨n, hn⟩ := rows_crt L hnd (fun c hc => by
    have hc' := h c hc
    unfold twinCol at hc'
    obtain ⟨-, h3, -, -, p1, -⟩ := hc'
    exact ⟨p1, h3⟩)
  have hD : (L.map (fun c : ℕ × ℤ => 1 - 6 * c.2)).prod ≠ 0 := by
    apply List.prod_ne_zero
    intro h0
    obtain ⟨c, -, he⟩ := List.mem_map.mp h0
    omega
  generalize hDdef : (L.map (fun c : ℕ × ℤ => 1 - 6 * c.2)).prod = D at hD
  have hD2 : 1 ≤ D ^ 2 := by
    have : 0 < D ^ 2 := lt_of_le_of_ne (sq_nonneg D) (Ne.symm (pow_ne_zero 2 hD))
    omega
  refine ⟨n + D ^ 2 * (|n| + 1), ?_, fun c hc => ?_⟩
  · have h1 : |n| + 1 ≤ D ^ 2 * (|n| + 1) := by nlinarith [abs_nonneg n]
    linarith [neg_abs_le n]
  · have hc' := h c hc
    unfold twinCol at hc'
    obtain ⟨hy0, h3, b1, b2, -, p2⟩ := hc'
    have hdiv : (1 - 6 * c.2) ∣ (n + D ^ 2 * (|n| + 1)) - n := by
      rw [show (n + D ^ 2 * (|n| + 1)) - n = D * (D * (|n| + 1)) by ring]
      apply dvd_mul_of_dvd_left
      rw [← hDdef]
      exact List.dvd_prod (List.mem_map.mpr ⟨c, hc, rfl⟩)
    have t := (row_class hdiv c.1 (-1)).mpr (by rw [sub_neg_eq_add]; exact hn c hc)
    rw [sub_neg_eq_add] at t
    obtain ⟨n', hn'⟩ := deep_member p2 h3
    exact ⟨c.2, hy0, b1, b2, Or.inr t, n', Or.inr hn'⟩

end LineS
