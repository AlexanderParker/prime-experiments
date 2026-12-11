import LineSK72Mirror

/-!
# Line S, K73: the self-class progression `n' = m + 2(9m^2 - 1) t` and the tower on it

* `tower_self`: `x^2 - 4 ∣ T^k(x) - x` (since `T(x) - x = x (x^2 - 4)`).
* `dickson_self`: `x^2 - 4 ∣ V_j(x) - x` for odd `j` and `x^2 - 4 ∣ V_j(x) - 2` for even `j`.
* `tower_class`: `T^k(6m) = 6 (m + 2(9m^2 - 1) t)` for some `t`: the tower map `m_k = T^k(6m)/6` lies on the
  self-class progression of `m`. `tower_t_one`: the first tower point is `t = 2m`.
* `self_parity`: for `m` odd every point of the progression is odd (its `r'` is odd: no 2-part).
* `jac_shift`, `jac_two_shift`: the Jacobi symbol of `a` is constant on odd classes mod `4|a|`; adding `4` mod `8`
  flips `(2 | ·)`.
* `self_odd_block`: for `m` even and `t` odd, no gear of `n'` with `r'` even holds `6m`: `R = 6m + 2` is a non-square at
  `q' = 6n' + ε` because `q' ≡ q + 4 (mod 8)` and `q' ≡ q (mod 4A)`, `q = 6m + ε`.
* `self_even_step`: for `m` even and `t` even, `(2A | q') = 1` and `(2B | q') = ε`: the first square-root step holds.
-/

namespace LineS

theorem tower_self (x : ℤ) (k : ℕ) : x ^ 2 - 4 ∣ Tc^[k] x - x := by
  induction k with
  | zero => simp
  | succ k ih =>
    obtain ⟨c, hc⟩ := ih
    rw [Function.iterate_succ_apply']
    set y := Tc^[k] x with hy
    have hyx : y = x + (x ^ 2 - 4) * c := by linear_combination hc
    refine ⟨y * (2 * x * c + (x ^ 2 - 4) * c ^ 2 + 1) + c, ?_⟩
    unfold Tc
    rw [hyx]; ring

theorem dickson_self (x : ℤ) (j : ℕ) :
    x ^ 2 - 4 ∣ lucV x (2 * j) - 2 ∧ x ^ 2 - 4 ∣ lucV x (2 * j + 1) - x := by
  induction j with
  | zero => simp [lucV]
  | succ j ih =>
    obtain ⟨⟨c, hc⟩, ⟨d, hd⟩⟩ := ih
    have e2 : lucV x (2 * (j + 1)) = x * lucV x (2 * j + 1) - lucV x (2 * j) := by
      rw [show 2 * (j + 1) = (2 * j) + 2 by ring, lucV]
    have e3 : lucV x (2 * (j + 1) + 1) = x * lucV x (2 * (j + 1)) - lucV x (2 * j + 1) := by
      rw [show 2 * (j + 1) + 1 = (2 * j + 1) + 2 by ring, lucV]
      congr 2
    refine ⟨⟨x * d - c + 1, ?_⟩, ⟨x * (x * d - c + 1) - d, ?_⟩⟩
    · rw [e2]; linear_combination x * hd - hc
    · rw [e3, e2]; linear_combination (x * x - 1) * hd - x * hc

theorem tower_class (m : ℤ) (k : ℕ) : ∃ t : ℤ, Tc^[k] (6 * m) = 6 * (m + 2 * (9 * m ^ 2 - 1) * t) := by
  obtain ⟨c, hc⟩ := tower_self (6 * m) k
  have h3 : (3 : ℤ) ∣ Tc^[k] (6 * m) := by
    clear hc
    induction k with
    | zero => exact ⟨2 * m, by simp; ring⟩
    | succ k ih =>
      rw [Function.iterate_succ_apply']
      obtain ⟨w, hw⟩ := ih
      exact ⟨9 * w ^ 3 - 3 * w, by rw [hw]; unfold Tc; ring⟩
  obtain ⟨w, hw⟩ := h3
  have hc3 : (3 : ℤ) ∣ c := by
    have e : 3 * w - 6 * m = (36 * m ^ 2 - 4) * c := by rw [← hw]; linear_combination hc
    have e' : 3 * (w - 2 * m - 12 * (m ^ 2 * c)) = -4 * c := by linear_combination e
    generalize m ^ 2 * c = s at e'
    omega
  obtain ⟨t, ht⟩ := hc3
  refine ⟨t, ?_⟩
  linear_combination hc + (36 * m ^ 2 - 4) * ht

theorem tower_t_one (m : ℤ) : Tc (6 * m) = 6 * (m + 2 * (9 * m ^ 2 - 1) * (2 * m)) := by
  unfold Tc; ring

theorem self_parity (m t n' : ℤ) (hm : ¬ 2 ∣ m) (hcl : n' = m + 2 * (9 * m ^ 2 - 1) * t) : ¬ 2 ∣ n' := by
  have e : n' = m + 2 * ((9 * m ^ 2 - 1) * t) := by rw [hcl]; ring
  generalize (9 * m ^ 2 - 1) * t = P at e
  omega

theorem jac_shift (a : ℤ) (k1 k2 : ℕ) (h1 : Odd k1) (h2 : Odd k2)
    (h : ((4 * a.natAbs : ℕ) : ℤ) ∣ (k1 : ℤ) - k2) : jacobiSym a k1 = jacobiSym a k2 := by
  rw [jacobiSym.mod_right a h1, jacobiSym.mod_right a h2]
  congr 1
  exact (Nat.modEq_iff_dvd.mpr h).symm

theorem jac_two_shift (k1 k2 : ℕ) (h1 : Odd k1) (w : ℤ) (h : (k2 : ℤ) = k1 + 4 + 8 * w) :
    jacobiSym 2 k2 = -jacobiSym 2 k1 := by
  have h1' := Nat.odd_iff.mp h1
  have h2 : Odd k2 := Nat.odd_iff.mpr (by omega)
  rw [jacobiSym.mod_right 2 h1, jacobiSym.mod_right 2 h2]
  have e : 4 * (2 : ℤ).natAbs = 8 := by norm_num
  rw [e]
  have hc : k1 % 8 = 1 ∨ k1 % 8 = 3 ∨ k1 % 8 = 5 ∨ k1 % 8 = 7 := by omega
  rcases hc with hc | hc | hc | hc
  · rw [hc, show k2 % 8 = 5 by omega]; norm_num
  · rw [hc, show k2 % 8 = 7 by omega]; norm_num
  · rw [hc, show k2 % 8 = 1 by omega]; norm_num
  · rw [hc, show k2 % 8 = 3 by omega]; norm_num

theorem self_odd_block (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) {n' ε : ℤ} (hε : ε = 1 ∨ ε = -1)
    (hq : (q : ℤ) = 6 * n' + ε) (a r r2 : ℕ) (hn : n' = 3 ^ a * r) (hr : ¬ (3 : ℤ) ∣ r) (hr2 : r = 2 * r2)
    (k s : ℤ) (hk : 1 ≤ k) (hcl : n' = 2 * k + 2 * (9 * (2 * k) ^ 2 - 1) * (2 * s + 1)) :
    ¬ ((∃ j, (q : ℤ) ∣ Tc^[j] (6 * (2 * k)) - 1 ∨ (q : ℤ) ∣ Tc^[j] (6 * (2 * k)) + 1) ∨
      (q : ℤ) ∣ (6 * (2 * k)) ^ 2 - 4) := by
  intro h
  obtain ⟨z, hz, -⟩ := even_gear q h5 hε hq a r r2 hn hr hr2 (6 * (2 * k)) h
  have hsq : IsSquare (((6 * (2 * k) + 2 : ℤ)) : ZMod q) := by
    refine ⟨(z : ZMod q), ?_⟩
    have := (ZMod.intCast_zmod_eq_zero_iff_dvd _ q).mpr hz
    push_cast at this ⊢
    linear_combination (-1 : ZMod q) * this
  obtain ⟨p, hp⟩ : ∃ p : ℕ, (p : ℤ) = 6 * (2 * k) + ε :=
    ⟨_, Int.toNat_of_nonneg (by rcases hε with rfl | rfl <;> omega)⟩
  have hpodd : Odd p := Nat.odd_iff.mpr (by rcases hε with rfl | rfl <;> omega)
  have hqodd : Odd q := (Fact.out : q.Prime).odd_of_ne_two (by omega)
  have hls : legendreSym q (6 * (2 * k) + 2) = -1 := by
    rw [jacobiSym.legendreSym.to_jacobiSym, show (6 * (2 * k) + 2 : ℤ) = 2 * (3 * (2 * k) + 1) by ring,
      jacobiSym.mul_left]
    have eA : jacobiSym (3 * (2 * k) + 1) q = jacobiSym (3 * (2 * k) + 1) p := by
      apply jac_shift _ q p hqodd hpodd
      push_cast
      rw [abs_of_nonneg (by omega)]
      exact ⟨3 * (3 * (2 * k) - 1) * (2 * s + 1), by rw [hq, hp, hcl]; ring⟩
    have e2 : jacobiSym 2 q = -jacobiSym 2 p := by
      apply jac_two_shift p q hpodd (3 * (36 * k ^ 2 * s + 18 * k ^ 2 - s - 1) + 1)
      rw [hq, hp, hcl]; ring
    have eR : jacobiSym 2 p * jacobiSym (3 * (2 * k) + 1) p = jacobiSym (2 - ε) p := by
      rw [← jacobiSym.mul_left]
      apply jacobiSym.mod_left'
      apply Int.ModEq.eq
      apply Int.modEq_iff_dvd.mpr
      exact ⟨-1, by rw [hp]; ring⟩
    rw [eA, e2, neg_mul, eR]
    rcases hε with rfl | rfl
    · norm_num
    · rw [show (2 : ℤ) - -1 = 3 by norm_num, jacobiSym.mod_right _ hpodd]
      norm_num
      rw [show p % 12 = 11 by omega]
      norm_num
  exact (legendreSym.eq_neg_one_iff q).mp hls hsq

theorem self_even_step (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) {n' ε : ℤ} (hε : ε = 1 ∨ ε = -1)
    (hq : (q : ℤ) = 6 * n' + ε) (k s : ℤ) (hk : 1 ≤ k)
    (hcl : n' = 2 * k + 2 * (9 * (2 * k) ^ 2 - 1) * (2 * s)) :
    legendreSym q (2 * (3 * (2 * k) + 1)) = 1 ∧ legendreSym q (2 * (3 * (2 * k) - 1)) = ε := by
  obtain ⟨p, hp⟩ : ∃ p : ℕ, (p : ℤ) = 6 * (2 * k) + ε :=
    ⟨_, Int.toNat_of_nonneg (by rcases hε with rfl | rfl <;> omega)⟩
  have hpodd : Odd p := Nat.odd_iff.mpr (by rcases hε with rfl | rfl <;> omega)
  have hqodd : Odd q := (Fact.out : q.Prime).odd_of_ne_two (by omega)
  rw [jacobiSym.legendreSym.to_jacobiSym, jacobiSym.legendreSym.to_jacobiSym]
  have eA : jacobiSym (2 * (3 * (2 * k) + 1)) q = jacobiSym (2 * (3 * (2 * k) + 1)) p := by
    apply jac_shift _ q p hqodd hpodd
    push_cast
    rw [abs_of_nonneg (by omega)]
    exact ⟨3 * (3 * (2 * k) - 1) * s, by rw [hq, hp, hcl]; ring⟩
  have eB : jacobiSym (2 * (3 * (2 * k) - 1)) q = jacobiSym (2 * (3 * (2 * k) - 1)) p := by
    apply jac_shift _ q p hqodd hpodd
    push_cast
    rw [abs_of_nonneg (by omega)]
    exact ⟨3 * (3 * (2 * k) + 1) * s, by rw [hq, hp, hcl]; ring⟩
  have rA : jacobiSym (2 * (3 * (2 * k) + 1)) p = jacobiSym (2 - ε) p := by
    apply jacobiSym.mod_left'
    apply Int.ModEq.eq
    apply Int.modEq_iff_dvd.mpr
    exact ⟨-1, by rw [hp]; ring⟩
  have rB : jacobiSym (2 * (3 * (2 * k) - 1)) p = jacobiSym (-(2 + ε)) p := by
    apply jacobiSym.mod_left'
    apply Int.ModEq.eq
    apply Int.modEq_iff_dvd.mpr
    exact ⟨-1, by rw [hp]; ring⟩
  rw [eA, eB, rA, rB]
  rcases hε with rfl | rfl
  · refine ⟨by norm_num, ?_⟩
    rw [show -((2 : ℤ) + 1) = -3 by norm_num, jacobiSym.mod_right _ hpodd]
    norm_num
    rw [show p % 12 = 1 by omega]
    norm_num
  · refine ⟨?_, ?_⟩
    · rw [show (2 : ℤ) - -1 = 3 by norm_num, jacobiSym.mod_right _ hpodd]
      norm_num
      rw [show p % 12 = 11 by omega]
      norm_num
    · rw [show -((2 : ℤ) + -1) = -1 by norm_num, jacobiSym.mod_right _ hpodd]
      norm_num
      rw [show p % 4 = 3 by omega]
      norm_num

end LineS
