import LineSK109Window

/-!
# Line S, K110: the band step (session 167)

N = 6 * 3^v = 2 * 3^(v+1), F = N - 1. A column of level `>= v` is `y = 3^v * w`, so `6 y = N w` and its members are
`N w - 1` and `N w + 1`.
- `deep_two`: an all-deep number below `F^3` that is not prime is the product of two primes, each `+-1 mod N`
  (the all-deep form of K107 `regime_two`).
- The teeth (TT): `toothP v w` (`w = a b N + e (a + b)`) makes `N w + 1 = (a N + e)(b N + e)` composite, and every
  all-deep composite `N w + 1` below `F^3` is on such a tooth; `toothM v w` (`w = a b N + (b - a)`) the same for
  `N w - 1 = (a N + 1)(b N - 1)`.
- `band_cert` / `band_conv`: in the band, an aligned column (both members all-deep) is a twin column exactly when `w`
  is on no tooth.
- `tooth_strip`, `zone_twin`: every tooth lies within `o + 1` of its origin `o N`, `o = a b`; an aligned column outside
  every strip is a twin column.
- `bandOpen`, `band_open_iff`, `band_twin_unb`: bandOpen at unboundedly many levels gives `twinUnb`.
-/

namespace LineS

theorem deep_dvd {j : ℕ} {m c : ℤ} (h : deep j m) (hc : c ∣ m) : deep j c :=
  fun q hq hd => h q hq (hd.trans hc)

theorem deep_odd {j : ℕ} {m : ℤ} (h : deep j m) : ¬ (2 : ℤ) ∣ m := by
  intro h2
  have := (h 2 Nat.prime_two (by exact_mod_cast h2)).1
  omega

/-- An all-deep number is `+-1 mod N = 6 * 3^v`. -/
theorem deep_six {v : ℕ} {m : ℤ} (h : deep v m) : 6 * 3 ^ v ∣ m - 1 ∨ 6 * 3 ^ v ∣ m + 1 := by
  have h3 := deep_mod h
  have ho := deep_odd h
  have e : (6 : ℤ) * 3 ^ v = 2 * 3 ^ (v + 1) := by ring
  have c23 : IsCoprime (2 : ℤ) 3 := ⟨-1, 1, by norm_num⟩
  have cop : IsCoprime (2 : ℤ) (3 ^ (v + 1)) := c23.pow_right
  rw [e]
  rcases h3 with h3 | h3
  · exact Or.inl (cop.mul_dvd (by omega) h3)
  · exact Or.inr (cop.mul_dvd (by omega) h3)

/-- K110 (a): the two-factor form of an all-deep number below `F^3`. -/
theorem deep_two {v : ℕ} {m : ℤ} (hd : deep v m) (h1 : 1 < |m|) (h3 : |m| < (6 * 3 ^ v - 1) ^ 3)
    (hnp : ¬ Prime m) :
    ∃ p c : ℤ, m = p * c ∧ Prime p ∧ Prime c ∧
      (6 * 3 ^ v ∣ p - 1 ∨ 6 * 3 ^ v ∣ p + 1) ∧ (6 * 3 ^ v ∣ c - 1 ∨ 6 * 3 ^ v ∣ c + 1) := by
  have eN : ((m.natAbs : ℕ) : ℤ) = |m| := Int.natCast_natAbs m
  have hN1 : m.natAbs ≠ 1 := by
    intro h; rw [h] at eN; push_cast at eN; linarith
  have hp : (Nat.minFac m.natAbs).Prime := Nat.minFac_prime hN1
  have hpm : ((Nat.minFac m.natAbs : ℕ) : ℤ) ∣ m := Int.natCast_dvd.mpr (Nat.minFac_dvd _)
  obtain ⟨c, hc⟩ := hpm
  set q : ℕ := Nat.minFac m.natAbs with hqdef
  have hqm : (q : ℤ) ∣ m := Dvd.intro c hc.symm
  have hcm : c ∣ m := Dvd.intro_left (q : ℤ) hc.symm
  have hF : (6 * 3 ^ v - 1 : ℤ) ≤ q := deep_floor hd hp hqm
  have h3k : (0 : ℤ) + 1 ≤ 3 ^ v := Int.add_one_le_iff.mpr (by positivity)
  have hF0 : (0 : ℤ) < 6 * 3 ^ v - 1 := by linarith
  have hqi : Prime (q : ℤ) := Nat.prime_iff_prime_int.mp hp
  have habs : |m| = (q : ℤ) * |c| := by
    rw [hc, abs_mul, abs_of_nonneg (by positivity : (0 : ℤ) ≤ (q : ℤ))]
  have hc0 : c ≠ 0 := by
    rintro rfl; rw [mul_zero] at hc; rw [hc] at h1; simp at h1
  have hc1 : 1 < |c| := by
    rcases le_or_gt |c| 1 with hle | hlt
    · exfalso
      have hpos : 0 < |c| := abs_pos.mpr hc0
      have hc1' : |c| = 1 := le_antisymm hle (by omega)
      rcases (abs_eq zero_le_one).mp hc1' with h | h
      · exact hnp (by rw [hc, h, mul_one]; exact hqi)
      · exact hnp (by rw [hc, h, mul_neg_one]; exact hqi.neg)
    · exact hlt
  have hcF : |c| < (6 * 3 ^ v - 1) ^ 2 := by
    have hmul : (6 * 3 ^ v - 1 : ℤ) * |c| ≤ (q : ℤ) * |c| :=
      mul_le_mul_of_nonneg_right hF (abs_nonneg c)
    have hlt : (6 * 3 ^ v - 1 : ℤ) * |c| < (6 * 3 ^ v - 1) * (6 * 3 ^ v - 1) ^ 2 := by
      calc (6 * 3 ^ v - 1 : ℤ) * |c| ≤ (q : ℤ) * |c| := hmul
        _ = |m| := habs.symm
        _ < (6 * 3 ^ v - 1) ^ 3 := h3
        _ = (6 * 3 ^ v - 1) * (6 * 3 ^ v - 1) ^ 2 := by ring
    exact lt_of_mul_lt_mul_left hlt hF0.le
  have hcd : deep v c := deep_dvd hd hcm
  have hcp : Prime c := gear_free_prime hF0.le hc1 hcF (fun r hr hrc => deep_floor hcd hr hrc)
  exact ⟨(q : ℤ), c, hc, hqi, hcp, deep_six (deep_dvd hd hqm), deep_six hcd⟩

/-- The teeth of `p+ = N w + 1`. -/
def toothP (v : ℕ) (w : ℤ) : Prop :=
  ∃ a b e : ℤ, 1 ≤ a ∧ 1 ≤ b ∧ (e = 1 ∨ e = -1) ∧ w = a * b * (6 * 3 ^ v) + e * (a + b)

/-- The teeth of `p- = N w - 1`. -/
def toothM (v : ℕ) (w : ℤ) : Prop :=
  ∃ a b : ℤ, 1 ≤ a ∧ 1 ≤ b ∧ w = a * b * (6 * 3 ^ v) + (b - a)

theorem int_not_prime_mul {x y : ℤ} (hx : 2 ≤ x) (hy : 2 ≤ y) : ¬ Prime (x * y) := by
  intro hp
  rcases hp.irreducible.isUnit_or_isUnit rfl with h | h <;> rw [Int.isUnit_iff] at h <;> omega

theorem six_pow_ge (v : ℕ) : (6 : ℤ) ≤ 6 * 3 ^ v := by
  have h3k : (0 : ℤ) + 1 ≤ 3 ^ v := Int.add_one_le_iff.mpr (by positivity)
  linarith

/-- K110 (b), first half: a tooth of `p+` makes `p+ = (a N + e)(b N + e)` composite. -/
theorem toothP_comp {v : ℕ} {w : ℤ} (h : toothP v w) : ¬ Prime (6 * 3 ^ v * w + 1) := by
  obtain ⟨a, b, e, ha, hb, he, rfl⟩ := h
  have hN := six_pow_ge v
  generalize (6 : ℤ) * 3 ^ v = N at hN ⊢
  have haN : N ≤ a * N := le_mul_of_one_le_left (by linarith) ha
  have hbN : N ≤ b * N := le_mul_of_one_le_left (by linarith) hb
  have key : N * (a * b * N + e * (a + b)) + 1 = (a * N + e) * (b * N + e) := by
    rcases he with rfl | rfl <;> ring
  rw [key]
  exact int_not_prime_mul (by rcases he with rfl | rfl <;> linarith)
    (by rcases he with rfl | rfl <;> linarith)

/-- K110 (c), first half: a tooth of `p-` makes `p- = (a N + 1)(b N - 1)` composite. -/
theorem toothM_comp {v : ℕ} {w : ℤ} (h : toothM v w) : ¬ Prime (6 * 3 ^ v * w - 1) := by
  obtain ⟨a, b, ha, hb, rfl⟩ := h
  have hN := six_pow_ge v
  generalize (6 : ℤ) * 3 ^ v = N at hN ⊢
  have haN : N ≤ a * N := le_mul_of_one_le_left (by linarith) ha
  have hbN : N ≤ b * N := le_mul_of_one_le_left (by linarith) hb
  have key : N * (a * b * N + (b - a)) - 1 = (a * N + 1) * (b * N - 1) := by ring
  rw [key]
  exact int_not_prime_mul (by linarith) (by linarith)

theorem pm_form {N P : ℤ} (hN : 0 < N) (hP : 2 ≤ P) (h : N ∣ P - 1 ∨ N ∣ P + 1) :
    ∃ a e : ℤ, 1 ≤ a ∧ (e = 1 ∨ e = -1) ∧ P = a * N + e := by
  rcases h with ⟨k, hk⟩ | ⟨k, hk⟩
  · refine ⟨k, 1, ?_, Or.inl rfl, by linear_combination hk⟩
    by_contra hk1
    have : N * k ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hN.le (by omega)
    linarith
  · refine ⟨k, -1, ?_, Or.inr rfl, by linear_combination hk⟩
    by_contra hk1
    have : N * k ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hN.le (by omega)
    linarith

theorem abs_class {N p : ℤ} (h : N ∣ p - 1 ∨ N ∣ p + 1) : N ∣ |p| - 1 ∨ N ∣ |p| + 1 := by
  rcases abs_cases p with ⟨e, _⟩ | ⟨e, _⟩ <;> rw [e]
  · exact h
  · rcases h with h | h
    · right; rw [show -p + 1 = -(p - 1) by ring]; exact (dvd_neg).mpr h
    · left; rw [show -p - 1 = -(p + 1) by ring]; exact (dvd_neg).mpr h

theorem prime_abs_two {p : ℤ} (hp : Prime p) : 2 ≤ |p| := by
  have h := (Int.prime_iff_natAbs_prime.mp hp).two_le
  rw [← Int.natCast_natAbs]
  exact_mod_cast h

theorem N_not_dvd_two {N : ℤ} (hN : 6 ≤ N) (h : N ∣ 2) : False := by
  have := Int.le_of_dvd (by norm_num) h
  linarith

/-- The class of a product of two numbers `+-1 mod N`, for `N w + 1`. -/
theorem toothP_alg {N w P C : ℤ} (hN : 6 ≤ N) (hP2 : 2 ≤ P) (hC2 : 2 ≤ C)
    (hPN : N ∣ P - 1 ∨ N ∣ P + 1) (hCN : N ∣ C - 1 ∨ N ∣ C + 1) (hm : N * w + 1 = P * C) :
    ∃ a b e : ℤ, 1 ≤ a ∧ 1 ≤ b ∧ (e = 1 ∨ e = -1) ∧ w = a * b * N + e * (a + b) := by
  obtain ⟨a, e1, ha, he1, rfl⟩ := pm_form (by linarith) hP2 hPN
  obtain ⟨b, e2, hb, he2, rfl⟩ := pm_form (by linarith) hC2 hCN
  rcases he1 with rfl | rfl <;> rcases he2 with rfl | rfl
  · refine ⟨a, b, 1, ha, hb, Or.inl rfl, ?_⟩
    have h0 : N * (w - (a * b * N + 1 * (a + b))) = 0 := by linear_combination hm
    rcases mul_eq_zero.mp h0 with h | h
    · linarith
    · linear_combination h
  · exfalso
    exact N_not_dvd_two hN ⟨-(w - (a * b * N + (b - a))), by linear_combination hm⟩
  · exfalso
    exact N_not_dvd_two hN ⟨-(w - (a * b * N + (a - b))), by linear_combination hm⟩
  · refine ⟨a, b, -1, ha, hb, Or.inr rfl, ?_⟩
    have h0 : N * (w - (a * b * N + (-1) * (a + b))) = 0 := by linear_combination hm
    rcases mul_eq_zero.mp h0 with h | h
    · linarith
    · linear_combination h

/-- The class of a product of two numbers `+-1 mod N`, for `N w - 1`. -/
theorem toothM_alg {N w P C : ℤ} (hN : 6 ≤ N) (hP2 : 2 ≤ P) (hC2 : 2 ≤ C)
    (hPN : N ∣ P - 1 ∨ N ∣ P + 1) (hCN : N ∣ C - 1 ∨ N ∣ C + 1) (hm : N * w - 1 = P * C) :
    ∃ a b : ℤ, 1 ≤ a ∧ 1 ≤ b ∧ w = a * b * N + (b - a) := by
  obtain ⟨a, e1, ha, he1, rfl⟩ := pm_form (by linarith) hP2 hPN
  obtain ⟨b, e2, hb, he2, rfl⟩ := pm_form (by linarith) hC2 hCN
  rcases he1 with rfl | rfl <;> rcases he2 with rfl | rfl
  · exfalso
    exact N_not_dvd_two hN ⟨w - (a * b * N + (a + b)), by linear_combination -hm⟩
  · refine ⟨a, b, ha, hb, ?_⟩
    have h0 : N * (w - (a * b * N + (b - a))) = 0 := by linear_combination hm
    rcases mul_eq_zero.mp h0 with h | h
    · linarith
    · linear_combination h
  · refine ⟨b, a, hb, ha, ?_⟩
    have h0 : N * (w - (b * a * N + (a - b))) = 0 := by linear_combination hm
    rcases mul_eq_zero.mp h0 with h | h
    · linarith
    · linear_combination h
  · exfalso
    exact N_not_dvd_two hN ⟨w - (a * b * N - (a + b)), by linear_combination -hm⟩

/-- K110 (b), second half (TT+): an all-deep composite `N w + 1` below `F^3` is on a tooth of `p+`. -/
theorem toothP_of_deep {v : ℕ} {w : ℤ} (hw : 1 ≤ w) (hd : deep v (6 * 3 ^ v * w + 1))
    (hs : 6 * 3 ^ v * w + 1 < (6 * 3 ^ v - 1) ^ 3) (hnp : ¬ Prime (6 * 3 ^ v * w + 1)) : toothP v w := by
  have hN := six_pow_ge v
  have hNw : 6 * 3 ^ v ≤ 6 * 3 ^ v * w := le_mul_of_one_le_right (by linarith) hw
  have hm0 : (0 : ℤ) < 6 * 3 ^ v * w + 1 := by linarith
  have hm1 : 1 < |6 * 3 ^ v * w + 1| := by rw [abs_of_pos hm0]; linarith
  obtain ⟨p, c, hpc, hp, hc, hpN, hcN⟩ := deep_two hd hm1 (by rwa [abs_of_pos hm0]) hnp
  have habs : 6 * 3 ^ v * w + 1 = |p| * |c| := by
    rw [← abs_mul, ← hpc, abs_of_pos hm0]
  exact toothP_alg hN (prime_abs_two hp) (prime_abs_two hc) (abs_class hpN) (abs_class hcN) habs

/-- K110 (c), second half (TT-): an all-deep composite `N w - 1` below `F^3` is on a tooth of `p-`. -/
theorem toothM_of_deep {v : ℕ} {w : ℤ} (hw : 1 ≤ w) (hd : deep v (6 * 3 ^ v * w - 1))
    (hs : 6 * 3 ^ v * w - 1 < (6 * 3 ^ v - 1) ^ 3) (hnp : ¬ Prime (6 * 3 ^ v * w - 1)) : toothM v w := by
  have hN := six_pow_ge v
  have hNw : 6 * 3 ^ v ≤ 6 * 3 ^ v * w := le_mul_of_one_le_right (by linarith) hw
  have hm0 : (0 : ℤ) < 6 * 3 ^ v * w - 1 := by linarith
  have hm1 : 1 < |6 * 3 ^ v * w - 1| := by rw [abs_of_pos hm0]; linarith
  obtain ⟨p, c, hpc, hp, hc, hpN, hcN⟩ := deep_two hd hm1 (by rwa [abs_of_pos hm0]) hnp
  have habs : 6 * 3 ^ v * w - 1 = |p| * |c| := by
    rw [← abs_mul, ← hpc, abs_of_pos hm0]
  exact toothM_alg hN (prime_abs_two hp) (prime_abs_two hc) (abs_class hpN) (abs_class hcN) habs

/-- K110 (d), the band certificate: an aligned column below `F^3` with `w` on no tooth is a twin column. -/
theorem band_cert {v : ℕ} {w : ℤ} (hw : 1 ≤ w) (hdm : deep v (6 * 3 ^ v * w - 1))
    (hdp : deep v (6 * 3 ^ v * w + 1)) (hs : 6 * 3 ^ v * w + 1 < (6 * 3 ^ v - 1) ^ 3)
    (hP : ¬ toothP v w) (hM : ¬ toothM v w) : sinkCol (3 ^ v * w) := by
  have hpp : Prime (6 * 3 ^ v * w + 1) := by
    by_contra hnp
    exact hP (toothP_of_deep hw hdp hs hnp)
  have hpm : Prime (6 * 3 ^ v * w - 1) := by
    by_contra hnp
    exact hM (toothM_of_deep hw hdm (by linarith) hnp)
  have h3 : (0 : ℤ) < 3 ^ v := by positivity
  unfold sinkCol
  refine ⟨(mul_pos h3 (by linarith)).ne', ?_, ?_⟩
  · rw [show (1 : ℤ) - 6 * (3 ^ v * w) = -(6 * 3 ^ v * w - 1) by ring]
    exact hpm.neg
  · rw [show (1 : ℤ) + 6 * (3 ^ v * w) = 6 * 3 ^ v * w + 1 by ring]
    exact hpp

/-- A prime `p >= 5` with `3^(v+1) | p -+ 1` is deep at `v`. -/
theorem prime_deep {v : ℕ} {p : ℤ} (hp : Prime p) (h5 : 5 ≤ p)
    (h : (3 : ℤ) ^ (v + 1) ∣ p - 1 ∨ (3 : ℤ) ^ (v + 1) ∣ p + 1) : deep v p := by
  intro q hq hqd
  have hpn : p.natAbs.Prime := Int.prime_iff_natAbs_prime.mp hp
  have h1 : q ∣ p.natAbs := Int.natCast_dvd.mp hqd
  have h2 : q = p.natAbs := (Nat.prime_dvd_prime_iff_eq hq hpn).mp h1
  have h3 : (q : ℤ) = p := by rw [h2, Int.natCast_natAbs, abs_of_pos (by omega)]
  rw [h3]
  refine ⟨?_, h⟩
  have : (5 : ℤ) ≤ q := by rw [h3]; exact h5
  exact_mod_cast this

/-- K110 (e), the converse: a twin column of level `>= v` has both members deep at `v`, and `w` is on no tooth. -/
theorem band_conv {v : ℕ} {w : ℤ} (hw : 1 ≤ w) (h : sinkCol (3 ^ v * w)) :
    deep v (6 * 3 ^ v * w - 1) ∧ deep v (6 * 3 ^ v * w + 1) ∧ ¬ toothP v w ∧ ¬ toothM v w := by
  unfold sinkCol at h
  obtain ⟨-, hm, hp⟩ := h
  rw [show (1 : ℤ) - 6 * (3 ^ v * w) = -(6 * 3 ^ v * w - 1) by ring] at hm
  rw [show (1 : ℤ) + 6 * (3 ^ v * w) = 6 * 3 ^ v * w + 1 by ring] at hp
  have hm' : Prime (6 * 3 ^ v * w - 1) := by
    have := hm.neg; rwa [neg_neg] at this
  have hN := six_pow_ge v
  have hNw : 6 * 3 ^ v ≤ 6 * 3 ^ v * w := le_mul_of_one_le_right (by linarith) hw
  refine ⟨prime_deep hm' (by linarith) (Or.inr ⟨2 * w, by ring⟩),
    prime_deep hp (by linarith) (Or.inl ⟨2 * w, by ring⟩), ?_, ?_⟩
  · exact fun ht => toothP_comp ht hp
  · exact fun ht => toothM_comp ht hm'

/-- TZF: every tooth lies within `o + 1` of its origin `o N`, `o = a b >= 1`. -/
theorem tooth_strip {v : ℕ} {w : ℤ} (h : toothP v w ∨ toothM v w) :
    ∃ o : ℤ, 1 ≤ o ∧ |w - o * (6 * 3 ^ v)| ≤ o + 1 := by
  rcases h with ⟨a, b, e, ha, hb, he, rfl⟩ | ⟨a, b, ha, hb, rfl⟩
  · refine ⟨a * b, one_le_mul_of_one_le_of_one_le ha hb, ?_⟩
    have hab : a + b ≤ a * b + 1 := by nlinarith [mul_nonneg (sub_nonneg.2 ha) (sub_nonneg.2 hb)]
    rw [show a * b * (6 * 3 ^ v) + e * (a + b) - a * b * (6 * 3 ^ v) = e * (a + b) by ring]
    rcases he with rfl | rfl
    · rw [abs_le]; constructor <;> linarith
    · rw [abs_le]; constructor <;> linarith
  · refine ⟨a * b, one_le_mul_of_one_le_of_one_le ha hb, ?_⟩
    have hab : a + b ≤ a * b + 1 := by nlinarith [mul_nonneg (sub_nonneg.2 ha) (sub_nonneg.2 hb)]
    rw [show a * b * (6 * 3 ^ v) + (b - a) - a * b * (6 * 3 ^ v) = b - a by ring]
    rw [abs_le]; constructor <;> linarith

/-- An aligned column below `F^3` outside every strip of the teeth is a twin column. -/
theorem zone_twin {v : ℕ} {w : ℤ} (hw : 1 ≤ w) (hdm : deep v (6 * 3 ^ v * w - 1))
    (hdp : deep v (6 * 3 ^ v * w + 1)) (hs : 6 * 3 ^ v * w + 1 < (6 * 3 ^ v - 1) ^ 3)
    (hz : ∀ o : ℤ, 1 ≤ o → o + 1 < |w - o * (6 * 3 ^ v)|) : sinkCol (3 ^ v * w) := by
  have off : ¬ (toothP v w ∨ toothM v w) := by
    intro ht
    obtain ⟨o, ho, hle⟩ := tooth_strip ht
    have := hz o ho
    linarith
  exact band_cert hw hdm hdp hs (fun h => off (Or.inl h)) (fun h => off (Or.inr h))

/-- K110 (f): an aligned column of level `v` in the band `(F^2, F^3)` with `w` on no tooth. -/
def bandOpen (v : ℕ) : Prop :=
  ∃ w : ℤ, 1 ≤ w ∧ (6 * 3 ^ v - 1) ^ 2 < 6 * 3 ^ v * w - 1 ∧ 6 * 3 ^ v * w + 1 < (6 * 3 ^ v - 1) ^ 3 ∧
    deep v (6 * 3 ^ v * w - 1) ∧ deep v (6 * 3 ^ v * w + 1) ∧ ¬ toothP v w ∧ ¬ toothM v w

/-- bandOpen v is a twin column of level `>= v` with both members in the band. -/
theorem band_open_iff (v : ℕ) :
    bandOpen v ↔ ∃ y : ℤ, sinkCol y ∧ 1 ≤ y ∧ (3 : ℤ) ^ v ∣ y ∧
      (6 * 3 ^ v - 1) ^ 2 < 6 * y - 1 ∧ 6 * y + 1 < (6 * 3 ^ v - 1) ^ 3 := by
  have h3 : (0 : ℤ) < 3 ^ v := by positivity
  have h31 : (1 : ℤ) ≤ 3 ^ v := by linarith
  constructor
  · rintro ⟨w, hw, hlo, hhi, hdm, hdp, hP, hM⟩
    refine ⟨3 ^ v * w, band_cert hw hdm hdp hhi hP hM, one_le_mul_of_one_le_of_one_le h31 hw,
      dvd_mul_right _ _, ?_, ?_⟩
    · rw [show (6 : ℤ) * (3 ^ v * w) = 6 * 3 ^ v * w by ring]; exact hlo
    · rw [show (6 : ℤ) * (3 ^ v * w) = 6 * 3 ^ v * w by ring]; exact hhi
  · rintro ⟨y, hy, hy1, ⟨w, rfl⟩, hlo, hhi⟩
    have hw : 1 ≤ w := by
      by_contra hw0
      have : 3 ^ v * w ≤ 0 := mul_nonpos_of_nonneg_of_nonpos h3.le (by omega)
      linarith
    rw [show (6 : ℤ) * (3 ^ v * w) = 6 * 3 ^ v * w by ring] at hlo hhi
    obtain ⟨hdm, hdp, hP, hM⟩ := band_conv hw hy
    exact ⟨w, hw, hlo, hhi, hdm, hdp, hP, hM⟩

/-- K110 (f): bandOpen at unboundedly many levels gives twinUnb. -/
theorem band_twin_unb (h : ∀ K : ℕ, ∃ v : ℕ, K ≤ v ∧ bandOpen v) : twinUnb := by
  intro N
  obtain ⟨v, hK, hb⟩ := h N.toNat
  obtain ⟨y, hy, hy1, hd, -, -⟩ := (band_open_iff v).mp hb
  have hsize : (3 : ℤ) ^ v ≤ |y| := deep_size hy.1 hd
  have hN : N < (3 : ℤ) ^ v := by
    have a := nat_lt_three_pow N.toNat
    have b : (3 : ℤ) ^ N.toNat ≤ 3 ^ v := pow_le_pow_right₀ (by norm_num) hK
    have c : N ≤ (N.toNat : ℤ) := Int.self_le_toNat N
    linarith
  exact ⟨y, hy, by linarith⟩

end LineS
