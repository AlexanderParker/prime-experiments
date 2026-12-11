import LineSK85Regime

/-!
# Line S, K86: the window of the regime, the strike side joined to the witness side

`N_j = 6 * 3^j`, `F_j = N_j - 1`. A column `y = 3^j w` has members `1 - 6y` and `1 + 6y`; a gear is a prime `p` with
`5 ≤ p < F_j`; the column is open when no gear divides either member.

* `gear_free_prime`: `1 < |m| < F^2` and every prime factor of `m` at least `F` give `Prime m`.
* `member_floor`: for `3^j ∣ y`, `y ≠ 0`, both members are at least `F_j` in absolute value.
* `colOpen`, `bridge` (B1): in the regime, the column is open iff both members divide legs of level `j` of some
  bases.
* `open_mono`, `window_carry` (B2): open below `F'` is open below `F ≤ F'`; an open column of scale `j` with
  `3^(j+1) ∣ y` is open at scale `j + 1` (its members are primes at least `F_(j+1)`).
* `offset_tooth`: a gear `p = N - c` strikes `N w - s` exactly where `p ∣ c w - s`.
* `window_eq` (B2): `6 * 3^j * w + 1 < F_j^2 ↔ w < F_j - 1`; the window is `1 ≤ w ≤ F_j - 2`.
* `floor_succ`, `strike_step` (B2): `F_(j+1) = 3 F_j + 2`; a gear strikes `w` at scale `j + 1` iff it strikes `3w` at
  scale `j`.
* `three_free` (B2): below `(3F + 2)^2`, `F ≥ 11`, a number with every prime factor at least `F` has no factorization
  into three factors `≥ 2`; so a column of scale `j + 1` missed by the old gears has members that are primes or
  products of two primes `≥ F_j`.
* `square_column`, `square_column_not_prime`, `floor_column`: a column with `6 * 3^j * w = M^2` has left member
  `(M - 1)(M + 1)`, never prime for `|M| ≥ 3`; at scale `j + 1` the column `w = 2 * 3^j` has left member
  `F_j (F_j + 2)`.
* `tooth_return`, `tooth_fermat` (B3): `3^s ≡ ε (mod p)` sends the strikes at scale `j + s` on `w` to the strikes at
  scale `j` on `ε w`; every gear returns within `p - 1` scales.
-/

namespace LineS

theorem gear_free_prime {m F : ℤ} (hF : 0 ≤ F) (h1 : 1 < |m|) (h2 : |m| < F ^ 2)
    (h : ∀ r : ℕ, r.Prime → (r : ℤ) ∣ m → F ≤ r) : Prime m := by
  rw [Int.prime_iff_natAbs_prime]
  have eN : ((m.natAbs : ℕ) : ℤ) = |m| := Int.natCast_natAbs m
  have hN1 : m.natAbs ≠ 1 := by
    intro h'; rw [h'] at eN; push_cast at eN; linarith
  have hp := Nat.minFac_prime hN1
  have hleg : ∀ r : ℕ, r.Prime → r ∣ m.natAbs → F ≤ r :=
    fun r hr hrN => h r hr (Int.natCast_dvd.mpr hrN)
  obtain ⟨c, hc⟩ := Nat.minFac_dvd m.natAbs
  by_cases hc1 : c = 1
  · rw [hc1, mul_one] at hc
    rw [hc]
    exact hp
  · exfalso
    have hc0 : c ≠ 0 := by
      intro h0; rw [h0, mul_zero] at hc; rw [hc] at eN; push_cast at eN; linarith
    have hr := Nat.minFac_prime hc1
    have hF1 := hleg _ hp (Nat.minFac_dvd _)
    have hF2 := hleg _ hr ((Nat.minFac_dvd c).trans (Dvd.intro_left _ hc.symm))
    have hrc : (c.minFac : ℤ) ≤ c := by exact_mod_cast Nat.minFac_le (Nat.pos_of_ne_zero hc0)
    have hprod : F ^ 2 ≤ ((m.natAbs : ℕ) : ℤ) := by
      rw [hc]
      push_cast
      rw [sq]
      exact mul_le_mul hF1 (hF2.trans hrc) hF (by positivity)
    linarith

theorem member_floor {y : ℤ} {j : ℕ} (hy : y ≠ 0) (hk : (3 : ℤ) ^ j ∣ y) :
    6 * 3 ^ j - 1 ≤ |1 - 6 * y| ∧ 6 * 3 ^ j - 1 ≤ |1 + 6 * y| := by
  refine ⟨col_floor hy hk, ?_⟩
  have h := col_floor (neg_ne_zero.mpr hy) (dvd_neg.mpr hk)
  rwa [show (1 : ℤ) - 6 * -y = 1 + 6 * y by ring] at h

/-- The column `y` is open below `F`: no prime `5 ≤ p < F` divides either member. -/
def colOpen (F y : ℤ) : Prop :=
  ∀ p : ℕ, p.Prime → 5 ≤ p → (p : ℤ) < F → ¬ (p : ℤ) ∣ 1 - 6 * y ∧ ¬ (p : ℤ) ∣ 1 + 6 * y

theorem small_not_dvd {p : ℕ} (hp : p.Prime) (h5 : ¬ 5 ≤ p) (y s : ℤ) (hs : s = 1 ∨ s = -1) :
    ¬ (p : ℤ) ∣ 1 + s * 6 * y := by
  have h2 := hp.two_le
  have hlt : p < 5 := Nat.lt_of_not_le h5
  intro hd
  interval_cases p
  · rcases hs with rfl | rfl <;> (try push_cast at hd) <;> omega
  · rcases hs with rfl | rfl <;> (try push_cast at hd) <;> omega
  · exact absurd hp (by norm_num)

theorem bridge {y : ℤ} {j : ℕ} (hy : y ≠ 0) (hk : (3 : ℤ) ^ j ∣ y)
    (hs1 : |1 - 6 * y| < (6 * 3 ^ j - 1) ^ 2) (hs2 : |1 + 6 * y| < (6 * 3 ^ j - 1) ^ 2) :
    colOpen (6 * 3 ^ j - 1) y ↔
      ((∃ n : ℤ, (1 - 6 * y) ∣ Tc^[j] (6 * n) - 1 ∨ (1 - 6 * y) ∣ Tc^[j] (6 * n) + 1) ∧
       (∃ n' : ℤ, (1 + 6 * y) ∣ Tc^[j] (6 * n') - 1 ∨ (1 + 6 * y) ∣ Tc^[j] (6 * n') + 1)) := by
  have hF0 : (0 : ℤ) ≤ 6 * 3 ^ j - 1 := by
    have : (0 : ℤ) + 1 ≤ 3 ^ j := Int.add_one_le_iff.mpr (by positivity)
    linarith
  rw [← regime_twin_iff hy hk hs1 hs2]
  constructor
  · intro hO
    have key : ∀ s : ℤ, (s = 1 ∨ s = -1) → 1 < |1 + s * 6 * y| → |1 + s * 6 * y| < (6 * 3 ^ j - 1) ^ 2 →
        Prime (1 + s * 6 * y) := by
      intro s hs h1 h2
      apply gear_free_prime hF0 h1 h2
      intro r hr hrd
      by_contra hlt
      have hlt' : (r : ℤ) < 6 * 3 ^ j - 1 := not_le.mp hlt
      by_cases h5 : 5 ≤ r
      · rcases hs with rfl | rfl
        · exact (hO r hr h5 hlt').2 (by rwa [show (1 : ℤ) + 1 * 6 * y = 1 + 6 * y by ring] at hrd)
        · exact (hO r hr h5 hlt').1 (by rwa [show (1 : ℤ) + -1 * 6 * y = 1 - 6 * y by ring] at hrd)
      · exact small_not_dvd hr h5 y s hs hrd
    have p1 := key (-1) (Or.inr rfl)
      (by rw [show (1 : ℤ) + -1 * 6 * y = 1 - 6 * y by ring]; exact (member_gt hy).1)
      (by rw [show (1 : ℤ) + -1 * 6 * y = 1 - 6 * y by ring]; exact hs1)
    have p2 := key 1 (Or.inl rfl)
      (by rw [show (1 : ℤ) + 1 * 6 * y = 1 + 6 * y by ring]; exact (member_gt hy).2)
      (by rw [show (1 : ℤ) + 1 * 6 * y = 1 + 6 * y by ring]; exact hs2)
    rw [show (1 : ℤ) + -1 * 6 * y = 1 - 6 * y by ring] at p1
    rw [show (1 : ℤ) + 1 * 6 * y = 1 + 6 * y by ring] at p2
    exact ⟨p1, p2⟩
  · rintro ⟨p1, p2⟩ p hp h5 hlt
    have hfl := member_floor hy hk
    have no : ∀ m : ℤ, Prime m → 6 * 3 ^ j - 1 ≤ |m| → ¬ (p : ℤ) ∣ m := by
      intro m hm hfm hd
      have hmn : Nat.Prime m.natAbs := Int.prime_iff_natAbs_prime.mp hm
      have hpn : p ∣ m.natAbs := Int.natCast_dvd.mp hd
      have e := (Nat.prime_dvd_prime_iff_eq hp hmn).mp hpn
      have e2 : ((m.natAbs : ℕ) : ℤ) = |m| := Int.natCast_natAbs m
      rw [← e] at e2
      linarith
    exact ⟨no _ p1 hfl.1, no _ p2 hfl.2⟩

theorem prime_big_not_dvd {m F : ℤ} (hm : Prime m) (hfm : F ≤ |m|) {p : ℕ} (hp : p.Prime)
    (hlt : (p : ℤ) < F) : ¬ (p : ℤ) ∣ m := by
  intro hd
  have hmn : Nat.Prime m.natAbs := Int.prime_iff_natAbs_prime.mp hm
  have e := (Nat.prime_dvd_prime_iff_eq hp hmn).mp (Int.natCast_dvd.mp hd)
  have e2 : ((m.natAbs : ℕ) : ℤ) = |m| := Int.natCast_natAbs m
  rw [← e] at e2
  linarith

/-- More gears strike more: open below `F'` gives open below any `F ≤ F'`. -/
theorem open_mono {F F' y : ℤ} (h : F ≤ F') (hO : colOpen F' y) : colOpen F y :=
  fun p hp h5 hlt => hO p hp h5 (lt_of_lt_of_le hlt h)

/-- The carry: an open column of scale `j` with `3^(j+1) ∣ y` is open at scale `j + 1`; the joining gears
`F_j ≤ p < F_(j+1)` cannot strike it. -/
theorem window_carry {y : ℤ} {j : ℕ} (hy : y ≠ 0) (hk : (3 : ℤ) ^ (j + 1) ∣ y)
    (hs1 : |1 - 6 * y| < (6 * 3 ^ j - 1) ^ 2) (hs2 : |1 + 6 * y| < (6 * 3 ^ j - 1) ^ 2)
    (hO : colOpen (6 * 3 ^ j - 1) y) : colOpen (6 * 3 ^ (j + 1) - 1) y := by
  have hk' : (3 : ℤ) ^ j ∣ y := (pow_dvd_pow 3 (Nat.le_succ j)).trans hk
  obtain ⟨p1, p2⟩ := (regime_twin_iff hy hk' hs1 hs2).mpr ((bridge hy hk' hs1 hs2).mp hO)
  have hfl := member_floor hy hk
  intro p hp _ hlt
  exact ⟨prime_big_not_dvd p1 hfl.1 hp hlt, prime_big_not_dvd p2 hfl.2 hp hlt⟩

/-- The offset law: a gear `p = N - c` strikes `N w - s` exactly where it divides `c w - s`. -/
theorem offset_tooth {N c p w s : ℤ} (h : p = N - c) : p ∣ N * w - s ↔ p ∣ c * w - s := by
  rw [show N * w - s = p * w + (c * w - s) by rw [h]; ring]
  exact dvd_add_right (dvd_mul_right p w)

theorem window_eq (j : ℕ) (w : ℤ) : 6 * 3 ^ j * w + 1 < (6 * 3 ^ j - 1) ^ 2 ↔ w < 6 * 3 ^ j - 2 := by
  have hN : (0 : ℤ) < 6 * 3 ^ j := by positivity
  generalize (6 : ℤ) * 3 ^ j = N at hN ⊢
  constructor
  · intro h
    by_contra hw
    have := mul_le_mul_of_nonneg_left (not_lt.mp hw) hN.le
    nlinarith
  · intro h
    have := mul_lt_mul_of_pos_left h hN
    nlinarith

theorem floor_succ (j : ℕ) : (6 : ℤ) * 3 ^ (j + 1) - 1 = 3 * (6 * 3 ^ j - 1) + 2 := by ring

theorem strike_step (p : ℤ) (j : ℕ) (w s : ℤ) :
    p ∣ 6 * 3 ^ (j + 1) * w - s ↔ p ∣ 6 * 3 ^ j * (3 * w) - s := by
  rw [show (6 : ℤ) * 3 ^ (j + 1) * w = 6 * 3 ^ j * (3 * w) by ring]

theorem three_free {m F : ℤ} (hF : 11 ≤ F) (h2 : |m| < (3 * F + 2) ^ 2)
    (h : ∀ r : ℕ, r.Prime → r ∣ m.natAbs → F ≤ r) (a b c : ℕ) (ha : 2 ≤ a) (hb : 2 ≤ b) (hc : 2 ≤ c)
    (habc : a * b * c = m.natAbs) : False := by
  have key : ∀ x : ℕ, 2 ≤ x → x ∣ m.natAbs → F ≤ (x : ℤ) := by
    intro x hx hd
    have hmf := Nat.minFac_prime (by omega : x ≠ 1)
    have h1 := h _ hmf ((Nat.minFac_dvd x).trans hd)
    have h2 : (x.minFac : ℤ) ≤ x := by exact_mod_cast Nat.minFac_le (by omega)
    linarith
  have Ha := key a ha ⟨b * c, by rw [← habc]; ring⟩
  have Hb := key b hb ⟨a * c, by rw [← habc]; ring⟩
  have Hc := key c hc ⟨a * b, by rw [← habc]; ring⟩
  have e : ((m.natAbs : ℕ) : ℤ) = |m| := Int.natCast_natAbs m
  have e2 : ((m.natAbs : ℕ) : ℤ) = (a : ℤ) * b * c := by rw [← habc]; push_cast; ring
  have hF0 : (0 : ℤ) ≤ F := by linarith
  have h11 : (0 : ℤ) ≤ F - 11 := by linarith
  have hab : F * F ≤ (a : ℤ) * b := mul_le_mul Ha Hb hF0 (by linarith)
  have habc' : F * F * F ≤ (a : ℤ) * b * c := mul_le_mul hab Hc hF0 (by positivity)
  have hcube : (3 * F + 2) ^ 2 ≤ F * F * F := by
    nlinarith [mul_nonneg (mul_nonneg hF0 hF0) h11, mul_nonneg hF0 h11]
  linarith

theorem tooth_return (p : ℤ) {s : ℕ} {ε : ℤ} (h : p ∣ 3 ^ s - ε) (j : ℕ) (w t : ℤ) :
    p ∣ 6 * 3 ^ (j + s) * w - t ↔ p ∣ 6 * 3 ^ j * (ε * w) - t := by
  have hD : p ∣ 6 * 3 ^ j * w * (3 ^ s - ε) := dvd_mul_of_dvd_right h _
  constructor
  · intro h1
    have := dvd_sub h1 hD
    rwa [show 6 * 3 ^ (j + s) * w - t - 6 * 3 ^ j * w * (3 ^ s - ε) = 6 * 3 ^ j * (ε * w) - t by ring] at this
  · intro h1
    have := dvd_add h1 hD
    rwa [show 6 * 3 ^ j * (ε * w) - t + 6 * 3 ^ j * w * (3 ^ s - ε) = 6 * 3 ^ (j + s) * w - t by ring] at this

/-- A square column: if `6 * 3^j * w = M^2`, the left member is `(M - 1)(M + 1)`. -/
theorem square_column (j : ℕ) (w M : ℤ) (h : 6 * 3 ^ j * w = M ^ 2) :
    6 * 3 ^ j * w - 1 = (M - 1) * (M + 1) := by
  rw [h]; ring

theorem square_column_not_prime (j : ℕ) (w M : ℤ) (h : 6 * 3 ^ j * w = M ^ 2) (hM : 3 ≤ |M|) :
    ¬ Prime (6 * 3 ^ j * w - 1) := by
  rw [square_column j w M h]
  intro hp
  rcases hp.irreducible.isUnit_or_isUnit rfl with hu | hu <;> rw [Int.isUnit_iff] at hu <;>
    rcases abs_cases M with ⟨a, _⟩ | ⟨a, _⟩ <;> omega

/-- The floor column: at scale `j + 1` the column `w = 2 * 3^j` has left member `F_j (F_j + 2)`. -/
theorem floor_column (j : ℕ) :
    6 * 3 ^ (j + 1) * (2 * 3 ^ j) - 1 = ((6 : ℤ) * 3 ^ j - 1) * (6 * 3 ^ j + 1) := by ring

theorem tooth_fermat (p : ℕ) (hp : p.Prime) (h5 : 5 ≤ p) : (p : ℤ) ∣ 3 ^ (p - 1) - 1 := by
  have hc : Nat.Coprime 3 p := (Nat.coprime_primes Nat.prime_three hp).mpr (by omega)
  have hc' : IsCoprime (3 : ℤ) p := by
    have := Nat.isCoprime_iff_coprime.mpr hc
    exact_mod_cast this
  exact (Int.ModEq.pow_card_sub_one_eq_one hp hc').symm.dvd

end LineS
