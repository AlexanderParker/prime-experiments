import LineSK84Return

/-!
# Line S, K85: the certificate regime, where the tower decides primality

The floor of level `k` is `F_k = 6 * 3^k - 1 = 2 * 3^(k+1) - 1`. A leg of level `k` of a base `n` is
`T^k(6n) - 1` or `T^k(6n) + 1`.

* `prime_five`, `prime_floor`: a prime dividing a leg of level `k` is at least 5 and at least `F_k` (it is odd and
  `3^(k+1)` divides `q ∓ 1`, K59 `gate_depth`).
* `regime_prime` (D1): a divisor `m` of a leg of level `k` with `1 < |m| < F_k^2` is prime.
* `member_gt`, `twin_cert` (D2): if `1 - 6y` divides a leg of level `k` below `F_k^2` and `1 + 6y` divides a leg of
  level `k'` below `F_k'^2` (any bases), then `|y|` is a twin base. No primality in the hypotheses.
* `unit_class`, `leg_class`, `leg_column` (D3, upper bound for every divisor): a divisor of a leg of level `k` is
  `±1 mod 3^(k+1)`; a member `1 - 6y` of a leg of level `k` has `3^k ∣ y`, with no primality hypothesis.
* `deep_row`, `deep_member` (D3, the prime case of the lower bound): a prime `q ≥ 5` with `3^(k+1) ∣ q ∓ 1` divides a
  leg of level `k` of some base.
* `regime_twin_iff` (D4'): for `3^k ∣ y`, `y ≠ 0` and both members below `F_k^2`, both members are prime iff both
  divide legs of level `k`.
* `certRow`, `certFree`, `cert_slot`, `cert_level`, `cert_iff`: the box in the regime, with no prime in its
  hypotheses; it gives `levelFree`, and a regime row is exactly a prime-slot row with both members below `F_k^2`.
-/

namespace LineS

theorem prime_five (q : ℕ) [hp : Fact q.Prime] (n : ℤ) (k : ℕ)
    (h : (q : ℤ) ∣ Tc^[k] (6 * n) - 1 ∨ (q : ℤ) ∣ Tc^[k] (6 * n) + 1) : 5 ≤ q := by
  obtain ⟨a, ha⟩ := six_tower n k
  rw [ha] at h
  by_contra hlt
  have h2 := hp.out.two_le
  have hlt' : q < 5 := Nat.lt_of_not_le hlt
  interval_cases q
  · rcases h with h | h <;> (try push_cast at h) <;> omega
  · rcases h with h | h <;> (try push_cast at h) <;> omega
  · exact absurd hp.out (by norm_num)

theorem prime_floor (q : ℕ) [hp : Fact q.Prime] (n : ℤ) (k : ℕ)
    (h : (q : ℤ) ∣ Tc^[k] (6 * n) - 1 ∨ (q : ℤ) ∣ Tc^[k] (6 * n) + 1) : 6 * 3 ^ k - 1 ≤ (q : ℤ) := by
  have h5 := prime_five q n k h
  have h5' : (5 : ℤ) ≤ q := by exact_mod_cast h5
  have hg := gate_depth q h5 (6 * n) k h
  have hodd : (2 : ℤ) ∣ (q : ℤ) - 1 ∧ (2 : ℤ) ∣ (q : ℤ) + 1 := by
    rcases hp.out.eq_two_or_odd' with h2 | ⟨c, hc⟩
    · omega
    · refine ⟨⟨(c : ℤ), ?_⟩, ⟨(c : ℤ) + 1, ?_⟩⟩ <;> rw [hc] <;> push_cast <;> ring
  have cop : IsCoprime (2 : ℤ) ((3 : ℤ) ^ (k + 1)) := IsCoprime.pow_right ⟨-1, 1, by norm_num⟩
  rcases hg with hg | hg
  · have hle := Int.le_of_dvd (by omega) (cop.mul_dvd hodd.1 hg)
    rw [pow_succ] at hle
    linarith
  · have hle := Int.le_of_dvd (by omega) (cop.mul_dvd hodd.2 hg)
    rw [pow_succ] at hle
    linarith

theorem regime_prime {m n : ℤ} {k : ℕ} (hm : m ∣ Tc^[k] (6 * n) - 1 ∨ m ∣ Tc^[k] (6 * n) + 1)
    (h1 : 1 < |m|) (h2 : |m| < (6 * 3 ^ k - 1) ^ 2) : Prime m := by
  rw [Int.prime_iff_natAbs_prime]
  have eN : ((m.natAbs : ℕ) : ℤ) = |m| := Int.natCast_natAbs m
  have hN1 : m.natAbs ≠ 1 := by
    intro h; rw [h] at eN; push_cast at eN; linarith
  have hp := Nat.minFac_prime hN1
  have hleg : ∀ r : ℕ, r.Prime → r ∣ m.natAbs → (6 * 3 ^ k - 1 : ℤ) ≤ r := by
    intro r hr hrN
    have : Fact r.Prime := ⟨hr⟩
    have hrm : (r : ℤ) ∣ m := Int.natCast_dvd.mpr hrN
    exact prime_floor r n k (hm.imp (hrm.trans ·) (hrm.trans ·))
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
    have h3 : (0 : ℤ) + 1 ≤ 3 ^ k := Int.add_one_le_iff.mpr (by positivity)
    have hF0 : (0 : ℤ) ≤ 6 * 3 ^ k - 1 := by linarith
    have hprod : (6 * 3 ^ k - 1 : ℤ) ^ 2 ≤ ((m.natAbs : ℕ) : ℤ) := by
      rw [hc]
      push_cast
      rw [sq]
      exact mul_le_mul hF1 (hF2.trans hrc) hF0 (by positivity)
    linarith

theorem member_gt {y : ℤ} (hy : y ≠ 0) : 1 < |1 - 6 * y| ∧ 1 < |1 + 6 * y| := by
  constructor
  · rcases abs_cases (1 - 6 * y) with ⟨h, _⟩ | ⟨h, _⟩ <;> rw [h] <;> omega
  · rcases abs_cases (1 + 6 * y) with ⟨h, _⟩ | ⟨h, _⟩ <;> rw [h] <;> omega

theorem twin_cert {y n n' : ℤ} {k k' : ℕ} (hy : y ≠ 0)
    (h1 : (1 - 6 * y) ∣ Tc^[k] (6 * n) - 1 ∨ (1 - 6 * y) ∣ Tc^[k] (6 * n) + 1)
    (hs1 : |1 - 6 * y| < (6 * 3 ^ k - 1) ^ 2)
    (h2 : (1 + 6 * y) ∣ Tc^[k'] (6 * n') - 1 ∨ (1 + 6 * y) ∣ Tc^[k'] (6 * n') + 1)
    (hs2 : |1 + 6 * y| < (6 * 3 ^ k' - 1) ^ 2) : twinBase |y| := by
  have p1 := regime_prime h1 (member_gt hy).1 hs1
  have p2 := regime_prime h2 (member_gt hy).2 hs2
  unfold twinBase
  rcases abs_cases y with ⟨ha, _⟩ | ⟨ha, _⟩ <;> rw [ha]
  · refine ⟨?_, ?_⟩
    · rw [show 6 * y - 1 = -(1 - 6 * y) by ring]; exact p1.neg
    · rw [show 6 * y + 1 = 1 + 6 * y by ring]; exact p2
  · refine ⟨?_, ?_⟩
    · rw [show 6 * -y - 1 = -(1 + 6 * y) by ring]; exact p2.neg
    · rw [show 6 * -y + 1 = 1 - 6 * y by ring]; exact p1

theorem unit_class (M : ℤ) (N : ℕ) (hN : N ≠ 0)
    (h : ∀ p : ℕ, p.Prime → p ∣ N → M ∣ (p : ℤ) - 1 ∨ M ∣ (p : ℤ) + 1) :
    M ∣ (N : ℤ) - 1 ∨ M ∣ (N : ℤ) + 1 := by
  induction N using Nat.recOnMul with
  | zero => exact absurd rfl hN
  | one => left; simp
  | prime p hp => exact h p hp dvd_rfl
  | mul a b iha ihb =>
    have ha : a ≠ 0 := left_ne_zero_of_mul hN
    have hb : b ≠ 0 := right_ne_zero_of_mul hN
    have A := iha ha (fun p hp hpa => h p hp (hpa.trans (dvd_mul_right a b)))
    have B := ihb hb (fun p hp hpb => h p hp (hpb.trans (dvd_mul_left b a)))
    have key : ∀ s t : ℤ, M ∣ (a : ℤ) - s → M ∣ (b : ℤ) - t → M ∣ (a : ℤ) * b - s * t := by
      intro s t hs ht
      have e : (a : ℤ) * b - s * t = ((a : ℤ) - s) * b + s * ((b : ℤ) - t) := by ring
      rw [e]
      exact dvd_add (hs.mul_right _) (ht.mul_left _)
    have A' : M ∣ (a : ℤ) - 1 ∨ M ∣ (a : ℤ) - (-1) := by
      rcases A with A | A
      · exact Or.inl A
      · right; rwa [sub_neg_eq_add]
    have B' : M ∣ (b : ℤ) - 1 ∨ M ∣ (b : ℤ) - (-1) := by
      rcases B with B | B
      · exact Or.inl B
      · right; rwa [sub_neg_eq_add]
    push_cast
    rcases A' with A' | A' <;> rcases B' with B' | B'
    · left; have := key _ _ A' B'; rwa [mul_one] at this
    · right; have := key _ _ A' B'; rwa [mul_neg_one, sub_neg_eq_add] at this
    · right; have := key _ _ A' B'; rwa [neg_one_mul, sub_neg_eq_add] at this
    · left; have := key _ _ A' B'; rwa [neg_mul_neg, mul_one] at this

theorem leg_class {m n : ℤ} {k : ℕ} (hm : m ∣ Tc^[k] (6 * n) - 1 ∨ m ∣ Tc^[k] (6 * n) + 1) :
    (3 : ℤ) ^ (k + 1) ∣ m - 1 ∨ (3 : ℤ) ^ (k + 1) ∣ m + 1 := by
  obtain ⟨a, ha⟩ := six_tower n k
  have hm0 : m ≠ 0 := by
    rintro rfl
    rcases hm with h | h <;> rw [zero_dvd_iff, ha] at h <;> omega
  have hU := unit_class ((3 : ℤ) ^ (k + 1)) m.natAbs (Int.natAbs_ne_zero.mpr hm0)
    (fun p hp hpm => by
      have : Fact p.Prime := ⟨hp⟩
      have hpm' : (p : ℤ) ∣ m := Int.natCast_dvd.mpr hpm
      have hl : (p : ℤ) ∣ Tc^[k] (6 * n) - 1 ∨ (p : ℤ) ∣ Tc^[k] (6 * n) + 1 :=
        hm.imp (hpm'.trans ·) (hpm'.trans ·)
      exact gate_depth p (prime_five p n k hl) (6 * n) k hl)
  rcases Int.natAbs_eq m with e | e
  · rw [e]; exact hU
  · rw [e]
    rcases hU with h | h
    · right
      rw [show -((m.natAbs : ℕ) : ℤ) + 1 = -(((m.natAbs : ℕ) : ℤ) - 1) by ring]
      exact dvd_neg.mpr h
    · left
      rw [show -((m.natAbs : ℕ) : ℤ) - 1 = -(((m.natAbs : ℕ) : ℤ) + 1) by ring]
      exact dvd_neg.mpr h

theorem leg_column {y n : ℤ} {k : ℕ}
    (h : (1 - 6 * y) ∣ Tc^[k] (6 * n) - 1 ∨ (1 - 6 * y) ∣ Tc^[k] (6 * n) + 1) : (3 : ℤ) ^ k ∣ y := by
  rcases leg_class h with h3 | h3
  · have e : (1 - 6 * y) - 1 = 3 * (-(2 * y)) := by ring
    rw [e, pow_succ, mul_comm _ (3 : ℤ)] at h3
    have h' := (mul_dvd_mul_iff_left (by norm_num : (3 : ℤ) ≠ 0)).mp h3
    rw [dvd_neg] at h'
    exact (IsCoprime.pow_left ⟨1, -1, by norm_num⟩ : IsCoprime ((3 : ℤ) ^ k) 2).dvd_of_dvd_mul_left h'
  · exfalso
    have : (3 : ℤ) ∣ (1 - 6 * y) + 1 := (dvd_pow_self (3 : ℤ) (Nat.succ_ne_zero k)).trans h3
    omega

theorem deep_row (q : ℕ) [hp : Fact q.Prime] (h5 : 5 ≤ q) {ε : ℤ} (hε : ε = 1 ∨ ε = -1) (k : ℕ)
    (hd : (3 : ℤ) ^ (k + 1) ∣ (q : ℤ) - ε) : ∃ n : ℤ, (q : ℤ) ∣ Tc^[k] (6 * n) + 1 := by
  have : NeZero (((3 ^ (k + 1) : ℕ)) : ZMod q) := ⟨by
    rw [Ne, ZMod.natCast_eq_zero_iff]
    intro h3
    have := Nat.le_of_dvd (by norm_num) (hp.out.dvd_of_dvd_pow h3)
    omega⟩
  obtain ⟨s, hs⟩ := HasEnoughRootsOfUnity.exists_primitiveRoot (AlgebraicClosure (ZMod q)) (3 ^ (k + 1))
  have hs0 : s ≠ 0 := hs.ne_zero (by positivity)
  obtain ⟨c, hc⟩ := hd
  have hc0 : 0 ≤ c := by
    by_contra hneg
    have hlt : c < 0 := not_le.mp hneg
    have h3 : (0 : ℤ) < 3 ^ (k + 1) := by positivity
    have hmn := mul_neg_of_pos_of_neg h3 hlt
    have h5' : (5 : ℤ) ≤ q := by exact_mod_cast h5
    rcases hε with rfl | rfl <;> linarith
  have hN : ((3 ^ (k + 1) * c.toNat : ℕ) : ℤ) = q - ε := by
    push_cast
    rw [Int.toNat_of_nonneg hc0, hc]
  have hsN : s ^ (3 ^ (k + 1) * c.toNat) = 1 := by rw [pow_mul, hs.pow_eq_one, one_pow]
  obtain ⟨X, hX⟩ := torus_trace_int q hε _ hN s hsN
  have hω3 : (s ^ 3 ^ k) ^ 3 = 1 := by rw [← pow_mul, ← pow_succ, hs.pow_eq_one]
  have hω1 : s ^ 3 ^ k ≠ 1 := by
    apply hs.pow_ne_one_of_pos_of_lt (by positivity)
    have : 3 ^ (k + 1) = 3 ^ k * 3 := pow_succ 3 k
    have : 0 < 3 ^ k := by positivity
    omega
  have hq0 : (s ^ 3 ^ k) ^ 2 + s ^ 3 ^ k + 1 = 0 := by
    have h' : (s ^ 3 ^ k - 1) * ((s ^ 3 ^ k) ^ 2 + s ^ 3 ^ k + 1) = 0 := by linear_combination hω3
    rcases mul_eq_zero.mp h' with h | h
    · exact absurd (sub_eq_zero.mp h) hω1
    · exact h
  have hinv : s⁻¹ ^ 3 ^ k = (s ^ 3 ^ k) ^ 2 := by
    rw [inv_pow]
    apply inv_eq_of_mul_eq_one_right
    linear_combination hω3
  have hT : (q : ℤ) ∣ Tc^[k] X + 1 := by
    rw [level_lucas]
    apply (closure_cast_zero q _).1
    push_cast
    rw [lucV_field X s hs0 hX, hinv]
    linear_combination hq0
  have h6 : ¬ q ∣ 6 := by
    intro h
    have := Nat.le_of_dvd (by norm_num) h
    interval_cases q
    · omega
    · exact absurd hp.out (by norm_num)
  have hcop : IsCoprime (q : ℤ) 6 := by
    have := Nat.isCoprime_iff_coprime.mpr ((Nat.Prime.coprime_iff_not_dvd hp.out).2 h6)
    exact_mod_cast this
  obtain ⟨a, b, hab⟩ := hcop
  refine ⟨b * X, ?_⟩
  have hdq : (q : ℤ) ∣ 6 * (b * X) - X := ⟨-(a * X), by linear_combination X * hab⟩
  have ht := tc_iter_dvd_sub (q : ℤ) _ _ hdq k
  have := dvd_add ht hT
  rwa [show Tc^[k] (6 * (b * X)) - Tc^[k] X + (Tc^[k] X + 1) = Tc^[k] (6 * (b * X)) + 1 by ring] at this

theorem deep_member {y : ℤ} {k : ℕ} (hp : Prime (1 + 6 * y)) (hk : (3 : ℤ) ^ k ∣ y) :
    ∃ n : ℤ, (1 + 6 * y) ∣ Tc^[k] (6 * n) + 1 := by
  have hq : Nat.Prime (1 + 6 * y).natAbs := Int.prime_iff_natAbs_prime.mp hp
  have : Fact (1 + 6 * y).natAbs.Prime := ⟨hq⟩
  have e : (((1 + 6 * y).natAbs : ℕ) : ℤ) = |1 + 6 * y| := Int.natCast_natAbs _
  have hy0 : y ≠ 0 := by
    rintro rfl
    exact hp.not_isUnit (by norm_num)
  have h5 : 5 ≤ (1 + 6 * y).natAbs := by
    have : (5 : ℤ) ≤ (((1 + 6 * y).natAbs : ℕ) : ℤ) := by
      rw [e]
      rcases abs_cases (1 + 6 * y) with ⟨h, _⟩ | ⟨h, _⟩ <;> rw [h] <;> omega
    exact_mod_cast this
  obtain ⟨c, hc⟩ := hk
  rcases abs_cases (1 + 6 * y) with ⟨ha, _⟩ | ⟨ha, _⟩
  · obtain ⟨n, hn⟩ := deep_row _ h5 (Or.inl rfl) k ⟨2 * c, by rw [e, ha, hc]; ring⟩
    rw [e, ha] at hn
    exact ⟨n, hn⟩
  · obtain ⟨n, hn⟩ := deep_row _ h5 (Or.inr rfl) k ⟨-(2 * c), by rw [e, ha, hc]; ring⟩
    rw [e, ha] at hn
    exact ⟨n, neg_dvd.mp hn⟩

theorem regime_twin_iff {y : ℤ} {k : ℕ} (hy : y ≠ 0) (hk : (3 : ℤ) ^ k ∣ y)
    (hs1 : |1 - 6 * y| < (6 * 3 ^ k - 1) ^ 2) (hs2 : |1 + 6 * y| < (6 * 3 ^ k - 1) ^ 2) :
    (Prime (1 - 6 * y) ∧ Prime (1 + 6 * y)) ↔
      ((∃ n : ℤ, (1 - 6 * y) ∣ Tc^[k] (6 * n) - 1 ∨ (1 - 6 * y) ∣ Tc^[k] (6 * n) + 1) ∧
       (∃ n' : ℤ, (1 + 6 * y) ∣ Tc^[k] (6 * n') - 1 ∨ (1 + 6 * y) ∣ Tc^[k] (6 * n') + 1)) := by
  constructor
  · rintro ⟨p1, p2⟩
    refine ⟨?_, ?_⟩
    · have p1' : Prime (1 + 6 * -y) := by rw [show (1 : ℤ) + 6 * -y = 1 - 6 * y by ring]; exact p1
      obtain ⟨n, hn⟩ := deep_member p1' (dvd_neg.mpr hk)
      rw [show (1 : ℤ) + 6 * -y = 1 - 6 * y by ring] at hn
      exact ⟨n, Or.inr hn⟩
    · obtain ⟨n, hn⟩ := deep_member p2 hk
      exact ⟨n, Or.inr hn⟩
  · rintro ⟨⟨n, hn⟩, ⟨n', hn'⟩⟩
    exact ⟨regime_prime hn (member_gt hy).1 hs1, regime_prime hn' (member_gt hy).2 hs2⟩

/-- A regime row of level `k` of the base `n`: no prime in the hypotheses. -/
def certRow (n : ℤ) (k : ℕ) : Prop :=
  ∃ y : ℤ, y ≠ 0 ∧ |1 - 6 * y| < (6 * 3 ^ k - 1) ^ 2 ∧ |1 + 6 * y| < (6 * 3 ^ k - 1) ^ 2 ∧
    ((1 - 6 * y) ∣ Tc^[k] (6 * n) - 1 ∨ (1 - 6 * y) ∣ Tc^[k] (6 * n) + 1) ∧
    ∃ n' : ℤ, (1 + 6 * y) ∣ Tc^[k] (6 * n') - 1 ∨ (1 + 6 * y) ∣ Tc^[k] (6 * n') + 1

/-- The box in the regime: the base fixed, the level free, the certificate in place of primality. -/
def certFree (n : ℤ) : Prop := ∀ K : ℕ, ∃ k : ℕ, K ≤ k ∧ 1 ≤ k ∧ certRow n k

theorem cert_slot {n : ℤ} {k : ℕ} (h : certRow n k) : slotRow n k := by
  obtain ⟨y, hy, s1, s2, h1, n', h2⟩ := h
  exact ⟨y, regime_prime h1 (member_gt hy).1 s1, regime_prime h2 (member_gt hy).2 s2, h1⟩

theorem cert_level {n : ℤ} (h : certFree n) : levelFree n := by
  intro K
  obtain ⟨k, h1, h2, hc⟩ := h K
  exact ⟨k, h1, h2, cert_slot hc⟩

theorem cert_iff (n : ℤ) (k : ℕ) :
    certRow n k ↔ ∃ y : ℤ, y ≠ 0 ∧ |1 - 6 * y| < (6 * 3 ^ k - 1) ^ 2 ∧ |1 + 6 * y| < (6 * 3 ^ k - 1) ^ 2 ∧
      Prime (1 - 6 * y) ∧ Prime (1 + 6 * y) ∧
      ((1 - 6 * y) ∣ Tc^[k] (6 * n) - 1 ∨ (1 - 6 * y) ∣ Tc^[k] (6 * n) + 1) := by
  constructor
  · rintro ⟨y, hy, s1, s2, h1, n', h2⟩
    exact ⟨y, hy, s1, s2, regime_prime h1 (member_gt hy).1 s1, regime_prime h2 (member_gt hy).2 s2, h1⟩
  · rintro ⟨y, hy, s1, s2, p1, p2, h1⟩
    obtain ⟨n', hn'⟩ := deep_member p2 (leg_column h1)
    exact ⟨y, hy, s1, s2, h1, n', Or.inr hn'⟩

end LineS
