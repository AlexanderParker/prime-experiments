import LineSK92Block

/-!
# Line S, K93: the laws that act on every gear at once

`dSet`: the centers with at least one composite member (the line without its twin centers).

* A1. `d_blocked`: `dSet` is blocked from 0 on. `d_classes`, `d_prime`: for a modulus `Q` and class `a` with `6 ∣ Q`,
  `6 ∣ a`, `dSet` meets the class above every bound, and with the member `M + c` prime whenever `a + c` is prime to `Q`
  (Dirichlet). `line_class_need`: a center of the line with `M + c` prime above `Q` has `a + c` prime to `Q`. So the line
  and `dSet` hold the same classes modulo every `Q`, with either member prime.
* A2. `twin_iff_gears`: both members of `6w` are prime iff every gear dividing a member has `q^2 > 6w + 1`.
* A3. `multiple_twin`: a center divisible by every gear `q` with `q^2 ≤ M + 1` is a twin center.
* A4. `side_clear` (from `gate_character`, K61), `basin_clear` (gears dividing `X^2 - 4`): the gears the side law
  clears from every level of the tower of `X` at once.
* Part 4. `stack_prime`, `stack_witness`, `stack_iff`: the side laws of the bases whose legs `m` divides clear every gear
  below `sqrt m` iff `m` is prime; the witnesses are level-0 bases built from the classes of `m`.
-/

namespace LineS

def dSet (M : ℤ) : Prop := (∃ w : ℤ, 1 ≤ w ∧ M = 6 * w) ∧ ¬ (Prime (M - 1) ∧ Prime (M + 1))

def stackCover (m : ℕ) : Prop :=
  ∀ q : ℕ, q.Prime → 5 ≤ q → q ^ 2 ≤ m → ∃ X : ℤ, ∃ k : ℕ,
    ((m : ℤ) ∣ Tc^[k] X - 1 ∨ (m : ℤ) ∣ Tc^[k] X + 1) ∧
      ((q : ℤ) ∣ X ^ 2 - 4 ∨ (¬ (q : ℤ) ∣ X ^ 2 - 4 ∧ ¬ (IsSquare (((X ^ 2 - 4 : ℤ)) : ZMod q) ↔ q % 3 = 1)))

theorem member_six {m : ℕ} {w c : ℤ} (hm : (m : ℤ) = 6 * w + c) (hc : c = 1 ∨ c = -1) : ¬ 2 ∣ m ∧ ¬ 3 ∣ m := by
  constructor
  · intro h
    have h' : ((2 : ℕ) : ℤ) ∣ (m : ℤ) := Int.natCast_dvd_natCast.mpr h
    rw [hm] at h'
    push_cast at h'
    omega
  · intro h
    have h' : ((3 : ℕ) : ℤ) ∣ (m : ℤ) := Int.natCast_dvd_natCast.mpr h
    rw [hm] at h'
    push_cast at h'
    omega

theorem minFac_ge_five {m : ℕ} (h2 : ¬ 2 ∣ m) (h3 : ¬ 3 ∣ m) (hm1 : m ≠ 1) : 5 ≤ m.minFac := by
  have hq := Nat.minFac_prime hm1
  have hd := Nat.minFac_dvd m
  have h2le := hq.two_le
  by_contra hlt
  have : m.minFac = 2 ∨ m.minFac = 3 ∨ m.minFac = 4 := by omega
  rcases this with e | e | e <;> rw [e] at hd
  · exact h2 hd
  · exact h3 hd
  · exact h2 ((by norm_num : 2 ∣ 4).trans hd)

theorem composite_strike {M w : ℤ} (hw : 1 ≤ w) (hM : M = 6 * w) {c : ℤ} (hc : c = 1 ∨ c = -1)
    (h : ¬ Prime (M + c)) : ∃ q, strikes q M := by
  have hpos : 0 ≤ M + c := by rcases hc with rfl | rfl <;> omega
  obtain ⟨m, hm⟩ : ∃ m : ℕ, (m : ℤ) = M + c := ⟨(M + c).toNat, Int.toNat_of_nonneg hpos⟩
  have hm5 : 5 ≤ m := by rcases hc with rfl | rfl <;> omega
  have hnp : ¬ m.Prime := fun hp => h (by rw [← hm]; exact Nat.prime_iff_prime_int.mp hp)
  have hm1 : m ≠ 1 := by omega
  obtain ⟨h2, h3⟩ := member_six (w := w) (c := c) (by rw [hm, hM]) hc
  have hq := Nat.minFac_prime hm1
  have h5 := minFac_ge_five h2 h3 hm1
  have hsq : ((m.minFac : ℕ) : ℤ) ^ 2 ≤ (m : ℤ) := by exact_mod_cast Nat.minFac_sq_le_self (by omega) hnp
  have hd : (m.minFac : ℤ) ∣ M + c := by rw [← hm]; exact Int.natCast_dvd_natCast.mpr (Nat.minFac_dvd m)
  refine ⟨m.minFac, hq, h5, ?_, ?_⟩
  · rw [hm] at hsq
    rcases hc with rfl | rfl <;> linarith
  · rcases hc with rfl | rfl
    · exact Or.inr hd
    · left
      rwa [← sub_eq_add_neg] at hd

theorem d_blocked : blockedFrom dSet 0 := by
  rintro M ⟨⟨w, hw, hM⟩, hnt⟩ -
  by_cases h1 : Prime (M - 1)
  · exact composite_strike hw hM (Or.inl rfl) (fun h2 => hnt ⟨h1, h2⟩)
  · exact composite_strike hw hM (Or.inr rfl) (by rwa [← sub_eq_add_neg])

theorem crt_pair {Q R : ℤ} (h : IsCoprime Q R) (a b : ℤ) : ∃ x s t : ℤ, x = a + Q * s ∧ x = b + R * t := by
  obtain ⟨u, v, huv⟩ := h
  exact ⟨a * (v * R) + b * (u * Q), u * (b - a), v * (a - b), by linear_combination a * huv,
    by linear_combination b * huv⟩

theorem sq_dvd_not_prime {r x : ℤ} (hr : 2 ≤ r) (h : r ^ 2 ∣ x) : ¬ Prime x := by
  obtain ⟨k, rfl⟩ := h
  intro hp
  rcases hp.irreducible.isUnit_or_isUnit (show r ^ 2 * k = r * (r * k) by ring) with hu | hu
  · rcases Int.isUnit_iff.mp hu with h | h <;> omega
  · rcases Int.isUnit_iff.mp hu with h | h
    · have := Int.eq_one_of_mul_eq_one_right (by omega) h
      omega
    · have := Int.eq_one_of_mul_eq_one_right (by omega) (show r * -k = 1 by rw [mul_neg, h]; norm_num)
      omega

theorem gear_above (B : ℤ) : ∃ r : ℕ, r.Prime ∧ 5 ≤ r ∧ B < r := by
  obtain ⟨r, hr, hp⟩ := Nat.exists_infinite_primes (B.toNat + 5)
  have := Int.self_le_toNat B
  exact ⟨r, hp, by omega, by omega⟩

theorem coprime_sq_gear {r : ℕ} (hr : r.Prime) {Q : ℤ} (hQ : 0 < Q) (hlt : Q < r) : IsCoprime Q ((r : ℤ) ^ 2) := by
  have hrp : Prime (r : ℤ) := Nat.prime_iff_prime_int.mp hr
  have : IsCoprime (r : ℤ) Q := (Irreducible.coprime_iff_not_dvd hrp.irreducible).mpr
    (fun hd => by have := Int.le_of_dvd hQ hd; omega)
  exact this.symm.pow_right

theorem pos_six {M : ℤ} (h6 : 6 ∣ M) (h : 0 < M) : ∃ w : ℤ, 1 ≤ w ∧ M = 6 * w := by
  obtain ⟨w, rfl⟩ := h6
  exact ⟨w, by omega, rfl⟩

theorem d_classes {Q a : ℤ} (hQ : 0 < Q) (h6Q : 6 ∣ Q) (h6a : 6 ∣ a) (N : ℤ) :
    ∃ M, dSet M ∧ N < M ∧ Q ∣ M - a := by
  obtain ⟨r, hr, hr5, hrQ⟩ := gear_above Q
  obtain ⟨x, s, t, hx1, hx2⟩ := crt_pair (coprime_sq_gear hr hQ hrQ) a (-1)
  obtain ⟨T, hT⟩ : ∃ T : ℤ, T = |x| + |N| + 1 := ⟨_, rfl⟩
  have hr5' : (5 : ℤ) ≤ r := by exact_mod_cast hr5
  have hR : (25 : ℤ) ≤ (r : ℤ) ^ 2 := by nlinarith
  have hQR : 1 ≤ Q * (r : ℤ) ^ 2 := by nlinarith
  have hT0 : 0 ≤ T := by rw [hT]; positivity
  have hbig : T ≤ Q * (r : ℤ) ^ 2 * T := by nlinarith
  have hx := neg_abs_le x
  have hN := le_abs_self N
  have hN0 := abs_nonneg N
  refine ⟨x + Q * (r : ℤ) ^ 2 * T, ⟨pos_six ?_ (by linarith), ?_⟩, by linarith, ⟨s + (r : ℤ) ^ 2 * T, by rw [hx1]; ring⟩⟩
  · rw [hx1]
    exact dvd_add (dvd_add h6a (dvd_mul_of_dvd_left h6Q s)) (dvd_mul_of_dvd_left (dvd_mul_of_dvd_left h6Q _) T)
  · rintro ⟨-, hp⟩
    exact sq_dvd_not_prime (r := (r : ℤ)) (by omega) ⟨t + Q * T, by rw [hx2]; ring⟩ hp

theorem d_prime {Q : ℕ} (hQ : 0 < Q) (h6Q : (6 : ℤ) ∣ Q) {a : ℤ} (h6a : 6 ∣ a) {c : ℤ} (hc : c = 1 ∨ c = -1)
    (hcop : IsCoprime (a + c) (Q : ℤ)) (N : ℤ) :
    ∃ M, dSet M ∧ N < M ∧ (Q : ℤ) ∣ M - a ∧ Prime (M + c) := by
  obtain ⟨r, hr, hr5, hrQ⟩ := gear_above Q
  have hQ' : (0 : ℤ) < Q := by exact_mod_cast hQ
  obtain ⟨x, s, t, hx1, hx2⟩ := crt_pair (coprime_sq_gear hr hQ' hrQ) (a + c) (2 * c)
  have hxc : IsCoprime x ((Q : ℤ) * (r : ℤ) ^ 2) := by
    have h1 : IsCoprime x (Q : ℤ) := by rw [hx1]; exact hcop.add_mul_left_left s
    have hr2 : IsCoprime (2 : ℤ) (r : ℤ) :=
      ((Irreducible.coprime_iff_not_dvd (Nat.prime_iff_prime_int.mp hr).irreducible).mpr
        (fun hd => by have := Int.le_of_dvd (by norm_num) hd; omega)).symm
    have hcr : IsCoprime c ((r : ℤ) ^ 2) := by
      rcases hc with rfl | rfl
      · exact isCoprime_one_left
      · exact isCoprime_one_left.neg_left
    have h2 : IsCoprime x ((r : ℤ) ^ 2) := by
      rw [hx2]; exact (hr2.pow_right.mul_left hcr).add_mul_left_left t
    exact h1.mul_right h2
  have hmod0 : Q * r ^ 2 ≠ 0 := Nat.mul_ne_zero (by omega) (pow_ne_zero 2 (by omega))
  have hxc' : IsCoprime x (((Q * r ^ 2 : ℕ)) : ℤ) := by push_cast; exact hxc
  obtain ⟨p, hpN, hp, hmod⟩ := Nat.forall_exists_prime_gt_and_zmodEq (N.toNat + 2) hmod0 hxc'
  have hd := hmod.symm.dvd
  push_cast at hd
  obtain ⟨k, hk⟩ := hd
  have hp1 : ((N.toNat + 2 : ℕ) : ℤ) < p := by exact_mod_cast hpN
  push_cast at hp1
  have hNt := Int.self_le_toNat N
  refine ⟨(p : ℤ) - c, ⟨pos_six ?_ (by rcases hc with rfl | rfl <;> omega), ?_⟩,
    by rcases hc with rfl | rfl <;> omega, ⟨s + (r : ℤ) ^ 2 * k, by linear_combination hk + hx1⟩, ?_⟩
  · have e : (p : ℤ) - c = a + (Q : ℤ) * (s + (r : ℤ) ^ 2 * k) := by linear_combination hk + hx1
    rw [e]
    exact dvd_add h6a (dvd_mul_of_dvd_left h6Q _)
  · rintro ⟨h1, h2⟩
    rcases hc with rfl | rfl
    · exact sq_dvd_not_prime (r := (r : ℤ)) (by omega) ⟨t + (Q : ℤ) * k, by linear_combination hk + hx2⟩ h1
    · exact sq_dvd_not_prime (r := (r : ℤ)) (by omega) ⟨t + (Q : ℤ) * k, by linear_combination hk + hx2⟩ h2
  · rw [sub_add_cancel]
    exact Nat.prime_iff_prime_int.mp hp

theorem line_class_need {Q a M c : ℤ} (hQ : 0 < Q) (hQa : Q ∣ M - a) (hp : Prime (M + c)) (hbig : Q < M + c) :
    IsCoprime (a + c) Q := by
  have h1 : IsCoprime (M + c) Q := (Irreducible.coprime_iff_not_dvd hp.irreducible).mpr
    (fun hd => by have := Int.le_of_dvd hQ hd; linarith)
  obtain ⟨k, hk⟩ := hQa
  have e : a + c = (M + c) + Q * (-k) := by linear_combination -hk
  rw [e]
  exact h1.add_mul_left_left (-k)

theorem prime_eq_gear {q : ℕ} (hq : q.Prime) {p : ℤ} (hp : Prime p) (hpos : 0 < p) (h : (q : ℤ) ∣ p) :
    (q : ℤ) = p := by
  have h1 : q ∣ p.natAbs := by
    have := Int.natAbs_dvd_natAbs.mpr h
    simpa using this
  have h2 := (Nat.prime_dvd_prime_iff_eq hq (Int.prime_iff_natAbs_prime.mp hp)).mp h1
  rw [h2, Int.natCast_natAbs, abs_of_pos hpos]

theorem twin_iff_gears {w : ℤ} (hw : 1 ≤ w) :
    (Prime (6 * w - 1) ∧ Prime (6 * w + 1)) ↔
      ∀ q : ℕ, q.Prime → 5 ≤ q → ((q : ℤ) ∣ 6 * w - 1 ∨ (q : ℤ) ∣ 6 * w + 1) → 6 * w + 1 < (q : ℤ) ^ 2 := by
  constructor
  · rintro ⟨h1, h2⟩ q hq h5 hd
    rcases hd with hd | hd
    · rw [prime_eq_gear hq h1 (by omega) hd]; nlinarith
    · rw [prime_eq_gear hq h2 (by omega) hd]; nlinarith
  · intro H
    by_contra hn
    obtain ⟨q, hq, h5, hsq, hd⟩ := d_blocked (6 * w) ⟨⟨w, hw, rfl⟩, hn⟩ (by omega)
    have := H q hq h5 hd
    linarith

theorem multiple_twin {w : ℤ} (hw : 1 ≤ w)
    (h : ∀ q : ℕ, q.Prime → 5 ≤ q → (q : ℤ) ^ 2 ≤ 6 * w + 1 → (q : ℤ) ∣ 6 * w) :
    Prime (6 * w - 1) ∧ Prime (6 * w + 1) := by
  refine (twin_iff_gears hw).mpr (fun q hq h5 hd => ?_)
  by_contra hle
  rw [not_lt] at hle
  have := nat_escape (by omega : 2 ≤ q) (h q hq h5 hle)
  rcases hd with hd | hd
  · exact this.1 hd
  · exact this.2 hd

theorem side_clear (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) (X : ℤ) (h4 : ¬ (q : ℤ) ∣ X ^ 2 - 4)
    (hs : ¬ (IsSquare (((X ^ 2 - 4 : ℤ)) : ZMod q) ↔ q % 3 = 1)) (k : ℕ) :
    ¬ (q : ℤ) ∣ Tc^[k] X - 1 ∧ ¬ (q : ℤ) ∣ Tc^[k] X + 1 := by
  obtain ⟨u, hu, hX⟩ := root_exists q h5 X
  exact ⟨fun hd => hs (gate_character q h5 X u hu hX k (Or.inl hd) h4),
    fun hd => hs (gate_character q h5 X u hu hX k (Or.inr hd) h4)⟩

theorem basin_clear {q : ℕ} (hq : q.Prime) (h5 : 5 ≤ q) (X : ℤ) (h4 : (q : ℤ) ∣ X ^ 2 - 4) (k : ℕ) :
    ¬ (q : ℤ) ∣ Tc^[k] X - 1 ∧ ¬ (q : ℤ) ∣ Tc^[k] X + 1 := by
  have hqp : Prime (q : ℤ) := Nat.prime_iff_prime_int.mp hq
  have hsplit : (q : ℤ) ∣ X - 2 ∨ (q : ℤ) ∣ X + 2 :=
    hqp.dvd_or_dvd (by rw [show (X - 2) * (X + 2) = X ^ 2 - 4 by ring]; exact h4)
  have small : ∀ d : ℤ, (d = 1 ∨ d = -1 ∨ d = 3 ∨ d = -3) → (q : ℤ) ∣ d → False := by
    intro d hd h
    have h' : q ∣ d.natAbs := by
      have := Int.natAbs_dvd_natAbs.mpr h
      simpa using this
    have hpos : 0 < d.natAbs := by rcases hd with rfl | rfl | rfl | rfl <;> norm_num
    have hle : d.natAbs ≤ 3 := by rcases hd with rfl | rfl | rfl | rfl <;> norm_num
    have := Nat.le_of_dvd hpos h'
    omega
  rcases hsplit with h2 | h2
  · have ht := tc_iter_dvd_sub (q : ℤ) X 2 h2 k
    rw [tc_iter_two] at ht
    constructor
    · intro hd
      exact small 1 (by norm_num) (by
        have := dvd_sub hd ht
        rwa [show Tc^[k] X - 1 - (Tc^[k] X - 2) = 1 by ring] at this)
    · intro hd
      exact small 3 (by norm_num) (by
        have := dvd_sub hd ht
        rwa [show Tc^[k] X + 1 - (Tc^[k] X - 2) = 3 by ring] at this)
  · have ht := tc_iter_dvd_sub (q : ℤ) X (-2) (by rwa [sub_neg_eq_add]) k
    rw [tc_iter_neg_two, sub_neg_eq_add] at ht
    constructor
    · intro hd
      exact small (-3) (by norm_num) (by
        have := dvd_sub hd ht
        rwa [show Tc^[k] X - 1 - (Tc^[k] X + 2) = -3 by ring] at this)
    · intro hd
      exact small (-1) (by norm_num) (by
        have := dvd_sub hd ht
        rwa [show Tc^[k] X + 1 - (Tc^[k] X + 2) = -1 by ring] at this)

theorem stack_prime {m : ℕ} (hm : 2 ≤ m) (h2 : ¬ 2 ∣ m) (h3 : ¬ 3 ∣ m) (hcov : stackCover m) : m.Prime := by
  by_contra hnp
  have hm1 : m ≠ 1 := by omega
  have hq := Nat.minFac_prime hm1
  have h5 := minFac_ge_five h2 h3 hm1
  have hsq := Nat.minFac_sq_le_self (by omega) hnp
  obtain ⟨X, k, hleg, hside⟩ := hcov _ hq h5 hsq
  have hqm : (m.minFac : ℤ) ∣ (m : ℤ) := Int.natCast_dvd_natCast.mpr (Nat.minFac_dvd m)
  have hqleg : (m.minFac : ℤ) ∣ Tc^[k] X - 1 ∨ (m.minFac : ℤ) ∣ Tc^[k] X + 1 :=
    hleg.imp hqm.trans hqm.trans
  rcases hside with h4 | ⟨h4, hs⟩
  · have := basin_clear hq h5 X h4 k
    rcases hqleg with h | h
    · exact this.1 h
    · exact this.2 h
  · have := Fact.mk hq
    have := side_clear m.minFac h5 X h4 hs k
    rcases hqleg with h | h
    · exact this.1 h
    · exact this.2 h

theorem stack_witness {m q : ℕ} (hm : m.Prime) (hq : q.Prime) (hmq : m ≠ q) :
    ∃ X : ℤ, (m : ℤ) ∣ Tc^[0] X - 1 ∧ (q : ℤ) ∣ X ^ 2 - 4 := by
  have hcop : IsCoprime (m : ℤ) (q : ℤ) := Nat.isCoprime_iff_coprime.mpr ((Nat.coprime_primes hm hq).mpr hmq)
  obtain ⟨x, s, t, h1, h2⟩ := crt_pair hcop 1 2
  exact ⟨x, ⟨s, by show x - 1 = (m : ℤ) * s; linear_combination h1⟩,
    ⟨t * (x + 2), by linear_combination (x + 2) * h2⟩⟩

theorem stack_iff {m : ℕ} (hm : 2 ≤ m) (h2 : ¬ 2 ∣ m) (h3 : ¬ 3 ∣ m) : m.Prime ↔ stackCover m := by
  constructor
  · intro hp q hq h5 hsq
    have hne : m ≠ q := by
      intro e
      subst e
      nlinarith
    obtain ⟨X, hX1, hX2⟩ := stack_witness hp hq hne
    exact ⟨X, 0, Or.inl hX1, Or.inl hX2⟩
  · exact stack_prime hm h2 h3

end LineS
