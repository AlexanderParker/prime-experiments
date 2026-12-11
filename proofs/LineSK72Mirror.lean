import LineSK71Reads

/-!
# Line S, K72: the forward half between two twin bases; the self class and the mirror class

Twin bases `m < n'`. The forward half: a gear `q = 6n' + ε` (prime, `q ≥ 5`) holds `6m` in its `ε`-half.

* `half_ls`: `halfIn q ε (6m)` iff `(9m^2 - 1 | q) = ε`; `9m^2 - 1 = AB`, `4AB = (6m - 2)(6m + 2)` is the product of
  the neighbors of `m`'s pair.
* `class_read`: two odd lower arguments congruent mod `4|a|` give the same symbol of `a`.
* `forward_classes`: `n'₁ ≡ n'₂ (mod 2(9m^2 - 1))` gives the same forward half at `6n'₁ + ε` and `6n'₂ + ε`: the
  forward half is a union of residue classes of `n'` modulo `18m^2 - 2`, set by the neighbors.
* `neighbor_member_coprime`: `36m^2 - 4` and `36m^2 - 1 = (6m - 1)(6m + 1)` are coprime (Bezout coefficients
  `-12m^2`, `12m^2 - 1`): the forward classes and the classes read at `m`'s own members are independent.
* `self_class`: `n' ≡ m (mod 2(9m^2 - 1))` puts `6m` in the half of both gears of `n'`: they read `AB` as `m`'s own
  member `6m + ε` reads it, where `4AB ≡ -3`.
* `mirror_class`: `n' ≡ -m (mod 2(9m^2 - 1))` keeps `6m` out of the half of both gears of `n'`.
-/

namespace LineS

theorem half_ls (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) {ε : ℤ} (hε : ε = 1 ∨ ε = -1) (m : ℤ)
    (hm : ¬ (q : ℤ) ∣ 9 * m ^ 2 - 1) :
    halfIn q ε (6 * m) ↔ legendreSym q (9 * m ^ 2 - 1) = ε := by
  have hc0 : (((9 * m ^ 2 - 1 : ℤ)) : ZMod q) ≠ 0 := by
    rw [Ne, ZMod.intCast_zmod_eq_zero_iff_dvd]; exact hm
  have h20 : ((2 : ℤ) : ZMod q) ≠ 0 := by
    rw [Ne, ZMod.intCast_zmod_eq_zero_iff_dvd]
    intro h
    have := Int.le_of_dvd (by norm_num) h
    omega
  have e4 : (6 * m) ^ 2 - 4 = 2 ^ 2 * (9 * m ^ 2 - 1) := by ring
  have h40 : ((((6 * m) ^ 2 - 4 : ℤ)) : ZMod q) ≠ 0 := by
    rw [e4, Int.cast_mul, Int.cast_pow]; exact mul_ne_zero (pow_ne_zero 2 h20) hc0
  have hls : legendreSym q ((6 * m) ^ 2 - 4) = legendreSym q (9 * m ^ 2 - 1) := by
    rw [e4, legendreSym.mul, legendreSym.sq_one' q h20, one_mul]
  have hnd : ¬ (q : ℤ) ∣ (6 * m) ^ 2 - 4 := by
    rw [← ZMod.intCast_zmod_eq_zero_iff_dvd]; exact h40
  have hsq : IsSquare ((((6 * m) ^ 2 - 4 : ℤ)) : ZMod q) ↔ legendreSym q (9 * m ^ 2 - 1) = 1 := by
    rw [← hls, legendreSym.eq_one_iff q h40]
  unfold halfIn
  constructor
  · rintro (h | ⟨he, hs⟩ | ⟨he, hs⟩)
    · exact absurd h hnd
    · rw [he]; exact hsq.mp hs
    · rw [he]
      rcases legendreSym.eq_one_or_neg_one q hc0 with h | h
      · exact absurd (hsq.mpr h) hs
      · exact h
  · intro h
    rcases hε with he | he
    · right; left; exact ⟨he, hsq.mpr (by rw [h, he])⟩
    · right; right
      refine ⟨he, fun hs => ?_⟩
      have := hsq.mp hs
      rw [h, he] at this; norm_num at this

theorem class_read (q : ℕ) [Fact q.Prime] (hq2 : q ≠ 2) (k : ℕ) (hk : Odd k) (a : ℤ)
    (h : ((4 * a.natAbs : ℕ) : ℤ) ∣ (k : ℤ) - q) : legendreSym q a = jacobiSym a k := by
  rw [jacobiSym.legendreSym.to_jacobiSym, jacobiSym.mod_right a ((Fact.out : q.Prime).odd_of_ne_two hq2),
    jacobiSym.mod_right a hk]
  congr 1
  exact Nat.modEq_iff_dvd.mpr h

theorem jac_four (c : ℤ) (k : ℕ) (hk : Odd k) : jacobiSym (4 * c) k = jacobiSym c k := by
  rw [show (4 : ℤ) * c = 2 ^ 2 * c by norm_num, jacobiSym.mul_left, jacobiSym.sq_one', one_mul]
  obtain ⟨t, ht⟩ := hk
  exact Int.isCoprime_iff_gcd_eq_one.mp ⟨-(t : ℤ), 1, by rw [ht]; push_cast; ring⟩

theorem forward_classes (q1 q2 : ℕ) [Fact q1.Prime] [Fact q2.Prime] (h51 : 5 ≤ q1) (h52 : 5 ≤ q2) {ε : ℤ}
    (hε : ε = 1 ∨ ε = -1) (m : ℤ) (hm : 1 ≤ m) (n1 n2 : ℤ) (hq1 : (q1 : ℤ) = 6 * n1 + ε)
    (hq2 : (q2 : ℤ) = 6 * n2 + ε) (hcl : 2 * (9 * m ^ 2 - 1) ∣ n1 - n2)
    (hc1 : ¬ (q1 : ℤ) ∣ 9 * m ^ 2 - 1) (hc2 : ¬ (q2 : ℤ) ∣ 9 * m ^ 2 - 1) :
    halfIn q1 ε (6 * m) ↔ halfIn q2 ε (6 * m) := by
  rw [half_ls q1 h51 hε m hc1, half_ls q2 h52 hε m hc2]
  have hc : (0 : ℤ) ≤ 9 * m ^ 2 - 1 := by nlinarith
  have e : legendreSym q1 (9 * m ^ 2 - 1) = legendreSym q2 (9 * m ^ 2 - 1) := by
    rw [class_read q1 (by omega) q2 ((Fact.out : q2.Prime).odd_of_ne_two (by omega)) _ ?_]
    · rw [jacobiSym.legendreSym.to_jacobiSym]
    · obtain ⟨t, ht⟩ := hcl
      push_cast
      rw [abs_of_nonneg hc]
      exact ⟨-3 * t, by rw [hq1, hq2]; linear_combination (-6) * ht⟩
  rw [e]

theorem neighbor_member_coprime (m : ℤ) : IsCoprime (36 * m ^ 2 - 4) (36 * m ^ 2 - 1) :=
  ⟨-12 * m ^ 2, 12 * m ^ 2 - 1, by ring⟩

theorem self_class (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) {ε : ℤ} (hε : ε = 1 ∨ ε = -1) (m : ℤ) (hm : 1 ≤ m)
    (n' : ℤ) (hq : (q : ℤ) = 6 * n' + ε) (hcl : 2 * (9 * m ^ 2 - 1) ∣ n' - m)
    (hqc : ¬ (q : ℤ) ∣ 9 * m ^ 2 - 1) : halfIn q ε (6 * m) := by
  rw [half_ls q h5 hε m hqc]
  have hc : (0 : ℤ) ≤ 9 * m ^ 2 - 1 := by nlinarith
  obtain ⟨k, hk⟩ : ∃ k : ℕ, (k : ℤ) = 6 * m + ε := ⟨_, Int.toNat_of_nonneg (by rcases hε with rfl | rfl <;> omega)⟩
  have hkodd : Odd k := by
    rw [Nat.odd_iff]; rcases hε with rfl | rfl <;> omega
  rw [class_read q (by omega) k hkodd _ ?_]
  · rw [← jac_four _ k hkodd]
    have e3 : jacobiSym (4 * (9 * m ^ 2 - 1)) k = jacobiSym (-3) k := by
      apply jacobiSym.mod_left'
      apply Int.ModEq.eq
      apply Int.modEq_iff_dvd.mpr
      rcases hε with rfl | rfl
      · exact ⟨-(6 * m - 1), by rw [hk]; ring⟩
      · exact ⟨-(6 * m + 1), by rw [hk]; ring⟩
    rw [e3, jacobiSym.mod_right _ hkodd]
    norm_num
    rcases hε with rfl | rfl
    · have : k % 12 = 1 ∨ k % 12 = 7 := by omega
      rcases this with h | h <;> rw [h] <;> norm_num
    · have : k % 12 = 5 ∨ k % 12 = 11 := by omega
      rcases this with h | h <;> rw [h] <;> norm_num
  · obtain ⟨t, ht⟩ := hcl
    push_cast
    rw [abs_of_nonneg hc]
    exact ⟨-3 * t, by rw [hk, hq]; linear_combination (-6) * ht⟩

theorem mirror_class (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) {ε : ℤ} (hε : ε = 1 ∨ ε = -1) (m : ℤ) (hm : 1 ≤ m)
    (n' : ℤ) (hq : (q : ℤ) = 6 * n' + ε) (hcl : 2 * (9 * m ^ 2 - 1) ∣ n' + m)
    (hqc : ¬ (q : ℤ) ∣ 9 * m ^ 2 - 1) : ¬ halfIn q ε (6 * m) := by
  rw [half_ls q h5 hε m hqc]
  have hc : (0 : ℤ) ≤ 9 * m ^ 2 - 1 := by nlinarith
  obtain ⟨p, hp⟩ : ∃ p : ℕ, (p : ℤ) = 6 * m - ε := ⟨_, Int.toNat_of_nonneg (by rcases hε with rfl | rfl <;> omega)⟩
  obtain ⟨k, hk⟩ : ∃ k : ℕ, (k : ℤ) = 4 * (9 * m ^ 2 - 1) - (6 * m - ε) :=
    ⟨_, Int.toNat_of_nonneg (by rcases hε with rfl | rfl <;> nlinarith)⟩
  have hk2 : k % 2 = 1 := by
    have hk' := hk; generalize m ^ 2 = s at hk'; rcases hε with rfl | rfl <;> omega
  have hp2 : p % 2 = 1 := by rcases hε with rfl | rfl <;> omega
  have hkodd : Odd k := Nat.odd_iff.mpr hk2
  have hpodd : Odd p := Nat.odd_iff.mpr hp2
  rw [class_read q (by omega) k hkodd _ ?_]
  · rw [← jac_four _ k hkodd]
    have e1 : jacobiSym (4 * (9 * m ^ 2 - 1)) k = jacobiSym (p : ℤ) k := by
      apply jacobiSym.mod_left'
      apply Int.ModEq.eq
      apply Int.modEq_iff_dvd.mpr
      exact ⟨-1, by rw [hk, hp]; ring⟩
    have e2 : jacobiSym (p : ℤ) k = jacobiSym (k : ℤ) p := by
      have hn : ¬ (k % 4 = 3 ∧ p % 4 = 3) := by
        have hk' := hk; generalize m ^ 2 = s at hk'
        intro h; rcases hε with rfl | rfl <;> omega
      rw [← jacobiSym.quadratic_reciprocity_if hk2 hp2]
      simp [hn]
    have e3 : jacobiSym (k : ℤ) p = jacobiSym (-3) p := by
      apply jacobiSym.mod_left'
      apply Int.ModEq.eq
      apply Int.modEq_iff_dvd.mpr
      rcases hε with rfl | rfl
      · exact ⟨-(6 * m), by rw [hk, hp]; ring⟩
      · exact ⟨-(6 * m - 2), by rw [hk, hp]; ring⟩
    rw [e1, e2, e3, jacobiSym.mod_right _ hpodd]
    norm_num
    rcases hε with rfl | rfl
    · have : p % 12 = 5 ∨ p % 12 = 11 := by omega
      rcases this with h | h <;> rw [h] <;> norm_num
    · have : p % 12 = 1 ∨ p % 12 = 7 := by omega
      rcases this with h | h <;> rw [h] <;> norm_num
  · obtain ⟨t, ht⟩ := hcl
    push_cast
    rw [abs_of_nonneg hc]
    exact ⟨1 - 3 * t, by rw [hk, hq]; linear_combination (-6) * ht⟩

end LineS
