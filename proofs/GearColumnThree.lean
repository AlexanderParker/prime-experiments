import Mathlib

/-!
# The three-tooth law of the gear columns (clean room node R.1.2, 2026-11-21)

The gear column of `p` is column `p`, the pair `(6p - 1, 6p + 1)`. Column `k` is open under
gear `h ≥ 5` exactly when `k` avoids the two tooth residues `±u_h`, `u_h = 6⁻¹ mod h`.
A gear column asks one more thing of the number `p`: that `p` itself is a gear, i.e. that `p`
avoids residue `0`. So the gear columns form a machine with three teeth per gear.

* `three_teeth`: for a prime `h ≥ 5` and every integer `p`,
  `h ∣ p (6p - 1)(6p + 1) ↔ p ≡ 0, 6⁻¹ or -6⁻¹ (mod h)`; `three_teeth_distinct`: the three
  residues are distinct.
* `one_tooth`: for `h = 2, 3` (a prime dividing `6`), `h ∣ p (6p - 1)(6p + 1) ↔ p ≡ 0`.
* `tooth_c_five`, `tooth_c_one`: in the gear's own parameter, `6⁻¹ ≡ (h + 1)/6` for
  `h ≡ 5 (mod 6)` and `-6⁻¹ ≡ (h - 1)/6` for `h ≡ 1 (mod 6)`: the tooth sits at the column
  that has `h` as a member.
* `window_law`: for `p ≥ 7`, `p`, `6p - 1`, `6p + 1` are all prime exactly when no prime `h`
  with `h² ≤ 6p + 1` divides `p (6p - 1)(6p + 1)`.
-/

namespace GearColumnThree

theorem six_ne_zero (h : ℕ) [Fact h.Prime] (h5 : 5 ≤ h) : (6 : ZMod h) ≠ 0 := by
  intro H
  have H' : ((6 : ℕ) : ZMod h) = 0 := by exact_mod_cast H
  rw [ZMod.natCast_eq_zero_iff] at H'
  have hle := Nat.le_of_dvd (by norm_num) H'
  have hp : h.Prime := Fact.out
  interval_cases h <;> revert hp H' <;> norm_num

theorem mul6_eq_one {h : ℕ} [Fact h.Prime] (h6 : (6 : ZMod h) ≠ 0) (x : ZMod h) :
    6 * x - 1 = 0 ↔ x = 6⁻¹ := by
  constructor
  · intro H
    have hx : x = 6⁻¹ * (6 * x) := by rw [← mul_assoc, inv_mul_cancel₀ h6, one_mul]
    rw [hx, sub_eq_zero.mp H, mul_one]
  · intro H
    rw [H, mul_inv_cancel₀ h6]; ring

theorem mul6_eq_neg_one {h : ℕ} [Fact h.Prime] (h6 : (6 : ZMod h) ≠ 0) (x : ZMod h) :
    6 * x + 1 = 0 ↔ x = -6⁻¹ := by
  constructor
  · intro H
    have hx : x = 6⁻¹ * (6 * x) := by rw [← mul_assoc, inv_mul_cancel₀ h6, one_mul]
    rw [hx, eq_neg_of_add_eq_zero_left H]; ring
  · intro H
    rw [H, mul_neg, mul_inv_cancel₀ h6]; ring

/-- The three-tooth law: gear `h ≥ 5` strikes the gear-column number `p` (at `p` itself or at a
member of its column) exactly at the residues `0, 6⁻¹, -6⁻¹`. -/
theorem three_teeth (h : ℕ) [Fact h.Prime] (h5 : 5 ≤ h) (p : ℤ) :
    (h : ℤ) ∣ p * (6 * p - 1) * (6 * p + 1) ↔
      (p : ZMod h) = 0 ∨ (p : ZMod h) = (6 : ZMod h)⁻¹ ∨ (p : ZMod h) = -(6 : ZMod h)⁻¹ := by
  have h6 := six_ne_zero h h5
  rw [← ZMod.intCast_zmod_eq_zero_iff_dvd]
  push_cast
  rw [mul_eq_zero, mul_eq_zero, mul6_eq_one h6, mul6_eq_neg_one h6, or_assoc]

/-- The three residues are distinct. -/
theorem three_teeth_distinct (h : ℕ) [Fact h.Prime] (h5 : 5 ≤ h) :
    (0 : ZMod h) ≠ (6 : ZMod h)⁻¹ ∧ (0 : ZMod h) ≠ -(6 : ZMod h)⁻¹ ∧
      (6 : ZMod h)⁻¹ ≠ -(6 : ZMod h)⁻¹ := by
  have h6 := six_ne_zero h h5
  have hi : (6 : ZMod h)⁻¹ ≠ 0 := inv_ne_zero h6
  have h2 : (2 : ZMod h) ≠ 0 := by
    intro H
    have H' : ((2 : ℕ) : ZMod h) = 0 := by exact_mod_cast H
    rw [ZMod.natCast_eq_zero_iff] at H'
    have := Nat.le_of_dvd (by norm_num) H'
    omega
  refine ⟨fun H => hi H.symm, fun H => hi (neg_eq_zero.mp H.symm), fun H => ?_⟩
  have : (2 : ZMod h) * (6 : ZMod h)⁻¹ = 0 := by linear_combination H
  rcases mul_eq_zero.mp this with h' | h'
  · exact h2 h'
  · exact hi h'

/-- Gears 2 and 3 have one tooth, at 0. -/
theorem one_tooth (h : ℕ) [Fact h.Prime] (hd : h ∣ 6) (p : ℤ) :
    (h : ℤ) ∣ p * (6 * p - 1) * (6 * p + 1) ↔ (p : ZMod h) = 0 := by
  have h6 : (6 : ZMod h) = 0 := by
    have : ((6 : ℕ) : ZMod h) = 0 := (ZMod.natCast_eq_zero_iff _ _).mpr hd
    exact_mod_cast this
  rw [← ZMod.intCast_zmod_eq_zero_iff_dvd]
  push_cast
  rw [h6]; simp

/-- The tooth in the gear's own parameter, `h ≡ 5 (mod 6)`: `6⁻¹ ≡ (h + 1)/6`. -/
theorem tooth_c_five (h : ℕ) [Fact h.Prime] (h5 : 5 ≤ h) (hm : h % 6 = 5) :
    (((h + 1) / 6 : ℕ) : ZMod h) = (6 : ZMod h)⁻¹ := by
  have h6 := six_ne_zero h h5
  have hc : 6 * ((h + 1) / 6) = h + 1 := Nat.mul_div_cancel' (by omega)
  have hc' : (6 : ZMod h) * (((h + 1) / 6 : ℕ) : ZMod h) = 1 := by
    have : ((6 * ((h + 1) / 6) : ℕ) : ZMod h) = ((h + 1 : ℕ) : ZMod h) := by rw [hc]
    push_cast at this
    rw [this, ZMod.natCast_self, zero_add]
  exact (mul6_eq_one h6 _).mp (by rw [hc', sub_self])

/-- The tooth in the gear's own parameter, `h ≡ 1 (mod 6)`: `-6⁻¹ ≡ (h - 1)/6`. -/
theorem tooth_c_one (h : ℕ) [Fact h.Prime] (h5 : 5 ≤ h) (hm : h % 6 = 1) :
    (((h - 1) / 6 : ℕ) : ZMod h) = -(6 : ZMod h)⁻¹ := by
  have h6 := six_ne_zero h h5
  have hc : 6 * ((h - 1) / 6) + 1 = h := by omega
  have hc' : (6 : ZMod h) * (((h - 1) / 6 : ℕ) : ZMod h) + 1 = 0 := by
    have : ((6 * ((h - 1) / 6) + 1 : ℕ) : ZMod h) = ((h : ℕ) : ZMod h) := by rw [hc]
    push_cast at this
    rw [this, ZMod.natCast_self]
  exact (mul6_eq_neg_one h6 _).mp hc'

theorem prime_of_no_small {m B : ℕ} (hm : 2 ≤ m) (hB : m ≤ B)
    (hno : ∀ h, h.Prime → h * h ≤ B → ¬ h ∣ m) : m.Prime := by
  by_contra hnp
  have hq : (Nat.minFac m).Prime := Nat.minFac_prime (by omega)
  have hsq : Nat.minFac m ^ 2 ≤ m := Nat.minFac_sq_le_self (by omega) hnp
  exact hno _ hq (by nlinarith) (Nat.minFac_dvd m)

/-- The window law of the three-tooth machine. -/
theorem window_law (p : ℕ) (hp7 : 7 ≤ p) :
    (p.Prime ∧ (6 * p - 1).Prime ∧ (6 * p + 1).Prime) ↔
      ∀ h, h.Prime → h * h ≤ 6 * p + 1 → ¬ h ∣ p * (6 * p - 1) * (6 * p + 1) := by
  constructor
  · rintro ⟨a, b, c⟩ h hh hsq hd
    rcases (Nat.Prime.dvd_mul hh).mp hd with hd | hd
    · rcases (Nat.Prime.dvd_mul hh).mp hd with hd | hd
      · have := (Nat.prime_dvd_prime_iff_eq hh a).mp hd
        subst this; nlinarith
      · have := (Nat.prime_dvd_prime_iff_eq hh b).mp hd
        have hm : 41 ≤ 6 * p - 1 := by omega
        have hm2 : 6 * p + 1 = (6 * p - 1) + 2 := by omega
        rw [this, hm2] at hsq; nlinarith
    · have := (Nat.prime_dvd_prime_iff_eq hh c).mp hd
      subst this; nlinarith
  · intro hno
    refine ⟨?_, ?_, ?_⟩
    · exact prime_of_no_small (by omega) (by omega)
        (fun h hh hs hd => hno h hh hs (Dvd.dvd.mul_right (Dvd.dvd.mul_right hd _) _))
    · exact prime_of_no_small (by omega) (by omega)
        (fun h hh hs hd => hno h hh hs (Dvd.dvd.mul_right (Dvd.dvd.mul_left hd _) _))
    · exact prime_of_no_small (by omega) le_rfl
        (fun h hh hs hd => hno h hh hs (Dvd.dvd.mul_left hd _))

end GearColumnThree
