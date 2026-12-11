import LineSK81Dual

/-!
# Line S, K82: the mirror slot is the opposite leg shifted by the row

Signed legs of a level `Y`: `1 - Y` and `Y + 1`, summing to `2`. A row `q` (signed) of one leg with cofactor
`1 - 6t` (column `t`) has mirror slot `2 - q`.

* `slot_shift`, `slot_shift'`: the slot is the opposite leg shifted by `6 t q`: `2 - q = L_opp - 6 t q`.
* `opposite_slot`, `opposite_slot'`: a divisor `d` of the opposite leg, coprime to `6q`, divides the slot iff it
  divides the cofactor column `t`.
* `slot_prime_leg`: when `t = 0` (the leg is the row) the slot is the opposite leg.
* `slot_free`: at a fixed row `q` and a modulus `d` coprime to `q`, every residue of the base mod `d` occurs with
  `q` still a row at the same level; the tower and every Lucas value mod `d` are those of that residue.
-/

namespace LineS

theorem slot_shift {Y q t : ℤ} (h : 1 - Y = q * (1 - 6 * t)) : 2 - q = (Y + 1) - 6 * t * q := by
  linear_combination h

theorem slot_shift' {Y q t : ℤ} (h : Y + 1 = q * (1 - 6 * t)) : 2 - q = (1 - Y) - 6 * t * q := by
  linear_combination h

theorem opposite_slot {Y q t d : ℤ} (h : 1 - Y = q * (1 - 6 * t)) (hd : d ∣ Y + 1) (hc : IsCoprime d (6 * q)) :
    d ∣ 2 - q ↔ d ∣ t := by
  rw [slot_shift h]
  constructor
  · intro h2
    have h3 := dvd_sub hd h2
    rw [show Y + 1 - (Y + 1 - 6 * t * q) = 6 * q * t by ring] at h3
    exact hc.dvd_of_dvd_mul_left h3
  · intro ht
    exact dvd_sub hd (dvd_mul_of_dvd_left (dvd_mul_of_dvd_right ht 6) q)

theorem opposite_slot' {Y q t d : ℤ} (h : Y + 1 = q * (1 - 6 * t)) (hd : d ∣ 1 - Y) (hc : IsCoprime d (6 * q)) :
    d ∣ 2 - q ↔ d ∣ t := by
  rw [slot_shift' h]
  constructor
  · intro h2
    have h3 := dvd_sub hd h2
    rw [show 1 - Y - (1 - Y - 6 * t * q) = 6 * q * t by ring] at h3
    exact hc.dvd_of_dvd_mul_left h3
  · intro ht
    exact dvd_sub hd (dvd_mul_of_dvd_left (dvd_mul_of_dvd_right ht 6) q)

theorem slot_prime_leg {Y q t : ℤ} (h : 1 - Y = q * (1 - 6 * t)) (ht : t = 0) :
    2 - q = Y + 1 ∧ (Prime (2 - q) ↔ Prime (Y + 1)) := by
  have e : 2 - q = Y + 1 := by rw [slot_shift h, ht]; ring
  exact ⟨e, by rw [e]⟩

theorem slot_free {q d : ℤ} (hc : IsCoprime q d) (n0 r : ℤ) (k : ℕ) (s : ℤ) :
    ∃ n, (q ∣ Tc^[k] (6 * n) - s ↔ q ∣ Tc^[k] (6 * n0) - s) ∧
      (∀ (j : ℕ) (s' : ℤ), d ∣ Tc^[j] (6 * n) - s' ↔ d ∣ Tc^[j] (6 * r) - s') ∧
      (∀ m : ℕ, d ∣ lucV (6 * n) m - 2 ↔ d ∣ lucV (6 * r) m - 2) := by
  obtain ⟨n, h1, h2⟩ := crt_free hc n0 r
  refine ⟨n, row_class h1 k s, fun j s' => row_class h2 j s', fun m => ?_⟩
  have h6 : d ∣ 6 * n - 6 * r := by
    rw [show 6 * n - 6 * r = 6 * (n - r) by ring]
    exact dvd_mul_of_dvd_right h2 6
  have hd : d ∣ lucV (6 * n) m - lucV (6 * r) m := dvd_trans h6 (lucV_sub_dvd _ _ m)
  constructor
  · intro h
    have e : lucV (6 * r) m - 2 = (lucV (6 * n) m - 2) - (lucV (6 * n) m - lucV (6 * r) m) := by ring
    rw [e]
    exact dvd_sub h hd
  · intro h
    have e : lucV (6 * n) m - 2 = (lucV (6 * r) m - 2) + (lucV (6 * n) m - lucV (6 * r) m) := by ring
    rw [e]
    exact dvd_add h hd

end LineS
