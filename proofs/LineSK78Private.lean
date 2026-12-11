import LineSK77Split

/-!
# Line S, K78: a step target of a row against the base's own tower

A prime `d` of the mirror slot `1 + 6x` of a row `x` (a one-step target of `x`) pins the level value: `Y ≡ 12t - 1`
(minus leg) or `Y ≡ 1 - 12t` (plus leg) modulo `d` (K76). So the target's whole future on the tower is the `T`-orbit of
one residue:

* `target_leg_L`, `target_leg_R`: `d ∣ T^j Y - s ↔ d ∣ T^j (12t - 1) - s` (resp. `1 - 12t`), for every later level
  `j` and every offset `s`.
* `target_gate_L`, `target_gate_R`: if `Y = T^k X` and the target `d` (prime, `≥ 5`) divides a leg of the pinned orbit
  at step `j`, then `3^(k+j+1) ∣ d - 1` or `3^(k+j+1) ∣ d + 1` (the order law's gate, K59).
-/

namespace LineS

theorem target_leg_L {Y x t d s : ℤ} (hu : -(Y - 1) = (1 - 6 * x) * (1 - 6 * t)) (hd : d ∣ 1 + 6 * x) (j : ℕ) :
    d ∣ Tc^[j] Y - s ↔ d ∣ Tc^[j] (12 * t - 1) - s := by
  have hd' : d ∣ (1 - 6 * x) - 2 := by
    rw [show (1 - 6 * x) - 2 = -(1 + 6 * x) by ring, dvd_neg]
    exact hd
  have h := tc_iter_dvd_sub _ _ _ (hand_pin_L hu hd') j
  constructor
  · intro h1
    have e : Tc^[j] (12 * t - 1) - s = (Tc^[j] Y - s) - (Tc^[j] Y - Tc^[j] (12 * t - 1)) := by ring
    rw [e]
    exact dvd_sub h1 h
  · intro h1
    have e : Tc^[j] Y - s = (Tc^[j] (12 * t - 1) - s) + (Tc^[j] Y - Tc^[j] (12 * t - 1)) := by ring
    rw [e]
    exact dvd_add h1 h

theorem target_leg_R {Y x t d s : ℤ} (hu : Y + 1 = (1 - 6 * x) * (1 - 6 * t)) (hd : d ∣ 1 + 6 * x) (j : ℕ) :
    d ∣ Tc^[j] Y - s ↔ d ∣ Tc^[j] (1 - 12 * t) - s := by
  have hd' : d ∣ (1 - 6 * x) - 2 := by
    rw [show (1 - 6 * x) - 2 = -(1 + 6 * x) by ring, dvd_neg]
    exact hd
  have h := tc_iter_dvd_sub _ _ _ (hand_pin_R hu hd') j
  constructor
  · intro h1
    have e : Tc^[j] (1 - 12 * t) - s = (Tc^[j] Y - s) - (Tc^[j] Y - Tc^[j] (1 - 12 * t)) := by ring
    rw [e]
    exact dvd_sub h1 h
  · intro h1
    have e : Tc^[j] Y - s = (Tc^[j] (1 - 12 * t) - s) + (Tc^[j] Y - Tc^[j] (1 - 12 * t)) := by ring
    rw [e]
    exact dvd_add h1 h

theorem target_gate_L (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) {X Y x t : ℤ} (k j : ℕ) (hY : Y = Tc^[k] X)
    (hu : -(Y - 1) = (1 - 6 * x) * (1 - 6 * t)) (hd : (q : ℤ) ∣ 1 + 6 * x)
    (h : (q : ℤ) ∣ Tc^[j] (12 * t - 1) - 1 ∨ (q : ℤ) ∣ Tc^[j] (12 * t - 1) + 1) :
    (3 : ℤ) ^ (k + j + 1) ∣ (q : ℤ) - 1 ∨ (3 : ℤ) ^ (k + j + 1) ∣ (q : ℤ) + 1 := by
  have e : Tc^[j] Y = Tc^[k + j] X := by
    rw [hY, ← Function.iterate_add_apply, Nat.add_comm]
  apply gate_depth q h5 X (k + j)
  rcases h with h | h
  · left
    rw [← e]
    exact (target_leg_L hu hd j).mpr h
  · right
    rw [← e, show Tc^[j] Y + 1 = Tc^[j] Y - (-1) by ring]
    exact (target_leg_L hu hd j).mpr (by rw [show Tc^[j] (12 * t - 1) - -1 = Tc^[j] (12 * t - 1) + 1 by ring]; exact h)

theorem target_gate_R (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) {X Y x t : ℤ} (k j : ℕ) (hY : Y = Tc^[k] X)
    (hu : Y + 1 = (1 - 6 * x) * (1 - 6 * t)) (hd : (q : ℤ) ∣ 1 + 6 * x)
    (h : (q : ℤ) ∣ Tc^[j] (1 - 12 * t) - 1 ∨ (q : ℤ) ∣ Tc^[j] (1 - 12 * t) + 1) :
    (3 : ℤ) ^ (k + j + 1) ∣ (q : ℤ) - 1 ∨ (3 : ℤ) ^ (k + j + 1) ∣ (q : ℤ) + 1 := by
  have e : Tc^[j] Y = Tc^[k + j] X := by
    rw [hY, ← Function.iterate_add_apply, Nat.add_comm]
  apply gate_depth q h5 X (k + j)
  rcases h with h | h
  · left
    rw [← e]
    exact (target_leg_R hu hd j).mpr h
  · right
    rw [← e, show Tc^[j] Y + 1 = Tc^[j] Y - (-1) by ring]
    exact (target_leg_R hu hd j).mpr (by rw [show Tc^[j] (1 - 12 * t) - -1 = Tc^[j] (1 - 12 * t) + 1 by ring]; exact h)

end LineS
