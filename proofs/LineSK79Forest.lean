import LineSK78Private

/-!
# Line S, K79: a gear across the forest of bases

For a gear `d`, whether `d` is a row of base `m` depends only on `m` modulo `d` (`row_class`). The forest maps act on
that residue:

* tower map: `T^j (T^k X) = T^(k+j) X` (`tower_point_row`). A gear that the tower of `X` never reaches is a row of
  no tower point (`private_tower`).
* transfer `C_a`: `T^j (lucV x a) = lucV x (3^j a)` (`transfer_level`). For odd `a`, `lucV (6n) a` is a multiple of 6,
  i.e. a base (`six_odd`). A base congruent to the transfer modulo `d` has the transfer's rows (`transfer_row`).
-/

namespace LineS

theorem row_class {d m m' : ℤ} (h : d ∣ m - m') (j : ℕ) (s : ℤ) :
    d ∣ Tc^[j] (6 * m) - s ↔ d ∣ Tc^[j] (6 * m') - s := by
  have h6 : d ∣ 6 * m - 6 * m' := by
    rw [show 6 * m - 6 * m' = 6 * (m - m') by ring]
    exact dvd_mul_of_dvd_right h 6
  have hh := tc_iter_dvd_sub d _ _ h6 j
  constructor
  · intro h1
    have e : Tc^[j] (6 * m') - s = (Tc^[j] (6 * m) - s) - (Tc^[j] (6 * m) - Tc^[j] (6 * m')) := by ring
    rw [e]
    exact dvd_sub h1 hh
  · intro h1
    have e : Tc^[j] (6 * m) - s = (Tc^[j] (6 * m') - s) + (Tc^[j] (6 * m) - Tc^[j] (6 * m')) := by ring
    rw [e]
    exact dvd_add h1 hh

theorem tower_point_row (X : ℤ) (k j : ℕ) (d s : ℤ) :
    d ∣ Tc^[j] (Tc^[k] X) - s ↔ d ∣ Tc^[k + j] X - s := by
  rw [← Function.iterate_add_apply, Nat.add_comm]

theorem private_tower (X d : ℤ) (hp : ∀ i : ℕ, ¬ d ∣ Tc^[i] X - 1 ∧ ¬ d ∣ Tc^[i] X + 1) (k j : ℕ) :
    ¬ d ∣ Tc^[j] (Tc^[k] X) - 1 ∧ ¬ d ∣ Tc^[j] (Tc^[k] X) + 1 := by
  rw [show Tc^[j] (Tc^[k] X) = Tc^[k + j] X by rw [← Function.iterate_add_apply, Nat.add_comm]]
  exact hp (k + j)

theorem transfer_level (x : ℤ) (a j : ℕ) : Tc^[j] (lucV x a) = lucV x (3 ^ j * a) := by
  rw [level_lucas, lucV_comp]

theorem transfer_row {d m x : ℤ} (a : ℕ) (h : d ∣ 6 * m - lucV x a) (j : ℕ) (s : ℤ) :
    d ∣ Tc^[j] (6 * m) - s ↔ d ∣ lucV x (3 ^ j * a) - s := by
  rw [← transfer_level]
  have hh := tc_iter_dvd_sub d _ _ h j
  constructor
  · intro h1
    have e : Tc^[j] (lucV x a) - s = (Tc^[j] (6 * m) - s) - (Tc^[j] (6 * m) - Tc^[j] (lucV x a)) := by ring
    rw [e]
    exact dvd_sub h1 hh
  · intro h1
    have e : Tc^[j] (6 * m) - s = (Tc^[j] (lucV x a) - s) + (Tc^[j] (6 * m) - Tc^[j] (lucV x a)) := by ring
    rw [e]
    exact dvd_add h1 hh

theorem six_odd (n : ℤ) (i : ℕ) : (6 : ℤ) ∣ lucV (6 * n) (2 * i + 1) := by
  induction i with
  | zero => exact ⟨n, by simp [lucV]⟩
  | succ i ih =>
    rw [show 2 * (i + 1) + 1 = (2 * i + 1) + 2 by ring, lucV_step]
    exact dvd_sub (dvd_mul_of_dvd_left (dvd_mul_right 6 n) _) ih

end LineS
