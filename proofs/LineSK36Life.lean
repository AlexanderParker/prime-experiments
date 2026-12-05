import LineSK35Descent

/-!
# Line S, K36: the life of one alignment as rows are added

The machine `q` of `MirrorLegs`; `Aligned q n`: column `n` open on both legs.

* `rows_mono`, `aligned_mono`: a column aligned for a larger machine is aligned for a smaller one.
* `aligned_add_P`: the shift by `P` keeps the aligned set of the machine `q` (the carry of B2 at `j`).
* `blockers` (B1): a column aligned for `q` and struck for `q' ≥ q` is struck by a prime `p` with `q < p ≤ q'`
  dividing one of its numbers.
* `blocker_own_or_large` (B5): a prime `p > q` dividing an open number of the leg is the number itself or at most the
  number divided by `q + 1`: the cofactor is `1` or above `q`.
* `struck_eventually` (B6): every column `n ≥ 1` is struck in the machine `6 n + 1`.
* `unblockable`: a column aligned for a machine `z` with `6 n + 1 < (z + 1)^2` stays aligned for every machine below
  `6 n - 1`: no row can block it before its own rows.
* `root_iff_twin`: for the root machine `z` (`z^2 ≤ 6 n + 1 < (z + 1)^2`), column `n ≥ 1` is aligned iff `6 n - 1` and
  `6 n + 1` are prime.
-/

namespace MirrorLegs

theorem rows_mono {q q' : ℕ} (h : q ≤ q') : rows q ⊆ rows q' := by
  intro p hp
  obtain ⟨a, b, c⟩ := mem_rows.mp hp
  exact mem_rows.mpr ⟨a, le_trans b h, c⟩

theorem aligned_mono {q q' n : ℕ} (h : q ≤ q') (ha : Aligned q' n) : Aligned q n :=
  ⟨fun p hp => ha.1 p (rows_mono h hp), fun p hp => ha.2 p (rows_mono h hp)⟩

/-- The shift by `P` keeps the aligned set. -/
theorem aligned_add_P {q n : ℕ} : Aligned q (n + P q) ↔ Aligned q n := by
  have key : ∀ e : ℤ, ∀ p ∈ rows q, ((p : ℤ) ∣ leg e (n + P q) ↔ (p : ℤ) ∣ leg e n) := by
    intro e p hp
    have h6 : (p : ℤ) ∣ 6 * (P q : ℤ) := dvd_mul_of_dvd_right (row_dvd_P hp) 6
    have hl : leg e (n + P q) = leg e n + 6 * (P q : ℤ) := by unfold leg; push_cast; ring
    rw [hl]
    exact dvd_add_left h6
  constructor
  · rintro ⟨h1, h2⟩
    exact ⟨fun p hp hd => h1 p hp ((key _ p hp).mpr hd), fun p hp hd => h2 p hp ((key _ p hp).mpr hd)⟩
  · rintro ⟨h1, h2⟩
    exact ⟨fun p hp hd => h1 p hp ((key _ p hp).mp hd), fun p hp hd => h2 p hp ((key _ p hp).mp hd)⟩

/-- B1: who can block. -/
theorem blockers {q q' n : ℕ} (ha : Aligned q n) (hb : ¬ Aligned q' n) :
    ∃ p, p.Prime ∧ q < p ∧ p ≤ q' ∧ ((p : ℤ) ∣ leg (-1) n ∨ (p : ℤ) ∣ leg 1 n) := by
  by_contra hno
  simp only [not_exists, not_and, not_or] at hno
  apply hb
  constructor
  · intro p hp hd
    obtain ⟨h5, hpq', hpr⟩ := mem_rows.mp hp
    by_cases hpq : p ≤ q
    · exact ha.1 p (mem_rows.mpr ⟨h5, hpq, hpr⟩) hd
    · exact (hno p hpr (by omega) hpq').1 hd
  · intro p hp hd
    obtain ⟨h5, hpq', hpr⟩ := mem_rows.mp hp
    by_cases hpq : p ≤ q
    · exact ha.2 p (mem_rows.mpr ⟨h5, hpq, hpr⟩) hd
    · exact (hno p hpr (by omega) hpq').2 hd

/-- B5: a prime above `q` dividing an open number of the leg is the number itself, or the cofactor is above `q`. -/
theorem blocker_own_or_large {e : ℤ} (he : e = 1 ∨ e = -1) {q n p : ℕ} (hn : 1 ≤ n)
    (ho : IsOpen q (leg e n)) (hd : (p : ℤ) ∣ leg e n) :
    leg e n = p ∨ (p : ℤ) * ((q : ℤ) + 1) ≤ leg e n := by
  have hpos : (0 : ℤ) < leg e n := by have := leg_pos he hn; omega
  set N := (leg e n).natAbs with hN
  have hNz : (N : ℤ) = leg e n := Int.natAbs_of_nonneg hpos.le
  have hNpos : 0 < N := by omega
  obtain ⟨m, hm⟩ : p ∣ N := Int.natCast_dvd.mp hd
  by_cases hm1 : m = 1
  · left
    rw [← hNz, hm, hm1, mul_one]
  · right
    have hm0 : m ≠ 0 := by
      rintro rfl
      rw [mul_zero] at hm
      omega
    have hr := Nat.minFac_prime hm1
    have hrm : m.minFac ∣ m := Nat.minFac_dvd m
    have hrN : ((m.minFac : ℕ) : ℤ) ∣ leg e n := by
      rw [← hNz]
      exact Int.natCast_dvd_natCast.mpr (hm ▸ dvd_mul_of_dvd_right hrm p)
    have hge : q + 1 ≤ m.minFac := by
      by_contra hlt
      have hr2 : m.minFac ≠ 2 := by
        intro h2
        rw [h2] at hrN
        unfold leg at hrN
        push_cast at hrN
        rcases he with rfl | rfl <;> omega
      have hr3 : m.minFac ≠ 3 := by
        intro h3
        rw [h3] at hrN
        unfold leg at hrN
        push_cast at hrN
        rcases he with rfl | rfl <;> omega
      have h5 : 5 ≤ m.minFac := by
        have := hr.two_le
        by_contra hc
        have h4 : m.minFac = 4 := by omega
        rw [h4] at hr
        norm_num at hr
      exact ho m.minFac (mem_rows.mpr ⟨h5, by omega, hr⟩) hrN
    have hmle : m.minFac ≤ m := Nat.minFac_le (Nat.pos_of_ne_zero hm0)
    have hle : p * (q + 1) ≤ N := by
      rw [hm]
      exact Nat.mul_le_mul_left p (le_trans hge hmle)
    rw [← hNz]
    exact_mod_cast hle

/-- B6: every column `n ≥ 1` is struck in the machine `6 n + 1`. -/
theorem struck_eventually {n : ℕ} (hn : 1 ≤ n) : ¬ Aligned (6 * n + 1) n := by
  intro ha
  have hM1 : 6 * n + 1 ≠ 1 := by omega
  have hr := Nat.minFac_prime hM1
  have hrM : (6 * n + 1).minFac ∣ 6 * n + 1 := Nat.minFac_dvd _
  have hrle : (6 * n + 1).minFac ≤ 6 * n + 1 := Nat.minFac_le (by omega)
  have hr2 : (6 * n + 1).minFac ≠ 2 := by
    intro h
    rw [h] at hrM
    omega
  have hr3 : (6 * n + 1).minFac ≠ 3 := by
    intro h
    rw [h] at hrM
    omega
  have h5 : 5 ≤ (6 * n + 1).minFac := by
    have := hr.two_le
    by_contra hc
    have h4 : (6 * n + 1).minFac = 4 := by omega
    rw [h4] at hr
    norm_num at hr
  apply ha.2 (6 * n + 1).minFac (mem_rows.mpr ⟨h5, hrle, hr⟩)
  have h : (((6 * n + 1).minFac : ℕ) : ℤ) ∣ ((6 * n + 1 : ℕ) : ℤ) := Int.natCast_dvd_natCast.mpr hrM
  unfold leg
  push_cast at h ⊢
  exact h

/-- A column aligned for a machine `z` with its numbers below `(z + 1)^2` is aligned for every machine below its
own numbers: no row blocks it before its own rows. -/
theorem unblockable {z n : ℕ} (hn : 1 ≤ n) (ha : Aligned z n) (hw : 6 * (n : ℤ) + 1 < ((z : ℤ) + 1) ^ 2) :
    ∀ q : ℕ, (q : ℤ) < 6 * (n : ℤ) - 1 → Aligned q n :=
  fun _ hq => descent_aligned hn ha hw hq

/-- The root machine: column `n ≥ 1` is aligned for `z` with `z^2 ≤ 6 n + 1 < (z + 1)^2` iff its two numbers are
prime. -/
theorem root_iff_twin {z n : ℕ} (hn : 1 ≤ n) (hz : (z : ℤ) ^ 2 ≤ 6 * (n : ℤ) + 1)
    (hw : 6 * (n : ℤ) + 1 < ((z : ℤ) + 1) ^ 2) :
    Aligned z n ↔ (leg (-1) n).natAbs.Prime ∧ (leg 1 n).natAbs.Prime := by
  have hn' : (1 : ℤ) ≤ n := by exact_mod_cast hn
  have hzl : (z : ℤ) < leg (-1) n := by
    unfold leg
    by_contra hc
    have hc' : 6 * (n : ℤ) + -1 ≤ z := not_lt.mp hc
    have h0 : (0 : ℤ) ≤ 6 * n + -1 := by linarith
    have hsq := mul_le_mul hc' hc' h0 (by linarith)
    nlinarith
  rw [aligned_iff_twin hn hw]
  exact ⟨fun h => ⟨h.1, h.2.1⟩, fun h => ⟨h.1, h.2, hzl⟩⟩

end MirrorLegs
