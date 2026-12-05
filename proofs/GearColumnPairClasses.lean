import Mathlib
import GearColumnPairs
import GearColumnGenCheck

/-!
# The pair classes with rows 5, 7, 11, 13 (clean room node R.2.5, 2026-11-22)

`pair_5_7_le`, `pair_5_7_run`, `pair_11_13_le`, `pair_11_13_run`, `pair_small_k_le_five`,
`pair_small_k_five`, `pair_small_k_run_four`, `pair_small_k_run_five_exists`,
`pair_mid_k_le_three`, `pair_mid_k_run_three`. The finite checks over the periods 35 and 143
are in `GearColumnGenCheck`.
-/

namespace GearColumnRun

open GearColumnThree

theorem struck_emod (h : ℕ) (p c : ℤ) : Struck h (p + c) ↔ Struck h (p % h + c) := by
  have e : p + c = (p % h + c) + p / h * h := by
    have := Int.emod_add_ediv_mul p h
    linarith
  rw [e, struck_add_dvd (dvd_mul_left _ _)]

/-- Rows 5 and 7 never strike nine positions in a row. -/
theorem pair_5_7_le (p : ℤ) :
    ¬ (∀ i : ℕ, i < 9 → Struck 5 (p + i) ∨ Struck 7 (p + i)) := by
  intro H
  have hr0 : 0 ≤ p % 35 := Int.emod_nonneg p (by norm_num)
  have hr1 : p % 35 < 35 := Int.emod_lt_of_pos p (by norm_num)
  apply pair_5_7_le_nat (p % 35).toNat (by omega)
  intro i hi
  have hc : ((p % 35).toNat : ℤ) = p % 35 := Int.toNat_of_nonneg hr0
  rw [hc]
  have e : p + i = (p % 35 + i) + p / 35 * 35 := by
    have := Int.emod_add_ediv_mul p 35
    linarith
  have d5 : ((5 : ℕ) : ℤ) ∣ p / 35 * 35 := ⟨p / 35 * 7, by push_cast; ring⟩
  have d7 : ((7 : ℕ) : ℤ) ∣ p / 35 * 35 := ⟨p / 35 * 5, by push_cast; ring⟩
  rcases H i hi with H' | H'
  · left; rw [e, struck_add_dvd d5] at H'; exact H'
  · right; rw [e, struck_add_dvd d7] at H'; exact H'

/-- Rows 11 and 13 never strike seven positions in a row. -/
theorem pair_11_13_le (p : ℤ) :
    ¬ (∀ i : ℕ, i < 7 → Struck 11 (p + i) ∨ Struck 13 (p + i)) := by
  intro H
  have hr0 : 0 ≤ p % 143 := Int.emod_nonneg p (by norm_num)
  have hr1 : p % 143 < 143 := Int.emod_lt_of_pos p (by norm_num)
  apply pair_11_13_le_nat (p % 143).toNat (by omega)
  intro i hi
  have hc : ((p % 143).toNat : ℤ) = p % 143 := Int.toNat_of_nonneg hr0
  rw [hc]
  have e : p + i = (p % 143 + i) + p / 143 * 143 := by
    have := Int.emod_add_ediv_mul p 143
    linarith
  have d11 : ((11 : ℕ) : ℤ) ∣ p / 143 * 143 := ⟨p / 143 * 13, by push_cast; ring⟩
  have d13 : ((13 : ℕ) : ℤ) ∣ p / 143 * 143 := ⟨p / 143 * 11, by push_cast; ring⟩
  rcases H i hi with H' | H'
  · left; rw [e, struck_add_dvd d11] at H'; exact H'
  · right; rw [e, struck_add_dvd d13] at H'; exact H'

/-- Row 5 or 7 with a row `k ≥ 11`: no struck run of six. -/
theorem pair_small_k_le_five (h k : ℕ) [Fact k.Prime] (hh : h = 5 ∨ h = 7) (hk : 11 ≤ k)
    (p : ℤ) : ¬ (∀ i : ℕ, i < 6 → Struck h (p + i) ∨ Struck k (p + i)) := by
  intro H
  have nk := row_no_two k hk
  -- positions i with Struck h false must be struck by k
  have get : ∀ i : ℕ, i < 6 → ¬ Struck h (p % h + i) → Struck k (p + i) := by
    intro i hi hn
    rcases H i hi with H' | H'
    · exact absurd ((struck_emod h p i).mp H') hn
    · exact H'
  have adj : ∀ i : ℕ, i + 1 < 6 → ¬ Struck h (p % h + i) → ¬ Struck h (p % h + (i + 1 : ℕ)) →
      False := by
    intro i hi h1 h2
    have a := get i (by omega) h1
    have b := get (i + 1) hi h2
    apply nk (p + i)
    refine ⟨a, ?_⟩
    have : p + (i : ℤ) + 1 = p + ((i + 1 : ℕ) : ℤ) := by push_cast; ring
    rw [this]; exact b
  rcases hh with rfl | rfl
  · have hr0 : 0 ≤ p % (5 : ℕ) := Int.emod_nonneg p (by norm_num)
    have hr1 : p % (5 : ℕ) < 5 := Int.emod_lt_of_pos p (by norm_num)
    generalize p % (5 : ℕ) = r at *
    interval_cases r
    · exact adj 2 (by norm_num) (by decide) (by decide)
    · exact adj 1 (by norm_num) (by decide) (by decide)
    · exact adj 0 (by norm_num) (by decide) (by decide)
    · exact adj 4 (by norm_num) (by decide) (by decide)
    · exact adj 3 (by norm_num) (by decide) (by decide)
  · have hr0 : 0 ≤ p % (7 : ℕ) := Int.emod_nonneg p (by norm_num)
    have hr1 : p % (7 : ℕ) < 7 := Int.emod_lt_of_pos p (by norm_num)
    generalize p % (7 : ℕ) = r at *
    interval_cases r
    · exact adj 2 (by norm_num) (by decide) (by decide)
    · exact adj 1 (by norm_num) (by decide) (by decide)
    · exact adj 0 (by norm_num) (by decide) (by decide)
    · exact adj 0 (by norm_num) (by decide) (by decide)
    · exact adj 0 (by norm_num) (by decide) (by decide)
    · exact adj 4 (by norm_num) (by decide) (by decide)
    · exact adj 3 (by norm_num) (by decide) (by decide)

/-- Row 5 or 7 with a row `k ≥ 11`: a struck run of five forces `k = 11, 13` or `23`. -/
theorem pair_small_k_five (h k : ℕ) [Fact k.Prime] (hh : h = 5 ∨ h = 7) (hk : 11 ≤ k)
    (p : ℤ) (H : ∀ i : ℕ, i < 5 → Struck h (p + i) ∨ Struck k (p + i)) :
    k = 11 ∨ k = 13 ∨ k = 23 := by
  have nk := row_no_two k hk
  have get : ∀ i : ℕ, i < 5 → ¬ Struck h (p % h + i) → Struck k (p + i) := by
    intro i hi hn
    rcases H i hi with H' | H'
    · exact absurd ((struck_emod h p i).mp H') hn
    · exact H'
  have adj : ∀ i : ℕ, i + 1 < 5 → ¬ Struck h (p % h + i) → ¬ Struck h (p % h + (i + 1 : ℕ)) →
      False := by
    intro i hi h1 h2
    have a := get i (by omega) h1
    have b := get (i + 1) hi h2
    apply nk (p + i)
    refine ⟨a, ?_⟩
    have : p + (i : ℤ) + 1 = p + ((i + 1 : ℕ) : ℤ) := by push_cast; ring
    rw [this]; exact b
  have ends : ¬ Struck h (p % h + (0 : ℕ)) → ¬ Struck h (p % h + (4 : ℕ)) →
      k = 11 ∨ k = 13 ∨ k = 23 := by
    intro h0 h4
    have a := get 0 (by norm_num) h0
    have b := get 4 (by norm_num) h4
    by_contra hne
    push Not at hne
    apply row_no_gap_four k hk hne (p + 2)
    constructor
    · rw [show p + 2 - 2 = p + ((0 : ℕ) : ℤ) by push_cast; ring]; exact a
    · rw [show p + 2 + 2 = p + ((4 : ℕ) : ℤ) by push_cast; ring]; exact b
  rcases hh with rfl | rfl
  · have hr0 : 0 ≤ p % (5 : ℕ) := Int.emod_nonneg p (by norm_num)
    have hr1 : p % (5 : ℕ) < 5 := Int.emod_lt_of_pos p (by norm_num)
    generalize p % (5 : ℕ) = r at *
    interval_cases r
    · exact (adj 2 (by norm_num) (by decide) (by decide)).elim
    · exact (adj 1 (by norm_num) (by decide) (by decide)).elim
    · exact (adj 0 (by norm_num) (by decide) (by decide)).elim
    · exact ends (by decide) (by decide)
    · exact (adj 3 (by norm_num) (by decide) (by decide)).elim
  · have hr0 : 0 ≤ p % (7 : ℕ) := Int.emod_nonneg p (by norm_num)
    have hr1 : p % (7 : ℕ) < 7 := Int.emod_lt_of_pos p (by norm_num)
    generalize p % (7 : ℕ) = r at *
    interval_cases r
    · exact (adj 2 (by norm_num) (by decide) (by decide)).elim
    · exact (adj 1 (by norm_num) (by decide) (by decide)).elim
    · exact (adj 0 (by norm_num) (by decide) (by decide)).elim
    · exact (adj 0 (by norm_num) (by decide) (by decide)).elim
    · exact (adj 0 (by norm_num) (by decide) (by decide)).elim
    · exact ends (by decide) (by decide)
    · exact (adj 3 (by norm_num) (by decide) (by decide)).elim

/-- The runs of five exist for 5 and 7 with 11, 13, 23 (exact search over the period). -/
theorem pair_small_k_run_five_exists :
    (∃ r : ℕ, r < 55 ∧ ∀ i : ℕ, i < 5 → Struck 5 ((r : ℤ) + i) ∨ Struck 11 ((r : ℤ) + i)) ∧
    (∃ r : ℕ, r < 65 ∧ ∀ i : ℕ, i < 5 → Struck 5 ((r : ℤ) + i) ∨ Struck 13 ((r : ℤ) + i)) ∧
    (∃ r : ℕ, r < 115 ∧ ∀ i : ℕ, i < 5 → Struck 5 ((r : ℤ) + i) ∨ Struck 23 ((r : ℤ) + i)) ∧
    (∃ r : ℕ, r < 77 ∧ ∀ i : ℕ, i < 5 → Struck 7 ((r : ℤ) + i) ∨ Struck 11 ((r : ℤ) + i)) ∧
    (∃ r : ℕ, r < 91 ∧ ∀ i : ℕ, i < 5 → Struck 7 ((r : ℤ) + i) ∨ Struck 13 ((r : ℤ) + i)) ∧
    (∃ r : ℕ, r < 161 ∧ ∀ i : ℕ, i < 5 → Struck 7 ((r : ℤ) + i) ∨ Struck 23 ((r : ℤ) + i)) := by
  refine ⟨⟨53, by norm_num, by decide⟩, ⟨63, by norm_num, by decide⟩, ⟨23, by norm_num, by decide⟩,
    ⟨75, by norm_num, by decide⟩, ⟨89, by norm_num, by decide⟩, ⟨19, by norm_num, by decide⟩⟩

theorem struck_at_dvd {h : ℕ} {x : ℕ} (hx : h ∣ x) (c : ℤ) : Struck h ((x : ℤ) + c) ↔ Struck h c := by
  rw [add_comm, struck_add_dvd (Int.natCast_dvd_natCast.mpr hx)]

theorem crt_point {h k : ℕ} (hh : h.Prime) (hk : k.Prime) (hne : h ≠ k) (e : ℕ) (he : e < k) :
    ∃ x : ℕ, h ∣ x ∧ k ∣ x + e := by
  have hco : Nat.Coprime h k := (Nat.coprime_primes hh hk).mpr hne
  let r := Nat.chineseRemainder hco 0 (k - e)
  refine ⟨r.1, ?_, ?_⟩
  · have := r.2.1; unfold Nat.ModEq at this
    exact Nat.dvd_of_mod_eq_zero (by rw [this, Nat.zero_mod])
  · have h2 : r.1 % k = (k - e) % k := r.2.2
    apply Nat.dvd_of_mod_eq_zero
    rw [Nat.add_mod, h2]
    rcases Nat.eq_zero_or_pos e with rfl | hepos
    · simp
    · rw [Nat.mod_eq_of_lt (by omega : k - e < k), Nat.mod_eq_of_lt he,
        show k - e + e = k by omega, Nat.mod_self]

/-- Row 5 or 7 with any other prime row `k`: a struck run of four exists
(the block `x - 1, x, x + 1` of the small row and `k` at `x + 2`). -/
theorem pair_small_k_run_four (h k : ℕ) (hh : h = 5 ∨ h = 7) (hk : k.Prime) (hne : h ≠ k)
    (hk3 : 3 ≤ k) :
    ∃ x : ℕ, Struck h ((x : ℤ) - 1) ∧ Struck h (x : ℤ) ∧ Struck h ((x : ℤ) + 1) ∧
      Struck k ((x : ℤ) + 2) := by
  have hhp : h.Prime := by rcases hh with rfl | rfl <;> norm_num
  obtain ⟨x, hx, hkx⟩ := crt_point hhp hk hne 2 (by omega)
  refine ⟨x, ?_, ?_, ?_, ?_⟩
  · rw [sub_eq_add_neg, struck_at_dvd hx]; rcases hh with rfl | rfl <;> decide
  · rw [show (x : ℤ) = (x : ℤ) + 0 by ring, struck_at_dvd hx]; rcases hh with rfl | rfl <;> decide
  · rw [struck_at_dvd hx]; rcases hh with rfl | rfl <;> decide
  · have : ((x + 2 : ℕ) : ℤ) = (x : ℤ) + 2 := by push_cast; ring
    rw [← this, show (((x + 2 : ℕ) : ℤ)) = ((x + 2 : ℕ) : ℤ) + 0 by ring, struck_at_dvd hkx]
    unfold Struck; simp

/-- Row 11 or 13 with a row `k ≥ 17`: no struck run of four. -/
theorem pair_mid_k_le_three (h k : ℕ) [Fact h.Prime] [Fact k.Prime] (hh : 11 ≤ h) (hk : 17 ≤ k)
    (p : ℤ) :
    ¬ ((Struck h p ∨ Struck k p) ∧ (Struck h (p + 1) ∨ Struck k (p + 1)) ∧
      (Struck h (p + 2) ∨ Struck k (p + 2)) ∧ (Struck h (p + 3) ∨ Struck k (p + 3))) := by
  rintro ⟨A, B, C, D⟩
  have nh := row_no_two h hh
  have nk := row_no_two k (by omega)
  have gk0 := row_no_gap_two k hk p
  have gk1 := row_no_gap_two k hk (p + 1)
  have e2 : p + 1 + 1 = p + 2 := by ring
  have e3 : p + 2 + 1 = p + 3 := by ring
  have e3' : p + 1 + 2 = p + 3 := by ring
  rw [e3'] at gk1
  rcases A with A | A <;> rcases B with B | B <;> rcases C with C | C <;>
    rcases D with D | D <;>
    first
    | exact nh p ⟨A, B⟩
    | exact nk p ⟨A, B⟩
    | exact nh (p + 1) ⟨B, by rw [e2]; exact C⟩
    | exact nk (p + 1) ⟨B, by rw [e2]; exact C⟩
    | exact nh (p + 2) ⟨C, by rw [e3]; exact D⟩
    | exact nk (p + 2) ⟨C, by rw [e3]; exact D⟩
    | exact gk0 ⟨A, C⟩
    | exact gk1 ⟨B, D⟩

/-- Row 11 or 13 with any other prime row `k`: a struck run of three exists
(`h` at `x` and `x + 2`, `k` at `x + 1`). -/
theorem pair_mid_k_run_three (h k : ℕ) (hh : h = 11 ∨ h = 13) (hk : k.Prime) (hne : h ≠ k) :
    ∃ x : ℕ, Struck h (x : ℤ) ∧ Struck k ((x : ℤ) + 1) ∧ Struck h ((x : ℤ) + 2) := by
  have hhp : h.Prime := by rcases hh with rfl | rfl <;> norm_num
  obtain ⟨x, hx, hkx⟩ := crt_point hhp hk hne 1 hk.one_lt
  refine ⟨x, ?_, ?_, ?_⟩
  · rw [show (x : ℤ) = (x : ℤ) + 0 by ring, struck_at_dvd hx]; rcases hh with rfl | rfl <;> decide
  · have : ((x + 1 : ℕ) : ℤ) = (x : ℤ) + 1 := by push_cast; ring
    rw [← this, show (((x + 1 : ℕ) : ℤ)) = ((x + 1 : ℕ) : ℤ) + 0 by ring, struck_at_dvd hkx]
    unfold Struck; simp
  · rw [struck_at_dvd hx]; rcases hh with rfl | rfl <;> decide

end GearColumnRun
