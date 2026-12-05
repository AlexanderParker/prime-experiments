import LineSK9Pairs

/-!
# Line S, K17: the run form of E

E (`LineSK9Pairs.E_bound`) needs that no phase of a row of `up` strikes both the next column `y` and a
column of the run `S`.  For the run `S ⊆ a .. a + L - 1` and `y = a + L` the columns lie in a window of
`L + 1` columns, at distances at most `L`.

* `twin_one_each_sharp`: a prime row `p ≥ 5` with `p > 3L + 1` has no phase on two columns at distance at
  most `L`.  A phase on `x` and `x'` gives `p ∣ 6δ`, `p ∣ 6δ + 2` or `p ∣ 6δ - 2` (`δ = x - x'`), so
  `p ∣ δ`, `p ∣ 3δ + 1` or `p ∣ 3δ - 1`, and `|3δ ± 1| ≤ 3L + 1 < p`.  This is the bound of the written
  form.  `LineSK3LemmaK.twin_one_each` asks `p ≥ 3L' + 1` for a window of `L'` columns (distances
  `≤ L' - 1`); on `L' = L + 1` columns that is `p ≥ 3L + 4`, two more than needed.
* `sharp_example`: the bound is exact: the row 7 at the phase 6 strikes the columns 0 and 2 (`L = 2`,
  `p = 3L + 1`).
* `E_run_twin`, `E_run_tooth`: E with `up` the rows above `3L + 1` (two teeth) or the rows `p ≥ L + 1`
  (one tooth), the run `S` and the next column `a + L`.
-/

open Finset

namespace LineS

theorem twin_one_each_sharp (p L : ℕ) (hp : p.Prime) (h5 : 5 ≤ p) (hpL : 3 * L + 2 ≤ p) (a : ℤ) (f : ℕ)
    (x y : ℤ) (hx : x ∈ Finset.Ico a (a + L + 1)) (hy : y ∈ Finset.Ico a (a + L + 1))
    (hfx : (twinRow p).hit f x = true) (hfy : (twinRow p).hit f y = true) : x = y := by
  simp only [twinRow, decide_eq_true_eq] at hfx hfy
  rw [Finset.mem_Ico] at hx hy
  have hpz : Prime (p : ℤ) := Nat.prime_iff_prime_int.mp hp
  have hpL' : (3 : ℤ) * L + 2 ≤ p := by exact_mod_cast hpL
  have h5' : (5 : ℤ) ≤ p := by exact_mod_cast h5
  have hδ0 : -(L : ℤ) ≤ x - y ∧ x - y ≤ L := by constructor <;> omega
  set δ := x - y
  have hδ : |δ| ≤ L := abs_le.mpr hδ0
  have hnd6 : ¬ (p : ℤ) ∣ 6 := by
    intro h; have := Int.le_of_dvd (by norm_num) h
    interval_cases (p : ℤ) <;> omega
  have hnd2 : ¬ (p : ℤ) ∣ 2 := by
    intro h; have := Int.le_of_dvd (by norm_num) h; omega
  have key : (p : ℤ) ∣ 6 * δ ∨ (p : ℤ) ∣ 6 * δ + 2 ∨ (p : ℤ) ∣ 6 * δ - 2 := by
    rcases hfx with h1 | h1 <;> rcases hfy with h2 | h2
    · left; have := dvd_sub h1 h2; rwa [show 6 * ((f : ℤ) + x) - 1 - (6 * ((f : ℤ) + y) - 1) = 6 * δ by ring] at this
    · right; right; have := dvd_sub h1 h2
      rwa [show 6 * ((f : ℤ) + x) - 1 - (6 * ((f : ℤ) + y) + 1) = 6 * δ - 2 by ring] at this
    · right; left; have := dvd_sub h1 h2
      rwa [show 6 * ((f : ℤ) + x) + 1 - (6 * ((f : ℤ) + y) - 1) = 6 * δ + 2 by ring] at this
    · left; have := dvd_sub h1 h2; rwa [show 6 * ((f : ℤ) + x) + 1 - (6 * ((f : ℤ) + y) + 1) = 6 * δ by ring] at this
  rcases key with h | h | h
  · rcases hpz.dvd_or_dvd h with h' | h'
    · exact absurd h' hnd6
    · have := Int.eq_zero_of_abs_lt_dvd h' (by rw [abs_lt]; rw [abs_le] at hδ; constructor <;> omega)
      omega
  · rw [show 6 * δ + 2 = 2 * (3 * δ + 1) by ring] at h
    rcases hpz.dvd_or_dvd h with h' | h'
    · exact absurd h' hnd2
    · have := Int.eq_zero_of_abs_lt_dvd h' (by rw [abs_lt]; rw [abs_le] at hδ; constructor <;> omega)
      omega
  · rw [show 6 * δ - 2 = 2 * (3 * δ - 1) by ring] at h
    rcases hpz.dvd_or_dvd h with h' | h'
    · exact absurd h' hnd2
    · have := Int.eq_zero_of_abs_lt_dvd h' (by rw [abs_lt]; rw [abs_le] at hδ; constructor <;> omega)
      omega

/-- The bound is exact: at `p = 3L + 1` (`L = 2`, `p = 7`) the phase 6 strikes the columns 0 and 2. -/
theorem sharp_example : (twinRow 7).hit 6 0 = true ∧ (twinRow 7).hit 6 2 = true := by
  simp only [twinRow, decide_eq_true_eq]
  constructor
  · left; norm_num
  · right; norm_num

/-- E, run form, two teeth: `up` the rows above `3L + 1`. -/
theorem E_run_twin (low up : List ℕ) (L : ℕ) (hup : ∀ p ∈ up, p.Prime ∧ 5 ≤ p ∧ 3 * L + 2 ≤ p) (a : ℤ)
    (S : Finset ℤ) (hS : S ⊆ Finset.Ico a (a + L)) :
    (up.map (fun p : ℕ => 1 - 2 / (p : ℝ))).prod
        * Ex (low.map twinRow) (fun l => c (up.map twinRow) (openSet (low.map twinRow) l S)
          * (if opn (low.map twinRow) l (a + L) = true then 1 else 0))
      ≤ Ex ((low ++ up).map twinRow) (fun l => (if openSet ((low ++ up).map twinRow) l S = ∅ then (1:ℝ) else 0)
          * (if opn ((low ++ up).map twinRow) l (a + L) = true then 1 else 0)) := by
  have hsh : (up.map twinRow).map (fun r => share r (a + L)) = up.map (fun p : ℕ => 1 - 2 / (p : ℝ)) := by
    rw [List.map_map]
    apply List.map_congr_left
    intro p hp
    exact share_twin p (hup p hp).1 (hup p hp).2.1 _
  rw [← hsh, List.map_append]
  apply E_bound
  · exact good_map twinRow (fun p => rfl) up (fun p hp => (hup p hp).1.pos)
  · intro r hr f _
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hr
    by_cases hy : (twinRow p).hit f (a + L) = true
    · left
      intro x hx
      by_contra hc
      have hx' : (twinRow p).hit f x = true := by simpa using hc
      have := twin_one_each_sharp p L (hup p hp).1 (hup p hp).2.1 (hup p hp).2.2 a f x (a + L)
        (by have := hS hx; rw [Finset.mem_Ico] at this ⊢; omega)
        (by rw [Finset.mem_Ico]; omega) hx' hy
      have := hS hx
      rw [Finset.mem_Ico] at this
      omega
    · right
      intro y hy'
      rw [Finset.mem_singleton] at hy'
      subst hy'
      simpa using hy

/-- E, run form, one tooth: `up` the rows `p ≥ L + 1`. -/
theorem E_run_tooth (low up : List ℕ) (L : ℕ) (hup : ∀ p ∈ up, L + 1 ≤ p) (a : ℤ)
    (S : Finset ℤ) (hS : S ⊆ Finset.Ico a (a + L)) :
    (up.map (fun p : ℕ => 1 - 1 / (p : ℝ))).prod
        * Ex (low.map toothRow) (fun l => c (up.map toothRow) (openSet (low.map toothRow) l S)
          * (if opn (low.map toothRow) l (a + L) = true then 1 else 0))
      ≤ Ex ((low ++ up).map toothRow) (fun l => (if openSet ((low ++ up).map toothRow) l S = ∅ then (1:ℝ) else 0)
          * (if opn ((low ++ up).map toothRow) l (a + L) = true then 1 else 0)) := by
  have hsh : (up.map toothRow).map (fun r => share r (a + L)) = up.map (fun p : ℕ => 1 - 1 / (p : ℝ)) := by
    rw [List.map_map]
    apply List.map_congr_left
    intro p hp
    exact share_tooth p (by have := hup p hp; omega) _
  rw [← hsh, List.map_append]
  apply E_bound
  · exact good_map toothRow (fun p => rfl) up (fun p hp => by have := hup p hp; omega)
  · intro r hr f _
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hr
    by_cases hy : (toothRow p).hit f (a + L) = true
    · left
      intro x hx
      by_contra hc
      have hx' : (toothRow p).hit f x = true := by simpa using hc
      have := tooth_one_each p (L + 1) (hup p hp) a f x (a + L)
        (by have := hS hx; rw [Finset.mem_Ico] at this ⊢; push_cast; omega)
        (by rw [Finset.mem_Ico]; push_cast; omega) hx' hy
      have := hS hx
      rw [Finset.mem_Ico] at this
      omega
    · right
      intro y hy'
      rw [Finset.mem_singleton] at hy'
      subst hy'
      simpa using hy

end LineS
