import LeftPrimeWalk
import Mathlib.NumberTheory.Bertrand

/-!
# The mirror walk on both legs, with one set of rules

The machine `q`: the rows are the primes `p` with `5 ≤ p ≤ q`, and `P q` is their product.  The leg
`e ∈ {-1, +1}` is the line of numbers `leg e n = 6 n + e`; the left leg is `e = -1`, the right leg
`e = +1`.  A number is open when no row divides it.  Home is the pair `(-1, 1)`: the home member of the
leg `e` is `leg e 0 = e`.  The mirror is the flip about the axis `3 P`, `N ↦ 6 P - N`; it sends the
home member `-e` of the other leg to `6 P + e = leg e (P q)`, the top of the leg `e`.

Every theorem below takes the side `e` as a parameter and has one proof for both legs.  No factor
step is used.  The factor step is an extra fact of the left leg only (`LeftPrimeWalk.left_factor`: a
product that is a left number has a left factor); it is not used in this file.

* (a) `home_open`: the home member of the leg `e` is open on every machine.
* (b) `mirror_home`: the mirror image of the other leg's home is `6 P + e`, lies on the leg `e`, and
  is open.
* (c) `first_stop`: the first open number of the leg `e` above home exists and is at most `6 P + e`.
* (d) `window_prime`: if that stop (or any open number of the leg) lies below `(q + 1)^2`, it is a
  prime above `q` (through `LeftPrimeWalk.open_lt_sq_prime`).
* `leg_walk`: (a) to (d) in one statement.
* (e), the landing in the window.  `lands_iff_first` and `lands_iff_prime`: the first stop of the leg
  `e` lies below `(q + 1)^2` iff the leg `e` has a prime in the window `(q, (q + 1)^2)`.
  `one_leg_lands`: for `q ≥ 1` the leg holding the Bertrand prime of `(q, 2 q]` lands in the window.
  `both_legs_land_upto`: both legs land for `5 ≤ q < 788537` (two chains of primes, one per leg).
  The statement for every `q ≥ 5` on both legs is the hypothesis `LegsLand` (prior art: Breusch 1932);
  `leg_walk_lands`: under it the first stop of each leg lies in the window and is a prime above `q`.
* The rows across the legs.  `shift_law`: with `3 h ≡ 1 (mod p)`, row `p` strikes the right leg at
  column `n` iff it strikes the left leg at column `n + h`.  `shift_minus_false`: the version with
  `n - h` is false (row 5, `h = 2`, column 4).  `twin_cell_iff`: row `p` leaves both cells of column
  `n` open iff the columns since its last left strike are neither `0` nor `-h` modulo `p`.
  `twin_neighbour_five`: row 5 strikes a cell of the column before or of the column after every
  column it leaves open on both legs.  `back_column_free`, `fore_column_free`: the column `h` back
  from a right cell row `p` strikes, and `h` on from a left cell it strikes, are open to row `p` on
  both legs.  `quad_class_five`: two neighbouring columns open to row 5 on both legs start at
  `n ≡ 2 (mod 5)`.

Prior art: Euclid; Bertrand's postulate; the sieve of Eratosthenes.
-/

namespace MirrorLegs

/-- The rows of the machine `q`: the primes `p` with `5 ≤ p ≤ q`. -/
def rows (q : ℕ) : Finset ℕ := (Finset.Icc 5 q).filter Nat.Prime

/-- The product of the rows. -/
def P (q : ℕ) : ℕ := ∏ p ∈ rows q, p

/-- The leg `e`: the number `6 n + e` at column `n`. -/
def leg (e : ℤ) (n : ℕ) : ℤ := 6 * (n : ℤ) + e

/-- `N` is open on the machine `q`: no row divides it. -/
def IsOpen (q : ℕ) (N : ℤ) : Prop := ∀ p ∈ rows q, ¬ ((p : ℤ) ∣ N)

/-- The mirror: the flip about the axis `3 P`. -/
def mirror (q : ℕ) (N : ℤ) : ℤ := 6 * (P q : ℤ) - N

theorem mem_rows {q p : ℕ} : p ∈ rows q ↔ 5 ≤ p ∧ p ≤ q ∧ p.Prime := by
  simp [rows, Finset.mem_filter, Finset.mem_Icc, and_assoc]

theorem P_pos (q : ℕ) : 0 < P q :=
  Finset.prod_pos (fun _ hp => (mem_rows.mp hp).2.2.pos)

theorem row_dvd_P {q p : ℕ} (hp : p ∈ rows q) : (p : ℤ) ∣ (P q : ℤ) :=
  Int.natCast_dvd_natCast.mpr (Finset.dvd_prod_of_mem _ hp)

/-- No row divides a side `e = ±1`. -/
theorem row_not_dvd_side {q p : ℕ} {e : ℤ} (he : e = 1 ∨ e = -1) (hp : p ∈ rows q) :
    ¬ (p : ℤ) ∣ e := by
  intro h
  have h1 : (p : ℤ) ∣ ((1 : ℕ) : ℤ) := by
    rcases he with rfl | rfl
    · simpa using h
    · simpa using (dvd_neg).mp h
  have h2 : p ∣ 1 := Int.natCast_dvd_natCast.mp h1
  have h3 : p ≤ 1 := Nat.le_of_dvd one_pos h2
  have h4 := (mem_rows.mp hp).1
  omega

/-- (a) Home: the home member `e` of the leg `e` is open on every machine. -/
theorem home_open {e : ℤ} (he : e = 1 ∨ e = -1) (q : ℕ) : IsOpen q (leg e 0) := by
  intro p hp h
  have : leg e 0 = e := by simp [leg]
  rw [this] at h
  exact row_not_dvd_side he hp h

/-- (b) Mirror: the image of the other leg's home `-e` is `6 P + e`, on the leg `e`, and open. -/
theorem mirror_home {e : ℤ} (he : e = 1 ∨ e = -1) (q : ℕ) :
    mirror q (-e) = leg e (P q) ∧ IsOpen q (mirror q (-e)) := by
  have heq : mirror q (-e) = 6 * (P q : ℤ) + e := by unfold mirror; ring
  refine ⟨by rw [heq]; rfl, ?_⟩
  intro p hp h
  rw [heq] at h
  have h6 : (p : ℤ) ∣ 6 * (P q : ℤ) := dvd_mul_of_dvd_right (row_dvd_P hp) 6
  exact row_not_dvd_side he hp ((dvd_add_right h6).mp h)

theorem exists_open {e : ℤ} (he : e = 1 ∨ e = -1) (q : ℕ) : ∃ n, 1 ≤ n ∧ IsOpen q (leg e n) := by
  refine ⟨P q, P_pos q, ?_⟩
  have := (mirror_home he q)
  rw [← this.1]
  exact this.2

/-- (c) The walk: the first open number of the leg `e` above home exists and is at most
`6 P + e` (column at most `P`). -/
theorem first_stop {e : ℤ} (he : e = 1 ∨ e = -1) (q : ℕ) :
    ∃ n, 1 ≤ n ∧ n ≤ P q ∧ IsOpen q (leg e n) ∧ ∀ m, 1 ≤ m → m < n → ¬ IsOpen q (leg e m) := by
  classical
  have hex := exists_open he q
  have htop : 1 ≤ P q ∧ IsOpen q (leg e (P q)) := by
    refine ⟨P_pos q, ?_⟩
    have := mirror_home he q
    rw [← this.1]
    exact this.2
  exact ⟨Nat.find hex, (Nat.find_spec hex).1, Nat.find_min' hex htop, (Nat.find_spec hex).2,
    fun m hm hlt ho => Nat.find_min hex hlt ⟨hm, ho⟩⟩

theorem leg_pos {e : ℤ} (he : e = 1 ∨ e = -1) {n : ℕ} (hn : 1 ≤ n) : 5 ≤ leg e n := by
  unfold leg
  rcases he with rfl | rfl <;> omega

/-- (d) The window rule: an open number of the leg `e` above home and below `(q + 1)^2` is a
prime above `q`. -/
theorem window_prime {e : ℤ} (he : e = 1 ∨ e = -1) {q n : ℕ} (hn : 1 ≤ n)
    (ho : IsOpen q (leg e n)) (hw : leg e n < ((q : ℤ) + 1) ^ 2) :
    (leg e n).natAbs.Prime ∧ (q : ℤ) < leg e n := by
  have h5 := leg_pos he hn
  have hm : ((leg e n).natAbs : ℤ) = leg e n := Int.natAbs_of_nonneg (by omega)
  have hlo : LeftPrimeWalk.IsOpen q (leg e n).natAbs := by
    intro p hp hpq hdvd
    have hz : (p : ℤ) ∣ leg e n := Int.natCast_dvd.mpr hdvd
    have hcase : p = 2 ∨ p = 3 ∨ p = 4 ∨ 5 ≤ p := by have := hp.two_le; omega
    rcases hcase with rfl | rfl | rfl | h5p
    · have h2 : (2 : ℤ) ∣ 6 * (n : ℤ) + e := by simpa [leg] using hz
      rcases he with rfl | rfl <;> omega
    · have h3 : (3 : ℤ) ∣ 6 * (n : ℤ) + e := by simpa [leg] using hz
      rcases he with rfl | rfl <;> omega
    · exact absurd hp (by norm_num)
    · exact ho p (mem_rows.mpr ⟨h5p, hpq, hp⟩) hz
  have h1 : 1 < (leg e n).natAbs := by omega
  have hlt : (leg e n).natAbs < (q + 1) ^ 2 := by
    have : ((leg e n).natAbs : ℤ) < ((q + 1 : ℕ) : ℤ) ^ 2 := by rw [hm]; push_cast; exact hw
    exact_mod_cast this
  have hpr := LeftPrimeWalk.open_lt_sq_prime h1 hlo hlt
  refine ⟨hpr, ?_⟩
  by_contra hcon
  have hle : (leg e n).natAbs ≤ q := by omega
  have hmem : (leg e n).natAbs ∈ rows q := mem_rows.mpr ⟨by omega, hle, hpr⟩
  exact ho _ hmem (by rw [hm])

/-- The mirror walk on the leg `e`, one set of rules for both legs: (a) home is open; (b) the mirror
image of the other leg's home is `6 P + e`, on the leg `e`, and open; (c) the first open number
above home exists, at a column at most `P`; (d) if it lies below `(q + 1)^2` it is a prime above
`q`. -/
theorem leg_walk {e : ℤ} (he : e = 1 ∨ e = -1) (q : ℕ) :
    IsOpen q (leg e 0) ∧
    (mirror q (-e) = leg e (P q) ∧ IsOpen q (mirror q (-e))) ∧
    ∃ n, 1 ≤ n ∧ n ≤ P q ∧ IsOpen q (leg e n) ∧ (∀ m, 1 ≤ m → m < n → ¬ IsOpen q (leg e m)) ∧
      (leg e n < ((q : ℤ) + 1) ^ 2 → (leg e n).natAbs.Prime ∧ (q : ℤ) < leg e n) := by
  refine ⟨home_open he q, mirror_home he q, ?_⟩
  obtain ⟨n, hn, hnP, ho, hmin⟩ := first_stop he q
  exact ⟨n, hn, hnP, ho, hmin, fun hw => window_prime he hn ho hw⟩

/-- (e), the statement: the leg `e` has an open number above home and below `(q + 1)^2`. -/
def LandsInWindow (e : ℤ) (q : ℕ) : Prop :=
  ∃ n, 1 ≤ n ∧ IsOpen q (leg e n) ∧ leg e n < ((q : ℤ) + 1) ^ 2

theorem leg_mono (e : ℤ) {m n : ℕ} (h : m ≤ n) : leg e m ≤ leg e n := by
  unfold leg; omega

/-- (e) is the landing of the first stop: the leg lands iff its first stop lies below `(q + 1)^2`. -/
theorem lands_iff_first (e : ℤ) (q : ℕ) :
    LandsInWindow e q ↔ ∃ n, 1 ≤ n ∧ IsOpen q (leg e n) ∧
      (∀ m, 1 ≤ m → m < n → ¬ IsOpen q (leg e m)) ∧ leg e n < ((q : ℤ) + 1) ^ 2 := by
  classical
  constructor
  · rintro ⟨n, hn, ho, hw⟩
    have hex : ∃ k, 1 ≤ k ∧ IsOpen q (leg e k) := ⟨n, hn, ho⟩
    have hle : Nat.find hex ≤ n := Nat.find_min' hex ⟨hn, ho⟩
    exact ⟨Nat.find hex, (Nat.find_spec hex).1, (Nat.find_spec hex).2,
      fun m hm hlt hmo => Nat.find_min hex hlt ⟨hm, hmo⟩, lt_of_le_of_lt (leg_mono e hle) hw⟩
  · rintro ⟨n, hn, ho, -, hw⟩
    exact ⟨n, hn, ho, hw⟩

/-- (e) is a prime of the leg in the window: the leg `e` lands iff it holds a prime in
`(q, (q + 1)^2)`. -/
theorem lands_iff_prime {e : ℤ} (he : e = 1 ∨ e = -1) (q : ℕ) :
    LandsInWindow e q ↔ ∃ n, 1 ≤ n ∧ (leg e n).natAbs.Prime ∧ (q : ℤ) < leg e n ∧
      leg e n < ((q : ℤ) + 1) ^ 2 := by
  constructor
  · rintro ⟨n, hn, ho, hw⟩
    obtain ⟨hp, hq⟩ := window_prime he hn ho hw
    exact ⟨n, hn, hp, hq, hw⟩
  · rintro ⟨n, hn, hp, hq, hw⟩
    refine ⟨n, hn, ?_, hw⟩
    intro p hmem hdvd
    have h5 := leg_pos he hn
    have hm : ((leg e n).natAbs : ℤ) = leg e n := Int.natAbs_of_nonneg (by omega)
    have hd : p ∣ (leg e n).natAbs := Int.natCast_dvd.mp hdvd
    have hpeq : p = (leg e n).natAbs :=
      (Nat.prime_dvd_prime_iff_eq (mem_rows.mp hmem).2.2 hp).mp hd
    have hpq := (mem_rows.mp hmem).2.1
    have : (leg e n) ≤ (q : ℤ) := by rw [← hm, ← hpeq]; exact_mod_cast hpq
    omega

/-- A prime of the leg in the window gives the landing. -/
theorem lands_of_prime {e : ℤ} (he : e = 1 ∨ e = -1) {q n : ℕ} (hn : 1 ≤ n)
    (hp : (leg e n).natAbs.Prime) (hq : (q : ℤ) < leg e n) (hw : leg e n < ((q : ℤ) + 1) ^ 2) :
    LandsInWindow e q :=
  (lands_iff_prime he q).mpr ⟨n, hn, hp, hq, hw⟩

/-- One leg lands, by Bertrand: the prime of `(q, 2 q]` lies on one of the two legs, below
`(q + 1)^2`. -/
theorem one_leg_lands {q : ℕ} (hq : 5 ≤ q) :
    ∃ e : ℤ, (e = 1 ∨ e = -1) ∧ ∃ n, 1 ≤ n ∧ (leg e n).natAbs.Prime ∧ (q : ℤ) < leg e n ∧
      leg e n ≤ 2 * (q : ℤ) ∧ LandsInWindow e q := by
  obtain ⟨r, hr, hlo, hhi⟩ := Nat.exists_prime_lt_and_le_two_mul q (by omega)
  have h2 : ¬ 2 ∣ r := fun h => by
    rcases hr.eq_one_or_self_of_dvd 2 h with h' | h' <;> omega
  have h3 : ¬ 3 ∣ r := fun h => by
    rcases hr.eq_one_or_self_of_dvd 3 h with h' | h' <;> omega
  have hcls : r % 6 = 1 ∨ r % 6 = 5 := by omega
  have hsq : 2 * (q : ℤ) < ((q : ℤ) + 1) ^ 2 := by nlinarith
  rcases hcls with h1 | h5
  · have hl : leg 1 (r / 6) = (r : ℤ) := by unfold leg; omega
    have hab : (leg 1 (r / 6)).natAbs = r := by rw [hl]; exact Int.natAbs_natCast r
    have hn : 1 ≤ r / 6 := by omega
    have hq' : (q : ℤ) < leg 1 (r / 6) := by rw [hl]; exact_mod_cast hlo
    have hh : leg 1 (r / 6) ≤ 2 * (q : ℤ) := by rw [hl]; exact_mod_cast hhi
    refine ⟨1, Or.inl rfl, r / 6, hn, by rw [hab]; exact hr, hq', hh, ?_⟩
    exact lands_of_prime (Or.inl rfl) hn (by rw [hab]; exact hr) hq' (lt_of_le_of_lt hh hsq)
  · have hl : leg (-1) (r / 6 + 1) = (r : ℤ) := by unfold leg; push_cast; omega
    have hab : (leg (-1) (r / 6 + 1)).natAbs = r := by rw [hl]; exact Int.natAbs_natCast r
    have hn : 1 ≤ r / 6 + 1 := by omega
    have hq' : (q : ℤ) < leg (-1) (r / 6 + 1) := by rw [hl]; exact_mod_cast hlo
    have hh : leg (-1) (r / 6 + 1) ≤ 2 * (q : ℤ) := by rw [hl]; exact_mod_cast hhi
    refine ⟨-1, Or.inr rfl, r / 6 + 1, hn, by rw [hab]; exact hr, hq', hh, ?_⟩
    exact lands_of_prime (Or.inr rfl) hn (by rw [hab]; exact hr) hq' (lt_of_le_of_lt hh hsq)

/-- Both legs land for `5 ≤ q < 788537`: the right chain `31, 1021, 1044457` and the left chain
`29, 887, 788537`, each prime below the square of its predecessor plus one. -/
theorem both_legs_land_upto {e : ℤ} (he : e = 1 ∨ e = -1) {q : ℕ} (hq : 5 ≤ q)
    (hq' : q < 788537) : LandsInWindow e q := by
  have hqz : (5 : ℤ) ≤ q := by exact_mod_cast hq
  have hqz' : (q : ℤ) < 788537 := by exact_mod_cast hq'
  rcases he with rfl | rfl
  · by_cases a : q < 31
    · have az : (q : ℤ) < 31 := by exact_mod_cast a
      refine lands_of_prime (Or.inl rfl) (n := 5) (by norm_num) (by norm_num [leg]) ?_ ?_
      · simp only [leg]; push_cast; omega
      · simp only [leg]; push_cast; nlinarith
    by_cases b : q < 1021
    · have az : (31 : ℤ) ≤ q := by exact_mod_cast (not_lt.mp a)
      have bz : (q : ℤ) < 1021 := by exact_mod_cast b
      refine lands_of_prime (Or.inl rfl) (n := 170) (by norm_num) (by norm_num [leg]) ?_ ?_
      · simp only [leg]; push_cast; omega
      · simp only [leg]; push_cast; nlinarith
    · have bz : (1021 : ℤ) ≤ q := by exact_mod_cast (not_lt.mp b)
      refine lands_of_prime (Or.inl rfl) (n := 174076) (by norm_num) (by norm_num [leg]) ?_ ?_
      · simp only [leg]; push_cast; omega
      · simp only [leg]; push_cast; nlinarith
  · by_cases a : q < 29
    · have az : (q : ℤ) < 29 := by exact_mod_cast a
      refine lands_of_prime (Or.inr rfl) (n := 5) (by norm_num) (by norm_num [leg]) ?_ ?_
      · simp only [leg]; push_cast; omega
      · simp only [leg]; push_cast; nlinarith
    by_cases b : q < 887
    · have az : (29 : ℤ) ≤ q := by exact_mod_cast (not_lt.mp a)
      have bz : (q : ℤ) < 887 := by exact_mod_cast b
      refine lands_of_prime (Or.inr rfl) (n := 148) (by norm_num) (by norm_num [leg]) ?_ ?_
      · simp only [leg]; push_cast; omega
      · simp only [leg]; push_cast; nlinarith
    · have bz : (887 : ℤ) ≤ q := by exact_mod_cast (not_lt.mp b)
      refine lands_of_prime (Or.inr rfl) (n := 131423) (by norm_num) (by norm_num [leg]) ?_ ?_
      · simp only [leg]; push_cast; omega
      · simp only [leg]; push_cast; nlinarith

/-- The landing hypothesis for every machine: each leg holds a prime in `(q, (q + 1)^2)` for every
`q ≥ 5`.  Prior art: Breusch (1932), a prime in each class mod 3 in `(n, 2 n]` for `n ≥ 7`, and
`2 q < (q + 1)^2`. -/
def LegsLand : Prop :=
  ∀ e : ℤ, (e = 1 ∨ e = -1) → ∀ q : ℕ, 5 ≤ q →
    ∃ n, 1 ≤ n ∧ (leg e n).natAbs.Prime ∧ (q : ℤ) < leg e n ∧ leg e n < ((q : ℤ) + 1) ^ 2

/-- The mirror walk lands, under `LegsLand`: on every machine `q ≥ 5` the first stop of each leg lies in
the window, at a column at most `P`, and is a prime above `q`. -/
theorem leg_walk_lands (H : LegsLand) {e : ℤ} (he : e = 1 ∨ e = -1) {q : ℕ} (hq : 5 ≤ q) :
    ∃ n, 1 ≤ n ∧ n ≤ P q ∧ IsOpen q (leg e n) ∧ (∀ m, 1 ≤ m → m < n → ¬ IsOpen q (leg e m)) ∧
      leg e n < ((q : ℤ) + 1) ^ 2 ∧ (leg e n).natAbs.Prime ∧ (q : ℤ) < leg e n := by
  have hl : LandsInWindow e q := (lands_iff_prime he q).mpr (H e he q hq)
  obtain ⟨n, hn, ho, hmin, hw⟩ := (lands_iff_first e q).mp hl
  have hnP : n ≤ P q := by
    by_contra hc
    have htop := mirror_home he q
    rw [htop.1] at htop
    exact hmin (P q) (P_pos q) (by omega) htop.2
  obtain ⟨hp, hgt⟩ := window_prime he hn ho hw
  exact ⟨n, hn, hnP, ho, hmin, hw, hp, hgt⟩

/-- The shift between the legs: with `3 h ≡ 1 (mod p)`, row `p` strikes the right leg at column
`n` iff it strikes the left leg at column `n + h`. -/
theorem shift_law {p : ℕ} {h : ℤ} (hh : (p : ℤ) ∣ 3 * h - 1) (n : ℤ) :
    (p : ℤ) ∣ 6 * n + 1 ↔ (p : ℤ) ∣ 6 * (n + h) - 1 := by
  have e : 6 * (n + h) - 1 = (6 * n + 1) + 2 * (3 * h - 1) := by ring
  rw [e]
  exact (dvd_add_left (dvd_mul_of_dvd_right hh 2)).symm

/-- The shift the other way is false: row 5 (`h = 2`, `3 · 2 ≡ 1 mod 5`) strikes the right leg at
column 4 (`25`) and not the left leg at column `4 - 2 = 2` (`11`). -/
theorem shift_minus_false : ¬ ∀ n : ℤ, ((5 : ℤ) ∣ 6 * n + 1 ↔ (5 : ℤ) ∣ 6 * (n - 2) - 1) := by
  intro H
  have := (H 4).mp (by norm_num)
  norm_num at this

theorem prime_dvd_six_mul_iff {p : ℕ} (hp : p.Prime) (h5 : 5 ≤ p) (x : ℤ) :
    (p : ℤ) ∣ 6 * x ↔ (p : ℤ) ∣ x := by
  constructor
  · intro h
    have hnd : ¬ p ∣ 6 := by
      intro h6'
      have hle : p ≤ 6 := Nat.le_of_dvd (by norm_num) h6'
      interval_cases p
      · omega
      · exact absurd hp (by norm_num)
    have hcop : Nat.Coprime p 6 := (Nat.Prime.coprime_iff_not_dvd hp).mpr hnd
    have hn : p ∣ 6 * x.natAbs := by
      have := Int.natCast_dvd.mp h
      rwa [Int.natAbs_mul] at this
    exact Int.natCast_dvd.mpr (Nat.Coprime.dvd_of_dvd_mul_left hcop hn)
  · exact fun h => dvd_mul_of_dvd_right h 6

/-- A row on both cells of a column, in the row's own terms: with `3 h ≡ 1` and a left strike at
`L` (`p ∣ 6 L - 1`), row `p` strikes the left cell of column `n` iff the columns since `L` are
`0 mod p`, and the right cell iff they are `-h mod p`.  So row `p` leaves both cells open iff the
columns since its last left strike are neither `0` nor `p - h`. -/
theorem twin_cell_iff {p : ℕ} (hp : p.Prime) (h5 : 5 ≤ p) {h L : ℤ} (hh : (p : ℤ) ∣ 3 * h - 1)
    (hL : (p : ℤ) ∣ 6 * L - 1) (n : ℤ) :
    ((p : ℤ) ∣ 6 * n - 1 ↔ (p : ℤ) ∣ n - L) ∧ ((p : ℤ) ∣ 6 * n + 1 ↔ (p : ℤ) ∣ n - L + h) := by
  constructor
  · have e : 6 * n - 1 = 6 * (n - L) + (6 * L - 1) := by ring
    rw [e, dvd_add_left hL]
    exact prime_dvd_six_mul_iff hp h5 _
  · have e : 6 * n + 1 = 6 * (n - L + h) + ((6 * L - 1) - 2 * (3 * h - 1)) := by ring
    rw [e, dvd_add_left (dvd_sub hL (dvd_mul_of_dvd_right hh 2))]
    exact prime_dvd_six_mul_iff hp h5 _

/-- Row 5 at the neighbours of a column it leaves open on both legs: such a column has
`n ≡ 0, 2, 3 (mod 5)`; at `n ≡ 0` row 5 strikes the right cell before and the left cell after;
at `n ≡ 2` the left cell before; at `n ≡ 3` the right cell after. -/
theorem twin_neighbour_five (n : ℤ) (hl : ¬ (5 : ℤ) ∣ 6 * n - 1) (hr : ¬ (5 : ℤ) ∣ 6 * n + 1) :
    (n % 5 = 0 ∧ (5 : ℤ) ∣ 6 * (n - 1) + 1 ∧ (5 : ℤ) ∣ 6 * (n + 1) - 1) ∨
    (n % 5 = 2 ∧ (5 : ℤ) ∣ 6 * (n - 1) - 1) ∨
    (n % 5 = 3 ∧ (5 : ℤ) ∣ 6 * (n + 1) + 1) := by
  have hl' : (6 * n - 1) % 5 ≠ 0 := fun h => hl (Int.dvd_of_emod_eq_zero h)
  have hr' : (6 * n + 1) % 5 ≠ 0 := fun h => hr (Int.dvd_of_emod_eq_zero h)
  have hc : n % 5 = 0 ∨ n % 5 = 1 ∨ n % 5 = 2 ∨ n % 5 = 3 ∨ n % 5 = 4 := by omega
  rcases hc with h | h | h | h | h
  · exact Or.inl ⟨h, Int.dvd_of_emod_eq_zero (by omega), Int.dvd_of_emod_eq_zero (by omega)⟩
  · exact absurd (by omega) hl'
  · exact Or.inr (Or.inl ⟨h, Int.dvd_of_emod_eq_zero (by omega)⟩)
  · exact Or.inr (Or.inr ⟨h, Int.dvd_of_emod_eq_zero (by omega)⟩)
  · exact absurd (by omega) hr'

theorem not_dvd_small {p : ℕ} (h5 : 5 ≤ p) {k : ℤ} (hk1 : 1 ≤ k) (hk4 : k ≤ 4) :
    ¬ (p : ℤ) ∣ k := by
  intro h
  have := Int.le_of_dvd (by omega) h
  omega

/-- The column `h` back from a right cell that row `p` strikes is open to row `p` on both legs. -/
theorem back_column_free {p : ℕ} (h5 : 5 ≤ p) {h n : ℤ} (hh : (p : ℤ) ∣ 3 * h - 1)
    (hn : (p : ℤ) ∣ 6 * n + 1) :
    ¬ (p : ℤ) ∣ 6 * (n - h) - 1 ∧ ¬ (p : ℤ) ∣ 6 * (n - h) + 1 := by
  have h2 : (p : ℤ) ∣ 2 * (3 * h - 1) := dvd_mul_of_dvd_right hh 2
  constructor
  · intro hd
    have e : (4 : ℤ) = (6 * n + 1) - 2 * (3 * h - 1) - (6 * (n - h) - 1) := by ring
    exact not_dvd_small h5 (k := 4) (by norm_num) (by norm_num)
      (by rw [e]; exact dvd_sub (dvd_sub hn h2) hd)
  · intro hd
    have e : (2 : ℤ) = (6 * n + 1) - 2 * (3 * h - 1) - (6 * (n - h) + 1) := by ring
    exact not_dvd_small h5 (k := 2) (by norm_num) (by norm_num)
      (by rw [e]; exact dvd_sub (dvd_sub hn h2) hd)

/-- The column `h` on from a left cell that row `p` strikes is open to row `p` on both legs. -/
theorem fore_column_free {p : ℕ} (h5 : 5 ≤ p) {h n : ℤ} (hh : (p : ℤ) ∣ 3 * h - 1)
    (hn : (p : ℤ) ∣ 6 * n - 1) :
    ¬ (p : ℤ) ∣ 6 * (n + h) - 1 ∧ ¬ (p : ℤ) ∣ 6 * (n + h) + 1 := by
  have h2 : (p : ℤ) ∣ 2 * (3 * h - 1) := dvd_mul_of_dvd_right hh 2
  constructor
  · intro hd
    have e : (2 : ℤ) = (6 * (n + h) - 1) - (6 * n - 1) - 2 * (3 * h - 1) := by ring
    exact not_dvd_small h5 (k := 2) (by norm_num) (by norm_num)
      (by rw [e]; exact dvd_sub (dvd_sub hd hn) h2)
  · intro hd
    have e : (4 : ℤ) = (6 * (n + h) + 1) - (6 * n - 1) - 2 * (3 * h - 1) := by ring
    exact not_dvd_small h5 (k := 4) (by norm_num) (by norm_num)
      (by rw [e]; exact dvd_sub (dvd_sub hd hn) h2)

/-- Two neighbouring columns open to row 5 on both legs: the pair is `(n, n + 1)` with
`n ≡ 2 (mod 5)`. -/
theorem quad_class_five (n : ℤ) (h1 : ¬ (5 : ℤ) ∣ 6 * n - 1) (h2 : ¬ (5 : ℤ) ∣ 6 * n + 1)
    (h3 : ¬ (5 : ℤ) ∣ 6 * (n + 1) - 1) (h4 : ¬ (5 : ℤ) ∣ 6 * (n + 1) + 1) : n % 5 = 2 := by
  have a1 : (6 * n - 1) % 5 ≠ 0 := fun h => h1 (Int.dvd_of_emod_eq_zero h)
  have a2 : (6 * n + 1) % 5 ≠ 0 := fun h => h2 (Int.dvd_of_emod_eq_zero h)
  have a3 : (6 * (n + 1) - 1) % 5 ≠ 0 := fun h => h3 (Int.dvd_of_emod_eq_zero h)
  have a4 : (6 * (n + 1) + 1) % 5 ≠ 0 := fun h => h4 (Int.dvd_of_emod_eq_zero h)
  have hc : n % 5 = 0 ∨ n % 5 = 1 ∨ n % 5 = 2 ∨ n % 5 = 3 ∨ n % 5 = 4 := by omega
  rcases hc with h | h | h | h | h
  · exact absurd (by omega) a3
  · exact absurd (by omega) a1
  · exact h
  · exact absurd (by omega) a4
  · exact absurd (by omega) a2

end MirrorLegs
