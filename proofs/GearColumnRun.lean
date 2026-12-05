import Mathlib
import GearColumnThree

/-!
# The three-tooth machine: period, mirror, openings, one-way, the struck run
(clean room nodes R.1.3, R.1.4, R.2.0, R.2.1, 2026-11-21)

Position `p` of the three-tooth machine is the gear column `p`, the pair `(6p - 1, 6p + 1)`.
Row `h` strikes `p` when `h ∣ p (6p - 1)(6p + 1)` (law C2: residues `0, ±c_h` for `h ≥ 5`,
residue `0` for `h = 2, 3`).

* `struck_add_dvd`, `open_add_period`: period; `struck_neg`, `open_neg`: the mirror `p ↦ -p`.
* `count_rows`, `count_machine`: openings per period, `∏ (h - 3)` for rows `h ≥ 5`, and
  `2 ∏ (h - 3)` with rows 2 and 3 added (period `6 ∏ h`).
* `one_way`: for `q ≥ 7553`, a prime `p` of the window `q + 1 < 6p` divides neither member of
  the column of any row `h` with `h² ≤ 6q + 1`.
* `gc_iff_fixed`, `gc_fails_iff_struck_run` (law R.2.0): for `q ≥ 185`, GC_q fails exactly when
  every position of the window `((q + 1)/6, q]` is struck by a row `h` with `h² ≤ 6q + 1`.
* `row_no_two`, `row_run_le_three`, `row_five_run`, `row_seven_run`, `row_small_no_two`
  (law R.2.1): one row alone.
-/

namespace GearColumnRun

open GearColumnThree

/-- Row `h` strikes position `p`. -/
def Struck (h : ℕ) (p : ℤ) : Prop := (h : ℤ) ∣ p * (6 * p - 1) * (6 * p + 1)

instance (h : ℕ) (p : ℤ) : Decidable (Struck h p) := by unfold Struck; infer_instance

/-! ## Period and mirror -/

theorem struck_add_dvd {h : ℕ} {m : ℤ} (hm : (h : ℤ) ∣ m) (p : ℤ) :
    Struck h (p + m) ↔ Struck h p := by
  unfold Struck
  have e : p + m ≡ p [ZMOD h] :=
    Int.modEq_iff_dvd.mpr (by rw [show p - (p + m) = -m by ring]; exact (dvd_neg).mpr hm)
  have hf : (p + m) * (6 * (p + m) - 1) * (6 * (p + m) + 1) ≡
      p * (6 * p - 1) * (6 * p + 1) [ZMOD h] :=
    (e.mul ((e.mul_left 6).sub_right 1)).mul ((e.mul_left 6).add_right 1)
  unfold Int.ModEq at hf
  rw [Int.dvd_iff_emod_eq_zero, Int.dvd_iff_emod_eq_zero, hf]

theorem struck_neg (h : ℕ) (p : ℤ) : Struck h (-p) ↔ Struck h p := by
  unfold Struck
  rw [show (-p) * (6 * (-p) - 1) * (6 * (-p) + 1) = -(p * (6 * p - 1) * (6 * p + 1)) by ring,
    dvd_neg]

/-- The machine with rows `S` leaves `p` open. -/
def Open (S : Finset ℕ) (p : ℤ) : Prop := ∀ h ∈ S, ¬ Struck h p

theorem open_add_period (S : Finset ℕ) (p : ℤ) :
    Open S (p + ((∏ h ∈ S, h : ℕ) : ℤ)) ↔ Open S p := by
  unfold Open
  refine forall₂_congr fun h hS => ?_
  rw [struck_add_dvd (Int.natCast_dvd_natCast.mpr (Finset.dvd_prod_of_mem (f := fun i : ℕ => i) hS))]

theorem open_neg (S : Finset ℕ) (p : ℤ) : Open S (-p) ↔ Open S p := by
  unfold Open
  exact forall₂_congr fun h _ => by rw [struck_neg]

/-! ## Openings per period -/

theorem small_ne {h : ℕ} {k : ℕ} (hk0 : 0 < k) (hkh : k < h) : (k : ZMod h) ≠ 0 := by
  intro H
  rw [ZMod.natCast_eq_zero_iff] at H
  have := Nat.le_of_dvd hk0 H
  omega

theorem natCast_eq_iff_val {h : ℕ} [NeZero h] {p : ℕ} (hp : p < h) (y : ZMod h) :
    (p : ZMod h) = y ↔ p = y.val := by
  constructor
  · intro H; rw [← H, ZMod.val_cast_of_lt hp]
  · intro H; rw [H, ZMod.natCast_zmod_val]

theorem count_one_row (h : ℕ) [Fact h.Prime] (h5 : 5 ≤ h) :
    ((Finset.range h).filter (fun p : ℕ => ¬ Struck h p)).card = h - 3 := by
  have hpos : NeZero h := ⟨by omega⟩
  set u : ZMod h := (6 : ZMod h)⁻¹ with hu
  have key : (Finset.range h).filter (fun p : ℕ => Struck h p) = {0, u.val, (-u).val} := by
    ext p
    simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_insert, Finset.mem_singleton]
    constructor
    · rintro ⟨hp, hs⟩
      unfold Struck at hs
      rw [three_teeth h h5] at hs
      simp only [Int.cast_natCast] at hs
      rcases hs with hs | hs | hs
      · left; have := (natCast_eq_iff_val hp 0).mp hs; simpa using this
      · right; left; exact (natCast_eq_iff_val hp _).mp hs
      · right; right; exact (natCast_eq_iff_val hp _).mp hs
    · intro hp
      have hlt : p < h := by
        rcases hp with rfl | rfl | rfl
        · omega
        · exact ZMod.val_lt _
        · exact ZMod.val_lt _
      refine ⟨hlt, ?_⟩
      unfold Struck
      rw [three_teeth h h5]
      simp only [Int.cast_natCast]
      rcases hp with rfl | rfl | rfl
      · left; simp
      · right; left; exact ZMod.natCast_zmod_val _
      · right; right; exact ZMod.natCast_zmod_val _
  obtain ⟨d1, d2, d3⟩ := three_teeth_distinct h h5
  have v1 : (0 : ℕ) ≠ u.val := by
    intro H; apply d1; apply ZMod.val_injective; rw [ZMod.val_zero]; exact H
  have v2 : (0 : ℕ) ≠ (-u).val := by
    intro H; apply d2; apply ZMod.val_injective; rw [ZMod.val_zero]; exact H
  have v3 : u.val ≠ (-u).val := fun H => d3 (ZMod.val_injective _ H)
  have h3 : ((Finset.range h).filter (fun p : ℕ => Struck h p)).card = 3 := by
    rw [key]; exact Finset.card_eq_three.mpr ⟨0, u.val, (-u).val, v1, v2, v3, rfl⟩
  have hsum := Finset.card_filter_add_card_filter_not
    (s := Finset.range h) (fun p : ℕ => Struck h p)
  rw [h3, Finset.card_range] at hsum
  omega

/-- Counting over one period of two coprime moduli (the imprint of CRT). -/
theorem card_filter_mul {a M : ℕ} (hco : Nat.Coprime a M) (A B : ℕ → Prop)
    [DecidablePred A] [DecidablePred B]
    (hA : ∀ p, A p ↔ A (p % a)) (hB : ∀ p, B p ↔ B (p % M)) :
    ((Finset.range (a * M)).filter (fun p => A p ∧ B p)).card =
      ((Finset.range a).filter A).card * ((Finset.range M).filter B).card := by
  rw [← Finset.card_product]
  refine Finset.card_bij (fun p _ => (p % a, p % M)) ?_ ?_ ?_
  · intro p hp
    simp only [Finset.mem_filter, Finset.mem_range] at hp
    have ha : 0 < a := by
      rcases Nat.eq_zero_or_pos a with h0 | h0
      · rw [h0, zero_mul] at hp; omega
      · exact h0
    have hM : 0 < M := by
      rcases Nat.eq_zero_or_pos M with h0 | h0
      · rw [h0, mul_zero] at hp; omega
      · exact h0
    simp only [Finset.mem_product, Finset.mem_filter, Finset.mem_range]
    exact ⟨⟨Nat.mod_lt _ ha, (hA p).mp hp.2.1⟩, ⟨Nat.mod_lt _ hM, (hB p).mp hp.2.2⟩⟩
  · intro p hp p' hp' H
    simp only [Finset.mem_filter, Finset.mem_range] at hp hp'
    simp only [Prod.mk.injEq] at H
    have hmod : p ≡ p' [MOD a * M] :=
      (Nat.modEq_and_modEq_iff_modEq_mul hco).mp ⟨H.1, H.2⟩
    exact Nat.ModEq.eq_of_lt_of_lt hmod hp.1 hp'.1
  · rintro ⟨x, y⟩ hxy
    simp only [Finset.mem_product, Finset.mem_filter, Finset.mem_range] at hxy
    obtain ⟨⟨hx, hAx⟩, ⟨hy, hBy⟩⟩ := hxy
    let k := Nat.chineseRemainder hco x y
    have hk1 : k.1 % a = x := by
      have := k.2.1; unfold Nat.ModEq at this; rw [this, Nat.mod_eq_of_lt hx]
    have hk2 : k.1 % M = y := by
      have := k.2.2; unfold Nat.ModEq at this; rw [this, Nat.mod_eq_of_lt hy]
    refine ⟨k.1, ?_, ?_⟩
    · simp only [Finset.mem_filter, Finset.mem_range]
      refine ⟨Nat.chineseRemainder_lt_mul hco x y (by omega) (by omega), ?_, ?_⟩
      · rw [hA, hk1]; exact hAx
      · rw [hB, hk2]; exact hBy
    · simp only [Prod.mk.injEq]; exact ⟨hk1, hk2⟩

theorem struck_mod {h n : ℕ} (hn : h ∣ n) (p : ℕ) : Struck h p ↔ Struck h (p % n : ℕ) := by
  have e : (p : ℤ) = ((p % n : ℕ) : ℤ) + ((n * (p / n) : ℕ) : ℤ) := by
    have := Nat.mod_add_div p n
    exact_mod_cast this.symm
  rw [e, struck_add_dvd (Int.natCast_dvd_natCast.mpr (Dvd.dvd.mul_right hn _))]

/-- Openings per period of the rows `S` (all primes `≥ 5`): `∏ (h - 3)`. -/
theorem count_rows (S : Finset ℕ) (hS : ∀ h ∈ S, h.Prime ∧ 5 ≤ h) :
    ((Finset.range (∏ h ∈ S, h)).filter (fun p : ℕ => ∀ h ∈ S, ¬ Struck h p)).card =
      ∏ h ∈ S, (h - 3) := by
  induction S using Finset.induction_on with
  | empty => simp
  | @insert a S haS ih =>
    have ha := hS a (Finset.mem_insert_self a S)
    have hS' : ∀ h ∈ S, h.Prime ∧ 5 ≤ h := fun h hh => hS h (Finset.mem_insert_of_mem hh)
    have : Fact a.Prime := ⟨ha.1⟩
    have hco : Nat.Coprime a (∏ h ∈ S, h) := by
      apply Nat.Coprime.prod_right
      intro h hh
      have hne : a ≠ h := fun H => haS (H ▸ hh)
      exact (Nat.coprime_primes ha.1 (hS' h hh).1).mpr hne
    rw [Finset.prod_insert haS, Finset.prod_insert haS]
    have hf : (Finset.range (a * ∏ h ∈ S, h)).filter
        (fun p : ℕ => ∀ h ∈ insert a S, ¬ Struck h p) =
        (Finset.range (a * ∏ h ∈ S, h)).filter
        (fun p : ℕ => ¬ Struck a p ∧ ∀ h ∈ S, ¬ Struck h p) := by
      apply Finset.filter_congr
      intro p _
      rw [Finset.forall_mem_insert]
    rw [hf, card_filter_mul hco, count_one_row a ha.2, ih hS']
    · intro p; rw [struck_mod (dvd_refl a) p]
    · intro p
      refine forall₂_congr fun h hh => ?_
      rw [struck_mod (Finset.dvd_prod_of_mem (f := fun i : ℕ => i) hh) p]

theorem count_two_three :
    ((Finset.range 6).filter (fun p : ℕ => ¬ Struck 2 p ∧ ¬ Struck 3 p)).card = 2 := by
  decide

/-- Openings per period `6 ∏ h` of the machine with rows 2, 3 and `S`: `2 ∏ (h - 3)`. -/
theorem count_machine (S : Finset ℕ) (hS : ∀ h ∈ S, h.Prime ∧ 5 ≤ h) :
    ((Finset.range (6 * ∏ h ∈ S, h)).filter
      (fun p : ℕ => (¬ Struck 2 p ∧ ¬ Struck 3 p) ∧ ∀ h ∈ S, ¬ Struck h p)).card =
      2 * ∏ h ∈ S, (h - 3) := by
  have hco : Nat.Coprime 6 (∏ h ∈ S, h) := by
    apply Nat.Coprime.prod_right
    intro h hh
    obtain ⟨hp, h5⟩ := hS h hh
    rw [show (6 : ℕ) = 2 * 3 by norm_num, Nat.coprime_mul_iff_left]
    exact ⟨(Nat.coprime_primes Nat.prime_two hp).mpr (by omega),
      (Nat.coprime_primes Nat.prime_three hp).mpr (by omega)⟩
  rw [card_filter_mul hco, count_two_three, count_rows S hS]
  · intro p
    rw [struck_mod (show 2 ∣ 6 by norm_num) p, struck_mod (show 3 ∣ 6 by norm_num) p]
  · intro p
    refine forall₂_congr fun h hh => ?_
    rw [struck_mod (Finset.dvd_prod_of_mem (f := fun i : ℕ => i) hh) p]

/-! ## One-way by size -/

/-- For `q ≥ 7553`, a window gear `p` (`q + 1 < 6p`) never strikes the column of a row `h`
(`h² ≤ 6q + 1`): `p` exceeds both members `6h ∓ 1`. -/
theorem one_way {q h p : ℕ} (hq : 7553 ≤ q) (hh : h.Prime) (hrow : h * h ≤ 6 * q + 1)
    (hp : p.Prime) (hwin : q + 1 < 6 * p) : ¬ p ∣ 6 * h - 1 ∧ ¬ p ∣ 6 * h + 1 := by
  have h2 := hh.two_le
  have hbig : 6 * h + 1 < p := by
    by_contra hle
    push Not at hle
    have hq36 : q ≤ 36 * h + 4 := by omega
    have h216 : h ≤ 216 := by nlinarith
    have h211 : h ≤ 211 := by
      by_contra H
      push Not at H
      interval_cases h <;> norm_num at hh
    have hp1 : 1260 ≤ p := by omega
    have hp2 : p ≤ 1267 := by omega
    interval_cases p <;> norm_num at hp
  constructor
  · intro H
    have := Nat.le_of_dvd (by omega) H
    omega
  · intro H
    have := Nat.le_of_dvd (by omega) H
    omega

/-! ## The struck run (law R.2.0) -/

/-- GC_q: some gear `p` with `p ≤ q < 6p - 1` has its column open. -/
def GC (q : ℕ) : Prop :=
  ∃ p : ℕ, q + 1 < 6 * p ∧ p ≤ q ∧ p.Prime ∧ (6 * p - 1).Prime ∧ (6 * p + 1).Prime

/-- The fixed-row machine (rows `h` with `h² ≤ 6q + 1`) has an opening in the window. -/
def FixedOpen (q : ℕ) : Prop :=
  ∃ p : ℕ, q + 1 < 6 * p ∧ p ≤ q ∧
    ∀ h, h.Prime → h * h ≤ 6 * q + 1 → ¬ h ∣ p * (6 * p - 1) * (6 * p + 1)

theorem window_prime_sq {q p : ℕ} (hq : 185 ≤ q) (hp : p.Prime) (hwin : q + 1 < 6 * p) :
    6 * q + 1 < p * p := by
  have hp32 : 32 ≤ p := by omega
  have hp37 : 37 ≤ p := by
    by_contra H
    push Not at H
    interval_cases p <;> norm_num at hp
  rcases Nat.lt_or_ge q 223 with hq' | hq'
  · nlinarith
  · have h6 : q + 2 ≤ 6 * p := by omega
    have := Nat.mul_le_mul h6 h6
    nlinarith

theorem gc_iff_fixed (q : ℕ) (hq : 185 ≤ q) : GC q ↔ FixedOpen q := by
  constructor
  · rintro ⟨p, hw, hpq, a, b, c⟩
    refine ⟨p, hw, hpq, fun h hh hsq hd => ?_⟩
    rcases (Nat.Prime.dvd_mul hh).mp hd with hd | hd
    · rcases (Nat.Prime.dvd_mul hh).mp hd with hd | hd
      · have := (Nat.prime_dvd_prime_iff_eq hh a).mp hd
        subst this
        have := window_prime_sq hq a hw
        omega
      · have := (Nat.prime_dvd_prime_iff_eq hh b).mp hd
        have hge : q + 1 ≤ h := by omega
        nlinarith
    · have := (Nat.prime_dvd_prime_iff_eq hh c).mp hd
      have hge : q + 1 ≤ h := by omega
      nlinarith
  · rintro ⟨p, hw, hpq, hno⟩
    have hp7 : 7 ≤ p := by omega
    refine ⟨p, hw, hpq, ?_⟩
    exact (window_law p hp7).mpr fun h hh hsq => hno h hh (by omega)

/-- Law R.2.0: for `q ≥ 185`, GC_q fails exactly when the window lies inside one struck run of
the machine with rows `h² ≤ 6q + 1`. -/
theorem gc_fails_iff_struck_run (q : ℕ) (hq : 185 ≤ q) :
    ¬ GC q ↔ ∀ p : ℕ, q + 1 < 6 * p → p ≤ q →
      ∃ h, h.Prime ∧ h * h ≤ 6 * q + 1 ∧ h ∣ p * (6 * p - 1) * (6 * p + 1) := by
  rw [gc_iff_fixed q hq]
  unfold FixedOpen
  constructor
  · intro H p hw hpq
    by_contra H'
    push Not at H'
    exact H ⟨p, hw, hpq, fun h hh hsq hd => H' h hh hsq hd⟩
  · rintro H ⟨p, hw, hpq, hno⟩
    obtain ⟨h, hh, hsq, hd⟩ := H p hw hpq
    exact hno h hh hsq hd

/-! ## One row alone (law R.2.1) -/

theorem struck_zmod (h : ℕ) (p : ℤ) :
    Struck h p ↔ (p : ZMod h) * (6 * (p : ZMod h) - 1) * (6 * (p : ZMod h) + 1) = 0 := by
  unfold Struck
  rw [← ZMod.intCast_zmod_eq_zero_iff_dvd]
  push_cast
  rfl

/-- A row `h ≥ 11` never strikes two neighbouring positions. -/
theorem row_no_two (h : ℕ) [Fact h.Prime] (h11 : 11 ≤ h) (p : ℤ) :
    ¬ (Struck h p ∧ Struck h (p + 1)) := by
  rintro ⟨H1, H2⟩
  rw [struck_zmod] at H1 H2
  push_cast at H2
  set x : ZMod h := (p : ZMod h)
  simp only [mul_eq_zero] at H1 H2
  have s1 := small_ne (h := h) (k := 1) (by norm_num) (by omega)
  have s4 := small_ne (h := h) (k := 4) (by norm_num) (by omega)
  have s5 := small_ne (h := h) (k := 5) (by norm_num) (by omega)
  have s6 := small_ne (h := h) (k := 6) (by norm_num) (by omega)
  have s7 := small_ne (h := h) (k := 7) (by norm_num) (by omega)
  have s8 := small_ne (h := h) (k := 8) (by norm_num) (by omega)
  push_cast at s1 s4 s5 s6 s7 s8
  rcases H1 with (A | A) | A <;> rcases H2 with (B | B) | B
  · exact s1 (by linear_combination B - A)
  · exact s5 (by linear_combination B - 6 * A)
  · exact s7 (by linear_combination B - 6 * A)
  · exact s7 (by linear_combination 6 * B - A)
  · exact s6 (by linear_combination B - A)
  · exact s8 (by linear_combination B - A)
  · exact s5 (by linear_combination 6 * B - A)
  · exact s4 (by linear_combination B - A)
  · exact s6 (by linear_combination B - A)

theorem row5_no_four (x : ZMod 5) :
    ¬ (x * (6 * x - 1) * (6 * x + 1) = 0 ∧
      (x + 1) * (6 * (x + 1) - 1) * (6 * (x + 1) + 1) = 0 ∧
      (x + 2) * (6 * (x + 2) - 1) * (6 * (x + 2) + 1) = 0 ∧
      (x + 3) * (6 * (x + 3) - 1) * (6 * (x + 3) + 1) = 0) := by
  revert x; decide

theorem row7_no_four (x : ZMod 7) :
    ¬ (x * (6 * x - 1) * (6 * x + 1) = 0 ∧
      (x + 1) * (6 * (x + 1) - 1) * (6 * (x + 1) + 1) = 0 ∧
      (x + 2) * (6 * (x + 2) - 1) * (6 * (x + 2) + 1) = 0 ∧
      (x + 3) * (6 * (x + 3) - 1) * (6 * (x + 3) + 1) = 0) := by
  revert x; decide

/-- A row `h ≥ 5` never strikes four positions in a row. -/
theorem row_run_le_three (h : ℕ) [hf : Fact h.Prime] (h5 : 5 ≤ h) (p : ℤ) :
    ¬ (Struck h p ∧ Struck h (p + 1) ∧ Struck h (p + 2) ∧ Struck h (p + 3)) := by
  rintro ⟨H0, H1, H2, H3⟩
  have hp := hf.out
  rcases (show h = 5 ∨ h = 7 ∨ 11 ≤ h by
      by_contra H
      push Not at H
      obtain ⟨Ha, Hb, Hc⟩ := H
      interval_cases h <;> revert hp Ha Hb <;> norm_num) with rfl | rfl | h11
  · rw [struck_zmod] at H0 H1 H2 H3
    push_cast at H1 H2 H3
    exact row5_no_four _ ⟨H0, H1, H2, H3⟩
  · rw [struck_zmod] at H0 H1 H2 H3
    push_cast at H1 H2 H3
    exact row7_no_four _ ⟨H0, H1, H2, H3⟩
  · exact row_no_two h h11 p ⟨H0, H1⟩

/-- Row 5 strikes the run `5j - 1, 5j, 5j + 1`. -/
theorem row_five_run (j : ℤ) :
    Struck 5 (5 * j - 1) ∧ Struck 5 (5 * j) ∧ Struck 5 (5 * j + 1) := by
  have hm : ((5 : ℕ) : ℤ) ∣ 5 * j := ⟨j, by push_cast; ring⟩
  refine ⟨?_, ?_, ?_⟩
  · rw [show 5 * j - 1 = -1 + 5 * j by ring, struck_add_dvd hm]; decide
  · rw [show 5 * j = 0 + 5 * j by ring, struck_add_dvd hm]; decide
  · rw [show 5 * j + 1 = 1 + 5 * j by ring, struck_add_dvd hm]; decide

/-- Row 7 strikes the run `7j - 1, 7j, 7j + 1`. -/
theorem row_seven_run (j : ℤ) :
    Struck 7 (7 * j - 1) ∧ Struck 7 (7 * j) ∧ Struck 7 (7 * j + 1) := by
  have hm : ((7 : ℕ) : ℤ) ∣ 7 * j := ⟨j, by push_cast; ring⟩
  refine ⟨?_, ?_, ?_⟩
  · rw [show 7 * j - 1 = -1 + 7 * j by ring, struck_add_dvd hm]; decide
  · rw [show 7 * j = 0 + 7 * j by ring, struck_add_dvd hm]; decide
  · rw [show 7 * j + 1 = 1 + 7 * j by ring, struck_add_dvd hm]; decide

/-- Rows 2 and 3 never strike two neighbouring positions. -/
theorem row_small_no_two (h : ℕ) [Fact h.Prime] (hd : h ∣ 6) (p : ℤ) :
    ¬ (Struck h p ∧ Struck h (p + 1)) := by
  rintro ⟨H1, H2⟩
  unfold Struck at H1 H2
  rw [one_tooth h hd] at H1 H2
  push_cast at H2
  rw [H1, zero_add] at H2
  exact one_ne_zero H2

end GearColumnRun
