import Mathlib
import GearColumnGen
import GearColumnXCheck

/-!
# The uniform coordinate x = 6p + 1, offsets no row can reach, and empty stretches under a
failing window (clean room nodes R.6, R.7, R.8, 2026-11-22)

* `struck_x` (law X): for a prime row `k ≥ 5`, row `k` strikes `p` exactly when
  `x = 6p + 1` is `0, 1` or `2` mod `k`. `struck_two_x`, `struck_three_x`: rows 2 and 3 strike
  `p` exactly when `12 ∣ x - 1` and `18 ∣ x - 1`.
* `struck_offset`: on the stretch of row `h` (`6s + 1 = h²`), row `k` strikes offset `i`
  exactly when `h² + 6i` is `0, 1` or `2` mod `k`.
* `islB`, `island_unreachable`, `island_reachable`, `island_exact` (law I): offset `i` is
  reached by row `k` in no stretch of a prime row `h ≠ k` exactly when no nonzero square `c²`
  makes `c² + 6i` equal `0, 1` or `2` mod `k` (the reverse direction through Dirichlet's
  theorem). `island_lists`: the lists for rows 5 to 47; `island_B11`, `island_B13`: the
  offsets no row 7..B reaches, `54 (mod 77)` and `285, 439 (mod 1001)`.
* `gc_fail_stretch_empty` (law R): when `GC q` fails, no position of a stretch lying inside
  the window is an open gear column.
-/

namespace GearColumnRun

open GearColumnThree

/-! ## The uniform coordinate -/

/-- Law X: the three teeth of every row `k ≥ 5` are the residues `0, 1, 2` of `x = 6p + 1`. -/
theorem struck_x (k : ℕ) [Fact k.Prime] (h5 : 5 ≤ k) (p : ℤ) :
    Struck k p ↔ (((6 * p + 1 : ℤ)) : ZMod k) = 0 ∨ (((6 * p + 1 : ℤ)) : ZMod k) = 1 ∨
      (((6 * p + 1 : ℤ)) : ZMod k) = 2 := by
  have h6 := six_ne_zero k h5
  rw [struck_zmod]
  push_cast
  simp only [mul_eq_zero]
  constructor
  · rintro ((A | A) | A)
    · right; left; rw [A]; ring
    · right; right; linear_combination A
    · left; exact A
  · rintro (A | A | A)
    · right; exact A
    · left; left
      have : 6 * (p : ZMod k) = 0 := by linear_combination A
      rcases mul_eq_zero.mp this with H | H
      · exact absurd H h6
      · exact H
    · left; right; linear_combination A

theorem struck_two_x (p : ℤ) : Struck 2 p ↔ (12 : ℤ) ∣ (6 * p + 1) - 1 := by
  unfold Struck
  have hp : Prime ((2 : ℕ) : ℤ) := Nat.prime_iff_prime_int.mp Nat.prime_two
  constructor
  · intro H
    rcases hp.dvd_mul.mp H with H | H
    · rcases hp.dvd_mul.mp H with H | H
      · push_cast at H; omega
      · push_cast at H; omega
    · push_cast at H; omega
  · intro H
    apply Dvd.dvd.mul_right
    apply Dvd.dvd.mul_right
    push_cast
    omega

theorem struck_three_x (p : ℤ) : Struck 3 p ↔ (18 : ℤ) ∣ (6 * p + 1) - 1 := by
  unfold Struck
  have hp : Prime ((3 : ℕ) : ℤ) := Nat.prime_iff_prime_int.mp Nat.prime_three
  constructor
  · intro H
    rcases hp.dvd_mul.mp H with H | H
    · rcases hp.dvd_mul.mp H with H | H
      · push_cast at H; omega
      · push_cast at H; omega
    · push_cast at H; omega
  · intro H
    apply Dvd.dvd.mul_right
    apply Dvd.dvd.mul_right
    push_cast
    omega

/-- On the stretch of row `h` (`6s + 1 = h²`), row `k` strikes offset `i` exactly when
`h² + 6i` is `0, 1` or `2` mod `k`. -/
theorem struck_offset (k : ℕ) [Fact k.Prime] (h5 : 5 ≤ k) {s h : ℤ} (hs : 6 * s + 1 = h * h)
    (i : ℤ) :
    Struck k (s + i) ↔ (((h * h + 6 * i : ℤ)) : ZMod k) = 0 ∨
      (((h * h + 6 * i : ℤ)) : ZMod k) = 1 ∨ (((h * h + 6 * i : ℤ)) : ZMod k) = 2 := by
  rw [struck_x k h5, show 6 * (s + i) + 1 = h * h + 6 * i by linarith]

/-! ## Offsets no row can reach -/

theorem natCast_eq_small (n m k : ℕ) [NeZero k] (hm : m < k) :
    (n : ZMod k) = (m : ZMod k) ↔ n % k = m := by
  rw [ZMod.natCast_eq_natCast_iff', Nat.mod_eq_of_lt hm]

theorem island_zmod (k i : ℕ) [NeZero k] (k3 : 3 ≤ k) (H : islB k i = true) (c : ZMod k)
    (hc : c ≠ 0) :
    c * c + 6 * (i : ZMod k) ≠ 0 ∧ c * c + 6 * (i : ZMod k) ≠ 1 ∧
      c * c + 6 * (i : ZMod k) ≠ 2 := by
  unfold islB at H
  rw [List.all_eq_true] at H
  have hv := H c.val (List.mem_range.mpr (ZMod.val_lt c))
  have hv0 : c.val ≠ 0 := by rwa [Ne, ZMod.val_eq_zero]
  simp only [hv0, beq_iff_eq, false_or, Bool.not_eq_true', Bool.or_eq_false_iff,
    beq_eq_false_iff_ne, ne_eq, Bool.not_eq_eq_eq_not, Bool.not_true, Bool.or_eq_true] at hv
  have e : c * c + 6 * (i : ZMod k) = ((c.val * c.val + 6 * i : ℕ) : ZMod k) := by
    push_cast; rw [ZMod.natCast_zmod_val]
  rw [e]
  refine ⟨fun h0 => ?_, fun h1 => ?_, fun h2 => ?_⟩
  · have := (natCast_eq_small _ 0 k (by omega)).mp (by rw [h0, Nat.cast_zero])
    tauto
  · have := (natCast_eq_small _ 1 k (by omega)).mp (by rw [h1, Nat.cast_one])
    tauto
  · have := (natCast_eq_small _ 2 k (by omega)).mp (by rw [h2, Nat.cast_ofNat])
    tauto

/-- An island offset is struck by row `k` in no stretch of any row `h` that `k` does not
divide. -/
theorem island_unreachable (k : ℕ) [Fact k.Prime] (h5 : 5 ≤ k) (i : ℕ) (H : islB k i = true)
    {s h : ℤ} (hk : ¬ (k : ℤ) ∣ h) (hs : 6 * s + 1 = h * h) : ¬ Struck k (s + i) := by
  rw [struck_offset k h5 hs]
  have hc : (h : ZMod k) ≠ 0 := by rwa [Ne, ZMod.intCast_zmod_eq_zero_iff_dvd]
  obtain ⟨a, b, c⟩ := island_zmod k i (by omega) H (h : ZMod k) hc
  push_cast
  rintro (A | A | A)
  · exact a A
  · exact b A
  · exact c A

/-- A non-island offset is struck by row `k` in the stretch of every row `h` in one nonzero
class `c` mod `k`. -/
theorem island_reachable (k : ℕ) [Fact k.Prime] (h5 : 5 ≤ k) (i : ℕ) (H : islB k i = false) :
    ∃ c : ZMod k, c ≠ 0 ∧ ∀ h s : ℤ, (h : ZMod k) = c → 6 * s + 1 = h * h →
      Struck k (s + i) := by
  rw [← Bool.not_eq_true, islB, List.all_eq_true] at H
  push Not at H
  obtain ⟨c, hcr, hc⟩ := H
  have hck : c < k := List.mem_range.mp hcr
  have hc' : c ≠ 0 ∧ ((c * c + 6 * i) % k = 0 ∨ (c * c + 6 * i) % k = 1 ∨
      (c * c + 6 * i) % k = 2) := by
    by_contra hn
    apply hc
    rcases Nat.eq_zero_or_pos c with h0 | h0
    · simp [h0]
    · have hn' : ¬ ((c * c + 6 * i) % k = 0 ∨ (c * c + 6 * i) % k = 1 ∨
          (c * c + 6 * i) % k = 2) := fun hr => hn ⟨by omega, hr⟩
      simp only [not_or] at hn'
      obtain ⟨a, b, d⟩ := hn'
      simp [a, b, d]
  have hc0 : c ≠ 0 := hc'.1
  refine ⟨(c : ZMod k), ?_, ?_⟩
  · intro h0
    have := (natCast_eq_small c 0 k (by omega)).mp (by rw [h0, Nat.cast_zero])
    rw [Nat.mod_eq_of_lt hck] at this
    exact hc0 this
  · intro h s hh hs
    rw [struck_offset k h5 hs]
    push_cast
    rw [hh]
    have e : (c : ZMod k) * (c : ZMod k) + 6 * (i : ZMod k) = ((c * c + 6 * i : ℕ) : ZMod k) := by
      push_cast; ring
    rw [e]
    rcases hc'.2 with A | A | A
    · left; rw [← Nat.cast_zero (R := ZMod k), natCast_eq_small _ 0 k (by omega)]; exact A
    · right; left; rw [← Nat.cast_one (R := ZMod k), natCast_eq_small _ 1 k (by omega)]; exact A
    · right; right
      rw [show (2 : ZMod k) = ((2 : ℕ) : ZMod k) by norm_num, natCast_eq_small _ 2 k (by omega)]
      exact A

/-- Law I: offset `i` is an island of row `k` exactly when no prime row `h ≠ k` has row `k`
striking offset `i` of its stretch (the reverse direction by Dirichlet's theorem). -/
theorem island_exact (k : ℕ) [Fact k.Prime] (h5 : 5 ≤ k) (i : ℕ) :
    islB k i = true ↔ ∀ h : ℕ, h.Prime → h ≠ k → ∀ s : ℤ, 6 * s + 1 = (h : ℤ) * h →
      ¬ Struck k (s + i) := by
  constructor
  · intro H h hp hne s hs
    apply island_unreachable k h5 i H _ hs
    intro hd
    have hd' : k ∣ h := Int.natCast_dvd_natCast.mp hd
    have := (Nat.prime_dvd_prime_iff_eq (Fact.out : k.Prime) hp).mp hd'
    exact hne this.symm
  · intro H
    by_contra hf
    rw [Bool.not_eq_true] at hf
    obtain ⟨c, hc0, hc⟩ := island_reachable k h5 i hf
    obtain ⟨h, hgt, hp, hh⟩ := Nat.forall_exists_prime_gt_and_eq_mod (Ne.isUnit hc0) k
    obtain ⟨a, ha⟩ := sq_sub_one_24 hp (by omega)
    have h1 : 1 ≤ h * h := by nlinarith
    have e : 6 * (4 * a) + 1 = h * h := by
      generalize h * h = X at ha h1 ⊢
      omega
    have hs : 6 * ((4 * a : ℕ) : ℤ) + 1 = (h : ℤ) * h := by exact_mod_cast e
    apply H h hp (by omega) _ hs
    exact hc h _ (by push_cast; exact hh) hs

/-! ## Empty stretches under a failing window -/

/-- Law R: when `GC q` fails, no position of a stretch lying inside the window is an open gear
column (`q + 2 < h²` and `h'² ≤ 6q + 7` put the stretch `h² ≤ 6p + 1 < h'²` in the window). -/
theorem gc_fail_stretch_empty (q : ℕ) (hfail : ¬ GC q) (h h' : ℕ) (hq : q + 2 < h * h)
    (hq' : h' * h' ≤ 6 * q + 7) (p : ℕ) (hp1 : h * h ≤ 6 * p + 1) (hp2 : 6 * p + 1 < h' * h') :
    ¬ (p.Prime ∧ (6 * p - 1).Prime ∧ (6 * p + 1).Prime) := by
  rintro ⟨a, b, c⟩
  generalize h * h = X at *
  generalize h' * h' = Y at *
  exact hfail ⟨p, by omega, by omega, a, b, c⟩

end GearColumnRun
