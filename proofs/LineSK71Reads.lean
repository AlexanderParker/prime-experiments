import LineSK70Split
import Mathlib.NumberTheory.LegendreSymbol.JacobiSymbol
import Mathlib.Tactic.NormNum.LegendreSymbol

/-!
# Line S, K71: the r = 2 gear reads A = 3m + 1 and B = 3m - 1; the class-zero blocks

A twin gear `q = 6n' + ε` with `n' = 2·3^a` (shape `r = 2`), base `m`, `A = 3m + 1`, `B = 3m - 1`.

* `nonsq_two_mul`: when `2` is a non-square mod `q`, `2x` is a square iff `(x | q) = -1`.
* `two_gear_ls`: the basin of the gear holds `6m` iff `(A | q) = -1` and `(B | q) = -ε` (Legendre symbols). The
  product `(AB | q) = ε` is the half; the extra condition of the shape is `(A | q) = -1`.
* `three_reads`: `q ≡ 3 (mod 4A)` and `A ≡ 1 (mod 3)` give `(A | q) = (A | 3) = 1`.
* `five_pair`: `q ≡ 5` modulo `4(B + 2)` and `4B` never gives `(B + 2 | q) = (B | q) = -1`: no two residues two apart
  are both non-residues mod 5.
* `three_block`, `five_block`: a gear of shape `r = 2` with `q ≡ 3 (mod 4A)`, or with `q ≡ 5` modulo `4A` and `4B`,
  never holds `6m`. Along the family `4·3^b + ε` these are the exponents with `3^b ≡ 1` modulo the odd parts (and the
  matching 2-parts) of `A` and `B`: the member `q` reads the base as the first members `3` and `5` do.
-/

namespace LineS

theorem nonsq_two_mul (q : ℕ) [Fact q.Prime] (h2 : ¬ IsSquare (2 : ZMod q)) (x : ℤ) (hx : (x : ZMod q) ≠ 0) :
    IsSquare (((2 * x : ℤ)) : ZMod q) ↔ legendreSym q x = -1 := by
  have h20 : (2 : ZMod q) ≠ 0 := fun h => h2 ⟨0, by rw [h]; ring⟩
  have hl2 : legendreSym q 2 = -1 := (legendreSym.eq_neg_one_iff q).mpr (by exact_mod_cast h2)
  have h2x : (((2 * x : ℤ)) : ZMod q) ≠ 0 := by push_cast; exact mul_ne_zero h20 hx
  rw [← legendreSym.eq_one_iff q h2x, legendreSym.mul, hl2]
  constructor <;> intro h <;> linarith

theorem two_gear_ls (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) {n' ε : ℤ} (hε : ε = 1 ∨ ε = -1)
    (hq : (q : ℤ) = 6 * n' + ε) (a : ℕ) (hn : n' = 3 ^ a * (2 : ℕ)) (m : ℤ)
    (hA : ¬ (q : ℤ) ∣ 3 * m + 1) (hB : ¬ (q : ℤ) ∣ 3 * m - 1) :
    ((∃ k, (q : ℤ) ∣ Tc^[k] (6 * m) - 1 ∨ (q : ℤ) ∣ Tc^[k] (6 * m) + 1) ∨ (q : ℤ) ∣ (6 * m) ^ 2 - 4) ↔
      legendreSym q (3 * m + 1) = -1 ∧ legendreSym q (3 * m - 1) = -ε := by
  have h2 : ¬ IsSquare (2 : ZMod q) := by
    have hodd : Odd ((3 : ℤ) ^ a) := Odd.pow (by decide)
    obtain ⟨t, ht⟩ := hodd
    have hq8 : (q : ℤ) = 24 * t + 12 + ε := by
      rw [hq, hn]; push_cast
      linear_combination 12 * ht
    have hmod : q % 8 = 3 ∨ q % 8 = 5 := by rcases hε with rfl | rfl <;> omega
    rw [ZMod.exists_sq_eq_two_iff (by omega)]
    omega
  have h20 : (2 : ZMod q) ≠ 0 := fun h => h2 ⟨0, by rw [h]; ring⟩
  have hA0 : (((3 * m + 1 : ℤ)) : ZMod q) ≠ 0 := by
    rw [Ne, ZMod.intCast_zmod_eq_zero_iff_dvd]; exact hA
  have hB0 : (((3 * m - 1 : ℤ)) : ZMod q) ≠ 0 := by
    rw [Ne, ZMod.intCast_zmod_eq_zero_iff_dvd]; exact hB
  rw [two_gear q h5 hε hq a hn (6 * m)]
  constructor
  · rintro ⟨z, hz, hd⟩
    have hz1 : ((z : ZMod q)) ^ 2 - (6 * (m : ZMod q) + 2) = 0 := by
      have := (ZMod.intCast_zmod_eq_zero_iff_dvd _ q).mpr hz
      push_cast at this; exact this
    have hsqA : IsSquare (((2 * (3 * m + 1) : ℤ)) : ZMod q) :=
      ⟨(z : ZMod q), by push_cast; linear_combination (-1 : ZMod q) * hz1⟩
    refine ⟨(nonsq_two_mul q h2 _ hA0).mp hsqA, ?_⟩
    have hzz : (((z ^ 2 - 4 : ℤ)) : ZMod q) = (((2 * (3 * m - 1) : ℤ)) : ZMod q) := by
      push_cast; linear_combination hz1
    rcases hd with hd | ⟨he, hs⟩ | ⟨he, hs⟩
    · exfalso
      have h0 := (ZMod.intCast_zmod_eq_zero_iff_dvd _ q).mpr hd
      rw [hzz] at h0
      push_cast at h0
      rcases mul_eq_zero.mp h0 with h | h
      · exact h20 h
      · exact hB0 (by push_cast; exact h)
    · rw [hzz] at hs
      rw [(nonsq_two_mul q h2 _ hB0).mp hs, he]
    · rw [hzz] at hs
      rcases legendreSym.eq_one_or_neg_one q hB0 with h | h
      · rw [h, he]; norm_num
      · exact absurd ((nonsq_two_mul q h2 _ hB0).mpr h) hs
  · rintro ⟨hlA, hlB⟩
    obtain ⟨c, hc⟩ := (nonsq_two_mul q h2 _ hA0).mpr hlA
    have hcz : (((c.val : ℕ)) : ZMod q) = c := by simp
    push_cast at hc
    have hzz : ((((c.val : ℤ)) ^ 2 - 4 : ℤ) : ZMod q) = (((2 * (3 * m - 1) : ℤ)) : ZMod q) := by
      push_cast; rw [hcz]; linear_combination (-1 : ZMod q) * hc
    refine ⟨(c.val : ℤ), ?_, ?_⟩
    · rw [← ZMod.intCast_zmod_eq_zero_iff_dvd]; push_cast; rw [hcz]
      linear_combination (-1 : ZMod q) * hc
    · rcases hε with he | he
      · right; left
        refine ⟨he, ?_⟩
        rw [hzz]; exact (nonsq_two_mul q h2 _ hB0).mpr (by rw [hlB, he])
      · right; right
        refine ⟨he, ?_⟩
        rw [hzz]; intro hs
        have := (nonsq_two_mul q h2 _ hB0).mp hs
        rw [hlB, he] at this; norm_num at this

theorem three_reads (q : ℕ) [Fact q.Prime] (A : ℤ) (hA3 : A % 3 = 1) (hq : q % (4 * A.natAbs) = 3) :
    legendreSym q A = 1 := by
  have hodd : Odd q := (Fact.out : q.Prime).odd_of_ne_two (by
    rintro rfl; have := Nat.mod_le 2 (4 * A.natAbs); omega)
  rw [jacobiSym.legendreSym.to_jacobiSym, jacobiSym.mod_right A hodd, hq, jacobiSym.mod_left]
  simp [hA3]

theorem five_pair (q : ℕ) [Fact q.Prime] (B : ℤ) (hqA : q % (4 * (B + 2).natAbs) = 5)
    (hqB : q % (4 * B.natAbs) = 5) : ¬ (legendreSym q (B + 2) = -1 ∧ legendreSym q B = -1) := by
  have hodd : Odd q := (Fact.out : q.Prime).odd_of_ne_two (by
    rintro rfl; have := Nat.mod_le 2 (4 * B.natAbs); omega)
  rintro ⟨h1, h2⟩
  rw [jacobiSym.legendreSym.to_jacobiSym, jacobiSym.mod_right _ hodd, hqA, jacobiSym.mod_left] at h1
  rw [jacobiSym.legendreSym.to_jacobiSym, jacobiSym.mod_right _ hodd, hqB, jacobiSym.mod_left] at h2
  push_cast at h1 h2
  have hc : B % 5 = 0 ∨ B % 5 = 1 ∨ B % 5 = 2 ∨ B % 5 = 3 ∨ B % 5 = 4 := by omega
  rcases hc with h | h | h | h | h
  · rw [h] at h2; norm_num at h2
  · rw [h] at h2; norm_num at h2
  · rw [show (B + 2) % 5 = 4 by omega] at h1; norm_num at h1
  · rw [show (B + 2) % 5 = 0 by omega] at h1; norm_num at h1
  · rw [h] at h2; norm_num at h2

theorem three_block (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) {n' ε : ℤ} (hε : ε = 1 ∨ ε = -1)
    (hq : (q : ℤ) = 6 * n' + ε) (a : ℕ) (hn : n' = 3 ^ a * (2 : ℕ)) (m : ℤ)
    (hA : ¬ (q : ℤ) ∣ 3 * m + 1) (hB : ¬ (q : ℤ) ∣ 3 * m - 1) (h3 : q % (4 * (3 * m + 1).natAbs) = 3) :
    ¬ ((∃ k, (q : ℤ) ∣ Tc^[k] (6 * m) - 1 ∨ (q : ℤ) ∣ Tc^[k] (6 * m) + 1) ∨ (q : ℤ) ∣ (6 * m) ^ 2 - 4) := by
  intro h
  have h1 := ((two_gear_ls q h5 hε hq a hn m hA hB).mp h).1
  rw [three_reads q _ (by omega) h3] at h1
  norm_num at h1

theorem five_block (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) {n' ε : ℤ} (hε : ε = 1 ∨ ε = -1)
    (hq : (q : ℤ) = 6 * n' + ε) (a : ℕ) (hn : n' = 3 ^ a * (2 : ℕ)) (m : ℤ)
    (hA : ¬ (q : ℤ) ∣ 3 * m + 1) (hB : ¬ (q : ℤ) ∣ 3 * m - 1)
    (h5A : q % (4 * (3 * m + 1).natAbs) = 5) (h5B : q % (4 * (3 * m - 1).natAbs) = 5) :
    ¬ ((∃ k, (q : ℤ) ∣ Tc^[k] (6 * m) - 1 ∨ (q : ℤ) ∣ Tc^[k] (6 * m) + 1) ∨ (q : ℤ) ∣ (6 * m) ^ 2 - 4) := by
  intro h
  obtain ⟨h1, h2⟩ := (two_gear_ls q h5 hε hq a hn m hA hB).mp h
  have hq4 : q % 4 = 1 := by
    have := Nat.mod_mod_of_dvd q (dvd_mul_right 4 (3 * m + 1).natAbs)
    rw [h5A] at this; omega
  have hq12 : (q : ℤ) = 12 * 3 ^ a + ε := by rw [hq, hn]; push_cast; ring
  have he : ε = 1 := by
    generalize (3 : ℤ) ^ a = t at hq12
    rcases hε with rfl | rfl
    · rfl
    · omega
  rw [he] at h2
  exact five_pair q (3 * m - 1) (by rw [show 3 * m - 1 + 2 = 3 * m + 1 by ring]; exact h5A) h5B
    ⟨by rw [show 3 * m - 1 + 2 = 3 * m + 1 by ring]; exact h1, h2⟩

end LineS
