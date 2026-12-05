import Mathlib
import GearColumnX
import GearColumnGenCheck

/-!
# Load-bearing closures as members, and the covering condition (clean room nodes R.8.1.3,
session 8, 2026-11-24)

* `rough_lt_sq_prime`: a number `n ≥ 2` below `h'^2` whose prime factors all exceed `h`, with no
  prime strictly between `h` and `h'`, is prime.
* `law_M_unstruck`, `law_M_struck`, `law_M_members` (law M): at a position where no prime row
  `q ≤ h` other than `k` divides `p (6p - 1)(6p + 1)` and `6p + 1 < h'^2`, the members `k` does
  not divide are prime, and the member `k` divides is `k^(a+1) b` with `b = 1` or `b` a prime
  `≥ h'`; `a ≥ 1` with `b ≠ 1` forces `k^2 < h'`. `row_one_member`: a row `k ≥ 5` divides at
  most one member.
* `dvd_iff_mod_x`: for a prime row `k ≥ 5`, `k ∣ p (6p - 1)(6p + 1)` exactly when
  `(6p + 1) mod k` is `0, 1` or `2` (law X on natural numbers).
* `FrameOpen`, `covering_position`, `covering` (the covering condition): with `6s + 1 = h^2`,
  the positions `s + j`, `j < J`, hold no open gear column exactly when every frame-open offset
  `j` has a prime row `11 ≤ k` with `k^2 ≤ h^2 + 6j` and `(h^2 mod k + 6j) mod k ∈ {0, 1, 2}`.
-/

namespace GearColumnRun

/-! ## Law M -/

theorem rough_lt_sq_prime {n h h' : ℕ} (hgap : ∀ q, q.Prime → h < q → h' ≤ q) (hn2 : 2 ≤ n)
    (hlt : n < h' * h') (hrough : ∀ q, q.Prime → q ∣ n → h < q) : n.Prime := by
  by_contra hc
  have hm := Nat.minFac_prime (by omega : n ≠ 1)
  have hle := Nat.minFac_sq_le_self (by omega) hc
  have hge := hgap _ hm (hrough _ hm (Nat.minFac_dvd n))
  have : h' * h' ≤ n := by
    calc h' * h' ≤ n.minFac * n.minFac := Nat.mul_le_mul hge hge
      _ = n.minFac ^ 2 := by ring
      _ ≤ n := hle
  exact absurd hlt (not_lt.mpr this)

/-- Law M, the members row `k` does not divide. -/
theorem law_M_unstruck {k h h' n : ℕ} (hgap : ∀ q, q.Prime → h < q → h' ≤ q) (hn2 : 2 ≤ n)
    (hlt : n < h' * h') (hfree : ∀ q, q.Prime → q ≤ h → q ≠ k → ¬ q ∣ n) (hk : ¬ k ∣ n) :
    n.Prime := by
  apply rough_lt_sq_prime hgap hn2 hlt
  intro q hq hd
  by_contra hle
  push Not at hle
  have hne : q ≠ k := by rintro rfl; exact hk hd
  exact hfree q hq hle hne hd

/-- Law M, the member row `k` divides. -/
theorem law_M_struck {k h h' n : ℕ} (hk : k.Prime) (hgap : ∀ q, q.Prime → h < q → h' ≤ q)
    (hn : n ≠ 0) (hlt : n < h' * h') (hfree : ∀ q, q.Prime → q ≤ h → q ≠ k → ¬ q ∣ n)
    (hdvd : k ∣ n) :
    ∃ a b : ℕ, n = k ^ (a + 1) * b ∧ (b = 1 ∨ (b.Prime ∧ h' ≤ b)) ∧
      (1 ≤ a → b ≠ 1 → k * k < h') := by
  obtain ⟨e, b, hkb, hnb⟩ := Nat.exists_eq_pow_mul_and_not_dvd hn k hk.one_lt.ne'
  have he : e ≠ 0 := by
    rintro rfl
    rw [pow_zero, one_mul] at hnb
    exact hkb (hnb ▸ hdvd)
  have hb0 : b ≠ 0 := by rintro rfl; simp at hnb; exact hn hnb
  have hbn : b ≤ n := by
    rw [hnb]; exact Nat.le_mul_of_pos_left b (pow_pos hk.pos e)
  have hbdvd : b ∣ n := by rw [hnb]; exact dvd_mul_left b _
  have hbcase : b = 1 ∨ (b.Prime ∧ h' ≤ b) := by
    rcases Nat.lt_or_ge b 2 with h2 | h2
    · left; omega
    · right
      have hbp : b.Prime := by
        apply rough_lt_sq_prime hgap h2 (lt_of_le_of_lt hbn hlt)
        intro q hq hd
        by_contra hle
        push Not at hle
        have hne : q ≠ k := by rintro rfl; exact hkb hd
        exact hfree q hq hle hne (dvd_trans hd hbdvd)
      refine ⟨hbp, hgap b hbp ?_⟩
      by_contra hle
      push Not at hle
      have hne : b ≠ k := by rintro rfl; exact hkb dvd_rfl
      exact hfree b hbp hle hne hbdvd
  refine ⟨e - 1, b, by rw [Nat.sub_add_cancel (Nat.pos_of_ne_zero he)]; exact hnb, hbcase, ?_⟩
  intro ha hb1
  rcases hbcase with hb | ⟨_, hbge⟩
  · exact absurd hb hb1
  · have hpow : k * k ≤ k ^ e := by
      calc k * k = k ^ 2 := by ring
        _ ≤ k ^ e := Nat.pow_le_pow_right hk.pos (by omega)
    have h1 : k * k * h' ≤ n := by
      rw [hnb]; exact Nat.mul_le_mul hpow hbge
    have h2 : k * k * h' < h' * h' := lt_of_le_of_lt h1 hlt
    exact Nat.lt_of_mul_lt_mul_right h2

/-- A row `k ≥ 5` divides at most one of the three members. -/
theorem row_one_member {k p : ℕ} (hk : k.Prime) (h5 : 5 ≤ k) (hp : 1 ≤ p) :
    ¬ (k ∣ p ∧ k ∣ 6 * p + 1) ∧ ¬ (k ∣ p ∧ k ∣ 6 * p - 1) ∧
      ¬ (k ∣ 6 * p - 1 ∧ k ∣ 6 * p + 1) := by
  refine ⟨?_, ?_, ?_⟩
  · rintro ⟨a, b⟩
    have h6 : k ∣ 6 * p := Dvd.dvd.mul_left a 6
    have : k ∣ 6 * p + 1 - 6 * p := Nat.dvd_sub b h6
    rw [show 6 * p + 1 - 6 * p = 1 by omega] at this
    exact hk.one_lt.ne' (Nat.dvd_one.mp this)
  · rintro ⟨a, b⟩
    have h6 : k ∣ 6 * p := Dvd.dvd.mul_left a 6
    have : k ∣ 6 * p - (6 * p - 1) := Nat.dvd_sub h6 b
    rw [show 6 * p - (6 * p - 1) = 1 by omega] at this
    exact hk.one_lt.ne' (Nat.dvd_one.mp this)
  · rintro ⟨a, b⟩
    have : k ∣ 6 * p + 1 - (6 * p - 1) := Nat.dvd_sub b a
    rw [show 6 * p + 1 - (6 * p - 1) = 2 by omega] at this
    have := Nat.le_of_dvd (by norm_num) this
    omega

/-- Law M for the three members of a load-bearing closure: no prime row `q ≤ h` other than `k`
divides `p (6p - 1)(6p + 1)`, `k` divides it, `6p + 1 < h'^2`, no prime between `h` and `h'`. -/
theorem law_M_members {k h h' p : ℕ} (hk : k.Prime) (hgap : ∀ q, q.Prime → h < q → h' ≤ q)
    (hp2 : 2 ≤ p) (hlt : 6 * p + 1 < h' * h')
    (hfree : ∀ q, q.Prime → q ≤ h → q ≠ k → ¬ q ∣ p * (6 * p - 1) * (6 * p + 1)) :
    ∀ n ∈ ({p, 6 * p - 1, 6 * p + 1} : Finset ℕ),
      (¬ k ∣ n → n.Prime) ∧
      (k ∣ n → ∃ a b : ℕ, n = k ^ (a + 1) * b ∧ (b = 1 ∨ (b.Prime ∧ h' ≤ b)) ∧
        (1 ≤ a → b ≠ 1 → k * k < h')) := by
  intro n hn
  have hdiv : n ∣ p * (6 * p - 1) * (6 * p + 1) := by
    simp only [Finset.mem_insert, Finset.mem_singleton] at hn
    rcases hn with rfl | rfl | rfl
    · exact dvd_mul_of_dvd_left (dvd_mul_right _ _) _
    · exact dvd_mul_of_dvd_left (dvd_mul_left _ _) _
    · exact dvd_mul_left _ _
  have hle : n ≤ 6 * p + 1 := by
    simp only [Finset.mem_insert, Finset.mem_singleton] at hn
    omega
  have hn2 : 2 ≤ n := by
    simp only [Finset.mem_insert, Finset.mem_singleton] at hn
    omega
  have hfree' : ∀ q, q.Prime → q ≤ h → q ≠ k → ¬ q ∣ n :=
    fun q hq hqh hqk hd => hfree q hq hqh hqk (dvd_trans hd hdiv)
  have hlt' : n < h' * h' := lt_of_le_of_lt hle hlt
  exact ⟨law_M_unstruck hgap hn2 hlt' hfree',
    law_M_struck hk hgap (by omega) hlt' hfree'⟩

/-! ## The covering condition -/

/-- Law X on natural numbers. -/
theorem dvd_iff_mod_x (k p : ℕ) [Fact k.Prime] (h5 : 5 ≤ k) :
    k ∣ p * (6 * p - 1) * (6 * p + 1) ↔
      (6 * p + 1) % k = 0 ∨ (6 * p + 1) % k = 1 ∨ (6 * p + 1) % k = 2 := by
  have e1 : k ∣ p * (6 * p - 1) * (6 * p + 1) ↔ Struck k (p : ℤ) := by
    rw [struck_nat_iff]; unfold strB; rw [beq_iff_eq, Nat.dvd_iff_mod_eq_zero]
  rw [e1, struck_x k h5]
  have c : (((6 * (p : ℤ) + 1 : ℤ)) : ZMod k) = ((6 * p + 1 : ℕ) : ZMod k) := by
    push_cast; ring
  rw [c, ← Nat.cast_zero (R := ZMod k), natCast_eq_small _ 0 k (by omega),
    ← Nat.cast_one (R := ZMod k), natCast_eq_small _ 1 k (by omega),
    show (2 : ZMod k) = ((2 : ℕ) : ZMod k) by norm_num, natCast_eq_small _ 2 k (by omega)]

/-- Frame-open: rows 2, 3, 5, 7 leave position `p` open. -/
def FrameOpen (p : ℕ) : Prop :=
  ¬ 2 ∣ p * (6 * p - 1) * (6 * p + 1) ∧ ¬ 3 ∣ p * (6 * p - 1) * (6 * p + 1) ∧
    ¬ 5 ∣ p * (6 * p - 1) * (6 * p + 1) ∧ ¬ 7 ∣ p * (6 * p - 1) * (6 * p + 1)

/-- The covering condition at one position. -/
theorem covering_position (p : ℕ) (hp : 8 ≤ p) :
    (p.Prime ∧ (6 * p - 1).Prime ∧ (6 * p + 1).Prime) ↔
      FrameOpen p ∧ ∀ k, k.Prime → 11 ≤ k → k * k ≤ 6 * p + 1 →
        ¬ ((6 * p + 1) % k = 0 ∨ (6 * p + 1) % k = 1 ∨ (6 * p + 1) % k = 2) := by
  rw [GearColumnThree.window_law p (by omega)]
  constructor
  · intro H
    refine ⟨⟨H 2 Nat.prime_two (by omega), H 3 Nat.prime_three (by omega),
      H 5 (by norm_num) (by omega), H 7 (by norm_num) (by omega)⟩, ?_⟩
    intro k hk h11 hkk hm
    have := Fact.mk hk
    exact H k hk hkk ((dvd_iff_mod_x k p (by omega)).mpr hm)
  · rintro ⟨⟨a, b, c, d⟩, H⟩ k hk hkk hd
    rcases Nat.lt_or_ge k 11 with hlt | hge
    · interval_cases k <;>
        first | exact a hd | exact b hd | exact c hd | exact d hd | (norm_num at hk)
    · have := Fact.mk hk
      exact H k hk hge hkk ((dvd_iff_mod_x k p (by omega)).mp hd)

/-- The covering condition: with `6s + 1 = h^2`, the positions `s + j` (`j < J`) hold no open
gear column exactly when every frame-open offset has a prime row `11 ≤ k`, `k^2 ≤ h^2 + 6j`,
whose residue `h^2 mod k` puts `h^2 + 6j` on a tooth `0, 1, 2`. -/
theorem covering (h s J : ℕ) (hs : 6 * s + 1 = h * h) (h8 : 8 ≤ s) :
    (∀ j, j < J → ¬ ((s + j).Prime ∧ (6 * (s + j) - 1).Prime ∧ (6 * (s + j) + 1).Prime)) ↔
      (∀ j, j < J → FrameOpen (s + j) → ∃ k, k.Prime ∧ 11 ≤ k ∧ k * k ≤ h * h + 6 * j ∧
        ((h * h % k + 6 * j) % k = 0 ∨ (h * h % k + 6 * j) % k = 1 ∨
          (h * h % k + 6 * j) % k = 2)) := by
  have ex2 : ∀ j : ℕ, 6 * (s + j) + 1 = h * h + 6 * j := by intro j; rw [← hs]; ring
  have ex : ∀ j k : ℕ, (6 * (s + j) + 1) % k = (h * h % k + 6 * j) % k := by
    intro j k
    rw [ex2 j, Nat.mod_add_mod]
  constructor
  · intro H j hj hf
    have hn := H j hj
    rw [covering_position (s + j) (by omega)] at hn
    push Not at hn
    obtain ⟨k, hk, h11, hkk, hm⟩ := hn hf
    exact ⟨k, hk, h11, by rw [← ex2 j]; exact hkk, by rw [← ex j k]; exact hm⟩
  · intro H j hj hc
    rw [covering_position (s + j) (by omega)] at hc
    obtain ⟨hf, hall⟩ := hc
    obtain ⟨k, hk, h11, hkk, hm⟩ := H j hj hf
    exact hall k hk h11 (by rw [ex2 j]; exact hkk) (by rw [ex j k]; exact hm)

end GearColumnRun
