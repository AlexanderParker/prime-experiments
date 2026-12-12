import LineSK95Period

/-!
# Line S, K96: the twin sink of the reach graph

A column `x` has the members `1 - 6x` and `1 + 6x`. A step `x → z` is `cplus k z = -x`; it exists iff
`1 - 6z ∣ 1 + 6x` (`step_iff_dvd`, K66). `sinkCol y`: `y ≠ 0` and both members of `y` are prime: a twin column.

* `sink_neg`: the mirror of a twin column is a twin column.
* `prime_dvd_cases`, `sink_closed`: a twin column reaches only itself, its mirror and `0`: the twin columns are the
  sinks of the reach graph (from `top_tree`, K67).
* `strike_descends`, `strike_descends'`: a gear `q ≥ 5` dividing a member of `x` with `q^2 ≤ 6|x| + 1` is a step from
  `x` to the column `z` of `q` (`|1 - 6z| = q`), and `|z| < |x|`: a strike is a descending step.
* `strike_step_of`: the same for a strike in the sense of K92 (`strikes q (6x)`, `x ≥ 1`).
* `down_step`: if `1 + 6x` is not prime (`x ≠ 0`), its least prime factor gives a step to a nonzero column of smaller
  size.
* `twin_sink`: every column `x ≠ 0` reaches a twin column `y` with `|y| ≤ |x|`. `twin_sink_lt`: if `x` is not a twin
  column, `|y| < |x|`.
* `leg_sink`: for every base `n ≥ 1` and level `k`, the leg column of level `k` and its mirror reach one twin column:
  the leg tree of every level holds a twin column.
-/

namespace LineS

/-- A twin column: both members prime. -/
def sinkCol (y : ℤ) : Prop := y ≠ 0 ∧ Prime (1 - 6 * y) ∧ Prime (1 + 6 * y)

theorem sink_neg {y : ℤ} (h : sinkCol y) : sinkCol (-y) := by
  obtain ⟨h0, h1, h2⟩ := h
  refine ⟨neg_ne_zero.2 h0, ?_, ?_⟩
  · rw [show 1 - 6 * -y = 1 + 6 * y by ring]; exact h2
  · rw [show 1 + 6 * -y = 1 - 6 * y by ring]; exact h1

theorem prime_dvd_cases {p d : ℤ} (hp : Prime p) (hd : d ∣ p) : d = 1 ∨ d = -1 ∨ d = p ∨ d = -p := by
  obtain ⟨e, he⟩ := hd
  rcases hp.irreducible.isUnit_or_isUnit he with hu | hu
  · rcases Int.isUnit_iff.1 hu with h | h
    · left; exact h
    · right; left; exact h
  · rcases Int.isUnit_iff.1 hu with h | h
    · right; right; left; rw [he, h, mul_one]
    · right; right; right; rw [he, h]; ring

theorem sink_closed {y z : ℤ} (hy : sinkCol y) (h : creach y z) : z = y ∨ z = -y ∨ z = 0 := by
  obtain ⟨-, h1, h2⟩ := hy
  refine top_tree ?_ ?_ h
  · intro z hz
    rcases prime_dvd_cases h1 hz with e | e | e | e <;> omega
  · intro z hz
    rcases prime_dvd_cases h2 hz with e | e | e | e <;> omega

theorem strike_descends {x : ℤ} {q : ℕ} (h5 : 5 ≤ q) (hd : (q : ℤ) ∣ 1 + 6 * x)
    (hsq : (q : ℤ) * q ≤ 6 * |x| + 1) : ∃ z, creach x z ∧ |1 - 6 * z| = q ∧ |z| < |x| := by
  have h2 : ¬ (2 ∣ q) := by
    intro h2
    have : (2 : ℤ) ∣ 1 + 6 * x := dvd_trans (by exact_mod_cast h2) hd
    omega
  have h3 : ¬ (3 ∣ q) := by
    intro h3
    have : (3 : ℤ) ∣ 1 + 6 * x := dvd_trans (by exact_mod_cast h3) hd
    omega
  have hm : q % 6 = 1 ∨ q % 6 = 5 := by omega
  obtain ⟨z, hz⟩ : ∃ z : ℤ, 1 - 6 * z = q ∨ 1 - 6 * z = -(q : ℤ) := by
    rcases hm with hm | hm
    · exact ⟨(1 - q) / 6, Or.inl (by omega)⟩
    · exact ⟨(1 + q) / 6, Or.inr (by omega)⟩
  have hdz : (1 - 6 * z) ∣ 1 + 6 * x := by
    rcases hz with hz | hz <;> rw [hz]
    · exact hd
    · exact (neg_dvd).2 hd
  have habs : |1 - 6 * z| = q := by
    rcases hz with hz | hz <;> rw [hz]
    · exact abs_of_nonneg (by positivity)
    · rw [abs_neg]; exact abs_of_nonneg (by positivity)
  refine ⟨z, creach_step hdz, habs, ?_⟩
  have hz6 : 6 * |z| ≤ (q : ℤ) + 1 := by
    rcases abs_cases z with ⟨a, _⟩ | ⟨a, _⟩ <;> rcases abs_cases (1 - 6 * z) with ⟨b, _⟩ | ⟨b, _⟩ <;> linarith
  by_contra hlt0
  have hlt := not_lt.1 hlt0
  have hq5 : (5 : ℤ) ≤ q := by exact_mod_cast h5
  nlinarith

theorem strike_descends' {x : ℤ} {q : ℕ} (h5 : 5 ≤ q) (hd : (q : ℤ) ∣ 1 - 6 * x)
    (hsq : (q : ℤ) * q ≤ 6 * |x| + 1) : ∃ z, creach x z ∧ |1 - 6 * z| = q ∧ |z| < |x| := by
  have hd' : (q : ℤ) ∣ 1 + 6 * -x := by rw [show 1 + 6 * -x = 1 - 6 * x by ring]; exact hd
  have hsq' : (q : ℤ) * q ≤ 6 * |-x| + 1 := by rw [abs_neg]; exact hsq
  obtain ⟨z, hxz, habs, hlt⟩ := strike_descends h5 hd' hsq'
  rw [abs_neg] at hlt
  exact ⟨z, creach_trans (creach_mirror x) hxz, habs, hlt⟩

theorem strike_step_of {x : ℤ} {q : ℕ} (hx : 1 ≤ x) (hs : strikes q (6 * x)) :
    ∃ z, creach x z ∧ |1 - 6 * z| = q ∧ |z| < |x| := by
  obtain ⟨-, h5, hsq, hd⟩ := hs
  have hax : |x| = x := abs_of_nonneg (by omega)
  have hsq' : (q : ℤ) * q ≤ 6 * |x| + 1 := by rw [hax, ← pow_two]; exact hsq
  rcases hd with hd | hd
  · have hd' : (q : ℤ) ∣ 1 - 6 * x := by
      rw [show 1 - 6 * x = -(6 * x - 1) by ring]; exact (dvd_neg).2 hd
    exact strike_descends' h5 hd' hsq'
  · have hd' : (q : ℤ) ∣ 1 + 6 * x := by rw [show 1 + 6 * x = 6 * x + 1 by ring]; exact hd
    exact strike_descends h5 hd' hsq'

theorem down_step {x : ℤ} (hx : x ≠ 0) (hp : ¬ Prime (1 + 6 * x)) :
    ∃ z, z ≠ 0 ∧ creach x z ∧ |z| < |x| := by
  obtain ⟨N, hN⟩ : ∃ N : ℕ, N = (1 + 6 * x).natAbs := ⟨_, rfl⟩
  have hNabs : (N : ℤ) = |1 + 6 * x| := by rw [hN, Int.abs_eq_natAbs]
  have hN5 : 5 ≤ N := by
    rcases abs_cases (1 + 6 * x) with ⟨h, _⟩ | ⟨h, _⟩ <;> omega
  have hnp : ¬ N.Prime := by rw [hN, ← Int.prime_iff_natAbs_prime]; exact hp
  have hN1 : N ≠ 1 := by omega
  have hq : (N.minFac).Prime := Nat.minFac_prime hN1
  have hqd : N.minFac ∣ N := Nat.minFac_dvd N
  have hsq : N.minFac ^ 2 ≤ N := Nat.minFac_sq_le_self (by omega) hnp
  have hqdz : ((N.minFac : ℕ) : ℤ) ∣ 1 + 6 * x := Int.natCast_dvd.2 (hN ▸ hqd)
  have hq2 : N.minFac ≠ 2 := by
    intro h
    have : (2 : ℤ) ∣ 1 + 6 * x := by rw [h] at hqdz; exact_mod_cast hqdz
    omega
  have hq3 : N.minFac ≠ 3 := by
    intro h
    have : (3 : ℤ) ∣ 1 + 6 * x := by rw [h] at hqdz; exact_mod_cast hqdz
    omega
  have hq4 : N.minFac ≠ 4 := by
    intro h; rw [h] at hq; norm_num at hq
  have hq5 : 5 ≤ N.minFac := by have := hq.two_le; omega
  have hsq' : ((N.minFac : ℕ) : ℤ) * (N.minFac : ℕ) ≤ 6 * |x| + 1 := by
    have h1 : ((N.minFac : ℕ) : ℤ) * (N.minFac : ℕ) ≤ (N : ℤ) := by
      rw [← pow_two]; exact_mod_cast hsq
    have h2 : |1 + 6 * x| ≤ 6 * |x| + 1 := by
      rcases abs_cases x with ⟨a, _⟩ | ⟨a, _⟩ <;> rcases abs_cases (1 + 6 * x) with ⟨b, _⟩ | ⟨b, _⟩ <;>
        linarith
    linarith
  obtain ⟨z, hxz, habs, hlt⟩ := strike_descends hq5 hqdz hsq'
  refine ⟨z, ?_, hxz, hlt⟩
  rintro rfl
  norm_num at habs
  omega

theorem twin_sink_aux : ∀ (n : ℕ) (x : ℤ), x.natAbs = n → x ≠ 0 →
    ∃ y, sinkCol y ∧ creach x y ∧ |y| ≤ |x| := by
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro x hxn hx
    have key : ∀ z : ℤ, z ≠ 0 → creach x z → |z| < |x| →
        ∃ y, sinkCol y ∧ creach x y ∧ |y| ≤ |x| := by
      intro z hz hxz hlt
      have hzn : z.natAbs < n := by
        rw [← hxn]
        rw [Int.abs_eq_natAbs, Int.abs_eq_natAbs] at hlt
        exact_mod_cast hlt
      obtain ⟨y, hy, hzy, hyz⟩ := ih _ hzn z rfl hz
      exact ⟨y, hy, creach_trans hxz hzy, le_trans hyz (le_of_lt hlt)⟩
    by_cases h1 : Prime (1 + 6 * x)
    · by_cases h2 : Prime (1 - 6 * x)
      · exact ⟨x, ⟨hx, h2, h1⟩, creach_refl x, le_refl _⟩
      · have hnx : ¬ Prime (1 + 6 * -x) := by rw [show 1 + 6 * -x = 1 - 6 * x by ring]; exact h2
        obtain ⟨z, hz, hxz, hlt⟩ := down_step (neg_ne_zero.2 hx) hnx
        rw [abs_neg] at hlt
        exact key z hz (creach_trans (creach_mirror x) hxz) hlt
    · obtain ⟨z, hz, hxz, hlt⟩ := down_step hx h1
      exact key z hz hxz hlt

theorem twin_sink {x : ℤ} (hx : x ≠ 0) : ∃ y, sinkCol y ∧ creach x y ∧ |y| ≤ |x| :=
  twin_sink_aux _ x rfl hx

theorem twin_sink_lt {x : ℤ} (hx : x ≠ 0) (hn : ¬ sinkCol x) :
    ∃ y, sinkCol y ∧ creach x y ∧ |y| < |x| := by
  have hz : ∃ z, z ≠ 0 ∧ creach x z ∧ |z| < |x| := by
    by_cases h1 : Prime (1 + 6 * x)
    · by_cases h2 : Prime (1 - 6 * x)
      · exact absurd ⟨hx, h2, h1⟩ hn
      · have hnx : ¬ Prime (1 + 6 * -x) := by rw [show 1 + 6 * -x = 1 - 6 * x by ring]; exact h2
        obtain ⟨z, hz, hxz, hlt⟩ := down_step (neg_ne_zero.2 hx) hnx
        rw [abs_neg] at hlt
        exact ⟨z, hz, creach_trans (creach_mirror x) hxz, hlt⟩
    · exact down_step hx h1
  obtain ⟨z, hz, hxz, hlt⟩ := hz
  obtain ⟨y, hy, hzy, hyz⟩ := twin_sink hz
  exact ⟨y, hy, creach_trans hxz hzy, lt_of_le_of_lt hyz hlt⟩

theorem leg_sink {n : ℤ} (hn : 1 ≤ n) (k : ℕ) : ∃ m, Tc^[k] (6 * n) = 6 * m ∧
    ∃ y, sinkCol y ∧ creach m y ∧ creach (-m) y ∧ |y| ≤ |m| := by
  obtain ⟨m, hm⟩ := level_six (dvd_mul_right 6 n) k
  have hg := tc_grow (show (2 : ℤ) < 6 * n by omega) k
  have hm0 : m ≠ 0 := by
    intro h
    rw [h] at hm
    omega
  obtain ⟨y, hy, hmy, hle⟩ := twin_sink hm0
  exact ⟨m, hm, y, hy, hmy, (legs_one_tree m y).1 hmy, hle⟩

end LineS
