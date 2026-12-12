import LineSK99Reach

/-!
# Line S, K100: the floor stop as its own part (session 139)

A tower prime of level `k` sits in a column `x` with `3^k ∣ x`; its slot `2 - r* = 1 + 6x` is the
other member of the same column. Here the floor stop of K97 is read through the slot (`stop_iff`):
a column is a floor stop when it is above the floor, not a twin column, and every gear of a
composite member is below `F_k = 6 * 3^k - 1`. The pieces of the level's table (H1), the floor-cell
stops, the step from level to level, and the twin slot against the closed cells (H3 (c)).
-/

namespace LineS

/-- The slot of a column is its other member. -/
theorem slot_member (x : ℤ) : 2 - (1 - 6 * x) = 1 + 6 * x := by ring

/-- Above the floor, read on the member. -/
theorem above_iff (k : ℕ) (z : ℤ) : aboveFloor k z ↔ 6 * 3 ^ k - 1 ≤ |1 - 6 * z| := by
  unfold aboveFloor
  have hP : (0 : ℤ) < 3 ^ k := by positivity
  constructor
  · intro h
    rcases abs_cases z with ⟨e1, _⟩ | ⟨e1, _⟩ <;>
      rcases abs_cases (1 - 6 * z) with ⟨e2, _⟩ | ⟨e2, _⟩ <;> linarith
  · intro h
    by_contra hc
    have hc' : |z| + 1 ≤ 3 ^ k := Int.lt_iff_add_one_le.mp (not_le.mp hc)
    rcases abs_cases z with ⟨e1, _⟩ | ⟨e1, _⟩ <;>
      rcases abs_cases (1 - 6 * z) with ⟨e2, _⟩ | ⟨e2, _⟩ <;> linarith

/-- Every gear has a column. -/
theorem gear_col {p : ℤ} (h2 : ¬ (2 : ℤ) ∣ p) (h3 : ¬ (3 : ℤ) ∣ p) : ∃ z : ℤ, |1 - 6 * z| = |p| := by
  have h : p % 6 = 1 ∨ p % 6 = 5 := by omega
  rcases h with h | h
  · refine ⟨(1 - p) / 6, ?_⟩
    have e : 1 - 6 * ((1 - p) / 6) = p := by omega
    rw [e]
  · refine ⟨(1 + p) / 6, ?_⟩
    have e : 1 - 6 * ((1 + p) / 6) = -p := by omega
    rw [e, abs_neg]

theorem member_coprime_six (x : ℤ) :
    (¬ (2 : ℤ) ∣ 1 + 6 * x ∧ ¬ (3 : ℤ) ∣ 1 + 6 * x) ∧ (¬ (2 : ℤ) ∣ 1 - 6 * x ∧ ¬ (3 : ℤ) ∣ 1 - 6 * x) := by
  refine ⟨⟨?_, ?_⟩, ?_, ?_⟩ <;> omega

/-- The floor stop read through the slot: above the floor, not a twin column, and every prime
dividing a composite member is below `F_k`. -/
theorem stop_iff (k : ℕ) (x : ℤ) : floorStop k x ↔ aboveFloor k x ∧ ¬ sinkCol x ∧
    ∀ p : ℤ, Prime p → ((p ∣ 1 + 6 * x ∧ ¬ Prime (1 + 6 * x)) ∨ (p ∣ 1 - 6 * x ∧ ¬ Prime (1 - 6 * x))) →
      |p| < 6 * 3 ^ k - 1 := by
  unfold floorStop
  constructor
  · rintro ⟨ha, hs, hall⟩
    refine ⟨ha, hs, fun p hp hd => ?_⟩
    have hm := member_coprime_six x
    have h23 : ¬ (2 : ℤ) ∣ p ∧ ¬ (3 : ℤ) ∣ p := by
      rcases hd with ⟨d, -⟩ | ⟨d, -⟩
      · exact ⟨fun h => hm.1.1 (h.trans d), fun h => hm.1.2 (h.trans d)⟩
      · exact ⟨fun h => hm.2.1 (h.trans d), fun h => hm.2.2 (h.trans d)⟩
    obtain ⟨z, hz⟩ := gear_col h23.1 h23.2
    have hn := hall z ⟨p, hp, hz, hd⟩
    rw [above_iff, hz] at hn
    exact not_le.mp hn
  · rintro ⟨ha, hs, hall⟩
    refine ⟨ha, hs, fun z hz => ?_⟩
    obtain ⟨p, hp, hpz, hd⟩ := hz
    rw [above_iff, hpz]
    exact not_le.mpr (hall p hp hd)

/-- A column whose one member is prime and whose other member is a product of two numbers
below `F_k` (neither a unit) is a floor stop. -/
theorem prod_stop {k : ℕ} {x a b : ℤ} (ha : aboveFloor k x) (hr : Prime (1 - 6 * x))
    (hab : 1 + 6 * x = a * b) (ha1 : 1 < |a|) (hb1 : 1 < |b|) (haF : |a| < 6 * 3 ^ k - 1)
    (hbF : |b| < 6 * 3 ^ k - 1) : floorStop k x := by
  rw [stop_iff]
  have a0 : a ≠ 0 := by rintro rfl; rw [abs_zero] at ha1; norm_num at ha1
  have b0 : b ≠ 0 := by rintro rfl; rw [abs_zero] at hb1; norm_num at hb1
  refine ⟨ha, ?_, ?_⟩
  · rintro ⟨-, -, h⟩
    rw [hab] at h
    rcases h.irreducible.isUnit_or_isUnit rfl with hu | hu
    · rw [Int.isUnit_iff_abs_eq] at hu; linarith
    · rw [Int.isUnit_iff_abs_eq] at hu; linarith
  · intro p hp hd
    rcases hd with ⟨d, -⟩ | ⟨-, hn⟩
    · rw [hab] at d
      rcases hp.dvd_or_dvd d with d' | d'
      · have := Int.le_of_dvd (abs_pos.2 a0) ((abs_dvd_abs p a).2 d'); linarith
      · have := Int.le_of_dvd (abs_pos.2 b0) ((abs_dvd_abs p b).2 d'); linarith
    · exact absurd hr hn

/-- The floor-cell stop (K87 `floor_cell` at level `j`): when `4 * 9^(j+1) + 1` is prime, its
column is a floor stop of level `j + 1`, with slot `-(2 * 3^(j+1) - 1)(2 * 3^(j+1) + 1)`. -/
theorem cell_stop (j : ℕ) (hr : Prime ((1 : ℤ) + 12 * 3 ^ (2 * j + 1))) :
    floorStop (j + 1) (-(2 * 3 ^ (2 * j + 1))) := by
  have hP3 : (3 : ℤ) ≤ 3 ^ (j + 1) := by
    have h1 : (1 : ℤ) ≤ 3 ^ j := one_le_pow₀ (by norm_num)
    rw [pow_succ]; linarith
  have e : (3 : ℤ) ^ (2 * j + 1) * 3 = (3 ^ (j + 1)) ^ 2 := by ring
  apply prod_stop (a := 2 * 3 ^ (j + 1) - 1) (b := -(2 * 3 ^ (j + 1) + 1))
  · unfold aboveFloor
    rw [abs_neg, abs_of_pos (by positivity)]
    have e2 : (3 : ℤ) ^ (2 * j + 1) = 3 ^ (j + 1) * 3 ^ j := by ring
    have h1 : (1 : ℤ) ≤ 3 ^ j := one_le_pow₀ (by norm_num)
    rw [e2]; nlinarith
  · have e3 : (1 : ℤ) - 6 * -(2 * 3 ^ (2 * j + 1)) = 1 + 12 * 3 ^ (2 * j + 1) := by ring
    rw [e3]; exact hr
  · linear_combination (-4 : ℤ) * e
  · rw [abs_of_pos (by linarith)]; linarith
  · rw [abs_neg, abs_of_pos (by linarith)]; linarith
  · rw [abs_of_pos (by linarith), pow_succ]; rw [pow_succ] at hP3; linarith
  · rw [abs_neg, abs_of_pos (by linarith), pow_succ]; rw [pow_succ] at hP3; linarith

/-- H1 (a): two gears at or above `F` make the slot at least `F^2`. -/
theorem two_big {F a b : ℤ} (hF : 0 ≤ F) (ha : F ≤ |a|) (hb : F ≤ |b|) : F ^ 2 ≤ |a * b| := by
  rw [abs_mul, sq]; exact mul_le_mul ha hb hF (abs_nonneg a)

/-- H1 (c): the inverse class of a gear modulo `N` is unique. -/
theorem inv_unique {N g h1 h2 e : ℤ} (hc : IsCoprime g N) (hd1 : N ∣ g * h1 - e) (hd2 : N ∣ g * h2 - e) :
    N ∣ h1 - h2 := by
  have h : N ∣ g * (h1 - h2) := by
    have := dvd_sub hd1 hd2
    rwa [show g * h1 - e - (g * h2 - e) = g * (h1 - h2) by ring] at this
  exact hc.symm.dvd_of_dvd_mul_left h

theorem inv_eq {N h1 h2 : ℤ} (a1 : 0 < h1) (b1 : h1 < N) (a2 : 0 < h2) (b2 : h2 < N) (h : N ∣ h1 - h2) :
    h1 = h2 := by
  obtain ⟨t, ht⟩ := h
  have t1 : t < 1 := by
    by_contra hc
    have := not_lt.mp hc
    nlinarith
  have t2 : -1 < t := by
    by_contra hc
    have := not_lt.mp hc
    nlinarith
  have t0 : t = 0 := by omega
  subst t0; linarith

/-- H1 (c): the inverse for the other sign is the complement. -/
theorem inv_flip {N g h e : ℤ} (h1 : N ∣ g * h - e) : N ∣ g * (N - h) - (-e) := by
  have e1 : g * (N - h) - (-e) = N * g - (g * h - e) := by ring
  rw [e1]; exact dvd_sub (dvd_mul_right N g) h1

/-- H1 (c): a two-gear slot `s = σ g h` with `s = 1 mod N` is an inverse pair of sign `σ`. -/
theorem pair_sign {N s g h σ : ℤ} (hs : N ∣ s - 1) (hσ : σ = 1 ∨ σ = -1) (he : s = σ * (g * h)) :
    N ∣ g * h - σ := by
  have e1 : g * h - σ = σ * (s - 1) := by rcases hσ with rfl | rfl <;> rw [he] <;> ring
  rw [e1]; exact dvd_mul_of_dvd_right hs σ

/-- H1 (d): a tower prime of level `k + 1` is one of level `k`. -/
theorem level_down {r e : ℤ} (k : ℕ) (h : 2 * 3 ^ (k + 2) ∣ r - e) : 2 * 3 ^ (k + 1) ∣ r - e :=
  (Dvd.intro 3 (by ring) : (2 : ℤ) * 3 ^ (k + 1) ∣ 2 * 3 ^ (k + 2)).trans h

theorem floor_up (k : ℕ) : (6 : ℤ) * 3 ^ k - 1 < 6 * 3 ^ (k + 1) - 1 := by
  have : (0 : ℤ) < 3 ^ k := by positivity
  rw [pow_succ]; linarith

/-- H1 (d): a floor stop stays a floor stop one level up. -/
theorem stop_up {k : ℕ} {x : ℤ} (h : floorStop k x) (ha : aboveFloor (k + 1) x) : floorStop (k + 1) x := by
  rw [stop_iff] at h ⊢
  obtain ⟨-, hs, hall⟩ := h
  exact ⟨ha, hs, fun p hp hd => (hall p hp hd).trans (floor_up k)⟩

/-- The column view of the floor stop is symmetric under the mirror. -/
theorem stop_neg {k : ℕ} {x : ℤ} (h : floorStop k x) : floorStop k (-x) := by
  rw [stop_iff] at h ⊢
  obtain ⟨ha, hs, hall⟩ := h
  refine ⟨?_, ?_, fun p hp hd => hall p hp ?_⟩
  · unfold aboveFloor at ha ⊢; rwa [abs_neg]
  · intro h'
    have := sink_neg h'
    rw [neg_neg] at this
    exact hs this
  · have e1 : (1 : ℤ) + 6 * -x = 1 - 6 * x := by ring
    have e2 : (1 : ℤ) - 6 * -x = 1 + 6 * x := by ring
    rw [e1, e2] at hd
    tauto

/-- H1 (e): the tooth of a gear in the slot, from level `k + 1` to level `k` (column `w` to `3w`). -/
theorem slot_step (g : ℤ) (k : ℕ) (w : ℤ) :
    g ∣ 1 + 6 * 3 ^ (k + 1) * w ↔ g ∣ 1 + 6 * 3 ^ k * (3 * w) := by
  rw [show (6 : ℤ) * 3 ^ (k + 1) * w = 6 * 3 ^ k * (3 * w) by ring]

/-- H3 (c): a prime slot `s = 1 mod N` holds no gear below `N - 1`. -/
theorem twin_slot_gear {N s g : ℤ} (hN : 3 ≤ N) (hs : N ∣ s - 1) (hs1 : s ≠ 1) (hp : Prime s)
    (hg : Prime g) (hd : g ∣ s) : N - 1 ≤ |g| := by
  have hs2 : s ≠ -1 := by
    rintro rfl
    have h2 : N ∣ (2 : ℤ) := by
      rw [show (2 : ℤ) = -((-1) - 1) by norm_num]; exact dvd_neg.2 hs
    have := Int.le_of_dvd (by norm_num) h2
    linarith
  have hF := class_floor hs1 hs2 (Or.inl hs)
  obtain ⟨c, hc⟩ := hd
  rcases hp.irreducible.isUnit_or_isUnit hc with hu | hu
  · exact absurd hu hg.not_isUnit
  · rw [Int.isUnit_iff_abs_eq] at hu
    have : |s| = |g| := by rw [hc, abs_mul, hu, mul_one]
    rw [← this]; exact hF

/-- L99.5 on the - leg at general `j`. -/
theorem pow_level_minus (r X : ℤ) (j k : ℕ) (h : r ∣ Tc^[j + k] X - 1) :
    r ∣ ((Tc^[k] X) ^ (3 ^ j) - Tc^[j] (Tc^[k] X) + 1) - (Tc^[k] X) ^ (3 ^ j) := by
  rw [Function.iterate_add_apply] at h
  have e : ((Tc^[k] X) ^ (3 ^ j) - Tc^[j] (Tc^[k] X) + 1) - (Tc^[k] X) ^ (3 ^ j)
      = -(Tc^[j] (Tc^[k] X) - 1) := by ring
  rw [e]; exact dvd_neg.2 h

end LineS
