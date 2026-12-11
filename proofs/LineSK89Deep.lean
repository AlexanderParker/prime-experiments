import LineSK88Ray

/-!
# Line S, K89: the deep numbers of a scale, and the legs as the deep twins the construction supplies

`deep j m`: every prime factor `q` of `m` has `q ≥ 5` and `3^(j+1) ∣ q - 1` or `q + 1`.
`deepTwin j M`: `M - 1` and `M + 1` are both deep of scale `j`.

* G1. `six_deep`: if `T^j(X) = 6a`, then `T^j(X)` is a deep twin of scale `j`; this is `gate_depth` at every prime
  factor, with 2 and 3 excluded by `6 ∣ T^j(X)`. `leg_deep`: every leg of every base. `tower_deep`: every `X ∈ 3ℤ` at
  every level `j ≥ 1` (`tower_six`). `leg_open`: the column of `T^j(6n)` is open below the floor.
* G2. `deep_floor`: a prime factor of a deep number is at least `F_j`. `deep_prime`: a deep number of size below
  `F_j^2` is prime. `deep_open`: a deep twin is open below the floor. `member_deep`, `open_deep`: in the window an
  open column is a deep twin. `window_deep`: `windowFree` holds exactly when, at unboundedly many scales, a deep twin
  `6y` with `3^j ∣ y`, `y ≠ 0`, has both members below `F_j^2`.
* G3. `congr_deep`: for `6 ∣ M`, `(M^2 - 1) ∣ T^j(X) - M` makes `M` a deep twin (no size hypothesis).
  `two_fixed`: without `6 ∣ M` the statement fails at `M = 2` (`T(2) = 2`). `twin_congr`: a twin prime pair around
  `6 * 3^j * w` satisfies the congruence (no size hypothesis).
* G4. `tc_nine`, `tower_big`: `T^(i+2)(X) ≥ 2916 * 9^i` for `X ≥ 3`. `window_tower`: for `X ∈ 3ℤ`, `X ≥ 3`, `j ≥ 1`,
  `T^j(X) + 1 < F_j^2` exactly when `j = 1` and `X ∈ {3, 6}`. `leg_window`: for bases `n ≥ 1`, exactly `(n, j) = (1, 1)`.
-/

namespace LineS

def deep (j : ℕ) (m : ℤ) : Prop :=
  ∀ q : ℕ, q.Prime → (q : ℤ) ∣ m → 5 ≤ q ∧ ((3 : ℤ) ^ (j + 1) ∣ (q : ℤ) - 1 ∨ (3 : ℤ) ^ (j + 1) ∣ (q : ℤ) + 1)

def deepTwin (j : ℕ) (M : ℤ) : Prop := deep j (M - 1) ∧ deep j (M + 1)

theorem deep_five {q : ℕ} (hq : q.Prime) {a s : ℤ} (hs : s = 1 ∨ s = -1) (h : (q : ℤ) ∣ 6 * a - s) : 5 ≤ q := by
  by_contra hlt
  have h2 := hq.two_le
  have hlt' : q < 5 := by omega
  interval_cases q
  · rcases hs with rfl | rfl <;> (try push_cast at h) <;> omega
  · rcases hs with rfl | rfl <;> (try push_cast at h) <;> omega
  · exact absurd hq (by norm_num)

theorem tower_six {X : ℤ} (hX : 3 ∣ X) {j : ℕ} (hj : 1 ≤ j) : (6 : ℤ) ∣ Tc^[j] X := by
  obtain ⟨t, rfl⟩ := hX
  obtain ⟨i, rfl⟩ : ∃ i, j = i + 1 := ⟨j - 1, by omega⟩
  rw [Function.iterate_succ_apply]
  obtain ⟨m, hm⟩ := six_dvd_T_three t
  rw [hm]
  exact six_tower m i

theorem six_deep {X a : ℤ} {j : ℕ} (ha : Tc^[j] X = 6 * a) : deepTwin j (Tc^[j] X) := by
  have key : ∀ s : ℤ, (s = 1 ∨ s = -1) → deep j (Tc^[j] X - s) := by
    intro s hs
    unfold deep
    intro q hq hd
    have h5 : 5 ≤ q := deep_five hq hs (by rw [← ha]; exact hd)
    have : Fact q.Prime := ⟨hq⟩
    refine ⟨h5, gate_depth q h5 X j ?_⟩
    rcases hs with rfl | rfl
    · exact Or.inl hd
    · right
      rw [show Tc^[j] X + 1 = Tc^[j] X - -1 by ring]
      exact hd
  unfold deepTwin
  refine ⟨key 1 (Or.inl rfl), ?_⟩
  rw [show Tc^[j] X + 1 = Tc^[j] X - -1 by ring]
  exact key (-1) (Or.inr rfl)

theorem leg_deep (n : ℤ) (j : ℕ) : deepTwin j (Tc^[j] (6 * n)) := by
  obtain ⟨a, ha⟩ := six_tower n j
  exact six_deep ha

theorem tower_deep {X : ℤ} (hX : 3 ∣ X) {j : ℕ} (hj : 1 ≤ j) : deepTwin j (Tc^[j] X) := by
  obtain ⟨a, ha⟩ := tower_six hX hj
  exact six_deep ha

theorem deep_floor {j : ℕ} {m : ℤ} (h : deep j m) {q : ℕ} (hq : q.Prime) (hd : (q : ℤ) ∣ m) :
    6 * 3 ^ j - 1 ≤ (q : ℤ) := by
  obtain ⟨h5, hg⟩ := h q hq hd
  have h5' : (5 : ℤ) ≤ q := by exact_mod_cast h5
  have hodd : (2 : ℤ) ∣ (q : ℤ) - 1 ∧ (2 : ℤ) ∣ (q : ℤ) + 1 := by
    rcases hq.eq_two_or_odd' with h2 | ⟨c, hc⟩
    · omega
    · refine ⟨⟨(c : ℤ), ?_⟩, ⟨(c : ℤ) + 1, ?_⟩⟩ <;> rw [hc] <;> push_cast <;> ring
  have cop : IsCoprime (2 : ℤ) ((3 : ℤ) ^ (j + 1)) := IsCoprime.pow_right ⟨-1, 1, by norm_num⟩
  rcases hg with hg | hg
  · have hle := Int.le_of_dvd (by omega) (cop.mul_dvd hodd.1 hg)
    rw [pow_succ] at hle
    linarith
  · have hle := Int.le_of_dvd (by omega) (cop.mul_dvd hodd.2 hg)
    rw [pow_succ] at hle
    linarith

theorem deep_prime {j : ℕ} {m : ℤ} (h : deep j m) (h1 : 1 < |m|) (h2 : |m| < (6 * 3 ^ j - 1) ^ 2) :
    Prime m := by
  have hP : (0 : ℤ) < 3 ^ j := by positivity
  exact gear_free_prime (by omega) h1 h2 (fun r hr hd => deep_floor h hr hd)

theorem deep_open {j : ℕ} {y : ℤ} (h1 : deep j (6 * y - 1)) (h2 : deep j (6 * y + 1)) :
    colOpen (6 * 3 ^ j - 1) y := by
  unfold colOpen
  intro p hp h5 hpF
  refine ⟨fun hd => ?_, fun hd => ?_⟩
  · have := deep_floor h1 hp (by rw [show 6 * y - 1 = -(1 - 6 * y) by ring]; exact dvd_neg.mpr hd)
    linarith
  · have := deep_floor h2 hp (by rw [show 6 * y + 1 = 1 + 6 * y by ring]; exact hd)
    linarith

theorem leg_open (n : ℤ) (j : ℕ) : ∃ y : ℤ, Tc^[j] (6 * n) = 6 * y ∧ colOpen (6 * 3 ^ j - 1) y := by
  obtain ⟨y, hy⟩ := six_tower n j
  have hd := six_deep hy
  rw [hy] at hd
  unfold deepTwin at hd
  exact ⟨y, hy, deep_open hd.1 hd.2⟩

theorem member_deep {j : ℕ} {y s : ℤ} (hs : s = 1 ∨ s = -1) (hy0 : y ≠ 0) (hy3 : (3 : ℤ) ^ j ∣ y)
    (hb : |6 * y - s| < (6 * 3 ^ j - 1) ^ 2)
    (hfl : ∀ q : ℕ, q.Prime → (q : ℤ) ∣ 6 * y - s → 6 * 3 ^ j - 1 ≤ (q : ℤ)) : deep j (6 * y - s) := by
  have hP : (0 : ℤ) < 3 ^ j := by positivity
  have hgt : 1 < |6 * y - s| := by
    have := member_gt hy0
    rcases hs with rfl | rfl
    · rw [abs_sub_comm]; exact this.1
    · rw [show 6 * y - -1 = 1 + 6 * y by ring]; exact this.2
  have hpr : Prime (6 * y - s) := gear_free_prime (by omega) hgt hb hfl
  have h6 : (3 : ℤ) ^ (j + 1) ∣ 6 * y := by
    obtain ⟨c, hc⟩ := hy3
    exact ⟨2 * c, by rw [hc, pow_succ]; ring⟩
  unfold deep
  intro q hq hd
  refine ⟨deep_five hq hs hd, ?_⟩
  have hn := Int.prime_iff_natAbs_prime.mp hpr
  have hqn : q = (6 * y - s).natAbs := (Nat.prime_dvd_prime_iff_eq hq hn).mp (Int.natCast_dvd.mp hd)
  have eq : (q : ℤ) = |6 * y - s| := by rw [hqn]; exact Int.natCast_natAbs _
  rcases abs_cases (6 * y - s) with ⟨h, _⟩ | ⟨h, _⟩ <;> rw [h] at eq <;> rcases hs with rfl | rfl
  · right; rw [show (q : ℤ) + 1 = 6 * y by linarith]; exact h6
  · left; rw [show (q : ℤ) - 1 = 6 * y by linarith]; exact h6
  · left; rw [show (q : ℤ) - 1 = -(6 * y) by linarith]; exact dvd_neg.mpr h6
  · right; rw [show (q : ℤ) + 1 = -(6 * y) by linarith]; exact dvd_neg.mpr h6

theorem open_deep {j : ℕ} {y : ℤ} (hy0 : y ≠ 0) (hy3 : (3 : ℤ) ^ j ∣ y)
    (hb1 : |1 - 6 * y| < (6 * 3 ^ j - 1) ^ 2) (hb2 : |1 + 6 * y| < (6 * 3 ^ j - 1) ^ 2)
    (ho : colOpen (6 * 3 ^ j - 1) y) : deepTwin j (6 * y) := by
  unfold colOpen at ho
  have fl : ∀ s : ℤ, (s = 1 ∨ s = -1) → ∀ q : ℕ, q.Prime → (q : ℤ) ∣ 6 * y - s → 6 * 3 ^ j - 1 ≤ (q : ℤ) := by
    intro s hs q hq hd
    by_contra hlt
    have h5 := deep_five hq hs hd
    have := ho q hq h5 (not_le.mp hlt)
    rcases hs with rfl | rfl
    · exact this.1 (by rw [show 1 - 6 * y = -(6 * y - 1) by ring]; exact dvd_neg.mpr hd)
    · exact this.2 (by rw [show 1 + 6 * y = 6 * y - -1 by ring]; exact hd)
  unfold deepTwin
  refine ⟨member_deep (Or.inl rfl) hy0 hy3 (by rw [abs_sub_comm]; exact hb1) (fl 1 (Or.inl rfl)), ?_⟩
  rw [show 6 * y + 1 = 6 * y - -1 by ring]
  exact member_deep (Or.inr rfl) hy0 hy3 (by rw [show 6 * y - -1 = 1 + 6 * y by ring]; exact hb2)
    (fl (-1) (Or.inr rfl))

theorem window_deep : windowFree ↔ ∀ J : ℕ, ∃ j : ℕ, J ≤ j ∧ 1 ≤ j ∧ ∃ y : ℤ, y ≠ 0 ∧ (3 : ℤ) ^ j ∣ y ∧
    |1 - 6 * y| < (6 * 3 ^ j - 1) ^ 2 ∧ |1 + 6 * y| < (6 * 3 ^ j - 1) ^ 2 ∧ deepTwin j (6 * y) := by
  unfold windowFree
  constructor
  · intro h J
    obtain ⟨j, hJ, hj, y, hy0, hy3, hb1, hb2, ho⟩ := h J
    exact ⟨j, hJ, hj, y, hy0, hy3, hb1, hb2, open_deep hy0 hy3 hb1 hb2 ho⟩
  · intro h J
    obtain ⟨j, hJ, hj, y, hy0, hy3, hb1, hb2, hd⟩ := h J
    unfold deepTwin at hd
    exact ⟨j, hJ, hj, y, hy0, hy3, hb1, hb2, deep_open hd.1 hd.2⟩

theorem congr_deep {j : ℕ} {M X : ℤ} (hM : 6 ∣ M) (h : M ^ 2 - 1 ∣ Tc^[j] X - M) : deepTwin j M := by
  obtain ⟨a, ha⟩ := hM
  have e : M ^ 2 - 1 = (M - 1) * (M + 1) := by ring
  rw [e] at h
  unfold deepTwin deep
  constructor
  · intro q hq hd
    have h5 : 5 ≤ q := deep_five hq (Or.inl rfl) (by rw [← ha]; exact hd)
    have : Fact q.Prime := ⟨hq⟩
    refine ⟨h5, gate_depth q h5 X j (Or.inl ?_)⟩
    have d := hd.trans (dvd_trans (dvd_mul_right (M - 1) (M + 1)) h)
    have r : Tc^[j] X - 1 = (Tc^[j] X - M) + (M - 1) := by ring
    rw [r]
    exact dvd_add d hd
  · intro q hq hd
    have h5 : 5 ≤ q := deep_five hq (Or.inr rfl) (by rw [show 6 * a - -1 = M + 1 by rw [ha]; ring]; exact hd)
    have : Fact q.Prime := ⟨hq⟩
    refine ⟨h5, gate_depth q h5 X j (Or.inr ?_)⟩
    have d := hd.trans (dvd_trans (dvd_mul_left (M + 1) (M - 1)) h)
    have r : Tc^[j] X + 1 = (Tc^[j] X - M) + (M + 1) := by ring
    rw [r]
    exact dvd_add d hd

theorem two_fixed (j : ℕ) : ((2 : ℤ) ^ 2 - 1 ∣ Tc^[j] 2 - 2) ∧ ¬ deepTwin j 2 := by
  have h2 : Tc 2 = 2 := by unfold Tc; norm_num
  refine ⟨by rw [Function.iterate_fixed h2]; simp, ?_⟩
  unfold deepTwin deep
  rintro ⟨_, h3⟩
  have := (h3 3 Nat.prime_three (by norm_num)).1
  omega

theorem twin_congr {j : ℕ} {w : ℤ} (p1 : Prime (6 * 3 ^ j * w - 1)) (p2 : Prime (6 * 3 ^ j * w + 1)) :
    ∃ X : ℤ, (6 * 3 ^ j * w) ^ 2 - 1 ∣ Tc^[j] X - 6 * 3 ^ j * w := by
  have e : (6 * 3 ^ j * w) ^ 2 - 1 = (6 * 3 ^ j * w - 1) * (6 * 3 ^ j * w + 1) := by ring
  have huv : (3 * 3 ^ j * w) * (6 * 3 ^ j * w - 1) + (1 - 3 * 3 ^ j * w) * (6 * 3 ^ j * w + 1) = 1 := by ring
  have q2e : (1 : ℤ) + 6 * (3 ^ j * w) = 6 * 3 ^ j * w + 1 := by ring
  have q1e : (1 : ℤ) + 6 * -(3 ^ j * w) = -(6 * 3 ^ j * w - 1) := by ring
  have hy : (3 : ℤ) ^ j ∣ 3 ^ j * w := dvd_mul_right _ _
  have q2 : Prime (1 + 6 * (3 ^ j * w)) := by rw [q2e]; exact p2
  have q1 : Prime (1 + 6 * -(3 ^ j * w)) := by rw [q1e]; exact p1.neg
  obtain ⟨n2, hn2⟩ := deep_member q2 hy
  obtain ⟨n1, hn1⟩ := deep_member q1 (dvd_neg.mpr hy)
  rw [q2e] at hn2
  rw [q1e, neg_dvd] at hn1
  generalize hMdef : 6 * 3 ^ j * w = M at e huv hn1 hn2 ⊢
  have a1 : M - 1 ∣ Tc^[j] (-(6 * n1)) - 1 := by
    rw [tc_iter_neg, show -Tc^[j] (6 * n1) - 1 = -(Tc^[j] (6 * n1) + 1) by ring]
    exact dvd_neg.mpr hn1
  obtain ⟨X, c1, c2⟩ := crt_free ⟨_, _, huv⟩ (-(6 * n1)) (6 * n2)
  refine ⟨X, ?_⟩
  have d1 : M - 1 ∣ Tc^[j] X - M := by
    have d := tc_iter_dvd_sub (M - 1) _ _ c1 j
    have r : Tc^[j] X - M = (Tc^[j] X - Tc^[j] (-(6 * n1))) + (Tc^[j] (-(6 * n1)) - 1) - (M - 1) := by ring
    rw [r]
    exact dvd_sub (dvd_add d a1) (dvd_refl _)
  have d2 : M + 1 ∣ Tc^[j] X - M := by
    have d := tc_iter_dvd_sub (M + 1) _ _ c2 j
    have r : Tc^[j] X - M = (Tc^[j] X - Tc^[j] (6 * n2)) + (Tc^[j] (6 * n2) + 1) - (M + 1) := by ring
    rw [r]
    exact dvd_sub (dvd_add d hn2) (dvd_refl _)
  rw [e]
  exact IsCoprime.mul_dvd ⟨_, _, huv⟩ d1 d2

theorem cube_ge {x c : ℤ} (h3 : 3 ≤ c) (h : c ≤ x) : c * (c ^ 2 - 3) ≤ Tc x := by
  have h1 : c ^ 2 ≤ x ^ 2 := by nlinarith
  have h2 := mul_le_mul h (by linarith : c ^ 2 - 3 ≤ x ^ 2 - 3) (by nlinarith) (by linarith)
  have e : Tc x = x * (x ^ 2 - 3) := by unfold Tc; ring
  rw [e]
  exact h2

theorem tc_nine {y : ℤ} (h : 4 ≤ y) : 9 * y ≤ Tc y := by
  have h1 : 16 ≤ y ^ 2 := by nlinarith
  have h2 : 0 ≤ y * (y ^ 2 - 12) := mul_nonneg (by linarith) (by linarith)
  have e : Tc y - 9 * y = y * (y ^ 2 - 12) := by unfold Tc; ring
  linarith

theorem tower_big {X : ℤ} (hX : 3 ≤ X) (i : ℕ) : 2916 * (3 ^ i) ^ 2 ≤ Tc^[i + 2] X := by
  induction i with
  | zero =>
    show (2916 : ℤ) * (3 ^ 0) ^ 2 ≤ Tc (Tc X)
    have h1 : 18 ≤ Tc X := by have := cube_ge (le_refl 3) hX; norm_num at this; linarith
    have h3 : 2916 ≤ Tc (Tc X) := by have := cube_ge (by norm_num) h1; norm_num at this; linarith
    norm_num
    exact h3
  | succ i ih =>
    rw [show i + 1 + 2 = (i + 2) + 1 by omega, Function.iterate_succ_apply']
    have hP : (1 : ℤ) ≤ 3 ^ i := by
      have : (0 : ℤ) < 3 ^ i := by positivity
      omega
    have h4 : (4 : ℤ) ≤ Tc^[i + 2] X := by nlinarith
    have h9 := tc_nine h4
    have e : (2916 : ℤ) * (3 ^ (i + 1)) ^ 2 = 9 * (2916 * (3 ^ i) ^ 2) := by rw [pow_succ]; ring
    rw [e]
    linarith

theorem window_tower {X : ℤ} (hX3 : 3 ∣ X) (hX : 3 ≤ X) {j : ℕ} (hj : 1 ≤ j) :
    Tc^[j] X + 1 < (6 * 3 ^ j - 1) ^ 2 ↔ j = 1 ∧ (X = 3 ∨ X = 6) := by
  rcases Nat.lt_or_ge j 2 with hj2 | hj2
  · obtain rfl : j = 1 := by omega
    rw [Function.iterate_one]
    constructor
    · intro h
      have h9 : X < 9 := by
        by_contra hc
        have hc' : (9 : ℤ) ≤ X := not_lt.mp hc
        have := cube_ge (by norm_num) hc'
        norm_num at h this
        linarith
      refine ⟨rfl, ?_⟩
      omega
    · rintro ⟨_, rfl | rfl⟩ <;> norm_num [Tc]
  · obtain ⟨k, rfl⟩ : ∃ k, j = k + 2 := ⟨j - 2, by omega⟩
    have hb := tower_big hX k
    have hP : (1 : ℤ) ≤ 3 ^ k := by
      have : (0 : ℤ) < 3 ^ k := by positivity
      omega
    constructor
    · intro h
      exfalso
      have e : (6 * (3 : ℤ) ^ (k + 2) - 1) ^ 2 = 2916 * (3 ^ k) ^ 2 - 108 * 3 ^ k + 1 := by
        rw [pow_add]; ring
      rw [e] at h
      linarith
    · rintro ⟨h, _⟩
      omega

theorem leg_window {n : ℤ} (hn : 1 ≤ n) {j : ℕ} (hj : 1 ≤ j) :
    Tc^[j] (6 * n) + 1 < (6 * 3 ^ j - 1) ^ 2 ↔ n = 1 ∧ j = 1 := by
  rw [window_tower ⟨2 * n, by ring⟩ (by omega) hj]
  constructor
  · rintro ⟨h1, h | h⟩
    · omega
    · exact ⟨by omega, h1⟩
  · rintro ⟨rfl, rfl⟩
    exact ⟨rfl, Or.inr (by norm_num)⟩

end LineS
