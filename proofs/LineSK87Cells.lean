import LineSK86Window

/-!
# Line S, K87: the box in window form, and the inverse-class pairing as maps on strikes

`N = 6 * 3^j`, `F_j = N - 1`. A strike is `(p, m, w, s)` with `p * m = N * w - s` (`s = 1` left member, `s = -1` right
member).

* `windowFree`: for every bound there is a scale `j ≥ 1` with an open column `y` (`3^j ∣ y`, both members below
  `F_j^2`). No tower in the statement.
* `cert_window`, `window_base` (V1): `certFree n` gives `windowFree`; `windowFree` gives `baseFree`.
* `small_factor`: the smaller factor of a number below `F'^2` is below `F'` (the last step of the two-factor law).
* `double_member`, `double_window`, `double_open` (V2): the product of the two members is the left member of column
  `6 w^2` at scale `2j` and of column `2 w^2` at scale `2j + 1`; those columns lie in their windows iff `w < 3^j`,
  resp. `w < 3^(j+1)`; a column is open iff no gear below the floor divides the product of its members.
* `strike_p1` .. `strike_p4`, `strike_p12` (P1-P4): the maps on strikes.
* `cell_col`, `cell_whole`, `cell_sum`: a strike with both factors in `[2, N - 2]` has its whole Klein cell
  `(p, m), (N - p, m), (p, N - m), (N - p, N - m)` on columns `1 .. N - 3`; the four columns sum to `N`.
* `cut_origin`: a strike with cofactor above `N` has its P2 image at a column `≤ 0`.
* `unit_ge`, `identity_trivial`: a factor `x > 1` with `x ≡ ±1 (mod N)` is at least `N - 1`; inside the window no
  member has a nontrivial factorization in the identity class.
* `floor_teeth`, `floor_strike`, `floor_cell`: the floor's teeth bracket the window; the cell over the identity at the
  next scale.
-/

namespace LineS

/-- The box in window form. -/
def windowFree : Prop :=
  ∀ J : ℕ, ∃ j : ℕ, J ≤ j ∧ 1 ≤ j ∧ ∃ y : ℤ, y ≠ 0 ∧ (3 : ℤ) ^ j ∣ y ∧
    |1 - 6 * y| < (6 * 3 ^ j - 1) ^ 2 ∧ |1 + 6 * y| < (6 * 3 ^ j - 1) ^ 2 ∧ colOpen (6 * 3 ^ j - 1) y

theorem cert_window {n : ℤ} (h : certFree n) : windowFree := by
  intro J
  obtain ⟨k, hk, hk1, y, hy, s1, s2, h1, n', h2⟩ := h J
  have h3 := leg_column h1
  exact ⟨k, hk, hk1, y, hy, h3, s1, s2, (bridge hy h3 s1 s2).mpr ⟨⟨n, h1⟩, ⟨n', h2⟩⟩⟩

theorem window_base (h : windowFree) : baseFree := by
  apply three_base
  intro N
  obtain ⟨j, hj, hj1, y, hy, h3, s1, s2, hO⟩ := h N.toNat
  have hp := (regime_twin_iff hy h3 s1 s2).mpr ((bridge hy h3 s1 s2).mp hO)
  refine ⟨|y|, ?_, (twin_column y).mpr hp, ?_⟩
  · have a1 : (3 : ℤ) ^ j ≤ |y| := Int.le_of_dvd (abs_pos.mpr hy) ((dvd_abs _ _).mpr h3)
    have a2 := nat_lt_three_pow j
    have a3 : (N.toNat : ℤ) ≤ j := by exact_mod_cast hj
    have a4 : N ≤ (N.toNat : ℤ) := by omega
    linarith
  · exact (dvd_abs _ _).mpr ((dvd_pow_self (3 : ℤ) (by omega : j ≠ 0)).trans h3)

theorem small_factor {a b M F' : ℤ} (ha : 0 ≤ a) (hab : a ≤ b) (h : a * b = M) (hM : M < F' ^ 2)
    (hF : 0 ≤ F') : a < F' := by
  by_contra hc
  push Not at hc
  have : F' * F' ≤ a * b := mul_le_mul hc (hc.trans hab) hF ha
  rw [sq] at hM
  linarith

theorem double_member (j : ℕ) (w : ℤ) :
    (6 * 3 ^ j * w - 1) * (6 * 3 ^ j * w + 1) = 6 * 3 ^ (2 * j) * (6 * w ^ 2) - 1 ∧
    (6 * 3 ^ j * w - 1) * (6 * 3 ^ j * w + 1) = 6 * 3 ^ (2 * j + 1) * (2 * w ^ 2) - 1 := by
  constructor
  · rw [pow_mul']; ring
  · rw [pow_succ, pow_mul']; ring

theorem double_window (j : ℕ) {w : ℤ} (hw : 0 ≤ w) :
    (6 * w ^ 2 < 6 * 3 ^ (2 * j) - 2 ↔ w < 3 ^ j) ∧
    (2 * w ^ 2 < 6 * 3 ^ (2 * j + 1) - 2 ↔ w < 3 ^ (j + 1)) := by
  have ha : (1 : ℤ) ≤ 3 ^ j := by
    have : (0 : ℤ) < 3 ^ j := by positivity
    omega
  have e1 : (3 : ℤ) ^ (2 * j) = (3 ^ j) ^ 2 := by rw [pow_mul']
  have e2 : (3 : ℤ) ^ (2 * j + 1) = 3 * (3 ^ j) ^ 2 := by rw [pow_succ, pow_mul']; ring
  have e3 : (3 : ℤ) ^ (j + 1) = 3 * 3 ^ j := by rw [pow_succ]; ring
  rw [e1, e2, e3]
  generalize (3 : ℤ) ^ j = a at ha ⊢
  constructor
  · constructor
    · intro h
      by_contra hc
      push Not at hc
      have := mul_le_mul hc hc (by linarith) hw
      nlinarith
    · intro h
      have h1 : 0 ≤ a - 1 - w := by linarith
      have h2 : 0 ≤ a - 1 + w := by linarith
      nlinarith [mul_nonneg h1 h2]
  · constructor
    · intro h
      by_contra hc
      push Not at hc
      have := mul_le_mul hc hc (by linarith) hw
      nlinarith
    · intro h
      have h1 : 0 ≤ 3 * a - 1 - w := by linarith
      have h2 : 0 ≤ 3 * a - 1 + w := by linarith
      nlinarith [mul_nonneg h1 h2]

theorem double_open (F y : ℤ) :
    colOpen F y ↔ ∀ p : ℕ, p.Prime → 5 ≤ p → (p : ℤ) < F → ¬ (p : ℤ) ∣ (1 - 6 * y) * (1 + 6 * y) := by
  constructor
  · intro h p hp h5 hlt hd
    rcases (Nat.prime_iff_prime_int.mp hp).dvd_or_dvd hd with d | d
    · exact (h p hp h5 hlt).1 d
    · exact (h p hp h5 hlt).2 d
  · intro h p hp h5 hlt
    exact ⟨fun d => h p hp h5 hlt (dvd_mul_of_dvd_left d _),
      fun d => h p hp h5 hlt (dvd_mul_of_dvd_right d _)⟩

/-- P1, the complement of the divisor: the same cofactor, the other member, column `m - w`. -/
theorem strike_p1 {N p m w s : ℤ} (h : p * m = N * w - s) : (N - p) * m = N * (m - w) + s := by
  linear_combination -h

/-- P2, the complement of the cofactor: the other member, column `p - w`. -/
theorem strike_p2 {N p m w s : ℤ} (h : p * m = N * w - s) : p * (N - m) = N * (p - w) + s := by
  linear_combination -h

/-- P1 then P2: the same member side, column `N - p - m + w`. -/
theorem strike_p12 {N p m w s : ℤ} (h : p * m = N * w - s) :
    (N - p) * (N - m) = N * (N - p - m + w) - s := by
  linear_combination h

/-- P3, the reduction: the tooth progression of the divisor. -/
theorem strike_p3 {N p m w s : ℤ} (h : p * m = N * w - s) (b : ℤ) :
    p * (m - N * b) = N * (w - p * b) - s := by
  linear_combination h

/-- P4, the exchange. -/
theorem strike_p4 {N p m w s : ℤ} (h : p * m = N * w - s) : m * p = N * w - s := by
  linear_combination h

theorem cell_col {N x y c s : ℤ} (hN : 3 ≤ N) (hx1 : 2 ≤ x) (hx2 : x ≤ N - 2) (hy1 : 2 ≤ y)
    (hy2 : y ≤ N - 2) (hs : s = 1 ∨ s = -1) (h : x * y = N * c - s) : 1 ≤ c ∧ c ≤ N - 3 := by
  have hxy1 : 4 ≤ x * y := by nlinarith
  have hxy2 : x * y ≤ (N - 2) * (N - 2) := mul_le_mul hx2 hy2 (by linarith) (by linarith)
  constructor
  · by_contra hc
    push Not at hc
    have : N * c ≤ 0 := by nlinarith
    rcases hs with rfl | rfl <;> linarith
  · by_contra hc
    push Not at hc
    have : N * (N - 2) ≤ N * c := mul_le_mul_of_nonneg_left (by linarith) (by linarith)
    rcases hs with rfl | rfl <;> nlinarith

theorem cell_whole {N p m w s : ℤ} (hN : 3 ≤ N) (hp1 : 2 ≤ p) (hp2 : p ≤ N - 2) (hm1 : 2 ≤ m)
    (hm2 : m ≤ N - 2) (hs : s = 1 ∨ s = -1) (h : p * m = N * w - s) :
    (1 ≤ w ∧ w ≤ N - 3) ∧ (1 ≤ m - w ∧ m - w ≤ N - 3) ∧ (1 ≤ p - w ∧ p - w ≤ N - 3) ∧
      (1 ≤ N - p - m + w ∧ N - p - m + w ≤ N - 3) := by
  have hs' : -s = 1 ∨ -s = -1 := by rcases hs with rfl | rfl <;> omega
  refine ⟨cell_col hN hp1 hp2 hm1 hm2 hs h, ?_, ?_, ?_⟩
  · exact cell_col (x := N - p) (y := m) (c := m - w) hN (by linarith) (by linarith) hm1 hm2 hs'
      (by linear_combination -h)
  · exact cell_col (x := p) (y := N - m) (c := p - w) hN hp1 hp2 (by linarith) (by linarith) hs'
      (by linear_combination -h)
  · exact cell_col (x := N - p) (y := N - m) (c := N - p - m + w) hN (by linarith) (by linarith)
      (by linarith) (by linarith) hs (by linear_combination h)

theorem cell_sum (N p m w : ℤ) : w + (m - w) + (p - w) + (N - p - m + w) = N := by ring

theorem cut_origin {N p m w s : ℤ} (hN : 0 < N) (hp : 1 ≤ p) (hm : N < m) (hs : s = 1 ∨ s = -1)
    (h : p * m = N * w - s) : p - w ≤ 0 := by
  have h1 : p * (N + 1) ≤ p * m := mul_le_mul_of_nonneg_left (by linarith) (by linarith)
  have h2 : N * p ≤ N * w := by rcases hs with rfl | rfl <;> nlinarith
  have := le_of_mul_le_mul_left h2 hN
  linarith

theorem unit_ge {N x ε : ℤ} (hN : 2 ≤ N) (hε : ε = 1 ∨ ε = -1) (hx : 1 < x) (hd : N ∣ x - ε) :
    N - 1 ≤ x := by
  obtain ⟨t, ht⟩ := hd
  have ht1 : 1 ≤ t := by
    by_contra hc
    push Not at hc
    have : N * t ≤ 0 := by nlinarith
    rcases hε with rfl | rfl <;> linarith
  rcases hε with rfl | rfl <;> nlinarith

theorem identity_trivial {N x y w s ε : ℤ} (hN : 3 ≤ N) (hε : ε = 1 ∨ ε = -1) (hs : s = 1 ∨ s = -1)
    (hx : 1 < x) (hy : 1 < y) (hd : N ∣ x - ε) (h : x * y = N * w - s) (hw : w ≤ N - 3) : False := by
  have hx' := unit_ge (by linarith) hε hx hd
  have hdy : N ∣ y - (-(ε * s)) := by
    obtain ⟨t, ht⟩ := hd
    refine ⟨ε * (w - t * y), ?_⟩
    have hε2 : ε * ε = 1 := by rcases hε with rfl | rfl <;> norm_num
    linear_combination ε * h - ε * y * ht - y * hε2
  have hε' : -(ε * s) = 1 ∨ -(ε * s) = -1 := by
    rcases hε with rfl | rfl <;> rcases hs with rfl | rfl <;> norm_num
  have hy' := unit_ge (by linarith) hε' hy hdy
  have h1 : (N - 1) * (N - 1) ≤ x * y := mul_le_mul hx' hy' (by linarith) (by linarith)
  have h2 : N * w ≤ N * (N - 3) := mul_le_mul_of_nonneg_left hw (by linarith)
  rcases hs with rfl | rfl <;> nlinarith

theorem floor_teeth (N : ℤ) : N * 1 - 1 = N - 1 ∧ N * (N - 2) - (-1) = (N - 1) ^ 2 := by
  constructor <;> ring

theorem floor_strike {N w s : ℤ} : (N - 1) ∣ N * w - s ↔ (N - 1) ∣ w - s := by
  have := @offset_tooth N 1 (N - 1) w s (by ring)
  rwa [one_mul] at this

theorem floor_cell (j : ℕ) :
    ((6 : ℤ) * 3 ^ j - 1) * (6 * 3 ^ j + 1) = 6 * 3 ^ (j + 1) * (2 * 3 ^ j) - 1 ∧
    ((6 : ℤ) * 3 ^ j - 1) * (2 * (6 * 3 ^ j) - 1) = 6 * 3 ^ (j + 1) * (4 * 3 ^ j - 1) + 1 ∧
    ((6 : ℤ) * 3 ^ j + 1) * (2 * (6 * 3 ^ j) + 1) = 6 * 3 ^ (j + 1) * (4 * 3 ^ j + 1) + 1 ∧
    (2 * (6 * (3 : ℤ) ^ j) - 1) * (2 * (6 * 3 ^ j) + 1) = 6 * 3 ^ (j + 1) * (8 * 3 ^ j) - 1 := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> ring

end LineS
