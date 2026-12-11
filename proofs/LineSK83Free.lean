import LineSK82Slot

/-!
# Line S, K83: the base set free, and the size floor of a leg

The three forms of the open statement, for every integer base `n`:
* F1: `mirrorPrime n` for every `n ≥ 1`;
* F2 (`levelFree n`): the base fixed, every bound `K` has a level `k ≥ K` with a prime-slot row (`slotRow n k`);
* F3 (`baseFree`): every bound `N` has a base, a level and a prime-slot row with column above `N`.

* `mirror_unbounded`: F1 gives unbounded twin bases, with no seed and no `succ_unbounded`.
* `mirror_iff_level`: F1 is F2 at every base `n ≥ 1`.
* `level_orbit`: F2 at `n` is a prime-slot row of some level `≥ 1` at every base `m_j` of the orbit of `n`.
* `level_base`, `base_three`, `three_base`: F2 at one base gives F3; F3 is the statement that twin bases `n'` with
  `3 ∣ n'` are unbounded. `row_exists`: every prime `q = 6n' ± 1` with `3 ∣ n'` is a level-1 row of bases above every
  bound, with legs above every bound. In F3 the tower contributes `3 ∣ n'` and nothing else.
* Size floor of a leg of level `k`: `tower_three` (`3^(k+1) ∣ T^k(6n)`), `cofactor_depth` (`3^k ∣ t`),
  `col_floor`, `leg_floor` (`|L| ≥ (6·3^k - 1)|q*|` when `t ≠ 0`).
* Alignment sizes: `align_opp_size` (a slot dividing the opposite leg divides `t`, so `|2 - q*| ≤ |t|`) and
  `align_same_size` (a slot dividing the row's own leg gives `|q*| |2 - q*| ≤ |L|`).
-/

namespace LineS

/-- Some row of level `k` of `n` has a prime mirror slot. -/
def slotRow (n : ℤ) (k : ℕ) : Prop :=
  ∃ y : ℤ, Prime (1 - 6 * y) ∧ Prime (1 + 6 * y) ∧
    ((1 - 6 * y) ∣ Tc^[k] (6 * n) - 1 ∨ (1 - 6 * y) ∣ Tc^[k] (6 * n) + 1)

/-- F2: the base fixed, the level free. -/
def levelFree (n : ℤ) : Prop := ∀ K : ℕ, ∃ k : ℕ, K ≤ k ∧ 1 ≤ k ∧ slotRow n k

/-- F3: the base free. -/
def baseFree : Prop :=
  ∀ N : ℤ, ∃ n : ℤ, 1 ≤ n ∧ ∃ k : ℕ, 1 ≤ k ∧ ∃ y : ℤ, N < |y| ∧ Prime (1 - 6 * y) ∧ Prime (1 + 6 * y) ∧
    ((1 - 6 * y) ∣ Tc^[k] (6 * n) - 1 ∨ (1 - 6 * y) ∣ Tc^[k] (6 * n) + 1)

theorem three_six {k : ℕ} {a : ℤ} (h : (3 : ℤ) ^ (k + 1) ∣ 6 * a) : (3 : ℤ) ^ k ∣ a := by
  rw [pow_succ, show 6 * a = 2 * a * 3 by ring] at h
  have d2 := (mul_dvd_mul_iff_right (by norm_num : (3 : ℤ) ≠ 0)).mp h
  have hc : IsCoprime ((3 : ℤ) ^ k) 2 := IsCoprime.pow_left ⟨1, -1, by norm_num⟩
  exact hc.dvd_of_dvd_mul_left d2

theorem int_row_column {X y : ℤ} {k : ℕ} (hp : Prime (1 - 6 * y))
    (h : (1 - 6 * y) ∣ Tc^[k] X - 1 ∨ (1 - 6 * y) ∣ Tc^[k] X + 1) : (3 : ℤ) ^ k ∣ y := by
  have hq : Nat.Prime (1 - 6 * y).natAbs := Int.prime_iff_natAbs_prime.mp hp
  have : Fact (1 - 6 * y).natAbs.Prime := ⟨hq⟩
  have e : (((1 - 6 * y).natAbs : ℕ) : ℤ) = |1 - 6 * y| := Int.natCast_natAbs _
  have h2 := hq.two_le
  have hqz : (((1 - 6 * y).natAbs : ℕ) : ℤ) = 1 - 6 * y ∨ (((1 - 6 * y).natAbs : ℕ) : ℤ) = -(1 - 6 * y) := by
    rw [e]; exact abs_choice _
  have h5 : 5 ≤ (1 - 6 * y).natAbs := by
    have h2' : (2 : ℤ) ≤ (((1 - 6 * y).natAbs : ℕ) : ℤ) := by exact_mod_cast h2
    have : (5 : ℤ) ≤ (((1 - 6 * y).natAbs : ℕ) : ℤ) := by
      have hqz' := hqz
      generalize (((1 - 6 * y).natAbs : ℕ) : ℤ) = Q at hqz' h2' ⊢
      rcases hqz' with e1 | e1 <;> omega
    exact_mod_cast this
  have h' : (((1 - 6 * y).natAbs : ℕ) : ℤ) ∣ Tc^[k] X - 1 ∨ (((1 - 6 * y).natAbs : ℕ) : ℤ) ∣ Tc^[k] X + 1 := by
    rcases h with h | h
    · exact Or.inl (Int.natAbs_dvd.mpr h)
    · exact Or.inr (Int.natAbs_dvd.mpr h)
  exact three_six (row_column _ h5 X k y hqz h')

theorem col_size {X y : ℤ} {k : ℕ} (hp : Prime (1 - 6 * y))
    (h : (1 - 6 * y) ∣ Tc^[k] X - 1 ∨ (1 - 6 * y) ∣ Tc^[k] X + 1) : (3 : ℤ) ^ k ≤ |y| := by
  have hy : y ≠ 0 := by
    rintro rfl
    exact hp.not_isUnit (by norm_num)
  exact Int.le_of_dvd (abs_pos.mpr hy) ((dvd_abs _ _).mpr (int_row_column hp h))

theorem nat_lt_three_pow (k : ℕ) : (k : ℤ) < 3 ^ k := by
  induction k with
  | zero => norm_num
  | succ k ih =>
    push_cast
    rw [pow_succ]
    have : (0 : ℤ) ≤ k := Nat.cast_nonneg k
    have ih' : (k : ℤ) + 1 ≤ 3 ^ k := Int.add_one_le_iff.mpr ih
    linarith

theorem tower_split (X : ℤ) (j i : ℕ) : Tc^[j + i] X = Tc^[i] (Tc^[j] X) := by
  rw [Nat.add_comm, Function.iterate_add_apply]

theorem mirror_unbounded (h : ∀ n : ℤ, 1 ≤ n → mirrorPrime n) (N : ℤ) : ∃ n', N < n' ∧ twinBase n' := by
  obtain ⟨k, hk, y, p1, p2, hlt, -⟩ := h (max N 1) (le_max_right _ _)
  exact ⟨|y|, lt_of_le_of_lt (le_max_left _ _) hlt, (twin_column y).mpr ⟨p1, p2⟩⟩

theorem mirror_iff_level : (∀ n : ℤ, 1 ≤ n → mirrorPrime n) ↔ (∀ n : ℤ, 1 ≤ n → levelFree n) := by
  constructor
  · intro h n hn K
    obtain ⟨m, hm⟩ := six_tower n K
    have g := tc_grow (x := 6 * n) (by omega) K
    have hm1 : 1 ≤ m := by
      have : (0 : ℤ) ≤ (K : ℤ) := Nat.cast_nonneg K
      rw [hm] at g; omega
    obtain ⟨i, hi, y, p1, p2, -, hd⟩ := h m hm1
    refine ⟨K + i, by omega, by omega, y, p1, p2, ?_⟩
    rw [← hm, ← tower_split] at hd
    exact hd
  · intro h n hn
    obtain ⟨k, hk, hk1, y, p1, p2, hd⟩ := h n hn n.toNat
    refine ⟨k, hk1, y, p1, p2, ?_, hd⟩
    have h1 := col_size p1 hd
    have h2 := nat_lt_three_pow k
    have h3 : n ≤ (k : ℤ) := by
      have : ((n.toNat : ℕ) : ℤ) = n := Int.toNat_of_nonneg (by omega)
      have h4 : ((n.toNat : ℕ) : ℤ) ≤ (k : ℤ) := by exact_mod_cast hk
      omega
    linarith

theorem level_orbit (n : ℤ) :
    levelFree n ↔ ∀ (j : ℕ) (m : ℤ), Tc^[j] (6 * n) = 6 * m → ∃ i : ℕ, 1 ≤ i ∧ slotRow m i := by
  constructor
  · intro h j m hm
    obtain ⟨k, hk, -, y, p1, p2, hd⟩ := h (j + 1)
    obtain ⟨i, rfl⟩ : ∃ i, k = j + i := ⟨k - j, by omega⟩
    refine ⟨i, by omega, y, p1, p2, ?_⟩
    rw [tower_split, hm] at hd
    exact hd
  · intro h K
    obtain ⟨m, hm⟩ := six_tower n K
    obtain ⟨i, hi, y, p1, p2, hd⟩ := h K m hm
    refine ⟨K + i, by omega, by omega, y, p1, p2, ?_⟩
    rw [← hm, ← tower_split] at hd
    exact hd

theorem level_base {n0 : ℤ} (h : levelFree n0) (h1 : 1 ≤ n0) : baseFree := by
  intro N
  obtain ⟨k, hk, hk1, y, p1, p2, hd⟩ := h N.toNat
  refine ⟨n0, h1, k, hk1, y, ?_, p1, p2, hd⟩
  have e1 := col_size p1 hd
  have e2 := nat_lt_three_pow k
  have e3 : N ≤ (k : ℤ) := by
    have : N ≤ ((N.toNat : ℕ) : ℤ) := Int.self_le_toNat N
    have h4 : ((N.toNat : ℕ) : ℤ) ≤ (k : ℤ) := by exact_mod_cast hk
    omega
  linarith

theorem base_three (h : baseFree) (N : ℤ) : ∃ n', N < n' ∧ twinBase n' ∧ (3 : ℤ) ∣ n' := by
  obtain ⟨n, -, k, hk, y, hlt, p1, p2, hd⟩ := h N
  refine ⟨|y|, hlt, (twin_column y).mpr ⟨p1, p2⟩, ?_⟩
  have h3 : (3 : ℤ) ∣ y := (dvd_pow_self (3 : ℤ) (by omega : k ≠ 0)).trans (int_row_column p1 hd)
  exact (dvd_abs _ _).mpr h3

theorem row_exists (q : ℕ) [hp : Fact q.Prime] (h5 : 5 ≤ q) {n' ε : ℤ} (hε : ε = 1 ∨ ε = -1)
    (hq : (q : ℤ) = 6 * n' + ε) (h3 : (3 : ℤ) ∣ n') (B : ℤ) :
    ∃ n : ℤ, B < n ∧ B < Tc^[1] (6 * n) ∧
      ((q : ℤ) ∣ Tc^[1] (6 * n) - 1 ∨ (q : ℤ) ∣ Tc^[1] (6 * n) + 1) := by
  have : NeZero ((18 : ℕ) : ZMod q) := ⟨by
    rw [Ne, ZMod.natCast_eq_zero_iff]
    intro hd
    have := Nat.le_of_dvd (by norm_num) hd
    interval_cases q <;> omega⟩
  obtain ⟨ζ, hζ⟩ := HasEnoughRootsOfUnity.exists_primitiveRoot (AlgebraicClosure (ZMod q)) 18
  have hζ0 : ζ ≠ 0 := hζ.ne_zero (by norm_num)
  obtain ⟨c, hc⟩ := h3
  have hc0 : 0 ≤ c := by rcases hε with rfl | rfl <;> omega
  have hN : ((18 * c.toNat : ℕ) : ℤ) = q - ε := by
    push_cast
    rw [Int.toNat_of_nonneg hc0, hq, hc]
    ring
  have hζN : ζ ^ (18 * c.toNat) = 1 := by rw [pow_mul, hζ.pow_eq_one, one_pow]
  obtain ⟨y, hy⟩ := torus_trace_int q hε (18 * c.toNat) hN ζ hζN
  have hpow : ζ ^ (2 * 3 ^ (1 + 1)) = 1 ∧ ζ ^ 6 ≠ 1 := by
    refine ⟨by rw [show 2 * 3 ^ (1 + 1) = 18 by norm_num]; exact hζ.pow_eq_one, ?_⟩
    intro h6
    have := (hζ.pow_eq_one_iff_dvd 6).mp h6
    norm_num at this
  obtain ⟨i, hi1, hi2, hdiv⟩ := (power_duality q h5 y ζ hζ0 hy 1).mpr hpow
  obtain rfl : i = 1 := by omega
  have hcop : IsCoprime (q : ℤ) 6 := by
    rcases hε with rfl | rfl
    · exact ⟨1, -n', by rw [hq]; ring⟩
    · exact ⟨-1, n', by rw [hq]; ring⟩
  obtain ⟨z, hz1, w, hw⟩ := crt_free hcop y 0
  set n := w + (q : ℤ) * (|B| + |w| + 1) with hn
  have hq1 : (1 : ℤ) ≤ (q : ℤ) := by exact_mod_cast (by omega : 1 ≤ q)
  have hpos : (0 : ℤ) ≤ |B| + |w| + 1 := by positivity
  have hbig : |B| + |w| + 1 ≤ (q : ℤ) * (|B| + |w| + 1) := le_mul_of_one_le_left hpos hq1
  have hBn : |B| < n := by
    have := neg_abs_le w
    linarith
  have hn1 : 0 < n := by have := abs_nonneg B; linarith
  have hdq : (q : ℤ) ∣ 6 * n - y := by
    have e : 6 * n - y = (z - y) + (q : ℤ) * (6 * (|B| + |w| + 1)) := by
      rw [hn, show z = 6 * w by linarith]; ring
    rw [e]
    exact dvd_add hz1 (dvd_mul_right _ _)
  have ht := tc_iter_dvd_sub (q : ℤ) (6 * n) y hdq 1
  have hg := tc_grow (x := 6 * n) (by omega) 1
  refine ⟨n, lt_of_le_of_lt (le_abs_self B) hBn, ?_, ?_⟩
  · have := le_abs_self B
    push_cast at hg
    linarith
  · rcases hdiv with hd | hd
    · left
      have := dvd_add ht hd
      rwa [show Tc^[1] (6 * n) - Tc^[1] y + (Tc^[1] y - 1) = Tc^[1] (6 * n) - 1 by ring] at this
    · right
      have := dvd_add ht hd
      rwa [show Tc^[1] (6 * n) - Tc^[1] y + (Tc^[1] y + 1) = Tc^[1] (6 * n) + 1 by ring] at this

theorem three_base (h : ∀ N : ℤ, ∃ n', N < n' ∧ twinBase n' ∧ (3 : ℤ) ∣ n') : baseFree := by
  intro N
  obtain ⟨n', hlt, ⟨p1, p2⟩, h3⟩ := h |N|
  have hN := le_abs_self N
  have hN0 := abs_nonneg N
  have hn'1 : 1 ≤ n' := by
    have : 0 < n' := by linarith
    omega
  have hq : Nat.Prime (6 * n' + 1).natAbs := Int.prime_iff_natAbs_prime.mp p2
  have : Fact (6 * n' + 1).natAbs.Prime := ⟨hq⟩
  have e : (((6 * n' + 1).natAbs : ℕ) : ℤ) = 6 * n' + 1 := by
    rw [Int.natCast_natAbs, abs_of_pos (by omega)]
  have h5 : 5 ≤ (6 * n' + 1).natAbs := by
    have : (5 : ℤ) ≤ (((6 * n' + 1).natAbs : ℕ) : ℤ) := by rw [e]; omega
    exact_mod_cast this
  obtain ⟨n, hn, -, hd⟩ := row_exists _ h5 (Or.inl rfl) e h3 0
  refine ⟨n, by omega, 1, le_refl 1, -n', ?_, ?_, ?_, ?_⟩
  · rw [abs_neg, abs_of_pos (by omega)]; linarith
  · rw [show (1 : ℤ) - 6 * -n' = 6 * n' + 1 by ring]; exact p2
  · rw [show (1 : ℤ) + 6 * -n' = -(6 * n' - 1) by ring]; exact p1.neg
  · rw [show (1 : ℤ) - 6 * -n' = 6 * n' + 1 by ring, ← e]; exact hd

theorem level_unbounded {n0 : ℤ} (h : levelFree n0) (h1 : 1 ≤ n0) (N : ℤ) :
    ∃ n', N < n' ∧ twinBase n' ∧ (3 : ℤ) ∣ n' :=
  base_three (level_base h h1) N

theorem tower_three (n : ℤ) (k : ℕ) : (3 : ℤ) ^ (k + 1) ∣ Tc^[k] (6 * n) := by
  induction k with
  | zero => exact ⟨2 * n, by show 6 * n = 3 ^ (0 + 1) * (2 * n); ring⟩
  | succ k ih =>
    obtain ⟨a, ha⟩ := ih
    rw [Function.iterate_succ_apply', ha]
    exact ⟨a * (3 ^ (2 * k + 1) * a ^ 2 - 1), by unfold Tc; ring⟩

theorem cofactor_three {Y y t M : ℤ} (hY : M ∣ Y) (hy : M ∣ 6 * y)
    (h : 1 - Y = (1 - 6 * y) * (1 - 6 * t) ∨ Y + 1 = (1 - 6 * y) * (1 - 6 * t)) : M ∣ 6 * t := by
  rcases h with h | h
  · rw [show 6 * t = Y - 6 * y * (1 - 6 * t) by linear_combination h]
    exact dvd_sub hY (dvd_mul_of_dvd_left hy _)
  · rw [show 6 * t = -Y - 6 * y * (1 - 6 * t) by linear_combination h]
    exact dvd_sub (dvd_neg.mpr hY) (dvd_mul_of_dvd_left hy _)

theorem cofactor_depth {n y t : ℤ} {k : ℕ} (hp : Prime (1 - 6 * y))
    (h : 1 - Tc^[k] (6 * n) = (1 - 6 * y) * (1 - 6 * t) ∨ Tc^[k] (6 * n) + 1 = (1 - 6 * y) * (1 - 6 * t)) :
    (3 : ℤ) ^ k ∣ y ∧ (3 : ℤ) ^ k ∣ t := by
  have hd : (1 - 6 * y) ∣ Tc^[k] (6 * n) - 1 ∨ (1 - 6 * y) ∣ Tc^[k] (6 * n) + 1 := by
    rcases h with h | h
    · left
      have : (1 - 6 * y) ∣ 1 - Tc^[k] (6 * n) := ⟨1 - 6 * t, h⟩
      rw [show Tc^[k] (6 * n) - 1 = -(1 - Tc^[k] (6 * n)) by ring]
      exact dvd_neg.mpr this
    · exact Or.inr ⟨1 - 6 * t, h⟩
  have hy := int_row_column hp hd
  have hy6 : (3 : ℤ) ^ (k + 1) ∣ 6 * y := by
    obtain ⟨w, hw⟩ := hy
    exact ⟨2 * w, by rw [hw, pow_succ]; ring⟩
  exact ⟨hy, three_six (cofactor_three (tower_three n k) hy6 h)⟩

theorem col_floor {k : ℕ} {y : ℤ} (hy : y ≠ 0) (h : (3 : ℤ) ^ k ∣ y) : 6 * 3 ^ k - 1 ≤ |1 - 6 * y| := by
  have h1 : (3 : ℤ) ^ k ≤ |y| := Int.le_of_dvd (abs_pos.mpr hy) ((dvd_abs _ _).mpr h)
  generalize (3 : ℤ) ^ k = P at h1 ⊢
  rcases abs_cases y with ⟨a, _⟩ | ⟨a, _⟩ <;> rcases abs_cases (1 - 6 * y) with ⟨b, _⟩ | ⟨b, _⟩ <;>
    rw [a] at h1 <;> rw [b] <;> omega

theorem leg_floor {L y t : ℤ} {k : ℕ} (h : L = (1 - 6 * y) * (1 - 6 * t)) (ht : t ≠ 0)
    (hk : (3 : ℤ) ^ k ∣ t) : (6 * 3 ^ k - 1) * |1 - 6 * y| ≤ |L| := by
  rw [h, abs_mul, mul_comm (|1 - 6 * y|)]
  exact mul_le_mul_of_nonneg_right (col_floor ht hk) (abs_nonneg _)

theorem align_opp_size {L L' y t : ℤ} (hs : L + L' = 2) (h : L = (1 - 6 * y) * (1 - 6 * t))
    (hd : (1 + 6 * y) ∣ L') (ht : t ≠ 0) :
    |1 + 6 * y| ≤ |t| ∧ |1 - 6 * y| * (6 * |1 + 6 * y| - 1) ≤ |L| := by
  have e : 6 * (1 - 6 * y) * t = L' - (1 + 6 * y) := by linear_combination (-1 : ℤ) * hs + h
  have h2 : (1 + 6 * y) ∣ 6 * (1 - 6 * y) * t := by rw [e]; exact dvd_sub hd dvd_rfl
  have hc : IsCoprime (1 + 6 * y) (6 * (1 - 6 * y)) := ⟨1 - 6 * y + 18 * y ^ 2, 3 * y ^ 2, by ring⟩
  have h3 := hc.dvd_of_dvd_mul_left h2
  have h4 : |1 + 6 * y| ≤ |t| := Int.le_of_dvd (abs_pos.mpr ht) ((abs_dvd_abs _ _).mpr h3)
  refine ⟨h4, ?_⟩
  have h5 : 6 * |1 + 6 * y| - 1 ≤ |1 - 6 * t| := by
    have : 6 * |t| - 1 ≤ |1 - 6 * t| := by
      rcases abs_cases t with ⟨a, _⟩ | ⟨a, _⟩ <;> rcases abs_cases (1 - 6 * t) with ⟨b, _⟩ | ⟨b, _⟩ <;>
        rw [a, b] <;> omega
    linarith
  rw [h, abs_mul]
  exact mul_le_mul_of_nonneg_left h5 (abs_nonneg _)

theorem align_same_size {L y t : ℤ} (h : L = (1 - 6 * y) * (1 - 6 * t)) (hd : (1 + 6 * y) ∣ L) :
    |1 - 6 * y| * |1 + 6 * y| ≤ |L| := by
  have hc : IsCoprime (1 + 6 * y) (1 - 6 * y) := ⟨1 - 6 * y + 18 * y ^ 2, 18 * y ^ 2, by ring⟩
  have h2 : (1 + 6 * y) ∣ (1 - 6 * y) * (1 - 6 * t) := by rw [← h]; exact hd
  have h3 := hc.dvd_of_dvd_mul_left h2
  have h0 : (1 - 6 * t) ≠ 0 := by omega
  have h4 := Int.le_of_dvd (abs_pos.mpr h0) ((abs_dvd_abs _ _).mpr h3)
  rw [h, abs_mul]
  exact mul_le_mul_of_nonneg_left h4 (abs_nonneg _)

end LineS
