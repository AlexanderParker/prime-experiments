import LineSK93Gears

/-!
# Line S, K94: the aligned center, and whether alignment carries

`aligned k M`: some base `X` has `M^2 - 1 ∣ T^k(X) - M`, so one base carries `M - 1` on its left leg and `M + 1` on
its right leg at level `k`.

* J1. `aligned_iff_deep`: for `6 ∣ M`, `M` is aligned at `k` iff both members are deep at `k`, with no size condition.
  The converse rests on `deep_root`: a deep number divides `T^k(X) - 1` for some `X`. A deep prime has a root
  (`prime_root`, from `deep_member`). The root is simple (`tdr_coprime`: the derivative product `tdr` is prime to the
  prime), so it lifts to every prime power (`tc_expand`, `hensel_step`, `hensel_pow`), and CRT joins the prime powers
  (`deep_root_nat`).
* J2. `deep_mod`: a deep number is `±1 mod 3^(k+1)`. `aligned_three`: alignment at `k` forces `3^(k+1) ∣ M`, so the
  level is at most `v_3(M) - 1`. `twin_level`: a twin center is aligned at `k` iff `3^(k+1) ∣ M`.
  `aligned_twin`: aligned at `k` with `M + 1 < F_k^2` gives a twin center. `twin_out`: the twin center 42 is aligned
  only at level 0, and `43 ≥ F_0^2`.
* J3. Supports. `poly_support`: for an integer polynomial step `c`, a prime dividing both `M^2 - 1` and
  `c(M)^2 - 1` divides `(c(1)^2 - 1)(c(-1)^2 - 1)`. `poly_inherit`: if `c(1)^2 = 1`, then `M - 1 ∣ c(M)^2 - 1`.
  `inherit_twin`: then a prime `M - 1` leaves no twin image with larger members. `fresh_twin`: otherwise, for a twin
  center beyond the fixed constant, the supports are coprime. The steps: `tower_square`, `tower_coprime`,
  `tower_three_up`, `tower_value_aligned`, `tower_drop` (432 aligned at 2, `T(432)` not); `ray_square`,
  `ray_coprime`, `ray_three`, `ray_window`, `ray_drop`; `double_deep`, `double_coprime`, `double_not_prime`,
  `double_drop`; `aligned_neg` (mirror); `deep_mul` (composition of columns).
* J4. `edge_aligned`: the target of an edge is a twin center aligned at the edge level. `box_edge`: the box
  (`levelFree n` for every `n ≥ 1`) gives an edge from every base `n ≥ 1`.
-/

namespace LineS

def aligned (k : ℕ) (M : ℤ) : Prop := ∃ X : ℤ, M ^ 2 - 1 ∣ Tc^[k] X - M

/-- The derivative of `T^j` at `x`, as the product of the factors `3 (T^i x)^2 - 3`, `i < j`. -/
def tdr : ℕ → ℤ → ℤ
  | 0, _ => 1
  | j + 1, x => tdr j x * (3 * (Tc^[j] x) ^ 2 - 3)

/-! ## Depth of products -/

theorem deep_mul {k : ℕ} {a b : ℤ} : deep k (a * b) ↔ deep k a ∧ deep k b := by
  constructor
  · intro h
    exact ⟨fun q hq hd => h q hq (hd.mul_right b), fun q hq hd => h q hq (hd.mul_left a)⟩
  · rintro ⟨ha, hb⟩ q hq hd
    rcases (Nat.prime_iff_prime_int.mp hq).dvd_or_dvd hd with d | d
    · exact ha q hq d
    · exact hb q hq d

theorem deep_natAbs {k : ℕ} {m : ℤ} : deep k (m.natAbs : ℤ) ↔ deep k m := by
  unfold deep
  simp only [Int.natCast_natAbs, dvd_abs]

/-! ## J1: the root of a deep number -/

theorem tc_expand (j : ℕ) (a t : ℤ) : ∃ K : ℤ, Tc^[j] (a + t) = Tc^[j] a + t * tdr j a + t ^ 2 * K := by
  induction j with
  | zero => exact ⟨0, by simp [tdr]⟩
  | succ j ih =>
    obtain ⟨K, hK⟩ := ih
    refine ⟨K * (3 * (Tc^[j] a) ^ 2 - 3) +
      (tdr j a + t * K) ^ 2 * (3 * Tc^[j] a + (t * tdr j a + t ^ 2 * K)), ?_⟩
    rw [Function.iterate_succ_apply', Function.iterate_succ_apply', hK]
    simp only [tdr]
    unfold Tc
    ring

theorem tdr_coprime {p : ℕ} (hp : p.Prime) (h5 : 5 ≤ p) {j : ℕ} {x : ℤ} (h : (p : ℤ) ∣ Tc^[j] x - 1) :
    IsCoprime (tdr j x) (p : ℤ) := by
  have pp : Prime (p : ℤ) := Nat.prime_iff_prime_int.mp hp
  have h5' : (5 : ℤ) ≤ p := by exact_mod_cast h5
  have key : ∀ i, i < j → ¬ (p : ℤ) ∣ 3 * (Tc^[i] x) ^ 2 - 3 := by
    intro i hi hd
    obtain ⟨d, rfl⟩ : ∃ d, j = d + 1 + i := ⟨j - i - 1, by omega⟩
    have e : 3 * (Tc^[i] x) ^ 2 - 3 = 3 * ((Tc^[i] x - 1) * (Tc^[i] x + 1)) := by ring
    rw [e] at hd
    rw [Function.iterate_add_apply] at h
    rcases pp.dvd_or_dvd hd with h3 | h3
    · have := Int.le_of_dvd (by norm_num) h3
      linarith
    rcases pp.dvd_or_dvd h3 with h1 | h1
    · have d1 := tc_iter_dvd_sub (p : ℤ) _ _ h1 (d + 1)
      rw [tc_iter_one] at d1
      have d3 : (p : ℤ) ∣ 3 := by
        have := dvd_sub d1 h
        rwa [show Tc^[d + 1] (Tc^[i] x) - -2 - (Tc^[d + 1] (Tc^[i] x) - 1) = 3 by ring] at this
      have := Int.le_of_dvd (by norm_num) d3
      linarith
    · have h1' : (p : ℤ) ∣ Tc^[i] x - (-1) := by
        rw [show Tc^[i] x - (-1) = Tc^[i] x + 1 by ring]; exact h1
      have d1 := tc_iter_dvd_sub (p : ℤ) _ _ h1' (d + 1)
      rw [tc_iter_neg_one] at d1
      have d3 : (p : ℤ) ∣ 1 := by
        have := dvd_sub h d1
        rwa [show Tc^[d + 1] (Tc^[i] x) - 1 - (Tc^[d + 1] (Tc^[i] x) - 2) = 1 by ring] at this
      have := Int.le_of_dvd (by norm_num) d3
      linarith
  have main : ∀ i, i ≤ j → IsCoprime (tdr i x) (p : ℤ) := by
    intro i
    induction i with
    | zero => intro _; simp only [tdr]; exact isCoprime_one_left
    | succ i ih =>
      intro hi
      simp only [tdr]
      exact IsCoprime.mul_left (ih (by omega)) ((pp.coprime_iff_not_dvd.mpr (key i (by omega))).symm)
  exact main j le_rfl

theorem hensel_step {p : ℤ} {j e : ℕ} {a : ℤ} (hc : IsCoprime (tdr j a) p) (h : p ^ (e + 1) ∣ Tc^[j] a - 1) :
    ∃ b : ℤ, p ^ (e + 1 + 1) ∣ Tc^[j] b - 1 := by
  obtain ⟨c, hc'⟩ := h
  obtain ⟨u, v, huv⟩ := hc
  obtain ⟨K, hK⟩ := tc_expand j a (p ^ (e + 1) * (-(c * u)))
  refine ⟨a + p ^ (e + 1) * (-(c * u)), c * v + p ^ e * (c * u) ^ 2 * K, ?_⟩
  rw [hK]
  linear_combination hc' - p ^ (e + 1) * c * huv

theorem hensel_pow {p : ℕ} (hp : p.Prime) (h5 : 5 ≤ p) {j : ℕ} {a : ℤ} (h : (p : ℤ) ∣ Tc^[j] a - 1) :
    ∀ e : ℕ, ∃ b : ℤ, (p : ℤ) ^ (e + 1) ∣ Tc^[j] b - 1 := by
  intro e
  induction e with
  | zero => exact ⟨a, by rw [zero_add, pow_one]; exact h⟩
  | succ e ih =>
    obtain ⟨b, hb⟩ := ih
    have h1 : (p : ℤ) ∣ Tc^[j] b - 1 := (dvd_pow_self (p : ℤ) (by omega)).trans hb
    exact hensel_step (tdr_coprime hp h5 h1) hb

theorem prime_root {p : ℕ} (hp : p.Prime) (h2 : p ≠ 2) {j : ℕ}
    (h : (3 : ℤ) ^ (j + 1) ∣ (p : ℤ) - 1 ∨ (3 : ℤ) ^ (j + 1) ∣ (p : ℤ) + 1) :
    ∃ X : ℤ, (p : ℤ) ∣ Tc^[j] X - 1 := by
  have pp : Prime (p : ℤ) := Nat.prime_iff_prime_int.mp hp
  have hodd : (2 : ℤ) ∣ (p : ℤ) - 1 := by
    rcases hp.eq_two_or_odd' with h | ⟨c, hc⟩
    · exact absurd h h2
    · exact ⟨c, by rw [hc]; push_cast; ring⟩
  have h3 : (3 : ℤ) ∣ (3 : ℤ) ^ (j + 1) := dvd_pow_self 3 (by omega)
  rcases h with h | h
  · have h3' := h3.trans h
    obtain ⟨y, hy⟩ : ∃ y : ℤ, (p : ℤ) = 1 + 6 * y := ⟨((p : ℤ) - 1) / 6, by omega⟩
    have hy3 : (3 : ℤ) ^ j ∣ y := three_six (by rw [show 6 * y = (p : ℤ) - 1 by omega]; exact h)
    obtain ⟨n, hn⟩ := deep_member (by rw [← hy]; exact pp) hy3
    refine ⟨-(6 * n), ?_⟩
    rw [tc_iter_neg, show -Tc^[j] (6 * n) - 1 = -(Tc^[j] (6 * n) + 1) by ring, hy]
    exact dvd_neg.mpr hn
  · have h3' := h3.trans h
    obtain ⟨y, hy⟩ : ∃ y : ℤ, -(p : ℤ) = 1 + 6 * y := ⟨-(((p : ℤ) + 1) / 6), by omega⟩
    have hy3 : (3 : ℤ) ^ j ∣ y :=
      three_six (by rw [show 6 * y = -((p : ℤ) + 1) by omega]; exact dvd_neg.mpr h)
    obtain ⟨n, hn⟩ := deep_member (by rw [← hy]; exact pp.neg) hy3
    refine ⟨-(6 * n), ?_⟩
    rw [tc_iter_neg, show -Tc^[j] (6 * n) - 1 = -(Tc^[j] (6 * n) + 1) by ring]
    rw [← hy] at hn
    exact dvd_neg.mpr (neg_dvd.mp hn)

theorem deep_root_nat {j : ℕ} (m : ℕ) : deep j (m : ℤ) → ∃ X : ℤ, (m : ℤ) ∣ Tc^[j] X - 1 := by
  induction m using Nat.recOnPrimeCoprime with
  | zero =>
    intro h
    exfalso
    have := (h 2 Nat.prime_two (by simp)).1
    omega
  | prime_pow p n hp =>
    intro h
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · exact ⟨0, by simp⟩
    · obtain ⟨n, rfl⟩ : ∃ n', n = n' + 1 := ⟨n - 1, by omega⟩
      have hd : (p : ℤ) ∣ ((p ^ (n + 1) : ℕ) : ℤ) := by
        push_cast; exact dvd_pow_self _ (by omega)
      obtain ⟨h5, h3⟩ := h p hp hd
      obtain ⟨a, ha⟩ := prime_root hp (by omega) h3
      obtain ⟨b, hb⟩ := hensel_pow hp h5 ha n
      exact ⟨b, by push_cast; exact hb⟩
  | coprime a b _ _ hab iha ihb =>
    intro h
    push_cast at h
    obtain ⟨ha, hb⟩ := deep_mul.mp h
    obtain ⟨x1, hx1⟩ := iha ha
    obtain ⟨x2, hx2⟩ := ihb hb
    have cop : IsCoprime (a : ℤ) (b : ℤ) := Nat.isCoprime_iff_coprime.mpr hab
    obtain ⟨X, c1, c2⟩ := crt_free cop x1 x2
    refine ⟨X, ?_⟩
    push_cast
    apply cop.mul_dvd
    · have d := tc_iter_dvd_sub (a : ℤ) _ _ c1 j
      have r : Tc^[j] X - 1 = (Tc^[j] X - Tc^[j] x1) + (Tc^[j] x1 - 1) := by ring
      rw [r]; exact dvd_add d hx1
    · have d := tc_iter_dvd_sub (b : ℤ) _ _ c2 j
      have r : Tc^[j] X - 1 = (Tc^[j] X - Tc^[j] x2) + (Tc^[j] x2 - 1) := by ring
      rw [r]; exact dvd_add d hx2

theorem deep_root {j : ℕ} {m : ℤ} (h : deep j m) : ∃ X : ℤ, m ∣ Tc^[j] X - 1 := by
  obtain ⟨X, hX⟩ := deep_root_nat m.natAbs (deep_natAbs.mpr h)
  rw [Int.natCast_natAbs, abs_dvd] at hX
  exact ⟨X, hX⟩

theorem deep_root_neg {j : ℕ} {m : ℤ} (h : deep j m) : ∃ X : ℤ, m ∣ Tc^[j] X + 1 := by
  obtain ⟨X, hX⟩ := deep_root h
  refine ⟨-X, ?_⟩
  rw [tc_iter_neg, show -Tc^[j] X + 1 = -(Tc^[j] X - 1) by ring]
  exact dvd_neg.mpr hX

/-- J1: the general aligned form. -/
theorem aligned_iff_deep {j : ℕ} {M : ℤ} (hM : 6 ∣ M) : aligned j M ↔ deepTwin j M := by
  constructor
  · rintro ⟨X, hX⟩
    exact congr_deep hM hX
  · rintro ⟨h1, h2⟩
    obtain ⟨a, rfl⟩ := hM
    obtain ⟨x1, hx1⟩ := deep_root h1
    obtain ⟨x2, hx2⟩ := deep_root_neg h2
    have huv : (3 * a) * (6 * a - 1) + (1 - 3 * a) * (6 * a + 1) = 1 := by ring
    obtain ⟨X, c1, c2⟩ := crt_free ⟨_, _, huv⟩ x1 x2
    refine ⟨X, ?_⟩
    rw [show (6 * a) ^ 2 - 1 = (6 * a - 1) * (6 * a + 1) by ring]
    apply IsCoprime.mul_dvd ⟨_, _, huv⟩
    · have d := tc_iter_dvd_sub (6 * a - 1) _ _ c1 j
      have r : Tc^[j] X - 6 * a = (Tc^[j] X - Tc^[j] x1) + (Tc^[j] x1 - 1) - (6 * a - 1) := by ring
      rw [r]; exact dvd_sub (dvd_add d hx1) (dvd_refl _)
    · have d := tc_iter_dvd_sub (6 * a + 1) _ _ c2 j
      have r : Tc^[j] X - 6 * a = (Tc^[j] X - Tc^[j] x2) + (Tc^[j] x2 + 1) - (6 * a + 1) := by ring
      rw [r]; exact dvd_sub (dvd_add d hx2) (dvd_refl _)

/-! ## J2: the level of a center -/

theorem deep_mod_nat {k : ℕ} (m : ℕ) : deep k (m : ℤ) →
    (3 : ℤ) ^ (k + 1) ∣ (m : ℤ) - 1 ∨ (3 : ℤ) ^ (k + 1) ∣ (m : ℤ) + 1 := by
  induction m using Nat.recOnMul with
  | zero =>
    intro h
    exfalso
    have := (h 2 Nat.prime_two (by simp)).1
    omega
  | one => intro _; left; simp
  | prime p hp => intro h; exact (h p hp dvd_rfl).2
  | mul a b iha ihb =>
    intro h
    push_cast at h
    obtain ⟨ha, hb⟩ := deep_mul.mp h
    push_cast
    rcases iha ha with h1 | h1 <;> rcases ihb hb with h2 | h2
    · left
      rw [show (a : ℤ) * b - 1 = ((a : ℤ) - 1) * b + ((b : ℤ) - 1) by ring]
      exact dvd_add (h1.mul_right _) h2
    · right
      rw [show (a : ℤ) * b + 1 = ((a : ℤ) - 1) * b + ((b : ℤ) + 1) by ring]
      exact dvd_add (h1.mul_right _) h2
    · right
      rw [show (a : ℤ) * b + 1 = ((a : ℤ) + 1) * b - ((b : ℤ) - 1) by ring]
      exact dvd_sub (h1.mul_right _) h2
    · left
      rw [show (a : ℤ) * b - 1 = ((a : ℤ) + 1) * b - ((b : ℤ) + 1) by ring]
      exact dvd_sub (h1.mul_right _) h2

theorem deep_mod {k : ℕ} {m : ℤ} (h : deep k m) :
    (3 : ℤ) ^ (k + 1) ∣ m - 1 ∨ (3 : ℤ) ^ (k + 1) ∣ m + 1 := by
  have := deep_mod_nat m.natAbs (deep_natAbs.mpr h)
  rw [Int.natCast_natAbs] at this
  rcases abs_cases m with ⟨hm, _⟩ | ⟨hm, _⟩ <;> rw [hm] at this
  · exact this
  · rcases this with h1 | h1
    · right; rw [show m + 1 = -(-m - 1) by ring]; exact dvd_neg.mpr h1
    · left; rw [show m - 1 = -(-m + 1) by ring]; exact dvd_neg.mpr h1

theorem aligned_three {k : ℕ} {M : ℤ} (h3 : (3 : ℤ) ∣ M) (h : deep k (M - 1)) : (3 : ℤ) ^ (k + 1) ∣ M := by
  rcases deep_mod h with h1 | h1
  · exfalso
    have := (dvd_pow_self (3 : ℤ) (Nat.succ_ne_zero k)).trans h1
    omega
  · rwa [show M - 1 + 1 = M by ring] at h1

theorem twin_level {k : ℕ} {M : ℤ} (hM : 6 ∣ M) (h0 : 0 < M) (p1 : Prime (M - 1)) (p2 : Prime (M + 1)) :
    deepTwin k M ↔ (3 : ℤ) ^ (k + 1) ∣ M := by
  constructor
  · intro h
    exact aligned_three (dvd_trans ⟨2, by norm_num⟩ hM) h.1
  · intro h3
    obtain ⟨a, rfl⟩ := hM
    have mem : ∀ s : ℤ, (s = 1 ∨ s = -1) → Prime (6 * a - s) → deep k (6 * a - s) := by
      intro s hs ps q hq hd
      refine ⟨deep_five hq hs hd, ?_⟩
      have hn := Int.prime_iff_natAbs_prime.mp ps
      have hqn : q = (6 * a - s).natAbs := (Nat.prime_dvd_prime_iff_eq hq hn).mp (Int.natCast_dvd.mp hd)
      have eq : (q : ℤ) = |6 * a - s| := by rw [hqn]; exact Int.natCast_natAbs _
      have pos : 0 < 6 * a - s := by rcases hs with rfl | rfl <;> omega
      rw [abs_of_pos pos] at eq
      rcases hs with rfl | rfl
      · right; rw [show (q : ℤ) + 1 = 6 * a by rw [eq]; ring]; exact h3
      · left; rw [show (q : ℤ) - 1 = 6 * a by rw [eq]; ring]; exact h3
    refine ⟨mem 1 (Or.inl rfl) p1, ?_⟩
    have := mem (-1) (Or.inr rfl) (by rw [show 6 * a - -1 = 6 * a + 1 by ring]; exact p2)
    rwa [show 6 * a - -1 = 6 * a + 1 by ring] at this

theorem aligned_twin {k : ℕ} {M : ℤ} (hM : 6 ∣ M) (h6 : 6 ≤ M) (h : aligned k M)
    (hs : M + 1 < (6 * 3 ^ k - 1) ^ 2) : Prime (M - 1) ∧ Prime (M + 1) := by
  obtain ⟨X, hX⟩ := h
  have hd := congr_deep hM hX
  have a1 : |M - 1| = M - 1 := abs_of_pos (by omega)
  have a2 : |M + 1| = M + 1 := abs_of_pos (by omega)
  refine ⟨deep_prime hd.1 (by rw [a1]; omega) (by rw [a1]; linarith),
    deep_prime hd.2 (by rw [a2]; omega) (by rw [a2]; linarith)⟩

theorem twin_out : Prime (41 : ℤ) ∧ Prime (43 : ℤ) ∧
    ∀ k : ℕ, aligned k 42 → (6 * 3 ^ k - 1) ^ 2 ≤ (42 : ℤ) + 1 := by
  have p1 : Prime (41 : ℤ) := Int.prime_iff_natAbs_prime.mpr (by norm_num)
  have p2 : Prime (43 : ℤ) := Int.prime_iff_natAbs_prime.mpr (by norm_num)
  refine ⟨p1, p2, fun k hk => ?_⟩
  obtain ⟨X, hX⟩ := hk
  have h3 := aligned_three (k := k) (M := 42) (by norm_num) (congr_deep (by norm_num) hX).1
  rcases k with _ | k
  · norm_num
  · exfalso
    have h9 : (3 : ℤ) ^ 2 ∣ 42 := (pow_dvd_pow 3 (by omega : 2 ≤ k + 1 + 1)).trans h3
    norm_num at h9

/-! ## J3: supports of the steps -/

theorem poly_support (c : Polynomial ℤ) {M q : ℤ} (hq : Prime q) (h1 : q ∣ M ^ 2 - 1)
    (h2 : q ∣ c.eval M ^ 2 - 1) : q ∣ (c.eval 1 ^ 2 - 1) * (c.eval (-1) ^ 2 - 1) := by
  rw [show M ^ 2 - 1 = (M - 1) * (M - -1) by ring] at h1
  rcases hq.dvd_or_dvd h1 with d | d
  · apply Dvd.dvd.mul_right
    have e := d.trans (Polynomial.sub_dvd_eval_sub M 1 c)
    have r : c.eval 1 ^ 2 - 1 =
        (c.eval M ^ 2 - 1) - (c.eval M - c.eval 1) * (c.eval M + c.eval 1) := by ring
    rw [r]; exact dvd_sub h2 (e.mul_right _)
  · apply Dvd.dvd.mul_left
    have e := d.trans (Polynomial.sub_dvd_eval_sub M (-1) c)
    have r : c.eval (-1) ^ 2 - 1 =
        (c.eval M ^ 2 - 1) - (c.eval M - c.eval (-1)) * (c.eval M + c.eval (-1)) := by ring
    rw [r]; exact dvd_sub h2 (e.mul_right _)

theorem poly_inherit (c : Polynomial ℤ) (M : ℤ) (h : c.eval 1 ^ 2 = 1) : M - 1 ∣ c.eval M ^ 2 - 1 := by
  have e := Polynomial.sub_dvd_eval_sub M 1 c
  have r : c.eval M ^ 2 - 1 = (c.eval M - c.eval 1) * (c.eval M + c.eval 1) + (c.eval 1 ^ 2 - 1) := by ring
  rw [r, h, sub_self, add_zero]
  exact e.mul_right _

theorem not_prime_of_dvd {d P : ℤ} (hd : d ∣ P) (h1 : 1 < |d|) (h2 : |d| < |P|) : ¬ Prime P := by
  intro hp
  have hn := Int.prime_iff_natAbs_prime.mp hp
  have hdn : d.natAbs ∣ P.natAbs := Int.natAbs_dvd_natAbs.mpr hd
  rcases hn.eq_one_or_self_of_dvd _ hdn with e | e
  · have h' : ((d.natAbs : ℕ) : ℤ) = 1 := by rw [e, Nat.cast_one]
    rw [Int.natCast_natAbs] at h'
    linarith
  · have h' : ((d.natAbs : ℕ) : ℤ) = ((P.natAbs : ℕ) : ℤ) := by rw [e]
    rw [Int.natCast_natAbs, Int.natCast_natAbs] at h'
    linarith

theorem inherit_twin (c : Polynomial ℤ) {M : ℤ} (p1 : Prime (M - 1)) (h1 : c.eval 1 ^ 2 = 1)
    (hb1 : |M - 1| < |c.eval M - 1|) (hb2 : |M - 1| < |c.eval M + 1|) :
    ¬ (Prime (c.eval M - 1) ∧ Prime (c.eval M + 1)) := by
  rintro ⟨q1, q2⟩
  have hd := poly_inherit c M h1
  rw [show c.eval M ^ 2 - 1 = (c.eval M - 1) * (c.eval M + 1) by ring] at hd
  have h1' : 1 < |M - 1| := by
    have := (Int.prime_iff_natAbs_prime.mp p1).two_le
    rw [← Int.natCast_natAbs]
    omega
  rcases p1.dvd_or_dvd hd with d | d
  · exact not_prime_of_dvd d h1' hb1 q1
  · exact not_prime_of_dvd d h1' hb2 q2

theorem fresh_twin (c : Polynomial ℤ) {M : ℤ} (p1 : Prime (M - 1)) (p2 : Prime (M + 1))
    (hc : (c.eval 1 ^ 2 - 1) * (c.eval (-1) ^ 2 - 1) ≠ 0)
    (hb1 : |(c.eval 1 ^ 2 - 1) * (c.eval (-1) ^ 2 - 1)| < |M - 1|)
    (hb2 : |(c.eval 1 ^ 2 - 1) * (c.eval (-1) ^ 2 - 1)| < |M + 1|) :
    IsCoprime (c.eval M ^ 2 - 1) (M ^ 2 - 1) := by
  have side : ∀ m : ℤ, Prime m → m ∣ M ^ 2 - 1 →
      |(c.eval 1 ^ 2 - 1) * (c.eval (-1) ^ 2 - 1)| < |m| → IsCoprime (c.eval M ^ 2 - 1) m := by
    intro m pm hm hlt
    refine (pm.coprime_iff_not_dvd.mpr ?_).symm
    intro hd
    have := poly_support c pm hm hd
    have hle := Int.le_of_dvd (abs_pos.mpr hc) ((abs_dvd_abs _ _).mpr this)
    linarith
  rw [show M ^ 2 - 1 = (M - 1) * (M + 1) by ring]
  exact IsCoprime.mul_right (side _ p1 ⟨M + 1, by ring⟩ hb1) (side _ p2 ⟨M - 1, by ring⟩ hb2)

theorem tower_square (M : ℤ) : Tc M ^ 2 - 1 = 3 + (M ^ 2 - 1) * ((M ^ 2 - 1) * (M ^ 2 - 4)) := by
  unfold Tc; ring

theorem tower_coprime {M : ℤ} (h3 : (3 : ℤ) ∣ M) : IsCoprime (Tc M ^ 2 - 1) (M ^ 2 - 1) := by
  obtain ⟨c, rfl⟩ := h3
  rw [tower_square]
  exact ⟨3 * c ^ 2, -1 - 3 * c ^ 2 * (((3 * c) ^ 2 - 1) * ((3 * c) ^ 2 - 4)), by ring⟩

theorem tower_three_up {a : ℕ} {M : ℤ} (h : (3 : ℤ) ^ (a + 1) ∣ M) : (3 : ℤ) ^ (a + 2) ∣ Tc M := by
  obtain ⟨c, rfl⟩ := h
  have e : Tc (3 ^ (a + 1) * c) = 3 ^ (a + 2) * (c * (3 ^ (2 * a + 1) * c ^ 2 - 1)) := by
    unfold Tc; ring
  rw [e]
  exact dvd_mul_right _ _

theorem tower_value_aligned (X : ℤ) (k : ℕ) : aligned k (Tc^[k] X) := ⟨X, by simp⟩

theorem ray_square (M : ℤ) : (3 * M) ^ 2 - 1 = 9 * (M ^ 2 - 1) + 8 := by ring

theorem ray_coprime {M : ℤ} (h2 : (2 : ℤ) ∣ M) : IsCoprime ((3 * M) ^ 2 - 1) (M ^ 2 - 1) := by
  obtain ⟨c, rfl⟩ := h2
  exact ⟨-(2 * c ^ 4 - c ^ 2), ((2 * c) ^ 2 - 1) + 9 * (2 * c ^ 4 - c ^ 2), by ring⟩

theorem ray_three {k : ℕ} {M : ℤ} (h : (3 : ℤ) ^ (k + 1) ∣ M) : (3 : ℤ) ^ (k + 2) ∣ 3 * M := by
  rw [show k + 2 = (k + 1) + 1 by omega, pow_succ, mul_comm _ (3 : ℤ)]
  exact mul_dvd_mul_left 3 h

theorem ray_window {k : ℕ} {M : ℤ} (hM : 0 ≤ M) (hs : M + 1 < (6 * 3 ^ k - 1) ^ 2) :
    3 * M + 1 < (6 * 3 ^ (k + 1) - 1) ^ 2 := by
  have hP : (1 : ℤ) ≤ 3 ^ k := by
    have : (0 : ℤ) < 3 ^ k := by positivity
    omega
  rw [show (3 : ℤ) ^ (k + 1) = 3 * 3 ^ k by ring]
  nlinarith [mul_le_mul hP hP zero_le_one (le_trans zero_le_one hP)]

theorem double_deep {k : ℕ} (M : ℤ) : deepTwin k (M ^ 2) ↔ deepTwin k M ∧ deep k (M ^ 2 + 1) := by
  unfold deepTwin
  rw [show M ^ 2 - 1 = (M - 1) * (M + 1) by ring, deep_mul]

theorem double_coprime {M : ℤ} (h2 : (2 : ℤ) ∣ M) : IsCoprime (M ^ 2 + 1) (M ^ 2 - 1) := by
  obtain ⟨c, rfl⟩ := h2
  exact ⟨2 * c ^ 2, -(2 * c ^ 2 + 1), by ring⟩

theorem double_not_prime {M : ℤ} (h : 3 ≤ |M|) : ¬ Prime (M ^ 2 - 1) := by
  intro hp
  rw [show M ^ 2 - 1 = (M - 1) * (M + 1) by ring] at hp
  rcases hp.irreducible.isUnit_or_isUnit rfl with hu | hu <;>
    rcases Int.isUnit_iff.mp hu with e | e <;> rcases abs_cases M with ⟨h1, _⟩ | ⟨h1, _⟩ <;> omega

theorem aligned_neg {k : ℕ} {M : ℤ} : aligned k (-M) ↔ aligned k M := by
  constructor
  · rintro ⟨X, hX⟩
    refine ⟨-X, ?_⟩
    rw [tc_iter_neg, show -Tc^[k] X - M = -(Tc^[k] X - -M) by ring,
      show M ^ 2 - 1 = (-M) ^ 2 - 1 by ring]
    exact dvd_neg.mpr hX
  · rintro ⟨X, hX⟩
    refine ⟨-X, ?_⟩
    rw [tc_iter_neg, show -Tc^[k] X - -M = -(Tc^[k] X - M) by ring,
      show (-M) ^ 2 - 1 = M ^ 2 - 1 by ring]
    exact dvd_neg.mpr hX

/-! ## J3: instances where a step does not carry the level -/

theorem tower_drop : aligned 2 432 ∧ ¬ aligned 2 (Tc 432) := by
  constructor
  · have p1 : Prime ((432 : ℤ) - 1) := Int.prime_iff_natAbs_prime.mpr (by norm_num)
    have p2 : Prime ((432 : ℤ) + 1) := Int.prime_iff_natAbs_prime.mpr (by norm_num)
    exact (aligned_iff_deep (by norm_num)).mpr ((twin_level (by norm_num) (by norm_num) p1 p2).mpr (by norm_num))
  · rintro ⟨X, hX⟩
    have h6 : (6 : ℤ) ∣ Tc 432 := by unfold Tc; norm_num
    have hd := (congr_deep h6 hX).1
    have h359 : ((359 : ℕ) : ℤ) ∣ Tc 432 - 1 := by unfold Tc; norm_num
    have := (hd 359 (by norm_num) h359).2
    norm_num at this

theorem ray_drop : aligned 1 18 ∧ ¬ aligned 1 (3 * 18) := by
  constructor
  · have p1 : Prime ((18 : ℤ) - 1) := Int.prime_iff_natAbs_prime.mpr (by norm_num)
    have p2 : Prime ((18 : ℤ) + 1) := Int.prime_iff_natAbs_prime.mpr (by norm_num)
    exact (aligned_iff_deep (by norm_num)).mpr ((twin_level (by norm_num) (by norm_num) p1 p2).mpr (by norm_num))
  · rintro ⟨X, hX⟩
    have hd := (congr_deep (by norm_num) hX).2
    have := (hd 5 (by norm_num) (by norm_num)).2
    norm_num at this

theorem double_drop : aligned 1 18 ∧ ¬ aligned 1 ((18 : ℤ) ^ 2) := by
  refine ⟨ray_drop.1, ?_⟩
  rintro ⟨X, hX⟩
  have hd := (congr_deep (by norm_num) hX).2
  have := (hd 5 (by norm_num) (by norm_num)).2
  norm_num at this

/-! ## J4: the edge -/

theorem edge_aligned {n n' : ℤ} (hn : 1 ≤ n) {k : ℕ} {q : ℤ} (hlt : n < n') (ht : twinBase n')
    (hq : q = 6 * n' - 1 ∨ q = 6 * n' + 1) (hd : q ∣ Tc^[k] (6 * n) - 1 ∨ q ∣ Tc^[k] (6 * n) + 1) :
    aligned k (6 * n') := by
  have h3 : (3 : ℤ) ^ k ∣ n' := by
    rcases hq with rfl | rfl
    · have e : (1 : ℤ) - 6 * n' = -(6 * n' - 1) := by ring
      refine int_row_column (X := 6 * n) (y := n') (by rw [e]; exact ht.1.neg) ?_
      rw [e, neg_dvd, neg_dvd]
      exact hd
    · have e : (1 : ℤ) - 6 * (-n') = 6 * n' + 1 := by ring
      have := int_row_column (X := 6 * n) (y := -n') (by rw [e]; exact ht.2) (by rw [e]; exact hd)
      exact dvd_neg.mp this
  have h6 : (3 : ℤ) ^ (k + 1) ∣ 6 * n' := by
    obtain ⟨c, hc⟩ := h3
    exact ⟨2 * c, by rw [hc, pow_succ]; ring⟩
  have hpos : 0 < 6 * n' := by omega
  exact (aligned_iff_deep ⟨n', rfl⟩).mpr ((twin_level ⟨n', rfl⟩ hpos ht.1 ht.2).mpr h6)

theorem box_edge (h : ∀ n : ℤ, 1 ≤ n → levelFree n) {n : ℤ} (hn : 1 ≤ n) : ∃ n', succEdge n n' := by
  obtain ⟨k, hk, hk1, y, p1, p2, hd⟩ := h n hn n.toNat
  have e1 := col_size p1 hd
  have e2 := nat_lt_three_pow k
  have e3 : ((n.toNat : ℕ) : ℤ) ≤ (k : ℤ) := by exact_mod_cast hk
  have e5 : ((n.toNat : ℕ) : ℤ) = n := Int.toNat_of_nonneg (by omega)
  have e4 : n < |y| := by linarith
  refine ⟨|y|, e4, (twin_column y).mpr ⟨p1, p2⟩, k, hk1, ?_⟩
  rcases le_or_gt 0 y with hy | hy
  · refine ⟨6 * |y| - 1, Or.inl rfl, ?_⟩
    rw [abs_of_nonneg hy, show 6 * y - 1 = -(1 - 6 * y) by ring]
    rcases hd with d | d
    · exact Or.inl (neg_dvd.mpr d)
    · exact Or.inr (neg_dvd.mpr d)
  · refine ⟨6 * |y| + 1, Or.inr rfl, ?_⟩
    rw [abs_of_neg hy, show 6 * -y + 1 = 1 - 6 * y by ring]
    exact hd

end LineS
