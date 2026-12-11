import LineSK80Split

/-!
# Line S, K81: the two readings of a row are one set

Let `q` be a prime `≥ 5` and `u` the tower root of `X` modulo `q` (`u + u⁻¹ = X` in the algebraic closure of `ZMod q`).

* `power_duality`: `q` is a row of `X` at some level `1 ≤ i ≤ j` iff `u^(2 * 3^(j+1)) = 1` and `u^6 ≠ 1` (K58 order
  law: the levels `≤ j` are the orders dividing `2 * 3^(j+1)` and not dividing `6`).
* `six_iff`: `u^6 = 1` iff `q ∣ (X^2 - 4)(X^2 - 1)`.
* `twin_duality`: for `q = 6n' + ε`, `n' = 3^j c`, both members: `q` is a row at a level `1..j` iff `X` is the trace of
  a `c`-th power in the group of order `q - ε` (K70 `inImage`) and `q ∤ (X^2 - 4)(X^2 - 1)`.
* `edge_power`: for `X = 6n` with `1 ≤ n < n'` the second condition always holds; the edge reading is the
  `c`-th power reading.
-/

namespace LineS

theorem power_duality (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) (X : ℤ) (u : AlgebraicClosure (ZMod q)) (hu : u ≠ 0)
    (hX : u + u⁻¹ = (X : AlgebraicClosure (ZMod q))) (j : ℕ) :
    (∃ i, 1 ≤ i ∧ i ≤ j ∧ ((q : ℤ) ∣ Tc^[i] X - 1 ∨ (q : ℤ) ∣ Tc^[i] X + 1)) ↔
      (u ^ (2 * 3 ^ (j + 1)) = 1 ∧ u ^ 6 ≠ 1) := by
  constructor
  · rintro ⟨i, hi1, hij, h | h⟩
    · have ho := (order_law_N q h5 X u hu hX i).mp h
      have h9 : 9 ≤ 3 ^ (i + 1) := by
        calc 9 = 3 ^ 2 := by norm_num
          _ ≤ 3 ^ (i + 1) := Nat.pow_le_pow_right (by norm_num) (by omega)
      constructor
      · rw [← orderOf_dvd_iff_pow_eq_one, ho]
        exact Nat.mul_dvd_mul_left 2 (Nat.pow_dvd_pow 3 (by omega))
      · intro h6
        have hd := orderOf_dvd_of_pow_eq_one h6
        rw [ho] at hd
        have := Nat.le_of_dvd (by norm_num) hd
        linarith
    · have ho := (order_law_N' q h5 X u hu hX i).mp h
      have h9 : 9 ≤ 3 ^ (i + 1) := by
        calc 9 = 3 ^ 2 := by norm_num
          _ ≤ 3 ^ (i + 1) := Nat.pow_le_pow_right (by norm_num) (by omega)
      constructor
      · rw [← orderOf_dvd_iff_pow_eq_one, ho]
        exact dvd_trans (Nat.pow_dvd_pow 3 (by omega)) (Dvd.intro_left 2 rfl)
      · intro h6
        have hd := orderOf_dvd_of_pow_eq_one h6
        rw [ho] at hd
        have := Nat.le_of_dvd (by norm_num) hd
        linarith
  · rintro ⟨h1, h6⟩
    have hd : orderOf u ∣ 2 * 3 ^ (j + 1) := orderOf_dvd_of_pow_eq_one h1
    obtain ⟨y, z, hy, hz, hyz⟩ := Nat.dvd_mul.mp hd
    obtain ⟨a, ha, rfl⟩ := (Nat.dvd_prime_pow Nat.prime_three).mp hz
    have hy2 : y = 1 ∨ y = 2 := (Nat.dvd_prime Nat.prime_two).mp hy
    have ha2 : 2 ≤ a := by
      by_contra hlt
      have hlt2 : a ≤ 1 := by omega
      apply h6
      rw [← orderOf_dvd_iff_pow_eq_one, ← hyz]
      interval_cases a <;> rcases hy2 with rfl | rfl <;> norm_num
    refine ⟨a - 1, by omega, by omega, ?_⟩
    have e : a - 1 + 1 = a := by omega
    rcases hy2 with rfl | rfl
    · right
      rw [order_law_N' q h5 X u hu hX, e, ← hyz, one_mul]
    · left
      rw [order_law_N q h5 X u hu hX, e, ← hyz]

theorem six_iff (q : ℕ) [Fact q.Prime] (X : ℤ) (u : AlgebraicClosure (ZMod q)) (hu : u ≠ 0)
    (hX : u + u⁻¹ = (X : AlgebraicClosure (ZMod q))) :
    u ^ 6 = 1 ↔ (q : ℤ) ∣ (X ^ 2 - 4) * (X ^ 2 - 1) := by
  rw [← closure_cast_zero q]
  push_cast
  rw [← hX]
  have key : ((u + u⁻¹) ^ 2 - 4) * ((u + u⁻¹) ^ 2 - 1) = (u ^ 2 - 1) * (u ^ 6 - 1) * u⁻¹ ^ 4 := by
    field_simp
    ring
  rw [key]
  constructor
  · intro h
    rw [h]
    ring
  · intro h
    rcases mul_eq_zero.mp h with h' | h'
    · rcases mul_eq_zero.mp h' with h2 | h2
      · have h3 : u ^ 2 = 1 := sub_eq_zero.mp h2
        calc u ^ 6 = (u ^ 2) ^ 3 := by ring
          _ = 1 := by rw [h3]; ring
      · exact sub_eq_zero.mp h2
    · exact absurd ((pow_eq_zero_iff (by norm_num)).mp h') (inv_ne_zero hu)

theorem twin_duality (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) {n' ε : ℤ} (hε : ε = 1 ∨ ε = -1)
    (hq : (q : ℤ) = 6 * n' + ε) (j c : ℕ) (hn : n' = 3 ^ j * c) (hc0 : 0 < c) (X : ℤ) :
    (∃ i, 1 ≤ i ∧ i ≤ j ∧ ((q : ℤ) ∣ Tc^[i] X - 1 ∨ (q : ℤ) ∣ Tc^[i] X + 1)) ↔
      (inImage q ε c X ∧ ¬ (q : ℤ) ∣ (X ^ 2 - 4) * (X ^ 2 - 1)) := by
  obtain ⟨u, hu, hX⟩ := root_exists q h5 X
  obtain ⟨hN, hN2, hNc⟩ := gear_torus hq j c hn
  have hd : c ∣ 6 * 3 ^ j * c := ⟨_, hNc⟩
  have hdiv : 6 * 3 ^ j * c / c = 2 * 3 ^ (j + 1) := by rw [hNc, Nat.mul_div_cancel_left _ hc0]
  rw [power_duality q h5 X u hu hX j, power_image q h5 hε _ hN hN2 c hd hc0 X u hu hX, hdiv,
    ← six_iff q X u hu hX]

theorem edge_power (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) {n n' ε : ℤ} (hε : ε = 1 ∨ ε = -1)
    (hq : (q : ℤ) = 6 * n' + ε) (j c : ℕ) (hn : n' = 3 ^ j * c) (hc0 : 0 < c) (h1 : 1 ≤ n) (hlt : n < n') :
    (∃ i, 1 ≤ i ∧ i ≤ j ∧ ((q : ℤ) ∣ Tc^[i] (6 * n) - 1 ∨ (q : ℤ) ∣ Tc^[i] (6 * n) + 1)) ↔
      inImage q ε c (6 * n) := by
  rw [twin_duality q h5 hε hq j c hn hc0 (6 * n)]
  have hp : Prime (q : ℤ) := Nat.prime_iff_prime_int.mp Fact.out
  have hqb : 6 * n + 2 < (q : ℤ) := by rcases hε with rfl | rfl <;> omega
  have hnd : ¬ (q : ℤ) ∣ ((6 * n) ^ 2 - 4) * ((6 * n) ^ 2 - 1) := by
    intro h
    rw [show ((6 * n) ^ 2 - 4) * ((6 * n) ^ 2 - 1) = ((6 * n - 2) * (6 * n + 2)) * ((6 * n - 1) * (6 * n + 1))
      by ring] at h
    rcases hp.dvd_or_dvd h with h' | h' <;> rcases hp.dvd_or_dvd h' with h'' | h'' <;>
      (have := Int.le_of_dvd (by omega) h''; omega)
  exact ⟨fun h => h.1, fun h => ⟨h, hnd⟩⟩

end LineS
