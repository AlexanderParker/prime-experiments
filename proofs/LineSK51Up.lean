import LineSK50Walk

/-!
# Line S, K51: the maps that go up on turn pairs

A turn pair `{u, 2 - u}` (`u = 1 - 6 k_u`); the arrows of `u` are the rows of `2 - u`.

* `carry_arrow`, `common_arrow_lost`: under the carry (or product) by `s = 1 - 6 k_s`, an arrow `r` of `u` stays an
  arrow of `s u` iff `r ∣ k_s`; an arrow common to `u` and `s` is never an arrow of `s u`.
* `progression_rows`: along a progression of carries `v = v0 + M m` the rows that never block `2 - u v` are exactly the
  rows of `u` and the rows of `M` not dividing `2 - u v0`.
* `square_step`: `f = u (3 - 2u)^2` has `2 - f = (2 - u)(2 - w)^2` with `w = 3 - 2u` at column `-2 k`, and `f` at column
  `144 k^3 - 3 k`; its left number is `(T (12 k) - 2) / 2`.
* `level_column`, `level_multiplier`: the level step on columns `n -> 36 n^3 - 3 n`, and on even columns it is twice
  the square step; on multipliers `u -> (1 + u)(2 - u)^2 - 1 = 1 - T (1 - u)`.
-/

namespace LineS

theorem carry_arrow {r : ℕ} {u s ks : ℤ} (hr : r.Prime) (h5 : 5 ≤ r) (hs : s = 1 - 6 * ks)
    (hru : (r : ℤ) ∣ 2 - u) : (r : ℤ) ∣ 2 - s * u ↔ (r : ℤ) ∣ ks := by
  have e : 2 - s * u = s * (2 - u) + 6 * (2 * ks) := by rw [hs]; ring
  rw [e, dvd_add_right (dvd_mul_of_dvd_right hru s), six_mul_iff hr h5]
  constructor
  · intro h
    rcases (Nat.prime_iff_prime_int.mp hr).dvd_or_dvd h with h' | h'
    · have := Int.le_of_dvd (by norm_num) h'
      omega
    · exact h'
  · intro h
    exact dvd_mul_of_dvd_right h 2

theorem common_arrow_lost {r : ℕ} {u s ks : ℤ} (hr : r.Prime) (h5 : 5 ≤ r) (hs : s = 1 - 6 * ks)
    (hru : (r : ℤ) ∣ 2 - u) (hrs : (r : ℤ) ∣ 2 - s) : ¬ (r : ℤ) ∣ 2 - s * u := by
  intro h
  have hk := (carry_arrow hr h5 hs hru).mp h
  have h1 : (r : ℤ) ∣ (2 - s) - 6 * ks := dvd_sub hrs (dvd_mul_of_dvd_right hk 6)
  rw [show (2 - s) - 6 * ks = 1 by rw [hs]; ring] at h1
  have := Int.eq_one_of_dvd_one (by positivity) h1
  omega

theorem progression_rows {r : ℕ} (hr : r.Prime) (h5 : 5 ≤ r) (u v0 M : ℤ) :
    (∀ m : ℤ, ¬ (r : ℤ) ∣ 2 - u * (v0 + M * m)) ↔
      ((r : ℤ) ∣ u ∨ ((r : ℤ) ∣ M ∧ ¬ (r : ℤ) ∣ 2 - u * v0)) := by
  have hP := Nat.prime_iff_prime_int.mp hr
  constructor
  · intro h
    by_contra hc
    have hu : ¬ (r : ℤ) ∣ u := fun h' => hc (Or.inl h')
    by_cases hM : (r : ℤ) ∣ M
    · have h0 : (r : ℤ) ∣ 2 - u * v0 := by
        by_contra h'
        exact hc (Or.inr ⟨hM, h'⟩)
      exact h 0 (by rw [show 2 - u * (v0 + M * 0) = 2 - u * v0 by ring]; exact h0)
    · have ha : ¬ (r : ℤ) ∣ -(u * M) := by
        rw [dvd_neg]
        intro h'
        rcases hP.dvd_or_dvd h' with h'' | h''
        · exact hu h''
        · exact hM h''
      obtain ⟨m, hm⟩ := linear_live hr (b := 2 - u * v0) ha
      exact h m (by rw [show 2 - u * (v0 + M * m) = -(u * M) * m + (2 - u * v0) by ring]; exact hm)
  · rintro (hu | ⟨hM, hn⟩) m hd
    · have h2 : (r : ℤ) ∣ 2 := by
        have := dvd_add hd (dvd_mul_of_dvd_left hu (v0 + M * m))
        rwa [show 2 - u * (v0 + M * m) + u * (v0 + M * m) = 2 by ring] at this
      have := Int.le_of_dvd (by norm_num) h2
      omega
    · apply hn
      have := dvd_add hd (dvd_mul_of_dvd_left (dvd_mul_of_dvd_right hM u) m)
      rwa [show 2 - u * (v0 + M * m) + u * M * m = 2 - u * v0 by ring] at this

theorem square_step {k u w f : ℤ} (hu : u = 1 - 6 * k) (hw : w = 3 - 2 * u) (hf : f = u * w ^ 2) :
    w = 1 - 6 * (-2 * k) ∧ 2 - w = 2 * u - 1 ∧ 2 - f = (2 - u) * (2 - w) ^ 2 ∧
      f = 1 - 6 * (144 * k ^ 3 - 3 * k) ∧ 2 * (-f) = Tc (12 * k) - 2 := by
  refine ⟨by rw [hw, hu]; ring, by rw [hw]; ring, by rw [hf, hw]; ring, by rw [hf, hw, hu]; ring, ?_⟩
  rw [hf, hw, hu]
  unfold Tc
  ring

theorem level_column (n : ℤ) :
    Tc (6 * n) = 6 * (36 * n ^ 3 - 3 * n) ∧ 36 * (2 * n) ^ 3 - 3 * (2 * n) = 2 * (144 * n ^ 3 - 3 * n) := by
  unfold Tc
  constructor <;> ring

theorem level_multiplier (u : ℤ) :
    (1 + u) * (2 - u) ^ 2 - 1 = 1 - Tc (1 - u) ∧ 2 - ((1 + u) * (2 - u) ^ 2 - 1) = (3 - u) * u ^ 2 - 1 ∧
      (3 - u) * u ^ 2 - 1 = Tc (1 - u) + 1 := by
  unfold Tc
  refine ⟨by ring, by ring, by ring⟩

end LineS
