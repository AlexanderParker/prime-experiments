import LineSK102Keep

/-!
# Line S, session 142: the shallow part of a slot and the teeth of a twin column

* `pow_lift`: `(1 + 3^(d+1) a)^e = 1 + e 3^(d+1) a` modulo `3^(2d+2)`.
* `pow_keep`: a power with exponent prime to 3 keeps the exact depth of its base.
* `shallow_single`, `slot_single`: a shallow part that is a single prime power `q^e` needs `3 | e`.
* `slot_tooth`: the slot member `1 + 6x` of column `x` holds the member `1 - 6z` exactly when `x = -z` modulo it,
  and the member `1 + 6z` exactly when `x = z` modulo it.
-/

namespace LineS

theorem pow_lift (d : ℕ) (a : ℤ) :
    ∀ e : ℕ, (3 : ℤ) ^ (2 * d + 2) ∣ (1 + 3 ^ (d + 1) * a) ^ e - 1 - (e : ℤ) * 3 ^ (d + 1) * a
  | 0 => by simp
  | e + 1 => by
      obtain ⟨c, hc⟩ := pow_lift d a e
      refine ⟨c * (1 + 3 ^ (d + 1) * a) + (e : ℤ) * a ^ 2, ?_⟩
      push_cast
      linear_combination (1 + 3 ^ (d + 1) * a) * hc

theorem pow_keep_one {d e : ℕ} {b : ℤ} (hb : ¬ (3 : ℤ) ∣ b) (he : ¬ 3 ∣ e) :
    ¬ atDepth (d + 1) ((1 + 3 ^ (d + 1) * (2 * b)) ^ e) := by
  obtain ⟨c, hc⟩ := pow_lift d (2 * b) e
  have hval : (1 + (3 : ℤ) ^ (d + 1) * (2 * b)) ^ e - 1 = 3 ^ (d + 1) * (3 ^ (d + 1) * c + 2 * (e : ℤ) * b) := by
    linear_combination hc
  have h3pow : (3 : ℤ) ∣ 3 ^ (d + 1) := dvd_pow_self 3 (by omega)
  intro h
  rcases h with h | h
  · have h0 : (3 : ℤ) ^ (d + 1) * 3 ∣ (1 + (3 : ℤ) ^ (d + 1) * (2 * b)) ^ e - 1 := by
      rw [← pow_succ]
      exact dvd_trans (dvd_mul_left _ 2) h
    rw [hval] at h0
    have h2 : (3 : ℤ) ∣ 3 ^ (d + 1) * c + 2 * (e : ℤ) * b :=
      (mul_dvd_mul_iff_left (by positivity)).mp h0
    have h3 : (3 : ℤ) ∣ 2 * (e : ℤ) * b := (dvd_add_right (dvd_mul_of_dvd_left h3pow c)).mp h2
    rcases Int.prime_three.dvd_mul.mp h3 with h4 | h4
    · rcases Int.prime_three.dvd_mul.mp h4 with h5 | h5
      · omega
      · exact he (by exact_mod_cast h5)
    · exact hb h4
  · have h1 : (3 : ℤ) ∣ (1 + (3 : ℤ) ^ (d + 1) * (2 * b)) ^ e + 1 :=
      dvd_trans ⟨2 * 3 ^ (d + 1), by ring⟩ h
    have h2 : (3 : ℤ) ∣ (1 + (3 : ℤ) ^ (d + 1) * (2 * b)) ^ e - 1 := by
      rw [hval]; exact dvd_mul_of_dvd_left h3pow _
    have h4 := dvd_sub h1 h2
    rw [show (1 + (3 : ℤ) ^ (d + 1) * (2 * b)) ^ e + 1 - ((1 + (3 : ℤ) ^ (d + 1) * (2 * b)) ^ e - 1) = 2 by ring]
      at h4
    omega

/-- A power with exponent prime to 3 keeps the exact depth of its base. -/
theorem pow_keep {d e : ℕ} {q : ℤ} (hq : atDepth d q) (hq' : ¬ atDepth (d + 1) q) (he : ¬ 3 ∣ e) :
    ¬ atDepth (d + 1) (q ^ e) := by
  have key : ∀ q : ℤ, (2 * 3 ^ (d + 1) : ℤ) ∣ q - 1 → ¬ atDepth (d + 1) q → ¬ atDepth (d + 1) (q ^ e) := by
    intro q hd hq'
    obtain ⟨b, hb⟩ := hd
    have hb3 : ¬ (3 : ℤ) ∣ b := by
      rintro ⟨c, rfl⟩
      exact hq' (show (2 : ℤ) * 3 ^ (d + 1 + 1) ∣ q - 1 ∨ (2 : ℤ) * 3 ^ (d + 1 + 1) ∣ q + 1 from
        Or.inl ⟨c, by linear_combination hb⟩)
    have hq : q = 1 + 3 ^ (d + 1) * (2 * b) := by linear_combination hb
    rw [hq]
    exact pow_keep_one hb3 he
  rcases hq with h | h
  · exact key q h hq'
  · have h' : (2 * 3 ^ (d + 1) : ℤ) ∣ -q - 1 := by
      rw [show -q - 1 = -(q + 1) by ring]
      exact dvd_neg.mpr h
    have hn : ¬ atDepth (d + 1) (-q) := fun hh => hq' (pm_neg.mp hh)
    have hk := key (-q) h' hn
    intro hh
    apply hk
    rw [neg_pow]
    rcases neg_one_pow_eq_or ℤ e with h1 | h1 <;> rw [h1]
    · rw [one_mul]; exact hh
    · rw [neg_one_mul]; exact pm_neg.mpr hh

/-- A shallow part that is a single prime power `q^e`, with `q` of exact depth `d < k`, needs `3 | e`. -/
theorem shallow_single {k d e : ℕ} {q : ℤ} (hdk : d < k) (hq : atDepth d q) (hq' : ¬ atDepth (d + 1) q)
    (hE : atDepth k (q ^ e)) : 3 ∣ e := by
  by_contra he
  exact pow_keep hq hq' he (depth_mono (by omega) hE)

/-- The slot of a prime at depth `k` is never its deep part times one shallow prime power with exponent prime to 3. -/
theorem slot_single {k d e : ℕ} {s D q : ℤ} (hs : atDepth k s) (hsD : s = D * q ^ e) (hD : atDepth k D)
    (hdk : d < k) (hq : atDepth d q) (hq' : ¬ atDepth (d + 1) q) : 3 ∣ e :=
  shallow_single hdk hq hq' (keep_both hs hsD hD)

/-- The two teeth of a twin column at a slot: the slot member `1 + 6x` of column `x` holds `1 - 6z` exactly when
`x = -z` modulo it, and `1 + 6z` exactly when `x = z` modulo it. -/
theorem slot_tooth (x z : ℤ) :
    ((1 - 6 * z) ∣ 1 + 6 * x ↔ (1 - 6 * z) ∣ x + z) ∧ ((1 + 6 * z) ∣ 1 + 6 * x ↔ (1 + 6 * z) ∣ x - z) := by
  have c1 : IsCoprime (1 - 6 * z) 6 := ⟨1, z, by ring⟩
  have c2 : IsCoprime (1 + 6 * z) 6 := ⟨1, -z, by ring⟩
  constructor
  · rw [show 1 + 6 * x = 6 * (x + z) + (1 - 6 * z) by ring, dvd_add_left (dvd_refl _)]
    exact ⟨fun h => c1.dvd_of_dvd_mul_left h, fun h => h.mul_left 6⟩
  · rw [show 1 + 6 * x = 6 * (x - z) + (1 + 6 * z) by ring, dvd_add_left (dvd_refl _)]
    exact ⟨fun h => c2.dvd_of_dvd_mul_left h, fun h => h.mul_left 6⟩

end LineS
