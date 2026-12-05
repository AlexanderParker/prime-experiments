import LineSK47Carry

/-!
# Line S, K48: the moving mirror on one leg

The leg line: column `j` holds `6 j - 1`.  The mirror `M_s` sends column `j` to `-j - s`, the number `x` to
`-x - 2 t` with `t = 3 s + 1`.  The carry by a multiplier `u = 1 - 6 k` (`u = p*`, the signed row) sends column `j` to
`k + u j`, the number `x` to `u x`.

* `six_mul_iff`: a row `r ≥ 5` divides `6 x` iff it divides `x`.
* `row_one_tooth`: a row `r ≥ 5` on the own tooth of a pair `(x, -x - 2 t)` is on the mirror tooth iff `r ∣ t`.
* `mirror_tooth`: with `6 a ≡ 1` and `3 h ≡ 1 (mod r)`, the mirror tooth of row `r` under `M_s` is the class
  `j ≡ a - (s + h)`.
* `keep_open`: if every row of the machine divides `t`, the mirror keeps the open set; `row_moves`: a row not dividing
  `t` moves its tooth.
* `row_of`, `centre_even`, `centre_odd`: the centre of `M_s`, `s ≠ 0`, carries a row `≥ 5`.
* `carry_num`, `carry_mirror`, `carry_comp`: the carry multiplies the number, conjugates `M_s` to `M_s'` with
  `3 s' + 1 = u (3 s + 1)`, and two carries compose to the carry by the product, in either order.
* `aligned_carry`: at a cut below `p` an alignment about `M_s` and its carry are open together.
* `comb_is_carry`: every tooth of row `p` is the carry of a column.
* `ladder_top`: if every row but `p` divides `t`, an open number's partner is open iff row `p` misses `x + 2 t`.
-/

namespace LineS

theorem six_mul_iff {p : ℕ} (hp : p.Prime) (h5 : 5 ≤ p) (x : ℤ) : (p : ℤ) ∣ 6 * x ↔ (p : ℤ) ∣ x := by
  constructor
  · intro h
    rcases (Nat.prime_iff_prime_int.mp hp).dvd_or_dvd h with h6 | h6
    · exfalso
      have h6' : p ∣ 6 := by exact_mod_cast h6
      have := Nat.le_of_dvd (by norm_num) h6'
      interval_cases p <;> first | omega | norm_num at hp
    · exact h6
  · exact fun h => dvd_mul_of_dvd_right h 6

theorem row_one_tooth {r : ℕ} {x t : ℤ} (hr : r.Prime) (h5 : 5 ≤ r) (hx : (r : ℤ) ∣ x) :
    (r : ℤ) ∣ -x - 2 * t ↔ (r : ℤ) ∣ t := by
  have e : -x - 2 * t = -(x + 2 * t) := by ring
  rw [e, dvd_neg, dvd_add_right hx]
  constructor
  · intro h
    rcases (Nat.prime_iff_prime_int.mp hr).dvd_or_dvd h with h | h
    · exfalso
      have := Int.le_of_dvd (by norm_num) h
      omega
    · exact h
  · intro h
    exact dvd_mul_of_dvd_right h 2

theorem mirror_tooth {r : ℕ} {a h s : ℤ} (hr : r.Prime) (h5 : 5 ≤ r) (ha : (r : ℤ) ∣ 6 * a - 1)
    (hh : (r : ℤ) ∣ 3 * h - 1) (j : ℤ) :
    (r : ℤ) ∣ 6 * (-j - s) - 1 ↔ (r : ℤ) ∣ j - a + (s + h) := by
  have e : 6 * (-j - s) - 1 = -(6 * (j - a + (s + h))) + (2 * (3 * h - 1) - (6 * a - 1)) := by ring
  rw [e, dvd_add_left (dvd_sub (dvd_mul_of_dvd_right hh 2) ha), dvd_neg]
  exact six_mul_iff hr h5 _

theorem keep_open {c : ℕ} {t : ℤ} (ht : ∀ r : ℕ, r.Prime → 5 ≤ r → r ≤ c → (r : ℤ) ∣ t) (x : ℤ) :
    openc c (-x - 2 * t).natAbs ↔ openc c x.natAbs := by
  have key : ∀ r : ℕ, r.Prime → 5 ≤ r → r ≤ c → (r ∣ (-x - 2 * t).natAbs ↔ r ∣ x.natAbs) := by
    intro r hr h5 hc
    rw [← Int.natCast_dvd, ← Int.natCast_dvd]
    have e : -x - 2 * t = -(x + 2 * t) := by ring
    rw [e, dvd_neg, dvd_add_left (dvd_mul_of_dvd_right (ht r hr h5 hc) 2)]
  constructor
  · intro h r hr h5 hc hd
    exact h r hr h5 hc ((key r hr h5 hc).mpr hd)
  · intro h r hr h5 hc hd
    exact h r hr h5 hc ((key r hr h5 hc).mp hd)

theorem row_moves {r : ℕ} {t : ℤ} (hr : r.Prime) (h5 : 5 ≤ r) (ht : ¬ (r : ℤ) ∣ t) :
    ¬ (r : ℤ) ∣ -2 * t ∧ (r : ℤ) ∣ -(-2 * t) - 2 * t := by
  refine ⟨fun h => ht ?_, by rw [show -(-2 * t) - 2 * t = 0 by ring]; exact dvd_zero _⟩
  rw [show -2 * t = -(2 * t) by ring, dvd_neg] at h
  rcases (Nat.prime_iff_prime_int.mp hr).dvd_or_dvd h with h2 | h2
  · exfalso
    have := Int.le_of_dvd (by norm_num) h2
    omega
  · exact h2

theorem row_of {n : ℤ} (h6 : n % 6 = 1 ∨ n % 6 = 5) (h1 : n ≠ 1) (h2 : n ≠ -1) :
    ∃ r : ℕ, r.Prime ∧ 5 ≤ r ∧ (r : ℤ) ∣ n := by
  have hN : n.natAbs ≠ 1 := by
    intro h
    rcases Int.natAbs_eq n with h' | h' <;> rw [h] at h' <;> push_cast at h' <;> omega
  have hr := Nat.minFac_prime hN
  have hd : ((n.natAbs.minFac : ℕ) : ℤ) ∣ n := Int.natCast_dvd.mpr (Nat.minFac_dvd _)
  refine ⟨n.natAbs.minFac, hr, ?_, hd⟩
  have h2' : n.natAbs.minFac ≠ 2 := by
    intro h; rw [h] at hd; push_cast at hd; omega
  have h3' : n.natAbs.minFac ≠ 3 := by
    intro h; rw [h] at hd; push_cast at hd; omega
  have h4' : n.natAbs.minFac ≠ 4 := by
    intro h; rw [h] at hr; norm_num at hr
  have := hr.two_le
  omega

theorem centre_even {w : ℤ} (hw : w ≠ 0) : ∃ r : ℕ, r.Prime ∧ 5 ≤ r ∧ (r : ℤ) ∣ 6 * (-w) - 1 :=
  row_of (by omega) (by omega) (by omega)

theorem centre_odd (w : ℤ) :
    ∃ r : ℕ, r.Prime ∧ 5 ≤ r ∧ ((r : ℤ) ∣ 6 * (-(w + 1)) - 1 ∨ (r : ℤ) ∣ 6 * (-w) - 1) := by
  by_cases hw : w = 0
  · subst hw
    exact ⟨7, by norm_num, by norm_num, Or.inl (by norm_num)⟩
  · obtain ⟨r, hr, h5, hd⟩ := centre_even hw
    exact ⟨r, hr, h5, Or.inr hd⟩

theorem carry_num {u k : ℤ} (hu : u = 1 - 6 * k) (j : ℤ) : 6 * (k + u * j) - 1 = u * (6 * j - 1) := by
  subst hu; ring

theorem carry_mirror {u k s s' : ℤ} (hu : u = 1 - 6 * k) (hs : s' = u * s - 2 * k) (j : ℤ) :
    k + u * (-j - s) = -(k + u * j) - s' ∧ 3 * s' + 1 = u * (3 * s + 1) := by
  subst hu; subst hs; constructor <;> ring

theorem carry_comp {u k v l : ℤ} (hu : u = 1 - 6 * k) (hv : v = 1 - 6 * l) (j : ℤ) :
    l + v * (k + u * j) = (l + v * k) + (v * u) * j ∧ v * u = 1 - 6 * (l + v * k) ∧ l + v * k = k + u * l := by
  subst hu; subst hv; refine ⟨by ring, by ring, by ring⟩

theorem aligned_carry {c p : ℕ} {u x t : ℤ} (hp : p.Prime) (hpc : c < p) (hu : u.natAbs = p) :
    (openc c (u * x).natAbs ∧ openc c (-(u * x) - 2 * (u * t)).natAbs) ↔
      (openc c x.natAbs ∧ openc c (-x - 2 * t).natAbs) := by
  have e : -(u * x) - 2 * (u * t) = u * (-x - 2 * t) := by ring
  rw [e, Int.natAbs_mul, Int.natAbs_mul, hu, openc_carry hp hpc, openc_carry hp hpc]

theorem comb_is_carry {p : ℕ} {u k j : ℤ} (hp : p.Prime) (h5 : 5 ≤ p) (hu : u.natAbs = p)
    (hk : u = 1 - 6 * k) (hj : (p : ℤ) ∣ 6 * j - 1) : ∃ m, j = k + u * m := by
  have hpu : (p : ℤ) ∣ u := Int.natCast_dvd.mpr (by simp [hu])
  have e : 6 * (j - k) = (6 * j - 1) + u := by rw [hk]; ring
  have h6 : (p : ℤ) ∣ 6 * (j - k) := by rw [e]; exact dvd_add hj hpu
  have h1 : (p : ℤ) ∣ j - k := (six_mul_iff hp h5 _).mp h6
  have h2 : u ∣ j - k := by rw [← Int.natAbs_dvd, hu]; exact h1
  obtain ⟨m, hm⟩ := h2
  exact ⟨m, by linarith⟩

theorem ladder_top {c p : ℕ} {x t : ℤ} (hp : p.Prime) (h5 : 5 ≤ p) (hpc : p ≤ c)
    (ht : ∀ r : ℕ, r.Prime → 5 ≤ r → r ≤ c → r ≠ p → (r : ℤ) ∣ t) (hx : openc c x.natAbs) :
    openc c (-x - 2 * t).natAbs ↔ ¬ (p : ℤ) ∣ x + 2 * t := by
  have e : -x - 2 * t = -(x + 2 * t) := by ring
  constructor
  · intro h hd
    exact h p hp h5 hpc (Int.natCast_dvd.mp (by rw [e]; exact (dvd_neg).mpr hd))
  · intro hnd r hr h5r hrc hd
    have hd' : (r : ℤ) ∣ -x - 2 * t := Int.natCast_dvd.mpr hd
    by_cases hrp : r = p
    · subst hrp
      exact hnd (by rw [e] at hd'; exact (dvd_neg).mp hd')
    · apply hx r hr h5r hrc
      apply Int.natCast_dvd.mp
      have e2 : x = -(-x - 2 * t) - 2 * t := by ring
      rw [e2]
      exact dvd_sub ((dvd_neg).mpr hd') (dvd_mul_of_dvd_right (ht r hr h5r hrc hrp) 2)

end LineS
