import LineSK69Basin

/-!
# Line S, K70: the edge condition prime by prime over r

A twin gear `q = 6n' + ε` (prime, `q ≥ 5`), torus order `N = q - ε`. For a divisor `d` of `N`, `inImage q ε d X`:
`X ≡ D_d(y) (mod q)` for some `y` in the `ε`-half.

* `trace_eq`: `u + 1/u = v + 1/v` gives `u = v` or `u = 1/v`.
* `torus_trace_int`: the trace `s + 1/s` of an element of the torus of order `N` lies in `ZMod q`.
* `power_image`: for every divisor `d` of `N`: `inImage q ε d X` iff the root `u` of `X` is a `d`-th power in the
  torus, `u^(N/d) = 1`. The Dickson tooth law (K69) is the case `d = r`.
* `pow_split`: for coprime `c1, c2`, `u^A = 1` iff `u^(A c2) = 1` and `u^(A c1) = 1`.
* `image_split`, `basin_split`: for coprime `c1, c2` with `c1 c2 ∣ N`, the `c1 c2`-image is the intersection of the
  `c1`-image and the `c2`-image; the basin of the gear with `r = c1 c2` is the intersection. Iterated, the edge
  condition is one condition per prime power exactly dividing `r`.
* `two_step`: `X` is a `2c`-image iff `X + 2 ≡ z^2` for some `c`-image `z`: the 2-part is a chain of square roots of
  `R = X + 2`.
* `four_two_square`: for `4 ∣ n'` the number `2` is a square mod `q`; the right-neighbor block of K69 `square_block`
  does not apply to these gears.
-/

namespace LineS

/-- `X` is a `d`-image of the `ε`-half modulo `q`. -/
def inImage (q : ℕ) (ε : ℤ) (d : ℕ) (X : ℤ) : Prop := ∃ y : ℤ, halfIn q ε y ∧ (q : ℤ) ∣ lucV y d - X

theorem trace_eq {F : Type*} [Field F] {u v : F} (hu : u ≠ 0) (hv : v ≠ 0) (h : u + u⁻¹ = v + v⁻¹) :
    u = v ∨ u = v⁻¹ := by
  have e : (u - v) * (u - v⁻¹) = u * ((u + u⁻¹) - (v + v⁻¹)) := by field_simp; ring
  rw [h, sub_self, mul_zero] at e
  rcases mul_eq_zero.mp e with e | e
  · left; exact sub_eq_zero.mp e
  · right; exact sub_eq_zero.mp e

theorem torus_trace_int (q : ℕ) [Fact q.Prime] {ε : ℤ} (hε : ε = 1 ∨ ε = -1) (N : ℕ) (hN : (N : ℤ) = q - ε)
    (s : AlgebraicClosure (ZMod q)) (hsN : s ^ N = 1) :
    ∃ y : ℤ, s + s⁻¹ = (y : AlgebraicClosure (ZMod q)) := by
  have hsq : s ^ q = s ∨ s ^ q = s⁻¹ := by
    rcases hε with rfl | rfl
    · left
      have e : s ^ q = s ^ N * s := by rw [← pow_succ]; congr 1; omega
      rw [e, hsN, one_mul]
    · right
      have e : s ^ N = s ^ q * s := by rw [← pow_succ]; congr 1; omega
      rw [hsN] at e
      exact eq_inv_of_mul_eq_one_left e.symm
  have hfrob : (s + s⁻¹) ^ q = s + s⁻¹ := by
    rw [add_pow_char, inv_pow]
    rcases hsq with e | e
    · rw [e]
    · rw [e, inv_inv, add_comm]
  obtain ⟨c, hc⟩ := frob_fixed q (s + s⁻¹) hfrob
  exact ⟨c.val, by rw [Int.cast_natCast, ← map_natCast (algebraMap (ZMod q) (AlgebraicClosure (ZMod q))),
    ZMod.natCast_zmod_val, hc]⟩

theorem power_image (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) {ε : ℤ} (hε : ε = 1 ∨ ε = -1) (N : ℕ)
    (hN : (N : ℤ) = q - ε) (hN2 : 2 ∣ N) (d : ℕ) (hd : d ∣ N) (hd0 : 0 < d) (X : ℤ)
    (u : AlgebraicClosure (ZMod q)) (hu : u ≠ 0) (hX : u + u⁻¹ = (X : AlgebraicClosure (ZMod q))) :
    inImage q ε d X ↔ u ^ (N / d) = 1 := by
  obtain ⟨m, hm⟩ := hd
  have hmd : N / d = m := by rw [hm, Nat.mul_div_cancel_left m hd0]
  rw [hmd]
  constructor
  · rintro ⟨y, hy, hdv⟩
    obtain ⟨s, hs, hsy⟩ := root_exists q h5 y
    have hsN := (half_torus q h5 hε N hN hN2 y s hs hsy).mp hy
    have hX' : s ^ d + (s ^ d)⁻¹ = (X : AlgebraicClosure (ZMod q)) := by
      have := (closure_cast_zero q _).mpr hdv
      push_cast at this
      rw [lucV_field y s hs hsy d, inv_pow] at this
      linear_combination this
    have hsd : (s ^ d) ^ m = 1 := by rw [← pow_mul, ← hm, hsN]
    rcases trace_eq hu (pow_ne_zero d hs) (hX.trans hX'.symm) with e | e
    · rw [e, hsd]
    · rw [e, inv_pow, hsd, inv_one]
  · intro hum
    obtain ⟨s, hsr⟩ := IsAlgClosed.exists_pow_nat_eq u hd0
    have hs : s ≠ 0 := by
      rintro rfl; rw [zero_pow hd0.ne'] at hsr; exact hu hsr.symm
    have hsN : s ^ N = 1 := by rw [hm, pow_mul, hsr, hum]
    obtain ⟨y, hy⟩ := torus_trace_int q hε N hN s hsN
    refine ⟨y, (half_torus q h5 hε N hN hN2 y s hs hy).mpr hsN, ?_⟩
    rw [← closure_cast_zero q]
    push_cast
    rw [lucV_field y s hs hy d, inv_pow, hsr, hX, sub_self]

theorem pow_split {G : Type*} [Monoid G] (u : G) (A c1 c2 : ℕ) (hc : Nat.Coprime c1 c2) :
    u ^ A = 1 ↔ u ^ (A * c2) = 1 ∧ u ^ (A * c1) = 1 := by
  constructor
  · intro h
    exact ⟨by rw [pow_mul, h, one_pow], by rw [pow_mul, h, one_pow]⟩
  · rintro ⟨h2, h1⟩
    rw [← orderOf_dvd_iff_pow_eq_one] at h1 h2 ⊢
    have := Nat.dvd_gcd h2 h1
    rwa [Nat.gcd_mul_left, Nat.Coprime.gcd_eq_one hc.symm, mul_one] at this

theorem image_split (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) {ε : ℤ} (hε : ε = 1 ∨ ε = -1) (N : ℕ)
    (hN : (N : ℤ) = q - ε) (hN2 : 2 ∣ N) (c1 c2 : ℕ) (hc : Nat.Coprime c1 c2) (hd : c1 * c2 ∣ N)
    (h1 : 0 < c1) (h2 : 0 < c2) (X : ℤ) :
    inImage q ε (c1 * c2) X ↔ inImage q ε c1 X ∧ inImage q ε c2 X := by
  obtain ⟨u, hu, hXu⟩ := root_exists q h5 X
  obtain ⟨m, hm⟩ := hd
  rw [power_image q h5 hε N hN hN2 (c1 * c2) ⟨m, hm⟩ (Nat.mul_pos h1 h2) X u hu hXu,
    power_image q h5 hε N hN hN2 c1 ⟨c2 * m, by rw [hm]; ring⟩ h1 X u hu hXu,
    power_image q h5 hε N hN hN2 c2 ⟨c1 * m, by rw [hm]; ring⟩ h2 X u hu hXu]
  have e0 : N / (c1 * c2) = m := by rw [hm, Nat.mul_div_cancel_left m (Nat.mul_pos h1 h2)]
  have e1 : N / c1 = m * c2 := by
    rw [hm, show c1 * c2 * m = c1 * (m * c2) by ring, Nat.mul_div_cancel_left _ h1]
  have e2 : N / c2 = m * c1 := by
    rw [hm, show c1 * c2 * m = c2 * (m * c1) by ring, Nat.mul_div_cancel_left _ h2]
  rw [e0, e1, e2]
  exact pow_split u m c1 c2 hc

theorem basin_split (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) {n' ε : ℤ} (hε : ε = 1 ∨ ε = -1)
    (hq : (q : ℤ) = 6 * n' + ε) (a c1 c2 : ℕ) (hn : n' = 3 ^ a * ((c1 * c2 : ℕ) : ℤ))
    (hr : ¬ (3 : ℤ) ∣ ((c1 * c2 : ℕ) : ℤ)) (hc : Nat.Coprime c1 c2) (h1 : 0 < c1) (h2 : 0 < c2) (X : ℤ) :
    ((∃ k, (q : ℤ) ∣ Tc^[k] X - 1 ∨ (q : ℤ) ∣ Tc^[k] X + 1) ∨ (q : ℤ) ∣ X ^ 2 - 4) ↔
      inImage q ε c1 X ∧ inImage q ε c2 X := by
  obtain ⟨hNq, hN2, hNM⟩ := gear_torus hq a (c1 * c2) hn
  rw [dickson_teeth q h5 hε hq a (c1 * c2) hn hr X]
  exact image_split q h5 hε _ hNq hN2 c1 c2 hc ⟨2 * 3 ^ (a + 1), hNM⟩ h1 h2 X

theorem two_step (q : ℕ) (ε : ℤ) (c : ℕ) (X : ℤ) :
    inImage q ε (2 * c) X ↔ ∃ z : ℤ, (q : ℤ) ∣ z ^ 2 - (X + 2) ∧ inImage q ε c z := by
  have e : ∀ y : ℤ, lucV y (2 * c) = lucV y c ^ 2 - 2 := fun y => by rw [← lucV_comp, lucV_sq]
  constructor
  · rintro ⟨y, hy, hd⟩
    refine ⟨lucV y c, ?_, y, hy, by simp⟩
    rw [e] at hd
    rw [show lucV y c ^ 2 - (X + 2) = lucV y c ^ 2 - 2 - X by ring]
    exact hd
  · rintro ⟨z, hz, y, hy, hd⟩
    refine ⟨y, hy, ?_⟩
    rw [e, show lucV y c ^ 2 - 2 - X = (lucV y c - z) * (lucV y c + z) + (z ^ 2 - (X + 2)) by ring]
    exact dvd_add (dvd_mul_of_dvd_left hd _) hz

theorem four_two_square (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) {n' ε : ℤ} (hε : ε = 1 ∨ ε = -1)
    (hq : (q : ℤ) = 6 * n' + ε) (h4 : (4 : ℤ) ∣ n') : IsSquare (2 : ZMod q) := by
  rw [ZMod.exists_sq_eq_two_iff (by omega)]
  obtain ⟨t, ht⟩ := h4
  rcases hε with rfl | rfl <;> omega

end LineS
