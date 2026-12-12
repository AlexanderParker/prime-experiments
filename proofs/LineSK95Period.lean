import LineSK94Carry

/-!
# Line S, K95: the ray, the period of a gear on it, and what passes from position to position

The ray of `w` is the list of centers `M_j = 6 * 3^j * w`. A gear `q` (prime, `q ≥ 5`) strikes position `j` when
`q ∣ M_j^2 - 1`. Its period `P` is the least `P ≥ 1` with `q ∣ 9^P - 1` (`isPeriod`).

* R1. `dist_square`, `dist_law`, `dist_back`: `(3^d M)^2 - 1 = 9^d (M^2 - 1) + (9^d - 1)`, so two positions at distance
  `d` share only primes of `9^d - 1`. `period_dvd`: `q ∣ 9^d - 1` iff `P ∣ d`. `strike_class`: once `q` strikes position
  `i`, it strikes `j` iff `P ∣ j - i`; the positions a gear strikes are none or one class modulo `P`.
* R2. `meets`: the gear strikes some position. `meets_pm`, `meets_neg`, `meets_mod`, `meets_three`: the classes of `w`
  met are closed under `w -> 3w`, `w -> -w` and depend on `w` mod `q`. `orbit_roots`: the residues `x` with
  `x^(2P) = 1` are exactly `+-3^j`, `j < P`, and there are `2P` of them. `meets_iff_orbit`, `meets_iff_pow`: the gear
  meets the ray of `w` iff `6w = +-3^j` mod `q`, iff `q ∣ (6w)^(2P) - 1`. `meets_every_iff`: the gear meets every ray
  whose `w` it does not divide iff `2P = q - 1`.
* R3. `first_lt_period`, `first_iff`: a gear striking position `j` strikes no earlier position iff `j < P`.
  `recur_iff`: it strikes an earlier position iff `q ∣ 9^d - 1` for some `1 <= d <= j`, a condition on `q` and `j`
  alone. `period_le_half`: `P <= (q - 1)/2`, so every gear `q <= 2j + 2` is recurring at `j`. `member_first`, `member_period`: a prime
  member of position `i` strikes no earlier position, so its period exceeds `i`.
* R4. `fermat_half`, `period_half`: `P ∣ (q - 1)/2`. `period_three`, `period_minus`, `period_deep`: a power of 3
  dividing `P` divides `q - 1`; on the `-` side `3 ∤ P`; `3^(k+1) ∣ P` makes `q` deep at `k`. `cube_test`,
  `three_part`, `period_cube`: with `3^a` the exact power of 3 in `q - 1` (`a ≥ 1`), `3^a ∣ P` iff
  `q ∤ 3^((q-1)/3) - 1`. `cube_root_one`: if 3 is a cube mod `q` then `q ∣ 3^((q-1)/3) - 1`. `period_free`: 19 and 73
  have depth 1 on the `+` side and periods 9 and 6. `tdr_sq`, `row_three`: `9^k (T^k(X)^2 - 4) = (X^2 - 4) tdr(k, X)^2`,
  so at a row of a tower `(X^2 - 4) tdr(k, X)^2 = -3 * 9^k` mod `q`.
* R5. `class_free`, `cleared_coprime`, `cleared_window`, `cleared_exists`: for every bound `B` a ray met by no gear of
  period `<= B`, and on it any `B + 1` consecutive positions have pairwise coprime `M_j^2 - 1`.
* Twin positions. `member_strikes`, `twin_blocks`: a prime member of position `i` strikes position `i + t P` for its
  period `P`, and that position is not a twin center. `window_member`: at a position inside the floor square a gear
  deep at that level dividing a member is the member itself.
-/

namespace LineS

/-- `P` is the period of the gear `q` on a ray: the least `P ≥ 1` with `q ∣ 9^P - 1`. -/
def isPeriod (q : ℕ) (P : ℕ) : Prop :=
  0 < P ∧ (q : ℤ) ∣ 9 ^ P - 1 ∧ ∀ P' : ℕ, 0 < P' → (q : ℤ) ∣ 9 ^ P' - 1 → P ≤ P'

/-- The gear `q` meets the ray of `w`: it strikes some position `6 * 3^j * w`. -/
def meets (q : ℕ) (w : ℤ) : Prop := ∃ j : ℕ, (q : ℤ) ∣ (6 * 3 ^ j * w) ^ 2 - 1

theorem nine_pow (j : ℕ) : (9 : ℤ) ^ j = (3 ^ j) ^ 2 := by
  rw [← pow_mul, mul_comm, pow_mul]; norm_num

theorem pos_sq (w : ℤ) (j : ℕ) : (6 * 3 ^ j * w) ^ 2 = (6 * w) ^ 2 * 9 ^ j := by
  rw [nine_pow]; ring

theorem ray_shift (w : ℤ) (i d : ℕ) : 6 * 3 ^ (i + d) * w = 3 ^ d * (6 * 3 ^ i * w) := by
  rw [pow_add]; ring

theorem dist_square (M : ℤ) (d : ℕ) : (3 ^ d * M) ^ 2 - 1 = 9 ^ d * (M ^ 2 - 1) + (9 ^ d - 1) := by
  rw [nine_pow]; ring

theorem dist_law {q M : ℤ} (d : ℕ) (h1 : q ∣ M ^ 2 - 1) :
    q ∣ (3 ^ d * M) ^ 2 - 1 ↔ q ∣ 9 ^ d - 1 := by
  have h9 : q ∣ 9 ^ d * (M ^ 2 - 1) := dvd_mul_of_dvd_right h1 _
  rw [dist_square]
  constructor
  · intro h
    have := dvd_sub h h9
    rwa [show 9 ^ d * (M ^ 2 - 1) + (9 ^ d - 1) - 9 ^ d * (M ^ 2 - 1) = 9 ^ d - 1 by ring] at this
  · intro h
    exact dvd_add h9 h

theorem dist_back {q M : ℤ} (d : ℕ) (h3 : IsCoprime q 3) (h : q ∣ 9 ^ d - 1) :
    q ∣ (3 ^ d * M) ^ 2 - 1 ↔ q ∣ M ^ 2 - 1 := by
  constructor
  · intro h1
    have h2 : q ∣ 9 ^ d * (M ^ 2 - 1) := by
      have := dvd_sub h1 h
      rwa [dist_square, show 9 ^ d * (M ^ 2 - 1) + (9 ^ d - 1) - (9 ^ d - 1) = 9 ^ d * (M ^ 2 - 1) by ring]
        at this
    have h9 : IsCoprime q (9 ^ d) := by
      have h33 : IsCoprime q (3 * 3) := h3.mul_right h3
      have h9' : IsCoprime q 9 := by norm_num at h33; exact h33
      exact h9'.pow_right
    exact h9.dvd_of_dvd_mul_left h2
  · intro h1
    exact (dist_law d h1).mpr h

theorem cop_three {q : ℕ} (hq : q.Prime) (h5 : 5 ≤ q) : IsCoprime (q : ℤ) 3 := by
  have h := Nat.isCoprime_iff_coprime.mpr ((Nat.coprime_primes hq Nat.prime_three).mpr (by omega))
  exact_mod_cast h

theorem gear_not_six {q : ℕ} (hq : q.Prime) (h5 : 5 ≤ q) : ¬ (q : ℤ) ∣ 6 := by
  intro h
  have h' : (q : ℤ) ≤ 6 := Int.le_of_dvd (by norm_num) h
  have h6 : q ≤ 6 := by exact_mod_cast h'
  interval_cases q
  · omega
  · exact absurd hq (by norm_num)

theorem period_dvd {q P : ℕ} (hP : isPeriod q P) (d : ℕ) : (q : ℤ) ∣ 9 ^ d - 1 ↔ P ∣ d := by
  obtain ⟨hP0, hq, hmin⟩ := hP
  have key : ∀ m : ℕ, (q : ℤ) ∣ 9 ^ (P * m) - 1 := by
    intro m
    have h2 := sub_dvd_pow_sub_pow ((9 : ℤ) ^ P) 1 m
    rw [one_pow, ← pow_mul] at h2
    exact hq.trans h2
  constructor
  · intro h
    have e : (9 : ℤ) ^ d - 1 = 9 ^ (d % P) * (9 ^ (P * (d / P)) - 1) + (9 ^ (d % P) - 1) := by
      conv_lhs => rw [← Nat.mod_add_div d P]
      rw [pow_add]; ring
    have hr : (q : ℤ) ∣ 9 ^ (d % P) - 1 := by
      have := dvd_sub h (dvd_mul_of_dvd_right (key (d / P)) ((9 : ℤ) ^ (d % P)))
      rwa [e, show (9 : ℤ) ^ (d % P) * (9 ^ (P * (d / P)) - 1) + (9 ^ (d % P) - 1) -
        9 ^ (d % P) * (9 ^ (P * (d / P)) - 1) = 9 ^ (d % P) - 1 by ring] at this
    by_contra hnd
    have hpos : 0 < d % P := Nat.pos_of_ne_zero (fun h0 => hnd (Nat.dvd_of_mod_eq_zero h0))
    have h1 := hmin _ hpos hr
    have h2 := Nat.mod_lt d hP0
    omega
  · rintro ⟨m, rfl⟩
    exact key m

theorem fermat_half {q : ℕ} (hq : q.Prime) (h5 : 5 ≤ q) : (q : ℤ) ∣ 9 ^ ((q - 1) / 2) - 1 := by
  have hc : IsCoprime (3 : ℤ) (q : ℤ) := (cop_three hq h5).symm
  have hf := Int.prime_dvd_pow_sub_one hq hc
  have hodd : q % 2 = 1 := hq.eq_two_or_odd.resolve_left (by omega)
  have e : (9 : ℤ) ^ ((q - 1) / 2) = 3 ^ (q - 1) := by
    rw [show (9 : ℤ) = 3 ^ 2 by norm_num, ← pow_mul]
    congr 1
    omega
  rw [e]; exact hf

theorem period_of_prime {q : ℕ} (hq : q.Prime) (h5 : 5 ≤ q) : ∃ P, isPeriod q P := by
  classical
  have hex : ∃ P : ℕ, 0 < P ∧ (q : ℤ) ∣ 9 ^ P - 1 := ⟨(q - 1) / 2, by omega, fermat_half hq h5⟩
  exact ⟨Nat.find hex, (Nat.find_spec hex).1, (Nat.find_spec hex).2,
    fun P' h0 h => Nat.find_min' hex ⟨h0, h⟩⟩

theorem period_half {q P : ℕ} (hq : q.Prime) (h5 : 5 ≤ q) (hP : isPeriod q P) : P ∣ (q - 1) / 2 :=
  (period_dvd hP _).mp (fermat_half hq h5)

theorem period_sub_one {q P : ℕ} (hq : q.Prime) (h5 : 5 ≤ q) (hP : isPeriod q P) : P ∣ q - 1 := by
  have hodd : q % 2 = 1 := hq.eq_two_or_odd.resolve_left (by omega)
  exact (period_half hq h5 hP).trans (Nat.div_dvd_of_dvd ⟨(q - 1) / 2, by omega⟩)

/-! ## R1: the distance law on a ray -/

theorem strike_class {q P : ℕ} (hq : q.Prime) (h5 : 5 ≤ q) (hP : isPeriod q P) {w : ℤ} {i : ℕ}
    (hi : (q : ℤ) ∣ (6 * 3 ^ i * w) ^ 2 - 1) (j : ℕ) :
    (q : ℤ) ∣ (6 * 3 ^ j * w) ^ 2 - 1 ↔ (P : ℤ) ∣ (j : ℤ) - i := by
  rcases le_total i j with hij | hij
  · obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hij
    rw [ray_shift, dist_law d hi, period_dvd hP]
    push_cast
    rw [show (i : ℤ) + d - i = d by ring, Int.natCast_dvd_natCast]
  · obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hij
    rw [ray_shift] at hi
    have hc := cop_three hq h5
    constructor
    · intro hj
      have h9 := (dist_law d hj).mp hi
      rw [period_dvd hP] at h9
      push_cast
      rw [show (j : ℤ) - (j + d) = -d by ring, dvd_neg, Int.natCast_dvd_natCast]
      exact h9
    · intro hd
      push_cast at hd
      rw [show (j : ℤ) - (j + d) = -d by ring, dvd_neg, Int.natCast_dvd_natCast] at hd
      exact (dist_back d hc ((period_dvd hP d).mpr hd)).mp hi

/-! ## R3: first appearances -/

theorem first_lt_period {q P : ℕ} (hq : q.Prime) (h5 : 5 ≤ q) (hP : isPeriod q P) {w : ℤ} {j : ℕ}
    (hj : (q : ℤ) ∣ (6 * 3 ^ j * w) ^ 2 - 1)
    (hfirst : ∀ i < j, ¬ (q : ℤ) ∣ (6 * 3 ^ i * w) ^ 2 - 1) : j < P := by
  by_contra h
  have hP0 := hP.1
  apply hfirst (j - P) (by omega)
  rw [strike_class hq h5 hP hj]
  exact ⟨-1, by push_cast [Nat.cast_sub (show P ≤ j by omega)]; ring⟩

theorem first_iff {q P : ℕ} (hq : q.Prime) (h5 : 5 ≤ q) (hP : isPeriod q P) {w : ℤ} {j : ℕ}
    (hj : (q : ℤ) ∣ (6 * 3 ^ j * w) ^ 2 - 1) :
    (∀ i < j, ¬ (q : ℤ) ∣ (6 * 3 ^ i * w) ^ 2 - 1) ↔ j < P := by
  constructor
  · exact first_lt_period hq h5 hP hj
  · intro hjP i hij hi
    have h := (strike_class hq h5 hP hi j).mp hj
    rw [show (j : ℤ) - i = ((j - i : ℕ) : ℤ) by push_cast [Nat.cast_sub hij.le]; ring,
      Int.natCast_dvd_natCast] at h
    have := Nat.le_of_dvd (by omega) h
    omega

theorem recur_iff {q : ℕ} (hq : q.Prime) (h5 : 5 ≤ q) {w : ℤ} {j : ℕ}
    (hj : (q : ℤ) ∣ (6 * 3 ^ j * w) ^ 2 - 1) :
    (∃ i < j, (q : ℤ) ∣ (6 * 3 ^ i * w) ^ 2 - 1) ↔ ∃ d : ℕ, 1 ≤ d ∧ d ≤ j ∧ (q : ℤ) ∣ 9 ^ d - 1 := by
  constructor
  · rintro ⟨i, hij, hi⟩
    refine ⟨j - i, by omega, by omega, ?_⟩
    rw [show j = i + (j - i) by omega, ray_shift] at hj
    exact (dist_law (j - i) hi).mp hj
  · rintro ⟨d, hd1, hdj, hd⟩
    refine ⟨j - d, by omega, ?_⟩
    rw [show j = (j - d) + d by omega, ray_shift] at hj
    exact (dist_back d (cop_three hq h5) hd).mp hj

theorem period_le_half {q P : ℕ} (hq : q.Prime) (h5 : 5 ≤ q) (hP : isPeriod q P) : P ≤ (q - 1) / 2 :=
  Nat.le_of_dvd (by omega) (period_half hq h5 hP)

/-! ## R2: which rays a gear meets -/

theorem meets_pm {q : ℕ} (hq : q.Prime) (w : ℤ) :
    meets q w ↔ ∃ j : ℕ, (q : ℤ) ∣ 6 * 3 ^ j * w - 1 ∨ (q : ℤ) ∣ 6 * 3 ^ j * w + 1 := by
  have pp : Prime (q : ℤ) := Nat.prime_iff_prime_int.mp hq
  unfold meets
  constructor
  · rintro ⟨j, hj⟩
    refine ⟨j, pp.dvd_or_dvd ?_⟩
    rw [show (6 * 3 ^ j * w - 1) * (6 * 3 ^ j * w + 1) = (6 * 3 ^ j * w) ^ 2 - 1 by ring]
    exact hj
  · rintro ⟨j, hj⟩
    refine ⟨j, ?_⟩
    rw [show (6 * 3 ^ j * w) ^ 2 - 1 = (6 * 3 ^ j * w - 1) * (6 * 3 ^ j * w + 1) by ring]
    rcases hj with h | h
    · exact dvd_mul_of_dvd_left h _
    · exact dvd_mul_of_dvd_right h _

theorem meets_neg (q : ℕ) (w : ℤ) : meets q (-w) ↔ meets q w := by
  unfold meets
  simp only [mul_neg, neg_sq]

theorem meets_mod {q : ℕ} {w w' : ℤ} (h : (q : ℤ) ∣ w - w') : meets q w ↔ meets q w' := by
  have key : ∀ j : ℕ, (6 * 3 ^ j * w) ^ 2 - 1 =
      ((6 * 3 ^ j * w') ^ 2 - 1) + (w - w') * (36 * (3 ^ j) ^ 2 * (w + w')) := fun j => by ring
  unfold meets
  constructor
  · rintro ⟨j, hj⟩
    refine ⟨j, ?_⟩
    have := dvd_sub hj (dvd_mul_of_dvd_left h (36 * (3 ^ j) ^ 2 * (w + w')))
    rwa [key j, show ∀ a b : ℤ, a + b - b = a from fun a b => by ring] at this
  · rintro ⟨j, hj⟩
    exact ⟨j, by rw [key j]; exact dvd_add hj (dvd_mul_of_dvd_left h _)⟩

theorem meets_three {q : ℕ} (hq : q.Prime) (h5 : 5 ≤ q) (w : ℤ) : meets q (3 * w) ↔ meets q w := by
  obtain ⟨P, hP⟩ := period_of_prime hq h5
  have hP0 := hP.1
  constructor
  · rintro ⟨j, hj⟩
    exact ⟨j + 1, by rw [show 6 * 3 ^ (j + 1) * w = 6 * 3 ^ j * (3 * w) by ring]; exact hj⟩
  · rintro ⟨j, hj⟩
    have h2 := (strike_class hq h5 hP hj (j + P)).mpr ⟨1, by push_cast; ring⟩
    refine ⟨j + P - 1, ?_⟩
    have e : j + P = (j + P - 1) + 1 := by omega
    rw [e, show 6 * 3 ^ (j + P - 1 + 1) * w = 6 * 3 ^ (j + P - 1) * (3 * w) by ring] at h2
    exact h2

theorem meets_pow {q P : ℕ} (hP : isPeriod q P) {w : ℤ} (h : meets q w) :
    (q : ℤ) ∣ (6 * w) ^ (2 * P) - 1 := by
  obtain ⟨j, hj⟩ := h
  rw [pos_sq] at hj
  have h1 : (q : ℤ) ∣ ((6 * w) ^ 2 * 9 ^ j) ^ P - 1 := by
    have := sub_dvd_pow_sub_pow ((6 * w) ^ 2 * 9 ^ j) 1 P
    rw [one_pow] at this
    exact hj.trans this
  have h2 : (q : ℤ) ∣ 9 ^ (P * j) - 1 := (period_dvd hP _).mpr (dvd_mul_right P j)
  have e1 : ((6 * w) ^ 2 * 9 ^ j) ^ P = (6 * w) ^ (2 * P) * 9 ^ (P * j) := by
    rw [mul_pow, ← pow_mul, ← pow_mul, mul_comm j P]
  have e : (6 * w) ^ (2 * P) - 1 =
      (((6 * w) ^ 2 * 9 ^ j) ^ P - 1) - (6 * w) ^ (2 * P) * (9 ^ (P * j) - 1) := by
    rw [e1]; ring
  rw [e]
  exact dvd_sub h1 (dvd_mul_of_dvd_right h2 _)

theorem zmod_nine {q : ℕ} (d : ℕ) : (9 : ZMod q) ^ d = 1 ↔ (q : ℤ) ∣ 9 ^ d - 1 := by
  rw [← ZMod.intCast_zmod_eq_zero_iff_dvd]
  push_cast
  exact sub_eq_zero.symm

theorem zmod_ne {q : ℕ} {n : ℤ} (h : ¬ (q : ℤ) ∣ n) : (n : ZMod q) ≠ 0 := by
  rwa [Ne, ZMod.intCast_zmod_eq_zero_iff_dvd]

/-- The residues `x` mod `q` with `x^(2P) = 1` are exactly `+-3^j` with `j < P`, and there are `2P` of them. -/
theorem orbit_roots {q P : ℕ} [Fact q.Prime] (h5 : 5 ≤ q) (hP : isPeriod q P) :
    (Polynomial.nthRootsFinset (2 * P) (1 : ZMod q)).card = 2 * P ∧
      ∀ x : ZMod q, x ^ (2 * P) = 1 → ∃ j < P, x = 3 ^ j ∨ x = -3 ^ j := by
  classical
  have hP0 := hP.1
  have h9P : (9 : ZMod q) ^ P = 1 := (zmod_nine P).mpr hP.2.1
  have h3 : (3 : ZMod q) ≠ 0 := by
    have := zmod_ne (q := q) (n := 3) (fun h => by
      have := Int.le_of_dvd (by norm_num) h
      omega)
    exact_mod_cast this
  have h2 : (2 : ZMod q) ≠ 0 := by
    have := zmod_ne (q := q) (n := 2) (fun h => by
      have := Int.le_of_dvd (by norm_num) h
      omega)
    exact_mod_cast this
  have h9 : (9 : ZMod q) = 3 ^ 2 := by norm_num
  have h32 : (3 : ZMod q) ^ (2 * P) = 1 := by rw [pow_mul, ← h9, h9P]
  have inj9 : ∀ i j : ℕ, i ≤ j → j < P → (9 : ZMod q) ^ i = 9 ^ j → i = j := by
    intro i j hij hj h
    have h9ne : (9 : ZMod q) ^ i ≠ 0 := pow_ne_zero _ (by rw [h9]; exact pow_ne_zero _ h3)
    have e : (9 : ZMod q) ^ (j - i) = 1 := by
      have : (9 : ZMod q) ^ i * 9 ^ (j - i) = 9 ^ i * 1 := by
        rw [← pow_add, Nat.add_sub_cancel' hij, mul_one, h]
      exact mul_left_cancel₀ h9ne this
    have hd := (period_dvd hP (j - i)).mp ((zmod_nine (j - i)).mp e)
    by_contra hne
    have := Nat.le_of_dvd (by omega) hd
    omega
  have inj : ∀ i j : ℕ, i < P → j < P → (9 : ZMod q) ^ i = 9 ^ j → i = j := by
    intro i j hi hj h
    rcases le_total i j with hij | hij
    · exact inj9 i j hij hj h
    · exact (inj9 j i hij hi h.symm).symm
  have sq : ∀ i : ℕ, ((3 : ZMod q) ^ i) ^ 2 = 9 ^ i := by
    intro i
    rw [h9, ← pow_mul, ← pow_mul, mul_comm]
  set A : Finset (ZMod q) := (Finset.range P).image (fun j => (3 : ZMod q) ^ j) with hAdef
  set B : Finset (ZMod q) := (Finset.range P).image (fun j => -(3 : ZMod q) ^ j) with hBdef
  have hA : A.card = P := by
    rw [hAdef, Finset.card_image_of_injOn, Finset.card_range]
    intro i hi j hj h
    rw [Finset.mem_coe, Finset.mem_range] at hi hj
    simp only at h
    apply inj i j hi hj
    rw [← sq, ← sq, h]
  have hB : B.card = P := by
    rw [hBdef, Finset.card_image_of_injOn, Finset.card_range]
    intro i hi j hj h
    rw [Finset.mem_coe, Finset.mem_range] at hi hj
    simp only [neg_inj] at h
    apply inj i j hi hj
    rw [← sq, ← sq, h]
  have hAB : Disjoint A B := by
    rw [Finset.disjoint_left]
    intro y hyA hyB
    rw [hAdef, Finset.mem_image] at hyA
    rw [hBdef, Finset.mem_image] at hyB
    obtain ⟨i, hi, rfl⟩ := hyA
    obtain ⟨j, hj, hji⟩ := hyB
    have hsq : (9 : ZMod q) ^ j = 9 ^ i := by rw [← sq, ← sq, ← hji, neg_sq]
    have hij := inj j i (Finset.mem_range.mp hj) (Finset.mem_range.mp hi) hsq
    subst hij
    have h0 : (2 : ZMod q) * 3 ^ j = 0 := by linear_combination (-1 : ZMod q) * hji
    rcases mul_eq_zero.mp h0 with h0 | h0
    · exact h2 h0
    · exact pow_ne_zero _ h3 h0
  have hS : (A ∪ B).card = 2 * P := by rw [Finset.card_union_of_disjoint hAB, hA, hB]; ring
  have hsub : A ∪ B ⊆ Polynomial.nthRootsFinset (2 * P) (1 : ZMod q) := by
    intro y hy
    rw [Polynomial.mem_nthRootsFinset (by omega) (1 : ZMod q)]
    rcases Finset.mem_union.mp hy with h | h
    · rw [hAdef, Finset.mem_image] at h
      obtain ⟨j, -, rfl⟩ := h
      rw [← pow_mul, mul_comm, pow_mul, h32, one_pow]
    · rw [hBdef, Finset.mem_image] at h
      obtain ⟨j, -, rfl⟩ := h
      rw [Even.neg_pow (even_two_mul P), ← pow_mul, mul_comm, pow_mul, h32, one_pow]
  have hle : (Polynomial.nthRootsFinset (2 * P) (1 : ZMod q)).card ≤ 2 * P := by
    have h1 := Multiset.toFinset_card_le (Polynomial.nthRoots (2 * P) (1 : ZMod q))
    have h2 := Polynomial.card_nthRoots (2 * P) (1 : ZMod q)
    refine le_trans (le_of_eq ?_) (h1.trans h2)
    unfold Polynomial.nthRootsFinset
    congr
    exact Subsingleton.elim _ _
  have heq := Finset.eq_of_subset_of_card_le hsub (by rw [hS]; exact hle)
  refine ⟨by rw [← heq, hS], ?_⟩
  intro x hx
  have hxT : x ∈ Polynomial.nthRootsFinset (2 * P) (1 : ZMod q) := by
    rw [Polynomial.mem_nthRootsFinset (by omega) (1 : ZMod q)]; exact hx
  rw [← heq] at hxT
  rcases Finset.mem_union.mp hxT with h | h
  · rw [hAdef, Finset.mem_image] at h
    obtain ⟨j, hj, hjx⟩ := h
    exact ⟨j, Finset.mem_range.mp hj, Or.inl hjx.symm⟩
  · rw [hBdef, Finset.mem_image] at h
    obtain ⟨j, hj, hjx⟩ := h
    exact ⟨j, Finset.mem_range.mp hj, Or.inr hjx.symm⟩

theorem meets_iff_orbit {q P : ℕ} (hq : q.Prime) (h5 : 5 ≤ q) (hP : isPeriod q P) (w : ℤ) :
    meets q w ↔ ∃ j < P, (q : ℤ) ∣ 6 * w - 3 ^ j ∨ (q : ℤ) ∣ 6 * w + 3 ^ j := by
  have : Fact q.Prime := ⟨hq⟩
  constructor
  · intro h
    have hp := meets_pow hP h
    have hx : ((6 : ZMod q) * (w : ZMod q)) ^ (2 * P) = 1 := by
      have := (ZMod.intCast_zmod_eq_zero_iff_dvd _ q).mpr hp
      push_cast at this
      exact sub_eq_zero.mp this
    obtain ⟨j, hj, hj'⟩ := (orbit_roots h5 hP).2 _ hx
    refine ⟨j, hj, ?_⟩
    rcases hj' with e | e
    · left
      rw [← ZMod.intCast_zmod_eq_zero_iff_dvd]; push_cast; rw [e]; ring
    · right
      rw [← ZMod.intCast_zmod_eq_zero_iff_dvd]; push_cast; rw [e]; ring
  · rintro ⟨j, hj, h⟩
    have h9 : (q : ℤ) ∣ 3 ^ (2 * P) - 1 := by
      rw [show (3 : ℤ) ^ (2 * P) = 9 ^ P by rw [pow_mul]; norm_num]
      exact hP.2.1
    have e3 : (3 : ℤ) ^ (2 * P) = 3 ^ (2 * P - j) * 3 ^ j := by
      rw [← pow_add, Nat.sub_add_cancel (by omega)]
    rw [meets_pm hq]
    refine ⟨2 * P - j, ?_⟩
    rcases h with h | h
    · left
      have e : 6 * 3 ^ (2 * P - j) * w - 1 = 3 ^ (2 * P - j) * (6 * w - 3 ^ j) + (3 ^ (2 * P) - 1) := by
        rw [e3]; ring
      rw [e]; exact dvd_add (dvd_mul_of_dvd_right h _) h9
    · right
      have e : 6 * 3 ^ (2 * P - j) * w + 1 = 3 ^ (2 * P - j) * (6 * w + 3 ^ j) - (3 ^ (2 * P) - 1) := by
        rw [e3]; ring
      rw [e]; exact dvd_sub (dvd_mul_of_dvd_right h _) h9

theorem meets_iff_pow {q P : ℕ} (hq : q.Prime) (h5 : 5 ≤ q) (hP : isPeriod q P) (w : ℤ) :
    meets q w ↔ (q : ℤ) ∣ (6 * w) ^ (2 * P) - 1 := by
  have : Fact q.Prime := ⟨hq⟩
  constructor
  · exact meets_pow hP
  · intro hp
    have hx : ((6 : ZMod q) * (w : ZMod q)) ^ (2 * P) = 1 := by
      have := (ZMod.intCast_zmod_eq_zero_iff_dvd _ q).mpr hp
      push_cast at this
      exact sub_eq_zero.mp this
    obtain ⟨j, hj, hj'⟩ := (orbit_roots h5 hP).2 _ hx
    refine (meets_iff_orbit hq h5 hP w).mpr ⟨j, hj, ?_⟩
    rcases hj' with e | e
    · left
      rw [← ZMod.intCast_zmod_eq_zero_iff_dvd]; push_cast; rw [e]; ring
    · right
      rw [← ZMod.intCast_zmod_eq_zero_iff_dvd]; push_cast; rw [e]; ring

theorem meets_every_iff {q P : ℕ} (hq : q.Prime) (h5 : 5 ≤ q) (hP : isPeriod q P) :
    (∀ w : ℤ, ¬ (q : ℤ) ∣ w → meets q w) ↔ 2 * P = q - 1 := by
  have : Fact q.Prime := ⟨hq⟩
  classical
  have hP0 := hP.1
  have hPle : P ≤ (q - 1) / 2 := Nat.le_of_dvd (by omega) (period_half hq h5 hP)
  have pp : Prime (q : ℤ) := Nat.prime_iff_prime_int.mp hq
  constructor
  · intro h
    have h6 : (6 : ZMod q) ≠ 0 := by
      have := zmod_ne (gear_not_six hq h5)
      exact_mod_cast this
    have hall : ∀ y : ZMod q, y ≠ 0 → y ^ (2 * P) = 1 := by
      intro y hy
      have hw : ((((y * 6⁻¹).val : ℕ) : ℤ) : ZMod q) = y * 6⁻¹ := by
        rw [Int.cast_natCast, ZMod.natCast_zmod_val]
      have hnd : ¬ (q : ℤ) ∣ (((y * 6⁻¹).val : ℕ) : ℤ) := by
        rw [← ZMod.intCast_zmod_eq_zero_iff_dvd, hw]
        exact mul_ne_zero hy (inv_ne_zero h6)
      have hp := meets_pow hP (h _ hnd)
      have hz := (ZMod.intCast_zmod_eq_zero_iff_dvd _ q).mpr hp
      push_cast at hz
      rw [ZMod.natCast_zmod_val, mul_comm y, ← mul_assoc,
        mul_inv_cancel₀ h6, one_mul] at hz
      exact sub_eq_zero.mp hz
    have hsub : (Finset.univ.erase (0 : ZMod q)) ⊆ Polynomial.nthRootsFinset (2 * P) (1 : ZMod q) := by
      intro y hy
      rw [Polynomial.mem_nthRootsFinset (by omega) (1 : ZMod q)]
      exact hall y (Finset.ne_of_mem_erase hy)
    have hc := Finset.card_le_card hsub
    rw [(orbit_roots h5 hP).1, Finset.card_erase_of_mem (Finset.mem_univ _), Finset.card_univ,
      ZMod.card] at hc
    omega
  · intro h2 w hw
    rw [meets_iff_pow hq h5 hP, h2]
    have hnd : ¬ (q : ℤ) ∣ 6 * w := by
      intro hd
      rcases pp.dvd_or_dvd hd with h | h
      · exact gear_not_six hq h5 h
      · exact hw h
    exact Int.prime_dvd_pow_sub_one hq ((Prime.coprime_iff_not_dvd pp).mpr hnd).symm

/-! ## R4: period against depth -/

theorem period_three {q P a : ℕ} (hq : q.Prime) (h5 : 5 ≤ q) (hP : isPeriod q P) (h : 3 ^ a ∣ P) :
    3 ^ a ∣ q - 1 :=
  h.trans (period_sub_one hq h5 hP)

theorem period_minus {q P : ℕ} (hq : q.Prime) (h5 : 5 ≤ q) (hP : isPeriod q P) (h3 : q % 3 = 2) :
    ¬ 3 ∣ P := by
  intro h
  have := period_three hq h5 hP (a := 1) (by simpa using h)
  simp only [pow_one] at this
  omega

theorem period_deep {q P : ℕ} (hq : q.Prime) (h5 : 5 ≤ q) (hP : isPeriod q P) {k : ℕ}
    (h : 3 ^ (k + 1) ∣ P) : deep k (q : ℤ) := by
  have h1 := period_three hq h5 hP h
  unfold deep
  intro r hr hrq
  have hrq' : r ∣ q := Int.natCast_dvd_natCast.mp hrq
  have := (Nat.prime_dvd_prime_iff_eq hr hq).mp hrq'
  subst this
  refine ⟨h5, Or.inl ?_⟩
  have h2 := Int.natCast_dvd_natCast.mpr h1
  push_cast [Nat.cast_sub (by omega : 1 ≤ r)] at h2
  exact h2

theorem cube_test {q P : ℕ} (hq : q.Prime) (h5 : 5 ≤ q) (hP : isPeriod q P) (h3 : 3 ∣ q - 1) :
    P ∣ (q - 1) / 3 ↔ (q : ℤ) ∣ 3 ^ ((q - 1) / 3) - 1 := by
  have hn3 : (q - 1) / 3 * 3 = q - 1 := by omega
  rw [← period_dvd hP]
  constructor
  · intro h9
    have hf : (q : ℤ) ∣ (3 ^ ((q - 1) / 3)) ^ 3 - 1 := by
      rw [← pow_mul, hn3]
      exact Int.prime_dvd_pow_sub_one hq (cop_three hq h5).symm
    have e : (3 : ℤ) ^ ((q - 1) / 3) - 1 =
        ((3 ^ ((q - 1) / 3)) ^ 3 - 1) - 3 ^ ((q - 1) / 3) * (9 ^ ((q - 1) / 3) - 1) := by
      rw [nine_pow]; ring
    rw [e]; exact dvd_sub hf (dvd_mul_of_dvd_right h9 _)
  · intro h
    rw [nine_pow, show ((3 : ℤ) ^ ((q - 1) / 3)) ^ 2 - 1 = (3 ^ ((q - 1) / 3) - 1) * (3 ^ ((q - 1) / 3) + 1) by ring]
    exact dvd_mul_of_dvd_left h _

theorem three_part {q P a : ℕ} (hPq : P ∣ q - 1) (ha : 3 ^ a ∣ q - 1) (ha' : ¬ 3 ^ (a + 1) ∣ q - 1)
    (ha1 : 1 ≤ a) : 3 ^ a ∣ P ↔ ¬ P ∣ (q - 1) / 3 := by
  have h3 : 3 ∣ q - 1 := (dvd_pow_self 3 (by omega)).trans ha
  obtain ⟨n, hn⟩ := h3
  have hdiv : (q - 1) / 3 = n := by omega
  rw [hdiv]
  constructor
  · intro hP hPn
    apply ha'
    rw [hn, pow_succ, mul_comm]
    exact Nat.mul_dvd_mul_left 3 (hP.trans hPn)
  · intro hPn
    obtain ⟨t, ht⟩ := hPq
    by_cases h3t : 3 ∣ t
    · exfalso
      apply hPn
      obtain ⟨s, rfl⟩ := h3t
      refine ⟨s, ?_⟩
      have h33 : 3 * n = 3 * (P * s) := by rw [← hn, ht]; ring
      exact Nat.eq_of_mul_eq_mul_left (by norm_num) h33
    · have hc : Nat.Coprime (3 ^ a) t :=
        Nat.Coprime.pow_left a ((Nat.Prime.coprime_iff_not_dvd Nat.prime_three).mpr h3t)
      rw [ht] at ha
      exact hc.dvd_of_dvd_mul_right ha

theorem period_cube {q P a : ℕ} (hq : q.Prime) (h5 : 5 ≤ q) (hP : isPeriod q P) (ha : 3 ^ a ∣ q - 1)
    (ha' : ¬ 3 ^ (a + 1) ∣ q - 1) (ha1 : 1 ≤ a) :
    3 ^ a ∣ P ↔ ¬ (q : ℤ) ∣ 3 ^ ((q - 1) / 3) - 1 := by
  have h3 : 3 ∣ q - 1 := (dvd_pow_self 3 (by omega)).trans ha
  rw [three_part (period_sub_one hq h5 hP) ha ha' ha1, cube_test hq h5 hP h3]

theorem cube_root_one {q : ℕ} (hq : q.Prime) (h5 : 5 ≤ q) (h3 : 3 ∣ q - 1) {x : ℤ}
    (hx : (q : ℤ) ∣ x ^ 3 - 3) : (q : ℤ) ∣ 3 ^ ((q - 1) / 3) - 1 := by
  have pp : Prime (q : ℤ) := Nat.prime_iff_prime_int.mp hq
  have hn3 : 3 * ((q - 1) / 3) = q - 1 := by omega
  have hnd : ¬ (q : ℤ) ∣ x := by
    intro h
    have h1 : (q : ℤ) ∣ x ^ 3 := dvd_pow h (by norm_num)
    have h2 := dvd_sub h1 hx
    rw [show x ^ 3 - (x ^ 3 - 3) = 3 by ring] at h2
    have := Int.le_of_dvd (by norm_num) h2
    omega
  have hxq : IsCoprime x (q : ℤ) := ((Prime.coprime_iff_not_dvd pp).mpr hnd).symm
  have h1 : (q : ℤ) ∣ 3 ^ ((q - 1) / 3) - (x ^ 3) ^ ((q - 1) / 3) := by
    have hh : (q : ℤ) ∣ 3 - x ^ 3 := by
      have := dvd_neg.mpr hx
      rwa [neg_sub] at this
    exact hh.trans (sub_dvd_pow_sub_pow _ _ _)
  have h2 : (q : ℤ) ∣ (x ^ 3) ^ ((q - 1) / 3) - 1 := by
    rw [← pow_mul, hn3]
    exact Int.prime_dvd_pow_sub_one hq hxq
  have := dvd_add h1 h2
  rwa [show (3 : ℤ) ^ ((q - 1) / 3) - (x ^ 3) ^ ((q - 1) / 3) + ((x ^ 3) ^ ((q - 1) / 3) - 1) =
    3 ^ ((q - 1) / 3) - 1 by ring] at this

theorem period_free : isPeriod 19 9 ∧ isPeriod 73 6 ∧
    (3 : ℤ) ^ 2 ∣ 19 - 1 ∧ ¬ (3 : ℤ) ^ 3 ∣ 19 ^ 2 - 1 ∧ (3 : ℤ) ^ 2 ∣ 73 - 1 ∧ ¬ (3 : ℤ) ^ 3 ∣ 73 ^ 2 - 1 := by
  refine ⟨⟨by norm_num, by norm_num, ?_⟩, ⟨by norm_num, by norm_num, ?_⟩, by norm_num, by norm_num, by norm_num,
    by norm_num⟩
  · intro P' h0 h
    rcases Nat.lt_or_ge P' 9 with hlt | hge
    · interval_cases P' <;> norm_num at h
    · exact hge
  · intro P' h0 h
    rcases Nat.lt_or_ge P' 6 with hlt | hge
    · interval_cases P' <;> norm_num at h
    · exact hge

theorem tdr_sq (X : ℤ) (k : ℕ) : 9 ^ k * ((Tc^[k] X) ^ 2 - 4) = (X ^ 2 - 4) * (tdr k X) ^ 2 := by
  induction k with
  | zero => simp [tdr]
  | succ k ih =>
    rw [Function.iterate_succ_apply']
    simp only [tdr]
    generalize Tc^[k] X = y at ih ⊢
    generalize tdr k X = t at ih ⊢
    unfold Tc
    linear_combination (9 * (y ^ 2 - 1) ^ 2) * ih

theorem row_three {q X M : ℤ} {k : ℕ} (h1 : q ∣ Tc^[k] X - M) (h2 : q ∣ M ^ 2 - 1) :
    q ∣ (X ^ 2 - 4) * (tdr k X) ^ 2 + 3 * 9 ^ k := by
  have hT : q ∣ (Tc^[k] X) ^ 2 - 1 := by
    rw [show (Tc^[k] X) ^ 2 - 1 = (Tc^[k] X - M) * (Tc^[k] X + M) + (M ^ 2 - 1) by ring]
    exact dvd_add (dvd_mul_of_dvd_left h1 _) h2
  rw [show (X ^ 2 - 4) * (tdr k X) ^ 2 + 3 * 9 ^ k = 9 ^ k * ((Tc^[k] X) ^ 2 - 1) by
    linear_combination (-1 : ℤ) * tdr_sq X k]
  exact dvd_mul_of_dvd_right hT _

/-! ## R5: the cleared ray -/

theorem class_free {w : ℤ} {L r : ℕ}
    (h : ∀ q : ℕ, q.Prime → 5 ≤ q → (q : ℤ) ∣ 9 ^ L - 1 → ¬ (q : ℤ) ∣ (6 * 3 ^ r * w) ^ 2 - 1) (t : ℕ) :
    ∀ q : ℕ, q.Prime → 5 ≤ q → (q : ℤ) ∣ 9 ^ L - 1 → ¬ (q : ℤ) ∣ (6 * 3 ^ (r + L * t) * w) ^ 2 - 1 := by
  intro q hq h5 hL hs
  apply h q hq h5 hL
  have hLt : (q : ℤ) ∣ 9 ^ (L * t) - 1 := by
    have h2 := sub_dvd_pow_sub_pow ((9 : ℤ) ^ L) 1 t
    rw [one_pow, ← pow_mul] at h2
    exact hL.trans h2
  rw [ray_shift] at hs
  exact (dist_back (L * t) (cop_three hq h5) hLt).mp hs

theorem cleared_coprime {w : ℤ} {d : ℕ}
    (hd : ∀ q : ℕ, q.Prime → 5 ≤ q → (q : ℤ) ∣ 9 ^ d - 1 → ¬ meets q w) (i : ℕ) :
    IsCoprime ((6 * 3 ^ i * w) ^ 2 - 1) ((6 * 3 ^ (i + d) * w) ^ 2 - 1) := by
  rw [Int.isCoprime_iff_gcd_eq_one, Int.gcd_eq_natAbs]
  apply Nat.coprime_of_dvd
  intro k hk h1 h2
  have h1' : (k : ℤ) ∣ (6 * 3 ^ i * w) ^ 2 - 1 := Int.ofNat_dvd_left.mpr h1
  have h2' : (k : ℤ) ∣ (6 * 3 ^ (i + d) * w) ^ 2 - 1 := Int.ofNat_dvd_left.mpr h2
  have h5 : 5 ≤ k := by
    have pp : Prime (k : ℤ) := Nat.prime_iff_prime_int.mp hk
    have h1'' := h1'
    rw [show (6 * 3 ^ i * w) ^ 2 - 1 = (6 * (3 ^ i * w) - 1) * (6 * (3 ^ i * w) - (-1)) by ring] at h1''
    rcases pp.dvd_or_dvd h1'' with h | h
    · exact deep_five hk (Or.inl rfl) h
    · exact deep_five hk (Or.inr rfl) h
  rw [ray_shift] at h2'
  exact hd k hk h5 ((dist_law d h1').mp h2') ⟨i, h1'⟩

theorem cleared_window {w : ℤ} {B : ℕ}
    (hB : ∀ q : ℕ, q.Prime → 5 ≤ q → ∀ P : ℕ, 1 ≤ P → P ≤ B → (q : ℤ) ∣ 9 ^ P - 1 → ¬ meets q w)
    {i j : ℕ} (hij : i < j) (hj : j ≤ i + B) :
    IsCoprime ((6 * 3 ^ i * w) ^ 2 - 1) ((6 * 3 ^ j * w) ^ 2 - 1) := by
  have := cleared_coprime (w := w) (d := j - i)
    (fun q hq h5 h => hB q hq h5 (j - i) (by omega) (by omega) h) i
  rwa [show i + (j - i) = j by omega] at this

theorem cleared_exists (B : ℕ) : ∃ w : ℤ, 1 ≤ w ∧
    ∀ q : ℕ, q.Prime → 5 ≤ q → ∀ P : ℕ, 1 ≤ P → P ≤ B → (q : ℤ) ∣ 9 ^ P - 1 → ¬ meets q w := by
  refine ⟨∏ P ∈ Finset.range B, ((9 : ℤ) ^ (P + 1) - 1), ?_, ?_⟩
  · have : 0 < ∏ P ∈ Finset.range B, ((9 : ℤ) ^ (P + 1) - 1) := by
      apply Finset.prod_pos
      intro P _
      have h1 : (1 : ℤ) ≤ 9 ^ P := one_le_pow₀ (by norm_num)
      rw [pow_succ]
      nlinarith
    omega
  · intro q hq h5 P hP1 hPB hdvd hm
    have hw : (q : ℤ) ∣ ∏ P ∈ Finset.range B, ((9 : ℤ) ^ (P + 1) - 1) := by
      have := Finset.dvd_prod_of_mem (fun P => (9 : ℤ) ^ (P + 1) - 1)
        (Finset.mem_range.mpr (show P - 1 < B by omega))
      rw [show P - 1 + 1 = P by omega] at this
      exact hdvd.trans this
    obtain ⟨j, hj⟩ := hm
    have h1 : (q : ℤ) ∣ (6 * 3 ^ j * ∏ P ∈ Finset.range B, ((9 : ℤ) ^ (P + 1) - 1)) ^ 2 :=
      dvd_pow (dvd_mul_of_dvd_right hw _) (by norm_num)
    have h2 := dvd_sub h1 hj
    rw [sub_sub_cancel] at h2
    have := Int.le_of_dvd (by norm_num) h2
    omega

/-! ## Twin positions on a ray -/

theorem member_strikes {w s : ℤ} (hs : s = 1 ∨ s = -1) (i : ℕ) :
    (6 * 3 ^ i * w + s) ∣ (6 * 3 ^ i * w) ^ 2 - 1 := by
  rcases hs with rfl | rfl
  · exact ⟨6 * 3 ^ i * w - 1, by ring⟩
  · exact ⟨6 * 3 ^ i * w + 1, by ring⟩

theorem member_first {w s : ℤ} (hw : 1 ≤ w) (hs : s = 1 ∨ s = -1) {i i' : ℕ} (hii : i' < i)
    (hp : Prime (6 * 3 ^ i * w + s)) : ¬ (6 * 3 ^ i * w + s) ∣ (6 * 3 ^ i' * w) ^ 2 - 1 := by
  intro h
  rw [show (6 * 3 ^ i' * w) ^ 2 - 1 = (6 * 3 ^ i' * w - 1) * (6 * 3 ^ i' * w + 1) by ring] at h
  have hN : (1 : ℤ) ≤ 3 ^ i' := one_le_pow₀ (by norm_num)
  have hA : 6 ≤ 6 * 3 ^ i' * w := by nlinarith
  have hbig : 3 * (6 * 3 ^ i' * w) ≤ 6 * 3 ^ i * w := by
    obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_lt hii
    have h3 : (3 : ℤ) ≤ 3 ^ (d + 1) := by
      calc (3 : ℤ) = 3 ^ 1 := by norm_num
        _ ≤ 3 ^ (d + 1) := pow_le_pow_right₀ (by norm_num) (by omega)
    rw [show i' + d + 1 = i' + (d + 1) by ring, pow_add]
    have h0 : (0 : ℤ) ≤ 3 ^ i' * w := by nlinarith
    nlinarith
  rcases hp.dvd_or_dvd h with h | h
  · have := Int.le_of_dvd (by omega) h
    rcases hs with rfl | rfl <;> omega
  · have := Int.le_of_dvd (by omega) h
    rcases hs with rfl | rfl <;> omega

theorem member_period {w s : ℤ} (hw : 1 ≤ w) (hs : s = 1 ∨ s = -1) {i : ℕ} {q P : ℕ} (hq : q.Prime)
    (hqe : (q : ℤ) = 6 * 3 ^ i * w + s) (hP : isPeriod q P) : i < P := by
  have hN : (1 : ℤ) ≤ 3 ^ i := one_le_pow₀ (by norm_num)
  have h5 : 5 ≤ q := by
    have : (5 : ℤ) ≤ q := by rw [hqe]; rcases hs with rfl | rfl <;> nlinarith
    exact_mod_cast this
  have hp : Prime (6 * 3 ^ i * w + s) := hqe ▸ Nat.prime_iff_prime_int.mp hq
  refine first_lt_period hq h5 hP (by rw [hqe]; exact member_strikes hs i) ?_
  intro i' hi'
  rw [hqe]
  exact member_first hw hs hi' hp

theorem twin_blocks {w s : ℤ} (hw : 1 ≤ w) (hs : s = 1 ∨ s = -1) {i : ℕ} {q P : ℕ} (hq : q.Prime)
    (hqe : (q : ℤ) = 6 * 3 ^ i * w + s) (hP : isPeriod q P) {t : ℕ} (ht : 1 ≤ t) :
    ¬ (Prime (6 * 3 ^ (i + t * P) * w - 1) ∧ Prime (6 * 3 ^ (i + t * P) * w + 1)) := by
  have hN : (1 : ℤ) ≤ 3 ^ i := one_le_pow₀ (by norm_num)
  have hA : 6 ≤ 6 * 3 ^ i * w := by nlinarith
  have h5 : 5 ≤ q := by
    have : (5 : ℤ) ≤ q := by rw [hqe]; rcases hs with rfl | rfl <;> nlinarith
    exact_mod_cast this
  have hi : (q : ℤ) ∣ (6 * 3 ^ i * w) ^ 2 - 1 := by rw [hqe]; exact member_strikes hs i
  have hj := (strike_class hq h5 hP hi (i + t * P)).mpr ⟨t, by push_cast; ring⟩
  have pp : Prime (q : ℤ) := Nat.prime_iff_prime_int.mp hq
  rw [show (6 * 3 ^ (i + t * P) * w) ^ 2 - 1 =
    (6 * 3 ^ (i + t * P) * w - 1) * (6 * 3 ^ (i + t * P) * w + 1) by ring] at hj
  have hbig : 3 * (6 * 3 ^ i * w) ≤ 6 * 3 ^ (i + t * P) * w := by
    have htP : 1 ≤ t * P := Nat.mul_pos (by omega) hP.1
    have h3 : (3 : ℤ) ≤ 3 ^ (t * P) := by
      calc (3 : ℤ) = 3 ^ 1 := by norm_num
        _ ≤ 3 ^ (t * P) := pow_le_pow_right₀ (by norm_num) htP
    rw [pow_add]
    have h0 : (0 : ℤ) ≤ 3 ^ i * w := by nlinarith
    nlinarith
  have hqle : (q : ℤ) ≤ 6 * 3 ^ i * w + 1 := by rw [hqe]; rcases hs with rfl | rfl <;> omega
  rintro ⟨p1, p2⟩
  rcases pp.dvd_or_dvd hj with h | h
  · refine not_prime_of_dvd h ?_ ?_ p1
    · rw [abs_of_pos (by omega)]; omega
    · rw [abs_of_pos (by omega), abs_of_pos (by omega)]; omega
  · refine not_prime_of_dvd h ?_ ?_ p2
    · rw [abs_of_pos (by omega)]; omega
    · rw [abs_of_pos (by omega), abs_of_pos (by omega)]; omega

theorem window_member {j : ℕ} {w s : ℤ} (hs : s = 1 ∨ s = -1) (hw : 1 ≤ w)
    (hwin : 6 * 3 ^ j * w + 1 < (6 * 3 ^ j - 1) ^ 2) {q : ℕ} (hq : q.Prime)
    (hd : (q : ℤ) ∣ 6 * 3 ^ j * w + s)
    (hdeep : (3 : ℤ) ^ (j + 1) ∣ (q : ℤ) - 1 ∨ (3 : ℤ) ^ (j + 1) ∣ (q : ℤ) + 1) :
    (q : ℤ) = 6 * 3 ^ j * w + s := by
  have hN1 : (1 : ℤ) ≤ 3 ^ j := one_le_pow₀ (by norm_num)
  have hNodd : Odd ((3 : ℤ) ^ j) := Odd.pow (by decide)
  have h5 : 5 ≤ q := by
    rcases hs with rfl | rfl
    · exact deep_five hq (a := 3 ^ j * w) (Or.inr rfl)
        (by rw [show 6 * (3 ^ j * w) - -1 = 6 * 3 ^ j * w + 1 by ring]; exact hd)
    · exact deep_five hq (a := 3 ^ j * w) (Or.inl rfl)
        (by rw [show 6 * (3 ^ j * w) - 1 = 6 * 3 ^ j * w + -1 by ring]; exact hd)
  have hqF : 6 * 3 ^ j - 1 ≤ (q : ℤ) := by
    refine deep_floor (m := (q : ℤ)) (j := j) ?_ hq (dvd_refl _)
    unfold deep
    intro r hr hrq
    have := (Nat.prime_dvd_prime_iff_eq hr hq).mp (Int.natCast_dvd_natCast.mp hrq)
    subst this
    exact ⟨h5, hdeep⟩
  have hmodd : Odd (6 * 3 ^ j * w + s) := by
    rcases hs with rfl | rfl
    · exact ⟨3 * 3 ^ j * w, by ring⟩
    · exact ⟨3 * 3 ^ j * w - 1, by ring⟩
  obtain ⟨r, hr⟩ := hd
  rw [pow_succ] at hdeep
  generalize hNdef : (3 : ℤ) ^ j = N at *
  obtain ⟨ε, hε, a, ha⟩ : ∃ ε : ℤ, (ε = 1 ∨ ε = -1) ∧ ∃ a : ℤ, (q : ℤ) = ε + N * 3 * a := by
    rcases hdeep with ⟨a, ha⟩ | ⟨a, ha⟩
    · exact ⟨1, Or.inl rfl, a, by linarith⟩
    · exact ⟨-1, Or.inr rfl, a, by linarith⟩
  have hε2 : ε * ε = 1 := by rcases hε with rfl | rfl <;> norm_num
  have hrb : r = ε * s + N * 3 * (ε * (2 * w - a * r)) := by
    linear_combination (-ε) * hr + (-ε * r) * ha + (-r) * hε2
  have hσ : ε * s = 1 ∨ ε * s = -1 := by
    rcases hε with rfl | rfl <;> rcases hs with rfl | rfl <;> norm_num
  have hrodd : Odd r := by
    rw [hr] at hmodd
    exact (Int.odd_mul.mp hmodd).2
  have hσodd : Odd (ε * s) := by rcases hσ with h | h <;> rw [h] <;> decide
  have hev : Even (N * 3 * (ε * (2 * w - a * r))) := by
    have := Odd.sub_odd hrodd hσodd
    rwa [show r - ε * s = N * 3 * (ε * (2 * w - a * r)) by linarith] at this
  have hN3odd : Odd (N * 3) := hNodd.mul (by decide)
  rcases Int.even_mul.mp hev with h | h
  · exact absurd h (Int.not_even_iff_odd.mpr hN3odd)
  obtain ⟨c, hc⟩ := h
  have hr' : r = ε * s + 6 * N * c := by rw [hrb, hc]; ring
  have hq0 : (0 : ℤ) < q := by omega
  have hr0 : 0 < r := by
    by_contra hneg
    have : (q : ℤ) * r ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (le_of_lt hq0) (by omega)
    rcases hs with rfl | rfl <;> nlinarith
  rcases lt_trichotomy c 0 with hc0 | hc0 | hc0
  · exfalso
    rcases hσ with h | h <;> nlinarith
  · subst hc0
    have hr1 : r = 1 := by rcases hσ with h | h <;> omega
    rw [hr, hr1, mul_one]
  · exfalso
    have hr6 : 6 * N - 1 ≤ r := by rcases hσ with h | h <;> nlinarith
    have hprod : (6 * N - 1) * (6 * N - 1) ≤ (q : ℤ) * r :=
      mul_le_mul hqF hr6 (by linarith) (by linarith)
    rcases hs with rfl | rfl <;> nlinarith

end LineS
