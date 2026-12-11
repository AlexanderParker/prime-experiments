import LineSK68Succ

/-!
# Line S, K69: the basin of a twin gear; the Dickson tooth law

A twin gear `q = 6n' + ε` (prime, `q ≥ 5`, `ε = ±1`), `n' = 3^a r` with `3 ∤ r`. Its torus order is
`N = 6·3^a·r = q - ε`. The basin of `q`: the residues `X` whose orbit under `T` reaches `±2` modulo `q`, i.e. `X` is a
row of some level (`q ∣ T^k X ∓ 1`, `k ≥ 0`) or `q ∣ X^2 - 4`. The `ε`-half `halfIn q ε y`: `q ∣ y^2 - 4`, or
`y^2 - 4` is a square mod `q` (`ε = 1`), or a non-square (`ε = -1`).

* `frob_fixed`: an element of the algebraic closure of `ZMod q` fixed by `z ↦ z^q` comes from `ZMod q`.
* `trace_two_iff`, `half_torus`: for `s + 1/s = y`, `q ∣ y^2 - 4` iff `s^2 = 1`; `y` lies in the `ε`-half iff
  `s^N = 1` (`N = q - ε` even). The half is the trace image of the torus of order `N`.
* `basin_pow`, `pow_basin`: `X` is in the basin iff its root `u` has `u^(2·3^(a+1)) = 1`.
* `dickson_teeth`: the Dickson tooth law. `X` is in the basin iff `X ≡ D_r(y) (mod q)` for some `y` in the `ε`-half,
  `D_r = lucV · r`. Both halves (`ε = 1`, split torus; `ε = -1`, norm-one torus).
* `tooth_half`: every basin point lies in the `ε`-half.
* `lucV_sq`, `even_gear`, `two_gear`: for `r` even a basin point `X` has `X + 2 ≡ z^2` with `z` in the `ε`-half
  (so `X + 2` is a square and `X - 2 ≡ z^2 - 4` has the character `ε`); for `r = 2` this is also sufficient.
* `square_block`: for a gear with `r ≡ 2 (mod 4)` (`q ≡ 3, 5 mod 8`, so `2` is a non-square), a residue with
  `X + 2 = 2 w^2`, `q ∤ w`, is not in the basin. For `X = 6n`: a base with `3n + 1` a square is blocked from every
  such gear by construction.
* `gear_three`, `edge_order`: `v_3(q^2 - 1) = a + 1`, so a residue other than `±1, ±2` is a row of a level `k ≥ 1`
  iff `u^(2·3^(a+1)) = 1` (cofactor 1), by K61 `gate_iff_pow`.
-/

namespace LineS

/-- The `ε`-half of `ZMod q`. -/
def halfIn (q : ℕ) (ε y : ℤ) : Prop :=
  (q : ℤ) ∣ y ^ 2 - 4 ∨ (ε = 1 ∧ IsSquare (((y ^ 2 - 4 : ℤ)) : ZMod q)) ∨
    (ε = -1 ∧ ¬ IsSquare (((y ^ 2 - 4 : ℤ)) : ZMod q))

theorem frob_fixed (q : ℕ) [hp : Fact q.Prime] (z : AlgebraicClosure (ZMod q)) (h : z ^ q = z) :
    ∃ c : ZMod q, algebraMap (ZMod q) (AlgebraicClosure (ZMod q)) c = z := by
  classical
  by_contra hne
  simp only [not_exists] at hne
  have h1 : 1 < q := hp.out.one_lt
  have hP : (Polynomial.X ^ q - Polynomial.X : Polynomial (AlgebraicClosure (ZMod q))) ≠ 0 :=
    FiniteField.X_pow_card_sub_X_ne_zero _ h1
  have hdeg : (Polynomial.X ^ q - Polynomial.X : Polynomial (AlgebraicClosure (ZMod q))).natDegree = q :=
    FiniteField.X_pow_card_sub_X_natDegree_eq _ h1
  have hroot : ∀ w : AlgebraicClosure (ZMod q), w ^ q = w →
      w ∈ (Polynomial.X ^ q - Polynomial.X : Polynomial (AlgebraicClosure (ZMod q))).roots.toFinset := by
    intro w hw
    rw [Multiset.mem_toFinset, Polynomial.mem_roots hP]
    simp [hw]
  have hS : insert z (Finset.univ.image (algebraMap (ZMod q) (AlgebraicClosure (ZMod q)))) ⊆
      (Polynomial.X ^ q - Polynomial.X : Polynomial (AlgebraicClosure (ZMod q))).roots.toFinset := by
    intro w hw
    rcases Finset.mem_insert.mp hw with rfl | hw
    · exact hroot _ h
    · obtain ⟨c, -, rfl⟩ := Finset.mem_image.mp hw
      apply hroot
      rw [← map_pow, ZMod.pow_card]
  have hcard : (insert z (Finset.univ.image (algebraMap (ZMod q) (AlgebraicClosure (ZMod q))))).card = q + 1 := by
    rw [Finset.card_insert_of_notMem,
      Finset.card_image_of_injective _ (algebraMap (ZMod q) (AlgebraicClosure (ZMod q))).injective,
      Finset.card_univ, ZMod.card]
    intro hz
    obtain ⟨c, -, hc⟩ := Finset.mem_image.mp hz
    exact hne c hc
  have := (Finset.card_le_card hS).trans ((Multiset.toFinset_card_le _).trans (Polynomial.card_roots' _))
  rw [hcard, hdeg] at this
  omega

theorem trace_two_iff (q : ℕ) [Fact q.Prime] (y : ℤ) (s : AlgebraicClosure (ZMod q)) (hs : s ≠ 0)
    (hy : s + s⁻¹ = (y : AlgebraicClosure (ZMod q))) : (q : ℤ) ∣ y ^ 2 - 4 ↔ s ^ 2 = 1 := by
  rw [← closure_cast_zero q]
  have e : ((y ^ 2 - 4 : ℤ) : AlgebraicClosure (ZMod q)) = (s ^ 2 - 1) ^ 2 * (s⁻¹) ^ 2 := by
    push_cast; rw [← hy]; field_simp; ring
  rw [e, mul_eq_zero, pow_eq_zero_iff (by norm_num), pow_eq_zero_iff (by norm_num), sub_eq_zero]
  simp [hs]

theorem half_torus (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) {ε : ℤ} (hε : ε = 1 ∨ ε = -1) (N : ℕ)
    (hN : (N : ℤ) = q - ε) (hN2 : 2 ∣ N) (y : ℤ) (s : AlgebraicClosure (ZMod q)) (hs : s ≠ 0)
    (hy : s + s⁻¹ = (y : AlgebraicClosure (ZMod q))) : halfIn q ε y ↔ s ^ N = 1 := by
  have key := trace_two_iff q y s hs hy
  by_cases h4 : (q : ℤ) ∣ y ^ 2 - 4
  · have hs2 := key.mp h4
    obtain ⟨m, hm⟩ := hN2
    exact ⟨fun _ => by rw [hm, pow_mul, hs2, one_pow], fun _ => Or.inl h4⟩
  · have hsq := split_iff_square q h5 y s hs hy h4
    rcases hε with rfl | rfl
    · have hh : halfIn q 1 y ↔ IsSquare (((y ^ 2 - 4 : ℤ)) : ZMod q) := by
        unfold halfIn
        constructor
        · rintro (h | ⟨-, h⟩ | ⟨h, -⟩)
          · exact absurd h h4
          · exact h
          · norm_num at h
        · intro h; exact Or.inr (Or.inl ⟨rfl, h⟩)
      rw [hh, ← hsq]
      have e : s ^ q = s ^ N * s := by rw [← pow_succ]; congr 1; omega
      rw [e]
      constructor
      · intro h; exact mul_right_cancel₀ hs (by rw [one_mul]; exact h)
      · intro h; rw [h, one_mul]
    · have hh : halfIn q (-1) y ↔ ¬ IsSquare (((y ^ 2 - 4 : ℤ)) : ZMod q) := by
        unfold halfIn
        constructor
        · rintro (h | ⟨h, -⟩ | ⟨-, h⟩)
          · exact absurd h h4
          · norm_num at h
          · exact h
        · intro h; exact Or.inr (Or.inr ⟨rfl, h⟩)
      rw [hh, ← hsq]
      have e : s ^ N = s ^ q * s := by rw [← pow_succ]; congr 1; omega
      rw [e]
      constructor
      · intro h
        rcases frob_root q y s hs hy with h' | h'
        · exact absurd h' h
        · rw [h', inv_mul_cancel₀ hs]
      · intro h h'
        rw [h'] at h
        exact h4 (key.mpr (by rw [pow_two]; exact h))

theorem lucV_sq (z : ℤ) : lucV z 2 = z ^ 2 - 2 := by
  have := lucV_add_two z 0
  simp only [Nat.zero_add] at this
  rw [this]
  show z * z - 2 = z ^ 2 - 2
  ring

theorem basin_pow (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) {n' ε : ℤ} (hε : ε = 1 ∨ ε = -1)
    (hq : (q : ℤ) = 6 * n' + ε) (a r : ℕ) (hn : n' = 3 ^ a * r) (hr : ¬ (3 : ℤ) ∣ r) (X : ℤ)
    (u : AlgebraicClosure (ZMod q)) (hu : u ≠ 0) (hX : u + u⁻¹ = (X : AlgebraicClosure (ZMod q)))
    (h : (∃ k, (q : ℤ) ∣ Tc^[k] X - 1 ∨ (q : ℤ) ∣ Tc^[k] X + 1) ∨ (q : ℤ) ∣ X ^ 2 - 4) :
    u ^ (2 * 3 ^ (a + 1)) = 1 := by
  rcases h with ⟨k, hk⟩ | h4
  · have h3 : (3 : ℤ) ^ k ∣ n' := pair_gate_column q h5 X n' k (by
      rcases hε with rfl | rfl
      · exact Or.inr hq
      · exact Or.inl (by rw [hq]; ring)) hk
    have hka : k ≤ a := by
      by_contra hc
      apply hr
      have : (3 : ℤ) ^ a * 3 ∣ 3 ^ a * r := by
        rw [← pow_succ, ← hn]; exact (pow_dvd_pow 3 (by omega)).trans h3
      exact (mul_dvd_mul_iff_left (pow_ne_zero a (by norm_num))).mp this
    rw [← orderOf_dvd_iff_pow_eq_one]
    rcases hk with hk | hk
    · rw [(order_law_N q h5 X u hu hX k).mp hk]
      exact mul_dvd_mul_left 2 (pow_dvd_pow 3 (by omega))
    · rw [(order_law_N' q h5 X u hu hX k).mp hk]
      exact dvd_mul_of_dvd_right (pow_dvd_pow 3 (by omega)) 2
  · have h2 := (trace_two_iff q X u hu hX).mp h4
    rw [pow_mul, h2, one_pow]

theorem pow_basin (q : ℕ) [hp : Fact q.Prime] (X : ℤ) (u : AlgebraicClosure (ZMod q)) (hu : u ≠ 0)
    (hX : u + u⁻¹ = (X : AlgebraicClosure (ZMod q))) (b : ℕ) (h : u ^ (2 * 3 ^ b) = 1) :
    (∃ k, (q : ℤ) ∣ Tc^[k] X - 1 ∨ (q : ℤ) ∣ Tc^[k] X + 1) ∨ (q : ℤ) ∣ X ^ 2 - 4 := by
  have pq : Prime (q : ℤ) := Nat.prime_iff_prime_int.mp hp.out
  have hw : (u ^ 3 ^ b) ^ 2 = 1 := by rw [← pow_mul, mul_comm]; exact h
  have hT := level_field X u hu hX b
  have hw' : (u ^ 3 ^ b - 1) * (u ^ 3 ^ b + 1) = 0 := by linear_combination hw
  have eX : X ^ 2 - 4 = (X - 2) * (X + 2) := by ring
  rcases mul_eq_zero.mp hw' with e | e
  · have e' : u ^ 3 ^ b = 1 := by linear_combination e
    have : (q : ℤ) ∣ Tc^[b] X - 2 := by
      rw [← closure_cast_zero q]; push_cast; rw [hT, e']; norm_num
    rcases (basin_two pq X b).mp this with h2 | ⟨k, -, hk⟩
    · right; rw [eX]; exact dvd_mul_of_dvd_left h2 _
    · left; exact ⟨k, Or.inr hk⟩
  · have e' : u ^ 3 ^ b = -1 := by linear_combination e
    have : (q : ℤ) ∣ Tc^[b] X + 2 := by
      rw [← closure_cast_zero q]; push_cast; rw [hT, e']; norm_num
    rcases (basin_neg_two pq X b).mp this with h2 | ⟨k, -, hk⟩
    · right; rw [eX]; exact dvd_mul_of_dvd_right h2 _
    · left; exact ⟨k, Or.inl hk⟩

theorem gear_torus {q : ℕ} {n' ε : ℤ} (hq : (q : ℤ) = 6 * n' + ε) (a r : ℕ) (hn : n' = 3 ^ a * r) :
    ((6 * 3 ^ a * r : ℕ) : ℤ) = q - ε ∧ 2 ∣ 6 * 3 ^ a * r ∧ 6 * 3 ^ a * r = r * (2 * 3 ^ (a + 1)) :=
  ⟨by push_cast; rw [hq, hn]; ring, ⟨3 * 3 ^ a * r, by ring⟩, by ring⟩

theorem dickson_teeth (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) {n' ε : ℤ} (hε : ε = 1 ∨ ε = -1)
    (hq : (q : ℤ) = 6 * n' + ε) (a r : ℕ) (hn : n' = 3 ^ a * r) (hr : ¬ (3 : ℤ) ∣ r) (X : ℤ) :
    ((∃ k, (q : ℤ) ∣ Tc^[k] X - 1 ∨ (q : ℤ) ∣ Tc^[k] X + 1) ∨ (q : ℤ) ∣ X ^ 2 - 4) ↔
      ∃ y : ℤ, halfIn q ε y ∧ (q : ℤ) ∣ lucV y r - X := by
  have hr0 : 0 < r := by
    rcases Nat.eq_zero_or_pos r with h | h
    · exfalso; apply hr; rw [h]; simp
    · exact h
  obtain ⟨hNq, hN2, hNM⟩ := gear_torus hq a r hn
  generalize 6 * 3 ^ a * r = N at hNq hN2 hNM
  constructor
  · intro h
    obtain ⟨u, hu, hX⟩ := root_exists q h5 X
    have hM := basin_pow q h5 hε hq a r hn hr X u hu hX h
    obtain ⟨s, hsr⟩ := IsAlgClosed.exists_pow_nat_eq u hr0
    have hs : s ≠ 0 := by
      rintro rfl; rw [zero_pow hr0.ne'] at hsr; exact hu hsr.symm
    have hsN : s ^ N = 1 := by rw [hNM, pow_mul, hsr, hM]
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
    have hy0 : s + s⁻¹ = (((c.val : ℤ)) : AlgebraicClosure (ZMod q)) := by
      rw [Int.cast_natCast, ← map_natCast (algebraMap (ZMod q) (AlgebraicClosure (ZMod q))),
        ZMod.natCast_zmod_val, hc]
    refine ⟨c.val, (half_torus q h5 hε N hNq hN2 c.val s hs hy0).mpr hsN, ?_⟩
    rw [← closure_cast_zero q]
    push_cast
    rw [lucV_field (c.val : ℤ) s hs hy0 r, inv_pow, hsr, hX, sub_self]
  · rintro ⟨y, hy, hd⟩
    obtain ⟨s, hs, hsy⟩ := root_exists q h5 y
    have hsN := (half_torus q h5 hε N hNq hN2 y s hs hsy).mp hy
    have hu : s ^ r ≠ 0 := pow_ne_zero _ hs
    have hX : s ^ r + (s ^ r)⁻¹ = (X : AlgebraicClosure (ZMod q)) := by
      have := (closure_cast_zero q _).mpr hd
      push_cast at this
      rw [lucV_field y s hs hsy r, inv_pow] at this
      linear_combination this
    apply pow_basin q X (s ^ r) hu hX (a + 1)
    rw [← pow_mul, ← hNM, hsN]

theorem tooth_half (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) {n' ε : ℤ} (hε : ε = 1 ∨ ε = -1)
    (hq : (q : ℤ) = 6 * n' + ε) (a r : ℕ) (hn : n' = 3 ^ a * r) (hr : ¬ (3 : ℤ) ∣ r) (X : ℤ)
    (h : (∃ k, (q : ℤ) ∣ Tc^[k] X - 1 ∨ (q : ℤ) ∣ Tc^[k] X + 1) ∨ (q : ℤ) ∣ X ^ 2 - 4) : halfIn q ε X := by
  obtain ⟨hNq, hN2, hNM⟩ := gear_torus hq a r hn
  obtain ⟨u, hu, hX⟩ := root_exists q h5 X
  have hM := basin_pow q h5 hε hq a r hn hr X u hu hX h
  exact (half_torus q h5 hε _ hNq hN2 X u hu hX).mpr (by rw [hNM, mul_comm, pow_mul, hM, one_pow])

theorem even_gear (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) {n' ε : ℤ} (hε : ε = 1 ∨ ε = -1)
    (hq : (q : ℤ) = 6 * n' + ε) (a r r2 : ℕ) (hn : n' = 3 ^ a * r) (hr : ¬ (3 : ℤ) ∣ r) (hr2 : r = 2 * r2)
    (X : ℤ) (h : (∃ k, (q : ℤ) ∣ Tc^[k] X - 1 ∨ (q : ℤ) ∣ Tc^[k] X + 1) ∨ (q : ℤ) ∣ X ^ 2 - 4) :
    ∃ z : ℤ, (q : ℤ) ∣ z ^ 2 - (X + 2) ∧ halfIn q ε z := by
  obtain ⟨hNq, hN2, -⟩ := gear_torus hq a r hn
  obtain ⟨y, hy, hd⟩ := (dickson_teeth q h5 hε hq a r hn hr X).mp h
  refine ⟨lucV y r2, ?_, ?_⟩
  · have e : lucV y r = lucV y r2 ^ 2 - 2 := by rw [hr2, ← lucV_comp, lucV_sq]
    rw [e] at hd
    rw [show lucV y r2 ^ 2 - (X + 2) = lucV y r2 ^ 2 - 2 - X by ring]
    exact hd
  · obtain ⟨s, hs, hsy⟩ := root_exists q h5 y
    have hsN := (half_torus q h5 hε _ hNq hN2 y s hs hsy).mp hy
    have ht : s ^ r2 + (s ^ r2)⁻¹ = ((lucV y r2 : ℤ) : AlgebraicClosure (ZMod q)) := by
      rw [lucV_field y s hs hsy r2, inv_pow]
    exact (half_torus q h5 hε _ hNq hN2 (lucV y r2) (s ^ r2) (pow_ne_zero _ hs) ht).mpr
      (by rw [← pow_mul, mul_comm, pow_mul, hsN, one_pow])

theorem two_gear (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) {n' ε : ℤ} (hε : ε = 1 ∨ ε = -1)
    (hq : (q : ℤ) = 6 * n' + ε) (a : ℕ) (hn : n' = 3 ^ a * (2 : ℕ)) (X : ℤ) :
    ((∃ k, (q : ℤ) ∣ Tc^[k] X - 1 ∨ (q : ℤ) ∣ Tc^[k] X + 1) ∨ (q : ℤ) ∣ X ^ 2 - 4) ↔
      ∃ z : ℤ, (q : ℤ) ∣ z ^ 2 - (X + 2) ∧ halfIn q ε z := by
  have hr : ¬ (3 : ℤ) ∣ ((2 : ℕ) : ℤ) := by norm_num
  constructor
  · exact even_gear q h5 hε hq a 2 1 hn hr rfl X
  · rintro ⟨z, hz, hd⟩
    refine (dickson_teeth q h5 hε hq a 2 hn hr X).mpr ⟨z, hd, ?_⟩
    rw [lucV_sq, show z ^ 2 - 2 - X = z ^ 2 - (X + 2) by ring]
    exact hz

theorem square_block (q : ℕ) [hp : Fact q.Prime] (h5 : 5 ≤ q) {n' ε : ℤ} (hε : ε = 1 ∨ ε = -1)
    (hq : (q : ℤ) = 6 * n' + ε) (a r2 : ℕ) (hn : n' = 3 ^ a * ((2 * (2 * r2 + 1) : ℕ) : ℤ))
    (hr : ¬ (3 : ℤ) ∣ ((2 * (2 * r2 + 1) : ℕ) : ℤ)) (X w : ℤ) (hw : X + 2 = 2 * w ^ 2) (hqw : ¬ (q : ℤ) ∣ w) :
    ¬ ((∃ k, (q : ℤ) ∣ Tc^[k] X - 1 ∨ (q : ℤ) ∣ Tc^[k] X + 1) ∨ (q : ℤ) ∣ X ^ 2 - 4) := by
  intro h
  obtain ⟨z, hz, -⟩ := even_gear q h5 hε hq a _ (2 * r2 + 1) hn hr rfl X h
  have hodd : Odd ((3 : ℤ) ^ a * (2 * r2 + 1)) := (Odd.pow (by decide)).mul ⟨r2, by ring⟩
  obtain ⟨t, ht⟩ := hodd
  have hq8 : (q : ℤ) = 24 * t + 12 + ε := by
    rw [hq, hn]; push_cast
    linear_combination 12 * ht
  have hmod : q % 8 = 3 ∨ q % 8 = 5 := by rcases hε with rfl | rfl <;> omega
  have hz' : ((z : ZMod q)) ^ 2 = 2 * ((w : ZMod q)) ^ 2 := by
    have h1 := (ZMod.intCast_zmod_eq_zero_iff_dvd _ q).mpr hz
    have hX : ((X : ZMod q)) + 2 = 2 * ((w : ZMod q)) ^ 2 := by
      have := congrArg (Int.cast : ℤ → ZMod q) hw
      push_cast at this
      exact this
    push_cast at h1
    linear_combination h1 + hX
  have hw0 : ((w : ZMod q)) ≠ 0 := by
    intro h0; exact hqw ((ZMod.intCast_zmod_eq_zero_iff_dvd w q).mp h0)
  have h2 : IsSquare (2 : ZMod q) := ⟨(z : ZMod q) * (w : ZMod q)⁻¹, by field_simp; linear_combination (-1) * hz'⟩
  rw [ZMod.exists_sq_eq_two_iff (by omega)] at h2
  omega

theorem gear_three {q : ℕ} {n' ε : ℤ} (hε : ε = 1 ∨ ε = -1) (hq : (q : ℤ) = 6 * n' + ε) (a r : ℕ)
    (hn : n' = 3 ^ a * r) (hr : ¬ (3 : ℤ) ∣ r) : ¬ (3 : ℤ) ^ (a + 1 + 1) ∣ (q : ℤ) ^ 2 - 1 := by
  have e : (q : ℤ) ^ 2 - 1 = 3 ^ (a + 1) * (2 * r * (6 * n' + 2 * ε)) := by
    rw [hq]
    rcases hε with rfl | rfl
    · rw [hn]; ring
    · rw [hn]; ring
  intro h
  rw [e, pow_succ (3 : ℤ) (a + 1)] at h
  have h3 := (mul_dvd_mul_iff_left (pow_ne_zero (a + 1) (by norm_num : (3 : ℤ) ≠ 0))).mp h
  have p3 : Prime (3 : ℤ) := Nat.prime_iff_prime_int.mp Nat.prime_three
  rcases p3.dvd_or_dvd h3 with h3 | h3
  · rcases p3.dvd_or_dvd h3 with h3 | h3
    · obtain ⟨c, hc⟩ := h3; omega
    · exact hr h3
  · clear h e hq hn
    obtain ⟨c, hc⟩ := h3
    rcases hε with rfl | rfl <;> omega

theorem edge_order (q : ℕ) [Fact q.Prime] (h5 : 5 ≤ q) {n' ε : ℤ} (hε : ε = 1 ∨ ε = -1)
    (hq : (q : ℤ) = 6 * n' + ε) (a r : ℕ) (hn : n' = 3 ^ a * r) (hr : ¬ (3 : ℤ) ∣ r) (X : ℤ)
    (u : AlgebraicClosure (ZMod q)) (hu : u ≠ 0) (hX : u + u⁻¹ = (X : AlgebraicClosure (ZMod q)))
    (h1 : ¬ (q : ℤ) ∣ X - 1) (h1' : ¬ (q : ℤ) ∣ X + 1) (h2 : ¬ (q : ℤ) ∣ X - 2) (h2' : ¬ (q : ℤ) ∣ X + 2) :
    (∃ k, 1 ≤ k ∧ ((q : ℤ) ∣ Tc^[k] X - 1 ∨ (q : ℤ) ∣ Tc^[k] X + 1)) ↔ u ^ (2 * 3 ^ (a + 1)) = 1 :=
  gate_iff_pow q h5 X u hu hX h1 h1' h2 h2' (a + 1) (gear_three hε hq a r hn hr)

end LineS
