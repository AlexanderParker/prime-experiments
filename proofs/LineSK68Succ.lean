import LineSK67Layer

/-!
# Line S, K68: the successor relation on twin bases

An edge `n → n'` is a twin base `n' > n`, a level `k ≥ 1` and a member `q = 6n' + ε` of the pair `6n' ∓ 1` dividing
`T^k(6n) - δ` (`ε, δ = ±1`).

* `base_align`: `q = 6n' + ε` divides `Y - δ` iff it divides `Y + εδ·6n'`: the level number sits on the level-0
  number of `n'` (up to sign) modulo the shared gear.
* `tc_iter_neg`, `orbit_sync`, `edge_sync`: `T` is odd, so once two numbers agree up to sign modulo `q` their orbits
  agree up to sign at every later step: an edge is an orbit merge, `T^(k+j)(6n) ≡ -εδ·T^j(6n') (mod q)`.
* `basin_two`, `basin_neg_two`: the telescoped tower. A prime `q` divides `T^K X - 2` iff it divides `X - 2` or a
  right leg `T^k X + 1` with `k < K`; likewise `T^K X + 2` with `X + 2` and the left legs.
* `edge_level`: for a twin member `q = 6n' + ε` (prime, `q ≥ 5`) not dividing `X^2 - 4`, and `3^K ∤ n'`, `q` is a row
  of some level of `X` iff `q ∣ T^K(X)^2 - 4`. With `K = v_3(n') + 1` the edge is decided at one level fixed by `n'`.
* `tc_three_step`, `level_three_exact`: `v_3(T x) = v_3(x) + 1` when `3 ∣ x`; so `v_3(T^k(6n)) = v_3(n) + 1 + k`.
* `twinBase`, `succEdge`, `tc_grow`, `leg_succ`: the tower map `n → m_k` (`T^k(6n) = 6 m_k`) is an edge whenever both
  legs of level `k` are prime.
* `succ_unbounded`: if every twin base has a successor, the twin bases are unbounded.
-/

namespace LineS

theorem base_align {q n' ε δ Y : ℤ} (hε : ε * ε = 1) (hq : q = 6 * n' + ε) :
    q ∣ Y - δ ↔ q ∣ Y + ε * δ * (6 * n') := by
  have e : Y + ε * δ * (6 * n') = (Y - δ) + ε * δ * q := by rw [hq]; linear_combination (-δ) * hε
  rw [e, dvd_add_left (dvd_mul_left q _)]

theorem tc_iter_neg (x : ℤ) (j : ℕ) : Tc^[j] (-x) = -Tc^[j] x := by
  induction j with
  | zero => rfl
  | succ j ih =>
    rw [Function.iterate_succ_apply', Function.iterate_succ_apply', ih]
    unfold Tc; ring

theorem orbit_sync {q Y Z s : ℤ} (hs : s = 1 ∨ s = -1) (h : q ∣ Y - s * Z) (j : ℕ) :
    q ∣ Tc^[j] Y - s * Tc^[j] Z := by
  have := tc_iter_dvd_sub q Y (s * Z) h j
  rcases hs with rfl | rfl
  · simpa using this
  · rw [neg_one_mul, tc_iter_neg] at this
    rw [neg_one_mul]; exact this

theorem edge_sync {q n' ε δ X : ℤ} (hε : ε = 1 ∨ ε = -1) (hδ : δ = 1 ∨ δ = -1) (hq : q = 6 * n' + ε) (k : ℕ)
    (h : q ∣ Tc^[k] X - δ) (j : ℕ) : q ∣ Tc^[k + j] X + ε * δ * Tc^[j] (6 * n') := by
  have hεε : ε * ε = 1 := by rcases hε with rfl | rfl <;> norm_num
  have h1 := (base_align (Y := Tc^[k] X) (δ := δ) hεε hq).mp h
  have hs : -(ε * δ) = 1 ∨ -(ε * δ) = -1 := by
    rcases hε with rfl | rfl <;> rcases hδ with rfl | rfl <;> norm_num
  have h2 : q ∣ Tc^[k] X - (-(ε * δ)) * (6 * n') := by
    have : Tc^[k] X - (-(ε * δ)) * (6 * n') = Tc^[k] X + ε * δ * (6 * n') := by ring
    rw [this]; exact h1
  have h3 := orbit_sync hs h2 j
  rw [add_comm k j, Function.iterate_add_apply]
  have : Tc^[j] (Tc^[k] X) + ε * δ * Tc^[j] (6 * n') =
      Tc^[j] (Tc^[k] X) - (-(ε * δ)) * Tc^[j] (6 * n') := by ring
  rw [this]; exact h3

theorem basin_two {q : ℤ} (hq : Prime q) (X : ℤ) (K : ℕ) :
    q ∣ Tc^[K] X - 2 ↔ q ∣ X - 2 ∨ ∃ k < K, q ∣ Tc^[k] X + 1 := by
  induction K with
  | zero => simp
  | succ K ih =>
    rw [Function.iterate_succ_apply', T_sub_two]
    constructor
    · intro h
      rcases hq.dvd_or_dvd h with h | h
      · rcases ih.mp h with h' | ⟨k, hk, h'⟩
        · exact Or.inl h'
        · exact Or.inr ⟨k, by omega, h'⟩
      · exact Or.inr ⟨K, by omega, hq.dvd_of_dvd_pow h⟩
    · rintro (h | ⟨k, hk, h⟩)
      · exact dvd_mul_of_dvd_left (ih.mpr (Or.inl h)) _
      · rcases Nat.lt_succ_iff_lt_or_eq.mp hk with hk | rfl
        · exact dvd_mul_of_dvd_left (ih.mpr (Or.inr ⟨k, hk, h⟩)) _
        · exact dvd_mul_of_dvd_right (dvd_pow h (by norm_num)) _

theorem basin_neg_two {q : ℤ} (hq : Prime q) (X : ℤ) (K : ℕ) :
    q ∣ Tc^[K] X + 2 ↔ q ∣ X + 2 ∨ ∃ k < K, q ∣ Tc^[k] X - 1 := by
  induction K with
  | zero => simp
  | succ K ih =>
    rw [Function.iterate_succ_apply', T_add_two]
    constructor
    · intro h
      rcases hq.dvd_or_dvd h with h | h
      · rcases ih.mp h with h' | ⟨k, hk, h'⟩
        · exact Or.inl h'
        · exact Or.inr ⟨k, by omega, h'⟩
      · exact Or.inr ⟨K, by omega, hq.dvd_of_dvd_pow h⟩
    · rintro (h | ⟨k, hk, h⟩)
      · exact dvd_mul_of_dvd_left (ih.mpr (Or.inl h)) _
      · rcases Nat.lt_succ_iff_lt_or_eq.mp hk with hk | rfl
        · exact dvd_mul_of_dvd_left (ih.mpr (Or.inr ⟨k, hk, h⟩)) _
        · exact dvd_mul_of_dvd_right (dvd_pow h (by norm_num)) _

theorem edge_level (q : ℕ) [hp : Fact q.Prime] (h5 : 5 ≤ q) {n' ε : ℤ} (hε : ε = 1 ∨ ε = -1)
    (hq : (q : ℤ) = 6 * n' + ε) (X : ℤ) (K : ℕ) (hK : ¬ (3 : ℤ) ^ K ∣ n') (hX : ¬ (q : ℤ) ∣ X ^ 2 - 4) :
    (∃ k, (q : ℤ) ∣ Tc^[k] X - 1 ∨ (q : ℤ) ∣ Tc^[k] X + 1) ↔ (q : ℤ) ∣ Tc^[K] X ^ 2 - 4 := by
  have pq : Prime (q : ℤ) := Nat.prime_iff_prime_int.mp hp.out
  have e : Tc^[K] X ^ 2 - 4 = (Tc^[K] X - 2) * (Tc^[K] X + 2) := by ring
  have eX : X ^ 2 - 4 = (X - 2) * (X + 2) := by ring
  rw [e]
  constructor
  · rintro ⟨k, hk⟩
    have h3 : (3 : ℤ) ^ k ∣ n' := pair_gate_column q h5 X n' k (by
      rcases hε with rfl | rfl
      · exact Or.inr hq
      · exact Or.inl (by rw [hq]; ring)) hk
    have hkK : k < K := by
      by_contra hc
      exact hK ((pow_dvd_pow 3 (by omega)).trans h3)
    rcases hk with hk | hk
    · exact dvd_mul_of_dvd_right ((basin_neg_two pq X K).mpr (Or.inr ⟨k, hkK, hk⟩)) _
    · exact dvd_mul_of_dvd_left ((basin_two pq X K).mpr (Or.inr ⟨k, hkK, hk⟩)) _
  · intro h
    rcases pq.dvd_or_dvd h with h | h
    · rcases (basin_two pq X K).mp h with h' | ⟨k, -, h'⟩
      · exact absurd (by rw [eX]; exact dvd_mul_of_dvd_left h' _) hX
      · exact ⟨k, Or.inr h'⟩
    · rcases (basin_neg_two pq X K).mp h with h' | ⟨k, -, h'⟩
      · exact absurd (by rw [eX]; exact dvd_mul_of_dvd_right h' _) hX
      · exact ⟨k, Or.inl h'⟩

theorem tc_three_step {x u : ℤ} (b : ℕ) (hx : x = 3 ^ (b + 1) * u) (hu : ¬ (3 : ℤ) ∣ u) :
    Tc x = 3 ^ (b + 2) * (3 ^ (2 * b + 1) * u ^ 3 - u) ∧ ¬ (3 : ℤ) ∣ 3 ^ (2 * b + 1) * u ^ 3 - u := by
  refine ⟨by rw [hx]; unfold Tc; ring, ?_⟩
  intro h
  apply hu
  have e : u = 3 * (3 ^ (2 * b) * u ^ 3) - (3 ^ (2 * b + 1) * u ^ 3 - u) := by ring
  rw [e]; exact dvd_sub (dvd_mul_right _ _) h

theorem level_three_exact {n u : ℤ} (a : ℕ) (hn : n = 3 ^ a * u) (hu : ¬ (3 : ℤ) ∣ u) (k : ℕ) :
    ∃ w, Tc^[k] (6 * n) = 3 ^ (a + 1 + k) * w ∧ ¬ (3 : ℤ) ∣ w := by
  induction k with
  | zero =>
    refine ⟨2 * u, by rw [hn]; simp only [Function.iterate_zero, id, Nat.add_zero]; ring, ?_⟩
    intro h
    apply hu
    have e : u = 3 * u - 2 * u := by ring
    rw [e]; exact dvd_sub (dvd_mul_right _ _) h
  | succ k ih =>
    obtain ⟨w, hw, h3⟩ := ih
    obtain ⟨e, h3'⟩ := tc_three_step (x := Tc^[k] (6 * n)) (a + k) (by rw [hw]; ring) h3
    refine ⟨3 ^ (2 * (a + k) + 1) * w ^ 3 - w, ?_, h3'⟩
    rw [Function.iterate_succ_apply', e]; ring

/-- A twin base: `6n - 1` and `6n + 1` are prime. -/
def twinBase (n : ℤ) : Prop := Prime (6 * n - 1) ∧ Prime (6 * n + 1)

/-- An edge `n → n'`: a larger twin base one of whose members is a row of some level `k ≥ 1` of `n`. -/
def succEdge (n n' : ℤ) : Prop :=
  n < n' ∧ twinBase n' ∧ ∃ k : ℕ, 1 ≤ k ∧ ∃ q : ℤ, (q = 6 * n' - 1 ∨ q = 6 * n' + 1) ∧
    (q ∣ Tc^[k] (6 * n) - 1 ∨ q ∣ Tc^[k] (6 * n) + 1)

theorem tc_grow {x : ℤ} (h : 2 < x) (k : ℕ) : x + k ≤ Tc^[k] x := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Function.iterate_succ_apply']
    set y := Tc^[k] x
    have hy : 2 < y := by omega
    have hp : 0 ≤ (y - 3) * (y ^ 2 + 3 * y + 5) := mul_nonneg (by omega) (by nlinarith)
    have : y + 1 ≤ Tc y := by unfold Tc; nlinarith [hp]
    push_cast; omega

theorem leg_succ {n m : ℤ} (k : ℕ) (hk : 1 ≤ k) (hn : 1 ≤ n) (hm : Tc^[k] (6 * n) = 6 * m)
    (h1 : Prime (6 * m - 1)) (h2 : Prime (6 * m + 1)) : succEdge n m := by
  have g := tc_grow (x := 6 * n) (by omega) k
  refine ⟨by rw [hm] at g; omega, ⟨h1, h2⟩, k, hk, 6 * m + 1, Or.inr rfl, Or.inr (by rw [hm])⟩

theorem succ_unbounded (hs : ∀ n, twinBase n → ∃ n', succEdge n n') {n0 : ℤ} (h0 : twinBase n0) (N : ℤ) :
    ∃ n, N < n ∧ twinBase n := by
  have key : ∀ d : ℕ, ∀ n, twinBase n → N - n ≤ d → ∃ m, N < m ∧ twinBase m := by
    intro d
    induction d with
    | zero =>
      intro n hn hd
      obtain ⟨n', hlt, hn', -⟩ := hs n hn
      exact ⟨n', by omega, hn'⟩
    | succ d ih =>
      intro n hn hd
      obtain ⟨n', hlt, hn', -⟩ := hs n hn
      exact ih n' hn' (by push_cast at hd; omega)
  exact key (N - n0).toNat n0 h0 (Int.self_le_toNat _)

end LineS
