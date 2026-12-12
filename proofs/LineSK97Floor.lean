import LineSK96Sink

/-!
# Line S, K97: the floor walk

The floor of level `k` is `F_k = 6 * 3^k - 1`. A column `x` is above it when `3^k ≤ |x|` (`aboveFloor`). A prime
step (`pstep x z`) goes to the column `z` of a prime factor `p` of a composite member of `x` (`|1 - 6z| = |p|`). A
floor walk (`freach k`) is made of prime steps and mirrors, every column above the floor. A floor stop
(`floorStop k x`): above the floor, not a twin column, every prime step below the floor.

* `above_ne`, `floor_keep`: a column above the floor is nonzero; a walk that ends above the floor started above it.
* `pstep_creach`, `pstep_lt`: a prime step is a step of the reach graph, and it lowers the column.
* `floor_end`: from every column above the floor a floor walk ends at a twin column or at a floor stop.
  `maximal_end`: every maximal floor walk ends at one of the two. `freach_above`, `freach_creach`,
  `sink_no_pstep`.
* `floor_dichotomy`: no floor walk from `x` reaches a twin column iff every maximal floor walk from `x` ends at a floor
  stop. `tc_iter_ge`, `leg_above`: the leg column of level `k` of a base `n ≥ 1` is above the floor of level `k`.
  `leg_dichotomy`: `floorSink n k` fails iff every maximal floor walk from the leg column ends at a floor stop.
* F1. `slot_floor`: `slotRow n k` gives `floorSink n k`. `level_high`: `levelFree n` gives `highSink n`.
  `high_twin`: `highSink n` gives `twinUnb`. `twin_iff_reach`: `twinUnb` iff for every `N` some column `x ≠ 0` reaches
  no twin column below `N`.
* F3. `split_one`, `split_neg`: if `N ∣ ab - 1` and `a = ±1 mod N` then `b = ±1 mod N` (same sign). `class_floor`:
  `a = ±1 mod N`, `a ≠ ±1` gives `N - 1 ≤ |a|`. `slot_no_deep`: a number `s = 1 mod N` written `p * c` with `p = ±1 mod
  N` and `p, c ≠ ±1` has `(N - 1)^2 ≤ |s|`. `deep_slot`: for `6 ∣ N`, a column whose value is `±1 mod N` has its mirror
  slot `= 1 mod N`.
-/

namespace LineS

/-- Above the floor of level `k`. -/
def aboveFloor (k : ℕ) (x : ℤ) : Prop := (3 : ℤ) ^ k ≤ |x|

/-- A prime step: to the column of a prime factor of a composite member. -/
def pstep (x z : ℤ) : Prop :=
  ∃ p : ℤ, Prime p ∧ |1 - 6 * z| = |p| ∧
    ((p ∣ 1 + 6 * x ∧ ¬ Prime (1 + 6 * x)) ∨ (p ∣ 1 - 6 * x ∧ ¬ Prime (1 - 6 * x)))

/-- One step of a floor walk: a prime step or the mirror, landing above the floor. -/
def fstep (k : ℕ) (x z : ℤ) : Prop := (pstep x z ∨ z = -x) ∧ aboveFloor k z

/-- Floor walks of level `k`. -/
def freach (k : ℕ) : ℤ → ℤ → Prop := Relation.ReflTransGen (fstep k)

/-- A floor stop: above the floor, not a twin column, every prime step below the floor. -/
def floorStop (k : ℕ) (x : ℤ) : Prop :=
  aboveFloor k x ∧ ¬ sinkCol x ∧ ∀ z, pstep x z → ¬ aboveFloor k z

/-- A floor walk from the leg column of level `k` ends at a twin column above the floor. -/
def floorSink (n : ℤ) (k : ℕ) : Prop :=
  ∃ m, Tc^[k] (6 * n) = 6 * m ∧ ∃ y, freach k m y ∧ sinkCol y ∧ aboveFloor k y

/-- Twin columns of unbounded size reached from the leg columns of `n`. -/
def highSink (n : ℤ) : Prop :=
  ∀ N : ℤ, ∃ k : ℕ, ∃ m, Tc^[k] (6 * n) = 6 * m ∧ ∃ y, sinkCol y ∧ creach m y ∧ N < |y|

/-- The twin statement: twin columns of unbounded size. -/
def twinUnb : Prop := ∀ N : ℤ, ∃ y, sinkCol y ∧ N < |y|

theorem above_ne {k : ℕ} {x : ℤ} (h : aboveFloor k x) : x ≠ 0 := by
  intro h0
  unfold aboveFloor at h
  rw [h0, abs_zero] at h
  have := pow_pos (by norm_num : (0 : ℤ) < 3) k
  linarith

theorem floor_keep {k : ℕ} {x y : ℤ} (h : creach x y) (hy : aboveFloor k y) : aboveFloor k x :=
  le_trans hy (creach_col_le h)

theorem abs_dvd_of {z p M : ℤ} (he : |1 - 6 * z| = |p|) (hd : p ∣ M) : (1 - 6 * z) ∣ M := by
  rcases abs_eq_abs.1 he with e | e <;> rw [e]
  · exact hd
  · exact (neg_dvd).2 hd

theorem pstep_creach {x z : ℤ} (h : pstep x z) : creach x z := by
  obtain ⟨p, -, he, h | h⟩ := h
  · exact creach_step (abs_dvd_of he h.1)
  · exact creach_div (abs_dvd_of he h.1)

theorem pstep_lt_aux {x z p : ℤ} (hp : Prime p) (he : |1 - 6 * z| = |p|) (hd : p ∣ 1 + 6 * x)
    (hn : ¬ Prime (1 + 6 * x)) : |z| < |x| := by
  have hx : x ≠ 0 := by
    rintro rfl
    exact hp.not_isUnit (isUnit_of_dvd_one (by simpa using hd))
  obtain ⟨k0, hk⟩ := step_of_dvd (abs_dvd_of he hd)
  obtain ⟨z', hc, hz'⟩ := hk
  simp only [cwalk] at hz'
  subst hz'
  by_cases hk0 : k0 = 0
  · exfalso
    subst hk0
    have hzx : z' = -x := by unfold cplus at hc; linarith
    rw [hzx, show 1 - 6 * -x = 1 + 6 * x by ring] at he
    rcases abs_eq_abs.1 he with e | e
    · exact hn (e ▸ hp)
    · exact hn (e ▸ hp.neg)
  · have hb := step_col_bound hc hk0
    have h1 : 1 ≤ |x| := Int.one_le_abs hx
    linarith

theorem pstep_lt {x z : ℤ} (h : pstep x z) : |z| < |x| := by
  obtain ⟨p, hp, he, h | h⟩ := h
  · exact pstep_lt_aux hp he h.1 h.2
  · have hd : p ∣ 1 + 6 * -x := by rw [show 1 + 6 * -x = 1 - 6 * x by ring]; exact h.1
    have hn : ¬ Prime (1 + 6 * -x) := by rw [show 1 + 6 * -x = 1 - 6 * x by ring]; exact h.2
    have := pstep_lt_aux hp he hd hn
    rwa [abs_neg] at this

theorem sink_no_pstep {y z : ℤ} (hs : sinkCol y) : ¬ pstep y z := by
  obtain ⟨-, h1, h2⟩ := hs
  rintro ⟨p, -, -, h | h⟩
  · exact h.2 h2
  · exact h.2 h1

theorem freach_above {k : ℕ} {x y : ℤ} (hx : aboveFloor k x) (h : freach k x y) : aboveFloor k y := by
  induction h with
  | refl => exact hx
  | tail _ hs _ => exact hs.2

theorem freach_creach {k : ℕ} {x y : ℤ} (h : freach k x y) : creach x y := by
  induction h with
  | refl => exact creach_refl _
  | tail _ hs ih =>
    rcases hs.1 with hp | e
    · exact creach_trans ih (pstep_creach hp)
    · rw [e]; exact creach_trans ih (creach_mirror _)

theorem floor_end_aux (k : ℕ) : ∀ (n : ℕ) (x : ℤ), x.natAbs = n → aboveFloor k x →
    ∃ y, freach k x y ∧ (sinkCol y ∨ floorStop k y) := by
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro x hxn hx
    by_cases hs : sinkCol x
    · exact ⟨x, Relation.ReflTransGen.refl, Or.inl hs⟩
    by_cases h : ∃ z, pstep x z ∧ aboveFloor k z
    · obtain ⟨z, hz, ha⟩ := h
      have hlt := pstep_lt hz
      have hzn : z.natAbs < n := by
        rw [← hxn]
        rw [Int.abs_eq_natAbs, Int.abs_eq_natAbs] at hlt
        exact_mod_cast hlt
      obtain ⟨y, hy, hend⟩ := ih _ hzn z rfl ha
      exact ⟨y, Relation.ReflTransGen.head ⟨Or.inl hz, ha⟩ hy, hend⟩
    · exact ⟨x, Relation.ReflTransGen.refl, Or.inr ⟨hx, hs, fun z hz ha => h ⟨z, hz, ha⟩⟩⟩

theorem floor_end {k : ℕ} {x : ℤ} (hx : aboveFloor k x) :
    ∃ y, freach k x y ∧ (sinkCol y ∨ floorStop k y) :=
  floor_end_aux k _ x rfl hx

theorem maximal_end {k : ℕ} {x y : ℤ} (hx : aboveFloor k x) (hy : freach k x y)
    (hmax : ∀ z, pstep y z → ¬ aboveFloor k z) : sinkCol y ∨ floorStop k y := by
  by_cases hs : sinkCol y
  · exact Or.inl hs
  · exact Or.inr ⟨freach_above hx hy, hs, hmax⟩

theorem floor_dichotomy {k : ℕ} {x : ℤ} (hx : aboveFloor k x) :
    (¬ ∃ y, freach k x y ∧ sinkCol y) ↔
      ∀ y, freach k x y → (∀ z, pstep y z → ¬ aboveFloor k z) → floorStop k y := by
  constructor
  · intro hno y hy hmax
    exact ⟨freach_above hx hy, fun hs => hno ⟨y, hy, hs⟩, hmax⟩
  · rintro hall ⟨y, hy, hs⟩
    exact (hall y hy (fun z hz => absurd hz (sink_no_pstep hs))).2.1 hs

theorem tc_iter_ge (k : ℕ) : ∀ X : ℤ, 6 ≤ X → 6 ≤ Tc^[k] X ∧ 3 ^ k * X ≤ Tc^[k] X := by
  induction k with
  | zero => intro X hX; simp; exact hX
  | succ k ih =>
    intro X hX
    obtain ⟨h6, h3⟩ := ih X hX
    rw [Function.iterate_succ_apply']
    generalize Tc^[k] X = Y at h6 h3
    unfold Tc
    have hY : 3 * Y ≤ Y ^ 3 - 3 * Y := by
      nlinarith [mul_nonneg (by linarith : (0 : ℤ) ≤ Y) (by nlinarith : (0 : ℤ) ≤ Y ^ 2 - 6)]
    have e : (3 : ℤ) ^ (k + 1) * X = 3 * (3 ^ k * X) := by ring
    constructor <;> linarith

theorem leg_above {n m : ℤ} {k : ℕ} (hn : 1 ≤ n) (hm : Tc^[k] (6 * n) = 6 * m) : aboveFloor k m := by
  obtain ⟨-, h⟩ := tc_iter_ge k (6 * n) (by omega)
  rw [hm] at h
  have hp : (0 : ℤ) ≤ 3 ^ k := by positivity
  have : (3 : ℤ) ^ k ≤ m := by nlinarith
  unfold aboveFloor
  exact le_trans this (le_abs_self m)

theorem leg_dichotomy {n m : ℤ} {k : ℕ} (hn : 1 ≤ n) (hm : Tc^[k] (6 * n) = 6 * m) :
    ¬ floorSink n k ↔ ∀ y, freach k m y → (∀ z, pstep y z → ¬ aboveFloor k z) → floorStop k y := by
  have hab := leg_above hn hm
  rw [← floor_dichotomy hab]
  constructor
  · rintro hno ⟨y, hy, hs⟩
    exact hno ⟨m, hm, y, hy, hs, freach_above hab hy⟩
  · rintro hno ⟨m', hm', y, hy, hs, -⟩
    have : m' = m := by rw [hm] at hm'; omega
    subst this
    exact hno ⟨y, hy, hs⟩

theorem slot_floor {n : ℤ} {k : ℕ} (hs : slotRow n k) : floorSink n k := by
  obtain ⟨y, h1, h2, hd⟩ := hs
  obtain ⟨m, hm⟩ := level_six (dvd_mul_right 6 n) k
  have hsize : (3 : ℤ) ^ k ≤ |y| := col_size h1 hd
  have hy0 : y ≠ 0 := above_ne hsize
  have hsink : sinkCol y := ⟨hy0, h1, h2⟩
  refine ⟨m, hm, ?_⟩
  rw [hm] at hd
  rcases hd with hd | hd
  · have hd' : (1 - 6 * y) ∣ 1 - 6 * m := by
      rw [show 1 - 6 * m = -(6 * m - 1) by ring]; exact (dvd_neg).2 hd
    by_cases hp : Prime (1 - 6 * m)
    · rcases prime_dvd_cases hp hd' with e | e | e | e
      · exact absurd (by omega : y = 0) hy0
      · omega
      · have : y = m := by omega
        subst this
        exact ⟨y, Relation.ReflTransGen.refl, hsink, hsize⟩
      · omega
    · exact ⟨y, Relation.ReflTransGen.single ⟨Or.inl ⟨1 - 6 * y, h1, rfl, Or.inr ⟨hd', hp⟩⟩, hsize⟩,
        hsink, hsize⟩
  · have hd' : (1 - 6 * y) ∣ 1 + 6 * m := by rw [show 1 + 6 * m = 6 * m + 1 by ring]; exact hd
    by_cases hp : Prime (1 + 6 * m)
    · rcases prime_dvd_cases hp hd' with e | e | e | e
      · exact absurd (by omega : y = 0) hy0
      · omega
      · have : y = -m := by omega
        subst this
        exact ⟨-m, Relation.ReflTransGen.single ⟨Or.inr rfl, hsize⟩, hsink, hsize⟩
      · omega
    · exact ⟨y, Relation.ReflTransGen.single ⟨Or.inl ⟨1 - 6 * y, h1, rfl, Or.inl ⟨hd', hp⟩⟩, hsize⟩,
        hsink, hsize⟩

theorem level_high {n : ℤ} (h : levelFree n) : highSink n := by
  intro N
  obtain ⟨k, hK, -, y, h1, h2, hd⟩ := h N.toNat
  obtain ⟨m, hm⟩ := level_six (dvd_mul_right 6 n) k
  have hsize : (3 : ℤ) ^ k ≤ |y| := col_size h1 hd
  have hN : N < (3 : ℤ) ^ k := by
    have a := nat_lt_three_pow N.toNat
    have b : (3 : ℤ) ^ N.toNat ≤ 3 ^ k := pow_le_pow_right₀ (by norm_num) hK
    have c : N ≤ (N.toNat : ℤ) := Int.self_le_toNat N
    linarith
  refine ⟨k, m, hm, y, ⟨above_ne hsize, h1, h2⟩, ?_, by linarith⟩
  rw [hm] at hd
  refine (leg_rows_reach (Y := 6 * m) (m := m) (z := y) rfl ?_).1
  rcases hd with hd | hd
  · right; exact (dvd_neg).2 hd
  · left; exact hd

theorem high_twin {n : ℤ} (h : highSink n) : twinUnb := by
  intro N
  obtain ⟨k, m, -, y, hy, -, hN⟩ := h N
  exact ⟨y, hy, hN⟩

theorem twin_iff_reach :
    twinUnb ↔ ∀ N : ℤ, ∃ x : ℤ, x ≠ 0 ∧ ∀ y, creach x y → sinkCol y → N ≤ |y| := by
  constructor
  · intro h N
    obtain ⟨y0, hy0, hN⟩ := h N
    refine ⟨y0, hy0.1, fun y hy hs => ?_⟩
    rcases sink_closed hy0 hy with e | e | e
    · rw [e]; exact le_of_lt hN
    · rw [e, abs_neg]; exact le_of_lt hN
    · exact absurd e hs.1
  · intro h N
    obtain ⟨x, hx, hall⟩ := h (N + 1)
    obtain ⟨y, hy, hxy, -⟩ := twin_sink hx
    exact ⟨y, hy, by have := hall y hxy hy; linarith⟩

theorem split_one {N a b : ℤ} (hs : N ∣ a * b - 1) (ha : N ∣ a - 1) : N ∣ b - 1 := by
  have e : b - 1 = (a * b - 1) - (a - 1) * b := by ring
  rw [e]
  exact dvd_sub hs (dvd_mul_of_dvd_left ha b)

theorem split_neg {N a b : ℤ} (hs : N ∣ a * b - 1) (ha : N ∣ a + 1) : N ∣ b + 1 := by
  have e : b + 1 = (a + 1) * b - (a * b - 1) := by ring
  rw [e]
  exact dvd_sub (dvd_mul_of_dvd_left ha b) hs

theorem class_floor {N a : ℤ} (ha1 : a ≠ 1) (ha2 : a ≠ -1) (h : N ∣ a - 1 ∨ N ∣ a + 1) : N - 1 ≤ |a| := by
  rcases h with h | h
  · have := Int.le_of_dvd (abs_pos.2 (sub_ne_zero.2 ha1)) ((dvd_abs _ _).2 h)
    rcases abs_cases (a - 1) with ⟨e, _⟩ | ⟨e, _⟩ <;> rcases abs_cases a with ⟨f, _⟩ | ⟨f, _⟩ <;> linarith
  · have hne : a + 1 ≠ 0 := by omega
    have := Int.le_of_dvd (abs_pos.2 hne) ((dvd_abs _ _).2 h)
    rcases abs_cases (a + 1) with ⟨e, _⟩ | ⟨e, _⟩ <;> rcases abs_cases a with ⟨f, _⟩ | ⟨f, _⟩ <;> linarith

theorem slot_no_deep {N s p c : ℤ} (hN : 1 ≤ N) (hs1 : N ∣ s - 1) (hsc : s = p * c)
    (hp : N ∣ p - 1 ∨ N ∣ p + 1) (hp1 : p ≠ 1) (hp2 : p ≠ -1) (hc1 : c ≠ 1) (hc2 : c ≠ -1) :
    (N - 1) ^ 2 ≤ |s| := by
  have hs1' : N ∣ p * c - 1 := hsc ▸ hs1
  have hc : N ∣ c - 1 ∨ N ∣ c + 1 := by
    rcases hp with hp | hp
    · exact Or.inl (split_one hs1' hp)
    · exact Or.inr (split_neg hs1' hp)
  have hpf := class_floor hp1 hp2 hp
  have hcf := class_floor hc1 hc2 hc
  have hm := mul_le_mul hpf hcf (by linarith) (abs_nonneg p)
  rw [hsc, abs_mul]
  nlinarith

theorem deep_slot {N z : ℤ} (h6 : 6 ∣ N) (h : N ∣ (1 - 6 * z) - 1 ∨ N ∣ (1 - 6 * z) + 1) :
    N ∣ (1 + 6 * z) - 1 := by
  rcases h with h | h
  · have e : (1 + 6 * z) - 1 = -((1 - 6 * z) - 1) := by ring
    rw [e]; exact (dvd_neg).2 h
  · exfalso
    have : (6 : ℤ) ∣ (1 - 6 * z) + 1 := dvd_trans h6 h
    omega

/-- `floorSink` at unboundedly many levels. -/
def floorFree (n : ℤ) : Prop := ∀ K : ℕ, ∃ k : ℕ, K ≤ k ∧ floorSink n k

theorem level_floor {n : ℤ} (h : levelFree n) : floorFree n := by
  intro K
  obtain ⟨k, hK, -, hs⟩ := h K
  exact ⟨k, hK, slot_floor hs⟩

theorem floor_high {n : ℤ} (h : floorFree n) : highSink n := by
  intro N
  obtain ⟨k, hK, m, hm, y, hy, hs, ha⟩ := h N.toNat
  have hN : N < (3 : ℤ) ^ k := by
    have a := nat_lt_three_pow N.toNat
    have b : (3 : ℤ) ^ N.toNat ≤ 3 ^ k := pow_le_pow_right₀ (by norm_num) hK
    have c : N ≤ (N.toNat : ℤ) := Int.self_le_toNat N
    linarith
  exact ⟨k, m, hm, y, hs, freach_creach hy, by unfold aboveFloor at ha; linarith⟩

theorem col_of_prime {q : ℕ} (hq : q.Prime) (h5 : 5 ≤ q) {P : ℤ} (hF : 6 * P - 1 ≤ (q : ℤ)) :
    ∃ z : ℤ, |1 - 6 * z| = q ∧ P ≤ |z| := by
  have h2 : ¬ (2 ∣ q) := by
    intro h
    rcases hq.eq_one_or_self_of_dvd 2 h with e | e <;> omega
  have h3 : ¬ (3 ∣ q) := by
    intro h
    rcases hq.eq_one_or_self_of_dvd 3 h with e | e <;> omega
  have hm : q % 6 = 1 ∨ q % 6 = 5 := by omega
  obtain ⟨z, hz⟩ : ∃ z : ℤ, 1 - 6 * z = q ∨ 1 - 6 * z = -(q : ℤ) := by
    rcases hm with hm | hm
    · exact ⟨(1 - q) / 6, Or.inl (by omega)⟩
    · exact ⟨(1 + q) / 6, Or.inr (by omega)⟩
  have habs : |1 - 6 * z| = q := by
    rcases hz with hz | hz <;> rw [hz]
    · exact abs_of_nonneg (by positivity)
    · rw [abs_neg]; exact abs_of_nonneg (by positivity)
  refine ⟨z, habs, ?_⟩
  rw [← habs] at hF
  rcases abs_cases z with ⟨a, _⟩ | ⟨a, _⟩ <;> rcases abs_cases (1 - 6 * z) with ⟨b, _⟩ | ⟨b, _⟩ <;>
    rw [a] <;> rw [b] at hF <;> omega

theorem leg_step {n m : ℤ} {k : ℕ} (hn : 1 ≤ n) (hm : Tc^[k] (6 * n) = 6 * m) (hs : ¬ sinkCol m) :
    ∃ z, pstep m z ∧ aboveFloor k z := by
  have hab := leg_above hn hm
  have hm0 := above_ne hab
  have hm1 : 1 ≤ m := by
    have := (tc_iter_ge k (6 * n) (by omega)).1
    rw [hm] at this; omega
  have hpow : (1 : ℤ) ≤ 3 ^ k := one_le_pow₀ (by norm_num)
  by_cases h1 : Prime (1 + 6 * m)
  · have h2 : ¬ Prime (1 - 6 * m) := fun h2 => hs ⟨hm0, h2, h1⟩
    obtain ⟨N, hN⟩ : ∃ N : ℕ, N = (1 - 6 * m).natAbs := ⟨_, rfl⟩
    have hN5 : 5 ≤ N := by omega
    have hq : (N.minFac).Prime := Nat.minFac_prime (by omega)
    have hqd : ((N.minFac : ℕ) : ℤ) ∣ 1 - 6 * m := Int.natCast_dvd.2 (hN ▸ Nat.minFac_dvd N)
    have : Fact (N.minFac).Prime := ⟨hq⟩
    have hF := prime_floor N.minFac n k (Or.inl (by
      rw [hm, show 6 * m - 1 = -(1 - 6 * m) by ring]; exact (dvd_neg).2 hqd))
    have h5 : 5 ≤ N.minFac := by
      have : (5 : ℤ) ≤ N.minFac := by linarith
      exact_mod_cast this
    obtain ⟨z, hz, hzF⟩ := col_of_prime hq h5 hF
    refine ⟨z, ⟨(N.minFac : ℤ), Nat.prime_iff_prime_int.1 hq, ?_, Or.inr ⟨hqd, h2⟩⟩, hzF⟩
    rw [hz]; exact (abs_of_nonneg (Nat.cast_nonneg _)).symm
  · obtain ⟨N, hN⟩ : ∃ N : ℕ, N = (1 + 6 * m).natAbs := ⟨_, rfl⟩
    have hN5 : 5 ≤ N := by omega
    have hq : (N.minFac).Prime := Nat.minFac_prime (by omega)
    have hqd : ((N.minFac : ℕ) : ℤ) ∣ 1 + 6 * m := Int.natCast_dvd.2 (hN ▸ Nat.minFac_dvd N)
    have : Fact (N.minFac).Prime := ⟨hq⟩
    have hF := prime_floor N.minFac n k (Or.inr (by rw [hm, add_comm]; exact hqd))
    have h5 : 5 ≤ N.minFac := by
      have : (5 : ℤ) ≤ N.minFac := by linarith
      exact_mod_cast this
    obtain ⟨z, hz, hzF⟩ := col_of_prime hq h5 hF
    refine ⟨z, ⟨(N.minFac : ℤ), Nat.prime_iff_prime_int.1 hq, ?_, Or.inl ⟨hqd, h1⟩⟩, hzF⟩
    rw [hz]; exact (abs_of_nonneg (Nat.cast_nonneg _)).symm

theorem leg_not_stop {n m : ℤ} {k : ℕ} (hn : 1 ≤ n) (hm : Tc^[k] (6 * n) = 6 * m) : ¬ floorStop k m := by
  rintro ⟨-, hs, hall⟩
  obtain ⟨z, hz, ha⟩ := leg_step hn hm hs
  exact hall z hz ha

end LineS