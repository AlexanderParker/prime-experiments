import LineSK49Turn

/-!
# Line S, K50: the walk of the turn from row to row

The arrow `r → r'`: `r'` is a row (a prime `≥ 5`) dividing `r* - 2`, that is `r - 2` for `r ≡ 1 (mod 6)` and `r + 2` for
`r ≡ 5 (mod 6)`.  By K49 (`own_turn_lands`) this is the landing of row `r`'s own column in row `r'`'s replay under the
turn.

* `row_mod6`, `arrow_signed`: the arrow in natural numbers and in signed rows.
* `arrow_exists`: every row has an arrow.
* `arrow_down_one`, `arrow_down_five`, `arrow_up`, `not_twin_down`: every arrow goes down, except the arrow from the
  lower member of a twin pair to the upper one.
* `twin_arrow_lower`, `twin_arrow_upper`: the rows of a twin pair have one arrow each, to each other.
* `walk_ends`: every walk reaches a row of a twin pair.
* `twin_pair_closed`, `closed_has_twin`, `twin_minimal`, `minimal_is_twin`: the minimal closed sets of rows are the
  twin pairs.
* `turn_multiplier`, `landing_own`, `arrows_of_multiplier`: the turn sends `k_r` to the own column of the multiplier
  `2 - r*`; the landing tooth is the own column of the cofactor multiplier; the arrows of the row `2 - u` are the rows
  of `u`.
* `prime_open`: a prime is open at every cut below it.
-/

namespace LineS

def arrow (r r' : ℕ) : Prop :=
  r'.Prime ∧ 5 ≤ r' ∧ ((r % 6 = 1 ∧ r' ∣ r - 2) ∨ (r % 6 = 5 ∧ r' ∣ r + 2))

def twinMember (r : ℕ) : Prop :=
  r.Prime ∧ ((r % 6 = 5 ∧ (r + 2).Prime) ∨ (r % 6 = 1 ∧ (r - 2).Prime))

def closedSet (S : Set ℕ) : Prop := ∀ r ∈ S, ∀ r', arrow r r' → r' ∈ S

theorem row_mod6 {r : ℕ} (hr : r.Prime) (h5 : 5 ≤ r) : r % 6 = 1 ∨ r % 6 = 5 := by
  have h2 : ¬ 2 ∣ r := fun h => by
    have := (Nat.prime_dvd_prime_iff_eq Nat.prime_two hr).mp h
    omega
  have h3 : ¬ 3 ∣ r := fun h => by
    have := (Nat.prime_dvd_prime_iff_eq Nat.prime_three hr).mp h
    omega
  omega

theorem arrow_signed {r r' : ℕ} {rs : ℤ} (h5 : 5 ≤ r) (hrs : rs.natAbs = r) (h6 : rs % 6 = 1) :
    (r' : ℤ) ∣ rs - 2 ↔ ((r % 6 = 1 ∧ r' ∣ r - 2) ∨ (r % 6 = 5 ∧ r' ∣ r + 2)) := by
  rcases Int.natAbs_eq rs with h | h <;> rw [hrs] at h
  · have hm : r % 6 = 1 := by omega
    have e : rs - 2 = ((r - 2 : ℕ) : ℤ) := by omega
    rw [e, Int.natCast_dvd_natCast]
    constructor
    · intro hd
      exact Or.inl ⟨hm, hd⟩
    · rintro (⟨-, hd⟩ | ⟨h', -⟩)
      · exact hd
      · omega
  · have hm : r % 6 = 5 := by omega
    have e : rs - 2 = -((r + 2 : ℕ) : ℤ) := by push_cast; omega
    rw [e, dvd_neg, Int.natCast_dvd_natCast]
    constructor
    · intro hd
      exact Or.inr ⟨hm, hd⟩
    · rintro (⟨h', -⟩ | ⟨-, hd⟩)
      · omega
      · exact hd

theorem row_factor {n : ℕ} (hn6 : n % 6 = 1 ∨ n % 6 = 5) (hn1 : n ≠ 1) :
    n.minFac.Prime ∧ 5 ≤ n.minFac ∧ n.minFac ∣ n := by
  have hp := Nat.minFac_prime hn1
  have hd := Nat.minFac_dvd n
  refine ⟨hp, ?_, hd⟩
  have h2 : n.minFac ≠ 2 := by
    intro h
    rw [h] at hd
    omega
  have h3 : n.minFac ≠ 3 := by
    intro h
    rw [h] at hd
    omega
  have h4 : n.minFac ≠ 4 := by
    intro h
    rw [h] at hp
    norm_num at hp
  have := hp.two_le
  omega

theorem arrow_exists {r : ℕ} (hr : r.Prime) (h5 : 5 ≤ r) : ∃ r', arrow r r' := by
  rcases row_mod6 hr h5 with h | h
  · obtain ⟨hp, hp5, hd⟩ := row_factor (n := r - 2) (by omega) (by omega)
    exact ⟨_, hp, hp5, Or.inl ⟨h, hd⟩⟩
  · obtain ⟨hp, hp5, hd⟩ := row_factor (n := r + 2) (by omega) (by omega)
    exact ⟨_, hp, hp5, Or.inr ⟨h, hd⟩⟩

theorem arrow_down_one {r r' : ℕ} (ha : arrow r r') (h1 : r % 6 = 1) (h5 : 5 ≤ r) : r' ≤ r - 2 := by
  rcases ha.2.2 with ⟨-, hd⟩ | ⟨h', -⟩
  · exact Nat.le_of_dvd (by omega) hd
  · omega

theorem arrow_down_five {r r' : ℕ} (ha : arrow r r') (h5' : r % 6 = 5) : r' = r + 2 ∨ 5 * r' ≤ r + 2 := by
  rcases ha.2.2 with ⟨h', -⟩ | ⟨-, ⟨m, hm⟩⟩
  · omega
  · have hm0 : m ≠ 0 := by
      rintro rfl
      omega
    by_cases hm1 : m = 1
    · subst hm1
      left
      omega
    · right
      have h2 : ¬ 2 ∣ m := by
        rintro ⟨k, rfl⟩
        have : r + 2 = 2 * (r' * k) := by rw [hm]; ring
        omega
      have h3 : ¬ 3 ∣ m := by
        rintro ⟨k, rfl⟩
        have : r + 2 = 3 * (r' * k) := by rw [hm]; ring
        omega
      have hm5 : 5 ≤ m := by omega
      rw [hm]
      nlinarith

theorem arrow_up {r r' : ℕ} (ha : arrow r r') (h5 : 5 ≤ r) (hlt : r < r') :
    r % 6 = 5 ∧ r' = r + 2 := by
  rcases ha.2.2 with ⟨h1, -⟩ | ⟨h1, -⟩
  · have := arrow_down_one ha h1 h5
    omega
  · rcases arrow_down_five ha h1 with h | h
    · exact ⟨h1, h⟩
    · omega

theorem not_twin_down {r r' : ℕ} (hr : r.Prime) (h5 : 5 ≤ r) (hnt : ¬ twinMember r) (ha : arrow r r') :
    r' < r := by
  rcases ha.2.2 with ⟨h1, -⟩ | ⟨h1, -⟩
  · have := arrow_down_one ha h1 h5
    omega
  · rcases arrow_down_five ha h1 with h | h
    · exfalso
      apply hnt
      exact ⟨hr, Or.inl ⟨h1, h ▸ ha.1⟩⟩
    · omega

theorem twin_arrow_lower {p r' : ℕ} (hp6 : p % 6 = 5) (hp2 : (p + 2).Prime) :
    arrow p r' ↔ r' = p + 2 := by
  constructor
  · rintro ⟨hr', -, ⟨h, -⟩ | ⟨-, hd⟩⟩
    · omega
    · exact (Nat.prime_dvd_prime_iff_eq hr' hp2).mp hd
  · rintro rfl
    exact ⟨hp2, by omega, Or.inr ⟨hp6, dvd_refl _⟩⟩

theorem twin_arrow_upper {p r' : ℕ} (hp : p.Prime) (h5 : 5 ≤ p) (hp6 : p % 6 = 5) :
    arrow (p + 2) r' ↔ r' = p := by
  have e : p + 2 - 2 = p := by omega
  constructor
  · rintro ⟨hr', -, ⟨-, hd⟩ | ⟨h, -⟩⟩
    · rw [e] at hd
      exact (Nat.prime_dvd_prime_iff_eq hr' hp).mp hd
    · omega
  · rintro rfl
    exact ⟨hp, h5, Or.inl ⟨by omega, by rw [e]⟩⟩

theorem walk_ends (w : ℕ → ℕ) (hw0 : (w 0).Prime) (h50 : 5 ≤ w 0) (hw : ∀ i, arrow (w i) (w (i + 1))) :
    ∃ i, twinMember (w i) := by
  by_contra hne
  simp only [not_exists] at hne
  have hrow : ∀ i, (w i).Prime ∧ 5 ≤ w i := by
    intro i
    cases i with
    | zero => exact ⟨hw0, h50⟩
    | succ n => exact ⟨(hw n).1, (hw n).2.1⟩
  have hdec : ∀ i, w (i + 1) < w i := fun i => not_twin_down (hrow i).1 (hrow i).2 (hne i) (hw i)
  have hb : ∀ i, w i + i ≤ w 0 := by
    intro i
    induction i with
    | zero => simp
    | succ n ih =>
      have := hdec n
      omega
  have := hb (w 0 + 1)
  omega

theorem twin_pair_closed {p : ℕ} (hp : p.Prime) (h5 : 5 ≤ p) (hp6 : p % 6 = 5) (hp2 : (p + 2).Prime) :
    closedSet {p, p + 2} := by
  intro r hr r' ha
  rcases hr with rfl | hr
  · rw [(twin_arrow_lower hp6 hp2).mp ha]
    exact Or.inr rfl
  · rw [Set.mem_singleton_iff] at hr
    subst hr
    rw [(twin_arrow_upper hp h5 hp6).mp ha]
    exact Or.inl rfl

theorem closed_has_twin {S : Set ℕ} (hS : closedSet S) :
    ∀ r, r ∈ S → r.Prime → 5 ≤ r →
      ∃ p, p.Prime ∧ 5 ≤ p ∧ p % 6 = 5 ∧ (p + 2).Prime ∧ p ∈ S ∧ p + 2 ∈ S := by
  intro r
  induction r using Nat.strong_induction_on with
  | _ r ih =>
    intro hrS hr h5
    by_cases ht : twinMember r
    · rcases ht.2 with ⟨h6, hp2⟩ | ⟨h6, hp2⟩
      · exact ⟨r, hr, h5, h6, hp2, hrS, hS r hrS _ ((twin_arrow_lower h6 hp2).mpr rfl)⟩
      · have e : r - 2 + 2 = r := by omega
        have h5' : 5 ≤ r - 2 := by
          have := hp2.two_le
          rcases row_mod6 hr h5 with h | h <;> omega
        have hin : r - 2 ∈ S := hS r hrS _ ⟨hp2, h5', Or.inl ⟨h6, dvd_refl _⟩⟩
        exact ⟨r - 2, hp2, h5', by omega, by rw [e]; exact hr, hin, by rw [e]; exact hrS⟩
    · obtain ⟨r', ha⟩ := arrow_exists hr h5
      exact ih r' (not_twin_down hr h5 ht ha) (hS r hrS r' ha) ha.1 ha.2.1

theorem twin_minimal {p : ℕ} (hp : p.Prime) (h5 : 5 ≤ p) (hp6 : p % 6 = 5) (hp2 : (p + 2).Prime)
    {T : Set ℕ} (hT : T ⊆ {p, p + 2}) (hne : T.Nonempty) (hc : closedSet T) : T = {p, p + 2} := by
  obtain ⟨y, hy⟩ := hne
  have both : p ∈ T ∧ p + 2 ∈ T := by
    rcases hT hy with rfl | h
    · exact ⟨hy, hc _ hy _ ((twin_arrow_lower hp6 hp2).mpr rfl)⟩
    · rw [Set.mem_singleton_iff] at h
      subst h
      exact ⟨hc _ hy _ ((twin_arrow_upper hp h5 hp6).mpr rfl), hy⟩
  apply Set.Subset.antisymm hT
  intro z hz
  rcases hz with rfl | hz
  · exact both.1
  · rw [Set.mem_singleton_iff] at hz
    subst hz
    exact both.2

theorem minimal_is_twin {S : Set ℕ} (hS : closedSet S) (hrows : ∀ r ∈ S, r.Prime ∧ 5 ≤ r)
    (hne : S.Nonempty) (hmin : ∀ T ⊆ S, T.Nonempty → closedSet T → T = S) :
    ∃ p, p.Prime ∧ p % 6 = 5 ∧ (p + 2).Prime ∧ S = {p, p + 2} := by
  obtain ⟨r, hr⟩ := hne
  obtain ⟨p, hp, h5, hp6, hp2, hpS, hp2S⟩ := closed_has_twin hS r hr (hrows r hr).1 (hrows r hr).2
  refine ⟨p, hp, hp6, hp2, (hmin {p, p + 2} ?_ ⟨p, Or.inl rfl⟩ (twin_pair_closed hp h5 hp6 hp2)).symm⟩
  intro z hz
  rcases hz with rfl | hz
  · exact hpS
  · rw [Set.mem_singleton_iff] at hz
    subst hz
    exact hp2S

theorem turn_multiplier {rs kr u ku : ℤ} (hr : rs = 1 - 6 * kr) (hu : u = 2 - rs) (hk : u = 1 - 6 * ku) :
    ku = -kr := by
  omega

theorem landing_own {rs kr rs' kr' w kw : ℤ} (hr : rs = 1 - 6 * kr) (hr' : rs' = 1 - 6 * kr')
    (hw : w = 1 - 6 * kw) (hu : 2 - rs = rs' * w) : -kr = kr' + rs' * kw ∧ 6 * kw - 1 = -w := by
  have e : rs' * w = rs' - 6 * (rs' * kw) := by rw [hw]; ring
  rw [e] at hu
  refine ⟨?_, by omega⟩
  generalize rs' * kw = P at hu ⊢
  omega

theorem arrows_of_multiplier {rs u : ℤ} (hu : rs = 2 - u) (r' : ℤ) : r' ∣ rs - 2 ↔ r' ∣ u := by
  rw [show rs - 2 = -u by rw [hu]; ring, dvd_neg]

theorem prime_open {c p : ℕ} (hp : p.Prime) (hc : c < p) : openc c p := by
  intro r hr h5 hrc hd
  have := (Nat.prime_dvd_prime_iff_eq hr hp).mp hd
  omega

end LineS
