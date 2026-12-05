import LineSK4ThmFZ

/-!
# Line S, K9: D1, PH0, the need identity, E, R1 (session 51); M1 and PAIR(1) (session 52)

Rows as in K1, `c rs S` the probability that every column of `S` is struck (K3).

* `noShare_tooth_adj`, `noShare_twin_adj`: no phase strikes two adjacent columns (one tooth, rows
  `p ≥ 2`; two teeth, primes `p ≥ 5`).  `D1_tooth`, `D1_twin`: `c {x, x+1} ≤ c {x} c {x+1}`.
* `PH0`: adding a row strikes `S` at least as often: `c rs S ≤ c (r :: rs) S`; so a phase that strikes
  no column of `S` has conditional weight at most its share.
* `need_identity`: `P(S struck, r strikes y) - π P(S struck)` is carried by the phase vectors of the
  other rows that leave a column of `S` open.
* `E_bound`: `P(S struck, y open) ≥ d_up · E_low[c_up(S') · 1(low misses y)]`.
* `R1`: the recursion of `Δ_R(S) = c(S) c({y}) - c(S ∪ {y})` through one row.
* `Ex_open2`, `pair_tooth`: the pair law, `P(x, x + j open) = ∏ (p - 2 + [p ∣ j]) / p`.
* `M1_exact`, `M1_le`: one tooth, `Σ_(j ≤ L) ∏_p ((1 - 2/p) + [p ∣ j]/p)
  = Σ_(t ⊆ S) (∏_t 1/p)(∏_(S∖t) (1 - 2/p)) ⌊L / ∏ t⌋ ≤ L ∏ (1 - 1/p)^2`.
* `M1_multiples`: the pairs a multiple of a prime `r ∉ S` apart are at most `1/r` of all.
* `ranges_sum`, `PAIR_one`: summed over the ranges, the pair sum at the distance `2r` is at most `1/r`
  of the whole pair sum.
-/

open Finset

namespace LineS

section general

variable {β α : Type} [DecidableEq α]

/-- PH0. -/
theorem PH0 (r : Row β α) (rs : List (Row β α)) (hr : r.Φ.Nonempty) (S : Finset α) :
    c rs S ≤ c (r :: rs) S := by
  rw [c_cons]
  have hn : (0 : ℝ) < r.Φ.card := by exact_mod_cast hr.card_pos
  rw [le_div_iff₀ hn]
  have : ∑ f ∈ r.Φ, c rs S ≤ ∑ f ∈ r.Φ, c rs (S.filter (fun x => r.hit f x = false)) :=
    Finset.sum_le_sum (fun f _ => c_mono rs _ S (Finset.filter_subset _ _))
  rw [Finset.sum_const, nsmul_eq_mul] at this
  linarith

/-- PH0, the conditional form: a phase `f` that strikes no column of `S` carries the weight
`c rs S / n`, at most `c (r :: rs) S / n`. -/
theorem PH0_phase (r : Row β α) (rs : List (Row β α)) (hr : r.Φ.Nonempty) (S : Finset α) (f : β)
    (hf : ∀ x ∈ S, r.hit f x = false) :
    c rs (S.filter (fun x => r.hit f x = false)) / r.Φ.card ≤ c (r :: rs) S / r.Φ.card := by
  have e : S.filter (fun x => r.hit f x = false) = S := Finset.filter_true_of_mem hf
  rw [e]
  have hn : (0 : ℝ) < r.Φ.card := by exact_mod_cast hr.card_pos
  exact div_le_div_of_nonneg_right (PH0 r rs hr S) hn.le

/-- Struck on `M ++ [r]` at `l ++ [c]` iff `r` at `c` strikes every column `M` leaves open. -/
theorem struck_append (M : List (Row β α)) (r : Row β α) (l : List β) (cc : β) (S : Finset α)
    (hl : l.length = M.length) :
    openSet (M ++ [r]) (l ++ [cc]) S = ∅ ↔ ∀ x ∈ openSet M l S, r.hit cc x = true := by
  rw [openSet_append M [r] l [cc] S hl]
  unfold openSet
  simp only [opn, Bool.and_true, Finset.filter_eq_empty_iff, Bool.not_eq_true']
  constructor
  · intro h x hx
    by_contra hc
    exact h hx (by simpa using hc)
  · intro h x hx hc
    have := h x hx
    simp_all

/-- The need identity.  The other rows `M` at the phase vector `l` leave `U = openSet M l S` open;
the row `r` strikes `y` at the share `π`.  The excess of `r` on `y` among the struck runs is carried by
the `l` with `U` not empty. -/
theorem need_identity (M : List (Row β α)) (r : Row β α) (S : Finset α) (y : α)
    (hn : r.Φ.card ≠ 0) :
    Ex M (fun l => (∑ cc ∈ r.Φ, (if ∀ x ∈ openSet M l S, r.hit cc x = true then (1:ℝ) else 0)
        * (if r.hit cc y = true then 1 else 0)) / r.Φ.card)
      - ((r.Φ.filter (fun cc => r.hit cc y = true)).card / r.Φ.card)
        * Ex M (fun l => (∑ cc ∈ r.Φ, (if ∀ x ∈ openSet M l S, r.hit cc x = true then (1:ℝ) else 0)) / r.Φ.card)
    = Ex M (fun l => if openSet M l S = ∅ then 0 else
        (∑ cc ∈ r.Φ, (if ∀ x ∈ openSet M l S, r.hit cc x = true then (1:ℝ) else 0)
          * (if r.hit cc y = true then 1 else 0)) / r.Φ.card
        - ((r.Φ.filter (fun cc => r.hit cc y = true)).card / r.Φ.card)
          * ((∑ cc ∈ r.Φ, (if ∀ x ∈ openSet M l S, r.hit cc x = true then (1:ℝ) else 0)) / r.Φ.card)) := by
  rw [← Ex_smul, ← Ex_sub]
  apply Ex_congr
  intro l _
  have hn' : (r.Φ.card : ℝ) ≠ 0 := by exact_mod_cast hn
  split_ifs with hU
  · rw [hU]
    simp only [Finset.notMem_empty, IsEmpty.forall_iff, implies_true, if_true, one_mul]
    rw [Finset.sum_boole, Finset.sum_const, nsmul_eq_mul, mul_one]
    field_simp
    ring
  · rfl

/-- E.  The rows `low ++ up`; no phase of a row of `up` strikes both `y` and a column of `S`;
`d_up` the product of the shares of `up` on `y`. -/
theorem E_bound (low up : List (Row β α)) (hg : Good up) (S : Finset α) (y : α)
    (hns : NoShare up S {y}) :
    (up.map (fun r => share r y)).prod
        * Ex low (fun l => c up (openSet low l S) * (if opn low l y = true then 1 else 0))
      ≤ Ex (low ++ up) (fun l => (if openSet (low ++ up) l S = ∅ then (1:ℝ) else 0)
          * (if opn (low ++ up) l y = true then 1 else 0)) := by
  rw [Ex_append, ← Ex_smul]
  apply Ex_mono
  intro l hl
  set S' := openSet low l S with hS'
  have hS'sub : S' ⊆ S := openSet_subset low l S
  have hns' : NoShare up S' {y} := by
    intro r hr f hf
    rcases hns r hr f hf with h | h
    · exact Or.inl (fun x hx => h x (hS'sub hx))
    · exact Or.inr h
  -- the inner mean
  have hin : Ex up (fun l' => (if openSet (low ++ up) (l ++ l') S = ∅ then (1:ℝ) else 0)
        * (if opn (low ++ up) (l ++ l') y = true then 1 else 0))
      = (if opn low l y = true then 1 else 0) * (c up S' - c up (S' ∪ {y})) := by
    unfold c
    rw [← Ex_sub, ← Ex_smul]
    apply Ex_congr
    intro l' _
    rw [openSet_append low up l l' S hl, opn_append low up l l' y hl, ← hS']
    have hu : openSet up l' (S' ∪ {y}) = ∅ ↔ openSet up l' S' = ∅ ∧ opn up l' y = false := by
      unfold openSet
      rw [Finset.filter_union, Finset.union_eq_empty, Finset.filter_singleton]
      constructor
      · rintro ⟨h1, h2⟩
        refine ⟨h1, ?_⟩
        by_contra hc
        simp only [Bool.not_eq_false] at hc
        rw [if_pos hc] at h2
        exact Finset.singleton_ne_empty y h2
      · rintro ⟨h1, h2⟩
        refine ⟨h1, ?_⟩
        rw [if_neg (by simp [h2])]
    by_cases h1 : openSet up l' S' = ∅ <;> by_cases h2 : opn up l' y = true <;>
      by_cases h3 : opn low l y = true <;> simp_all
  rw [hin]
  have hD := D_product up S' {y} hns'
  have hy : c up {y} = 1 - (up.map (fun r => share r y)).prod := c_single up hg y
  rw [hy] at hD
  have hc0 : 0 ≤ c up S' := c_nonneg up S'
  by_cases h3 : opn low l y = true
  · simp only [h3, if_true, one_mul, mul_one]
    nlinarith
  · simp [h3]

/-- R1: the recursion of `Δ` through the row `r` (put first). -/
theorem R1 (r : Row β α) (rs : List (Row β α)) (hg : Good rs) (hn : r.Φ.card ≠ 0) (S : Finset α) (y : α)
    (hyS : y ∉ S) :
    c (r :: rs) S * c (r :: rs) {y} - c (r :: rs) (S ∪ {y})
      = (∑ f ∈ r.Φ.filter (fun f => r.hit f y = false),
          (c rs (S.filter (fun x => r.hit f x = false)) * c rs {y}
            - c rs (S.filter (fun x => r.hit f x = false) ∪ {y}))) / r.Φ.card
        + (rs.map (fun r => share r y)).prod
          * (((r.Φ.filter (fun f => r.hit f y = true)).card : ℝ) / r.Φ.card * c (r :: rs) S
            - (∑ f ∈ r.Φ.filter (fun f => r.hit f y = true), c rs (S.filter (fun x => r.hit f x = false)))
              / r.Φ.card) := by
  have hn' : (r.Φ.card : ℝ) ≠ 0 := by exact_mod_cast hn
  set d' := (rs.map (fun r => share r y)).prod with hd'
  have hy : c rs {y} = 1 - d' := c_single rs hg y
  have hempty : c rs ∅ = 1 := by
    have := c_le_one rs hg ∅
    unfold c
    rw [Ex_congr rs _ (fun _ => (1:ℝ)) (fun l _ => by simp [openSet])]
    exact Ex_const rs hg 1
  set Sf : β → Finset α := fun f => S.filter (fun x => r.hit f x = false) with hSf
  -- the three expansions
  have eS : c (r :: rs) S = (∑ f ∈ r.Φ, c rs (Sf f)) / r.Φ.card := c_cons r rs S
  have ey : c (r :: rs) {y} = (∑ f ∈ r.Φ, (if r.hit f y = true then (1:ℝ) else 1 - d')) / r.Φ.card := by
    rw [c_cons]
    congr 1
    apply Finset.sum_congr rfl
    intro f _
    rw [Finset.filter_singleton]
    by_cases h : r.hit f y = true
    · simp [h, hempty]
    · simp [h, hy]
  have eSy : c (r :: rs) (S ∪ {y}) = (∑ f ∈ r.Φ,
      (if r.hit f y = true then c rs (Sf f) else c rs (Sf f ∪ {y}))) / r.Φ.card := by
    rw [c_cons]
    congr 1
    apply Finset.sum_congr rfl
    intro f _
    rw [Finset.filter_union, Finset.filter_singleton]
    by_cases h : r.hit f y = true
    · simp [h, hSf]
    · simp [h, hSf]
  -- split every sum by whether the phase strikes y
  set A := ∑ f ∈ r.Φ.filter (fun f => r.hit f y = true), c rs (Sf f) with hA
  set B := ∑ f ∈ r.Φ.filter (fun f => ¬ r.hit f y = true), c rs (Sf f) with hB
  set D := ∑ f ∈ r.Φ.filter (fun f => ¬ r.hit f y = true), (c rs (Sf f) * c rs {y} - c rs (Sf f ∪ {y}))
    with hD
  set t := ((r.Φ.filter (fun f => r.hit f y = true)).card : ℝ) with ht
  have htn : ((r.Φ.filter (fun f => ¬ r.hit f y = true)).card : ℝ) = r.Φ.card - t := by
    have := Finset.card_filter_add_card_filter_not (s := r.Φ) (fun f => r.hit f y = true)
    have h2 := congrArg (fun n : ℕ => (n : ℝ)) this
    push_cast at h2
    linarith
  have sS : ∑ f ∈ r.Φ, c rs (Sf f) = A + B := (Finset.sum_filter_add_sum_filter_not _ _ _).symm
  have sy : ∑ f ∈ r.Φ, (if r.hit f y = true then (1:ℝ) else 1 - d') = t + (r.Φ.card - t) * (1 - d') := by
    rw [← Finset.sum_filter_add_sum_filter_not _ (fun f => r.hit f y = true)]
    rw [Finset.sum_congr rfl (fun f hf => if_pos (Finset.mem_filter.mp hf).2),
      Finset.sum_congr rfl (fun f hf => if_neg (Finset.mem_filter.mp hf).2)]
    rw [Finset.sum_const, Finset.sum_const, nsmul_eq_mul, nsmul_eq_mul, htn]
    ring
  have sSy : ∑ f ∈ r.Φ, (if r.hit f y = true then c rs (Sf f) else c rs (Sf f ∪ {y}))
      = A + ((1 - d') * B - D) := by
    rw [← Finset.sum_filter_add_sum_filter_not _ (fun f => r.hit f y = true)]
    rw [Finset.sum_congr rfl (fun f hf => if_pos (Finset.mem_filter.mp hf).2),
      Finset.sum_congr rfl (fun f hf => if_neg (Finset.mem_filter.mp hf).2)]
    have : ∑ f ∈ r.Φ.filter (fun f => ¬ r.hit f y = true), c rs (Sf f ∪ {y}) = (1 - d') * B - D := by
      rw [hB, hD, Finset.mul_sum, ← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl
      intro f _
      rw [hy]; ring
    rw [this]
  have hfilt : r.Φ.filter (fun f => r.hit f y = false) = r.Φ.filter (fun f => ¬ r.hit f y = true) :=
    Finset.filter_congr (fun f _ => by simp)
  rw [hfilt, eS, ey, eSy, sS, sy, sSy]
  show _ = D / r.Φ.card + d' * (t / r.Φ.card * ((A + B) / r.Φ.card) - A / r.Φ.card)
  field_simp
  ring

end general

/-! ## D1 on the machines -/

theorem noShare_tooth_adj (ps : List ℕ) (h2 : ∀ p ∈ ps, 2 ≤ p) (x : ℤ) :
    NoShare (ps.map toothRow) {x} {x + 1} := by
  intro r hr f _
  obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hr
  by_cases h1 : (toothRow p).hit f x = true
  · right
    intro y hy
    rw [Finset.mem_singleton] at hy
    subst hy
    simp only [toothRow, decide_eq_true_eq] at h1
    rw [Bool.eq_false_iff]
    intro h2'
    simp only [toothRow, decide_eq_true_eq] at h2'
    have hd := dvd_sub h2' h1
    have e : (f : ℤ) + (x + 1) - ((f : ℤ) + x) = ((1 : ℕ) : ℤ) := by push_cast; ring
    rw [e] at hd
    have := Nat.le_of_dvd one_pos (Int.natCast_dvd_natCast.mp hd)
    linarith [h2 p hp]
  · left
    intro y hy
    rw [Finset.mem_singleton] at hy
    subst hy
    simpa using h1

theorem noShare_twin_adj (ps : List ℕ) (hprime : ∀ p ∈ ps, p.Prime) (h5 : ∀ p ∈ ps, 5 ≤ p) (x : ℤ) :
    NoShare (ps.map twinRow) {x} {x + 1} := by
  intro r hr f _
  obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hr
  have hsmall : ∀ m : ℕ, m ∈ ({4, 6, 8} : Finset ℕ) → ¬ (p : ℤ) ∣ (m : ℤ) := by
    intro m hm hd
    have hdn := Int.natCast_dvd_natCast.mp hd
    have hm0 : 0 < m := by simp at hm; omega
    have hpm := Nat.le_of_dvd hm0 hdn
    have hp5 := h5 p hp
    have hpr := hprime p hp
    simp only [Finset.mem_insert, Finset.mem_singleton] at hm
    have hp8 : p ≤ 8 := by omega
    interval_cases p <;> rcases hm with rfl | rfl | rfl <;> revert hdn hpr <;> decide
  by_cases h1 : (twinRow p).hit f x = true
  · right
    intro y hy
    rw [Finset.mem_singleton] at hy
    subst hy
    simp only [twinRow, decide_eq_true_eq] at h1
    rw [Bool.eq_false_iff]
    intro h2'
    simp only [twinRow, decide_eq_true_eq] at h2'
    rcases h1 with ha | ha <;> rcases h2' with hb | hb
    · have hd := dvd_sub hb ha
      have e : 6 * ((f : ℤ) + (x + 1)) - 1 - (6 * ((f : ℤ) + x) - 1) = ((6 : ℕ) : ℤ) := by push_cast; ring
      rw [e] at hd; exact hsmall 6 (by simp) hd
    · have hd := dvd_sub hb ha
      have e : 6 * ((f : ℤ) + (x + 1)) + 1 - (6 * ((f : ℤ) + x) - 1) = ((8 : ℕ) : ℤ) := by push_cast; ring
      rw [e] at hd; exact hsmall 8 (by simp) hd
    · have hd := dvd_sub hb ha
      have e : 6 * ((f : ℤ) + (x + 1)) - 1 - (6 * ((f : ℤ) + x) + 1) = ((4 : ℕ) : ℤ) := by push_cast; ring
      rw [e] at hd; exact hsmall 4 (by simp) hd
    · have hd := dvd_sub hb ha
      have e : 6 * ((f : ℤ) + (x + 1)) + 1 - (6 * ((f : ℤ) + x) + 1) = ((6 : ℕ) : ℤ) := by push_cast; ring
      rw [e] at hd; exact hsmall 6 (by simp) hd
  · left
    intro y hy
    rw [Finset.mem_singleton] at hy
    subst hy
    simpa using h1

/-- D1, one tooth. -/
theorem D1_tooth (ps : List ℕ) (h2 : ∀ p ∈ ps, 2 ≤ p) (x : ℤ) :
    c (ps.map toothRow) ({x} ∪ {x + 1}) ≤ c (ps.map toothRow) {x} * c (ps.map toothRow) {x + 1} :=
  D_product _ _ _ (noShare_tooth_adj ps h2 x)

/-- D1, two teeth. -/
theorem D1_twin (ps : List ℕ) (hprime : ∀ p ∈ ps, p.Prime) (h5 : ∀ p ∈ ps, 5 ≤ p) (x : ℤ) :
    c (ps.map twinRow) ({x} ∪ {x + 1}) ≤ c (ps.map twinRow) {x} * c (ps.map twinRow) {x + 1} :=
  D_product _ _ _ (noShare_twin_adj ps hprime h5 x)

/-! ## The pair law -/

section pairs

variable {β α : Type}

noncomputable def share2 (r : Row β α) (x y : α) : ℝ :=
  ((r.Φ.filter (fun f => r.hit f x = false ∧ r.hit f y = false)).card : ℝ) / r.Φ.card

theorem Ex_open2 : ∀ (rs : List (Row β α)) (x y : α),
    Ex rs (fun l => if opn rs l x = true ∧ opn rs l y = true then 1 else 0)
      = (rs.map (fun r => share2 r x y)).prod
  | [], x, y => by simp [Ex, opn]
  | r :: rs, x, y => by
      simp only [Ex, List.map_cons, List.prod_cons]
      have key : ∀ f ∈ r.Φ, Ex rs (fun l => if opn (r :: rs) (f :: l) x = true ∧ opn (r :: rs) (f :: l) y = true
            then (1:ℝ) else 0)
          = (if r.hit f x = false ∧ r.hit f y = false then 1 else 0) * (rs.map (fun r => share2 r x y)).prod := by
        intro f _
        by_cases hf : r.hit f x = false ∧ r.hit f y = false
        · have e : ∀ l, (if opn (r :: rs) (f :: l) x = true ∧ opn (r :: rs) (f :: l) y = true then (1:ℝ) else 0)
              = (if opn rs l x = true ∧ opn rs l y = true then 1 else 0) := by
            intro l
            apply if_congr _ rfl rfl
            simp only [opn, hf.1, hf.2, Bool.not_false, Bool.true_and]
          rw [Ex_congr rs _ _ (fun l _ => e l), if_pos hf, one_mul]
          exact Ex_open2 rs x y
        · have h0 : ∀ l, (if opn (r :: rs) (f :: l) x = true ∧ opn (r :: rs) (f :: l) y = true
              then (1:ℝ) else 0) = 0 := by
            intro l
            rw [if_neg]
            intro ⟨ha, hb⟩
            simp only [opn, Bool.and_eq_true, Bool.not_eq_true'] at ha hb
            exact hf ⟨ha.1, hb.1⟩
          rw [Ex_congr rs _ (fun _ => (0:ℝ)) (fun l _ => h0 l), if_neg hf, zero_mul]
          have := Ex_smul rs 0 (fun _ => (0 : ℝ))
          simpa using this
      rw [Finset.sum_congr rfl key, ← Finset.sum_mul, Finset.sum_boole]
      unfold share2
      ring

end pairs

theorem tooth_hit_both (p : ℕ) (hp : 0 < p) (x : ℤ) (j : ℤ) :
    ((range p).filter (fun f : ℕ => decide ((p : ℤ) ∣ (f : ℤ) + x) = true ∧
      decide ((p : ℤ) ∣ (f : ℤ) + (x + j)) = true)).card = if (p : ℤ) ∣ j then 1 else 0 := by
  split_ifs with hj
  · rw [← tooth_hit_card p hp x]
    congr 1
    apply Finset.filter_congr
    intro f _
    simp only [decide_eq_true_eq]
    constructor
    · exact fun h => h.1
    · intro h
      refine ⟨h, ?_⟩
      have : (f : ℤ) + (x + j) = ((f : ℤ) + x) + j := by ring
      rw [this]; exact dvd_add h hj
  · rw [Finset.card_eq_zero, Finset.filter_eq_empty_iff]
    intro f _ ⟨h1, h2⟩
    simp only [decide_eq_true_eq] at h1 h2
    apply hj
    have := dvd_sub h2 h1
    have e : (f : ℤ) + (x + j) - ((f : ℤ) + x) = j := by ring
    rwa [e] at this

/-- The share of the phases of the row `p` that miss both `x` and `x + j`. -/
theorem share2_tooth (p : ℕ) (hp : 0 < p) (x j : ℤ) :
    share2 (toothRow p) x (x + j) = ((p : ℝ) - 2 + (if (p : ℤ) ∣ j then 1 else 0)) / p := by
  unfold share2 toothRow
  simp only
  rw [Finset.card_range]
  congr 1
  set F := range p
  have hx := tooth_hit_card p hp x
  have hy := tooth_hit_card p hp (x + j)
  have hb := tooth_hit_both p hp x j
  -- inclusion and exclusion on the phases
  have hunion := Finset.card_union_add_card_inter (F.filter (fun f : ℕ => decide ((p : ℤ) ∣ (f : ℤ) + x) = true))
    (F.filter (fun f : ℕ => decide ((p : ℤ) ∣ (f : ℤ) + (x + j)) = true))
  rw [← Finset.filter_or, ← Finset.filter_and, hx, hy, hb] at hunion
  have hsplit := Finset.card_filter_add_card_filter_not (s := F)
    (fun f : ℕ => decide ((p : ℤ) ∣ (f : ℤ) + x) = true ∨ decide ((p : ℤ) ∣ (f : ℤ) + (x + j)) = true)
  have hmiss : F.filter (fun f : ℕ => decide ((p : ℤ) ∣ (f : ℤ) + x) = false ∧
      decide ((p : ℤ) ∣ (f : ℤ) + (x + j)) = false)
      = F.filter (fun f : ℕ => ¬ (decide ((p : ℤ) ∣ (f : ℤ) + x) = true ∨
        decide ((p : ℤ) ∣ (f : ℤ) + (x + j)) = true)) :=
    Finset.filter_congr (fun f _ => by simp)
  rw [hmiss]
  have hcardF : F.card = p := Finset.card_range p
  have h1 := congrArg (fun n : ℕ => (n : ℝ)) hsplit
  have h2 := congrArg (fun n : ℕ => (n : ℝ)) hunion
  push_cast at h1 h2
  rw [hcardF] at h1
  split_ifs at h2 ⊢ with hj <;> push_cast at h2 ⊢ <;> linarith

/-- The pair law of one tooth. -/
theorem pair_tooth (ps : List ℕ) (hpos : ∀ p ∈ ps, 0 < p) (x j : ℤ) :
    Ex (ps.map toothRow) (fun l => if opn (ps.map toothRow) l x = true ∧ opn (ps.map toothRow) l (x + j) = true
        then 1 else 0)
      = (ps.map (fun p : ℕ => ((p : ℝ) - 2 + (if (p : ℤ) ∣ j then 1 else 0)) / p)).prod := by
  rw [Ex_open2, List.map_map]
  congr 1
  apply List.map_congr_left
  intro p hp
  exact share2_tooth p (hpos p hp) x j

/-! ## M1, one tooth -/

theorem prod_primes_dvd (t : Finset ℕ) (ht : ∀ p ∈ t, p.Prime) (j : ℕ) (h : ∀ p ∈ t, p ∣ j) :
    (∏ p ∈ t, p) ∣ j := by
  induction t using Finset.induction_on with
  | empty => simp
  | insert a s has ih =>
    rw [Finset.prod_insert has]
    have hcop : Nat.Coprime a (∏ p ∈ s, p) := by
      apply Nat.Coprime.prod_right
      intro p hp
      exact (Nat.coprime_primes (ht a (Finset.mem_insert_self _ _)) (ht p (Finset.mem_insert_of_mem hp))).mpr
        (fun h => has (h ▸ hp))
    exact hcop.mul_dvd_of_dvd_of_dvd (h a (Finset.mem_insert_self _ _))
      (ih (fun p hp => ht p (Finset.mem_insert_of_mem hp)) (fun p hp => h p (Finset.mem_insert_of_mem hp)))

theorem all_dvd_iff (t : Finset ℕ) (ht : ∀ p ∈ t, p.Prime) (j : ℕ) :
    (∀ p ∈ t, p ∣ j) ↔ (∏ p ∈ t, p) ∣ j :=
  ⟨prod_primes_dvd t ht j, fun h p hp => dvd_trans (Finset.dvd_prod_of_mem _ hp) h⟩

/-- The pair weight of a set `t` of rows. -/
noncomputable def wt (S t : Finset ℕ) : ℝ := (∏ p ∈ t, 1 / (p : ℝ)) * ∏ p ∈ S \ t, (1 - 2 / (p : ℝ))

theorem wt_nonneg (S t : Finset ℕ) (h2 : ∀ p ∈ S, 2 ≤ p) : 0 ≤ wt S t := by
  unfold wt
  apply mul_nonneg
  · exact Finset.prod_nonneg (fun p _ => by positivity)
  · apply Finset.prod_nonneg
    intro p hp
    have : (2 : ℝ) ≤ p := by exact_mod_cast h2 p (Finset.mem_sdiff.mp hp).1
    rw [sub_nonneg, div_le_one (by linarith)]
    exact this

/-- The pair law expanded over the sets of rows. -/
theorem pair_expand (S : Finset ℕ) (j : ℕ) :
    ∏ p ∈ S, ((if p ∣ j then 1 / (p : ℝ) else 0) + (1 - 2 / (p : ℝ)))
      = ∑ t ∈ S.powerset, (if ∀ p ∈ t, p ∣ j then wt S t else 0) := by
  rw [Finset.prod_add]
  apply Finset.sum_congr rfl
  intro t _
  rw [Finset.prod_ite_zero]
  unfold wt
  split_ifs <;> simp

/-- M1, one tooth: the exact sum. -/
theorem M1_exact (S : Finset ℕ) (hS : ∀ p ∈ S, p.Prime) (L : ℕ) :
    ∑ j ∈ Ioc 0 L, ∏ p ∈ S, ((if p ∣ j then 1 / (p : ℝ) else 0) + (1 - 2 / (p : ℝ)))
      = ∑ t ∈ S.powerset, wt S t * ((L / ∏ p ∈ t, p : ℕ) : ℝ) := by
  simp only [pair_expand]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro t ht
  have htS : t ⊆ S := Finset.mem_powerset.mp ht
  rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul, mul_comm]
  congr 2
  rw [← Nat.Ioc_filter_dvd_card_eq_div]
  congr 1
  exact Finset.filter_congr (fun j _ => all_dvd_iff t (fun p hp => hS p (htS hp)) j)

theorem sum_wt_sq (S : Finset ℕ) :
    ∑ t ∈ S.powerset, wt S t * (∏ p ∈ t, 1 / (p : ℝ)) = ∏ p ∈ S, (1 - 1 / (p : ℝ)) ^ 2 := by
  have h : ∏ p ∈ S, (1 - 1 / (p : ℝ)) ^ 2 = ∏ p ∈ S, (1 / (p : ℝ) * (1 / p) + (1 - 2 / (p : ℝ))) := by
    apply Finset.prod_congr rfl
    intro p _
    ring
  rw [h, Finset.prod_add]
  apply Finset.sum_congr rfl
  intro t _
  unfold wt
  rw [Finset.prod_mul_distrib]
  ring

/-- M1, one tooth: `Σ_(j ≤ L) P(0, j open) ≤ L d^2`. -/
theorem M1_le (S : Finset ℕ) (hS : ∀ p ∈ S, p.Prime) (L : ℕ) :
    ∑ j ∈ Ioc 0 L, ∏ p ∈ S, ((if p ∣ j then 1 / (p : ℝ) else 0) + (1 - 2 / (p : ℝ)))
      ≤ L * ∏ p ∈ S, (1 - 1 / (p : ℝ)) ^ 2 := by
  rw [M1_exact S hS L, ← sum_wt_sq, Finset.mul_sum]
  apply Finset.sum_le_sum
  intro t ht
  have htS : t ⊆ S := Finset.mem_powerset.mp ht
  have hw := wt_nonneg S t (fun p hp => (hS p hp).two_le)
  have hg : (0 : ℝ) < ∏ p ∈ t, (p : ℝ) :=
    Finset.prod_pos (fun p hp => by exact_mod_cast (hS p (htS hp)).pos)
  have hdiv : ((L / ∏ p ∈ t, p : ℕ) : ℝ) ≤ L * ∏ p ∈ t, 1 / (p : ℝ) := by
    have := Nat.cast_div_le (α := ℝ) (m := L) (n := ∏ p ∈ t, p)
    rw [Finset.prod_div_distrib, Finset.prod_const_one]
    push_cast at this
    calc ((L / ∏ p ∈ t, p : ℕ) : ℝ) ≤ (L : ℝ) / ∏ p ∈ t, (p : ℝ) := this
      _ = L * (1 / ∏ p ∈ t, (p : ℝ)) := by ring
  calc wt S t * ((L / ∏ p ∈ t, p : ℕ) : ℝ) ≤ wt S t * (L * ∏ p ∈ t, 1 / (p : ℝ)) :=
        mul_le_mul_of_nonneg_left hdiv hw
    _ = L * (wt S t * ∏ p ∈ t, 1 / (p : ℝ)) := by ring

/-- The pairs a multiple of a prime `r` outside the rows apart: at most `1/r` of all. -/
theorem M1_multiples (S : Finset ℕ) (hS : ∀ p ∈ S, p.Prime) (r : ℕ) (hr : r.Prime) (hrS : r ∉ S) (L : ℕ) :
    ∑ j ∈ (Ioc 0 L).filter (fun j => r ∣ j), ∏ p ∈ S, ((if p ∣ j then 1 / (p : ℝ) else 0) + (1 - 2 / (p : ℝ)))
      ≤ (1 / (r : ℝ)) * ∑ j ∈ Ioc 0 L, ∏ p ∈ S, ((if p ∣ j then 1 / (p : ℝ) else 0) + (1 - 2 / (p : ℝ))) := by
  rw [M1_exact S hS L, Finset.mul_sum]
  simp only [pair_expand]
  rw [Finset.sum_comm]
  apply Finset.sum_le_sum
  intro t ht
  have htS : t ⊆ S := Finset.mem_powerset.mp ht
  have hw := wt_nonneg S t (fun p hp => (hS p hp).two_le)
  rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul, Finset.filter_filter]
  set g := ∏ p ∈ t, p with hg
  have hcop : Nat.Coprime r g := by
    apply Nat.Coprime.prod_right
    intro p hp
    exact (Nat.coprime_primes hr (hS p (htS hp))).mpr (fun h => hrS (h ▸ htS hp))
  have hcount : ((Ioc 0 L).filter (fun j => r ∣ j ∧ ∀ p ∈ t, p ∣ j)).card = L / g / r := by
    rw [Nat.div_div_eq_div_mul, ← Nat.Ioc_filter_dvd_card_eq_div]
    congr 1
    apply Finset.filter_congr
    intro j _
    rw [all_dvd_iff t (fun p hp => hS p (htS hp)) j]
    constructor
    · rintro ⟨h1, h2⟩
      rw [mul_comm]
      exact hcop.mul_dvd_of_dvd_of_dvd h1 h2
    · intro h
      exact ⟨dvd_trans (Dvd.intro_left _ rfl) h, dvd_trans (Dvd.intro _ rfl) h⟩
  rw [hcount]
  have hle : ((L / g / r : ℕ) : ℝ) ≤ ((L / g : ℕ) : ℝ) / r := Nat.cast_div_le
  calc ((L / g / r : ℕ) : ℝ) * wt S t ≤ ((L / g : ℕ) : ℝ) / r * wt S t := mul_le_mul_of_nonneg_right hle hw
    _ = 1 / (r : ℝ) * (wt S t * ((L / g : ℕ) : ℝ)) := by ring

/-- Sums over the ranges `1..m`, `m < L`, count a distance `j` with the weight `L - j`. -/
theorem ranges_sum (F : ℕ → ℝ) : ∀ L : ℕ,
    ∑ m ∈ range L, ∑ j ∈ Ioc 0 m, F j = ∑ j ∈ Ioc 0 L, ((L : ℝ) - j) * F j
  | 0 => by simp
  | L + 1 => by
      rw [Finset.sum_range_succ, ranges_sum F L, Finset.sum_Ioc_succ_top (Nat.zero_le L)]
      push_cast
      rw [sub_self, zero_mul, add_zero, ← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl
      intro j _
      ring

/-- PAIR(1), one tooth: over the window of `L` columns, the pair sum at the distances that are
multiples of `r` is at most `1/r` of the whole pair sum. -/
theorem PAIR_one (S : Finset ℕ) (hS : ∀ p ∈ S, p.Prime) (r : ℕ) (hr : r.Prime) (hrS : r ∉ S) (L : ℕ) :
    ∑ j ∈ (Ioc 0 L).filter (fun j => r ∣ j),
        ((L : ℝ) - j) * ∏ p ∈ S, ((if p ∣ j then 1 / (p : ℝ) else 0) + (1 - 2 / (p : ℝ)))
      ≤ (1 / (r : ℝ)) * ∑ j ∈ Ioc 0 L,
        ((L : ℝ) - j) * ∏ p ∈ S, ((if p ∣ j then 1 / (p : ℝ) else 0) + (1 - 2 / (p : ℝ))) := by
  set R : ℕ → ℝ := fun j => ∏ p ∈ S, ((if p ∣ j then 1 / (p : ℝ) else 0) + (1 - 2 / (p : ℝ))) with hR
  have h1 := ranges_sum (fun j => if r ∣ j then R j else 0) L
  have h2 := ranges_sum R L
  have e1 : ∑ j ∈ (Ioc 0 L).filter (fun j => r ∣ j), ((L : ℝ) - j) * R j
      = ∑ j ∈ Ioc 0 L, ((L : ℝ) - j) * (if r ∣ j then R j else 0) := by
    rw [Finset.sum_filter]
    apply Finset.sum_congr rfl
    intro j _
    split_ifs <;> simp
  show ∑ j ∈ (Ioc 0 L).filter (fun j => r ∣ j), ((L : ℝ) - j) * R j ≤ 1 / (r : ℝ) * ∑ j ∈ Ioc 0 L, ((L : ℝ) - j) * R j
  rw [e1, ← h1, ← h2, Finset.mul_sum]
  apply Finset.sum_le_sum
  intro m _
  have := M1_multiples S hS r hr hrS m
  rw [Finset.sum_filter] at this
  exact this

end LineS
