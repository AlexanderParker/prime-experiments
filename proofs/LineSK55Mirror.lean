import LineSK54Tooth

/-!
# Line S, K55: powers of 3 in the mirror (column) coordinate

Columns: a number `m = 1 - 6 k` sits at column `k`; the carry `cplus a b = a + b - 6 a b` is the product in columns;
the turn is `k ↦ -k`. A split of the number at a column into signed rows is a list of columns folded by `cplus`.

* `turn_dvd`: the turn keeps every power of 3 dividing a column.
* `cplus_spec`, `cplus_comm`, `three_coprime`, `cplus_dvd`, `cplus_strict`: `3^j ∣ a`, `3^j ∣ b` give
  `3^j ∣ a ⊕ b`; `3^j ∣ a` and `3^j ∤ b` give `3^j ∤ a ⊕ b`.
* `cfold`, `cfold_prod`, `cfold_perm`, `split_low`, `split_one_low`: for `-k_p = k_1 ⊕ ... ⊕ k_m`, if every part
  is divisible by `3^j` so is `k_p`; and if `3^j ∣ k_p` the parts not divisible by `3^j` are never exactly one.
* `sole_step_dvd`: for a step with cofactor column `k_s` (`k_s ⊕ k_q = -k_p`), `3^j ∣ k_q ↔ 3^j ∣ k_p + k_s`.
* `tc_column`, `level_pair_v3`: from `n = 3^j u`, `3 ∤ u`, the level pair column `m_k = T_k(6n)/6` is
  `3^(j+k) u'` with `3 ∤ u'`.
* `landing_mirror`: two parents landing with the same cofactor `s` on the two members of a mirror pair have
  columns mirror about `-k_s`: `k_p + k_p' = -2 k_s`.
-/

namespace LineS

def cplus (a b : ℤ) : ℤ := a + b - 6 * a * b

def cfold : List ℤ → ℤ
  | [] => 0
  | a :: l => cplus a (cfold l)

theorem turn_dvd (j : ℕ) (k : ℤ) : (3 : ℤ) ^ j ∣ -k ↔ (3 : ℤ) ^ j ∣ k := dvd_neg

theorem cplus_spec (a b : ℤ) : (1 - 6 * a) * (1 - 6 * b) = 1 - 6 * cplus a b := by unfold cplus; ring

theorem cplus_comm (a b : ℤ) : cplus a b = cplus b a := by unfold cplus; ring

theorem three_coprime (j : ℕ) (a : ℤ) : IsCoprime ((3 : ℤ) ^ j) (1 - 6 * a) :=
  IsCoprime.pow_left ⟨2 * a, 1, by ring⟩

theorem cplus_dvd {j : ℕ} {a b : ℤ} (ha : (3 : ℤ) ^ j ∣ a) (hb : (3 : ℤ) ^ j ∣ b) : (3 : ℤ) ^ j ∣ cplus a b := by
  unfold cplus
  exact dvd_sub (dvd_add ha hb) (Dvd.dvd.mul_right (ha.mul_left 6) b)

theorem cplus_strict {j : ℕ} {a b : ℤ} (ha : (3 : ℤ) ^ j ∣ a) (hb : ¬ (3 : ℤ) ^ j ∣ b) :
    ¬ (3 : ℤ) ^ j ∣ cplus a b := by
  intro h
  have e : b * (1 - 6 * a) = cplus a b - a := by unfold cplus; ring
  have h2 : (3 : ℤ) ^ j ∣ b * (1 - 6 * a) := by rw [e]; exact dvd_sub h ha
  exact hb ((three_coprime j a).dvd_of_dvd_mul_right h2)

theorem cfold_prod (l : List ℤ) : 1 - 6 * cfold l = (l.map fun x => 1 - 6 * x).prod := by
  induction l with
  | nil => simp [cfold]
  | cons a l ih => rw [cfold, List.map_cons, List.prod_cons, ← ih, cplus_spec]

theorem cfold_perm {l l' : List ℤ} (h : l.Perm l') : cfold l = cfold l' := by
  have e := cfold_prod l
  rw [(h.map _).prod_eq, ← cfold_prod l'] at e
  linarith

theorem split_low {j : ℕ} {kp : ℤ} {l : List ℤ} (hk : -kp = cfold l) (hall : ∀ x ∈ l, (3 : ℤ) ^ j ∣ x) :
    (3 : ℤ) ^ j ∣ kp := by
  have h : (3 : ℤ) ^ j ∣ cfold l := by
    clear hk
    induction l with
    | nil => exact dvd_zero _
    | cons a l ih =>
      exact cplus_dvd (hall a (List.mem_cons_self ..)) (ih fun x hx => hall x (List.mem_cons_of_mem a hx))
  rw [← hk] at h
  exact (turn_dvd j kp).1 h

theorem split_one_low {j : ℕ} {kp a : ℤ} {rest : List ℤ} (hk : -kp = cfold (a :: rest))
    (hp : (3 : ℤ) ^ j ∣ kp) (hrest : ∀ x ∈ rest, (3 : ℤ) ^ j ∣ x) : (3 : ℤ) ^ j ∣ a := by
  by_contra ha
  have hr : (3 : ℤ) ^ j ∣ cfold rest :=
    (turn_dvd j _).1 (split_low (kp := -cfold rest) (by ring) hrest)
  have := cplus_strict hr ha
  rw [cplus_comm, ← cfold, ← hk] at this
  exact this ((turn_dvd j kp).2 hp)

theorem sole_step_dvd (j : ℕ) {kp ks kq : ℤ} (h : cplus ks kq = -kp) :
    (3 : ℤ) ^ j ∣ kq ↔ (3 : ℤ) ^ j ∣ kp + ks := by
  have e : kp + ks = -(kq * (1 - 6 * ks)) := by unfold cplus at h; linear_combination h
  rw [e, dvd_neg]
  exact ⟨fun h => h.mul_right _, fun h => (three_coprime j ks).dvd_of_dvd_mul_right h⟩

theorem tc_column (e : ℕ) (u : ℤ) :
    Tc (6 * 3 ^ e * u) = 6 * 3 ^ (e + 1) * (u * (12 * 3 ^ (2 * e) * u ^ 2 - 1)) := by
  unfold Tc; ring

theorem level_pair_v3 {n u : ℤ} (j : ℕ) (hn : n = 3 ^ j * u) (hu : ¬ (3 : ℤ) ∣ u) (k : ℕ) :
    ∃ u' : ℤ, Tc^[k] (6 * n) = 6 * 3 ^ (j + k) * u' ∧ ¬ (3 : ℤ) ∣ u' := by
  induction k with
  | zero => exact ⟨u, by simp only [Function.iterate_zero, id_eq, hn, add_zero]; ring, hu⟩
  | succ k ih =>
    obtain ⟨w, hw, h3⟩ := ih
    refine ⟨w * (12 * 3 ^ (2 * (j + k)) * w ^ 2 - 1), ?_, ?_⟩
    · rw [Function.iterate_succ_apply', hw, tc_column]
      ring
    · intro h
      rcases (Int.prime_three.dvd_mul).1 h with h | h
      · exact h3 h
      · have h1 : (3 : ℤ) ∣ 12 * 3 ^ (2 * (j + k)) * w ^ 2 := ⟨4 * 3 ^ (2 * (j + k)) * w ^ 2, by ring⟩
        have := dvd_sub h1 h
        rw [show 12 * 3 ^ (2 * (j + k)) * w ^ 2 - (12 * 3 ^ (2 * (j + k)) * w ^ 2 - 1) = (1 : ℤ) by ring] at this
        omega

theorem landing_mirror {kp kp' ks kq : ℤ} (h1 : cplus ks kq = -kp) (h2 : cplus ks (-kq) = -kp') :
    kp + kp' = -2 * ks := by
  unfold cplus at h1 h2
  linear_combination h1 + h2

end LineS
