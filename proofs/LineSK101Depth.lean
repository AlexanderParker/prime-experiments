import LineSK100Part

/-!
# Line S, K101: the walk read by depth (session 140)

The depth of an integer prime to 6 is the largest `j` with `a = +-1 mod N_j`, `N_j = 2 * 3^(j+1)`.
A gear of depth `d` is a tower prime of level `d`. Here: closure and cancel for `+-1` classes, the depth
law (the least depth of a product of depth `k` is attained twice), two gears, the depth of the members of a
column (its level), the step of the walk by level, and the floor columns.
-/

namespace LineS

/-- `a` is `1` or `-1` modulo `N`. -/
def pmOne (N a : ℤ) : Prop := N ∣ a - 1 ∨ N ∣ a + 1

/-- Depth at least `j`: `a = +-1 mod 2 * 3^(j+1)`. -/
def atDepth (j : ℕ) (a : ℤ) : Prop := pmOne (2 * 3 ^ (j + 1)) a

theorem pm_mul {N a b : ℤ} (ha : pmOne N a) (hb : pmOne N b) : pmOne N (a * b) := by
  rcases ha with ha | ha <;> rcases hb with hb | hb
  · left
    have e : a * b - 1 = (a - 1) * b + (b - 1) := by ring
    rw [e]; exact dvd_add (dvd_mul_of_dvd_left ha b) hb
  · right
    have e : a * b + 1 = (a - 1) * b + (b + 1) := by ring
    rw [e]; exact dvd_add (dvd_mul_of_dvd_left ha b) hb
  · right
    have e : a * b + 1 = (a + 1) * b - (b - 1) := by ring
    rw [e]; exact dvd_sub (dvd_mul_of_dvd_left ha b) hb
  · left
    have e : a * b - 1 = (a + 1) * b - (b + 1) := by ring
    rw [e]; exact dvd_sub (dvd_mul_of_dvd_left ha b) hb

/-- The cancel step: a product and one factor `+-1 mod N` give the other factor `+-1 mod N`. -/
theorem pm_cancel {N a b : ℤ} (hab : pmOne N (a * b)) (hb : pmOne N b) : pmOne N a := by
  rcases hab with h | h <;> rcases hb with hb | hb
  · left
    have e : a - 1 = (a * b - 1) - a * (b - 1) := by ring
    rw [e]; exact dvd_sub h (dvd_mul_of_dvd_right hb a)
  · right
    have e : a + 1 = a * (b + 1) - (a * b - 1) := by ring
    rw [e]; exact dvd_sub (dvd_mul_of_dvd_right hb a) h
  · right
    have e : a + 1 = (a * b + 1) - a * (b - 1) := by ring
    rw [e]; exact dvd_sub h (dvd_mul_of_dvd_right hb a)
  · left
    have e : a - 1 = a * (b + 1) - (a * b + 1) := by ring
    rw [e]; exact dvd_sub (dvd_mul_of_dvd_right hb a) h

theorem pm_neg {N a : ℤ} : pmOne N (-a) ↔ pmOne N a := by
  unfold pmOne
  rw [show -a - 1 = -(a + 1) by ring, show -a + 1 = -(a - 1) by ring, dvd_neg, dvd_neg]
  exact or_comm

theorem pm_prod {N : ℤ} : ∀ l : List ℤ, (∀ x ∈ l, pmOne N x) → pmOne N l.prod
  | [], _ => Or.inl (by simp)
  | x :: l, h => by
      rw [List.prod_cons]
      exact pm_mul (h x (by simp)) (pm_prod l (fun y hy => h y (by simp [hy])))

theorem depth_mono {i j : ℕ} (hij : i ≤ j) {a : ℤ} (h : atDepth j a) : atDepth i a := by
  have hd : (2 : ℤ) * 3 ^ (i + 1) ∣ 2 * 3 ^ (j + 1) :=
    mul_dvd_mul_left 2 (pow_dvd_pow 3 (by omega))
  rcases h with h | h
  · exact Or.inl (hd.trans h)
  · exact Or.inr (hd.trans h)

/-- D1, the depth law: in a product of depth at least `k`, if every factor but `g` has depth above
`d < k`, then `g` has depth above `d`. -/
theorem depth_pair {k d : ℕ} (hdk : d < k) {g : ℤ} {l : List ℤ} (hs : atDepth k (g * l.prod))
    (hl : ∀ x ∈ l, atDepth (d + 1) x) : atDepth (d + 1) g :=
  pm_cancel (depth_mono (by omega) hs) (pm_prod l hl)

/-- D1, list form: a factor of depth at most `d < k` in a product of depth at least `k` has a second
factor of depth at most `d`. -/
theorem least_twice {k d : ℕ} (hdk : d < k) {g : ℤ} {l : List ℤ} (hs : atDepth k ((g :: l).prod))
    (hg : ¬ atDepth (d + 1) g) : ∃ x ∈ l, ¬ atDepth (d + 1) x := by
  by_contra hc
  apply hg
  refine depth_pair hdk (l := l) ?_ ?_
  · rwa [List.prod_cons] at hs
  · intro x hx
    by_contra hx'
    exact hc ⟨x, hx, hx'⟩

/-- D2, two gears: in `g * h` of depth at least `k`, a factor of depth exactly `d < k` forces the other
to depth exactly `d`. -/
theorem two_depth {k d : ℕ} (hdk : d < k) {g h : ℤ} (hs : atDepth k (g * h)) (hg : atDepth d g)
    (hg' : ¬ atDepth (d + 1) g) : atDepth d h ∧ ¬ atDepth (d + 1) h := by
  constructor
  · have hs' : atDepth d (h * g) := by rw [mul_comm]; exact depth_mono (by omega) hs
    exact pm_cancel hs' hg
  · intro hh
    exact hg' (pm_cancel (depth_mono (by omega) hs) hh)

/-- D3: a member of a column has depth at least `j` iff `3^j` divides the column. -/
theorem member_level (j : ℕ) (x : ℤ) : atDepth j (1 - 6 * x) ↔ (3 : ℤ) ^ j ∣ x := by
  unfold atDepth pmOne
  constructor
  · rintro (h | h)
    · rw [show 1 - 6 * x - 1 = -(6 * x) by ring, dvd_neg] at h
      obtain ⟨c, hc⟩ := h
      refine ⟨c, ?_⟩
      have e : (6 : ℤ) * x = 6 * (3 ^ j * c) := by rw [hc]; ring
      linarith
    · exfalso
      have h3 : (3 : ℤ) ∣ 1 - 6 * x + 1 := (Dvd.intro (2 * 3 ^ j) (by ring)).trans h
      omega
  · rintro ⟨c, rfl⟩
    left
    exact ⟨-c, by ring⟩

theorem member_level' (j : ℕ) (x : ℤ) : atDepth j (1 + 6 * x) ↔ (3 : ℤ) ^ j ∣ x := by
  have h := member_level j (-x)
  rwa [show (1 : ℤ) - 6 * -x = 1 + 6 * x by ring, dvd_neg] at h

/-- D3: on the lattice of level `k` the product of the two members is `1` modulo `N_k^2`. -/
theorem member_prod (k : ℕ) (w : ℤ) :
    (1 - 6 * (3 ^ k * w)) * (1 + 6 * (3 ^ k * w)) = 1 - (2 * 3 ^ (k + 1)) ^ 2 * w ^ 2 := by ring

/-- D4: the column of a gear has the gear's depth as its level. -/
theorem gear_level {g z : ℤ} (hz : |1 - 6 * z| = |g|) (j : ℕ) : atDepth j g ↔ (3 : ℤ) ^ j ∣ z := by
  rcases abs_eq_abs.mp hz with h | h
  · rw [← h]; exact member_level j z
  · have e : g = -(1 - 6 * z) := by linarith
    rw [e]
    unfold atDepth
    rw [pm_neg]
    exact member_level j z

/-- D4: a nonzero column of the lattice of level `d` is above the floor of level `d`. -/
theorem lattice_above {d : ℕ} {z : ℤ} (hz : z ≠ 0) (h : (3 : ℤ) ^ d ∣ z) : aboveFloor d z := by
  unfold aboveFloor
  exact Int.le_of_dvd (abs_pos.2 hz) ((dvd_abs _ _).2 h)

/-- D4: in a composite slot of depth at least `k` below `F_k^2`, no gear has depth `k`: the step goes
strictly lower. -/
theorem step_down {k : ℕ} {s p c : ℤ} (hs : atDepth k s) (hsc : s = p * c) (hp1 : p ≠ 1) (hp2 : p ≠ -1)
    (hc1 : c ≠ 1) (hc2 : c ≠ -1) (hsize : |s| < (6 * 3 ^ k - 1) ^ 2) : ¬ atDepth k p := by
  intro hp
  have hN : (1 : ℤ) ≤ 2 * 3 ^ (k + 1) := by
    have : (0 : ℤ) < 3 ^ (k + 1) := by positivity
    linarith
  have e : (2 : ℤ) * 3 ^ (k + 1) - 1 = 6 * 3 ^ k - 1 := by ring
  rcases hs with h | h
  · have := slot_no_deep hN h hsc hp hp1 hp2 hc1 hc2
    rw [e] at this; linarith
  · have h' : 2 * 3 ^ (k + 1) ∣ -s - 1 := by
      rw [show -s - 1 = -(s + 1) by ring]; exact dvd_neg.2 h
    have hc1' : -c ≠ 1 := by intro hh; apply hc2; linarith
    have hc2' : -c ≠ -1 := by intro hh; apply hc1; linarith
    have := slot_no_deep hN h' (show -s = p * (-c) by rw [hsc]; ring) hp hp1 hp2 hc1' hc2'
    rw [e, abs_neg] at this; linarith

/-- H5 (i): the floor numbers are the members of the columns `3^j` and `2 * 3^j` of the lattice of
level `j`. -/
theorem floor_col (j : ℕ) :
    1 - 6 * (3 : ℤ) ^ j = -(2 * 3 ^ (j + 1) - 1) ∧ 1 + 6 * (3 : ℤ) ^ j = 2 * 3 ^ (j + 1) + 1 ∧
      1 - 6 * (2 * (3 : ℤ) ^ j) = -(4 * 3 ^ (j + 1) - 1) ∧ 1 + 6 * (2 * (3 : ℤ) ^ j) = 4 * 3 ^ (j + 1) + 1 := by
  refine ⟨by ring, by ring, by ring, by ring⟩

/-- H5 (i): from the floor-cell column of level `j + 1` (`cell_stop`), a step goes to the column `3^j`;
when both floor numbers `2 * 3^(j+1) -+ 1` are prime, that column is a twin column of level `j`, above
its floor. -/
theorem cell_walk (j : ℕ) (h1 : Prime (2 * (3 : ℤ) ^ (j + 1) - 1)) (h2 : Prime (2 * (3 : ℤ) ^ (j + 1) + 1)) :
    pstep (-(2 * 3 ^ (2 * j + 1))) (3 ^ j) ∧ sinkCol (3 ^ j) ∧ aboveFloor j (3 ^ j) := by
  have hP3 : (3 : ℤ) ≤ 3 ^ (j + 1) := by
    have h1' : (1 : ℤ) ≤ 3 ^ j := one_le_pow₀ (by norm_num)
    rw [pow_succ]; linarith
  have e : (3 : ℤ) ^ (2 * j + 1) * 3 = (3 ^ (j + 1)) ^ 2 := by ring
  have hm : (1 : ℤ) + 6 * -(2 * 3 ^ (2 * j + 1)) = (2 * 3 ^ (j + 1) - 1) * -(2 * 3 ^ (j + 1) + 1) := by
    linear_combination (-4 : ℤ) * e
  have hc := floor_col j
  refine ⟨⟨2 * 3 ^ (j + 1) - 1, h1, ?_, Or.inl ⟨?_, ?_⟩⟩, ⟨?_, ?_, ?_⟩, ?_⟩
  · rw [hc.1, abs_neg]
  · rw [hm]; exact dvd_mul_right _ _
  · intro hP
    rw [hm] at hP
    rcases hP.irreducible.isUnit_or_isUnit rfl with hu | hu
    · rw [Int.isUnit_iff_abs_eq, abs_of_pos (by linarith)] at hu; linarith
    · rw [Int.isUnit_iff_abs_eq, abs_neg, abs_of_pos (by linarith)] at hu; linarith
  · positivity
  · rw [hc.1]; exact h1.neg
  · rw [hc.2.1]; exact h2
  · unfold aboveFloor
    exact le_abs_self _

end LineS
