import Mathlib.Data.ZMod.Basic
import Mathlib.Data.Nat.Prime.Int
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Algebra.Order.Group.Unbundled.Int
import Mathlib.Algebra.Ring.Divisibility.Basic

/-!
# The parabola family at the centre `(6P)^2`: dictionary, near-square law, residue rules, top rows

A member `N = 36 P^2 + u` with a factor pair `a ≤ b` is `(6P + j)^2 - y^2` with `a = 6P + j - y`, `b = 6P + j + y`,
so `u = j (12 P + j) - y^2` (`Q_j = j (12P + j)`).

* `dictionary`, `dictionary_pair`: the identity, and its form from a factor pair.
* `step_two`, `at_most_one`: two points of one parity in the window `|Q - y^2| ≤ 3P - 2` force
  `4 Q ≤ (3P - 4)^2 + 12 P - 8` (so above that bound a parabola holds at most one point).
* `rr4`, `rr8`, `rr3` and the integer corollaries: `j` odd iff `u ≡ 1 (mod 4)`; `u ≡ 7 (mod 8)` gives `j ≡ 0 (mod 4)`,
  `u ≡ 3 (mod 8)` gives `j ≡ 2 (mod 4)`; `u ≡ 2 (mod 3)` (lower member) gives `j ≡ 0 (mod 3)`, `u ≡ 1 (mod 3)`
  (upper member) gives `j ≢ 0 (mod 3)`.
* `tr_one`, `tr_unique_j`, `tr_bundle`, `tr_step`, `tr_skip`: the top-row law.
-/

namespace ParabolaBundles

/-- Dictionary: `a = 6P + j - y`, `b = 6P + j + y` give `a b - 36 P^2 = j (12 P + j) - y^2`. -/
theorem dictionary (P j y : ℤ) :
    (6 * P + j - y) * (6 * P + j + y) - 36 * P ^ 2 = j * (12 * P + j) - y ^ 2 := by ring

/-- The dictionary from a factor pair: `a + b = 2 (6P + j)` and `b - a = 2 y`. -/
theorem dictionary_pair (P a b j y : ℤ) (hx : a + b = 2 * (6 * P + j)) (hy : b - a = 2 * y) :
    a * b - 36 * P ^ 2 = j * (12 * P + j) - y ^ 2 := by
  have ha : a = 6 * P + j - y := by linarith
  have hb : b = 6 * P + j + y := by linarith
  rw [ha, hb]; ring

/-- Two values of one parity differ by at least two. -/
theorem step_two (y₁ y₂ : ℤ) (h : y₁ < y₂) (hp : y₁ % 2 = y₂ % 2) : y₁ + 2 ≤ y₂ := by omega

/-- The near-square law: two points `y₁ + 2 ≤ y₂` of one parabola in the window force `Q ≤ B1`. -/
theorem at_most_one (P Q y₁ y₂ : ℤ) (h0 : 0 ≤ y₁) (h12 : y₁ + 2 ≤ y₂)
    (h1 : Q - y₁ ^ 2 ≤ 3 * P - 2) (h2 : y₂ ^ 2 - Q ≤ 3 * P - 2) :
    4 * Q ≤ (3 * P - 4) ^ 2 + 12 * P - 8 := by
  have hy2 : (y₁ + 2) ^ 2 ≤ y₂ ^ 2 := by nlinarith
  have hlin : 4 * y₁ ≤ 6 * P - 8 := by nlinarith
  have hsq : (4 * y₁) ^ 2 ≤ (6 * P - 8) ^ 2 := by nlinarith
  nlinarith

/-- Mod 4: an odd `u = j (12P + j) - y^2` is `1` exactly for odd `j`. -/
theorem rr4 : ∀ P j y : ZMod 4,
    (j * (12 * P + j) - y ^ 2 = 1 → j = 1 ∨ j = 3) ∧ (j * (12 * P + j) - y ^ 2 = 3 → j = 0 ∨ j = 2) := by
  decide

/-- Mod 8, `P` odd: `u ≡ 7` gives `j ≡ 0 (mod 4)`, `u ≡ 3` gives `j ≡ 2 (mod 4)`. -/
theorem rr8 : ∀ P j y : ZMod 8, (P = 1 ∨ P = 3 ∨ P = 5 ∨ P = 7) →
    (j * (12 * P + j) - y ^ 2 = 7 → j = 0 ∨ j = 4) ∧ (j * (12 * P + j) - y ^ 2 = 3 → j = 2 ∨ j = 6) := by
  decide

/-- Mod 3: the lower member (`u ≡ 2`) only on `j ≡ 0`, the upper member (`u ≡ 1`) only on `j ≢ 0`. -/
theorem rr3 : ∀ P j y : ZMod 3,
    (j * (12 * P + j) - y ^ 2 = 2 → j = 0) ∧ (j * (12 * P + j) - y ^ 2 = 1 → j ≠ 0) := by
  decide

lemma cast_eq (m : ℕ) (z r : ℤ) (h : z % m = r % m) : (z : ZMod m) = (r : ZMod m) :=
  (ZMod.intCast_eq_intCast_iff' z r m).mpr h

lemma emod_of_cast (m : ℕ) (z r : ℤ) (h : (z : ZMod m) = (r : ZMod m)) : z % m = r % m :=
  (ZMod.intCast_eq_intCast_iff' z r m).mp h

/-- Integer form, mod 4: `u ≡ 1 (mod 4)` gives `j` odd. -/
theorem parity_of_u1 (P j y : ℤ) (h : (j * (12 * P + j) - y ^ 2) % 4 = 1) : j % 2 = 1 := by
  have hc := cast_eq 4 (j * (12 * P + j) - y ^ 2) 1 (by norm_num [h])
  push_cast at hc
  rcases (rr4 _ _ _).1 hc with h1 | h3
  · have := emod_of_cast 4 j 1 (by rw [h1]; simp); omega
  · have := emod_of_cast 4 j 3 (by rw [h3]; simp); omega

/-- Integer form, mod 4: `u ≡ 3 (mod 4)` gives `j` even. -/
theorem parity_of_u3 (P j y : ℤ) (h : (j * (12 * P + j) - y ^ 2) % 4 = 3) : j % 2 = 0 := by
  have hc := cast_eq 4 (j * (12 * P + j) - y ^ 2) 3 (by norm_num [h])
  push_cast at hc
  rcases (rr4 _ _ _).2 hc with h0 | h2
  · have := emod_of_cast 4 j 0 (by rw [h0]; simp); omega
  · have := emod_of_cast 4 j 2 (by rw [h2]; simp); omega

lemma odd_cast8 (P : ℤ) (hP : P % 2 = 1) :
    (P : ZMod 8) = 1 ∨ (P : ZMod 8) = 3 ∨ (P : ZMod 8) = 5 ∨ (P : ZMod 8) = 7 := by
  have h8 : P % 8 = 1 ∨ P % 8 = 3 ∨ P % 8 = 5 ∨ P % 8 = 7 := by omega
  rcases h8 with h | h | h | h
  · left; have := cast_eq 8 P 1 (by norm_num [h]); simpa using this
  · right; left; have := cast_eq 8 P 3 (by norm_num [h]); simpa using this
  · right; right; left; have := cast_eq 8 P 5 (by norm_num [h]); simpa using this
  · right; right; right; have := cast_eq 8 P 7 (by norm_num [h]); simpa using this

/-- Integer form, mod 8: `u ≡ 7` gives `j ≡ 0 (mod 4)`. -/
theorem j_of_u7 (P j y : ℤ) (hP : P % 2 = 1) (h : (j * (12 * P + j) - y ^ 2) % 8 = 7) : j % 4 = 0 := by
  have hc := cast_eq 8 (j * (12 * P + j) - y ^ 2) 7 (by norm_num [h])
  push_cast at hc
  rcases (rr8 _ _ _ (odd_cast8 P hP)).1 hc with h0 | h4
  · have := emod_of_cast 8 j 0 (by rw [h0]; simp); omega
  · have := emod_of_cast 8 j 4 (by rw [h4]; simp); omega

/-- Integer form, mod 8: `u ≡ 3` gives `j ≡ 2 (mod 4)`. -/
theorem j_of_u3 (P j y : ℤ) (hP : P % 2 = 1) (h : (j * (12 * P + j) - y ^ 2) % 8 = 3) : j % 4 = 2 := by
  have hc := cast_eq 8 (j * (12 * P + j) - y ^ 2) 3 (by norm_num [h])
  push_cast at hc
  rcases (rr8 _ _ _ (odd_cast8 P hP)).2 hc with h2 | h6
  · have := emod_of_cast 8 j 2 (by rw [h2]; simp); omega
  · have := emod_of_cast 8 j 6 (by rw [h6]; simp); omega

/-- Integer form, mod 3: the lower member (`u ≡ 2`) sits only on parabolas `j ≡ 0 (mod 3)`. -/
theorem lower_member (P j y : ℤ) (h : (j * (12 * P + j) - y ^ 2) % 3 = 2) : j % 3 = 0 := by
  have hc := cast_eq 3 (j * (12 * P + j) - y ^ 2) 2 (by norm_num [h])
  push_cast at hc
  have h0 := (rr3 _ _ _).1 hc
  have := emod_of_cast 3 j 0 (by rw [h0]; simp); omega

/-- Integer form, mod 3: the upper member (`u ≡ 1`) sits only on parabolas `j ≢ 0 (mod 3)`. -/
theorem upper_member (P j y : ℤ) (h : (j * (12 * P + j) - y ^ 2) % 3 = 1) : j % 3 ≠ 0 := by
  have hc := cast_eq 3 (j * (12 * P + j) - y ^ 2) 1 (by norm_num [h])
  push_cast at hc
  have hne := (rr3 _ _ _).2 hc
  intro hj
  apply hne
  have := cast_eq 3 j 0 (by norm_num [hj])
  simpa using this

/-- TR (i): an odd `a > W` divides at most one odd number of `[C - W, C + W]`. -/
theorem tr_one (a C W N₁ N₂ : ℤ) (ha : a % 2 = 1) (hW : W < a)
    (h1 : a ∣ N₁) (h2 : a ∣ N₂) (o1 : N₁ % 2 = 1) (o2 : N₂ % 2 = 1)
    (l1 : C - W ≤ N₁) (u1 : N₁ ≤ C + W) (l2 : C - W ≤ N₂) (u2 : N₂ ≤ C + W) : N₁ = N₂ := by
  obtain ⟨k, hk⟩ := dvd_sub h1 h2
  have hev : (2 : ℤ) ∣ a * k := by rw [← hk]; omega
  have h2k : (2 : ℤ) ∣ k := by
    rcases Int.prime_two.dvd_or_dvd hev with h | h
    · omega
    · exact h
  obtain ⟨m, hm⟩ := h2k
  have hd : 2 * a ∣ N₁ - N₂ := ⟨m, by rw [hk, hm]; ring⟩
  have hlt : |N₁ - N₂| < 2 * a := abs_lt.mpr ⟨by linarith, by linarith⟩
  have := Int.eq_zero_of_abs_lt_dvd hd hlt
  linarith

/-- TR (ii): for `2 W < 2 a`, at most one `j` puts `2 j a - d^2` in `[-W, W]`. -/
theorem tr_unique_j (a d W j₁ j₂ : ℤ) (hW : W < a)
    (l1 : -W ≤ 2 * j₁ * a - d ^ 2) (u1 : 2 * j₁ * a - d ^ 2 ≤ W)
    (l2 : -W ≤ 2 * j₂ * a - d ^ 2) (u2 : 2 * j₂ * a - d ^ 2 ≤ W) : j₁ = j₂ := by
  have hdiff : 2 * a * (j₁ - j₂) ≤ 2 * W := by nlinarith
  have hdiff' : 2 * a * (j₂ - j₁) ≤ 2 * W := by nlinarith
  by_contra hne
  rcases lt_or_gt_of_ne hne with h | h
  · have : 1 ≤ j₂ - j₁ := by omega
    nlinarith
  · have : 1 ≤ j₁ - j₂ := by omega
    nlinarith

/-- TR (ii): the bundle formula, `a = 6P - d`, `b = 6P + 2j + d`. -/
theorem tr_bundle (P j d : ℤ) :
    (6 * P - d) * (6 * P + 2 * j + d) - 36 * P ^ 2 = 2 * j * (6 * P - d) - d ^ 2 ∧
      (6 * P - d) * (6 * P + 2 * j + d) - 36 * P ^ 2 = 12 * P * j - 2 * j * d - d ^ 2 := by
  constructor <;> ring

/-- TR (iii): consecutive odd `d` in one bundle step `u` by `4 (j + d + 1)`. -/
theorem tr_step (P j d : ℤ) :
    (12 * P * j - 2 * j * d - d ^ 2) - (12 * P * j - 2 * j * (d + 2) - (d + 2) ^ 2) = 4 * (j + d + 1) := by
  ring

/-- TR (iv): the skip rule. For `p ∣ 6P`: `p ∣ a ↔ p ∣ d` and `p ∣ b ↔ p ∣ 2j + d`. -/
theorem tr_skip (p P j d : ℤ) (hp : p ∣ 6 * P) :
    (p ∣ 6 * P - d ↔ p ∣ d) ∧ (p ∣ 6 * P + 2 * j + d ↔ p ∣ 2 * j + d) := by
  refine ⟨dvd_sub_right hp, ?_⟩
  rw [add_assoc]
  exact dvd_add_right hp

end ParabolaBundles

#print axioms ParabolaBundles.dictionary
#print axioms ParabolaBundles.dictionary_pair
#print axioms ParabolaBundles.step_two
#print axioms ParabolaBundles.at_most_one
#print axioms ParabolaBundles.rr4
#print axioms ParabolaBundles.rr8
#print axioms ParabolaBundles.rr3
#print axioms ParabolaBundles.parity_of_u1
#print axioms ParabolaBundles.parity_of_u3
#print axioms ParabolaBundles.j_of_u7
#print axioms ParabolaBundles.j_of_u3
#print axioms ParabolaBundles.lower_member
#print axioms ParabolaBundles.upper_member
#print axioms ParabolaBundles.tr_one
#print axioms ParabolaBundles.tr_unique_j
#print axioms ParabolaBundles.tr_bundle
#print axioms ParabolaBundles.tr_step
#print axioms ParabolaBundles.tr_skip
