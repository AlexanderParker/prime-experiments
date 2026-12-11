import LineSK64Meet

/-!
# Line S, K65: the bridge across levels

Level value `Y_k = T^k X`, `T x = x^3 - 3x`, left leg `N_k = Y_k - 1`, right leg `N'_k = Y_k + 1`. A row is a signed
number `ps = 1 - 6x`; its arrows are the numbers dividing `ps - 2`.

* `gate_step_N`, `gate_stay_N`, `gate_step_N'`, `gate_stay_N'`, `gate_later_N`, `gate_later_N'`: the fixed points
  `2` and `-2` of `T` hold a row of an earlier level. A row of `N_k` divides `Y_K + 2` and a row of `N'_k` divides
  `Y_K - 2` at every later level `K > k` (`T x + 2 = (x + 2)(x - 1)^2`, `T x - 2 = (x - 2)(x + 1)^2`).
* `gate_cop_iff`, `fix_arrow_R`, `fix_arrow_L`, `fix_arrow_R'`, `fix_arrow_L'`: a number `r = 1 - 6 kr` dividing
  `Z + 2` (resp. `Z - 2`) is an arrow of a row `ps` of a split `ps (1 - 6t)` of `Z + 1` or `-(Z - 1)`, with `r` coprime
  to the cofactor, iff one linear congruence on the cofactor column holds: `4t = 1` for the crossed forms, `12t = -1`
  for the same-side forms.
* `cross_level_NR`, `cross_level_NL`, `cross_level_N'R`, `cross_level_N'L`: the same read across levels, for a row of
  `N_k` or `N'_k` and a row of a leg at any level `k + 1 + j`.
* `gate_miss_L`, `gate_miss_R`, `gate_miss_L'`, `gate_miss_R'`: a gate is never an arrow of a whole leg (unless it is
  a unit); the bridge of a prime leg (K64) and the bridge across levels are disjoint at the first step.
* `step_of_dvd`, `arrow_step`, `common_arrow`, `gate_bridge_N`, `gate_bridge_N'`: a common arrow of a row of each leg
  carries every walk from it to a walk from each of the two rows; for a row of an earlier level the two arrows are the
  two congruences.
-/

namespace LineS

theorem gate_step_N (r Y : ℤ) (h : r ∣ Y - 1) : r ∣ Tc Y + 2 := by
  rw [T_add_two]
  exact Dvd.dvd.mul_left (dvd_pow h two_ne_zero) _

theorem gate_stay_N (r Y : ℤ) (h : r ∣ Y + 2) : r ∣ Tc Y + 2 := by
  rw [T_add_two]
  exact Dvd.dvd.mul_right h _

theorem gate_step_N' (r Y : ℤ) (h : r ∣ Y + 1) : r ∣ Tc Y - 2 := by
  rw [T_sub_two]
  exact Dvd.dvd.mul_left (dvd_pow h two_ne_zero) _

theorem gate_stay_N' (r Y : ℤ) (h : r ∣ Y - 2) : r ∣ Tc Y - 2 := by
  rw [T_sub_two]
  exact Dvd.dvd.mul_right h _

theorem gate_later_N (r X : ℤ) (k : ℕ) (h : r ∣ Tc^[k] X - 1) (j : ℕ) : r ∣ Tc^[k + 1 + j] X + 2 := by
  induction j with
  | zero =>
    rw [Nat.add_zero, Function.iterate_succ_apply']
    exact gate_step_N _ _ h
  | succ j ih =>
    rw [show k + 1 + (j + 1) = (k + 1 + j) + 1 by omega, Function.iterate_succ_apply']
    exact gate_stay_N _ _ ih

theorem gate_later_N' (r X : ℤ) (k : ℕ) (h : r ∣ Tc^[k] X + 1) (j : ℕ) : r ∣ Tc^[k + 1 + j] X - 2 := by
  induction j with
  | zero =>
    rw [Nat.add_zero, Function.iterate_succ_apply']
    exact gate_step_N' _ _ h
  | succ j ih =>
    rw [show k + 1 + (j + 1) = (k + 1 + j) + 1 by omega, Function.iterate_succ_apply']
    exact gate_stay_N' _ _ ih

theorem gate_cop_iff {r c m : ℤ} (hc : IsCoprime r c) : r ∣ c * m ↔ r ∣ m :=
  ⟨hc.dvd_of_dvd_mul_left, fun h => h.mul_left c⟩

theorem fix_arrow_R {Z ps t r kr : ℤ} (hk : r = 1 - 6 * kr) (hu : Z + 1 = ps * (1 - 6 * t))
    (hc : IsCoprime r (1 - 6 * t)) (hg : r ∣ Z + 2) : r ∣ ps - 2 ↔ r ∣ 4 * t - 1 := by
  have e : (1 - 6 * t) * (ps - 2) = (Z + 2) + 3 * (4 * t - 1) := by linear_combination (-1 : ℤ) * hu
  have h3 : IsCoprime r 3 := ⟨1, 2 * kr, by rw [hk]; ring⟩
  rw [← gate_cop_iff hc, e, dvd_add_right hg, gate_cop_iff h3]

theorem fix_arrow_L {Z ps t r : ℤ} (hu : -(Z - 1) = ps * (1 - 6 * t))
    (hc : IsCoprime r (1 - 6 * t)) (hg : r ∣ Z + 2) : r ∣ ps - 2 ↔ r ∣ 12 * t + 1 := by
  have e : (1 - 6 * t) * (ps - 2) = -(Z + 2) + (12 * t + 1) := by linear_combination (-1 : ℤ) * hu
  rw [← gate_cop_iff hc, e, dvd_add_right (dvd_neg.mpr hg)]

theorem fix_arrow_R' {Z ps t r : ℤ} (hu : Z + 1 = ps * (1 - 6 * t))
    (hc : IsCoprime r (1 - 6 * t)) (hg : r ∣ Z - 2) : r ∣ ps - 2 ↔ r ∣ 12 * t + 1 := by
  have e : (1 - 6 * t) * (ps - 2) = (Z - 2) + (12 * t + 1) := by linear_combination (-1 : ℤ) * hu
  rw [← gate_cop_iff hc, e, dvd_add_right hg]

theorem fix_arrow_L' {Z ps t r kr : ℤ} (hk : r = 1 - 6 * kr) (hu : -(Z - 1) = ps * (1 - 6 * t))
    (hc : IsCoprime r (1 - 6 * t)) (hg : r ∣ Z - 2) : r ∣ ps - 2 ↔ r ∣ 4 * t - 1 := by
  have e : (1 - 6 * t) * (ps - 2) = -(Z - 2) + 3 * (4 * t - 1) := by linear_combination (-1 : ℤ) * hu
  have h3 : IsCoprime r 3 := ⟨1, 2 * kr, by rw [hk]; ring⟩
  rw [← gate_cop_iff hc, e, dvd_add_right (dvd_neg.mpr hg), gate_cop_iff h3]

theorem cross_level_NR {X ps t r kr : ℤ} {k : ℕ} (hk : r = 1 - 6 * kr) (hr : r ∣ Tc^[k] X - 1) (j : ℕ)
    (hu : Tc^[k + 1 + j] X + 1 = ps * (1 - 6 * t)) (hc : IsCoprime r (1 - 6 * t)) :
    r ∣ ps - 2 ↔ r ∣ 4 * t - 1 :=
  fix_arrow_R hk hu hc (gate_later_N r X k hr j)

theorem cross_level_NL {X ps t r : ℤ} {k : ℕ} (hr : r ∣ Tc^[k] X - 1) (j : ℕ)
    (hu : -(Tc^[k + 1 + j] X - 1) = ps * (1 - 6 * t)) (hc : IsCoprime r (1 - 6 * t)) :
    r ∣ ps - 2 ↔ r ∣ 12 * t + 1 :=
  fix_arrow_L hu hc (gate_later_N r X k hr j)

theorem cross_level_N'R {X ps t r : ℤ} {k : ℕ} (hr : r ∣ Tc^[k] X + 1) (j : ℕ)
    (hu : Tc^[k + 1 + j] X + 1 = ps * (1 - 6 * t)) (hc : IsCoprime r (1 - 6 * t)) :
    r ∣ ps - 2 ↔ r ∣ 12 * t + 1 :=
  fix_arrow_R' hu hc (gate_later_N' r X k hr j)

theorem cross_level_N'L {X ps t r kr : ℤ} {k : ℕ} (hk : r = 1 - 6 * kr) (hr : r ∣ Tc^[k] X + 1) (j : ℕ)
    (hu : -(Tc^[k + 1 + j] X - 1) = ps * (1 - 6 * t)) (hc : IsCoprime r (1 - 6 * t)) :
    r ∣ ps - 2 ↔ r ∣ 4 * t - 1 :=
  fix_arrow_L' hk hu hc (gate_later_N' r X k hr j)

theorem gate_miss_L {Z r : ℤ} (hg : r ∣ Z + 2) (ha : r ∣ -(Z - 1) - 2) : IsUnit r := by
  have h := dvd_add hg ha
  rw [show Z + 2 + (-(Z - 1) - 2) = 1 by ring] at h
  exact isUnit_of_dvd_one h

theorem gate_miss_R {Z r kr : ℤ} (hk : r = 1 - 6 * kr) (hg : r ∣ Z + 2) (ha : r ∣ (Z + 1) - 2) : IsUnit r := by
  have h3 : IsCoprime r 3 := ⟨1, 2 * kr, by rw [hk]; ring⟩
  have h := dvd_sub hg ha
  rw [show Z + 2 - (Z + 1 - 2) = 3 * 1 by ring] at h
  exact isUnit_of_dvd_one (h3.dvd_of_dvd_mul_left h)

theorem gate_miss_L' {Z r kr : ℤ} (hk : r = 1 - 6 * kr) (hg : r ∣ Z - 2) (ha : r ∣ -(Z - 1) - 2) : IsUnit r := by
  have h3 : IsCoprime r 3 := ⟨1, 2 * kr, by rw [hk]; ring⟩
  have h := dvd_add hg ha
  rw [show Z - 2 + (-(Z - 1) - 2) = 3 * (-1) by ring] at h
  exact isUnit_of_dvd_one (dvd_neg.mp (h3.dvd_of_dvd_mul_left h))

theorem gate_miss_R' {Z r : ℤ} (hg : r ∣ Z - 2) (ha : r ∣ (Z + 1) - 2) : IsUnit r := by
  have h := dvd_sub ha hg
  rw [show Z + 1 - 2 - (Z - 2) = 1 by ring] at h
  exact isUnit_of_dvd_one h

theorem step_of_dvd {x z : ℤ} (h : (1 - 6 * z) ∣ 1 + 6 * x) : ∃ k, cwalk [k] x z := by
  obtain ⟨q, hq⟩ := h
  refine ⟨-(x + z * q), z, ?_, rfl⟩
  unfold cplus
  linear_combination z * hq

theorem arrow_step {ps x z : ℤ} (hp : ps = 1 - 6 * x) (h : (1 - 6 * z) ∣ ps - 2) : ∃ k, cwalk [k] x z := by
  apply step_of_dvd
  rw [show 1 + 6 * x = -(ps - 2) by rw [hp]; ring]
  exact dvd_neg.mpr h

theorem common_arrow (w : List ℤ) {ps ps' x x' z y : ℤ} (hp : ps = 1 - 6 * x) (hp' : ps' = 1 - 6 * x')
    (h : (1 - 6 * z) ∣ ps - 2) (h' : (1 - 6 * z) ∣ ps' - 2) (hw : cwalk w z y) :
    (∃ k, cwalk (k :: w) x y) ∧ ∃ k', cwalk (k' :: w) x' y := by
  obtain ⟨k, z1, hz1, e1⟩ := arrow_step hp h
  obtain ⟨k', z2, hz2, e2⟩ := arrow_step hp' h'
  simp only [cwalk] at e1 e2
  rw [e1] at hz1
  rw [e2] at hz2
  exact ⟨⟨k, z, hz1, hw⟩, ⟨k', z, hz2, hw⟩⟩

theorem gate_bridge_N (w : List ℤ) {X ps ps' t t' x x' z y : ℤ} {k : ℕ} (hr : (1 - 6 * z) ∣ Tc^[k] X - 1) (j : ℕ)
    (hp : ps = 1 - 6 * x) (hu : Tc^[k + 1 + j] X + 1 = ps * (1 - 6 * t)) (hc : IsCoprime (1 - 6 * z) (1 - 6 * t))
    (ht : (1 - 6 * z) ∣ 4 * t - 1)
    (hp' : ps' = 1 - 6 * x') (hu' : -(Tc^[k + 1 + j] X - 1) = ps' * (1 - 6 * t'))
    (hc' : IsCoprime (1 - 6 * z) (1 - 6 * t')) (ht' : (1 - 6 * z) ∣ 12 * t' + 1) (hw : cwalk w z y) :
    (∃ k, cwalk (k :: w) x y) ∧ ∃ k', cwalk (k' :: w) x' y :=
  common_arrow w hp hp' ((cross_level_NR rfl hr j hu hc).2 ht) ((cross_level_NL hr j hu' hc').2 ht') hw

theorem gate_bridge_N' (w : List ℤ) {X ps ps' t t' x x' z y : ℤ} {k : ℕ} (hr : (1 - 6 * z) ∣ Tc^[k] X + 1) (j : ℕ)
    (hp : ps = 1 - 6 * x) (hu : Tc^[k + 1 + j] X + 1 = ps * (1 - 6 * t)) (hc : IsCoprime (1 - 6 * z) (1 - 6 * t))
    (ht : (1 - 6 * z) ∣ 12 * t + 1)
    (hp' : ps' = 1 - 6 * x') (hu' : -(Tc^[k + 1 + j] X - 1) = ps' * (1 - 6 * t'))
    (hc' : IsCoprime (1 - 6 * z) (1 - 6 * t')) (ht' : (1 - 6 * z) ∣ 4 * t' - 1) (hw : cwalk w z y) :
    (∃ k, cwalk (k :: w) x y) ∧ ∃ k', cwalk (k' :: w) x' y :=
  common_arrow w hp hp' ((cross_level_N'R hr j hu hc).2 ht) ((cross_level_N'L rfl hr j hu' hc').2 ht') hw

end LineS
