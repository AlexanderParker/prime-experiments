import LineSK43LocalSlack

/-!
# Line S, K44: the size of (K_q, g); the 9th-power and 5 layers

* `avg_hits` (session 73, (a)): for a row `p` striking the classes `v` and `v + h` (`h ≠ 0 mod p`), the hits on a
  finite set `U` summed over the `p` phases are `2 |U|`.
* `group_cap` ((c)): groups of size at most `G` carry at most `2 (G - 1)` times the number of rows.
* `D9_unit` (B): `T(T(v + 1/v)) = v^9 + 1/v^9`.
* `D5_unit` (C'): `D_5(v + 1/v) = v^5 + 1/v^5`, `D_5 y = y^5 - 5y^3 + 5y`.
* `l_tower`: `(l - 2)/(l - 1) + 1/(l^2 - 1) = (l^2 - l - 1)/(l^2 - 1)`, the share of rows an `l`-tower leaves.
* `three_shares`: the 3-tower shares `5/9`, `41/81`.
-/

namespace LineS

theorem avg_hits (U : Finset ℕ) {p h : ℕ} (hp : 0 < p) (hh : h % p ≠ 0) :
    ∑ v ∈ Finset.range p, (U.filter (fun x => x % p = v ∨ x % p = (v + h) % p)).card = 2 * U.card := by
  have hcp : h % p < p := Nat.mod_lt _ hp
  have hc : 0 < h % p := Nat.pos_of_ne_zero hh
  have m2 : ∀ y, y < 2 * p → y % p = if y < p then y else y - p := by
    intro y hy
    split_ifs with h1
    · exact Nat.mod_eq_of_lt h1
    · rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
  have key : ∀ a v, a < p → v < p → (a = (v + h) % p ↔ (a + p - h % p) % p = v) := by
    intro a v ha hv
    rw [Nat.add_mod, Nat.mod_eq_of_lt hv, m2 (v + h % p) (by omega), m2 (a + p - h % p) (by omega)]
    split_ifs <;> omega
  have split : ∀ v ∈ Finset.range p, (U.filter (fun x => x % p = v ∨ x % p = (v + h) % p)).card =
      (U.filter (fun x => x % p = v)).card + (U.filter (fun x => (x % p + p - h % p) % p = v)).card := by
    intro v hv
    have hv' : v < p := Finset.mem_range.mp hv
    have e : U.filter (fun x => x % p = (v + h) % p) = U.filter (fun x => (x % p + p - h % p) % p = v) :=
      Finset.filter_congr (fun x _ => key (x % p) v (Nat.mod_lt _ hp) hv')
    rw [Finset.filter_or, e]
    apply Finset.card_union_of_disjoint
    rw [Finset.disjoint_filter]
    intro x _ h1 h2
    rw [h1] at h2
    have := (key v v hv' hv').mpr h2
    rw [Nat.add_mod, Nat.mod_eq_of_lt hv', m2 (v + h % p) (by omega)] at this
    split_ifs at this <;> omega
  rw [Finset.sum_congr rfl split, Finset.sum_add_distrib, two_mul]
  congr 1
  · exact (Finset.card_eq_sum_card_fiberwise (fun x _ => Finset.mem_range.mpr (Nat.mod_lt x hp))).symm
  · exact (Finset.card_eq_sum_card_fiberwise (fun x _ => Finset.mem_range.mpr (Nat.mod_lt _ hp))).symm

theorem group_cap {ι : Type*} (s : Finset ι) (g : ι → ℕ) (G : ℕ) (hg : ∀ i ∈ s, g i ≤ G) :
    ∑ i ∈ s, 2 * g i * (g i - 1) ≤ 2 * (G - 1) * ∑ i ∈ s, g i := by
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro i hi
  have h := hg i hi
  have : g i - 1 ≤ G - 1 := by omega
  calc 2 * g i * (g i - 1) = 2 * (g i - 1) * g i := by ring
    _ ≤ 2 * (G - 1) * g i := by gcongr

theorem D9_unit {F : Type*} [Field F] {v : F} (hv : v ≠ 0) :
    ((v + v⁻¹) ^ 3 - 3 * (v + v⁻¹)) ^ 3 - 3 * ((v + v⁻¹) ^ 3 - 3 * (v + v⁻¹)) = v ^ 9 + (v ^ 9)⁻¹ := by
  rw [T_unit hv, T_unit (pow_ne_zero 3 hv), ← pow_mul]

theorem D5_unit {F : Type*} [Field F] {v : F} (hv : v ≠ 0) :
    (v + v⁻¹) ^ 5 - 5 * (v + v⁻¹) ^ 3 + 5 * (v + v⁻¹) = v ^ 5 + (v ^ 5)⁻¹ := by
  field_simp
  ring

theorem l_tower {l : ℚ} (hl : 2 ≤ l) :
    (l - 2) / (l - 1) + 1 / (l ^ 2 - 1) = (l ^ 2 - l - 1) / (l ^ 2 - 1) := by
  have h1 : l - 1 ≠ 0 := by linarith
  have h2 : l ^ 2 - 1 ≠ 0 := by nlinarith
  field_simp
  ring

theorem three_shares :
    (2 / 3 : ℚ) * (2 / 3) + 1 / 3 * (1 / 3) = 5 / 9 ∧
    (2 / 3 : ℚ) * (2 / 3) + 2 / 9 * (6 / 27) + 1 / 9 * (1 / 9) = 41 / 81 ∧
    (1 / 3 : ℚ) * (1 / 2) * (4 / 5) = 2 / 15 ∧ (1 / 3 : ℚ) * (1 / 2) * (19 / 24) = 19 / 144 := by
  norm_num

end LineS
