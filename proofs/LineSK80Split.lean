import LineSK79Forest

/-!
# Line S, K80: the split of a leg modulo a gear

The exact step relation is divisibility in the integers (K66 `step_iff_dvd`). Modulo a gear `d` it becomes total:

* `mod_step_total`: every column steps modulo `d` to every column `z` with `1 - 6z` prime to `d`.
* `split_mod_free`: every unit column is a row modulo `d` of every leg column.
* `target_split_mod`: for a gear prime to 6, every leg column has a split modulo `d` whose row column has its mirror
  slot divisible by `d`. No congruence on the leg values excludes a target.
* `crt_free`: congruences at a modulus prime to `d` leave the residue modulo `d` free.
* `edge_of_residue`, `edge_class`: an edge `n → n'` is a residue condition on `n` modulo the twin member `q`; it holds
  on the whole class of `n` modulo `36 n'^2 - 1` below `n'`.
-/

namespace LineS

theorem mod_step_total {d x z : ℤ} (h : IsCoprime d (1 - 6 * z)) : ∃ k, d ∣ cplus k z + x := by
  obtain ⟨a, b, hab⟩ := h
  refine ⟨-b * (x + z), (x + z) * a, ?_⟩
  unfold cplus
  linear_combination (-(x + z)) * hab

theorem split_mod_free {d x c : ℤ} (h : IsCoprime d (1 - 6 * x)) : ∃ t, d ∣ cplus x t - c := by
  obtain ⟨k, hk⟩ := mod_step_total (x := -c) h
  refine ⟨k, ?_⟩
  rw [cplus_comm, show cplus k x - c = cplus k x + -c by ring]
  exact hk

theorem target_split_mod {d : ℤ} (h : IsCoprime d 6) (c : ℤ) :
    ∃ x t, d ∣ 1 + 6 * x ∧ d ∣ cplus x t - c := by
  obtain ⟨a, b, hab⟩ := h
  refine ⟨-b, 3 * b * (c + b), ⟨a, by linear_combination (-1 : ℤ) * hab⟩, -(c + b) * (a + 3 * a * b), ?_⟩
  unfold cplus
  linear_combination (c + b) * (1 + 3 * b) * hab

theorem crt_free {d M : ℤ} (h : IsCoprime d M) (r s : ℤ) : ∃ q, d ∣ q - r ∧ M ∣ q - s := by
  obtain ⟨a, b, hab⟩ := h
  refine ⟨r * b * M + s * a * d, ⟨(s - r) * a, ?_⟩, ⟨(r - s) * b, ?_⟩⟩
  · linear_combination r * hab
  · linear_combination s * hab

/-- An edge read from a residue: if the twin member `q` of `n'` is a row at level `k` of a base `r`, it is a row at
level `k` of every base congruent to `r` modulo `q`. -/
theorem edge_of_residue {n n' r q : ℤ} (k : ℕ) (hk : 1 ≤ k) (hn : n < n') (ht : twinBase n')
    (hq : q = 6 * n' - 1 ∨ q = 6 * n' + 1) (hr : q ∣ Tc^[k] (6 * r) - 1 ∨ q ∣ Tc^[k] (6 * r) + 1)
    (hc : q ∣ n - r) : succEdge n n' := by
  refine ⟨hn, ht, k, hk, q, hq, ?_⟩
  rcases hr with h1 | h1
  · left
    exact (row_class hc k 1).mpr h1
  · right
    have h2 : q ∣ Tc^[k] (6 * r) - -1 := by rw [sub_neg_eq_add]; exact h1
    have h3 := (row_class hc k (-1)).mpr h2
    rwa [sub_neg_eq_add] at h3

/-- An edge `n → n'` is carried by the whole class of `n` modulo `36 n'^2 - 1`, below `n'`. -/
theorem edge_class {n n' m : ℤ} (h : succEdge n n') (hm : m < n') (hd : 36 * n' ^ 2 - 1 ∣ m - n) :
    succEdge m n' := by
  obtain ⟨_, ht, k, hk, q, hq, hdiv⟩ := h
  have hq' := hq
  have hq36 : q ∣ 36 * n' ^ 2 - 1 := by
    rcases hq' with e | e
    · rw [e]; exact ⟨6 * n' + 1, by ring⟩
    · rw [e]; exact ⟨6 * n' - 1, by ring⟩
  exact edge_of_residue k hk hm ht hq hdiv (dvd_trans hq36 hd)

/-- If the tower root `u` satisfies `u^(2 * 3^(j+1)) = 1`, then level `j` of the tower is `±1` or `±2`: the gear is a
row at a level `≤ j` or a pin. -/
theorem power_level_field {F : Type*} [Field F] (X : ℤ) (u : F) (hu : u ≠ 0) (hX : u + u⁻¹ = (X : F)) (j : ℕ)
    (h6 : u ^ (2 * 3 ^ (j + 1)) = 1) :
    (((Tc^[j] X ^ 2 - 4) * (Tc^[j] X ^ 2 - 1) : ℤ) : F) = 0 := by
  have e : ((Tc^[j] X : ℤ) : F) = u ^ (3 ^ j) + (u ^ (3 ^ j))⁻¹ := by
    rw [level_lucas, lucV_field X u hu hX, inv_pow]
  have hv0 : u ^ (3 ^ j) ≠ 0 := pow_ne_zero _ hu
  have hv6 : (u ^ (3 ^ j)) ^ 6 = 1 := by
    rw [← pow_mul, show 3 ^ j * 6 = 2 * 3 ^ (j + 1) by ring]
    exact h6
  have key : ∀ v : F, v ≠ 0 →
      ((v + v⁻¹) ^ 2 - 4) * ((v + v⁻¹) ^ 2 - 1) = (v ^ 2 - 1) * (v ^ 6 - 1) * v⁻¹ ^ 4 := by
    intro v hv
    field_simp
    ring
  push_cast
  rw [e, key _ hv0, hv6]
  ring

/-- The power law at a twin member `q` with `q - 1 = c * 2 * 3^(j+1)`: if the tower root of `X` is a `c`-th power in
`ZMod q`, then `q` divides `(T^j X^2 - 4)(T^j X^2 - 1)`. -/
theorem power_level (q : ℕ) [Fact q.Prime] (X : ℤ) (w : ZMod q) (hw : w ≠ 0) (c j : ℕ)
    (hq : q - 1 = c * (2 * 3 ^ (j + 1))) (hX : w ^ c + (w ^ c)⁻¹ = (X : ZMod q)) :
    (q : ℤ) ∣ (Tc^[j] X ^ 2 - 4) * (Tc^[j] X ^ 2 - 1) := by
  rw [← ZMod.intCast_zmod_eq_zero_iff_dvd]
  apply power_level_field X (w ^ c) (pow_ne_zero _ hw) hX j
  rw [← pow_mul, ← hq]
  exact ZMod.pow_card_sub_one_eq_one hw

end LineS