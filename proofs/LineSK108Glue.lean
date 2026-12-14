import LineSK107Band

/-!
# Line S, K108: the double tooth of a column is glued from its two members

`Q = (1 + 6y)(1 - 6y)`. A level-`v` tower point `Y = T^v(6n)` lies on the double tooth of the column `y` when
`Q ∣ Y - 6y` (`tooth_law`, K64): the right leg `Y + 1` carries `1 + 6y` and the left leg `Y - 1` carries `1 - 6y`.

* `iter_modEq`: `T^v` respects congruences.
* `tooth_glue`: if `1 + 6y` divides the right leg of one base `a` and `1 - 6y` divides the left leg of another base
  `b`, both at level `v`, then the base `n = a e1 + b e2` (the idempotents of `member_coprime`) carries both: its
  tower point lies on the double tooth of `y`.
* `tooth_glue_iff`: a level-`v` tower point on the double tooth of `y` exists iff each member separately lies under a
  level-`v` leg of its sign. The alignment of a left leg with a right leg at `y` is the depth of the two members,
  glued by the Chinese remainder theorem; it carries no input beyond them.

Prior art: the Chinese remainder theorem.
-/

namespace LineS

theorem iter_modEq {m x z : ℤ} (h : x ≡ z [ZMOD m]) (v : ℕ) : Tc^[v] x ≡ Tc^[v] z [ZMOD m] := by
  induction v with
  | zero => simpa using h
  | succ j ih =>
      rw [Function.iterate_succ_apply', Function.iterate_succ_apply']
      exact T_modEq ih

theorem tooth_glue {y a b : ℤ} {v : ℕ} (ha : (1 + 6 * y) ∣ Tc^[v] (6 * a) + 1)
    (hb : (1 - 6 * y) ∣ Tc^[v] (6 * b) - 1) :
    ∃ n : ℤ, (1 + 6 * y) * (1 - 6 * y) ∣ Tc^[v] (6 * n) - 6 * y := by
  refine ⟨a * (-3 * y * (1 - 6 * y)) + b * ((1 - 3 * y) * (1 + 6 * y)), ?_⟩
  set n := a * (-3 * y * (1 - 6 * y)) + b * ((1 - 3 * y) * (1 + 6 * y)) with hn
  have hma : 6 * n ≡ 6 * a [ZMOD (1 + 6 * y)] :=
    Int.modEq_iff_dvd.mpr ⟨-6 * (b - a) * (1 - 3 * y), by rw [hn]; ring⟩
  have hmb : 6 * n ≡ 6 * b [ZMOD (1 - 6 * y)] :=
    Int.modEq_iff_dvd.mpr ⟨-6 * (a - b) * (-3 * y), by rw [hn]; ring⟩
  have da : (1 + 6 * y) ∣ Tc^[v] (6 * a) - Tc^[v] (6 * n) := Int.modEq_iff_dvd.mp (iter_modEq hma v)
  have db : (1 - 6 * y) ∣ Tc^[v] (6 * b) - Tc^[v] (6 * n) := Int.modEq_iff_dvd.mp (iter_modEq hmb v)
  have h1 : (1 + 6 * y) ∣ Tc^[v] (6 * n) + 1 := by
    have := dvd_sub ha da
    rwa [show Tc^[v] (6 * a) + 1 - (Tc^[v] (6 * a) - Tc^[v] (6 * n)) = Tc^[v] (6 * n) + 1 by ring] at this
  have h2 : (1 - 6 * y) ∣ Tc^[v] (6 * n) - 1 := by
    have := dvd_sub hb db
    rwa [show Tc^[v] (6 * b) - 1 - (Tc^[v] (6 * b) - Tc^[v] (6 * n)) = Tc^[v] (6 * n) - 1 by ring] at this
  exact (tooth_law _ y).mp ⟨h1, h2⟩

theorem tooth_glue_iff (y : ℤ) (v : ℕ) :
    (∃ n : ℤ, (1 + 6 * y) * (1 - 6 * y) ∣ Tc^[v] (6 * n) - 6 * y) ↔
      ((∃ a : ℤ, (1 + 6 * y) ∣ Tc^[v] (6 * a) + 1) ∧ (∃ b : ℤ, (1 - 6 * y) ∣ Tc^[v] (6 * b) - 1)) := by
  constructor
  · rintro ⟨n, hn⟩
    have h := (tooth_law _ y).mpr hn
    exact ⟨⟨n, h.1⟩, ⟨n, h.2⟩⟩
  · rintro ⟨⟨a, ha⟩, ⟨b, hb⟩⟩
    exact tooth_glue ha hb

end LineS
