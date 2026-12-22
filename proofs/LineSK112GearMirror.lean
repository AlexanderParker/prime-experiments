import LineSK111TowerBand

/-!
# Line S, K112: the tooth gears strike at the mirror offsets (session 170)

With N = 6 * 3^v, a gear is a number a N + e with e = 1 or e = -1 (a member of the column 3^v a).
- `gear_coprime`: a gear is coprime to N.
- `gear_strike`: the gear a N + e divides the member N w + s (s = 1 or -1) exactly when it divides w - s e a.
  So a gear strikes the members of the column coordinate w at the two offsets e a and -e a from the origin 0: the
  right member at w = e a, the left member at its mirror w = -e a, modulo the gear. The offset is the gear's own
  column index a.
- `toothP_gear`, `toothM_gear`: every tooth carries its gears at these offsets.
- `band_gear_P`, `band_gear_M`: a composite all-deep member of level v below F^3 is struck by a gear a N + e, a >= 1,
  at its mirror offset. So on the aligned set of the band, the only rows that separate a tooth column from a twin
  column are the gears a N +- 1, and each strikes at its own column index.
-/

namespace LineS

theorem gear_coprime (N a e : ℤ) (he : e = 1 ∨ e = -1) : IsCoprime (a * N + e) N := by
  refine ⟨e, -(e * a), ?_⟩
  rcases he with rfl | rfl <;> ring

theorem gear_strike (N a e s w : ℤ) (he : e = 1 ∨ e = -1) (hs : s = 1 ∨ s = -1) :
    (a * N + e) ∣ (N * w + s) ↔ (a * N + e) ∣ (w - s * e * a) := by
  have key : N * (w - s * e * a) = (N * w + s) - s * e * (a * N + e) := by
    rcases he with rfl | rfl <;> rcases hs with rfl | rfl <;> ring
  constructor
  · intro h
    have h2 : (a * N + e) ∣ N * (w - s * e * a) := by
      rw [key]
      exact dvd_sub h (dvd_mul_left _ _)
    exact (gear_coprime N a e he).dvd_of_dvd_mul_left h2
  · intro h
    have h2 : (a * N + e) ∣ N * (w - s * e * a) := dvd_mul_of_dvd_right h N
    rw [key] at h2
    have h3 := dvd_add h2 (dvd_mul_left (a * N + e) (s * e))
    rwa [sub_add_cancel] at h3

theorem toothP_gear {v : ℕ} {w : ℤ} (h : toothP v w) :
    ∃ a e : ℤ, 1 ≤ a ∧ (e = 1 ∨ e = -1) ∧ (a * (6 * 3 ^ v) + e) ∣ (6 * 3 ^ v * w + 1) ∧
      (a * (6 * 3 ^ v) + e) ∣ (w - e * a) := by
  obtain ⟨a, b, e, ha, _, he, rfl⟩ := h
  refine ⟨a, e, ha, he, ⟨b * (6 * 3 ^ v) + e, ?_⟩, ⟨b, ?_⟩⟩
  · rcases he with rfl | rfl <;> ring
  · rcases he with rfl | rfl <;> ring

theorem toothM_gear {v : ℕ} {w : ℤ} (h : toothM v w) :
    ∃ a b : ℤ, 1 ≤ a ∧ 1 ≤ b ∧ (a * (6 * 3 ^ v) + 1) ∣ (w + a) ∧ (b * (6 * 3 ^ v) - 1) ∣ (w - b) ∧
      6 * 3 ^ v * w - 1 = (a * (6 * 3 ^ v) + 1) * (b * (6 * 3 ^ v) - 1) := by
  obtain ⟨a, b, ha, hb, rfl⟩ := h
  exact ⟨a, b, ha, hb, ⟨b, by ring⟩, ⟨a, by ring⟩, by ring⟩

theorem band_gear_P {v : ℕ} {w : ℤ} (hw : 1 ≤ w) (hd : deep v (6 * 3 ^ v * w + 1))
    (hs : 6 * 3 ^ v * w + 1 < (6 * 3 ^ v - 1) ^ 3) (hnp : ¬ Prime (6 * 3 ^ v * w + 1)) :
    ∃ a e : ℤ, 1 ≤ a ∧ (e = 1 ∨ e = -1) ∧ (a * (6 * 3 ^ v) + e) ∣ (6 * 3 ^ v * w + 1) ∧
      (a * (6 * 3 ^ v) + e) ∣ (w - e * a) :=
  toothP_gear (toothP_of_deep hw hd hs hnp)

theorem band_gear_M {v : ℕ} {w : ℤ} (hw : 1 ≤ w) (hd : deep v (6 * 3 ^ v * w - 1))
    (hs : 6 * 3 ^ v * w - 1 < (6 * 3 ^ v - 1) ^ 3) (hnp : ¬ Prime (6 * 3 ^ v * w - 1)) :
    ∃ a b : ℤ, 1 ≤ a ∧ 1 ≤ b ∧ (a * (6 * 3 ^ v) + 1) ∣ (w + a) ∧ (b * (6 * 3 ^ v) - 1) ∣ (w - b) ∧
      6 * 3 ^ v * w - 1 = (a * (6 * 3 ^ v) + 1) * (b * (6 * 3 ^ v) - 1) :=
  toothM_gear (toothM_of_deep hw hd hs hnp)

end LineS
