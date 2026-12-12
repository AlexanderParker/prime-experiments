import LineSK101Depth

/-!
# Line S, K102: the level-keeping step (session 141)

A step of the walk keeps the level `k` when its gear has depth at least `k`. In a slot of depth at least `k`
the gear and its cofactor are then both of depth at least `k`, so a kept step costs a factor `F_k` in size.
-/

namespace LineS

/-- A gear of depth at least `k` other than `+-1` is at least `F_k`. -/
theorem keep_gear {k : ℕ} {g : ℤ} (hg : atDepth k g) (h1 : g ≠ 1) (h2 : g ≠ -1) : 6 * 3 ^ k - 1 ≤ |g| := by
  have h := class_floor h1 h2 (show (2 : ℤ) * 3 ^ (k + 1) ∣ g - 1 ∨ (2 : ℤ) * 3 ^ (k + 1) ∣ g + 1 from hg)
  have e : (2 : ℤ) * 3 ^ (k + 1) - 1 = 6 * 3 ^ k - 1 := by ring
  rw [e] at h
  exact h

/-- In a product of depth at least `k`, a factor of depth at least `k` leaves a cofactor of depth at least `k`. -/
theorem keep_both {k : ℕ} {s g c : ℤ} (hs : atDepth k s) (hsc : s = g * c) (hg : atDepth k g) : atDepth k c :=
  pm_cancel (show pmOne (2 * 3 ^ (k + 1)) (c * g) by rw [mul_comm c g, ← hsc]; exact hs) hg

/-- The kept step: a gear of depth at least `k` in a slot of depth at least `k` with a cofactor other than
`+-1` is at most the slot divided by `F_k`. -/
theorem keep_step {k : ℕ} {s g c : ℤ} (hs : atDepth k s) (hsc : s = g * c) (hg : atDepth k g) (hc1 : c ≠ 1)
    (hc2 : c ≠ -1) : (6 * 3 ^ k - 1) * |g| ≤ |s| := by
  have h := keep_gear (keep_both hs hsc hg) hc1 hc2
  rw [hsc, abs_mul]
  have hg0 : 0 ≤ |g| := abs_nonneg g
  nlinarith [mul_le_mul_of_nonneg_left h hg0]

end LineS
