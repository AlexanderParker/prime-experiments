import Mathlib

/-!
# Island lists by exact decision (clean room node R.7, 2026-11-22)

`islB k i`: no `c` in `1 .. k - 1` has `c² + 6i` equal to `0, 1` or `2` mod `k`. The lists for
rows 5 to 47 and the offsets no row 7..11 or 7..13 reaches, decided by the kernel on natural
numbers. `GearColumnX` carries `islB` to the strikes of the three-tooth machine.
-/

namespace GearColumnRun

/-- Offset `i` is an island of row `k`: no nonzero `c` has `c² + 6i ∈ {0, 1, 2}` mod `k`. -/
def islB (k i : ℕ) : Bool :=
  (List.range k).all fun c => c == 0 ||
    !((c * c + 6 * i) % k == 0 || (c * c + 6 * i) % k == 1 || (c * c + 6 * i) % k == 2)

/-- The island lists for rows 5 to 47. -/
theorem island_lists :
    [5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47].map
        (fun k => (List.range k).filter (fun i => islB k i)) =
      [[], [5], [10], [10, 12], [2, 4], [1, 17], [8, 12, 16], [2, 8], [12, 17, 21, 24],
        [4, 21, 28, 34], [5, 9, 16, 23, 32, 39], [9, 10, 17, 24, 40],
        [3, 16, 17, 24, 25, 32]] := by
  decide +kernel

/-- The offsets no row 7 or 11 reaches: one class mod 77. -/
theorem island_B11 : (List.range 77).filter (fun i => islB 7 i && islB 11 i) = [54] := by
  decide +kernel

/-- The offsets no row 7, 11 or 13 reaches: two classes mod 1001. -/
theorem island_B13 :
    (List.range 1001).filter (fun i => islB 7 i && islB 11 i && islB 13 i) = [285, 439] := by
  decide +kernel

end GearColumnRun
