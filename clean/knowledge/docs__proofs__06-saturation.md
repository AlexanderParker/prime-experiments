# docs/proofs/06-saturation.md

## Objects

- Column `k`: "the pair `(6k-1, 6k+1)`" (L14).
- `M`: "a finite set of gears with period `P` and openings `O_M`" (L14-15).
- `F(M)`: "the largest gap between consecutive openings (max-gap convention: the difference of the two openings)" (L15-16).
- `F_2(M)`: "the largest sum of two consecutive gaps, i.e. the largest `x_2 - x_0` over three consecutive openings `x_0 < x_1 < x_2`" (L16-17).
- `u_q`, `a`: for a gear `q` not in `M`, "`u_q` is its tooth value (`6u_q = q -+ 1`) and `a = 2u_q` its smaller letter (file 05)" (L17-18).
- Adjacent frame: "gear 3 included, positions counted among all `n` coprime to 6"; "all lengths are three times the column lengths" (L21-22).

## Laws, each with its status

- Saturation theorem: "Let `q` be a gear not in `M` with `F(M) < 2u_q`. Then `F(M + q) = F_2(M)`" (L26-28). Status: "Kernel: none for the equality (written proof only)" (L68). Measured: "48 `(M, q)` pairs with zero violations" (L72).
- Sufficient size form: "Since `2u_q >= (q-1)/3`, the hypothesis is implied by `3 F(M) < q - 1`" (L30).
- Step 1, no two consecutive openings both struck when `F(M) < 2u_q` (L37-40). Status: kernel `TwoTeeth.kills_gap_ge` (L69).
- Step 2, upper bound `F(M') <= F_2(M)` (L41-46). Status: "merge-law bookkeeping `MergeLaw.newgap_le_step` (step 2)" kernel-checked (L70).
- Step 3, lower bound `F(M') >= F_2(M)`: the copy in which the middle opening is struck, "there are exactly two such `j`" (L47-53). Status: kernel `AnchorChain.copy_phase` and `AnchorChain.phase_bijective` (L69).
- "`F(M+q) >= F_2(M)` always, with equality in the saturated regime" (L107-108). Status: stated; the lower half is "file 07 at `r = 1`" (L92).
- Remark (exact condition for step 1): "What step 1 really needs is that no gap of `M` is congruent to `0`, `+2u_q` or `-2u_q` mod `q` (file 05, T2)" (L56-57). Status: written remark; "The exact rule is the attainment identity of file 08" (L60).
- Instance: "`M = {5, 7}` has `F = 5`, `F_2 = 7`, gap values `{1, 2, 3, 5}`, and `F(M + 11) = 7 = F_2(M)` although `2u_11 = 4 <= 5`: the class `4 mod 11` is simply not a gap of `M`" (L58-60).
- Measured: "`{5, 7}` plus any of `q = 11, 13, 17, 19, 23, 29, 37, 41, 53` gives `F = 7` in column units (`21` in the adjacent frame), an increment of 2 (`6`) every time" (L73-74).
- Limitation, stated as fact: "along the consecutive chain `q'` is the next prime after the top gear of `M` and `q' < F(M)` from machine 13 on (`47` against `354` at m47)" (L62-63).

## Regularities whose mechanism is open

- "`q' < F(M)` from machine 13 on (`47` against `354` at m47)" (L62-63): stated with one quoted instance and mechanism: open.
- "`{5, 7}` plus any of `q = 11, 13, 17, 19, 23, 29, 37, 41, 53` gives `F = 7`" (L73-74): the theorem covers gears with `F(M) < 2u_q`; for `q = 11` the document gives the residue reason (L58-60); the list is otherwise reported as a computed check without a per-gear reason.

## Construction arguments

- "No two consecutive openings are both struck": consecutive openings of `M` are less than `2u_q` apart, and "any two distinct struck columns of `q` are at least `2u_q` apart" (L37-40).
- The record `F_2(M)` must appear: "By file 05 (A) there is a copy `j` in which `x_1 + jP` is struck by `q` (there are exactly two such `j`). Translation by `jP` preserves the openings of `M`" and by step 1 the neighbours are not struck, so "`x_2 - x_0 = F_2(M)` is a gap of `M'`" (L47-53).
- Every new gap is at most two old gaps merged: "By step 1 there is at most one opening of `M` strictly between `y` and `z`, so `z - y` is one gap of `M` or the sum of two consecutive gaps of `M`" (L41-46).

## Open leads

- "Kernel: none for the equality (written proof only)" (L68): no kernel statement of the saturation equality is recorded in this document.
- The exact residue condition of the remark (L56-57) is handed to file 08 ("The exact rule is the attainment identity of file 08", L60); picked up there (see file 08 section).
