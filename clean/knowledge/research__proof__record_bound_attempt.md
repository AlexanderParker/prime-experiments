# research/proof/record_bound_attempt.md

## Objects

- a1. The m-line record `R_y`: "the m-line record R_y of the wheel of the gears 5..y (the longest run of consecutive k with every column (12k - 1, 12k + 1) struck by some gear up to y)" (L4-5).
- a2. Paint: "Gear h paints two classes, so it paints at most 2 ceil(R/h) of the R columns" (L10-11).
- a3. The budget: `R <= sum over the gears of 2 ceil(R/h)` for a fully painted run of R columns (L13-14).
- a4. The budget bound: "the largest R with sum 2 ceil(R/h) >= R, a finite number" when `2 sum(1/h) < 1` (L17-18).
- a5. Paint per column of the true runs: "the true runs use the paint tightly (1.00 to 1.38 per column)" (L37).
- a6. The teeth as "close pairs (-+12^-1 mod h)" (L57-58).

## Laws, each with its status

- b1. Lemma 1 (paint per gear): "In R consecutive integers k, the number of k in a given residue class mod h is at most ceil(R/h)." PROVED (L9-11, L67).
- b2. Lemma 2 (the budget): "If R consecutive columns are all painted by the gears 5..y then R <= sum over the gears of 2 ceil(R/h)." PROVED (L13-15, L67).
- b3. Theorem (the budget bound): PROVED (L17-18, L67). Values: y=5 bound 2 (true 2); y=7 bound 8 (true 4); y=11 bound 36 (true 7); y>=13 "none" (L20-28).
- b4. `R_5 < 25/12`: PROVED ("2 < 2.08, tight") (L30, L67).
- b5. `R_y` for `y <= 29`: EXACT "by full-period computation": 2, 4, 7, 9, 17, 34, 43 at y = 5, 7, 11, 13, 17, 23, 29 (L20-28, L68).
- b6. `2 sum 1/h` = 0.400, 0.686, 0.868, 1.021, 1.139, 1.331, 1.400; exceeds 1 from y = 13 (L20-28, L31-32).
- b7. Pair overlaps: "the teeth of different gears fall on the same column exactly as the Chinese remainder theorem places them, 4 R/(h h') columns per pair, and so on for triples" (L39-41).
- b10. OPEN: "R_y < y^2/12 for y >= 7 (true to 29 by computation)" (L69).

## Regularities whose mechanism is open

- c1. True runs use paint at 1.00 to 1.38 per column, "far below what the budget allows"; "overlaps are forced by something the budget does not see" (L37-39).
- c2. "the record grows like y^2 with constant between 1/20 and 1/12 in reach; the certified records F(q) of the full machine sit at 0.28 to 0.42 of q^2/6" (L60-61). mechanism: open: "A proof must produce a structural reason the constant stays below 1/12" (L61-62).
- c3. "the record run sits where 5 and 7 interleave without slack and each larger gear places one double tooth" (L59-60) - listed as a fact available, no derivation here.
- c4. `R_y < y^2/12` "true to 29 by computation" (L69).

## Construction arguments

- g1. Lemma 1: "the class members are spaced exactly h apart" hence at most `ceil(R/h)` per class and `2 ceil(R/h)` per gear (L9-11). Complete.
- g2. Lemma 2: "every column is painted by at least one gear, so the total paint is at least R, and Lemma 1 bounds each gear's paint" (L14-15).
- g3. Overlaps by placement: "overlaps are forced by something the budget does not see: the teeth of different gears fall on the same column exactly as the Chinese remainder theorem places them" (L39-41).
- g5. "the wheel is symmetric about every multiple of every gear, so runs come in mirror pairs" (L58-59). Stated as available; not continued.
---

## The owner's words

- d1. "Owner: given the mechanism for growth, make a proof for the bound." (L3; written as a report of the owner's instruction, not in quotation marks). "The bound wanted: for every prime y, the m-line record R_y ... is below y^2/12." (L3-5).

## Open leads

- f1. "OPEN: R_y < y^2/12 for y >= 7 (true to 29 by computation), which is the one open statement of the proof document in the sub-machine's coordinates." (L69-70).
- f2. "A reason, from the teeth themselves, that the union of the two-class progressions of the gears 5..y cannot contain y^2/12 consecutive k." (L56-57) - named as what is needed; not produced.
- f3. The "Facts available" list (close pairs; symmetry about every multiple of every gear; 5 and 7 interleave without slack and each larger gear places one double tooth; constant between 1/20 and 1/12) (L57-61) - listed, not used further in this document.
