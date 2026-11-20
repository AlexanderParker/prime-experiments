# research/proof/order_law_37_41.md

## Objects

- a1. The order law, restated: "`k*(M; q') = L(M) + 1 = J_max - 1`, where `B_k(M; q')` is the widest span of a level-`k` admissible word that fuses at some phase of `q'` (a word is level-`k` admissible when every `k` consecutive entries of it lie in `D_k(M)`, the table of realised `k`-windows), and `k*` is the least `k` with `B_k <= F(M) + q'`" (lines 14-21).
- a2. The rung: "the engine is `{5..37}` in the column coordinate (column `k` is the pair `(6k - 1, 6k + 1)`; gear `g` strikes `k` iff `k = +-u_g (mod g)` with `u_g = 6^{-1} mod g`), the new gear is `q' = 41`, and `u = 7`, `d = 2u = 14`, so the letters of 41 are `PAD` (a gap `= 0 mod 41`), `UP` (`= 14`), `DOWN` (`= 27`), and the letter floor is `a_L(41) = min(14, 27) = 14`" (lines 27-30).
- a3. The pattern instrument: "a local pattern -- a set `OPEN` of offsets required open and the complementary set `CLOSED` of offsets of `[0, S]` required struck -- is realised in `M` iff there is a choice of `t_g in Z_g`, one per gear, such that (i) no gear strikes any offset of `OPEN` and (ii) every offset of `CLOSED` is struck by some gear" (lines 79-82).
- a4. Offset coordinate of a window: "`g` strikes exactly TWO residue classes of the window, `{t_g, t_g + d_g}` with `d_g = 2u_g mod g` fixed and `t_g = -u_g - x (mod g)` free" (lines 73-75).
- a5. Solvers: "`realised` -- meet in the middle ... the brute-force reference"; "`realised_search` -- exact cover by search ... with a capacity bound" (lines 88-94).
- a6. Certificate: "`ol_witness.py` turns the solver's phase vector back into a column, `x = -(u_g + t_g) (mod g)` for every gear, CRTs it to one integer `x mod P`, and then re-derives the whole window from scratch" (lines 96-99).
- a7. Tables at m37: `D_1(m37)` "75 realised gap values"; `D_2(m37)` "2,053 rows"; `D_3(m37)` "never built ... decided window by window" (lines 122-126).
- a8. The binding word: "`(22, 41, 14, 21)` at phase z = 19, span 98, letters BAD, PAD, UP, BAD and ... its mirror `(21, 14, 41, 22)`" (lines 200-202).

## Laws, each with its status

- b1. Closure ladder gates: `F` = 43, 58, 88 at `23 -> 29`, `29 -> 31`, `31 -> 37`, "`loss = 0` and `over0 = 0` at all three rungs", "`L(m37) = 2` equal to the corpus" (lines 53-64). Exact computation.
- b2. Pattern-realisation criterion (lines 72-82), from "By CRT the map `x -> (x mod g)_g` is a bijection from one period onto the product of the `Z_g`". Gates: G1 m23 complete, 35,937 triples, "0 disagreements"; G2 m29 "all 7,184 realised triples certified, 0 missed; 4,000 sampled unrealised triples, 0 false positives"; G3 search solver "7,184 realised, 0 missed; 6,000 sampled unrealised, 0 false positives"; G4 "91, the record reproduced"; G5 "90, the corpus `F_2(m37) = 90`" (lines 110-114).
- b3. `D_1(m37)`: "75 realised gap values | 1 .. 72 complete, then 77, 85, 88 (73-76, 78-84, 86, 87 are absent)" (line 124); letters of 41 among them "`UP = 14, 55`, `DOWN = 27, 68`, `PAD = 41`. The second pad, 82, is not a realised gap of m37" (lines 128-129).
- b4. "`B_1 = 299`, `B_2 = 161`" recomputed, maximum at `J = J_max = 4` at both levels (lines 136-143); `B_2` binding word "`(35, 41, 27, 58)` at phase z = 20" (line 147).
- b5. "`Q*_3(m37; 41) = 90`, with the witness `(28, 14, 48)`"; "654 words of span above 89, every one decided ... NOTHING above 90 is realised" (lines 174-180).
- b6. "The `J = 4` term at level 3 is 98" (line 198); "`B_3(m37; 41) = max(88, 90, 90, 98) = 98`"; "`B_3 = 98 <= 129`. The margin `budget - B_3` is 31" (lines 206-208). "1,624 words tested, 148 distinct triples decided (22 of them realised)" (line 195).
- b7. "`B_1 >= B_2 >= B_3 >= B_4`: 299, 161, 98, 91" (line 212); `Q*_4 = 91`: "`(21, 14, 41, 15)` at phase z = 20, realised" (line 248); "`Q*_J(m37; 41) = 88, 90, 90, 91` at `J = 1..4`" (line 295).
- b8. "`k*(m37; 41) = 3 = L(m37) + 1 = J_max - 1`. The order law's out-of-sample prediction is CONFIRMED, exactly" (lines 292-293).
- b9. The law's halves after this rung: "`B_{L+1} <= F(M) + q'` at 10 of 10 computable rungs (`5 -> 7 .. 37 -> 41`), margins 3, 6, 9, 7, 7, 13, 3, 16, 7, 31"; "`B_L > F(M) + q'` at 7 of 7 rungs from `13 -> 17` up"; "`k* = L + 1` at 7 of 7 decisive rungs, 0 exceptions"; "The binding term is the deepest fusion `J = J_max` at 8 of 8 rungs" (lines 300-306). Measured.
- b10. Census of middles: "Of those 36 pairs, `D_2(m37)` contains exactly seven" - `(14, 41)`, `(41, 14)` 1,525 each; `(27, 27)` 662 (illegal); `(14, 55)`, `(55, 14)` 3 each (illegal); `(27, 41)`, `(41, 27)` 1 each (lines 266-275); "exactly four legal middles" (line 277).
- b11. "The 4-word itself is NOT realised in m37" (line 241); its two triples are realised with certified columns 957,039,832,745 and 1,060,887,849,347 (lines 234-239).

## Regularities whose mechanism is open

- c1. "`k* = L + 1` at 7 of 7 decisive rungs, 0 exceptions" (line 303); "`B_{L+1} <= F(M) + q'` at 10 of 10 computable rungs" (line 300). Measured; "the lemma of 6.3(ii) is still open" (line 317).
- c2. "The binding term is the deepest fusion `J = J_max` at 8 of 8 rungs" (line 306).
- c3. The gaps of `D_1(m37)`: "1 .. 72 complete, then 77, 85, 88 (73-76, 78-84, 86, 87 are absent)" (line 124). mechanism: open.
- c4. Absent middles: "The cheapest legal letter pair, `(14, 27)` of sum 41 ..., is not a realised 2-window of m37 at all, and neither is any pair involving 68; the second pad, 82, is not even a realised gap value" (lines 279-281). Stated as "a census" (line 265); mechanism: open for the absences.
- c5. "the overshoot is one substitution, in one slot ... the same three gaps, at the same phase, with the closing flank 15 instead of 22" (lines 246-250).
- c6. "the largest margin on the ladder, at the rung whose record slack (38) is also the largest" (lines 309-310).
- c7. "the relaxation is strictly larger than the machine at this rung, as at 4 of the 6 earlier decisive rungs" (lines 211-212).
- c8. Multiplicities of the legal middles: 1,525 each for `(14, 41)`, `(41, 14)`; "two of the four occur at a single opening of m37 apiece" (lines 272-278).

## Construction arguments

- g1. Pattern instrument: "Gear `g` strikes column `k` iff `k = +-u_g (mod g)`. Read that in the OFFSET coordinate of a window starting at column `x`: offset `o` is struck by `g` iff `o = +-u_g - x (mod g)`, i.e. `g` strikes exactly TWO residue classes of the window ... By CRT the map `x -> (x mod g)_g` is a bijection from one period onto the product of the `Z_g`, so as `x` runs over the period the vector `(t_g)_g` runs over every combination, independently. Hence a local pattern ... is realised in `M` iff there is a choice of `t_g in Z_g`" (lines 72-82). "Condition (i) is independent gear by gear (it deletes at most `2|OPEN|` phases of each); condition (ii) is a covering problem on at most `S + 1` offsets and ten gears" (lines 84-85). Does not stop: used as the instrument.
- g2. "At level 3 the terms `J <= 3` are not relaxed at all -- a level-3 admissible word of length at most 3 IS a realised window -- so only the `J = 4` term is relaxed, and its relaxation is one de Bruijn step" (lines 159-161).
- g3. "Level 2 lets a word be assembled from pairs that never sit in one window; level 3 does not, and that is the whole difference between 161 and 98" (lines 153-154).
- g4. "a realised fusing 4-window of span 98 would make `F(41) >= 98`, and `F(41) = 91`. So the binding word is exactly what the relaxation is for -- two windows the machine does contain, overlapping in a way it never realises" (lines 242-244).
- g5. Middles: "The middles of a 4-fusion are two adjacent letters, so they must be an adjacent pair of `D_2(m37)` drawn from the letters `{14, 55}` (UP), `{27, 68}` (DOWN), `{41, 82}` (PAD) ... The engine does not offer this rung a cheap middle at any price, and `B_3 = 98` is the widest flank pair the machine will hang on the one middle it does offer" (lines 265-283).
- g6. Hand check of legality: "the two flanks are BAD and the two middles are letters -- `14` is an UP and `41` is a PAD, and UP followed by PAD is legal (pads are transparent, and no two equal non-zero letters are adjacent)" (lines 227-229).
---

## Open leads

(Judged within this document; document 8, order_law_beyond_41.md, continues the ladder.)
- f1. "`L` is still uncapped (gate item 1), and the lemma of 6.3(ii) is still open" (lines 316-317).
- f2. "the smallest instance of the lemma at this rung, written out: `(21, 14, 41)` and `(14, 41, 22)` are realised 3-windows of m37 ... Then `21 + 14 + 41 + 22 = 98 <= 88 + 41 = 129`" (lines 317-322). Written out, not attacked here.
- f3. `D_3(m37)` "never built"; "200 distinct triples occur in the 4-words that could beat 98, of which 148 were put to the instrument before the answer was settled" (line 126).
- f4. Outputs "untracked" (lines 8, 354).
