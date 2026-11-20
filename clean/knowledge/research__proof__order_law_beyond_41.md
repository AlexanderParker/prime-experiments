# research/proof/order_law_beyond_41.md

## Objects

- a1. The law under test: "`k*(M; q') = L(M) + 1 = J_max - 1`, where `B_k(M; q')` is the widest span of a level-`k` admissible word that fuses at some phase of `q'` ..., `L(M)` is the longest realised legal letter word with respect to `q'`, `J_max = L + 2`, and `k*` is the least `k` with `B_k <= F(M) + q'`" (lines 35-40).
- a2. The covering instrument: "a pattern -- offsets `OPEN` required open, the complementary offsets of `[0, S]` required struck -- is realised in `M` iff there is a choice of `t_g in Z_g`, one per gear, with (i) no gear striking any offset of `OPEN` and (ii) every offset outside `OPEN` struck by some gear" (lines 103-105).
- a3. Depth-2 dictionary from the instrument: "`D_1(M) = { v <= F(M) : the 1-window of span v is realisable }`", "`D_2(M) = { (a, b), a+b <= C : the 2-window is realisable }, C = F(M + q')`" (lines 118-119).
- a4. Deletion-ladder cap: "`F_2(M) <= F(M + q')` (the deletion-ladder cap ...)" (lines 77-79); "`F_j(M) <= F(M + the next j-1 primes)` is the deletion ladder (docs/proofs/07, proved)" (lines 207-208).
- a5. The rungs' letters: "`u = 6^{-1} mod q'`, `d = 2u mod q'`, letters `PAD` (`= 0`), `UP` (`= +d`), `DOWN` (`= -d`), letter floor `a_L = min(d, q' - d)`" with the table of letters at most `F(M)` (lines 170-180).
- a6. Legality as a state rule: "the struck class starts at `0` or `d`, a PAD keeps it, an UP takes `0 -> d`, a DOWN takes `d -> 0`, so no two equal nonzero letters are adjacent and pads are transparent" (lines 219-220).
- a7. `PSORD`: "The bare-word cap (docs/proofs/12, kernel-checked) says `L_bare(M) <= PSORD(q' mod 210)`, and `PSORD` takes only the values 1, 2, 3, 5 over the 48 classes" (lines 357-359).
- a8. A lap: "`98 = 59 + 39` -- a DOWN carrying one extra lap of `q'`, which is how a word longer than the bare cap is bought without a PAD" (lines 372-373).
- a9. The certifier: "re-runs the covering search so that it returns the PHASE `t_g` of every gear instead of a boolean, then uses `t_g = (-u_g - x) mod g` and CRT to turn the phase vector into an explicit COLUMN `x` of the machine, and verifies the window there directly against the strike rule" (lines 417-421).
- a10. Flank quantities: "`m` is the span of the realised legal `L`-word in the middle, `A = m + a` is the widest realised `(L+1)`-window ENDING in that middle and `C = m + c` the widest realised `(L+1)`-window BEGINNING with it" (lines 629-631).
- a11. Overshoot and slack: "overshoot `B_3 - F(m47)`", "slack `(F(m43) + 47) - F(m47)`" (lines 497-498); "law `overshoot <= slack`" (line 664).
- a12. Gate scan: "a bounded column range of the machine `{5..y}` is sieved directly in the anchored column coordinate, and every window that OCCURS in that range is put to the instrument" (lines 239-241).
- a14. The record table `F(y)`, y = 5..59: 2, 5, 7, 11, 18, 25, 34, 43, 58, 88, 91, 103, 118, 145, 161 (lines 72-74).

## Laws, each with its status

- b1. G0: instrument vs ladder at m37 - `|D_1(m37)|` 75 "identical", absent values identical, `|D_2(m37)|` 2,053 "identical", "mirror-asymmetric rows of `D_2` ... 0 of 2,053" (lines 135-142). "The depth-2 dictionary of m37 is a property of the gears, not of the ladder" (lines 145-146).
- b2. G0b: the rung `37 -> 41` recomputed, every row "identical" (`L` = 2, `B_2` = 161, `B_3` = 98, `Q*_J` = 88, 90, 90, 91, `k*` = 3) (lines 153-163).
- b3. Gates at the new engines: "95,204 windows checked across the four new engines, 0 disagreements" (line 255); table lines 248-253 (150,000,000 columns per engine).
- b5. `3 a_L = q' -+ 1` at every rung, "the real-teeth identity of `alignment-rules.md`" (lines 182-183).
- b6. `41 -> 43`: "`D_1(m41)` ... 88 realised gap values, max 91 = `F(41)` ... with exactly three absent values below it, 84, 87 and 89" (lines 274-276); "`L(m41) = 2`" (line 278); "`B_2 >= 176` ... `k* >= 3` is PROVED ... `176 <= B_2 <= 206`" (lines 288-291); "`B_3 = 118` exactly, and `118 <= 134`: the law's first half holds with margin 16" (line 293); binding word "`(28, 14, 43, 33)` at phase z = 1, span 118" not realised (lines 299-304).
- b7. `41 -> 43` record gate: "`Q*_J(m41; 43) = 91, 103, 103, 100` at J = 1, 2, 3, 4; `max_J Q*_J = 103 = F(43)`, the certified record. GATE PASSED" (lines 308-309); "`Q*_2 = 103 = F_2(m41)`" (line 316).
- b9. Bare-word cap (cited): "`L_bare(M) <= PSORD(q' mod 210)`" (docs/proofs/12, kernel-checked); "`53` is one of the six classes with `PSORD = 5` (the others are 37, 83, 127, 157, 173), while `41, 43, 47` all sit in the `PSORD = 1` row" (lines 357-360); "`PSORD(59) = 2`" (line 371).
- b10. Identity (proved in the document): "`B_k(M; q') = max( F(M + q'), the relaxed terms J = k+1 .. J_max )`, exactly" with proof (lines 380-386); confirmed at `37 -> 41` "in 170 s instead of 523" (lines 391-393).
- b11. "Subadditivity of the window records. If `(g_1, ..., g_j)` is realised then so are `(g_1..g_a)` and `(g_{a+1}..g_j)`, hence `F_j(M) <= F_a(M) + F_b(M)` for every `a + b = j`" (lines 398-399); cap table lines 403-408.
- b12. Certifier gate: m11, m13, m17 full-period sieve "in BOTH directions", disagreements 0 (lines 423-431).
- b14. `43 -> 47`: "`k* = 4`, not 3 ... `B_4 = max_J Q*_J = F(m47) = 118 <= 150`" (lines 480-482); record gate "`(2, 31, 85)` at phase 14, J = 3, realised at column 2,161,962,392,309,550 of m43" (line 487); "overshoot ... 35", "slack ... 32", "35 > 32" (lines 497-498).
- b15. `47 -> 53`: "`L(m47) = 4`, witness `(18, 35, 18, 35)`" (line 507); "`B_4 >= 198`, attained by `(40, 35, 18, 35, 18, 52)` at phase 31 ... `k* >= 5` is PROVED" (lines 517-521); "`B_5 = 145` exactly, and `145 <= 171`: the law's first half holds with margin 26" (line 523); audit "621,575 of the 623,871 fusing 6-words above 145, 0 of them level-5 admissible, 0 undecided" (line 526); "`B_5 = F(m53) = 145`: the relaxation is EXACTLY the machine" (line 541); "`k* = 5 = L + 1`" (line 548).
- b16. `47 -> 53`: relaxed `J = 6` term 138, word "`(15, 35, 18, 35, 18, 17)` at phase 3 ... realised at column 49,446,827,490,946,762 of m47"; record term "`(70, 35, 18, 22)` at phase 1, span 145 = F(m53), realised at column 82,799,441,296,736,535" (lines 531-537).
- b17. `53 -> 59` (partial): "`L(m53) = 3`, witness `(20, 98, 20)`" (line 558); "`B_3 = B_L`, `J = 4` term `>= 203`, word `(68, 39, 20, 76)` at phase 11 | LOWER BOUND"; spans 205 to 215 "14,487 fusing 4-words ..., no level-3 admissible word found in any of them | soft verdicts"; `B_4` "RUNNING" (lines 566-570).
- b19. Overshoot / slack table: overshoot 7, 15, 35, 0 against slack 38, 31, 32, 26 at `37 -> 41 .. 47 -> 53` (lines 664-669); "The budget inequality `F(M + q') <= F(M) + q'` is true at all four" (line 671).
- b21. "`k* <= J_max`, which is true at all five rungs" and "`B_{J_max} = F(M + q')` identically" (lines 783-784, 844).
- b22. Cross-lane agreement (node 4.i.b.ii.c, `fusion_lemma.md`): "`R(m41; 43) = 118 = B_3 <= 134`, `L(m41) = 2` with five maximal words, and `P(43, 43) = 5` ... Every number agrees" (lines 329-333).

## Regularities whose mechanism is open

- c1. The flank identity holds exactly at 3 of 3 rungs: "the fusion condition costs nothing, the widest flanks the engine allows are attainable together, and the deepest term is their sum" (lines 643-644); "it is open that the widest left flank and the widest right flank can always be taken together" (lines 859-861).
- c2. "Three rungs, three identical shapes": binding word BAD, tooth-step, PAD, BAD at `37 -> 41`, `41 -> 43`, `43 -> 47` (lines 593-598, 614-618).
- c3. "Why is `a = c = 45` at m43 and `a != c` at m41? ... the equality is not forced" (lines 871-873).
- c4. "The budget's own slack sits near 30 and does not grow" (lines 779-780): 38, 31, 32, 26.
- c5. Every realised legal length-2 word of m41 contains a PAD: "the five it realises are `(14,43), (43,14), (29,43), (43,29), (43,43)` ... The alphabet's cheapest legal pair `(14, 29)` ... is not a realised 2-window of m41 at all" (lines 602-605). The same at m37 (document 7).
- c6. `D_1(m41)`: "exactly three absent values below it, 84, 87 and 89" (line 276). mechanism: open.
- c7. Realised counts among legal words: "Exactly one of the 59 legal length-3 words is realised" at m53 (line 373); "2 of the 351 fusing words of span 118 are realised" (line 489); "2 of the 674 fusing words of span 145 are realised" (line 539).
- c8. `53 -> 59`: "the best word found so far is INSIDE the budget by 1, and the eleven span levels immediately above the budget -- 14,477 fusing 4-words -- have produced nothing" (lines 580-581; the same count is written "14,487" at lines 569 and 852).
- c9. "the record's argmax and the relaxation's argmax come apart" at `41 -> 43` and, the other way, at `47 -> 53` (lines 691-694).
- c10. "The two failures are opposite in kind": overshoot 35 with `L = 2`, overshoot 0 with `L = 4` (lines 677-680). Section 5.3 gives an account in words; open item 4 leaves the depth question open (lines 864-870).
- c11. `L(m47) = 4` attains the bare cap ("the cap predicted where it could happen before it was measured", line 364); `L(m53) = 3` with `PSORD(59) = 2` (lines 370-371).

## Construction arguments

- g1. Instrument at every engine: "gear `g` strikes exactly two residue classes of a window, `{t_g, t_g + d_g}` with `d_g = 2u_g mod g` fixed and `t_g` free and (by CRT) independent across gears ... That statement has no reference to the machine's size. It is therefore an instrument for every engine" (lines 100-108).
- g2. Deletion-ladder cap: "at some phase of `q'` the single interior opening of a 2-window is deleted, so the 2-window's span is an opening-free stretch of `M + q'`" (lines 78-79).
- g3. Mirror: "the mirror `k -> -k` of the strike set (a window is realised iff its reversal is)" (line 121).
- g4. Cost of a NO: "its cost is governed by how many offsets the pattern holds OPEN, because each open offset deletes phases from every gear and so constrains the search" (lines 189-190).
- g5. "`F(M)` is a realised gap (the certified record) and no gap is wider, so `Q*_1 = F(M)` as soon as `F(M)` fuses at some phase" (lines 211-212).
- g6. Merge depth and PSORD: "at `47 -> 53` gears 5 and 7 permit a bare run four long and the machine takes it, and at the three rungs either side they permit one, so the depth-2 words there must spend a PAD ... The jump in `L` is not a property of m47; it is a property of `53 mod 210`" (lines 361-364). The next paragraph: "`PSORD(59) = 2`, so `L_bare(m53) <= 2`; the witness is `UP·DOWN·UP` with `98 = 59 + 39` -- a DOWN carrying one extra lap of `q'`, which is how a word longer than the bare cap is bought without a PAD" (lines 371-373).
- g7. Identity 4.3: "For `J <= k` a level-`k` admissible `J`-word IS a realised window, so that term is the exact `Q*_J`, and `Q*_J <= max_J Q*_J = F(M + q')` by the record law ... And `B_k >= F(M + q')` for every `k`, because the true extremal fusion is realised and hence level-`k` admissible" (lines 382-385).
- g8. Subadditivity: "If `(g_1, ..., g_j)` is realised then so are `(g_1..g_a)` and `(g_{a+1}..g_j)`" (lines 398-399).
- g9. "`J_max = 4`, so at `k = 4` every term has `J <= k` and level-4 admissible means realised: `B_4 = max_J Q*_J = F(m47) = 118 <= 150`" (lines 480-481).
- g10. Flank identity: "The binding term at `J = J_max = L + 2` has exactly two `(L+1)`-subwindows, `w[0..L]` and `w[1..L+1]`, and they overlap in the `L` letters of the middle. So its span is the span of the first plus the span of the second minus the span of the middle, and maximising it means maximising each end independently" (lines 624-627).
- g11. "A long middle is self-limiting: the same `(L+1)`-window budget has to contain it, so the flanks it can still carry shrink" (lines 652-653).
- g12. Middle of the deepest fusion: "the middle of the deepest fusion is fixed by `L(M)` and by which letter words the engine actually realises, and the relaxation's overshoot is what the flanks add on top. The engine does not offer a cheap middle at any price -- and where it does (m47 ...), `L` jumps and `J_max` jumps with it" (lines 608-612).
- g13. Depth mismatch: "`L` is fixed by `q' mod 210` through `PSORD` (4.2), not by the engine. So the depth at which the relaxation is taken, `k = L + 1`, is set by an arithmetic property of the INCOMING gear, while the thing it has to bound is a property of the engine. When `L` is small the relaxation is taken too shallow: level-3 admissibility constrains only overlapping triples, and the engine is free to hang a 45 on either side of `(16, 47)`. When `L` is large the relaxation at level `L + 1 = 5` is so constrained that the only words that survive it are realised windows ... The order law asks a fixed shallow question of a system whose depth is set elsewhere" (lines 682-689).

## Open leads

(Judged within this document; it is the last document of the lane.)
- f2. "`B_4(m53; 59)` and `k*(m53; 59)`. The `k = 4`, `J = 5` descending scan runs from span 436 downwards and had reached span 409 when this document was written" (lines 855-858); resume commands at lines 572-576.
- f3. "Is the flank identity a theorem? ... Attack: the fusion condition at `J = L + 2` is a statement about `z` modulo `q'` only, so it is a finite check per middle; prove it, or find the rung where the flanks cannot be combined" (lines 859-863).
- f4. "Which depth repairs the law? ... Exact question: is there a function `k(M)` computable from the engine, with `B_{k(M)} <= F(M) + q'` at every rung and `k(M) < J_max` at infinitely many? Attack: measure `B_k` for all `k` from `L` to `J_max` at the five rungs and look at where each row crosses the budget" (lines 864-870).
- f6. Exact values of `B_L` not determined: `176 <= B_2 <= 206` at `41 -> 43` (lines 289-291); `B_2 >= 213` at `43 -> 47` (lines 455-456); `B_4 >= 198` at `47 -> 53` (line 517).
- f7. "The FULL `Q*_J` row was not computed" at `43 -> 47` (lines 490-492) and at `47 -> 53` (lines 548-549).
- f8. "`D_1(m43)` was NOT tabulated"; "`F_2(43)` is not on the corpus record exactly" (lines 435-438); "`F(61)` is not on record" (lines 395-396).
- f10. Outputs "untracked" (lines 15-16).
