# docs/novel/even-j-mechanism.md

## Objects

1. The per-depth inequality: "(D) at a step `M -> M + q'` decomposes, by the attainment theorem, into one inequality per depth `J`: Delta_J(M) = Q*_J(M; q') - F_2(M) <= s_min(q')", `Q*_J` "the maximum span of a *word-legal* `J`-window" (L10-15).
2. `Lambda(M)`: "the legal letters (gap values `v <= F(M)` with `v = 0` or `+-2c` mod `q'`)" (L33-34).
3. Legal word: "a run of consecutive gaps of `M`, all in `Lambda(M)`, whose nonzero T3 classes strictly alternate" (L34-35).
4. `L(M)`: "the length of the longest legal word that `M` actually realises" (L35-36); `J_max(M) = L(M) + 2`, `A_kill(M -> q') = L(M) + 1` (L40).
5. Tooth assignment: "Assign tooth `t_i in {+,-}` to the `i`-th killed opening. A middle of class `0` (padded) leaves the tooth fixed; a middle of class `+-1` flips it." (L64-65).
6. LITERAL even-`J` window: one in which "all `J-2` middles are non-padded" (L70).
7. Flank envelope `Phi(v)`: "the maximum of `g_L + g_R` over occurrences" (L81-82).
9. Half-split: "Writing an even-J maximiser as `h_L = g_L + w_1`, `h_R = w_{J-2} + g_R`" (L174-175).
10. `F_J - Q*_J`: "The work word-legality does ... the quantity the spectrum-plus-depth certificate discards" (L187-188).
11. Round-30 decomposition terms: `d = Phi(u) - x - g_kept`, `g_out` the outer flank on the extension side (L319-322).
12. The `F_3` wall: "`Phi(q') + q' <= F_3(M)` trivially (a window `(g, q', g')` is a 3-window)" (L350).
13. Counted census: "`occ(w)`, `Phi(w)` and the flank-sum distribution of every legal word, over the full cyclic period" (L371-372).

## Laws, each with its status

1. THEOREM (the word reduction): for every `J >= 3`, `Q*_J(M; q') > -inf <=> L(M) >= J - 2`, "so `J_max(M) = L(M) + 2` and `A_kill(M -> q') = L(M) + 1`" (L33-40). Status: "PROVED (two directions, the first Mechanic's r28 index observation)" (L232); "SCRIPT-VERIFIED 16/16 against the recorded rows" (L233). "R81 recorded `J_max = A_kill + 1` as MEASURED 8/8; it is a theorem." (L59-60).
2. THEOREM (the same-tooth lemma): "the middle span `x_{J-1} - x_1` is `= 0 mod q'` exactly when the number of NON-PADDED middles is even, and `= +-2c mod q'` otherwise" (L67-68); for a literal even-`J` window the middle span is "`>= ((J-2)/2) q'`" (L70-71). Status: "PROVED (T2/T3), SCRIPT-VERIFIED on 38 realised legal words, 0 violations" (L235; L74-77).
3. `Delta_J = Delta_{J-1} - eps`, `Delta_2 = 0` (L92-93). Status: "PROVED (definitional, from the word reduction)" (L236); "the chain form needs both to be maximisers" (L95-96).
4. `L(M)` at m11..m37: 1, 1, 1, 2, 1, 3, 3, 2; `J_max` and `A_kill` agree with the recorded rows 8/8 (L113-116); "Every `L` is CERTIFIED" (L118).
6. "`J = 6` is empty at every machine m11..m43 for the single reason that `L <= 3` there"; "the cap is NOT monotone: `L(47) = 4` makes `J = 6` non-empty at m47" (L135-137).
8. Along the maximising chain: "max |eps| over the twelve chain cells = 4, against s_min running 4 .. 14" (L156-159). "MEASURED, 12 cells" (L239).
9. Literal `Delta_J` table m11..m37 (L163-166), including "the m31 literal `J = 4` maximiser `(6,25,12,28)`, span 71, `Phi = 34`" (L168-169).
10. Even-J flank ceiling: "`Phi_J <= F_2(M) - b` at every non-empty literal even-J cell: margins `+5` at m19, `+10` at m29, `+9` at m31. (Predicted 5, 10, 9 before the run.)" (L171-172). "MEASURED 3/3" (L240).
12. `F_J - Q*_J` table (L191-199): "J = 3 : 8 cells, 0..8, mean 4.9 | J = 4 : 4 cells, 2..15, mean 8.8 | J = 5 : 30" (L201). Measured, exact sources.
13. Gate: the script "reproduces 21 of the 22 recorded `Q*_J` cells of R68/R81, with 0 mismatches" (L107-108, L243-245).
14. 7.1 LEMMA (the decomposition): "eps(v) = d - g_out, d = Phi(u) - x - g_kept >= 0" (L318-324). Status: "PROVED, asserted 30/30" (L382). "the `v`-maximiser is a DIFFERENT occurrence at every one of the 30 cells (`d >= 2` everywhere)" (L326-327).
15. Status: "SCRIPT-VERIFIED, exact, gated" (L384).
16. "The excess `F_3 - (F_2 + s_min)` is `+1, +1, -3, -4, +1, 0, +5, -7` at m11..m37" (L356-357).
17. "`Phi(12,37) = 39` and `Phi(37) = 48` each rest on a SINGLE occurrence (one mirror pair; the next-largest flank sums are 16 and 40), so with that one window removed par trading holds at the padded letter too (`eps = +3`)" (L364-366).
18. 7.4 counted padded-gap census: "`occ(23; m19) = 86`, `occ(29; m23) = 6`, `occ(31; m29) = 2,090`, `occ(37; m31) = 26,366` (4.2e-6 per gap ...), `occ(41; m37) = 61,460`" (L375-378). "SCRIPT-VERIFIED, exact, five gates" (L385).

## Regularities whose mechanism is open

1. `|eps| <= s_min` at all 14 literal cells, "OPEN" (L237); `max |eps| = 4` over the twelve maximising-chain cells (L159). Round 30 adds "`eps = O(1)` is a cancellation, not a smallness: at four literal cells both terms exceed `s_min`" (L327-329). mechanism: open for the cancellation.
2. `L(M)` stays small: 1, 1, 1, 2, 1, 3, 3, 2, 2, 2, 4, 3 at m11..m53 (L114, L121-122); boundedness "is open in general" (L269-270).
3. The smaller half of every even-J maximiser sits in `[0.338, 0.456] F_2` (5 cells, L183); the span in `1.00-1.29 F_2` (L184-185). Measured, mechanism: open.
4. `Phi_J <= F_2 - b` with margins 5, 10, 9, "Predicted 5, 10, 9 before the run" (L171-172); the basis of the prediction is not stated in this document.
5. "Legality's work grows with depth and shows NO parity effect" (L203): `F_J - Q*_J` means 4.9, 8.8, 30 at J = 3, 4, 5 (L201). Measured.
6. At literal cells "the ratio `(Phi_u - Phi_v)/ln(occ_u/occ_v)` lies in `[1.35, 3.38]`" and `Phi/ln occ` is "`2.2-3.7` for every literal word with `occ >= 10` at m11..m31" (L334-335, L343). Measured bands.
7. "the depth-3 spectrum exceeds the increment budget at FOUR machines, and only at m31 is the exceeding window word-legal, because its middle happens to be `q'`" (L357-359); described as "a residue event ... with the same base rate `3/q'`" (L361-362).

## Construction arguments

1. The word reduction: "(=>) The `J-2` middles of a word-legal `J`-window are, by definition, `J-2` consecutive gaps of `M`, each a legal letter, T3-alternating ... (<=) ... the gap immediately before and the gap immediately after extend it to `J` consecutive gaps, and word-legality constrains only the middles ... a chain of `k` consecutive openings killed at one phase of `q'` has `k-1` interior gaps, which are forced legal by T2/T3, so `A_kill <= L + 1`; and conversely a realised legal word of length `k-1` is, by the attainment theorem's CRT step, killable in full at some translate" (L42-50). Completed. The line
2. Same tooth: "The deleted openings sit alternately on the gear's two teeth. If the run is *even* in the right sense, the first and last deleted opening are on the SAME tooth, and the whole middle of the merged gap is then a multiple of the new gear." (L23-25); "A middle of class `0` (padded) leaves the tooth fixed; a middle of class `+-1` flips it." (L64-65). Completed (PROVED). "This is round-28's Theorem A in its even case, now with a reason rather than a count" (L72-73).
3. The derivative: "`span(v) + Phi(v) = span(u) + Phi(u) - eps(v)`, so when `u` and `v` are the maximising words at depths `J-1` and `J`, Q*_J - Q*_{J-1} = - eps(v)" (L89-92).
4. The decomposition: "eps(v) = d - g_out, d = Phi(u) - x - g_kept >= 0, because `(g_kept, u, x)` is an occurrence of `u` with flank sum `g_kept + x <= Phi(u)`" (L322-324).
5. The `F_3` wall: "`Phi(q') + q' <= F_3(M)` trivially (a window `(g, q', g')` is a 3-window)" (L350); "It is a residue event on the middle of the `F_3` maximiser ... with the same base rate `3/q'`, so it will recur" (L361-362).
6. "`J = 6` is empty at every machine m11..m43 for the single reason that `L <= 3` there - no J = 6 sweep is needed anywhere below m47." (L135-136). Completed.
---

## The owner's words

none (the adjacency table refers to items "of the brief" at L293 and L295; no words of the human are quoted).

## Open leads

1. The two lemmas: "(A) `|eps|` bounded per literal letter, and (B) `L(M)` bounded. Neither is proved; both are measured over the whole corpus" (L252-253).
2. `Q*_5(31)`: "needs a 5-tuple census of m31 that does not exist and is printed as NO DATA" (L108-109); "nd" in the table (L166).
3. "the boundedness of `A_kill`, equivalently of `L(M)`, which is open in general" (L269-270).
4. Round-30 prediction with no outcome recorded here: "`F_3(37)`'s `(37,23,37)`, `F_3(43)`'s `(67,28,30)` and `F_3(47)`'s `(28,33,84)` all have non-legal middles, and the law holds at those steps" (L366-369), "falsifiable as the `F_3` maximisers land".
6. "`eps = O(1)` is a cancellation, not a smallness" (L327): the cancellation is recorded without a cause.
7. At literal cells "two cells fall outside the pre-registered bands" (L337); "C2d half" (L346). Not followed up here.
8. Hagedorn 2009 "NOT OBTAINED (two HTTP 403s, re-tried 2026-09-03)" (L297).
