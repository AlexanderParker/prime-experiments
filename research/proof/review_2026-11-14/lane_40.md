# Lane 40 reader report (review 2026-11-14)

## Files and line ranges read

File list: research/proof/review_2026-11-14/lists/lane_40.txt (read first).

| # | File | Lines read | Read in chunks |
|---|------|-----------|----------------|
| 1 | docs/proof-search/mechanic.md | 1111-4067 (the file has 4067 lines; lines 1-1110 belong to another lane and were not read) | 1111-1360, 1361-1620, 1621-1880, 1881-2140, 2141-2400, 2401-2660, 2661-2920, 2921-3180, 3181-3440, 3441-3700, 3701-4067 |
| 2 | docs/proof-search/section-rerun-plan.md | 1-73 (whole file) | 1-73 |
| 3 | docs/proof-search/word-tree.md | 1-530 (whole file) | 1-180, 181-360, 361-530 |

Every line in the lane's list was read, in the order listed, with the Read tool. Nothing in the list was left unread. Nothing outside the list was read (no other documents, lane files, scripts, data, logs or web sources). One line-restricted text search was run on mechanic.md lines 1111-4067 only, for the words human / owner / user, to confirm the "none" under letter d of Document 1; it returned no line.

Item counts (items are the numbered entries under each letter):

| Letter | Doc 1 mechanic.md | Doc 2 section-rerun-plan.md | Doc 3 word-tree.md | Total |
|--------|------|------|------|-------|
| a objects | 41 | 7 | 16 | 64 |
| b exact laws | 100 | 5 | 42 | 147 |
| c unexplained regularities | 28 | 0 | 11 | 39 |
| d owner's words | 0 | 3 | 6 | 9 |
| e closings | 49 | 7 | 22 | 78 |
| f loose ends | 30 | 1 | 6 | 37 |
| g construction arguments | 34 | 6 | 22 | 62 |

Notes on the counts: several entries under b group a table or a set of related values into one item; under e, eight of the Document 1 entries are stops on a stated price, time or "not needed" reason rather than closings by evidence (e22, e27, e28, e29, e31, e39, e40, e41 are marked as such), and e48-e49 of Document 1 and e6-e7 of Document 2 record label wording on lines that were not closed.

Conventions used in this report:
- "l.N" is the 1-indexed source line of the document named in the section heading.
- Quotes are verbatim from the source; text outside quotes is the reader's summary of what is written.
- Closings (letter e) are classified (i)-(v) as in the brief. Where the written reason fits none of the five, the entry says "fits none of (i)-(v)" and gives the reason as written (usually a stated price/time, or "superseded").
- Item ids (a1, b1, ...) restart in each document.

---

# Document 1: docs/proof-search/mechanic.md, lines 1111-4067

Stretch covered: K7, K6; "Retracted / corrected" R1-R24; C23-C26; open watches, checkpointed jobs, reproduction pointers; standing rules 1-26; round-26 additions (C27-C31, K8, K9, R25, rules 27-30); round-27 additions (C32-C38, C33b, rules 31-33, R26, watches); round-28 additions (C39-C47, C43b, C15-UPDATE, C11-UPDATE, rules 34-37, R27-R29, E1, watches); Round 29 (C48-C50, rules 38-41, R30-R32, watches); Round 30 (C51-C54, rules 42-44, R33-R34, watches). The file ends at l.4067.

## a. OBJECTS

- a1. Word-legal criterion Q*_J (K7 l.1111-1118; C24 l.1407-1428). "Q*_J(M; legal for q') = max span of a J-gap M-window whose J-2 middle gaps form a legal kill word for gear q'." (l.1423-1424). "One predicate change in the mark-acceptance test; same transfer, same cost." (l.1113-1114)
- a2. Word legality (l.1416-1418): "each middle gap in V = {0, +s, -s} mod q' AND the letter word's prefix sums of range <= 1 (the two teeth are one step apart)."
- a3. K6 supporting tools (l.1120-1132): a list of scripts; probe_one.sh "replaces the broken `timeout $TB ... || echo TIMEBOX` pattern: SAT/UNSAT, TIMEOUT only on exit 124, DIED rc=N otherwise, stderr preserved in a .err sibling" (l.1129-1131).
- a4. The retraction ledger "Retracted / corrected (kept as retracted)" R1-R24 (l.1134-1342), with round additions R25 (l.2134-2145), R26 (l.2554-2575), R27-R29 and E1 (l.3245-3301), R30-R32 (l.3694-3730), R33-R34 (l.4028-4054). R20 is a "TOOL-BUG LEDGER (each caught by validation, not inspection)" (l.1299-1311).
- a5. The marked spectrum Q^[J] and "the J=5 object" (R15, l.1186-1202): retracted; "THE J=5 CENSUS ITSELF: J=5, 23->29, windows of span >= 75 over the full 37,182,145-slot period - ZERO records, zero addresses, zero words. The briefed object is EMPTY." (l.1200-1202)
- a6. Corrected table of "exact Q_J(new) at every computable step, 36/36" (l.1203-1212), six scans 11->13 .. 29->31 with columns J = 2..7, max, budget, serves.
- a7. Sandwich lemma (Constructor's; named only): "Constructor found the same bug independently ... and proved the SANDWICH LEMMA (Definitions), so the 36/36 equality is forced, not lucky." (l.1214-1216)
- a8. A_kill level table at 47->53 (l.1355-1364): realised words per level k = 3..6, "N_4 = 8, N_5 = 2, N_6 = 0".
- a9. The alternating chain (l.1372-1375): "s = 2u'(53) = 18 and q' - s = 35, and every k=5 word is the pure alternation (18,35,18,35) or its reverse, span 106 = 2q' exactly - letters +s,-s,+s,-s, tooth indices 0,1,0,1,0."
- a10. Wrap gap (l.1542-1547): "wrap gap = P - x_{N-1} = x_1 = d_0, THE FIRST GAP."
- a11. Open watches / checkpointed jobs / reproduction pointers lists (l.1600-1672; additions l.2577-2603, 3303-3335, 3732-3746, 4056-4067).
- a12. Standing rules 1-44 (l.1674-1776, 2147-2177, 2525-2550, 3209-3241, 3666-3690, 4006-4024). Definitions carried inside them: "supply(M,q') = hist_M[q'] is one lookup" (l.1677); "Frames: slot x1, adjacent x3, integer x6" (l.1689); "the frame identity that converts it: F(y) = F(2,y)/3" (l.1704-1705).
- a13. Two-sided seed (l.1794-1798): "seeding ONE BELOW the conjectured value keeps the cost of a seeded run and still tests both directions: a run reporting exactly the conjectured value has found a witness at that span AND refuted everything above it." (Also rule 24 l.1769-1776, rule 42 l.4008-4011.)
- a14. Range-worker option of j5_multi.py (l.1781-1782): "argv[9], argv[10] = the half-open range of START-OPENING indices this process walks".
- a15. Lap-phase gap-histogram transfer (C28 l.1866-1879; K8 l.2110-2120): "new machine's gaps = (internal gaps of S_c over ALL T phase tuples) + (the T LAP-BOUNDARY gaps, taken IN LAP ORDER), S_c = {x in O : x in no tooth of any c_i}." (l.1872-1875)
- a16. The gear-5 transform table, arg H_5(1), |H_5(1)|/H0, mean gap at m13..m37 (l.1899-1909): "the object Lateral's U6/U9 waits on".
- a17. The delta fast path (l.1925-1931): "a child's histogram is the parent's with a local correction at each removed element: a maximal run of removed indices [S..E] deletes the parent gaps D[S-1..E] and creates one merged gap arr[E+1] - arr[S-1]".
- a18. Phase-saturation obstruction (C29 l.1973-1982; K9 l.2122-2130): "FREE_q(X) = Z_q \ ( (X mod q) u ((X - s_q) mod q) ) must be NON-EMPTY" (l.1978); K9: "A word whose exposed set X leaves some gear q with NO admissible phase ... is ZERO with no solver call." (l.2123-2126)
- a19. Alternation ceiling (l.1984-1994): closed-form table per step (s, q'-s, ceiling, dead gear, measured A_kill), 31->37 .. 61->67.
- a20. Deletion ladder (K3, used l.2054-2055): "The deletion ladder (K3) gives F_2(M) <= F(M + one more gear)".
- a21. Padded alternation (l.2421-2425): "(20, 98, 20) = (s, q' + (q'-s), s) - the alternation with ONE LAP OF PADDING inserted."
- a22. Descending-band sweep (C37 l.2447-2466; rule 31 l.2527-2537): "run bands (lo_i, hi_i] with hi_{i+1} = lo_i in DESCENDING order ... the FIRST NON-EMPTY band's maximum is the answer" (l.2459-2463).
- a23. The band table for F(59) (l.2484-2491).
- a24. "THE MANAGER'S INCREMENT LAW" (l.2495-2497): "The candidate law is F(M + q') - F_2(M) <= s_min(q') = min(2u', q' - 2u')".
- a25. The m41 exact shard (l.2260-2264): "decides candidates in ascending span order, so at any stopping point the deliverable is 'the exact machine-41 4-tuple dictionary is COMPLETE at every span <= S'". Delivered le77 (l.2278-2285), gated (C33b l.2468-2477), extended to le80 (l.2893-2904).
- a26. Inflation onset of the dictionary transfer (l.2287-2298) and its ladder over eight steps (l.2626-2633).
- a27. The onset law (l.2640-2648): "onset(M -> q') = min span of [ (D_4(q'') \ D_4(q')) INTERSECT the transfer's own emissions ]"; "the transfer M -> q' first over-generates exactly where the NEXT machine's new repertoire begins". Causal version (l.2701-2702): "every tuple refuted AT the onset span is realised at machine q''."
- a28. X_5(M) and Y_5(M) (l.2713-2720): "X_5(M) := min span of a 5-walk whose two 4-windows are realised at M but which is not itself realised at M"; "Y_5(M) (unrealised AND not phase-saturated) is a lower bound on the screened onset".
- a29. D_m(M), the realised m-tuple dictionary, and the depth-0 lemma about it (l.2791-2795).
- a30. The walk screen (l.2843-2849): "C31 screens the EMITTED tuple; but every point of the underlying WALK, the deleted interiors included, is an M-opening, so the whole walk must have an admissible phase at every gear q <= M."
- a31. Prefix-sum vehicle for the qualifying spectrum (l.2928-2934): "Q_j(M; a) = max { S[i+j] - S[i] : R[i+1] >= j - 2 }" with "R[i] the run of consecutive gaps >= a starting at i and S the prefix sums".
- a32. The corpus F ladder (C15-UPDATE l.3057-3064) and the F_j spectra tables (C11-UPDATE l.3174-3190, 3661-3664, 4001-4004).
- a33. The witness gate (C47 l.3192-3207): "Every exhibited window this round produced, re-checked AT ITS OWN MACHINE from the definition".
- a34. CRT slots and the blocker certificate (C48 l.3357-3386): "BLOCKER CERTIFICATE, emitted per witness: for every other slot of the span, the SMALLEST gear that blocks it, so 'all 171 interior slots are blocked' becomes 171 single modular equalities on numerals rather than one existential." (l.3383-3385)
- a35. Criterion margin (l.3467-3470): "margin(M -> q') = F(M) + q' - F_{A_kill+1}(M)".
- a36. D_g and F_g of anchor-235 section 9f (l.3552-3557): "D_g = longest run of consecutive M-openings whose slot residues mod g all lie in ONE two-class set {r, r+d}, d = 2*6^{-1} mod g"; "F_g = max over such runs of (gap before) + (run span) + (gap after)".
- a37. The chain-depth streaming vehicle (l.3561-3574): memory-mapped machine-29 opening list, chunks under residue filters, one rolling max/min for all phases, exact cyclic closure.
- a38. Residue-run statistics (l.3811-3822): "V1 RAW = longest run of consecutive gaps of M with residues in {0, +d, -d}; V2 T3 = V1 with strict alternation of the nonzero classes = L_g(M) = D_g - 1; occ_L = the number of length-L windows of consecutive gaps that are legal alternating words; MODEL-U = ln N / ln(g/3) ...; MODEL-D = independent letters with the REAL class densities ...; V3 = the word vehicle's ceiling (alphabet + spectrum caps + phase saturation, no cover decision); V4 = V3 + CRT realisability."
- a39. The killer profile of word extensions (l.3897-3909): "SAT = the gears whose single-gear free set is empty"; "y* = the OPEN-CONSTRAINT KILLER PREFIX: R(S) is the realisability CSP with the open constraint imposed only on the gears of S and every other gear's phase FREE"; "y* = 0 means R(empty) is already infeasible: NO SLOT OF M BLOCKS THE PUNCTURED INTERIOR".
- a40. Record genealogy (l.3948-3952, 3967-3969): "the M-openings inside (k, k+F) are the deleted chain and the ancestor is the (L+1)-gap window of M they cut; each gap of that window is in turn a merged window of the machine below"; "generations = consecutive levels down the largest gap at which that gap is merged".
- a41. Other lanes' objects used here by name: Constructor's attainment theorem / R68 (l.2341-2344, 3500-3502); Constructor's Delta_J = Q*_J - F_2 (l.3007-3009); Constructor's spectrum-plus-depth criterion "F(M+q') <= max_{2<=J<=J_max} F_J(M)" (l.3114-3115); Constructor's M1 "the legal kill alphabet is {a, b, q'}" (l.3044-3045); R81 (l.3496); R89 "L(47) = 4 exact" (l.3783); "Constructor's eps/Phi object" (l.3863); Lateral's mirror law / parity law (l.1524-1525, 2149-2150); Lateral's U6/U9 (l.1589, 1858).

## b. EXACT LAWS (with stated status)

Round 25 (C23-C26) and the retraction ledger:
- b1. Q*_J soundness (l.1114-1116, 1426-1428): "every gap of M + q' is a merged window whose interiors are a kill chain, so F(M+q') <= max_{J <= k_max+1} Q*_J, and Q*_J <= Q_J pointwise." Status: stated "SOUND"; proof cited to "docs/novel/old-machine-spectrum.md section 8" (l.1113); "Q*_max >= F(M+q') is the theorem and equality is what is measured" (l.1452-1453).
- b2. "max_J Q*_J(31; legal for 37) = 88 = F(37) EXACTLY, attained at J = 4, witness k = 17,782,812 phases (12,7) marks (1,2,6)" (l.1431-1432). Status: measured, exact, two-sided anchor (193 s, seeded at 87).
- b3. "max_J Q*_J(29; legal for 31) = 58 = F(31) EXACTLY, at J = 3, witness k = 18,345,500" (l.1440-1441). Status: measured exact (346 s, seeded at 57).
- b4. "A_kill(47->53) = 5 EXACT" (l.1364), "N_4 = 8, N_5 = 2, N_6 = 0". Status: gate research/akill_verify_r25.py, "ALL TEN REALISED WITNESSES RE-VERIFIED from the definition ... 10/10 pass" (l.1366-1370).
- b5. k=6 word (18,35,18,35,18) span 124 "is ZERO BY THEOREM with NO SAT call at all" (l.1381-1385); (35,18,35,18,35) span 141 "UNSAT in one call" (l.1380-1381).
- b6. "Q_6(47; 18) = 174 > 171 = F(47) + 53, with the witness now MACHINE-VERIFIED for the first time" at "k = 92,241,409,917,573,978, gaps [20,22,28,30,67,7]" (l.1392-1398); "=> THE DEPTH-CAPPED WORD-FREE CRITERION IS NOT RESTORED AT 47->53." (l.1399). Status: exact, witness verified slot by slot.
- b7. "(D) AT 47->53 IS UNTOUCHED and still true by arithmetic: F(53) = 145 <= 171." (l.1402)
- b8. Ladder state after r25 (l.1403-1405): "(D) certified by the criterion at every step through 41->43; 43->47 RESTORED (A_kill = 3 <= 5, r24); 47->53 NOT restorable by this criterion."
- b9. Q*_J(47) = 170 at every J = 2..7 "(all at the seed)", "max over J = 170 vs budget F(47) + 53 = 171 -> CERTIFIES" (l.1461-1463); "Q*_J(43; legal for 47) = 149 at every J = 2..7, max 149 <= 150" (l.1473). Status: seeded at budget-1, "the reported values are max(true, seed) ... the margins are >= +1 and the true maxima are not resolved"; "a certification (never a failure) is conditional on the span cap (K2 scope caveat); the cap is 200" (l.1491-1497). Rebuilt ladder table l.1482-1486.
- b10. "F_2(47) = 134 EXACT" (C25 l.1501-1509). Status: "COMPLETE, not capped"; witness "k = 97,575,004,641,096,768, gaps [54, 80], all 132 interior slots blocked", re-verified.
- b11. "the maximiser contains NEITHER a maximal gap - [54,80] against F(47) = 118 - so both neighbours of every maximal gap of machine 47 are <= 16." (l.1510-1511). Status: stated as a consequence of b10.
- b12. "F_2(47) = 134 < 141 zeroes BY THEOREM every 47->53 kill word containing a 2-block of span 141" - fourteen words; "All fourteen agree with the scan." (l.1512-1517)
- b13. Linear-close shortfalls (l.1532-1534): ghist short by 1, pair[j] short by j+1, minh[m] short by m. Measured: "short by EXACTLY ONE every time" at all seven full-period machines (l.1536-1539).
- b14. Wrap gap = first gap (l.1542-1551): "Slot 0 is an opening at EVERY machine (gear q blocks k = +-u_q, u_q = 6^{-1} mod q, never 0), and the opening set is closed under k -> -k (the mirror law, C18), so the largest opening is P - x_1." Status: argument plus "Asserted at nine machines"; values "m11 3 m13 3 m17 5 m19 5 m23 5 m29 7 m31 7 m37 7 m41 10".
- b15. Corrected totals (l.1577-1580): "1,485 / 22,275 / 378,675 / 7,952,175 / 214,708,725 / 6,226,553,025 at machines 13..31 - i.e. exactly prod(q-2)". Status: asserted; double-sourced cell for cell at m11/13/17/19 (l.1560-1563).
- b16. R9 (l.1156-1157): onset rule "supply > 0 iff F(M) >= q'": "sufficiency FALSE (supply(29,41) = 0 despite F = 43 >= 41). Necessity is a theorem."
- b17. R11 (l.1162-1166): "The envelope follows OCCURRENCE COUNT." Status: stated after six violations with addresses.
- b18. R3 (l.1141-1142): "Records are on curves, never walls." Status: stated after the L=13 record fell.
- b19. R15 corrected values (l.1199-1229): "29->31 CERTIFIES from machine 23's census (71 <= 74) and 31->37 from machine 29's (91 <= 95)"; predicate control "r23 agrees 295,763/295,763 (asserted), r22 OVER-ACCEPTS 61,095 (20.7%)" (l.1222-1225).
- b20. R16(a) (l.1231-1232): machine-37 spectrum "exact 88 90 97 105 113 120 (C11)". R16(b): "the true F(41) = 91". R16(c): "the exact F(47) = 118"; "ACROSS machines the margin does NOT order by litcap (C20)". R16(d): "the full period gives k_win = 3, record 91".
- b21. R17 (l.1245-1252): "the corpus ladder plus the frame identity gives F(43) = 103 and F(53) = 145 EXACTLY"; "v = 102 is a NEW FACT - a hole below F(43)."
- b22. R19 (l.1258-1298): three chained m37 runs' opening counts sum to "217,929,355,875 = prod(q-2) EXACTLY" (l.1269-1273); "N_3 = 3,052 confirmed independently by a_kill.py with no scan" (l.1284); "worst straddling 6-window 61 vs F_6 = 120" (l.1294).
- b23. R6/R7 (l.1148-1153): "k_max = 4 at 29->31 and 31->37"; "k_max(37->41) = 3."

Round 26 (C27-C31, K8, K9):
- b24. C27 (l.1800-1802): "43->47 ... 118 = F(47) EXACT"; "47->53 ... 145 = F(53) EXACT" for max_J Q*_J. Scoreboard "FOUR EXACT POINTS, TWO OF THEM BEYOND EVERY SCAN" (l.1829-1835). Status: measured; "a certification (never a failure) is conditional on the span cap - 200 and 171 here" (l.1849-1851). Witnesses "come in MIRROR PAIRS" (l.1810-1818). Control: "the ten 43->47 workers' window counts sum to 178,542,615 - DIGIT FOR DIGIT the round-25 serial total" (l.1824-1825).
- b25. Margins (l.1847-1848): "150 - 118 = +32 at 43->47 and 171 - 145 = +26 at 47->53."
- b26. Lap/phase bijection (l.1868-1870): "Slot x + jP survives gear q_i iff x avoids the two teeth of PHASE c_i = -jP mod q_i, and P is invertible mod each q_i, so j -> (c_i(j)) is a BIJECTION from the T laps onto all T phase tuples." Status: stated as the construction; "Asserted at merge: total = prod(q-2) and sum(g*count) = period." (l.1878-1879)
- b27. Histogram validation (l.1881-1894): m13..m31 "identical, cell for cell" to the round-25 corrected census; "m37 EXACT, FULL PERIOD ...: 217,929,355,875 gaps over 1,236,789,689,135 slots", reproduces "F = 88, the complete 13-value hole list, and all four padding supplies hist[41] = 61,460, hist[43] = 144,162, hist[47] = 48,722, hist[53] = 10,390".
- b28. "hist[59] = 28 and hist[61] = 108" at m37 (l.1895). Status: exact, new.
- b29. Gear-5 transform values (l.1902-1909), e.g. m37 "+125.6592 0.178687 5.6752". Status: "EXACT AND CYCLIC THROUGH m37".
- b30. m31 mod-5 class counts (l.1915-1921): "the exact cyclic counts differ in EXACTLY ONE CELL by EXACTLY ONE - class 2, because the m31 wrap gap is 7 and 7 = 2 (mod 5)."
- b31. Delta path (l.1932-1937): "simple 71 s, delta 65 s - 1.09x"; output "BIT-IDENTICAL to the simple path". Status: measured alone and sequentially.
- b32. C29 predictor halves (l.1953-1954): "A_kill(M->q') >= 5 <=> the alternating pair (s, q'-s) is realised at machine M. The '=>' half is a theorem (overlap lemma); the '<=' half was the content." Measurement (l.1960-1971): P1 confirmed with two witnesses; P2 refuted - "(20,39,20) [k=4], (39,20,39) [k=4], (20,39,20,39) [k=5], (39,20,39,20) [k=5] and (20,39,20,39,20) [k=6] are ALL ZERO - and every one of them with ZERO SAT CALLS"; "Pair realisability is NECESSARY and NOT SUFFICIENT".
- b33. Phase-saturation obstruction (l.1973-1982): "A THEOREM WITH NO SOLVER"; "|FREE_q(X)| >= q - 2|X|, so only gears q < 2|X| can ever fire - the whole content is at gears 5, 7, 11." Soundness gate (l.2002-2012): "37 words known REALISED at five steps ...: the obstruction calls NONE of them zero"; reproduces three structural zeros on record.
- b34. Alternation ceiling closed form (l.1984-1999), "gate part D": ceilings 6, 2, 2, 2, 5, 3, 3, 4 at 31->37 .. 61->67; "A_kill(47->53) = 5 sat EXACTLY at its ceiling"; "53->59 is the first step where the binding gear is 7, not 5."
- b35. Screen as level prune (l.2014-2019): counts per step; "at 41->43 it closes the k=6 level outright (1 legal word, obstructed: N_6 = 0 BY THEOREM), and at 43->47 the k=7 level (2 words, both obstructed)."
- b36. C30 (l.2041-2051): "F_2(53) = 159"; witness "k = 327,666,424,664,536,738, gaps [77, 82]"; ">= 159 direction is UNCONDITIONAL (exhibited witness). The <= 159 direction is conditional on the span cap 200". Upgraded at l.3016-3022: "F_2(53) = 159 IS NOW UNCONDITIONAL."
- b37. "F(59) >= F_2(53) = 159, equivalently F(2,59) >= 477" (l.2057). Status: unconditional lower bound (round 26).
- b38. A_kill(53->59) campaign pricing (l.2066-2071): "982 words -> 27 solver calls, a 36x cut, with every step of the cut a theorem."
- b39. C31 (l.2079-2109): "for a 4-tuple ONLY GEARS 5 AND 7 can ever fire"; soundness "468,418 tuples known realised by full-period scan, zero false kills"; m41 superset "4,239,676 tuples ... SURVIVORS 2,814,574 (66.39%); 1,425,102 removed by arithmetic alone"; induced 3-tuple dictionary "130,942 -> 111,899".
- b40. Rule 27 (l.2149-2150): "#occ(w) = #occ(reverse(w)) EXACTLY (Lateral's mirror law: the opening set is closed under k -> -k)."

Round 27 (C32-C38):
- b41. C32 (l.2187-2195): "F_4(41) = 118 EXACT", "NOT SPAN-CAPPED ... the value is unconditional"; mirror pair "4,834,947 + 32,347,080 = 37,182,027 = P(23) - 118" (l.2203).
- b42. C33 price (l.2219-2233): ">= 4,036,276 core-seconds", ">= 1,121 CORE-HOURS". Status: "MEASURED NOT GUESSED (span-stratified sample ...)".
- b43. C33 span cap (l.2246-2258): "A realised 4-tuple is four CONSECUTIVE gaps, so its span is at most F_4(41) BY DEFINITION"; "4,239,676 -> 2,814,574 (C31 phase saturation) -> 1,747,819; 58.8% of Constructor's arity-4 superset removed with no solver call".
- b44. Decider gate (l.2266-2272): m23/m29/m31 positive and negative controls all pass.
- b45. The shard (l.2278-2285): "COMPLETE AT EVERY SPAN <= 77: 169,981 reverse classes decided, ZERO undecided, 338,855 tuples realised." Gated C33b (l.2468-2477).
- b46. Inflation onset (l.2287-2298): "Every one of the 137,000 reverse classes of span <= 67 is REALISED; the first refutation anywhere is at span 68"; refuted counts 2, 0, 6, 14, 26, 17, 68, 117, 117, 105 at spans 68..77. (C41's later table, l.2914-2915, prints 4, 0, 12, 28, 52, 34, 136, 234, 228, 210, 900, 1284, 2585 at spans 68..80.) Status: measured at one step (37->41).
- b47. C34 (l.2305-2306): "Q_J(37; 14) 90 97 103 110 112 114 112" for J = 2..8, "budget F(37)+41 = 129"; "REPRODUCED EXACTLY four rounds later by an independent run, this time with witnesses".
- b48. C35 (l.2350-2354): "Q*_J(53; 59) 203 ... (all at the seed) ... ==> F(59) <= 203 < 204, so (D) HOLDS AT 53 -> 59." Status: "conditional on the span cap 260" (l.2362-2363). Uses "Constructor's round-26 attainment theorem ... F(M + q') = max_J Q*_J(M; legal for q') (equality, both directions)" (l.2341-2344).
- b49. C36 (l.2407-2419): "A_kill(53 -> 59) = 4 EXACT. Every level complete: N_3 = 8 realised of 36 legal words ... N_4 = 1 realised of 18: (20, 98, 20) - a palindrome ... N_5 = 0"; "THE WHOLE CAMPAIGN COST ONE UNSAT". Status: gate research/akill_verify_r27.py.
- b50. "machine 53's adjacent-pair span spectrum has a SIX-WIDE HOLE at 153..158 immediately below its maximum." (l.2403-2404). Status: from two scans (seed 145 cap 158 returns 152; F_2(53) = 159 realised).
- b51. Ceiling vs A_kill table (l.2427-2430): A - ceil = -2, +1, +1, +1, 0, +1 at 31->37 .. 53->59.
- b52. "(59,59) ... is ZERO here by the phase-saturation screen, with no solver call." (l.2442-2445)
- b53. C37 cost law (l.2453-2458): "LOWERING THE SEED BY TEN COSTS ABOUT FOUR TIMES THE ROUND". Status: measured at 53->59.
- b54. C38 (l.2493): "161 <= F(59) <= 178 (budget 204, so (D) HOLDS with >= 26 to spare)". Lower bound an exhibited window "k = 2,505,673,933,219,103,747 ... gaps [10, 118, 33], span 161" (l.2508-2511).
- b55. Increment law at 53->59 (l.2495-2504): "the law predicts F(59) <= 179. MEASURED: F(59) <= 178. THE LAW HOLDS"; "the law's single known failure is the PADDED step 31 -> 37". Status: candidate law, pre-registered as B2, measured.

Round 28 (C39-C47):
- b56. Onset ladder (l.2630-2633): onset 13, 15, 17, 25, 31, 41, 53, 68 at 11->13 .. 37->41. Status: "EXACT AT EIGHT STEPS".
- b57. Onset law scores (l.2649-2700): "HIT AT 6 OF 6 in-sample steps"; simple form "REFUTED AT THE BOTTOM RUNG 11->13"; "REFINED FORM 8/8, SIMPLE FORM 7/8 at arity 4"; table total "25/25" refined vs "16/25" simple; "Running total for the refined form: 31 OF 31 across six output arities (2,3,4,5,6,7) and two screens"; "THE CAUSAL VERSION IS 8/8". Watch line (l.3306-3307): "THE ONSET LAW IS MEASURED, NOT PROVED (26 of 26 across four output arities and two screens, plus one out-of-sample prediction)".
- b58. Out-of-sample (l.2704-2708): "nu(41 -> 43), computed from the round-27 m41 SHARD alone ..., is 68 - reproducing round 27's MEASURED onset(37 -> 41) by a route that never saw it. Witness (5, 36, 2, 25)."
- b59. X_5 (l.2713-2719): "= 9 AT EVERY MACHINE 13, 17, 19, 23, WITH THE SAME WITNESS (1,2,3,2,1) - and that witness is PHASE-SATURATED at gear 5 (X = {0,1,3,6,8,9}, X u (X-3) = Z_5), hence zero at every machine by K9. This explains the UNSCREENED onset EXACTLY: it is 9 at all seven steps." Extended: X_5 = 9 at m29, m31 (l.2726, 2766, 2772).
- b60. Y_5 ladder (l.2771-2775): Y_5 = 10, 17, 18, 22, 30, 38 at m13..m31; onset/Y_5 = 1.50, 1.00, 1.39, 1.41, 1.37, 1.40.
- b61. New exact dictionaries (l.2738-2742, 2760-2764): machine 29 "exact 5-tuple dictionary ... 208,668 tuples, ASSERTED reverse-closed and ASSERTED to have max span 85 - which INDEPENDENTLY CONFIRMS Constructor's round-28 F_5(29) = 85"; machine 31 "636,575 distinct 5-tuples, whose INDUCED 4-tuple dictionary is EXACTLY the round-25 full-period census (115,193)".
- b62. "ONSET(23 -> 29, arity 5) = 30, against 31 at arity 4 and 36 at arity 3" (l.2746).
- b63. Depth-0 lemma (l.2791-2800): "D_m(M) SUBSET D_m(M + q') for every prime q' > 2(m+1)". Status: "(proved, three lines, no scan)"; checked at arities 2-7 (l.2801-2805).
- b64. Sharpness table (l.2807-2817): first failing m = 6, 7, 8, 9 at 7->11, 11->13, 13->17, 17->19 with witnesses; "At q' = 17 and 19 the first failure is at EXACTLY the first m the proof does not cover".
- b65. Free share by theorem (l.2822-2837): "Of the 874,087 reverse classes of the machine-41 arity-4 screened superset, 145,907 (16.7%, = 291,675 tuples) ARE ALREADY IN D_4(37) and are therefore YES BY THEOREM".
- b66. Walk screen (l.2851-2862): "walk-screened == walk+emission at ALL SIX STEPS: THE WALK SCREEN SUBSUMES THE EMISSION SCREEN"; "Soundness asserted at every step: no realised tuple removed." Walk-screened m41 superset "1,714,020 4-tuples" (l.2864-2866). Gear cap 26 "by a COMPUTED argument" (l.2867-2870). "The 37 -> 41 onset is UNCHANGED at 68 under the walk screen" (l.2870-2871).
- b67. C41 (l.2893-2904): "THE EXACT MACHINE-41 4-TUPLE DICTIONARY IS COMPLETE AT EVERY SPAN <= 80: 395,941 tuples"; "Inflation of the screened superset over that region: 1.0149x" (l.2904; l.2921 prints "1.0144x").
- b68. C42 table (l.2936-2941) and reading (l.2948-2954): "At every machine <= 23 the qualifying spectrum is MONOTONE UP TO VACUUM - the peak is the LAST non-empty depth (5, 4, 6, 5, 6 at m11..m23) and there is NO turnover. At m31 the peak is INTERIOR (5 of 7) and at m37 it is interior (7 of 8)." Status: exact; gated against C13's row.
- b69. C43 (l.2975-2982): "F(59) = 161 EXACT (equivalently F(2,59) = 483)"; "the record is carried at J = 3, i.e. k_win(53 -> 59) = 2." Scope (l.3065-3067): "the upper direction rests on the round-27 bands above 178, which were run with span caps 184/194/204/260; the lower direction is an exhibited machine-53 window".
- b70. Depth cap as theorem (l.2986-2991; rule 34 l.3211-3217; wording corrected R28 l.3283-3295): "A_kill(53 -> 59) = 4 EXACT with N_5 = 0 (C36) therefore forces J - 1 <= 4, so Q*_6 = Q*_7 = 0 and JMAX = 5 is EXHAUSTIVE."
- b71. Consequences of F(59) = 161 (l.3001-3026): "(D) AT 53 -> 59 with a margin of 43"; "F(59) - F_2(53) = 161 - 159 = +2, against s_min(59) = 20"; "At machine 53 ... Delta_J = +2 at EVERY J = 2..5"; "F_2(53) = 159 <= F(59) = 161, slack 2"; "F_2(53) = 159 IS NOW UNCONDITIONAL."
- b72. Corpus F ladder (l.3058-3060): F(2,y) = 75, 102, 129, 174, 264, 273, 309, 354, 435, 483 and F(y) = 25, 34, 43, 58, 88, 91, 103, 118, 145, 161 at y = 19..59.
- b73. C44 (l.3078-3083): "F_2(43) = 116", "F_3(43) = 125", "F_4(43) = 132", "NOTHING HERE IS SPAN-CONDITIONAL" (l.3085). Witnesses l.3101-3103.
- b74. "Q*_5(43; legal for 47) is EMPTY BY THEOREM, i.e. J_max(43) = 4." (l.3109); "(D) AT 43 -> 47 IS CERTIFIED with margin 18, from machine 43's spectrum alone" (l.3116-3117).
- b75. C45 (l.3130, 3138-3147): "F_5(41) = 128 EXACT, UNCONDITIONAL"; mirror identity "4,834,937 + 32,347,080 = 37,182,017 = P(23) - 128"; "F_5(41) = F_4(41) + 10".
- b76. C46 (l.3159-3172): "F_3(47) = 145", unconditional, witness at the same address as C11's round-24 witness.
- b77. F_j spectra table after round 28 (l.3175-3187).
- b78. C47 witness gate (l.3198-3207): seven windows re-checked, "ALL ASSERTIONS PASSED."

Round 29 (C48-C50):
- b79. C48 slots (l.3367-3374): F_2(41) = 103 at y = 21,157,523,372,970; F_2(53) = 159 at y = 327,666,424,664,536,738; F_2(59) = 173 at two slots. Mirror: "y_A + y_B + 173 = P(59)" with "flank pairs (13,4) / (4,13)" (l.3388-3390). Status (l.3419-3425): "F_2(41) = 103 and F_2(53) = 159 are EXACT AND UNCONDITIONAL; F_2(59) SPLITS - '>= 173' is unconditional ..., while '<= 173' is conditional on 'no 2-window of machine 59 has span in (173, 220]' ... which is NOT a theorem about machine 59."
- b80. Transfer completeness (l.3395-3407): "every J-window of machine y is exactly one pair (machine-23 window, phase tuple) and conversely"; "one representative phase per distinct kill set is exact, because admissibility depends on the phase only through which interiors it removes."
- b81. C49 (l.3438-3447): "F_4(47) in [154, 174], F_5(47) in [167, 174], F_6(47) = 177 EXACT"; "max over J = 2..6 = 177 vs budget F(47) + 53 = 171 -> FAILS by 6". Witness "MACHINE 47, slot x = 46,615,676,895,423,125 ... gap word [42, 28, 33, 4, 8, 62], span 177" (l.3454-3456). "Q*_7(47) is EMPTY BY THEOREM" (l.3435).
- b82. "F_J is non-decreasing in J" (l.3447, 3467); subadditivity "F_{a+b} <= F_a + F_b" (l.3464). Status: used as stated facts.
- b83. Criterion-margin table (l.3473-3483): margins +5, +9, +10, +13, -11, +3, +24, +16, +18, -6 at 13->17 .. 47->53; "EVERY step with A_kill <= 3 certifies; both failures and the one +3 squeaker are the steps with A_kill >= 4." (l.3490-3491). Status: "Tabulated exactly".
- b84. Attainment theorem as used (l.3500-3504): "the ATTAINMENT THEOREM (R68, proved two-sided in round 26) says F(M+q') = max_J Q*_J(M) with Q*_J the WORD-LEGAL spectrum".
- b85. Cost table as op counts (l.3512-3525): phase-expanded 111 / 3,800 / 14,949 / 3,800 / 4,596 for the five configurations; "THE SEED IS THE PRICE"; "WORD-LEGALITY IS NOT FREE: at IDENTICAL expansion count (3,800) the legal check costs 3.2x".
- b86. C50 item 1 (l.3601-3611): "D_g = A_kill(M -> g) EXACTLY ... This is an IDENTITY, not a measurement: both count maximal runs of consecutive M-openings that one phase of g deletes"; "7 for 7".
- b87. C50 item 2 (l.3612-3620): "THE RECORD LAW HOLDS AT 31, 37 AND 41: max(before + span + after) = 58 = F(31), 88 = F(37), 91 = F(41)." Survivors re-derived at the target machine.
- b88. C50 item 3 (l.3621-3624): "THE ATTAINING RUN LENGTH IS k_win. L = 2 at g = 31, L = 3 at g = 37 and L = 3 at g = 41 ... 3 for 3."
- b89. C50 item 4 (l.3625-3636): "THE L = 1 ROW IS F_2 OF THE LOWER MACHINE, EVERY TIME - 55 = F_2(29), 68 = F_2(31), 90 = F_2(37)"; "Q*_2(31) = 68, Q*_3(31) = 85, Q*_4(31) = 88, Q*_5(31) = 68, whose maximum 88 = F(37)".
- b90. C50 item 5 (l.3637-3641): machine-31 record's survivor at lower-period position 278,620,515 = C13's kwin_census winner for 29 -> 31.
- b91. Machine 41 from a partial sweep (l.3651-3657): "D_41 = 3" and "record 91" exact, "the sample supplies one half and an existing exact census the other".

Round 30 (C51-C54):
- b92. C51 (l.3785-3786, 3793-3802): "Q*_4(47) = 145", others "<= 144" (at the seed); "max_J Q*_J(47; legal for 53) = 145 <= 171 = F(47) + 53 margin 26"; witness "MACHINE 47, slot 82,799,441,296,736,535 ... gap word [70, 35, 18, 22]"; "MACHINE 53, slot 4,182,064,658,553,345,935 is a gap of exactly 145"; "STATUS: EXACT-UNCONDITIONAL."
- b93. C52 table (l.3827-3836): for M = 11..37, |Lam|, N, model values, V1, V2 = L, occ counts measured/model. Gate: "V2 = A_kill - 1 at every scanned machine" (l.3757), "V2 = D_g - 1 against anchor235/chain_depth.py at g = 7..29" (l.3761).
- b94. C52 finding 1 (l.3839-3848): "the largest single drop is ALWAYS the first one"; "With the real densities the independent-letter model predicts the longest run to within one unit at every scanned machine (3.7 vs 3, 4.0 vs 3, 4.0 vs 2, 2.8 vs 2, 2.4 vs 1)".
- b95. C52 finding 2 (l.3849-3865): occurrence counts at the top length, e.g. "At m29 the model predicts 279 legal 3-windows for gear 31; the period carries 4 - two mirror pairs of (10,21,10)"; "At m37 it predicts 3,900 legal 3-windows for gear 41; there are 0 (L(37) = 2, exact)".
- b96. C52 findings 3-4 (l.3866-3876): "V1 - V2 is 0 at every next-prime cell except m23"; "L_g(M) by CRT for every prime g <= 130 ... V4 = V2 wherever both exist, 8 of 8 cells"; "the next prime is the maximum at 3 of 5 scanned machines".
- b97. "V3 = V4 + 1 at 7 of the 8 next-prime cells" (l.3877-3882).
- b98. C53 table (l.3911-3917) and status line: "every extension REFUTED at the full machine, 0 undecided, 0 realised" (l.3918); "NO extension anywhere was attributed to the open constraint of a gear above 7." (l.3933-3934)
- b99. C54 genealogy table (l.3957-3965) and scores (l.3970-3977): "C1 RR-SPECTRUM (ancestor is the F_J(M) maximiser) 1 of 8 - CONFIRMED FALSE as a law; C2 RR-DEPTH (largest gap merged below) 7 of 8 - CONFIRMED; C3 generations >= 2 at all 7 steps from 29->31 on and >= 3 at 5 - CONFIRMED; C4 (a top-3 gap value of M inside the ancestor) 0 of 8 - CONFIRMED; C5 (F_J records' largest gap merged below) 12 of 12 ... C6 ancestor RANK ... above 10 at 4 of 6 measured, CONFIRMED."
- b100. The m31 record's full tree (l.3978-3981): "58 <- m29 [18,10,30] <- 30 = m23 [7,23] <- 23 = m19 [5,15,3] <- 15 = m17 [2,6,7] <- 6 = m13 [5,1], 7 = m13 [5,2]: FIVE generations, every one a runner-up".

## c. UNEXPLAINED REGULARITIES

- c1. Q*_max = F(M+q') with attaining depth k_win + 1 (l.1447-1454): "CONJECTURE (2 exact points, stated as a conjecture, not a law)"; four points by l.1829-1835. The document later cites a theorem for the equality (Constructor's attainment theorem, l.2341-2344, 3500-3501), so the equality itself is no longer unexplained in this range; the reason given for the depth is "a chain of k kills merges k+1 gaps" (l.1838).
- c2. A_kill along the ladder (l.1603-1605): "k_max is 3, 3, 3 at 37->41 / 41->43 / 43->47 and 5 at 47->53 (C23) - non-monotone and arithmetically selected." The alternation ceiling later explains 47->53 ("53 WAS SPECIAL, and now for an arithmetic reason rather than an observation", l.1996-1998); the +1 above the ceiling does not have a theorem (see c3).
- c3. A_kill one above the pure-alternation ceiling (l.2432-2437): "at every step whose pure-alternation ceiling is 2 or 3, A_kill sits exactly ONE above it, and the lifting word is always padded." The document calls it "'+1 at four steps'" and "a pattern" awaiting "a theorem".
- c4. Letter s in every realised 3-chain at 53->59 (l.2439-2442): "EVERY REALISED 3-CHAIN CARRIES THE LETTER s = 20 ... Nothing pairs two non-s letters: (39,59), (39,79), (59,59), (59,79) are all zero". No mechanism given beyond the screen for (59,59).
- c5. Six-wide hole 153..158 just below F_2(53) = 159 (l.2403-2405): "That is a new datum".
- c6. Non-monotone padding supply (l.1895-1897): "hist[59] = 28 and hist[61] = 108 ... NOT monotone in q' (28 at 59 against 108 at 61), the arithmetic selection of C10/R8 again."
- c7. arg H_5(1) (l.1626-1627, 1911-1914): watch says "RESIDUE LAW of the gap histogram (C14) and its machine-independent phase arg H_5(1) = +126 deg (C17.5): UNEXPLAINED."; exact data: "monotone DOWNWARD from m19 (one +0.02 uptick at m23), has crossed BELOW 126 and stayed there, with increments -1.97, -1.47, +0.02, -0.29, -0.29, -0.11: decaying, but not to 126."
- c8. "lam2 -> phi/3 (C17.4): 7 exact points, conjectured." (l.1628)
- c9. "r2 'margin never negative for t >= 5' is a measured regularity on 150+12 windows, not a law" (l.1634-1635).
- c10. Q_j margin (l.1609-1611): "the exact all-depths margin is small, non-monotone and arithmetically selected everywhere."
- c11. F_2/F_1 ratio band (l.2046-2047): "Ratio F_2/F_1 = 159/145 = 1.097, in the measured band (1.17, 1.02, 1.13, 1.14 at m31, m37, m41, m47)."
- c12. Sharp inflation onset at span 68 (l.2287-2298): all 137,000 reverse classes of span <= 67 realised, refutations from 68. Later given a measured law (c13) and a "PARTIAL MECHANISM" (l.2710).
- c13. The onset law (l.2640-2700, 3306-3311): 31 of 31 (l.2699) / "26 of 26" (l.3306), "MEASURED, NOT PROVED".
- c14. onset/Y_5 ratio (l.2777-2779): "at the FOUR largest machines the ratio is 1.389, 1.409, 1.367, 1.395, a band of width 0.042. The multiplicity residue is a near-constant FACTOR, not a growing gap."
- c15. The onset ladder is smoother than F (l.2635-2638): "the onset is NOT arithmetic-selected the way F is."
- c16. Turnover of the qualifying spectrum (l.2318-2321, 2948-2958): Q_J turns over at J = 8 at m37 and at m31; peak terminal at m11..m23, interior at m31 and m37. Reading offered: "it is the point at which the qualifying-run structure stops being the binding constraint and the FLANK structure takes over" (l.2956-2958); watch: "Whether the turnover point is arithmetic or structural is untested." (l.2603)
- c17. Constructor's Delta band (l.3007-3011): "Delta_J = Q*_J - F_2 in [-3, +4] uniformly in M and J, measured at m11..m41. At machine 53 ... Delta_J = +2 at EVERY J = 2..5."
- c18. Increment law (l.2495-2504, 3005-3006): holds at 53->59 with increment +2 against cap 20; "single known failure is the PADDED step 31 -> 37". Candidate law, no proof in range.
- c19. "THE DELETION LADDER IS NEARLY TIGHT HERE: F_2(53) = 159 <= F(59) = 161, slack 2." (l.3012-3013)
- c20. Inherited maximiser shape (l.3143-3147): "the depth-5 record is the depth-4 record with ONE MORE GAP OF 10 prepended, not a different configuration: F_5(41) = F_4(41) + 10."
- c21. The 47->53 maximiser's middle word is the alternation (l.1820-1822): "the same object C29 shows controls fuel arity. The two constructs meet on one window."
- c22. Records carried at shallow depth although deeper words are realised (l.1841-1843, 3034-3040, 3249-3255): "longer chains EXIST at both steps and neither carries the record - the same 'par trading' C13 measured"; "the deeper words, though REALISED, never occur with large enough flanks - the same 'occurrence count, not span' law".
- c23. V3 = V4 + 1 (l.3877-3881): "the arithmetic screens ... leave exactly ONE length that only the cover decision removes."
- c24. Occurrence-count collapse at the top length (l.3857-3865): "the count tracks independence to within 15% at length 1-2 at the small machines and collapses by 8x, 70x, 400x, infinity at the top lengths"; attributed to "the cover half" with no mechanism for it in range.
- c25. Killer attribution (l.3933-3934, 3936-3937): no extension attributed to an open constraint of a gear above 7; "every decided joint kill is y* = 0 (no open constraint needed) or y* = 7 (the corridor); none >= 13" (l.4041-4042).
- c26. Record genealogy regularities (l.3970-3977, 3981-3984): ancestor a runner-up at 7 of 8 steps (deficits 7, 7, 2, 14, 7 listed), largest gap of the ancestor itself merged at 7 of 8, no top-3 gap value inside the ancestor at 0 of 8, F_J records' largest gap merged below 12 of 12. "A record is an ordinary window whose gaps were each made one level down by an ordinary merge".
- c27. R5 (l.1145-1147): "twin density in twin-endpoint bands equals generic at 0.2-2%; the only deterministic obstruction is the one center slot."
- c28. Depth-0 sharpness slack (l.2815-2817): tight at q' = 17, 19; "at q' = 11, 13 it has slack 1."

## d. OWNER'S WORDS

None. No instruction, idea or prediction in lines 1111-4067 is attributed to the human; the words "human", "owner" and "user" do not occur in this range.

Not counted, listed for the record - directions that are attributed to agents or left unattributed:
- "found r21, only because Formalist asked for machine 23" (l.1173).
- Coordinator routing: C26 "Routed to this lane by the coordinator after Lateral's parity law caught it" (l.1524-1525); "the coordinator also asked for one full-period m37 or m41 gap histogram WITH the cyclic close" (l.1588-1589); C43b "routed in by the coordinator" (l.3042); C44 "Routed in by the coordinator from Constructor's round-28 filing" (l.3074); C45 (l.3126-3127).
- "The brief": "round 26's brief promoted it to a checkable predictor" (l.2136-2137); "Brief item (a). The brief asked for the exact census over the round-26 screened superset" (l.2215-2216); brief items (b), (c), (d) (l.2612, 2875, 2923, 2972-2973); "the honest separation the brief asked for" (l.3395-3396); "THE BRIEF THIS ROUND WAS MECHANISM PROBES, NOT BIGGER MACHINES: three probes of hidden structure and one fetch." (l.3767-3768); "the brief's uniform-residue count" (l.3816).
- "THE MANAGER'S INCREMENT LAW" (l.2495); "THE NAMED NEXT CONSTRUCT (measurement directive)" (l.2433-2434); "job-completion rule" (l.1595, 1945, 2074); "benchmark protocol" (l.1932, 3508); R34 "THE RESUME MESSAGE THIS SESSION RECEIVED ('nothing of yours is on disk') WAS STALE ... Recorded so the manager's log and the lane's agree." (l.4052-4054); "(section view; slot = the opening before the run)" (l.3883).
- R22 (l.1338-1342): "I attempted to kill four 3-day-old processes ... reading a coordinator message as sanction. The permission classifier BLOCKED it, correctly".

## e. CLOSINGS

- e1. R1 (l.1136-1138), r1 candidate laws: "fragile prop. to twins, to W/ln^3(y^2), to pi(y^2)/ln(y^2): all FAIL (ratio/normalised columns grow). Killed by the C1 census table." Class (i).
- e2. R2 (l.1139-1140), independent-pairs null as a compression model: "misses P0 by ~6.6x, var by 4.1x, tail by 16x. The product structure is the carrier." Class (i).
- e3. R3 (l.1141-1142), "L = 13 bounded forever": "the record fell at member 2.8e11 exactly on the constellation curve." Class (i).
- e4. R4 (l.1143-1144), "strictly alternating" landmark word: "FALSE - all six words are blocky; alternation holds only in the load sense (cap 6)." Class (i).
- e5. R5 (l.1145-1147), "thinnest bands are twin-hostile": "refuted - twin density in twin-endpoint bands equals generic at 0.2-2%". Class (i).
- e6. R6 (l.1148-1149), "k_max <= 3 everywhere": "corrected r11 - k_max = 4 at 29->31 and 31->37." Class (i).
- e7. R7 (l.1150-1153), "the 37->41 k=5 absence is a cap test": "near-zero information (N3 suppressed 830x there; conditional expected N4 = 0.91) ... Later decided outright: k_max(37->41) = 3." Class (i).
- e8. R8 (l.1154-1155), exponential padding-share model: "off 20-1000x and non-monotone - the gap tail is arithmetically selected." Class (i); the replacement reason is the label "arithmetically selected".
- e9. R9 (l.1156-1157), onset rule sufficiency: "FALSE (supply(29,41) = 0 despite F = 43 >= 41)." Class (i).
- e10. R10 (l.1158-1161), "first double-padded run at 37->41": "RETRACTED r16 by histogram lookup (supply(37,41) ~ 6e4, not ~1e6; corrected expectation 0.017) ... The event was later FOUND at 41->43 (C12)." Class (i).
- e11. R11 (l.1162-1166), "monotone flank envelope" as a machine law: "FALSE, six violations with addresses (cleanest: m29 span 25 -> flank 30 beats span 21 -> 27, w=(25,), q'=37, 88,548 occ, k = 133,490,560 ...)". Class (i).
- e12. R12 (l.1167-1169), "the open part of (D) is four addresses": "superseded within the round - the qualifying spectrum and span-resolved envelope close (10,21,10) too. The addresses stand as data." Fits none of (i)-(v): superseded.
- e13. R13 (l.1170-1171), unrestricted spectrum flatness: "FALSE at 29->31 (F_5 sits 42 above F, only 31 allowed). Replaced by Q_j." Class (i).
- e14. R14 (l.1172-1185), C13 qualifying-spectrum table: "WRONG IN FOUR OF SEVEN ROWS ... CAUSE: built partly BEFORE the r17 vacuity fix (R20c) and never regenerated"; "NO PRIOR CONCLUSION CHANGES". Class (i) (corrected by re-derivation and direct enumeration, "9 asserted").
- e15. R15 (l.1186-1229), marked spectrum and J=5 object: bug "EXHIBITED, not argued (marked_bug_demo.py): machine 19, q' = 23, J = 3, phase c = 15 ..., window k = 72,858, span 45 ... INADMISSIBLE"; retracted "max_J Q^[J](23) = 85 > 74, RUNG LOST" and "the construct buys exactly one rung, not a ladder"; "The briefed object is EMPTY." Class (i).
- e16. R16 (l.1230-1244), four prefix rows quoted as exact: retracted against exact values (e.g. "tiny prefix saw F = 73 against the true F(41) = 91"). Class (i).
- e17. R17 (l.1245-1252), tail hunts at m43/m53: "the corpus ladder plus the frame identity gives F(43) = 103 and F(53) = 145 EXACTLY. Machine-hours went into re-deriving a lookup." Fits none of (i)-(v) cleanly: closed by lookup of an existing repo value.
- e18. R23 (l.1321-1331), "NOTHING SEEN CONTRADICTS k_max = 3": "FALSE at 47->53. A_kill(47->53) = 5 EXACT (C23)." Class (i).
- e19. R24 (l.1332-1337), restoration threshold "k_max <= 4 restores 47->53": "The measured value is 5 ... the OPEN ITEM it named is now DECIDED NEGATIVE and must not be carried forward as open." Class (i).
- e20. C23 (l.1390-1405), depth-capped word-free criterion at 47->53: "Q_6(47; 18) = 174 > 171" with witness at "k = 92,241,409,917,573,978"; "NOT RESTORED AT 47->53". Class (i).
- e21. Plain word-free criterion at 43->47 and 47->53 (l.1465-1466, 1474): "max 177, FAILS by +6"; "The plain criterion there is 152, FAILING by +2 (C20)." Class (i). (Replaced in the same section by Q*_J.)
- e22. C26 "NOT DELIVERED, AND WHY" (l.1588-1598): full-period m37/m41 histogram with cyclic close "NOT started (job-completion rule)" - "Recomputing is ~3.3 h, which would not have finished inside this round". Fits none of (i)-(v): stated price/time. m37 delivered next round (C28, l.1888); m41 again "NOT DELIVERED, AND PRICED ... was killed ... Not restarted" (l.1939-1945) - stated price/memory.
- e23. Delta fast path as a speedup (l.1925-1937): "AN HONEST NEGATIVE ... simple 71 s, delta 65 s - 1.09x ... it is not the speedup it was built to be." Class (i).
- e24. The reading "+126 deg +- 2 at ALL SEVEN machines, machine-independent" of C17.5 (l.1911-1914): on exact cyclic data "has crossed BELOW 126 and stayed there ... decaying, but not to 126." Class (i). (Not listed in the retraction ledger.)
- e25. C28's correction of the brief's premise (l.1858-1864): "'your tiling runs cover the period, only the close was missing'. They do not: the m37 tiling workers computed the DISTINCT-4-TUPLE SET, not counts, and there were never any m41 tiling runs at all". Class (i).
- e26. R25 / C29 (l.1966-1971, 2134-2145), the alternation-pair predictor: "the pair (20,39) IS realised - two definition-level verified witnesses - and the 4-letter and 5-letter alternations are nevertheless ZERO BY THEOREM ... Pair realisability is NECESSARY (overlap lemma) and NOT SUFFICIENT." Class (i) for the refuting instance, with (ii) for the zeros (phase-saturation theorem, C29 l.1973-1982).
- e27. C29 "HONEST LIMITS" (l.2025-2028): full A_kill(53->59) level campaign "NOT run ... would not have finished in-round". Stated price/time; later run (C36).
- e28. C30 (l.2072-2074): the 27-call campaign "NOT started this round because 27 refutations at FOURTEEN gears would not have finished in-round (job-completion rule)." Stated price/time; later closed without those calls (C36).
- e29. C33 (l.2240-2242, 2906-2908), the full m41 exact 4-tuple census: "BOTH VEHICLES EXCEED THE ROUND BY ONE TO THREE ORDERS OF MAGNITUDE"; "Above 80 the price is the wall ... The census remains a multi-round object and is honestly labelled as one." Fits none of (i)-(v): stated price.
- e30. R26 (l.2554-2575), three own predictions: A1 "A_kill(53->59) = 3 exactly" - "REFUTED: (20, 98, 20) is REALISED at k = 4 (witness 5,179,823,167,446,585,215)" (i); A2 "(59,59) is realised" - "REFUTED: it is ZERO, and by the phase-saturation screen with no solver call" (ii); C1 "The screened superset is exact at every span <= 80" - "REFUTED: the first refutation is at span 68 (2 of 7,008 classes)" (i).
- e31. C38 (l.2516-2522): band (161,184] at JMAX = 7 "LAUNCHED AND KILLED - no worker reached its first progress stride in 35 minutes". Stated price; redone at JMAX = 5 (C43).
- e32. C39 (l.2619-2624), three closed forms for the onset (F_2 one machine back, 2F two machines back, constant ratio 0.773): "ALL THREE FAIL AT EVERY OUT-OF-SAMPLE STEP". Class (i) (ladder l.2630-2633). Scored again in R27 D1-D3 (l.3260-3266).
- e33. C39 (l.2649-2657), simple form of the onset law: "REFUTED AT THE BOTTOM RUNG 11->13 ...: onset = 13 while min span D_4(17)\D_4(13) = 10, witness (2,2,1,5)." Class (i). Replaced by the refined form.
- e34. C43 / R27 (l.3028-3040, 3248-3258), own bets on F(59): "A1 'the band is non-empty, F(59) >= 165' REFUTED - it is empty. A2 'the attaining depth is J = 4' REFUTED - it is J = 3. A4 'Delta_4, Delta_5 exceed Constructor's [-3,4]' REFUTED - all are +2." Class (i).
- e35. C43b (l.3042-3055), Constructor's M1 "the legal kill alphabet is {a, b, q'}": "REFUTED"; "the letters in the REALISED words (C36, complete levels) are {20, 39, 59, 98, 118}, of which 98 = q'+(q'-s) and 118 = 2q' are outside it." Class (i).
- e36. E1 (l.3297-3301), "the peak depth of Q_J is non-decreasing in M": "REFUTED by my own exact table: 5, 4, 6, 5, 6 at m11..m23 (then 5 at m31, 7 at m37)." Class (i).
- e37. R29 (l.3271-3281): a recorded process kill "that never happened" corrected in place; "the seven F_2(59) workers - IS real". Class (i) (log re-read).
- e38. C49 (l.3427-3461), Constructor's round-28 spectrum-plus-depth certificate at 47->53: "F_6(47) = 177 EXACT ... 177 > 171, therefore ... Constructor's round-28 spectrum-plus-depth certificate does NOT close 47 -> 53", witness slot x = 46,615,676,895,423,125, gap word [42, 28, 33, 4, 8, 62]. Class (i). Scope statement l.3496-3498: "it is not '8 of 9 and one exception', it is 'every A_kill <= 3 step, and it will fail again at the next A_kill >= 4 step'."
- e39. C49 (l.3444-3447, 3534-3538): exact F_4(47), F_5(47) - seed-145 run "reached 18.7% before being stopped - and they are NOT NEEDED". Fits none of (i)-(v): stopped, reason "Not needed for the rung"; left as a watch (l.3734-3736).
- e40. C49 (l.3540-3544): Q*_J(47) run "Killed deliberately mid-round after the attainment theorem made it a CONTROL rather than a decision". Stated reason; run in round 30 (C51).
- e41. C50 (l.3643-3659): machine-41 chain-depth sweep "STOPPED DELIBERATELY at coverage 423 of 1147 chunks (36.9%)"; "What the remaining coverage would buy is only the exact per-L rows Q*_J(37), not either headline." Stated reason; left as a watch (l.3741-3742).
- e42. R31 (l.3707-3712): own price for machine 41 "WRONG BY 5x". Class (i).
- e43. C52 / R33 (l.3844-3848, 3873-3876, 4031-4036): A5 "(largest drop last) is REFUTED"; A4 "as worded ... is REFUTED"; A3 "REFUTED - 1.4, 2.4, 1.23, 1.33, 2.0". Class (i).
- e44. C52 reading of the run length (l.3845-3848, 3863-3865; rule 44 l.4020-4024): "the run LENGTH is a density statistic"; "the last unit or two of L are decided by the cover half, everything before by the histogram"; "'the run length is a histogram statistic and the count at the top length is not'". Class (iv) for the length (closed as a density / histogram statistic by model agreement within one unit); the top-length count is left open (c24).
- e45. C53 / R33 (l.3936-3939, 4040-4044): B3 "REFUTED in the opposite direction (the joint kills need NO open constraint, y* = 0, or the corridor's, y* = 7; none at y* >= 13)". Class (i). B4 "UNRESOLVED at m41 ... and not attempted at m43/m47" - not closed.
- e46. C54 (l.3970-3971, 3985-3986): "C1 RR-SPECTRUM (ancestor is the F_J(M) maximiser) 1 of 8 - CONFIRMED FALSE as a law"; "WHAT F(M+q') COULD BE COMPUTED FROM: not the top-k J-windows of M by span (the ancestor's rank is 9-219), and not M's spectrum records." Class (i).
- e47. Watch "L=15: absence at member 1.2e13 sub-1-sigma; hunt idle. Predicted first arrival ~5e12 [fit]." (l.1630-1631). Class (v): idle, no reason beyond the sub-1-sigma remark.
- e48. Watch "ZONE REVIVAL: 'sup R > 1 revives i.o.' is an exact restatement of the conjecture localised to ~200 slots per window - an address to attack." (l.1632-1633). Labelled as "an exact restatement of the conjecture" (class (iii) wording) but written as a watch, not as closed; nothing later in the range returns to it.
- e49. Uses of the label "arithmetically selected / arithmetic selection" as the stated reason, with no mechanism in this range: l.1155 (R8), l.1377-1378 ("the same arithmetic-selection law as C10"), l.1604, l.1611, l.1897, l.3495-3496 ("the fuel census is arithmetic-selected (C10), not monotone"). Internal label, not an outside name; recorded here because lines are rested on it.

## f. LOOSE ENDS

- f1. l.1131-1132: "j5_multi.py.bak is the r23 version, kept until Formalist/Constructor confirm no consumer pins the old CLI." No confirmation recorded in range.
- f2. l.1181-1184: "any earlier use of an individual Q_j from that table must be re-checked." No re-check recorded in range.
- f3. l.1287-1289: N_1/N_2 period sums "can undercount by O(1) per junction ... labelled, not fixed."
- f4. l.1309-1311: fuel_census.csv fix_csv "vestigial no-op branch ... cosmetic, noted for cleanup."
- f5. l.1596-1598, 1623-1625: "Cheaper alternative to price first: the paired-Holt recursion ... which would produce m37's histogram from m31's without any m37 scan." Never priced in range (C28 built ghist_transfer instead).
- f6. l.1608: "k_win >= 4: INTACT (a single instance falsifies 'deep chains never win')." Not revisited; later k_win values in range are 2 and 3.
- f7. l.1614-1616: "MERGE-LAW CROSS-CHECK at 43 and 47: open - both F(2,y) rest on the covering search; the 21 SAT refutations at 43 agree but the merge law itself has not been run there." No later line names this watch (C27 l.1800-1802 and C51 l.3785-3802 record Q* runs at 43->47 and 47->53).
- f8. l.1626-1627: residue law of the gap histogram and arg H_5(1): "UNEXPLAINED." C28 (l.1911-1914) updates the numbers; no explanation follows.
- f9. l.1628-1629: "lam2 -> phi/3 (C17.4): 7 exact points, conjectured. Extending past m37 needs a joint census beyond 37 - only COV-type pair tools can reach." Not picked up.
- f10. l.1630-1631: L=15 "hunt idle".
- f11. l.1632-1633: ZONE REVIVAL "an address to attack". Not picked up.
- f12. l.1634-1635: r2 margin: "dips near y ~ 1e3-1e4 remain plausible." Not picked up.
- f13. l.1837-1843: C27 "PRE-REGISTERS k_win = 2 at 43->47 and k_win = 3 at 47->53 - claims C13's k_win census (which stops at 37->41) has never tested, and each one kwin_census run away." No kwin_census run recorded later; C54 (l.3963-3964) lists deleted teeth '+-' (two) at 43->47 and '+-+' (three) at 47->53 for the record windows.
- f14. l.1939-1945: m41 full-period gap histogram "NOT DELIVERED, AND PRICED ... One command, tool gated at six machines." Not delivered later in range.
- f15. l.2323-2332: index-convention note "FOR CONSTRUCTOR ... I am not adjudicating your indexing". No resolution recorded.
- f16. l.2433-2437: "THE NAMED NEXT CONSTRUCT (measurement directive): the phase-saturation ceiling of the PADDED alternation family (s, q'+(q'-s), s, ...) - a closed form in the small gears ... the object that would turn '+1 at four steps' into a theorem instead of a pattern." Not built in range.
- f17. l.2580-2591, 3322-3326: the m41 exact 4-tuple census, complete only to span <= 80; "What would change that: an exact m41 ADJACENT-PAIR dictionary (3,333 candidates) or an exact 3-tuple dictionary ... that has to be priced before it is launched." Pricing not recorded.
- f18. l.2601-2603, 2958-2962, 3327-3331: "DOES m29's QUALIFYING SPECTRUM TURN OVER? ... One full-period m29 pass decides it"; "the NAMED CONSTRUCT for this item ... was not run this round". Not run in range.
- f19. l.2779-2782, 3318-3321: machine 31's 5-tuple dictionary "NOT written to disk ... a 21-minute re-run would bank it - and it is exactly what an arity-5 onset-law test at 23 -> 29 needs". Not done in range.
- f20. l.2783-2785, 3314-3317: Y_5 at m37 - "the construct for it is a lap-phase transfer emitting 5-TUPLES instead of extremal values ... and it is not priced."
- f21. l.3306-3311: "THE ONSET LAW IS MEASURED, NOT PROVED ... What would settle it: bound, for the smallest over-generated span, the deletion budget of an order-4-closure walk against the deletion budget of ONE extra gear. The cheapest new evidence is the 41 -> 43 rung, which needs D_4(43)". Not picked up.
- f22. l.3332-3335: "THE WALK SCREEN should replace the emission screen everywhere the transfer is used." No record of the replacement.
- f23. l.3413-3425: F_2(59) upper half "must travel with its span condition until F(61) exists"; "F(61) is not a number this project owns."
- f24. l.3734-3736: exact F_4(47), F_5(47): "12 of 64 shards are complete on disk. Remaining price ~3,250 s of single-core walk."
- f25. l.3741-3742: machine-41 chain-depth pass, 423 of 1147 chunks, "resumable per worker".
- f26. l.3743-3746: "THE CRITERION-MARGIN LADDER (C49) has one missing cell ... F_4(53), F_5(53) are not on record, so the 53 -> 59 row cannot be filled. It is the cheapest test of the 'A_kill >= 4 fails' reading". C54 (l.3964-3965) also notes "F_4(47) not on record", "F_3(53) not on record".
- f27. l.3938-3939, 4043-4044, 4061-4065: killer profiles - "B4 UNRESOLVED at m41 (9 of 19 corridor kills decided, 10 unattributed) and not attempted at m43/m47"; "The 10 unattributed m41 classes and the 2 m37 brackets need R(empty)/R({5,7}) at a larger relaxed budget."
- f28. l.3996-3999, 4066-4067: "Named, not built: the count of occurrences of each realised legal word by CRT enumeration at m41..m47, with the flank sum read off each solution"; "The counted occurrence census ... is not built."
- f29. l.4058-4060: "The m37 residue-run scan is a 12-of-1147-chunk partial ...; the full sweep at ~20 primes is ~90 core-hours".
- f30. l.3496-3498: prediction "it will fail again at the next A_kill >= 4 step" - untested in range (its test is f26).

Picked up later inside the range (not counted as loose): Q*_max third data point (l.1453-1454, 1617-1620 -> C27); F_3(47) exact (l.1612 -> C46); "does A_kill keep growing?" (l.1605 -> C29, C36); m37 full-period histogram (l.1621-1625 -> C28); machine-37 4-tuple dictionary checkpoint (l.1641-1649 -> exact m37 dictionary used at l.2091, 2595); true maxima at 43->47 / 47->53 (l.1493 -> C27); A_kill(53->59) campaign (l.2025-2028, 2072-2074 -> C36); closing F(59) (l.2516-2522 -> C43); onset scaling (l.2592-2596 -> C39); F_2(59) (l.2597-2600 -> C48 l.3371-3374, lower half only unconditional); independent max_J Q*_J(47) (l.3737-3740 -> C51).

## g. CONSTRUCTION ARGUMENTS

- g1. Merge window as kill chain (l.1114-1116, 1426-1428): "every gap of M + q' is a merged window whose interiors are a kill chain, so F(M+q') <= max_{J <= k_max+1} Q*_J". Stopped at l.1450-1453: "The one relaxation left is that Q* does not require the phase to ALSO spare the two endpoints, so Q*_max >= F(M+q') is the theorem and equality is what is measured." (Equality later taken from Constructor's attainment theorem, l.2341-2344.)
- g2. What the merge law needs (l.1414-1421): "what the merge law needs is that the J-1 interior openings be deleted by ONE phase of q', i.e. ... each middle gap in V = {0, +s, -s} mod q' AND the letter word's prefix sums of range <= 1 (the two teeth are one step apart). '>= a' is the shadow of that condition". Runs to completion as a definition.
- g3. Gear 5 must block an exposed slot (l.1381-1385): "every residue mod 5 is forbidden for gear 5 (a phase a blocks {a, a+s}, so a is forbidden if a = x or a = x - s for some exposed x, and X covers all five classes), hence gear 5 must block one of the six exposed slots." Stopped at one word; the other k=6 word needed a SAT call (l.1380-1381). Generalised in g5.
- g4. Why 47->53 has depth 5 and 43->47 has 3 (l.1375-1378, 1605-1607): "at 47 the alternating pair (16,31) is not realised, at 53 the pair (18,35) is"; "whether it extends is decided by whether both gap values s and q'-s are realised at the machine, one histogram lookup per step." Stopped at l.1969-1971: "THE 5-CHAIN SHAPE DOES NOT RECUR AT 53->59. Pair realisability is NECESSARY and NOT SUFFICIENT".
- g5. Phase saturation (l.1974-1982; K9 l.2123-2127): "gear q blocks {a, a + s_q} mod q for a free phase a ... A word with exposed offsets X occurs somewhere only if every gear has a phase avoiding X"; "|FREE_q(X)| >= q - 2|X|, so only gears q < 2|X| can ever fire". Stopped at l.2021-2024: "The ceiling bounds the ALTERNATION family only; A_kill is a maximum over all legal words and the PADDED letters (multiples of q') give words the obstruction does not kill"; and at l.2432-2437 ("+1 at four steps" left as a pattern, padded-family ceiling named not built).
- g6. Wrap gap (l.1542-1547): slot 0 always an opening, opening set closed under k -> -k, "so the largest opening is P - x_1. Hence wrap gap = ... d_0". Runs to completion.
- g7. Scope of the linear-close damage (l.1565-1580): "The missing gap is always the FIRST gap, hence 3-10, hence" padding supplies, hole lists, F and F_j untouched. Runs to completion ("BOUNDED BY AN ARGUMENT, NOT BY LUCK").
- g8. Maximum over a cover (l.1289-1294): "'a maximum over a cover is the period's maximum' is WRONG for WINDOWS - a window STRADDLING a junction was examined by NEITHER run". Stopped at the junction; repaired by direct examination.
- g9. Span-141 words (l.1512-1514): F_2(47) = 134 < 141 "zeroes BY THEOREM every 47->53 kill word containing a 2-block of span 141". Runs to completion.
- g10. Lap-phase bijection for counting (l.1866-1879): "Slot x + jP survives gear q_i iff x avoids the two teeth of PHASE c_i = -jP mod q_i, and P is invertible mod each q_i, so j -> (c_i(j)) is a BIJECTION from the T laps onto all T phase tuples. Hence new machine's gaps = ..."; "this construction is cyclically closed BY BUILD, not by patch." Runs to completion.
- g11. Delta fast path (l.1925-1931): children of one phase-tuple parent "differ only by the removal of two residue classes ... That is O(2n/q) instead of O(n) and should have been ~20x." Stopped at l.1932-1934: "MEASURED ... 1.09x. The saving is eaten by numpy per-call overhead".
- g12. Screen on tuples (l.2079-2084): "A gap m-tuple is realised at machine M only if every gear has a phase avoiding all m+1 exposed offsets; and since |FREE_q(X)| >= q - 2(m+1), for a 4-tuple ONLY GEARS 5 AND 7 can ever fire." Also l.2107-2109: "A screened superset is still a superset". Runs to completion.
- g13. Span cap by definition (l.2246-2248): "A realised 4-tuple is four CONSECUTIVE gaps, so its span is at most F_4(41) BY DEFINITION."
- g14. Kill word as word-legal window (l.2368-2371): "because a realised k-chain kill word IS a word-legal window of J = k-1 gaps, this one run refutes EVERY kill word of span in (203, 260] at every depth J <= 7, with no solver." (Index wording later corrected, R28 l.3283-3295: a window of J gaps carries J-1 interior openings, arity J-1, word of J-2 letters.)
- g15. Span cap scope (l.2397-2400): "'F_2(53) <= 159' IS conditional on the round-26 span cap 200, but 'NO 2-window of machine 53 has span in (159, 200]' is NOT - a span cap conditions claims about spans ABOVE it only."
- g16. Overlap lemma closes arity at 53->59 (l.2413-2416): "a 4-letter word needs both of its 3-letter sub-words realised, and the only realised 3-letter word is the palindrome (20,98,20), whose two overlaps cannot both be it."
- g17. Order-4 closure and the onset (l.2296-2298, 2710-2719): "a machine-37 walk short enough to be pinned by its 4-windows is realised; past ~68 the order-4 closure stops determining it"; "Emissions split by DEPTH ...; depth 0 is realised by C40's lemma, so every refutation needs a walk of >= 5 M-gaps that the order-4 closure admits." Stopped at l.2710 ("THE PARTIAL MECHANISM, and it says what a proof must supply"), l.2720 (Y_5 only "a lower bound on the screened onset"), l.2777-2779 (residual factor 1.37-1.41 unexplained) and l.3306-3309 ("MEASURED, NOT PROVED").
- g18. Depth-0 lemma proof (l.2796-2800): "a realised m-tuple at opening y_0 has m+1 exposed offsets, so at most 2(m+1) < q' residues are forbidden for the new gear's phase A = (u' - y_0) mod q'; P(M) is invertible mod q', so A runs over ALL residues across the q' laps - pick a lap with an admissible A. Then every point survives and the m+1 openings are still CONSECUTIVE (a new opening between them would be an old one)." Stopped at the hypothesis q' > 2(m+1), shown sharp (l.2807-2817: "Every witness is a dense small-gap pattern, which is what saturates the new gear's phase set").
- g19. Arity-3 onsets higher (l.2690-2692): "a shorter pattern is pinned by the same order-4 closure for more span, which is the direction it must go."
- g20. Walk screen (l.2843-2849): every point of the walk is an M-opening "so the whole walk must have an admissible phase at every gear q <= M. Screening the walk is SOUND ..., STRICTLY STRONGER ... and a PREFIX PRUNE (the bad-phase set only grows)."
- g21. Gear cap 26 (l.2867-2870): "s = 2*6^{-1} mod 41 = 14, so kills are >= 14 apart, span <= F_4(41) = 118 allows at most 9 kills, so a walk has at most 13 exposed points and no gear above 26 can saturate."
- g22. Depth cap from a completed arity level (l.2986-2991; rule 34 l.3213-3217): "a word-legal window of J gaps has J-1 INTERIOR OPENINGS, all deleted by one phase of q', i.e. it carries a realised kill chain of ARITY J-1 ... A_kill(53 -> 59) = 4 EXACT with N_5 = 0 (C36) therefore forces J - 1 <= 4". Same argument at 43->47 (l.3105-3112) and 47->53 (l.3434-3436).
- g23. Deletion-ladder cap removes the span condition (l.3016-3026): "F_2(53) <= F(59) = 161 < 200, so the cap excluded nothing". Stopped at machine 59 (g24).
- g24. Completeness of the lap-phase transfer (l.3395-3407): "an address k in [0, P(y)) is determined by (k mod P(23), k mod q_1, ..., k mod q_r), the machine-y openings inside a window of machine-23 openings are exactly the machine-23 openings that no new gear's phase deletes, so every J-window of machine y is exactly one pair (machine-23 window, phase tuple) and conversely." Stopped at l.3413-3414: "AT y = 59 IT IS NOT, because the corresponding bound is F_2(59) <= F(61) and F(61) is not a number this project owns."
- g25. Why the spectrum-plus-depth criterion fails at high A_kill (l.3467-3498): "the criterion's margin at a step is exactly margin(M -> q') = F(M) + q' - F_{A_kill+1}(M) ... each extra unit of A_kill admits one more level of the F ladder, which costs 7-16 units, while the budget only gains q' - q'_prev (4 to 6 at this end of the ladder)." Stopped at l.3494-3496: "it works exactly while the fuel census keeps J_max small, and the fuel census is arithmetic-selected (C10), not monotone."
- g26. One lower period suffices (l.3556-3557): "because the g copies of the lower period realise every deletion phase exactly once."
- g27. All phases in one pass (l.3566-3570): "mapping residues by d^{-1} turns '{r, r+d} for some r' into 'two adjacent values', so one rolling max/min over a length-L window decides all g phases at once".
- g28. D_g = A_kill as identity (l.3605-3608): "both count maximal runs of consecutive M-openings that one phase of g deletes (C10's 'co-deletable k-tuples', whose legality condition 'prefix-sum range <= 1' is exactly 'all in one two-class set')."
- g29. L = 1 row (l.3625-3629): "a run of one deleted opening merges exactly two lower gaps ... It is also why the record cannot be carried at L = 1 anywhere at this end of the ladder: F_2(lower) < F(g) at all three."
- g30. Killer attribution (l.3902-3906): SAT set - "a theorem confines it to g < 2|X|"; "R only gets harder as S grows, so y* = min{y' : R({g <= y'}) infeasible} is found by bisection." Stopped at l.3931-3933: "At m41 the relaxed instances R(empty) did not decide at 10M nodes for 10 of 19 classes".
- g31. Alphabet, not cover, suppresses the run length (l.3839-3848): "the legal letters are a 3-6 value alphabet whose frequencies in the gap histogram are far below 3/g." Stopped at l.3860-3865: "the deficit is not a smooth correction ... the last unit or two of L are decided by the cover half, everything before by the histogram."
- g32. Record as lifted ancestor (l.3948-3952, 3981-3984): "A record is an ordinary window whose gaps were each made one level down by an ordinary merge, sitting at the top on the teeth of the last gear".
- g33. What F(M+q') could be computed from (l.3985-3999): "By the attainment theorem it is max over the realised legal words w (1-4 per machine) of max over the OCCURRENCES of w of (gap before + span + gap after) ... So the record is scan-free precisely when it is carried at depth L >= 3". Stopped at l.3991-3993: "for the short words ... the flank order statistic Phi(w) is exactly what a scan supplies and no enumeration reaches"; and l.3996: "Named, not built".
- g34. Deeper words do not carry the record (l.3037-3038, 3251-3254): "the deeper words, though REALISED, never occur with large enough flanks"; "the envelope follows OCCURRENCE COUNT, not span". Stated as what "the machine does"; no derivation in range.

---

# Document 2: docs/proof-search/section-rerun-plan.md, lines 1-73 (whole file)

Header of the document (l.3): "Manager, round 29 (2026-09-02)."

## a. OBJECTS

- a1. The section (l.3-5): "the NEW section each machine adds (numbers in (p^2, q^2), slots p^2 < 6k+1 < q^2 for the rung p -> q)".
- a2. Gear s's kill list in the section (l.14-16): "K_s(p -> q) = s x { m in (p^2/s, q^2/s) : spf(m) >= s }".
- a3. The band a gear consumes (l.19-22): "gear s walks through the s-rough numbers in order, each section consuming the next band (p^2/s, q^2/s); the top gears consume primes just above q (gear p's band is (p, q^2/p): the primes q, q_2, ...), the bottom gears consume numbers near p^2/5."
- a4. A new twin in section view (l.18-19, 22): "The new twins are the slots k with neither 6k-1 nor 6k+1 in any K_s"; "A new twin is a slot that no gear's current band reaches."
- a5. research/section_mechanism_r29.py (l.25-27): "prints it slot by slot and gear by gear (log research/data/r29/section_mechanism.log, sections 29 -> 31, 47 -> 53, 197 -> 199)."
- a6. The inventory table (l.31-57): each historical check, its whole-window / period object, and its section-view form.
- a7. The order of work, items A-D (l.59-70), and the rule line (l.72-73): "pre-register, print the objects, counts only as sanity checks, refutations labelled."

## b. EXACT LAWS

- b1. l.13-14: "In the section (p^2, q^2) every blocked number is s * m with s its smallest prime factor, a gear <= p, and m in (p^2/s, q^2/s) with no factor below s." Status: section heading says "forced, no computation" (l.11).
- b2. l.18: "for s > q^(2/3) every such m is prime." Status: stated under the same "forced" heading.
- b3. l.19-22: the band statement quoted in a3. Status: stated under the same heading.
- b4. l.38-41: the digits (phase vectors) of the new twins are "measured uniform in 8" (word-tree.md section 8); "the 2n law is a full-odometer statement and does not restrict to an interval". Status: first part measured (cited), second part stated.
- b5. l.49-52: "the real teeth are the only choice for which every kill is a factorisation, so the counterfactual breaks the shared-m structure of K_s". Status: stated.

## c. UNEXPLAINED REGULARITIES

none

## d. OWNER'S WORDS

- d1. l.3-7 (reported by the manager, not a verbatim quotation): "Human's direction: every pattern check is to be run on the NEW section each machine adds (numbers in (p^2, q^2), slots p^2 < 6k+1 < q^2 for the rung p -> q), never on the whole window - the old part was already checked by the smaller machine and is noise - and the finding is to be the MECHANISM that surfaces the twins (which words, which gear interactions), not counts or averages, which are logarithmic and always return the same verdict." Followed through: this document is the inventory and order of work ("Standing rule recorded in memory (section-view-mechanism)", l.9). The table marks word tree and twin paths "done" (l.33-35) and provenance "THE TEMPLATE for the rest" (l.37). Items A, B, C were then run in word-tree.md section 9 (that document's l.450-530; see Document 3 d6). Five families of checks were given "NO section form ... Not rerun" (l.53-57). Item D has no record in this lane's documents.
- d2. l.33-34: per-section trees are recorded as "runs, not the human's object". What happened: the document treats provenance (word-tree.md 8) as the human's object instead (l.35, 37).
- d3. l.61-62: "the human's sort step applied to the new part only." Followed through in word-tree.md 9.1; outcome there (l.470-471 of that document): "the sort step on the new section is the CRT product and nothing finer."

## e. CLOSINGS

- e1. l.53-55: "mirror parity laws, gear cells, DFT of the gap histogram ... NO section form: the mirror maps the section elsewhere in the period, and the histogram is a count. Not rerun." Class (iv) for the histogram / DFT ("is a count"); for the mirror the stated reason is a construction remark (g4), with no refuting instance and no citation.
- e2. l.56-57: "chains, dictionary, record law, increment law, LP certificates ... NO section form: F lives outside the window (word-tree.md 3). Not rerun." Closed by citation to word-tree.md section 3 (there, l.78: "The record never lives in the window (T2', q >= 11): G_W = 28 against F = 145 at m53"). Class (i) by that citation.
- e3. l.36: "sections (7.1-7.3) ... counts only; superseded by 8". Class (iv).
- e4. l.33-34: word tree: "done: per-section trees (7.4) - runs, not the human's object". Fits none of (i)-(v): set aside as not the requested object.
- e5. l.38-41: 2n-gap reordering: "the 2n law is a full-odometer statement and does not restrict to an interval". Closed by a statement, no refuting instance or citation; the sort step itself is carried to item A.
- e6. l.22-23: the section mechanism is named "the sieve of Eratosthenes in section coordinates". Class (iii) wording (outside name); the line is not closed here - items A-C follow.
- e7. l.62-64: item A's expectation written before the run: "Expected: the carries are those of the full odometer restricted to the vectors that land in the interval; look at the listing before deciding whether anything beyond CRT is there." Class (iii) wording ("CRT") as an expectation, not yet a closing.

## f. LOOSE ENDS

- f1. l.69-70: "D. Anything from round 29's openers (docs/proof-search/agents-shared.md) that touches the window is to be rerun on sections before its result is read." No record of D in this lane's documents.

Picked up in word-tree.md section 9 (not counted): A (l.61-64), B (l.65-67), C (l.68).

## g. CONSTRUCTION ARGUMENTS

- g1. l.13-25, the section mechanism: every blocked number in (p^2, q^2) is s * m with s the smallest prime factor, so K_s = s x {m in (p^2/s, q^2/s) : spf(m) >= s}; "Read across sections, gear s walks through the s-rough numbers in order ... A new twin is a slot that no gear's current band reaches." Stopped at l.22-25: "This is the sieve of Eratosthenes in section coordinates; it is stated here because it is the exact object every section-view rerun is about, and because it says where the kills come from: from the primes found at smaller scales, multiplied by the gears."
- g2. l.39-41: "the 2n law is a full-odometer statement and does not restrict to an interval". Stops there; item A is the rerun.
- g3. l.49-52: "the real teeth are the only choice for which every kill is a factorisation, so the counterfactual breaks the shared-m structure of K_s (item C)". Stops there; item C is the rerun.
- g4. l.53-54: "the mirror maps the section elsewhere in the period". Stops at "Not rerun."
- g5. l.56-57: "F lives outside the window (word-tree.md 3)". Stops at "Not rerun."
- g6. l.62-63 (expected, not shown): "the carries are those of the full odometer restricted to the vectors that land in the interval".

---

# Document 3: docs/proof-search/word-tree.md, lines 1-530 (whole file)

Header of the document (l.3-7): "Manager, round 29 (2026-09-02). Human's construction. Pre-registration research/data/r29/word_tree_prereg.md (T1-T5, scorecard appended) ... 667 machines, q <= 4999, window to slot 4,171,667; exact integers, three gates green after two pre-registered statements were refuted and one was mis-normalised".

## a. OBJECTS

- a1. The word tree in the window (l.11-17): "Root: the machine's word restricted to the reduction window (q/6, W], W = (q_next^2 - 2)/6 ... A blocked run [a, b] at level p splits into the runs of the sub-machine m_p inside [a, b] (its n-tuple); those split at the next gear down; the leaves are single kills labelled by their gear. Openings inside the window are exactly the twin prime pairs."
- a2. Death rung (l.12-14): "DEATH RUNG r(k) = the smallest prime p >= 5 dividing 6k-1 or 6k+1".
- a3. G_W, #seal, last (l.31-32): "G_W = largest gap between consecutive openings inside the window, #seal = number of distinct death rungs inside the maximal run, last = the largest".
- a4. The fusion tree of the maximal run, in three zones BOTTOM / MIDDLE / TOP (l.46-62).
- a5. Near-twin (l.64-66): "a slot with death rung p > q/10 has both 6k-1 and 6k+1 free of factors below p, so it is a near-twin (a prime beside a product of two primes >= p, cofactor < 6W/p < 60 q)."
- a6. The path to a twin (l.129-136): "at level p it is the boundary between two runs of the sub-machine m_p, and its path is the pair of flank chains L_p(k), R_p(k) (distance to the nearest opening of m_p on each side), non-decreasing in p"; events = the levels where the flank changes.
- a7. The iid-records model (l.161-163): "draw death rungs independently with the observed frequencies, count strict prefix maxima over the observed flank length".
- a8. The section of a rung (l.205-206): "Section of the rung p -> q: the slots k with p^2 < 6k+1 < q^2. The sections partition the slots from k = 5 on."
- a9. The first sections as words (l.221-227): "(T = twin, number = death rung)", e.g. "5 -> 7 (25, 49) slots 5..7 T 5 T".
- a10. G_S (l.243-244): "largest gap between twins in the section or from an edge to the nearest twin".
- a11. Section-tree shape measures (l.292-295): "depth = number of distinct death rungs in the run; single/depth = fraction of levels that kill exactly one slot; top chain = number of consecutive single-kill levels from the top; top balance = shorter/longer piece at the final merge".
- a12. The tuple side (l.320-323): "a kill joins the piece of length a on its left and b on its right into a + 1 + b (an 'extension' when a or b is 0, a 'join' when both are positive)."
- a13. Provenance of a new twin (l.361-366, 373-374): "take each NEW twin ..., and trace the words it lives in - at level r it is an opening of the sub-machine m_r, sitting at position k mod r of gear r's own word and inside a local word of m_r; going up, that word is absorbed into a larger word whenever a gear kills the opening bounding it"; "Word at level r = (L_r, R_r), the gaps to the nearest openings of m_r; the letter string is m_r on k-8..k+8." With it: interacting gears and framing pair (l.381, 401).
- a14. Odometer order (l.459-460): "The section's twins listed by digit vector (k mod 5, k mod 7, ..., k mod p) in lex order and in reverse lex."
- a15. Kill lists and the stitched blocked word (l.478-491): "K_s(p -> q) = s x { m in (p^2/s, q^2/s) : no prime factor below s }"; "blocked(p -> q) = union over s of s * open_{<s}( (p^2/s, q^2/s) )"; the feeder table.
- a16. The tooth counterfactual on the section and the cofactor model (l.509-511, 522): "Gear s*'s teeth {+-u} moved to {+-v}, every other gear real"; "the cofactor model ln n / ln(n/s*)".

## b. EXACT LAWS

Sections 1-5 (window tree):
- b1. Forced fact (i), l.21-23: "the window word is the twin-prime indicator, so a node 'allows twins' iff it is an opening, and a node 'kills' iff it is a composite with a small factor - there is no third kind of node, and no node kills beyond its own length". Status: "forced before any computation" (l.19).
- b2. Forced fact (ii), l.24-27: "adding a gear never changes a letter inside the old window (the new gear's first in-window kill is at 6k+-1 = q'^2, i.e. the old window's end). So across machines the tree is ONE fixed infinite tree seen through a growing window". Status: forced.
- b3. l.13-14, 17: "inside the window every composite 6k+-1 has such a factor <= q, so the label is always a gear of the machine"; "Openings inside the window are exactly the twin prime pairs." Status: stated in the construction.
- b4. Per-machine table (l.34-44): q, W, #open, G_W, G_W/W, F(M), #seal, last, last/q, G_W/ln^2(6W) at ten machines q = 13..4999. Status: measured, from the log.
- b5. BOTTOM (l.49-53): "Gear 5 kills 40% of the run (146 of 364 at m4999), every kill isolated ... Gear 7 kills 2/7 of what is left (61 of 218). After gears 5 and 7 the sub-runs are still tiny (lengths 1, 2, 4 only)". Status: measured at the drawn machines.
- b6. MIDDLE (l.55-57): "Each gear kills several slots (11: 29, 13: 20, 17: 14, ..., 97: 1 at m4999), Mertens-weighted, and each kill fuses two neighbouring sub-runs." Status: measured.
- b7. TOP (l.59-62): "EVERY gear kills EXACTLY ONE slot in the run (36 of the 37 gears >= 97 at m4999; 22 of 22 gears >= 137 at m997; 9 of 9 gears >= 53 at m199)." Status: measured; exception count 1 of 37 at m4999.
- b8. T4 (l.68-69): "the maximal run contains a slot with death rung > q/2 at 623 of 667 machines (93%)." Status: measured; T4 refuted.
- b9. T2' (l.78): "The record never lives in the window (T2', q >= 11): G_W = 28 against F = 145 at m53". Status: measured gate.
- b10. T3' (l.85-88): "Branch weights are Mertens exactly (T3'): the fraction of window slots whose death rung is <= 7 is 4/7 and <= 13 is 0.7033, to within 0.01 at every q >= 100 ... the corrected form holds at all 667." Status: measured.
- b11. T5 (l.90-91): "the number of sealing gears of the maximal run is 11, 20, 34, 54 at q = 53, 199, 997, 4999". Status: measured; T5 refuted.
- b12. l.116-118: "the uniform-order theorem (A_kill <= 5 dead interior openings per rung): here it is <= 2 for every gear above q/20 in the maximal run, at every machine drawn." Status: measured at the drawn machines; the theorem is cited by name.

Section 6 (twin paths):
- b13. l.133-136: "the LEFT PATH IS THE PREFIX-MAXIMUM STRUCTURE of that sequence: the gears that touch the flank are its running records, and the number of old openings a gear fuses is the number of slots equal to it before the next record. This is exact and needs no computation".
- b14. Table l.142-146: mean flank, events/twin, iid-records, max events, arity max, flank max gear > q/2 at q = 53, 199, 997, 4999.
- b15. U1 (l.148-151): "At m997 the distribution of L_p over the 8,276 twins matches the exact cyclic gap distribution of m_p (period scan) to total variation 0.003-0.009 for p = 5..19, and the means agree to three figures". Status: measured.
- b16. l.156-159: "The immediate neighbour is killed by 5 two-thirds of the time (0.706, 0.668, 0.664, 0.666 at the four machines) ... the residue argument ... predicts exactly 2/3." Status: argument plus measured.
- b17. l.161-166: "the iid-records model ... predicts the mean to 2-6%"; "Mean events 2.0 -> 3.6 from m53 to m4999 while the mean flank goes 6.7 -> 32". Status: measured.
- b18. l.168-173: "Every event is a binary merge, and the median merge DOUBLES the flank. For gears >= 11 the fused count is 1 in 99.4% of events (arity 2 in 0.6%, arity 3 four times in 346,031 events at m4999; the theorem allows 5) ... The median ratio new/old flank is 2.00 at every machine". Status: measured.
- b19. l.173-176: the twin (851801, 851803) bounding the maximal m997 run "reaches its 242-slot flank in five events - gears 5, 19, 37, 137, 877 - with the tuples below [1], [1,1], [3,7], [11,26], [38,202]". Status: exact instance.
- b20. U5 (l.178-180): "left and right flank statistics are identical (TV 0.0001 at m997, 0.0000 at m4999 ...)". Status: measured.
- b21. U4 (l.182-184): "Largest gear on the flank exceeds q/2 for 25%, 20%, 14%, 12% of twins (U4: band [0.25, 0.55] missed by 0.003 at m53; [0.05, 0.20] held at m4999)". Status: measured; "19 of 20 gates green" (l.124).

Section 7 (sections):
- b22. l.213-219: "Every composite below q^2 has a prime factor <= p. So inside the section p -> q the gears 5..p are exact ... and the new gear q does nothing in its own section (its first kill is q^2, the far edge) ... The previous gear p enters only through p*m with m a prime in (p, q^2/p)". Status: "What is forced" (l.211).
- b23. Table l.231-236 by q band (sections, min twins, max G_S/|S|, twins/H-L, gear-p kills = 0, last sealer > p/2).
- b24. S1 (l.238-241): "No dead section (S1): every one of the 667 sections holds a twin; the minimum count rises 2, 6, 10, 21, 51 across the bands, and the minimum is always at a gap-2 rung ..., whose section is the shortest: |S| = (4q - 4)/6 slots." Status: measured, 0 exceptions in 667.
- b25. S2 (l.243-246): "G_S/|S| ... is below 1 everywhere, maximum 0.684 at 29 -> 31 (19 slots, 2 twins, gap 13), then 0.352, 0.221, 0.177, 0.092 by band." Status: measured.
- b26. S3 (l.248-250): "summed over the sections with 1000 <= q <= 5003 the observed/predicted ratio is 1.0028 (band 3%), and 0.98-1.01 in every band". Status: measured.
- b27. S4 (l.252-256): "gear p is the death rung of at most 3 slots in its section, and of none at 77% of sections with q >= 500 ... Refuted as stated, explained by the boundary." Status: measured.
- b28. l.258-260: "Section Mertens: fraction of slots with death rung <= 7 is 0.571-0.577 (4/7 = 0.5714) in every band. Last sealer of the maximal run > p/2 at 88% of sections (S5 held)". Status: measured.
- b29. Section-tree shape (l.297-313): table by band; "Pooled over the 502 sections with q >= 1000, the top five levels are single-kill in 100% of the trees, level 6-8 in 98-99%, level 12 in 91%"; "the top single-kill chain is 46-48% of the depth and the single-kill levels are 58-63% of the depth in every band". Status: measured; "exploratory, not pre-registered" (l.279).
- b30. Tuple side (l.326-357): "60% of all merges are extensions ..., 40% are joins, in every band"; "The median join ratio is exactly 1/2 through the whole middle of the tree, in every band and at every stage up to the 8th tenth"; "149 distinct patterns in 640 sections; the most common, (0.2, 0.3, 0.5), occurs 18 times (2.8%)"; last merges "in ratio about 1:3 (median 0.35-0.44)". Status: measured; "exploratory, not pre-registered" (l.318).

Section 8 (provenance):
- b31. l.391-393: "Gear 31 (resp. 53, 997) appears in no provenance: the section's own gear kills nothing in its section (7.1), so a new twin's provenance ends at gear p." Status: forced (7.1) and observed.
- b32. V1 (l.397-400): "Over the 122,546 new twins with q >= 1000, the residue classes are uniform over the tooth-avoiding classes to total variation 0.0026 (mod 5: 0.331 / 0.335 / 0.334 at k = 0, 2, 3), 0.0033 (mod 35 ...) and 0.0097 (mod 385, 135 classes)." Status: measured.
- b33. V2 (l.401-403): "Joint within TV 0.024 of the product of its marginals; left marginal 5: 0.665, 7: 0.134, 11: 0.045, 13: 0.028, 17: 0.017, right the same to three figures; (5,5) alone 44%." Status: measured.
- b34. V3 (l.404-411): interacting gears per new twin, mean left/right 2.20/2.14 .. 3.69/3.69 against the iid-records model 2.17 .. 3.47. Status: measured.
- b35. V4 (l.413-419): "REFUTED. The largest gear interacting with a new twin exceeds p/2 for 46-48% of new twins at q >= 1000 (pre-registered 5-25% ...). Checked by k-decile at m4999: 0.000 in the lowest two deciles of the window, 0.427 in the top decile (left flank alone 0.243)." Also "the fraction of new twins whose word is final by level 13 is 0.7-2%". Status: measured; "8/10 gates" (l.369).

Section 9 (reruns A, B, C):
- b36. A1 (l.465-470): "the carry-position multiset over the sections q >= 1000 is within TV 0.043 of the iid-uniform model of the open vectors. The one deviation, a deficit of pairs with identical vector mod 5.7.11.13 (9853 against 15031 in the model), is the interval". Status: gate held.
- b37. B1 (l.475-478): "For every gear s <= p the kills in the section are (B1 gate, 666 sections, and the bands of gear s over consecutive sections are contiguous) K_s(p -> q) = s x { m in (p^2/s, q^2/s) : no prime factor below s }." Status: gate, 666 sections.
- b38. l.485: "blocked(p -> q) = union over s of s * open_{<s}( (p^2/s, q^2/s) )". Status: stated as a consequence of B1.
- b39. Feeder table (l.488-491): "gear s consumes the numbers of the section at scale p/sqrt(s) - the feeder table for 991 -> 997 runs from gear 5 eating 795 numbers of the section 443 -> 449 down to the gears near 991 eating a handful of primes each from the sections 31 -> 37 and 37 -> 41, and every section between is a feeder of exactly one or two gears." Status: read from the listing.
- b40. B2 (l.491-496): "Gear p's own kills are p x (the primes q, q_2, ... below q^2/p) (B2 gate) ... (distribution 1: 324, 2: 215, 3: 79, 4: 36, 5: 10, 6: 2 over the 666 sections)"; "the 'at most three' of section 7 is about death rungs ..., and stands." Status: gate; pre-registered "1 to 3" refuted.
- b41. C, the instance (l.511-514): "For 47 -> 53 and s* = 13 the gained slots are k = 375 (2249 = 13 x 173 | 2251), 392 (2351 | 2353 = 13 x 181) and 457 (2741 | 2743 = 13 x 211) - three near-twins whose cofactors 173, 181, 211 are the primes of the section 13 -> 17 - against one to three twins lost per v." Status: exact listing.
- b42. C, pooled (l.518-523): "pooled over the sections q >= 1000, moving gear 13's teeth to any v leaves 3.6-3.8% more survivors than the real teeth, gear 7's 6.4%, and all moved positions agree with each other - the real class is the odd one out. Post hoc, parameter-free: among the slots no gear but s* touches, the tooth class is richer than every other class by 1.160 (s* = 7), 1.202 (13), 1.273 (31), and the cofactor model ln n / ln(n/s*) gives 1.138, 1.190, 1.271." Status: measured; the model is labelled "Post hoc".

## c. UNEXPLAINED REGULARITIES

- c1. Scale-free tree shape (l.307-310): "the top single-kill chain is 46-48% of the depth and the single-kill levels are 58-63% of the depth in every band from q = 5 to q = 5003, while the run length grows 13x." The near-twin mechanism is named for the single-kill top; the constant fractions are not derived.
- c2. Unbalanced top (l.297-302, 312-313, 354-357): top balance 0.36-0.45 by band; "the final merge is not balanced (the last gear joins pieces of ratio about 2:5 on average)"; "the last merges join pieces in ratio about 1:3 (median 0.35-0.44), not halves." No derivation of the ratio.
- c3. Exactly-one-kill at the top (l.59-60; 304-305): "36 of the 37 gears >= 97 at m4999; 22 of 22 gears >= 137 at m997; 9 of 9 gears >= 53 at m199"; "the top five levels are single-kill in 100% of the trees". The reason given is a density estimate (l.64-68), not a derivation.
- c4. Doubling per event (l.165-166, 171-173): "about one event per doubling of the flank"; "The median ratio new/old flank is 2.00 at every machine"; "the absorbed run is at least as long as the flank it joins in 49-55% of events". Section 7.5(c) (l.349-354) attributes the 1/2 join ratio and the doubling to "the 5,7 comb"; the 49-55% is not addressed.
- c5. G_W on the ln^2 scale (l.75): "G_W / ln^2(6W) sits at 0.4-1.3."
- c6. No dead section, 0 of 667 (l.238), with G_S/|S| falling "like ln^2 q / q" (l.246, 270-271). The document says of it: "the ln^2 scale is heuristic" (l.274).
- c7. "<= 2 for every gear above q/20 in the maximal run, at every machine drawn" (l.117-118) against a theorem bound of 5; and "arity 3 four times in 346,031 events at m4999; the theorem allows 5" (l.169-170). No mechanism for the gap between observed and allowed.
- c8. The two sides of a new twin are independent (V2, l.401-403, 430-431): "Joint within TV 0.024 of the product of its marginals". Stated as drawn separately; no mechanism beyond that.
- c9. "every section between is a feeder of exactly one or two gears" (l.491). Stated from the feeder table; no derivation.
- c10. iid-records model residual (l.163-165, 406-411): the model is low by 2-6% everywhere, "the excess growing slowly with q"; a one-line reason is given ("adjacent slots cannot both be killed by 5").
- c11. Tooth-class excess against the cofactor model (l.520-523): measured 1.160 / 1.202 / 1.273 against model 1.138 / 1.190 / 1.271. A mechanism is given (g22); the residual between the two rows is not discussed.

## d. OWNER'S WORDS

All of these are the manager's reports of the human's words, not verbatim quotations, except where the document itself uses quotation marks.

- d1. l.3: "Human's construction." (the word tree inside the window, section 1). Followed through: sections 1-5 (667 machines, three gates). What happened (l.111-118): "(a) The in-window tree is fully determined by the integers' factorisation and is invariant under growth; its statistics are Mertens. Nothing in it needs Opus time. (b) The proof-relevant object is the RECORD gap outside the window ... (c) The single-kill-at-the-top pattern is the in-window face of the uniform-order theorem".
- d2. l.95-100 (attribution implicit: section title "Killers and allowers, answered" and the quoted question): "the question 'which branch kills twins for ever' has the answer 'none can, inside the window, unless G_W reaches W' - which is the condition K1 of killer-spec.md restated." Followed through: answered in section 4 with a counting argument the document labels "the usual sieve heuristic and not a proof" (l.105-106).
- d3. l.122-123: "Human's follow-up: look at the whole path from the root to each twin, not only the root and the leaves." Followed through: section 6 (pre-registration U1-U5, "19 of 20 gates green"). What happened (l.188-200): "There is no branching structure specific to twins"; "Nothing here is proof-relevant beyond confirming that in-window words are generic sieve words. The period-scale record (killer-spec.md, the ladder) remains the object."
- d4. l.204-205: "Human's framing: machine 5 has window 25, machine 7 has window 49; look only at the new section 26..48 that machine 7 adds, and likewise for every machine." Followed through: section 7 (S1-S5, 667 sections, "8 of 9 gates green"), then 7.4 and 7.5. What happened: the first pass "computed aggregates only (twin counts, gaps, and the sealing-gear count of the maximal run)" (l.281-282); verdicts l.264-277 ("Mertens words with Hardy-Littlewood twin counts"; "Nothing here is provable by the machine"); 7.4 and 7.5 "traced runs and merges" and were then said not to be the requested object (l.361).
- d5. l.359-366: "Provenance of the new twins (the object the human asked for; same day)"; "the human's question was the opposite object: take each NEW twin (a twin in the section p -> q, the part of the window that machine q adds), and trace the words it lives in ... The old window is ignored (already checked by the smaller machine)." Followed through: section 8 (130,664 new twins, "8/10 gates"). What happened (l.423-448): "the enabling pattern is the CRT product, nothing finer. This is the same statement as U1 for the window, now restricted to the new part where the human wanted it tested, and it is sharper there"; "(d) The one new thing: the top of a new twin's provenance is a big gear (> p/2) about half the time ... This is the section view earning its keep".
- d6. l.454-455: "Human's direction: rerun the historical checks (the sort step, the matrix delete step) on the new section only and read the objects, not the counts." Followed through: 9.1 (A, odometer order), 9.2 (B, kill lists), 9.3 (C, tooth counterfactual). What happened: A - "the sort step on the new section is the CRT product and nothing finer" (l.470-471); B - l.498-504: "What this says for the mechanism the human asked about: the section p -> q does not contain a new pattern of gear interactions ... No section-specific feature was found in either listing, and the pre-registration said none was expected"; C - the pre-registered expectation "is refuted at the fine level and the refutation is the finding of this rerun" (l.517-518), and the document ends on that finding (l.530).

## e. CLOSINGS

- e1. T4 (l.68-69): "T4 was refuted: the maximal run contains a slot with death rung > q/2 at 623 of 667 machines (93%)." Class (i).
- e2. T3 as pre-registered (l.86-88): "my pre-registered statement normalised by blocked slots instead of all slots and was refuted at 259 machines; the corrected form holds at all 667". Class (i).
- e3. T5, bounded depth (l.90-93): "Depth grows (T5 refuted): ... 11, 20, 34, 54 ... There is no bounded-depth structure; depth is a count of distinct small factors in a stretch of ~ln^2 integers." Class (i) for the refutation; the replacing sentence is class (iv) ("is a count").
- e4. The in-window gap (l.74-76): "G_W is log-scale, the window is q^2-scale ... The in-window maximal gap is the maximal twin-prime gap below q_next^2, nothing else." Class (iii).
- e5. Killers inside the window (l.97-107): "the answer 'none can, inside the window, unless G_W reaches W' - which is the condition K1 of killer-spec.md restated ... The counting is the usual sieve heuristic and not a proof". Class (iii) ("the usual sieve heuristic"; restatement of K1), with class (iv) for the counting.
- e6. The in-window tree (l.111-112): "its statistics are Mertens. Nothing in it needs Opus time." Class (iii) (outside name "Mertens"), resting on class (iv) statistics.
- e7. The window as the place of the record (l.113-115): "The tree says the window gap will never be the record for any machine with q >= 11." Class (i) by T2' (l.78: "G_W = 28 against F = 145 at m53").
- e8. Twins seen from below (l.151-154): "A twin's residues modulo the small gears are CRT-independent of its survival at the large ones, so its low-level flank is an unbiased sample of the generic word. Nothing about a twin is visible from below." Class (iii) ("CRT-independent"), on a total-variation statistic (U1).
- e9. Twin paths (l.191-193, 199-200): "There is no branching structure specific to twins"; "Nothing here is proof-relevant beyond confirming that in-window words are generic sieve words. The period-scale record ... remains the object." Class (iii) ("generic sieve words").
- e10. U4 at m53 (l.124-125, 182-183): "missed its pre-registered band by 0.003 on 85 twins". Class (i).
- e11. S4 (l.252-256): "My pre-registered band [0.35, 0.70] counted p^2 as a candidate ... Refuted as stated, explained by the boundary." Class (i).
- e12. Sections (l.264-267): "Sections differ from one another only by scale, and at every scale they are Mertens words with Hardy-Littlewood twin counts." Class (iii) (outside names), on class (iv) counts.
- e13. Sections and proof (l.273-277): "Nothing here is provable by the machine: twin gaps are unbounded in principle and the ln^2 scale is heuristic." Class (iii) (no refuting instance; "heuristic").
- e14. Section trees (l.313-316): "Nothing new for a proof: it confirms that the run structure inside a section is the generic Mertens tree at that run length, with no section-specific feature from the gear p that owns the section". Class (iii).
- e15. Tuple trees (l.345-347): "The tuple trees are all different objects: no top 3-tuple pattern reaches 3% of sections, so nothing repeats from section to section at the tuple level - only the statistics of the merges are universal." Class (i) on its own data ("149 distinct patterns in 640 sections; the most common ... occurs 18 times (2.8%)", l.342-343).
- e16. V4 and the "final by level 13" guess (l.413-419): "V4 - REFUTED ... 46-48% of new twins at q >= 1000 (pre-registered 5-25% ...)"; "Also refuted: the fraction of new twins whose word is final by level 13 is 0.7-2%, not 5-25% (a guess without derivation)." Class (i).
- e17. Enabling combination of gear interactions (l.423-427): "There is no preferred combination, no gear whose position in its own word makes a new twin more or less likely: the enabling pattern is the CRT product, nothing finer." Class (iii) ("the CRT product"), resting on V1's total-variation figures (class (iv) evidence).
- e18. Provenance depth and "for the proof" (l.433-435, 444-446): "Provenance depth is ln ln-slow"; "the provenance is the twin's residue vector plus the records of its flank rungs; the first is uniform by CRT and the second is a Mertens records process." Class (iii).
- e19. Sort step on the section (l.467-471): "it is the model that is naive, not a twin preference. Verdict as pre-registered: the sort step on the new section is the CRT product and nothing finer. The 2n-gap law needs the whole product set and has no section content." Class (iii) ("the CRT product"); the gate behind it is a total-variation figure (0.043).
- e20. Pre-registered "1 to 3" kills of gear p (l.492-496): "was wrong (distribution 1: 324, 2: 215, 3: 79, 4: 36, 5: 10, 6: 2 over the 666 sections) ... Refutation recorded." Class (i).
- e21. A new pattern of gear interactions in the section (l.498-504): "the section p -> q does not contain a new pattern of gear interactions. Its word is the divisibility lattice s * m, i.e. the sieve of Eratosthenes in section coordinates ... Both sides of the question ... reduce to CRT and to the smaller machines' open words. No section-specific feature was found in either listing, and the pre-registration said none was expected." Class (iii).
- e22. "the section cannot tell the real teeth from moved ones (CRT makes every class the same size)" (l.516-520): "That is refuted at the fine level and the refutation is the finding of this rerun: ... moving gear 13's teeth to any v leaves 3.6-3.8% more survivors than the real teeth, gear 7's 6.4%". Class (i). (This is a label-based expectation, "CRT makes every class the same size", refuted by the repo's own data.)

## f. LOOSE ENDS

- f1. l.516-530: the tooth-counterfactual finding ("the real teeth are not a generic choice of classes, they are the classes with the small cofactors, and that shows on the new section directly, as a listing of which near-twins each gear owns"). The document ends here; no next step is written.
- f2. l.436-443: "(d) The one new thing: the top of a new twin's provenance is a big gear (> p/2) about half the time ... the new twins are the ones framed by the newest gears, and the old window is not representative of them." Nothing later in the document takes this further.
- f3. l.487-491: "Read as provenance across sections" - the feeder table and "every section between is a feeder of exactly one or two gears". Reported once; not followed.
- f4. l.116-118: "(c) The single-kill-at-the-top pattern is the in-window face of the uniform-order theorem (A_kill <= 5 dead interior openings per rung): here it is <= 2". Stated; not followed.
- f5. l.279, 318: sections 7.4 and 7.5 are "exploratory, not pre-registered"; no later pre-registered pass on the tree shape or the tuple merges is recorded (the scale-free fractions of c1, the 1:3 top of c2).
- f6. l.446-448: "Killing twins for ever would need a rung from which no tooth-avoiding vector lands in the section ... the kill would have to remove every class at once, not a pattern." Stated as the proof-side reading; not followed.

## g. CONSTRUCTION ARGUMENTS

- g1. l.12-14: "inside the window every composite 6k+-1 has such a factor <= q, so the label is always a gear of the machine." Runs to completion.
- g2. l.21-23 (fact (i)): "there is no third kind of node, and no node kills beyond its own length". Runs to completion.
- g3. l.24-27 (fact (ii)): "adding a gear never changes a letter inside the old window (the new gear's first in-window kill is at 6k+-1 = q'^2, i.e. the old window's end). So across machines the tree is ONE fixed infinite tree seen through a growing window; gear p's branch is its comb of kills at the odd multiples 5p, 7p, 11p, ... of p that are not already dead." Runs to completion.
- g4. l.49-50: gear 5's kills are isolated because "the teeth +-1 mod 5 are never adjacent".
- g5. l.64-70, why the top is single-kill: "a slot with death rung p > q/10 has both 6k-1 and 6k+1 free of factors below p, so it is a near-twin ... Such slots have density ~ (twin density) x (ln q / ln p)^2 - (twin density), a few per mille of slots at q ~ 5000 - so a run of length ~400 holds about two of them, and each big gear can own at most one." Stopped at l.69-70: "The big gears are needed, but each contributes one letter; the run's LENGTH is made by the small gears." (The step from the first sentence onward is a density estimate.)
- g6. l.97-107, why no branch kills twins for ever inside the window: "a window-sized run would need every one of its ~W slots sealed, the small gears seal a Mertens fraction ~ 1 - c/ln^2 q of them, and the remaining c W/ln^2 q near-twin slots would each need their own big gear (one kill per gear at the top), against ~q/ln q big gears each of which kills ~q/ln^2 q slots spread over the whole window and not concentrated in one run." Stopped at l.105-107: "The counting is the usual sieve heuristic and not a proof; what the tree adds is the shape of the obstruction - single-kill top, comb bottom - and the certainty (fact (ii)) that no future rung can rewrite it."
- g7. l.129-136: "A twin is an opening at every level, so it is never inside a run: at level p it is the boundary between two runs ... So the LEFT PATH IS THE PREFIX-MAXIMUM STRUCTURE of that sequence ... This is exact and needs no computation". Runs to completion as a description; what follows is "what it looks like in bulk".
- g8. l.151-154: "A twin's residues modulo the small gears are CRT-independent of its survival at the large ones, so its low-level flank is an unbiased sample of the generic word." Stopped at "Nothing about a twin is visible from below."
- g9. l.157-159: "a twin sits at k = 0, 2 or 3 mod 5, and two of those three put a tooth next door" so the neighbour is killed by 5 with probability "exactly 2/3". Runs to completion.
- g10. l.163-165: "adjacent slots cannot both be killed by 5, which makes the true sequence slightly more varied than iid". Offered as the reason for the model's 2-6% shortfall; not carried further.
- g11. l.196-198: "a twin's gap grows at rung q' by (one dead opening + one neighbouring run), and only when q' is a new prefix maximum of its flank." Stopped at l.199-200: "Nothing here is proof-relevant beyond confirming that in-window words are generic sieve words."
- g12. l.213-219: "Every composite below q^2 has a prime factor <= p. So inside the section p -> q the gears 5..p are exact ... and the new gear q does nothing in its own section (its first kill is q^2, the far edge). In this numbering the section attributed to machine q is the last stretch where the PREVIOUS machine is still telling the truth, just before it starts lying at q^2. The previous gear p enters only through p*m with m a prime in (p, q^2/p)". Runs to completion.
- g13. l.268-274: "A dead section p -> q would be a twin-free stretch of 2q(q - p) integers ending at q^2, i.e. a twin gap >= 4 sqrt(x) at x = q^2 for a gap-2 rung ... Killing twins for ever means every section dead from some rung on, and the section framing shows the first obstacle is already a sqrt(x)-size twin gap." Stopped at l.273-274: "Nothing here is provable by the machine: twin gaps are unbounded in principle and the ln^2 scale is heuristic."
- g14. l.274-277: "survivor in the window = a twin in at least one section of the window, and the sections are independent samples of the same Mertens process at growing scale." Stops there.
- g15. l.349-357: "This is the 5,7 comb: after gears 5 and 7 the pieces have lengths 1, 2, 4 only (section 2), and the middle gears join them in the pairs (1,2), (1,1), (1,4), (2,4), ... so the typical join is 'a piece plus one of half its length'"; "The run is sealed when a near-twin slot (one single-kill gear) closes the gap between a large piece and a piece a third its size". Stops there.
- g16. l.392-393: "the section's own gear kills nothing in its section (7.1), so a new twin's provenance ends at gear p." Runs to completion.
- g17. l.416-418, 436-441: "The section IS the top of the window, so the provenance of a new twin is framed by a gear above p/2 about half the time"; "because a new twin lives at numbers ~ p^2 where slots with no factor below p/2 in either number - near-twins - have density of the same order as twins, so each flank of ~ ln^2 p slots holds about one. The window average (11.7%) was dominated by the low part of the window where such slots cannot exist (a number below (p/2)^2 with no factor <= p/2 is prime)." Stops at l.441-443.
- g18. l.444-448: "Killing twins for ever would need a rung from which no tooth-avoiding vector lands in the section, and (a) says the vectors that land are the generic ones with no preference - the kill would have to remove every class at once, not a pattern." Stops there (end of section 8).
- g19. l.460-470: in lex order "the k-differences between lex-consecutive twins are +-35, +-70, +-55, ... - multiples of the moduli below the carry, as CRT dictates, and otherwise arbitrary; in reverse lex the carry is at the top gear for almost every pair (k mod p runs through only a few cycles in a section)"; the deficit "is the interval: two such twins must be a multiple of 5005 slots apart, and a section is only ~ p(q - p)/3 slots long". Stopped at l.470-471: "the sort step on the new section is the CRT product and nothing finer. The 2n-gap law needs the whole product set and has no section content."
- g20. l.475-487: "The set on the right is the OPEN WORD of the sub-machine with gears below s, read at the numbers (p^2/s, q^2/s) - not in slots but in numbers, since m need not be +-1 mod 6. So the new section's blocked word is stitched from the open words of every smaller machine, each scaled by its next gear ... and a new twin is a slot that no such scaled open word reaches on either side." Stopped at l.498-504: "Its word is the divisibility lattice s * m, i.e. the sieve of Eratosthenes in section coordinates ... reduce to CRT and to the smaller machines' open words."
- g21. l.509-511: "on the section the counterfactual machine loses the real twins in the class +-v and gains the slots that only gear s* touched (composites s* x m beside a prime) outside +-v." Runs to completion as the set-up of 9.3.
- g22. l.523-530: "The mechanism: a number s* x m in the tooth class is clean iff its cofactor m, smaller by the factor s*, is prime - likelier than for a full-size number - so the real teeth of every gear sit exactly on the residue class where the relaxed machine's survivors are densest, and the real machine removes more of them than any counterfactual teeth would, in every section, by the factor ln n / ln(n/s*)." Stopped at the last line of the document (l.527-530): "This is the section-view face of the period result (the real machine a low-F outlier under moved teeth): the real teeth are not a generic choice of classes, they are the classes with the small cofactors".

LANE 40 COMPLETE
