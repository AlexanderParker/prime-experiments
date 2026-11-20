# Lane 23 reader report (review 2026-11-14)

## Files and line ranges read

| # | file | lines listed | lines read |
|---|---|---|---|
| 1 | research/proof/valve_existence.md | 1-539 | 1-539 |
| 2 | research/proof/valves_reconcile.md | 1-75 | 1-75 |
| 3 | research/proof/valves_review.md | 1-852 | 1-852 |
| 4 | research/proof/valves_scratch.md | 1-369 | 1-369 |
| 5 | research/proof/walk_network.md | 1-132 | 1-132 |
| 6 | research/proof/walk_parts.md | 1-262 | 1-262 |
| 7 | research/proof/walk_path.md | 1-592 | 1-592 |
| 8 | research/proof/walk_transforms.md | 1-571 | 1-571 |

Coverage statement: every line of every file in the lane 23 list was read, in the order listed, with the Read tool in consecutive chunks (3,392 lines in 8 documents). Nothing in the list was left unread. No file outside the list was opened other than the list itself (research/proof/review_2026-11-14/lists/lane_23.txt). No scripts, data, web search or outside literature were used.

Conventions used below: "L123" = source line 123 of the document in that section. Items are numbered per letter per document. Text in double quotes is copied from the document. "Not picked up" under (f) means not picked up inside the files of this lane; files outside the lane were not read.

---

## 1. research/proof/valve_existence.md (lines 1-539 read, whole file)

Header: "Existence in the valve (R4.c.iii, prover, 2026-09-07)" (L1). Laws numbered V6 onward (L15).

### a. OBJECTS

1. ENGINE: "primes <= q, period q#, its open residues mod q# = the columns with both members coprime to q#" (L17-18).
2. VALVES: "the engine acting inside the manifold's open set" (L18-19).
3. CHARGE: "s x P (air s q-smooth, fuel P = 1 or a prime above Q)" (L19).
4. FAMILY (s, s'): "charges at distance 2" (L19-20).
5. PURE CHARGE: "family (1, 1) = the twins" (L20).
6. IMPRINT: "the residues mod q# a family occupies" (L20).
7. ONSET / TURN: "a family fires at turn max(s, s'), turn m = (mQ, (m + 1)Q]" (L21).
8. EMBER: "a q-smooth number above Q" (L21-22).
9. PORT: "the class mod 6 fixed by the air" (L22).
10. MANIFOLD: "primes in (q, Q], on [1, Q^2] a number is open iff no prime factor in (q, Q]" (L22-23).
11. EXHAUST: "primes above Q" (L23).
12. Column k and machine: "Column k = (6k - 1, 6k + 1); machine {5..y}" (L23-24).
13. W(y): "the window of {5..y} in columns, (y/6, (y'^2 - 1)/6) with y' the next prime" (L24); in Setup "W(y) = (y'^2 - 1)/6 the window's top column" (L163).
14. F(y): "the record of {5..y} (max-gap convention: the longest gap between consecutive openings over the full period, so the longest blocked run has F - 1 columns)" (L24-26); "any F consecutive columns hold an opening" (L164).
15. S(y): "F(y)/W(y) the record's share" (L26).
16. The zone and the sliver: zone (Q, Q^2] = union of the turns m = 1..Q - 1 (L32); "the sliver (Q^2, Q'^2)" (L37, L188).
17. tau(y): "(blocked run of the window of {5..y} ending at the window's top, in columns) / W(y)" (L71-72).
18. K_m(Q), klo, khi, c_m(Q): "Turn m of Q is the integers (mQ, (m + 1)Q]; its columns are K_m(Q) = [klo, khi] with klo = ceil((mQ + 2)/6), khi = floor(((m + 1)Q + 1)/6), c_m(Q) = khi - klo + 1 columns (c_m = Q/6 up to one)" (L160-161).
19. y_m(Q): "the largest prime <= sqrt((m + 1)Q + 2), the effective machine of the slice by theorem (E)" (L162).
20. The certified ladder: "F(5..59) = 2, 5, 7, 11, 18, 25, 34, 43, 58, 88, 91, 103, 118, 145, 161 (ladder_closure.md)" (L164-165).
21. EV(Q): "existence in the valve at Q ... 'some turn m holds a pure charge' = 'a twin in (Q, Q^2]'" (L181).
22. TS(y_m; Q, m): "the machine {5..y_m} has an opening in K_m(Q)', the top-slice statement at rung y_m" (L182-183).
23. WS(Q): "the window statement WS(Q) of the engine {5..Q}" (L186).
24. SF_m(Q), the share form: "F(y_m(Q)) <= c_m(Q)" (L202).
25. PF_m(Q), the position form: "no blocked run of {5..y_m(Q)} covers K_m(Q); equivalently ... the blocked run of {5..y_m} ending at column khi has fewer than c_m(Q) columns" (L209-211).
26. The frontier law at rung y with constant c: "every blocked run of {5..y} of length L >= d_0 (the initial run excluded) starting at a column x with 6x - 1 > y has x >= cL" (L232-234).
27. The mirror: "The map n -> -n - 2 on residues mod q# sends the pair (n, n + 2) to (-n - 2, -n), the same pair reversed, and so sends the imprint of the family (s, s') to the imprint of (s', s)" (L344-345).
28. The spoke class: "exactly one fixed class, the spoke class -1 (mod q#)" (L348; L84).
29. F_odd(q): "the most consecutive odd numbers no two adjacent of which are both coprime to q#" (L374); earlier "the most consecutive odd numbers with no pair (n, n + 2) both coprime to q#" (L91-92).
30. The manifold's run ceiling: "q' - 1 consecutive open odd numbers (q' consecutive odd numbers contain a multiple of q')" (L93-94, L371-373).
31. The counterfactual fuel F: "F = {n > Q : gcd(n, q#) = 1, n = 1 (mod 3)} (turn_ledger.md V2)" (L337-338; L108).
32. The one-tooth free-phase manifold adversary: "each manifold prime p removes one class c_p, chosen greedily to cover the pure-imprint pairs in turns 1..60" (L339-340).
33. The charge-unit walk: "the walk from a twin to the next twin in charge units is 1 + (burnt charges between)" (L407-408; L104).
34. The geometric scale: "log(P_m)/(-log(1 - P_m/T_m)) (the expected largest of P_m geometric gaps with the turn's pure share per charge)" (L416-418).
35. Q_m: "turn m is never empty from Q_m on" (L302).
36. The reach R(q, Q): "dead_branches_reopened_3.md's (c)(ii) and is the root at rung Q in the exhaust's coordinate" (L434-435).
37. Phase zero: "the manifold's strike at every prime p in (q, Q] is the class 0, i.e. the fuel's complement is exactly the numbers with a prime factor in (q, Q], i.e. the fuel is the primes above Q" (L454-456).

### b. EXACT LAWS

1. E-P1 tiling: "the intervals (mQ, (m + 1)Q], m = 1..Q - 1, tile (Q, Q^2]" (L179); status "HELD (arithmetic; 0 exceptions)" (L132).
2. V6, the descent for every turn: "PROVED, 0 exceptions" (L169). "For Q >= 3 and 1 <= m <= Q - 1, the twins with lower member in (mQ, (m + 1)Q] are exactly the openings of the machine {5..y_m(Q)} in the columns K_m(Q), and K_m(Q) lies inside the window of y_m" (L169-171). Checked as sets: "60 turns at (5, 10^4) ... 0 mismatches" and "every (m, Q) with m = 1, 2 and Q = 3..10^4 (19,998 cells, 0 mismatches ...; the cell Q = 2, m = 1 differs by the twin (3, 5), which is no column)" (L175-178).
3. EV(Q) as a disjunction: EV(Q) "is exactly the disjunction over m = 1..Q - 1 of TS(y_m; Q, m)" (L181-183); "EV(Q) implies the window statement WS(Q)"; "WS(Q) does not imply EV(Q) at a single Q" (L186-189); "No window statement WS(y) at a single rung y implies EV(Q)" (L190); "for all Q, EV(Q) iff for all y, WS(y) iff twins are infinite (kernel-equivalent root)" (L196-197). Status: stated as following "in one line each" (L183-184).
4. V7, the weakest engine statement, two forms: "PROVED as identities" (L200). Share form "F(y_m(Q)) <= c_m(Q)" implies TS (L202-203); "c_m/W(y_m) <= 1/(m + 1) with equality only when (m + 1)Q + 2 = y_m'^2 - 1" (L204); "PF_m(Q) iff TS(y_m; Q, m) iff turn m nonempty" (L211); "SF_m implies PF_m" (L214).
5. Share-form range, measured exactly on the certified range (share_free.py): "over Q = 3..1859 the least share-certified turn is m = 1 at 1,852 values of Q and m = 2 at three (Q = 5, 26, 29 ...), and at Q = 24 and Q = 25 NO turn is share-certified" (L215-217).
6. "SF_m can hold only for m + 1 < 1/0.28 = 3.6", from "F(y_m)/(y_m^2/6) is 0.28-0.61 on the ladder" (L206-208). Status: derived from ladder values.
7. Frontier constants on record: "c = 1.25 proved from the ladder for every run whose top member is below 61^2, i.e. y <= 59, the L-by-L form; c = 3.25 measured on the full periods m7..m29 with 0 exceptions, c = 3 in the prefix [1, W] at 211 rungs to 19,997 with 8,375 cells and realised floor 4.625" (L234-237).
8. Top-run bound from the frontier: "a run ending at the top column W has x = W - L + 1 >= cL, so L <= (W + 1)/(c + 1)" (L237-238). Status: derived.
9. Top-run share, measured (top_run.py, table 2, 2,254 rungs): "tau(y) = L_top/W has maximum 0.0833 at y = 29 (13 columns of 156: the twin gap (881, 883) -> (1019, 1021) under 31^2)" (L240-242); table L246-253; "tau < 10^-3 at every rung above 1,123", "tau < 1/(m + 1) for all m <= 362 above rung 300" (L134).
10. V8, the frontier's certified turns: "PROVED with its hypothesis" (L255). "Let y be a prime rung at which the frontier law holds with constant c for runs of length >= c_m(Q) starting above column (y + 1)/6. Then for every Q and m with y_m(Q) = y and c x c_m(Q) > klo_m(Q), turn m of Q is nonempty" (L255-257); "the frontier with constant c certifies exactly the turns m < c" (L261-262).
11. Certified by the proved constant (certify.py per-rung table L273-289): "turn 1 of every Q in [30, 1859] is nonempty (and of Q = 12..23, 28); turn 2 on the upper part of every rung's range ...; turn 3 only at rungs 5, 7, 11, 13, 23, 53 ... (24 values of Q in all); turn 4 at Q = 9 only. No certified turn is empty (0 of 2,944 certificates against the sieve ...)" (L291-295). "with c = 1.25 the condition 1.25 c_1(Q) > klo_1(Q) holds for every Q >= 54 (9,977 of the 9,999 Q <= 10^4; the 22 misses are the one-column wobble at Q <= 53)" (L264-265). "a rung certifies its whole turn-2 range iff F(y) <= y^2/18 - 1" (L293).
12. Turn scan (Q <= 10^5, m <= 100), measured exact: "turn m is never empty from Q_m on with Q_1..Q_5 = 6, 10, 26, 28, 135, and Q_m = 116, 114, 93, 160, 142, 197, 149, 269, 409, 624 at m = 6, 8, 10, 15, 20, 30, 40, 50, 60, 100 (the largest Q with an empty turn among m <= 100 is 623)" (L302-304).
13. Measured constants' reach: "c = 3 ... certifies turns 1, 2 for every Q with 3Q + 2 < 20011^2, Q <= 1.3 x 10^8; c = 3.25 (the period constant) turns 1-3 to Q <= 10^8; c = 4.625 (the prefix's realised floor) turns 1-4 to Q <= 8.0 x 10^7 ... 0 wrong certificates at c <= 4.625 for Q >= 28; the WRONG entries at c = 4.625, Q = 5..25, are all below rung 23 where the frontier was not measured" (L305-309).
14. V9, the tight instance is the last empty turn: "FACT, exact" (L312). "The frontier's minimum ratio 4.625 = 111/24 is the run of m23 at columns 111..134 ..., i.e. the twin gap (659, 661) -> (809, 811)"; "P_5 = 0 there and P_5 = 1 at Q = 131 and 135" (L312-316). "The period constant 3.25 = 13/4 is likewise the twin gap (71, 73) -> (101, 103) (columns 13..16 of m7, the run that does not move as gears are added)" (L318-320).
15. Mirror fixed class: "exactly one fixed class, the spoke class -1 (mod q#), verified at q = 5, 7, 11 (classes 29, 209, 2309)" (L346-348); proof at L84-86 and L346-348. Scorecard "HELD" (L136).
16. Mirror on the real set, measured: inventory mirror-closed "122 of 123 ... at (5, 10^4), 108 of 115 at (5, 10^3), 226 of 228 at (7, 10^4), 316 of 318 at (11, 10^4), the exceptions being sparse families at their onset edge" (L350-352); counts "146,774 / 146,889 / 146,444 twins (mirror pair 11, 17 off by 115 against sqrt(440,107) = 663 ...)", "the 15 classes mod 210 hold 29,065..29,504", "the 135 classes mod 2310 hold 26..47 with mirror pairs off by at most 11" (L353-357).
17. Manifold metric laws cited as "all kernel-proved" (top_machine_lean.md): "no gap of 4 between consecutive open pairs (L4); the longest run of consecutive open pairs at step 1 is q' - 3 (L10, attained); the longest step-2 chain of open pairs is q' - 2 (L10, attained), i.e. at most q' - 1 consecutive open odd numbers ...; the chain law (L12) on one gear's consecutive strikes" (L369-373).
18. V10, the pigeonhole: "fails at every q, by exactly one at q = 5, and the failure is realised; EXACT" (L378). Table L380-387: F_odd = 6, 15, 21, 33, 54, 75; ceilings 6, 10, 12, 16, 18, 22; margins 1, 6, 10, 18, 37, 54. q#-window maxima "11, 38, 298 at q = 5, 7, 11 (Q = 10^4) against the burnt odd residues q#/2 - prod (p - 2) = 12, 90, 1,020" (L391-393).
19. The ember bound on the walk in turns 1 and 2: "the walk is at most 1 + 2 E_m (V1 / the ember law): measured maxima 2, 2 at (5, 10^4) and 3, 4 at (7, 10^4), 3, 4 at (11, 10^4)" (L408-410). Status: cited law V1.
20. V11, the walk is a geometric tail: "MEASURED, no exception to the tail law" (L412). Per-turn maximum at (5, 10^4): "2, 2, 10, 18, 21, 21, 30, 35, 53 at m = 1, 2, 3, 5, 9, 15, 30, 45, 60"; "overall maximum 59 (turn 43), 75 at q = 7 (turn 22), 81 at q = 11 (turn 22)"; "the measured maximum is 0.74-1.86 of the scale at every turn listed and every q" (L413-419).
21. The adversary's reach, measured (greedy, a lower bound): at Q = 10^4 "empties every turn m <= 60 with 776 of 1,226 gears (q = 5; 775 of 1,225 at q = 7), 774 of them at nonzero phase"; at (5, 10^3) "with all 165 gears used, 19 of the 6,000 pure-imprint pairs in 60 turns survive and the first survivor 1199 is in turn 1"; at (7, 10^3) "it empties turns 1..8 and the first survivor is 9809 in turn 9" (L428-432).
22. V12, classification of the adversaries: "EXACT at (5, 10^4), (7, 10^4)" (L439); table L441-450. "the only invariant that the real charge set has and both adversaries lack is phase zero" (L453-454).
23. Status line for the tree: "V6 PROVED ...; V7 PROVED (identity; ROOT-marker for both forms ...); V8 PROVED with its hypothesis (...; FACT to Q = 1859 proved, to 8 x 10^7 measured); V9 FACT ...; V10 EXACT ...; V11 MEASURED ...; V12 EXACT ... Node R4.c.iii: FACT with ROOT marks; no CANDIDATE" (L500-504).

### c. UNEXPLAINED REGULARITIES

1. The frontier constants hold with 0 exceptions (c = 3.25 on full periods m7..m29; c = 3 in 8,375 prefix cells to rung 19,997; realised floor 4.625) (L234-237). A mechanism is asserted, "they stay the constants of every larger machine because new gears lengthen runs already present rather than create earlier ones (position_frontier.md, section 1)" (L320-322), and then listed as unproved: "whether 'new gears lengthen, never precede' can be proved for the prefix's runs of length >= d_0 is the next child" (L509-510).
2. "turn m is never empty from Q_m on" for every m <= 100 at Q <= 10^5, with "the largest Q with an empty turn among m <= 100 is 623" (L302-304). Mechanism is given only for turns 1-4 through the measured frontier constant; none for m >= 5.
3. The top-run share: "tau < 10^-3 at every rung above 1,123" and "tau < 1/(m + 1) for all m <= 362 above rung 300" (L134; table L246-253, the last column rising to 112,422). Filed as "measurement with no structural content" (L533).
4. F_odd(q) = 6, 15, 21, 33, 54, 75 against F = 2, 5, 7, 11, 18, 25, described as "about 3 F(q)" (L92-93) and "grows like 3 F(q)" (L397-398). No derivation of the relation is given.
5. The walk's per-turn maximum is "0.74-1.86 of the scale at every turn listed and every q" (L418-419). The geometric model is the comparison; the document files it as "measurement with no structural content" (L533-534).
6. Mirror-pair class counts agree "to square-root accuracy" (L353), and "the fixed class 29 holds the fewest, by 0.3 %" (L355); "on the real set it is the poorest class at q = 5 and 7 (146,444 of a mean 146,702; 330 of a mean 347), within one sigma" (L524-525). No mechanism given for the fixed class being poorest at both q.
7. "F(y_m)/(y_m^2/6) is 0.28-0.61 on the ladder" (L206); the per-rung column F/(y^2/6) at L273-289 runs 0.480, 0.612, 0.347, ... 0.278. No mechanism given.
8. The adversary "is thinner than the primes and still empties every turn": real fuel 48,632 members in 60 turns with 1,226 gears, adversary 34,638 with 776 gears (L462-464). Recorded "for the record, and it is a count" (L460-461).

### d. OWNER'S WORDS

1. "we don't have to see position, just knowing there exists any position would be proof" (L4-5). Followed through: this branch (R4.c.iii) was spawned from it (L3). Outcome, scorecard O1: "AGREED and made exact: the disjunction over turns is the window statement at rung Q less the sliver (Q^2, Q'^2)" (L140).
2. "the position doesn't have to be inside the window, which is the engine; it can be in the valve." (L5-6). Followed through. Outcome, scorecard O2: "HELD in the form predicted: the freedom is a choice of rung, and the statement needed there is the top-slice form; measured worth in the share form: three integers (Q = 5, 26, 29 rescued by turn 2), and Q = 24, 25 certified by no turn at all while twins sit in (Q, 2Q]" (L141).
3. Owner's prediction O3 (as paraphrased in the document "from the brief"): "the frontier sees length at the top of the window and certifies turns from position facts" (L122-123). Followed through (section "The frontier's certified turns", L230-333). Outcome: "HELD and better than I predicted: turns 1-4 by the prefix floor 4.625 ...; turn 1 proved to Q <= 1859; the run that sets the constant IS the last empty turn 5 (Q = 132..134)" (L142); "the existence in the valve for those Q then follows from the position of runs, not from a count (the owner's O3, held)" (L325-326).
4. Owner's prediction O4 (paraphrased): "an invariant of the charge set may force a member on the pure imprint" (L124-125). Followed through (section "Invariants of the charge set", L335-464: mirror, pigeonhole, walk, counterfactual test). Outcome: "REFUTED as predicted: phase zero is the only property the real charge set has that both adversaries lack, and its existence consequence is the root" (L143); "O4 refuted as predicted" (L464).
5. "Vocabulary (the owner's, canonical)" (L17): the vocabulary list L17-26 is attributed to the owner and used throughout.

### e. CLOSINGS

1. The position form for all Q. Closed with: "That is the root in the descent's coordinate: ROOT." (L224-225); "which is the turn statement renamed: ROOT" (L473). Class (iii), closed by a label; no refuting instance.
2. The share form as a universal route. Class (i): "false at Q = 24 and 25 (every turn's F(y_m) exceeds c_m(Q)) while twins (29, 31), (41, 43) lie in (Q, 2Q]" (L515-516). Also carries a label: "a length law whose proof is face A / face E: ROOT" (L226) and "face A (count) for the share form" (L497), which is class (iii)/(iv).
3. The clean share reading S(y_m) < 1/(m + 1) as a sufficient condition. Class (i): "rung 53, turn 3: S = 0.250 = 1/4 but F = 145 > c_3(Q) = 117..144 for Q = 702..868" (L518-519).
4. Turn 5 from any frontier constant. Class (i): "refuted by Q = 132, 133, 134 (the frontier's own tight instance)" (L520); "P_5 = 0 there" (L316).
5. The frontier at every rung with c >= 1. Closed with: "on the prefix the frontier IS that twin-Bertrand statement ... so 'the frontier holds at every rung with c >= 1' is the root (face E, every local formulation over-asks): ROOT" (L329-331); "twin-Bertrand on the prefix: ROOT beyond the measured range" (L484). Class (iii).
6. The proved certification for all Q. Closed with: "would need the record law F(y) <= y^2/13.5 at every rung ..., which is the ladder formulation of the root" (L331-333). Class (iii).
7. "existence in the valve for every Q": "is the root, and the branch's deliverable is which finite pieces of it the engine's certified facts reach" (L197-198). Class (iii).
8. The mirror as an existence tool. Class (i): "Under F every pure class holds 0 ... Under the adversary every pure class holds 0 and the family set IS mirror-closed" (L358-361); "the fixed class -1 (mod q#) holds 0 charges under F and under the adversary" (L523). Also class (iv) wording: "a symmetry of the counts (a count, face A). Nothing on existence: FACT." (L365).
9. The pigeonhole from the manifold's metric laws. Class (ii) and (i): proved impossible from the kernel-proved ceiling against F_odd ("the ceiling forbids the premise for every fuel, real or not", L401-402) and realised, "the runs of 6 that hold no twin (2 and 4 of them) are the realised failure" (L390-391); "needs 13 charge pairs per 30, the maximum is 11" (L522). Verdict: "FACT (a metric fact about the two parts' scales), not a route." (L402-403).
10. A cap on the walk. Class (i): "the per-turn maximum tracks the geometric scale (ratio 0.74-1.86 at every turn), and the manifold's laws cap runs of charges, not of burnt charges" (L526-528); "FACT: the walk over the valves inherits no cap from any part" (L424).
11. Phase zero as the surviving invariant. Closed with: "'the minimal zero-phase fuel has a member on the pure imprint in every zone' is the conjecture" (L459-460); pre-registered as "leaving phase zero as the only separating property, whose consequence for existence is the root" (L58-59) and "whose consequence is the count" (L126). Class (iii).
12. Owner's O4 (an invariant of the charge set). "REFUTED as predicted" (L143). The instance given is the adversary: "776 of 1,226 gears used, 774 at nonzero phase, P_m = 0 for m <= 60" (L139). Class (i) for the three candidates tested, class (iii) for phase zero (item 11).
13. Balance. Closed as a count: "every invariant the real fuel has that the counterfactual F lacks is either a count (balance) or is also possessed by the one-tooth free-phase adversary" (L56-58); table column "count" (L443). Class (iv).
14. The wasted-strikes fact (real fuel 48,632 members vs adversary 34,638). "One more separating fact, for the record, and it is a count" (L460-461). Class (iv).
15. The proved turn-1 certification to Q <= 1859. "a range where the twins are known by hand, so the proved certification is structural ... not new information about the primes" (L297-299). No refuting instance; closed by that description, nearest class (iii).
16. The top-run share table, the walk's tail, the adversary's reach at Q = 10^3, 10^4: sorted as "measurement with no structural content" (L533-534). No refuting instance and no further reason; nearest class (v).
17. "root question in disguise (the position form for all Q; the frontier at every rung with c >= 1; the minimal zero-phase fuel's pure charge)" (L534-535). Class (iii) (same three lines as items 1, 5, 11, sorted together here).
18. E-P3's clause "max tau below 0.05". Class (i): "refuted by rung 29 (0.0833, the twin gap 883 -> 1019 under 961)" (L529).
19. What the valve does not buy: "any statement weaker than the localised window statement at some rung, any turn beyond the fourth from position facts, any invariant of the charge set, or a change of face: the wall at the valves remains face A (count) for the share form and face E (the local statement over-asks) for the position form" (L494-498). Class (iii)/(iv) (wall-face labels).

### f. LOOSE ENDS

1. "whether 'new gears lengthen, never precede' can be proved for the prefix's runs of length >= d_0 is the next child (it would prove turns 1-4 for all Q; it is also, by (R), a statement about twin gaps, so it is marked ROOT-adjacent until the mechanism is separated from the count)" (L509-511). Restated as "genuinely open on the part alone ... 'a new gear never creates a blocked run of length >= d_0 starting before the runs already there': an engine statement about its own construction, testable rung by rung by listing the runs a new gear creates and where; a proof would give turns 1-4 for every Q by V8" (L535-539). Not picked up in this document.
2. "an exact cover certificate for turn 1 at (5, 10^3) (100 pure-imprint pairs against 165 one-class gears) would be a small ILP and was not run" (L432-434).
3. The reach R(q, Q): "Greedy gives a lower bound on the reach only" (L432); "recorded here because it is the first measurement of it" (L435). No exact value.
4. V10 table: the columns "longest run measured" and "runs of that length holding no twin" are blank at q = 13, 17, 19, and Q = 10^3 is "-" at q = 11 (L384-387).
5. "the WRONG entries at c = 4.625, Q = 5..25, are all below rung 23 where the frontier was not measured" (L308-309).
6. The frontier constant "the one object this branch leaves that is neither a count nor a period-scale construction" (L504-505); "That is a statement about how the engine BUILDS its low runs, not about the primes, and it is what the measured c = 4.625 rests on" (L507-509). Same thread as item 1, recorded separately because the document names it as the object left.

### g. CONSTRUCTION ARGUMENTS

1. Each turn is the top slice of a smaller machine's window: "a column of the slice has both members prime iff no prime <= sqrt(6k + 1) divides either; theorem (E) ... says blocked under all of {5..Q} iff blocked under {5..floor(sqrt(6k + 1))} for 6k - 1 > Q" (L172-174). Carried to a proof (V6). It then stops as a route at L196-198: "for all Q, EV(Q) iff for all y, WS(y) iff twins are infinite ... So 'existence in the valve for every Q' is the root".
2. An empty turn forces a long run that starts too early: "if the turn were empty, K_m(Q) would by V6 be blocked under {5..y}, so a maximal blocked run of length L >= c_m(Q) starts at some x <= klo ... the frontier gives x >= cL >= c c_m(Q) > klo, a contradiction" (L257-260). Stops at its hypothesis, L327-331: "It does not give existence for all Q ... 'the frontier holds at every rung with c >= 1' is the root (face E, every local formulation over-asks): ROOT."
3. "new gears lengthen runs already present rather than create earlier ones" (L321-322); "stays the position-length floor of every larger machine because new gears never create a run earlier than the runs already there" (L506-507). Stops at L509-511: "whether ... can be proved for the prefix's runs of length >= d_0 is the next child ... marked ROOT-adjacent until the mechanism is separated from the count."
4. A law about where runs start becomes a length bound at the top: "a run ending at the top column W has x = W - L + 1 >= cL, so L <= (W + 1)/(c + 1): the run ending at the window's top is at most 1/(c + 1) of the window" (L237-238). Used in V8; stops with item 2.
5. The share form cannot reach past the third rung: "Since F(y_m)/(y_m^2/6) is 0.28-0.61 on the ladder and c_m(Q) = Q/6 ~ y_m^2/(6(m + 1)), SF_m can hold only for m + 1 < 1/0.28 = 3.6" (L206-208). Stops at L225-226: "a length law whose proof is face A / face E: ROOT."
6. The manifold cannot hold a long run of open odd numbers: "at most q' - 1 consecutive open odd numbers (q' consecutive odd numbers contain a multiple of q')" (L372-373).
7. The pigeonhole: "A run of F_odd + 1 consecutive open odd numbers (odd charges) would contain an adjacent pair both coprime to q#, both manifold-open and above Q, hence a twin" (L374-376). Stops at L397-403: "the engine's twin-free odd run grows like 3 F(q) ... while the manifold's ceiling is set by its smallest gear q' alone and grows like q; the two cross at q = 5 and only there, by one ... FACT ..., not a route."
8. The mirror must fix a class: "|R(1, 1)| = prod (p - 2) is odd, so some class is fixed, and 2r = -2 (mod q#) has the solutions -1 and q#/2 - 1 of which only -1 is odd" (L346-348). Stops at L363-365: "the mirror is a symmetry of the IMPRINT (residues), and its consequences for the charge SET are a closure of the inventory (a set property, shared with the adversary) and a symmetry of the counts (a count, face A). Nothing on existence: FACT."
9. Mirror closure does not need phase zero: "the adversary's strikes are one class per gear, and the mirror of a one-class strike is a one-class strike, so closure of the inventory does not need the strikes to be at phase zero" (L361-363). Ends there (used to close item 8).
10. F is not mirror-closed by construction: "the mirror sends f = 1 (mod 3) to -f - 2 = 0 (mod 3), so the mirror of F's imprint is disjoint from F" (L359-360).
11. The walk in turns 1 and 2: "In turns 1 and 2 the only burnt charges are ember charges, so the walk is at most 1 + 2 E_m"; "From turn 3 the (1, 3) / (3, 1) valves open and the walk has no cap" (L408-410). Stops at L410.
12. The manifold's laws cap the wrong side: "The manifold's record laws bound runs of consecutive OPEN numbers (charges), not runs of burnt charges: they cap how many charges can sit together (q' - 2 at step 2), which is the wrong side of the walk" (L419-421). Stops at L424: "FACT: the walk over the valves inherits no cap from any part."
13. The real fuel is the minimal zero-phase fuel: "the pure charge is monotone in the fuel, dropping gears enlarges the fuel, so the real fuel is the minimal zero-phase fuel" (L458-459). Stops at L459-460: "'the minimal zero-phase fuel has a member on the pure imprint in every zone' is the conjecture."
14. "the phase-zero sieve wastes strikes (two gears' teeth coincide on the multiples of their product)" (L461-462). Stops at L460-461: "it is a count".

---

## 2. research/proof/valves_reconcile.md (lines 1-75 read, whole file)

Header: "The valves: reconciling the scratch lane and the review lane (2026-09-07)" (L1).

### a. OBJECTS

1. The scratch lane and the review lane: "a scratch lane built the valves from the definitions alone (`valves_scratch.md`; no access to the wall, the tree or the refiled facts) while a review lane sorted every recorded interaction fact into interface objects and put predictions on record (`valves_review.md`)" (L3-6).
2. The reconcile rule: "found by both = solid; scratch-only = new; review-only = suspect until reproduced in the charge picture; disagreements = predictions on record and a separating test" (L6-8).
3. IMPRINT (valve timing): "a family occupies exactly the residues mod q# with n = 0 (p divides s), n = -2 (p divides s'), n not in {0, -2} (other p <= q); size prod over odd p <= q not dividing ss' of (p - 2)" (L14).
4. EMBER: "a q-smooth number above Q" (L16).
5. PORT: "a family's class mod 6 is fixed by its air: column port iff gcd(ss', 6) = 1, port 3 iff 3 divides s, port 1 iff 3 divides s', even iff 2 divides s" (L21-22).
6. TURN and ONSET: "turn m = (mQ, (m + 1)Q]"; "a family (s, s') has no member before turn max(s, s')" (L25-26).
7. INVENTORY: "(s, s') exists iff q-smooth, gcd dividing 2, same parity, and 4 divides exactly one of an even pair" (L31-32).
8. YIELD: "N(s, s') equals the imprint's local density integrated, (1/phi(b)) C(s, s') integral dP / (log P log((sP + 2)/s'))" (L36-37).
9. SPOKE: "the columns of mQ are always engine-open when q# divides Q (mQ +- 1 coprime to q#)" (L41).
10. The first pure charge t_1 and p_1: "t_1 >= p_1 is the only exact relation" (L46).
11. Review-only engine-coordinate objects: "The corridor mod 35 (= the opening set of {5, 7}); the island witness and K(d) ...; the four cells and the level of distribution ...; the zero-interaction region (a property of every split); theorem (E)'s exception set as the inner boundary (the engine's doubly occupied placements); the twisted copies as back pressure in the cofactor coordinate" (L51-56).
12. A valve, as assembled in the verdict: "every family is a valve with an imprint ..., an onset ..., a port ..., and a yield" (L62-64).
13. The turn ledger (proposed): "Per turn m, the total charges T_m, the burnt charges B_m as the sum of the open valves' yields, and the pure charge P_m = T_m - B_m" (L72-73).

### b. EXACT LAWS

1. Imprint: "0 exceptions in 45,358 families and 3,486,234 column charges; CRT proof"; status "PROOF, both coordinates" (L14).
2. The pure charge's independence of q: "the count identity charges = sum of N(s, s'), engine-and-manifold-open = N(1, 1) = the twins as sets, 9 of 9 runs; 440,107 at Q = 10^4"; review side "spot-checked 8,134 twins at q = 5 and 7, 831 families unchanged"; status "EXACT" (L15).
3. Ember / the record is a twin gap: "every burnt charge in turns 1 and 2 has an ember member ...; 0 exceptions, proof by the air cap plus parity"; status "PROOF (turns 1-2), ROOT beyond" (L16).
4. The red flag: "no manifold metric law survives into the valves' open set"; status "consistent" (L17).
5. PORT: "0 exceptions in 23,969,812 pairs; one-line proof" (L22-23).
6. TURN and ONSET: "the air of any fuelled member in turn m is at most m; turns 1 and 2 carry no fuelled family but (1, 1). 0 exceptions; proof n = sP > sQ" (L26-27). Measured part: "every family with max(s, s') <= 25 fires exactly at its turn (Q = 10^4: 25 of 25 at q = 5, 24 at q = 7, 21 at q = 11), and the families present in turn m are exactly the admissible pairs with max <= m for m = 1..12 at all three q" (L27-30).
7. INVENTORY: "Realised is a subset of admissible with 0 exceptions (9 runs); every admissible pair with max(s, s') <= 1,500 realised at q = 5, Q = 10^4. Proof: local solvability of s'P' - sP = 2 in units" (L32-34).
8. YIELD: "within 2% over 310 families at q = 11, Q = 10^4 (mean ratio 0.9986). Measured only" (L37-38).
9. SPOKE: "twin at 11 / 37 / 248 / 2,097 / 10,303 spokes at 5# .. 17#" (L42). Status: stated with the one-line reason "(mQ +- 1 coprime to q#)" (L41); counts measured.
10. Neighbour facts (measured): "the nearest burnt charge to a twin is at distance 2 for 37% of twins and those are always the families (3a, 1) / (1, 3a')" (L43-44).
11. First pure charge: "t_1 >= p_1 is the only exact relation; P(t_1 = p_1) falls 0.138 to 0.093 from Q = 10^4 to 10^7, tracking 2 C_2 / log Q; correlation with p_1 - Q is 0.04 to 0.08" (L46-47).

### c. UNEXPLAINED REGULARITIES

1. Onset exact as measured: "every family with max(s, s') <= 25 fires exactly at its turn" and "the families present in turn m are exactly the admissible pairs with max <= m for m = 1..12 at all three q" (L27-30). The verdict says the onset is "proved as a bound and exact as measured" (L63); the exactness has no proof here.
2. Realisation of the inventory: "every admissible pair with max(s, s') <= 1,500 realised at q = 5, Q = 10^4" (L33). Only "realised is a subset of admissible" is proved (L32-34).
3. Yield "within 2% over 310 families ... (mean ratio 0.9986). Measured only" (L37-38).
4. The distance-2 neighbours of twins "are always the families (3a, 1) / (1, 3a')" (L44). No mechanism given in this document.
5. "the burnt count between consecutive twins is not a function of the gap (its mean is linear in the gap with a density rising by turn)" (L44-45).
6. "P(t_1 = p_1) falls 0.138 to 0.093 from Q = 10^4 to 10^7, tracking 2 C_2 / log Q" (L46-47).

### d. OWNER'S WORDS

1. "The owner's hybrid first step" (L3): a scratch lane from the definitions alone plus a review lane sorting recorded facts, then reconciled by the rule at L6-8 (paraphrased by the document, not a direct quote). Followed through: both lanes ran (valves_scratch.md, valves_review.md) and this document is the reconciliation. Outcome: four objects "found by both", seven scratch-only items, six review-only items kept "PARTIAL" (L10-57).

### e. CLOSINGS

1. The record beyond turn 2: status "PROOF (turns 1-2), ROOT beyond" (L16). Class (iii).
2. The pure charge in a given turn: "Nothing exact yet says the pure charge has a member in a given turn; that is the root, and it now has a shape: ... which is the conjecture with the window cut to two turns" (L66-70). Class (iii).
3. YIELD: "Measured only. Prior art, named by the lane at the end: the local factors of Hardy-Littlewood / Bateman-Horn for the pair (P, (sP + 2)/s'); family (4, 2) is the Sophie Germain primes" (L38-40). Class (iii), outside name.
4. The scratch lane's "nearest burnt charge never at distance 4": "is the manifold's forbidden gap read on charges, a manifold statement, not a valves one" (L17). Reassigned to another part by a label; nearest class (iii).
5. The review-only objects: "Each is an engine-coordinate object; the scratch lane, working on the raw line, did not meet them. They stay PARTIAL with the review's translation attached." (L56-57). For K(d): "quantifies over phase vectors no integer realises and does not translate into families" (L52). No refuting instance; parked under the rule "suspect until reproduced" (L7); nearest class (v) with the stated reason that the scratch lane did not meet them.
6. The first pure charge: "t_1 >= p_1 is the only exact relation" (L46). The remaining statistics are given as measurements with no continuation; nearest class (v).

### f. LOOSE ENDS

1. "Next: the turn ledger. Per turn m, the total charges T_m, the burnt charges B_m as the sum of the open valves' yields, and the pure charge P_m = T_m - B_m; whether an exact relation between T_m and B_m (both counts over the same primes above Q) forces P_m > 0, and where the counting face of the wall reappears in it." (L72-75). Picked up outside this lane: valve_existence.md (document 1) L10 lists "turn_ledger.md (V1, V2)" as a source. The ledger itself was not read.
2. The review-only objects are "suspect until reproduced in the charge picture" (L49); no reproduction is reported in this document.
3. The rule names "disagreements = predictions on record and a separating test" (L7-8); the document has no disagreements section and reports no separating test.
4. Onset exactness and inventory realisation are measured, not proved (L27-30, L33); no next step named.
5. YIELD is "Measured only" (L38); no next step named.

### g. CONSTRUCTION ARGUMENTS

1. Imprint: "in columns every burning gear pins the family to one tooth; ... CRT proof" (L14). Carried to proof; no stop line.
2. Port: "a family's class mod 6 is fixed by its air" (L21), "one-line proof" (L23). Carried to proof.
3. Onset: "a family (s, s') has no member before turn max(s, s') ... proof n = sP > sQ" (L25-27); "THE VALVES OPEN IN ORDER OF THEIR AIR." (L30). Carried to proof as a bound; exactness stops at "exact as measured" (L63).
4. Ember: "every burnt charge in turns 1 and 2 has an ember member ...; so the manifold's record in the first two turns is a twin gap unless an ember with a prime neighbour splits it; ... proof by the air cap plus parity" (L16). Stops at L16: "PROOF (turns 1-2), ROOT beyond".
5. Inventory: "(s, s') exists iff q-smooth, gcd dividing 2, same parity, and 4 divides exactly one of an even pair ... Proof: local solvability of s'P' - sP = 2 in units" (L31-34). Proved in the direction realised-implies-admissible.
6. Spoke: "the columns of mQ are always engine-open when q# divides Q (mQ +- 1 coprime to q#)" (L41). Ends with spoke-twin counts (L42).
7. The pure charge as a valve: "The pure charge is the one valve with no air: it has no onset, it is in every turn, and its count is the same for every engine." Stops at the next sentence, L66-67: "Nothing exact yet says the pure charge has a member in a given turn; that is the root".

---

## 3. research/proof/valves_review.md (lines 1-852 read, whole file)

Header: "The valves, reviewed from the record (review lane of the R4.c hybrid, 2026-09-07)" (L1). The document says of itself: "No new computation beyond five small spot checks ... Nothing here is a new claim; every fact is cited to its file and its number" (L6-8). Laws below are therefore cited laws with the status this document attaches to them.

### a. OBJECTS

1. Vocabulary: "ENGINE, MANIFOLD with its smooth zone `[1, Q]` and quiet zone `(Q, Q^2]`, VALVES, EXHAUST; charge `s x P`, air `s`, fuel `P`, the pure charge `(1, 1)`, back pressure = the manifold's strikes, valve timing = the placement residue law, knocking" (L9-12).
2. Status words: "KERNEL, PROOF, EXACT (with count), MEASURED (with count), ROOT (the conjecture in disguise), REFUTED, PARTIAL" (L12-13).
3. The split parameter Q: "the cut `Q` that separates manifold from exhaust", measured at three values: "`Q = q` (the manifold empty)", "`Q = Z = isqrt(6P + 1)`, the square root of the engine's period", "`Q = 10^5, 3 x 10^5` with `q = 5..13`" (L22-37).
4. The two coordinates and the fold: "The two coordinates are related by the fold `k = (n + 1)/6` on `n = 5 (mod 6)`, and the fold is not a definition of the valves but their first act" (L39-40).
5. I1, the conjugacy: "(a) The manifold's L19 ...: on residues modulo a wheel `W` whose gears leave 6 invertible ..., `n -> 6^{-1}(n + 1) (mod W)` carries the manifold's open-pair set exactly onto the same gears' opening set in the column coordinate ... (b) The literal fold `k = (n + 1)/6` on the integers `n = 5 (mod 6)`, which is the map the valves use" (L51-57).
6. The first valve: "The column coordinate is the manifold's open set after valves 2 and 3 have fired" (L91-92).
7. I2, the anchoring valves and the corridor: "The engine's four smallest gears 2, 3, 5, 7 acting on the manifold's open set. In columns this is the corridor `E_35 = {0, 2, 3, 5, 7, 10, 12, 17, 18, 23, 25, 28, 30, 32, 33}`"; "On the raw line ... three classes mod 30 (`{11, 17, 29}`) and fifteen mod 210" (L113-118).
8. I3, the family decomposition and the pure charge: "In the quiet zone every open pair carries the label `(s, s')` of the smooth parts of its members, `gcd(s, s') | 2`; ... Each family is one valve; the engine strikes the air `s` or `s'` of every family but `(1, 1)`; the pure charge is the twin primes above `Q`" (L166-170).
9. The walk in the zone: "`nextadm(x) = min(least q-smooth >= x, min_s s x nextprime(max(Q, ceil(x/s))))`, the mex over residues replaced by a minimum over smooth scalings of the next-prime function" (L196-198).
10. I4, home strikes and echoes: "On `(C, C^2]` above a cut `C`, a strike by a gear `p > C` on `n` is a HOME STRIKE (`n = p`) or an ECHO of a gear at or below the cut (`n` has a prime factor `<= C`)" (L228-230).
11. Home column and doubly occupied placement: "a manifold gear is placed at its home column `h(g) = round(g/6)`" (L245); "at every tier a doubly occupied placement is a twin of that tier's own range" (L261-262).
12. I5, the twisted copies: "A manifold gear `g` strikes an engine-open column iff, writing the struck member as `g m`, the cofactor `m` is `q`-rough and the partner `g m -+ 2` is `q`-rough; in the `m` coordinate that is the opening set of a twisted engine with teeth `{0, -+2 g^{-1}}` at every engine gear" (L285-288). In charge words "back pressure: the manifold's strikes on the engine's open set" (L315-316).
13. I6, theorem (E) and its exception set: "For every column with `6k - 1 > q`, `k` is blocked under `{5..q}` iff it is blocked under `{5..floor(sqrt(6k + 1))}` ... The exception set is exactly the twin gear pairs striking their own home columns, all below `(q + 1)/6`" (L334-337).
14. d_0 and the initial run: "`d_0` is the column of the first twin above the top gear" (L347); "the initial run `[1, d_0 - 1]` is a chain of effective-machine bricks fused at junctions by the engine's twin gear pairs" (L349-350).
15. I7, the placement residue law (valve timing): "As `r` runs over the residues mod `6h` coprime to 6 and nonzero mod `h`, the home column `k = (r -+ 1)/6 mod h` takes each of the `h - 2` non-tooth classes of engine gear `h` exactly twice and each of its two tooth classes exactly once" (L382-384). In charge words "valve timing is the law of the engine striking the PARTNER of a placed prime" (L402-403).
16. I8, the island witness and K(d): "some island offset `i = 5, 10, 12, 17 (mod 35)` in `[1, d)`, `d = 2 u_q`, is an opening of `{5..q}` past the column of `q^2`"; "`K(d)` is the fewest gears above 7, each at one phase of its choosing with its two classes at the fixed separation `2 x 6^{-1}`, that strike every island of `[1, d)`" (L424-429).
17. I9, the four cells: "Every column classified by (engine state, manifold state)" (L465); translated into zones at L480-484.
18. I10, the zero-interaction region: "A proper strike of a manifold gear on an engine-open column has member `g m` with `m` `q`-rough and `m > 1`, hence the member is at least `q'^2 > q^2`" (L510-511); "a property of every split, not of the window" (L522).
19. The translation categories: "'Transfers' means the statement is about residues or counts and is the same on the raw line; 'scales' means it is metric on the valves' domain and carries over at scale 6; 'does not translate' means it is about an object the raw line does not contain" (L546-548).
20. The tooth-counterfactual family: "moving a tooth to `+-v` makes a machine that removes two arbitrary classes" (L617-618).
21. The knock (M74): "The real teeth glue at 2.4x the matched family" (L656).
22. The loaded regime and the free regime: "5h's growing order is a property of the LOADED regime (small gears present)" against "The manifold's own interaction order in the free regime is two" (L729-732); the core "`{g <= F_top + 1}`" (L734).
23. The wall's faces in valve words: face A "the pure charge's count" (L666); face C "the engine's real teeth are typical among the tooth-counterfactual family" (L692-693); face D "rare among all phase vectors is not never for real `q`" (L693-694); face O "the least order of gear interaction whose joint maximum falls below the window" (L720); face B "position cannot see length" (L749); face E "every local formulation over-asks" (L753).

### b. EXACT LAWS (as cited, with the status given here)

I1:
1. L19 conjugacy: "KERNEL `conjugacy`, `exists_column`, `conjugacy_census`"; "0 mismatches in 12 wheels, 2.2 million residues" (L52-56); "KERNEL for the map; PROOF for the transfer principle" (L62).
2. M3 / B.1: "`d_g = 3^{-1} (mod g)` ... is the manifold's separation 2 seen through the fold: `2 x 6^{-1} = 3^{-1}`. EXACT 1,200 of 1,200 cells ...; PROOF, one line" (L63-65).
3. d5 L59 anchoring dichotomy: "a gear folds the line iff `g - t_g = 1`, i.e. `g = 3` ... or `g = 2` ...; no other gear folds. PROOF + EXACT, 23 wheels" (L67-68).
4. d5 L56 rescaling law: "`F(G + {2, 3}) = 6 F_col(G) + 5`, `F(G + {2}) = 2 F_2(G) + 1`, `F(G + {3}) = 3 F_3(G) + 2`. PROOF (mechanism) + EXACT, 30 of 30 wheels" (L70-71).
5. d1 L20 / d2 L34: "no fold in the manifold: its open pairs are equidistributed mod 2, 3, 6 to within 2 in every class; ... no manifold anchor ... PROOF + EXACT" (L74-75).
6. Manifold metric laws: "run ceiling is `q' - 3` (d1 L10, KERNEL)" (L98); "dominoes ... d1 L15 `prod(g - 4)`", "step-2 chains ... ceiling `q' - 2`", "forbidden gap 4 (d1 L4)" (L105-106).

I2:
7. `E_35` "is exactly the opening set of the sub-engine `{5, 7}` in columns", spot-checked (L115-116).
8. M24 corridor: "Partly KERNEL (`Corridor.exposed_iff_mem`, `forbidden_pairs_count`, `prime_adjacent_run_le`, `TierA.*`)" (L121-124).
9. M41 gear-5 lock: "PROOF, five cases; exhaustive to `L = 2000`; 1.7 million window stretches"; M42 slot rule: "EXACT, eight full periods" (L125-127).
10. M49: "931 of 1,225 pair classes mod 35 admissible. EXACT, 8.8 million openings" (L128-129).
11. M66 corridor resonance: "MEASURED" (L130-131).
12. C21 reachability landscape: "`|Bar(g)| = (g + 1 - chi_g(2) - chi_g(-2))/4`; the doubling law. PROOF + EXACT" (L132-135).
13. C26 anchor rigidity: "miss fair share by fewer than 30 in every window to `Q = 5000` ... PROOF + EXACT, 400,000 gear-rows" (L136-138).
14. M14 alignment law: "openings are isolated points and dominoes, `prod(q - 4)` dominoes. PROOF" (L139-140).
15. Family classes of P mod 30: spot check at q = 5, Q = 1000 for six families, "exactly the predicted sets" (L144-147).

I3:
16. d6 L60 family decomposition: "PROOF" (L166).
17. d6 L57 zone rule: "PROOF, 45 machines, 0 exceptions; KERNEL `quiet_zone`"; L58 two edges: "PROOF, 45 of 45"; L59 stratification: "PROOF, 0 violations in 5.4 million pairs" (L173-176).
18. d6 L61: "the exact count and the `q`-independence of every family: PROOF + EXACT, 13 machines, 0 mismatches" (L177-178); census "27,411,455 at `Q = 10^5` and 203,707,420 at `Q = 3 x 10^5` for every engine `q = 5, 7, 11, 13` ... EXACT" (L179-181).
19. W103: "the manifold's quiet-zone record at `Q` is the largest gap between consecutive twin primes in its low strata, shortened only where a `q`-smooth number with a prime neighbour lands inside the gap; identical across the four engines at 14 of 19 values of `Q`. MEASURED, mechanism stated. ROOT for its size" (L184-187).
20. The air pair splitting a record: "the twin gap 1,452 after 850,349 is split to `151 + 1,301` for `q = 7` by the pair `(850500, 850502)` ... EXACT" (L188-191).
21. d6 L63 prime-gap floor: "PROOF, 48 machines; truth 3.2 to 24 times the floor"; L64 U-profile: "MEASURED" ("the bottom wins 28 of 48"); L65: "ROOT" (L192-195).
22. d6 L62 the walk in the zone: "PROOF + EXACT, 11,489,920 positions and 600,000 pair walks, 0 mismatches" (L196-198).
23. The mirror, d1 L7: "KERNEL, no hypothesis" (L199); census near-equality "313,608 against 312,952 for `(3,1)/(1,3)` at `Q = 10^4`" (L200-202).
24. C27 structured-families identity: "PROOF + EXACT" (L219-220).

I4:
25. X5 exhaust cap: "KERNEL (`exhaust_home_or_echo`, `open_iff_twin`, `wheels_open_iff_twin`, unconditional for `2 <= q` ...)"; X15: "PROOF, 7,357,725 strikes, 0 exceptions"; X17: "exactly two home strikes (57,344 incidences, 2.000 per open pair): MEASURED"; X18: "MEASURED ... and PROOF by L58"; X19: "MEASURED" (L234-241).
26. C1 the route "KERNEL"; C16 the layer law "KERNEL" (L242-243).
27. W9: "EXACT, 2,338 placements"; W10: "doubly occupied placements number the twin pairs in `(q, Z]`, and 'for every `q` there is one' is equivalent to the conjecture. PROOF"; C10: "EXACT, 15,549 checks"; C3: "twins = both-open + home-only, exact over 38,889,216 columns" (L245-250).

I5:
28. C6: "EXACT, 4,676 copies, 17,035,903 cofactors, 0 mismatches" (L292-293).
29. C7 level of distribution 1: "`|X_g - 2N/g| < 2 x 3^m` at 2,338 cells, pairs at 19,956 with `gh < P`, triples the same; the true growth `2^m`. EXACT, 0 exceptions" (L294-295).
30. C14 switching identity "`E = 2D + Q` ...: EXACT, five machines; an identity, not an inequality"; C15: "EXACT"; C8 survivor curve: "1.0000 at `s >= 4.27`, minimum 0.8603 at `s = 2.09`; it is the classical `f_2`. EXACT" (L297-301).
31. C25: "one curve in `t = ln g / ln Q'` (fair share below `t = 0.55`, 1.87 as `t -> 1`), white residual over 105,919 gear-rows ... EXACT" (L302-304).
32. C19: "at most three per rung ... MEASURED, 666 rungs" (L305-306).

I6:
33. Theorem (E): "PROOF, one line"; exception set "7 of 7 count matches at `q = 23..997`" (L335-337); M7: "KERNEL (`Gear.R_eq_zero_of_below_sq`, `Layer.slot_cap`)" (L340-341).
34. M53 position-length frontier: "`R_min(L) = 1` for `L < d_0`, `R_min(L) >= 3.25 L` for `L >= d_0`, 0 exceptions in 113 period cells and 8,375 window cells; `c = 1.25` unconditional from the ladder. PROOF + EXACT" (L342-344).
35. C28: "from `q = 1427` the longest blocked run of `[1, W]` is the initial run from column 1 (2,038 of 2,038 rungs), so the window statement is exactly `d_0 <= W` ... PROOF + EXACT"; C30: "`(d_0 - 1)/(q/6)` in `[0.97, 1.35]`, median 1.005, over 2,254 rungs. EXACT" (L345-348).
36. Position_frontier 3(c): "28 pieces at `q = 997`. EXACT" (L349-351); C29: "EXACT, 152 rungs"; C33: "`F_W` is the largest twin gap in `(q, q'^2)`. EXACT"; C32: "EXACT" (L353-355).

I7:
37. C9 placement residue law: "PROOF (one line) + EXACT, 25 (machine, gear) pairs, all residues; real top primes at `q = 23` give per-class ratios 1.93-2.05 against 2.000" (L385-386).
38. C11 origin law: "from `q = 19` the longest both-open stretch of the period starts at column 0 and ends at the first twin both of whose members exceed `Z`" (L390-391); C4's home-only sub-cell "3, 9, 26, 78, 268 = the twin pairs in `(q, Z]`" (L392).
39. R4.a: "measured at the sieve's own prediction to 0.01% (C14). EXACT" (L393-395).
40. Raw-line timing, spot check h = 5, 7: "exactly one forbidden class of `g` per gear per sign" (L398-401).

I8:
41. C20/C22 island witness: "EXACT, 0 exceptions in 17,748 primes and 52,574 integers to 200,000"; K(d) "exact at 23 arcs to `d = 1330` (3 .. 22), ILP-certified, growth `d/(ln d)^3`" (L427-430).
42. C23, C24, N-C6 ("PROOF, 324 million residues"), N-C7 ("`P > q^2` at every `d >= 70`"), C34 ("the first moment with the `s = 2` correction predicts 16.51 failures against 17; the second moment dead by proof") (L433-440).

I9:
43. C4 the four cells at q = 23 with coupling "1.0197, 0.9455, 0.8659, 0.8451, 0.8300 at `q = 11..23`, the other three cells within 5% of independence. EXACT" (L465-469).
44. C5 ("longest run exactly 2 - gear 5 alone"), C12 ("24, 82, 153, 254, 501 columns, 1.85-3.66 times the sum of the two machines' own closed records, with the engine closed at 1.005 of its average rate inside it"), C13 ("twin-free stretches of 502 columns against a window of 83"), W4-W8 (L471-478).

I10:
45. C2: "PROOF + EXACT: first proper kill at columns 28, 60, 60, 140, 140 against window tops 20, 28, 48, 60, 88 (`q = 11..23`)" (L512-513); C17 square gate "153 open, 514 shut"; C18 "`L < d` at every `q` above 53" (L516-519).

Section 4:
46. "The gap census law (d2 L22, KERNEL) and the cover polynomial (W86) ... its record is `max{d : C(d) > 0}` (d3 L36) - a sign question of an alternating sum that the spectrum cannot decide (L41)" (L677-679).
47. "The mex closed form (L30/L32/L50, and L62 in the zone)" (L681); "The record rule (L69, KERNEL) and the parity law (L17)" (L687); "The partner law (d1 L3, KERNEL, no hypothesis)" (L698).
48. Face O (5h): order "grows like `K - 3` (1, 2, 2, 3, 4, 5, 6, 7, 8, 8 at `K = 3..12`); pairwise laws prove the adversarial lemma at `K = 4`" (L720-722).
49. "The collision law (d2 L29, PROOF): in a window with every gear `> L + 1` no three distinct traces pairwise intersect"; record "L17 `2m - (m mod 2)`; increments `+3, +1`" (L727-730); "L49 (no bound linear in `m` on a range: `F_range >= (m log m)/2 - s(q)`) and L55 (no saturation ...)" (L737-738); "the core/tail rule (d4 L53)" (L733).
50. M71, M72: "against gear sets the real machine is on the good side (M71: twin gears help; M72: an optimal 10-gear blocker)" (L704-705).

### c. UNEXPLAINED REGULARITIES

1. M66 corridor resonance: "big gaps recur at slot separations 35, 70, 105 with left endpoints in `{10, 12, 18} mod 35`. MEASURED" (L130-131). No mechanism given.
2. The knock (M74): "The real teeth glue at 2.4x the matched family. Explains nothing yet; not a contradiction of anything" (L656-657).
3. The island witness: "0 exceptions in 17,748 primes and 52,574 integers to 200,000"; "one class `i = 12 (mod 35)` suffices from `q = 5477`, the free island sits in `[1, 0.152 d)` and its absolute offset never exceeds 2,392" (L425-427). Read here as "face E4, twin-Bertrand at scale `q/3`" (L446); no mechanism given.
4. C30: "`(d_0 - 1)/(q/6)` in `[0.97, 1.35]`, median 1.005, over 2,254 rungs" (L348); "the first pure charge sits essentially at the smooth zone's edge" (L365-366).
5. C28: "from `q = 1427` the longest blocked run of `[1, W]` is the initial run from column 1 (2,038 of 2,038 rungs)" (L345-346).
6. C18: "`L < d` at every `q` above 53" (L518-519); read as face E4 (L531-532).
7. M53: "`R_min(L) >= 3.25 L` for `L >= d_0`, 0 exceptions in 113 period cells and 8,375 window cells" (L342-343); only "`c = 1.25` unconditional from the ladder" (L343-344).
8. C12: inside the twin-free record "the engine closed at 1.005 of its average rate" (L474-475, L628-629).
9. C4: the both-open coupling "1.0197, 0.9455, 0.8659, 0.8451, 0.8300" with "the other three cells within 5% of independence" (L468-469). Named "the `s = 2` handicap on the twin count (R4.a)" (L486); "the deficit grows" (L804-805).
10. C5: "the both-closed cell reaches the engine's record to `q = 19` and falls short at 23" (L472).
11. Face O: least order "1, 2, 2, 3, 4, 5, 6, 7, 8, 8 at `K = 3..12`" (L721); "a new gear's net contribution to coverage turns negative once the small gears' strike sum passes one half" (L722-723).
12. K(d) "growth `d/(ln d)^3`" (L430).
13. C34: "the first moment with the `s = 2` correction predicts 16.51 failures against 17" (L439).
14. C19: "the new gear `q'` bites at most three isolated spots of its section, spaced `>= (q' - 1)/3`. MEASURED, 666 rungs" (L305-306). The translation gives "the twisted copy of `g = q'` cut to `m < q'`" (L322); the bound three is not derived here.
15. C31: carried gears "`{7, 17, 31}` at `j = +-1`" and "the chain of landings, which has no rule" (L643-645).
16. X19: "the exhaust's share of the open pairs is 0.000% on `(Q, Q^2]`, then 36.9, 62.8, 75.0, 82.0, 86.6% by decade. MEASURED" (L240-241).
17. W103 "identical across the four engines at 14 of 19 values of `Q`" (L186); L64 "the bottom wins 28 of 48" (L194).
18. Family rates from the spot check: "`(3, 1)` at 0.734 of `(1, 1)`, `(1, 5)` at 0.30, at `Q = 1000`" (L222-223).

### d. OWNER'S WORDS

1. "Vocabulary is the owner's (`agents-shared.md`)" (L9). Followed: used throughout.
2. R4's REFINEMENT "(theory_tree.md, owner 2026-09-06) defined the top machine as 'the primes above `q` up to the range's edge, teeth `+-6^{-1}`, every gear starting at column 0'" (L93-94). What happened: "The construction rule and L19 retired it; every metric fact period_scale.md states about 'the top machine alone' ... is a fact about the manifold after valves 2 and 3, not about the manifold" (L95-98; collected L815-817).
3. R4's REFINEMENT "expected 'the clutch's own patterns (joint runs, correlations, what the shared origin forces) are where the solution space lives'" (L208-209). What happened: "The family decomposition says the valves' open set in the quiet zone is one family, `(1, 1)`, whose count is a property of the integers and not of the engine (L61); a joint run is a twin gap; the correlation is the coupling 0.83 ... The solution space is not there; the family decomposition locates the obstruction in the one family no valve touches" (L209-214; collected L824-825).
4. "R4 (owner) asked whether the union of twisted copies carries bilinear (Type II) structure the sieve cannot see" (L327-328). Followed through. Outcome: "C14 answered that switching gives an identity ... The question was the right one; the answer is that the back pressure has no asymmetry to exploit, at `q <= 23`" (L328-330).
5. "R4's ZONES (repeating / non-repeating / silent gears on a range of `K` columns; the effective top machine on the range is `{q'..sqrt(6K)}`)" (L251-252). The document attributes this to node R4 without naming the owner. Outcome: "NAMED, not formalised there; formalised since as X15 (range) and X5 (window)" (L253); "Refinement, not contradiction: the zone statement is the cap read at the range's square root" (L275-276).
6. The lane's mandate (L3-6) comes from the hybrid step that valves_reconcile.md L3 calls "The owner's hybrid first step"; carried out as this document.

### e. CLOSINGS

1. The owner's R4 REFINEMENT definition of the top machine (teeth +-6^{-1} in columns): "The construction rule and L19 retired it" (L95). Class (ii): cites L19 (KERNEL map, "the residue map is not an isometry", L61-62) and L56.
2. W3's question (does the coherent separation drive K): "was answered no (C23) - as it had to be, because on the raw line there is nothing to cohere" (L102-104). Class (i), cited: "`K_real` is the mode of the random-separation distribution" (L433-434).
3. Manifold dominoes, step-2 chains and forbidden gap 4 as interface matter: "never reach the valves' domain: `n` and `n + 1` differ in parity, and among `n, n + 2, n + 4` one is a multiple of 3. Valves 2 and 3 burn every one of them" (L106-108); P5 red flag (L793-802). Class (ii), argued in the document.
4. The gear-5 lock and slot rule in charge words: "they say nothing about charges and are kept as PARTIAL, positional" (L150-151). Not closed; parked. No refuting instance.
5. The corridor and face B: "constrains where, never how big (face B1)" (L124); "face B is then the observation that fixed residues do not bound gaps" (L161-162); "constrains where a twin can sit, never how far the next one is" (L750-751). Class (iii), wall-face label.
6. W103's size: "ROOT for its size" (L187). Class (iii).
7. L65: "no upper bound on the zone record, because the bottom stratum is family `(1, 1)`: ROOT" (L195). Class (iii).
8. The owner's "where the solution space lives": "The solution space is not there" (L212-213). Reason given: the count of (1, 1) "is a property of the integers and not of the engine (L61)". Class (ii) by citation of L61; no refuting instance of a joint pattern is quoted.
9. C27 "no family beats existence": found here not to cover the (s, s') families, "C27 does not cover them and does not contradict them; the two are different objects with one word" (L223-224). An earlier closing narrowed, not a new closing.
10. W10 double occupancy: "'for every `q` there is one' is equivalent to the conjecture" (L247-248). Class (iii).
11. The owner's bilinear / Type II question on the twisted copies: "C14 answered that switching gives an identity" (L328); "EXACT, five machines; an identity, not an inequality" (L298); scope "at `q <= 23`" (L330). Class (i) in the repo's data, on five machines.
12. Brun and the survivor curve on the valves: "C15 ... exactness buys nothing"; "it is the classical `f_2`"; "All counting; coordinate-free" (L298-301). Class (iv), with an outside name (iii).
13. The initial run's end: "'the run ends at the first `E`-opening that is not a twin gear pair, which is `d_0` by definition'. ROOT." (L351-352). Class (iii).
14. The dimension-2 step of valve timing: "the step between them is the `E_1` versus `E_2` question of Chen's theorem ... The parity barrier named in the machine's own terms" (L394-396); "where the record has nothing (C34's second moment dead by proof; C8 is the classical `f_2`)" (L412-413). Class (iii), outside names.
15. Period_scale's P8 (home columns equidistributed): "refuted it with the 2 : 1 law" (L417). Class (ii): C9 "PROOF (one line) + EXACT" (L385).
16. The island witness in charge words: "a twin within about `q/3` numbers of `q^2`, face E4, twin-Bertrand at scale `q/3`" (L445-446). Class (iii).
17. K(d) in families: "does not translate into families: it quantifies over phase vectors the integers do not realise (N-C7: at most one `q` per cover), which is face D, and the manifold has no phase" (L450-453); "stays in columns" (L454); same at L582-584. Class (iii) with citation N-C7.
18. W1: "dead: on islands the target is met by one gear at `d >= 560`" (L440-441). Class (i), instance cited.
19. W2: "whole columns: the root in covering language, 5a corrected by 5d" (L441). Class (iii).
20. The second moment: "the second moment dead by proof" (L439-440; L653). Class (ii), cited C34.
21. C24, the square phase vector: "real, locally-square and random vectors fail alike", "the raw position carries nothing the residues do not" (L460-461). Class (i), by measurement cited.
22. C13: "nothing at the period scale gives the window: twin-free stretches of 502 columns against a window of 83" (L475-476). Class (i), instance quoted.
23. C12 twin-free record: "ROOT" (L570); "ROOT for the length, PARTIAL for the mechanism" (L630). Class (iii).
24. C28 `d_0 <= W`: "ROOT" (L594). Class (iii).
25. C18: "the content is face E4 and does not change" (L576). Class (iii).
26. C31 self-feeding: "does not translate simply ... kept in columns as an engine walk fact" (L597-599); "Leaves the chain of landings, which has no rule, as pre-registered" (L644-645). No refuting instance; nearest class (v).
27. C32: "does not translate usefully ...; kept in columns, PARTIAL" (L600-601). Nearest class (v).
28. The tooth-counterfactual family (M67-M70, M74, face C): "does not translate ... Ziller-Morack's free `h_2` adversary, with no partner law" (L616-619); "whose window statement is their Conjecture 6, strictly stronger than the root. Face C's 'typical' is typical within a family that contains no valve" (L701-703). Class (iii), outside name, with the partner law (KERNEL) cited.
29. Face A, the count: "every sieve estimate of it at `s = 2` has lower function zero"; "C15 says exactness buys nothing because the main terms alternate at `s = 2`" (L667-670). Class (iv).
30. Engine size against the count: "no engine size helps the pure charge's count ... Bears negatively and exactly" (L675-676). Class (ii) by citation of L61; a count (iv).
31. The gap census / cover polynomial: "a sign question of an alternating sum that the spectrum cannot decide (L41). This is face A inside the manifold: the same alternating-sum obstruction, proved to be one" (L679-680). Class (ii), cited L41.
32. The mex closed form: "the valves' walk is a prime-gap object, not a residue object: face A at the walk" (L682-683). Class (iii).
33. The zone laws: "Locates face A; does not move it" (L686). Class (iii)/(iv).
34. The record rule L69 and parity law L17: "bear only on wheels with all gears large; in use the tail is empty (d4 L52) and the rule reduces to a scan of the whole core. Do not bear." (L687-688). Class (ii), cited d4 L52.
35. Face D with L62: "which is the transfer restated, not reduced" (L713). Class (iii).
36. Face O (5h): "no bounded order reaches all `K`" (L722); "no closed form below a full scan of the core wheel, and the core is the whole machine in use" (L735-736); "5h is the same wall in both coordinates, and the manifold's laws prove that it is the loaded regime's wall" (L743-745). Class (ii) by citation of L69, d4 L53, L52.
37. Order laws on a range: "any 'order' law on a range is dominated by the smooth zone, not by interactions at all" (L739-740). Class (ii), cited L49, L55.
38. Face E: "each of `d_0 <= W`, the section statement, `L < d`, the arc witness is 'a pure charge within a short distance of a named point'" (L753-755). Class (iii).
39. Secondary red flag (count = product of the two open densities): "It is 17% below that at `q = 23` and the deficit grows (C4, coupling 0.83 and falling)" (L804-805). Class (i).
40. 5i: "at the period scale the transfer face disappears because the valves' coupling is exact (C7) ... face A stands alone" (L714-715). Class (iii)/(iv).
41. Document rule on closings: "Kept as PARTIAL, with what each explains and what it leaves. Nothing filed dead for incompleteness." (L625).

### f. LOOSE ENDS

1. The knock against an admissible family: "The knock is measured against the inadmissible family; whether it survives against an admissible one is not on the record" (L705-706); "Kept as the standing knock, with that flag" (L658).
2. What each PARTIAL interface "leaves" (L627-658): C12/W103 "the length"; C5 "gaps"; C25 "the maximum (face A4)"; C26 "everything after the first gear above the anchor"; C27 "the `(s, s')` families"; C19 "the twins between the bites"; C17/C18/C29 "the walk length between them (E4)"; C31 "the chain of landings"; C11 "the quiet-zone record"; L63 "a factor 3.2 to 24 to the truth"; L64 "how long"; C34 "the transfer"; the placement residue law "the manifold's action on the same partner, dimension 2". None is given a next step in this document.
3. The (s, s') families "carry their own rates" and C27 "does not cover them" (L221-224, L592-593). Whether a valuation-defined family bears on existence is not taken further here.
4. "the back pressure has no asymmetry to exploit, at `q <= 23`" (L330): the answer to the owner's Type II question is stated for q <= 23 only.
5. L19 "the record states it for gears `>= 7`; any gear `>= 5` will do" (L53): an extension asserted in passing.
6. "The families the raw line does admit are gear SETS (`A(K)`, the arc multiset) and the split `Q`" (L703-704): named as the admissible reference classes; no test against them beyond M71, M72 is cited.
7. M66 corridor resonance (L130-131): MEASURED, nothing further.
8. C5: "falls short at 23" (L472): no continuation.
9. Predictions P1-P5 "for the reconcile step" (L759-805). Picked up: valves_reconcile.md (document 2) L14-17 scores predictions 1, 2, 3, 4 and the red flag.
10. The review-lane objects left in columns: K(d) "stays in columns" (L454), C31, C32, the gear-5 lock and slot rule "PARTIAL" (L151, L607-608). valves_reconcile.md L49-57 keeps them "PARTIAL with the review's translation attached"; nothing further in this lane.

### g. CONSTRUCTION ARGUMENTS

1. The fold as the first valve: "valve 2 strikes every even `n` (one tooth, `n` and `n + 2` both even), valve 3 strikes `n = 0, 1 (mod 3)` (its two teeth adjacent, L59), and what survives both is exactly `n = 5 (mod 6)`, on which `k = (n + 1)/6` is a bijection onto the columns and an isometry up to the factor 6. So on the valves' own domain the metric DOES transfer, at scale 6" (L81-85). Ends at L86.
2. Why L19 cannot be the valves' map: "L19 is a residue statement and needs 6 invertible, so it excludes exactly the two gears that fold, 2 and 3" (L80-81); "metric laws ... are not [common property], because the residue map is not an isometry" (L60-62).
3. Which gears fold: "a gear folds the line iff `g - t_g = 1`, i.e. `g = 3` (its two teeth `0, -2 = 1` adjacent) or `g = 2` (one tooth); no other gear folds" (L67-68).
4. The manifold's short-range structure cannot reach the valves: "`n` and `n + 1` differ in parity, and among `n, n + 2, n + 4` one is a multiple of 3. Valves 2 and 3 burn every one of them" (L107-108). Ends at L108-109.
5. Nothing to cohere: "on the raw line there is nothing to cohere: every gear's teeth are `{0, -2}` by the definition of a strike" (L103-104).
6. The smallest-distance law of the pure charge: "twins at raw distance 6 occur (prime quadruplets) and never three in a row (one of `P, P + 6, P + 12` is a multiple of 5 or has a partner that is)" (L152-153). Ends at L153-154: "the smallest-distance metric of the valves' open set belongs to the engine's 5, not to the manifold's `q'`."
7. Fixed residues, free position: "a twin's residues mod 210 are fixed and its position is free, and face B is then the observation that fixed residues do not bound gaps" (L161-162). Stops there.
8. One family no valve touches: "the engine strikes the air `s` or `s'` of every family but `(1, 1)`" (L169); "the valves' open set in the quiet zone is one family, `(1, 1)`, whose count is a property of the integers and not of the engine" (L209-211). Stops at L212-214: "The solution space is not there; the family decomposition locates the obstruction in the one family no valve touches".
9. The exhaust is home-or-echo: "The exhaust's whole action on the manifold's quiet zone is home strikes and echoes; its first strike that is neither is `p_1^2`" (L230-231); "for `g^2 > N` every multiple of `g` in `[1, N]` is `g` or has a factor below `g`" (L236).
10. Home strikes at every tier: "Home strikes exist at every tier, and at every tier a doubly occupied placement is a twin of that tier's own range" (L261-262). Stops at W10, L247-248: "'for every `q` there is one' is equivalent to the conjecture."
11. No smooth-zone twin in the valves' open set: "the manifold strikes its own twins in `(q, Q]` (both members are its gears) ... Consequence for the valves: the valves' open set never contains a smooth-zone twin" (L268-270).
12. The twist is a coordinate artefact: "Dividing by `g` sends `{0, -2}` to `{0, -2 g^{-1}}`. So the twist is an artefact of the column coordinate" (L312-313). Ends at L328-330 (switching gives an identity; no asymmetry at q <= 23).
13. The engine is its own exhaust: "above its own placement prefix `[1, (q + 1)/6]`, every strike of the engine is an echo of a gear below the column's square root" (L357-358). The run argument stops at L351-352: "'the run ends at the first `E`-opening that is not a twin gear pair, which is `d_0` by definition'. ROOT."
14. A lower bound on d_0: "since no fuel exists below `p_1 = q'` (L58), `d_0 >= q'/6` trivially" (L364-365). Followed by the measured median 1.005 (L365-366); no upper bound.
15. Valve timing: "the engine burns the air `s'` in one class of `g` per gear; the density of placed primes with an engine-open partner is `prod(1 - 1/(h - 1))`, dimension 1, provable ... The pure charge needs the partner's fuel `P'` to be a single prime as well, i.e. the partner free of every manifold gear too; that is the dimension-2 step" (L404-408). Stops at L409-413: "the manifold's timing law on the same partner ... is the same one-class-per-gear law but with moduli up to the square root of the range, where the record has nothing".
16. The manifold cannot kill in the window: "A proper strike of a manifold gear on an engine-open column has member `g m` with `m` `q`-rough and `m > 1`, hence the member is at least `q'^2 > q^2`; the manifold cannot kill anything in the window" (L510-512); "the multiples `q' m` with `m` `q`-rough and `m < q'` do not exist because `q'` is the next prime" (L527-528). Carried to PROOF (C2).
17. The square gate: "`q^2` is `q`'s first strike that is not an echo, and the walk from `q^2` needs gear `q` iff no smaller gear strikes that column, i.e. iff `q^2 - 2` is prime" (L528-530). The walk stops at L531-532: "`L < d` is then 'a pure charge before the top gear's next strike', face E4."
18. The manifold has no phase: "the manifold has no phase (its gears' positions at `n = 0` are fixed by the definition of a strike)" (L452-453). Used to stop K(d) at L453-454.
19. The islands: "offsets that valves 5 and 7 can never burn at any `q`" (L447). Ends at "twin-Bertrand at scale `q/3`" (L446).
20. Interaction order: "in a window with every gear `> L + 1` no three distinct traces pairwise intersect, so the record cover is a perfect tiling for even `m` and wastes one unit for odd `m`" (L727-729); "5h's growing order is a property of the LOADED regime (small gears present), which the engine is always in (its smallest gear is 5, never large ...)" (L730-732). Stops at L735-736: "no closed form below a full scan of the core wheel, and the core is the whole machine in use."
21. The engine as a manifold-type machine: "`F_engine = (F_raw({2, 3} + {5..q}) - 5)/6`. The manifold's record laws apply to that gear set in principle and reduce, in the loaded regime, to L69's scan" (L742-743). Stops there.
22. Engine size and the count: "raising `q` adds valves and changes no family's count. So no engine size helps the pure charge's count" (L674-675). Stops at L676.
23. The bottom stratum: "in the bottom stratum `(Q, 2Q]` every open pair is a twin or has a smooth member (L59), so the count in the bottom stratum is the twin count plus a Stormer-type count. Locates face A; does not move it." (L685-686).
24. The walk from q^2: "the walk from `q^2` in the zone is decided by the next primes above `q^2/s` for the smooth `s`" (L710-711). Stops at L713: "which is the transfer restated, not reduced."
25. The tooth-counterfactual family has no raw-line existence: "On the raw line a gear's teeth are `{0, -2}` by definition ...; moving a tooth to `+-v` makes a machine that removes two arbitrary classes ... with no partner law" (L616-619).
26. The smooth zone holds no pure charge: "the smooth zone has none: every Stormer pair is all air, burnt by the engine" (L480-481).
27. No saturation: "`F_range` linear in the largest gear because the smooth zone is `[1, Q]` whatever `N`" (L738).

---

## 4. research/proof/valves_scratch.md (lines 1-369 read, whole file)

Header: "The valves, built from scratch (scratch lane, 2026-09-07)" (L1). "Clean-context lane. Sources read: README.md (Glossary and the 'One word per object' entry), research/proof/objects_ledger.md (sections 1 and 2 of ENGINE, MANIFOLD, EXHAUST only), and research/proof/manifold_census_large.md. Nothing else in the project was read; no literature." (L3-5).

### a. OBJECTS

1. Quiet zone and manifold-open: "Quiet zone (Q, Q^2]. A number there is manifold-open iff it has no prime factor in (q, Q], iff it is s x P with s q-smooth and P = 1 or a prime above Q (the charge: air s, fuel P)" (L11-13).
2. Charge pair and family: "A charge pair is a manifold-open pair (n, n+2), labelled by its family (s, s')" (L13).
3. The engine's action: "The engine strikes a number iff a prime <= q divides it, iff its air is > 1" (L14); "a member burns iff its air exceeds 1" (L75).
4. TURN m: "the engine's m-th period above Q, the numbers (mQ, (m + 1)Q] (identical to the stratum when Q = q#; for Q = 10^k the same intervals are used and called turns loosely)" (L81-82).
5. EMBER: "a q-smooth number above Q - air with no fuel, a byproduct that reached the quiet zone. A family with max(s, s') > Q is an ember family (its ember is its own label)" (L83-84).
6. PORT: "the class of a family by n mod 6 (0 = even, 1, 3, 5 = column)" (L85).
7. IMPRINT: "the residue set a family occupies modulo q# (raw line) or modulo q#/6 (columns)" (L86); R(s, s') defined at L134-136.
8. INVENTORY: "the list of labels (s, s') that can exist at all" (L87).
9. ONSET: "the first member of a family, and the turn it falls in" (L88); "delay = onset turn - max(s, s')" (L162).
10. YIELD: "the count N(s, s') of a family in (Q, Q^2]" (L89); predicted form N_pred at L252-255.
11. SPOKE: "the column of mQ, the pair (mQ - 1, mQ + 1), m = 1 .. Q - 1" (L90).
12. The tooth pin: "if g | s then k = 6^-1 (mod g), the tooth the engine strikes on 6k - 1; if g | s' then k = -6^-1 (mod g); if g divides neither, k is on neither tooth" (L144-145).
13. t_1(Q), p_1: "t_1(Q) = first twin above Q, p_1 = nextprime(Q)" (L221).
14. Fuelled family against ember family: "fuelled families 1,510 at q = 5, Q = 10^4 ...; with the 449 ember families the total is 1,959" (L53).

### b. EXACT LAWS

1. Count identity (P1): "EXACT. 9 of 9 runs: pure charges = twin pairs as sets; N(1, 1) = 440,107 at Q = 10^4 for q = 5, 7, 11 and 8,134 at Q = 10^3" (L53); "charges = sum over families of N(s, s'); engine-and-manifold-open = N(1, 1) = the twin pairs with lower member in (Q, Q^2 - 2], checked as sets (not just counts) in all nine runs" (L108-109); table L96-106.
2. Whole-family burn (P7): "EXACT (definitional): 0 survivors outside (1, 1) in 9 runs" (L59).
3. Fuel is 1 or a prime above Q: "0 failures in 23,969,812 pairs" (L73-74).
4. Family shape: "gcd(s, s') divides 2 and s = s' (mod 2) in every family (0 exceptions, 45,358 families)" (L128).
5. Port law: "n = 5 (mod 6) iff gcd(s s', 6) = 1; n = 3 (mod 6) iff 3 | s; n = 1 (mod 6) iff 3 | s'; n even iff 2 | s. 0 exceptions in 23,969,812 pairs. Proof: ..." (L129-132). Corollary: "the column coordinate sees exactly the families with air coprime to 6 (11 / 74 / 302 fuelled families ...)" (L275-276).
6. Imprint containment: "Every member of the family lies in R(s, s'): 0 exceptions, 45,358 families. |R(s, s')| = product over odd p <= q not dividing s s' of (p - 2)" (L136-137); "Proof: CRT, one line per prime" (L281). Attainment measured: "1,877 of 1,959 families at q = 5, Q = 10^4; 6,057 of 7,336 at q = 7; 10,734 of 18,746 at q = 11" (L139-140).
7. Tooth pin: "0 exceptions in 771,713 + 1,125,185 + 1,415,169 column charges at Q = 10^4 and in the six smaller runs" (L145-146); scorecard "EXACT (0 exceptions in 3,486,234 column charges, 9 runs)" (L55).
8. The mirror on imprints: "The mirror n -> -n - 2 carries R(s, s') to R(s', s)" (L281); "It is exact only on imprints" (L346).
9. Onset lower bound: "the family (s, s') has no member below max(sQ, s'Q - 2), i.e. it is silent before turn max(s, s'). Exact: 0 negative delays in 9 runs" (L160-162); "Proof: n = sP > sQ" (L285).
10. Stratum / air cap (P4): "EXACT, 0 exceptions (9 runs); the ember law extends to the SECOND turn by the same proof, 0 exceptions" (L56); "the air of any fuelled member in turn m is at most m" (L284).
11. Onset equality, measured: "all families with max(s, s') <= 25 have delay 0 at q = 5, Q = 10^4 (<= 24 at q = 7, <= 21 at q = 11; <= 10 at Q = 2310, <= 8 at Q = 10^3, <= 6 at Q = 210, <= 3 at Q = 30)" (L163-165); delay histogram "210 at 0, 78 at 1, 58 at 2, 42 at 3, 40 at 4, 25 at 5, then a long tail" (L170-171).
12. Families present per turn: "at Q = 10^4 this holds with equality for every m = 1 .. 12 and every q ...; at Q = 10^3 it holds to m = 8 and fails at m = 9 by the missing (9, 5) (onset 10,053, delay 1). In turns 1 and 2 the only fuelled family is (1, 1)" (L175-179).
13. A twin's neighbours: "A twin t = 6j - 1 has the pair at t - 2 equal to (3(2j - 1), t), family (3a, 1), and at t + 2 equal to (t + 2, 3(2j + 1)), family (1, 3a') ... Exact by the port law" (L183-185).
14. No burnt charge at distance 4: "Distance 4 never occurs: if t and t + 4 are open pairs then t + 2 is one (the manifold's no-gap-4 rule, which the engine cannot undo since it only removes)" (L191-193); "No gap of 4 in any run" (L115).
15. Ember law, turns 1 and 2: "Every burnt charge there has an ember member (proof: air <= 2 by the cap; air pairs (1, 2), (2, 1) break parity, (2, 2) needs P' = P + 1; ...). Count: burnt charges in turn 1 are at most 2 x embers in (Q, 2Q]" (L207-210); "0 exceptions, 9 runs" (L290).
16. Record in turns 1 and 2: "the manifold's record in turns 1 and 2 is a twin gap unless an ember with a prime neighbour lands inside it (the census's W103, rederived from the definitions)" (L216-217).
17. First pure charge: "Exact: t_1 >= p_1 (a twin's lower member is prime)" (L221-222). Scorecard P6: "MEASURED only" (L58).
18. INVENTORY: "Necessary and sufficient: gcd(s, s') | 2, s = s' (mod 2), and if both are even then s/2 + s'/2 is odd (4 divides exactly one of them). Proof: ..." (L238-243). "realised fuelled families are all admissible (0 exceptions in 9 runs), and every admissible pair with max(s, s') <= 1,500 is realised at q = 5, Q = 10^4 (<= 1,350 at q = 7, <= 1,200 at q = 11 ...)" (L243-246). "Exact in both directions only up to a height that grows with Q; the 'all realised' half is a measurement" (L296-297).
19. YIELD: "ratio measured / predicted has mean 0.9986, min 0.980, max 1.020" over "the 310 fuelled families with N >= 5,000" at q = 11, Q = 10^4 (L255-257); "Measured, no proof" (L299).
20. SPOKE: "When q# | Q the numbers mQ +- 1 are coprime to q#, so the column of mQ is engine-open for every m" (L263-264); twin spokes "11 at 5# (... 12.1), 37 at 7# (42.7), 248 at 11# (252.8), 2,097 at 13# (2,102.1), 10,303 at 17# for m <= 200,000 (10,266.6)" (L265-267).
21. The other view: "The manifold strikes 95.6%, 93.8%, 92.5% of the engine's openings; the struck ones are exactly the columns with a q-rough composite member" (L123-124).
22. Per-class counts (P3 second half): "per-class counts fluctuate at square-root size (max deviation 0.25 to 2.1 root-means): the 'clean function' half REFUTED as predicted" (L55); data L153-158.
23. Burnt count between twins (P5): "REFUTED-as-function as predicted: at gap 30, Q = 10^4, q = 5 the count takes 10 distinct values over 17,533 gaps; the mean grows linearly with the gap and with the turn" (L57); data L195-205.
24. Embers: "The number of embers in (Q, 2Q] is at least 1 (the power of 2 there) and grows like (log Q)^{pi(q) - 1}" (L291-292). Stated; no count given for the growth.

### c. UNEXPLAINED REGULARITIES

1. YIELD: every one of 310 families within 2% of the integrated local density (min 0.980, max 1.020) (L256-257). "Measured, no proof" (L299).
2. Spoke twin counts "matching the local heuristic to 3% from 11# on" (L303). "The manifold decides each spoke; nothing forces one" (L267-268).
3. First pure charge: "P(t_1 = p_1) = 0.138, 0.126, 0.114, 0.093 at 10^4, 10^5, 10^6, 10^7 (2 C_2 / log Q = 0.143, 0.115, 0.096, 0.082); mean (t_1 - Q) / log^2 Q = 0.93, 0.73, 0.63, 0.68; variance / mean^2 = 0.93, 1.07, 0.85, 0.96 (memoryless to first order)" (L229-232). Measurement only.
4. "In every one of these 33 cases the first charge above Q is the pure one, except Q = 210 where the charges (223, 225) and (225, 227) precede the twin (227, 229): the ember 225 = 15^2 sits between two primes" (L227-229). One exception with its cause; no mechanism for the rule.
5. Per turn, the fraction of twin gaps with no burnt charge inside: "0.978, 0.904, 0.290, 0.219, 0.198, 0.128, 0.167, 0.101, 0.148, 0.094, 0.163, 0.097" at turns 1..12 (L203-204). The document explains only the jump between turns 2 and 3: "the onset of (3, 1) and (1, 3)" (L204-205).
6. Nearest burnt charge distances: "distance 1: 35,472 twins; 2: 161,552; 3: 17,294; 4: 0; 5: 21,999; 6: 11,225; 7: 24,813; 8: 12,737; 9: 15,300; 10: 9,499; 11: 14,127; 12: 3,323" (L190-191). Only the zero at 4 has a reason given.
7. "The two 3-ports are mirror images and agree to 66 in 852,000" (L118-119); mirror pairs "differ by square-root amounts (313,608 vs 312,952)" (L260-261).
8. Delay 0 up to a height: "all families with max(s, s') <= 25 have delay 0" (L163). A density reason is given (L171-173) and the document files it as "a density, not a law" (L311).
9. Embers carrying a charge: "3 of 37, 11 of 89, 27 of 160 embers carry a charge at Q = 10^4" (L290-291).
10. Primorial cuts: "Only at 47# is the first prime the first twin. The primorial column (Q - 1, Q + 1) is twin at 5# and 11# only" (L224-225).

### d. OWNER'S WORDS

1. The verdict uses a quoted phrase without naming its source: "The objects 'always in the window because the machine works this way' that this lane can point at are the SPOKE (engine-open, Q copies of column 0 in the quiet zone) and the EMBER (a byproduct in every (Q, 2Q])" (L330-333). What happened in this document: "whether a spoke or the neighbour of an ember is prime is the manifold's decision, and the data says it is made at the local density and nowhere else" (L333-334).
Note: no other instruction, idea or prediction is attributed to the owner in this document. (valves_reconcile.md L3 attributes the scratch-lane design to "The owner's hybrid first step".)

### e. CLOSINGS

1. Per-residue-class counts as a clean function of (s, s', class). Class (i): "square-root scatter (1.8 to 2.1 root-means at q = 11). The imprint is exact as a set, not as a measure." (L341-342); e.g. "(1, 1) at q = 11, Q = 10^4 over its 135 classes has mean 3,260.1, min 3,157, max 3,356" (L154-155).
2. The burnt count between consecutive pure charges as a function of the gap. Class (i): "10 distinct values at gap 30. Only its mean is linear." (L343-344).
3. The mirror as an exact symmetry of counts. Class (i): "313,608 vs 312,952. It is exact only on imprints." (L345-346).
4. p_1 or the embers near Q bounding the first twin. Closed on a statistic: "correlation 0.04 to 0.08; the only exact relation is t_1 >= p_1" (L347-348); "does not determine or bound t_1 beyond t_1 >= p_1; measurement only" (L232-233). No single refuting instance is quoted as such; the table at L222-226 lists the cases. Nearest class (i)/(iv).
5. A two-sided ember law past turn 2. Class (i): "(3, 1) and (1, 3) enter at turn 3" (L349); "A third-turn version fails: (3, 1) fires in turn 3" (L313).
6. The first-pass inventory without the mod-4 clause. Class (i) then (ii): "predicted (2, 6), (6, 2), (2, 10) ... and the data refused them in every run; the proof then produced the clause" (L350-351); proof at L242-243.
7. Onset equality (delay 0) as a law. Class (i): "at Q = 10^3 the family (27, 25) misses its turn by 10; it is a density, not a law" (L310-311); "(9, 5) (onset 10,053, delay 1)" (L178).
8. "All realised" as a law. Class (i): "the first missing pairs at Q = 10^4 are (250, 2048), (486, 5000), (500, 4374), (729, 3125)" (L246-247); "breaks at max(s, s') = 1,500 at Q = 10^4 ... and is a measurement" (L315-316).
9. The spokes: "The manifold decides each spoke; nothing forces one." (L267-268); "Its twin count is a heuristic" (L318). No refuting instance; closed by that statement, nearest class (iv)/(v).
10. SPOKE and EMBER as objects always in the window: "whether a spoke or the neighbour of an ember is prime is the manifold's decision, and the data says it is made at the local density and nowhere else" (L333-334). Closed on a density statement; nearest class (iv).
11. The pure charge in a given turn: "Everything exact here is a congruence or an inequality of size; nothing exact says the family (1, 1) has a member in a given turn" (L329-330). A stop, stated without label.
12. YIELD and the first pure charge, prior art named at the end: "YIELD: the Hardy-Littlewood conjecture for the pair (P, (sP + 2)/s') ... (the Bateman-Horn heuristic)" (L362-363); "First pure charge: ... the twin analogue of the next-prime function; P(t_1 = p_1) tracks 2 C_2 / log Q (Hardy-Littlewood)" (L368-369). Class (iii). The same section names prior art for PORT, IMPRINT, INVENTORY, EMBER (L356-365) and says of TURN/ONSET and SPOKE "no standard name known to me" (L366-367).

### f. LOOSE ENDS

1. YIELD: "Measured, no proof; the closed form is the product C(s, s') / phi(b) above" (L299-300). No next step in this document.
2. INVENTORY, the "all realised" half "is a measurement" (L297); no next step.
3. Spoke twins: counts against a heuristic only (L265-267, L318).
4. The ember count in (Q, 2Q] "grows like (log Q)^{pi(q) - 1}" (L292): stated without a count or proof here.
5. The nearest-burnt-charge distance table (L190-191) and the per-turn series (L201-204) are given without a continuation.
Note: the document has no "next" section; valves_reconcile.md (document 2) L72-75 names the next step (the turn ledger).

### g. CONSTRUCTION ARGUMENTS

1. The engine burns whole families: "a family is one air label, every member of it has that air, so 'some member has air' and 'every member has air' coincide" (L110-111). Complete (definitional).
2. Port: "3 | n iff 3 | s (the fuel is coprime to 6); 3 | n + 2 iff 3 | s'; otherwise n and n + 2 are both nonzero mod 3, which forces n = 2 (mod 3), and with n odd, n = 5 (mod 6)" (L130-132). Complete.
3. Tooth pin: "a burnt column charge sits exactly on the teeth of the gears that burn it, one tooth per gear, the side decided by which member carries the gear; the gears that do not burn it see it as an ordinary opening" (L146-149). Complete.
4. Onset: "A fuelled member n = sP has P > Q, so n > sQ: the family (s, s') has no member below max(sQ, s'Q - 2), i.e. it is silent before turn max(s, s')" (L160-161). The equality half stops at L171-173 ("the family's density there is about 1/(phi(s') log^2 Q), so large air misses its first turn") and L311 ("it is a density, not a law").
5. No gap of 4 among charges: "if t and t + 4 are open pairs then t + 2 is one (the manifold's no-gap-4 rule, which the engine cannot undo since it only removes)" (L192-193). Complete.
6. Ember law: "air <= 2 by the cap; air pairs (1, 2), (2, 1) break parity, (2, 2) needs P' = P + 1; so a burnt pair has a member with fuel 1, which is q-smooth and above Q" (L207-209). Stops at turn 3, L313: "A third-turn version fails: (3, 1) fires in turn 3."
7. First two turns: "in the engine's first two turns above Q, the only fuelled family is the pure one, so the manifold's record there is a twin gap, shortened only by embers" (L335-337). Stops there ("The one exact interface statement with content beyond congruences is negative", L334-335).
8. Inventory by local solvability: "for odd p <= q, if p | s then P' = 2/s' (mod p) is a unit, if p | s' then P = -2/s is a unit, if p divides neither then two choices of P give two residues of P' of which at most one is 0; if p | both, no solution. For p = 2: ... a + b is odd" (L239-243). Complete in the necessary direction; realisation stops at L247-248 ("large s' leaves the fuel P too short an interval").
9. Spokes: "When q# | Q the numbers mQ +- 1 are coprime to q#, so the column of mQ is engine-open for every m: an always-present engine object in the quiet zone (Q copies of the engine's column 0)" (L263-264). Stops at L267-268: "The manifold decides each spoke; nothing forces one."
10. First pure charge: "t_1 >= p_1 (a twin's lower member is prime)" (L221-222). Stops at L232-233: "The manifold's structure at Q (p_1, the embers near Q) does not determine or bound t_1 beyond t_1 >= p_1".
11. "What would have to break each" (L305-319): PORT, IMPRINT, tooth pin need "a fuel prime sharing a factor with the engine - impossible by the definition of fuel"; TURN/ONSET lower bound needs "a fuel prime at or below Q. Impossible by definition"; the count identity, "nothing; it is the exhaust cap read family by family".
12. The overall stop: "Everything exact here is a congruence or an inequality of size; nothing exact says the family (1, 1) has a member in a given turn" (L329-330).

---

## 5. research/proof/walk_network.md (lines 1-132 read, whole file)

Header: "The network of walks (owner, 2026-09-13)" (L1).

### a. OBJECTS

1. The network: "breadth-first from a start node (a gear pair), one child per anchor option the rule under test allows, children unique to their path (a tree), a child may not be the node just left, a node stops expanding when it reaches the destination" (L3-5).
2. A step (flip): "a step from column n to anchor a flips about (n + a + 2)/2 and carries the gears dividing n + a + 2" (L8-9).
3. The certified set: "the certified set after the step is (C intersect carried) union K(a), what the walk kept plus what the landing place is known open to" (L9-10).
4. Anchor families: "gear pairs and home, squares (K = {g}), blind classes (K = {5, 7}), caustic runs (K = {h}); when several families give the same column their K sets merge" (L10-12).
5. Destination: "a node in the window (q, q^2] certified for every gear" (L12-13).
6. The three rules: "keep (the flip must carry every gear currently certified), carry1 (the flip must carry at least one gear), free (any anchor)" (L13-14).
7. Family-known columns: "Columns in the window whose merged known set covers every gear by the families alone, with no walk at all" (L56-57).
8. The column two after a square: "the numbers (g^2 + 10, g^2 + 12): 179 = 13^2 + 10, 9419 = 97^2 + 10, 143651 = 379^2 + 10" (L71-72).
9. The state search: "Search over states (column, certified set, previous column) instead of the path tree, so depth is not capped by growth" (L92-93).
10. K(t) and M(t): "its own anchor knowledge K(t)"; "M(t) = the product of the lacking gears"; "the class -t - 2 modulo M(t)" (L97-99).
11. The reduced form of the walk: "the landing is the column two after the square of a gear between sqrt q and q" (L129-130).

### b. EXACT LAWS

1. Machine 13, depth 4, measured (table L20-28): keep "0 of 9"; carry1 pairs only "0 of 9"; carry1 + squares "83,768" nodes, "5 of 9"; + blind "1 of 9"; + caustic "533" nodes, "3 of 9"; all "5 of 9"; free + squares "5 of 9".
2. Machine 31, depth 3, node cap 300,000, measured: "keep 0 under every anchor set; carry1 reaches 5 of 30 with squares (3,163 nodes), 3 of 30 with blind (120,336 nodes), 5 of 30 with caustic (209,692 nodes), 5 of 30 with all (3,000 nodes); free explodes at the cap without reaching more" (L30-33).
3. "keep never works beyond machine 7" (L42), with the reason at L42-44.
4. Final-step law (measured on the destinations found): "Every destination's final step lands on an anchor whose own merged known set already covers every gear, or all but the one or two gears the flip carries" (L50-51).
5. Family-known columns, table L59-69: machine 7: 4 (11, 17, 29, 41); 11: 2; 13: 3; 17: 4; 19, 23: 3; "29 to 97 ... 1 ... 179 (after 13^2, offset +2 columns)"; "101 to 113 ... 2 ... 179; 9419"; 211: 9419; 401: "143651 (after 379^2, offset +2)". Measured.
6. The offset: "The one closed-form part is the offset: the candidate sits at +2 columns after the square, where 5 and 7 are excluded by class and g by distance" (L77-79).
7. Deeper search, measured: "Machine 13 to depth 8: still 5 of 9 (17, 71, 101, 107 never reached). Machine 31 to depth 6: still 5 of 30" (L93-94).
8. "The exact reachability rule. A twin t lands certified only if the final flip carries every gear its own anchor knowledge K(t) lacks, so the previous node must sit in the class -t - 2 modulo M(t) ..., and must itself be certified for them" (L97-99). Table for machine 13 at L103-111. At machine 31: "the lacking products run from 5 to 1,453,336,885 and 25 of the 30 twins have no anchor in their class at all" (L115-116).
9. The 101/107 loop: "101 and 107 are each other's only option for 5 and 7 (101 + 107 + 2 = 210), and neither has 5 and 7 from anywhere else: a closed loop with no entry, so both stay unreached at every depth" (L113-114).
10. Corrected assessment: "Its steps are proved (axis rule, kill rule, certification rule). Started at (5, 7) with the square, blind-class and caustic anchors, it lands on a window twin on every machine tried, and in its reduced form ... on every machine to 20000" (L127-130). Status: steps "proved"; landing measured to 20000.

### c. UNEXPLAINED REGULARITIES

1. The reduced walk lands "on every machine to 20000" (L129-130). "What is missing is a termination proof: that a landing place exists in (sqrt q, q] for every q" (L130-131).
2. The family-known column recurs as the column two after a square: "179 = 13^2 + 10, 9419 = 97^2 + 10, 143651 = 379^2 + 10" (L71-72), one such column for machines "29 to 97" (L66). The offset is explained (L78-79); which g gives a twin is not ("when they happen to be twins (g = 7, 13, 97, 379 in range)", L86-87).
3. The reach count is 5 at both machines under carry1 with all anchors: "5 of 9" (L27) and "5 of 30" (L32), unchanged by depth (L93-94). The reachability rule (L97-101) is given as the reason.
4. "free finds nothing carry1 does not" (L47). No mechanism given.

### d. OWNER'S WORDS

1. The network design: the title attributes the document to the owner ("owner, 2026-09-13", L1) and the text says "Built as described" followed by the breadth-first tree specification (L3-5). Followed through: script walk_network.py, results at L16-38. Outcome: "carry1 with caustic anchors is the efficient rule, keep is impossible, free is waste" (L83-84).
2. "owner: go deeper until all are reached" (L90). Followed through: state search to depth 8 at machine 13 and depth 6 at machine 31. Outcome: "still 5 of 9 ... still 5 of 30. Depth is not the limit; the anchor set is." (L93-95); "So 'all reached' is not a matter of depth" (L118).
3. "Corrected assessment (owner, 2026-09-13)": "The verdict 'the walk is a checker, not a locator' above was wrong in emphasis. The accurate statement: the walk is a working locator algorithm. Its steps are proved (axis rule, kill rule, certification rule) ... What is missing is a termination proof: that a landing place exists in (sqrt q, q] for every q. That termination proof is the proof of step 8; nothing else about the walk is open." (L124-132). What happened: recorded as the last section of the document; the earlier Verdict (L81-88) is left in place above it.

### e. CLOSINGS

1. The keep rule: "keep is impossible" (L84). Class (i): "keep | any set | 2-3 | 0 | 0 | 0 of 9" (L22), "keep 0 under every anchor set" at machine 31 (L30-31); with the argument at L42-44.
2. The free rule: "free is waste" (L84). Class (i): "free finds nothing carry1 does not and expands ten to twenty times as many nodes" (L47).
3. The walk as a locator (Verdict): "the walk certifies rather than locates ... No rule was found that produces a destination the anchors did not already contain" (L85-88). Based on the network's own results. Reversed by the owner at L124-132 ("wrong in emphasis").
4. The caustic knowledge: "Honest reading: for a gear h above g, 'before h's first strike after g^2' means 'no multiple of h in the column', so the caustic knowledge for those gears is the divisibility check in other words ... The families package the checks; they do not replace them." (L74-77). No refuting instance; closed by re-description. Nearest class (iii).
5. "All reached" by going deeper. Class (i): "Machine 13 to depth 8: still 5 of 9 (17, 71, 101, 107 never reached)" (L93-94); and argued, "a closed loop with no entry, so both stay unreached at every depth" (L114).
6. Reaching every twin by anchors: "To reach every twin the anchor set would have to contain a known-open column in every class modulo every product of missing gears, which is the machine-open set itself" (L120-122). No refuting instance beyond the tables; closed by identification with "the machine-open set itself". Nearest class (iii).
7. Everything about the walk except termination: "nothing else about the walk is open" (L132). Owner's statement.

### f. LOOSE ENDS

1. "What is missing is a termination proof: that a landing place exists in (sqrt q, q] for every q. That termination proof is the proof of step 8" (L130-132). See documents 6-8 of this lane for what follows.
2. The four unreached twins at machine 13 (17, 71, 101, 107) and "25 of the 30" at machine 31 (L94, L115-116): no further anchor family is proposed.
3. Machine 31 was run at "depth 3, node cap 300,000" (L30) and "free explodes at the cap" (L32-33).
4. "No rule was found that produces a destination the anchors did not already contain" (L87-88): stated as an absence, nothing follows.

### g. CONSTRUCTION ARGUMENTS

1. Why keep fails: "The start pair is already certified for all gears but two, and a flip that carries all of them needs an axis divisible by their product; no anchor sits there. Knowledge cannot be carried whole; it is dropped and re-acquired at landing places." (L42-44).
2. Why caustic anchors are cheap: "one caustic column is known open to many gears at once" (L49).
3. The +2 offset: "the candidate sits at +2 columns after the square, where 5 and 7 are excluded by class and g by distance" (L78-79). Stops at L74-77: "the column is known open to every gear exactly when its two members are checked prime gear by gear. The families package the checks; they do not replace them."
4. Reachability: "A twin t lands certified only if the final flip carries every gear its own anchor knowledge K(t) lacks, so the previous node must sit in the class -t - 2 modulo M(t) ... The anchors live near the squares ...; the required class is empty of anchors as soon as M(t) is large" (L97-101). Stops at L120-122: "which is the machine-open set itself."
5. The closed loop: "101 and 107 are each other's only option for 5 and 7 (101 + 107 + 2 = 210), and neither has 5 and 7 from anywhere else" (L113-114).
6. The walk as an algorithm: "Its steps are proved (axis rule, kill rule, certification rule)" (L127-128). Stops at L130-131: "What is missing is a termination proof: that a landing place exists in (sqrt q, q] for every q."

---

## 6. research/proof/walk_parts.md (lines 1-262 read, whole file)

Header: "The walk in parts (owner, 2026-09-13)" (L1). Kernel files named: "proofs/MirrorWalk.lean (round 45) and proofs/MirrorWalkParts.lean (round 46), both built, 0 sorries, axioms propext / Classical.choice / Quot.sound only" (L6-7); "proofs/MirrorWalkSettle.lean (round 47, built, 0 sorries, standard axioms)" (L86); "proofs/MirrorWalkRepair.lean, round 48" (L194).

### a. OBJECTS

1. Home: "Home (-1, 1): open to every gear" (L11).
2. Gear pair: "A gear pair (g, g+2), both prime: open to every prime gear other than its two members" (L12).
3. A twin in a window: "(t, t+2) in a window: open to every gear up to q" (L14).
4. Axis: "a multiple k M of the product M of a gear set S containing 2 and 3; the pattern of S is symmetric about every such multiple" (L19-20).
5. Step (flip): "A step from the column n about the axis a lands on flip a n = 2a - n - 2, the left member of the mirror image" (L20-21).
6. Slide: "Two steps compose to a slide: flip a (flip b n) = n + 2(a - b)" (L23).
7. Carried gear: "a gear dividing the axis product 2a" (L27).
8. The landing law: "h strikes the landing of the step about a from n iff 2a = n + 2 (mod h) ... or 2a = n (mod h)" (L29-31).
9. A walk and its alternating sum: "A walk about a_1, a_2, ... ends at 2A - n - 2 (odd length) or n + 2A (even), A the alternating sum" (L41-42).
10. The target zone: "A landing (12m - 1, 12m + 1) with 12m + 1 < P^2, the gear set holding every prime of [5, P), and every gear not dividing 12m missing both members" (L49-50).
11. The carry cap: "the distinct primes a walk carries all divide A, so their product is at most A" (L52-53).
12. The joint step: "one axis k M inside the window that settles every remaining gear at once" (L62-63).
13. The origin lever: "a landing L is open to h if some column v open to h has h dividing L + v + 2; L is then the flip of v about the axis (L + v + 2)/2, which h divides" (L90-91).
14. The stride: "moving the axis by j D units moves the landing by 2 j D M" (L115); "a stride equal to the product of the gears already settled" (L122-123).
15. The greedy settle walk (unrestricted sequential walk): "start at the zone start k_0; for each gear h = 5, 7, 11, ... in turn, if the current landing is struck by h move by the stride D (the product of the gears already settled), trying j = 0, 1, 2; then D := D h" (L145-147).
16. THE REPAIR WALK: "Origin: the zone start. Rule, the same at every step: take the smallest gear striking the current column and move forward by the smallest amount that clears it. Stop when no gear strikes." (L185-187).
17. L(q): "the painted run at the zone start" (L206-207).
18. The gear-selection rule space: "origins home, the gear pairs (5, 7) .. (101, 103), the largest pair below q; extra gears none, {q}, {p-}, ...; multiples 1 .. 12, q, p-, the first above q. 700 rules on the 426 machines 11 .. 3000, plus 288 q-dependent rules" (L218-221).
19. The owner's spiral: "Phase 1, the spiral: from home (-1, 1), one flip per gear, k = 1, the mirror set {2, g} for g = q, then the next lower gear, down to 3, directions alternating up, down, up, ..."; "E(q) = -1 + 4 (q - p' + p'' - p''' + ... +- 3)"; "Phase 2: one more flip of 2 or 3 (up or down) lands on a twin" (L242-249).

### b. EXACT LAWS

1. "Home (-1, 1): open to every gear. PROVED [MirrorWalk.home_open]" (L11).
2. Gear pair open to every other prime gear: "PROVED [MirrorWalk.pair_open]" (L12-13).
3. The flip: "PROVED (definition) [MirrorWalk.flip]" (L21-22).
4. Two steps slide: "PROVED [MirrorWalk.flip_flip]" (L23).
5. Carried gears: "PROVED [MirrorWalk.flip_carries, openTo_flip_iff]" (L27-28).
6. The landing law: "PROVED [MirrorWalk.struck_flip_iff]" (L29-32).
7. One class per side: "for a prime h not dividing 2M, two axes k M, k' M whose landings are both struck on the same side by h have k = k' (mod h). PROVED [MirrorWalk.same_class_of_struck]" (L33-34).
8. One gear never blocks a step: "among any three consecutive multiples k0 M, (k0+1) M, (k0+2) M some axis lands the origin on a column open to h. PROVED [MirrorWalk.exists_axis_open]" (L35-37).
9. Walk end: "the end is open to exactly the gears dividing 2A that the origin was open to. PROVED [MirrorWalk.walk_eq, openTo_walk_iff]" (L41-43).
10. From home: "every walk lands on (2A - 1, 2A + 1), open to every gear dividing A. PROVED [MirrorWalk.walk_home_odd, walk_home_even, landing_open_of_dvd]" (L44-45).
11. Target zone: "is a twin prime pair. PROVED [MirrorWalk.landing_twin]" (L49-51).
12. Carry cap: "a landing inside the window (2A + 1 <= q^2) carries at most the primes whose product is at most q^2 / 2. PROVED [MirrorWalk.carried_product_le, carried_product_le_window]" (L52-54).
13. The joint step: "OPEN" (L82). "For two gears this follows from the two one-gear statements and the Chinese remainder theorem within h h' consecutive multiples" (L65-66).
14. "PROVED [anchor_certifies]" (L90).
15. Origin lever, measured (table L99-105): gears certified by some origin "3 of 9" (q = 31), "4 of 24" (101), "14 of 77" (401), "22 of 167" (1009), "40 of 429" (3001); largest certified 13, 23, 103, 317, 877.
16. "PROVED [openTo_add_of_dvd]"; "PROVED [flip_stride]"; "PROVED [exists_axis_open_stride]"; "PROVED [settle_two]: distinct primes h, h' >= 5 not dividing 2M: some axis k M with k_0 <= k <= k_0 + 2 + 2h lands the origin on a column open to both" (L114-121).
17. Sequential settling of r gears: "r gears are settled one after another within 2 (1 + h_1 + h_1 h_2 + ... + h_1 ... h_(r-1)) multiples of M" (L124-125). No kernel name is attached to the r-gear form. Cost table L128-134: gears settleable inside the zone 1, 2, 3, 5, 5 at q = 11, 31, 101, 401, 1009.
18. Unrestricted sequential walk, measured: "Machines 11 to 3000 (426): the final landing lies inside the window at 236, outside at 190. Moves per walk: mean 2.5, at most 9" (L151-152).
19. Sequential variants, measured: "none is consistent; the best is the baseline (236 of 426)" (L181-182).
20. The repair walk, measured: "Machines 11 to 20000: lands on a twin inside the window at 2258 of 2258. Steps: mean 6.4, maximum 41 (q = 13007). Largest move: 2 columns. Open columns passed over by a move: 0." (L189-190).
21. The repair walk's parts, "proved (kernel proofs/MirrorWalkRepair.lean, round 48)": "clear_step: a prime gear h >= 5 striking column k misses k + 1 or misses k + 2"; "a step never passes a column open to the machine"; "reach_first_open: ... reaches an open column at or below t"; "landing_twin: that column, if below q^2, is a twin prime pair" (L194-203).
22. L(q), measured: "mean 8.7, max 55 to 20000, against zones of millions" (L207). (The document also gives "Steps: mean 6.4, maximum 41" at L189; both figures are as written.)
23. Gear-selection search, measured: "No rule is perfect. The top scores (0.70: origin (11, 13), gears {5, 7}, k = 5) are artefacts" (L223); "The rules whose landing moves with q ... land on a twin at 44 to 54 of 426 machines. A random column near 12q is a twin at 0.068; these rules score 0.10 to 0.13" (L227-229).
24. The spiral, checked on machines 5 to 5000: "the endpoint E(q) sits between 1.4 q and 2.7 q (mean 2.01 q)" (L251); phase 2 "within 6 of E ... at 8 of 8 machines to 29, 7 of 15 to 100, 47 of 143 to 1000, 113 of 501 to 5000" (L253-254); "the distance to the nearest twin grows with q (mean 3.2, 7.7, 16.2, 22.6 ...; median 14 overall, largest 100 at q = 5000)" (L254-256).
25. Closing move against the status of q, machines 5 to 5000: "30 of 125 left-member machines, 41 of 125 right-member, 124 of 417 isolated (all near 30 percent)" (L262).

### c. UNEXPLAINED REGULARITIES

1. The repair walk "lands on a twin inside the window at 2258 of 2258" for machines 11 to 20000 (L189). The document: "its termination inside the window is exactly the one open statement" (L208-209).
2. The repair walk's length stays small: "Steps: mean 6.4, maximum 41" (L189); "L(q) (mean 8.7, max 55 to 20000, against zones of millions)" (L207). No mechanism given.
3. The spiral endpoint "sits between 1.4 q and 2.7 q (mean 2.01 q)" on machines 5 to 5000 (L251). The document says "by construction" (L252); the range itself is checked, not derived.
4. The spiral's closing flip works at "8 of 8 machines to 29" (L254). Reason given: "twins are dense near 2q there" (L257-258).
5. The closing move is "all near 30 percent" in every class of q (L262).
6. The unrestricted walk stays inside "at 236" of 426 (L151); "The same final k for whole runs of machines (293 to 353)" (L169). The second has a reason given (L169-170).
7. Gears repaired over all walks: "5: 4478, 7: 2526, 11: 1626, 13: 1333, 17: 740, 19: 623, 23: 463, 29: 364, 31: 287, 43: 234" (L191-192). No comment in the document on the list.

### d. OWNER'S WORDS

1. "Owner's direction: no counting. Stick to the mechanism of the walk: the origin pair, the rules for taking steps, the actual landing of each step, how each landing relates to its last step, and the target zone. Each part gets its own proof; the walk is not proved as one object." (L3-5). Followed through: Parts 1-5 each proved in the kernel (L9-54); standing table L71-82 with one row "OPEN" (the joint step).
2. "Both levers (owner, 2026-09-13): the origin lever and settling gears one after another" (L84). Followed through (MirrorWalkSettle.lean). Outcome: origin lever "The origins certify the small gears ...; the large gears are left to the landing law" (L107-109); settling "stays inside the zone for the first two to five gears only" (L136-137).
3. "Owner: if the steps are not restricted to the window, does the sequential walk land on a pair inside the window?" (L144-145). Followed through (greedy settle walk, machines 11 to 3000). Outcome: "So the answer is no: unrestricted, the sequential walk lands inside the window at about half the machines and, once out, stays out." (L172-173).
4. "Owner: do not rule the sequential walk out; look for a consistent origin type with a consistent per-step rule (step count may vary)." (L178-179). Followed through: variants tested ("none is consistent", L181-182), then THE REPAIR WALK: "2258 of 2258" (L189), parts proved (L194-203). What is left: "that it stops before the window's end" (L205).
5. "Owner: mirrors are transport; build the origin pair and the mirror's gear set from the machine's knowledge (twins live in the 6k class, the landing must fall in (q, q^2], q strikes only at q^2, the target is the first twin after q); look for one flip, with the right gears added to 2 and 3 (q, or the gear before q), that always lands on a twin in the window." (L214-217). Followed through (gear_selection.py, 700 + 288 rules). Outcome: "No rule is perfect" (L223); "A one-flip rule that always lands on a twin would have to carry every gear, and the carry cap forbids that inside the window" (L237-238).
6. "The owner's spiral (found by hand on the flip explorer, machines 5 to 23; 2026-09-13)" (L240), described at L242-249. Followed through (checked on machines 5 to 5000). Outcome: "phase 1 lands inside the window by construction at every machine"; phase 2 "at 8 of 8 machines to 29 ... 113 of 501 to 5000"; "at larger machines the closing step needs a scan of growing length" (L251-258).
7. "Closing move against the status of q (owner, 2026-09-13)" (L262). Followed through. Outcome: "whether q is the left member of a twin (q+2 prime), the right member (q-2 prime) or isolated does not fix the closing move" (L262).

### e. CLOSINGS

1. The joint step by settling gears one after another. Class (i)/(ii): table L128-134 (at q = 401 "5" gears settle and "the next one needs 181032" against a zone of 13366); "the exact reason it stops is the product" (L138-139). The joint step itself is left OPEN, not closed.
2. The origin lever as a way to certify all gears. Class (i): table L99-105 ("40 of 429" at q = 3001); reason given in count form, "the origins number about q / ln^2 q against h - 2 classes" (L108).
3. The unrestricted sequential walk. Class (i): "First outside cases: q = 293, 347, 349, 353 all end at k = 50,708,377,339,650" (L154); argued "It cannot come back: the column's class modulo the product is fixed" (L166-167); "So the answer is no" (L172). Reopened by the owner at L178 ("do not rule the sequential walk out").
4. Variants of the product-stride walk. Class (i): "none is consistent; the best is the baseline (236 of 426); every variant leaves when a gear strikes after the stride has passed the window" (L181-183).
5. A one-flip rule from the machine's gears. Class (ii) with (i): "the carry cap forbids that inside the window" (L238), carry cap PROVED (L52-54); data "44 to 54 of 426 machines" (L228). Also compared with a rate: "which is the random rate times the factor the carried gears buy ... Nothing beyond the carried gears" (L229-230), class (iv) wording.
6. The top-scoring fixed-axis rule. Class (i): "lands on one fixed column, here (2087, 2089), a twin, and 'succeeds' exactly while that column lies inside the window (46 < q < 2087), then fails forever" (L224-226).
7. The spiral's closing flip. Class (i): "7 of 15 to 100, 47 of 143 to 1000, 113 of 501 to 5000" (L254); with a density reason, "twins are dense near 2q there" (L257-258).
8. The closing move as a function of q's status. Class (i): "30 of 125 ..., 41 of 125 ..., 124 of 417" (L262); "the closing distance is the twin gap there, not a function of q" (L262).
9. The in-window cases of the unrestricted walk: "In those cases the walk is the seeing rule in disguise" (L161-162). Closed by re-description; nearest class (iii).

### f. LOOSE ENDS

1. The joint step: "What is not yet a theorem: one axis k M inside the window that settles every remaining gear at once" (L62-63); "the joint statement over all remaining gears within the window is the open part" (L66-67); "The joint step for all gears at once remains the open part, now with its per-gear cost proved" (L139-140).
2. The repair walk's termination: "What is left, as a property of this walk: that it stops before the window's end, i.e. that the first column above q open to every gear lies below q^2" (L205-206).
3. The origin lever with twins as origins: "a walk that hops through known twins certifies the final landing for the union of what each visited origin can carry ... the carry cap applies per origin, not to the union" (L92-95). The table tests only "the origins available without search (home and the gear pairs below q)" (L96-97).
4. The spiral: "at larger machines the closing step needs a scan of growing length" (L258). Nothing follows in this document.
5. The r-gear sequential settle bound (L124-125) is stated in prose after settle_two; no kernel name is given for it.

### g. CONSTRUCTION ARGUMENTS

1. One gear never blocks a step: "(the three landings sit in three distinct classes mod h, and at most two classes are struck)" (L117-118); kernel exists_axis_open (L35-37). Complete for one gear.
2. Carried gears keep openness: "a gear dividing the axis product 2a finds the landing open iff it found the origin open" (L27-28). Complete.
3. The landing's fate per gear: "The landing's fate for each gear is one congruence between the axis product and a member of the origin" (L31-32). Complete per gear.
4. The carry cap: "the distinct primes a walk carries all divide A, so their product is at most A, and a landing inside the window (2A + 1 <= q^2) carries at most the primes whose product is at most q^2 / 2" (L52-54). Complete.
5. Carried or settled: "Every gear the landing must be open to is handled in one of two ways ...: carried ... or settled by the landing law ... The carry cap says the carried set is small; the one-gear theorem says each remaining gear is settled by the choice of k within three consecutive multiples." Stops at L62-67: "What is not yet a theorem: one axis k M inside the window that settles every remaining gear at once ... the joint statement over all remaining gears within the window is the open part."
6. Settling in sequence: "the stride must be a multiple of each settled gear so they stay settled, and coprime to the new one so its three landings are distinct classes" (L123-124). Stops at L136-139: "stays inside the zone for the first two to five gears only: the stride is the product of the settled gears and the zone grows as q^2 ... the exact reason it stops is the product."
7. The origin lever: "Every known twin, every gear pair and home is such a v for the gears it is open to ... the certified set is no longer the divisors of one axis sum but the union over origins, and the carry cap applies per origin, not to the union" (L91-95). Stops at L107-109: "a gear h is certified iff some origin sits in the class -L - 2 mod h, and the origins number about q / ln^2 q against h - 2 classes); the large gears are left to the landing law."
8. The unrestricted walk cannot return: "The landing there is unstruck by every gear up to q but far above q^2, so nothing says it is prime. It cannot come back: the column's class modulo the product is fixed, and the class's representative in the window is the one it did not land on." (L165-168).
9. The repair walk's step: "a prime gear h >= 5 striking column k misses k + 1 or misses k + 2 (its two teeth cover at most two of any three consecutive columns). So a step is always 1 or 2." (L196-197); "a step never passes a column open to the machine" (L198-199); "So the repair walk from the zone start stops at the first column above q that no gear strikes" (L201-202). Stops at L205-206: "What is left ...: that it stops before the window's end, i.e. that the first column above q open to every gear lies below q^2."
10. A one-flip rule: "A one-flip rule that always lands on a twin would have to carry every gear, and the carry cap forbids that inside the window" (L237-238).
11. A q-free axis: "a rule whose axis does not depend on q lands on one fixed column ... and 'succeeds' exactly while that column lies inside the window ..., then fails forever" (L224-226).
12. The spiral lands in the window: "Each flip moves by 2 M = 4g, so the spiral ends at E(q) ..., the alternating sum of the odd gears, four times, from home" (L244-248); "phase 1 lands inside the window by construction at every machine, using every gear once, no test of anything" (L252-253). Stops at L256-258: "the closing flip works for the small machines because twins are dense near 2q there; at larger machines the closing step needs a scan of growing length."

---

## 7. research/proof/walk_path.md (lines 1-592 read, whole file)

Header: "Branch W.a - THE PATH TAKEN APART" (L1). Parent: "node R2.a (the machine feeds on itself, research/proof/self_feeding.md)" (L3).

### a. OBJECTS

1. The machine, column and strike: "The machine is `M = {5..q}` ... Column `k` carries the pair `(6k-1, 6k+1)`. Gear `g` **strikes** `k` iff `g | 6k-1` or `g | 6k+1`, i.e. iff `k = +-u_g (mod g)` with `u_g = 6^{-1} mod g`" (L28-30).
2. k_0: "`k_0 = (q^2-1)/6` is the column carrying `q^2`" (L32).
3. The path, the landing, L, the offset: "The **path** is the sequence of columns `k_0, k_0+1, ..., k_0+L`, where `k_0+L` is the first opening at or after `k_0` (the **landing**); `L` is the **walk length**. Columns are indexed along the path by the **offset** `i`" (L32-35).
4. A gear on the path: "each gear contributes exactly **two arithmetic progressions in `i`, of common difference `g`, whose two phases are `d_g = 2 u_g` apart and are fixed by `q^2 mod g`, i.e. by `q mod g`**" (L44-45).
5. The part inventory A-K (table L54-66): A the tooth rule, B the two arcs, C the start phase (W1), D the square gate (W2), E the anchor's fixed pattern, F the transfer gears, G the layer/shadow law, H the gear-5 lock, I the merge law, J the chain law, K the character constraint.
6. d: "the path starts ON a tooth of the top gear, whose next strike is `d = 2u_q mod q` offsets on" (L58).
7. What counts as a rule: "(i) a statement about positions or residues, not a rate; (ii) an exact exception count over a stated range; (iii) uniform in `q`. A density, a fitted curve or an average is not a rule." (L73-75).
8. lambda(i): "`lambda(i) = sum_g 2 chi_g(i)/(g-1)` with `chi_g(i)` = the number of the two targets `-6i, 2-6i` that are nonzero quadratic residues mod `g`" (L101-102).
9. Depth, smallest striker, letter, word, sole striker: "3.299 strikes per path column" (L269); "smallest-striker letters" (L272); "sole strikers: median 3, max 36" (L275); a path's "word" (L404).
10. The bucket vector: "`b_g(i)` = offsets from the current column to gear `g`'s next strike" (L281); the "nearest-tooth gear" (L284); the "stopper gear at the landing" (L294).
11. The six {5,7} skeletons: "exactly **six** possible `{5,7}` skeletons, one per quadratic residue class mod 35. Each leaves the same 15 of every 35 offsets open" (L237-238).
12. FREE and REAL re-phasing: "moving the phase to any of the `g` classes versus moving `q mod g` to any of the `g-1` nonzero classes" (L316-317).
13. The layer nest and fusion count: "the **fusion count** (pieces joined by the largest gear that removes an interior survivor)" (L332).
14. The minimum blocking set: "the **minimum blocking set** of the path (exact branch and bound for `L <= 40`, greedy above, 667 paths)" (L339-340).
15. Left extension and the containing stretch: "the path is the **right tail** of a maximal blocked stretch"; "left extension `e`" (L345-348).
16. Tooth-start walks: "walks under `{5..q}` started from up to 150 tooth columns of gear `q` inside its own window" (L362-363).
17. The quadratic-residue sub-torus: "each gear's phase is confined to `(g-1)/2` of `g` classes - the sub-torus of density `prod (g-1)/2g` (0.008 over the first six gears alone)" (L459-460).

### b. EXACT LAWS

1. Part A, the tooth rule: "**PROVED**, kernel (`TwoTeeth.kill_period`, docs/proofs/02)" (L56).
2. Part B, the two arcs: "**PROVED**, kernel (`TwoTeeth.kill_spacing`, `AnchorChain.neighbour_of_hit`)" (L57).
3. Part C, the start phase (W1): "`k_0 = -u_q (mod q)` ... **PROVED** (elementary, self_feeding N1); the consequence *`L < d`* is **MEASURED** (1 exception in 667, `q = 53`)" (L58).
4. Part D, the square gate (W2): "**PROVED given `L < d`** (self_feeding N2); rests on C's measured half" (L59).
5. Part F, the transfer gears: "the admissible carriers are exactly `{7,17,31}` ... **PROVED** (self_feeding N3, elementary congruence)" (L61).
6. Part G, the layer/shadow law: "**PROVED**, kernel (`Gear.R_eq_zero_of_below_sq`, docs/proofs/15)" (L62).
7. Part H, the gear-5 lock: "**PROVED** (node 5g, five-case proof)" (L63).
8. Part I, the merge law: "**PROVED**, kernel (`MergeLaw.interior_gap_mod`, docs/proofs/05)" (L64).
9. Part J, the chain law: "**PROVED**, kernel (`AnchorChain.chain_law`)" (L65).
10. The sweep: "every prime `q` = 5..20000 (2,260 paths, 88,677 path columns)" (L183); "Landings: all 2,260 verified twin pairs by deterministic Miller-Rabin"; "Walk length over the sweep: min 1 (only `q = 5`), median 25, max **402 at `q = 8699`**" (L193-195).
11. N-W1 (the anchor's two path patterns): "For every prime `q >= 7`, gear 5 strikes the path at the offsets `= 1` and `= 4 (mod 5)` when `q = +-1 (mod 5)`, and at `= 1` and `= 3 (mod 5)` when `q = +-2 (mod 5)` ... Exceptions over 2,259 paths: **0**" (L411-414). Mechanism given at L464-467.
12. N-W2 (the length residue law): "`L != 1 (mod 5)` always, and `L mod 5 in {0,2,3}` when `q = +-1 (mod 5)`, `L mod 5 in {0,2,4}` when `q = +-2 (mod 5)`; and `L >= 2` for every `q >= 7`. Exceptions over 2,259 paths: **0**" (L416-418).
13. N-W3 (the fifteen-class law): "`L mod 35` lies in the 15-element set fixed by `q^2 mod 35` ... Exceptions over 2,258 primes `q >= 11`: **0**" (L420-421); sets at L241-248.
14. N-W4 (the offset character law): "it requires `-6i` or `2 - 6i` to be a quadratic residue mod `g`. Exceptions over `q = 5..499`, all gears, offsets `< 80`: **0**" (L423-425). Consequence measured: "Spearman 0.9985, values within 2%" (L426). Landing histogram as written: "0 landings on the 8 highest-lambda offsets, 500 on the 8 lowest" (L159, L427) and "the eight of highest `lambda` (16, 46, 71, 51, 41, 56, 79, 31) take **1**" (L225).
15. P4 gate: "every gear other than `q` striking offset 0 is `+-1 (mod 8)` ... **0 exceptions in 2,260 paths** (classical; recorded as a gate, not a finding)" (L211-212).
16. N-W5 (the top gear does not shape its own path): "The top gear is the smallest striker of no column of its own path except offset 0 ... Exceptions over 2,260 paths: **0**, *including* `q = 53`" (L429-431). Mechanism given at L469-475; said to be "from the layer law" (L530).
17. Square-gate cases: "The top gear is the smallest striker of offset 0 at 451 of 2,260 paths, exactly the square-gate cases (`q^2-2` prime, 20.0%)" (L252-253).
18. Part G on the path, measured: "9,690 of the 88,677 path columns (10.93%) have their smallest striker above `sqrt(q)`; **1,995 of 2,260 paths (88.3%) contain at least one such column** ... The walk under gears `<= sqrt(q)` alone equals the true walk at only 463 of 2,258 primes ...; under gears `<= q/2` at 1,664 of 2,258" (L259-263).
19. The blocker sequence, measured: "depth histogram 1: 11,559 (13.0%), 2: 20,970, 3: 19,566, ..."; "**both members struck by different gears 62,982 (71.0%)**" (L270-277).
20. The bucket vector, measured over 19,410 steps: "the distance to the nearest tooth is **1 at 18,734 steps, 2 at 639, 3 at 33, 4 at 3**" (L286); at the landing "its smallest entry is 1 at 2,239 of 2,260 paths and 2 at the remaining 21, never more, and every distance-2 landing is `= 2 (mod 5)`" (L290-291); "distance `>= 3` is forbidden by the alignment law, docs/proofs/04" (L292); top gear "the farthest of all gears at the landing at 49.4% of paths and in the farthest decile at 91.0%" (L297-298).
21. N-W8 (sensitivity is exactly the sole strikers): "Re-phasing one gear shortens `L` only if that gear is a sole striker of a path column (0 of 13,861 cells otherwise), and a gear has no lengthening phase only if it is a sole striker (0 of 155 cells otherwise)" (L443-445); table L304-310; "every gear of the machine has **some** phase that changes `L` | 13,861 | 0" (L306).
22. N-W7 (the character constraint priced): "max `L` over phases, mean over cells | **39.18** | **33.93**" (L322); "**13.4% of the reachable maximum walk length at the top**" (L325).
23. The layer nest, measured: fusion count "**2 at 2,234 paths and 3 at 25**, never 4 or more" (L333); minimum blocking set "min 1, median **9**, max **43**; `mincov / L` median 0.45; it equals the set of sole strikers at only 7 of 667 paths" (L340-341).
24. The path inside its stretch, measured: "`k_0 - 1` is open ... at **73 of 2,260 paths (3.2%)**"; "left extension `e`: median 26"; "`e/(e+L)`: median **0.487**" (L347-349).
25. N-W6 (the square start is a long start): "median percentile 0.600 over 412 machines, mean ratio 1.243, and length-1 walks occur at 4.80% of tooth starts and at **none** of the square starts" (L434-436).
26. L by q^2 mod 35, measured (table L375-382): medians 30, 27, 27, 27, 22, 24. "A spread of 1.36x in the median and 1.19x in the mean, with **no rule**" (L384).
27. Interactions used, counted over 667 paths: "gears striking two or more path columns ... number median **8**, max 79, i.e. a median of **2.9% of the machine**"; "The merge law is used exactly once per path: ... a **two-piece fusion at 2,234 of 2,259 paths** and a three-piece fusion at 25" (L498-502).
28. The first unproven interaction, as stated: "for every prime `q`, the `2 pi(q)` progressions do **not** cover a run of `d = 2u_q` consecutive offsets starting at offset 1" (L521-522). Status: "W1's measured half `L < d`" (L524).

### c. UNEXPLAINED REGULARITIES

1. L < d: the walk "lands on a twin before that gear's next tooth at every prime from 59 to 4999 (one exception, 53)" (L8-9); "**MEASURED** (1 exception in 667, `q = 53`)" (L58). Named "the first unproven interaction" (L517).
2. The fusion count is "**2 at 2,234 paths and 3 at 25**, never 4 or more" (L333). Cross-referenced to R3.h, "reached here from the walk side" (L334); no mechanism given here.
3. "the bucket vector's smallest positive entry never exceeds 4 anywhere on any path" (L287). No mechanism given for the bound along the path.
4. L by q^2 mod 35: "A spread of 1.36x in the median ..., with **no rule**: the ordering does not follow the first open offset of the skeleton ... nor the count of early open offsets" (L384-386).
5. N-W6 beyond its first-column part: square starts sit at "median percentile 0.600", "ratio 1.243" (L368-370). The document derives only the length-1 part from gear 5 ("That one line is N-W1, N-W2 and half of N-W6", L467).
6. N-W7: "the half it cannot reach is the half that makes long walks" (L441). The price 39.18 against 33.93 is measured; why the unreachable half is the long half is not derived.
7. "`k_0`'s position in its own stretch, `e/(e+L)`: median **0.487**" (L349).
8. "the layers at which the survivor set's largest gap reaches the lower machine's own record `F_g` are gears 5 and 7 only" (L336-337). "noted, not re-derived" (L337-338).
9. The top gear is "the farthest of all gears at the landing at 49.4% of paths and in the farthest decile at 91.0%" (L297-298); its own entry "median 4,034 and minimum 1" (L295-296).
10. The minimum blocking set: "median **9**, max **43**; `mincov / L` median 0.45" (L340).
11. "**both members struck by different gears 62,982 (71.0%)**" and "mean depth 3.30" (L277, L477-478): "the machine has three strikers per column to spare and still stops after 25 columns" (L480-481).

### d. OWNER'S WORDS

1. "The lead being followed (the owner's): the walk from `q^2` under `{5..q}` starts on a tooth of the top gear, is struck by it exactly once, and lands on a twin before that gear's next tooth at every prime from 59 to 4999 (one exception, 53)." (L7-9). Followed through: this whole branch. Outcome: "**FACT, not a route.**" (L560); the lead's measured half is named as "the unbounded-order joint covering statement `L < d`, which is W1's measured half and is twin-Bertrand at scale `q/3`" (L565-566).
2. "The owner's organising question for this branch, verbatim: 'How does the machine build the path, what parts of the machine contribute to the shape of the path, are those parts of the machine measured individually and understood and proven, and if they are, then work on figuring out how to prove their interactions' involvement in the path-shape.'" (L11-16). Followed through: part inventory with status (L50-66), parts one at a time (2.1), mechanism (section 4), interactions (section 5). Outcome: "a complete answer to the owner's two questions: the parts are order-one and proved ..., the interactions the path uses are counted ..., and the first unproven interaction is named exactly" (L561-565).
3. "Recorded as a measured tendency, not a rule, per the project's standing direction" (L386-387). The direction is cited without naming the owner.

### e. CLOSINGS

1. L < d, the joint covering statement: "which is W1's measured half and is twin-Bertrand at scale `q/3`" (L566); "the tree's own verdict on the counter ladder ... is the same wall, met here from the walk" (L525-528). Class (iii).
2. The branch as a route: "**FACT, not a route.**" (L560); "the branch adds no length lever" (L568). Reason given from the branch's data: "whose certificate has median size 9 and unbounded growth, and 88% of paths need a gear above `sqrt(q)`" (L570-571). Class (i) data, plus the family label "the same family as the gear-5 lock, the corridor law and the slot rule" (L573-574), class (iii).
3. "`L` from the residue class of `q` at any fixed modulus." Class (i): "The six `{5,7}` skeletons give a 1.36x spread in median `L` with no rule: the ordering follows neither the first open offset nor the count of early open offsets" (L581-583); with the label "This is escape-distance 1 again" (L583).
4. "Truncating the machine." Class (i): "The walk under gears `<= sqrt(q)` is the true walk at 463 of 2,258 primes and under gears `<= q/2` at 1,664 of 2,258; 88.3% of paths have a column only a gear above `sqrt(q)` blocks" (L584-586).
5. "The top gear as a shaper." Class (i) and (ii): "N-W5 closes it: the top gear's only act is offset 0" (L587); 0 of 2,260 (L431) and the argument at L471-475.
6. "`k_0` as a distinguished position inside its stretch." Closed on medians: "`k_0` sits at median 0.487 of the blocked run it falls in and the run reaches back a median of 26 columns ... nothing about the stretch is special" (L588-590). Class (i)/(iv).
7. "Order-one prediction of `L`." Class (i): "The minimum blocking set has median 9 and max 43 and is almost never the sole-striker set" (L591-592).
8. An order-k interaction law: "the covering cannot be reduced to a bounded initial segment of the machine" (L514-515); "no composition of the proved pairwise laws reaches" it (L525). Class (i) by the two measurements at L512-515.
9. The offset-0 strikers: "classical; recorded as a gate, not a finding" (L212). Class (iii).
10. The closing rule of the branch (pre-registered): "Restating the tooth rule, ... W1-W4, the layer law or the Hardy-Littlewood count is **not** a finding: it is noted in one line and the sub-question stops. In particular, if a sub-question reduces to ... any other quadratic-reciprocity class statement, it is named in one line as classical and only its *machine* consequence is pursued." (L75-79). A standing instruction to close by label, class (iii).
11. Stopper distance >= 3: "forbidden by the alignment law, docs/proofs/04 - noted in one line, not pursued" (L292-293). Class (ii), cited.
12. Gears 5 and 7 reaching their own record inside the path: "noted, not re-derived" (L337-338). Closed by cross-reference to R3.h.
13. The q^2 mod 35 tendency: "Recorded as a measured tendency, not a rule, per the project's standing direction" (L386-387). Nearest class (v) (no rule found; no refuting instance of a specific rule beyond the two orderings tried).
14. P12: "**BADLY POSED, replaced**: the first-strike multiset is injective across q, so the test is vacuous" (L166). Class (i).
15. P10: "**REFUTED as stated, CONFIRMED restricted**: gears 5 and 7 reach their own record inside the path; no layer above 7 does" (L164). Class (i).
16. P13: "**MEASURED, prediction wrong**: only 13.0% of path columns have depth 1, not more than half" (L167). Class (i).
17. P8, second half: "515 cells have NO lengthening phase" (L162). Class (i), with the mechanism at L312-314.
18. P14: "**CORRECTED**: the first unproven interaction is not the gear-5/free-gears order-2 statement (that is proved, N-W1 plus CRT) but the unbounded-order joint covering statement L < d" (L168).
19. Restatements "filed, not counted" (L449-453, L553-556): stopper distance, +-1 mod 8, T_all = q iff square gate, four-piece fusion never, gears 5 and 7 reaching their record, the hop-rate figures.

### f. LOOSE ENDS

1. N-W7 as a lead: "the character constraint is the first measured way in which the *real* machine is provably weaker than its counterfactual family, and it weakens it in the right direction (shorter maximal walks). That is a lead for the family work, not a bound." (L574-577). Not picked up in this document.
2. The joint covering statement L < d (L517-524): named as the first unproven statement; no next step is given.
3. The N-W4 gate was run on "`q` = 5..499", offsets below 80 only (L185, L424-425).
4. One-gear re-phasing was run on "`q` = 5..997 (166 paths, **13,861 gear cells**)" (L187); the no-lengthening recount on "`q <= 300`", "155 cells" (L310).
5. "78 paths hit the probe wall at `e = 128`" (L351): the left extension is truncated there.
6. The minimum blocking set is "exact branch and bound for `L <= 40`, greedy above" (L339).
7. The table row for q = 8699 has "(longest walk in range)" in the sole-strikers cell and "-" for the stopper (L401).
8. "the bucket vector's smallest positive entry never exceeds 4" (L287): no continuation.
9. The square gate (part D) is "**PROVED given `L < d`** ...; rests on C's measured half" (L59).
10. The landing histogram's count on the eight highest-lambda offsets is given as 0 (L159, L427) and as 1 (L225).

### g. CONSTRUCTION ARGUMENTS

1. The path is a function of residues: "each gear contributes exactly **two arithmetic progressions in `i`, of common difference `g`** ... the whole path is a function of the residue vector `(q mod g)_{g <= q}` alone" (L44-48).
2. The character constraint: "Because `q^2` is a quadratic residue mod every gear `g < q`, gear `g`'s phase pair is drawn from only `(g-1)/2` of the `g` possibilities. Equivalently gear `g` can strike offset `i` at all only if `-6i` or `2 - 6i` is a quadratic residue mod `g`." (L205-207); "The path from a square is therefore **not a generic walk**" (L460-461). Stops at L576-577: "That is a lead for the family work, not a bound."
3. The anchor's forced strike: "`q^2 = 1` or `4 (mod 5)` and the two targets at offset 1 are `-6 = 4` and `-4 = 1`, so whichever of the two the square is, one of them is hit: **offset 1 is blocked for every `q`**" (L465-466). Carried to N-W1, N-W2, N-W3. Stops at L531: "None of them bounds a length."
4. The six skeletons: "Adding gear 7 (`q^2 = 1, 2` or `4 mod 7`) gives exactly **six** possible `{5,7}` skeletons ... Each leaves the same 15 of every 35 offsets open" (L237-238). Stops at L384-386 ("no rule" for the ordering of L by class).
5. The top gear cannot shape its own path: "`6k_0 = q^2 - 1 = -1 (mod q)`, so the path starts on a tooth and the next tooth is `d = 2u_q` on ... for `q` to be the smallest striker of a later column, that column's member must be `q m` with `m` free of primes below `q`, hence `m >= q + 2`, which is `d` further on again. So the top gear cannot shape its own path at all" (L469-474).
6. Two teeth cannot do three jobs: "a gear that is the sole striker of three or more path columns in three distinct classes mod `g` cannot both keep them blocked and block the landing with only two teeth, so its maximum over phases is `L` itself" (L312-314).
7. The path is a right tail: "`k_0` is always blocked (by `q`), so the path is the **right tail** of a maximal blocked stretch" (L345).
8. Why it stops: "The landing is the first offset that every one of the `2 pi(q)` progressions misses. The certificate that the columns before it are covered needs a median of **9** gears and up to 43 ..., and 11% of the covered columns are covered only by a gear above `sqrt(q)`. So the covering is genuinely high order and genuinely uses the large gears." (L483-486).
9. From the parts to L: "An order-`k` law ... can certify that a *given* set of `k` gears covers a run, but the run the path actually needs covered requires a minimum of median 9 and up to 43 gears, and that number grows with `L`" (L507-509). The exact stop, L517-525: "Everything of order one and order two on the list above is proved. The first statement on the way from the parts to `L` that is not proved is the **joint covering statement of unbounded order**: for every prime `q`, the `2 pi(q)` progressions do **not** cover a run of `d = 2u_q` consecutive offsets starting at offset 1. That is exactly W1's measured half `L < d`, and it is the first step in the chain that no composition of the proved pairwise laws reaches".
10. The distance-2 landings: "every distance-2 landing is `= 2 (mod 5)` (gear 5 owns a flank, N6/5g; distance `>= 3` is forbidden by the alignment law ...)" (L291-292). "noted in one line, not pursued" (L293).

---

## 8. research/proof/walk_transforms.md (lines 1-571 read, whole file)

Header: "W.t - Transformations of the path" (L1). "Branch of R2.a (the machine feeds on itself)" (L3). Overlap note: "branch W.a (`research/proof/walk_path.md` ..., run in parallel without contact) independently reached the offset-progression form of P5, the gear-5 forced phase and `L >= 2` of P2, and the quadratic-residue admissibility of P6. Those three are corroborated twice, by different code" (L15-18).

### a. OBJECTS

1. The orders of interaction: "**order 0** - the anchor `2,3,5` alone ...; **order 1** - one gear, through its proven per-gear pattern ...; **order 2** - a proven pairwise law ...; **order 3+** - needs the joint behaviour of three or more gears; **no proof on record**" (L27-33).
2. k_0: "`k_0 = (q^2 - 1)/6` - the column holding `q^2` (the walk's first column)" (L43).
3. dep(k) and ms(k): "`dep(k)` = the number of gears of `{5..q}` striking column `k`; `ms(k)` = the smallest such gear (0 if the column is open)" (L44-45).
4. The path P(q): "columns `k_0 .. k_0 + L - 1`, all blocked, with `k_0 + L` the landing (the first opening at or above `k_0`); `L = L(q)` is the walk length" (L46-47).
5. The section S(q): "columns `(p^2, q^2]`, i.e. `k_p + 1 .. k_0` with `k_p = (p^2-1)/6` - the new part of the machine's window, in the project's vocabulary" (L48-49).
6. The run-out: "`[k_0, k_1]`, `k_1 = (q'^2-1)/6` - where the path lives (above the window)" (L50).
7. The tooth arcs: "`c = 6^{-1} mod q`, `u_q = min(c, q-c)`, `d = 2c mod q` (the forward tooth arc), `q - d` (the backward tooth arc)" (L53-54).
8. The six representations: "(a) **blocked string** `B(k) = [dep(k) >= 1]` ...; (b) **depth string** ...; (c) **smallest-striker word** ...; (d) **hop sequence per layer** ...; (e) **anchor-30 cycle coordinate**: `k mod 5`, i.e. which of the three twin slots (`11|13` at `k = 2`, `17|19` at `k = 3`, `29|31` at `k = 0 mod 5`) the path crosses; (f) **mirror path**: the backward walk from `k_0` to the previous opening, length `L^-`" (L58-65).
9. What counts as a rule: "(i) a statement about positions or residues, not a rate; (ii) an exact exception count over a stated range; (iii) uniform in `q`. A density, a fitted exponent or an average is not a rule." (L127-128).
10. The offset transform: "`g strikes offset i iff i = i_lo or i = i_hi (mod g)`, `i_lo = (2 - q^2) 6^{-1} mod g`, `i_hi = -q^2 6^{-1} mod g`, `i_lo - i_hi = d_g`" (L227-228).
11. The quadratic-residue bar and the admissible set: "Gear `g` can strike offset `i` for *some* `q` only if `2 - 6i` or `-6i` is a nonzero quadratic residue mod `g`" (L238-239).
12. The square phase vector: "the walk's phase vector lies in the image of the squaring map - one part in `2^{pi(q)}` of the phase space" (L252-253).
13. Class A and class B: "class A (`q = +-1, +-11 mod 30`, 1,122 walks) ... class B (`q = +-7, +-13 mod 30`, 1,137 walks)" (L192-193).
14. The depth profile: "dip, plateau, spike" (L260, L422).
15. The forced square columns: "Column `k_0 - 6t^2` carries the member `q^2 - 36t^2 = (q-6t)(q+6t)`" (L291-292).
16. The twin-gap null: "`(ln q^2)^2 / (12 C_2)`" (L361).
17. Chains across levels: "20 chains from `q = 5..79`, 49 levels, `g` to 734,471" (L166).
18. A tight walk: "`L/d` above 0.4" (L80).

### b. EXACT LAWS

1. The run-out lemma: "On `[k_0, k_1)` an opening of `{5..q}` is exactly a twin column, because a number `n <= q'^2` with no prime factor `<= q` is prime or `q'^2`, and no prime lies in `(q, q')`" (L51-52); "certified twins by the window lemma" (L168).
2. P1 (pinned start slot): "For every prime `q > 5` the walk starts on the 29-31 slot if `q = +-1, +-11 (mod 30)` and on the 17-19 slot if `q = +-7, +-13 (mod 30)`; never on 11-13. **0 exceptions in 2,260 walks and 49 chain levels.** Order 0." (L384-386).
3. P2 (the anchor's fixed contribution): "Gear 5 never strikes offset 0, strikes offset 1 at every `q > 5` (hence `L >= 2`), and strikes exactly the offsets `1, 4 (mod 5)` (class A) or `1, 3 (mod 5)` (class B) ... **0 exceptions in 2,260 walks** ... Order 0." (L388-393). "Gear-5 share of the 88,677 path columns: **0.4025**, i.e. `2/5` exactly" (L194).
4. The 2/3 successor law: "`P(next letter = 5 | this letter is not 5) = 2/3` exactly, against the share 2/5" (L308); "Measured inside paths: **35,693 of 52,212 = 0.6836**" (L311).
5. The +1/-1 asymmetry: "Opening density at offset `-1`: 0.03230 against 0.00044 at `+1`" (L196-197).
6. T2 / the frame: "Exceptions to `k_0 = -c`, next strike at `+d`, previous at `-(q-d)`: **0 of 2,260**" (L212-213); arcs "`(2q+1)/3`" and "`(q-1)/3`" for q = 1 mod 6, "`(q+1)/3`" and "`(2q-1)/3`" for q = 5 mod 6 (L206-207).
7. P3 (one tooth per run): "`L < d` and `L^- < q - d`. **2 exceptions in 2,260 walks**: `q = 31` (backward, `L^- = 12` against `q - d = 10`) and `q = 53` (forward, `L = 27` against `d = 18`); none above `q = 53` ... the maximum of (path)/(arc) over all walks is 1.5000 short against 0.7692 long. Order 1 for the frame; the inequality itself is order `pi(q)`." (L395-400).
8. P4 (the unique sole-striker tooth): "**0 exceptions over 337,011 teeth** (`q <= 4000`); one-line proof for all `q`. Order 1." (L402-404).
9. P5 (the offset transform): "**0 disagreements in 493,101,490 (gear, offset) checks; 0 walks with a wrong separation.** Order 1." (L406-408).
10. P6 (the quadratic-residue bar): "At `i = 0` the admissible set is exactly `{g = +-1 (mod 8)}`; at `i = -6t^2` it is everything. **0 strikes by a barred gear in 493,101,490 checks; 0 of 3,212 first-column strikers outside `+-1 (mod 8)`.** Order 1." (L410-414). Admissible fractions: 0.4960 at i = 0, "0.7473 (min 0.7323)" median over nonzero offsets (L242-244).
11. P7 (the square phase vector): "Exact for every `q`. **And it makes no difference to the length**: percentile of `L` among random blocked columns 0.5270. Order 1 per gear, order `pi(q)` as a joint constraint." (L416-420).
12. P8 (the depth profile): "2.4212 at the first column, 3.24-3.39 across the interior (independent-gear value `sum 2/g = 3.1805`, measured 3.2692 on a random blocked column), 3.7668 at the last blocked column (independent-gear value `sum 2/(g-2) = 3.7007`). `dep(k_0) = 1` iff `q^2 - 2` is prime: **0 exceptions in 2,260**. Orders 1 (dip, plateau) and 2 (spike)." (L422-426).
13. P9 (the per-offset depth law): "correlation **0.9694** across 193 offsets, range 2.0465 to 5.8209. The variance is not reproduced (correlation 0.5621, measured 2.7224 against 2.9171). Order 1 for the mean." (L428-431); "mean 3.3905 measured against 3.5962 predicted, max deviation 0.5888" (L286-287).
14. P10 (the forced square columns): "Column `k_0 - 6t^2` is blocked at every `q > 6t + 1` ...: **9,021 checked, 0 open**. Forward the nearest such column is at `i >= (2q+2)/3`, beyond the tooth arc ... Order 1." (L433-435).
15. P11 (the word's transitions): "The only forbidden transition is `g -> g` (12 zero diagonal cells for gears `<= 43`); every one of the 132 off-diagonal cells occurs. Order 2 (neighbour-of-hit)" (L437-439).
16. P12 (double strikes): "A gear strikes the path twice only if `min(d_g, g-d_g, g) < L`, and consecutive same-gear strikes are `d_g`, `g - d_g` or `g` apart. **0 exceptions each.** Order 1" (L441-443).
17. T3: "**REFUTED as stated** (3 of 12 tight walks are `1 mod 6`); the sharpened two-sided form is P3" (L140).
18. T5: "**BOTH CONFIRMED** (0 / 2,260; min at offset 0 in 666 of 2,212)" (L142).
19. Forward against backward, measured: "correlation of `L` and `L^-` **0.0589**; `L^- > L` at 1,074 of 2,260; the forward word equals the reversed backward word at **0 of 44** walks with `q <= 200`" (L215-217).
20. T9 (null): "the spectrum is the gear lines, `k_0` sits at percentile 0.37-0.50" (L146); "The largest peak is the gear-5 line `2/5` at every one of the 20 sampled `q`" (L321-322).
21. T10 (null): "percentile 0.5270; 47.3% of tooth walks longer" (L147); "The path `L` sits at percentile **0.505** (median over `q`) among its own section's blocked runs" (L317-318).
22. T11 (null): "`L_n` vs `L_{n+1}` correlation **0.0940** ...; the square gate is not inherited (open to shut 11 times, shut to open 4, shut to shut 13, open to open 1)" (L371-374). The frame across levels: "levels with `L < d`: **48 of 49** ...; levels starting on slot 11-13: **0 of 49**; ... **49 of 49**" for the depth-1 gate (L377-380).
23. T12 (scaling): table L347-358; "Overall `L`: min 1, median 25, mean 39.24, max **402 at `q = 8,699`**"; ratios to the twin-gap null by decade "1.176, 0.911, 1.029, 1.071, 1.001, 0.917, 0.988, 1.008, 1.006, 0.982" (L360-362).
24. The order-2 spike: "`P(g strikes x | x+1 open) = 2/(g-2)` and the expected depth becomes `sum 2/(g-2) = 3.7007` against `sum 2/g = 3.1805`" (L478-479); "kernel-checked as `AnchorChain.neighbour_of_hit`" (L479-480).

### c. UNEXPLAINED REGULARITIES

1. P3: `L < d` and `L^- < q - d` with "**2 exceptions in 2,260 walks** ...; none above `q = 53`" (L396-398). "the inequality itself is order `pi(q)`" (L400); "The lowest-order unexplained feature of the path's shape is therefore the length itself, and its sharpest small-scale form is P3" (L490-491).
2. P7 with T10: the phase vector is confined to "one part in `2^{pi(q)}` of the phase space" and "the length statistic does not notice it (percentile 0.5270 against 0.5). Why an order-`pi(q)` restriction of density `2^{-pi(q)}` leaves the covering length untouched is the branch's sharpest open question about interactions" (L498-502).
3. The two exceptions of P3 both sit "in the short direction of their own class" and "the maximum of (path length)/(arc) is **1.5000 in the short direction and 0.7692 in the long one**" (L210-212). Called "the short-arc explanation of both" (L519-520); no derivation beyond the arc lengths.
4. The depth variance at a fixed offset: "measured variance 2.7224 against 2.9171 predicted for independent gears, correlation 0.5621 across offsets" (L288-289). The document: "untested rather than unexplained" (L495).
5. The per-offset mean depth is reproduced in shape (correlation 0.9694) with "mean 3.3905 measured against 3.5962 predicted" (L286). The gap in the mean is not commented on.
6. "`L` tracks the twin-gap null to within 2% from `q = 200`" (L149). "That is a rate; stopped there." (L363).
7. The energy share of the gear lines of gears <= 43 "falls with `q`: 0.9909 (`q = 101`), 0.9934 (131), 0.6670 (307), 0.3903 (541), 0.2228 (2,161), 0.1280 (6,569), 0.0597 (11,467), 0.0799 (19,997)" (L323-325). No mechanism given.
8. Along chains "`L` increases at 25 of 29" level pairs (L371). No mechanism given ("Nothing crosses").

### d. OWNER'S WORDS

1. "Owner's organising question for this branch, verbatim: *'How does the machine build the path, what parts of the machine contribute to the shape of the path, are those parts of the machine measured individually and understood and proven, and if they are, then work on figuring out how to prove their interactions' involvement in the path-shape.'*" (L21-24). Followed through: "Every feature below is therefore tagged with the **order of interaction** needed to explain it" (L24-25). Outcome: "The branch answers the owner's question in the machine's terms ... Every feature of the path's shape this branch could measure ... falls out of those two, with exactly one proven pairwise law (neighbour-of-hit) needed for the far end. Nothing needs a third gear. What needs a third gear is only the length, and the length is the root question." (L540-549).

### e. CLOSINGS

1. The section-level Fourier spectrum and autocorrelation. Class (i) with a label: "the peaks are the gear lines `j/g`, the largest is gear 5's `2/5` at every `q`, and the position of `q^2` is not distinguished by any local density or spectral statistic (percentiles 0.37-0.50). This is `walk-transform-pole-identity` and `golden-spectral-gap` seen in a finite window." (L558-561).
2. Any relation between consecutive levels other than the frame. Class (i): "refuted again (correlations 0.09-0.11, the class map not a function, the gate not inherited) - the same null as R2.a's P2.3-P2.5" (L562-564).
3. The path length as a distinguishing statistic. Class (iv) with an outside name: "`L` is the twin-gap null to within 2% from `q = 200` and sits at percentile 0.51-0.53 ... A rate." (L565-567); "the Hardy-Littlewood twin-gap null - a rate, stopped" (L530-531).
4. The forward and backward words as reflections. Class (i): "0 of 44, correlation of the two lengths 0.0589. The local mirror is not the period mirror." (L568-569).
5. The per-offset opening density as a finding. Class (iii): "it is the Hardy-Littlewood singular series of the offset, stopped at the stop line once the admissible-set mechanism was named" (L570-571).
6. The length: "What needs a third gear is only the length, and the length is the root question. So this branch, like every other under R2/R3, produces position and shape facts and stops at the same statement." (L549-550). Class (iii).
7. The branch as a route: "**FACT, not a route.**" (L535).
8. The scaling shapes (T12): "**the path length is the twin-gap null and nothing else**. That is a rate; stopped there. Max depth grows like `log log`, hop layers like `L` over the mean hop, strikes like `L sum 2/g`; all rates, all stopped." (L362-365). Class (iv).
9. T3 as stated. Class (i): "3 of 12 tight walks are `1 mod 6`" (L140).
10. The transition matrix's row 5 / column 5 excess: "Both are order 0, not new structure" (L303), with the 2/3 mechanism (L303-312). Closed with a mechanism.
11. The branch's standing closing rule (pre-registered): a restatement of the listed laws "or the Hardy-Littlewood count is **not** a finding: it is noted in one line, tagged with its order, and the sub-question stops" (L128-132); for T12 "stop the moment it is a density statement" (L123). Class (iii)/(iv) by instruction.
12. Section 2.6 against the record: "that structure seen in a finite section, and adds nothing but the numbers" (L515-516). Class (iii).
13. The +-1 mod 8 class at offset 0: "is Gauss's second supplement" (L526-527). Class (iii), with the machine consequence kept ("halving the gear set that can reach it", L528).
14. The max-depth correlation along chains: "0.5597 is the machine growing along a chain, not a relation" (L374-375). No instance; nearest class (v).

### f. LOOSE ENDS

1. The free-phase test of P7: "it is testable: it predicts that a counterfactual family with free phases has the same `L` distribution as the real square-phase one" (L502-503); "That is either the reason the walk is short (and then it is a route) or a coincidence to be measured out on the counterfactual family. The measurement is stated above as the next test." (L553-554). Not run in this document. In this lane, walk_path.md (document 7) L316-326 reports a one-gear-at-a-time FREE against REAL re-phasing (max L 39.18 against 33.93); the two branches ran "in parallel without contact" (L16), and neither document connects the two.
2. The depth variance: "it is named here as the next thing to measure properly rather than as a result" (L495-496).
3. P3's inequality, "order `pi(q)`" (L400): no next step beyond naming it.
4. Spectra were taken on "20 sampled `q` from 101 to 19,997" (L164); the reversed-word test on "44 walks with `q <= 200`" (L216-217); P4 on "`q <= 4000`" (L404); chains on "29 consecutive level pairs" (L369).
5. T3's sharpened form: "the sharpened two-sided form is P3" (L140); the short-arc statement is given with its two exceptions and no proof.
6. "see `docs/novel/walk-path-transforms.md` for the split" (L19): the split between the two branches is deferred to a file outside this lane.

### g. CONSTRUCTION ARGUMENTS

1. The start slot: "`q` is coprime to 30, so `q^2 = 1` or `19 (mod 30)` and `k_0 = 0` or `3 (mod 5)`: the walk's first column is pinned to one of two anchor-open slots. Since gear 5's teeth are `+-1 (mod 5)`, that single pinned residue fixes gear 5's entire pattern along the path in advance" (L447-450); "It also forces offset 1 to be blocked at every `q > 5`" (L452). Complete (order 0).
2. The offset transform: "`6(k_0+i) - 1 = q^2 + 6i - 2` and `6(k_0+i)+1 = q^2+6i`, so `g` strikes offset `i` iff `q^2 = 2-6i` or `-6i (mod g)`" (L455-456). Complete.
3. The bar: "`q^2` is a square, so `g` can reach offset `i` only if `2-6i` or `-6i` is a residue mod `g` - a quarter of the machine is barred from each offset, and at `i = 0` a half is" (L461-463). Complete.
4. The shallow start: "`q^2 = q x q` and every other tooth of `q` in the window carries `q m` with `1 < m < q`, whose factors are all gears - so `k_0` is the only column in the whole window where `q` is a sole striker" (L464-466). Complete.
5. The arcs: "`k_0 = -6^{-1} (mod q)` sits on a tooth with `d` ahead and `q-d` behind, one of them `~q/3` and the other `~2q/3` by `q mod 6`" (L468-469).
6. The far-end spike: "conditioning on `g` missing column `x+1` leaves both teeth available at `x`, so `P(g strikes x | x+1 open) = 2/(g-2)`" (L477-478). "No other pairwise law was needed anywhere in the branch." (L480-481).
7. The run-out: "a number `n <= q'^2` with no prime factor `<= q` is prime or `q'^2`, and no prime lies in `(q, q')`" (L51-52).
8. Forced columns only behind: "`q^2 - 36t^2 = (q-6t)(q+6t)`, blocked at every `q > 6t+1` ... Forward, `q^2 + 6i` is a square only for `i >= (2q+2)/3` ... - beyond the tooth arc in both classes. So the forced-composite square columns lie only behind the walk." (L291-294).
9. The 2/3 law and its excess: "two of the three non-5 residues are followed by a 5-residue" (L304-305); "The excess over `2/3` is a selection effect - a blocked run cannot end at a column whose successor is a 5-tooth" (L311-312).
10. Double strikes: "A gear `g` strikes the path twice only if `min(d_g, g - d_g) < L`, i.e. only if `g <= 3L + 1`" (L98-99).
11. The square phase vector: "Both phases are functions of `q^2 mod g`, and `q^2` is a square modulo every gear, so the walk's phase vector lies in the image of the squaring map" (L251-252). Stops at L498-503: "the length statistic does not notice it ... Why ... is the branch's sharpest open question about interactions".
12. Where the construction stops: "After orders 0-2 the path's *local* shape is fully accounted for ... What is not accounted for is **the first offset that every progression misses** - the length `L` - and its two-sided form P3. This is the covering question: `2 pi(q)` progressions with pinned separations `d_g` and square phases, and the question is where they leave a hole." (L483-488).

---

## Item counts (numbered items per letter)

| # | document | a | b | c | d | e | f | g |
|---|---|---|---|---|---|---|---|---|
| 1 | valve_existence.md | 37 | 23 | 8 | 5 | 19 | 6 | 14 |
| 2 | valves_reconcile.md | 13 | 11 | 6 | 1 | 6 | 5 | 7 |
| 3 | valves_review.md | 23 | 50 | 18 | 6 | 41 | 10 | 27 |
| 4 | valves_scratch.md | 14 | 24 | 10 | 1 | 12 | 5 | 12 |
| 5 | walk_network.md | 11 | 10 | 4 | 3 | 7 | 4 | 6 |
| 6 | walk_parts.md | 19 | 25 | 7 | 7 | 9 | 5 | 12 |
| 7 | walk_path.md | 17 | 28 | 11 | 3 | 19 | 10 | 10 |
| 8 | walk_transforms.md | 18 | 24 | 8 | 1 | 14 | 6 | 12 |
| | total | 152 | 195 | 72 | 27 | 127 | 51 | 100 |

Items under (b) in document 3 are cited laws (the document adds no new claim); several items under (b) bundle more than one cited law on one line.

LANE 23 COMPLETE
