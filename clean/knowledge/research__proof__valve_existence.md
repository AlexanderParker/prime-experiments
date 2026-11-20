# research/proof/valve_existence.md

## Objects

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
37. Phase zero: "the manifold's strike at every prime p in (q, Q] is the class 0, i.e. the fuel's complement is exactly the numbers with a prime factor in (q, Q], i.e. the fuel is the primes above Q" (L454-456).

## Laws, each with its status

1. E-P1 tiling: "the intervals (mQ, (m + 1)Q], m = 1..Q - 1, tile (Q, Q^2]" (L179); status "HELD (arithmetic; 0 exceptions)" (L132).
2. V6, the descent for every turn: "PROVED, 0 exceptions" (L169). "For Q >= 3 and 1 <= m <= Q - 1, the twins with lower member in (mQ, (m + 1)Q] are exactly the openings of the machine {5..y_m(Q)} in the columns K_m(Q), and K_m(Q) lies inside the window of y_m" (L169-171). Checked as sets: "60 turns at (5, 10^4) ... 0 mismatches" and "every (m, Q) with m = 1, 2 and Q = 3..10^4 (19,998 cells, 0 mismatches ...; the cell Q = 2, m = 1 differs by the twin (3, 5), which is no column)" (L175-178).
3. EV(Q) as a disjunction: EV(Q) "is exactly the disjunction over m = 1..Q - 1 of TS(y_m; Q, m)" (L181-183); "EV(Q) implies the window statement WS(Q)"; "No window statement WS(y) at a single rung y implies EV(Q)" (L190); "for all Q, EV(Q) iff for all y, WS(y) iff twins are infinite (kernel-equivalent root)" (L196-197). Status: stated as following "in one line each" (L183-184).
4. V7, the weakest engine statement, two forms: "PROVED as identities" (L200). Share form "F(y_m(Q)) <= c_m(Q)" implies TS (L202-203); "c_m/W(y_m) <= 1/(m + 1) with equality only when (m + 1)Q + 2 = y_m'^2 - 1" (L204); "PF_m(Q) iff TS(y_m; Q, m) iff turn m nonempty" (L211); "SF_m implies PF_m" (L214).
5. Share-form range, measured exactly on the certified range (share_free.py): "over Q = 3..1859 the least share-certified turn is m = 1 at 1,852 values of Q and m = 2 at three (Q = 5, 26, 29 ...), and at Q = 24 and Q = 25 NO turn is share-certified" (L215-217).
6. "SF_m can hold only for m + 1 < 1/0.28 = 3.6", from "F(y_m)/(y_m^2/6) is 0.28-0.61 on the ladder" (L206-208). Status: derived from ladder values.
7. Frontier constants on record: "c = 1.25 proved from the ladder for every run whose top member is below 61^2, i.e. y <= 59, the L-by-L form; c = 3.25 measured on the full periods m7..m29 with 0 exceptions, c = 3 in the prefix [1, W] at 211 rungs to 19,997 with 8,375 cells and realised floor 4.625" (L234-237).
8. Top-run bound from the frontier: "a run ending at the top column W has x = W - L + 1 >= cL, so L <= (W + 1)/(c + 1)" (L237-238). Status: derived.
9. Top-run share, measured (top_run.py, table 2, 2,254 rungs): "tau(y) = L_top/W has maximum 0.0833 at y = 29 (13 columns of 156: the twin gap (881, 883) -> (1019, 1021) under 31^2)" (L240-242); table L246-253; "tau < 10^-3 at every rung above 1,123", "tau < 1/(m + 1) for all m <= 362 above rung 300" (L134).
10. V8, the frontier's certified turns: "PROVED with its hypothesis" (L255). "Let y be a prime rung at which the frontier law holds with constant c for runs of length >= c_m(Q) starting above column (y + 1)/6. Then for every Q and m with y_m(Q) = y and c x c_m(Q) > klo_m(Q), turn m of Q is nonempty" (L255-257); "the frontier with constant c certifies exactly the turns m < c" (L261-262).
11. Certified by the proved constant (certify.py per-rung table L273-289): "turn 1 of every Q in [30, 1859] is nonempty (and of Q = 12..23, 28); turn 2 on the upper part of every rung's range ...; turn 3 only at rungs 5, 7, 11, 13, 23, 53 ... (24 values of Q in all); turn 4 at Q = 9 only. "with c = 1.25 the condition 1.25 c_1(Q) > klo_1(Q) holds for every Q >= 54 (9,977 of the 9,999 Q <= 10^4; the 22 misses are the one-column wobble at Q <= 53)" (L264-265). "a rung certifies its whole turn-2 range iff F(y) <= y^2/18 - 1" (L293).
12. Turn scan (Q <= 10^5, m <= 100), measured exact: "turn m is never empty from Q_m on with Q_1..Q_5 = 6, 10, 26, 28, 135, and Q_m = 116, 114, 93, 160, 142, 197, 149, 269, 409, 624 at m = 6, 8, 10, 15, 20, 30, 40, 50, 60, 100 (the largest Q with an empty turn among m <= 100 is 623)" (L302-304).
13. Measured constants' reach: "c = 3 ... certifies turns 1, 2 for every Q with 3Q + 2 < 20011^2, Q <= 1.3 x 10^8; c = 3.25 (the period constant) turns 1-3 to Q <= 10^8; c = 4.625 (the prefix's realised floor) turns 1-4 to Q <= 8.0 x 10^7 ... 0 wrong certificates at c <= 4.625 for Q >= 28; the WRONG entries at c = 4.625, Q = 5..25, are all below rung 23 where the frontier was not measured" (L305-309).
14. V9, the tight instance is the last empty turn: "FACT, exact" (L312). "The frontier's minimum ratio 4.625 = 111/24 is the run of m23 at columns 111..134 ..., i.e. the twin gap (659, 661) -> (809, 811)"; "P_5 = 0 there and P_5 = 1 at Q = 131 and 135" (L312-316). "The period constant 3.25 = 13/4 is likewise the twin gap (71, 73) -> (101, 103) (columns 13..16 of m7, the run that does not move as gears are added)" (L318-320).
15. Mirror fixed class: "exactly one fixed class, the spoke class -1 (mod q#), verified at q = 5, 7, 11 (classes 29, 209, 2309)" (L346-348); proof at L84-86 and L346-348. Scorecard "HELD" (L136).
16. Mirror on the real set, measured: inventory mirror-closed "122 of 123 ... at (5, 10^4), 108 of 115 at (5, 10^3), 226 of 228 at (7, 10^4), 316 of 318 at (11, 10^4), the exceptions being sparse families at their onset edge" (L350-352); counts "146,774 / 146,889 / 146,444 twins (mirror pair 11, 17 off by 115 against sqrt(440,107) = 663 ...)", "the 15 classes mod 210 hold 29,065..29,504", "the 135 classes mod 2310 hold 26..47 with mirror pairs off by at most 11" (L353-357).
17. Manifold metric laws cited as "all kernel-proved" (top_machine_lean.md): "no gap of 4 between consecutive open pairs (L4); the longest run of consecutive open pairs at step 1 is q' - 3 (L10, attained); the longest step-2 chain of open pairs is q' - 2 (L10, attained), i.e. at most q' - 1 consecutive open odd numbers ...; the chain law (L12) on one gear's consecutive strikes" (L369-373).
19. The ember bound on the walk in turns 1 and 2: "the walk is at most 1 + 2 E_m (V1 / the ember law): measured maxima 2, 2 at (5, 10^4) and 3, 4 at (7, 10^4), 3, 4 at (11, 10^4)" (L408-410). Status: cited law V1.
20. V11, the walk is a geometric tail: "MEASURED, no exception to the tail law" (L412). Per-turn maximum at (5, 10^4): "2, 2, 10, 18, 21, 21, 30, 35, 53 at m = 1, 2, 3, 5, 9, 15, 30, 45, 60"; "overall maximum 59 (turn 43), 75 at q = 7 (turn 22), 81 at q = 11 (turn 22)"; "the measured maximum is 0.74-1.86 of the scale at every turn listed and every q" (L413-419).
21. The adversary's reach, measured (greedy, a lower bound): at Q = 10^4 "empties every turn m <= 60 with 776 of 1,226 gears (q = 5; 775 of 1,225 at q = 7), 774 of them at nonzero phase"; at (5, 10^3) "with all 165 gears used, 19 of the 6,000 pure-imprint pairs in 60 turns survive and the first survivor 1199 is in turn 1"; at (7, 10^3) "it empties turns 1..8 and the first survivor is 9809 in turn 9" (L428-432).
22. V12, classification of the adversaries: "EXACT at (5, 10^4), (7, 10^4)" (L439); table L441-450. "the only invariant that the real charge set has and both adversaries lack is phase zero" (L453-454).
23. Status line for the tree: "V6 PROVED ...; V7 PROVED (identity; V8 PROVED with its hypothesis (...; FACT to Q = 1859 proved, to 8 x 10^7 measured); V9 FACT ...; V10 EXACT ...; V11 MEASURED ...; V12 EXACT ...

## Regularities whose mechanism is open

1. The frontier constants hold with 0 exceptions (c = 3.25 on full periods m7..m29; c = 3 in 8,375 prefix cells to rung 19,997; realised floor 4.625) (L234-237). A mechanism is asserted, "they stay the constants of every larger machine because new gears lengthen runs already present rather than create earlier ones (position_frontier.md, section 1)" (L320-322), and then listed as open: "whether 'new gears lengthen, never precede' can be proved for the prefix's runs of length >= d_0 is the next child" (L509-510).
2. "turn m is never empty from Q_m on" for every m <= 100 at Q <= 10^5, with "the largest Q with an empty turn among m <= 100 is 623" (L302-304). Mechanism is given only for turns 1-4 through the measured frontier constant; none for m >= 5.
3. The top-run share: "tau < 10^-3 at every rung above 1,123" and "tau < 1/(m + 1) for all m <= 362 above rung 300" (L134; table L246-253, the last column rising to 112,422). Filed as "measurement with no structural content" (L533).
4. F_odd(q) = 6, 15, 21, 33, 54, 75 against F = 2, 5, 7, 11, 18, 25, described as "about 3 F(q)" (L92-93) and "grows like 3 F(q)" (L397-398). No derivation of the relation is given.
5. The walk's per-turn maximum is "0.74-1.86 of the scale at every turn listed and every q" (L418-419). The geometric model is the comparison; the document files it as "measurement with no structural content" (L533-534).
6. Mirror-pair class counts agree "to square-root accuracy" (L353), and "the fixed class 29 holds the fewest, by 0.3 %" (L355); "on the real set it is the poorest class at q = 5 and 7 (146,444 of a mean 146,702; 330 of a mean 347), within one sigma" (L524-525). mechanism: open for the fixed class being poorest at both q.
7. "F(y_m)/(y_m^2/6) is 0.28-0.61 on the ladder" (L206); the per-rung column F/(y^2/6) at L273-289 runs 0.480, 0.612, 0.347, ... 0.278. mechanism: open.
8. The adversary "is thinner than the primes and still empties every turn": real fuel 48,632 members in 60 turns with 1,226 gears, adversary 34,638 with 776 gears (L462-464). Recorded "for the record, and it is a count" (L460-461).

## Construction arguments

1. Each turn is the top slice of a smaller machine's window: "a column of the slice has both members prime iff no prime <= sqrt(6k + 1) divides either; theorem (E) ... says blocked under all of {5..Q} iff blocked under {5..floor(sqrt(6k + 1))} for 6k - 1 > Q" (L172-174). Carried to a proof (V6). It then stops as a route at L196-198: "for all Q, EV(Q) iff for all y, WS(y) iff twins are infinite ...
2. An empty turn forces a long run that starts too early: "if the turn were empty, K_m(Q) would by V6 be blocked under {5..y}, so a maximal blocked run of length L >= c_m(Q) starts at some x <= klo ... the frontier gives x >= cL >= c c_m(Q) > klo, a contradiction" (L257-260).
3. "new gears lengthen runs already present rather than create earlier ones" (L321-322); "stays the position-length floor of every larger machine because new gears never create a run earlier than the runs already there" (L506-507).
4. A law about where runs start becomes a length bound at the top: "a run ending at the top column W has x = W - L + 1 >= cL, so L <= (W + 1)/(c + 1): the run ending at the window's top is at most 1/(c + 1) of the window" (L237-238). Used in V8; stops with item 2.
5. The share form cannot reach past the third rung: "Since F(y_m)/(y_m^2/6) is 0.28-0.61 on the ladder and c_m(Q) = Q/6 ~ y_m^2/(6(m + 1)), SF_m can hold only for m + 1 < 1/0.28 = 3.6" (L206-208).
6. The manifold cannot hold a long run of open odd numbers: "at most q' - 1 consecutive open odd numbers (q' consecutive odd numbers contain a multiple of q')" (L372-373).
7. The pigeonhole: "A run of F_odd + 1 consecutive open odd numbers (odd charges) would contain an adjacent pair both coprime to q#, both manifold-open and above Q, hence a twin" (L374-376).
8. The mirror must fix a class: "|R(1, 1)| = prod (p - 2) is odd, so some class is fixed, and 2r = -2 (mod q#) has the solutions -1 and q#/2 - 1 of which only -1 is odd" (L346-348).
9. Mirror closure does not need phase zero: "the adversary's strikes are one class per gear, and the mirror of a one-class strike is a one-class strike, so closure of the inventory does not need the strikes to be at phase zero" (L361-363).
10. F is not mirror-closed by construction: "the mirror sends f = 1 (mod 3) to -f - 2 = 0 (mod 3), so the mirror of F's imprint is disjoint from F" (L359-360).
11. The walk in turns 1 and 2: "In turns 1 and 2 the only burnt charges are ember charges, so the walk is at most 1 + 2 E_m"; "From turn 3 the (1, 3) / (3, 1) valves open and the walk has no cap" (L408-410).
12. The manifold's laws cap the wrong side: "The manifold's record laws bound runs of consecutive OPEN numbers (charges), not runs of burnt charges: they cap how many charges can sit together (q' - 2 at step 2), which is the wrong side of the walk" (L419-421).
13. The real fuel is the minimal zero-phase fuel: "the pure charge is monotone in the fuel, dropping gears enlarges the fuel, so the real fuel is the minimal zero-phase fuel" (L458-459).
14. "the phase-zero sieve wastes strikes (two gears' teeth coincide on the multiples of their product)" (L461-462).

## The owner's words

3. Owner's prediction O3 (as paraphrased in the document "from the brief"): "the frontier sees length at the top of the window and certifies turns from position facts" (L122-123).
4. Owner's prediction O4 (paraphrased): "an invariant of the charge set may force a member on the pure imprint" (L124-125).
5. "Vocabulary (the owner's, canonical)" (L17): the vocabulary list L17-26 is attributed to the owner and used throughout.

## Open leads

1. Restated as "genuinely open on the part alone ... 'a new gear never creates a blocked run of length >= d_0 starting before the runs already there': an engine statement about its own construction, testable rung by rung by listing the runs a new gear creates and where; a proof would give turns 1-4 for every Q by V8" (L535-539). Not picked up in this document.
2. "an exact cover certificate for turn 1 at (5, 10^3) (100 pure-imprint pairs against 165 one-class gears) would be a small ILP and was not run" (L432-434).
3. The reach R(q, Q): "Greedy gives a lower bound on the reach only" (L432); "recorded here because it is the first measurement of it" (L435). No exact value.
4. V10 table: the columns "longest run measured" and "runs of that length holding no twin" are blank at q = 13, 17, 19, and Q = 10^3 is "-" at q = 11 (L384-387).
5. "the WRONG entries at c = 4.625, Q = 5..25, are all below rung 23 where the frontier was not measured" (L308-309).
6. The frontier constant "the one object this branch leaves that is neither a count nor a period-scale construction" (L504-505); "That is a statement about how the engine BUILDS its low runs, not about the primes, and it is what the measured c = 4.625 rests on" (L507-509). Same thread as item 1, recorded separately because the document names it as the object left.
