# docs/novel/paired-jacobsthal-values.md

## Objects

1. j_2 and h_2 - "j_2(n) is the smallest m such that every paired progression <a,b>_m = {(a+i, b+i) : i = 1..m} with 2 | (b-a) contains a pair (x,y) with gcd(x,n) = gcd(y,n) = 1; and h_2(n) = j_2(p_n#), the primorial case" (L21-23).
2. F_e(y) - "for each e, F_e(y) is the maximal window length avoiding a slot whose both members are coprime to the primorial of primes <= y, and h_2 = 2 * max_e F_e" (L25-27); "h_2(n) = 6*omega_2(n) + 6" (L28).
3. Conjecture 6 bound and margin - ""Let n in N >= 3. Then h_2(n) < p_n^2 - p_n"" (L53); table columns "p^2-p", "margin" (L34).
4. Maximisers - the differences e attaining max_e F_e (L62-72).
5. Delta-profile - "delta_q(e) = min(e mod q, q - e mod q)" (L73).
6. Fixed twin difference ladder - "Fixed twin difference (d = 2) ladder, halved coordinates" F(2,y) (L78).
7. Slack and quantum - "the conjecture's slack B - h_2 is quantised with minimum admissible value 6 resp. 2" (L171-172).
8. Per-step jump r - "r = per-step jump in halved units per q'" (L182); "r = Delta(maxF)/q'" (L187).
9. Clean extension / maximiser persistence - "winners at 13 restrict mod 1155 to winners at 11" (L192);
10. Shallow-extension cap - "best extension of a record  =  F_old + max(g_L + g_R, g_R1 + g_R2, g_L2 + g_L1) - the record plus the best adjacent TWO-GAP sum" (L235-237); "deep-fusion winners" (L237-239).
11. Deficit and its accounting identity - "deficit  =  increment  -  (best adjacent 2-gap sum of a record window)" (L376).
12. Delta frame - "delta = e * 3^{-1} mod Q, Q = prod_{5<=q<=y} q, and equals 3 * G(delta), where G(delta) is the maximal cyclic gap of S_delta = {k in Z_Q : k != 0, -delta mod q for every gear q}" (L274-277).
13. Held-out-gear prefilter - "Hold out the top gear qt: every survivor of the smaller gears inside such a window must be killed by qt" (L287-288).
14. Covering pattern (ZM sequence) - "for each winning delta take every record window and record which gear (smallest) kills each position; that covering pattern is ZM's sequence" (L339-341).
15. Lift residue - "lift r = 3 mod 29" (L409); "the same four lift residues r in {3, 12, 17, 26} mod 29" (L415-416).

## Laws, each with its status

1. The h_2 table: y = 3, 5, 7, 11, 13, 17 -> h_2 = 6, 18, 30, 66, 150, 192; margins 0.0%, 10.0%, 28.6%, 40.0%, 3.8%, 29.4% (L34-40). Status: "COMPUTED / SCRIPT-VERIFIED (finite computations, exhaustive at each y)" (L3); "all five h_2 values agree exactly with Ziller-Morack's independently computed table" (L133-137); "No kernel-checked theorem claims the table itself" (L114-115).
3. Conjecture 6 "holds at all five admissible points, but the margin is non-monotone with a one-off dip to 3.8% at y = 13" (L53-55). Status: computed; verified by ZM to p_n = 73 (L457-458).
4. Maximiser lists, "COMPLETE": y = 11, F = 33, 8 maximisers; y = 13, F = 75, 16 maximisers; y = 17, F = 96, 64 maximisers (L62-71). Status: exhaustive.
5. Delta-profile law: "maximisers are exactly the carriers of specific profiles - (1,1,1,3) at gears <= 11, (1,1,1,3,6) at <= 13 (16 of 7507, recall and precision 100%), (1,1,2,4,6,8) and (1,1,2,3,4,3) at <= 17 (precision 100%, recall 50/50). Every winning profile begins delta_3 = delta_5 = 1." (L73-77). Status: measured.
6. Fixed-twin ladder: "F(2,37) = 264, F(2,41) = 273, F(2,43) = 309, F(2,53) >= 426" (L78-79); pruned search "verified identical to the unpruned original on F(2,y) for y = 11..37" (L126-128).
7. Kernel (proofs/Polignac.lean): "endpoint_run_mod_three (F(2,y) = 0 mod 3 ...; all known exact values comply) and the mod-3 dichotomy for the family (3 | F_d(y) for every gear set iff d != 0 mod 6)" (L129-132). Status: kernel-checked, "standard axioms or fewer".
9. Margins from ZM's table, p_n = 19..73: "24.6, 27.7, 44.6, 38.7, 46.8, 45.5, 42.2, 40.6, 48.4, 51.6, 48.0, 50.5, 50.5, 50.1 percent"; "the 3.8% dip at 13 remains the unique extreme through p_n = 73" (L152-154).
10. 4a SLACK QUANTISATION: "h_2 = 0 mod 6 always ... EVENT: the minimum is attained exactly TWICE through p = 73 - at p = 5 (slack 2) and p = 13 (slack 6) - and never again" (L170-174). Status: "Every item below is an exact event, no fits" (L168).
11. 4a THE STEP LAW (18 steps): "Relative margin FALLS at all 6 twin steps landing at p >= 13 ..., RISES at all 5 gap-6 steps, and is genuinely mixed at gap-4 steps (3 up, 2 down). Absolute slack falls ONLY at twin steps: ->13 (-38), ->31 (-2), ->61 (-8)." (L177-180). Status: measured on ZM's table.
12. 4a THE UNIQUE JUMP: "r = Delta(maxF)/q' at 11->13 is 42/13 = 3.231, the unique value above 2.6 in all 18 steps (runner-up 2.553 at ->47, then 2.348 at ->23)" (L187-188).
13. 4a clean extension: "winners at 13 restrict mod 1155 to winners at 11, every one (16/16 have F_11 = 33, F_13 = 75 ...); winners at 11 likewise extend winners at 7; but winners at 17 restrict to F_13 in 42..51 (family max 75) - NOT winners - and the best 17-extension of any 13-winner reaches only F = 87 vs the true max 96"; "the 19-argmax restricts to the twin's own value 54 at 17, with 35,848 classes strictly above it" (L191-199). Status: exhaustive scans y = 5..17.
14. 4a BUDGET EVENTS: "e = 344 gains 3.231 q' at 11->13; the 19-argmax e = 1,532,627 gains 75 = 3.947 q' at 17->19 (54 -> 129, verified by direct construction); the 23-argmax e = 107,207,699 gains 102 = 4.435 q' at 19->23 (81 -> 183, verified). The round-14 budget audit's structured-d worst was 1.846 q' and twins' own worst 2.432 q' (31->37)." (L203-208).
15. 4b SHALLOW-EXTENSION CAP: "At most two interiors ever fuse" (L231-232). Status: "proved for the observed configurations, exact" (L225).
16. 4b exact numbers: "All 16 13-winners have identical local context (..6, 3, 6, [75], 6, 3, 6..)"; "the exhaustive extension value set over all 16 x 17 lifts is exactly {81, 84, 87}"; "THE 9 = 96 - (6+75+6)" (L241-247).
17. Deficit ladder: 13->17: 16 winners, best extension 87, true max 96, deficit 9; 17->19: 64, 111, 129, 18; 19->23: 64, 147, 183, 36 (L322-325; first reported L249-255). Status: recomputed with independent code over complete winner sets (L320, L327-328).
18. 4c THE DELTA REDUCTION: "the halved-coordinate max-gap depends on e ONLY through delta = e * 3^{-1} mod Q ... and equals 3 * G(delta)" (L271-276). Status: "proved; verified against the round-19 definition at y = 11, 13, 17 and by full reproduction of the y=13 winner set" (L270-271).
19. 4c prefilter: "Nothing that could carry a run of length L is discarded, so the output is COMPLETE. Validated against brute force in delta space at y = 13 (16 winners) and y = 17 (64 winners)" (L295-297).
20. 4c.1: "h_2(19) = 258 INDEPENDENTLY REPLICATED ... The prefilter keeps 64 of 1,616,615 deltas (0.0040%); all 64 reach G = 43 and none exceeds it" (L301-303).
21. Winner-count ladder: "8 (y=11), 16 (y=13), 64 (y=17), 64 (y=19)" (L307-308); extended "y 11 13 17 19 23 / winning delta 8 16 64 64 128" (L397-398).
22. 4c.3: "the best 3|e difference at y = 19 reaches F = 44 against 129. The family maximiser is never divisible by 3, at y = 19, by exhaustion" (L316-318).
23. 4c.5 reconciliation with ZM nseq: distinct patterns 1, 1, 4, 2 at y = 11, 13, 17, 19 = ZM nseq, "EXACT MATCH at all four" (L343-349); at y = 23 "exactly 2 distinct covering patterns, = ZM's nseq(23) = 2. Five machines now agree in both representations." (L401-402).
24. 4c.6: "A deficit can never exceed the increment F(new) - F(old), because the best extension is at least F(old)"; F = h_2/2 "75, 96, 129, 183, 225, 285, 354" with increments "21, 33, 54, 42, 60, 69" (L367-371); accounting identity (L376).
25. 4d: "The prefilter keeps 128 of 37,182,145 deltas (0.00034%); all 128 reach G = 61 and none exceeds it, so max_e F_e(23) = 183 and h_2(23) = 366" (L391-393).
26. 4d: "THE MEASURED DEFICIT IS ZERO: 23-winners lift to the FULL y = 29 family maximum G = 75, F = 225, h_2 = 450" with explicit witnesses (L406-412); "EVERY one of the 128 reaches G = 75, and each does so at exactly the same four lift residues r in {3, 12, 17, 26} mod 29 = {+-3, +-12} - 512 (winner, lift) pairs, and no other r works for any winner" (L414-417).
27. 4d: "The 23-machine's gap word around a record window is [2, 12, 61, 2, 2] in slot units"; "61 + 12 + 2 = 75"; 2-gap sums "run 12, 15, 18, 42" (L426-436); "The ladder is 9, 18, 36, 0" (L440).
28. External data as recorded: OEIS A288815 "2, 6, 18, 30, 66, 150, 192, 258, 366, 450, 570, 708, 894, 1044, 1284, 1422, 1656, 1902, 2190, 2460, 2622 for p_n = 2..73" (L463-465); "max_e F_e(53) = 711 from h_2(16) = 1422" (L147).

## Regularities whose mechanism is open

1. "Every winning profile begins delta_3 = delta_5 = 1." (L76-77). mechanism: open.
2. The delta-profile law itself - maximisers are "exactly the carriers of specific profiles", precision 100%, recall 100% at 13 and "50/50" at 17 (L73-76). mechanism: open.
3. Margin drift - "the margin drifts toward ~50% - i.e. h_2 ~ (p_n^2 - p_n)/2 empirically" (L154-155); "Recorded here as an OBSERVATION with a candidate conjecture attached, not a claim." (L217-218).
4. Step law - margin falls at 6 of 6 twin steps, rises at 5 of 5 gap-6 steps (L177-179).
5. Minimum slack "attained exactly TWICE through p = 73 ... Both exact points are twin-step landings." (L172-175).
6. Winner-count ladder "8, 16, 64, 64, 128" (L397-398): "it does NOT keep quadrupling" (L308). No law given.
7. "many differences, very few patterns (8, 16, 64, 64 differences carry 1, 1, 4, 2 patterns)" (L352-353).
8. "the known family-argmax jumps 3.23, 3.95, 4.43 are non-decreasing" (L210-211) - three points.
9. "All 16 13-winners have identical local context (..6, 3, 6, [75], 6, 3, 6..)" (L241-242). Stated, not explained.
10. 2-gap sums "12, 15, 18, 42" (L436) - called "an arithmetic accident of that record's neighbourhood" (L450-451).
12. Maximisers: "All coprime to P, none small, none structured." (L72).
13. Fixed-twin ladder: "quadratic-law prediction ~441" for F(2,53) (L80) - the law is named, not derived here.

## Construction arguments

1. y = 3: "at gears = {3}, e = 1 the survivor set mod 3 is the single class {1}, whose CYCLIC gap is 3, so h_2 = 6." (L45-46). Complete.
2. Slack: "h_2 = 0 mod 6 always, and the bound B = p^2 - p has fixed residue mod 6 (0 for p = 1 mod 6, 2 for p = 5 mod 6), so the conjecture's slack B - h_2 is quantised with minimum admissible value 6 resp. 2." (L170-172). Complete.
3. Step law sign: "margin is stable when h_2 grows like the bound; d(B)/B ~ 2g/p while d(h_2)/h_2 ~ 2r/p ..., so the crossover sits at gap g ~ mean r ~ 1.9-2.5 - twin steps always lose margin, gap-6 always gains, gap-4 is the knife edge. A DIP therefore needs r >> g: a huge jump landing on a twin step." (L180-185). Rests on "h_2 ~ p^2/2", which the document records as an observation (L217-218).
4. Shallow-extension cap: "A family maximiser's record window is a maximal GAP of its machine - it has no interior openings. Lifting e to the next gear q', the window can only grow by fusing ADJACENT gaps, whose shared endpoints become interiors; interiors must lie in the two tooth classes {0, -e} mod q', and THREE interiors would need three distinct residues inside a 2-element set - impossible" (L225-230).
5. "any 2-interior configuration needs ONE separation congruence mod q', which the lift choice (e mod q' is free) can always grant." (L232-233). Complete as stated.
7. Delta reduction: "with 3 not dividing e, gear 3 kills n = 0 and n = -e mod 3, so every survivor lies in the one remaining class c mod 3; writing n = 3k + c turns the gear-q condition into k != -c/3, (-e-c)/3 mod q, which is the tooth pair {0, -delta} translated by the single integer -c*3^{-1} mod Q. Translation does not move the gap multiset, and gaps in n are 3x gaps in k." (L277-282). Complete.
8. Prefilter: "every survivor of the smaller gears inside such a window must be killed by qt, i.e. must lie in {0, -delta} mod qt. The window's absolute position mod qt is free by CRT, so the condition on the window is exactly |{ j mod qt : ... }|  <=  2, and two distinct residues r1 != r2 force delta = +-(r1-r2) mod qt." (L287-294). Complete.
9. 3 | e: "For 3 | e the survivors occupy two classes mod 3, so a gap of 3G needs killed runs of length >= G-1 in BOTH sub-lattices, and both sub-lattices are translates of the same S_delta - hence such a delta must already be in the G >= 43 list." (L312-315). Complete at y = 19.
10. "A deficit can never exceed the increment F(new) - F(old), because the best extension is at least F(old)." (L367-369). Complete.
11. Lift residues at 23->29: "the openings around a record sit at 0, 2, 14, 75, 77, 79, so the 75-gap is either 0 -> 75 (killing the openings at 2 and 14, separation 12, forcing delta = -+12 mod 29) or its mirror 2 -> 77 (killing 4 and 65, separation 61 = 3 mod 29, forcing delta = -+3).
12. The dip: "it belongs to the STEP 11->13, not to any difference class - it needs both a twin prime step (bound grows only x1.42) and a clean extension of the extremal delta-profile (h_2 gains fully, x2.27); at 17 the profile must compromise (x1.28) while the bound grows x1.74." (L55-58); "Both coincidences - and the mod-6 quantum - meet only at 13." (L200-201). Ends there.
---

## The owner's words

none attributed to the human.

## Open leads

1. "F(2,53) >= 426 (pruned search still running; needs <= 486 for the tolerance constant; quadratic-law prediction ~441)" (L79-80); "The tolerance-constant computation still needs F(2,53) <= 486" (L145); again L462. No final value in this document.
2. "A per-difference Conjecture 6 would be a strictly sharper, previously unformulated statement." (L162-163) - not formulated.
3. Recorded here as an OBSERVATION with a candidate conjecture attached, not a claim." (L216-218).
5. Shallow-extension cap "proved for the observed configurations" (L225): "the endpoint triples have 3 distinct residues mod q' in every observed case; asserted" (L230-231) - no general statement.
6. Delta-profile law: mechanism: open; recall "50/50" at 17 (L75-76); nothing later picks it up.
7. "The per-difference family, the fixed-twin ladder F(2,y), and the FAMILY WINNER COUNTS (8, 16, 64, 64 at y = 11, 13, 17, 19) are candidate new sequences." (L465-467) - no submission reported.
9. "No kernel-checked theorem claims the table itself" (L114-115).
10. Ziller-Morack Conjecture 6 "(open; now known verified to p_n = 73 by their computation)" (L457-458).
11. Winner-count ladder and pattern counts have no stated law (L307-308, L352-353, L397-399).
