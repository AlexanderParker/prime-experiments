# Lane 39 - reader report (review 2026-11-14)

## Files and line ranges read

| # | file | range listed | range read |
|---|------|--------------|------------|
| 1 | docs/proof-search/lateral.md | 864-3007 | 864-3007 |
| 2 | docs/proof-search/lower-sieve.md | 1-162 (whole file) | 1-162 |
| 3 | docs/proof-search/lp-duality.md | 1-828 (whole file) | 1-828 |
| 4 | docs/proof-search/mechanic.md | 1-1110 | 1-1110 |

Every line in the lane list was read, in the order listed, with the Read tool in consecutive chunks (lateral.md in ten chunks, lower-sieve.md in one, lp-duality.md in four, mechanic.md in six). Nothing in the list was left unread. Nothing outside the list was read apart from the list file itself (research/proof/review_2026-11-14/lists/lane_39.txt).

Two boundary notes. lateral.md lines 1-863 and mechanic.md lines 1111-4067 belong to other lanes and were not read, so references from inside the ranges to material outside them (lateral items 1-45 and backlog history before round 25; mechanic's R11, R14, R15, R19, C26, C30, "rule 20") are reported only as they are cited. "Not picked up later" under letter f means not picked up within the lines of this lane.

Item counts per document (a / b / c / d / e / f / g): lateral.md 43 / 52 / 24 / 13 / 50 / 26 / 34; lower-sieve.md 9 / 14 / 4 / 6 / 9 / 5 / 9; lp-duality.md 24 / 21 / 10 / 4 / 21 / 13 / 13; mechanic.md 40 / 34 / 23 / 2 / 33 / 18 / 26. Totals 116 / 121 / 61 / 25 / 113 / 62 / 82.

Conventions: "L123" is a source line number in the document of that section. Quotes are verbatim. Items are numbered per letter per document so they can be counted.

---

# 1. docs/proof-search/lateral.md - lines 864-3007 (Rounds 25-31 of the Lateral lane)

The range starts at the heading "Round 25 (2026-08-29) - mandate restored: own backlog, own choice" (L864) and ends at the last line of the Round 31 reproduction pointers (L3007). Items 46-86, Refuted 30-66 and backlog U1-U24 fall inside it.

## a. OBJECTS

1. Mirror involution k -> -k (L866-868, L876-878). "Slot k is blocked iff a gear divides 6k-+1, invariant under k -> -k, so the OPENING SET IS EXACTLY CLOSED UNDER NEGATION; 0 is always an opening and P is odd, so 0 is the ONLY fixed slot and on indices the map is o_t -> o_{N-t}."
2. Exceptional window length g_j* (L879-883): the single length of "the window at t_j = -j/2 (mod N)" at which W_j(g) is odd.
3. Gear-p cell matrix M[i][s] (L904-911): "(p-2)x(p-2) integer CELL MATRIX M[i][s]" indexed by "(start phase i, n mod (p-2)) with n the EXPOSED-STEP COUNT of item 38"; it "carries the whole frequency-1/p transform of the gap histogram". "(p-2)^2 cells, p-2 mirror-fixed, (p-2)(p-1)/2 orbits, (p-2)(p-3)/2 FREE INTEGERS."
4. Gear-5 cell variables (L912-913): "(e,b,c) = (T[2][0], T[0][2], T[0][3]) and a = N/3 - b - c", giving N_0..N_4.
5. D and the bracket (L925-933): "D := (N_0+N_1) - (N_2+N_4)"; "the bracket B = H(1-omega)/omega"; "alpha_r = beta_r-beta_{-r}, beta_r = N_{r+1}-N_r".
6. Mean arm and crossing scale (L950-957): "THE MEAN ARM over all proper depths is ((2-phi)n_side^2 - N)/(N-1) -> (2-phi)N/9 = 0.042440 N"; "lam = 23.92 IS THE MACHINE SIZE AT WHICH DEPTH 1 BECOMES A TYPICAL ARM".
7. Phase-blind step model (L960): "(M[i][s] independent of i)".
8. Corridor-renewal ladder (L965-968): "(new construct). Model openings as an independent thinning, at the rate fixed by the true mean gap, of the slots exposed mod m; compute E[omega^gap] exactly by first passage on the m-cycle."
9. m29 depth spiral, streaming form (L986-989): "only opening RESIDUES mod 5 in a rolling J-buffer, since omega^5 = 1"; arms W_j.
10. Symmetry group of the opening set (L1080-1095): affine maps k -> ck + b carrying the opening set onto itself "are exactly {k -> ck : c = +-1 (mod q) for every gear q} = (Z/2)^m"; "THE FULL SYMMETRY GROUP OF THE OPENING SET INSIDE THE CIRCLE Z_P IS {identity, mirror} = Z/2, EXACTLY."
11. Exceptional window as an address (L1101-1110): "a depth-j window with endpoints x < y = x+g in [0,P) is self-mirror iff x + y = 0 (mod P) ... CENTRED ON THE ANTIPODE (g odd) or ON SLOT 0 (g even)"; "j even: g_j* = 2 o_{j/2}"; "j odd : g_j* = 2 b_{(j+1)/2} - P".
12. Antipodal slot and antipodal gap (L1134-1138): "the antipodal slot s = (P+1)/2"; "THE ANTIPODAL SLOTS (P+-1)/2 ARE OPENINGS AT EVERY MACHINE, the antipodal gap has length 1".
13. Fixed-point address of a palindromic tuple (L1147-1150): "exactly one candidate address k_w = -s * inverse(2) (mod P)".
14. Sigma(b) (L1180-1185): "Sigma(b) := sum_{g = -1 mod b} W_1(g)"; inversion "W_1(b-1) = sum_{t>=1} mu(t) Sigma(tb)".
15. Level count as divisor-closure statistic, and the LOSS RULE (L1190-1203): "#distinct = sum{phi(b) : b >= 2 divides g+1 for some REALISED gap g}"; "b is absent iff every multiple of b in [2,F+1] is (hole+1)".
16. Per-modulus residue counts (L1215-1223): "N_1^(p) := #{gaps = 1 mod p}"; "B_p = sum_s beta_s omega^s"; alpha_1(p).
17. CRT-lex odometer and its differences (L1352-1364): "CRT-LEX ORDER IS EXACTLY THE MIXED-RADIX ODOMETER on the digit vector"; "D(i, delta) = CRT( 0 for i'<i ; delta for i ; w_{i'} for i'>i ), w_i = -max(A_i) mod q_i"; "d_i = #distinct consecutive differences of sorted A_i".
18. Step-type law for a general removed set T (L1379-1382): "the sorted survivors' differences are {L+1 : L an INTERIOR maximal run of T} plus 1 if two survivors are adjacent".
19. Digital-sequence form Phi(t) (L1383-1386): "Phi(t) = sum_i A_i[j_i(t)] E_i mod P ... is an explicit bijection [0,N) -> O - a generalised van der Corput / Halton point set, in which F is exactly P times the sequence's DISPERSION."
20. 3n-integer streaming enumerator (L1415-1417, L1587-1591): "an exact sieve-free O(n)-memory streaming enumeration of the opening set at any machine, in phase order, from 3n integers (n radices + 2n strides)". Named, not built.
21. Per-gear eigenvalue factor set and degeneracy group (L1421-1432): "S_q = {q-2} u {-2cos(2 pi r/q)}"; "the degeneracy group is exactly (Z/2)^{#gears}".
22. Tooth-counterfactual family V(y) (L1474-1481): "Keep the mirror symmetry (teeth +-v_q) and let v_q range over {1..(q-1)/2}: every member has the SAME period, the SAME survivor count prod(q-2) (the sharing law) and the same per-gear density - only positions move." |V(y)| = 30 / 180 / 1440 / 12960 at m11/13/17/19.
23. The m-sweep (L1502-1505): "every vector is v_q = m^{-1} mod q for some m; the twin is m = 6".
24. Family step statistics (L1669-1691): F_2, F_3, "the increment F(M+q') - F_2(M)", "budget slack" F(M+q') - F(M) - q', "law margin s_min - inc"; "(A) = full V(y'), (B) = new gear's tooth pinned to the twin's".
25. Conditioning ladder (L1779-1783): "pin the twin's own value on a growing prefix and re-rank".
26. Self-mirror window span formulas and exception list (L1793-1803, L1817-1819): "j = 2i : t_j = -i, SPAN = 2 * o_i"; "j = 2i+1 : t_j = M - i, SPAN = P - 2 * o_{M-i}"; "THE SELF-MIRROR WINDOW AT DEPTH j IS THE BALL OF j+1 CONSECUTIVE OPENINGS CENTRED ON A MIRROR CENTRE".
27. Involutions sigma_S (L1829-1833): "flip gear q's sign for q in S"; "#fix = N/prod_{S}(q-2)".
28. G(M) (L1877-1879): "G(M) = min(hole) - 1 = the largest G with every g <= G realised".
29. Endpoint cell matrix C[a][b] (L1889-1895): "#gaps from an opening at residue a to the next at residue b, both in the exposed set A_p"; "the mirror acts as C[a][b] = C[-b][-a] ... whose fixed cells are the anti-diagonal b = -a".
30. Q*_J(M; q') (L2153-2155): "the maximal span of a word-legal J-window (middles 0 or +-2v_q' mod q', nonzero classes strictly alternating, padded middles transparent)".
31. Pcong (L2174-2175): "Pcong := "F(M) mod q' in {0, A, B}", A = 2v_q' mod q', B = q' - A" (Constructor's proposed predicate).
32. P3 (L2192): "P3 := Q*_3 > F_2 + s_min".
33. SPEC_J (L2210-2211): "SPEC_J := max(F_2..F_J) <= F_2 + s_min" (Constructor's spectrum-plus-depth certificate).
34. The map R_J (L2228-2229): "R_J(t) = -(t+J) on depth-J window indices (mod N), k -> -(k+span) on addresses, w -> reverse(w) on words, r -> -(r+span) on killing residues."
35. Ghat, Shat, Dhat (L2277-2296): "Ghat(m) = sum over openings o of g(o) e(-mo/P) (the GAP-WEIGHTED opening transform)"; "Ghat = lambda*Shat + Dhat, lambda = P/N, with Shat(m) = prod_q hat_q(m c_q) CLOSED FORM. c_q = (P/q)^{-1} mod q"; "The residual Dhat is the gap-FLUCTUATION transform".
36. L1 mass S_q (L2302-2303): "S_q = (q-2) + sum_{k=1}^{q-1} |2 cos(2 pi k / q)|".
37. L2cert (L2323-2324): "the smallest L whose Chebyshev bound drops below 1".
38. L(M) (L2528-2529): "the longest realised legal word, = D_g - 1 = A_kill - 1 - computed in the residue-run form".
39. Admissibility of the bare alternation (L2567-2569): "Call (a,b,a) admissible if some residue mod 5 (and mod 7) carries the partial sums r, r+a, r+a+b, r+2a+b outside the gear's tooth pair."
40. Depth-2 slack and d_0 (L2588, L2599-2607): "slack = F + q' - F_2 over V(y)"; d_0 = the first gap; "By mirror symmetry the two gaps around slot 0 are (d_0, d_0)" (the wrap pair).
41. Record mirror partner and its transfer-coordinate form (L2624-2634): "k' = P - k - s (mod P) is an opening whose interior offsets are the reversed s - o_i ... and k + k' + s = P"; "(k, c_q) -> (P0 - k - s, P0 - c_q mod q)".
42. Bare letters and T (L2788-2800): "a, b be the two BARE letters (a = d' = 2*6^{-1} mod q' with the small representative, b = q' - a, so a + b = q' and 3a = q' -+ 1), a_min = min(a,b) = a, and G = F(M + q')"; "T = floor((G - 2)/q')".
43. Closure inequality and (B') (L2832-2847): "G <= ( q'(F_2 + c_A) - 4 c_A ) / ( q' - 2 c_A )"; "8 F <= q'^2 - (eps + 12) q' + 16" with "eps = F_2 - F and c_A = 4", named "the JACOBSTHAL-SQUARE condition"; "(B') L(M) <= 2 F(M+q')/q' + 1 [THEOREM, item 84]".

## b. EXACT LAWS (with stated status)

1. Item 46(a) WINDOW PARITY (L875-885). Status: "(r25; proved, elementary, and script-verified exact)". "for every depth j, W_j(g) is EVEN for every g except the single length g_j*". "Asserted j = 1..12 at m11-19, with g_j* predicted in advance and matched every time."
2. Item 46(b) WORD REVERSAL (L886-891). "the depth-j gap-word census is EXACTLY reverse-symmetric and every PALINDROMIC word count is EVEN except one word per depth." "Asserted j = 2,3,4 at m11-19". (Later narrowed by Refuted 46, L1949-1955.)
3. Item 46(c) ADJACENT-GAP COROLLARY (L892-897). "ANY ADJACENT CONFIGURATION WITH g_1 = g_2 ... OCCURS AN EVEN NUMBER OF TIMES." "Measured #(F,F) = 0 at m11/13/17/19."
4. Item 46(d) wrap-gap finding (L898-902). "EVERY full-period ghist row in data/gap_pair_hist.csv carries N-1 gaps, not N ... dropped the WRAP-AROUND gap (size k_1 = 3,3,5,5,5,7,7 at m11..31)."
5. Item 47 GEAR-p CELL DECOMPOSITION and MIRROR RELATION (L904-921). Status "(r25; proved + exact)". "THE MIRROR RELATION: 2 (N_1 - N_4) = N_2 - N_3, exactly, every machine". "Asserted from full-period scans at m11-19 and from the census at m11-31; the partial-coverage m37 row is carried as a CONTROL and fails".
6. Item 48 PARITY THEOREM (L923-931). "THEOREM. D := (N_0+N_1) - (N_2+N_4) is ODD at every machine, equivalently (N_2+N_3) - 2N_0 = 2 (mod 4). THE POLE PHASE 126 IS NEVER ATTAINED EXACTLY." "Asserted at m11..m31". (Its gear-5-uniqueness half is superseded by item 56, L1228.)
7. Item 49(a) mean-arm identity (L950-954). "sum_{j=1..N-1} What_j(omega) = (2-phi) n_side^2 - N". "Verified over ALL N-1 depths, exactly and real, at m11 and m13."
8. Item 49(b) phase grading (L960-964). Measured: "N_2/2N_1 = 1.200 -> 1.065 and N_3/2N_4 = 1.833 -> 1.126 at m11..29, and the blind model recovers |H| to 91.5% -> 95.7%".
9. Item 49(c) corridor ladder gate and table (L965-980). "GATE: at m = P the model reproduces the machine to 1e-9 (asserted)."
10. Item 50 m29 depth spiral (L986-995). Measured over the full m29 period, "all gates green": "|W_1|/N = 0.2023 at arg 126.06 deg"; W_2 arm ladder "-9.20, +33.90, +66.47, +87.71, +113.15, +118.78 deg at m11..29".
11. Item 51 SYMMETRY GROUP IS EXACTLY Z/2 (L1078-1099). Status "(r26; proved, brute-force gated)". "Gated at m11 over ALL 240 units x 385 shifts = 92,400 affine maps, at m13 over all 2,880 units"; "Brute-forced over all 2P rotations and reflections at m11 and m13."
12. Item 52 EXCEPTIONAL WINDOW ADDRESS (L1101-1130). Status "(r26; proved + gated)". "VERIFIED against the exact full-period W_j census at m11..m29 for every depth j <= 12: the set of g with W_j(g) odd is exactly {g_j*}, no exceptions." Corollary "g_j* = j (mod 2)".
13. Item 53 g_1* = 1 ALWAYS (L1132-1144). Stated as a theorem with proof in the text: "W_1(g) IS EVEN FOR EVERY g >= 2, at every machine, unconditionally."
14. Item 54(a) FIXED-POINT CRITERION (L1147-1154). "THEOREM: #occ(w) is ODD iff w occurs at k_w - an O(#gears) test." "Gated at m11..m23 against the exact period census: the criterion predicts the parity of EVERY palindromic 2- and 3-tuple."
15. Item 54(b) REVERSAL (L1155-1166). "#occ(w) = #occ(reverse w) EXACTLY". "Gated: the realised 4-tuple dictionaries at m23/m29/m31/m37 are exactly reverse-closed (15,696 / 45,854 / 115,193 / 291,675 tuples ...)". Audit: "82 word decisions, EVERY reverse pair agreeing".
16. Item 54(c) exceptional window never qualifying (L1167-1173). Checked: "at every rung 11->13 .. 47->53 and every depth j <= 7, all 66 cells negative."
17. Item 55 MULTIPLICITY THEOREM (L1175-1186). "THEOREM. mult(2 cos(pi a/b)) = Sigma(b) := sum_{g = -1 mod b} W_1(g), INDEPENDENT of a."
18. Item 55(a) parity of multiplicities (L1187-1189). "EVERY eigenvalue multiplicity of A is EVEN except that of the eigenvalue 0. Asserted exactly at m11..m29 for every b <= F+1."
19. Item 55(b) level count and LOSS RULE (L1190-1205). TRUE row 21, 41, 113, 183, 363, 549, 981, 1,813, 2,467 at m11..m41. "LOSS RULE, exact at all nine machines"; "phi(85)+phi(88)+phi(90) = 128 at m41, pre-registered and matched."
20. Item 55(c) rigidity (L1206-1210). Floats "<r~> = 0.7206 ... 0.6938 at m11..m41 ... still ABOVE GUE's 0.6027 everywhere, and P(s < 0.1 mean) = 0 exactly".
21. Item 56 EVERY GEAR IS PARITY-OBSTRUCTED (L1212-1231). "THEOREM: for every gear p >= 5 and every machine, alpha_1(p) is odd, so B_p is never exactly real". "Asserted at m11..m29 for every p in the gear set plus 41 and 43".
22. Item 57 THE 2n-GAP REORDERING LAW (L1350-1393). Status "PROVED, WITH ITS VALUES AND MULTIPLICITIES". "#distinct differences = sum_i d_i"; "the count is 2n". (a) cyclic closure free; (b) "all orderings at n <= 4, twelve sampled at n = 5,6"; (c) "Gated on 400 random removals"; (d) "Gated exactly at m7..m17". Prior-art status: "KNOWN IN MECHANISM" (L1387).
23. Item 58 DEFLATION (L1395-1417). Gated: "Over 60 admissible re-choices of the teeth at mods [5,7,11,13] the distinct-difference count is 2n = 8 EVERY TIME while F ranges over [10,18]"; "coprime NON-prime moduli [8,9,25] with two-point removals also give 2n"; lex-index displacement counts "5, 25, 95, 368, 1362 at n = 2..6".
24. Item 59 DEGENERACY LAW (L1419-1443). "lambda(j) = lambda(j') iff j'_q = +-j_q at every gear ... #distinct = prod (q+1)/2 and ties = P - prod (q+1)/2, EVERY machine." Stated as "now a theorem everywhere". m29 test: "all 8,164,800 desymmetrized levels rebuilt, exactly those 6 pairs found, each recomputed at 60 decimal digits - ALL SIX SEPARATE, smallest separation 8.635e-14".
25. Item 60(a) exact gear-5 asymmetry ladder (L1447-1457). "-0.863636, -0.839286, -0.730507, -0.640249, -0.644811, -0.623140, -0.594340, -0.577765" at m11..m37, exact.
26. Item 60(b) amplitude plateau (L1458-1470). Exact at m11..m37: "1.125953, 1.036230, 1.015003, 1.013946, 1.019315, 1.016081, 1.009970, 1.014085". Cross-gates "all passing" at all eight machines.
27. Item 61 TOOTH COUNTERFACTUAL percentile table (L1472-1509). "exhaustive, exact". Twin's percentile 20.0 / 18.1 / 26.4 / 17.1 % at m11/13/17/19.
28. Item 62 family statistics (L1667-1719). "Exhaustive and exact at m11..m19". Law margin: twin "at the 66.8-83.3 percentile of it at all four steps". Increment law "VIOLATED by 13.3 / 13.9 / 14.5 / 21.7 percent of members"; pinned "0 / 0 / 1.1 / 6.5 percent". Cross-validation: "reproduces Constructor's independently computed R68 witness table at the three steps that overlap - 0, 2, 0 ... against caps 4, 6, 6".
29. Item 63 m23 pinned family (L1721-1760). "|V| = 12,960, exhaustive and exact": F percentile 11.9%, F_2 3.1%, increment 56.0%, budget slack 49.3%; increment law "violated by 5.7% of this pinned family".
30. Item 64 marginal-effect measurements (L1762-1786). eta^2 values (gear 7: 0.092 / 0.091 at m13/m17; gear 11: 0.066 at m19); "(v_5,v_7) = (1,1) has the HIGHEST mean F of the six at m13 ... and m17"; twin inside that class "at the 1.7 / 6.9 / 4.6 percentile".
31. Item 65 self-mirror address and span formulas (L1788-1824). "Verified for every depth j = 1..30 at m7..m23." Exception list "m7 : j = 3,7,9,11,14  m11 : j = 11  m13/m17/m19/m23 : NONE." Kernel reference: "Formalist's kernel lemma `Mirror.none_of_at_most_one` is machine-free except for `hexc : L t0 <> 2*F`"; at depth 2 "hexc <=> d_0 <> F, with d_0 = 2,3,3,5,5,5 against F = 5,7,11,18,25,34 at m7..m23".
32. Item 66(a),(c),(d) (L1826-1864). (a) "#fix = N/prod_{S}(q-2) (gated at m23 for |S| = 1, 2, 7 and by formula for all 127 subsets)" - recorded as "REPLICATION, NOT A NEW RESULT". (c) word reversal is the same involution, "Verified cell for cell at m7/m11/m13, depths 2,3,4". (d) transfer supersets gap_tuples_37_4_transfer (2,435,140 tuples, 546 palindromes) and gap_tuples_41_4_transfer (4,239,676; 874) reversal-closed.
33. Item 67 holes (L1866-1885). "min(hole)/F = 0.818, 0.944, 0.760, 0.706, 0.953, 0.931, 0.830, 0.923, 0.990 at m13..m43"; "G >= 2n (n = #gears) at all ten machines and is TIGHT at m13 (G = 8 = 2*4)". Status: "closes U11 as a measurement, leaves a conjecture" (C-U11, "NOT PROVED").
34. Item 68 endpoint cells (L1887-1923). Mirror "C[a][b] = C[-b][-a] (asserted cell for cell at m11..m23, gears 5 and 7)". "gear 5's length-class asymmetries come out a_2 = 2*a_1 EXACTLY at all five machines (19/38, 165/330, 2199/4398, 34069/68138, 656539/1313078)".
35. Item 69 RECORD LAW IS FAMILY-WIDE (L2147-2167). "max( F_2(M), max_{J >= 3} Q*_J(M; q') ) = F(M + q') EXACTLY". "ASSERTED AT 30 + 180 + 1440 + 12960 + 12960 = 27,570 COUNTERFACTUAL MACHINES ... zero exceptions." For the twin machine: "Constructor's attainment theorem (R68) proves this".
36. Item 70 residual violators (L2169-2189). Pinned violation rates "0 / 0 / 1.11 / 6.53 / 5.75 percent"; Pcong sensitivity 0.0% / 34.0% / 5.6%; "best predictor of the form "F(M) mod q' in S" ... reaches 57.9% balanced accuracy".
37. Item 71 depth-4 window and flank condition (L2191-2207). "P3 := Q*_3 > F_2 + s_min is SOUND (implies violation at all 27,570 members, zero false positives) and INCOMPLETE"; peel bound "Q*_3 > F_2 + s_min forces MIN FLANK > s_min (asserted at all 27,570)".
38. Item 72 spectral vs arithmetic (L2209-2224). "SPEC_5 is sound at every step tested and certifies 0.3-1.2% of the family against word-legality's 96-100%."
39. Item 73 MIRROR LEVER HYPOTHESIS IS A THEOREM AT EVERY DEPTH >= 3 (L2226-2255). "THEOREM. For every J >= 3 the self-mirror depth-J window is NEVER word-legal." "GATED at m11/m13/m17/m19/m23 (q' = 13,17,19,23,29), J = 2..7, 185 assertions."
40. Item 74 (L2257-2271). Attaining count even "(gated at every non-empty cell, J >= 3)". "IT YIELDS NO INEQUALITY ON F_J OR Q*_J." Status: "(PROVED for counting arguments over the word-legal family; JUDGMENT, NOT RESULT for "no argument of any kind".)"
41. Item 75 pole identity (L2273-2296). "What(m) * (1 - e(m/P)) = - e(m/P) * Ghat(m)". "Verified at ALL nonzero frequencies at m11/m13/m17/m19, max relative error 6.95e-16 / 3.49e-16 / 2.93e-16 / 5.07e-16". Parseval share "0.7683, 0.7385, 0.7117, 0.6902 at m11..m19 - DECREASING".
42. Item 76 L1 bound blind to teeth (L2298-2313). "sum_m |Shat(m)| / P = prod_q S_q / q ... does NOT depend on v_q". "ASSERTED: the L1 mass is IDENTICAL (4.898341 / 9.643122 / 19.669645 at m11/m13/m17) at ALL 30 / 180 / 1440 counterfactual tooth vectors".
43. Item 77 second moment (L2315-2339). Var(N_L) "exactly closed form ... (item 21; gated against the direct count)". Chebyshev at L = F-1: "vacuity 15.8x / 55.8x / 347.4x / 4496.1x, GROWING"; "spearman(F, L2cert) = -0.038, +0.023, -0.186".
44. Item 78 L on the family (L2551-2564). "Max L over the FULL family is 1, 3, 3, 3, 5 at 7->11 .. 19->23 against the real machine's 0, 1, 1, 1, 2".
45. Item 79 admissibility (L2566-2585). "P(L >= 3 | not admissible) = 0.0000 / 0.0000 / 0.0001 / 0.0000"; "every L >= 3 word built from the bare letters a, b is admissible (0 exceptions in 21,357 rows; the 15 non-bare rows at 19->23 use a + q')".
46. Item 80 depth-2 slack (L2587-2596). "The tail reaches zero at exactly ONE of 14,616 exhaustively enumerated old machines: V(19)'s (1,1,4,3,5,2) with F = 26, F_2 = 50".
47. Item 81 (L2598-2610). "F_2 >= 2 d_0 at every symmetric two-tooth sieve (gated at 15,217 old machines)"; stated as "A THEOREM".
48. Item 82 (L2612-2620). "(D) fails at 0 / 1 / 1 / 36 / 203 rows of 30 / 180 / 1,440 / 12,960 / 142,560 (0.00-0.56%) and at 1 of 8,414 sampled rows at 23->29; the increment law fails at 13.3 / 13.9 / 14.5 / 21.7 / 22.3%."
49. Item 83 record mirror (L2622-2640). "THEOREM ... Gated at 24 records ... 150 assertions, partner always a distinct slot."
50. Item 84 SPECTRUM BOUND ON L (L2787-2823). "A THEOREM": "(SIMPLE) L(M) <= 2T + 1, and letter-aware L(M) <= 2T + 1 - p"; "(PARITY) L(M) <= max(2T, 2*floor((G - 2 - a_min)/q') + 1)". "UNCONDITIONAL given R68 and T3". Corpus table m11..m53; "TIGHT at m11, m13, m29."
51. Item 85 (L2825-2854). "c_A c_B <= S_2 = F + q' - F_2 HOLDS AT ALL TWELVE CORPUS STEPS"; "The closure bound is TRUE at all 12 machines where G is on record (gated). The CONDITION holds at 8 of 13 steps m11..m59 ... and fails only at the five small ones (m11, m13, m17, m19, m29)".
52. Item 86 (L2856-2892). "THE BOUND HOLDS AT EVERY ROW ... 0 violations in 165,584"; "spearman(L, a_min) = -0.277, +0.006, +0.065, +0.088, -0.159, -0.245".

## c. UNEXPLAINED REGULARITIES

1. alpha_1/alpha_2 ladder (L935-938, L1036-1039, L1447-1453). U6: "WHY does alpha_1/alpha_2 converge on -1/phi? Measured, not derived" (L1036). At m37 it "CROSSES -1/phi ... and keeps rising ... decaying, but not turning" (L1450-1453). No mechanism given for the ladder.
2. Amplitude plateau (L957-959, L1458-1465). "m17-onward flatness, 1.0158 +- 0.25%"; later "OSCILLATES inside [1.0100, 1.0193] from m17 on with no monotone trend". Item 49(c) offers "the cancellation of a decaying shallow drift against a rising deep drift" (L977-979) but "the plateau's WIDTH and the DIRECTION of its break are not settled" (L981-982) and "the "which model" question was mis-posed" (L1464).
3. W_2 arm ladder (L990-993): "STILL CLIMBING TOWARD THE POLE PHASE, but the increment COLLAPSED from +25.4 to +5.6."
4. "#(F,F) = 0 at m11/13/17/19" (L897) - measured zero, no mechanism; routed.
5. Phase-blind model (L962-964): recovers |H| "to 91.5% -> 95.7%" and "THE GRADED PART IS SHRINKING".
6. Holes in the top band (L1201-1202, L1293-1295, L1869-1872): "every observed hole is in the top half of the range"; "min(hole)/F" >= 0.7059 at nine machines. Also "G >= 2n ... at all ten machines and is TIGHT at m13" (L1878-1879). C-U11 "NOT PROVED" (L1881).
7. Rigidity (L1206-1208): "<r~> ... still ABOVE GUE's 0.6027 everywhere" at m11..m41.
8. Gear 7 vs gear 5 asymmetry decay (L942-945): "max|alpha|/N 0.259 -> 0.164 over m11..37 vs gear 5's 0.141 -> 0.019".
9. Twin machine low-F placement (L1489-1491, L1742-1744, L1784-1786): "IN THE BOTTOM FIFTH TO QUARTER OF ITS OWN COUNTERFACTUAL DISTRIBUTION at every machine tested"; 11.9% at m23 (pinned). "THE TWIN VECTOR IS A LOW-F OUTLIER INSIDE THE HIGH-F CLASS ON EVERY AXIS ANYONE HAS PROPOSED. Three mechanisms dead in two rounds".
10. Depth trend (L1680-1682, L1745-1752): at m19 "17.1 / 12.3 / 6.3 for F / F_2 / F_3"; at m23 "F_2 is at the 3.1 PERCENTILE"; "m13/m17 said the opposite".
11. Law margin placement (L1692-1696): twin "at the 66.8-83.3 percentile of it at all four steps".
12. Increment-law violation rates on the family (L1699-1706, L2617): "13.3 / 13.9 / 14.5 / 21.7 [/ 22.3] percent ... the rate GROWS with the machine"; pinned "0 / 0 / 1.1 / 6.5 percent".
13. Exception list for span_self(j) = F_j (L1817-1819): "m7 : j = 3,7,9,11,14  m11 : j = 11  m13/m17/m19/m23 : NONE" - no rule for which j given.
14. Gear-7 leading orbit migration (L1897-1902): gear 5 "ONE STABLE LEADING ORBIT, (0,2), at all five machines"; gear 7's "(0,2), (0,2), (0,0)fix, (4,3)fix, (4,3)fix ... FROM m17 ON IT IS A MIRROR-FIXED CELL".
15. Record law on the family (L2155-2161): "27,570 COUNTERFACTUAL MACHINES ... zero exceptions"; the reason given is "Both ingredients survive moving the teeth, so the theorem OUGHT to be family-wide - and the test says it is" - no family-wide proof stated.
16. Depth-3 violators' middle (L2206-2207): "41-100% of depth-3 violators have their middle equal to the MINIMAL legal letter s_min."
17. "Every deepest word at every step is LITERAL (0 padded letters)" (L2560-2561; A6 L2674-2675).
18. Real machine's L placement (L2558-2560, L2581-2584): "at or below the family median at every step and in the bottom 1.2% of the sampled pinned family at 23->29"; "the low-outlier-inside-the-high-class pattern of rounds 27-28".
19. "Deep words need one SMALL common letter (b = 3 or 5 maximises the mean L at every step from 13->17)" (L2580-2581).
20. Family depth-2 statistics (L2591-2592, L2603-2604): "max(F_2 - F) = 4, 7, 11, 14, 24, strictly increasing"; "Excluding wrap-pair members the minimum slack is 8 / 6 / 6 / 5 / 4 / 9 - POSITIVE at every step".
21. Corpus ratios (L2840-2842, L2850): "F / RHS falls 0.87 (m41) -> 0.78 -> 0.70 -> 0.59 -> 0.57 (m59), and F/q'^2 sits in 0.038..0.052 at every step"; eps "measured 2..16, no trend".
22. Letter-size behaviour on the family (L2871-2882): "a_min = 1 (letters 22, 1) never reaches L = 3 in 12,960 rows, while a_min = 5 (letters 18, 5) reaches L = 5"; "The best single correlate found is the PADDED supply, spearman(L, n_0) = +0.311."
23. Spectrum-bound tightness (L2863-2865, L2904-2907): "Tightness by step: 86.7 / 84.4 / 31.7 / 4.8 / 13.3 / 15.7% (SIMPLE)" - "falls with the step - the opposite direction from the corpus".
24. Closed-form energy share (L2292-2293): "0.7683, 0.7385, 0.7117, 0.6902 at m11..m19 - DECREASING".

## d. OWNER'S WORDS

Only items 3 and 8 are attributed in the text to "the human"; the others are attributed to "the brief", "the manager" or "mandate" and are listed with that attribution.

1. Mandate (L864, L866): round title "mandate restored: own backlog, own choice"; "the permitted MIRROR-LAW item"; "(what the brief asked for)" (L892). Followed: items 46-48. The adjacent-gap corollary was "ROUTED TO THE MANAGER, not developed here" (L897).
2. The brief (L1063): "the brief's optional item ("what OTHER counting arguments does the lever unlock?")". Followed: items 51-56. Outcome (L1096-1099): "the lever "cap at one, parity gives zero" is worth EXACTLY ONE UNIT - a factor of two in a counting argument - and there is no mod-4 version to hope for from any symmetry of the machine."
3. THE HUMAN (L1351): item 57 is "(r27; the human's sort-step idea, routed by the manager)". The routed item's "own stated promise" is quoted at L1529-1531: "the machine = a trivial product order x an arithmetic shuffle, and every hard question is a property of the shuffle alone" (also at L1412-1413 as "THE DOC'S OWN FRAMING"). Followed through: the 2n law was proved with multiplicities (item 57), prior art checked in-round ("KNOWN IN MECHANISM", L1387), then item 58: the framing "IS TRUE AND EMPTY: the trivial side is trivial for reasons independent of the arithmetic. Closed line, not a route." (L1412-1414). Refuted 41 (L1534): "The LAW is true and now proved; the ROUTE is dead." Reported to the manager at L1600-1603.
4. The brief (L1632-1634, L1697): "the brief's own item first - my round-27 discovery extended from F to the statistics the LIVE ROUTE actually consumes"; "This is the measured room the brief asked for". Followed: items 62-63; result: law margin favourable, budget slack "essentially undistinguished" (L1709-1711).
5. The brief (L1853-1855): "The brief's question "where else does it bite?" therefore has a smaller answer than hoped: the two assets round 25 listed separately are one object."
6. Mandate limits (L1173, L1585-1586): "(Reported for the route, not developed - mandate.)"; U13 "routed as a QUESTION to the manager rather than worked here (mandate)".
7. Job-completion rule (L1645, L1727, L2050): "per the job-completion rule I stopped it and delivered the exhaustive PINNED family instead". Followed; full V(23) family enumerated in round 30 (L2530-2531).
8. THE HUMAN (L2764-2768): "BRIEF CHANGED MID-ROUND. The round opened as a kill attempt on round 30's mod-{5,7} admissibility lemma (item 79). The manager redirected on the human's call ("testing the bare-alternation lemma is Constructor's gate, not lateral work") to three new items: (1) the spectrum bound on L as a theorem and a table; (2) re-pose (B); (3) one lateral framing tested on the family." Followed: "The original pre-registration ... was written but NOTHING from it was computed; it is recorded as superseded ... and is not scored" (L2769-2771). Items 84, 85, 86 delivered.
9. The brief, round 29 (L2119-2124): items (a) residual increment-law violators after pinning, (b) even-J reversal symmetry, (c) "the anchor-235 floor in additive characters". Outcomes: (a) "The answer to the brief's question is therefore NO, and decisively so where it matters" (L2185-2187); (b) a theorem (item 73) and "a clean negative on the inequality question" (item 74); (c) "one new exact identity, one proved obstruction, and an honest "it is the scan in disguise"" (L2123-2124).
10. The manager (L2534-2536): "The manager's addendum (residue-run L; record-law F(M+q') from one lower period) is what the vehicle does."
11. The manager's headline (L2161-2163, L2488-2491): round 28's constraint "no derivation from the current structural set alone can be valid, because a counterfactual violates the budget" / "the round-28 headline "no structural-only proof can work" needs one qualification, and it is favourable: the RECORD LAW is structural".
12. The manager's framing (L2896-2900, L2940-2941): "THE FRAMING "SMALL LETTERS = LONG IMITATIONS" (the manager's item (3), and my own F2/F4)". Tested on the family; refuted: "the manager's letter-size framing does not survive contact with the data".
13. The manager's form (L2815-2816): "The manager's own G/a_min form is weaker at all twelve."

## e. CLOSINGS

Class (i) = refuting instance in the repo's own data; (ii) = proved impossible inside the repo; (iii) = closed by a label; (iv) = closed as "a count"; (v) = dropped without a reason. Where the text closes a line by completing or answering it, that is stated in place of a class.

1. Refuted 30, P4 corridor ladder converges upward (L999-1002): (i). "m=5 is below, every m >= 35 is ABOVE ... and m=385 is 9.1% high at m19."
2. Refuted 31, P5 (L1003-1005): (i). "4.8/4.5/4.3% at m19/23/29 and SHRINKING."
3. Refuted 32, P6 (L1006-1010): (i), model output. "M1 gives 1.060, 1.055, ... 0.906 at y = 41..449 - a slow DECLINE."
4. Refuted 33, "The 1.015 amplitude near-law is a machine-independent invariant" (L1011-1014): (i). "it is already 11% off at m11".
5. The r21 pole-phase pin as an exact statement / U3 (L927-931, L1031): (ii). Parity theorem; "this kills it by arithmetic". Scope line L946-947: "It kills the pin as an EXACT statement; the measured +-4 deg is a different quantity."
6. A mod-4 lever from any symmetry (L1096-1099): (ii), item 51. "there is no mod-4 version to hope for from any symmetry of the machine."
7. Refuted 34, gear 5 the only parity-obstructed gear (L1235-1242): (ii), by item 56's theorem. "The round-25 GF(2) test was sound but answered a NARROWER question than its label".
8. Refuted 35, "#distinct eigenvalues = |Farey(F+1)| - 2" (L1243-1247): (i). "true only at m11"; TRUE row vs published row at L1197-1198.
9. Refuted 36, "s_min/s_mean descends to Hall's 3/pi^2" (L1248-1252): (i). "dips to 0.2422 at m37".
10. The 2n reordering as a route (L1406-1414, Refuted 41 L1529-1534, L1600-1603): (i). "Over 60 admissible re-choices of the teeth at mods [5,7,11,13] the distinct-difference count is 2n = 8 EVERY TIME while F ranges over [10,18]". "Closed line, not a route."
11. The 2n law's novelty (L1387-1393, L1602-1603): (iii). "PRIOR ART (checked in-round, web): KNOWN IN MECHANISM. Langevin's theorem ... Fried-Sos ... The finite CRT version is folklore-grade."; verdict "KNOWN IN MECHANISM / PARTIAL OVERLAP".
12. U5, accidental cosine collisions (L1419-1443, L1561-1562): (ii) theorem (coprime conductors), plus the m29 60-digit test. m31's 613 "are covered by the theorem and were NOT re-measured (1.3e8 labelled levels is not memory-safe here ...)" (L1439-1441).
13. Refuted 37, "alpha_1/alpha_2 -> ... -1/phi" (L1513-1519): (i). m37 exact: "alpha_1 = 4,107,707,379, alpha_2 = -7,109,650,222, ratio -0.577765" (L1447-1448); "+0.0403 past it at m37, still rising".
14. Refuted 38 / U9, plateau breaks downward (L1520-1523, L1458-1465, L1563-1564): (i). "the m31 -> m37 move is UP"; U9 closed "answered as far as the data go, with the question re-posed as mis-framed".
15. Refuted 39, angular coherence (L1524-1525, L1496-1501): (i). "spearman(F, dispersion) = -0.14 / -0.20 / -0.11".
16. Refuted 40, "m is small" (L1526-1528, L1502-1505): (i). "the median F is 28.0, EXACTLY the full family's median ... the sweep's minimum F = 20 at m = 12, not at m = 6".
17. A structural-only proof of the increment law (L1699-1702): (i). "VIOLATED by 13.3 / 13.9 / 14.5 / 21.7 percent of members ... No argument using only "same gears, same density, symmetric teeth" can prove it."
18. Refuted 42, span_self <= 0.8 F_j (L1927-1933): (i). "span_self(j) = F_j EXACTLY at m7 (j = 3,7,9,11,14) and m11 (j = 11)".
19. Refuted 43, P14 (L1934-1937): (i). "the largest is gear 7 (m13/m17) or gear 11 (m19), never gear 5".
20. Refuted 44, P3 increment near the middle (L1938-1943): (i). "25.0, 23.6, 61.5, 14.9 percent".
21. Refuted 45, the (v_5,v_7) mechanism (L1944-1948, L1774-1778): (i). "conditioning on (v_5,v_7) makes the twin MORE extreme, not less, and its class is the highest-F class."
22. Refuted 46, "exactly one WORD of odd multiplicity" (L1949-1955): (i). "m7 depth 2 has five words of odd multiplicity".
23. Item 66(c), word reversal as a second lever (L1850-1855): (i). "Verified cell for cell at m7/m11/m13 ... the two assets round 25 listed separately are one object."
24. U10 claim (L1840-1849): withdrawn, not closed. "U10 REMAINS OPEN, BOTH CANDIDATES".
25. U7 (L1887-1923, L2019-2020): closed as answered by measurement; "the decay half answered only in the endpoint normalisation and explicitly left open in the bracket one". The bracket-normalisation half is not picked up afterwards in the lines read: (v) for that half.
26. U11 (L1866-1885, L2021-2022): closed "as an exact measurement over ten machines, with the conjecture it becomes named as C-U11". The proof attempt stops at an in-repo named obstruction: "exactly the covering-half obstruction Constructor's N(M) negative names" - closest to (iii).
27. P13 of round 28, "every even g <= 12 and every ODD g is realised at m >= 17" (L1993-1996): (i). "19 is a hole at m19; 57 at m31; six odd holes at m37".
28. Item 70, Constructor's congruence shape Pcong (L2169-2189, Refuted 48 L2352-2353): (i). "34.0% at 17->19 and 5.6% at 19->23".
29. Refuted 47, A0 (L2343-2351): (i). "41.4% - 100% of depth-3 violators have middle exactly s_min."
30. Refuted 49, A4 (L2354-2357): (i). "REFUTED at 17->19 (97.57%) and at 19->23 (95.95%)".
31. Refuted 50, A5 (L2358-2361): (i). "sensitivity 0.0% / 4.0% / 28.2%".
32. Refuted 51, A6 (L2362-2364): (i). "0.0% / 0.0% / 30.5% / 53.6%".
33. Refuted 52, A7 (L2365-2368): (i). "1.11, 6.53, 5.75 percent".
34. Refuted 53, C2 (L2369-2373): (i) on the level. "0.7683 / 0.7385 / 0.7117 / 0.6902".
35. Refuted 54, C3 (L2374-2376): (i). "2.740 at m11".
36. Refuted 55, item 29(a)'s per-frequency formula (L2377-2385): (i). "the discrepancy at m11 is 1.0e+2 at the first 385 frequencies".
37. SPEC_3 and SPEC_4 as certificates (L2218-2220): (i). "they certify 437 and 5 genuine violators at 19->23".
38. Even-J symmetry as a source of an inequality; mirror-lever thread (L2263-2271, L2432-2434): (ii) for counting arguments. "(PROVED for counting arguments over the word-legal family; JUDGMENT, NOT RESULT for "no argument of any kind".)"; "now closed as far as this lane can take it".
39. Any bound built from |Shat| alone (L2298-2313): (ii) with (i). "does NOT depend on v_q, because k -> k v_q permutes the summands"; L1 mass identical "while F ranges over [6,11] / [10,25] / [14,32]".
40. Second-moment / Chebyshev route (L2315-2334): (i). "L = F: bound 49.0 / 612.6 / 6373.2 / 81565.3 against TRUE 0 - no certificate at any machine"; "why moment methods never bite (items 34a, 43): not weakness, but wrong variable."
41. The anchor-235 floor in characters (L2335-2339): closed by an internal label with term counts quoted - "the character form of W is exact and is the SCAN IN DISGUISE - term counts 48 / 96 / 190 / 312 / 490 scan tests ... but the disguise NAMES the irreducible object, Ghat." Closest to (iii).
42. (B) "L(M) bounded" as a structural statement (L2561-2564): (i). "The L = 5 member ... is V(19)'s (1,2,5,2,1,5) with v_23 = 9 (letters 18, 5): word [5,18,5,18,5] at openings 808282..808333".
43. Refuted 56-62 (L2644-2663): (i) each. 56: "It is 1, 3, 3, 3, 5." 57: "Max L = 3 in 8,414 rows." 58: "Gear 5 carries 0.173 at 17->19". 59: "0.401 and 0.214". 60: "BALANCED ... at 11->13, 19->23 and 23->29". 61: "61.1 (<=) / 34.9 / 54.8." 62: "Max 14."
44. U19 (L2698-2701): closed as answered by item 79.
45. The round-31 kill attempt on item 79's lemma (L2764-2771): dropped on redirect; reason given is the human's call ("testing the bare-alternation lemma is Constructor's gate, not lateral work"). "NOTHING from it was computed".
46. (B) as posed (L2842-2847, L2974-2978): retired on a measured trend with no refuting instance quoted for unboundedness - "(B) as posed - "L bounded by an absolute constant" - is probably false in the limit (F/q' is measured growing, 0.54 .. 2.64) and is NOT NEEDED." Replaced by (B') plus a condition carrying an outside name, "the JACOBSTHAL-SQUARE condition"; "WHAT WOULD PROVE IT: an explicit quadratic upper bound on the Jacobsthal function of the primorial with constant below 1/8" (L2848-2849): (iii) for the residual.
47. Refuted 63, "SMALL LETTERS = LONG IMITATIONS" (L2896-2900): (i). "P(L>=3) = 0 at a_min = 1 over 12,960 rows at 19->23".
48. Refuted 64-66 (L2901-2909): (i) each. "7.8%"; "13.3% (SIMPLE) / 16.5% (PARITY)"; "It loses at m17 as well (3 against 1)."
49. U21 (L2946-2947): handed over - "taken by Constructor this round as its bare-word cap".
50. U1, U2, U4, U6 (L1030-1031, L1277, L1562): closed by completing the computation (items 50, 49, 55, 60a).

## f. LOOSE ENDS (not picked up later within lines 864-3007)

1. The (F,F)-even / "cap at one proves none" lever as an actual counting argument (L895-897 "ROUTED TO THE MANAGER, not developed here"; L1171-1173; handoff L1306-1308 "a first-moment argument only has to reach "fewer than two""). Later rounds make the hypothesis a theorem (item 73) and say "the only remaining lever work is Formalist's instantiation" (L2434); no such counting argument appears.
2. U8 kernel handoffs (L1043-1045, L1278-1280, L1302-1305, L1568 "U8 (kernel handoffs) is with Formalist"). Outcome not stated here beyond references to `Mirror.none_of_at_most_one` (L1790), `antipode_open` (L2486), `Mirror.mirror_gear` (L2740).
3. U10 (L1289-1292): "Where could a mod-4 lever come from? ... a free Z/4 action on a SUBSET of configurations (e.g. the qualifying family), or a pairing not induced by a map of Z_P at all. Named, not built." Still listed untouched at L2963.
4. U14 (L1587-1591): streaming phase-order enumerator, "Named, not built". Untouched at L2963.
5. U15 (L2033-2043): two-way interaction sweep for item 61's mechanism; "That repeated shape is itself the clue and is the thing to attack next." Untouched at L2963.
6. U16 (L2044-2050): F_3 at m23; "If the trend is real it is the single most route-relevant fact in this line". Untouched at L2963.
7. U17 (L2440-2446): "IS Ghat COMPUTABLE BELOW A SCAN? ... Named, not built." Untouched.
8. U18 (L2447-2453): record law on the asymmetric family; "Named, not built; cheap at m11/m13." Untouched.
9. U20 (L2706-2712): "is the non-wrap depth-2 slack bounded below uniformly? Measured min 4-9." Untouched at L2963.
10. U22 (L2949-2953): "What is the smallest c_A that survives the padded letters?"
11. U23 (L2954-2958): "IS THE SPECTRUM BOUND TIGHT INFINITELY OFTEN?"
12. U24 (L2959-2962): padded supply n_0; "Unclaimed."
13. U12(iii) (L1578-1579): "the same percentile for F_2 and for the hole list" - F_2 was done (item 62); the hole-list percentile does not appear.
14. U13 (L1580-1586, L2062-2071): budget-slack null model routed to the manager; this lane's replication ends "If U13 comes out the same way, the honest headline is "the room is in the increment law, not in the budget"". The manager's result is not in these lines.
15. C-U11 (L1880-1885): "every g <= 2 * #gears is realised. NOT PROVED". Not revisited.
16. U7's bracket-normalisation half (L1920-1923, L2019-2020): "which I did NOT reproduce"; "explicitly left open in the bracket one".
17. m41 histogram (L1597-1599): "If an exact m41 histogram ever lands ... the U6 question "does the overshoot decelerate to a limit" becomes decidable."
18. LP thread (L1309-1312; L2742-2743): symmetric-subspace restriction "UNTESTED, offered not claimed ... Not built or measured here"; "your "value classes coarser than mirror orbits" was not looked at (no time); unclaimed."
19. Formalist offers (L1605-1608, L2738-2741, L2984-2989): item 59's counting half and item 57's 2n law as kernel targets "(offered, not claimed)"; "F_2 >= 2 d_0 is a one-line theorem"; "item 84 is kernel-shaped and short". No uptake recorded here.
20. Harvester request (L2990-2993): prior-art check for spectrum-bound-on-L.md and "is there an explicit quadratic upper bound on the Jacobsthal function of a primorial with a constant below 1/8".
21. Twin's F / F_2 percentile in the FULL family (A) at m23 (L1732-1734 "NOT MEASURED and is a scoped next-round item"; L2127-2128 "still not measured"). Round 30 enumerates the full 19->23 family (142,560 rows, L2530-2531) for L, slack and (D); the F percentile in family (A) is not stated.
22. W_2 arm ladder (L990-993), "STILL CLIMBING TOWARD THE POLE PHASE" - not revisited.
23. Correction "flagged for golden-spectral-gap.md" (L2384-2385) - not recorded as made.
24. Mechanic handoffs with no recorded uptake: reverse-class halving (L1299-1301), transfer-sweep halving (L2734-2737), spectrum bound "as a length cap before enumeration" (L2979-2983).
25. Item 85's caveat (L2851-2854): "the closure is conditional on exactly Constructor's open (A-pad)."
26. Constructor handoff (L2072-2078, L2462-2479): "the NEW GEAR'S TOOTH POSITION carries most of it and the old machine's arithmetic the rest"; "What the residual set needs is a DEPTH-4 word-legal window ... plus a FLANK condition". No derivation follows in these lines.

## g. CONSTRUCTION ARGUMENTS (and where each stopped)

1. Negation symmetry -> parity (L876-897). "Slot k is blocked iff a gear divides 6k-+1, invariant under k -> -k, so the OPENING SET IS EXACTLY CLOSED UNDER NEGATION ... N = prod(q-2) is odd so 2t = -j (mod N) has EXACTLY ONE solution." Stopped at L895-897: "a counting argument that caps such configurations at ONE proves there are NONE. Measured #(F,F) = 0 at m11/13/17/19. ROUTED TO THE MANAGER, not developed here."
2. Exposed set -> cell decomposition (L904-911). "Openings lie on the exposed set A_p (|A_p| = p-2) and p-2 consecutive exposed phases span exactly p slots, so ... zeta^{gap} depends ONLY on (start phase i, n mod (p-2))". Stopped at the free integers, L910-911: "(p-2)(p-3)/2 FREE INTEGERS. AT p = 5 THAT IS THREE - for every machine, for ever."
3. N/3 odd -> pole phase unattainable (L925-931). Stopped at L946-947: "Honest scope: the parity floor forces |dev| > 0 by only ~1e-6 deg. It kills the pin as an EXACT statement; the measured +-4 deg is a different quantity."
4. Why gear 5 is special (L939-945): "realness costs (p-1)/2 integer equations, so at p = 5 it is ONE ratio chasing one irrational while at p = 7 THREE independent asymmetries must vanish at once." Stopped at the measured comparison, L942-945.
5. Corridor depth and flatness (L976-984): "The flatness is the cancellation of a decaying shallow drift against a rising deep drift as the machine's own corridor depth grows with it." Stopped at L981-984: "HONEST OPEN PART: the plateau's WIDTH and the DIRECTION of its break are not settled".
6. Tooth pairs -> symmetry group (L1080-1099). "preserving O means permuting each tooth pair {+-u_q}; adding the two requirements cu + b = -+u gives 2b = 0 (mod q) with q odd, so b = 0"; "Anything acting on windows preserves the CIRCULAR order of Z_P, so it is a rotation k -> k+b or a reflection k -> b-k." Stopped at L1096-1099: "worth EXACTLY ONE UNIT ... A finer parity must come from something that is not a symmetry of the opening set."
7. Self-mirror window address (L1104-1112): "self-mirror iff x + y = 0 (mod P), i.e. 2x + g in {P, 2P}, so it is CENTRED ON THE ANTIPODE (g odd) or ON SLOT 0 (g even)." Carried through to "g_j* IS SCAN-FREE AT EVERY MACHINE" (L1110).
8. Antipodal slots are openings (L1134-1144): "6s = 3(q+1) = 3 (mod q), while 6(+-u_q) = +-1 by the tooth law. So s is a tooth iff 3 = +-1 (mod q), i.e. q | 2 or q | 4 - impossible for q >= 5." Carried through to "W_1(g) IS EVEN FOR EVERY g >= 2".
9. Reversal of kill words (L1155-1159): "realisability is reverse-invariant - including for MERGE KILL WORDS, since the old machine's openings and the new gear's teeth are both negation-symmetric."
10. Exceptional window never qualifying (L1167-1173): "The exceptional window sits against slot 0 or the antipode, where the gaps are the machine's shortest, so it is NEVER qualifying: checked ... all 66 cells negative." Stopped at L1173: "(Reported for the route, not developed - mandate.)" Replaced by item 73's theorem (L2249-2251).
11. Subset keeps a hard gap (L1208-1210): "deleting levels only lengthens spacings, so a subset of a set with a hard gap keeps it."
12. Odd gap-1 count -> every gear obstructed (L1213-1231): "alpha_1 = ... = even - ODD - even + even = ODD != 0." Stopped at L1228-1231: the "MEASURED half ... is still the real explanation of why gear 5's bracket looks real and gear 7's drifts."
13. Odometer -> 2n (L1352-1370): "The lex successor increments the last non-maximal digit i and wraps everything below it"; "d_i = 2 at every gear because the teeth {u, -u} are NEVER adjacent (adjacency needs 3 = +-1 mod q, i.e. q | 4) and 0 is never a tooth." Stopped at L1392-1393: "The delta that survives is technical: the exact multiplicity table, the free wrap, order-independence."
14. Free cyclic closure (L1371-1375): "the last-to-first difference has first coordinate w_1 = -max(A_1), which is 1 when q_1-1 is exposed and 2 when q_1-1 is a tooth (q_1 = 5 or 7) ... For a general two-point sieve the wrap CAN be a 2n+1-st value."
15. Deflation of the reordering (L1396-1414): "the count depends on each gear ONLY through "how many distinct interior run lengths does the removed set have" ... So the reordering is an exact change of coordinates that DISCARDS precisely the arithmetic F depends on. And F is not a statistic of the phase-order -> natural-order PERMUTATION at all: a permutation records order, F needs the metric, and the metric lives in the VALUES Phi(t)." Stopped at L1414: "Closed line, not a route."
16. Coprime conductors -> no accidental collisions (L1421-1432): "the K_q have pairwise COPRIME CONDUCTORS, hence each is linearly disjoint from the compositum of the others and meets it in Q, so every ratio is RATIONAL." Carried through to the degeneracy group.
17. Forced teeth, moved (L1474-1481): "The gears are the problem; the teeth are forced (v_q = 6^{-1} mod q). Move them. ... F is invariant under k -> +-k+b but NOT under k -> ck, so F genuinely varies". Stopped at L1495-1509 ("TWO MECHANISMS PROPOSED AND BOTH REFUTED"; "no p-value is claimed") and L1784-1786 ("Three mechanisms dead in two rounds, and the shape of all three deaths is the same.").
18. Increment law not generic (L1699-1708): "No argument using only "same gears, same density, symmetric teeth" can prove it." ... "The new gear's tooth carries most of the law and the old machine's arithmetic the rest". Stopped at L1706-1708: "a decomposition of the law's difficulty that no scan of the real machine can state, because the real machine is one point."
19. Self-mirror span is typical (L1812-1824): "the self-mirror window is centred on a fixed point of the geometry rather than chosen for its size, so its span is a TYPICAL j-window span (~ j*P/N) while F_j is the MAXIMUM." Stopped at the exception list (L1817-1819) and at depth 2: "hexc <=> d_0 <> F" (L1821).
20. C-U11 counting argument (L1881-1885): "(a window of length g needs g-1 interior slots blocked, and n gears supply at most 2 blocked residues each in a short window) gives the right shape but does not show the CRT system with the two ENDPOINTS LEFT OPEN is solvable - which is exactly the covering-half obstruction Constructor's N(M) negative names."
21. Mirror and fixed cells (L1903-1908): "THE MIRROR CONSTRAINS PAIRED ORBITS AND SAYS NOTHING ABOUT FIXED CELLS, so a drift that has migrated onto the anti-diagonal is exactly a drift the parity argument cannot touch." Stopped at L1922-1923: "U7's ORBIT half is answered; its "why so much slower" half is answered only in the endpoint normalisation." (L1906-1907 as written also says gear 5 "is the only parity-obstructed gear", while item 56 at L1212 states "EVERY GEAR IS PARITY-OBSTRUCTED".)
22. Record law is structural (L2158-2167): "Constructor's attainment theorem (R68) proves this for the TWIN machine out of CRT plus the two-tooth structure. Both ingredients survive moving the teeth, so the theorem OUGHT to be family-wide - and the test says it is. ... THE IDENTITY THAT COMPUTES F(M+q') FROM THE OLD MACHINE IS STRUCTURAL; only the SIZE of Q*_J is arithmetic." Stopped at L2165-2167: "it is an obstruction to bounding Q*_J, and that is a strictly smaller target than "the merge step"."
23. Kill arity and the peel bound (L2200-2207): "counterfactual machines exist whose kill arity exceeds the real m19's, so the real machine's shallow J_max is itself arithmetic, not structural." "F_2 >= g_L + w and F_2 >= w + g_R give span <= F_2 + min(g_L, g_R), so Q*_3 > F_2 + s_min forces MIN FLANK > s_min". Stopped at L2205-2207: "It says nothing about the middle".
24. Self-mirror window never word-legal (L2228-2251): J odd - "its central middle is the gap straddling the antipode, of length 1 ... that needs 3 = +-1 mod q', i.e. q' | 2 or q' | 4 - impossible"; J even >= 4 - "its two CENTRAL middles are BOTH d_0 ... T3 forbids two equal nonzero classes in a row, and 0 < d_0 < q' forbids both being padded." Stopped at J = 2, L2244-2245: "the ONE depth needing a hypothesis, and there it is exactly d_0 != F."
25. Ceiling of the reversal lever (L2263-2271): "R_J is span-preserving, so the only object it adds to a counting argument over the word-legal family is the QUOTIENT by an involution, of cardinality |family|/2. Every consequence is the SAME ONE UNIT". Stopped at L2270-2271: "(PROVED for counting arguments over the word-legal family; JUDGMENT, NOT RESULT for "no argument of any kind".)"
26. Walk transform (L2275-2296): "From the exact recursion W(s) = 1 + B(s+1) W(s+1) ... SO THE WALK HAS NO FOURIER CONTENT OF ITS OWN." Stopped at L2293-2296: "The residual Dhat is the gap-FLUCTUATION transform: no closed form, and it is depth-1 adjacency selection".
27. L1 mass blind to teeth (L2302-2309): "does NOT depend on v_q, because k -> k v_q permutes the summands ... SO NO BOUND BUILT FROM |Shat| ALONE CAN DETERMINE F."
28. (B) is not structural (L2561-2564): "CRT, the mirror, T2/T3, R89/R90 and the record law hold at every member, and the family's L is 1.5-2.5x the real value and grows with the step. Any proof of (B) must use the teeth."
29. Where the teeth enter L (L2573-2585): "The real machine's alternation is NOT admissible at 13->17 (6,11,6), 17->19 (6,13,6) and 23->29 (10,19,10) - its L <= 2 there is decided by gears 5 and 7 alone, R74's mechanism - and IS admissible at 19->23 (8,15,8)." Stopped at L2584-2585: "Letter COUNTS predict L weakly (spearman 0.2-0.4 pinned); the remainder is adjacency, the depth-1 object of item 75."
30. Wrap pair (L2599-2610): "By mirror symmetry the two gaps around slot 0 are (d_0, d_0), so F_2 >= 2 d_0 at every symmetric two-tooth sieve ... and the depth-2 half can fail by this window alone whenever 2 d_0 > F + q'." Stopped at L2608-2610: "the only depth-2 failure mode found on the family is the ONE depth at which the mirror lever needs a hypothesis (J = 2 ...), and that hypothesis is a closed form on the real machine."
31. Mirror on records (L2636-2640): "maximisers of Q*_J at J >= 3, and of F_J wherever span_self != F_J, come in pairs, so a search that has found one is provably incomplete and the partner's address is known". Stopped at L2640: "No inequality (item 74)."
32. Spectrum bound (L2791-2805): "T3 makes the nonzero classes strictly alternate, so any two CONSECUTIVE nonzero letters sum to at least a + b = q'"; "R68's ATTAINMENT THEOREM (proved) gives span + before + after <= G with before, after >= 1." Carried through to L(M) <= 2T + 1; "no cover half, no phase saturation, no property of M's gears beyond distinctness of openings."
33. Closure of the chain (L2830-2854): "because the bound is LINEAR in G, substituting it into R99 removes (B) altogether without circularity." Stopped at L2837-2839 (the condition "fails only at the five small ones ... where q' is too close to 2c_A = 8 for the denominator to help") and L2851-2854: "c_A = 4 is a LITERAL-letter constant; the padded letter at m31 has eps = -17 ... So the closure is conditional on exactly Constructor's open (A-pad)."
34. Letter size and L (L2866-2892): "a_min is a BIJECTIVE relabelling of v_q' on 1..(q'-1)/2, so eta^2(L | a_min) = eta^2(L | v_q') exactly"; "THE MECHANISM, and it is not supply either." Stopped at L2889-2892: "the "arithmetic of the teeth" in (B) is not one line. Its SIZE half is now a theorem (item 84); its residue half is Constructor's corridor; the two are orthogonal, and neither alone predicts L."

---

# 2. docs/proof-search/lower-sieve.md - lines 1-162 (whole file)

Title (L1): "The lower sieve and the new gear (the human's construction)". Header (L3-5): "Manager, round 29 (2026-09-02)"; "666 rungs, q_next <= 5000, 5/5 gates after one correction".

## a. OBJECTS

1. Lower sieve and new gear (L9-11): "A machine is two parts: the LOWER SIEVE - the gears found so far, a periodic word of period P = product of the gears - and the NEW GEAR q. The lower sieve repeats up to q^2 and finds the primes there; then gear q joins it, and the next machine's window runs to q_next^2."
2. Section of the rung q -> q_next (L19-21): "slots q^2 < 6k+1 < q_next^2, numbers 6k_lo-1 .. 6k_hi+1. The lower sieve's twin spots there are the slots with neither number divisible by a gear below q."
3. Bite, masked product, death rung (L27-35): "the slots whose death rung is q"; "Most are masked: by a smaller gear on the same side when m is composite ..., or on the other side"; "A bite - a lower-sieve twin spot actually removed by gear q - is q x prime beside a prime."
4. Lift (L64-65): "adding gear q lifts the period-P word to q copies and deletes the class +-u_q."
5. Copy j and the residue histogram n(r) (L96-107): "in copy j (slots jP .. jP+P-1) a hit lands on an already-blocked slot (nothing) or on an old opening (a new block)"; "Let n(r) be the number of old openings a in [0, P) with a = r mod q."
6. Stride pattern / copy profile (L106-109): "The whole stride pattern is the residue histogram n(r) of the old openings mod q read through the pairing j -> +-u - jP."
7. Wasted-stride fraction (L110-112): "the fraction of gear q's strides wasted on already-blocked slots is 1 - prod (1 - 2/g)".
8. Untouched copy (L115-122): a copy in which every hit of the new gear lands on an already-blocked slot.
9. Pair weight (L149-151): "c_g(D) = g-2 if g | D, g-3 if D = +-2u mod g, g-4 otherwise; pairs of openings at spacing D carry the weight prod_g c_g(D)."

## b. EXACT LAWS (with stated status)

1. Section decomposition (L25-30). "Forced and checked at every rung (gates L1, L2)": "The lower sieve's twin spots in the section are exactly the new twins plus the slots whose death rung is q", and gear q "is the ONLY gear that can bite one there". 666 rungs, q_next <= 5000.
2. Where gear q lands (L31-33). Forced: "Gear q's class +-u_q meets the section at the numbers q x m, m = +-1 mod 6 in (q, q_next^2/q) ... one to six slots, at least (q-1)/3 slots apart."
3. Bite counts (L46-47, gate L4). Measured over 666 rungs: "gear q bites 0 spots at 502 rungs, 1 at 146, 2 at 15, 3 at 3, never more; the bitten fraction of the section's spots is below 0.047 at every q >= 300."
4. Twin between kills (L47-48, gate L5). Measured: "at every rung q >= 300 there is a new twin between any two consecutive kills of gear q."
5. Two lifts deleted (L64-67, gate L3, "printed for q = 7, 11, 13"). Forced: "Every opening of the old word is deleted in exactly 2 of its q lifts - never in all of them, never in none"; "it thins every spot by the same factor (q-2)/q."
6. One lift per window (L67-69). "the lifts of one old opening that land there number at most one once P > W (q >= 11)".
7. Copy formula (L101-106). "Forced (S1, S2, checked by direct enumeration to q = 17)": "new blocks in copy j = n(u - jP mod q) + n(-u - jP mod q), summing to 2N over the q copies".
8. Palindromic copy profile (L108-109). "n(r) = n(P - r) up to the slot a = 0, and the copy profile is palindromic: copy j and copy q-1-j get the same number of new blocks up to 1."
9. Wasted fraction (L110-112). "0.40, 0.57, 0.65, 0.70, 0.74, 0.77, 0.79 at q = 7 .. 29, rising to 1."
10. Untouched copies (L119-122, gate S3). "Only at that first step. ... From {5, 7, 11} + 13 on every residue mod q holds an old opening and no copy is ever untouched again". Lower sieves {5} to {5..23}, new gear 7 to 29 (L93-94).
11. Flat profile (L124-127, gates S4, S5). Measured: new blocks per copy "20-23 (q = 13), 169-178 (17), 2340-2351 (19), 32923-32935 (23), 548402-548442 (29)"; spread/sqrt(mean) "0.66, 0.68, 0.23, 0.07, 0.05".
12. Bounded equidistribution (L127-133). Stated as forced: "|n(r) - N/q| < 3^m whatever q is (measured at most 2, 3.4, 4, 6, 17 for q = 13 .. 29)."
13. Pair-weight factors (L149-154). "Forced mechanism": "x 3 for 5 | D, x 5/3 for 7 | D, x 9/7 for 11 | D: 30 -> 3, 210 -> 5, 2310 -> 6.43 from the first three gears alone".
14. Spacing measurement (L156-160). 501 sections, 1000 <= q <= 5000, D <= 450: "Over all 450 spacings observed / predicted averages 0.991 (min 0.924, max 1.105)"; "The most frequent spacing below 2700 is 2310 (9759 pairs), then 420, 2550, 1890, 210."

## c. UNEXPLAINED REGULARITIES

1. At most three bites (L46-47): "3 at 3, never more" over 666 rungs. The candidate slots number "one to six" (L32); no reason for the cap of three is given, and the Q1 answer uses "at most three isolated near-twins" (L50).
2. Bitten fraction "below 0.047 at every q >= 300" (L47).
3. Gate L5 (L47-48): "at every rung q >= 300 there is a new twin between any two consecutive kills of gear q" - measured; no mechanism.
4. Cited from other documents (L57): "F/W measured near 1/4 and not rising"; and (L59-60) "every measurement says the window outruns it (W ~ q^2 while the gaps inside the window are ~ ln^2 q)".

## d. OWNER'S WORDS

1. The construction (L1, L9-17): "(the human's construction)" - lower sieve plus new gear, with "Q1 when gear q joins the lower sieve, what is its contribution inside the new section (q^2, q_next^2), and can that contribution be a permanent blocking condition; Q2 what does the new gear change in the lower sieve itself - can a new gear block the lower sieve's twin spots." Followed through: section 2 (666 rungs, gates L1-L5) and section 3 (gate L3). "Answer to Q1. ... A permanent blocking condition inside a window cannot come from the new gear." (L50-54). "Answer to Q2. A new gear never blocks a twin spot of the lower sieve; it removes two of its q copies." (L73-74).
2. Section-view rule (L83-84): "The section-view rule - every check on the new part only - is exactly this construction's reading of the machine."
3. Stride follow-up (L90, L98-99): "The new gear's stride over the lower sieve (human's follow-up)"; "the human's "2, 3, 5, length 30" is gear 5 alone, five slots; 7 x 30 = 210 numbers is 35 slots; gear 7 hits 10 of them." Followed through: section 5 (gates S1-S5; "4/5 gates, S5 refuted in the flat direction", L94).
4. The human's example (L114-117): "{5} + 7 (35 slots, 7 copies of 5): copy 0 one hit ... UNTOUCHED; copy 1 two hits, one new block; copies 2, 3 one hit each, new; copy 4 two hits, both new; copy 5 two hits, one new; copy 6 one hit ... UNTOUCHED. The mirror pair 0, 6." Followed: untouched copies exist "Only at that first step" (L119).
5. Corrections to the human's reading (L139-141): "Two corrections to the human's reading of the copy tables, for the record. Copy 0 of the {5, 7} lower sieve under gear 11 is not untouched: gear 11 makes one new block there, at the slot (11 | 13) - the gear's own prime. Untouched copies exist only at {5} + 7."
6. Spacing follow-up (L143): "Twin-twin spacings on the section (human's follow-up: 210, 2310, 2520)". Followed through: section 6. Result (L160-162): "So yes: twins favour 210 and 2310, and 2520 only as a multiple of 210. The trend is the lower sieve's pair weight, inherited by the twins because twins are the word's openings that turned out prime - CRT, not a new law."

## e. CLOSINGS

1. Q1, a permanent blocking condition from the new gear (L50-54): closed on the measured gates L4 and L5 (666 rungs; "never more"; q >= 300) together with the forced spacing "(q-1)/3": "it cannot join two of the lower sieve's gaps into a block, because its own kills never even close the gap between two of themselves." No refuting instance or in-document proof for all q is quoted; the stated support is measurement.
2. The remaining danger of Q1 (L54-60): passed to a named question elsewhere - "That is the F/W question of the record law (word-tree.md section 3, killer-spec.md 3.1: F/W measured near 1/4 and not rising)". Closest to (iii) (in-repo label), with a measurement cited.
3. Q2, a new gear blocking a lower-sieve twin spot (L64-67, L73-74): (ii). "Every opening of the old word is deleted in exactly 2 of its q lifts - never in all of them, never in none".
4. Which copies survive in a window (L75-76): passed by name - "is the residue-vector question of the provenance pass (uniform over tooth-avoiding vectors, word-tree.md section 8)". Closest to (iii).
5. Pre-registered "gear q's kills as q x primes" (L86-88): (i). "they are q x every m = +-1 mod 6 in the band, the composite m masked on the same side" (instances at L34: "47 x 49, 997 x 1001").
6. Pre-registered S5, square-root fluctuation (L126-127): (i). "measured 0.66, 0.68, 0.23, 0.07, 0.05 - refuted, the spread is bounded, not square-root."
7. A rich or poor copy (L131-133): (ii) via the inclusion-exclusion bound. "a new gear never finds a rich copy or a poor one, it takes 2N/q from each copy up to a constant."
8. Untouched copies beyond the first step (L119-122, L139-141): (i). "Copy 0 of the {5, 7} lower sieve under gear 11 is not untouched: gear 11 makes one new block there, at the slot (11 | 13)".
9. Twin-twin spacing preference as a new law (L160-162): (iii). "CRT, not a new law." (after the measured match "0.991 (min 0.924, max 1.105)").

## f. LOOSE ENDS

1. The F/W question (L54-60): "It could only come from the lower sieve's longest run of blocked slots - the record gap F, a period-scale object - reaching the window length W." Pointed to other documents; not continued here.
2. Which copies of a spot survive in a given window (L75-76) - pointed to "the provenance pass"; not continued here.
3. The cap of three bites (L46-47) and gate L5 (L47-48) are measured statements; the document gives no statement for q < 300 in L5 and no argument for "never more".
4. "the old openings' residues mod 11 miss {4, 9}" (L119-120) - noted, nothing further.
5. 2310 measured 6.55 against predicted 6.92, and 2520 measured 5.32 against 5.56 (L158) - the differences are not discussed.

## g. CONSTRUCTION ARGUMENTS (and where each stopped)

1. Only gear q can bite in its section (L27-30): "gear q's whole contribution is the set of lower-sieve twin spots it bites, and it is the ONLY gear that can bite one there: every other gear is already in the lower sieve, and gear q_next kills nothing below q_next^2."
2. Where its class lands (L31-35): "at the numbers q x m, m = +-1 mod 6 in (q, q_next^2/q) ... one to six slots, at least (q-1)/3 slots apart. Most are masked".
3. The new gear cannot build a block (L50-60): "it can only shorten the lower sieve's list by a few isolated entries, it cannot join two of the lower sieve's gaps into a block, because its own kills never even close the gap between two of themselves. A permanent blocking condition inside a window cannot come from the new gear. It could only come from the lower sieve's longest run of blocked slots - the record gap F, a period-scale object - reaching the window length W." Stopped at L56-60: "That is the F/W question of the record law ... In this construction the danger is never the new part; it is whether the old part's worst stretch ever catches the window, and every measurement says the window outruns it".
4. Lifts (L64-71): "adding gear q lifts the period-P word to q copies and deletes the class +-u_q. Every opening of the old word is deleted in exactly 2 of its q lifts ... so no single new gear can block a twin spot of the lower sieve; it thins every spot by the same factor (q-2)/q." Stopped at L74-76: "Over all later gears the copies of one spot thin like prod (1 - 2/g) - to density zero, never to zero. Which copies survive in a given window is the residue-vector question of the provenance pass".
5. Stride formula (L101-109): "Gear q hits jP + a iff a = +-u - jP (mod q), so new blocks in copy j = n(u - jP mod q) + n(-u - jP mod q)"; "The old word is a mirror, so n(r) = n(P - r) up to the slot a = 0, and the copy profile is palindromic".
6. Bounded spread (L127-133): "The reason is forced once seen: n(r) counts the t < P/q with r + qt open, a two-forbidden-residues-per-gear condition on t, and inclusion-exclusion over the m gears has 3^m terms each with error below 1, so |n(r) - N/q| < 3^m whatever q is". Stopped at L131-133: "it takes 2N/q from each copy up to a constant."
7. Window inside copy 0 (L135-137): "once P > W (q >= 11) the window sits inside copy 0, and gear q's in-window hits on old openings are the near-twins of section 2 (at most three per rung); everything else it strides over below q_next^2 is already the lower sieve's."
8. What the construction separates (L80-84): "the new gear's own action in the window is tiny and fully listed (at most three near-twins), and everything that could threaten twins lives in the lower sieve's period-scale behaviour, i.e. the record law and (D)."
9. Pair weight (L149-154, L160-162): "pairs of openings at spacing D carry the weight prod_g c_g(D) ... 2520 = 2310 + 210 gets only 210's factor (11 does not divide it)." Stopped at L161-162: "inherited by the twins because twins are the word's openings that turned out prime - CRT, not a new law."

---

# 3. docs/proof-search/lp-duality.md - lines 1-828 (whole file as listed)

Contents: "Cumulative state" block (L3-47, "nothing here is new"), Round 29 (L51-438), Round 30 (L442-828). The file ends inside the round-31 pre-registered predictions (E17-E20').

## a. OBJECTS

1. Composed level-2 relaxation (L6-12): "the COMPOSED LEVEL-2 RELAXATION of "machine y has a fully blocked window of width W": one 0/1 variable per phase tuple of every gear and every pair of gears, block sums, pairwise-consistency links, the exactly-valid degree-2 COVERING CUTS at each position, and one RECURSION ROW".
2. Recursion row (L10-12): "`sum_q S_q(r_q) - sum_{i<j} n_ij(r_i,r_j) >= |pos|` whose coefficients are max-cover counts over the lower gears."
3. Dual certificate (L12-15): "An infeasibility certificate of that polytope is an exact rational DUAL certificate that no such window exists, i.e. `F(y) <= W` with no census, no period and no word list - only the primes up to y."
4. Case split (L15-21): "Fix the phases of the k smallest ("held") gears; every position they block is already covered, so the obligation shrinks to a smaller position set over the remaining gears, and a certificate in EVERY case is a certificate of the rung. Cost is a PRIMORIAL IN k (1, 5, 35, 385, 5005, 85085 cases at k = 0..5)".
5. Windowed form (L21-23): "prescribe open positions; a certificate then says an adjacent gap PAIR is unrealised".
6. Lifted LP and V* (L23-27): "the loop's limit is the optimum `V*` of ONE LIFTED LP with an atom-distribution variable per position, so `V* < |pos|` (or an empty lifted polytope) is an exact dichotomy - certifiable or never".
7. Increment width (L34-35): "`W_inc = F_2(M) + s_min(q')`"; round 30 uses "the manager's F(M) + q' = 171" under the same name and keeps the two apart (L449-452).
8. W_u(y) (L39): "it is a width, `W_u(y)`, with a closed form" (the row's uniform frontier).
9. Verdict types (L43-47): "a CERTIFIED verdict carries an exact rational dual certificate re-checked from its own integers; a REFUTED verdict carries an exact rational point verified IN the polytope; a STALL is an undecided cell and NEVER a verdict".
10. Margin (L85-87): "`margin` = rhs - lhs, the per-case slack of the certificate inequality"; margin column in the manifest.
11. Mixed split / refinement move (L133-139, L155-160): "THE CASE SPLIT DOES NOT HAVE TO BE UNIFORM IN k. Refining only the cases that fail costs q_{k+1} cells each instead of multiplying the whole sweep by q_{k+1}".
12. Witness (L144-148): "AN EXHIBITED CONFIGURATION, no period scan" - a phase vector with prescribed open positions, "Re-checked from its own numbers by CRT."
13. EMPTY (L185-187): "the LIFTED POLYTOPE IS EMPTY: level-2 consistency alone excludes a fully blocked window ... before the recursion row is consulted at all."
14. W_c(y,k) (L199-208, L226-227): per-case critical width, "bisected with the sign pattern asserted width by width around the crossing"; "W_c(41,3) = 81 is case 0's threshold; the FULL split's threshold is the max over 385 cases".
15. Offset (L238-252): "the offset V* - |pos| at the increment width" (also written G).
16. W_inc - F(q') (L256-261): "the quantity that decides certifiability at all".
17. Mirror of a case (L265-273): "reflect(i) = W - 1 - i"; "the case at held phases ws and the case at (1 - W - ws) mod q"; mirror orbit; self-mirror case.
18. Value classes (L283-286): distinct "(V*, |pos|) pairs" over the cases of a sweep.
19. Price table (L458-469): cases, mirror orbits, self-mirror case, |pos|, free n, cols, links per level.
20. Tree with root level and refusals (L490-493, L510): "every refusal split on gear 17 into 17 children at k = 5"; "REFUSED (NOCERT-SPLIT)".
21. Mirror transcription maps (L630-634): "m_q(r) = (1 - W - r) mod q, rho(i) = W - 1 - i, MIRROR(ws) = (m_q(w_q))_q, pi(S, r) = (S, (m_q(r_q))_{q in S})".
22. Boundary-blocked translation (L678-683): "pos(ws + t) = pos(ws) - t as subsets of [0, W) - i.e. the held gears block [0, t) at ws and [W - t, W) at ws + t"; classes "under the group generated by the mirror and the boundary-blocked translations" (L695-697).
23. Phase exchange (L755-757, L816-818): "the two held phases EXCHANGED"; "V*(w5, w7) = V*(w7 mod 5, w5 mod 7)".
24. Certificate schema 2 (L572-580): "lp-case-split-certificate/2 = round 29's schema 1 made SPARSE".

## b. EXACT LAWS (with stated status)

1. Ten (D) rungs (L29-31, cumulative): "TEN (D) RUNGS by LP duality - 7->11 through 41->43 ... all hypothesis-free."
2. Tight on F at five machines (L31-33): "F(19) <= 25, F(23) <= 34, F(29) <= 43 at k = 2; F(31) <= 58 and F(37) <= 88 at k = 3), each the exact value."
3. Increment law at six literal steps (L33-37): upper half by certificate, lower half by witnesses, "KERNEL-CHECKED by the Formalist (`Increment.increment_law_literal_steps`, 1749 jobs)."
4. 31 -> 37 at k = 3, W = 95 (L91-101, gate L320-322): 385 cases, "ALL ZERO" iterations, "margin min 1/5, max 3"; "F(37) <= 95, hypothesis-free, from the primes 5..37 and nothing else. EVERY cut row is the BASE CUT". Gate: "385/385 cases re-verified from JSON, lhs < rhs in EVERY case".
5. k = 3 is smallest for that rung (L103-121): "k 1: 1 of 5 decided, REFUTED 1 (V* = 63.7758 >= |pos| = 57, +6.776)"; "k 2: 35 of 35, CERTIFIED 9, REFUTED 22 (V* - |pos| from +0.798 to +2.172), other 4"; "k 3: 385 of 385 CERTIFIED". Stated as "A PROOF, NOT A SEARCH OUTCOME".
6. Seventh increment step 37 -> 41 (L129-153, gates L323-334): W_inc = 104; "376 CERTIFY, 9 are REFUTED by exact in-polytope points"; "ALL 117 CHILDREN CERTIFY"; "the union is a PARTITION ... asserted"; "margin min 845127/512000000, max 5/2"; witness "F_2(37) >= 90 ... phases [0,3,1,6,11,7,15,27,25,18]"; "F(41) <= 90 + 14".
7. Rung ten probe, 43 -> 47 at W = 132 (L172-195): five cells, all "EMPTY CERTIFIED". "This is a PROBE, not a rung."
8. W_c(y,3) (L205-208, L726-729): "13 31 46 66 81" at y = 23..41, then "106" at 43; "W_c / F 0.382 0.721 0.793 0.750 0.890 1.029".
9. E10 result (L218-222): "Of 92 of the 385 k = 3 cases at W = 91 decided ..., 32 carry EXACT in-polytope refutations (offsets +0.03 to +3.20), so the k = 3 case split CANNOT certify F(41) <= 91."
10. E11 (L229-233): "877 empty-polytope cells now on disk across rounds 28-29; 877 certified at iteration zero; ZERO exceptions."
11. E12 tables (L242-245, L260-261): offsets "+3.7901 -> +5.1667" at k = 2; "W_inc-F +4 +4 +6 +5 +6 +7 -8 +13 +14 +14" at 11->13 .. 43->47.
12. Mirror lemma (L265-279): "LEMMA. reflect(hits(q, r, W)) = hits(q, (1 - W - r) mod q, W)" with proof. "Gated at every gear of m11..m47 at W = 74, 95, 104, 132, and non-vacuously on the data" (35/35, 385/385, 41/41, 385/385).
13. One self-mirror case per level (L466-468): "each q is odd, so 2w = 1 - W mod q has one solution".
14. k = 4 level at 47 -> 53, W = 171 (L497-526): "representatives decided 2,503"; "CERTIFIED 2,407 = 4,813 of 5,005 cases (96.16%)"; "at ITERATION ZERO, every row the base cut 2,398"; "margin column min 1/16384, max 3"; "REFUSED (NOCERT-SPLIT) 96".
15. k = 5 refinement (L537-548): "CERTIFIED 1,632 / 1,632 at ITERATION ZERO, every row the base cut"; "margin column min 1/11, max 3".
16. (D) at 47 -> 53 (L553-556, gates L585-602): "F(53) <= 171 = F(47) + 53 (D) AT 47 -> 53, HYPOTHESIS-FREE, BY 8,077 EXACT RATIONAL DUAL CERTIFICATES OVER THE PRIMES 5..53 (4,039 decided, 4,038 mirror-transcribed)". Gate: "PARTITION ASSERTED over 85085 leaves ({4: 81821, 5: 3264})".
17. Mirror transcription theorem (L628-656): THEOREM with five claims and proof sketch; gate "385/385 transcribed certificates RE-VERIFIED from JSON alone". Fact found by the gate (L657-662): "EQUAL margin in only 261 of 385 cases, an equal op count in 1 of 385, and the identical dual in 0 of 385."
18. Translation transcription theorem (L678-693): THEOREM; gated: "484 translation transcriptions from 330 of the 385 certificates of 31 -> 37 ... EVERY ONE RE-VERIFIED".
19. Class counts (L699-713): mirror+translation classes 11 / 14 equal measured value classes 11 / 14 at "m37 W=95 k=2" and "m41 W=104 k=2"; "every one of the 14 exact-translate pairs has equal V* (14/14)".
20. E15 values (L741-755): 18 orbit representatives, "14 distinct (V*, |pos|) classes over 18 orbits (35 cases)"; V* "is a float reading of the lifted optimum".
21. E20 test (L816-821): the phase exchange "holds at 16 of 35 cases and fails at 19".

## c. UNEXPLAINED REGULARITIES

1. E11 (L229-233): every empty-polytope cell "certifies at iteration zero once seeded" - 877 of 877, no mechanism given.
2. Agreement of two vehicles at 43 -> 47 (L187-191): "both stop at the same number 132, with the same margin 18 against the budget 150. The two vehicles are independent ... and they meet on one integer."
3. One gear deeper inverts the picture (L480-488): "between k = 3 "+4.3 and crawling" and k = 4 "empty before the recursion row""; "Round 28 saw the same inversion at machine 37 width 88".
4. Every failing case closes one gear deeper (L134-136, L545-548, L788-791): 9 refused -> 117 of 117 children; 96 refused -> 1,632 of 1,632 children, "0 of 17 children refuse at every one of the 96". E16 notes "it is NOT automatic - the child LPs are different LPs, not refinements of one" (L436-438).
5. Iteration-zero closure (L96-98, L166-167, L503, L539): "at this width every certifiable cell closes at iteration zero off the base cuts alone"; 2,398 of 2,407; 1,632 of 1,632.
6. k = 5 margins wider than k = 4's (L547-548): "the k = 5 margins (min 1/11) are wider than the k = 4 level's (min 1/16384)."
7. W_c(y,3) (L211-212, L731-736): "strictly increasing over all five machines"; ratio 0.382 -> 1.029, "THE RATIO HAS CROSSED 1" at machine 43.
8. Offset growth (L247-249): "+3.7901 -> +5.1667" at k = 2.
9. W_inc - F(q') (L257-261, L419-421): "+4 to +14 at nine of the ten steps and -8 at exactly one, the padded 31 -> 37".
10. Value classes and the eight-case class (L283-286, L522-526, L752-758, L821-823): round 29 "NOT EXPLAINED"; section 3b states it closed by the translation lemma (L712-713); section 5 and E20/E20' written in the same round still say of the class {(0,1),(0,6),(1,0),(1,2),(2,1),(2,3),(3,2),(4,0)}: "no map of the held phases I can name generates it" (L822-823) and "a symmetry the mirror does not generate" (L757-758). At m53 k = 4 "the refusals repeat VALUES across cases that are not mirror images" (L522-524).

## d. OWNER'S WORDS

No sentence in lines 1-828 is attributed to the human. Instructions attributed to "the brief" or "the manager":

1. Round 29 brief (L53-56): "(a) the Formalist's one ask - the 31 -> 37 certificate at the SMALLEST certifying k, any width, in the kernel format with a margin column; (b) score round-28's E9-E12 and test E12 at 37 -> 41; (c) the lifted LP's number for the rung-ten increment-width cells at 43 -> 47." Followed: section 0-1 (emitted, k = 3 proved smallest), section 4 (scored), section 3 (five cells; "ANSWER TO THE BRIEF'S QUESTION: the LP AGREES with the spectrum certificate and does NOT dominate it", L187-188). "WHICH ROW IS TIGHT, as the brief asks" (L123): the recursion row.
2. Round 30 brief (L444-447): "(a) price, then certify, the 47 -> 53 step at the manager's W_inc = F(47) + 53 = 171 - the (D) rung the spectrum-plus-depth criterion cannot certify (F_6(47) = 177 > 171); (b) the mirror halving as a theorem and a script; (c) score E13-E16 and pre-register two new predictions about (a)." Followed: (a) F(53) <= 171 certified (L553-556); (b) sections 3, 3b; (c) E14, E15 scored, E13 "NOT RUN", E16 "HALF ON RECORD, HALF DROPPED" (L739-774).
3. Manager's caps and questions (L533, L608-609, L770, L782): "inside the manager's one-hour cap, and was run"; "the manager decides what is committed"; "killed at the manager's commit cap"; "The manager's second question is answered: BELOW."
4. Standing house rules (L42-47, unattributed): "floats FIND, exact rationals DECIDE; ... a STALL is an undecided cell and NEVER a verdict; a non-optimal solver status is never a verdict; op counts, not wall time; every cell is its own resumable JSON." Job-completion rule cited at L763.

## e. CLOSINGS

1. Round 25's "the row's uniform frontier is machine 41" (L38-39): retracted, self-found - "it is a width, `W_u(y)`, with a closed form". The refuting data are not quoted in this document.
2. Round 27's "second frontier - convergence, no closed form" (L40-42): retracted as "an INSTRUMENT ARTIFACT: the loop was its own only instrument; the lifted LP dissolves it into geometric convergence plus a constant integrality offset".
3. k = 2 for the 31 -> 37 rung (L103-114): (ii). "REFUTED 22 (V* - |pos| from +0.798 to +2.172)"; "a PROOF that no dual certificate exists in that case, at any number of cuts".
4. k = 1 for the 31 -> 37 rung (L108, L119-121, L350-353): (ii) on one case. "V* = 63.7758 >= |pos| = 57"; the other four cells "would buy nothing"; "NOT stated as a count".
5. The 4 "other" k = 2 cells (L117-119): left undecided - "a FLOAT reading, labelled as such and not needed".
6. E9's non-monotone clause (L211-212): (i). "W_c(y, 3) is strictly increasing over all five machines".
7. E10, k = 3 split certifying F(41) <= 91 (L218-227, L347-349): (ii). "32 carry EXACT in-polytope refutations"; sweep "DELIBERATELY STOPPED at 92 of 385 cells".
8. E12's stated consequence (L253-256): (i). "the full k = 3 split leaves only 9 of 385 cases positive and all 9 close one gear deeper".
9. Certifying the increment-law width at 31 -> 37 (L256-258, L419-421): (i). "negative at EXACTLY ONE step of the corpus (31 -> 37, by 8), where no sound method can certify at any k"; "the only place where the increment width asks for something FALSE".
10. A2's quantitative clauses, A5, A6, A7 at k = 4 (L294-315): (i). "26 of 35 not certifiable, 22 of them proved"; "the offset RISES to +5.17"; "its lifted polytope is EMPTY at both cases tried".
11. Full k = 4 sweep at 43 -> 47 / E13 (L192-195, L760-763): not run, on cost - "~167 core-hours and was not run"; "not started (job-completion rule). Unscored, carried."
12. Gap-witness search at machine 41 (L354-358): killed as unnecessary - "a measured cost note, not a verdict on the object."
13. E12 at one held gear at machine 41 (L379-381): "NOT MEASURABLE by this instrument. Stated as a limit of the tool, not as a result."
14. Prior art for the mirror-equivariance lemma (L383-385): (iii). "NOT RUN (no web access). It is elementary and almost certainly folklore for symmetric difference sets".
15. The LP as dominating the spectrum certificate (L187-189, L403-406): (i). "both stop at the same number 132"; "It agrees with you; it does not beat you".
16. The k = 3 level at 47 -> 53 (L473-478): closed on cost with a stuck cell - "creeps 64.336 -> 64.223 over NINE passes and 1,066 s (STUCK at the budget)"; "NOT affordable".
17. Round 29's "it is not a translation" (L283-286 vs L669-676, L712-713): (ii) theorem plus gate. "IT IS A TRANSLATION, with a boundary condition a test of "every case" cannot see"; "Round 29's open item is closed".
18. Round 28's "the per-case reach is right at the truth at three held gears" (L734-737): (i). "at machine 43 the k = 3 per-case frontier is three above F" (106 against 103).
19. E16 at 41 -> 43, W = 117 (L766-774): dropped for the round - "landed NO cell on the saturated box, and was killed at the manager's commit cap".
20. P1 and P4 of round 30 (L778-798): (i). "4,813/5,005 = 0.9616, BELOW 0.9766"; "> 1,000 s and no decision".
21. E20, the phase exchange (L816-823): (i). "(0,4) = 50.273 against (4,0) = 49.365".

## f. LOOSE ENDS

1. E13 (L426-428, L760-763): 43 -> 47 at W = 132 as a full rung - "Unscored, carried."
2. E16 at 41 -> 43, W = 117 (L773-774): "NAMED NEXT TARGET, and it is also the eighth increment step by certificate if it closes."
3. E17, E18, E19, E20' (L807-828): pre-registered "FOR ROUND 31 (score them next round)"; no scoring within the lines read.
4. The translation-class saving (L714-718): "a further 1.8x ... It goes into the tree driver next round".
5. The eight-case class (L753-758, L821-828): "no map of the held phases I can name generates it"; E20' proposes an exact-rational rebuild of four lifted LPs.
6. The 96 k = 4 refusals at 47 -> 53 (L516-520): not decided as "asymptote or slow convergence" - "the lifted LP ... is out of reach at n = 10".
7. The lifted LP's scaling limit (L379-381, L476-477): "does not scale past nine free gears".
8. The full-split threshold at machine 41, k = 3 (L226-227): "is above 91" - value not determined.
9. E10's remaining 293 cells (L347-349): "a stopped partial".
10. The 4 undecided k = 2 cells at 31 -> 37 (L117-119).
11. The increment-law width 152 at 47 -> 53 (L449-452, E18 L811-813): "that width is not the target here".
12. Handoffs with no uptake recorded here: Formalist kernel transcription of 31 -> 37, 37 -> 41 (L392-402) and the 47 -> 53 emission (L563-581); Mechanic turning the F_2(37) >= 90 witness "into a CRT slot" (L409-411); Lateral "worth one look if it is cheap" (L412-416).
13. Prior-art check for the mirror lemma (L383-385): not run.

## g. CONSTRUCTION ARGUMENTS (and where each stopped)

1. Case split (L15-21): "Fix the phases of the k smallest ("held") gears; every position they block is already covered, so the obligation shrinks to a smaller position set over the remaining gears, and a certificate in EVERY case is a certificate of the rung." Stopped at L19-21: "Cost is a PRIMORIAL IN k ... a limit species this project had not met before: not a degree ceiling and not a width frontier."
2. Lifted LP dichotomy (L23-27): "`V* < |pos|` (or an empty lifted polytope) is an exact dichotomy - certifiable or never". Stopped at L379-381: "The lifted LP still does not scale past nine free gears".
3. In-polytope point as proof (L112-114): "An exhibited rational point with every block summing to 1, every consistency link exact, every position exactly completable and the recursion row cleared is a PROOF that no dual certificate exists in that case, at any number of cuts."
4. Which row binds (L123-127): "the binding object is the RECURSION ROW, not a coverage cut - level-2 consistency alone does not exclude the window at two held gears, and the excess is a genuine integrality gap of that relaxation."
5. Non-uniform split (L155-160): "the cost is (cases at k) + q_{k+1} x (failures at k) rather than the primorial ... and the exhaustiveness argument is still one line."
6. Empty polytope at 43 -> 47 (L185-195): "level-2 consistency alone excludes a fully blocked window of width 132 in that case". Stopped at L192-195: "FIVE CELLS of 5,005 (k = 4) or 85,085 (k = 5). This is a PROBE, not a rung ... the cost curve is still a primorial in k".
7. Offset and the ladder (L250-258): "THE OFFSET IS A PROPERTY OF (step, k), NOT OF THE STEP, and the ladder parameter absorbs it"; "W_inc - F(q') ... negative at EXACTLY ONE step ..., where no sound method can certify at any k".
8. Per-case vs full split (L223-227): "W_c(41,3) = 81 is case 0's threshold; the FULL split's threshold is the max over 385 cases and is above 91."
9. Mirror lemma (L267-273): "i is blocked by gear q at phase r iff i = t - r (mod q) for a tooth t; the teeth are {u', q - u'}, so t -> -t permutes them ... Hence the case at held phases ws and the case at (1 - W - ws) mod q have position sets that are reflections of each other, isomorphic relaxations, and EQUAL V*, |pos| and certificate cost." Stopped in round 29 at L283-286: "NOT EXPLAINED: the value classes are COARSER than the mirror orbits".
10. Root moved to k = 4 (L473-488): k = 3 "STUCK at the budget"; at k = 4 "the level-1 coverage rows plus block sums plus consistency links exclude a fully blocked window of width 171 before the recursion row or any degree-2 cut is consulted".
11. Refusals (L512-520): "the tight row of every refusal is the recursion row ... and the level-2 cuts are exhausted pass by pass without closing it." Stopped at L517-518: "the lifted LP that would decide "asymptote or slow convergence" is out of reach at n = 10".
12. Mirror transcription (L634-645): "(3) ... max-cover over the lower gears is a function of the family of hit-restricted subsets of P, which rho maps bijectively; (4) cut validity is a condition on lam alone"; "an exact dual certificate of MIRROR(ws) with the same op count."
13. Translation transcription (L678-687): "If pos(ws + t) = pos(ws) - t as subsets of [0, W) ... then ... the five claims of the mirror theorem hold verbatim". Stopped at L714-718 ("THE SAVING NOBODY USED THIS ROUND") and, for the eight-case class, at L821-823.

---

# 4. docs/proof-search/mechanic.md - lines 1-1110

Header (L1-13): "mechanic workstream log (compacted, rounds 1-24)"; "Cumulative STATE only - final tables, constructs with validation status, refuted claims kept as refuted, open watches, standing rules. Chronology dropped." The range covers the Definitions (L20-81), Census results C1-C22 (L83-975) and Constructs K1-K5 (L977-1109). Sections referred to as R11, R14, R15, R19, C26, C30 and "rule 20" lie outside lines 1-1110 and were not read.

## a. OBJECTS

1. Slot and members (L22): "Slot k = pair (6k-1, 6k+1); the two integers are its MEMBERS."
2. Window, gear, degree (L23-25): "Window of y: k in [ceil((y-1)/6), floor((y^2+1)/6)] (members in [y, y^2]). Gear = prime 5 <= q <= y. Degree = # distinct gear divisors; degree-0 = prime > y."
3. twin, frag_loose, frag_semi (L26-29): "twin: both members degree-0. frag_loose: one member degree-0, other composite with exactly one distinct gear divisor q (owning gear). frag_semi: frag_loose with composite a semiprime or q^2."
4. P(t), M(t), n0/n1/n2, margin (L30-31): "P(t) = prime members in first t window slots; M(t) = t - P(t); n0/n1/n2 = slots with 0/1/2 prime members; margin = n2 - n0 = M."
5. R_q(t) (L32-33): "composite members in first t slots with lpf = q."
6. mu, S_pair, tau, zone functional (L34-36): "mu(k) = omega_G(mL)*omega_G(mR); S_pair = sum mu; ... tau = (t-P)/S_pair. Zone functional R(t) = (S1^2/M2)/(t-P)".
7. Saturated run (L37-38): "maximal run of load-1 slots (exactly one prime member each); L = length; word = L/R side of the prime per slot."
8. Bands (L39): "B_i = (p_i^2, p_{i+1}^2); thickness T = g(2p+g)/6 slots."
9. Machine, step, openings, gap, frames, period (L40-45): "Machine M = gears 5..M on slot space; step M->q' adds the next gear. Openings = surviving slots; gap = difference of consecutive openings (SLOT frame). Frames: slot x1, adjacent x3, integer x6"; "Period P(M) = prod_{5<=q<=M} q; openings per period = prod_{5<=q<=M}(q-2)."
10. Fuel N_k and A_kill (L46-49): "co-deletable k-tuples of openings at M->q' (letters {+s,-s,0 mod q'}, legality = prefix-sum range <= 1; s = 2u' mod q'). k_max = largest k with N_k > 0 = A_kill(M->q')."
11. Kill-chain word (L50-53): "tuple of gaps spanned by a k-chain; legality by three theorems (residue legality v mod q' in {0,+-2u'}; T3 window validity = prefix-sum range <= 1; span caps from the deletion ladder, corpus ladder and hole lists)."
12. Padded link, z, supply (L54-56): "two openings sharing a residue mod q' (letter 0) - needs a gap of M equal to exactly q'; z = # zeros in a run's word. supply(M,q') = hist_M[q']".
13. F, F_j, flanks, FS, span, litcap (L57-60): "F(M) = max gap; F_j(M) = max sum of j consecutive gaps. Flanks = the two gaps bounding an occurrence; FS = flank sum"; "litcap(q') = max literal word length, machine-free function of q' mod 35 (2, 3, 4 or 6)."
14. Qualifying spectrum (L61-64): "Q_j(M; a) = max sum of j consecutive gaps whose j-2 MIDDLE gaps are all >= a, a = 2u' = 2*round(q'/6). Q_j = 0 means no qualifying window of that depth (vacuous, NOT violated)."
15. (D) (L65): "(D) at M->q': F(M+q') <= F(M) + q'."
16. Word-free criterion (L66-69): "max_J Q_J(M; 2u'(q')) <= F(M) + q'. Sufficient for (D) ... The depth-capped form maxes over J <= k_max + 1 only."
17. k_win (L70): "depth of the chain achieving the step's record merged span."
18. Marked spectrum (L71-77): "Q^[J](old): the r22 object, computed on the OLD machine's period with J-1 marks"; "Index a transfer object by the STEP IT DECIDES."
19. Lap-phase survival regimes (L78-79): "R0 = no survival requirement, R1 = endpoints survive phase c, R2 = endpoints and marks all survive."
20. Order-m closure of a dictionary (L80-81): "walks whose every contiguous m-window is realised."
21. W1 and c (L103-104): "c = fragile*pi_win / (twins*W1) = 2, W1 = sum (q-1)/(q-2) over lone-composite members".
22. Null1 / null2 (L215-217): "Null1 = pairs' CRT classes independent (exact Poisson-binomial via DFT); null2 = product structure kept, arithmetic broken."
23. Inversion zone, supR, supB64 (L235-238): "supB64 = bulk sup over t >= 64".
24. Tier rule and excess (L412-416): "lem1 = F2 - F, exc = F+ - F2".
25. z-split (L470-482): counts of runs by number of padded links z, with max flanked span.
26. Rarity null (L540-541): "draw 2*occ flanks from the machine's own gap histogram, take max; eff = min(null median, ceiling F_{ell+2} - span)".
27. Span-resolved envelope (L624-626): "H_ell(s) = max flank sum over ALL runs of ell gaps with interior span exactly s."
28. Hole, healing, residue score (L649-688): hole lists per machine; "R(v) = prod_p share_p(v mod p), p <= 7".
29. F(2,y) (L691): "F(2,y) plus the frame identity F_adjacent = 3 F_slot determines F(y)".
30. p_m/p_1^m (L726): run-min statistic "at each machine's own floor a = 2u'(next prime)".
31. The corridor / wave (L745-759): "the qualifying-gap indicator's autocorrelation is a barely damped oscillation"; "Endpoints PINNED mod 35".
32. Phase and hybrid chains (L781-792): predictors "PHASE mod 35", "HYBRID mod 35", "PHASE mod 385", "HYBRID mod 385".
33. Record multiplicity (L798-799): number of maximal gaps per period.
34. run_3(M; V(q')) (L813-817): depth-3 V-run counts.
35. Gap 4-tuple dictionary and certified superset (L894-904).
36. COV-SAT (K1, L983-985): "gear q blocks {a_q, a_q + s_q} mod q, s_q = -2u_q, phase free; CRT realises every phase vector; questions become ~300-var CNF."
37. Lap-phase transfer and floor override (K2, L1004-1018).
38. Deletion-ladder bound (K3, L1041): "F_(r+1)(M) <= F(M + r more gears)."
39. Dictionary transfer (K4, L1057-1062).
40. A_kill enumerator and prune-by-theorem companion (K5, L1099-1109).

## b. EXACT LAWS (with stated status)

1. Supply identity (L32-33): "sum_q R_q(t) = 2t - P(t), exact."
2. Frame identity (L43-44): "F_adjacent = 3 F_slot, checked at every machine".
3. Sandwich lemma (L75-77, "Constructor"): "Q_J(new) <= Q^[J](old) <= max_{j<=J} Q_j(new), hence max_J Q^[J](old) = max_J Q_J(new) always."
4. C1 fragile law (L103-110): "Zero-free-parameter law c = ... = 2"; measured cS 1.9914, cL 1.9917 at y = 50021; "Monotone toward 2 from y=1009; 0.43% error at 50021."
5. C2 per-gear closed form (L123-131): "exact to 2e-4 aggregate, Poisson at band level."
6. C3 prefix margin (L157-161): "Margin never negative for t in [5,200] at y >= 1e4 (125/125 windows); min always by t <= 11." "Identity: margin(t) < 0 forces n0(t) > 0".
7. C4 margin trajectories (L184-191): "(b) For y >= 503: minM in {0,-1} at t_min <= 3 (boundary twin), NO later dip, exhaustive to 6.67e9 slots." "(d) M(t) = t - [li(6t+m0) - li(m0)] to 0.1% for t > ~1e3". "(e) ... M(t) >= Mhat(t) - 0.2 sqrt(6t+y) held everywhere tested."
8. C5 supply (L197-211): fresh gears "R_q(t) = 1 + pi(m(t)/q) - pi(q) + T_q(t), T_q == 0 while m(t) < q^3 - EXACT"; "t - P <= n2 <= S_pair identically"; sieve verified "0 mismatches in 3384/13892/23313/28764 checks".
9. C6 multiplicity (L225-233): "Exact slot-cap covariance: null2 mean excess = P_primezeta(2) - 1/4 - 1/9 = 0.0911 (4 decimals at y >= 2003)"; "HL 1/ln^2 allocation reproduces real decile twin counts to 1.000 +- 0.003 at 50021".
10. C7 inversion zone (L240-254): "Zone empty at 5000011 and 10000019; supB64 - 1 ~ y^(-0.6) [fit]."
11. C8 saturated runs (L266-301): records L=10, 13, 14 with addresses; "L=15 HUNT COMPLETE to k = 2e12 (member 1.2e13): NO L=15"; "Strict L/R-alternation cap is 6"; rate and arrival ladder labelled "[fit]" / "[fit, NOT law]".
12. C9 band law (L306-314): "Exact law: for a twin (6m-1, 6m+1) the band above has T = 4m and the twin's product slot k = 6m^2 sits at offset 2m = T/2 ... Verified 1223/1223 g=2 bands"; "Twin-EMPTY bands: ZERO through height 1e10".
13. C10 fuel (L323-357): step table; "k_max(37->41) = 3 by exhaustive scan", "N_3 = 3,052 re-derived with NO scan"; "k_max(41->43) = 3 EXACT (120 words); A_kill(43->47) = 3 EXACT"; "N5 = 0 everywhere scanned"; "Chain condition exact at each new scale: pred F(M+q') = F(2,q')/3 = 58 (29->31), 88 (31->37), 91 (37->41), 145 (q'=53)."
14. C11 spectra (L364-410): F_1..F_6 table at machines 13..37 ("EXACT, full period" at 37); "F_2(41) = 103 EXACT", "F_3(41) = 110 EXACT", "F_3(43) = 125 EXACT", "F_3(47) >= 145", F(53) = 145, "F_2(53) = 159 (... <= conditional on the span cap 200 ...)", "F(59) >= 159".
15. C11 tier and excess (L412-438): "min k per step 13->17..31->37 = 2, 1, 2, 2, 2, 3"; excess table with 31->37 "binding" at 2.7%; "F(2,53) = 435 EXACT ... PASSES with 15% room"; "F_4 - F ... flat at ~0.85 q'".
16. C12 padding (L445-505): total gaps "exactly prod(q-2)"; supply table; "Onset rule: F(M) >= q' NECESSARY (theorem) but NOT SUFFICIENT"; z-split tables for 31->37 and 37->41 (z >= 2: 0); "COUNT of (43,43) at machine 41 = 4 EXACT per period".
17. C13 identity and ledger (L514-536): "IDENTITY: span(w) + FS(occurrence) <= F_{ell+2}(M) identically"; "Ceiling TIGHT: machine 19, word (10,), k = 137,328"; ledger with 29->31 "OPEN (short by 11)"; (10,21,10) "exactly 4" occurrences.
18. C13 rarity null and margins (L543-579): "Every well-sampled compatible word sits below the null at p = 0.0000"; literal-word margin "Flat band [0.52, 0.92] q'".
19. C13 qualifying spectrum (L593-628): r21-corrected Q_j table; "Q_7(31) = 88 = F(31->37) exactly"; span-resolved envelope "Implied at ALL 44 measured (step, compatible word) pairs".
20. C13 k_win census (L630-647): "NO k_win >= 4 ANYWHERE."
21. C14 holes (L653-672): hole table m11..m43; "m37's list is DEFINITIVE (full-period scan 11,829 s, reproduced by SAT in 123 s)"; "Healing law holds at every step".
22. C14 residue law (L673-688): class-share table, "stable and converging"; stated "UNEXPLAINED".
23. C15 F ladder (L691-720): F(y) = 25, 34, 43, 58, 88, 91, 103, 118, 145 at y = 19..53; "F(2,47) = 354 and F(47) = 118 EXACT"; "F(59) >= F_2(53) = 159 ... UNCONDITIONAL".
24. C16 p_m table (L728-739): "Deficit x6.5-x6.7 at m=3, x18-x20 at m=4, x70-x190 at m=5 - stable across 23..37."
25. C17 corridor (L745-792): autocorrelation values; separation peaks "EXACTLY at 35/70/105"; "NOT MARKOV for k <= 4 steps"; |lam2| = 0.6273 .. 0.5425 at m13..m37, "Convergence to phi/3 CONJECTURED (7 exact points, no fit claimed)"; DFT identity "ZERO mismatches, all gears 5..53, all lags (376 checks)"; "arg H_5(1) = +126 deg +- 2 at ALL SEVEN machines"; depth-3 V-runs "exact count 508".
26. C18 record multiplicity and mirror law (L798-810): "mult 12 20 20 4 2 4 [2] [4]"; "MIRROR LAW: EVERY ENTRY IS EVEN, necessarily"; "ADJACENCY of two maximal gaps REFUTED at m31 (58,58), m37 (88,88), m41 (91,91)".
27. C19 (L813-819): "run_3(31; V(37)) = 508 CERTIFIED COMPLETE"; "run_3(37; V(41)) = 8 EXACT."
28. C20 (L823-860): "(D) at alpha=3 IS DECIDED TRUE AT EVERY STEP THROUGH 47->53"; criterion margins +5, +3, +10, +3, +3, +4, +15, +2, then "43->47 152 150 -2 FAILS", "47->53 177 171 -6 FAILS"; two failure witnesses with addresses.
29. C21 dictionaries (L894-921): 15,696 / 45,854 / 115,193 / 291,675 realised 4-tuples at m23/29/31/37; m41 "4,239,676 4-tuple certified SUPERSET"; byte-identical re-derivations.
30. C22 (L939-975): "43->47: A_kill = 3 EXACT. THE CRITERION IS RESTORED AT 43->47."; "47->53: A_kill >= 3, EXACT VALUE UNDECIDED AT CLOSE."
31. K1 validation (L988-994): "VALIDATION (all EXACT): gap spectra at all 8 full-period machines 11..37".
32. K2 (L1004-1025): "R2 IS EXACT"; "R0 = R1 = R2 at all six checkable steps".
33. K3 (L1041-1049): deletion-ladder bound; "asserts it at all 32 (M, j) pairs where both sides are known exactly ... ALL PASS, one attained with equality (F_2(17) = 25 = F(19))".
34. K4 (L1068-1096): superset "YES (0 missing)" at 23->29, 29->31, 31->37; 37->41 superset's induced 1-tuple dictionary "is EXACTLY {1..91} minus {84, 87, 89}".

## c. UNEXPLAINED REGULARITIES

1. C1 (L103-110): c approaches 2 - "Monotone toward 2 from y=1009; 0.43% error at 50021" - stated as a law; no derivation in these lines.
2. C3 / C4 (L157, L184-185, L190-191): margin never negative for t in [5,200] at y >= 1e4; "minM in {0,-1} at t_min <= 3 ..., NO later dip, exhaustive to 6.67e9 slots"; "M(t) >= Mhat(t) - 0.2 sqrt(6t+y) held everywhere tested".
3. C5 (L207): "Peak tau (always at t = W)".
4. C8 (L295-296): "Strict L/R-alternation cap is 6; runs alternate only in the load sense."
5. C9 (L311-314): "Twin-EMPTY bands: ZERO through height 1e10 (min 2 twins, only band (25,49))"; "Min prime members per band = 6."
6. C10 (L343): "N5 = 0 everywhere scanned."
7. C11 (L414-415, L436-438): "Lemma 2 (k >= 3) is load-bearing at exactly one step: 31->37"; "F_4 - F ... flat at ~0.85 q', NOT gaining room."
8. C12 (L452-453): "machine 23 has gap 28: 322, 29: 6, 30: 112 - value 29 suppressed ~50x against both neighbours."
9. C12 (L467-468, L475, L482, L484): "Boundary sharp: at q' = F(M) (m29, 43) supply = 2 = # maximal gaps"; z >= 2 runs 0 at 31->37 and 37->41; "PADDING CARRIES THE RECORD AT 37->41 AS AT 31->37".
10. C13 (L559-563): "Every well-sampled compatible word sits below the null at p = 0.0000, deficit growing with the machine (-1..-5 at m11-19, -7..-15 at m23/29): real structural suppression on top of rarity."
11. C13 (L577, L646-647): literal-word margin "Flat band [0.52, 0.92] q', no downward trend"; "NO k_win >= 4 ANYWHERE."
12. C14 (L669-672): "Healing law holds at every step ... no hole is ever created below the previous machine's F - the spectrum fills monotonically from below."
13. C14 (L682-688): residue law - "Richest classes are +-s of the small gears ... NOT the naive endpoint-survival prediction ... UNEXPLAINED."
14. C16 (L737-739): deficits "stable across 23..37"; "deficit at lags 1-3, EXCESS at lags 4-7".
15. C17.2 (L752-759): "invariant core {10,12,18} enriched >= 1.2x at all five machines 17..31"; "sep 70 > sep 35 everywhere"; "exact four-way tie 10/12/17/18 at m17 (2.42) and m19 (2.13)".
16. C17.4 (L767-772): |lam2| distance to phi/3 "+0.0880/+0.0566/+0.0329/+0.0190/+0.0122/+0.0069/+0.0032 - geometric, factor ~0.6/machine"; "CONJECTURED".
17. C17.5 (L776-780): "arg H_5(1) = +126 deg +- 2 at ALL SEVEN machines ... UNEXPLAINED."
18. C19 (L817-819): "Sole word the padded palindrome (14,41,14) ... Shape echo: 29->31's only k=4 word was (10,21,10)."
19. C20 (L879-880): "MARGIN LADDER, all ten steps: +5, +3, +10, +3, +3, +4, +15, +2, -2, -6 - never comfortable, inside 0.13 q' at four of ten."
20. C22 (L955-957, L963-964, L974-975): "(47,47) is a DOUBLE-PADDED 3-chain ... the z=2 shape first found at 41->43 recurs"; "(53,53) is the double-padded 3-chain AGAIN (third step running)"; "every realised chain is a 3-chain, every decided 4-word is zero."
21. K2 (L1008-1009): "R0 = R1 = R2 at all six checkable steps, so the relaxation is empirically free."
22. K3 (L1048-1049, L1052-1054): equalities "F_2(17) = 25 = F(19)" and "F(43) = 103 = F_2(41)".
23. K4 (L1081, L1091-1096): "INFLATION LADDER 4.15x, 6.21x, 8.35x"; at 37->41 the depth-1 check "does not inflate at all".

## d. OWNER'S WORDS

No sentence in lines 1-1110 is attributed to the human. Instruction-like text present:

1. Mandate (L15-18): "MANDATE: the workstream's measurement arm. Exact censuses of the slot machine at scale (windows, runs, fuel, padding, spectra, dictionaries). Product is exact numbers and named events, never trends; every tool validated against a known anchor before its numbers are used." Followed in the form of the census sections (anchors and validations stated per section, e.g. L28-29, L195-196, L320-321, L443-444).
2. Other lanes' asks (L812, L1063-1064, L1085): "(r21, Constructor's asks)"; "Exactly the hypothesis shape Formalist requested for A_4"; "(r25, brief item c)". Delivered as C19, K4 and the 37->41 superset.

## e. CLOSINGS

1. The marked spectrum Q^[J] as round 22's central object (L12-13): "was a tool bug, retracted in r23 - see R15" (R15 is outside the range).
2. C2, twin-specific per-gear structure (L128-131): (i). "the 10007 top-1% excess was fluctuation (gone at 50021, 186 events). No twin- or necessity-specific structure anywhere, incl. gear 50021 itself."
3. C1, growth of fragile/twins (L110-112): (iii). "grows like lnln (... FIT, = Mertens divergence of W1/pi_win)".
4. C3, prefix-pigeonhole route (L157-161): (i). "Margin never negative for t in [5,200] at y >= 1e4 (125/125 windows)"; "reach localised to t <= 4."
5. C4, linear and t/ln t fits (L188-189): "fail globally" - no figures quoted.
6. C5, a depth where X's demand exceeds the pair schedule (L208-211): (i). "S_pair/n2 = 4.38 vs X-required 4.50 at 50021"; "The problem lives in P(mu=0)."
7. C6, independence null (L225): (i). "Null1 misses P0 by ~6.6x".
8. C6, depth structure of twin mass (L229-233): (iii). "(the HL correction)"; "HL 1/ln^2 allocation reproduces real decile twin counts to 1.000 +- 0.003 at 50021 - no depth structure beyond density."
9. C7, generic forcing (L235, L254): (i). "generic forcing dies at y ~ 2-5e6"; "Zone empty at 5000011 and 10000019".
10. C7, zone revival (L257-259): (iii). "an exact floor-checkable restatement of the conjecture."
11. C8, the L = 13 plateau and the L = 15 hunt (L268-270, L300-301): (iii). "fell on the constellation curve ... Poisson-consistent, no HL deficit"; "sub-1-sigma, record on a curve."
12. C9, thin bands twin-poor (L303, L309-316): (i), with "The rest is density". "decade-matched g=2 twin density / all-band density = 0.984, 1.018, 1.006, 1.002"; "the binding case binds by LENGTH alone."
13. C10, fuel smooth in y (L343-345): (i). Table N3 = 0, 0, 62, 0, 13000, 70964; "ARITHMETIC-SELECTED ..., not smooth in y."
14. C11, excess driven by chain count (L431-433): (i). "corr(exc share, N3 per opening) = -0.03".
15. C11, the r13 prefix row at machine 37 (L376-377): superseded - "a LOWER bound".
16. C12, onset rule as sufficient (L466-467): (i). "supply(29,41) = 0 despite F = 43 >= 41 - spectrum hole".
17. C12, earlier gap totals (L447-451): corrected - "printed one short in every earlier round, the linear-close defect - C26."
18. C13, monotonicity as a machine law (L537-539): (i). "counts fall 2-5 orders across a step's compatible spans (29->31: 7,815,766 / 205,068 / 6,500 / 4 at spans 10/21/31/41)".
19. C13, the spectrum ceiling as a route to (D) for long words (L565-566): (i). "too weak: 44 vs needed 33".
20. C13, (10,21,10) at 29->31 (L561-562): (iv). "obs 14 vs null 15, p = 0.4732 - pure rarity."
21. C13, the r17 Q_j table (L593-594): corrected - "four of seven rows as first printed in r17 were WRONG; R14".
22. C14, naive endpoint-survival prediction and the residue score (L684-688): (i). "measured v=2 mod 5 at 1.70 beats v=0 at 1.16"; "misses at m29 (ranks 7, 10 of 23) and m17 (rank 10/10, HIGHEST)."
23. C17.3, last-gap (Markov) state (L760-765): (i). "predicts NO deficit at lags 2-5 (0.99-1.06) where the census says 0.51-0.68".
24. C17.4, kappa(2) as the limit (L771): (i). "kappa(2) = 0.5448 is PASSED and DEAD as a limit" (|lam2| = 0.5425 at m37).
25. C17.5, the naive +-s ripple (L778-780): (i). "(which would give 0/180)" against +126 deg.
26. C17.6, the mod-385 phase chain (L789-792): "has almost NO spectral decay, so its good fit is carried by the state space, not by a gap."
27. C18, mirror law as a new law (L807-808): (iii), in-repo label. "An application of the machine-reversal symmetry (C17.3), not a new law".
28. C18, adjacency of two maximal gaps (L809-810): (i). "REFUTED at m31 (58,58), m37 (88,88), m41 (91,91)".
29. C20, the all-depths word-free criterion (L843-870): (i). "Q_7(43; 16) >= 152 at k = 110,350,776,715,218 ... Budget F(43) + 47 = 150"; "Q_7(47; 18) >= 177 at k = 41,120,916,229,562,503 ... Budget F(47) + 53 = 171". "It KILLS the all-depths (hypothesis-free) form of the word-free criterion from 43->47 on. It does NOT kill the DEPTH-CAPPED form".
30. C20, "margin tracks litcap" (L880-886): (i). "litcap-4 steps run 0.047-0.43, litcap-2 steps 0.16-0.37".
31. C21, enumeration by tuple (L922-926): closed on size - "is ~1e9 entries. The right version enumerates by KILL PATTERN".
32. K1, cov_count on abundant patterns (L995-996): (i). "m29 gap-10 hit its 2000 cap in 1.6 s against a true 7,815,766".
33. K4, dictionary transfer as a census substitute (L1081-1083): (i). "INFLATION LADDER 4.15x, 6.21x, 8.35x ... so the transfer stays a certificate-input supplier, not a census substitute."

## f. LOOSE ENDS (not picked up later within lines 1-1110; the file continues past the range)

1. A_kill(47->53) (L355, L959-973): "k=4 open (C22)"; "EXACT VALUE UNDECIDED AT CLOSE"; "PENDING (4): (35,106),(106,35),(53,88),(88,53) - span-141 UNSATs"; "k=4/k=5 not started; restoration needs k_max <= 4."
2. F_3(47) (L407-410): "Exact value open only above the 200 span cap (deletion-ladder ceiling 263)."
3. Inexact spectrum entries (L388-389): "F_4(41) <= 145", "F_2(43) <= 118".
4. F_2(53) and F(59) (L391-394, L698-703): "<= conditional on the span cap 200"; (D) at 53->59 "needs F(59) <= 204" with "at most 45 of room".
5. Merge-law cross-check (L717-718): "The MERGE-LAW cross-check at 43 and 47 REMAINS OPEN".
6. Residue law (L686): "UNEXPLAINED."; the residue score "does NOT predict the holes" (L686-688).
7. arg H_5(1) (L780): "UNEXPLAINED."
8. lam2 (L772): "Convergence to phi/3 CONJECTURED".
9. Machine 43 hole list (L662): "hole at 102 confirmed; no others observed".
10. Derivation direction for (D) on long words (L564-566): "must come from occurrence-count x gap-tail bounds".
11. Kill-pattern enumeration (L924-926): named as "The right version"; not built in these lines.
12. Corridor-phase transfer matrix (L764-765, L785-792): "A transfer matrix needs corridor phase (mod 35 at least) in its state"; best predictor still x1.35 over the exact count.
13. Prefix-only data (L345-350, L464-465, L620-621): 37->43/47/53 "partial-period probes"; machine 41 padding supply from "prefix 0.394% of period"; machine 41 Q_j row "PREFIX".
14. K2 scope caveat (L1026-1032): "A CERTIFICATION is conditional on no admissible window above the cap".
15. Gap 29 at machine 23 (L452-453): "suppressed ~50x against both neighbours" - no follow-up.
16. Structural suppression of flank sums (L559-563): measured, no mechanism.
17. Record multiplicity at m37/m41 (L802): "measured once."
18. Refutation cost limit (L998-1000): "BOUNDARY-REFUTATION CLIFF at m43 tails, m47 v >= 119, m41 F_3 S = 111..118".

## g. CONSTRUCTION ARGUMENTS (and where each stopped)

1. Prefix pigeonhole (L159-161): "margin(t) < 0 forces n0(t) > 0 - a prefix-pigeonhole refutation of X is a nonconstructive twin proof". Stopped at L161: "reach localised to t <= 4."
2. Margin is gear-blind (L184-187): "(a) M is gear-blind (primality only) ... (c) Danger zone member-anchored O(1): drift 1 - 6/ln(member) flips positive at member e^6 ~ 403".
3. Fresh gears and the pair schedule (L197-211): "R_q = 0 until t_act = (q^2-1)/6 - k_lo + 1, then R_q(t) = 1 + pi(m(t)/q) - pi(q) + T_q(t), T_q == 0 while m(t) < q^3"; "t - P <= n2 <= S_pair identically". Stopped at L209-211: "The whole reality-vs-X distance is compression ... The problem lives in P(mu=0)."
4. Zone forcing (L256-259): "S1=40, M2=184, CS=8.70 > t-P=3 forcing n0 >= 6 (6 twins present)." Stopped at L254 and L257-259: "Zone empty at 5000011 and 10000019"; "Zone revival at any y = a twin in that window's first ~200 slots - an exact floor-checkable restatement of the conjecture."
5. Dead centre of a thin band (L306-316): "for a twin (6m-1, 6m+1) the band above has T = 4m and the twin's product slot k = 6m^2 sits at offset 2m = T/2 - dead center, composite by the defining twin." Stopped at L315-316: "self-reference = exactly 1 deterministic dead slot per thin band; the binding case binds by LENGTH alone."
6. Fuel selection (L343-345): "Fuel is ARITHMETIC-SELECTED (N3 > 0 iff s and q'-s land on abundant gap values), not smooth in y."
7. Tier rule (L412-415): "the step record F(M+q') is realizable only from chains with F_{k+1} >= F(M+q')"; "Lemma 2 (k >= 3) is load-bearing at exactly one step: 31->37 (record 88 > F_3 = 85; k=4 chains reach <= 87)."
8. Lemma-1 margin at m37 (L427-431): "STRUCTURAL: both m37 maximal gaps carry gaps of 2 on both sides, so F_2(37) = 90 IS the minimum gap 2 abutting the maximal gap 88".
9. Gap total on a circle (L445-446): "exactly prod(q-2), as a CIRCLE must give."
10. Padding onset (L465-468): "F(M) >= q' NECESSARY (theorem) but NOT SUFFICIENT (supply(29,41) = 0 despite F = 43 >= 41 - spectrum hole) ... 2q' never fits at machines <= 37."
11. One padded link (L484-491): "Literal-only would give 71, not 88, at 31->37: the record needs k=3 AND one padded link (tier and padding are independent axes; the tier bound F_{k+1} is padding-blind) ... the whole binding-step problem is one padded link ... padded iff the openings share ANY residue mod q'."
12. Flank identity (L514-517): "span(w) + FS(occurrence) <= F_{ell+2}(M) identically, so (D) [FS_max(w) <= F + q' - span(w)] is implied by F_{ell+2}(M) <= F(M) + q', depth needed <= litcap(q') + 1 <= 7." Stopped at the ledger, L525: "29->31 4 F_5 = 85 74 OPEN (short by 11)".
13. Anatomy of the envelope (L562-566): "Envelope = (i) spectrum ceiling (theorem, tight) + (ii) rarity order statistic + (iii) 7-15 gap-unit suppression; a derivation of (D) for long words must come from occurrence-count x gap-tail bounds, not from monotonicity (false) or the ceiling (too weak: 44 vs needed 33)."
14. Unrestricted maximisers (L580-583): "the shape is always near-maximal FLANKS with the machine's smallest gaps interior, forbidden by the interior-gap floor >= 2u' (Constructor's Theorem 1)".
15. Size threshold at the binding depth (L611-614): "F_5 = F + 42 fails (42 > 31) but Q_5 = F + 28 passes - the size threshold (a theorem) alone converts "arithmetic luck" into sufficiency at the binding depth. Q_j = 0 also delivers the fuel cap in the same object".
16. Corridor state (L752-766, L789-792): "Endpoints PINNED mod 35"; "THE ANTI-CORRELATION LIVES AT RANGE 2-3 AND IS INVISIBLE TO LAST-GAP STATE. A transfer matrix needs corridor phase (mod 35 at least) in its state." Stopped at L789-792: "the mod-385 chain has almost NO spectral decay, so its good fit is carried by the state space, not by a gap."
17. Mirror law on records (L803-808): "EVERY ENTRY IS EVEN, necessarily - each gear blocks the symmetric pair {u_q, -u_q}, so the opening set is closed under k -> -k mod P and maximal gaps come in MIRROR PAIRS summing to P - F." Stopped at L807-808: "not a new law".
18. Why the all-depths criterion fails (L862-878): "the merge law only ever needs depths j <= k_max + 1, and both failures live at J = 6 and 7 ALONE"; "The floor grows with the added gear (16 at m43, 18 at m47) but the mean gap only like 1/prod(1-2/q) - 6.26 and 6.54 slots - so a qualifying window is a run of consecutive gaps each ~3x the mean. Up to machine 41 the deep ones are simply ABSENT ...; at 43/47 depth-7 runs exist for the first time and the criterion immediately clears the budget. The failure is ARITHMETIC (when do six consecutive gaps >= 2u' first occur), not asymptotic." Stopped at L885-886: "Honest reading: the margin is small, non-monotone and arithmetically selected."
19. Mirror-paired workers (L912-913): "Six equal ranges tiling a period closed under k -> -k must pair like this (C18)".
20. Kill pattern (L924-926): "the pattern is a choice of which interiors die, and the phase condition on it is two residues mod q'."
21. Prune theorem (L969-973): "a 4-chain occupies a 3-gap window, so "no 3-window of span in (S0, cap]" zeroes every word of span > S0". Stopped at L959: "EXACT VALUE UNDECIDED AT CLOSE."
22. COV-SAT (L983-985): "gear q blocks {a_q, a_q + s_q} mod q, s_q = -2u_q, phase free; CRT realises every phase vector; questions become ~300-var CNF." Stopped at LIMITS, L995-1000.
23. Lap-phase transfer (L1004-1014): "R2 IS EXACT: if every endpoint and mark survives and every other interior is killed, then endpoint-marks-endpoint are precisely the consecutive NEW-machine openings of that window, and every phase occurs because the old period repeats q' times inside the new one."; "k -> (k mod P, k mod q_1, ..., k mod q_r) is bijective (CRT), so a window of the machine r gears ahead is a window of THIS machine plus a phase TUPLE". Stopped at L1026-1032: "A CERTIFICATION is conditional on no admissible window above the cap".
24. Kill sets instead of phases (L1035-1037): "Branching on DISTINCT KILL SETS is exact (admissibility depends on a phase only through which interiors it removes)".
25. Deletion ladder (L1041-1045): "Take the window realising F_(r+1)(M); it has exactly r interior openings; choose the unique phase tuple putting interior i on a tooth of gear q_i. All r interiors die; if the endpoints also die the containing new gap is longer still."
26. Dictionary transfer (L1057-1066): "A window of M + q' is an M-window plus ONE free phase, and whether the phase kills an interior is decided by the window's PARTIAL SUMS mod q' - which the gap word already carries ... a realised walk has all its m-windows realised, so nothing realised is ever missed." Stopped at L1081-1083: "the transfer stays a certificate-input supplier, not a census substitute."

LANE 39 COMPLETE
