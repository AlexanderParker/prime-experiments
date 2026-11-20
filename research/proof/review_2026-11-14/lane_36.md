# Lane 36 reader report

## Files and line ranges read

| file | range in list | range read |
|---|---|---|
| docs/proof-search/constructor.md | whole file, lines 1-3472 | lines 1-3472 (file length confirmed 3472 lines) |

Every line in the lane list was read: YES. The file was read in order, in consecutive chunks (1-200, 200-399, 399-598, 598-797, 797-976, 976-1155, 1155-1334, 1334-1513, 1513-1692, 1692-1871, 1871-2050, 2050-2229, 2229-2408, 2408-2587, 2587-2766, 2766-2945, 2945-3124, 3124-3303, 3303-3472). Nothing was skipped. Nothing outside the list was opened other than the lane list file itself.

Layout: the lane has ONE document. It is reported as one section, built in four stretches (each stretch carries the seven lettered subsections a-g). Item numbers restart in each stretch; a reference such as "S2.e.4" means stretch 2, letter e, item 4. All line numbers are lines of docs/proof-search/constructor.md.

Note on letter d (owner's words): the document never attributes a sentence to the owner or to "the human", and quotes no human. What it does carry are a "Mandate", per-round "Brief:" paragraphs (author not stated) and items "routed in by the manager" (the document does not say who the manager is). These are listed under d exactly as the document labels them, so they can be traced; none is attributed to the human by the document itself.

---

# docs/proof-search/constructor.md — lines 1-3472

## Stretch 1 — lines 1-1121 (title, mandate, sections 1-5: the compacted rounds 1-24)

Document's own description of itself (1-6): "Constructor: cumulative findings (compacted, rounds 1-24)"; "Compacted 2026-08-29"; "where a later round superseded an earlier one only the final state is kept, with a one-line supersession note."

### a. OBJECTS

1. Slot (16): "Slot k = pair (6k-1, 6k+1)."
2. Gear / blocking (16-17): "Gear q (prime >= 5) blocks k iff k = +-c_q mod q, c_q = 6^{-1} mod q."
3. Window (17-18): "W(y) = {k : y < 6k-1, 6k+1 < y^2}; N = |W|; P = prime members of the 2N members; C = 2N - P."
4. Root kill (18-19): "composite m attributed to lpf(m) <= sqrt(m) < y."
5. Census (21-22): "n0/n1/n2 = slots with 0/1/2 composite members (twin / fragile / double); D(t) = doubles to prefix t."
6. Condition X (22; 9): "some W(y) has n0 = 0"; mandate line 9 calls it "a twin-free window" and "the contradiction target".
7. Machine, openings, gap word (23-24): "Machine M = gears {5..y}; openings = unblocked slots; gap word = gaps between consecutive openings."
8. F, F2, spectrum, frames (24-26): "F(M) = max gap (2-dim Jacobsthal object); F2(M) = max adjacent-pair sum; spectrum F_j(M) = max sum of j consecutive gaps. Adjacent/halved frame = 3 x k-frame; F(2,y) = adjacent-frame chain value."
9. Step, incr, excess (27): "Step M -> M+q' (q' = next prime): incr = F(M+q') - F(M); excess = F(M+q') - F2(M)."
10. k-chain (28-29): "k consecutive M-openings all deleted by q'; its merge spans k+1 consecutive gaps of M."
11. u', qualifying interiors, literal letters, literal chain, padded link, litcap (30-33): "u' = round(q'/6); qualifying interiors V(q') = {0 or +-2c mod q'} (teeth {c, q'-c}); literal letters a = 2u', b = q'-2u'. Literal chain = interiors exactly alternating {a,b}. Padded link = interior = 0 mod q', so >= q'. litcap(q' mod 210) = literal-chain member cap (2, 3, 4 or 6)."
12. Word, span, FS, FS_max, occ, compatible (34-36): "Word w = a chain's interior-gap sequence; span(w) = sum; FS(w) = sum of the two flanking gaps at an occurrence; FS_max(w;M) = max over occurrences; occ(w) = occurrences per period; compatible = has a valid tooth start (from q' alone; firing is binary)."
13. E, carrier, corridor phase (37-39): "E = the 15-residue exposed set mod 35 (gears 5,7); carrier S_m(w) = {r in E_m : every partial sum r + w_1..w_j in E_m}. Corridor phase = left-endpoint residue mod 35 / 385 / 5005."
14. Moment objects (40): "m_k = omega_L(k)*omega_R(k); S1 = sum m_k; M2 = sum m_k^2; R(t) = (S1^2/M2)/(t-P(t))."
15. Density / tail objects (41-42): "p_1 = density of qualifying-size gaps; p_j = qualifying rate of j-windows; L = ln(1/p_1); lambda = exponential scale of the window-sum tail; rho = machine density prod(1 - 2/q)."
16. qualmax_j, Q_j, Q^[J], layer k (43-46): "qualmax_j(M;q') = max sum of j consecutive gaps whose j-2 interiors are all residue-qualifying and T3-legal; Q_j(M;v) = same at the weaker size floor (interiors >= v); Q^[J] = the marked relaxation of Q_J one gear down. Layer k of a chain = k links = k+1 killed openings = a window of k+2 gaps (layer 3 = J=5)."
17. Three arities (47-49): "A_res / A_kill / A_relax (R45): nilpotency index of the residue-qualifying successor map; same with T3 alternation imposed (= k_max); smallest m at which the m-point relaxation refutes the infinite alternating word ...abab...."
18. A_m(mod) and MF_m (50-54): "max-plus abstraction whose state is the last m-1 gap VALUES ending at the current opening, optionally corridor phase and tooth; an edge exists iff the encoded m-tuple of consecutive gaps is REALISED in the period and the middle gap's T3 transition is legal. MF_m (R52): same with 'realised' weakened to 'corridor-admissible, values in 1..F' - machine-free by construction."
19. C1-C4, CUM, E(y) (68-70, 73, 81): C1 "(P <= N globally)", C2 "(every run I has P(I) <= N(I); prefix margin n2-n0 >= 0)", C3 "(sum_q PT(q) = n1 = P - 2n0)", C4 "(prefix demands met by the pi(sqrt(t)) - 2 gears active at depth t)"; CUM = "every window has a run with P(I) > N(I)"; "E(y) = max run excess".
20. L0 and L* (92-94): "L0(y) = lag to first double slot"; "L* = 27129".
21. Layer bands and the input tower (98-103): "every layer band (y'^2, y''^2) above y"; "T1 a prime in every band", "T2 a pair with gap <= d in every band", "T3 the parity step 246 -> 2".
22. X-consistency equation and its floor ratio (106-109): "P(t) = t - D(t) + n0(t) at every prefix; X iff P(t) = t - D(t) for all t"; "rho(t) = (t-D)/(2H/ln H)".
23. Compression objects (116-124): "mean M_X = S1/(t-P)", "CS ceiling C_CS = M2/S1", "Inversion zone: where R(t) > 1, moments + prime count alone force n0 > 0", "R = eff*boost, eff = (S1^2/M2)/n2, boost = 1 + n0/(t-P)".
24. Tolerance hypothesis and its constants (138-147): "F(M+q') - F(M) <= alpha*q' at every consecutive step with q' > 47"; "S = prime sum"; "alpha*(y) grows like ln y"; base chain "F(2,y) = 6,15,21,33,54,75,102,129,174,264,273,309,354 at y = 5..47".
25. Corridor sets, strata, tiers (154-165, 196-200): "A(G) = {r in E : r+G mod 35 in E}"; "top stratum occupies 4-6 classes mod 385"; "Hierarchy: A (machine-free, scalable) vs C (full-period scan, unscalable ...)".
26. Tail run (174-175): "T = longest run of consecutive gaps >= 2u'".
27. Route clauses (227-231): "(A) word list ... (B) literal span ... (C) padded span ... (D) flank bound FS_max(w) <= F + (alpha/3)q' - span(w) for every compatible w - the sole gap; (E) partial: R22."
28. Walls I-V (288-293): named, not defined here except by gloss: "Wall I (no capacity comparison), Wall II (no prime lower bound anywhere), Wall IV (hypothesis strictly stronger than the conjecture, honestly lossy) ... Wall III (dimension-1 test ...)"; "extreme-value control of sieve patterns (Wall V)".
29. Operator frame (297-303): "On C^{Z_P}: S = slot shift, D = exposure projector = tensor over gears of D_q (CRT), B = I - D. Gap operator G_v = D(SB)^{v-1}SD"; "R = sum_v G_v the successor permutation, one |E|-cycle"; "the qualifying-gap partial map A_V".
30. Aggregated transfer matrix (307-308): "T[u,v] = P(next gap = v | gap = u) from exact full-period pair censuses (machines 11-31)."
31. Pair-support graph (319-321): "F_j <= longest j-node path in the pair-support graph"; "The V-interior subgraph".
32. Renewal ladder (327-331): "For a qualifying tuple (v_1..v_m) with opening offsets X and ANY set Y of interior offsets ... #W'(X,Y) = sum_{T subset Y} (-1)^|T| prod_q c_q(X u T)"; "nested Y (bisection order, s points per gap) gives a monotone ladder".
33. Two-teeth kill spacing statements T1-T5 and M1 (368-381): stated in lines 372-381 (see b.39).
34. Kronecker recursion (391-394): "B_new S_new = (B_M S_M) (x) S' + (E_M S_M) (x) (B' S')"; "New blocked walk = old blocked walk (x) shift + old renewal step (x) q'-kill".
35. Phase chain and its eigenvalue (413-433, 441-442): "Transfer chain with state = left-endpoint corridor phase"; "lambda_2 = phat(1) = sum_g P(gap = g) e(g/M)"; Lateral's "lambda_j = rho w_j / (1 - (1-rho)w_j), w_j = e(j/e)".
36. Kleene generator and dual certificate (492-509): "On states (opening i, tooth s in {+,-}): K[(i,s),(i+1,s')] = d_i if d_i mod q' in {0, a, b} and s -> s' is the T3 transition of d_i's class; else -inf; L(i) = d_{i-1}, R(i,s) = d_i"; "K* = (+)_{m>=0} K^m"; certificate h with (C1)-(C3).
37. Class-level max-plus system (530-531): "Replacing the opening by a class and taking edge weights = max realised gap".
38. Marked relaxation / sandwich objects (614-619, 638-640): "a relaxed window x_0 < ... < x_m with marked set M (|M| = J-1, every unmarked interior killed, consecutive marked distances >= a)"; "the SURVIVOR-COUNT BOUND at J = 5 (max span of a machine-23 window carrying at most 4 surviving interiors, floor and marking ignored)".
39. CEGAR (666-669): "Counterexample-guided refinement: close the system; if the bound clears F+q' stop; else read off a maximising abstract walk, ask the oracle about each of its 4-tuples, and delete every unrealised tuple".
40. Two-gap table objects (685-701): "G_2 = largest value pairable with F"; "W_1(F)"; "R_2 = min{B : E[#pairs > B] < 1}"; "the adjacency law A(M) = max over adjacent pairs of min(g1,g2) <= q'".
41. Survivor / skip transition (704-710): "a window of two consecutive NEW gaps is a window of old openings all killed at one q'-phase EXCEPT ONE SURVIVOR ... Adding that single SKIP transition SIGMA".
42. Deletion ladder (754): "F_2(M) <= F(M + 1 gear)".
43. Exact pattern counter (774-778): "Lateral's hereditary-zero pruned IE (psd_bite.bonferroni_runs) adapted to pattern events with required-open seeding: #(X exposed, Y blocked) with Y = ALL interiors".
44. Anchors (1113-1114): "requirement F(2,y) < (y^2-y)/2; F_k(M+q') chain 11/18/25/34/43/58/88; F2_k(2,y) = 33, 48, 75, 93, 117; F_2(M+q') chain 16/25/31/39/55/68/90; budgets F+q' = 20/28/37/48/63/74/95/129."

### b. EXACT LAWS (with stated status)

Status words are the document's. Section 2 is headed "Established results" (58); section 5 names a script for each (1063-1098). No kernel (Lean) name appears anywhere in this stretch.

1. Horizon theorem (19-20): "top gear contributes nothing interior (R(top) = 0); primality above y = non-divisibility below." Status: called a theorem; no proof text here.
2. R1-R3 slot cap, supply partition, census identities (62-70): "No gear blocks both members of a slot (else q | 2)"; "sum_q R(q) = C = 2N - P"; "Always n0+n1+n2 = N, n1+2n2 = C, P = n1+2n0, N-P = n2-n0." Status: established; script constructor_ledger.py (1063).
3. R4 run-condition equivalence (72-76): "Some run has P(I) > N(I) iff the window has a twin"; "CUM ... is EXACTLY Reduction A - lossless". Status: established.
4. R5 computed censuses (78-83): y=13, 23, 47 counts; "E(y) = max run excess 7,4,3,3,3,3,3 at y = 47,101,199,503,1009,2003,5003"; "First double-composite slot in all of N is k = 20 ((119,121)); every slot k <= 19 has a prime." Status: computed.
5. R6 roots-of-unity law (85-90): "Slot k is hit by distinct gears q,q' iff 36k^2 = 1 mod qq'." Status: established law.
6. R7 onset law + absolute cap (92-96): "L0(y) <= L* = 27129 for every y ... unconditional theorem of the programme" (via "Montgomery-Vaughan"); measured "442 windows, 13 <= y <= 3163: max L0 = 17 (y=13); L0 = 0 in 153/442; a twin precedes the first double in 132/442."
7. R8 descent / layer bands (98-104): "X at y forces every layer band (y'^2, y''^2) above y twin-free"; T1 "OPEN". Status: "scoped"; "Blocked at T1."
8. R9 X-consistency equation (106-114): "Unconditional: P(t) = t - D(t) + n0(t) at every prefix"; "rho(t) ... <= 1 provably, measured max 0.4687/0.4785/0.4828 at y = 101/211/503".
9. R10 moments / inversion zone (116-123): "CS ceiling C_CS = M2/S1 is unconditional"; inversion zone "nonempty at every y tested to 10007; worked instance y = 503, t = 4 ... forcing the twin (521,523)". Status: measured to y = 10007.
10. R11 (123-126): "ladder to 10^7 has sup R -> 1+, first EMPTY windows at y = 5000011 and 10000019 (band T = 200000)". Status: measured.
11. R12 mirror theorem (126-129): "k -> -k swaps omega_L, omega_R and fixes m_k, so every mirror-augmented moment doubles and every ratio ... is invariant". Status: "mirror theorem".
12. R13 sharp LP bound (129-133): "integer order-2 beats continuous CS by 0.3-0.5% (at y = 10007, t = 17204 it still refutes, n2 >= 7744 > 7702)". Status: computed.
13. R14 tolerance theorem (138-147): conditional statement "If F(M+q') - F(M) <= alpha*q' at every consecutive step with q' > 47 ... then F(2,y) <= 354 + alpha*(S(y) - 328) < (y^2-y)/2 for every prime y >= 53". Status: "Checked exactly at every prime in [53, 10^6]: zero failures, worst ratio 0.6557 at y = 113 (alpha = 3); beyond 10^6 by Rosser-Schoenfeld".
14. R15 saturation regime (149-152): "If q-1 > F(M) no two consecutive openings can both be deleted, so F(M+q) = F2(M) and incr = F2 - F <= F < q". Status: theorem ("the theorem covers far-gear additions only").
15. R16 corridor laws (154-158): "A gap of length G has left endpoint a mod 35 in A(G) ..."; "294 of 1225 length-pairs mod 35 have A3 empty. Both kernel-checkable". Status: "kernel-checkable" (no kernel name).
16. R17 record scarcity (158-162): "Full periods have 4-20 maximal gaps (mirror-paired)"; "(F2-F)/q along the chain 0.92, 0.88, 1.10, 0.78, 0.52 ... max 1.16, min 0.15 further out, never above 1.2". Status: measured, gears <= 23 and "further out".
17. R18 top-stratum adjacency (162-165): "no two top-stratum classes can be adjacent (class check EMPTY at all four)"; "dangerous-pair alpha1 certificates close at all four by three tiers". Status: checked at y = 13, 17, 19, 23, 0 exceptions.
18. R19 merge census + spectrum reduction (167-172): "Rigorous: F(M+q') <= F_{k_max+1}(M), excess <= F_{k_max+1} - F2"; identity "excess = interior_sum - (F2 - g_L - g_R) verified"; "CORRECTED by R40: these linear scans missed the cyclic-seam chain".
19. R20 fuel caps (174-182): "Tail-run cap (residue-free): k_max <= T(M,2u') + 1"; "Literal cap theorem: the literal walk must stay in E mod 35, and the maximal run is a function of q' mod 210 only ... Literal chains have at most 6 members, for every gear, forever (verified against every prime to 5000)."
20. R21 word-indexed identity (184-194): "F(M+q') = max( F2(M), max over COMPATIBLE w of [span(w) + FS_max(w; M)] )"; "An identity, not a ceiling"; "Verified exactly at all six steps 11->13 .. 29->31; consistent with the padded winner at 31->37."
21. R22 tier A both-maximal exclusion (196-201): "'Both flanks maximal (= F)' is machine-free FORBIDDEN at 14 of 16 word-step pairs (exceptions w = (8), (15) at 19->23). Tier B (moduli 385 ... 1616615, gears through 19) adds EXACTLY ZERO new exclusions."
22. R23 padding arithmetic (203-211): "count bound p <= (F + (alpha/3)q')/q'"; "onset gate F(M) >= q'"; measured "0 / 0 / 0 / 86 of 378,675 (0.023%) / 6 of 7,952,175 / 2,090 of 214,708,725 at steps 11->13 .. 29->31; only the exact value q' ever occurs; no k >= 3 padded window exists"; "at 31->37 the winner is [pad 37][literal 12], span 49, FS 39, merged 88".
23. R24 padded-flank requirement (211-214): "REQUIREMENTS given tolerance, not derived facts (X15). Padding provably limits only its own span contribution, never its flanks."
24. R25 per-step constants (216-225): table of winner word / span / FS / incr/q' at seven steps; "FS can exceed F (1.09F at 13->17, 1.12F at 29->31); measured (FS-F)/q' <= +0.161."
25. R26 route form (227-232): "(A) ... PROVEN; (B) ... PROVEN; (C) ... PROVEN; (D) ... the sole gap; (E) partial: R22."
26. R27 flank size (234-237): "The flank pairs attaining FS_max are never maximal: largest single flank across all 15 word-steps runs 0.16F to 0.81F". Status: measured, 15 word-steps.
27. R28 spectrum bridge (238-242): "span(w) + FS(w) = a sum of exactly k+1 consecutive gaps <= F_{k+1}(M) (definitional; the one-line kernel bridge)"; "flatness is FALSE (X17)".
28. R29 envelope (242-244): "span(w)/F + maxflank(w)/F in [1.00, 1.45]"; "SUPERSEDED as a machine law by R33".
29. R30 suppression decomposed; par trading (246-253): "each added link buys ~q'/2 of span and costs about the same in flank sum"; "k_win <= 3 at all seven measured steps". Status: measured.
30. R31 suppression law + corrected flatness (255-265): "Suppression law F_j - qualmax_j ~ lambda(j-2)L"; corrected flatness "holds 15/15 (corrected margins 4.7 to 20.8, bounded, non-growing in j) where raw flatness fails 5/15"; "Superseded as the operative criterion by R39 ... retained as the asymptotic reading."
31. R32 rigorous exposure bound (267-274): "the CRT-exact bound p_j <= (1/rho) * sum over qualifying tuples of prod_q c_q(...)/q"; "SHORT by x28.8 (machine 23 j=6) and x2.0 (machine 29 j=5, j=6)".
32. R33 anti-correlation law, flank order-statistic law, occurrence form of (D) (276-286): "maxflank(w) ~ 2.05 ln(occ(w)) (sd 0.27), FS_max(w) ~ 2.77 ln(occ(w)) (sd 0.24)"; "(D) in occurrence form: span(w) + lambda ln(occ(w)) <= F + q'"; "qspec41: max_j Q_j = 110 vs F + q' = 133 (margin +23)". Status: fitted / measured.
33. R35 operator frame + nilpotency identities (297-305): "Verified by operator iteration at machines 11-19: F(M) = nilpotency index of BS"; "indices 2,2,2,3,3,4,4 at machines 11..31".
34. R36 aggregated transfer matrix (307-317): "The one-step chain OVER-predicts deep qualifying runs by growing factors"; "full-chain |lambda_2| = 0.55-0.66, stable across 11-31". Status: measured, machines 11-31.
35. R37 pair-support tropical side (319-325): "exact at j=2 by construction, lossy from j=3 (x1.17-1.54, worsening with j)".
36. R38 the renewal ladder (327-339): "exact CRT closed form, no period scan"; "the ladder CLEARS the (D) requirement at every constrained case, including both R32 failures"; "no zero certificate reached". Doc: docs/novel/renewal-ladder.md.
37. R39 the exact qualmax criterion (341-356): "F(M+q') <= max( F2(M), max_{j>=3} qualmax_j(M; q') )"; "Measured at all seven steps 11->13 .. 31->37: HOLDS 7/7, margins 0.52-0.69q' at the six literal steps and 0.19q' at the padded step; the criterion value EQUALS F(M+q') at 6 of 7 (slack 2 at 23->29 only)." (The "6 of 7" is corrected to 7 of 7 at 1496-1500.)
38. R44 (358-366): "F_3(37) = 97 EXACT (SAT witness k = 990,209,189,833, gaps [37,23,37] ... UNSAT at every S in [98,178])"; "max_j qualmax_j(37;41) = 91 = F(41) EXACTLY"; "(D) at alpha = 3 at 37->41: DECIDED, both routes."
39. R40 two-teeth kill spacing law (368-385): "T1-T5, asserted on EVERY window of every full joint period P*q', steps 11->13 .. 29->31": "T1 {2c, -2c} mod q' = {2u', q'-2u'}"; "T2 interior spacings = 0 or +-2c mod q'"; "T3 nonzero-class signs STRICTLY ALTERNATE (padded spacings transparent; |#a - #b| <= 1 per window)"; "T4 minimum spacing 2u'"; "T5 FUEL-SPAN LAW k <= 1 + span/(2u') <= 1 + 3 span/(q'-1)". "MEASURED M1: every realized spacing VALUE is exactly 2u', q'-2u' or q' - never 2u'+q', 2q', ... which the residue classes admit - at all six steps." (M1 is refuted later, 2292.) Doc: docs/novel/two-teeth-kill-spacing.md.
40. R41 nilpotency additivity (387-411): "Exact Kronecker recursion (dense-exact at {5}+7 and {5,7}+11, operational by vector iteration at all four steps 11->13 .. 19->23)"; "F(M+q') = nilpotency index of the SUM"; "right-realizability is EXACTLY T2/T3 (verified ... q' = 13, 23)".
41. R42 corridor phase as statistical carrier (413-431): "(phase mod 385, last value) predicts the (D)-relevant deep runs within 15%". Status: measured, machines 13, 19, 23, 29.
42. R48 closed-form eigenvalue (432-448): "lambda_2 is determined by the mean gap and the gap variance alone"; Lateral's pre-registered band "CONFIRMED by the exact full-period chain (2.147e8 gaps): 0.8617 / +49.15 deg".
43. R45 the arity ladder (450-487): table "All exact, full period"; "OVERLAP LEMMA (proved)"; "SPAN CEILING (proved, asserted at all eight machines) A_res <= min{j : F_j < 2u'j}"; "T3 CROSS-CHECK (five machines)"; machine 41 "exact CRT pattern counts (period 5.07e13, no scan)". (The m37 A_relax entry is later declared "an ASSUMPTION", 1831.)
44. R46 the arity-free generator (491-528): "THEOREM (identity, not a bound): F(M + q') = L^T (x) K* (x) R ... Proof both ways from the merge law + T2/T3 (<=) and CRT choice of the killing copy (>=)"; "VERIFIED EXACT, full period, at every scannable step"; corollary "(D) at alpha = 3 holds iff there exists h on states with (C1) ... (C2) ... (C3)". Doc: docs/novel/kleene-generator.md.
45. R47 class-level certificate (530-545): "sound, lossy"; table of bounds.
46. R49 the history ladder (547-581): "A_4 - three gap values, PHASE-FREE ... is EXACT at ALL SEVEN scannable steps (11, 18, 25, 34, 43, 58, 88)"; "A_m is nilpotent exactly when m > A_relax(M) ... 7 of 7" (refuted later at 1851).
47. R50 the J=5 object at 29->31 (583-610): "THE EXACT J=5 INVENTORY IS FOUR WINDOWS, all with interior word (10,21,10) (span 41) and flank pairs (7,7), (7,7), (7,4), (4,7)". Status: exact, full period.
48. R51 marked qualifying spectrum is exact (612-642): "SANDWICH LEMMA (proved, then verified)": "Q_J(new) <= Q^[J](old) <= max_{1 <= j <= J} Q_j(new)"; "VERIFIED FOUR WAYS"; "22 of 22 entries".
49. R52 machine-free saturated at the corridor (644-661): "MF_m sound by inclusion"; "The three columns are IDENTICAL at every step."
50. R53 CEGAR (663-679): "125 -> 74 and (D) IS CERTIFIED at iteration 5,863 after 6,395 ORACLE QUERIES". Status: "this MEASURES the obligation and does not yet avoid it".
51. R55 two-gap table (681-701): "The two-gap statement F_2(M) <= F(M) + q' is measured exact at all seven full-period machines (slacks +9, +12, +12, +17, +24, +19, +27 at m11..31 ...)"; "the histogram bound IS 2F"; "the adjacency law A(M) ... <= q' holds 7/7".
52. R56 survivor-extended Kleene generator (703-716): "NEW IDENTITY, proved from the merge law + T2/T3 both directions"; "F_j(M+q') = L (x) K* (x) (SIGMA (x) K*)^(j-1) (x) R (proved; script-checked at j = 2 only)"; "VERIFIED EXACT, full period, seam stitched, at every scannable step". Doc: docs/novel/survivor-generator.md.
53. R57 history ladder on the survivor system (718-734): "A_4 clears the next step's two-gap budget at EVERY step (margins +12, +12, +17, +21, +17, +2 ...)"; "survivor A_5 exact at all three steps tested".
54. R58 CEGAR needs no integer (736-759): "(D) at 29->31 is certified from the machine-free start by 955 realisability queries and nothing else"; slack sweep; "THE DELETION LADDER (Mechanic, proved): F_2(M) <= F(M + 1 gear)".
55. R59 the two-gap verdict (761-772): "No machine-FREE fact exists at the invariant or congruence level ... proved for the two named families, not conjectured."
56. R43 the exact pattern counter (774-784): "VALIDATED exact against every census row"; "COST CURVE: grows ~exponentially in span (98M nodes at span 74; budget dead at span 99)."
57. Lateral's two theorems as cited (689-691, 909-915, 929-931): "Lateral's T1: a potential that is a function of k mod m for a PROPER DIVISOR m of the period certifies nothing"; "every unitary invariant of N = BS is a function of the gap histogram (Lateral's Jordan theorem)". Status: cited as theorems of another lane.

(R34 is a verdict, listed under e. There is no own entry for R54 in the compacted text; it is cited at 447 and 903 only.)

### c. UNEXPLAINED REGULARITIES

1. Run excess flat at 3 (81-82): "E(y) = max run excess 7,4,3,3,3,3,3 at y = 47,101,199,503,1009,2003,5003 - flat 3, realised within ~700 of y (283, 1277-1303, 2657-2713, 5639-5659)". No mechanism given.
2. Onset lag far under its proved cap (94-96): cap 27129; "Measured (442 windows, 13 <= y <= 3163): max L0 = 17 (y=13); L0 = 0 in 153/442".
3. Floor ratio and landing rate (109-113): "measured max 0.4687/0.4785/0.4828 at y = 101/211/503, drifting to 1/2"; "5-9% of split incidences at all scales; the other 91-95% is alignment-conditional (~51% landing rate)".
4. Ceiling ratio growing while the needed window narrows (118-119): "C_CS/M_X = 1.26, 1.41, 1.53, 1.58 at y = 211, 503, 2003, 5003 - GROWING, while the needed window M_X/M_real narrows 1.22 -> 1.05."
5. Inversion zone (120, 125-126): "nonempty at every y tested to 10007"; "windows opening with a twin within <= 4 slots revive R to 1.923 at any y (y = 5000087, 5000101, 5000539)".
6. Record gaps sit on few residues (155-157): "concentration exceeds forcing (gears <= 19: all 20 record gaps at residue 5; gears <= 23: records at {3,33})".
7. Record anti-clustering (159-162): "minimum separation between record gaps is 0.45-2.29% of the entire primorial period (851,695 slots at gears <= 23) - anti-clustering five orders beyond what lemma 1 needs"; "(F2-F)/q ... never above 1.2, no growth".
8. Tier B adds nothing (198-199; 834-835): "adds EXACTLY ZERO new exclusions".
9. Padded gaps take only the value q' at the first six steps (207-208): "only the exact value q' ever occurs; no k >= 3 padded window exists" (measured; the same content as M1, 380-381; refuted at larger machines, 2292).
10. Binding flanks are never maximal (234-236): "largest single flank across all 15 word-steps runs 0.16F to 0.81F (29->31: FS_max = 48 at (gL,gR) = (18,30), F = 43)".
11. Step increment has no trend (243-244): "incr/q' mean ~0.44, no upward trend."
12. Par trading (249-252): "merged max is nearly depth-independent (spreads 0-14% at machines 13-29; band ~25% after machine 31's 22.7%, machine 41's 9.3%); k_win <= 3 at all seven measured steps, winners SHALLOWER as machines grow".
13. Deep extremal windows avoid the record gap (255-257): "The extremal j-window migrates to several medium gaps (max element/sum 0.35-0.64) and deep extremal windows never contain the record gap."
14. Corrected flatness (260-263): "holds 15/15 (corrected margins 4.7 to 20.8, bounded, non-growing in j)"; "deeper cases are the EASIER ones".
15. Independence is far more than enough (272-274): "where a constraint exists at all, INDEPENDENCE (p_1^(j-2)) clears it by x170 to x201,381."
16. Lag structure of qualifying gaps (277-281): "lag-1 deficit (exact ZERO at machines 11-17 ...; 0.039-0.638 at 19-29), rebound above independence at lag 2 (up to 1.897), independence by lag 4-5. Higher orders super-multiplicative".
17. Flank order-statistic constants (280-282): "FS_max(w) ~ 2.77 ln(occ(w)) (sd 0.24); 2.77 matches the independently fitted lambda = 2.73."
18. Regime change at padding onset (284-286): "The lag-2 rebound is partly Markov and is GONE at machine 31 (obs R(2) = 0.71 vs predicted 1.36) - a regime change at padding onset".
19. Stable second eigenvalue of the value chain (315-317): "full-chain |lambda_2| = 0.55-0.66, stable across 11-31. Qualifying autocorrelation dips at lag 3 (0.31-0.51), recovers by lag 5".
20. Criterion margins (351-352): "margins 0.52-0.69q' at the six literal steps and 0.19q' at the padded step"; (361-362) "margin RESTORED at the litcap-2 gear (the Q_j collapse is a litcap-6 phenomenon ...)".
21. F_3(37) witness shape (359): "gaps [37,23,37] - a palindrome flanked by the top gear's own value".
22. Fuel as bridges (406-408): "the per-k record's largest bridged old gap FALLS with k (19->23: 0.84F at k=1, 0.80F at k=2, 0.60F at k=3 ...)".
23. Residual memory beyond phase and value (429-431): "every phase chain over-predicts lag-1 adjacency ...; size-floor depths 5-6 keep memory beyond (mod 385, value) (x2.2-3.0)."
24. Arities track gear arithmetic (458-463, 486-487): "A_kill and A_relax are NOT [monotone] - both fall at m23 and again at m37"; "A_kill <= litcap at 7 of 8 measured steps"; "Conditional decay of the residue ladder ... at m31 stably x4.3 per link."
25. Saturated certificate, and the deepest chain is not the maximiser (525-528): "h is always the LEAST super-solution (every state tight)"; "the winner sits at ONE link (58) and deeper layers fall back to 55".
26. Value-only abstraction cyclic exactly where A_relax >= 3 (541).
27. A_4 exact at all seven scannable steps (569-571): "A fixed-order four-point local rule reproduces F(M+q') with no error at every scannable step." No reason given why order 4 suffices (prediction P3 expected it not to, 1011-1016).
28. Flank envelope collapse with context (606-610): "the flank envelope of (10,21,10) collapses 29 -> 22 -> 7 as required context deepens from pairs to triples to 5-tuples."
29. Machine-free layer 0 is 2F or 2F-2 (658-659; 691-692): "LAYER 0 alone ... is already 2F or 2F-2 at every step"; R55 gives "2F or 2F-1 at every step (14/21/36/50/67/86/116 vs 2F = 14/22/36/50/68/86/116)".
30. Real F_2 at or below the random-arrangement typical value (694-699): "F_2 - R_2 = +0, -1, -3, -8, -11, -6, -8 ... So the machine is anti-correlated beyond random at the pair level".
31. Two-gap slack and adjacency ratio (682-683, 700-701): slacks "+9, +12, +12, +17, +24, +19, +27"; "A(M) ... <= q' holds 7/7 but A/q' climbs 0.38 -> 0.89".
32. Survivor system needs one more order (729-732): "A_5 restores EXACTNESS exactly where A_4 goes loose: the survivor system needs ONE MORE order of history than the plain system".
33. Slack sweep threshold is exactly the budget (749-752): "every U <= 74 certifies, every U in [75,85] stalls at exactly U, every U >= 86 stalls at 86."
34. Deletion-ladder slack thins (757-759): "deletion-ladder slack F(M+q') - F_2(M) is 3 at 29/31 but 1 at 37/41 ..., while the budget slack grows".
35. F_2(37) maximiser shape change (1029-1032): "F_2(37) = 90 = 2 + 88 CONTAINS the maximal gap with the minimal partner (m31/37 differs from m29/31, whose maximisers were (20,35) and (33,35), mid-size pairs)".

### d. OWNER'S WORDS

No text in this stretch is attributed to the owner. Instruction-like text, as labelled by the document:

1. "Mandate" (8-10), author not stated: "proof of twin-prime infinitude by construction/contradiction from the proven mechanical laws; Condition X (a twin-free window) is the contradiction target; every claim reproduced by a named script with asserted identities." Followed through: section 2.1 (62-134) works Condition X and ends "Blocked at T1" (104) and "the X-gap lives entirely in the zeroth moment (twin mass), which no power moment sees" (132-133); the document then moves to "The tolerance route" (136) whose "sole open input" is (D) (948). Section 5 (1061-1117) names a script per result.
2. A brief's premise, quoted by the document (920-921): "The round-23 brief's premise of 'two independent methods failing at one step' is half withdrawn." What happened: one of the two failures (Q^[J](23) = 85) was "An implementation artifact of marked_qspec.feasible" (917-918).
3. A standing rule, source not stated (1016-1017; 1044): "The standing rule 'never extrapolate a per-step share - look it up' was violated in a lane that had just quoted it." What happened: predictions P3/P4 extrapolated and were "REFUTED" (1011-1012).

### e. CLOSINGS

Section 3 is headed "Refuted claims (kept as refuted - do not re-derive)" (788). Classification: (i) refuting instance in the repo's own data; (ii) proved impossible inside the repo; (iii) closed by a label (outside name, or "this is the conjecture"); (iv) closed as "a count"; (v) dropped without a reason.

1. X1 pair-coincidence doubles bound (790-792): "needs s(z) < 1, i.e. z <= 137 (s(127) = 0.959, s(139) = 1.005), band top < 19321 - but so short a band can hold 12/ln(6L) >= 1.22 primes/slot (Brun-Titchmarsh), above the < 1/slot X must supply." Class (iii) — rests on an outside name (Brun-Titchmarsh) plus the repo's own s(z) values.
2. X2 onset-scale contradiction (794-795): "Needs pi(y+H) - pi(y) >= H/6 + 1 (Hensley-Richards strength) and as a universal statement is FALSE: 310/442 real windows have NO twin in the onset prefix." Class (i), with an outside name.
3. X3 CUM as leverage (797-798; 73-75; 1051): "Exactly equivalent to Reduction A (lossless both ways); E(y) collapses to 3. Diagnostic value only." Class (ii) (equivalence R4) — "Reduction A" is the document's own name.
4. X4 naive descent, and R8 (800-801; 100-104): "Re-derives Reduction A at constant ~1/2; the band-weakened form remains bounded-gap strength, blocked at T1 (a prime between consecutive prime squares)"; R8: "T1 a prime in every band - OPEN (implied by Legendre/Cramer, NOT by RH); T2 ... proven localisation floor is exponent 0.525 (Alweiss-Luo 2018, from Baker-Harman-Pintz), need 1/2; T3 the parity step 246 -> 2 (no partial result) ... Blocked at T1." Class (iii) — outside names, no refuting instance.
5. R9 improving the constant (113-114): "Improving the MV/B-T constant 2 toward 1 is itself parity-class (Motohashi: Siegel-zero)." Class (iii).
6. R9 separation from the floor (110-111; 1051-1052): "Any theorem separating P(t) from its floor at one t IS a twin-existence theorem (separation = n0(t))." Class (iii) — "this is the conjecture" form.
7. X5 overdetermination (803-805): "Zero degrees of freedom: the census theorem makes both sides one arithmetic; the system collapses to n0(t) = 0. The forced value is the unconditional floor; every ceiling sits a parity factor 2 above." Class (ii), with the label "parity factor".
8. X6 "CS ceiling lands at 2x the need" (807-809): "Opposite measured: C_CS/M_X grows 1.26 -> 1.58 while the target window narrows 1.22 -> 1.05. Bonferroni-2 vacuous once mean m > 3; Selberg Lambda^2 bounds n0 from ABOVE - wrong direction against n0 = 0." Class (i), plus outside names.
9. X7 the inversion zone as generator, and R10 (811-812; 121-123): "'Zone revives for infinitely many y' is equivalent to the twin prime conjecture; no certificate short of the conjecture exists. Detector only."; R10: "Closing it as a theorem needs a short-prefix prime lower bound at 0.07-0.13/integer (superdense; nothing published below the 0.525 exponent)." Class (iii).
10. X8 mirror / third-moment tightening, and R12/R13 (814-815; 126-134): "Mirror-awareness vacuous at every moment order; LP order 3 moves < 3% against a 48% gap; the X-gap is zeroth-moment only." Class (ii) for the mirror half (mirror theorem), (i) for the LP half (measured percentages).
11. X9 multiplicative per-step bounds (817-819): "r <= (q'/q)^2 false at 6 of 12 chain steps; uniform ratio caps cannot close (pi(y) steps vs a y^2 budget force geometric mean -> 1)." Class (i).
12. X10 a-priori chain-condition cap, and R15 (821-823; 149-152): "The saturation theorem applies only when q-1 > F(M), disjoint from the consecutive chain; in-range the raw cap (k_max + 2) is exponentially over budget. Gap structure alone cannot bound k." Class (ii).
13. X11 bounded-modulus residue laws capping sizes (825-828): "Every (G1,G2) pair is within L1 distance 1 of a corridor-allowed pair (any bounded modulus) - corridors constrain where, never how big. Verbatim for flank pairs (408/1225 forbidden at w = (10), slide 1 escapes)". Class (i)/(ii).
14. X12 local capacity corridors (830-832): "the margin rho - 2 sum 1/q dies two-three gears above ANY base (vacuous at y = 17 for base {5,7}, y = 31 for {5..17}) - Wall I in local form." Class (i), with the document's label "Wall I".
15. X13 tier B (834-835; 1049): "adds exactly zero exclusions anywhere tier A did not. B is not a tier". Class (i).
16. X14 "padded links need a common object" (837-839): "Padded gaps are RARE (0.001-0.023% of gaps ...), and the literal cap does NOT cover padded chains - no structural cap on padded count, only budget arithmetic + onset gate." Class (i).
17. X15 "FS < F - q'/6 at padded occurrences" as structure (841-842): "A requirement, not a derived fact; measured padded FS/F roughly doubles (0.32, 0.32, 0.42, then 0.67 at 31->37)." Class (i).
18. X16 both-maximal exclusion closes steps for (D) (844-845; 1049-1050): "The binding flank pairs are mid-size, never maximal (R27) - it excludes a configuration that never binds. Correct, kernel-worthy, off-target." Class (i). Standing instruction: "do not extend the both-maximal exclusion for (D)".
19. X17 spectrum flatness (847-849): "F_{k_max+1} - F <= q' is FALSE at 29->31 (F_5 - F = 42 vs q' = 31; true incr 15 ...). Raw flatness fails 5 of 15 machine-depth pairs". Class (i).
20. X18 "FS <= F" (851): "False: FS/F = 1.09 (13->17) and 1.12 (29->31)." Class (i).
21. X19 span-monotone envelope as a machine law (853-854): "Wrong variable: maxflank follows ln(occ(w)), not span (R33)." Class (i).
22. X20 the uncorrected exposure bound (856-858): "Omitting the 1/rho ... made the bound appear to clear (D) word-free; corrected it falls short x2-x29." Class (i).
23. X21 the anti-correlation law as the needed input (860-861): "Over-specified: independence alone clears every constrained case by x170-x201,381." Class (i).
24. X22 round-13 tier-A flank test (863-864): "The first pass conflated left flank with gR = 1 (manufactured false exclusions); '0 of 17 word-step pairs' should be 16." A correction of a script error.
25. X23 "arithmetic luck" as an endpoint (866-867): "The max-window's failure IS plausibly luck, but the rate p_j is structural; building the window-profile object turned luck into the suppression law." An earlier closing ("luck") re-opened; (1045-1046) "'arithmetic luck' is a prompt to build the object, not a stopping point".
26. X24 Markov / spectral closure, and R35/R36 (869-872; 303-305; 312-313): "FALSE in the aggregated chain (over-predicts deep runs x4.4 to x49) and VACUOUS in the exact frame (R is a permutation, no spectral gap). No fixed-order transfer matrix on gap values can be the proof object". Class (i) and (ii).
27. X25 pair-support tropical bound as depth-cap certificate (874-876): "the V-subgraph has cycles from machine 19 on while realized depth caps at 2-3 - the depth cap is a >= 3-point phenomenon, invisible to any 2-point census". Class (i).
28. X26 the renewal ladder as a zero-certifier (878-880): "smallest surviving total 4 at machine 23 m=4 where truth is 0 ... Delivered instead by R43's pruned-IE DFS." Class (i).
29. X27 memoized alternating recursion (882-884): "has MORE states than DFS nodes on the same pattern (1.58M vs 1.37M at m19 (15,23,23))". Class (i).
30. X28 "the truncation arity grows" (886-891; 459-460): "the growing sequence 3, 3, 4 was the RESIDUE arity ... A_kill = 2,2,2,3,2,4,4,3 and A_relax = 1,2,2,3,2,3,4,3,2 - both go DOWN as well as up." Class (i).
31. X29 litcap as a predictor of realized arity (893-895): "at m41 litcap = 4 while the literal 2-word count is exactly 0, and at m37 litcap = 2 while A_kill = 3 (forced padded)". Class (i).
32. X30 the span ceiling as an explanation of the arity (897-899): "proved at all eight machines but loose by ~2x everywhere - the arity is limited by joint realizability, which is (D)'s content". Class (i).
33. X31 "at 29->31 NO bounded state certifies" (901-907): "WITHDRAWN by R49 ... A_3 + phase 385 certifies (72 <= 74) and A_4 is exact (58)." A closing that was itself refuted by an instance, class (i). "R47's ladder 99/99/91 was never converging; it was three samples of a family now proved vacuous."
34. X32 congruence-class potentials, and the R48/R54 scope note (909-915; 447-448): "every class mod m contains a blocked slot, and h(k) >= h(k-1) + 1 forces h up around the whole m-cycle (0 >= m). Kills mod 35, 385, 5005 structurally"; "corridor phase is a good STATISTICAL carrier and a DEAD certificate axis". Class (ii) (Lateral's T1).
35. X33 Q^[J](23) = 85 as a second failure (917-921): "An implementation artifact of marked_qspec.feasible". Class (i).
36. X34 the machine-free corridor certificate (923-925): "MF_3 mod 35, MF_3 mod 385 and MF_4 mod 35 are IDENTICAL at every step, and layer 0 alone is 2F or 2F-2 and fails from 19->23 on". Class (i).
37. X35 histogram / unitary invariant as supplier of the two-gap fact, and R59(1) (927-931; 689-691; 762-764): "exceeding the budget from 19->23 on by -2, -5, -12, -21 ... this is a THEOREM that the invariant route dies, not a search failure". Class (ii) with the instance numbers quoted.
38. X36 the deletion ladder as the induction's supplier of F_2 (933-936; 754-756): "proved and numerically sufficient ... but LOGICALLY CIRCULAR - it prices F_2(29) by the very F(31) the step is certifying". Class (ii).
39. X37 "F_2 needs slack below the budget" (938-940): "REFUTED by the slack sweep: every U <= 74 certifies ...". Class (i).
40. R34 wall verdict (288-293): "The obstruction is a FOURTH wall: extreme-value control of sieve patterns (Wall V) - now at bounded complexity"; "the analogous increment statement for ordinary Jacobsthal would sharpen Iwaniec". Class (iii) — a label ("Wall V") and an outside name; no refuting instance.
41. R41 the counting boundary (401-406): "NO function of the marginal data (F, kill index 2, spacing law, litcap) bounds the index of the sum. The 2-point relaxation ... is satisfied by the INFINITE alternating word from 19->23 on (pairs (8,15) x31 and (15,8) x31 at machine 19) while the true chain stops (triples (8,15,8), (15,8,15): ZERO)." Class (i). (502-503 says R46 "resolves R41's counting boundary".)

### f. LOOSE ENDS (nothing later in this document picks them up)

1. O1 (988; 146): "F(2,53): >= 420; alpha = 2.5 demands <= 486, alpha = 3 demands <= 513." The adjacent-frame value is never returned to (later rounds use the k-frame F(53) = 145, 1487).
2. O2 (989): "Padding intermittency beyond m41; k_win vs k_max and F_4 - F vs q' at machines 37,41,43." Not taken up under this heading.
3. O3 (990-991): "Uniformity in y of pinned addresses (drift of strata classes mod 385)".
4. O5 (996-997): "Thinnest layer bands occur exactly at twin endpoints - self-reference at the binding case, uninterrogated."
5. O6 (998-999): "The multiplicative tail bound N(L) <= P exp(-cL/y), c > 6: the genuinely open sieve-side middle ground - CUM neither implies nor needs it."
6. O8 and prediction P5 (1001; 1028; 701): "A(37) vs 41 (adjacency law A/q' climbing 0.38 -> 0.89): needs Mechanic's m37 pair census."; "P5 A(37) > 41 UNDECIDED (partial data >= 40)".
7. O9 (1002-1003): "Maslov dequantisation (Lateral): the Kleene star, the Boolean filtration and the analytic resolvent as one computation in three semirings. A lead, never used."
8. The flanked ladder (979-981): "Extend R38's tuple by (g_L, g_R) and certify span + g_L + g_R > F + q' combinations to zero - the direct rigorous route to (D) per step, now unblocked by R43's exact counter." Not built under this name.
9. Survivor system's order penalty (982-984): "whether the survivor system's +1 order penalty is permanent."
10. R44 (362): "next real test q' = 53" (for the Q_j collapse at litcap-6 gears). No later Q_j size-floor measurement at q' = 53.
11. R56 (710): the general-j survivor formula is "(proved; script-checked at j = 2 only)".
12. Two-gap prediction P3 (1025-1026): "nilpotency at equal orders NOT DECIDED (only m = 4, 5 run; all non-cyclic, untested at m = 3)".

### g. CONSTRUCTION ARGUMENTS (and where each stopped)

1. Slot cap (62-64): "No gear blocks both members of a slot (else q | 2): <= 1 root-kill per slot per gear, a double's kills come from distinct gears, multiplicity 0/1/2 only." Runs on to "Under X every prefix is forced: n1(t) = P(t), n2(t) = N(t)-P(t)" (67-68). Stopped at (79-80): "C1 bites only while prime density among +-1 mod 6 members exceeds 1/2, i.e. y < ~e^6 ~ 403."
2. Doubles are pinned (87-89): "A slot is double iff 6k lands on a nontrivial root of unity mod qq' for some active pair - so D is one fixed pinned subset of the integers, computable by semiprime arithmetic with no primality tests." Stopped at (111-113): "the only unconditionally guaranteed doubles supply is the g=2 classes pinned at u' <= (y+1)/6 by twins below y - 5-9% of split incidences".
3. Onset prefix (92-93): "n2 = 0 there unconditionally, so under X the onset prefix is perfectly fragile." Stopped at X2 (794-795): "as a universal statement is FALSE: 310/442 real windows have NO twin in the onset prefix."
4. Descent (98-104): "X at y forces every layer band (y'^2, y''^2) above y twin-free". Stopped at (104): "Blocked at T1."
5. Mirror (126-129): "k -> -k swaps omega_L, omega_R and fixes m_k, so every mirror-augmented moment doubles and every ratio ... is invariant: mirror-awareness is vacuous at the moment level; any edge must use positions jointly with signs."
6. Where forcing must come from (132-134): "the X-gap lives entirely in the zeroth moment (twin mass), which no power moment sees. Forcing must come from placement/pin/alternation structure."
7. Saturation (149-152): "If q-1 > F(M) no two consecutive openings can both be deleted, so F(M+q) = F2(M)". Stopped at (151-152): "But along the consecutive chain q' < F(M) always: compliant and needed regimes are disjoint".
8. Additive shape (817-819): "uniform ratio caps cannot close (pi(y) steps vs a y^2 budget force geometric mean -> 1). Only the additive shape incr <= alpha*q closes (R14)."
9. Chain cap from the spectrum (170): "Rigorous: F(M+q') <= F_{k_max+1}(M), excess <= F_{k_max+1} - F2." Stopped at X17 (847): "F_{k_max+1} - F <= q' is FALSE at 29->31".
10. Literal cap (175-181): "the literal walk must stay in E mod 35, and the maximal run is a function of q' mod 210 only ... Literal chains have at most 6 members, for every gear, forever". Stopped at (181-182): "Extension beyond the cap requires a padded link. Litcap caps only the LITERAL part and never predicts realized arity (X29)."
11. Word firing (189-191): "every occurrence of a compatible word fires in |valid starts| of the q' CRT copies; incompatible words never fire". Stopped at (191; 230): "only occurrences and flanks come from M"; "(D) ... the sole gap".
12. Tier A (196-201): "A word occurrence with flanks is an (l+3)-point chain in E mod 35. 'Both flanks maximal (= F)' is machine-free FORBIDDEN at 14 of 16 word-step pairs". Stopped at (201): "Off-target for (D): X16."
13. Padding (203-205): "A padded link costs a full q' of budget while the whole budget grants (alpha/3)q'"; "onset gate F(M) >= q' (first three steps have none by impossibility)". Stopped at (205, 214): "no structural cap"; "Padding provably limits only its own span contribution, never its flanks."
14. Fuel cap as nilpotency (301-303): "the qualifying-gap partial map A_V is NILPOTENT with index = deepest qualifying run + 1 ... so the fuel cap is a nilpotency statement". Stopped at (303-305): "HONEST BOUNDARY: the exact frame has NO spectral gap - R is a permutation, eigenvalues roots of unity".
15. Pair table proves the depth cap at small machines (320-324): "The V-interior subgraph is ACYCLIC at machines 11-17 (there the pair table alone PROVES the qualifying depth cap)". Stopped at: "but has cycles from machine 19 on ... no 2-point census (pair table, corridor law, c_q(g)) can certify it."
16. Renewal ladder (328-331): "the run event is a subset of {X exposed, Y blocked}". Stopped at (338-339): "the 2^|Y| IE cost bars Y = all interiors (delivered by R43)."
17. Merge law to criterion (345-349): "by the merge law every new gap is a window sum with residue-qualifying interiors, so EXACTLY F(M+q') <= max( F2(M), max_{j>=3} qualmax_j(M; q') )". Stopped at: the budget comparison "max(F2, max_j qualmax_j) <= F + q'" is "Measured" (351), not derived.
18. Forced word (383-384): "T3 + max_span 41 FORCE all four k=4 windows to be word (10,21,10)."
19. No cancellation in the sum (393-400): "The operator is a masked permutation (entries 0/1), so the m-th power expands over binary kill-words with NO cancellation and CRT separates the tensor factors: (BS_new)^m != 0 iff SOME kill pattern is (left) an old-machine pattern event AND (right) mod-q' realizable". Stopped at (401-406): "NO function of the marginal data ... bounds the index of the sum ... delta <= q' is decided by which spacing-compatible kill patterns the old machine realizes - clause (D), nothing else."
20. Circulant eigenvalue (432-433): "Under phase-value independence the transition matrix is the CIRCULANT of the gap distribution, so lambda_2 = phat(1)". Stopped at (437-438): "understates the MODULUS by a stable 0.0237-0.0282" (446: "CLOSED by Lateral").
21. Padded link forced at m37 (461-463): "the one exception m37 (litcap 2, A_kill 3) is forced to use a PADDED link - all 1,579 killable 2-words at 37->41 are padded." Stopped at: "Only the padded component has no structural cap (only R23's ~F/q')."
22. Overlap lemma (471-475): "run_{m+1} = 0 unless some pair w, w' of realized m-words has w[1:] == w'[:-1]. At m37 the realized depth-3 set is the single word (14,41,14), which does not overlap itself, so run_4^res(37) = 0". Stopped at: "(Inconclusive at m31, where the six realized words do overlap ...)".
23. Kleene star (498-503): "Proof both ways from the merge law + T2/T3 (<=) and CRT choice of the killing copy (>=). K is nilpotent with index = A_kill, so the star is a finite sum". Stopped at (579-581): "It is still not MACHINE-free: A_m's state space is O(F^{m-1}) and its edge set is the machine's own dictionary of realised gap m-tuples."
24. Dual certificate (511-513): "Necessity h = K* (x) R; sufficiency because any super-solution dominates the star. Every clause is a ONE-STEP, ONE-OPENING inequality".
25. History abstraction soundness (548-552): "because the gap value is IN the state, R47's three losses vanish at once ... Every real chain maps to an abstract walk of the same weight, so the closure is a SOUND upper bound at every m, non-increasing in m."
26. Sandwich (614-624): "surviving-interior set S contained in M, so consecutive members of S are also >= a apart ... a NEW-machine window of |S|+1 gaps clearing the floor, of span >= x_m - x_0. Hence Q_J(new) <= Q^[J](old) <= max_{1 <= j <= J} Q_j(new)".
27. Machine-free saturation (655-661): "Neither a finer corridor modulus nor more history buys a single unit once 'realised' is weakened to 'corridor-admissible': the realizability information A_m uses is NOT corridor information". Stopped at: "The machine-free wall is not in the deep layers; it is in the two-gap statement".
28. Sound deletion (668-669): "deleting a VALUE tuple removes it at every corridor phase at once - sound". Stopped at (675-677): "the oracle is the dumped realised-tuple set, which came from the scan".
29. Histogram wall (685-691): "maximal gaps are mirror-paired (W_1(F) >= 2 at 7/7 ...), so G_2 = F and the histogram bound IS 2F ... every unitary invariant of N = BS is a function of the histogram, so no operator invariant can supply the two-gap fact". (697-699): "the two-gap statement needs only 'not worse than a typical arrangement' - but no rearrangement-invariant fact can say that".
30. Survivor identity (704-707, 714-716): "the survivor lives iff cls(d_i) is ILLEGAL out of the current tooth"; "the two-gap statement at machine M+q' is LAYER 0 OF THE SAME ALGEBRA one gear down". Stopped at (771-772): "the survivor identity is already uniform; the query count is not yet bounded by anything proven".
31. Why edges-only CEGAR stalls (736-739): "R53's loop refined only EDGES (4-tuples), so layer 0 - which uses no edge - was invisible and it stalled at 86 = 2F ... a state's layer-0 content is its (flank, base) PAIR - a realisability fact of arity 2".
32. Pruned IE (777-778): "nonzero subsets are downward-closed (N monotone), so the DFS cost = |{T : N(T) > 0}| independent of order." Stopped at (783-784): "grows ~exponentially in span (98M nodes at span 74; budget dead at span 99)."
33. Congruence potentials (909-913): "every class mod m contains a blocked slot, and h(k) >= h(k-1) + 1 forces h up around the whole m-cycle (0 >= m) ... A_m escapes: its state is a tuple of gap VALUES, not a function of k mod anything".
34. Residue run is not a kill chain (886-888): "a residue-qualifying run is not a kill chain (T3 forbids two consecutive same-class letters)."

## Stretch 2 — lines 1122-1759 (Constructor round 25 "THE SCAN-FREE DICTIONARY AND THE CHAIN", round 26 "THE EXACT RECORD LAW, THE COST OF A RUNG, AND THE EIGHTH RUNG SCAN-FREE")

### a. OBJECTS

1. The realisability CSP (1130-1137): "by CRT a slot IS a phase vector (a_q)"; for a gap tuple with prefix-sum points X and interior points Y: "(open) a_q not in {+-u_q - x : x in X} for every gear q; (cover) for every t in Y some gear q has a_q = +-u_q - t".
2. The decider and its capacity bound (1139-1144): "`research/crt_dict.py` decides it exactly: bitmask coverage, branch on the uncovered point with fewest live options, plus a CAPACITY BOUND (if the unassigned gears cannot cover the remaining points even at their individually best phases, the node is dead)."
3. The scan-free dictionary (1156-1159): "builds D_1, D_2, ... level by level with the overlap lemma (R45: every contiguous sub-tuple of a realised tuple is realised), so F_j(M) = max span in D_j".
4. The CEGAR loop on the CRT oracle (1186-1188): "`research/chain_cegar.py` puts the CSP oracle where round 24 had the dump. `--shadow y` runs both side by side and asserts agreement on every query".
5. The A_4 engine (1223-1225): "`research/chain_a4.py` builds R49's history abstraction over the scan-free D_3/D_4 and closes it".
6. The two-gap law in covering form (1251-1252): "For every pair (g1,g2) with g1+g2 > F(M)+q', the system '0, g1, g1+g2 open, all g1+g2-2 interior points covered by the gears <= y' is INFEASIBLE."
7. Three machine-free instruments on that form (1254-1272): "CAPACITY"; "FIRST MOMENT (independence, rho = prod(1-2/q))"; "ASYMPTOTICS (closed form, model only)".
8. Lateral's mirror parity law (1275-1276): "every adjacent EQUAL pair (g,g) occurs an EVEN number of times except at one self-mirror value k_1."
9. F-bar (1292-1294): "the previous rung's certified bound F-bar = F(M_prev)+q".
10. The residue, three quantities (1318-1326): "(i) THE ORDER ... (ii) THE QUERY COUNT ... (iii) THE DECISION COST".
11. Mechanic's word-legal maximum Q* (1431-1435): "Q*_J(M; legal for q') = max span of a J-gap window of M whose J-2 middle gaps are each 0 or +-s mod q' and induce a letter word of prefix-sum range <= 1".
12. The query cap (1513-1516): "queries <= T_4(F, q') + T_2(F, q') <= F^4 + F^2, T_4, T_2 being the distinct value-tuple counts of MF_4, computable in advance from the two integers (F, q') with no machine in them."
13. The irredundant certificate (1549-1555): "the DELETIONS - the set of realisability refutations that brings MF_4's closure to the budget. That set can be minimised: restore one member, re-close, and drop it permanently if the bound still clears".
14. The two-phase oracle (1579-1587): "PHASE 1 - run the loop with Mechanic's EXACT full-period m37 4-tuple census as the oracle ... PHASE 2 - re-prove every one of the 12,587 deletions with the scan-free CRT decider".
15. Superset oracle and hybrid oracle (1608-1618): "A SUPERSET IS A SOUND ORACLE"; "a HYBRID oracle (superset first, free; CRT on every YES)".
16. Size-floor spectrum at m37 (1653-1658): "Q_J(37; 14) - the size-floor spectrum at the floor 2u'(41) = 14"; computed by "an A_4 closure with the SIZE FLOOR as the edge predicate ... and branch-and-bound over A_4 walks".
17. The increment-law candidate (1747-1749): "F(M+q') - F_2(M) <= min(2u', q'-2u') = 2u' at every LITERAL step, failing at the padded 31->37".
18. "the escalation valve" (1413, 1743-1744): named, not defined in this document.

### b. EXACT LAWS (with stated status)

No kernel name in this stretch.

1. R60 realisability theorem (1134-1137): "THEOREM. (v_1..v_m) occurs as m consecutive gaps of M = {5..y} iff the system (open) ... (cover) ... is feasible. The period never appears - pi(y)-2 variables, domains <= q." Status: stated as theorem; gates (1145-1152): "decision == (R43 pruned-IE count > 0) on 2,013 tuples of arity 1, 2, 3 at machines 11, 13, 17; nine published anchors ...; and the corpus ladder recovered with no scan - F = 7, 11, 18, 25, 34, 43, 58, 88 at machines 11..37 and F_2 = 11, 16, 25, 31, 39, 55, 68 at machines 11..31".
2. R61 the dictionary equals the scan (1156-1183): "At machine 23 the scan-free D_4 is SET-EQUAL to Mechanic's full-period scan census `gap_tuples_23_4.csv` - 15,696 tuples, identical"; "the scan-free level-2 dictionary is SET-EQUAL BOTH WAYS to the REPAIRED full-period lag-1 pair census - 221 pairs at m19, 429 at m23". (The m31 counts 1,254 / 15,020 in the table are corrected to 1,253 / 15,019 at 1681-1683.)
3. R62 CEGAR on the CRT oracle (1185-1206): "181/181 agree", "90/90 agree", "955/955 agree"; "31->37 CERTIFIED with no scan and no dump anywhere in the loop" (3,399 queries).
4. R62b (1208-1221): "37 -> 41: NOT CERTIFIED"; "Two refinement iterations took it 258 -> 235 in 94 queries and 132 s, and it was cancelled there." Status: cancelled run (certified later, R71).
5. R63 the A_4 engine (1223-1245): A_4 over scan-free D_3/D_4 gives 34 / 43 / 58 at machines 19 / 23 / 29, "EXACT" against the corpus. Provenance stated: m19, m23 post-fix; m29 "from the pre-fix run".
6. R64 covering form and three instruments (1247-1272): capacity "kills 5 of 15 over-budget pairs at m23 and 0 of 3 / 78 / 231 / 1,128 / 1,176 at m19 / m29 / m31 / m37 / m41"; first moment: "model increment F_2-F = 5,6,9,11,12,14,16,18,19 against q' = 13..43 ..., true increment 4,5,7,6,5,12,10,2,12"; asymptotics "model increment ~ log(F)/log(1/(1-rho)) = O(log^3 y) against a budget q' ~ y" — status "closed form, model only".
7. R65 mirror parity verified scan-free (1274-1290): "confirms it at six machines: the odd-count value is unique and equals g = 3, 3, 5, 5, 5, 7 at m11..29"; "(F,F) has count ZERO at all six machines"; "max g with (g,g) realised = 5, 7, 8, 8, 15, 20".
8. R66 the cost curve (1292-1307): table of refutations / times at m19..m37; "Single-gap refutation cost grows roughly x15 per added gear". Status: measured.
9. R67 the residue (1309-1337): "every INSTANCE of the two-gap statement is a finite covering refutation the chain generates itself; the STATEMENT - one bound valid at every y - is not".
10. R68 attainment theorem (1430-1503): "ATTAINMENT THEOREM. If consecutive openings x_0 < ... < x_J of M have a legal middle-gap word then x_J - x_0 <= F(M+q')." with a written PROOF (1447-1453); "max_J Q*_J = F(M+q')"; "COMPUTED INDEPENDENTLY at eight steps ... all assertions green", table rows 11->13 .. 37->41 all "EXACT"; "NEW DATUM: F(41) = 91 is attained at the window (21,14,41,15)"; theorem-implied "F(47) = 118 and ... F(53) = 145"; "equality holds 7 of 7 - as the theorem requires, at every step, for ever." Status: theorem (proof in text), verified at eight steps, 0 exceptions.
11. R69 query count (1505-1547): (a) "A PROVED CAP, machine-free ... queries <= T_4(F, q') + T_2(F, q') <= F^4 + F^2"; measured usage "0.25-1.45% of it"; (b) oracle-independence "exact and was checked rather than assumed ... DIGIT FOR DIGIT"; ladder "0, 6, 18, 181, 90, 955, 3,399, 2,879".
12. R70 irredundant certificate (1549-1572): sizes 0, 2, 11, 76, 58, 712, 2,189, 2,077 at the eight steps. Status: computed; "an upper bound on the true minimum".
13. R71 the eighth rung (1574-1604): "CERTIFIED: bound 129 <= budget 129, 12,695 queries"; "12,587 of 12,587 deletions re-proved unrealised by CRT. CONTRADICTIONS with the census: 0. UNDECIDED: 0."; "A_4 over the same census returns F(41) = 91 EXACTLY".
14. R72 the ninth rung attempt (1606-1649): "STALLS at bound 222 against budget 134"; "F_2(41) = 103 EXACT, scan-free and non-circular, witness (75,28); refutations at sums 115, 113, 110, 108, 107, 106, 105, 104 (36 pairs, 0 undecided)"; "F(M+q') - F_2(M) is 3 at 29->31, 1 at 37->41 and 0 at 41->43".
15. R73 m37 size-floor spectrum (1651-1678): "Q_2 = 88 ... Q_3 = 90 ... Q_4 = 97 ... Q_5 = 103 ... Q_6 = 110 ... Q_2..Q_6 are EXACT"; "Q_7 IS NOT DELIVERED ... the sound layer bound Q_7 <= 174."
16. The increment-law candidate (1747-1752): "the differences are 0, 2, 0, 3, 4, 3, 20, 1, 0 against 4, 6, 6, 8, 10, 10, 12, 14, 14 at 11->13 .. 41->43, so it holds 8 of 9 and fails exactly at the padded step by +8." Status: measured; reading "labelled HYPOTHESIS".

### c. UNEXPLAINED REGULARITIES

1. Query spans run past 2F (1203-1206): "median 45 / 57 / 84, max 90 / 105 / 127 against 2F = 50 / 68 / 86; at 31->37 median 62, max 167 against 2F = 116".
2. Capacity kills only the symmetric pairs (1256-1260): "worst-case cap/need climbs 1.33, 0.98, 1.04, 1.11, 1.15, 1.20. It kills only pairs with BOTH gaps near F, never the asymmetric ones."
3. Independence gets layer 0 right (1261-1266): "the model gets the two-gap law RIGHT at every machine ... (ratio a flat 0.35-0.48), true increment ... (ratio 0.05-0.39) ... INDEPENDENCE DOES NOT SATURATE."
4. The odd-count equal pair (1278-1280): "the odd-count value is unique and equals g = 3, 3, 5, 5, 5, 7 at m11..29 (counts 1, 13, 649, 10,965, 219,553, 1,739,485), always strictly below F."
5. (F,F) never adjacent (1281-1282): "(F,F) has count ZERO at all six machines - the F_2 = 2F endpoint that the histogram and corridor bounds both point at is NOT ATTAINABLE".
6. Equal-pair slack grows; F_2 maximisers are asymmetric (1283-1287): "slack 10, 14, 21, 32, 33, 34, GROWING ... (F_2's maximisers are asymmetric: (20,35) at m29, (5,34) at m23, (2,88) at m37)."
7. Refutation cost per gear (1303-1304): "Single-gap refutation cost grows roughly x15 per added gear".
8. Order 4 / order 5 suffices (1319-1321): "the plain system needs m = 4 and the survivor system m = 5 at every step measured, but that is a measurement, not a theorem."
9. Non-monotone certificate cost (1406-1408; 1545-1547; 1567-1571): "The measured 181, 90, 955, 3,399 is not monotone in y and the 23->29 dip is unexplained."; "now non-monotone TWICE"; "THE DIP SURVIVES MINIMISATION ... the certificate cost tracks the added gear's arithmetic, exactly as A_kill, A_relax and litcap do (R45)" — no mechanism beyond that sentence.
10. Usage against the cap (1530-1534): "the measured usage is 0.25-1.45% of it - a 5.8x band, the TIGHTEST correlate of the eight tried ... T_4 ~ 0.02 F^4 at the four largest machines".
11. Attaining depth (1476-1480): "J* = k_win + 1 at every step, and the attaining windows are the project's own extremal objects re-derived".
12. Deletion-ladder slack runs out (1647-1649): "F(M+q') - F_2(M) is 3 at 29->31, 1 at 37->41 and 0 at 41->43 - the deletion ladder's slack is exhausted exactly where the budget slack is growing."
13. Size-floor layer bounds never terminate (1673-1676): "the floor-14 A_4 layer bounds keep growing (90, 97, 103, 127, 146, 174, ... , 380 at layer 16)".
14. Increment law 8 of 9 (1749-1752): holds everywhere but the padded step, "fails exactly at the padded step by +8".

### d. OWNER'S WORDS

No text attributed to the owner. Instruction-like text as the document labels it:

1. Round-25 "Brief" (1124-1127), author not stated: "(a) answer the 90-955 CEGAR realisability queries per step by CRT arithmetic instead of a dumped realised-tuple set; (b) chain the steps so each consumes only the previous machine's word; (c) report exactly where the chain first needs a fact it cannot generate." Followed through: (a) R60-R62, "31->37 CERTIFIED with no scan and no dump anywhere in the loop" (1197-1198); (b) R63 "the ladder is self-propelling and consumes only the gear list" (1233-1234), and (1363-1366) "The brief's chain shape ... is superseded by its own success: once the dictionary is scan-free, the two-gap integer does not have to DESCEND from the step below"; (c) R67 "The chain does NOT break on an arithmetic fact" (1309-1310) and names order, query count, decision cost.
2. A rule cited without source (1412-1413): "NOT ATTEMPTED THIS ROUND - it is derivation-grade and the escalation valve applies." What happened: the first-moment transfer is not attempted in rounds 25, 26 or 27 (1743-1744; 2106-2107).
3. Round-26 "Brief" (1424-1426), author not stated: "(a) prove or refute Mechanic's Q* conjecture at the scannable steps; (b) bound the CEGAR query count as a function of y (R67 item ii); (c) extend the chain 37->41 with the oracle-cost fix." Followed through: (a) R68 "MECHANIC'S Q* CONJECTURE IS A THEOREM" (1430); (b) R69 gives the cap F^4 + F^2 and says (1536-1537) "so it was the wrong object to ask for a law about"; (c) R71 "37 -> 41 CERTIFIED, SCAN-FREE".
4. Routed in "by the manager" (1747-1755): "THE INCREMENT-LAW CANDIDATE routed in by the manager - F(M+q') - F_2(M) <= min(2u', q'-2u') = 2u' at every LITERAL step, failing at the padded 31->37". Followed through: "reproduced from R68's witness table ... holds 8 of 9"; carried into rounds 27-31 (R76 "ELEVEN of the twelve", 1902; R83 three failing rows, 2220; R101/C6 the F_3-wall event, 3096).

### e. CLOSINGS

1. Capacity as supplier of the two-gap law (1256-1260): "0 of 3 / 78 / 231 / 1,128 / 1,176 at m19 / m29 / m31 / m37 / m41 ... NOT a supplier - but NOT vacuous either". Class (i).
2. The chain's uniform statement (1328-1337): "what is missing is not a sharper inequality but an unconditional TRANSFER of that first moment - a large-deviation bound on the machine's own covering system - which no rearrangement invariant (X35) and no congruence potential (X32) can perform. That is Wall V with its scale named." Class (iii) (the document's label "Wall V") resting on two (ii) items (X32, X35).
3. The first-moment transfer set aside (1409-1413): "NOT ATTEMPTED THIS ROUND - it is derivation-grade and the escalation valve applies." Not (i)-(iv); the stated reason is procedural.
4. R59's span claim (1357-1362): "The arity claim holds; the span claim was wrong by a factor of 2-3." Class (i) ("MEASURED: max query span 90, 105, 127").
5. The brief's descent shape (1363-1368): "superseded by its own success ... R56/R59's descent remains the right structure for a UNIFORM argument, where no computation is available; it is no longer needed for a computed rung."
6. Prediction P7 of round 25, an engineering wall from state-space size (1398-1400): "REFUTED as stated: MF_4 at m41 is 1,723,138 states / 2,424,036 edges and builds in 15 s. The wall at m41 is the ORACLE". Class (i).
7. Looseness in the word-legal criterion (1489-1495): "because Q*_max EQUALS F(M+q'), 'the word-legal criterion certifies (D)' is NOT a weaker statement than '(D) holds' - it is the same statement in another representation ... no proof can come from exploiting looseness in the criterion, because there is none." Class (ii) (attainment theorem).
8. R39's "slack 2 at 23->29" (1496-1500): "The slack was an artifact; equality holds 7 of 7". Class (i) ("max_J Q*_J(23; legal for 29) = 43 = F(29), attained at J = 3 by the window (10,10,23)").
9. A law for the query count (1536-1539; 1690-1695): "THE QUERY COUNT IS A PROPERTY OF THE STRATEGY, NOT OF THE STEP ... At 37->41 THE SAME RUNG costs 2,879 queries (topk = 1 ...), 12,695 (topk = 256 ...) or 5,771"; "I asked for a law about a quantity that has no reason to have one." Class (i).
10. R67's "bounded by nothing proven" (1530-1531; 1690-1692): "superseded: the count IS bounded, by a machine-free function of the step's own parameters". Class (ii).
11. The transfer superset alone as ninth-rung oracle (1612-1614): "Run alone it STALLS at bound 222 against budget 134 after 2,452 queries ... HONEST NEGATIVE, gated by the run." Class (i).
12. The 41->43 hybrid runs (1619-1632; 1696-1699): "MIS-SIZED AND WAS CANCELLED, not completed"; second attempt "KILLED BY A MEMORY EVENT"; third "CANCELLED AT ROUND CLOSE". Not (i)-(iv); reason given is cost and round close. (Rung certified later by another route, R84.)
13. The first 37->41 run (1215-1221; 1369-1372; 1389-1391): "cancelled on cost at bound 235 against budget 129". Not (i)-(iv); certified in the next round (R71).
14. The deletion ladder (1647-1649): "It also SHARPENS X36 ... the deletion ladder's slack is exhausted exactly where the budget slack is growing." Class (i).
15. The lane's own R61 table at m31 (1681-1689): "MY OWN R61 TABLE IS WRONG AT MACHINE 31 ... The correct values are 1,253 and 15,019". Class (i) (phantom tuples (1,1), (1,1,1) refuted by the fixed decider and absent from the census).
16. The decide_cover empty-interior bug (1340-1351): "the all-ones tuples (1,1), (1,1,1), (1,1,1,1) were wrongly called realised. Found because the scan-free D_4(23) had 15,697 tuples against Mechanic's 15,696". A correction, class (i).
17. The size-floor family as a depth-capped object (1672-1678): "unlike the WORD-LEGAL family, the size-floor family does NOT terminate in the abstraction ... so no depth cap comes free and every depth needs its own exact computation." Class (i).

### f. LOOSE ENDS

1. The first-moment transfer (1409-1413; 1743-1746): "The construct that would close (D) is a second-moment or large-deviation bound on the covering system making that margin unconditional." Repeated as open at 2106-2107; never attempted in this document.
2. Scan-free D_4 at machine 31 (1168-1169): "its level 4 was deliberately deferred (a ~2 h job) when the box went to 947 MB free." No later report of it.
3. The post-fix m29 A_4 rerun (1243-1245): "was still in its level-4 dictionary build ... when the round closed; it is a redundant confirmation, not a missing gate." No later report.
4. Formalist handoff (1414-1417; 1571-1572): "The 19->23 rung is 181 such refutations plus a 33,038-state closure - a kernel-checkable object with no scan behind it"; "FOR FORMALIST: the eighth rung is 2,077 finite CRT refutations plus one closure." This document does not report either being checked in the kernel.
5. Round-26 prediction P4 (1709-1711): "Q*_max(43;47) = 118 and Q*_max(47;53) = 145 - NOT CHECKABLE IN THIS LANE (it needs Mechanic's j5_multi at those steps); ... stands as a falsifiable ask for their lane."
6. Round-26 prediction P10, second half (1727-1728): "The D_1 pre-filter half was NOT TESTED (the dictionary oracle subsumes it)."
7. Q_7(37; 14) (1666-1671): "Q_7 IS NOT DELIVERED ... the follow-up probe (does machine 37 realise a run of FIVE consecutive gaps all >= 14? ...) was still enumerating level 5 at round close and was stopped."
8. Lateral's lever beyond the six machines (1288-1290): "Lateral's lever ('cap the count of adjacent (F,F) at one and parity gives zero') is therefore live and, at these machines, already discharged by direct count; `crt_dict.count_solutions` supplies the capped count at any machine." Not used again.
9. The 23->29 dip (1406-1408): "the 23->29 dip is unexplained." Still without mechanism after R70 (1567-1571).

### g. CONSTRUCTION ARGUMENTS (and where each stopped)

1. Slot as phase vector (1130-1137): "by CRT a slot IS a phase vector (a_q). So ... (v_1..v_m) occurs as m consecutive gaps ... iff the system ... is feasible. The period never appears". Stopped at cost (1142-1144; 1303-1304): "without it machine 31 one-gap refutations exceeded 2e6 nodes"; "m41 > 250 s undecided at a 6e7-node budget".
2. Dictionary by overlap (1157-1159): "every contiguous sub-tuple of a realised tuple is realised, so F_j(M) = max span in D_j and D_3/D_4 are exactly what A_4 needs".
3. Soundness of the loop (1199-1201): "Every deletion is licensed by an exhaustive refutation and an UNDECIDED query deletes nothing, so the running value is an upper bound on F(M+q') at every stage."
4. Why pairs are dear (1216-1219; 1304-1306): "THE COST IS ENTIRELY ARITY 2 ... because a pair leaves only three open points and therefore much larger gear domains"; "more open points means tighter gear domains".
5. Self-propelling ladder (1232-1234): "the exact F needed to size the NEXT rung is an OUTPUT of this one: the ladder is self-propelling and consumes only the gear list."
6. The model's two-gap law (1267-1272): "solving E_1 = E_2 = 1 gives model increment ~ log(F)/log(1/(1-rho)) = O(log^3 y) against a budget q' ~ y ... In the model the two-gap statement gets easier without bound". Stopped at (1332-1337): "what is missing is ... an unconditional TRANSFER of that first moment".
7. The chain as a finite computation (1309-1316): "Every rung M -> M+q' is a finite, decidable computation whose only input is the list of primes up to y ... There is no step at which the chain must reach outside itself for an integer." Stopped at (1328-1332): "the STATEMENT - one bound valid at every y - is not, because the chain has no y-uniform control of its own order, query count or refutation cost."
8. Attainment (1447-1453): "Legality is exactly the existence of a tooth assignment t_1..t_{J-1} with x_{i+1} - x_i = (t_{i+1} - t_i)c (mod q') ... the joint period is P(M) q' with gcd(P(M), q') = 1, so some translate x + jP(M) with jP(M) = r (mod q') is a window of M with the same gaps in which q' blocks EVERY interior. No opening of M+q' is then strictly inside, so the containing gap of M+q' is at least the span". Stopped at (1489-1495): the criterion equals (D); "no proof can come from exploiting looseness in the criterion".
9. Closing the depth quantifier (1458-1463): "every real legal window maps to an A_4 walk of the same weight (R49 soundness), so the A_4 closure bounds max_J Q*_J over ALL J at once, and A_4's layer vector terminates, which rigorously caps the depth."
10. Query cap (1508-1511): "The loop only ever asks whether a value 4-tuple carried by a live MF_4 EDGE is realised, or whether the (flank, base) pair of a live MF_4 STATE is; every answer is memoised, so no tuple is asked twice. Hence FOR ANY STRATEGY WHATEVER queries <= T_4 + T_2".
11. Minimising the certificate (1552-1555): "restoring can only RAISE a max-plus closure, so the test is exact; the result is irredundant, hence an upper bound on the true minimum".
12. Pair projection (1580-1581): "Its induced level-2 projection is the exact realised-PAIR set (every consecutive pair sits inside some 4-window)".
13. Superset soundness (1608-1611): "the loop only ever ACTS on a NO, and 't is absent from a superset of the realised set' implies 't is unrealised'." Stopped at (1612-1614): "STALLS at bound 222 ... the transfer dictionary is too inflated at arity 4 to finish the job."
14. Size floor does not terminate (1672-1678): "the size-floor family does NOT terminate in the abstraction ... so no depth cap comes free and every depth needs its own exact computation."
15. Determinism (1381-1384): "the counts are IDENTICAL, not merely close (the loop is deterministic and the oracle agrees, so it must be - which I should have predicted)."
16. Reading of the increment law (1752-1754): "2u' is the smallest positive legal letter, so the candidate says 'one more link buys at most one small letter over the old two-gap maximum, unless the link is padded (worth a full q')'." Stopped at its own label: "READING, labelled HYPOTHESIS".

## Stretch 3 — lines 1760-2458 (Constructor round 27 "THE ORDER IS BOUNDED (AND IT IS THE WRONG ORDER), AND THE INCREMENT LAW AT THE DEEP STEPS", round 28 "THE PER-J FAMILY IS FINITE, AND IT CERTIFIES THE NINTH RUNG")

### a. OBJECTS

1. Phase saturation and PS-order (1790-1801): "a word with prefix-sum offsets X occurs nowhere if for some gear g of M no translate of X fits inside E_g = Z_g minus {+-6^{-1}} - which uses only the EXPOSED half of the realisability CSP"; classes sorted by "PS-order 2 ... 3 ... 4 ... 5".
2. N(M) (1843-1844): "N(M) = smallest m at which A_m is acyclic; then max(2, A_relax) <= N <= A_res."
3. CORRCAP (1861-1863): "CORRCAP(q', F) = longest T3-legal word, values <= F, staying in E mod 35 ... (30 states = corridor residue x tooth; INFINITE means the graph has a cycle)".
4. s_min (1888-1889): "s_min(q') = min(2u', q'-2u') = 2u' (a = 2u' is always the smaller letter, since a ~ q'/3 and b ~ 2q'/3)."
5. The triple inequality, literal and padded middles (1906-1912): "for every adjacent gap triple (g_L, w, g_R) of M with LEGAL middle, g_L + w + g_R <= F_2(M) + s_min(q')"; "the LITERAL middles (w = +-s mod q') and the PADDED middles (w = 0 mod q') separated".
6. Delta_3 (1951-1952): "Delta_3 = max over legal triples of (span - F_2) - the quantity the law must cap".
7. Phase saturation as an oracle tier (1977-1981): "superset ABSENT -> NO (free); else phase saturation -> NO (free, exact, and it comes from no scan); else CRT."
8. The descending superset sweep (2031-2036): "sweep Mechanic's m41 transfer SUPERSET downward by span ..., halve by Lateral's reversal theorem, apply phase saturation as a free prefilter, and decide the survivors with `crt_dict.decide_cover`."
9. Word-legal J-window and its numbers (2140-2146): "J consecutive gaps (g_L, w_1..w_{J-2}, g_R) whose J-2 middles are each 0 or +-2c mod q' (T2) with the nonzero classes strictly alternating, padded middles transparent (T3); Q*_J = max span, Delta_J = Q*_J - F_2(M), Phi_J = max flank sum."
10. J_max (2148-2165): the largest J with a non-empty cell; table column "J_max A_kill+1".
11. The per-word inequality (L_w) (2198-2202): "(L_w) Phi(w) <= F_2(M) + s_min(q') - span(w), Phi(w) = max flank sum over occurrences of w."
12. The spectrum-plus-depth certificate (2225-2237): "No word list, no flank envelope, no CEGAR loop, no oracle - the OLD machine's spectrum plus ONE emptiness certificate."
13. The cover-half order vehicle and L(M) (2255-2263): "enumerate every T3-legal word of length m over the legal letters <= F(M) ..., prune by the spectrum, refute by phase saturation then decide_cover, build the de Bruijn graph on realised legal m-tuples and look for a cycle"; "L(M) ... (longest realised legal word)".
14. The legal alphabet (2284-2285): "Lambda(M) = {v <= F : v = 0 or +-2c mod q', v a realised gap}".
15. The U13 counterfactual / the manager's violator (2116-2118; 2296-2297): "a tooth-counterfactual VIOLATES (D)"; "Their (D)-violating counterfactual is the J = 5 window whose central middle IS the old record gap."
16. The palindrome route (2118; 2310-2327): "the palindrome route it opens"; tested as "the maximising word is ... SELF-REVERSE".
17. Middle-sum minimum (2177-2181): "with k = floor((J-2)/2) the middle sum is >= k q' (J even) or >= k q' + a (J odd)"; written "m_min(J)".

### b. EXACT LAWS (with stated status)

No kernel name in this stretch.

1. R74 uniform order theorem (1784-1807): "THEOREM. For every machine M = {5..y} with y >= 7 and q' = nextprime(y), A_relax(M) <= 5, and A_relax(M) <= 4 unless q' = 37, 53, 83, 127, 157 or 173 (mod 210)." "PROOF, and the whole of it is arithmetic" (enumeration of "all 48 invertible classes": 24 / 16 / 2 / 6 at PS-order 2 / 3 / 4 / 5). Further checks: "Adding gears 11 and 13 ... 60 of 60 and 720 of 720 refinements of the six classes stay at order 5"; "a direct sweep of every prime q' < 20000 with all gears of M up to 100 reproduces the same distribution". Doc: docs/novel/uniform-order-bound.md.
2. The six classes are the litcap-6 classes (1809-1816): "THE SIX CLASSES ARE EXACTLY R20's LITCAP-6 CLASSES ... phase saturation at {5,7} and the literal cap are the same arithmetic seen from two sides."
3. A_relax recomputed (1824-1836): "A_relax recomputed EXACTLY at nine machines from full-period data ... 1 2 2 3 2 3 4 2 2"; the old m37 entry "was an ASSUMPTION".
4. R75 the order the chain needs (1838-1877): "max(2, A_relax) <= N <= A_res"; N = 2,2,2,3,2,3,4,3 at m11..m37 "Measured exactly"; "N(M) <= 1 + (longest realisable T3-legal word)"; CORRCAP = 4, 2, 3, 5, 25, 25, 11, 5, INFINITE at 19->23 .. 53->59, "and INFINITE at every larger ratio tested (F/q' = 3.3, 4.5, 7.0, 13.7)".
5. R76 increment law at the deep steps (1886-1903): "HOLDS, 3 OF 3"; "F_2 IS NON-DECREASING IN THE MACHINE"; "the increment law now holds at ELEVEN of the twelve steps the project can test, failing only at the padded 31->37, by +8." Status: measured, 1 exception.
6. R77 triple inequality (1905-1941): "THE LITERAL TRIPLE INEQUALITY HOLDS AT ALL EIGHT STEPS, the padded 31->37 INCLUDED (70 <= 80, slack +10)"; padded max 85 against rhs 80 at 31->37 ("-5"); per depth "Q*_J - F_2 <= s_min holds at 7 of the 8 steps, failing at 31->37 at BOTH J = 3 (+5) and J = 4 (+8)". Status: "Computed exactly"; literal 0 exceptions of 8, with padded middles 1 exception.
7. R78 free reduction (1943-1970): "WITH NO HYPOTHESIS AT ALL g_L + w + g_R <= F_2(M) + min(g_L, g_R)"; measured "Delta_3 is BOUNDED BY A CONSTANT (max 4 over all eight steps, no trend)"; "The free bound already discharges 6 of the 8 steps outright."
8. R79 ninth rung, oracle information (1972-1998): "0 false kills on all 291,675 realised m37 4-tuples"; "phase saturation answers 0 of the 27,197 superset-YES queries the 41->43 loop actually asks"; "THE STALL IS AT 222 UNDER THREE SETTINGS".
9. R80 triple inequality at the ninth step (2030-2062): gate "MAX = 90 with witness (28,14,48)" at m37; at m41 "LITERAL middles: every candidate of span 144 down to 108 REFUTED (37 span levels, 0 realised, 0 undecided) => max <= 107; PADDED middles: every candidate of span 130 down to 117 REFUTED ... => max <= 116"; "Q*_3(41; legal for 43) <= 116 < 117 - THE TRIPLE INEQUALITY IS CERTIFIED AT 41 -> 43"; "'= 107' is not claimed".
10. R81 the per-J family (2140-2173): table of Delta_3..Delta_6 at m11..m41; "J_max(M) = A_kill(M) + 1 AT ALL EIGHT CENSUSED MACHINES" (measured here; made a theorem at 2489-2490); "every literal cell is in [-3, +4]"; "Delta_5 = 0 exactly, at both machines where J = 5 is non-empty"; "A_kill(41) = 3 EXACTLY (new) ... Project item O7 closed, without F_3(41)."
11. R82 Theorem A (2177-2183): "THEOREM A (from T1-T3). In a literal J-window the middles alternate class, so with k = floor((J-2)/2) the middle sum is >= k q' (J even) or >= k q' + a (J odd)." Doc: docs/novel/per-j-window-analogues.md.
12. R82 Theorem B (2184-2188): "THEOREM B (from T3 and a != b). For J EVEN a literal word-legal J-window is NEVER a palindrome ... For J ODD the class word is forced palindromic".
13. R82 Proposition C (2189-2192): "The realised legal J-windows are closed under reversal (Lateral's mirror theorem; T2 pointwise, T3 reversal-invariant) and span is reversal-invariant, so the maximising WORD SET is reversal-closed".
14. R82 Theorem D (2193-2195): "THEOREM D (peel bound, hypothesis-free). Deleting either flank leaves a legal (J-1)-window, so Q*_J <= Q*_{J-1} + min(g_L,g_R) at the argmax".
15. R83 one inequality per legal word (2197-2223): "36 ROWS FOR THE WHOLE CORPUS, 3 OF THEM FAILING"; "THREE ROWS FAIL, all at m31, all containing the padded letter 37: w = (37), (12,37) and its reverse (37,12)"; "Phi(w) = Phi(reverse w) exactly at every reversal pair."
16. R84 spectrum-plus-depth certificate (2225-2252): "THEOREM. F(M+q') <= max_{2 <= J <= J_max} F_J(M)"; "(D) AT 41 -> 43 IS CERTIFIED, MARGIN +16 - THE NINTH RUNG"; "it certifies 8 of the 9 steps whose spectrum is complete and FAILS at 29 -> 31"; "F_5(29) = 85 EXACT is new". Doc: docs/novel/spectrum-depth-certificate.md. (Qualified in round 29, 2607-2612, 2805-2810.)
17. R85 cover-half order (2254-2279): N(M) = 2,2,2,3,2,3,4,3 | 3 at m11..m37 | m41; L(M) = 1,1,1,2,1,3,3,2 | 2; "N(M) <= 4 at every machine reached, m41 included; the bound N <= L+1 is tight at 5 of 9."
18. R86 the legal alphabet; M1 refuted (2281-2308): "M1 FAILS at m31 (49 = a+q'), m37 (55 = a+q', 68 = b+q') and m41 (57, 72 and 86 = 2q')"; "Over the twelve corpus steps that happens at EXACTLY ONE: m13, where F(13) = 11 = b".
19. R87 palindromes by depth (2310-2327): "J = 3 (11 cells) maximiser is a reversal PAIR - never a palindrome; J = 4 ( 4 cells) ... never a palindrome ...; J = 5 ( 2 cells) maximiser is UNIQUE and SELF-REVERSE - A PALINDROME both times: (7,10,21,10,7) at m29 and (3,25,12,25,3) at m31, each with Delta_5 = 0 exactly".
20. R88 derivation limit (2329-2340): "THE FREE REDUCTION IS SHORT BY EXACTLY F_2 - a AT J = 4".
21. Round-28 close-out values (2431-2440; 2446-2447): "`Q*_4(41) <= 100` EXACT-DECIDED (678 candidates ..., 0 undecided ...) - so Delta_4(41) <= -3"; "`Q*_3(41) <= 116` INDEPENDENTLY REPRODUCED"; CEGAR free tier "STALLED at 135 against budget 134".

### c. UNEXPLAINED REGULARITIES

1. Higher gears add nothing to the order cap (1803-1805): "Adding gears 11 and 13 (moduli 2310, 30030) refutes NOTHING further: 60 of 60 and 720 of 720 refinements of the six classes stay at order 5."
2. Increment law, 11 of 12 (1901-1903): "holds at ELEVEN of the twelve steps the project can test, failing only at the padded 31->37, by +8."
3. Literal triple slack (1924-1925; 1934): "THE SLACK SEQUENCE +7, +4, +6, +6, +6, +7, +10, +14 is bounded and GROWING at the last two steps".
4. Every failing cell holds the padded letter (1940-1941): "failing at 31->37 at BOTH J = 3 (+5) and J = 4 (+8). Every failing cell contains the padded letter 37."
5. Delta_3 a constant (1964-1967): "Delta_3 is BOUNDED BY A CONSTANT (max 4 over all eight steps, no trend) while s_min grows linearly in q'."
6. The padded half is the tight one at 41->43 (2052-2055): "The padded half is the tight one (+1 against the literal half's +10) - the same asymmetry that makes 31->37 the single failing step in the whole family".
7. At depth 3 the relaxation costs nothing (2084-2086): "every maximiser in the table is a realised triple of the exact census. At depth 3 the relaxation costs nothing."
8. Delta_J small in both M and J (2166-2170): "every literal cell is in [-3, +4] while s_min grows linearly. The excess over F_2 does not grow with depth, it SHRINKS - Delta_5 = 0 exactly, at both machines where J = 5 is non-empty."
9. (L_w): 33 of 36 rows hold; the three failures share one machine and one letter (2220-2222).
10. N small (2276-2277): "N(M) <= 4 at every machine reached, m41 included; the bound N <= L+1 is tight at 5 of 9."
11. Maximiser uniqueness and J = 5 palindromes (2311-2319): "At every measured cell the maximising word is unique up to reversal"; at J = 5 "A PALINDROME both times ... each with Delta_5 = 0 exactly".
12. F(M) never 0 mod q' (2398): "P10 F(M) never 0 mod q' - CONFIRMED 12/12". (The companion fact, F(M) mod q' in {a,b} at exactly one of twelve steps, is called "exactly typical" against an expected 1.29, 2301-2303.)
13. Flank envelope plus middle sum nearly constant in J (2386-2387): "P5 Phi_J + m(J) non-increasing in J - REFUTED (m19: 33 -> 34; m31: 68 -> 71). The true shape is 'nearly constant', not monotone."
14. Legal alphabet growth and the hole at 82 (2292-2295): "the alphabet grows 1,2,2,3,3,3,4,5,6. At m37 the value 82 = 2q' is a HOLE, which is why the padded half of M1 survives one machine longer than the literal half."
15. Cost asymmetry (2059-2062; 2371-2376): "The cost of an m41 arity-3 CRT refutation is NOT uniform in span ... a heavy tail"; "shallow queries dear, deep queries cheap - is the opposite of the intuition the project carried for five rounds" (reason given only as "few open points, large gear domains").

### d. OWNER'S WORDS

No text attributed to the owner. Instruction-like text as the document labels it:

1. Round-27 "Brief" (1762-1768), author not stated: "(a) the uniform-order question (R67 item i) - prove A_relax(M) <= 4 for all M or exhibit the first failure, using Mechanic's phase-saturation ceilings as an arithmetic function the way R20 handled litcap; (b) the increment law tested at 41->43, 43->47, 47->53, plus (routed in mid-round by the manager) their depth-3 reduction, THE TRIPLE INEQUALITY, at 29->31, 31->37, 37->41 and deeper if the tooling reaches; (c) the ninth rung 41->43 if an exact m41 census lands from Mechanic." Followed through: (a) R74 proves <= 5 (not 4) and R75 adds "A_relax IS NOT THE ORDER THE CHAIN NEEDS" (1838-1839) with the cap method failing first at "53 -> 59" (1877); (b) R76 "HOLDS, 3 OF 3", R77 literal holds at all eight, R80 certifies 41->43; (c) (1973-1975) "No exact m41 4-tuple census appeared on disk this round, so brief item (c)'s precondition never arrived" - rung nine "STILL NOT CERTIFIED".
2. "The manager's hypothesis" (1887-1889): "F(M+q') - F_2(M) <= s_min(q') = min(2u', q'-2u') = 2u'". What happened: holds at 11 of 12 steps (1901-1903).
3. "THE MANAGER'S TRIPLE INEQUALITY" (1905-1912; 1925-1927; 1931-1933): "Their reduced form: for every adjacent gap triple (g_L, w, g_R) of M with LEGAL middle, g_L + w + g_R <= F_2(M) + s_min(q')." What happened: "The failure at 31->37 is carried entirely by the padded middle 37, exactly as the manager's reading of the increment law says it should be"; "my literal column reproduces the manager's independently implemented probe digit for digit at the five steps they ran - 8, 18, 25, 33, 43."
4. "PER-DEPTH (the generalisation the manager asked about)" (1938-1941). What happened: "Q*_J - F_2 <= s_min holds at 7 of the 8 steps, failing at 31->37 at BOTH J = 3 (+5) and J = 4 (+8)."
5. A quoted fragment of the manager's message (2014-2017): "I predicted the wrong half of a distinction the manager's own message had already drawn ('w = +-s (mod q')'). I should have read the quantifier before predicting against it."
6. Round-28 "Brief" (2113-2115), author not stated: "(a) the per-J triple analogues for J = 4, 5, 6 - formulate, measure exactly, find the sharp form, attempt the derivation; (b) the cover-half order N(M) via the pruned-IE counter; (c) rung nine with Mechanic's round-27 oracle." Followed through: (a) R81-R83 and R88 ("the provable content is Theorems A-D above. What they do NOT give is J >= 4", 2330-2331); (b) R85 ("That is the mechanism the brief asked to be named", 2273; "NOT SETTLED: whether N is bounded in general", 2277-2278); (c) CEGAR "STALLED at 135 against budget 134" (2447), rung "certified by the per-J route" (2448).
7. Routed in by "the manager" mid-round 28 (2116-2119): "the U13 counterfactual negative (a tooth-counterfactual VIOLATES (D), so no derivation from the current structural theorem set can be valid) and the palindrome route it opens". Followed through: R86 tests the violator ("Over the twelve corpus steps that happens at EXACTLY ONE: m13 ... the J = 5 layer is CERTIFIED EMPTY", 2298-2300); R87 "the exchange step the manager asked for is TRUE exactly at the deep odd layer ... and FALSE at J = 3 and J = 4. Handed back: the palindrome route is a J-ODD route" (2321-2324).

### e. CLOSINGS

1. R49's identity N = max(2, A_relax) (1851-1856; 2268-2269): "REFUTED at the eighth machine: A_relax(37) = 2 but N(37) = 3"; again "N(41) = 3 > 2 = max(2, A_relax(41)), the SECOND refutation". Class (i).
2. Capping the order by a fixed set of small gears (1858-1877): "CORRCAP ... 53->59 ... INFINITE"; "the padded letters contribute steps j*q' mod 35, and since gcd(q',35) = 1 those fill Z_35 as soon as F/q' is large enough, so the corridor stops constraining ... NO FIXED SET OF SMALL GEARS CAN EVER CAP THE ORDER AGAIN. The first step where it fails is 53 -> 59." Class (ii) with the instance quoted.
3. Verdict on the uniform-order question (1879-1884): "phase saturation alone DOES cap A_relax uniformly (at 5, not 4), and does NOT cap N ... no bounded gear set can supply that half uniformly, because larger machines make covering EASIER, not harder. That is where R67(i) actually lives, and it is not where I was looking."
4. Phase saturation as a tier of the ninth-rung oracle (1982-1990): "phase saturation answers 0 of the 27,197 superset-YES queries ... ZERO, not few." Class (i).
5. The transfer superset as ninth-rung oracle (1991-1998; 2104-2105): "222 is the transfer superset's INFORMATION LIMIT, not a search artifact and not a budget artifact"; "is not going to move." Class (i).
6. R45's A_relax(37) = 3 (1831-1836; 2001-2008): "IS WRONG (it is 2) and the defect is mine: my own `arity_ladder.py` hardcodes the m = 1 and m = 2 entries"; "gear 5 refutes (14, 27) by phase saturation, and Mechanic's exact m37 dictionary confirms it is absent." Class (i).
7. PS-order <= 4 (2009-2013; 2071-2072): "phase saturation does NOT cap A_relax at 4. It caps it at 5, and the six classes where it stops at 5 are stable under gears 11 and 13." Class (i)/(ii) (enumeration).
8. The whole triple inequality at 31->37 (1921; 1928-1930; 2081-2082): padded max "85 -5"; "REFUTED AS WRITTEN ... and CONFIRMED in the form that matters (the literal half does)". Class (i).
9. "The maximiser is a relaxed-superset object" (2084-2086): "REFUTED: every maximiser in the table is a realised triple of the exact census." Class (i).
10. M1, the padded-value law (2281-2295; 2361-2365; 2404-2406): "M1 FAILS at m31 (49 = a+q'), m37 (55 = a+q', 68 = b+q') and m41 (57, 72 and 86 = 2q'). It is a small-machine phenomenon"; "I had promoted 'measured at six steps' to 'law'". Class (i).
11. The record-gap-as-middle window as a law-level protection (2296-2308): "3 of q' residues are legal, so the expected number of hits over these twelve steps is 3*sum(1/q') = 1.29 and the observed 1 is exactly typical. This is ARITHMETIC LUCK PER STEP, not a law - it will recur". Class (iv) (closed by an expected count).
12. Derivations from the current structural theorem set (2116-2118): "a tooth-counterfactual VIOLATES (D), so no derivation from the current structural theorem set can be valid". As relayed from the manager; the counterfactual instance itself is not shown in this document. Class (i) by citation.
13. The palindrome route at J = 3 and J = 4 (2314-2316; 2321-2325): "never a palindrome, and Theorem B forbids it outright for literal windows"; "at even J the mirror lever has nothing to bite on and the route must be replaced." Class (i) for J = 3 (11 cells), (ii) for even J (Theorem B).
14. The free reduction beyond J = 3 (2331-2340): "2F_2 - q' against F_2 - b is the same 2F wall R55 proved no rearrangement-invariant fact can cross. So the J >= 4 analogues are NOT free reductions". Class (ii).
15. The spectrum-plus-depth criterion at 29->31 (2245-2248): "FAILS at 29 -> 31, where F_5(29) = 85 exceeds the budget 74 by 11 while Q*_5(29) = 55". Class (i).
16. The exact value of Q*_3(41) (2055-2059; 2438-2440): "THE EXACT MAXIMUM IS NOT DELIVERED"; "The descent below 116 was STOPPED: ~130 s per hard instance with 766 candidates left is several hours, and nothing needs the exact maximum". Not (i)-(iv); the reason given is cost.
17. "Phi_J + m(J) non-increasing in J" (2386-2387): "REFUTED (m19: 33 -> 34; m31: 68 -> 71)." Class (i).
18. "The padded alphabet is the single letter q'" (2393-2396): "REFUTED - at m41 it is {43, 86}". Class (i).
19. The cover-order vehicle beyond m41 (2371-2376; 2452-2455): "THE VEHICLE STOPS AT m43, FOR A MEASURED REASON ... 199 s for the six arity-1 words at m41 against >50 minutes for the six at m43"; "its arity-1 row there already carries one UNDECIDED word and the graph builder drops undecideds". Not (i)-(iv); cost and a soundness reason.
20. CEGAR as the route to rung nine (2350-2356; 2441-2448): unbounded run "~2.5 hours producing nothing ... Killed"; "THE NODE-CAPPED CEGAR CRT RUN DIED OF COMMIT EXHAUSTION"; free tier "STALLED at 135 against budget 134"; "the rung is certified by the per-J route, which needs neither the loop nor its oracle." Not (i)-(iv); ended on compute, superseded by R84.
21. O7 (2171-2173): "Project item O7 closed, without F_3(41)" - closed by a result (A_kill(41) = 3 exactly), not abandoned.

### f. LOOSE ENDS

1. The first-moment transfer (2106-2107): "remains the derivation-grade item and the escalation valve still applies." Not attempted in any later round of this document.
2. The exact Q*_3(41) (2058-2059; 2438-2440): "'= 107' is not claimed"; descent "STOPPED".
3. Sound handling of undecided words in cover_order.py (2366-2370): "the sound handling (treat undecided as present) is not built in and should be before the vehicle is used at m43+."
4. Whether N is bounded (2277-2279): "NOT SETTLED: whether N is bounded in general - and m43 is where this vehicle stops". Later rounds work on L(M) instead; N itself is not returned to.
5. F_5(37) and F_5(41) (2425-2427): "would extend the spectrum-plus-depth certificate's reach and are computable by the same overlap-filter-plus-CRT method that gave F_5(29) = 85 - a small, well-defined job." No later value on record in this document.
6. The exact m41 4-tuple census (1997-1998; 2103-2105): "Route (ii) - Mechanic's exact m41 census - remains the cheap route and remains their vehicle." It never arrives in this document (rung nine is closed by another route).
7. Killing self-mirror windows at J = 5 (2325-2327): "Since J = 5 is the deepest non-empty layer at every machine below m47, killing self-mirror windows would close the deepest member of the finite list outright." Not attempted later.
8. The recurrence of the record-gap-legal case (2303-2305): "it will recur, and when it does the kill must come from the cover half, which is where it came from at m13." No later step with F(M) mod q' in {0,a,b} is examined.

### g. CONSTRUCTION ARGUMENTS (and where each stopped)

1. Uniform order by phase saturation (1790-1803): "a word with prefix-sum offsets X occurs nowhere if for some gear g of M no translate of X fits inside E_g ... For the m-letter alternation X = {0, a, q', q'+a, 2q', ...}, so X mod g is determined by (a mod g, q' mod g), and 3a = q' -+ 1 with the sign fixed by q' mod 6, so everything at gears 5 and 7 is a function of q' mod 210." Completed as a theorem; stopped at (1838-1840): "A_relax IS NOT THE ORDER THE CHAIN NEEDS, AND THE ORDER THE CHAIN NEEDS CANNOT BE CAPPED THIS WAY".
2. Litcap and phase saturation are one arithmetic (1809-1815): "by CRT a translate of a point set fits inside the exposed sets of gears 5 and 7 separately iff it fits inside the corridor E mod 35 ... litcap MAXIMISES over them (it is about chain existence), the order MINIMISES (one broken window kills the cycle)."
3. Mixed padded/literal cycles (1840-1843): "A_m is nilpotent - hence bounds anything at all - only when EVERY legal cycle is broken, and padded letters (= 0 mod q') are transparent to T3, so mixed padded/literal cycles are legal too." Stopped at (1851-1855): "A_relax(37) = 2 but N(37) = 3. The extra order is bought by a PADDED cycle ... 14 -> 41 -> 27 -> 41 -> 14".
4. Corridor cap on the order (1858-1863; 1872-1877): "A cycle in A_m needs arbitrarily long runs of legal gaps, so N(M) <= 1 + (longest realisable T3-legal word). Gears 5 and 7 refute a word iff its prefix-sum walk leaves the corridor E mod 35, so CORRCAP ... is the strongest cap those gears can EVER give." Stopped at (1873-1877): "the padded letters contribute steps j*q' mod 35, and since gcd(q',35) = 1 those fill Z_35 as soon as F/q' is large enough ... The first step where it fails is 53 -> 59."
5. Where the order lives (1881-1884): "The uniform order, correctly posed, is a question about the COVER half of the realisability CSP - 'every interior point blocked' - and no bounded gear set can supply that half uniformly, because larger machines make covering EASIER, not harder."
6. F_2 monotone (1898-1900): "F_2 IS NON-DECREASING IN THE MACHINE (adding a gear deletes openings and can only merge gaps, so every adjacent pair of M is a sub-sum of an adjacent pair of M + q')".
7. Depth 2 is trivial for the law (1939): "Q*_2 = F_2(M) identically, so the law is a statement about J >= 3".
8. Free reduction (1944-1951): "For any triple of consecutive gaps, (g_L + w) and (w + g_R) are 2-gap windows of M, so both are <= F_2(M). Hence ... g_L + w + g_R <= F_2(M) + min(g_L, g_R), so the triple inequality is AUTOMATIC at any triple whose smaller flank is <= s_min". Stopped at (1950-1951): "the entire depth-3 obligation reduces to triples with both flanks above s_min" (not free at 29->31 and 37->41, table 1960, 1962).
9. Why phase saturation is silent in the loop (1984-1987): "MF_4 is built MOD 35, so every edge it carries is already corridor-admissible, and phase saturation at gears 5 and 7 IS the corridor condition (R74's CRT remark). Gears 11 and 13 fire only at |X| large, which arity-4 queries never reach."
10. Descending sweep gives the maximum (2032-2036): "a superset is a sound source of candidates, since every realised triple is in it ... Descending order means the first realised triple found IS the maximum, with every larger candidate refuted."
11. Theorem A, middle sum (2177-2183): "In a literal J-window the middles alternate class, so ... the middle sum is >= k q' (J even) or >= k q' + a (J odd). So a literal J-window's span exceeds its flank sum by an amount growing by q' every two levels, and the per-J analogue forces Phi_J <= F_2 + s_min - m_min(J) - THE FLANK ENVELOPE MUST COLLAPSE AT RATE q' PER TWO LEVELS." The collapse is what the analogue "forces" (requires); it is not derived.
12. Theorem B (2184-2188): "For J EVEN a literal word-legal J-window is NEVER a palindrome (the even-length alternating class word reverses to the other class)."
13. Proposition C (2189-2192): "span is reversal-invariant, so the maximising WORD SET is reversal-closed - if it is a single word, that word is a palindrome."
14. Theorem D, peel (2193-2195): "Deleting either flank leaves a legal (J-1)-window, so Q*_J <= Q*_{J-1} + min(g_L,g_R) at the argmax".
15. Spectrum plus depth (2228-2236): "(i) Q*_J <= F_J(M) by definition; (ii) EMPTINESS IS UPWARD CLOSED - deleting a flank of a legal J-window leaves a legal (J-1)-window, so no legal J_0-window implies none at any J >= J_0. Hence ... F(M+q') <= max_{2 <= J <= J_max} F_J(M)". Stopped at (2245-2248): "FAILS at 29 -> 31, where F_5(29) = 85 exceeds the budget 74 by 11".
16. Candidate filter for F_5 (2250-2252): "a realised 5-tuple has both 4-sub-tuples realised, so Mechanic's exact 4-tuple census gives 428 candidates of sum > 84".
17. Padded 2-cycles (2269-2276): "at order 2 the graph cycles [43] -> [29] -> [43] ... legal at order 2 because T3 only sees one nonzero class per window, illegal at order 3 where (43,29,43) shows two b's in a row ... the cycles that push N above A_relax are padded 2-cycles, and they die at order 3 because T3-transparency is not T3-legality once the window is long enough to see two literal letters." Stopped at (2277-2279): "NOT SETTLED: whether N is bounded in general".
18. When the violator can be legal (2296-2308): "For that window to be word-legal at all, F(M) mod q' must be in {0, a, b}." Stopped at (2303-2308): "This is ARITHMETIC LUCK PER STEP, not a law ... 'F(M) is not congruent to a tooth difference', a statement about 6^{-1} mod q' that no structural theorem sees."
19. The J = 4 shortfall (2331-2340): "At J = 4 with literal middles w_1 + w_2 = q', the analogue is g_L + g_R <= F_2 - b; the free reduction gives only g_L <= F_2 - w_1 and g_R <= F_2 - w_2, i.e. g_L + g_R <= 2F_2 - q'." Stopped at: "THE FREE REDUCTION IS SHORT BY EXACTLY F_2 - a AT J = 4 ... The J >= 4 obligation is therefore small but genuinely new content ... and it is the residue."

## Stretch 4 — lines 2459-3472 (Round 29, Round 30, Round 31; end of file)

### a. OBJECTS

1. Legal word and L(M) (2474-2476): "`Lambda(M)` be the legal letters and a LEGAL WORD of `M` a run of consecutive gaps all in `Lambda(M)` whose nonzero T3 classes strictly alternate; `L(M)` = length of the longest REALISED legal word."
2. Class of a middle / same tooth (2508-2511): "A middle of class 0 (padded) leaves the tooth fixed; a middle of class +-1 flips it."
3. The par-trading residual (2523-2528): "For `v = u.x` (drop the last letter) or `v = x.u` (drop the first) define eps(v) = Phi(u) - Phi(v) - x (the flank envelope's failure to pay exactly for the letter just added)".
4. Half-split (2555): "With `h_L = g_L + w_1` and `h_R = w_{J-2} + g_R` the 2F wall permits `h_L + h_R <= 2F_2`".
5. The work word-legality does (2563): "`F_J - Q*_J`".
6. The deletion-ladder cap (2599): "F_j(M) <= F(M + {the next j-1 primes})."
7. H1, H1a, H1b (2675; 2681-2683): "H1: F(M) mod q' is not in {0, a, b}, {a,b} = {+-2c mod q'}, c = 6^{-1} mod q'"; rows "H1a (!= 0)" and "H1b".
8. H3, the padded row (2697): "`H3: Phi(q') <= F_2 + s_min - q'`, at every machine where the padded letter `q'` is a realised gap".
9. The implication chain's hypotheses (2925-2936): "(H0) the attainment theorem ... and the word reduction ...; (A) |eps_J| <= c_A for every 3 <= J <= L(M) + 2 along the maximising chain; (B) L(M) <= c_B"; "(D2) the DEPTH-2 HALF: S_2(M) := F(M) + q' - F_2(M) >= c_A c_B".
10. The word-count ladder (2984-2990): "A_m = abstract T3-legal words over the alphabet ...; S_m = those surviving phase saturation at EVERY gear of M ... (the EXPOSURE half); S_m^(s) = those whose depth-s Bonferroni upper bound E_s(w) is still >= 1; D_m = realised words (the COVER half), D_m > 0 iff L >= m. EXPCAP(M) = max{m : S_m > 0}." (This A_m is a different object from section 1's A_m(mod), line 50.)
11. Residue-run form (2990-2993): "S_m counts the length-(m+1) residue-run PATTERNS (consecutive differences 0 or +-d mod q', alternating) that have a slot with all points open; D_m counts those realised as runs of CONSECUTIVE openings; L = D_{q'} - 1 is the largest m with D_m > 0."
12. Lemma C0's terms (3046-3049): "at any Phi(v)-maximising occurrence (g_kept, u, x, g_out) - kept flank on the non-extension side, outer flank on the extension side - eps(v) = d - g_out, d = Phi(u) - x - g_kept >= 0".
13. MECH-A and the association ratio (3058-3063): "Phi is an extreme value over occ(w) draws, so Phi(u) - Phi(v) ~ lambda ln(occ(u)/occ(v))"; "association r(x|u) = f(x|u)/f(x)".
14. The counted word census (3102-3108): "streams the whole cyclic period of M ... and records the single-gap histogram, the full lag-1 pair table, the full triple table, and for every run of legal letters of length <= 4 its occurrence count occ(w), its flank envelope Phi(w) with the argmax pair, and (length <= 3) the whole flank-sum distribution."
15. The F_3-wall event (3085-3100): "Phi(q') + q' <= F_3(M) trivially, and at m31 it is EQUALITY"; "the event 'the old machine's F_3 maximiser has a padded middle'".
16. Bare-alternation definitions (3220-3228): "BARE letters `a = d'`, `b = q' - a`"; "`E_35 = {r : r mod 5 in E_5, r mod 7 in E_7}`, `|E_35| = 15`"; "`X` is ADMISSIBLE AT {5,7} if a translate fits in `E_5` and a translate fits in `E_7`"; "`PSORD(c)` = the largest `m` such that SOME bare alternation of length `m` (either phase) is admissible at {5,7}, for `q' = c mod 210`. `S = {c : PSORD(c) <= 2}`. `L_bare(M)` = the longest realised legal word all of whose letters are bare."
17. Letter classification (3304-3305): "bare = `a` or `b`; padded = `0 mod q'`; shifted = `a + kq'` or `b + kq'`, `k >= 1`".
18. L_pad (3332-3333): "`L_pad(M)` be the length of the longest realised legal word using at least one NON-BARE letter (padded or shifted)."
19. The spectrum bound on L and the two c_B (3407-3416): "with `T = floor((G-2)/q')` `L(M) <= max( 2T, 2*floor((G-2-a)/q') + 1 )`, about `2 G / q'`"; "NAIVE `c_B = floor(G/a)` ... and PARITY (Lateral's, the correct one)".
20. Mechanic's y* = 0 verdict (3402-3404): "'no window of `M` blocks this punctured interior' - a statement about `M`'s blocked runs".

### b. EXACT LAWS (with stated status)

1. R89 the word reduction (2473-2505): "Q*_J(M; q') > -inf <=> L(M) >= J-2, so J_max(M) = L(M) + 2 and A_kill(M -> q') = L(M) + 1." Written PROOF (2481-2486). "R81's `J_max = A_kill + 1`, recorded as MEASURED 8/8, is therefore a theorem. Verified 16/16"; "`L = 1,1,1,2,1,3,3,2` at m11..m37, every value CERTIFIED"; "`A_kill = 3, 3, 5, 4` at m41, m43, m47, m53 give `L = 2, 2, 4, 3`". Status: theorem with proof in text; no kernel name.
2. R90 the same-tooth lemma (2507-2520): "the middle span ... = 0 mod q' <=> the number of NON-PADDED middles is even"; "Checked on EVERY realised legal word at every machine with an exact source: 38 words, 0 violations".
3. R91 the par-trading residual (2522-2550): identity "`Q*_{|v|+2} - Q*_{|u|+2} = -eps(v)`, so along the maximising chain `Delta_J = Delta_{J-1} - eps` with `Delta_2 = 0`"; measured "|eps| <= s_min at 14 of 14 LITERAL cells; |eps| <= s_min at 10 of 16 PADDED cells"; "max |eps| = 4 over the twelve chain cells". Status: identity; the bounds are measured (30 cells, exact sources).
4. R92 even-J cells (2552-2584): "FLANK CEILING `Phi_J <= F_2 - b` at every non-empty LITERAL even-J cell: margins `+5` (m19), `+10` (m29), `+9` (m31)"; "The smaller half sits in `[0.338, 0.456] F_2` at every cell"; table of F_J and F_J - Q*_J. Status: measured. Doc: docs/novel/even-j-mechanism.md.
5. R93 the tenth rung and the deletion-ladder cap (2586-2625): "F(47) <= max_{2<=J<=4} F_J(43) = 132 < 150 = F(43) + 47, MARGIN +18"; "RUNG TEN IS CLOSED AS A CERTIFICATE"; "THE DELETION-LADDER CAP (proved). F_j(M) <= F(M + {the next j-1 primes})" with written PROOF (2600-2604); "rung ten is not a logically independent bound on `F(47)`".
6. R94 the eleventh rung's list (2627-2670): F_2(47) = 134 and F_3(47) = 145 "EXACT" on record; J = 4, 5, 6 "NOT on record ... NEEDED"; legal letters "{18, 35, 53, 71, 88, 106}".
7. R95 H1 (2672-2694): "H1 ... 11/12", "H1a (!= 0) ... 12/12", "H1b ... 11/12"; "The single failure is m13"; base rate "1.291 expected failures over these twelve steps".
8. R96 the padded row (2696-2727): H3 margins +8, +9, +16, -5, +21 at m19, m23, m29, m31, m37 - "The row fails at EXACTLY ONE machine, m31". Status: measured, 5 machines, 1 exception.
9. R97 (2729-2744): "`L(43) = 2` CERTIFIED"; "`decide_cover` at a 60,000,000-node budget refutes the remaining EIGHT, none realised, NONE UNDECIDED".
10. R98 (2746-2771): "`L(47) = 4` exactly"; "(18,35,18,35) REALISED 4 s; (35,18,35,53) refuted 573 s; (35,18,53,35) refuted 483 s; (35,18,35,18,35) refuted 126 s"; "Mechanic's round-25 `A_kill(47 -> 53) = 5` is thereby confirmed by a completely independent route".
11. R99 the implication chain (2922-2981): "THEOREM ... max_J Delta_J ... <= c_A c_B, hence F(M+q') <= F_2(M) + c_A c_B. (D) at the step ... follows IF ALSO (D2) ... Proof: telescoping; nothing else."; table of S_2, eps, max_J Delta_J at m11..m59; "The depth-2 half S_2 = 9..49 is MEASURED, not proved".
12. R100 the word-count ladder (2983-3041): "THEOREM (exposure is decided by the small gears): a length-m word survives phase saturation at M iff it survives at {g in M : g <= 2m+2} (a gear above 2(m+1) always has a free translate). Asserted at every cell."; "S^(2) = S^(4) = S at all 21 cells"; "EXPCAP - L IS UNBOUNDED ALONG THE LADDER: 0..2 at m11..m31, then 16, 11, 8, 18 at m37, m41, m43, m53". Doc: docs/novel/cover-half-counter-ladder.md.
13. R101 the eps mechanism (3043-3100): "LEMMA C0 (proved) ... Asserted 30/30"; "C3 max |eps| over literal cells = 4 <= 6 - CONFIRMED; it does not scale with s_min"; "C4 occ(37; m31) = 26,366"; "C6 (pre-registered mid-round, CONFIRMED ...): Phi(q') + q' <= F_3(M) trivially, and at m31 it is EQUALITY - the F_3(31) = 85 maximisers are exactly (18,37,30) and (30,37,18)".
14. R102 the counted word census (3102-3138): gates "count = prod(q-2), weighted sum = P, max = F, max pair = F_2; every table mirror-symmetric (Lateral's theorem, exact)"; "occ(23; m19) = 86 ... occ(29; m23) = 6 ... occ(31; m29) = 2,090 ... occ(37; m31) = 26,366 ... occ(41; m37) = 61,460". Status: full-period counts at m11..m37.
15. R103 the bare-alternation admissibility lemma (3230-3236): "LEMMA. If neither `X_A = {0, a, q', q'+a}` nor `X_B = {0, b, q', q'+b}` is admissible at {5,7}, then `M` has no realised bare legal word of length 3, so `L_bare(M) <= 2`. PROOF, two lines." Doc: docs/novel/bare-word-uniform-cap.md.
16. R103 the general form, with kernel names (3238-3251; 3461-3466): "THEOREM (the general form). For every machine `M` containing 5 and 7, `L_bare(M) <= PSORD(q' mod 210) <= 5`"; PSORD = 1 / 2 / 3 / 4 / 5 on 24 / 4 / 14 / 0 / 6 classes; "`|S| = 28` (density `7/12` of the primes by Dirichlet)". KERNEL (3461-3466): "IT IS ALREADY IN THE KERNEL. Round 31's `proofs/BareAlternation.lean` defines the same `S` (28 classes, element for element) and proves `bareAlt_inadmissible_iff`, `S_card = 28`, `bareAdm_downward`, `psord_le_five`, `psord_ne_four` by `decide`, with `no_bare_run` / `no_bare_run_ge` over an abstract machine and instantiations at m19/m23/m37/m41/m43 in `BareAltInst.lean`."
17. R103 the corpus gate (3263-3294): "GATE B1 `L_bare <= 2` at all 7 corpus machines with `q'` in `S` ...; GATE B2 `L_bare <= PSORD <= 5` at all 11 machines, TIGHT at m29 (3 = 3) and at m37/m41/m43 (1 = 1), slack 1 at m19 and m47, slack 2 at m31; GATE B3 every one of the 40 realised LEGAL words on record at m11..m37 is admissible at {5,7}".
18. R104 the decomposition theorem (3332-3368): "`L(M) = max( L_bare(M), L_pad(M) )`"; rows "L 1 1 1 2 1 3 3 2 2 2 4 3", "L_bare 1 1 1 2 1 3 3 1 1 1 4 <=2", "L_pad 0 0 0 1 1 1 2 2 2 2 3 3" at m11..m53; "`L_pad(53) = 3` exactly - a value derived from the theorem plus a recorded number"; "`L_pad(47) = 3` EXACTLY".
19. R105 what bounds L_pad (3370-3444): non-bare 2-words refuted by {5,7}: "0 3 7 2 5 7 7 13" of "5 5 9 9 26 26 26 26" at m19..m47; CORRCAP row "1 1 1 4 2 3 5 25 25 11 5 INFINITE" at m11..m53 "reproducing R75's row exactly (GATE B5)"; spectrum bound "(Lateral round 31 item 84, taken as given)"; "With the alternation accounted for the R99 product `c_A c_B <= S_2` SURVIVES at all twelve corpus steps; with the naive per-letter bound it FAILS at three (m17, m29, m31)."

### c. UNEXPLAINED REGULARITIES

1. Literal eps is small (2537-2550; 3075): "|eps| <= s_min at 14 of 14 LITERAL cells"; "mean |eps| = 5.60 vs mean s_min/2 = 5.80"; "max |eps| = 4 over the twelve chain cells, against s_min running 4..14"; "it does not scale with s_min". (3053) calls it "a CANCELLATION, not a smallness"; the mechanism proposed for it (MECH-A) is refuted (3141-3143).
2. Flank ceiling margins (2553-2554): "margins `+5` (m19), `+10` (m29), `+9` (m31)".
3. The smaller half (2555-2560): "The smaller half sits in `[0.338, 0.456] F_2` at every cell ... and the span sits at 1.00-1.29 `F_2` against the 2`F_2` permitted."
4. Legality's work by depth (2575-2579): "J=3: 8 cells, 0..8, mean 4.9 | J=4: 4 cells, 2..15, mean 8.8 | J=5: 30"; "Legality's work GROWS with depth and shows NO parity effect".
5. F(M) is never 0 mod q' (2682): "H1a (!= 0) Y Y Y Y Y Y Y Y Y Y Y Y 12/12".
6. Machine 31 is the lone padded-row failure, with no separator (2707-2711): "m31's `Phi(q')/F_2 = 0.706` is double every other cell ... none of `q'/F`, `q' mod 210`, `litcap(q')`, `F mod q'`, or `2c/q'` ... orders the machines so that m31 is the extreme one." (R101/C6 later names the event; why it happens at m31 is given only as "because its middle happens to be 37 = q'", 3093-3094.)
7. Padded letters at the extremes of the order-statistic band (2716-2723): "the two padded letters are the two extremes of the band (1.80 and 6.14 against 2.39-2.96 for the four literal letters)".
8. Phase saturation removes most candidates for free (2658-2659; 2733-2734; 2752-2753): "phase saturation alone removes 34 of the 40 and 79 of the 80"; "phase saturation refutes 23 of them for free".
9. The padded letter is the whole residue (2857-2861): "Every failure this round - the six `eps` failures, the `span/F_2 = 1.294` outlier, R83's three failing rows, and the two extremes of the order-statistic band - is a cell containing `q'` as a realised gap of `M`. The literal half of the even-J family is clean at every cell of the corpus."
10. L is non-monotone (2852-2854; 2969-2970): "the `L` row is `1,1,1,2,1,3,3,2,2,2,4,3` at m11..m53, NON-MONOTONE, with a NEW MAXIMUM `L(47) = 4`"; "nothing found says it is bounded".
11. The depth-2 slack (2976-2980; 3163): "S_2 = 9..49 is MEASURED, not proved, grows roughly with q' (it is q' - (F_2 - F), and F_2 - F is 4..16 over the corpus while q' runs 13..61)"; "A4 (S_2 >= q' - 20 at m19..m59) CONFIRMED 10/10"; S_2 row "9,12,12,17,24,19,27,39,31,34,37,45,49, non-monotone".
12. Product of literal eps and L against the slack (2979-2980; 3164): "A2 (max|eps| literal x L <= S_2/2) CONFIRMED at 8/8".
13. Fixed-depth Bonferroni kills nothing (3018-3022): "S^(2) = S^(4) = S at all 21 cells"; "min E_0/N over realised words is 6..16 at m = 1, 845..10,742 at m = 2, 145,158 (m29) and 312,151 (m31) at m = 3".
14. Exposure cap minus L (3023-3028): "0..2 at m11..m31, then 16, 11, 8, 18 at m37, m41, m43, m53".
15. First-moment threshold (3029-3030): "(observation, B5): the m at which N f_legal^m < 1 is 4, 5, 6, 6, 6 at m19..m37 (L = 2, 1, 3, 3, 2)."
16. Association does not track eps (3063-3065): "(10,21,10): r = 0.017, the letter 10 is 60x rarer after (10,21) than baseline, yet eps = 0 there".
17. The padded letter sits exactly on the exponential tail (3070-3072): "ln(occ(12)/occ(12,37)) = 13.5 against 37/2.77 = 13.4. So the padded failures are NOT a frequency effect at all."
18. Envelope-to-count band (3079-3082): "Phi(12,37) = 39 on 150 occurrences (Phi/ln occ = 7.8) and Phi(37) = 48 on 26,366 (4.72), against 2.2-3.7 for every literal word with occ >= 10 at m11..m31".
19. The F_3 maximiser's middle is a legal letter only at m31 (3087-3094): "At every other machine m11..m29 the F_3 maximiser's middle is not a legal letter of any class (6, 5, {5,7,18}, {2,7,10}, 4, {3,20})"; "only at m31 is the exceeding window word-legal, because its middle happens to be 37 = q'."
20. Padded envelopes are singletons, literal envelopes are crowded (3131-3138): "Phi(12,37) = 39 and Phi(37) = 48 are SINGLETON outliers ... The literal words behave the opposite way: (12) has 224 occurrences at flank sum 48 and 6 at its maximum 56; (12,25) has 14 at 33 and 2 at 34."
21. No class has PSORD 4 (3246-3247): "PSORD = 4 : 0 classes (EMPTY - a class admitting a 4-letter bare alternation admits a 5-letter one)" - in the kernel as `psord_ne_four` "by `decide`" (3464-3465); no reason given beyond the enumeration.
22. L >= 3 only by bare alternation, only outside S (3321-3325): "The three machines with `L >= 3` are m29, m31 and m47, all three attained by PURE BARE ALTERNATIONS, and all three have `q'` OUTSIDE `S` ... In the corpus no `S`-machine even reaches `L_bare = 2`."
23. L_pad grows (3352-3354; 3367-3368): "`L_pad` is 0,0,0,1,1,1,2,2,2,2,3,3 at m11..m53, it takes every value from 0 to 3, and it grows."; "Nothing in this round bounds it."
24. One number on two sides (3407-3414): "That is (up to the pairing factor) the SAME quantity as the legal alphabet's size `~ 3F/q'` which makes `CORRCAP` infinite: the alphabet size and the spectrum bound on `L` are one number."

### d. OWNER'S WORDS

No text attributed to the owner. Round 29 (2459-2471) carries no brief text at all (only scripts, gates and a pre-registration pointer; R95 is headed "ITEM (c)", 2672, with no item list in this document). Instruction-like text as the document labels it:

1. Round-30 "Brief" (2887-2890), author not stated: "(a) the implication chain (A)+(B) => Delta_J = O(1) written with constants and tabulated against the depth-2 slack, so that nobody mistakes Delta_J = O(1) for (D); (b) the L question from the cover half - bound the number of realised legal words of length m by R43's counter or a sharper construct and test it; (c) the eps mechanism, pre-registered and tested on all 30 exact cells." Followed through: (a) R99, "that is NOT (D)" (2938); (b) R100, "no fixed-depth truncation of R43's counter, and no exposure-only argument, bounds L uniformly in M" (3032-3033); (c) R101, "MECH-A ... is REFUTED at every padded failure cell it was built to explain" (3141-3142), replaced by C6.
2. "Mid-round addendum (manager)" (2891-2892): "state the counter in the residue-run form of anchor-235 section 9f, where L(M) = D_{q'} - 1." Followed through at 2990-2993 ("In the residue-run form of anchor-235 9f (manager's addendum): ...").
3. Round-31 "Brief" (3197-3202), author not stated: "ONE LEMMA. (a) state and prove the bare-alternation admissibility lemma that Lateral round 30 observed on the counterfactual family, compute its inadmissible set `S` as residue classes mod 210, and gate it at every corpus machine; (b) the honest boundary - the attaining words classified bare / padded / shifted, the decomposition theorem, and what `L_pad` would have to satisfy to close (B); (c) the complement - the strongest provable statement about `L` from gears 5 and 7." Followed through: (a) R103, lemma proved, |S| = 28, gates B1-B4; (b) R104, "THE ANSWER THE BRIEF ASKED FOR, pre-registered as P4 and CONFIRMED: NO. `L(M) >= 3` never happens through a bare word at a machine with `q'` in `S`" (3321-3322), decomposition L = max(L_bare, L_pad); (c) R103's "`L_bare(M) <= PSORD(q' mod 210) <= 5`" and R105 "WHAT IT CANNOT DO IS BOUND THE LENGTH" (3382).
4. "Manager corrections received mid-round" (3202-3204): "a padded letter is NOT free mod 35 (it has a definite residue at 5 and at 7), and Lateral is supplying a spectrum bound `L <= F(M+q')/a`, to be taken as given here." Followed through: R105 "THE MANAGER'S CORRECTION, TAKEN AND MEASURED ... So the corridor is not blind to the padded letters; it refutes half of them at m47" (3372-3381); the spectrum bound used at 3407-3441 ("Lateral round 31 item 84, taken as given").

### e. CLOSINGS

1. The rungs as independent bounds (2596-2612; 2805-2810): "The `j = 2` cap IS `F(47)`, and `F(47) <= 150` is what the rung asserts. So rung ten is not a logically independent bound on `F(47)` - and no rung below m59 can be, because the corpus knows `F` outright there."; "Rungs below m59 are method demonstrations." Class (ii) (circularity shown from the proved deletion-ladder cap).
2. H1 as an explanation (2686-2694): "One observed against 1.29 expected: H1 carries no evidence whatever of being a law"; "H1 HOLDS at m31 ... while all three open rows FAIL there ... H1 IS NOT THE SEPARATOR FOR THE PROJECT'S ONLY FAILING ROWS. Killed as an explanation; kept only as a per-step condition." Class (i) for the separator claim; class (iv) for the law claim (closed by an expected count).
3. Teeth-arithmetic separators of the three open rows (2707-2711): "none of `q'/F`, `q' mod 210`, `litcap(q')`, `F mod q'`, or `2c/q'` ... orders the machines so that m31 is the extreme one. No teeth-arithmetic separator of the three open rows was found this round." Class (i) (five candidates tried on five machines).
4. Inverting R33's order-statistic law (2721-2724): "R33's law is a LITERAL-letter law at this granularity; inverting it at m31 gives `occ(37; m31)` in `[2.5e3, 4.0e11]`, eight orders wide, i.e. useless." Class (i).
5. "|eps| <= s_min at every cell" (2786-2788): "REFUTED AS STATED (24/30). The correct refined form is LITERAL 14/14, PADDED 10/16." Class (i).
6. "span <= 1.25 F_2" (2789-2791): "REFUTED at the m31 padded cell (1.294), confirmed at every literal cell." Class (i).
7. "L bounded by 3" (2852-2855): "a NEW MAXIMUM `L(47) = 4` measured here - so 'bounded by 3' is refuted and (B) is open with a larger constant." Class (i).
8. Delta_J = O(1) as (D) (2938-2940): "that is NOT (D). (D) is that statement PLUS the depth-2 half F_2(M) + C <= F(M) + q', and the depth-2 half is R55's 2F wall: no rearrangement invariant supplies it (X35), and its slack is measured." Class (ii) (cites X35).
9. (A) as a statement over all letters (2971-2976): "as a statement over ALL letters it is already refuted at the constant 4: the padded letter at m31 has eps = -17, and the product bound c_A c_B = 51 there exceeds the slack 27 while (D) holds". Class (i).
10. A fixed-depth counter or an exposure-only argument as a bound on L (3018-3041): "FIXED-DEPTH BONFERRONI KILLS NOTHING ... S^(2) = S^(4) = S at all 21 cells"; "VERDICT ... no fixed-depth truncation of R43's counter, and no exposure-only argument, bounds L uniformly in M ... 'No counter of any kind' is JUDGMENT, NOT RESULT; the fixed-depth statement is the result." Class (i) with an argument (3033-3039).
11. MECH-A, the order-statistic mechanism for eps (3058-3072; 3141-3144): "C2a ... 12/14 - REFUTED"; "C2b ... 12/14 - REFUTED"; "C2c ... REFUTED, 4 of 6 AGAINST"; "The association ratio does not track eps." Class (i).
12. R96's "abundance" reading of Phi(37) = 48 (3076-3078): "REFUTED by the count" (occ(37; m31) = 26,366). Class (i).
13. "The tiny-Phi padded words are near-singletons" (3073-3074; 3148-3150): "(25,37) has 18 occurrences and a flank envelope of 10". Class (i).
14. The increment law as a universal statement (3096-3100): "THE PADDED FAILURE OF THE INCREMENT LAW IS THE EVENT 'the old machine's F_3 maximiser has a padded middle', which happened once in the corpus ... Its base rate is the same 3/q' as H1's, so it will recur, and when it does the increment law fails at that step by F_3 - F_2 - s_min." The one failure is class (i) (31->37); the "will recur" is class (iv) (a base rate, no second instance).
15. Exposure-cap predictions B1 (3023-3026; 3145-3147): "B1's specific values were WRONG at m19 (4, not 2), m23 (2, not 1) and m31 (5, not 4)". Class (i).
16. |S| = 24 (3295-3298): "P1 REFUTED (`|S| = 28`, not 24 - I mapped R74's convention onto the wrong quantifier and the wrong unit)". Class (i) (enumeration).
17. The lemma as a bound on L at m37, m41, m43 (3326-3330): "`L - L_bare = 1` at m37, m41 and m43 ... So the lemma bounds `L_bare` and says nothing about `L` there - it is honest, and it is one half of a decomposition, not a bound on the crux." Class (i).
18. "One padded letter is all you ever get" (3354-3356; 3358-3366): "Any hope that `L_pad` is a small constant ... is dead INSIDE the corpus, not merely beyond it."; "`L_pad(47) = 3`, realised by `(18,35,53)`, `(18,53,35)`, `(35,18,53)` and their mirrors". Class (i).
19. Gears 5 and 7 as a cap on the length of non-bare words (3382-3405; 3447): "WHAT IT CANNOT DO IS BOUND THE LENGTH ... once the alphabet is rich enough the `35 x 3` corridor graph acquires a cycle and `CORRCAP` is INFINITE - first at `53 -> 59`." Class (ii) with the instance quoted.
20. The naive per-letter c_B (3433-3436): "with the naive per-letter bound it FAILS at three (m17, m29, m31)." Class (i).
21. R99's chain with the spectrum c_B (3436-3441): "`c_B` is not a constant either way: R99's conclusion becomes `F(M+q') <= F_2 + 8F(M+q')/q'`, a self-referential inequality that closes only under a Jacobsthal-square condition on `F` (Lateral item 85, which is the authority; not duplicated here ...)". Left conditional on another lane's item and on (A-pad); a named condition, no instance in this document - nearest class (iii).
22. The J = 4 band run (2774-2776; 2869-2881): "WAS STOPPED DELIBERATELY at 60 of 640 instances ... 14 refuted, 0 realised, 46 undecided at a 300,000-node budget. It was launched as a PRICE MEASUREMENT"; "PART B was always the independence question, which R93 answers with a price rather than a proof." Not (i)-(iv); reason given is cost and priority.
23. The collapse of the eleventh rung's list (2664-2665; 2768-2769): "The list therefore does NOT collapse - `F_4(47)`, `F_5(47)`, `F_6(47)` are all needed". Class (i) ((18,35,18,35) realised).
24. The document's closing statement of what is ruled out (3446-3452): "Gears 5 and 7 cannot supply the padded half past `53 -> 59` (R75, re-gated here). No fixed-depth counter can supply it (R100). The exposure half over-caps by 16-18 (R100). The spectrum supplies `L <= 2F(M+q')/q' + 1` (Lateral item 84), which grows and which closes R99's chain only under a Jacobsthal-square condition. What is left is the cover half at full depth on the NON-BARE words only".

### f. LOOSE ENDS

1. The J = 4 band [151,161] at m43 (2774-2776; 2877-2878): "R1 the J=4 band `[151,161]` is empty - NOT SETTLED"; "The cache ... holds the 14 decided instances, so a future run resumes rather than restarts." Not resumed in this document.
2. The independent version of rung ten (2613-2621; 2873-2874): "TOTAL -> 38,072 exact CRT decisions at machine 43"; "two orders beyond that". Not run.
3. F_4(47), F_5(47), F_6(47) and the eleventh rung (2637-2639; 2768-2769; 2847-2848): "NOT on record ... NEEDED". No later value; 47->53 is not certified by the certificate in this document.
4. Prediction A3 (2981; 3164): "A3 (m47) not testable this round."
5. Per-letter eps at m41..m53 (2963-2966): "At m41..m53 the per-letter eps is not on record ... the m47 chain (L = 4) carries a letter with |eps| >= 3."
6. Flank-sum distributions at m37 (3151-3153): "the flank distributions at m37 are therefore not on disk, and the m37 rows of R102 carry occ and Phi only."
7. The counted census at m41 (3186-3187): "the same vehicle at m41 is ~40x m37 and is not a one-round job on this box."
8. The F_3-wall separator at larger machines (3190-3193): "should be tested at m41..m53 as the F_3 maximisers land: the prediction is that the increment law fails at a step iff F_3(M) > F_2(M) + s_min(q') AND some F_3 maximiser has a padded middle". Round 31 does not test it.
9. (A-lit) (3179-3183): "(A-lit) |eps| <= 4 per literal letter (measured 14/14, chain max 4) ... (A) is data-bounded but not proved."
10. (D2), the depth-2 half (2976-2979; 3182-3183): "it has room, and no instrument on record supplies it"; "(B) and (D2) are the two hard entries".
11. L_pad bounded (3367-3368; 3446-3452): "WHAT REMAINS OPEN, precisely. `L_pad(M) <= c_pad` uniformly." This is the state at the end of the file.
12. Remaining kernel items (3467-3469): "The remaining kernel-shaped items are `psord_eq_three_iff` (so item (c)'s complement bound is a kernel fact) and the one-line `L_pad(53) = 3` corollary."
13. For Formalist from round 30 (3188-3189): "the sub-machine lemma of R100 is a one-line finite statement per (M, m) and the closed form for A_m is elementary; C0 is a two-line lemma about maxima." No kernel report for these in this document.
14. For Mechanic (3458-3460): "the non-bare word census is the object - `occ(q'; M)` and the realised non-bare words of length 2 and 3 at m41..m47."
15. For Lateral (3470-3472): "`PSORD` on the counterfactual family ...: your 21,357-word observation should become `L_bare <= PSORD` with `PSORD` computed from the family member's own teeth."
16. One undecided word (3362-3366): "one word, `(35,71,35)`, is UNDECIDED at 6e7 nodes after 2,482 s - it cannot change the value".
17. Unfilled table cells (2957-2958; 3318; 3430): m59 row "L ... ?" with "F_2(59) <= 173 is span-conditional"; m43 attaining words "(not enumerated; L = 2 by R97)"; the m53 row of the R105 table prints "L ... ?" although 3343 and 3350 give L(53) = 3.

### g. CONSTRUCTION ARGUMENTS (and where each stopped)

1. Word reduction (2481-2486): "(=>) the `J-2` middles of a word-legal `J`-window ARE `J-2` consecutive gaps of `M`, each legal, alternating - a realised legal word. (<=) any occurrence of such a word, plus the gaps immediately before and after, IS a word-legal `J`-window (legality constrains only middles). For `A_kill`: a `k`-chain's `k-1` interiors are a legal word by T2/T3, and conversely a realised legal word of length `k-1` is killable in full at some translate by R68's CRT step." Complete.
2. Emptiness as a dictionary fact (2498-2505): "every EMPTY cell of the per-J table is a one-line dictionary fact ... a new machine's depth cap costs the decision of its legal words of length `L+1`". Stopped at: "The cap is NOT monotone: `L(47) = 4` (R98) makes `J = 6` non-empty at m47".
3. Same tooth (2508-2516): "A middle of class 0 (padded) leaves the tooth fixed; a middle of class +-1 flips it ... For a LITERAL even-`J` window all `J-2` middles are non-padded: the first and last killed opening sit on the SAME TOOTH, the middle span is `0 mod q'` and hence `>= ((J-2)/2)q'`." Complete; "This is R82's Theorem A in its even case with a reason instead of a count".
4. Telescoping (2530-2534): "`Delta_J = Delta_{J-1} - eps` with `Delta_2 = 0`. Hence `Delta_J = O(1)` uniformly in `J` is exactly: `eps = O(1)` per letter, AND `L(M)` bounded." Stopped at (2533-2534): "the second is R45's `A_kill` boundedness under a new name, so the genuinely new obligation is the first" - both left as measured.
5. Deletion-ladder cap (2600-2604): "for consecutive openings x_0 < ... < x_j, P(M) is invertible mod each of the next j-1 primes, so CRT gives a translate x + t.P(M) in which the i-th interior opening is congruent to that gear's own tooth, for every i at once; every interior is then killed, and the openings of the enlarged machine are a subset of M's, so none lies strictly between the images of x_0 and x_j." Stopped at (2607-2609): "The `j = 2` cap IS `F(47)` ... So rung ten is not a logically independent bound on `F(47)`".
6. Depth cap first (2645-2651; 2666-2670): "`J_max(47) = L(47) + 2`, and `L(47)` is decided by the legal WORDS of machine 47, not by any spectrum"; "Above `J = 3` the deletion caps stop being available (`F(61)` is not a number), so those `F_J(47)` need a span cap from machine 47 itself, `F_J <= J.F(47)` - exactly the expensive regime R93 prices".
7. Implication chain (2932-2940): "max_J Delta_J = max_J sum_{3<=j<=J} (-eps_j) <= sum_j max(0, -eps_j) <= c_A c_B, hence F(M+q') <= F_2(M) + c_A c_B." Stopped at (2938-2940): "that is NOT (D). (D) is that statement PLUS the depth-2 half ..., and the depth-2 half is R55's 2F wall".
8. Exposure decided by the small gears (2995-2998): "a length-m word survives phase saturation at M iff it survives at {g in M : g <= 2m+2} (a gear above 2(m+1) always has a free translate) ... So S_m and EXPCAP depend on M only through the gears below 2m+3 and the alphabet."
9. Why the counter cannot bound L (3033-3039): "The term that grows is the depth-0 count E_0(w) - a P-scale number (>= prod_{g > 2m+2}(g - 2m - 2) for every survivor) of which the depth-s terms are bounded-ratio corrections, so E_s < 1 needs E_0 = O(1), i.e. the exposure half must already have killed the word." Stopped at (3037-3040): "A uniform L bound therefore needs the cover half at FULL depth (2^|Y| per word) on a candidate set S_m that is itself unbounded in M. 'No counter of any kind' is JUDGMENT, NOT RESULT".
10. Lemma C0 (3046-3051): "eps(v) = d - g_out, d = Phi(u) - x - g_kept >= 0, since (g_kept, u, x) is an occurrence of u ... the extension-side flank of u's maximiser is replaced by the letter, and the v-maximiser is in general a DIFFERENT occurrence". Stopped at (3053-3056): "eps = O(1) is a CANCELLATION, not a smallness ... No per-term bound of the form d <= s_min exists."
11. The F_3 wall (3085-3100): "Phi(q') + q' <= F_3(M) trivially ... the depth-3 spectrum exceeds the increment budget at four machines, and only at m31 is the exceeding window word-legal, because its middle happens to be 37 = q'." Stopped at (3099-3100): "Its base rate is the same 3/q' as H1's, so it will recur".
12. Par trading at the padded letter but for one window (3134-3137): "with the one occurrence removed Phi(12,37) = 16 and eps(12 -> (12,37)) = 56 - 37 - 16 = +3, i.e. par trading holds at the padded letter too EXCEPT at one window of the period, and that window is the F_3 maximiser's neighbourhood (C6)."
13. Bare-alternation lemma (3232-3236): "(i) By T3, and because neither `a` nor `b` is `0 mod q'` (no bare letter is transparent), a bare word of length 3 is `(a,b,a)` or `(b,a,b)`; those are the only two. (ii) If such a word occurs at the opening `k` then `k, k+a, k+q', k+q'+a` are all openings of `M`, hence avoid the teeth of EVERY gear of `M`, hence `k + X` is inside `E_5` mod 5 and inside `E_7` mod 7 - `X` is admissible. Contrapositive." Complete (kernel, 3461-3466); stopped at (3326-3330): "the lemma bounds `L_bare` and says nothing about `L` there".
14. The quantifier (3253-3261): "R74's `A_relax` ... asks for a CYCLE, so it MINIMISES over the two starting letters ..., and it counts POINTS ... The word question asks whether SOME bare `m`-word exists, so it MAXIMISES and counts letters ... R74 caps a proxy that need not be realised anywhere; `S` caps `L_bare`, a quantity that appears in the derivation."
15. Decomposition (3332-3338; 3348-3352): "Every realised legal word is bare or not, so `L(M) = max( L_bare(M), L_pad(M) )` ... requirement (B) ... is EXACTLY the statement `L_pad(M) <= c_pad` uniformly in `M`"; "`59` is IN `S` and the LEMMA gives `L_bare(53) <= 2` outright; `L(53) = 3` is on record ...; by the decomposition theorem `L_pad(53) = 3` exactly". Stopped at (3367-3368): "it has taken every value from 0 to 3 and it grows. Nothing in this round bounds it."
16. A padded letter is not free mod 35 (3372-3374; 3381-3382): "its value `q'` has a definite residue mod 5 and mod 7, so gears 5 and 7 see a padded word exactly as they see a bare one." Stopped at: "So the corridor is not blind to the padded letters; it refutes half of them at m47. WHAT IT CANNOT DO IS BOUND THE LENGTH."
17. The alphabet is the term (3395-3405): "The bare alphabet has exactly TWO letters at every machine, forever, which is why `PSORD <= 5` is uniform. The full legal alphabet has ... about `3F(M)/q'` letters, and `F/q'` grows without bound along the ladder ...; once the alphabet is rich enough the `35 x 3` corridor graph acquires a cycle and `CORRCAP` is INFINITE - first at `53 -> 59`. From that step on gears 5 and 7 refute individual non-bare words but cap no length at all". Stopped at (3401-3405): "the only instrument left that refutes a non-bare word is Mechanic's `y* = 0` verdict ... i.e. the COVER half. So `L_pad` IS the cover half in disguise".
18. The spectrum bound on L (3407-3411; 3436-3441): "An `m`-letter legal word is the middle of a window of consecutive openings whose span is `<= max_J Q*_J = F(M+q') =: G` (R68), and T3 makes two CONSECUTIVE nonzero letters sum to `>= a + b = q'`, so ... `L(M) <= max( 2T, 2*floor((G-2-a)/q') + 1 )`". Stopped at (3436-3441): "`c_B` is not a constant either way ... a self-referential inequality that closes only under a Jacobsthal-square condition on `F` ... conditional on exactly this lane's open (A-pad)".

---

## Item counts

| letter | stretch 1 | stretch 2 | stretch 3 | stretch 4 | total |
|---|---|---|---|---|---|
| a. objects | 44 | 18 | 17 | 20 | 99 |
| b. exact laws | 57 | 16 | 21 | 19 | 113 |
| c. unexplained regularities | 35 | 14 | 15 | 24 | 88 |
| d. owner's words (none attributed to the human by the document; items are briefs / manager routings as labelled) | 3 | 4 | 7 | 4 | 18 |
| e. closings | 41 | 17 | 21 | 24 | 103 |
| f. loose ends | 12 | 9 | 8 | 17 | 46 |
| g. construction arguments | 34 | 16 | 19 | 18 | 87 |

Documents: 1. Every line in the lane list read: yes. Not read: nothing.

LANE 36 COMPLETE
