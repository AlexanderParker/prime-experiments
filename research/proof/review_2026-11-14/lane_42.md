# Lane 42 reader report

## Files and line ranges read

- `docs/proof-search/archive/agents-shared-full-r20-24.md` : lines 1-3864 (the file has 4100 lines; lines 3865-4100 belong to another lane and were not opened).

Coverage of the finished file: every line in the lane list (lines 1-3864 of the one listed file) is covered, and all seven subsections a to g are present for it. The file was written by two readers.

- First reader (cut off by an outage): read lines 1-3864 with the Read tool in consecutive chunks (1-150, 150-349, 350-549, 550-749, 750-949, 950-1149, 1150-1349, 1350-1549, 1550-1749, 1750-1949, 1950-2149, 2150-2349, 2350-2549, 2550-2749, 2750-2949, 2950-3149, 3150-3349, 3350-3529, 3530-3699, 3700-3864) and wrote subsections a, b, c, d and e. Those subsections are left exactly as that reader wrote them.
- Second reader (fresh context): read the partial output file in full, then re-read lines 1-3864 of the source completely, in order, with the Read tool in consecutive chunks (1-220, 220-459, 460-709, 709-938, 938-1187, 1187-1426, 1427-1671, 1671-1930, 1930-2169, 2170-2409, 2410-2669, 2669-2918, 2919-3183, 3184-3433, 3434-3653, 3654-3864), and wrote subsections f and g, plus five additions to e (E71-E75) placed after g under their own heading.

Nothing in the list was skipped by either pass. Lines 3865-4100 of the source were not opened. No file other than the lane list, the source file and this output file was opened.

Note on what the range contains (fact about the file, not an evaluation): within lines 1-3864 the round appends present are Lateral r20/21/22/23/24, Harvester r20/21/22/23/24, Constructor r20/21/22/23, Formalist r20/21/22/23 (+ addendum), Mechanic r20/21/22/23/24, LP-duality thread r22/23/24. No "Constructor round 24" or "Formalist round 24" append occurs inside lines 1-3864; those two lanes' round-24 results appear in this range only through the SUMMARY (L29-77).

Line references are written `L123` or `L123-130` and refer to the source file above.

---

# Document 1: docs/proof-search/archive/agents-shared-full-r20-24.md, lines 1-3864

Section map (for finding things again): SUMMARY "State after round 24" L3-216; standing rules and human directives L218-386; superseded briefs L388-425; toolbelt L426-434; established laws L436-452; Lateral r22 L461-577; Harvester r21 L579-635; Lateral r21 L637-707; Constructor r21 L709-786; Lateral r20 L788-867; Harvester r20 L869-936; Constructor r20 L938-1001; Formalist r20 L1003-1082; Mechanic r20 L1084-1181; Mechanic r21 L1183-1592; Formalist r21 L1594-1668; Constructor r22 L1670-1807; Formalist r22 L1809-1927; LP thread r22 L1929-2045; Mechanic r22 early post L2047-2122; Harvester r22 L2124-2264; Mechanic r23 early post L2266-2341; Lateral r23 L2343-2504; Constructor r23 L2506-2665; Formalist r23 L2667-2800; LP thread r23 L2803-3016; Harvester r23 L3018-3182; Formalist r23 addendum L3184-3259; Mechanic r23 L3261-3426; Lateral r24 L3428-3506; Harvester r24 L3508-3593; LP thread r24 L3595-3747; Mechanic r24 L3748-3862.

## a. OBJECTS

SUMMARY, rules, toolbelt, established laws (L1-459)

- A1. Two-gap statement (L35): "F_2(M) <= F(M) + q'"; F_2 is the two-gap object ("the two-gap fact", L31).
- A2. Mirror law (L32-33, L200; full statement L1495-1498): "Every gear q blocks the symmetric pair {u_q, -u_q}, so the opening set is exactly closed under k -> -k mod P; hence maximal gaps come in MIRROR PAIRS whose left endpoints sum to P - F".
- A3. Survivor identity / survivor generator (L37-41): "F_2(M+q') = L (x) K* (x) Sigma (x) K* (x) R in max-plus - the two-gap object has its OWN generator with one skip transition through the unique surviving opening". Doc named: docs/novel/survivor-generator.md.
- A4. A_m, the gap-history abstraction (A_2 .. A_5) (L42-44; defined L2528-2532): "state = the last m-1 gap VALUES (optionally + corridor phase, + tooth), edge iff that m-tuple of consecutive gaps is REALISED in the period and T3 permits it."
- A5. CEGAR certificate, cegar_cert.py (L45-48; L2620-2622): "Counterexample-guided refinement: close the machine-free system, read off a maximising walk, ask 'is this gap 4-tuple realised?', delete the ones that are not (sound at every stage)." Round-24 form: "CEGAR WITH STATE+EDGE REFINEMENT NEEDS NO GIVEN INTEGER" (L45).
- A6. Scan-free dictionary (named, not built) (L51-53): "answer the 90-955 CEGAR queries by R43's pruned-IE CRT counter ... then CHAIN STEPS: A_5(23) -> F_2(29) -> certify 29->31 -> A_5(29) -> F_2(31) -> ...".
- A7. Machine23Scan.lean objects (L57-61): spectrum23_one/two "(F=34, F_2=39)", qual23_all "(QualBound g23 5 j 60)", qsliceIdxAll "323 slices x 5005 tuples x 23 phases = 37,182,145 residues each exactly once; the scan certifies its own fuel per clause".
- A8. research/lean_babysitter.py (L69-70, L181-182): "suspend-not-kill + EmptyWorkingSet + RAM-scaled runner count - the reusable artifact".
- A9. Machine-free system MF_m (L79; defined L2610-2612): "Replace 'realised m-tuple' by 'CORRIDOR-ADMISSIBLE m-tuple with values in 1..F' and the edge set depends only on (F, q')."
- A10. Covering CSP and its level-2 moment LP / SDP, research/sdp_cover.py (L82-85; L3447-3450): "F(M) = 1 + max coverable L, one free offset per gear ... as a level-2 Sherali-Adams moment LP (matrix 1 + sum_q q) with PSD added by sound eigenvector cuts". L* = its threshold length, V = its exactness margin (L3457-3469).
- A11. a_kill.py, the A_kill handoff (L93-95; L3758-3761): "kill-chain words enumerated by three theorems (residue legality, T3 window validity, deletion-ladder span caps + hole lists), each survivor decided by CRT+SAT with the witness assert-verified at the target machine".
- A12. Gap 4-tuple dictionary (L104; L2655-2657): "distinct 4-tuples of consecutive gaps with a qualifying middle".
- A13. Dictionary transfer, research/dict_transfer.py (L104-107; L3817-3822): "a window of M+q' is an M-window plus ONE free phase, kills decided by the window's PARTIAL SUMS mod q'; walking machine M's dictionary in its order-m closure yields a certified SUPERSET of machine (M+q')'s m-tuple dictionary with NO scan".
- A14. Floor-1 lap-phase transfer (L108-109; L3800-3802): "the floor never enters Corollary A, so a = 1 computes the UNRESTRICTED spectrum of a machine r gears ahead".
- A15. W* and W*_indep (L22-24, L143-145; L2854-2856): "W* is the smallest infeasible width" of the covering LP relaxation; W*_indep is the block-independent degree-2 version.
- A16. The composition, research/cw_consistent.py (L153-157; L3661-3670): "round 23's consistent degree-2 LP plus this row", the row being "sum_q S_q(r_q) - sum_{i<j} n_ij(r_i, r_j) >= W" with "n_ij(u,v) = the exact minimum of N_ij over the lower gears' phases".
- A17. p_j (L239-240, L263-264): "the joint distribution of qualifying-size gaps at separations 1..j".
- A18. Blocking indicator as a root-of-unity sum (L243-244): "1_{q blocks k} = (1/q) sum_j e^{2 pi i j (k -+ u')/q}".
- A19. COV(M), the coverability spectrum, as CRT+SAT, cov_sat.py (L269-270; L1100-1104): "every gap/window/pair/fuel occurrence question is a ~300-var CNF over gear phases (two classes at separation -2u_q, one free phase per gear, CRT realises any phase vector); witnesses are CRT'd back to explicit k and machine-verified".
- A20. c_q(g1,g2) (L273): "the gear x lag-pair autocorrelation".
- A21. Toolbelt (L427-434): umbrella_tools.py "closed-form umbrella membership/edges for any gear set (min-rooms)"; slip_path.py "state_walk (per-slot gear states + kill attribution), mex_jump, chain_prediction"; slip_bezout.py "slip-chain->Bezout alignment, product sign law, nudge constructor"; chain_census.py "chain-length census + fuel words"; proofs/BlockedSlots.lean "kernel-checked reduction (iff)".
- A22. Teeth and umbrellas (L449-450): "Every gear/composite: 2 teeth summing to modulus, shield centred in short umbrella, umbrellas 1/3+2/3, self-blocks own pair (u' = round(q/6))".
- A23. Reduction A / the all-umbrella slot (L451-452): "the all-umbrella slot recurs inside every window (Reduction A, kernel-checked equivalent to the conjecture)".

Lateral r22 (L461-577)

- A24. Schmidt rank across a gear bipartition (L472-475): "CRT makes any function on Z_P a d1 x d2 matrix; max over cuts is a certified LOWER bound on tensor rank".
- A25. Non-tensor-sector operators (L476, L484, L491): "b = 1 - (x)e_q"; "v_n(k) = prod_{i<n} b(k+i), (BS)^n = diag(v_n)S^n"; TR_low = "Certified tensor-rank lower bound".
- A26. Path-graph operator (L502-505): "A = BS + (BS)^T is the adjacency matrix of the graph on Z_P with edge {k,k+1} iff k+1 blocked".
- A27. Corridor-renewal model and lambda_2 closed form (L520-528): hazard "h(r) = rho[r in E], rho = prod_{q not | m}(1 - 2/q)"; "LAMBDA_j = rho w_j / (1 - (1-rho) w_j), w_j = e(j/e)".

Harvester r21 (L579-635)

- A28. j_2 upper-bound ladder (L585-592): bounds on j_2(p_n#), the paired Jacobsthal function.
- A29. Cap law for clean extension and the extension deficit (L599-609): "best extension = F_old + best adjacent 2-gap sum"; deficit = "deep-fusion max minus shallow cap".
- A30. Local factor (L615-617): "c_q(g) = q - nu_q({0,2,6g,6g+2})".
- A31. Pinch on the fixed-gap population n_g (L617-620): "N2 - sum_t N3 <= n_g <= N2, all closed-form CRT products at any scale".
- A32. Aggregated paired transfer (L623-626): "diag(q-2j-2) + superdiag(2j) generically"; eigenvectors "(-1)^(k-j) C(k-1,j-1)".

Lateral r21 (L637-707)

- A33. Pole-phase law (L643-646): "H_p(k) = pole * B where B = the DIFFERENCED histogram's transform"; "general law 90 + 180k/p per gear p, frequency k".
- A34. Golden constraint (L651-652): "phi^2(N0+N1) = (N2+N4) + 2 phi N3 on residue-class counts".
- A35. Jacobsthal operator spectra (L660-664): the unitaries "(shift, renewal)" and "The Hermitian circulant, desymmetrized (closed-form product spectrum, up to 1.31e8 exact levels at m31)".
- A36. Moment LP (L674-678): "Moment LP with exact closed-form m1..m4 (scan-free, machines 13..41): max # empty windows consistent with order-<=4 correlations".
- A37. E(L) by pruned inclusion-exclusion; the pruned DFS (L679-689): "E(L) = # L-runs of blocked slots via IE with HEREDITARY-ZERO PRUNING"; "a working zero-certificate pattern counter".

Constructor r21 (L709-786)

- A38. Two-teeth kill spacing law T1-T5 and measured M1 (L716-722).
- A39. Sum splitting / nilpotency additivity (L726-728): "B_new S_new = (B_M S_M)(x)S' + (E_M S_M)(x)(B'S') - adding a gear is an exact Kronecker recursion".
- A40. The counting boundary (L730-735): "NO function of the marginal data bounds the index of the sum".
- A41. Corridor-phase chain, tm_corridor_phase.py (L739-743): "three nested models, --mod 35/385": value-chain, phase mod 35, (phase,value), (phase mod 385, value).
- A42. Exact pattern counter, qualrun_zerocert.py (L752-754): "#(X exposed, Y=ALL interiors blocked) exact; nonzero subsets are downward-closed, so cost = |{T : N(T) > 0}|, order-free".

Lateral r20 (L788-867)

- A43. W_j(g) (L793-795): "W_j(g) = # j-windows of consecutive gaps summing to g".
- A44. Renewal decomposition and kappa (L802-804): "W1(g) = N2(g) * prod_t(1 - N3(0,t,g)/N2(g)) * kappa(g)"; "kappa is the interior DISJUNCTION isolated".
- A45. Machine DFT (L813-821): "hat_q(j) = -2cos(2 pi j u/q)"; T3 law; golden spectral gap "hat_5(2) = phi exactly".
- A46. Flank-sum 4-point shape (L843-845): "{0, gL, gL+s, s+T} (s = span, T = flank sum)".

Harvester r20 (L869-936)

- A47. Conjecture 6 slack / margin events at 13 (L875-887).
- A48. Twin percentile (L896-900): "twin/extreme now known at 12 machines y=5..43 using ZM's h_2 as external denominator".
- A49. Paired Holt recursion (L903-909): "n_g(M+q') = sum over words w with sum(w)=g of coef(w) * n_w(M), coef(w) = #{r in Z_q' : r,r+g not in T; every interior partial sum in T}, position-free".

Constructor r20 (L938-1001)

- A50. Exact qualmax criterion R39 (L943-946): "F(M+q') <= max(F2, max_j qualmax_j)".
- A51. Renewal ladder R38 (L956-960): "for any chosen interior set Y, #(X exposed, Y blocked) = sum_{T subset Y} (-1)^|T| prod_q c_q(X u T)".
- A52. Exact operator frame (L967-972): "(S, D = tensor of D_q, B = I-D, G_v = D(SB)^{v-1}SD)"; "the qualifying-gap map A_V".
- A53. Pair-support graph (L984-985): "F_j <= longest path in the pair-support graph".

Formalist r20 (L1003-1082)

- A54. Literal cap table capC, proofs/LiteralCapTable.lean (L1011-1019): "The exact per-class literal cap over the 48 invertible classes mod 210".
- A55. Qualifying / QualBound, Spectrum.lean (L1025-1028): "Qualifying g u a j (the j-2 interiors meet the floor 2u') and QualBound g u j Qj".
- A56. opSeq, g19, windowSum_g19 (L1045-1048): "opSeq (the openings in increasing order, built from Nat.find over the decidable opening predicate - period multiples witness existence), g19 n = opSeq(n+1) - opSeq n".
- A57. Sorry'd-assembly dry-check pattern (L1079-1082): "root file with slice imports swapped for the core and the assembly theorem sorry'd, run under lake env lean".

Mechanic r20 (L1084-1181)

- A58. Hole list and hole ladder (L1088-1089, L1108-1109): "the definitive hole list is 13 values {73..87 minus 77, 85}"; "ladder of hole counts 11..41".
- A59. Padded run and double-padded run (L1090-1091, L1114-1117): "a k=3 z=1 PADDED run"; "word (43,43) at 41->43".
- A60. Corridor resonance (L1122-1126): "the qualifying-gap indicator's autocorrelation is a barely damped WAVE ... whose period is 35/mean_gap at every machine".
- A61. Measured lag-1 transfer matrix and its subleading eigenvalue (L1137-1139).
- A62. Joint gap-pair census files (L1149-1152): "research/data/gap_pair_{hist,joint}.csv + pj_deficits.csv".

Mechanic r21 (L1183-1592)

- A63. f3_one.py (L1248-1250): "solves ONE (y, j, S) and exits, so independent S values run concurrently".
- A64. run_count.py (L1224-1225): "COV-COUNT word enumeration + spectrum prune".
- A65. Qualifying ladder Q_j(M; a) with its no-big-run statement (L1304-1311): e.g. "no FIVE consecutive gaps all >= 10".
- A66. Word-free criterion vs word-restricted criterion (L1403-1407).
- A67. Frame identity (L1419-1421): "F_adjacent = 3 F_slot".
- A68. Record-multiplicity ladder (L1484-1491): "how many times the maximal gap F(M) occurs per full period".
- A69. research/probe_one.sh (L1567-1569): "labels SAT/UNSAT, TIMEOUT only on exit 124, and DIED rc=<rc> with elapsed seconds otherwise".

Formalist r21 (L1594-1668)

- A70. MergedWindow, proofs/MergeLaw.lean (L1603-1610): "a MergedWindow (survivors at both ends, every interior opening killed)".
- A71. seekT walk; no_big_run; qual_bound_all; opSeq_surj; merge_alphabet (L1615-1628): "ONE five-step seekT walk per opening"; "the merge alphabet is kernel-pinned to {8,15,23}".
- A72. proofs/TwoTeeth.lean declarations (L1633-1642): next_kill_of_lo/hi, kill_spacing, kill_period, spacing_from_lo/hi, teeth_letters, kills_gap_ge, fuel_span_cap, fuel_le, gear_side.

Constructor r22 (L1670-1807)

- A73. The three arities and litcap (L1680-1686): A_res, "A_kill = k_max", A_relax, "litcap(q'%210)".
- A74. Kleene generator (L1710-1713): "On states (opening i, tooth s) put K[(i,s),(i+1,s')] = d_i when d_i qualifies and s -> s' is d_i's T3 transition, L(i) = d_{i-1}, R(i,s) = d_i. Then, in max-plus, F(M + q') = L^T (x) K* (x) R".
- A75. Potential h with clauses (C1)-(C3) (L1723-1725): "(C1) h >= d_i, (C2) h(i,s) >= d_i + h(i+1,s') for every legal transition, (C3) d_{i-1} + h(i,s) <= F + q'".
- A76. Class-level (bounded-state) max-plus abstraction (L1732-1734): "Abstracting the opening to a bounded class (taking edge weights = max realised gap) gives a SOUND class-level max-plus system".
- A77. phat(1) (L1756-1759): "lambda_2 = phat(1) = sum_g P(gap = g) e(g/35) - the gap distribution's characteristic function at the corridor frequency".

Formalist r22 (L1809-1927)

- A78. Ladder.D_ladder, MergeLaw.newgap_le_step, Machine11 / Machine13Q / Machine17Q (L1829-1838).
- A79. Marked qualifying spectrum Q^[j] (L1872-1876; computed form L2055-2064; regimes R0/R1/R2 L2306-2312): "windows carrying j-1 marked interior openings at mutual distance >= 2u'', all unmarked interiors killed".
- A80. Potential.lean / Potential19.lean (L1880-1890): "h19 = the qualifying tail, unfolded three deep".
- A81. proofs/DepthSum.lean (L1901-1909): window_depth_unique, depth_partition, depth_sum_at_13, local_factor_5/7/11/13, depth_sum_hl_form.

LP-duality thread r22 (L1929-2045)

- A82. Covering LP and its Farkas dual certificate (L1939-1944): "Relaxing that IP (fractional phases per gear, plus joint phase distributions per gear l-tuple with a pointwise Bonferroni cut) gives an LP whose Farkas dual is a finite list of nonnegative rationals certifying F(M) <= W with no period scan."
- A83. Pair visibility (L1964-1967): "q_a q_b > 4W => the pair is INVISIBLE".
- A84. Completion (ceiling) test and its aggregated binomial-moment version; S1 = sum 2/q (L1973-1977, L1984-1989): "does the uniform product measure's degree-<=l moment vector extend to a distribution on {0,1}^gears with NO empty atom?".
- A85. Chain-cut hierarchy and chain slope (L2000-2003): "s = S1 * prod_{k in chain}(1 - 2/q_k) + beta(chain)".
- A86. research/exact_lp.py (L1934-1935): "exact rational two-phase simplex + Farkas extraction, self-tested on 400 random systems".

Harvester r22 (L2124-2264)

- A87. Holt constellation correspondence (L2137-2139): "a pair of twin-slot survivors at lag g is his constellation (2, 6g-2, 2) with boundary points {0,2,6g,6g+2}".
- A88. Theorem 3 quantities (L2164-2166): "E_K = sum_{j<=K} e_j(omega(p)), R_K = sum_{j>K} e_j(omega(p)/p)".
- A89. Per-difference kappa_d (L2181-2184): "kappa_d = 2 - (1/log y) sum_{p|d, p<=y} log p/p".
- A90. Delta reduction and held-out-gear prefilter (L2187-2192): "F_e(y) = 3 G(delta) with delta = e*3^{-1} mod Q".
- A91. Winner sets (L2194, L2203): "complete 19-winner set = 64 deltas"; "complete 23-winner set = 128".
- A92. Bonferroni series S_k and effective threshold y_0(g) (L2230-2238): "n_g = sum_{k>=0} (-1)^k S_k"; "y_0(g) = the least y with the lower bound positive".

Lateral r23 (L2343-2504)

- A93. Nilpotent N = BS and its Jordan form (L2352-2355): "N e_k = b(k+1) e_{k+1}"; "ONE NILPOTENT JORDAN BLOCK PER GAP".
- A94. Norm cliff, numerical radius, pseudospectrum (L2365-2376).
- A95. Kernel flag (L2377-2380): "ker N^n is a COORDINATE subspace, so the kernel flag is a nested family of SUBSETS of Z_P".
- A96. Potential certificate (*) and its arity (L2385-2390): "For h : Z_P -> R with (*) h(k) >= h(k-1) + 1 at every BLOCKED slot, F <= 1 + osc(h)".
- A97. sigma(y) (L2397): "sigma(y) = sum_{5<=q<=y} 1/q".
- A98. Exposed-step law q(n) (L2446-2448): "how many exposed phases mod m one gap crosses".

Constructor r23 (L2506-2665)

- A99. The J=5 (depth-5) inventory of machine 29 (L2560-2562): "FOUR WINDOWS, all with the same interior word (10, 21, 10) (span 41) and flank pairs (7,7), (7,7), (7,4), (4,7)".
- A100. Sandwich lemma (L2587-2593): "Q_J(new) <= Q^[J](old) <= max_{j <= J} Q_j(new)".
- A101. Survivor-count bound (L2602-2605): "the max span of a machine-23 window carrying at most 4 SURVIVING interiors, with the floor and the marking ignored entirely".

Formalist r23 and addendum (L2667-2800, L3184-3259)

- A102. Machine23Q.lean / Machine29.lean development (L2708-2718): "period 1,078,282,205, nextOp29, opSeq29, teeth {5, 24}, killed29_iff, containment, opSeq29_gap_empty".
- A103. CoveringCert.lean certificate (L2722-2733): "F19_le_37 ... from THIRTY-SEVEN INTEGERS".
- A104. PotentialLadder.lean (L2737-2743): h11, h13, h17; potential_ladder.
- A105. chain23 predicate and the phase-loop factorisation (L2752-2757): "machine 23's period is 1,616,615 x 23, so scan the 323 slices machine 19 ALREADY uses with an inner 23-fold loop over the gear-23 PHASE".
- A106. D_of_A4 statement shape (L2782-2784): "D_of_A4 (E) (hE : realised 4-tuples subset E) (hlp : longest path over E <= 58) : g31 n <= 74".
- A107. Phase-tied (k = 5 star) certificate, CoveringCert2 (L3202-3212): "sum y < max over PHASE TUPLES of [ S_5(r5) + sum_j (S_j(rj) - P_j(r5,rj)) ]".

LP-duality thread r23 (L2803-3016)

- A108. Marginal consistency (L2826-2830): requirement that a pair block's "marginal on gear a be gear a's own phase distribution".
- A109. Rung budget and rung table (L2872-2873): "A rung landing at machine y needs a certificate of width exactly B(y) = F(prev) + y."
- A110. Costello-Watts engine as read (L2905-2913): multiplicity excess, lowest-blocking-prime pair partition, "THE DILATION LEMMA (Thm 2.1)", E term.
- A111. Self-similarity law (L2923-2930): "the slots blocked by BOTH gear q_i and gear q_j are four arithmetic progressions mod d = q_i q_j, and under t |-> (a-c)/d each of them, seen by the gears below q_i, is AGAIN A TWO-TEETH MACHINE".
- A112. research/cw_transfer.py (L2935-2937).

Harvester r23 (L3018-3182)

- A113. Theorem 2E and its tool (L3031-3040): "the CONSTANT-FREE Selberg Lambda^-Lambda^2 sieve, FRIEDLANDER-IWANIEC OPERA DE CRIBRO THEOREM 7.7".
- A114. Nested upper-tail truncation (L3060-3062): "nu(d restricted to primes above z^{alpha_j}) <= H_j, nested, with H_j = 2h_j+1 for the lower sieve and 2h_j+2 for the upper".
- A115. Theorem 3E (L3073-3077).

Mechanic r23 (L3261-3426)

- A116. Deletion ladder and deletion-ladder bound (L3293-3296; L3363-3366): "F_{r+1}(M) <= F(M + r more gears) - r new gears buy r rungs of the F_j ladder, one designated kill each".
- A117. Lap-phase transfer (L3301-3306): "A window of the machine r GEARS AHEAD is a window of THIS machine plus r free CRT phases; requiring the endpoints and the marked openings to survive makes the correspondence EXACT."
- A118. Exact all-depths criterion ladder (L3322-3336): "Row 'M -> q'' is max_J Q_J(M; 2u'(q')) against F(M) + q'".
- A119. Kill-pattern dictionary construct (named) (L3388-3394): "the right version enumerates by KILL PATTERN rather than by tuple".

Round 24 lanes (L3428-3862)

- A120. Theorem (P1) and problems (P2), (P3) (L3545-3547, L3558-3561): "(P2) Rankin/FGKMT layering ... and (P3) the paired-Iwaniec upper question".
- A121. Theorems 2E', 2E'' and N_pre (L3570-3575): "N_pre = prod_{p<p_0}(p - omega(p))".
- A122. decide_direct completion LP (L3653-3655): "ONE completion LP (block distributions + per-position strictly-interior completions, maximising the interior margin - decide_direct in cw_consistent.py)".
- A123. STAR-3 (L3727-3730): "triple blocks tying gear 5's phase across all pair terms - class built this round, float-only, never measured".

## b. EXACT LAWS

Status words are the document's own (kernel name / proved / verified / measured with range and exceptions).

SUMMARY state after round 24 (L1-216)

- B1. `theorem D_23_29 (n : N) : Machine29.g29 n <= 34 + 29` - kernel, proofs/Machine23Scan.lean; "qsliceIdxAll is [propext] ALONE; the rest standard three. BUILD GREEN AT 1372 JOBS, zero sorries, no native_decide" (L57-61). Called "a FIFTH (D) rung landed hypothesis-free in the kernel" (L8).
- B2. Two-gap statement "F_2(M) <= F(M) + q'" - "measured exact at all seven full-period machines with slacks +9, +12, +12, +17, +24, +19, +27 (m11..31)" (L35-36); 7 of 7, no exception.
- B3. R55 negative half - "both machine-free suppliers of the two-gap fact saturate at 2F ... the corridor layer-0 column equals 2F or 2F-1 row-for-row. Over budget from 19->23 on." (L31-35); summary header calls it "negative proved" (L7).
- B4. Survivor identity (A3) - "Verified exact at every full-period step against the independent pair census (16, 25, 31, 39, 55, 68) - 6/6" (L39-41).
- B5. "A_4 certifies the NEXT step's two-gap budget at every step; A_5 restores exactness where A_4 is loose (39, 55, 68 exact) - A_5(23) delivers the literal R53 integer F_2(29) = 55 WITH NO MACHINE-29 SCAN" (L42-44); status: stated in manager-filed text, gate "twogap_table.py ... GREEN" (L14).
- B6. CEGAR counts - "181/90/955 queries certify (D) at 19->23 / 23->29 / 29->31; edge-only controls stall at exactly the 2F wall. Slack sweep: every U <= 74 certifies, U in [75,85] stalls at U" (L45-48); measured.
- B7. "LP(MF_m) = the max-plus closure EXACTLY (12/12 at all seven steps, integer-equal)" - stated "BY THEOREM" (L79-82; L3438-3445); lane-verified, "NOT MANAGER-VERIFIED" (L25-27).
- B8. Covering level-2 LP exact at m11/13/17 with "exact rational duals 479/1152, 1041/2081, 1673/19767"; "BREAKS AT m19 (L* = 27 vs F = 25), and PSD does not repair it" (L82-85; L3453-3463). The PSD statement at L = 26 is "numerical, flagged" (L3459-3460).
- B9. Vacuity ratios L*/F "1.000, 1.000, 1.000, 1.080, 1.647, >= 1.721 at m11..29" (L85-86; L3464-3466); measured, m29 a lower bound ("cap hit").
- B10. Norm-cliff envelope constant "identically 2^osc(h)" (L87-88); "one line, verified exact at m11-17 with the tight h" (L3471-3473).
- B11. "N_3(37->41) = 3052 and N_4 = 0 exactly" (L94-95; L3761-3764) - two methods (full-period scan sum, CRT+SAT enumeration); word inventory "(14,41):1525 (41,14):1525 (27,41):1 (41,27):1".
- B12. "A_kill(43->47) >= 3 (5 realised words incl. double-padded (47,47)), A_kill(47->53) >= 3 (11 realised incl. (53,53) ...)" - decided so far; restoration thresholds "k_max <= 5 restores 43->47 (fails at J=7 only), k_max <= 4 restores 47->53 (fails at J=6,7)" exact (L95-98; L3765-3774).
- B13. Machine-37 opening count: "their counts sum to prod(q-2) = 217,929,355,875 EXACTLY" (L100-101; L3783-3785); same closed form "gives 7,952,175 at m23, 214,708,725 at m29 and 6,226,553,025 at m31, each of which matches its scan EXACTLY" (L3401-3403).
- B14. Dictionaries "m23 (15,696) and m29 (45,854) 4-tuples double-derived byte-identical"; transfer "certified SUPERSET ... (0 tuples missing at both validation steps, inflation 4.15x/6.21x), 31->37 superset delivered (2,435,140 tuples)" (L104-107; L3814-3824).
- B15. "F_3(41) = 110 EXACT and F_3(43) = 125 EXACT (first computations)" (L108; L3800-3805; L3829-3833), witness for 125 at "k = 585,018,519,787,775, gaps [30, 28, 67]".
- B16. "THEOREM (P1) h_2(P(z)) >= (1.349+o(1)) z log z" - theorem; "certificates sieve-verified at z = 13..1e5" (L130-133; L3545-3550).
- B17. "EXPONENT 19 -> 17 FREE (Thm 2E', pre-sieve 2 and 3) -> 15 AT CONSTANT COST 135 (Thm 2E''), and 15 is PROVED THE FLOOR of FI 7.7 at kappa = 2 (s* -> 14.169 as K -> 1)" (L128-129; statements L3573-3577).
- B18. Selberg constant "exactly 19/36" by "exact-rational re-derivation (a = 1/4, d = -7/72 ...)" (L125-127; L3530-3534).
- B19. "W*_indep(17) = 30" and "W*_indep(19) = 36 EXACTLY (35 feasible, 36 infeasible, 661 s bisection ...)" (L22-24, L143-145; L3614-3624); exact LP certificates.
- B20. Composition: gaps "FLAT at 1.000/1.273/1.278/1.320"; certificates "562/1,456/3,303/8,179 ops"; "the composition certifies width 33 where NO degree-2 cut certificate of any kind exists" at m19 (L153-157; L3704-3722).
- B21. "the row cuts the uniform product measure THROUGH MACHINE 37 (+3.46/+3.27/+2.01/+0.41 at m23/29/31/37; lost at m41)" (L158-160; L3684-3686 "exact E_u[f]").

Established laws (L436-452; heading says "session-proven unless marked measured")

- B22. "Horizon theorem: gears < y decide the open interior (y, y^2) exactly; top gear's unique acts are boundary only. Layer law: one layer's novelty = {y^2} + {y*c : c prime in (y, y'^2/y)}." (L437-438)
- B23. "Composite root law: every squarefree product of set gears acts unshadowed exactly once per window (its own value), if it fits. Root ordering: shadow < q^2, square, then coprimes." (L439-440)
- B24. "Necessity law: gear q needed iff it owns a pseudo-twin (root kill beside a prime) in window. Square gate: q^2-2 primality (prime at 5,7,13,19,29,37,43,47)." (L441-442)
- B25. "h(L) >= d proven for L = 1,2,3 at every y (k-frame); kappa(2) limit = 2 - (11/3)C = 0.5448." (L443)
- B26. "Deletion spacing (q+-1)/3; span law >= floor((k-1)/2)*q; chain condition verified (predictions 18/25/34 exact); fuel words rare (k=4 first at y=29, word (10,21,10))" (L444-445).
- B27. "Measured at scale: in-window max stride ~ 0.47*log^3(member)/6 slots; stride/window collapses 2.1e-2 (y=101) -> 6.0e-7 (y=100003, members to 1e10). 27.4M twins generated+verified." (L447-448) - measured.
- B28. Teeth law (A22) and "u'-column doubling = the twin sequence itself" (L449-450).
- B29. Reduction A "kernel-checked equivalent to the conjecture" (L451-452).

Lateral r22 (L461-577)

- B30. "THEOREM: b = 1 - (x)e_q reshapes to J - x y^T, so rank(B) = 2 EXACTLY at every cut, every machine (rank(exposure) = 1); same for BS. Asserted over ALL bipartitions at m11/13/17." (L476-478)
- B31. "THEOREM (merge cut) ... rank_n = [n < F_old] + #singletons + #literal pairs <= 2n+1. Measured == predicted at EVERY row, m11-23." (L479-482)
- B32. Measured: "rank_n <= min(2^n, d1, d2)"; fixed corridor cut {5,7} "peak rank is 15, 26, 33, 35 at m13/17/19/23"; "TR_low = 6, 17, 54, 161, 326 at m11/13/17/19/23" (L484-492).
- B33. "PATH-DECOMPOSITION THEOREM ... spec(A) = union over g with multiplicity W_1(g) of {2cos(pi j/(g+1)) : j = 1..g}. Verified: dense eigvalsh at m11 to 1.3e-15; path bookkeeping asserted at m13-23." (L502-506)
- B34. "#DISTINCT levels = |Farey(F+1)| - 2 = sum_{b<=F+1} phi(b) = O(F^2) - 21/45/119/211/383/603/1085/2455 at m11..37"; "measured s_min/s_mean = 0.476, 0.386, 0.340, 0.333, 0.328, 0.321 descending to 3/pi^2 = 0.30396, P(s<0.1 mean) = 0 exactly, <r~> = 0.703" (L507-512).
- B35. lambda_2 closed form (A27): "THE WHOLE SPECTRUM IS A MOEBIUS IMAGE OF THE e-TH ROOTS OF UNITY"; "One modelling step (slot independence)"; measured vs closed form at m11-23 "|l2| 0.9849/0.9634/0.9396/0.9125/0.8859 vs 0.9773/0.9487/0.9205/0.8900/0.8614" (L520-533). Pre-registered m29 prediction confirmed at L1771-1774 ("0.8617 at +49.15 deg").
- B36. Pre-registered "arg B(5,1) IDENTICALLY zero" in that model - "FALSE: it spans 90 deg over the parameter" (L543-549).

Harvester r21 (L579-635)

- B37. "(i) ELEMENTARY, complete proof + exact constants: j_2(p_n#) <= 2*3^(n-1)/V_n + 1, explicitly < 3^(n+1) (log p_n)^2 for n >= 3" (L586-588).
- B38. "(ii) POLYNOMIAL by the fundamental lemma (dimension 2): j_2(p_n#) << p_n^(beta_2+eps), beta_2 < 4.45 (DHR/Blight)" (L590-591); improved "to the DHR value 4.266" (L2170-2171).
- B39. "(iii) j_2(p#) >= j(p#) via b-a = p# (exact collapse, verified)" (L592-593).
- B40. Cap law: "the exhaustive 272-lift extension value set is exactly {81,84,87} = {75+6, 75+6+3, 6+75+6}"; "THE 9 = 96 - 87" (L604-607); holds "only under observed non-collision conditions" (L2259).
- B41. "IDENTITY (proved, 2 lines, asserted q < 2000): c_q(g) = q - nu_q({0,2,6g,6g+2})" (L615-617); kernel at four gears: `local_factor_5/7/11/13` (L1906-1908); identified with Holt's q - nu_q(s) (L2140-2141).
- B42. "PINCH THEOREM (proved via depth-sum identity + union bound; sieve-verified machines 13/17/19, g<=26): N2 - sum_t N3 <= n_g <= N2" (L617-619); "n_5/n_4 -> 3.150, pinched [3.06,3.22] at y=1e6" (L622).
- B43. Paired transfer eigen-analysis: "diag(q-2j-2) + superdiag(2j) generically (sporadic 6.9% at +17); eigenvectors (-1)^(k-j) C(k-1,j-1) - q-INDEPENDENT Pascal ... (exact rationals, q up to 997)" (L623-627).
- B44. "the r20 recursion upgraded to the FULL WORD CENSUS: exact for 6714 + 10489 words at two rungs" (L627-628).

Lateral r21 (L637-707)

- B45. Pole-phase law: "126 = 90 + 36 = arg(omega/(1-omega)), omega = e(1/5)"; "arg B: +3.6 -> -0.3 deg over machines 11..37"; "plus a proved real-total sum rule over all window depths"; "Closed-form predictor reproduces every measured phase to +-1.5 deg (gear 7 +-2.5)"; "HONEST LIMIT: in that model the phase is a PLATEAU, not a pin" (L643-656).
- B46. Unitaries "are exact CLOCKS (single cycles, spacing delta(s-1)) - rigid extreme, proved"; Hermitian circulant "<r~> = 0.3862 at m31 vs Poisson 0.38629 / GUE 0.6027"; "EXACT degeneracy law: full-spectrum ties = P - prod(q+1)/2, exact at 11/13/17" (L661-668).
- B47. Moment LP slack: "67.6 (m13) -> 4.3e10 (m41) at W = F, and 112 -> 1.6e10 at the (D) thresholds F_old + q' + 1" (L674-677).
- B48. Pruned IE: "F = 11/18/25/34 at machines 13/17/19/23 recovered from position laws alone, no scan, with only 397 / 5.3e3 / 4.6e4 / 5.8e5 nonzero subsets"; "Bonferroni certifies NOTHING short of full depth (k* = max depth + 1 at all four)" (L679-684).

Constructor r21 (L709-786)

- B49. Two-teeth kill spacing law "proved and reproduced": "T1 the tooth-difference residues ARE the literal letters {2u', q'-2u'}; T2 spacings = 0/+-2c mod q'; T3 nonzero signs STRICTLY ALTERNATE (padded transparent); T4 min 2u'; T5 FUEL-SPAN LAW k <= 1 + span/(2u') <= 1 + 3span/(q'-1)" (L716-720); kernel: proofs/TwoTeeth.lean (L1633-1642), "Script-verified for every prime gear 5..199 first".
- B50. "MEASURED M1: realized spacing values are EXACTLY {2u', q'-2u', q'} - never 2u'+q' or 2q', which the residues admit - all six steps (29->31: 7,815,766 / 205,068 / 4,180 ...)" (L720-722); "M1 (the exact-VALUE law) stays measured ... but at 19->23 the value law IS kernel-checked (merge_alphabet)" (L1643-1644).
- B51. Sum splitting identity (A39); "Merge law, word grammar (A), padding count (C), fuel-span cap: corollaries of one identity" (L726-730).
- B52. Counting boundary: "the 2-point relaxation admits the INFINITE alternating word from 19->23 on (pairs (8,15)/(15,8) x31 each at m19; triples ZERO), and the truncation arity GROWS (3-point at 19/23, 4-point at 29)" (L730-735); "sharp negative".
- B53. Pattern counter values: "run3(19) = 0, run4(19) = 0; run3(29) = 8 reproduced by pure CRT arithmetic in 14 s ...; run2(31) = 502,708 EXACT" (L755-758).
- B54. "F_3(37) = 97 EXACT (witness gaps [37,23,37]; all S in [98,178] UNSAT)"; "max_j qualmax_j(37;41) = 91 = F(41) EXACTLY - criterion value 91 <= 129, the EIGHTH measured step, equality at 7 of 8, margin 0.93 q'" (L764-770; audit L1240-1247).

Lateral r20 (L788-867)

- B55. "DEPTH-SUM IDENTITY (proved, one line; integer-exact machines 11-29, g = 1..64, zero mismatches): sum_{j>=1} W_j(g) = prod_q c_q(g)"; "COROLLARY: W_j(g) <= prod_q c_q(g) for EVERY depth j" (L793-797). Kernel at m13 both halves: DepthSum.lean, "ALL OF THESE DEPEND ON NO AXIOMS AT ALL" (L1901-1910). Later: "IS his Corollary 1 at that constellation - correct, but not novel" (L2142-2143).
- B56. "kappa(4)=1 EXACTLY at machines 13-29 (integer-exact vs full inclusion-exclusion)" (L804-805); "the 2-parameter kappa law + closed form explains 94.9-98.7% of the histogram's log-variance at machines 19-31" (L808-809).
- B57. DFT: "hat_q(j) = -2cos(2 pi j u/q); verified against FFT at machine 17 over all 85085 frequencies (dev 4e-11)"; "T3 LAW: 3u = (q+1)/2 mod q for every prime q >= 5 (asserted to 100000)" - kernel `LiteralCapTable.tripled_teeth_antipode` (L1062-1064); "hat_5(2) = phi exactly, and for every machine containing gear 5, max non-DC |hat|/DC = phi/3 = 0.539345" (L813-821).
- B58. "The adjacent-gap exclusion law extends to machine 31: ZERO counts in the 6 forbidden mod-5 classes." (L828-829)
- B59. Flank-sum corridor law: "0 of 1225 (s,T) classes are blocked ... (checked against all 47 census word-steps ...). Yet 51.6% of individual (gL,s,gR) mod-35 SPLITS are blocked" (L845-848).

Harvester r20 (L869-936)

- B60. Why-13 events: "the Conjecture 6 slack is quantised mod 6 and attains its minimum admissible value ONLY at p = 5 (slack 2) and p = 13 (slack 6) through 73"; "margin falls at ALL 6 twin steps >= 13, rises at ALL 5 gap-6 steps, gap-4 mixed (3 up 2 down)"; "r = Delta(maxF)/q' = 3.231 at 11->13, the only step > 2.6 of all 18" (L875-883).
- B61. Budget events: "fixed differences with single-step increments 3.231 q' (e=344, 11->13), 3.947 q' (e=1,532,627, 17->19, 54->129), 4.435 q' (e=107,207,699, 19->23, 81->183) EXIST" (L889-891); "measured, verified by direct construction".
- B62. Twin percentile: "twin attains the family max only at y = 7; extreme = 1.34x-2.27x twin, median 1.70x"; "coprime-class strictly-below 13.3% (13) / 21.3% (17)" (L896-900).
- B63. Paired Holt recursion "VERIFIED EXACT for every gap value at 4 rungs"; "length-j word survival is q'-2j-2" (L909-913).

Constructor r20 (L938-1001)

- B64. R39: "EXACTLY: F(M+q') <= max(F2, max_j qualmax_j) ... Measured 7/7 steps 11->13 .. 31->37; the criterion value EQUALS F(M+q') at 6 of 7 (slack 2 at 23->29)" (L943-949). Kernel form: `newgap_le_max`, `D_of_qualmax` in proofs/MergeLaw.lean (L1603-1610).
- B65. "machine-31 FULL spectra F_j = 58, 68, 85, 90, 92, 97"; "qualifying runs 502,708 / 508 / 0 at depths 2/3/4"; "the complete k=4 fuel inventory of machine 29: exactly 8 windows, all permutations of {10,10,21}, window sums 47-55 vs budget 74" (L950-954).
- B66. Renewal ladder "exact CRT closed form, no period scan"; "p_5(37) <= 3.4e-2, p_6(37) <= 9.8e-3"; "NO zero certificate reached" (L956-965); labelled "rigorous".
- B67. "there is NO spectral gap: the renewal operator is a permutation"; "F(M) = nilpotency index of BS, and the qualifying-gap map A_V is nilpotent of index 2,2,2,3,3,4,4 at machines 11..31 (fuel cap = nilpotency index; verified by operator iteration)" (L968-972).
- B68. "the AGGREGATED chain is NOT MARKOV: the exact one-step transfer matrix over-predicts deep qualifying runs by GROWING factors (x49 at machine 29 depth 3: predicted 391 vs exact 8; x4.4 at 31 ...)" (L972-975).
- B69. Tropical: "F_j <= longest path in the pair-support graph - exact at j=2, lossy from j=3; the V-subgraph is acyclic at machines 11-17 ... but cyclic from 19 on" (L984-986).

Formalist r20 (L1003-1082)

- B70. LiteralCapTable.lean (kernel): `cap_table_maximal`, `cap_table_realized`, `literal_chain_le_capC`, `word_length_lt_capC`; "{2: 24 classes, 3: 4, 4: 14, 6: 6} ... NO class has cap 5 (no_cap_five)" (L1011-1019).
- B71. Spectrum.lean (kernel): `qualifying_of_word`, `alphabet_ge_floor` "2u' <= q'-2u'", `padded_ge_floor` "2u' <= q'", `merged_le_of_qual_flat_all` "Q_j <= F + q' AT EVERY DEPTH gives (D) for every floor-respecting word of every length", `merged_le_of_corrected` (L1025-1035).
- B72. Machine19 (kernel): "F_k(19) = 25, F2_k(19) = 31, and NEW: F4_k(19) = 38 (quad_sum_le ...)"; `alpha1_certificate` "(9F2 <= 9F + 4q', 279 <= 317)"; `lemma1_at_19`; "Machine19.sliceAll ... depends on [propext] ONLY" (L1007-1008, L1037-1043).
- B73. `spectrum_four`, `spectrum_four_flat`, `D_of_shallow_word` (kernel) (L1049-1054); measured "Q_4(19) = 37, Q_5(19) = 38, Q_6(19) = 0" (L1056-1058).

Mechanic r20 (L1084-1181)

- B74. "F(2,53) = 435 EXACT"; "F(37) = 88 exact"; "supply(37,41) = 61,460; z>=2 = 0"; "THE STEP RECORD 37->41 IS 91, carried by a k=3 z=1 PADDED run (3,044 of them)" (L1086-1091).
- B75. "ZERO k>=5 tuples to depth 8 - the r17 pre-registered test CONFIRMED"; "NO L=15 (48 L=13s, 5 L=14s; expectation 0.52 ...)" to member 1.2e13 (L1093-1096).
- B76. "F(41) = 91, holes {84, 87, 89} (ladder of hole counts 11..41: 0,1,1,2,1,2,3,13,3 ...)"; "F_2(37) = 90 exact" (L1107-1110).
- B77. "Maximal-gap ADJACENCY refuted at 31, 37, 41 (was y <= 23)" (L1111).
- B78. "N_4(37->41) = 0 and N_4(41->43) = 0 by exhaustive refutation of all legal words - k_max = 3 at both steps" (L1112-1113).
- B79. "THE FIRST DOUBLE-PADDED RUN EXISTS: word (43,43) at 41->43, witness k = 116,431,845,582"; "gap 86 = 2q' also occurs" (L1114-1117); "exactly 4 (43,43) pairs per period" (L1517-1519), count confirmed "COUNT = 4 EXACT per period ... CROSS-CHECKED BY THE MIRROR LAW" (L3372-3375).
- B80. Corridor resonance - "new law, measured": autocorrelation series at m29 (L1124-1125); "big-gap left endpoints are PINNED mod 35 (invariant core {10,12,18} at all five machines; exact four-way ties at m17/m19) and their slot-separation autocorrelation peaks EXACTLY at 35/70/105 (up to x4.4 at 70)" (L1126-1129).
- B81. "the process is NOT k-step Markov for k <= 4 (exact factorisation TV 0.15/0.13/0.09/0.08 at m29)" (L1131-1133).
- B82. Lag-1 transfer matrix "|lam2| = 0.6273, 0.5959, 0.5722, 0.5583, 0.5515, 0.5462, 0.5425 (m13..m37)"; "convergence to phi/3 is CONJECTURED on 7 exact points, no fit" (L1137-1142).
- B83. "c_q(g) = inverse transform of the exposed-set power spectrum (376 checks, 0 mismatches); corridor census = c5*c7 = product-spectrum inverse DFT (35/35)" (L1143-1145).
- B84. "p_m/p_1^m at m=3 is 0.15-0.32 (x3-x6.7 deficit) and x18-x190 at m=4-5, stable across 23..37" (L1152-1154); measured.

Mechanic r21 (L1183-1592)

- B85. "cap F_3 <= F_2 + F_1 = 90 + 88 = 178 (theorem)" (L1192).
- B86. Full-period scan "F_j(37), j = 1..6: 88 90 97 105 113 120" (L1253); stands "unconditionally" after junction check (L3794). Period sums "N_1 = 214,551,930,429, N_2 = 1,688,714,780, N_3 = 3,052, N_4 = 0" (L3787-3789); the r21 line "N_1..N_4 = 110,467,008,914 / 869,473,543 / 1,579 / 0" (L1258) was "THIRD-RANGE-ONLY" (L3787-3788).
- B87. "run_3(31; V(37)) = 508 CERTIFIED COMPLETE ... (12,12,25):139, (12,25,12):188, (25,12,12):139, (12,25,25):7, (25,12,25):28, (25,25,12):7"; "run_3(37; V(41)) = 8 EXACT ... Sole realized word: the padded palindrome (14, 41, 14), span 69" (L1263-1273).
- B88. Machine-31 corridor-phase census: depth-3 V-runs exact 508 vs models "independent 39,072.91 x76.9 ... HYBRID mod 385 683.07 x1.35"; "|lambda_2| = 0.836951 ... at mod 35, and 0.998581 ... at mod 385"; "Depth-4 V-runs: exact 0 vs hybrid 0.52-0.58" (L1276-1299).
- B89. Machine 23 full period: "F_j(23), j = 1..8: 34 39 50 58 65 77 83 88"; "Q_j(23; a=10), j = 3..8: 43 50 55 60 0 0"; "longest run of consecutive gaps >= 10: 4"; "max over ALL depths j >= 3 of Q_j = 60 <= F + q' = 34 + 29 = 63, margin +3" (L1304-1308); independently re-derived by Formalist (L1853-1857).
- B90. Corrected C13 qualifying-spectrum table: "WRONG IN FOUR OF ITS SEVEN ROWS", corrected rows at L1320-1327; "The CRITERION column is intact at all seven rows (+4, +10, +9, +10, +13, +3, +9)" (L1337-1338).
- B91. Frame identity "F_adjacent = 3 F_slot" - "6/6 MATCH"; "F(43) = 103 EXACTLY and F(53) = 145 EXACTLY" (L1419-1428); "v = 102 is a HOLE BELOW F(43)" (L1441-1442).
- B92. "machine 41: arg H_5(1) = +125.70 deg, |H_5(1)|/H_0 = 0.16998; machine 43: arg H_5(1) = +125.76 deg, |H_5(1)|/H_0 = 0.16199"; "arg H_5(1) at machine 31 = +125.77 deg" full period (L1468-1480).
- B93. Record multiplicity "12 20 20 4 2 4 [2] [4]" at machines 13..41; "m23 = 4, m29 = 2, m31 = 4 all reproduce the SAT ladder exactly"; mirror law "Verified at machines 13-29 (... ZERO self-mirror gaps)" (L1490-1500); m37, m41 "SINGLE-SOURCE" (L1493-1494).
- B94. "the F_2 maximiser IS the minimum gap 2 abutting a maximal gap 88: 2 + 88 = 90. Both of m37's maximal gaps are flanked by gaps of 2 on BOTH sides" (L1510-1512).

Formalist r21 (L1594-1668)

- B95. MergeLaw.lean (kernel): `interior_gap_mod` "spacings 0/2u'/q'-2u' mod q'", `floor_of_mod`, `newgap_le_max : windowSum g a j <= max F2 Qmax`, `D_of_qualmax` (L1603-1610).
- B96. Machine19Q / Machine23 (kernel): "F_1..F_5 <= 25/31/35/38/47", `no_big_run` "(no four consecutive gaps all >= 8: Q_6(19) = 0 ...)", `qual_bound_all : Q_j(19) <= 47 for EVERY j >= 3`, `D_of_word`, `opSeq_surj`, `g23_le : every gap of machine 23 <= 47`, `D_at_19_23 : every gap of machine 23 <= 25 + 23`, `merge_alphabet` {8,15,23}; "Machine19.qsliceAll ... on [propext] ONLY" (L1598-1599, L1614-1629).
- B97. TwoTeeth.lean (kernel): `kill_spacing` "spacings in {2u', q'-2u'}", `kill_period` "consecutive spacings sum to exactly q'", `kills_gap_ge` "ANY two kills >= 2u' apart", `fuel_le : k <= 1 + span/(2u')`, `gear_side` from "6u' = q' -+ 1" (L1633-1642).

Constructor r22 (L1670-1807)

- B98. Arity table, "all exact and full period" (L1682-1686): machines 11..41, A_res "2 2 2 3 3 4 4 4 -", A_kill "2 2 2 3 2 4 4 3 >=3", A_relax "1 2 2 3 2 3 4 3 2", litcap "2 2 2 4 3 4 6 2 4". "its LITERAL part is capped by litcap(q' mod 210) <= 6 forever (proved, R20) and only the PADDED part is uncapped" (L1691-1692). At m41 "the two literal 2-words (14,29) and (29,14) are both EXACTLY ZERO, by CRT pattern count" (L1689-1690).
- B99. T3 filter cross-check, five machines: "killable run_j == N_{j+1} at m19 (62 = 31+31 ...), m23 (0 of 288), m29 (4 of 8), m31 (216 = 188+28 of 508), m37 (0 of 8 ...)" (L1696-1701).
- B100. "ALSO PROVED: the OVERLAP LEMMA (run_{m+1} = 0 unless two realized m-words overlap) gives run_4^res(37) = 0 ...; and the SPAN CEILING A_res <= min{j : F_j < 2u' j} (from T4 + F_j), true at all eight machines but loose by ~2x" (L1702-1705).
- B101. Kleene identity "F(M + q') = L^T (x) K* (x) R" - "an IDENTITY, verified exact at every scannable step 11->13 .. 29->31" (L1713-1716); "K is nilpotent with index = A_kill"; "its m-th layer is exactly qualmax_{m+2}" (L1720-1722); "Corollary ... (D) at alpha = 3 holds IFF there is a potential h with (C1) ... (C2) ... (C3)" (L1723-1725); "h is always the LEAST super-solution (every state tight)" (L1728-1729).
- B102. Bounded-state table (L1736-1739): 19->23 value-only "CYCLIC (vacuous)", (ph 35, val) "45 certifies"; 23->29 "60 certifies"; 29->31 "99 FAILS +25 / 99 FAILS +25 / 91 FAILS +17" vs budget 74. "THE VALUE-ONLY ABSTRACTION IS CYCLIC EXACTLY WHERE A_relax >= 3 (m19 and m29 here)" (L1741). Overturned for richer state at L2524-2545 (B131).
- B103. "lambda_2 = phat(1)": "the closed form nails the ARGUMENT (error 0.13-1.06 deg at m11..m29 ...) and understates the MODULUS by a remarkably stable 0.0237/0.0253/0.0268/0.0278/0.0282"; "lambda_2 is fixed by the MEAN GAP and the GAP VARIANCE alone" to 0.1-1.5% (L1756-1765).

Formalist r22 (L1809-1927)

- B104. Hypothesis-free (D) ladder (kernel, proofs/Ladder.lean): `D_at_11_13` (criterion max(11, 20) = 20, budget 20, margin "0 TIGHT"), `D_at_13_17` (26 vs 28, margin 2), `D_at_17_19` (35 vs 37, margin 2), `D_at_19_23` (47 vs 48, margin 1), collected as `Ladder.D_ladder` (table L1823-1829); "Machine11.qasm and Machine13.qasm (whole periods) depend on NO AXIOMS AT ALL; Machine17.qsliceAll on [propext, Quot.sound]" (L1837-1838).
- B105. Hypothesis-explicit (kernel): `Ladder.D_at_37_41`, `Ladder.D_at_23_29`, `criterion_arith` "(no axioms)" (L1847-1852).
- B106. Potential form (kernel): `Potential.D_of_potential`, `Potential.merged_le_of_potential`; Potential19 exhibits h19: "(C2) holds with EQUALITY in every branch and its deepest branch is exactly no_big_run (Q_6 = 0); (C3)'s four cases are exactly F_2, F_3, F_4, F_5 <= 31, 35, 38, 47" (L1880-1890). "NOT formalised, deliberately: the Kleene identity itself ... and the CONVERSE" (L1894-1896).
- B107. Measured: "at m11 it first bites at depth 5 (F_5 = 23 > 20, Q_5 = 20); at m17 at depth 6 (F_6 = 40 > 37, Q_6 = 34)" (L1840-1845).

LP-duality thread r22 (L1929-2045)

- B108. "max coverable width = F(M) - 1 EXACTLY" (L1941). Exact integrality gaps: "machine 11 W* = 8 F = 7 gap 1.143 ... machine 13 W* = 21 F = 11 gap 1.909 ... machine 17 W* = 31 F = 18 gap 1.722 ... machine 19 W* = 37 F = 25 gap 1.480" (L1949-1952); re-scoped in r24 as "KOUNIAS-FAMILY thresholds" (L3626-3627).
- B109. "W*(19) = 37 = F(17) + 19, so F(19) <= F(17) + 19 - (D) AT THE 17->19 STEP, from 37 rationals, no machine-19 period. Verification 1,480 rational operations ..." (L1957-1959); kernel: `F19_le_37`, `D_17_19_lp` in CoveringCert.lean (L2722-2726). "Also proved at 7->11. MISSED BY EXACTLY ONE at 11->13 (W* = 21, budget 20), by 3 at 13->17, and by a lot at 19->23 (90 vs 48)." (L1960-1961)
- B110. Pair visibility: "q_a q_b > 4W => the pair is INVISIBLE. Asserted exhaustively. At W = F the level-2 LP sees 0 of 6 pairs at m13, 1 of 10 at m17, 3 of 15 at m19, 6 of 21 at m23" (L1967-1969); later "an ARTEFACT OF THE MISSING CONSISTENCY ... The theorem is still true as stated" (L2848-2852).
- B111. Sharp degree test, exact: "degree 1: bites at 11, VACUOUS from 13 ...; degree 2: bites at 23, VACUOUS from 29, 31, 37; degree 3, 4: still bite at 37" (L1978-1980).
- B112. Degree law (aggregated): ceilings "l=1 at 13, l=2 at 19, l=3 and l=4 at 151, l=5 and l=6 between 3000 and 5000, l=7 and l=8 beyond 12000"; "about 2*S1(y) ~ 4 log log y - UNBOUNDED" (L1987-1990). Status as stated: "established for l = 1, 2 only; for l >= 3 it rests on the aggregated relaxation, which is a lower bound, not a proof" (L2043-2045).
- B113. Chain-slope identity "(asserted)" and "a rigorous death machine for every depth-t chain: t = 1,2,3,4,5 die from y = 53, 277, 1553, 13997, 156131" (L2001-2005).

Mechanic r22 / r23 early posts (L2047-2122, L2266-2341)

- B114. Marked spectrum, corrected: "Q^[J](old) = Q_J(new) EXACTLY, at every depth, at all FIVE computable steps - 30 of 30 entries" (L2300-2301; corrected table L2288-2298); "R0 = R1 = R2 = Q_J(new) at all five steps" (L2311). The r22 version "22 of 22 CHECKS ... EQUALITY in 14 of 22" (L2066, L2079) is retracted as "the bug's shadow" (L2302-2303).

Harvester r22 (L2124-2264)

- B115. "THEOREM 3 (Brun pure sieve, elementary, no implied constant): for every odd K with R_K < V_n, j_2(p_n#) <= E_K/(V_n - R_K) + 1"; "QUASI-POLYNOMIAL at the optimal K: p_n^{C log log p_n}, C measured in [3.47, 4.16] to p_n = 27449"; "Inequality checked against brute-force survivor counts on 1800 real windows" (L2164-2170).
- B116. "DELTA REDUCTION (proved): for 3 not dividing e, F_e(y) = 3 G(delta)"; "HELD-OUT-GEAR PREFILTER (exact) ... Keeps 64 of 1,616,615 (0.0040%)" (L2187-2192).
- B117. "h_2(19) = 258 REPLICATED exhaustively by a completely different method"; winner ladder "8, 16, 64, 64 at y = 11, 13, 17, 19"; "h_2(23) = 366 REPLICATED ... ladder 8, 16, 64, 64, 128" (L2193-2204).
- B118. Deficit ladder over complete winner sets "9, 18, 36, 0" (L2196, L2215); at 23->29 "ALL 128 winners reach 75, each at exactly the same four lift residues r in {3,12,17,26} = {+-3, +-12} mod 29"; "the fused word is 61 + 12 + 2 = 75, exactly two interiors" (L2209-2213).
- B119. "gives 1, 1, 4, 2 distinct patterns at y = 11, 13, 17, 19 = ZM's nseq EXACTLY" (L2219-2221).
- B120. "EXACT SERIES: n_g = sum_{k>=0} (-1)^k S_k ... truncations alternating (even upper, odd lower)"; "MOMENT FORM S_k = sum_j C(j-1,k) W_j(g) ... Verified by full sieve, machines 13/17, g <= 10, k<=3"; "y_0 = 14, 26, 62, 103, 467, 2609, 42257 at g = 2, 4, 10, 12, 20, 30, 50 with log y_0/sqrt g in [1.305, 1.531]" (L2230-2238).
- B121. "a share y^2/P_y = exp(-(1+o(1)) y) - 2.2e-4 at y=19, 1.1e-9 at y=37, 2.6e-34 at y=101" (L2243-2245).

Lateral r23 (L2343-2504)

- B122. "JORDAN = GAP HISTOGRAM ... rank(N^n) = sum_g W_1(g)(g-n)_+ (the histogram tail sum), #blocks of size L = W_1(L), largest block = F. Exact integers at m11/13/17/19" (L2352-2356); called "A THEOREM" (L2351).
- B123. "||N^n||_op = 1 for n < F and 0 after"; "w(N) = cos(pi/(F+1)) EXACTLY ... (checked two-sidedly m11-19 ... to 1e-9)"; "r_eps = eps^(1/F)(1+o(1)); recovered exponent 25.005 at m19 for eps = 1e-24" (L2365-2373).
- B124. Potential certificate: "F <= 1 + osc(h), and it is TIGHT (h = distance back to the previous opening attains osc = F-1; asserted m11-19)" (L2386-2387).
- B125. "T1 (proved, one line): a potential depending only on k mod m for a PROPER divisor m of P certifies NOTHING" (L2391-2393); "T2 (MERTENS NO-GO, proved, exact rationals): an arity-1 (per-gear) potential exists only if sigma(y) = sum_{5<=q<=y} 1/q < 1/2. sigma(11) = 167/385 = 0.4338 but sigma(13) = 2556/5005 = 0.5107" (L2396-2398).
- B126. Measured arity ladder (L2402-2407): "y=11 F=7 : arity1 23.902 (3.41x), arity2 7.753 (1.11x), arity3 7.000 (exact)"; "y=13 F=11: arity1 INFEASIBLE, arity2 17.980 (1.63x), arity3 11.000 (exact)"; "y=17 F=18: arity1 INFEASIBLE, arity2 37.102 (2.06x)"; "y=19 ... arity2 FEASIBLE ... bound <= 195.5, not the optimum".
- B127. "THRESHOLD LAW (conjectured ...): level r dies at sigma(y) >= r/2, fitting every measured cell ... fits 8 of 8 measured cells" (L2415-2420).
- B128. "MOMENTS REDUCE: tr(A^2t) = sum_L m_t(L) r_L ... (verified exactly t=1..6 at m11)" (L2435-2437).
- B129. "the longest run of consecutive NEWLY-blocked slots is exactly 1 at every step 11->13, 13->17, 17->19, 19->23, so lambda_max(Delta) = 1 and the bound is 2.848/2.932/2.973/2.985 > 2" (L2440-2442).
- B130. "lambda_2 = q-hat(1/e) = sum_n q(n) e(n/e) TO 1e-5" with residuals at m11/13/17/19 (L2448-2451); step law "mean is EXACTLY 1/rho at every machine (CRT identity ...)"; "q(1) = avg over r in E of prod_{q not | m} c_q(d(r))/(q-2) ... verified to 2.2e-16 at m11/13/17/19" (L2465-2470).

Constructor r23 (L2506-2665)

- B131. A_m table (L2534-2541), full period, "Sound at every m, non-increasing in m": "A_4 ... is EXACT AT ALL SEVEN SCANNABLE STEPS" (L2544-2545); "A_3 + phase 385 CERTIFIES at 29 -> 31 (72 <= 74)" (L2543-2544); "A_m is nilpotent exactly when m > A_relax(M) (R45), agreement 7 of 7" (L2547-2548).
- B132. At 29->31: "qualmax_{k+2} = 55, 58, 55, 55 and Q_{k+2}(29;10) = 55, 65, 68, 71" (L2559); J=5 inventory four windows "at addresses 858111062, 220171102, 672200337, 406081827" (L2560-2562). At 31->37: "the depth-3 inventory is 216 windows, 188 of (12,25,12) and 28 of (25,12,25)"; "Q_J(31;12) = 68, 85, 90, 91, 90, 88, 0 for J = 2..8, so max_J Q_J(31;12) = 91 <= 95" (L2574-2578).
- B133. "SANDWICH LEMMA (proved) ... Q_J(new) <= Q^[J](old) <= max_{j <= J} Q_j(new), so max_J Q^[J](old) = max_J Q_J(new) ALWAYS" (L2587-2592).
- B134. Machine-free bounds "15, 31, 47, 111, 105, 125, 211 against budgets 20, 28, 37, 48, 63, 74, 95 - certifying only at 11 -> 13"; "Layer 0 alone ... is 2F or 2F-2 at every step and fails machine-free from 19 -> 23 on" (L2612-2617).
- B135. CEGAR sizing: "the bound falls 125 -> 86 in 13,460 queries and then STOPS"; "Given ONE extra integer, F_2(29) = 55, the bound falls 125 -> 74 and (D) IS CERTIFIED after 6,395 queries, 55 s" (L2623-2625).

Formalist r23 and addendum (L2667-2800, L3184-3259)

- B136. Machine23Q / Machine29 (kernel): `D_at_23_29 (hF2 : SpectrumBound g23 2 39) (hQ : forall j, 3 <= j -> QualBound g23 5 j 60) (n) : g29 n <= 34 + 29` (two hypotheses); `opSeq23_surj`; `merge_alphabet` "the 23->29 merge letters are EXACTLY {10, 19, 29}"; `g29_le : g29 n <= 60` (L2708-2718). Build "GREEN at 1332 jobs" (L2669).
- B137. CoveringCert.lean (kernel): "F19_le_37 : Machine19.g19 n <= 37 and D_17_19_lp : g19 n <= 18 + 19 from THIRTY-SEVEN INTEGERS"; "scaled to integers (denominator 1101) it reads 12489 < 9757 + 2749, margin 17 = 0.14%. cert_signs depends on NO AXIOMS" (L2722-2733).
- B138. PotentialLadder.lean (kernel): `D_of_word_11/13/17`, `potential_ladder`; tail depths "4, 3, 5, 4" (L2737-2748).
- B139. "the chain23 Bool is true at all 7,952,175 machine-23 openings (two independent implementations)" (L2756-2757); measured kernel costs (L2757-2759).
- B140. CoveringCert2 (kernel): `F13_le_20`, `D_11_13_lp`, `F17_le_28`, `D_13_17_lp`, `lp_ladder` (L3193-3200); certificate table (L3216-3219): 11->13 width 20, "20 integers, EIGHTEEN 1s", sum 22 vs max over tuples 21, margin 1, 5,005 tuples; 13->17 width 28, "28 integers, all in [2,5]", 94 vs 92, margin 2, 85,085 tuples; 17->19 width 37, 9757 vs 9740, margin 17, 1,616,615 tuples. Build "GREEN at 1334 jobs" (L3187).

LP-duality thread r23 (L2803-3016)

- B141. Consistent degree-2: "sum of block maxima 660/37 < 664/37 = weighted right-hand side; F(13) <= 20 = F(11) + 13 (D) AT 11 -> 13, PROVED" (L2832-2833); "106 nonzero weights over ONE common denominator (37), 2,868 rational operations" (L2835).
- B142. "At machine 13, width 20, the round-22 shape of the relaxation is FEASIBLE at degree 2, degree 3 AND degree 4" (L2818-2820) - exact rational points.
- B143. Consistent W* (table L2858-2861): machine 11 W* = 7 (gap 1.143 -> 1.000), machine 13 W* = 14 (1.909 -> 1.273), machine 17 W* = 23 (1.722 -> 1.278); "At machine 11 the consistent degree-2 relaxation is EXACT: W* = F = 7" (L2863).
- B144. Rung table (L2875-2882): consistent degree 2 "PROVED" at 7->11 "(9 < 10)", 11->13, 13->17 "(2533/96 < 5081/192)", 17->19 "(258513/8192 < 64637/2048)"; 19->23 "no certificate (1,607 cut rows, 3,836 columns)"; 23->29 "vacuous".
- B145. B(y)/F(y) "Measured exactly at the steps 7->11 ... 37->41 ...: 2.29, 1.82, 1.56, 1.48, 1.41, 1.47, 1.28, 1.08, 1.42" (L2891-2893).
- B146. Self-similarity law (A111): "derived and asserted by brute force (research/cw_transfer.py)"; half-width "v_q = (6 q_i q_j)^{-1} mod q determined and centre s_q free" (L2923-2928).
- B147. CW transfer bounds "F(13) <= 35, F(17) <= 65, F(19) <= 110, F(23) <= 230, F(29) <= 322" (L2937-2938), "checked ... end-to-end against brute force over whole periods".
- B148. "F(29) = 43 exactly - re-verified two ways" (L2983-2985).

Harvester r23 (L3018-3182)

- B149. "THEOREM 2E. For every p_n >= 285, j_2(p_n#) <= 1.0963 x 10^10 * p_n^19 * (log p_n)^10 + 1" (L3031-3032); "K = 3 exact and best possible"; "the bracket only turns positive at s* = 18.308" (L3046-3049).
- B150. Per-band truncation "is not a valid lower-bound sieve (36 explicit counterexamples)"; nested upper tail "TESTED, NOT ASSUMED: 168,400 configurations over 1-3 partition points, ZERO violations"; "0 violations over all 271 non-monotone patterns" (L3058-3066).
- B151. "THEOREM 3E ... j_2(p_n#) < p_n^{9.30 log log p_n} for every n >= 3 (exhaustive exact rationals for 3 <= n <= 168, analytic tail for p_n >= 1009), and the ASYMPTOTIC constant is exactly 2 lambda_* = 7.182242" (L3073-3077).
- B152. "in ODC's beta-sieve ... THE LOWER-BOUND CONSTANT B IS ZERO WHENEVER kappa >= 1/2" (L3102-3104).
- B153. "the truth is h_2 = 6 = p^2-p, so CONJECTURE 6 FAILS BY EQUALITY AT n = 2 and ZM's 'n >= 3' is SHARP" (L3118-3119).

Mechanic r23 (L3261-3426)

- B154. "F(2,47) = 354 and F(47) = 118, EXACT, two methods meeting from opposite sides"; "THE LADDER IS COMPLETE TO 53: F = 25, 34, 43, 58, 88, 91, 103, 118, 145 at y = 19..53" (L3283-3286).
- B155. "(D) AT ALPHA=3 IS DECIDED TRUE AT EVERY STEP THROUGH 47->53, BY ARITHMETIC ALONE ...: 19->23 +14 23->29 +20 29->31 +16 31->37 +7 37->41 +38 41->43 +31 43->47 +32 47->53 +26" (L3293-3296).
- B156. Lap-phase transfer: "R0 = R2 at all six computable steps, 36/36 entries"; r=2 "reproduces machine 31's full-period ladder 68/85/90/91/90/88 from machine 23's period"; r=3 reproduces "F_2 = 90 and F_3 = 97" (L3305-3310).
- B157. All-depths criterion ladder (table L3326-3336): margins +5, +3, +10, +3, +3, +4, +15, +2 for the steps 13->17 .. 41->43; 43->47: max_J Q_J 152 vs budget 150, margin -2, "*** FAILS ***"; 47->53: 177 vs 171, margin -6, "*** FAILS ***". Witnesses "Q_7(43;16) >= 152 at k = 110,350,776,715,218, gaps [35,20,20,17,20,17,23]" and "Q_7(47;18) >= 177 at k = 41,120,916,229,562,503, gaps [14,20,36,19,20,45,23]" (L3341-3342). "Q_J(37;14) = 90, 97, 103, 110, 112, 114" (L3338). Caveat: "CERTIFICATIONS ARE SPAN-CAPPED, FAILURES ARE NOT" (L3407-3411).
- B158. Deletion-ladder bound "proved; asserted at all 32 (M,j) pairs where both sides are known exactly, one attained with equality"; "F_2(41) = 103 EXACT"; "F(43) = F_2(41)" (L3363-3367).
- B159. Machine 31 dictionary: "115,193 realised 4-tuples, 55 distinct gap values, induced 3-tuple 15,019, 2-tuple 1,253" (L3379-3380).

Round-24 lanes (L3428-3862), items not already under B1-B21

- B160. "LEVEL 1 dies exactly at sigma(y) = sum 1/q >= 1/2" on the covering side (L3451-3452); "the exactness margin V(F) collapses first (5/6, 1, 0.169, 0 at 11/13/17/19)" (L3468-3469); m23 "56 vs 34, exact dual 3427/746861 at L = 56" (L3465).
- B161. "Restatement (proved, brute-forced exact at z = 3..13): the paired covering only has to reach the z-ROUGH numbers" (L3542-3544).
- B162. "THEOREM 2E': j_2(p_n#) <= 3.5301e9 p_n^17 (log p_n)^10 + 1 (p_n >= 285)"; "THEOREM 2E'' (p_0 = 13, N_pre = 135): <= 7.2671e11 p_n^15 (log p_n)^10 + 1" (L3573-3575).
- B163. "machine 17, width 28, degree 4 is FEASIBLE, completion re-asserted at every position" (L3656-3657).
- B164. Composition identity "open(r) = W - sum_q S_q(r_q) + sum_{i<j} N_ij(r) ... identity brute-forced at every phase tuple of m11 and m13"; "Soundness asserted at ALL phase tuples of m11, m13, m17 (W=23,28), m19 (W=33,37)" (L3662-3672); full composition "W* = 7/14/23/33" (L3707); m19 width 33 "(22011/512 < 5503/128)" (L3718).

## c. UNEXPLAINED REGULARITIES

Items that the document reports as holding with zero or few exceptions and for which the document gives no mechanism (or says so itself).

- C1. Two-gap statement F_2(M) <= F(M) + q' holds 7 of 7 with slacks "+9, +12, +12, +17, +24, +19, +27" (L35-36); round-25 spine is still "DERIVE THE TWO-GAP LAW" (L187).
- C2. k_max = 3: "Nothing seen contradicts k_max = 3" (L98; "Nothing seen so far contradicts k_max = 3 at either step", L3778); exact k_max = 3 at 37->41 and 41->43 (L1112-1113).
- C3. Double-padded (z=2) shape at three consecutive steps: "(47,47)" at 43->47, "(53,53) - the double-padded chain at a THIRD consecutive step" (L3765-3770); first seen as (43,43) at 41->43 with "exactly 4" per period (L1517-1519).
- C4. Rank peak depth: "the peak-depth law (peaks at 6/8/10/11 vs F = 11/18/25/34 - is peak depth a function of the mean gap?)" (L562-563); and "is rank_n exactly min(2^n,d1,d2) in a range" (L561-562).
- C5. Gear 5 bracket real, gear 7 not: "arg B: +3.6 -> -0.3 deg over machines 11..37"; "gear 7's bracket is NOT real (drifts -3 -> +17)" (L647-651); "why gear 5's bracket is real while gear 7's drifts (reproduced by closed form, not derived)" (L695-696); r22: "the r21 question narrows to 'why does the interior correlation cancel the endpoint phase at p = 5 and not at p = 7'" (L553-554).
- C6. Amplitude law: "|H_5(1)|/H0 = 1.015/mean_gap +- 1%, unexplained" (L658); holds "at both new machines to 0.1% (1.015/mean_gap = 0.17012 and 0.16221 vs measured 0.16998 and 0.16199)" (L1472-1474); still in Lateral's backlog (L172-173).
- C7. "freq-2's pole phase is -18 deg and the measured arg H_5(2) converges to it monotonically (-31.7 -> -5.7, new regularity)" (L649-650).
- C8. "613 cosine-product near-collisions at m31" (L696-697; backlog L173-174).
- C9. M1: "realized spacing values are EXACTLY {2u', q'-2u', q'} - never 2u'+q' or 2q', which the residues admit - all six steps" (L720-722); "stays measured" (L1643).
- C10. "Fuel-as-bridges: per-k records' largest bridged old gap FALLS with k (0.84F/0.80F/0.60F at 19->23)" (L736-737).
- C11. R39 criterion value equals the new record: "EQUALS F(M+q') at 6 of 7 (slack 2 at 23->29)" (L948); "EQUALITY again (7 of 8)" (L1202).
- C12. "kappa(4)=1 EXACTLY at machines 13-29 ... though the per-gear multiplicativity behind it is FALSE for q >= 7 - a cross-gear cancellation, open micro-question" (L804-807).
- C13. "kappa decays smoothly, log-CONVEXLY, slope stabilising ~ -0.16/slot (23/29/31)" (L807-808).
- C14. Qualifying-pair residual: "meas/pred 0.167, 0.30, 0.38-0.42 at 23/29/31"; "The residual shrinks toward 1 with machine size (3 points - watch, not extrapolate)" (L831-836).
- C15. "the 23->29 supply (6) sits below even its own machine's kappa trend" (L841).
- C16. "sporadic 6.9% at +17" in the aggregated paired transfer (L623-624) - the exception is stated, not explained.
- C17. "each added link is ~30x more suppressed than the last" (L975).
- C18. "the R33 lag-2 rebound ... VANISHES at machine 31 (obs 0.71 < 1 vs pred 1.36) - a regime change at padding onset" (L980-982).
- C19. Hole counts "0,1,1,2,1,2,3,13,3 - the 37 explosion heals" (L1108-1109).
- C20. Big-gap left endpoints "PINNED mod 35 (invariant core {10,12,18} at all five machines; exact four-way ties at m17/m19)" (L1126-1128); handed to Lateral as "the pinning classes {10,12,18} mod 35, their exact ties/breaking" (L1172-1173).
- C21. Lag-1 |lam2| "distance to Lateral's golden gap phi/3 = 0.53934 shrinks geometrically (factor ~0.6/machine) ... convergence to phi/3 is CONJECTURED on 7 exact points" (L1139-1142).
- C22. Padded/palindrome shape: F_3(37) "maximiser is a PALINDROME whose flanks are the top gear's own value 37,23,37" (L1212-1213); "29->31's only k=4 word was (10,21,10); 37->41's only depth-3 V-run is (14,41,14) - the padded palindrome again" (L1226-1227, L1274-1275).
- C23. "ZERO self-mirror gaps" at machines 13-29 (L1498-1500): verified, the document gives the condition "2a + F = 0 mod P" but no reason it is never met.
- C24. "Both of m37's maximal gaps are flanked by gaps of 2 on BOTH sides" (L1511-1512).
- C25. A_kill and A_relax "both fall at m23 and again at m37, and A_relax falls to 2 at m41" (L1688-1689); "m41 shows litcap is an envelope, not a predictor (litcap 4, literal 2-word count 0)" (L1694-1695). Called "AN ARITHMETIC FUNCTION OF THE ADDED GEAR" (L1676-1677) with no formula given.
- C26. Span ceiling "true at all eight machines but loose by ~2x" (L1705).
- C27. Value-only abstraction "CYCLIC EXACTLY WHERE A_relax >= 3" (L1741) and "A_m is nilpotent exactly when m > A_relax(M) (R45), agreement 7 of 7" (L2547-2548).
- C28. Kleene potential: "h is always the LEAST super-solution (every state tight)" (L1728-1729); "(C2) holds with EQUALITY in every branch at every machine" (L2744).
- C29. "all five scanned machines have one [a Q_J = 0]: J = 6, 5, 7, 6, 7" (L1891-1892); "THE TAIL DEPTHS DO NOT GROW WITH THE MACHINE: 4, 3, 5, 4" (L2747-2748).
- C30. "WHERE THE QUALIFYING RESTRICTION EARNS ITS KEEP MOVES UP WITH THE MACHINE" (L1840-1845).
- C31. Winner-set sizes "8, 16, 64, 64, 128" at y = 11..23 (L2203-2204) and nseq "1, 1, 4, 2" (L2220).
- C32. "Maximiser persistence is NOT monotone in y - it fails at 17, 19, 23 and returns at 29" (L2215-2216); deficit ladder "9, 18, 36, 0" (L2215) with 2-gap sums "12, 15, 18, 42" (L2214).
- C33. "log y_0/sqrt g in [1.305, 1.531]: y_0(g) = exp(Theta(sqrt g))"; "the square root is not a union-bound artifact" (L2237-2240).
- C34. Fixed-arity certificate quality "1.11x, 1.63x, 2.06x" (L2408) and the threshold law "fits 8 of 8 measured cells" with "its one gap - a sign condition on the ANOVA means" (L2415-2420).
- C35. One arity law across three certificate families: "TWO UNRELATED CERTIFICATE FRAMES, ONE ARITY LAW proportional to sum_{q<=y} 1/q" (L2430-2431); third family L3464-3469. The document names a source ("the divergence of sum 1/q", L2431-2432); whether "the constants agree once both are normalised" is unchecked (L2499-2501).
- C36. "the longest run of consecutive NEWLY-blocked slots is exactly 1 at every step 11->13, 13->17, 17->19, 19->23" (L2440-2442); no reason stated.
- C37. Step-law shape: "q(n)/geometric(n) is SUPPRESSED at n=1 (0.951, 0.919, 0.903, 0.890) and ENHANCED at n=2 (1.494, 1.378, 1.299, 1.247)" (L2470-2471).
- C38. "MF_3 mod 35, MF_3 mod 385 AND MF_4 mod 35 ARE IDENTICAL AT EVERY STEP" (L2613-2614).
- C39. Phase axis vs history axis: "at 19 -> 23 phase mod 5005 gives the exact 34 where two gaps of history give 35; at 29 -> 31 it is the other way round" (L2663-2664).
- C40. Covering certificates supported on one gear: "all 37 nonzero dual weights sit on rows (i, 5)" (L2728); "it has now held at machines 13, 17 and 19" (L3259).
- C41. Consistent integrality gap "FLAT at 1.27-1.28" while the consistency-free gap "WANDERS (1.14, 1.91, 1.72)" (L2863-2865); "the FULL composition stays FLAT: W* = 7/14/23/33, gaps 1.000/1.273/1.278/1.320" (L3707-3708). The document calls flatness "the whole mechanism" for the rungs (L2865) but gives no mechanism for the flatness.
- C42. B(y)/F(y): "After the first step it NEVER exceeds 1.48 again and it dips to 1.08 at 31->37" (L2893-2894).
- C43. Nested truncation validity: "168,400 configurations ... ZERO violations"; "0 violations over all 271 non-monotone patterns" (L3063-3066) - "TESTED, NOT ASSUMED", no proof stated.
- C44. Covering exactness margin "V(F) collapses first (5/6, 1, 0.169, 0 at 11/13/17/19)" (L3468-3469); "the V(F) margin's closed form" is listed untested (L3505).
- C45. Product-measure frontier of the composition row: "+3.46 ... +3.27 ... +2.01 ... +0.41" at m23/29/31/37, "losing it at m41 (-0.36)" (L3685-3686); round-25 brief: "map where the row dies (m41) and why" (L213).
- C46. Dictionary-transfer inflation "4.15x" at 23->29 and "6.21x" at 29->31 (L3823-3824), described as "walks whose m-windows are all realised but which never co-occur" (L3825-3826).

## d. OWNER'S WORDS

Only text the document itself attributes to the human is listed as the human's. Where the document does not say whose words a rule is, that is stated.

- D1. MEASUREMENT DIRECTIVE, "from the human, 2026-08-18, and it overrides the default habit of this search" (L343-349). The one passage given in quotation marks as the human's own words: "'Measured everything measurable' is obviously not true - if we had, we'd have solved the conjecture. Focus on finding NEW measurements, by exploring new machine constructs derived from RELATIONSHIPS BETWEEN ITS PARTS. When the analysis points at complexity - that's not a wall, that's the solution space we need to push into." (L346-349). The text under it, headed "What this changes, concretely" (L351-363; not marked as quotation): "Build the new object first, then measure it - do not re-measure known objects at larger scale and call it progress" (L354-355); "'Still Wall V', 'extreme-value control', 'arithmetic luck not structure', 'no smooth law, only the histogram' - these have been the terminal verdicts of many rounds. They are NOT stopping points. Each one names a region we have declined to enter because it looked complex. Enter it." (L356-358); "If a quantity is erratic and arithmetically selected, that erraticity is itself an object with structure - measure THAT" (L359-360); "A report that ends 'this is the limiting event, still open' is incomplete unless it also names the construct that would have to be built to go further, and why it was not built this round." (L362-363).
  Followed through, as recorded: lanes end with named constructs ("Untested/named, with the construct that would settle each", L561, L2480, L3503); Mechanic r21 4(h) "THE CONSTRUCT THAT WOULD SETTLE IT, per the measurement directive: an UPPER-BOUND method for Q_j at 13+ gears ... It was not built this round." (L1412-1415), then built in r23 as the lap-phase transfer (L3301-3306); Mechanic r23 "MECHANISM (measurement directive, not a shrug)" (L3349); Lateral r20 "'No smooth law, only the histogram' is now: histogram = closed-form arithmetic x smooth renewal, with named lines." (L823-824). "Wall V" continues to be used as a name in L392, L670-671, L857, L2361.

- D2. HUMAN DIRECTIVE (2026-08-23) - "TWO NEW FRAMES, work them into the round" (L233-248).
  Frame 1: "MATRIX / LINEAR ALGEBRA. Express the machine's discovered structure in matrix form and see what routes open. Entry points (suggestions, not limits): gear blocking as circulant / permutation matrices over Z_q; the merge transform as a linear operator on gap words; the corridor mod 35 as a 35x35 operator whose powers generate exposure; TRANSFER MATRICES for the gap-word grammar - p_j ... as a product of transfer matrices, so the measured anti-correlation deficit (x26, x6.7, x1400) becomes a SPECTRAL statement (spectral gap / Perron-Frobenius bound) instead of a census; chain and literal caps as nilpotency / spectral-radius facts." (L235-242)
  Frame 2: "COMPLEX NUMBERS. The blocking indicator is exactly a sum of q-th roots of unity ..., so every census the project has taken has an exponential-sum form. Gear alignment is a PHASE relation. Take the DFT of the corridor, of gap spectra, of the joint gap-pair distribution; the earlier frequency-space / phase look was abandoned early - re-enter it now WITH the round-19 objects in hand (suppression law, p_j, flank shapes), not the round-1 ones." (L243-248)
  Followed through, per entry point, as recorded:
  - lane assignment made by the manager (L250-260).
  - permutation / circulant matrices: Constructor r20 operator frame "(S, D = tensor of D_q, B = I-D, ...)"; outcome "there is NO spectral gap: the renewal operator is a permutation" (L967-969).
  - merge transform as linear operator: Constructor r21 "adding a gear is an exact Kronecker recursion" (L727-728); Lateral r22 "LINEAR ACROSS THE MERGE CUT" (L470-471, theorem L479-483).
  - corridor mod 35 operator: corridor-phase chain mod 35/385 (L739-748); "the phase chain's lambda_2 is COMPLEX ... the corridor resonance IS this eigenvalue" (L745-747); closed forms L520-541, L1755-1766, L2445-2455.
  - transfer matrices / spectral statement: "THE SPECTRAL HOPE, REFUTED WITH STRUCTURE" (L967); "no fixed-order transfer matrix on gap values can carry the law" (L976); Mechanic "the process is NOT k-step Markov for k <= 4" (L1131-1132); Harvester "the frames directive's literature import DELIVERED" - paired Holt recursion, "the transfer-matrix frame with KNOWN entries" (L903-904, L914).
  - caps as nilpotency facts: "F(M) = nilpotency index of BS ... (fuel cap = nilpotency index ...)" (L970-972); "K is nilpotent with index = A_kill" (L1720-1721); Jordan = gap histogram (L2352-2355).
  - complex frame: Lateral r20 "THE MACHINE IN FREQUENCY SPACE (human frame 2; all exact, script-asserted)" - closed-form real DFT, T3 law, golden spectral gap (L813-825); Mechanic "MATRIX MEETS COMPLEX FRAME" (L1137-1147); pole-phase law (L643-658); T3 law kernel-checked (L1062-1064).
  - Constructor's own summary of the directive: "THE TRANSFER-MATRIX DIRECTIVE, EXECUTED HONESTLY - one exact criterion gained, one spectral hope refuted with structure, one rigorous bound family delivered." (L940-941)

- D3. The human's hunch (Riemann bridge / GUE). The document does not quote the hunch; it names it: "THE RIEMANN-BRIDGE TEST (human's hunch): JACOBSTHAL OPERATOR SPECTRA ARE POISSON, NOT GUE - refuted from both sides with exact spectra." (L660-661). What happened: r21 "<r~> = 0.3862 at m31 vs Poisson 0.38629 / GUE 0.6027 - POISSON TO FOUR FIGURES" (L664-665), "a GUE-bearing operator needs gear COUPLING, i.e. lives on the non-tensor sector" (L669-670), "Pre-registered expectation confirmed; recorded as a test, not a surprise." (L671-672). r22 tested the non-tensor sector: "THE RIEMANN BRIDGE IS CLOSED FROM THE OTHER SIDE TOO - BY A THEOREM" (L501); "GUE bracketed three times, hit zero: clock 1.000 > Farey-Chebyshev 0.703 > GUE 0.603 > GOE 0.536 > Poisson 0.386 (r21). The human's hunch is now refuted at finite machines with a reason, not a statistic." (L516-518).

- D4. NOVEL-FINDINGS RULE, "all agents, standing - from the human, 2026-08-23" (L218-225): "Anything potentially novel to mathematics gets its own document in docs/novel/ ... IN THE SAME ROUND it is established: what it is, why it might be novel, proof or proof pointer with honest status (kernel-checked / script-verified / measured / conjectured), implications, unsolved questions or conjectures it touches, and a prior-art check ... Over-inclusion is fine - the check sorts it out." Followed through: each round append names its novel docs (e.g. L466-467, L640, L713-714, L791, L1674, L2347-2348, L3432); prior-art checks recorded and dated (L582, L2010-2011, L2126-2127, L3009-3016, L3026-3027, L3564); two novelty downgrades came out of the checks (Holt, L2132-2148; ZM ancillary files, L2217-2227).

- D5. CLEAN-CONTEXT RULE, "from the human, 2026-08-23" (L227-231): "round-20 agents start with CLEAN context. Read the compacted workstream docs ... do NOT read docs/proof-search/archive/ except to verify one specific claim whose compacted statement you need at full detail." Related: "Compacted 2026-08-23 by human directive." (L456). No compliance report for this rule appears in the range read.

- D6. JOB-COMPLETION RULE, "all agents, standing - from the human, 2026-08-18" (L286-300): "A round is NOT finished while any job it launched is still running. Do not file a round report on partial coverage and do not promise to 'fold results when they land' - WAIT for your own detached jobs to finish, then report once with complete data." "If a job is genuinely stuck or dead, that is a finding: say so, with what you did to establish it" (L297-298). Manager note beneath: "(The manager gave the opposite latitude in round 20 - 'report without them rather than blocking' - and that was wrong. This rule supersedes it.)" (L302-303). Followed through, as recorded: round appends state completion (L465, L581, L639, L791, L1009, L1600, L1673, L1815, L2126, L2512, L2672, L3027); Mechanic r21 "every job this round finished or was resolved as a FINDING of intractability with its checkpoint" (L1229-1230). Also recorded: Mechanic r23 m37 dictionary workers "stopped at round close" (L3382); Mechanic r24 "machine 37 exact scan IN FLIGHT" (L3815) and the machine-47 twin scan "at 5.0M/7.95M openings at close" (L3835).

- D7. MODEL POLICY, "standing - from the human, 2026-08-28, for round 25 on" (L305-322): "Lane agents run on OPUS; the manager ... runs on FABLE. Rationale, from the rounds-23/24 experiment: lane work is build-and-test, where the assertion gates and the Lean kernel do the guaranteeing - a gated claim cannot drift silently. The compensating rules are therefore LOAD-BEARING, not etiquette". Its clauses: "Every claim must pass an assertion gate, the kernel, or an exact census before it enters the record. Ungated prose is not a result." (L311-312); "Every NEGATIVE ('this route won't work', 'not worth pursuing', 'will not close') must carry a proof, an exact measurement, or the explicit label 'JUDGMENT, NOT RESULT'." (L313-315); "Pre-register predictions where possible; score them in the round report." (L316); "MANAGER GATE-CHECK (new, standing): before each round write-up the manager re-runs every lane's headline assertion gate from a clean process" (L317-318); "ESCALATION VALVE (new, standing): if a lane hits an item where the REASONING ITSELF is the deliverable - e.g. the two-gap mechanism derivation beginning to crack - that item is pulled up to the manager (Fable) rather than finished in-lane. The finish-line derivation is not attempted on the budget model." (L319-322).
  Followed through, as recorded: first manager gate-check run (L13-27) - four gates GREEN, one "CAUGHT A CLAIM/GATE DESYNC" in the LP thread, and "THE RERUN SETTLED THE ROUND'S OPEN CELL: W*_indep(19) = 36 EXACTLY" (L19-24); predictions scored (L49-50, L3479-3482, L3673-3709); the escalation valve is written into the round-25 Constructor brief (L193-194). Round 25 is "briefed, NOT launched" (L185). The label "JUDGMENT, NOT RESULT" occurs only at L314 in the range read.

- D8. COMPUTE POLICY, "all agents, standing - from the human, 2026-08-28" (L324-333): "keep the TOTAL load across all lanes at <= 16 cores ... MEMORY IS THE BINDING CONSTRAINT, not cores ... Cap concurrent child processes (pool <= 3 for memory-heavy work), stagger launches, retry Popen failures, and make every orchestrator resume from its own log." Followed through: Mechanic r24 "3 of 6 ranges running BelowNormal per the compute policy" (L3815-3816); "fixes now standard: MemoryError retry loops, Popen retry, resume-from-own-log, pool <= 3 (adopted into the COMPUTE POLICY)" (L3842-3844); round-24 infrastructure lessons (L176-183).

- D9. BENCHMARK PROTOCOL, "all agents, standing - from the human, 2026-08-23" (L335-341): "Performance comparisons COUNT OPERATIONS, not wall time ... never run compared computations side by side (CPU/cache contention invalidates the timings; this ruined a benchmark once already)." As recorded afterwards: operation counts are used for certificates ("Verification 1,480 rational operations vs a 1,616,615-slot scan (1,092x fewer ops)", L1959; tables L2956-2962, L3712-3714); the round-24 kernel comparison is reported in seconds ("65-81 s vs >= 1780 s aborted, controlled A/B", L63).

- D10. Human stops a manager rerun: "manager rerun stopped by the human mid-run - recorded as LANE-VERIFIED, NOT MANAGER-VERIFIED" (L26-27), for sdp_cover.py. No reason is recorded.

- D11. "human's drift scrutiny" (L3751): Mechanic r24 - "every assertion gate re-run from a clean process on resume before anything pre-outage was trusted (human's drift scrutiny). Five gates, all green" (L3750-3752); "Pre-outage partial logs agree with the clean re-runs on every overlapping word: the drift check passed." (L3851-3852).

- D12. Rules present in the same block whose text does not attribute them to the human: MANDATE RULE "(all agents, standing - added after a manager error, 2026-08-18)" (L365-381) - "Each workstream works ITS OWN MANDATE ... Drift is a coordination failure, not an agent failure."; SCOPE RULE (L383-386); "the budget directive's sanctioned outcome" (L3757; "sanctioned undecided-with-checkpoint outcomes", L92). What happened with the mandate rule: the round-24 MANDATE AUDIT finds "LATERAL: three consecutive rounds (22-24) on certificates/relaxations of the live route's system ... THE BRIEFS CAME FROM THE MANAGER; the drift is the manager's. ROUND 25 RESTORES LATERAL to genuinely lateral territory" (L168-172).

## e. CLOSINGS

Classification key: (i) refuting instance in the repo's own data, quoted; (ii) proved impossible inside the repo, cited; (iii) closed by a label (outside name, or an internal wall name, with no refuting instance); (iv) closed as "a count"; (v) dropped without a reason. Where a closing rests on a cost estimate or was later reversed, that is said in the document's words.

- E1. Per-rung Lean scan vehicle. "THE PER-RUNG SCAN VEHICLE ENDS HERE: the same factorisation at 29->31 costs ~170 h (7,429 outer slices, no reusable family, 29-fold inner loop)" (L73-75); "The per-rung scan vehicle is DEAD (170 h) - do not attempt a 29->31 scan." (L206-207). Fits none of (i)-(iv): the stated reason is a cost estimate.
- E2. Convex relaxations of the machine-free system. "NO CONVEX RELAXATION OF THE MACHINE-FREE SYSTEM CAN IMPROVE IT BY ONE UNIT: the 125-vs-74 gap at 29->31 is 100% edge set (support), 0% relaxation gap." (L3442-3443); "stop looking for better relaxations of MF_m" (L3492). (ii) - "LP(MF) = closure, verified 12/12 at all seven steps" (L3439-3440).
- E3. Pairwise covering certificates at m19. "EVERY certificate of F(19) <= 26 needs THREE-gear information; no pairwise reasoning, linear or semidefinite, can see the obstruction." (L3461-3463). (i) - "L* = 27 vs F = 25 (exact dual 2927/270613 at 27; V(25) = V(26) = 0)" (L3457-3458); the PSD part is "numerical, flagged" (L3459-3460).
- E4. Norm cliff and Maslov bridge. "SECONDARIES CLOSED BY REDUCTION. (c) The norm cliff is NOT a technique ... (d) The Maslov bridge transports bounds at the SAME oscillation ...: an isomorphism of bounds, not an amplifier." (L3471-3477). (ii) - "the envelope constant is EXACTLY 2^osc(h) (one line, verified exact at m11-17 with the tight h)".
- E5. "there is NO small arity-independent convex statement bounding osc(h) ... Convexity is nowhere the missing ingredient; arity is" (L3484-3487). (i)+(ii): the m11-17 duals "STOP EXISTING at m19" (L3486).
- E6. Lateral's route work. "ROUND 25 RESTORES LATERAL to genuinely lateral territory" (L171-172). Not (i)-(iv): closed by the mandate audit ("which the mandate forbids", L170), not by a result.
- E7. Harvester's r23 open problem. "the round-23 open problem 'h_2 >> p^{1+delta}' asked for something probably false and is REPLACED by the Rankin-layering and paired-Iwaniec problems" (L135-137; L3557-3561). (i) - "c z^2 and c z (log z)^2 fit ZM's 21 values EQUALLY (spread 1.87x each), residuals drift in OPPOSITE directions" (L3552-3553); the document's own wording is "probably false".
- E8. "round 23's 'truth ~ p^2/2'" and the capacity argument: "RETRACTED" (L133-135; L3551-3557). (i) - "the ordinary problem hits the same values at z ~ 4e3..6e6, still z^{1+o(1)}" (L3556-3557).
- E9. "(7.122) is loose (21.6 vs our exact s* = 18.308) and Cor 7.8 buys nothing at k ~ 3.1 - closed so nobody re-opens them" (L3522-3524). (i) for the first (numbers quoted); the second is stated without a number.
- E10. Fixed-arity rule (Lateral r22). "VERDICT FOR THE ROUND: NO FIXED-ARITY RULE EXISTS for the window/realizability content - only an ARITY-FREE generator survives" (L493-495). (i) - "FIVE cuts go FULL (peak = d1): {5,7} 33->35, {5,11} 48->55 ..." (L487-488). Restated by Constructor r22: "So no fixed-arity rule exists, but not because the arity diverges" (L1690-1691); by the LP thread: "no fixed-arity covering certificate exists" (L1991-1992) - (ii) for l = 1, 2, and for l >= 3 "rests on the aggregated relaxation, which is a lower bound, not a proof" (L2044-2045); by Lateral r23 T2 "ARITY-1 CERTIFICATES DIE AT MACHINE 13 AND NEVER RETURN" (L2398-2399) - (ii).
- E11. Riemann bridge / GUE (human's hunch, D3). r21: "JACOBSTHAL OPERATOR SPECTRA ARE POISSON, NOT GUE" (L660-661) - (i) "<r~> = 0.3862 at m31 vs Poisson 0.38629 / GUE 0.6027"; and (iii) "any CRT-product spectrum is Berry-Tabor/integrable -> Poisson by construction ... the same B = I - (x)E_q obstruction that is Wall V in operator form. The two failures are one failure." (L668-671). r22: "CLOSED FROM THE OTHER SIDE TOO - BY A THEOREM" (L501) - (ii) path-decomposition theorem; "'a GUE operator could live in the non-tensor sector' - my own r21 localisation, now killed from both ends" (L556-558).
- E12. Corridor-renewal model for the pole-bracket phase. "PRE-REGISTERED AND REFUTED ... FALSE: it spans 90 deg over the parameter, and at the machines' own values it sits at +11.0 -> +14.2 ... WRONG IN THE SIGN OF DRIFT AT BOTH GEARS." (L543-550). (i).
- E13. "Refuted this round: 'the non-tensor sector is small' (true only at depth 1)" (L556). (i) - rank table L484-492.
- E14. Paired-Iwaniec / exponent-2 target for j_2 (three successive statements). r21: "a paired Iwaniec bound is parity-critical (implies-Goldbach-adjacent)" (L594-595) - (iii). r22: "THE WALL, RELABELLED (self-caught) ... Parity-blocked, not merely unproved." (L2172-2180) - (iii). r23: "THE CEILING WAS WRONG AND IS NOW RIGHT ... 'No sieve attains 2 kappa for any kappa > 1' was written as an impossibility theorem; it is an OPEN PROBLEM (Brady 2017) ... What survives, and is the honest form: the block at exponent 2 is PARITY (a survivor there IS a prime pair, so ZM Thm 4.1 extracts Goldbach and Polignac)" (L3126-3135) - (iii).
- E15. Harvester r21 flanks-only guess: "My r20 guess (flanks only) was wrong - a failed assertion exposed one-sided 2-chains" (L610-611). (i).
- E16. Lateral r21 refuted list: "M2 hardness model (phases -163..-169, dead); '126 is an asymptotic invariant' (plateau, not pin - m41/43 decides); GUE drift (toward Poisson at every step); bounded-moment bite on violating windows (margins 1e1..1e10, growing)" (L691-693). (i) for each; the 126 question was then decided: "BOTH land in the drift band and outside the pin band: the +126 deg is a PLATEAU, not an arithmetic invariant" with "+125.70 deg" and "+125.76 deg" (L1468-1472).
- E17. Bounded-order correlations for (D). "PSD DOES NOT BITE ... bounded-order correlation data leaves astronomic and GROWING slack; (D) is invisible to it" (L674-678); "correlations-only never bite" (L685). (i) - "67.6 (m13) -> 4.3e10 (m41)".
- E18. Marginal data for the sum's index. "THE COUNTING BOUNDARY (sharp negative): NO function of the marginal data bounds the index of the sum" (L730-732). (i) - "the 2-point relaxation admits the INFINITE alternating word from 19->23 on (pairs (8,15)/(15,8) x31 each at m19; triples ZERO)". The name "counting boundary" is then used as a label for later stops: L1298-1299, L1742, L1867, L2121-2122, L3825.
- E19. "the memoized recursion does NOT beat the DFS (test_memo2.py)" (L760-761) - no numbers given here; pattern counter "dead at span 99" (L760) - cost ("padded tuples exceed the 3e8-node budget").
- E20. Corridor proof of (D). "VERDICT FOR CONSTRUCTOR: do not spend anything on a corridor proof of (D); the only route is the counting/occurrence form (R33)." (L849-850). (i) - "0 of 1225 (s,T) classes are blocked"; (ii) cited "completeness lemma" (L845).
- E21. 3- and 4-point CRT arithmetic for the anti-correlation. "THE ANTI-CORRELATION (D) NEEDS IS GENUINELY BEYOND 3- AND 4-POINT CRT ARITHMETIC" (L833-834). (i) - "meas/pred 0.167, 0.30, 0.38-0.42 at 23/29/31".
- E22. Lateral r20 refuted list: "per-cell endpoint-arithmetic factorisation of pair interaction (log-sd ~1.2, drifting bias); full-closed-form explanation of padding supply (15x remains); kappa(g*density) universality (first order only); corridor-forcing of (D) at n=4 (0/1225)" (L852-854). (i).
- E23. "WHY 13 IS EXTREMAL - CLOSED, as four exact events" (L875). Closed as answered (events listed L876-887), not a refutation.
- E24. Uniform increment budget across differences. "NO uniform alpha <= 3 increment budget holds over the full even-difference family" (L892-893). (i) - "3.231 q' (e=344, 11->13), 3.947 q' ..., 4.435 q'".
- E25. Spectral proof vehicle. "THE SPECTRAL HOPE, REFUTED WITH STRUCTURE ... there is NO spectral gap: the renewal operator is a permutation - decorrelation is an aggregation phenomenon" (L967-969); "no fixed-order transfer matrix on gap values can carry the law" (L976); "fatal for the naive spectral proof vehicle" (L978). (i) - "predicted 391 vs exact 8".
- E26. 2-point objects for the depth cap. "no 2-point object (pair table, corridor, c_q(g)) can certify it" (L987-988). (i) - V-subgraph "cyclic from 19 on while realized depth still caps".
- E27. Earlier wall reversed: "round 15's 'tier C caps at machine 19' wall is formally dead" (L1042) - reversed by a kernel result.
- E28. "kappa(2) = 0.5448 is passed and dead as a limit" (L1141). (i) - |lam2| sequence down to 0.5425 (L1138-1139).
- E29. "Maximal-gap ADJACENCY refuted at 31, 37, 41 (was y <= 23)" (L1111). (i) stated; the instances are not quoted at that line (for m37 see L1508-1512: maximal gap 88 flanked by gaps of 2).
- E30. "the envelope41 log's '(D) PROVED' line is INVALID (tiny prefix, F wrong by 18)" (L1160-1161). (i).
- E31. Q_j margin collapse attributed to litcap. "the collapse is a litcap-6 phenomenon" (L1097-1098); "MARGIN TRACKS LITCAP, NOT q'" (L1379). Later: "litcap READING WEAKENED ... ACROSS machines on exact numbers it does not order - litcap-4 steps run 0.047 to 0.43 q', litcap-2 steps 0.16 to 0.37." (L3355-3358). (i).
- E32. m43 and m53 tail hunts. "DROP the m43 tail and DROP the m53 [137,145] hunt - both are answered." (L1450-1451) - answered from the corpus ladder by the frame identity (L1419-1428).
- E33. "COV-COUNT FAILS ON ABUNDANT PATTERNS: m29 gap-10 hit its 2000 cap in 1.6 s against a true count of 7,815,766." (L1535-1536). (i).
- E34. "THE INTRACTABILITY FINDING STANDS ... The jump across v = 118 -> 119 is a real hardness cliff at the F-boundary." (L1457-1462). Cost finding; re-read in r23: "Every one of those instances was a refutation of a value ABOVE the true maximum. The solver was fine." (L3288-3289).
- E35. Constructor's own "arity grows": "(i) my own R41 'the arity grows' - correct for the residue arity, WRONG for the operator-relevant one, which falls twice" (L1786-1787). (i) - arity table L1682-1686.
- E36. "the span ceiling is proved but loose by ~2x, so span arithmetic does not explain the arity" (L1787-1788). (i).
- E37. Bounded-state certificates at 29->31 (r22): "AT 29 -> 31 NO BOUNDED STATE TESTED CERTIFIES - mod 35, 385 and 5005 all overshoot the budget by +25, +25, +17" (L1746-1747). (i). REVERSED in r23: "R47's NEGATIVE IS OVERTURNED: BOUNDED STATE DOES CERTIFY (D) AT 29 -> 31" (L2524); for residue-class states the closing is then (ii) by Lateral's T1 (L2391-2395) - "three samples of a family they have now proved vacuous" (L2635-2636).
- E38. Chaining the merge law. "WILL NOT CLOSE, and the reason is structural: THE MERGE LAW IS ONE-STEP." (L1859); "NO FUNCTION OF THE OLD MACHINE'S MARGINAL DATA SUPPLIES THE NEXT RUNG'S INPUT - each rung needs its own scan." (L1867-1868). (i) - "2*47 = 94 against the <= 63 the next rung requires (true value 39)"; plus cost "~150-200 HOURS of kernel time - a multi-day job, deliberately not started" (L1871-1872). Later the rung was supplied from the old machine by the marked spectrum (L2083-2090) and the scan run in r24 (L57-65).
- E39. "NOT formalised, deliberately: the Kleene identity itself (an equality, needs max-plus matrix machinery) and the CONVERSE (a potential always exists - that is where nilpotency is used)." (L1894-1896). Reason given is machinery needed; none of (i)-(iv).
- E40. Chain-cut hierarchy. "Do not build level-3 chain cuts; build the sharp degree-3 cut" (L2007-2008). (ii) - "a rigorous death machine for every depth-t chain: t = 1,2,3,4,5 die from y = 53, 277, 1553, 13997, 156131".
- E41. LP closed-form corollary: "THE CLOSED-FORM COROLLARY IS NOT NEW and the seed doc has been corrected to say so." (L2016). (iii) - outside name (Costello-Watts, arXiv:1208.5342).
- E42. "So Kounias was already degree-2-optimal" (L1981). REVERSED in r24: "the adaptive degree-2 cuts ARE strictly sharper than the Kounias family" (L3626) - (i) "m17 W*_indep = 30, NOT 31" (L3616).
- E43. Marked spectrum "RUNG LOST" (r22): "max_J Q^[J](23) = 85 EXCEEDS the budget 74 - RUNG LOST"; "THE CONSTRUCT BUYS EXACTLY ONE RUNG, NOT A LADDER"; "this is Constructor's counting boundary again, arriving one rung later than before" (L2101-2122). Classified at the time as (i) with a (iii) label attached. RETRACTED: "The '85 against a budget of 74' I reported in round 22 is a BUG IN MY OWN TOOL ... Round 22's 'RUNG LOST' and 'the construct buys exactly one rung, not a ladder' are both RETRACTED." (L2269-2273). Also withdrawn with it: "three independent methods breaking at one step" (L2116) - "one of the two methods was my buggy tool" (L2334-2335).
- E44. Novelty closings by outside name (iii): depth-sum identity "IS his Corollary 1 at that constellation - correct, but not novel" (L2142-2143, Holt arXiv:2502.20470); local-factor identity "is his q - nu_q(s), specialised" (L2140-2141); "neither the data nor the reduction nor the search method is a contribution" (L2225, Ziller-Morack ancillary files).
- E45. "THE DEFICIT DOUBLING IS DEAD" (L2186). (i) - "THE 23->29 DEFICIT IS ZERO" (L2205); also "REFUTED BY ARITHMETIC ALONE: a deficit cannot exceed the increment, and OEIS A288815 gives F increments 21, 33, 54, 42, 60, 69" (L2198-2199). The same instance reverses an earlier closing: "refuting my own pre-registered 21 AND round 21's 'clean extension is permanently dead'" (L2205-2206).
- E46. "PRICED NEGATIVE so nobody re-derives it: this gives F(2,y) >= c (log y)^2, three orders below the FGKMT transfer - no contribution to the j_2 lower ladder." (L2241-2242). (iii) - closed by comparison with an outside result.
- E47. From sieve period to primes. "THE BOUNDARY, QUANTIFIED: the pinch is full-period; primality lives in (y, y^2], a share y^2/P_y = exp(-(1+o(1)) y) ... Nothing full-period localises into a share that thin. That is the whole distance between 'paired HL-B in cycles, proved' and 'for primes, open'." (L2243-2246). (iv) - closed as a count (a share of the period).
- E48. "the J=5 object does not exist" (L2266): "THE CENSUS RETURNS ZERO: J=5, 23->29, windows of span >= 75 over machine 23's full 37,182,145-slot period: 0 records, 0 addresses, 0 words." (L2318-2319). (i).
- E49. Unitary invariants. "singular values, Schatten norms, Jordan type, filtration dimensions, numerical range, resolvent norms and pseudospectra are ALL unitary invariants, so ALL of them are functions of the gap histogram alone - none can bound F except circularly. This is Wall V in invariant-theoretic form" (L2359-2362). (ii) - Jordan = gap histogram theorem; with the label "Wall V" attached (iii).
- E50. "TWO CHECKED NON-GAINS (item (b), recorded so nobody rebuilds them)" (L2434): moments/exponential sums "reduce to the r_L ladder" - (ii) L2435-2439; "WEYL ACROSS THE MERGE STEP IS VACUOUS" - (i) "the bound is 2.848/2.932/2.973/2.985 > 2" (L2440-2442).
- E51. lambda_2 deficit: "THE 0.029 lambda_2 DEFICIT IS CLOSED - AND IT WAS A COORDINATE, NOT A CORRELATION" (L2445); Constructor: "I drop it from my open list" (L2645). Closed as answered (identity to 1e-5); two models "REFUTED IN THE SIGN" - (i) (L2456-2464).
- E52. "SCOPED OUT with the cost measured: the OPTIMAL arity-2 bound at m19" (L2421-2425). Cost.
- E53. Corridor route to the dictionary. "MACHINE-FREE IS SATURATED AT THE CORRIDOR" (L2610); "Item 4 kills the corridor route to the dictionary" (L2649). (i) - "Bounds at the seven steps: 15, 31, 47, 111, 105, 125, 211 against budgets 20, 28, 37, 48, 63, 74, 95"; with labels "X11 and X13 in their sharpest form" (L2616).
- E54. Lean phase loop. "WILL-NOT-CLOSE, WITH THE MEASUREMENT: A LEAN KERNEL CANNOT SHARE A WALK ACROSS A PHASE LOOP, so the 23->29 scan is ~13 h" (L2750-2751). Cost measurement; overtaken in r24: "position-indexing beat the round-23 encoding by >= 22x PER SLICE ... end to end 3 h 36 min vs the 13 h estimate" (L62-65).
- E55. Level-2 covering certificate at machine 23. "My round-23 open target 4 is WITHDRAWN ... 23->29 is VACUOUS at degree 2 even WITH consistency, because the uniform product measure is a global distribution and hence feasible for the consistent relaxation too." (L3240-3244); rung table "23->29 REFUTED at degree 2" (L2884). (ii). Re-opened for a different object in r24: "CONSEQUENTLY 23->29 MOVES FROM REFUTED TO OPEN" (L160-161); "the first time 23->29 has been open for ANY certificate vehicle in this project" (L3702-3703).
- E56. More degree for the 11->13 miss. "MORE DEGREE DOES NOT CLOSE IT. At machine 13, width 20, the round-22 shape of the relaxation is FEASIBLE at degree 2, degree 3 AND degree 4" (L2818-2820). (ii) - exact rational feasible points; same at m17: "NO degree-4 certificate of the budget width exists; the cell reads 'fails'" (L3657-3658).
- E57. Pair visibility as a fact about the machine: "an ARTEFACT OF THE MISSING CONSISTENCY, not a fact about the machine" (L2849-2850). Retraction of a reading, argued at L2850-2851.
- E58. Costello-Watts family for merge steps. "the Costello-Watts family CANNOT prove a merge step at any machine" (L2940-2942). (i) - "F(13) <= 35, F(17) <= 65, F(19) <= 110, F(23) <= 230, F(29) <= 322 ... 3.2x to 7.5x above the true F".
- E59. Fundamental lemmas for an explicit rung 2: "The tool is NOT a fundamental lemma - that was my mid-round dead end ... (... all carry bare O's)" (L3034-3038). Closed on a literature reading.
- E60. Per-band product truncation: "is not a valid lower-bound sieve (36 explicit counterexamples)" (L3059-3060). (i).
- E61. Beta-sieve lower bound at kappa = 2: "the beta-sieve lower bound is identically worthless at the sifting limit for us - not a small constant, a ZERO one" (L3105-3106). (iii) - outside result (ODC Thms 11.12/11.13) re-derived.
- E62. All-depths criterion at 43->47 and 47->53: "*** FAILS ***" (L3335-3336). (i) - witnesses at L3341-3342. Not closed as a route: "SO ANY PROVEN CAP k_max <= 4 AT 43->47 AND 47->53 RESTORES THE CRITERION" (L3346-3347).
- E63. F_3(41) descents at S = 118, 117: "attacked for hours with NO decision and were stopped deliberately" (L3414-3415). Cost; then decided: "F_3(41) = 110 EXACT" (L3800).
- E64. Machine-37 dictionary (r23): "MACHINE 37 IS NOT DELIVERED and I am scoping it rather than pretending" (L3381) - sizing/cost.
- E65. LP r24 section-G claim: "MY OWN ROUND-23 SECTION-G CLAIM FAILED ITS ASSERTION GATE" (L3607-3608). (i) - "m17 W*_indep = 30, NOT 31". Cause: "NOT RECONSTRUCTED" (L3640).
- E66. Lateral r24 pre-registered: "'SDP2 strictly improves SA2 somewhere' (never, anywhere tested) and 'PSD recovers a unit at the break' (it does not)" (L3480-3481). (i).
- E67. Constructor R59 predictions: "P2 half-refuted, P4 refuted (threshold = budget), P6 refuted (mechanic's [2,88] witness)" (L49-50). (i) for P6 (witness named); P2/P4 instances not quoted in the range.
- E68. Machine-free suppliers of the two-gap fact: "The histogram supplier is exactly killed by the MIRROR LAW (mirror-paired maximal gaps make F + G_2 = 2F tight), and by Lateral's Jordan=histogram theorem that kills every unitary invariant" (L32-34). (ii).
- E69. Closings mentioned in the SUPERSEDED briefs with no reason given in this document - (v) as far as this range shows: "with tier A size-blind and tier B dead" (L391); "with firing settled as density-not-count" (L406-407) - the second is a (iv)-type wording ("density-not-count").
- E70. Past terminal verdicts named by the measurement directive text as label closings to re-enter: "'Still Wall V', 'extreme-value control', 'arithmetic luck not structure', 'no smooth law, only the histogram' ... They are NOT stopping points." (L356-358). (iii) by the document's own description.

## f. LOOSE ENDS

"Later" is judged inside lines 1-3864 only. Two facts about the range bear on every item: round 25 is "briefed, NOT launched" (L185), so nothing after round 24 is reported; and the round appends are not in round order in the file, so "later" here means a later round, wherever its append sits. Where the range shows a partial pick-up, it is stated.

SUMMARY and the round-25 briefs (L1-216)

- F1. The round-25 spine is unexecuted: "ROUND-25 (briefed, NOT launched ...; spine = CHAIN THE LADDER AND DERIVE THE TWO-GAP LAW)" (L185-187). Every item in the briefs L188-216 is therefore open in the range:
  - Constructor: "the scan-free dictionary - CEGAR queries answered by the pruned-IE CRT counter, then CHAIN: A_5(23) -> F_2(29) -> certify 29->31 -> A_5(29) -> F_2(31) -> ... Report exactly where the chain first needs a fact it cannot generate - that residue is the two-gap law's irreducible core." (L188-192). First named in r23: "what is missing is R43's cost curve on span-4 patterns, which is a small, well-defined job. Not done this round" (L2651-2653); named again as "NAMED NEXT CONSTRUCT" (L51-53).
  - "ESCALATION VALVE: if the mirror law + kill-spacing + survivor identity start combining into an actual derivation of 'no big-next-to-big', STOP and hand the derivation to the manager." (L193-194). No such derivation appears in the range.
  - Lateral: "the mirror law (openings closed under k -> -k) as a STRUCTURAL constraint - what else does exact mirror symmetry force about adjacent gaps?" (L199-201).
  - Formalist: "(1) A_4 at 29->31 via Mechanic's dictionary-transfer superset ...; (2) Constructor's A_5(23) closure = 55 as the cheaper alternative input; (3) the 11->13 survivor identity (= 16) as the first kernel statement of the generator; (4) the m13 covering dual (integer check, 793 rows)" (L202-206).
  - Mechanic: "finish the A_kill k=4 decisions at 43->47 and 47->53 from the checkpoints ...; the m37 exact 4-tuple dictionary (3 ranges to rerun ...); then the m41 dictionary superset for the chain" (L195-197).
  - Harvester: "obtain Blight's thesis (Rutgers 2010) and decide the ODC Ch.6 beta_2 = 7.5941 explicitness question ... Then the Rankin-layering problem on the lower ladder." (L208-210).
  - LP thread: "push the composition at 23->29 on a QUIET box (the round-24 decider was starved, not refuted); map where the row dies (m41) and why" (L211-213).
- F2. The two-gap statement has no derivation in the range: it is "measured exact at all seven full-period machines" (L35-36), and round 25's spine is still to "DERIVE THE TWO-GAP LAW" (L187).
- F3. Constructor R59 predictions: "P3/P5 undecided" (L50). What P3 and P5 say is not given in the range.
- F4. sdp_cover.py: "manager rerun stopped by the human mid-run - recorded as LANE-VERIFIED, NOT MANAGER-VERIFIED" (L26-27). No later re-run is recorded.
- F5. Lateral's own backlog, restored but not worked: "m29 depth spiral, the 1.015/mean-gap amplitude law, gear-7's drifting bracket, Farey-spectrum consequences, the 613 cosine near-collisions" (L172-174). Origins in the range: "Bonus recorded: |H_5(1)|/H0 = 1.015/mean_gap +- 1%, unexplained" (L658); "why gear 5's bracket is real while gear 7's drifts (reproduced by closed form, not derived)" (L695-696), narrowed to "why does the interior correlation cancel the endpoint phase at p = 5 and not at p = 7" (L553-554); "613 cosine-product near-collisions at m31" (L696-697). "m29 depth spiral" has no other mention in the range.
- F6. LP regression: "Cause honestly not reconstructed (round 23 did not save its feasible point)" (L147-148; L3640-3642).

Established laws and superseded briefs (L388-452)

- F7. "measured: fuel abundance may explain gear-37 increment anomaly" (L445-446). No later line tests it; the only related line is the hole ladder's "the 37 explosion heals" (L1109).
- F8. Questions posed in the superseded briefs (rounds 12-14) whose answers are not reported anywhere in this range (the range holds rounds 20-24 only): "whether padding transfers to general d" (L396-397); "tier A's machine-free exclusion as a kernel theorem" (L398); "the excess share vs fuel population: does it saturate or climb (the 0.811 at 31->37 is the warning shape)?" (L405-406); "what does the mod-105 walk give for d = 6, 12, 18 (the densest gaps)? Plus: does the word identity itself transfer to general d?" (L411-412); "F(2,y) = 0 mod 3 as kernel targets" (L421); "Polignac per-d: does the literal cap transfer to d != 2?" (L424-425).

Lateral, rounds 20-24

- F9. r20: "Open, named: kappa(4)=1 mechanism (cross-gear cancellation, kernel-checkable); kappa's log-convex tail as the Wall-V residence (fit top decile vs F - not done this round); lag>=2 R prediction = a transfer-matrix product over the closed-form 3-point kernels (Constructor's frame-1 object - kernels are ready in my scripts); the qualifying suppression trend needs the machine-37/41 joint census (Mechanic); a large-sieve inequality on W_j from the exact spectrum (named, not built)." (L856-861). None is reported done. The joint census reaches "machine 37 at 12.9%" only (L1150-1151).
- F10. r20: "DEFINITION FLAG for Constructor: my measured machine-19 R(1) is 1.28 (positive) under size+residue qualifying, 2.03 under size-only - neither matches R33's reported deficit range; please state R33's exact qualifying set." (L836-838; repeated L863). No reply in the range.
- F11. r20: "The residual shrinks toward 1 with machine size (3 points - watch, not extrapolate)." (L835-836); "the 23->29 supply (6) sits below even its own machine's kappa trend" (L841). Neither is revisited.
- F12. r21: "the Lipschitz-strengthened moment LP (not built)" (L697).
- F13. r21, offered to Formalist: "the depth-closure sum rule at a fixed machine (openings uniform on A_5 -> real total) and the mirror-degeneracy count P - prod(q+1)/2 at m11/13 (finite integer statements)" (L705-707). Not in any Formalist block.
- F14. r21: "full-period m37 ghist would also sharpen (current data is the 12.9% prefix)" (L701-702). Not reported.
- F15. r22: "Untested/named, with the construct that would settle each: is rank_n exactly min(2^n,d1,d2) in a range (finite per machine, not run); the peak-depth law (peaks at 6/8/10/11 vs F = 11/18/25/34 - is peak depth a function of the mean gap?); the machine-29 rank profile (needs a streaming/bitset build ... - deliberately scoped out, not attempted)" (L561-565). The fourth item of that list (the lambda_2 residual) is picked up at L1755-1776 and L2445-2455.
- F16. r22: "Scan-free predictions: m29/31/37/41 mod 35 give |l2| 0.8366/0.8118/0.7900/0.7696, arg +47.09/+49.44/+51.40/+53.17" (L538-540). m29 is scored (L1771-1774). A measured machine-31 mod-35 value is in the range, "|lambda_2| = 0.836951" (L1292-1293), but no line compares it with the predicted 0.8118; m37 and m41 are not measured.
- F17. r22, offered to Formalist: "rank(B) = 2 at a fixed machine and cut (a 2x2 minor plus a rank bound), and the path-decomposition count (#paths = #openings, sum of lengths = P) at a fixed machine" (L575-577). Not taken.
- F18. r23: "Untested, with the construct that would settle each: prove or refute the sigma >= r/2 arity threshold for r >= 2 (the sign condition on the ANOVA means is the whole gap, and it is finite per r); TRANSPORT THE POTENTIAL ACROSS A MERGE STEP - h_new from h_old plus a gear-q' part would be the merge law in certificate form, and the arity ladder prices exactly how much room there is (named, not built); does the numerical-radius SDP admit any tensor-structured dual" (L2480-2485). Round 24 answers only the last item of that list, the dequantisation question (L3475-3477).
- F19. r23: "SCOPED OUT with the cost measured: the OPTIMAL arity-2 bound at m19 ... Feasibility is settled and proved; only the sharpest number is missing." (L2421-2425).
- F20. r23: the exposed-step law is "PARTLY IN CLOSED FORM" - mean and q(1) only (L2465-2469); its shape, "SUPPRESSED at n=1 ... and ENHANCED at n=2" (L2470-2471), has no formula.
- F21. r23, offered: to Formalist "'h satisfies h(k) >= h(k-1)+1 at every blocked k, and osc(h) = F-1' at a fixed machine ..., and the arity-1 no-go T2 ... Also: rank(N^n) = sum_g W_1(g)(g-n)_+ at a fixed machine" (L2494-2498); to the LP thread "worth one joint statement, and worth checking whether the constants agree once both are normalised" (L2499-2501). Neither is reported.
- F22. r24: "Untested (named constructs): partial level-3 on chosen gear triples at m19 L = 25/26 (which triple is the obstruction - the sharpest next probe of the arity law); exact rational PSD completion of the m19 L = 26 point; the V(F) margin's closed form; m29 L* via a sparse reformulation." (L3503-3506); "Unresolved: SA2 finiteness at m29 (cap hit)" (L3481); Formalist candidate "(i) LP(MF) = closure at one step" (L3495-3496).

Harvester, rounds 20-24

- F23. r20: "NO uniform alpha <= 3 increment budget holds over the full even-difference family - (D)'s constant is structured-d-specific; 'closing (D) closes every d' needs per-d constants or an explicit family-argmax exclusion." (L892-894); "CONSTRUCTOR - state whether (D) is priced per-d in light of item 2" (L932). No reply in the range.
- F24. r20: "MECHANIC - a paired-recursion falsification run at 29/31 scale (predict full histogram from old word counts) would be a strong event if COV work allows." (L933-934); "FORMALIST - coef position-freeness / one fixed rung, finite kernel targets if wanted." (L936; listed "NOT TAKEN" at L1072-1073). Neither is reported.
- F25. r21: "for MECHANIC: the pinch gives scan-free population windows at 37/41/53 as a free COV-SAT cross-check row" (L629-630); "For CONSTRUCTOR: the transfer matrix now has an exact eigenbasis, not just eigenvalues" (L628-629); kernel candidates "one word-transfer rung, Pascal eigenvector identity at fixed size" (L633-634). None is used later in the range.
- F26. r22: the per-difference refinement "kappa_d = 2 - (1/log y) sum_{p|d, p<=y} log p/p ... - the first per-difference upper bound in the family" (L2181-2184) is not extended; "Maximiser persistence is NOT monotone in y - it fails at 17, 19, 23 and returns at 29" (L2215-2216) is not explained; the cap law "still holds only under observed non-collision conditions, and the ladder is four points, one of which falsified the extrapolation from the other three" (L2259-2260); "FORMALIST - the delta reduction at a fixed machine and the Bonferroni step of Theorem 3 are finite kernel candidates if ever wanted" (L2262-2264); "UNIT 3 (separate venue): the Lean development - needs packaging, not research" (L2254-2255).
- F27. r23 into r24: "WHAT STAYS INEXPLICIT: exponent 4.266" (L3053); "exactly ONE thing now stands between the note and an explicit exponent ~8: an explicit MAIN-TERM estimate for the nested truncation" (L3067-3068); after round 24 still "Remaining mathematics in the lane is ONE object: an explicit dimension-2 lower-bound sieve near exponent 8 (leads named: ODC Ch.6 explicitness, Blight thesis - not obtained)" (L3583-3585). Formalist candidates "Theorem 3E at a fixed n ..., the invalidity of the per-band truncation ..., and the VALIDITY of the nested upper-tail truncation at a fixed depth pattern" (L3178-3182) are not taken.
- F28. r24: "0.4454 recorded UNVERIFIED (the printed (14.40) remains unread), with a LABELLED speculation: Greaves' review carries 'c close to 1/2.445' one sentence before the 19/36" (L3535-3537); the replacement problems "(P2) Rankin/FGKMT layering (target z log^2 z/(loglog)^{O(1)}, still a construction, still parity-free) and (P3) the paired-Iwaniec upper question" (L3558-3561); "FALSIFICATION TARGET, decidable: one exact h_2 beyond ZM's p_n = 73" (L3562-3563) and "MECHANIC (flag, not a request): h_2(p_n#) at p_n = 151..251 is now the single most decisive number purchasable in this lane" (L3590-3592); the certificates "as run they track ~0.7 z (log z)^2" (L3550) against a proved (1.349 + o(1)) z log z; Formalist "a (P1) certificate at fixed z is finite and decidable; the 19/36 derivation is three Fraction lines" (L3592-3593).

Constructor, rounds 20-23

- F29. r20: "the FLANKED LADDER (add g_L, g_R to the tuple; certify span + flanks > F + q' to zero = the direct rigorous (D) per step)" (L992-993) is not named again; "(Formalist) ... the ladder's validity (finite IE + CRT, per-step finite statement)" (L997-998) is "NOT TAKEN" (L1071) and never taken.
- F30. r20: "NEW EVENT: the R33 lag-2 rebound is partly Markov ... and VANISHES at machine 31 (obs 0.71 < 1 vs pred 1.36) - a regime change at padding onset." (L980-982). Not revisited.
- F31. r21: "Fuel-as-bridges: per-k records' largest bridged old gap FALLS with k (0.84F/0.80F/0.60F at 19->23)." (L736-737); "Honest residuals: lag-1 adjacency is teeth-level (no phase chain sees it); size-floor depths 5-6 keep x2-3 memory beyond (385, value)" (L747-749); "LATERAL - ... the (385, value) residual x0.86-x2.2 is the object your renewal forms should close" (L781-782); "FORMALIST - ... the sum splitting at a fixed machine is a finite integer identity" (L785-786). None is reported.
- F32. r22: "A_kill(41) is recorded as '>= 3, no depth-3 chain of span <= 90', NOT as an exact value" (L1794-1795); round 24 says only "your r22 A_kill(41) span-90 cut is now closeable with F_3(41)=110" (L3855). "the m31 and m37 Kleene runs need only a streamed gap word" (L1799-1801): the machine-31 pass ran in r23 (L2512, L2541); a machine-37 run is not reported. "LATERAL - ... the gap VARIANCE has a closed form through your blocked-run counts B(t) ..., which would make lambda_2 fully scan-free" (L1801-1804): not reported. "FORMALIST - the Kleene identity at a FIXED machine is a finite integer statement" (L1804-1805): "NOT formalised, deliberately" (L1894), and it returns only as round-25 brief item (3) (L205).
- F33. r23: "LATERAL: the phase axis and the history axis are genuinely different information (at 19 -> 23 phase mod 5005 gives the exact 34 where two gaps of history give 35; at 29 -> 31 it is the other way round) - what the corridor knows that history does not is an open question in your lane." (L2662-2665). Not taken up in Lateral r24.
- F34. r23: on the CEGAR count, "HONEST: the oracle is the dumped realised set, so this SIZES the obligation rather than discharging it scan-free" (L2627-2629). Round 24 reduces the query counts (L45-46) and names the scan-free dictionary as the next construct (L51-53); no scan-free discharge is in the range.

Formalist, rounds 21-23

- F35. r21: on the merge law, "the exact histogram transform remains paper+script" (L1653-1654); "M1 (the exact-VALUE law) stays measured" (L1643).
- F36. r22: "Honest gap: the GLUE between the two halves (count over one period of the enumeration = count over residues) needs a periodicity bridge `opSeq (n + 1485) = opSeq n + 5005` that I did not build." (L1910-1912); "NOT formalised, deliberately: the Kleene identity itself ... and the CONVERSE (a potential always exists - that is where nilpotency is used)" (L1894-1896); "The next thing that would move it: a potential whose (C3) does NOT read off a per-machine ladder - that is exactly your 'machine-free' gap, and the formal statement to aim at is `Potential.merged_le_of_potential` with `h` given by a closed form in q'." (L1921-1924). No such h appears.
- F37. r23: "your SANDWICH LEMMA is now my #2 formalisation target ... Your A_4 is #3 ... If you can send E as an explicit list (or a decidable predicate) I can take it next round." (L2776-2786). Neither is in the kernel in the range; A_4 is round-25 item (1) (L202-204).
- F38. r23 addendum: "If you ever do land a fully-consistent certificate at 19->23, send the weights and check whether the optimum is again supported on ONE distinguished gear - that property is what makes the small star form available" (L3257-3259).
- F39. Offered by Mechanic r20 and not taken: "two kernel-checkable finite claims now exist with witnesses: fuel-cap refutations (N_4 = 0 at 37->41, 41->43: finite word lists, finite CRT enumeration each) and the double-padded witness k = 116,431,845,582 (pure arithmetic check)" (L1175-1179).

Mechanic, rounds 20-24

- F40. r20: "Lateral - the pinning classes {10,12,18} mod 35, their exact ties/breaking ...; also lam2 -> phi/3 (your golden gap) as the conjectured limit of a measured matrix" (L1172-1175), with "convergence to phi/3 is CONJECTURED on 7 exact points, no fit" (L1142). Neither is taken up. "Harvester - F(41) = 91 and the hole ladder are new exact values in the F(2,y)-family ...; ZM-style tables have no analogue of the hole lists" (L1179-1181): not taken up.
- F41. r21: "m37 and m41 remain SINGLE-SOURCE, still to be treated as measured-once" (L1493-1494; L1530-1531) - the (43,43) count's flag is cleared at L3375, the multiplicity entries are not. "Shape echo worth keeping: 29->31's only k=4 word was (10,21,10); 37->41's only depth-3 V-run is (14,41,14) - the padded palindrome again." (L1274-1275) - kept, not explained. Tool items left as logged: "cov_count.py's validate() contains a dead branch ... it should be cleaned" (L1582-1584); "covpred41.log ends in a ValueError ... Tool bug, logged" (L1585-1587).
- F42. r23: "CERTIFICATIONS ARE SPAN-CAPPED, FAILURES ARE NOT. The scans examine windows up to a span cap (200-260) ... a certification is conditional on no admissible window above the cap." (L3407-3410). The r23 criterion-ladder certifications carry this condition; no later line lifts it for those rows (the r24 scans state their own cap arguments, L3805, L3830-3831).
- F43. r24, open at close: "PENDING (47,63)" (L3768); "PENDING the four span-141 words" (L3772); "N_4 at both steps is the open computation" (L3774-3775); "the exact A_kill caps and hence the criterion repair - is UNDECIDED at close (k=4 not started ...)" (L3839-3840); "machine 37 exact scan IN FLIGHT (3 of 6 ranges running ..., 3 to rerun ...)" (L3815-3816); "at 31->37 pending only the exact-dictionary cross-check" (L3857-3858); "The twin scan at machine 47 ... was at 5.0M/7.95M openings at close and already shows a 3-window of span 145 (F_3(47) >= 145, witness verification at completion)" (L3834-3836); "F_2(47) exact by the same floor-1 scan ... - the caps table's last soft entry" (L3861-3862).

LP-duality thread, rounds 22-24

- F44. r22: "No level-3 LP THRESHOLD was computed - only its ceiling. The claim 'every fixed degree eventually goes sharp-vacuous' is established for l = 1, 2 only; for l >= 3 it rests on the aggregated relaxation, which is a lower bound, not a proof." (L2043-2045). Also "degree ~10 would still reach y ~ 10^6 - the vehicle is finite-range, not vacuous" (L1992-1993): no certificate above degree 4 is built in the range.
- F45. r23: "The E-term idea: two worst cases that cannot be attained simultaneously, worth one unit each - exactly the species of argument the tolerance route keeps needing (and our miss was exactly one unit)." (L2931-2933) - not taken up. "The consistent relaxation at degree 3 was not run above machine 13" (L2988-2989). "Where neither a certificate nor an exact global point was obtained (19 -> 23) the table says UNDECIDED" (L2998-2999), and in round 24 it is still "UNDECIDED, as round 23" (L3690-3692).
- F46. r24: "NEXT-ROUND ITEMS, PRICED: (1) consistent-only decideC_cert(m19, 33) - one run, minutes, settles the m19 attribution; (2) STAR-3 at m13/17 - the E5 mechanism test; (3) full-comp W*(23) coarse probe (the row alone proves <= 90); (4) the uniform frontier says the composition CAN in principle bite to m37 - whether it DOES at any width below the CW-only threshold at m31-37 is one decideCF run per cell; (5) re-run the prior-art search for the composition itself before any publication use." (L3741-3747); "STAR-3 ... class built this round, float-only, never measured: an honest not-run" (L3728-3730); "23->29 at budget 63: NOT DECIDED THIS ROUND" (L3692), "The cell is genuinely open" (L3701-3702).

## g. CONSTRUCTION ARGUMENTS

Each item gives the argument in the document's words with its lines, then "Stopped:" with the line at which the document itself says the argument ends - a hypothesis left standing, a step that is only measured, a later retraction, or the point past which nothing is derived. Where the document gives no stopping line, that is said. Items are grouped by where the argument is made.

SUMMARY, directives, established laws (L1-459)

- G1. Mirror law. "Every gear q blocks the symmetric pair {u_q, -u_q}, so the opening set is exactly closed under k -> -k mod P; hence maximal gaps come in MIRROR PAIRS whose left endpoints sum to P - F, and a gap can be self-mirror only if 2a + F = 0 mod P." (L1495-1498); "So EVERY entry above is even, and evenness is PREDICTED at 37/41 rather than merely observed" (L1503-1504). Used in the two-gap verdict: "mirror-paired maximal gaps make F + G_2 = 2F tight" (L32-33). Stopped: at 2F - "both machine-free suppliers of the two-gap fact saturate at 2F ... Over budget from 19->23 on." (L31-35). That no gap is self-mirror is by check, not argument ("ZERO self-mirror gaps", L1500). What else the symmetry forces about adjacent gaps is a round-25 question (L199-201).
- G2. Survivor generator. "F_2(M+q') = L (x) K* (x) Sigma (x) K* (x) R in max-plus - the two-gap object has its OWN generator with one skip transition through the unique surviving opening." (L37-39). Stopped: "Verified exact at every full-period step ... 6/6" (L39-40); a kernel statement of it is a round-25 item (L205).
- G3. The owner's frame 2. "The blocking indicator is exactly a sum of q-th roots of unity ..., so every census the project has taken has an exponential-sum form. Gear alignment is a PHASE relation." (L243-245). Stopped: "EVERY trace/moment - equivalently every exponential-sum - attack on lambda_max(A) is a positive combination of the r_L ladder round 21 already computes scan-free." (L2438-2439).
- G4. In the round-20 Lateral brief: "the interior condition is a disjunction and does not factorise - that obstruction is the interesting part, not a reason to stop." (L275-276). Stopped: "kappa is the interior DISJUNCTION isolated" (L803-804), with "kappa(4)=1 EXACTLY ... though the per-gear multiplicativity behind it is FALSE for q >= 7 - a cross-gear cancellation, open micro-question" (L804-807). Harvester, same round: "the interior disjunction DOES factorise r-wise inside coef" (L917-918).
- G5. Construction laws stated in this range without their arguments (L437-452): "Horizon theorem: gears < y decide the open interior (y, y^2) exactly; top gear's unique acts are boundary only" (L437-438); "Composite root law: every squarefree product of set gears acts unshadowed exactly once per window (its own value), if it fits" (L439-440); "Necessity law: gear q needed iff it owns a pseudo-twin (root kill beside a prime) in window" (L441); "Every gear/composite: 2 teeth summing to modulus, shield centred in short umbrella, umbrellas 1/3+2/3, self-blocks own pair" (L449-450). Stopped: "The one open quantity (all equivalent forms): the all-umbrella slot recurs inside every window (Reduction A, kernel-checked equivalent to the conjecture)." (L451-452).

Lateral round 22 (L461-577)

- G6. "b = 1 - (x)e_q reshapes to J - x y^T, so rank(B) = 2 EXACTLY at every cut, every machine (rank(exposure) = 1); same for BS." (L476-477). Stopped: "ONE rank-one correction - the difficulty of F is not dimensional there." (L478).
- G7. Merge cut. "cutting off the top gear, the column depends ONLY on the old machine's opening pattern O in the window and VANISHES unless |O| <= 2 (|T_q'| = 2, n <= q'), so rank_n = [n < F_old] + #singletons + #literal pairs <= 2n+1 ... THE MERGE DIRECTION IS FIXED-ARITY - that is the structural reason the merge law is old-machine-only, now priced." (L479-483). Stopped: inside one machine there is only the bound "rank_n <= min(2^n, d1, d2)" (L485) and the measurement "The sector FILLS whatever dimension a cut provides" (L491-492), giving "NO FIXED-ARITY RULE EXISTS for the window/realizability content" (L493-494).
- G8. "(BS)^n is nilpotent at every depth, so the direction in which the sector grows is exactly the one with no spectrum, no eigenvalues and no bounded-order correlation signature." (L495-497). No stopping line; it is the round's closing statement.
- G9. Path decomposition. "A = BS + (BS)^T is the adjacency matrix of the graph on Z_P with edge {k,k+1} iff k+1 blocked, so A is the disjoint union over the machine's GAPS of PATH graphs" (L502-504); "any diag(w)S^t + h.c. has max degree 2 (paths and cycles only)" (L512-513). Stopped: "THE DICHOTOMY: where the spectrum is rich the operator FACTORISES (Poisson by Berry-Tabor); where the operator does NOT factorise the spectrum is DEGENERATE or EMPTY." (L514-516).
- G10. Corridor hazard. "openings are exactly equidistributed over the exposed phase set E mod m (CRT), so the per-slot hazard is EXACTLY h(r) = rho[r in E]" (L520-522); "the walk never visits a blocked phase, which is why the period is near 8 and not near 17" (L529-530). Stopped: "One modelling step (slot independence)" (L522-523); "THE RESIDUAL IS THE ANTI-CORRELATION" (L534); "gear 5's reality is NOT an endpoint/independence effect - it comes from the slot-to-slot CORRELATION the model discards" (L550-551).

Harvester rounds 21-22 (L579-635, L2124-2264)

- G11. Cap law. "A record window is a maximal gap: no interior openings, so a lift can only fuse ADJACENT gaps, at most TWO ever (3 interiors would need 3 distinct residues in the 2-element tooth set mod q'); best extension = F_old + best adjacent 2-gap sum." (L600-603). At 23->29: "ALL 128 winners reach 75, each at exactly the same four lift residues r in {3,12,17,26} = {+-3, +-12} mod 29 - precisely the two interior separations of the fused word, so the cap law PREDICTS the admissible lifts, not just bounds them." (L2209-2212). Stopped: "caveat: 3-interior impossibility needs q' not dividing the relevant separations (the collision case IS padding)" (L611-612); "it still holds only under observed non-collision conditions" (L2258-2259).
- G12. Pinch. "PINCH THEOREM (proved via depth-sum identity + union bound ...): N2 - sum_t N3 <= n_g <= N2, all closed-form CRT products at any scale ...: paired HL Conjecture B holds PROVABLY inside the sieve" (L617-622). Stopped: "the pinch is full-period; primality lives in (y, y^2], a share y^2/P_y = exp(-(1+o(1)) y) ... Nothing full-period localises into a share that thin." (L2243-2245).
- G13. Holt correspondence. "A twin-slot survivor IS a gap of 2 in Holt's cycle, so a pair of twin-slot survivors at lag g is his constellation (2, 6g-2, 2) with boundary points {0,2,6g,6g+2}." (L2137-2139); "a paired word of length j is a constellation with 2j+2 boundary points and his dynamics carries diagonal q - (#points)" (L2146-2147). Stopped: "Holt's n_{s,J} forbids ROUGH NUMBERS between boundary points; the paired gap population n_g forbids only TWIN CANDIDATES ... the objects separate at once" (L2153-2157).
- G14. Where exponent 2 sits. "exponent 2 is exactly where a survivor in (y, y^2] IS a prime pair (Reduction A). Parity-blocked, not merely unproved." (L2179-2180); round-23 form: "the block at exponent 2 is PARITY (a survivor there IS a prime pair, so ZM Thm 4.1 extracts Goldbach and Polignac), not an arithmetic fact about beta_2" (L3133-3135). Stopped: at that sentence (the label closing is E14).
- G15. Delta reduction and prefilter. "for 3 not dividing e, F_e(y) = 3 G(delta) with delta = e*3^{-1} mod Q depending on e only through delta" (L2187-2189); "a killed run of length L forces the smaller gears' survivors inside the window into <= 2 residue classes mod the held-out gear, which pins delta mod that gear" (L2190-2192). Stopped: used as an exhaustive-search filter only; "the delta reduction is essentially their Proposition 1.5(2)" (L2223-2224).
- G16. "a deficit cannot exceed the increment" (L2198-2199). Used once, to refute the doubling; nothing further.

Lateral round 21 (L637-707)

- G17. Pole phase. "126 = 90 + 36 = arg(omega/(1-omega)), omega = e(1/5): the Abel-pole phase of any one-sided integer histogram at frequency 1/5 ... H_p(k) = pole * B where B = the DIFFERENCED histogram's transform - the measured constancy IS 'B is real'" (L643-647). Stopped: "HONEST LIMIT: in that model the phase is a PLATEAU, not a pin" (L654-655); "why gear 5's bracket is real while gear 7's drifts (reproduced by closed form, not derived)" (L695-696).
- G18. Product spectra. "Unitaries (shift, renewal) are exact CLOCKS (single cycles, spacing delta(s-1)) - rigid extreme, proved." (L661-662); "mirror symmetry accounts for every degeneracy" (L667-668); "any CRT-product spectrum is Berry-Tabor/integrable -> Poisson by construction; a GUE-bearing operator needs gear COUPLING, i.e. lives on the non-tensor sector" (L668-670). Stopped: "the same B = I - (x)E_q obstruction that is Wall V in operator form. The two failures are one failure." (L670-671).
- G19. Pruned inclusion-exclusion. "E(L) = # L-runs of blocked slots via IE with HEREDITARY-ZERO PRUNING is exact and cheap - F = 11/18/25/34 at machines 13/17/19/23 recovered from position laws alone, no scan" (L680-682); Constructor's form: "nonzero subsets are downward-closed, so cost = |{T : N(T) > 0}|, order-free" (L754). Stopped: "Bonferroni certifies NOTHING short of full depth (k* = max depth + 1 at all four)" (L683-684); "padded tuples exceed the 3e8-node budget (cost ~exponential in span; dead at span 99)" (L759-760).

Constructor round 21, with the round-21 kernel forms (L709-786, L1633-1644)

- G20. Two-teeth kill spacing. "T1 the tooth-difference residues ARE the literal letters {2u', q'-2u'}; T2 spacings = 0/+-2c mod q'; T3 nonzero signs STRICTLY ALTERNATE (padded transparent); T4 min 2u'; T5 FUEL-SPAN LAW k <= 1 + span/(2u')" (L717-720); in the kernel "`kill_period`: alternation, consecutive spacings sum to exactly q' ... `kills_gap_ge`: ANY two kills >= 2u' apart ... Gear side conditions discharged from 6u' = q' -+ 1" (L1637-1642); consequence "T3 + max_span force all four k=4 windows to be (10,21,10)" (L722-723). Stopped: "MEASURED M1: realized spacing values are EXACTLY {2u', q'-2u', q'} - never 2u'+q' or 2q', which the residues admit" (L720-722); "M1 (the exact-VALUE law) stays measured" (L1643).
- G21. Sum splitting. "B_new S_new = (B_M S_M)(x)S' + (E_M S_M)(x)(B'S') - adding a gear is an exact Kronecker recursion; masked permutation => no cancellation; CRT separates the factors, and right-realizability IS the spacing law." (L727-729). Stopped: "NO function of the marginal data bounds the index of the sum ... delta <= q' is decided by >= 3-point joint realizability of spacing-compatible kill patterns - (D) located exactly" (L731-735).
- G22. Corridor phase as the carrier. "THE ANTI-CORRELATION'S CARRIER IS SMALL-GEAR PHASE." (L743); Mechanic r20: "Mechanism measured directly: big-gap left endpoints are PINNED mod 35 ... the state must carry corridor phase (mod 35 at least), not the last gap." (L1126-1135). Stopped: "lag-1 adjacency is teeth-level (no phase chain sees it); size-floor depths 5-6 keep x2-3 memory beyond (385, value)" (L748-749); "Depth-4 V-runs: exact 0 vs hybrid 0.52-0.58 - the cap is still invisible to every chain" (L1297-1298); and in r23, "I was refining the wrong axis: the missing information is joint realizability of consecutive gaps, not a finer congruence." (L2545-2547).

Lateral round 20 (L788-867)

- G23. Depth sum. "Every opening pair at lag g is the endpoint pair of exactly one window; CRT counts the pairs." (L795-796); in the kernel, "(strict monotonicity is the whole proof)" (L1904). Stopped: it yields an upper bound only, "W_j(g) <= prod_q c_q(g) for EVERY depth j" (L796); kernel side, "Honest gap: the GLUE between the two halves" (L1910-1911).
- G24. Frequency space. "The DFT factorises over gears, is REAL and closed form: hat_q(j) = -2cos(2 pi j u/q) ... tripled teeth are ADJACENT residues at the antipode, hat_q(3) = -2cos(pi/q) -> -2: at local frequency 3 every gear is nearly a single point in phase" (L813-818). Stopped: "histogram = closed-form arithmetic x smooth renewal, with named lines" (L824).
- G25. Flank-sum corridor. "The 4-point shape {0, gL, gL+s, s+T} (s = span, T = flank sum) can be blocked only by gears 5,7 (completeness lemma), so mod 35 decides. Result: 0 of 1225 (s,T) classes are blocked ... Yet 51.6% of individual (gL,s,gR) mod-35 SPLITS are blocked - the sum always survives through the split disjunction." (L843-849). Stopped: "(D) IS NEVER CORRIDOR-FORCED" (L843).
- G26. "THE ANTI-CORRELATION (D) NEEDS IS GENUINELY BEYOND 3- AND 4-POINT CRT ARITHMETIC - it lives in the interior condition at qualifying lags." (L833-835). No further line.

Harvester round 20 (L869-936)

- G27. Paired Holt recursion. "coef(w) = #{r in Z_q' : r,r+g not in T; every interior partial sum in T}, position-free" (L908-909); "length-j word survival is q'-2j-2 ...: the paired system contracts TWICE as fast per word length" (L912-914). Stopped: "the anti-correlation deficit / p_j is now poseable as a spectral statement over a matrix we can write down" (L915-916) - posed, and given an eigenbasis in r21 (L623-627), with no bound drawn from it in the range.
- G28. Why 13. "Crossover mechanism: d(B)/B ~ 2g/p vs d(h_2)/h_2 ~ 2r/p, sign flips at gap ~ r." (L881); "winners extend winners at 7->11 and 11->13 ... and never again" (L883-884). Stopped: the "never again" is reversed at 23->29 - "refuting my own pre-registered 21 AND round 21's 'clean extension is permanently dead'" (L2205-2206).

Constructor round 20, with kernel forms (L938-1001, L1603-1612)

- G29. R39. "By the merge law every new gap is a window sum whose interiors are residue-qualifying (g mod q' in {0, +-2c}), so EXACTLY: F(M+q') <= max(F2, max_j qualmax_j)" (L943-945); in the kernel, "a MergedWindow (survivors at both ends, every interior opening killed) has residue-qualifying interiors ..., which meet the size floor" (L1604-1606). Stopped: "(D) at alpha = 3 follows from max(F2, max_j qualmax_j) <= F + q' - three census quantities" (L945-946); kernel form holds "whenever F2 and every qualifying-spectrum value Q_j (j >= 3) are bounded" (L1607-1608).
- G30. Renewal ladder. "for any chosen interior set Y, #(X exposed, Y blocked) = sum_{T subset Y} (-1)^|T| prod_q c_q(X u T) - exact CRT closed form, no period scan" (L957-959). Stopped: "NO zero certificate reached (2^|Y| bars full exactness) - rate bounds only." (L965).
- G31. Operator frame. "there is NO spectral gap: the renewal operator is a permutation - decorrelation is an aggregation phenomenon. What survives exactly is NILPOTENCY: F(M) = nilpotency index of BS" (L968-970). Stopped: "no fixed-order transfer matrix on gap values can carry the law; the deficit's memory is longer than any fixed lag." (L975-977).
- G32. Tropical side. "F_j <= longest path in the pair-support graph - exact at j=2, lossy from j=3" (L984-985). Stopped: "cyclic from 19 on while realized depth still caps: THE DEPTH CAP IS A >= 3-POINT PHENOMENON from machine 19 onward" (L986-987).

Formalist rounds 20-22 (L1003-1082, L1594-1668, L1809-1927)

- G33. Literal cap. "a literal word at gear q' has fewer than capC(q' mod 210) letters, so R21/R26's word list (alternating words, two per length, lengths 1..capC-1) is COMPLETE as a function of q' mod 210 alone." (L1015-1017). Stopped: "(A), (B), (C) now all closed, (E) closed-but-off-target, (D) open as ever." (L1022-1023); and "only the PADDED part is uncapped" (L1692).
- G34. Flatness. "any word whose letters meet the floor makes its merged window QUALIFYING - and both alphabets do ... Q_j <= F + q' AT EVERY DEPTH gives (D) for every floor-respecting word of every length" (L1027-1031). Stopped: at a per-machine hypothesis - "prove QualBound instances, conclude (D) at that machine" (L1034-1035).
- G35. "`no_big_run` (no four consecutive gaps all >= 8: Q_6(19) = 0, so NO qualifying window of ANY depth >= 6 exists). Hence `qual_bound_all`" (L1617-1619); "NO machine-23 period scan was needed: the merge law replaced a 37.2M-slot scan." (L1629). Stopped: at the next rung - G36.
- G36. The merge law is one-step. "R39 CONSUMES an F_2 and a qualifying spectrum and PRODUCES a bound on single gaps - not the form the next rung needs ... the best merge-law-only bound on F_2(23) is 2*47 = 94 against the <= 63 the next rung requires" (L1861-1864). Stopped: "NO FUNCTION OF THE OLD MACHINE'S MARGINAL DATA SUPPLIES THE NEXT RUNG'S INPUT - each rung needs its own scan." (L1867-1868); again in r23, "F_2(23) <= 63 CANNOT be got from F(23) <= 34 by doubling - 2*34 = 68 > 63, misses by five." (L2773-2774).
- G37. Potential at a machine. "at any machine with a Q_J = 0 (all five scanned machines have one ...), the tail function unfolded to depth J-2 IS a potential and (C3)'s cases ARE that machine's ladder." (L1891-1893). Stopped: "These files make the target statement precise; they do not prove (D)." (L1898-1899).

Mechanic rounds 20-21 (L1084-1592)

- G38. COV as CRT+SAT. "every gap/window/pair/fuel occurrence question is a ~300-var CNF over gear phases (two classes at separation -2u_q, one free phase per gear, CRT realises any phase vector)" (L1100-1103). Stopped: "COV-SAT gives upper bounds only by refutation, and refutations at 13 gears run hours per instance - THAT, not raw compute, is the blocker." (L1413-1415).
- G39. Litcap and the margin. "MARGIN TRACKS LITCAP, NOT q'. Mechanism: litcap sets ell_max, so a higher litcap admits DEEPER qualifying windows and a larger max_j Q_j." (L1379-1380). Stopped: "litcap READING WEAKENED ... ACROSS machines on exact numbers it does not order" (L3355-3357).
- G40. "cap F_3 <= F_2 + F_1 = 90 + 88 = 178 (theorem). litcap(41) = 2, so depth 3 is the only binding depth" (L1192-1193). Nothing further is drawn.
- G41. Frame identity. "the frame identity F_adjacent = 3 F_slot ... determine F(y) outright" (L1419-1421). Stopped: it needs the corpus ladder value, and "the corpus has NO F(2,47)" (L1444-1445).
- G42. "the F_2 maximiser IS the minimum gap 2 abutting a maximal gap 88: 2 + 88 = 90 ... So the lemma-1 margin F_2 - F = 2 at machine 37 is not luck - it is the minimum gap sitting next to the record" (L1510-1515). An account of one machine; no general statement follows.

Constructor round 22 (L1670-1807)

- G43. Three arities. "A residue-qualifying run is not a kill chain: the kernel-checked T3 alternation forbids two consecutive letters of the same nonzero class." (L1678-1680); "the 172 (8,8) pairs are T3-dead" (L1698); "(14,41,14) is two class-a letters with a transparent padded link, hence T3-dead" (L1700-1701). Stopped: "its LITERAL part is capped by litcap(q' mod 210) <= 6 forever (proved, R20) and only the PADDED part is uncapped" (L1691-1692); "m41 shows litcap is an envelope, not a predictor" (L1694).
- G44. "the OVERLAP LEMMA (run_{m+1} = 0 unless two realized m-words overlap) ...; and the SPAN CEILING A_res <= min{j : F_j < 2u' j} (from T4 + F_j)" (L1702-1704). Stopped: "true at all eight machines but loose by ~2x - the arity is NOT span-limited, it is limited by joint realizability, which is exactly (D)'s content." (L1705-1706).
- G45. Kleene generator. "K is nilpotent with index = A_kill, so K* is a finite sum - but the statement never names a depth, and its m-th layer is exactly qualmax_{m+2}" (L1720-1722); "(D) at alpha = 3 holds IFF there is a potential h with (C1) ... (C2) ... (C3) ... Every clause is a ONE-STEP, ONE-OPENING inequality" (L1723-1726). Stopped: "THE GENERATOR IS ARITY-FREE BUT NOT YET MACHINE-FREE, and corridor phase alone does not make it so." (L1748-1749).
- G46. Class-level abstraction. "Abstracting the opening to a bounded class (taking edge weights = max realised gap) gives a SOUND class-level max-plus system ... THE VALUE-ONLY ABSTRACTION IS CYCLIC EXACTLY WHERE A_relax >= 3 ... a non-nilpotent tropical operator bounds nothing at all. Adding corridor phase mod 35 restores nilpotency at both" (L1732-1745). Stopped: "AT 29 -> 31 NO BOUNDED STATE TESTED CERTIFIES" (L1746); the reason is given later by T1 (G69) and the repair by A_m (G76).
- G47. lambda_2. "The phase chain adds the next gap mod M, so its transition matrix is (under phase-value independence) the CIRCULANT of the gap distribution and lambda_2 = phat(1)" (L1756-1758). Stopped: it "understates the MODULUS by a remarkably stable 0.0237/0.0253/0.0268/0.0278/0.0282 - that deficit IS the phase-value correlation, i.e. the corridor pinning" (L1761-1763); in r23, "In the exposed-step coordinate a phase-blind chain is an exact CIRCULANT on Z_e ... THE DEFICIT IS ENTIRELY THE NON-GEOMETRICITY OF THE STEP LAW" (L2451-2454), with the step law only "PARTLY IN CLOSED FORM" (L2465).

LP-duality thread rounds 22-24, with Formalist's covering certificates (L1929-2045, L2722-2735, L2803-3016, L3184-3259, L3595-3747)

- G48. Covering formulation. "A window of W slots is covered iff every slot is blocked by some gear, and by CRT choosing the window position IS choosing one phase per gear independently, so max coverable width = F(M) - 1 EXACTLY." (L1939-1941). Stopped: at the relaxation - "for every fixed degree the integrality gap becomes infinite at a computable machine; no fixed-arity covering certificate exists" (L1990-1992), itself "established for l = 1, 2 only" (L2044).
- G49. Pair visibility. "Pair variables enter only NEGATIVELY, so if some phase pair of (q_a,q_b) blocks no common slot of [0,W), all of that pair's mass goes there and the pair leaves the LP. Each of the 4 tooth combinations kills at most W phase pairs, hence q_a q_b > 4W => the pair is INVISIBLE." (L1964-1967). Stopped: "an ARTEFACT OF THE MISSING CONSISTENCY, not a fact about the machine. Under consistency no pair can leave, because it cannot pick a zero-overlap phase pair unless its marginals allow it." (L2849-2851).
- G50. Degree law. "Level 1 has infinite gap from machine 13 (sum 2/q = 5112/5005 >= 1 - the uniform certificate is exact and machine-independent)" (L1953-1954); "the moment degree a certificate must carry at machine y is about 2*S1(y) ~ 4 log log y - UNBOUNDED" (L1989-1990); for chain cuts, "the slope is AFFINE in S1 ... giving a rigorous death machine for every depth-t chain" (L2003-2005). Stopped: "for l >= 3 it rests on the aggregated relaxation, which is a lower bound, not a proof" (L2044-2045).
- G51. Consistency against degree. "A degree-l cut is a statement about ONE position ... Consistency is a statement ACROSS BLOCKS: it forbids gear a's phase distribution and pair (a,b)'s phase-pair distribution from being different objects. No per-position moment inequality can see that" (L2840-2845). Stopped: "Consistency buys WIDTH, not MACHINES: the uniform product measure is a global distribution, hence a feasible point of the consistent relaxation too, so every ceiling machine from round 22 is unchanged." (L2899-2902).
- G52. Near-tightness. "B(y)/F(y) = 1 + (y - (F(y) - F(prev)))/F(y) and y/F(y) -> 0. So the certificate must be NEAR-TIGHT at every step, exactly where the achievable gap at fixed degree is growing." (L2895-2897). No further line.
- G53. Self-similarity. "the slots blocked by BOTH gear q_i and gear q_j are four arithmetic progressions mod d = q_i q_j, and under t |-> (a-c)/d each of them, seen by the gears below q_i, is AGAIN A TWO-TEETH MACHINE - gear q keeps a symmetric tooth pair {s_q +- v_q} with half-width v_q = (6 q_i q_j)^{-1} mod q determined and centre s_q free." (L2924-2928); of Costello-Watts, "its pair term is the exact survivor count of a smaller machine, so its effective degree is unbounded and the ceiling does not bind it" (L2919-2921). Stopped: "the Costello-Watts family CANNOT prove a merge step at any machine" (L2941-2942); and inside the round-24 composition, "the residual worst-casing INSIDE n_ij (each pair term privately minimises the lower gears' phases) is the same consistency failure one level down", with STAR-3 "never measured" (L3725-3730).
- G54. Composition row. "Both parents relax one identity: open(r) = W - sum_q S_q(r_q) + sum_{i<j} N_ij(r) ... every blocked window satisfies ONE extra valid row sum_q S_q(r_q) - sum_{i<j} n_ij(r_i, r_j) >= W" (L3662-3668). Stopped: "NO NEW MACHINE: 19->23 stays undecided, and 23->29 went from REFUTED (round 23, by uniform) to OPEN-BUT-UNDECIDED (the run starved)." (L3723-3724).
- G55. One distinguished gear, and the palindrome. "the certificate is supported on ONE DISTINGUISHED GEAR - all 37 nonzero dual weights sit on rows (i, 5) ... (b) it is a PALINDROME, y_i = y_{36-i} exactly - the mirror symmetry k -> -k showing up in the dual." (L2727-2732); "THE FIX IS TO KEEP THE PHASES UNDER ONE QUANTIFIER ... THE OPTIMUM IS SUPPORTED ON ONE DISTINGUISHED GEAR (all weights on rows `(i,5)`), so gear 5's marginal is the only one that needs tying." (L3206-3212). Stopped: "Being weaker, it INHERITS your 19->23 status rather than improving on it: a star certificate there would imply a fully-consistent one, which you searched for and did not find." (L3254-3255). The single-gear support is observed, not argued: "it has now held at machines 13, 17 and 19" (L3259).
- G56. Vacuity at 23->29. "23->29 is VACUOUS at degree 2 even WITH consistency, because the uniform product measure is a global distribution and hence feasible for the consistent relaxation too." (L3243-3244). Stopped: for the composed object the same measure "NO LONGER REFUTES it (E_u[f] = +3.27 > 0 violates the row - round 23's refutation rested on uniform)" (L3699-3700).

Marked spectrum, lap phase, deletion ladder, dictionaries (L2047-2122, L2266-2341, L2580-2608, L3261-3426, L3748-3862)

- G57. Marked spectrum. "'Killed' is phase-relative (gear q' kills {c-u', c+u'} mod q', and every phase c occurs because the old period repeats q' times inside the new one), so admissibility is 'SOME phase c kills all unmarked interiors' - checkable on the old machine. Dropping the requirement that the MARKED openings survive that phase is exactly what makes it a relaxation, hence Q_j(new) <= Q^[j](old)." (L2058-2063); exact form, "Then x_0, marked..., x_J are precisely the consecutive NEW-machine openings of that window, and since every phase c occurs ..., the scan over (window, phase) pairs covers every new-machine window." (L2307-2310). Stopped: "This is a CENSUS, not a proof." (L2093) - the proof is G58.
- G58. Sandwich lemma. "in a relaxed window the surviving interiors S are a SUBSET of the marked set, so their mutual distances also clear the floor; extending the window to the nearest survivor on each side gives a genuine NEW-machine window of |S|+1 gaps clearing the floor, of span >= the relaxed span. Hence Q_J(new) <= Q^[J](old) <= max_{j <= J} Q_j(new)" (L2587-2591). Stopped: it moves the scan to the old machine and does not remove it - "it replaces the phase quantifier by a phase MAXIMUM, which in a functional kernel encoding still costs one walk per phase" (L2771-2772); it is a formalisation target, not a kernel theorem, in the range (L2776).
- G59. Lap-phase transfer. "A window of the machine r GEARS AHEAD is a window of THIS machine plus r free CRT phases; requiring the endpoints and the marked openings to survive makes the correspondence EXACT." (L3302-3304); "adding a gear costs about 1.7x, not about q' - the phase walk prunes on 'this gear cannot kill enough of what is left'" (L3313-3314); floor-1 use, "the floor never enters Corollary A, so a = 1 computes the UNRESTRICTED spectrum of a machine r gears ahead" (L3801-3802). Stopped: "CERTIFICATIONS ARE SPAN-CAPPED, FAILURES ARE NOT." (L3407); and the criterion it feeds "*** FAILS ***" at 43->47 and 47->53 (L3335-3336).
- G60. Depth the merge law needs. "The merge law only needs depths j <= k_max + 1 (a chain of k deleted openings merges k+1 gaps) ... SO ANY PROVEN CAP k_max <= 4 AT 43->47 AND 47->53 RESTORES THE CRITERION." (L3344-3347). Stopped: "What those steps need is A_kill(43) and A_kill(47)" (L3347-3348); in round 24 "UNDECIDED at close (k=4 not started ...)" (L3840).
- G61. Why the all-depths criterion fails. "the floor a = 2u' grows with the added gear (16 at m43, 18 at m47) while the mean gap grows only to 6.26 and 6.54 slots, so a qualifying window is a run of consecutive gaps each ~3x the mean. Up to machine 41 the deep such runs are simply ABSENT ...; at 43 and 47 depth-7 runs exist for the first time, and the criterion maximises over them. Arithmetic, not asymptotic." (L3349-3354). No further line.
- G62. Deletion ladder. "F_{r+1}(M) <= F(M + r more gears) - r new gears buy r rungs of the F_j ladder, one designated kill each (proved ...)" (L3364-3365); and "the three span-141 k=4 candidate words at 43->47 are ZERO BY THEOREM (a 4-chain occupies a 3-gap window)" (L3833-3834). Stopped: it gives caps only; the exact values still come from a witness plus a scan or SAT (L3370-3371, L3800-3806).
- G63. Dictionary transfer. "a machine-37 tuple is a machine-31 window whose killed interiors lie in the two teeth of ONE phase of 37, and whether a phase kills an interior (or an endpoint) is decided ENTIRELY by the window's PARTIAL SUMS MOD 37 - so the m37 dictionary is a pure arithmetic function of machine 31's j-tuple dictionaries with no m37 scan at all." (L3388-3392). Stopped: "The obstruction is depth (j to ~10, and the j-tuple count grows ~7.7x per level)" (L3392-3393); as built it is a superset - "The inflation is the counting boundary measured on dictionaries - walks whose m-windows are all realised but which never co-occur - so the transfer supplies certificate inputs, not censuses." (L3825-3827).
- G64. Kill-chain enumeration. "kill-chain words enumerated by three theorems (residue legality, T3 window validity, deletion-ladder span caps + hole lists)" (L3758-3760). Stopped: each surviving word is then "decided by CRT+SAT" (L3760), and "N_4 at both steps is the open computation" (L3774-3775).

Lateral rounds 23-24 (L2343-2504, L3428-3506)

- G65. Jordan form. "N = BS acts by N e_k = b(k+1) e_{k+1}, so N is PERMUTATION-similar (hence unitarily equivalent) to (+)_g J_g^(+)W_1(g) - ONE NILPOTENT JORDAN BLOCK PER GAP." (L2352-2354). Stopped: "ALL of them are functions of the gap histogram alone - none can bound F except circularly." (L2360-2361).
- G66. Norm cliff. "N^n is a PARTIAL ISOMETRY, so ||N^n||_op = 1 for n < F and 0 after; no decay rate exists, and any envelope ||N^n|| <= C lam^n forces C >= lam^(1-F), i.e. F SITS ENTIRELY IN THE CONSTANT (why every analytic frame stalled, stated exactly)." (L2365-2368). Stopped: "the envelope constant is EXACTLY 2^osc(h) ..., so extracting F from any envelope constant is re-deriving a potential certificate" (L3472-3474).
- G67. Kernel flag. "ker N^n is a COORDINATE subspace, so the kernel flag is a nested family of SUBSETS of Z_P; its dimensions are histogram data (circular) while its POSITION against the CRT gear basis is not a unitary invariant at all" (L2377-2380). Stopped: "invariants = histogram, growth = alignment of the kernel flag with the gear tensor basis" (L2381-2382) - an identification with the round-22 rank profile; nothing further is drawn from it.
- G68. Potential certificate. "For h : Z_P -> R with (*) h(k) >= h(k-1) + 1 at every BLOCKED slot, F <= 1 + osc(h), and it is TIGHT ... So F is exactly an LP optimum and the ONLY thing that can fail is the certificate's ARITY." (L2385-2390). Stopped: at the arity ladder (G69, G70); the step that would continue it, "TRANSPORT THE POTENTIAL ACROSS A MERGE STEP", is "named, not built" (L2482-2484).
- G69. T1. "a potential depending only on k mod m for a PROPER divisor m of P certifies NOTHING - every class mod m contains a blocked slot, so (*) forces h to increase all round the m-cycle: 0 >= m. A state that has forgotten a gear cannot see that a slot is blocked." (L2391-2394). Given as complete ("proved, one line").
- G70. T2. "an arity-1 (per-gear) potential exists only if sigma(y) = sum_{5<=q<=y} 1/q < 1/2 ... sigma DIVERGES: ARITY-1 CERTIFICATES DIE AT MACHINE 13 AND NEVER RETURN." (L2396-2399); "'No fixed-arity rule exists' now has an arithmetic SOURCE: the divergence of sum 1/q - the same divergence that makes the sieve hard." (L2430-2432). Stopped: for r >= 2 it is a "THRESHOLD LAW (conjectured; the derivation and its one gap - a sign condition on the ANOVA means - are both written down)" (L2415-2416).
- G71. Moments. "a closed walk's support is an interval, so it demands exactly an L-run of blocked slots ... So EVERY trace/moment - equivalently every exponential-sum - attack on lambda_max(A) is a positive combination of the r_L ladder" (L2436-2439). Given as complete.
- G72. Weyl across the merge. "the longest run of consecutive NEWLY-blocked slots is exactly 1 at every step 11->13, 13->17, 17->19, 19->23, so lambda_max(Delta) = 1 ... The merge step's content is WHICH edges are added, never how many." (L2440-2443). The "exactly 1" is stated for four steps with no reason given.
- G73. LP of the machine-free system. "The machine-free system MF_m is a longest-path/max-plus closure, and ITS OWN LP IS EXACT ... Hence every convex relaxation sandwiched between the LP and the truth - every Lasserre level, every SDP - returns exactly the closure value." (L3438-3442). Stopped: "the 125-vs-74 gap at 29->31 is 100% edge set (support), 0% relaxation gap" (L3443).
- G74. Three-gear obstruction. "EVERY certificate of F(19) <= 26 needs THREE-gear information; no pairwise reasoning, linear or semidefinite, can see the obstruction." (L3461-3463). Stopped: "which triple is the obstruction" is an untested named construct (L3503-3504).
- G75. "Any machine-free route must either grow arity with the machine or import realised-tuple facts (Constructor's 6,395), which the round's two halves now bracket from both sides." (L3487-3490). No further line.

Constructor round 23 (L2506-2665)

- G76. A_m. "state = the last m-1 gap VALUES ..., edge iff that m-tuple of consecutive gaps is REALISED in the period and T3 permits it. The value is then IN the state, so the edge weight, the base and (for m >= 3) the LEFT FLANK are all EXACT instead of maxima over a class. Sound at every m, non-increasing in m" (L2528-2532); "A_m ESCAPES T1 because its state is a tuple of gap VALUES, not a residue class, and its edges carry machine-specific facts." (L2636-2638). Stopped: at the word "REALISED" - Formalist: "its soundness is NOT kernel-checkable as it stands: the edge relation is 'this 4-tuple of consecutive gaps is REALISED in the period', a claim about 1,078,282,205 slots at m29." (L2780-2781).
- G77. The J=5 object at 29->31. "layer k (a chain of k links) is a window of k+2 gaps, so layer 3 IS the J=5 window." (L2557-2558); "The flank envelope of (10,21,10) collapses 29 -> 22 -> 7 as the required context deepens. That collapse IS (D) at this step, and no 2- or 3-point census can see it" (L2572-2573). No further line.
- G78. Machine-free system. "Replace 'realised m-tuple' by 'CORRIDOR-ADMISSIBLE m-tuple with values in 1..F' and the edge set depends only on (F, q')." (L2610-2612). Stopped: "neither a finer corridor modulus nor more history buys one unit once 'realised' weakens to 'corridor-admissible' ... Layer 0 alone - lemma 1, F_2 <= F + q', with no chain in it - is 2F or 2F-2 at every step and fails machine-free from 19 -> 23 on: the machine-free wall is the TWO-GAP statement" (L2614-2618).
- G79. CEGAR. "the bound falls 125 -> 86 in 13,460 queries and then STOPS, because 86 = 43 + 43 is layer 0 and layer 0 uses no edge at all." (L2623-2624). After round 24: "CEGAR WITH STATE+EDGE REFINEMENT NEEDS NO GIVEN INTEGER ... THE OBLIGATION IS EXACTLY THE TWO-GAP STATEMENT, AND IT DESCENDS." (L45-48); the oracle answering the queries is still "the dumped realised set" (L2627).

Formalist round 23 (L2667-2800)

- G80. Phase factorisation of the scan. "machine 23's period is 1,616,615 x 23, so scan the 323 slices machine 19 ALREADY uses with an inner 23-fold loop over the gear-23 PHASE. That is EXACT ... the machine-19 walking is IDENTICAL for 21 of the 23 phases (gear 23 kills only 2 phases at any one opening)" (L2752-2762). Stopped: "a term-rewriting kernel cannot say 'evaluate once, then branch'" (L2767); and after the round-24 fix, "THE PER-RUNG SCAN VEHICLE ENDS HERE: the same factorisation at 29->31 costs ~170 h (7,429 outer slices, no reusable family, 29-fold inner loop)" (L73-74).

Harvester rounds 23-24 (L3018-3182, L3508-3593)

- G81. "sifting n and N-n is the same two-classes-per-prime problem as the paired Jacobsthal function" (L3043-3044). Used to locate a tool (ODC Thm 7.7); nothing further is drawn.
- G82. Capacity. "covering CAPACITY sum omega(p)/p is 1.34/1.46/1.76 (ordinary) against 2.19/2.41/3.01 (paired) at z = 13/19/73 - the ordinary covering is COUNTING-CONSTRAINED at every computable size, the paired one is not." (L3159-3162). Stopped: "RETRACTED (mine): the round-23 capacity argument - capacity is not scale-free" (L3555-3556).
- G83. Theorem (P1). "the paired covering only has to reach the z-ROUGH numbers - the smooths are covered free by the 0-classes - a set ONE LOG thinner than the ordinary problem's 'every integer' ... (greedy on the largest nonzero class per prime, shrink (p-2)/(p-1), the twin constant appears; then matching; then CRT)" (L3542-3547). Stopped: at "(1.349 + o(1)) z log z"; the next layer, "(P2) Rankin/FGKMT layering (target z log^2 z/(loglog)^{O(1)}, still a construction, still parity-free)", is posed and not done (L3558-3560).
- G84. Pre-sieve. "Pre-sieving below p_0 costs exactly one factor N_pre = prod_{p<p_0}(p - omega(p)) in the 2E constant, and N_pre(5) = 1 (gear 3 keeps one class) - so pre-sieving 2 and 3 is FREE" (L3570-3572). Stopped: "FLOOR: K -> 1 gives s* -> 14.169 > 14, so 15 is the smallest integer exponent FI 7.7 can EVER give at kappa = 2" (L3576-3577).

## e. CLOSINGS - additions from the second read

Five closings noted on the second read that are not among E1-E70 above. Same classification key as section e. E1-E70 are unchanged.

- E71. Bonferroni truncation for the blocked-run counts. "Bonferroni certifies NOTHING short of full depth (k* = max depth + 1 at all four)" (L683-684). (i) - the four machines' own k* values (machines 13/17/19/23, L681).
- E72. The q'=53 test as a question about (D). "CONSEQUENCE FOR THE ROUND'S FRAMING: the q'=53 question is NOT about (D) - (D) holds there with margin +26 = 0.49 q'. What was at stake was the vehicle." (L3298-3299). (i) - exact values: "47->53 +26" (L3296), F(47) = 118 and F(53) = 145 (L3285).
- E73. The machine-29 exact-negative LP run. "The machine-29 exact-negative run was stopped as REDUNDANT: round 22's completion test already proves exactly that the uniform product measure kills every degree-2 cut there." (L2995-2997). (ii), cited to round 22's completion test (L1973-1980). For the round-24 composed row the product measure no longer kills at m29 (L3684-3689).
- E74. Other constant-free sieve statements as the tool for the explicit rung. "ODC Thm 6.9 needs s > 9 kappa + 10 log K (28.986 at K = 3, 18.926 at K = 1.097); ODC Cor 6.10 ... (37.360 / 26.294); ODC Thm 7.7 needs 18.308 / 14.532. THEOREM 7.7 STANDS." (L3098-3101). (i) - the quoted numbers.
- E75. A star (phase-tied) certificate at machine 23. "So I did not attempt machine 23 (37,182,145 tuples) and I am NOT claiming that rung is reachable." (L3255-3256). None of (i)-(iv) exactly: the stated reason is an implication from another lane's search, "a star certificate there would imply a fully-consistent one, which you searched for and did not find" (L3254-3255), and that search ended "UNDECIDED", not refuted (L2884).

## Item counts for Document 1

a 123 (A1-A123); b 164 (B1-B164); c 46 (C1-C46); d 12 (D1-D12); e 75 (E1-E70 and E71-E75); f 46 (F1-F46); g 84 (G1-G84).

LANE 42 COMPLETE
