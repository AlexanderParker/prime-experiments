# Lane 45 reader report

Files and line ranges covered by this report (paths relative to C:/dev/primes):

1. docs/proof-search/archive/harvester-full-r20-24.md, lines 1-1556 (whole file). Section "Document 1".
2. docs/proof-search/archive/lateral-full-r1-19.md, lines 1-1848 (whole file). Section "Document 2", stretch A (lines 1-952) and stretch B (lines 953-1848).
3. docs/proof-search/archive/lateral-full-r20-24.md, lines 1-1303 (whole file). Section "Document 3", stretch A (lines 1-486) and stretch B (lines 487-1303).

Every line in the lane list is covered: yes. Nothing in the list was left unread.

How the coverage was reached. This lane had two readers. The first reader was cut off by an outage and left the sections for Document 1, Document 2 and Document 3 stretch A; the coverage of those sections is taken from their headings. The second reader read that partial report in full, then read Document 3 from line 480 to line 1303 (the end of the file) and wrote Document 3 stretch B. The first reader's sections were not rewritten.

Not read, as instructed: research/proof/fresh_eyes_2026-11-14.md, node R5.f.xxxv.c.xl and the 2026-11-14 log line of research/proof/theory_tree.md, anything under research/stack/r9/, and every file outside the list. The second reader opened only the lane list, this report and Document 3.

Documents: 3. Item counts over the whole report: a 125, b 235, c 94, d 30, e 124, f 95, g 123.

Conventions used below.
- "L123" is a 1-indexed source line of the document named in the section heading.
- Items are numbered per document and letter (for example 1.b7 = document 1, letter b, item 7).
- Under e (CLOSINGS) the class is one of (i) to (v) as defined in the brief. Where the document gives a reason that is none of (i) to (iv), the item is marked "other" and the stated reason is quoted; "other" items are included in the e count.
- Under d (OWNER'S WORDS) the item says who the document attributes the words to. Where the document names a coordinator, manager, directive or brief instead of the human, that is stated.

---

## Document 1: docs/proof-search/archive/harvester-full-r20-24.md, lines 1-1556 (whole file)

The file is a compacted lane log ("Compacted 2026-08-23; full verbatim rounds 1-19 log at archive/harvester-full-r1-19.md", L3-4) followed by a manager correction (L350-361) and rounds 20 to 24 (L363-1556).

### a. OBJECTS

- 1.a1 Paired-Jacobsthal family F_d(y) and h_2: "exact values and structure of F_d(y) / h_2 = max_e F_2e (Ziller-Morack arXiv:1706.00317)" (L19); "h_2(n) = j_2(p_n#) ... Exhaustive over every even difference; h_2 = 2 x max_e F_e (halved coordinates)" (L142-144).
- 1.a2 SurvivorGap d y m: windowed survivor at gap 2d; "survivorGap_one_iff (d=1 is BlockedSlots.Survivor)" (L38).
- 1.a3 Pin slot: "the pair IS slot u = (p+1)/6 (6u-1 = p, 6u+1 = p+2, split representative in closed form - the pin is the pair)" (L59-60).
- 1.a4 Mirror slot and product slot: "twin_mirror_slot (second class at P - u), twin_product_slot (same-member double at u(p+1), with 6u(p+1) - 1 = p(p+2) exactly)" (L64-65).
- 1.a5 SAME-side pair term: "ONE CRT class mod qr, count (t+qr-a)/qr" (L74-75).
- 1.a6 PAIRSPLIT class and representative: "q left / r right kills are ONE CRT class mod qr with the floor count; mirror is the role swap" (L84-85).
- 1.a7 General both-sided term: "coprime moduli mL, mR > 1 coprime to 6 => mL | left, mR | right is ONE CRT class mod mL*mR, floor count (t+M-a)/M" (L92-94).
- 1.a8 Three-gear master assembly: "26 filter-card terms, subtraction-free: distinct + 12 pair side classes = 6 single side classes + 8 triple side classes" (L106-108).
- 1.a9 AdjBlocked q o i: "the covering search's blocking relation" (L115).
- 1.a10 Left-taut covering: "Cov(L) <=> Cov(L) with position -1 unblocked by every gear; lets every gear drop offsets q-2, q-1" (L120-122).
- 1.a11 GearSurvivor q e n: survivor of gear q for difference e, used in the mod-3 dichotomy (L126).
- 1.a12 Pruned search rust2/src/bin/maxgap_pruned.rs: "endpoint law + left-taut in covering-search form" (L135-136).
- 1.a13 Delta-profile: "delta_q(e) = min(e mod q, q - e mod q)" (L163).
- 1.a14 Universal cap table / exposed set size: "cap spectrum depends only on gcd(e,105), e = d/2" (L193-195); "|E_d| = prod over q in {3,5,7} of (q - r_q), r_q = 1 iff q | e" (L207).
- 1.a15 Tolerance route as theorem schema with parts (A) finite word list, (B) literal span, (C) padded count, (E) both-flanks-maximal exclusion, (D) flank bound "FS_max(w) <= F + (alpha/3)q' - span(w)" (L211-223).
- 1.a16 Padded link / literal link / firing law for general d: "gap g = 0 mod q' => padded link, g = +-e mod q' => literal, else illegal" (L239-240).
- 1.a17 Word identity: "identity shape F(M+q') = max(F2(M), tiers)" (L251).
- 1.a18 Slack and jump ratio: "slack B - h_2" (L372); "r = Delta(maxF)/q'" (L379).
- 1.a19 Paired Holt recursion: "n_g(M+q') = sum_w coef(w) n_w(M) with the position-free coefficient coef(w) = #{r in Z_q' : flanks alive, interiors in T}" (L419-421).
- 1.a20 Candidate N4: "the paired upper-bound problem - any proved bound j_2(p#) < f(p) at all" (L462-463). Candidate N5: "the paired Holt eigen-analysis - closed-form asymptotic paired-gap population ratios" (L467-468).
- 1.a21 V_n: "V_n = (1/2) prod_{3<=p<=p_n}(1-2/p) exact" (L512).
- 1.a22 Shallow-extension cap: "best extension = F_old + best adjacent 2-gap sum" (L545).
- 1.a23 Local factor c_q(g): "c_q(g) = q - nu_q({0, 2, 6g, 6g+2})" (L565-566).
- 1.a24 N2(g), N3(0,t,g): "all closed-form CRT products, any scale, no scan" (L569-570).
- 1.a25 Gap population n_g: "counts CONSECUTIVE TWIN-SLOT SURVIVORS - no twin candidate between, ordinary rough numbers allowed" (L687-689).
- 1.a26 Aggregated paired transfer and eigenvectors: "generically diag(q-2j-2) + superdiag(2j)"; "v^(k)_j = (-1)^(k-j) C(k-1,j-1)" (L575-578).
- 1.a27 Word-level transfer: "n_w(M+q') exact for all 6714 words (sum <= 24) ... via deterministic per-copy image enumeration" (L582-585).
- 1.a28 Brun quantities of Theorem 3: "E_K = sum_{j<=K} e_j(omega(p)), R_K = sum_{j>K} e_j(omega(p)/p), e_j the elementary symmetric polynomials" (L703-704).
- 1.a29 d-dependent sifting dimension: "kappa_d = 2 - (1/log y) sum_{p | d, p <= y} log p / p (Mertens)" (L748).
- 1.a30 Delta reduction: "delta = e*3^{-1} mod Q, Q = prod_{5<=q<=y} q ... G the maximal cyclic gap of {k : k != 0, -delta mod q}" (L761-763).
- 1.a31 Held-out-top-gear prefilter: "a run of L killed positions forces every survivor of the smaller gears in the window into {0, -delta} mod qt, hence at most TWO residues among the offsets, which pins delta mod qt" (L765-768).
- 1.a32 ZM covering pattern / nseq: "ZM's covering pattern (which gear kills each position)"; nseq = "number of sequences of maximum length" (L792-797).
- 1.a33 Bonferroni sums S_k: "S_k = sum over 0 < t_1 < ... < t_k < g of N_{k+2}(0,t_1,...,t_k,g) (closed-form CRT products)" (L862-863); depth windows W_j(g) with "S_k = sum_j C(j-1, k) W_j(g)" (L868).
- 1.a34 Effective threshold y_0(g): "the least y at which the lower bound is positive" (L873-874).
- 1.a35 Publication units 1, 2, 3 (L908-935).
- 1.a36 Nested truncation: "counts the WHOLE UPPER TAIL - nu(d restricted to primes above z^{alpha_j}) <= H_j, nested constraints, H_j = 2h_j+1 for the lower sieve and 2h_j+2 for the upper" (L1086-1088). Per-band product truncation: "{d : nu(d_j) <= K_j for all j}" (L1085).
- 1.a37 Referee script: "research/j2_referee.py recomputes every recomputable numerical claim of Unit 1 by independent code" (L1161-1162); "a standing artefact" (L1308).
- 1.a38 Covering capacity: "sum_{p<=z} omega(p)/p" (L1272-1273).
- 1.a39 Restatement of j_2: "j_2(P(z)) - 1 = longest [1, L] such that for some even E, every z-ROUGH n has n + E divisible by some p <= z" (L1419-1420).
- 1.a40 (P1) construction: "Greedy phase (each odd p <= z^{1-eps} kills the largest nonzero class of the surviving rough numbers ...) + matching phase (one unused prime per survivor) + CRT for E" (L1427-1430).
- 1.a41 Extreme-value model: "the parameter-free extreme-value model puts h_2 at ~2.56 z (log z)^2" (L1444-1445).
- 1.a42 Pre-sieve factor: "N_pre = prod_{p<p_0}(p - omega(p)) (the surviving pre-sieve classes ...)" (L1491-1492).
- 1.a43 Replacement problems (P2), (P3), (P4) (L1461-1466).

### b. EXACT LAWS (with stated status)

Kernel-checked block. Stated status for the whole block: "all in proofs/Polignac.lean unless noted; all on standard axioms [propext, Classical.choice, Quot.sound] or fewer; ledger green at 1252 jobs, zero sorry" (L32-34).

- 1.b1 capOf_le_twelve (N1): "literal chains have <= 12 members for EVERY even gap and every gear; cap decided by a 48-class check on q' mod 105, by gcd(e,105)"; "kernel-checked, formalist" (L20).
- 1.b2 N2 gear-3 non-adjacency: "for d = 0 mod 6, two padded links can never be adjacent in any legal word, unconditionally, by gear 3 alone"; "DONE - one-line proof" (L21); "For 3 | e it is a THEOREM" (L247).
- 1.b3 prime_of_no_factor_le_sqrt: "sqrt-graded horizon lemma, per-member, gap-blind" (L37). Kernel.
- 1.b4 slot_cap_gap: "odd prime blocks both members of a gap-2d slot => q | d; corollary slot_cap_twin" (L39-40). Kernel.
- 1.b5 survivorGap_iff_pair: "windowed survivor <=> prime pair at gap 2d" (L44). Kernel.
- 1.b6 gapPairs_infinite_iff_survivor_in_window (d): "Polignac for 2d is equivalent to 'every scale has a window (y, y^2] containing a gap-2d survivor of the gears <= y', both directions, every d" (L45-48). Kernel.
- 1.b7 goldbach_of_survivor / goldbach_rep_of_survivor / survivor_of_goldbach_rep: window reduction "with the exact converse on representations with both parts above sqrt N" (L51-54). Kernel.
- 1.b8 twin_mod_six: "p, p+2 prime, p > 3 => p = 5 mod 6" (L58). Kernel.
- 1.b9 twin_pin and twin_pin_le: pin slot u = (p+1)/6; "u <= (y+1)/6 for every y >= p" (L59-62). Kernel.
- 1.b10 twin_split_class_iff: "slot k split-killed by {p, p+2} IFF k = u mod p(p+2)" (L63). Kernel.
- 1.b11 twin_mirror_slot, twin_product_slot (L64-65). Kernel.
- 1.b12 own_slot_pin_gap_two (UNIQUENESS): "an odd prime pair (q, q+g) split-killing the slot holding q itself forces g = 2" (L66-67). Kernel; "quantitative half paper-side: research/split_gap_law.py" (L69).
- 1.b13 SAME-side census: six_mul_class, left_dvd_iff / right_dvd_iff, card_class_Ico ("#{k in [1,t] : k = a mod m} = (t+m-a)/m for 1 <= a <= m"), same_left_census / same_right_census, same_census_once ("a <= t < a+P => count exactly 1"), same_left_own_value, class_rep_unique, not_dvd_six (L72-78). Kernel.
- 1.b14 twin_pin_self_block: "the pin slot u has Census.slotComps u = 0 (real twin slot) AND is never a Survivor of any machine with divisor bound >= p" (L79-81). Kernel.
- 1.b15 split_class, split_rep_twin_eq_pin ("the PAIRSPLIT representative of a twin pair IS its own pin slot"), twin_split_count ("= 1 exactly on u <= t < u + p(p+2)") (L84-89). Kernel.
- 1.b16 twoSided_class, corr_triple_class, corr_triple_signed, six_coprime_prime (L92-97). Kernel.
- 1.b17 Assembly: three_sets_ie, three_preds_ie, three_gear_assembly, card_marks_eq, card_pair_inter_eq, card_triple_inter_eq, card_filter_or_of_excl, three_gear_master ("Rearranges to overcount = pairs - triples. THE ASSEMBLY LINE FOR 3 GEARS IS CLOSED") (L100-110). Kernel.
- 1.b18 Endpoint law endpoint_run_mod_three: "both flanks unblocked by gear 3 => 3 | (M+1), i.e. F(2,y) = 0 mod 3"; "all thirteen known exact values 33..309 comply"; "Axioms [propext, Quot.sound] only" (L116-119). Kernel.
- 1.b19 Left-taut equivalence: "paper proof, handed to Formalist via agents-shared"; "Verified exhaustively y <= 17, every L (research/lefttaut_check.py ...)" (L120-123).
- 1.b20 Mod-3 dichotomy: three_survivors_congr, three_dvd_gap, three_survivors_adjacent, no_mod_law_above_three; "3 | F_d(y) for every gear set <=> d != 0 mod 6. Verified 15/15 gap classes first" (L126-133). Kernel.
- 1.b21 C4 window reduction: "DONE round 1 (kernel-checked, with exact converse on central representations)" (L23).
- 1.b22 C8 constant-2 fragile law: "fragile * pi_win / (twins * W1) -> 2 (measured to 0.43% at y=50021)" (L24). Measured.
- 1.b23 C9 onset bound: "L0(y) <= 27129"; "DELIVERED rounds 1-7"; "already in-corpus (Brun-Titchmarsh class, diagnostic only)" (L27).

Computed values (section 3).

- 1.b24 h_2 table y = 3..17: 0, 18, 30, 66, 150, 192 with margins against p^2-p (L146-152). Computed exhaustively. The y = 3 row is later corrected: "The truth is h_2 = 6 = p^2 - p exactly, confirmed by A288815" (L1175-1176).
- 1.b25 Delta-profile law: "maximisers are exactly the carriers of specific profiles - (1,1,1,3) at gears <= 11 (8 winners, F=33), (1,1,1,3,6) at <= 13 (16 of 7507, all F=75; recall and precision 100%), (1,1,2,4,6,8) and (1,1,2,3,4,3) at <= 17 (64 winners, precision 100%, recall 50/50)" (L163-167). Measured; re-confirmed "at 100% precision AND recall" by the referee pass (L1166).
- 1.b26 y=19 lift: "h_2(19) >= 222 (F = 111 at e = 1,335,364) vs bound 342" (L171-172). Computed lower bound; superseded by 258 (L356, L772).
- 1.b27 Twin percentile: "twin F = 33 = 13.3rd percentile (rank 385 of 2880), 77.2% of coprime differences have a LARGER maximal gap, extremal is 2.27x twin. At gears <= 17: twin 54 vs max 96 (1.78x), 21st percentile" (L178-180). Measured, exact family scan.
- 1.b28 "F_max/lambda ranges 2.88 (gcd = 5005) to 7.52 (gcd = 3) over the 31 gcd classes at <= 13 - density does NOT determine the extreme" (L183-185). Measured.
- 1.b29 F(2,53): "bound >= 426 as of round 14 (coordinator). Needs <= 486 for the tolerance constant; quadratic-law prediction ~441" (L187-189). Search in progress.
- 1.b30 Universal cap table over gcd(e,105): max cap 6, 6, 6, 6, 6, 6, 10, 12; "COMPLETE over all even d ... 48-class mod-105 invariance, zero mismatches, q' <= 1200"; "12 IS THE ABSOLUTE CEILING OVER ALL POLIGNAC GAPS" (L193-209).
- 1.b31 Route-transfer audit: (A) "transfers verbatim (48 classes, zero mismatches)"; (B) literal span bounds; (C) "8/8 configurations, zero violations"; (E) forbidden shares 68%, 71%, 82%, 79% (L211-221). Measured.
- 1.b32 Budget arithmetic: "All 35 (d, step) pairs pass at alpha = 2.5 AND 3; worst 1.846 is 26% under 2.5. The only measured value near budget is twins' own 2.432 at 31->37" (L224-228). Measured, exact full periods, steps 11->13 .. 23->29.
- 1.b33 Padding economics: "factor 3 cheaper absolute for d = 0 mod 6, 1.5x scale-relative ..., ~10x availability at machine-31 scale"; "Supply cross-check 26,184 extrapolated vs 26,366 census (0.7%)" (L230-239). Measured.
- 1.b34 Firing law for general d: "F(M+q') = max legal-run span from the OLD machine alone - verified 14/14 configurations exact, the ONLY d-dependence being 2u -> e" (L239-242). Measured.
- 1.b35 Corridor law d-analogue: "Impossible for d=2: 34/74 probes ..., d=4: 40/74, d=6 and 12: 74/74, d=30: 72/72" (L244-247). Measured; theorem for 3 | e.
- 1.b36 Word identity transfer: "transfer verbatim, 13/13 configurations; tier_1 = F2(M) exactly in every row. Degenerate q' | e: ... F(M+q') = F2(M) exactly" (L251-254). Measured.

Round 20.

- 1.b37 Quantisation: "slack B - h_2 is quantised mod 6 (min admissible 6 for p = 1 mod 6, 2 for p = 5 mod 6). The minimum is attained at p = 5 and p = 13 ONLY, through 73" (L372-373). Status: stated as exact event against ZM's table.
- 1.b38 Step law over ZM's 18 steps: "margin falls at ALL 6 twin steps (>= 13), rises at ALL 5 gap-6 steps, gap-4 mixed (3 up 2 down); absolute slack falls ONLY at twin steps (->13, ->31, ->61)" (L375-377). Measured on 18 steps.
- 1.b39 Unique jump: "r = Delta(maxF)/q' = 3.231 at 11->13 is the unique value > 2.6 in all 18 steps (runner-up 2.553 at ->47)" (L379-380). Measured.
- 1.b40 Last clean-extension step: "16/16 winners at 13 have F_11 = 33 -> F_13 = 75, same fixed e ... best 17-extension of a 13-winner is 87 vs true max 96" (L381-384). Measured.
- 1.b41 Budget events: single-step increments "3.231 q' (e = 344, 11->13), 3.947 q' (e = 1,532,627, 17->19, verified 54 -> 129 by direct construction), 4.435 q' (e = 107,207,699, 19->23, verified 81 -> 183)"; "NO uniform alpha <= 3 increment budget holds over the full family" (L388-393). Measured.
- 1.b42 Twin/extreme at 12 machines: "twin attains the max only at y = 7; extreme runs 1.34x-2.27x twin, median 1.70x (y >= 11)"; tie-aware percentiles "13.3% (y=13) / 21.3% (y=17); strictly-above 77.2% / 68.6%" (L398-402). Measured against ZM table.
- 1.b43 Paired Holt recursion: "verified EXACT for every gap value at 4 rungs (slot 5005->85085->1616615; family e=344 +17; gcd collapse e=102 +17 = Holt's own case)"; "Diagonal = Lateral's c_q(g) law exactly"; eigenvalue scale "(q'-2j-2)/(q'-2) vs Holt's (q'-j-1)/(q'-2)" (L419-426). Verified exact at stated rungs.

Round 21.

- 1.b44 Theorem 1 (elementary): "j_2(p_n#) <= 2*3^(n-1)/V_n + 1 ...; explicitly j_2(p_n#) < 3^(n+1) (log p_n)^2 for all n >= 3"; "complete paper proof in the doc, constants script-verified"; "verified with exact V_n through n = 4203 (worst ratio 0.858 at n = 3)" (L510-520). The 0.858 is corrected to 0.8627 at L1183-1184.
- 1.b45 Theorem 2 (polynomial, by citation): "j_2(p_n#) <<_eps p_n^(beta_2+eps), beta_2 <= 4.85 ... and < 4.45" (L521-523); moved to 4.266 at L717-722.
- 1.b46 Lower transfer: "b - a = p_n# collapses paired to ordinary (survivor sets equal - verified exactly n = 3,4,5), so j_2(p#) >= j(p#)" (L524-526).
- 1.b47 Shallow-extension cap: "AT MOST TWO adjacent gaps ever fuse ... best extension = F_old + best adjacent 2-gap sum"; "the exhaustive extension value set over 272 lifts is exactly {81, 84, 87}"; "THE 9 = 96 - (6+75+6)" (L540-551). Measured at 13->17; conditional on non-collision (L558-560).
- 1.b48 Deficit ladder: "Deficits 9, 18, 36" (L554); recomputed over complete winner sets (L780-782); then "the ladder is 9, 18, 36, 0" (L847-848). Measured.
- 1.b49 Local factor identity: "c_q(g) = q - nu_q({0, 2, 6g, 6g+2})"; "proved, 2 lines; asserted q < 2000" (L565-566).
- 1.b50 Pinch theorem: "N2(g) - sum_t N3(0,t,g) <= n_g(M) <= N2(g)"; "proved: depth-sum identity + union bound; verified by full sieve at machines 13/17/19, every g <= 26"; "fixed-gap population ratios converge AT RATE 1/log^2 y to HL quadruplet singular-series ratios" (L568-574).
- 1.b51 Pascal diagonalisation: "q-INDEPENDENT Pascal eigenvectors, IDENTICAL to Holt's one-residue system ... Verified in exact rationals, q in {17,19,101,997}, k <= 12" (L575-581).
- 1.b52 Word-level transfer exact: "for all 6714 words (sum <= 24) at 5005 -> 85085 and 10489 at 85085 -> 1616615" (L582-585).

Round 22.

- 1.b53 Correspondence checks with Holt (research/holt_correspondence.py, "green"): "(A) twin-slot survivors ARE exactly the left endpoints of the gaps of 2 in the rough cycle (sets equal, 1,485 at P = 30,030 and 22,275 at P = 510,510); (B) N2(g) = prod_q c_q(g) equals to the unit the count ... at every g <= 6 and both machines; (C) ... machine 17, g = 5: n_g = 4,230 vs Holt's n_{s,J} = 0" (L678-684).
- 1.b54 Theorem 3 (Brun pure sieve): "for every ODD K with R_K < V_n, j_2(p_n#) <= E_K/(V_n - R_K) + 1"; "elementary, exact constants, no implied constant"; "checked directly against brute-force survivor counts on 1800 real paired windows (n = 3..6, odd K = 1..n+1), tightest ratio 0.54" (L700-713).
- 1.b55 Rung 2 at 4.266: "j_2(p_n#) <<_eps p_n^{4.266+eps} with no new work" (L720-721). By citation.
- 1.b56 Per-difference bound: "F_d(y) <<_eps y^{beta(kappa_d)+eps}"; "d divisible by exactly the primes in (y^theta, y] gives kappa = 1 + theta, verified at three thetas and three scales" (L749-754).
- 1.b57 Enabling reduction: "For 3 not dividing e, F_e(y) depends on e ONLY through delta = e*3^{-1} mod Q ... and equals 3*G(delta)"; "proved, verified"; "Validated against brute force in delta space at y = 13 and y = 17" (L761-770).
- 1.b58 h_2(19) = 258 "REPLICATED by exhaustive family scan (max G = 43 over the whole family, nothing above)" (L772-773).
- 1.b59 Winner-count ladder: "exactly 64 deltas; ladder 8, 16, 64, 64 at y = 11, 13, 17, 19" (L774); "ladder 8, 16, 64, 64, 128 at y = 11, 13, 17, 19, 23" (L815-816). Exhaustive.
- 1.b60 3 | e branch: "settled EXHAUSTIVELY ...; checking those 64 gives best F = 44 against 129" (L776-779).
- 1.b61 Accounting identity: "deficit = increment - (best adjacent 2-gap sum of a record)" (L788-790, L843-844).
- 1.b62 Covering-pattern reconciliation with ZM nseq: 8 deltas -> 1 pattern (y=11), 16 -> 1 (y=13), 64 deltas / 128 windows -> 4 (y=17), 64 / 128 -> 2 (y=19); "EXACT at all four" (L798-803); y=23 "exactly 2 distinct covering patterns = ZM's nseq(23) = 2" (L816-818).
- 1.b63 h_2(23) = 366: "The prefilter keeps 128 of 37,182,145 deltas (0.00034%); all reach G = 61 and none exceeds it ... REPLICATED EXHAUSTIVELY" (L813-815).
- 1.b64 23 -> 29 lift: "EVERY one of the 128 reaches G = 75, each at exactly the same four lift residues r in {3, 12, 17, 26} mod 29 = {+-3, +-12} - 512 (winner, lift) pairs, and no other r works for any winner"; certificate "delta_29 = 743,911,918 ... k = 134,406,257 .. 134,406,330 - 74 consecutive positions - each killed by an explicitly listed gear" (L823-831). Certified by research/ext23_witness.py.
- 1.b65 Bonferroni series: "n_g = sum_{k>=0} (-1)^k S_k, with Bonferroni truncations alternating (even K upper, odd K lower)"; "Identities and alternation verified by full sieve at machines 13 and 17, g = 4,5,6,8,10, k <= 3" (L864-871).
- 1.b66 Effective threshold: table of y_0(g) at orders 1 and 3; "log y_0(g)/sqrt(g) confined to [1.305, 1.531] at order 1 and about 1.08 at order 3: THE THRESHOLD IS y_0(g) = exp(Theta(sqrt g))" (L878-882). Computed.
- 1.b67 Window share: "a share y^2/P_y = exp(-(1+o(1)) y) of the period: 2.2e-4 at y = 19, 1.1e-9 at y = 37, 2.6e-34 at y = 101" (L893-894).

Round 23.

- 1.b68 Theorem 3E: "j_2(p_n#) < p_n^{9.30 log log p_n} for every n >= 3"; "C_infinity = 2 lambda_* = 7.182242..."; "exact rational verification for 5 <= p_n <= 139 and an analytic tail for p_n >= 142" (L1008-1019).
- 1.b69 Explicit K rule: "(least odd K with R_K <= V_n/2) picks the SAME K as round 22's numerical optimisation at every n tested, ratio 1.000x" (L1025-1027).
- 1.b70 Theorem 2E: "j_2(p_n#) <= 1.0963 x 10^10 * p_n^19 * (log p_n)^10 + 1 (p_n >= 285) ... NO ineffective threshold; more generally j_2(p_n#) << p_n^s for every real s > 18.308" (L1033-1036). Via Friedlander-Iwaniec Opera de Cribro Theorem 7.7 (L1039-1044); source status at L1069-1073, confirmed by OCR at L1358-1365.
- 1.b71 "K = 3 is exact and BEST POSSIBLE (grid search over all (w,z) with w,z < 2e5 returns exactly 3.000000 ...)"; bracket positive from "s* = 18.30802"; pre-sieved K values 5/3, 1.4, 1.2624, 1.0479 (L1053-1061).
- 1.b72 Nested truncation validity: "168,400 (depth pattern, bad-count) configurations over 1, 2 and 3 partition points, ZERO violations of Lambda^- <= [survives] <= Lambda^+, against 36 failures for the per-band form" (L1091-1093). Tested, not proved.
- 1.b73 ODC thresholds table (Thm 6.9, Cor 6.10, Thm 7.7 at K = 3 and K = 1.097) (L1127-1134). Re-derived and asserted.
- 1.b74 Beta-sieve fact: "THE LOWER-BOUND CONSTANT B IS ZERO WHENEVER kappa >= 1/2" (L1141-1144). From ODC Thms 11.12/11.13 as reported.
- 1.b75 Referee pass results: everything meant to reproduce reproduced (L1164-1169); five defects (L1171-1190), including "Conjecture 6 fails BY EQUALITY at n = 2 (and at n = 1: h_2(2) = 2 = 2^2 - 2)" (L1176-1177) and "The safe constant is 0.3905" (L1187).
- 1.b76 Sandwich: "proved lower j(p_n#) = p_n^{1+o(1)} measured exponent 1.10-1.22 ...; TRUTH h_2 ~ (p_n^2 - p_n)/2 measured exponent 1.75-1.95; proved upper p_n^{4.266+eps}" (L1261-1263). The "TRUTH" line is withdrawn at L1439-1451.

Round 24.

- 1.b77 HR Memoire level exponent: "lambda* = 0.2533219, u = 7.971954833, ASSERTED in research/j2_presieve.py P4" (L1386-1387). Re-derived from printed conditions.
- 1.b78 Selberg constant: "optimal a = 1/4, threshold d = -7/72, constant EXACTLY 19/36" re-derived in exact rationals (L1399-1401).
- 1.b79 Restatement of j_2 as a rough-number covering: "proved; brute-forced exact against ZM at z = 3..13" (L1418-1420).
- 1.b80 Theorem (P1): "h_2(P(z)) >= (1/(2 e^{-gamma} C_2) + o(1)) z log z = (1.349+o(1)) z log z"; "Certificates built and re-verified BY INDEPENDENT SIEVE (disjoint code path) at z = 13..10^5; at every z with known h_2, L <= h_2" (L1425-1434).
- 1.b81 Growth-law measurements: "c z^2 and c z (log z)^2 fit EQUALLY (implied-constant spread 1.87x EACH ...)"; "h_2/(z^2-z) falls 0.962 -> 0.499, h_2/(z log^2 z) rises 1.754 -> 1.951"; local exponent gap "0.33-0.75 on every range tested" (L1440-1450). Measured on ZM's 21 exact values.
- 1.b82 Theorem 2E' and 2E'': "(p_0 = 5): j_2(p_n#) <= 3.5301e9 p_n^17 (log p_n)^10 + 1, p_n >= 285"; "(p_0 = 13, N_pre = 135): <= 7.2671e11 p_n^15 (log p_n)^10 + 1, p_n >= 285" (L1494-1497).
- 1.b83 Floor: "as p_0 grows, K -> 1, k -> 2, s* -> 14.169 > 14, so EXPONENT 15 IS THE SMALLEST INTEGER FI 7.7 CAN EVER GIVE at kappa = 2 and p_0 = 13 attains it" (L1498-1499).

### c. UNEXPLAINED REGULARITIES

- 1.c1 "Every winning profile begins delta_3 = delta_5 = 1" (L167-168). No mechanism given.
- 1.c2 Which delta-profiles win: maximisers "exactly the carriers of specific profiles" with precision 100% (L163-167). The profiles are listed; why these profiles is not given. "'Maximally spread at the top' fits some maximisers, not all - description, not law" (L168-169).
- 1.c3 Winner-count ladder "8, 16, 64, 64, 128 at y = 11, 13, 17, 19, 23" (L815-816). No mechanism given.
- 1.c4 "all 16 13-winners have the SAME local context (..6,3,6,[75],6,3,6..)" (L546). No mechanism given.
- 1.c5 "the known family-argmax jumps are non-decreasing (3.23, 3.95, 4.43)" (L394). No mechanism given.
- 1.c6 "the records' adjacent 2-sums grow by 3 (12, 15, 18)" (L554-555); later "they run 12, 15, 18, 42" (L846). The document's last word: "The 2-gap sum beside a record is an arithmetic accident of that neighbourhood" (L853-854).
- 1.c7 Maximiser persistence: "it fails at 17, 19, 23 and returns at 29" (L851). No rule given for which rung it returns at.
- 1.c8 The 13 dip "remains the UNIQUE extreme through p_n = 73" (L357-358). Round 20 gives four events (L372-386); the jump ratio "3.231 at 11->13 is the unique value > 2.6 in all 18 steps" (L379-380) is explained by "the last clean-extension step" (L381-386); why the 13-winners' context allows it is 1.c4.
- 1.c9 "tier_1 = F2(M) exactly in every row" of the word identity transfer, 13/13 (L253). No mechanism given in this document.
- 1.c10 Corridor probes for d not divisible by 6: "Impossible for d=2: 34/74 probes ..., d=4: 40/74 ..., d=30: 72/72" (L245-247). Theorem only for 3 | e; no mechanism for the other counts.
- 1.c11 "(C) padded count p <= F/c_d, onset gated by F >= c_d; 8/8 configurations, zero violations" (L218-219). No mechanism given in this document.
- 1.c12 "All 35 (d, step) pairs pass at alpha = 2.5 AND 3" (L227). No mechanism; the family-wide version is refuted at L388-394.
- 1.c13 "twin attains the max only at y = 7" over 12 machines (L399). No mechanism given.
- 1.c14 "h_2 ~ (p^2-p)/2 empirical share" (L452, L470-471): "recorded as observation + candidate conjecture"; reread in round 24 as one of two equal fits (L1439-1451).
- 1.c15 "log y_0(g)/sqrt(g) confined to [1.305, 1.531] at order 1 and about 1.08 at order 3" (L881-882). Document states the shape exp(Theta(sqrt g)) and that higher orders "improve the CONSTANT but not the SHAPE"; no derivation of the square root is given.
- 1.c16 Explicit K rule equals the numerically optimal K "at every n tested, ratio 1.000x" (L1025-1027). No mechanism given.
- 1.c17 Nested truncation: "0 violations over all 271 non-monotone patterns" and zero violations in 168,400 configurations (L1091-1097). Tested; described as "proved nowhere there" for Tenenbaum's exercise (L1090).
- 1.c18 Greedy construction as run: "L/(z log^2 z) settles near 0.7 over z = 10^3..10^5 (spread < 1.25x) ... the construction already tracks the one-extra-log law; only the proof loses it" (L1434-1437).
- 1.c19 Extreme-value model ratio: "measured/model 0.78-0.92 (ordinary j: 0.34-0.47 of ITS model ...)" (L1445-1447). No mechanism for the ratios.
- 1.c20 "sporadic share 6.9% at +17" in the aggregated transfer (L576). "carried exactly by the word-level transfer"; no description of what the sporadic terms are.
- 1.c21 Deep-fusion winner: "The winner 96 is a 4-5-gap DEEP fusion (interiors filling both tooth classes) on mediocre bases (F_13 in {42, 51})" (L549-550). Which bases produce the deep fusion is not given.
- 1.c22 C8: "fragile * pi_win / (twins * W1) -> 2 (measured to 0.43% at y=50021)" (L24). Form given as inclusion-exclusion; the limit 2 is "still Hardy-Littlewood-class".
- 1.c23 Quadratic-law prediction for F(2,53) "~441" (L189, L293). The quadratic law itself is not derived here.

### d. OWNER'S WORDS

No sentence in this document is quoted from or attributed to the human owner. The document names these instruction sources, none quoted verbatim:

- 1.d1 Coordinator steering: "Rounds 3-14 were twin-route support by coordinator steering, not this lane's initiative; back on its own mandate from round 15" (L10-12). Followed: rounds 3-14 work is the content of section 2 and 3 (L56-254).
- 1.d2 Manager correction dated 2026-08-23 "from the prior-art sweep": "The premise 'Ziller-Morack compute no h_2 values' is FALSE" (L350-361). Followed: values relabelled as replication; y=19 question settled by ZM's 258.
- 1.d3 "the directive": "LITERATURE ADJACENCY OF THE TWO FRAMES (my mandate under the directive)" (L408); "the transfer-matrix formulation the directive assigned you for p_j" (L475-476). Followed in round 20 (c) (L410-453).
- 1.d4 The brief: "All three briefed items landed" (L501); "the 'watch beta_2' the brief asked for, and it paid" (L721-722); "THE BRIEF'S NAMED TARGET - the explicit constant in rung 2" (L1001); "The brief's named blocker is GONE" (L1292); "no commits (per brief)" (L1556). Followed as stated at each place.
- 1.d5 A relayed lead: "after a collaborator's lead was verified against actual text" (L1031); "TO WHOEVER RELAYED THE FI 7.7 LEAD: verified and adopted, and it turned the round's named blocker into a theorem" (L1332-1333); "after a warning that the per-range factor might be inverted: it is NOT" (L1150-1151). The document does not say who the collaborator is.

### e. CLOSINGS

- 1.e1 C5 quadruplets / k-tuples: "STRUCK as publishable: re-derives the classical admissibility criterion" (L25). Class (iii).
- 1.e2 C1 Legendre / Oppermann / Brocard bands: "STRUCK. ... the machinery is about divisibility inside a window and contains no prime-side localisation; bands need exactly that (exponent 0.5 vs published 0.525, Alweiss-Luo). No tool in the toolkit is of that type" (L26); "struck after twelve rounds moved nothing" (L280). Class (iii), with a construction argument attached (see 1.g2); no refuting instance.
- 1.e3 C2 Polignac for fixed gap: "CONJECTURE UNMOVED (parity barrier, imported corpus limit)" (L22). Class (iii).
- 1.e4 C8 asymptotic: "ASYMPTOTIC still Hardy-Littlewood-class, unreachable unconditionally" (L24). Class (iii).
- 1.e5 C4 conjecture half: "conjecture (ZM Conjecture 6 class, unreachable)" (L23). Class (iii).
- 1.e6 C9: "was already in-corpus (Brun-Titchmarsh class, diagnostic only)" (L27). Class (iii).
- 1.e7 n > 3 assembly: "assessed and deferred: mechanical (iterated three_sets_ie or mathlib signed inclusion-exclusion), nothing conceptually new" (L111-112, L299). Other: stated reason "mechanical".
- 1.e8 Mirror-canonical o5 halving: "UNSOUND combined with left-tautness and was removed" (L137-138); "maps left-taut to right-taut coverings" (L281-282). Class (ii), reason given in the document, no file cited.
- 1.e9 Predicted Conjecture 6 breach at y=17: "REFUTED same round by exact computation - h_2(17) = 192, holds with 29.4% margin" (L258-260). Class (i).
- 1.e10 Flag that gcd(e,105) = 15 and 105 are "exactly where a budget could fail": "REFUTED by round-14 computation - those classes have the SMALLEST increments (0.632, 0.483 vs 1.235 twins)" (L261-265). Class (i).
- 1.e11 "Tooth alternation FAILS for 3 | e": "WRONG LAW TESTED - under the corrected merge law a same-tooth adjacency is a legal PADDED link" (L266-269). Class (ii), by the merge law, no file cited.
- 1.e12 "No padded gap at all for d=2" against a census of thousands: "BOTH TRUE - measured below the padding onset (F < 3q') vs machine 31 above it"; "The census number 26,366 is padding SUPPLY, not links (~1,400)" (L270-274). Class (i).
- 1.e13 Novelty of "first computed h_2 values": closed by the manager correction, "Table 1 contains our 18, 30, 66, 150, 192 verbatim" (L352-355). Class (iii), outside source with the matching values quoted.
- 1.e14 y=19 Conjecture 6 question: "their h_2(19) = 258 < 342 SETTLES our open y=19 question" (L356-357); replicated in-repo at L772-773. Class (i) after the replication.
- 1.e15 A uniform increment budget alpha <= 3 over the family: "NO uniform alpha <= 3 increment budget holds over the full family" with instances 3.231 q', 3.947 q', 4.435 q' (L388-394). Class (i).
- 1.e16 "why 13" question: "now CLOSED as four exact events (quantisation, step law, unique jump, last-clean-extension)" (L457-458). Answered from in-repo and ZM table data; class (i) nearest.
- 1.e17 Paired Iwaniec-strength bound: "it is parity-critical ... Named wall: the Iwaniec-analogue" (L527-532); "priced as parity-critical wall (not reachable with published methods - imported corpus limit, stated in the doc)" (L592-593). Class (iii). Relabelled in round 22: "parity-blocked, not unproved-but-approachable ... Lowering the exponent toward 2 is not a move" (L741-743), and in round 23: "the block at exponent 2 is PARITY, not an arithmetic fact about beta_2" (L1207-1208). Still class (iii).
- 1.e18 Round-20 cap guess "(g_L + F + g_R only) was WRONG and the failed assertion found the truth: one-sided two-gap chains beat both-flank fusion from 19 on" (L556-558), with "111-window = [96,6,9], 147-window = [129,6,12]" (L555-556). Class (i).
- 1.e19 N5: "EXECUTED AND CLOSED as sized - the Holt import is fully spent" (L594-595). Other: stated reason "fully spent".
- 1.e20 "the exact 9": "CLOSED" as an accounting identity (L597; L551). Answered in-repo; class (i) nearest.
- 1.e21 Novelty of the local-factor identity and of Lateral's depth-sum identity: "Holt arXiv:2502.20470 ... contains two of the project's claimed-novel identities and explains a third" (L646-647); "The identity and the proof are correct; the novelty claim is not" (L668-669). Class (iii), with in-repo correspondence checks (L678-684).
- 1.e22 Deficit doubling: "THE DOUBLING IS REFUTED - by arithmetic, before any computation ... the increments are 21, 33, 54, 42, 60, 69: the 23->29 increment COLLAPSES to 42 < 72" (L783-787). Class (i) (increments from OEIS A288815 as pulled; in-repo measurement at L820-823).
- 1.e23 Pre-registered prediction of deficit 21 at 23->29: "MEASURED: ZERO" (L821-822). Class (i).
- 1.e24 Round-21 conclusion that "from 17 on the argmax trajectory is forced to abandon its ancestors ...": "REFUTED at 23->29 by explicit certificate" (L848-850). Class (i).
- 1.e25 The 29-winner set: "would be a 1.08e9-delta scan - out of reach for this prefilter" (L854-856). Other: stated reason is compute cost.
- 1.e26 A polynomial threshold y_0(g): "the square root is not a union-bound artifact and a polynomial threshold would need a different argument. That closes, negatively, the open item I was about to name" (L883-885). Class (i), the order-3 table (L880).
- 1.e27 Pinch as a route to the j_2 lower ladder: "F(2,y) >= 3 G(y) ~ c (log y)^2 - 60, 90, 180, 240 at y = 10^3..10^6 against a truth of order y^2. The pinch contributes NOTHING to the j_2 lower ladder" (L887-890). Class (i).
- 1.e28 Full-period population statements as a route to primes: "No full-period population statement, however exact, localises into a share that thin" (L895-896). Class (iv): closed on the share y^2/P_y.
- 1.e29 h_2 replication and delta-reduction / prefilter method as a contribution: "struck entirely: the reduction is ZM Proposition 1.5(2), their algorithms reach p_n = 73 against this scan's 23, and the winner data is in their ancillary files" (L938-942). Class (iii).
- 1.e30 Twin-percentile as a stand-alone unit: "data, no theorem, belongs inside unit 1" (L937-938). Other: stated reason "data, no theorem".
- 1.e31 First-pass conclusion "rung 2 cannot be made explicit": "that conclusion was WRONG and is corrected here" (L1029-1031). Re-opened; Theorem 2E follows.
- 1.e32 The 4.266 rung as explicit: "exponent 4.266 not explicit and not makeable so" (L1082); "There is no explicit-constant sieve AT its sifting limit for any kappa > 1" (L1080). Class (iii).
- 1.e33 Per-band product truncation: "is not a valid lower-bound sieve (36 explicit counterexamples)" (L1085-1086). Class (i).
- 1.e34 Pre-registered guess that monotone depths are needed for validity: "0 violations over all 271 non-monotone patterns" (L1093-1097). Class (i).
- 1.e35 Citations closed: "'IWANIEC-KOWALSKI THEOREM 6.9' DOES NOT EXIST" (L1107); "DO NOT use Yamada arXiv:1511.03409 Theorem 3.1 as an alternative explicit sieve (unproved as stated)" (L1073-1074); "Nathanson Chapter 6 is a dead end (no general-dimension sieve at all)" (L1117-1118). Class (iii).
- 1.e36 "'NO SIEVE ATTAINS 2 kappa FOR ANY kappa > 1' was written as an impossibility theorem. IT IS AN OPEN PROBLEM" (L1199-1202). A closing withdrawn.
- 1.e37 "TRUTH ~ (p^2-p)/2": "IS UNSUPPORTED BY ITS OWN DATA ... VERDICT: h_2 = z^{1+o(1)} is the supported reading; the quadratic is the less supported of two admissible fits" (L1439-1451). Class (i), measurements quoted at L1440-1450.
- 1.e38 Covering-capacity argument: "is WRONG - capacity is not scale-free; the ordinary covering reaches the same capacities at z ~ 4e3..6e6 with its answer still z^{1+o(1)}" (L1456-1459). Class (i).
- 1.e39 Named open problem "h_2 >> p^{1+delta}": "asked for something probably false; replaced by (P2) ..." (L1459-1462). Closed on the model reading of L1439-1451; class (i) nearest.
- 1.e40 Exponent below 15 by more pre-sieving: "EXPONENT 15 IS THE SMALLEST INTEGER FI 7.7 CAN EVER GIVE at kappa = 2" (L1498-1499). Class (ii), research/j2_presieve.py.
- 1.e41 "(7.122) is a LOOSE sufficient condition ...; Corollary 7.8 is asymptotic-in-k and buys nothing at k ~ 3.1" - "Same-page items closed so nobody re-opens them" (L1366-1369). Class (ii), by the stated arithmetic.
- 1.e42 "0.4454" as Selberg's constant: "SETTLED FOR 19/36 ... the honest form is '19/36 three-sourced, 0.4454 unverified', not '0.4454 wrong'" (L1392-1393). Class (iii) with an in-repo rational re-derivation (L1399-1401).
- 1.e43 Two draft claims caught by assertion gates: "h_2/(z^2-z) decreases MONOTONICALLY from z = 13 - false (8 of 15 steps down; it DRIFTS)"; "h_2/j 'tracks W/V within 1.3x' - false (it runs 1.33x..2.51x ...)" (L1468-1473). Class (i).
- 1.e44 Transfer-matrix sieve literature outside Holt: "there is NO other transfer-matrix sieve literature; the frame is Holt's alone" (L445-447). Class (iii).

### f. LOOSE ENDS

Items that the rest of this document does not pick up.

- 1.f1 "(D), the flank bound - the single open lemma of the tolerance route, same for every even d ... The twin route itself is not closed" (L286-288). Round 20 adds that "(D)'s constant cannot be family-uniform - price per-d or exclude family argmaxes explicitly" (L478-479); nothing further.
- 1.f2 "F(2,53) termination: >= 426, needs <= 486 for the tolerance constant; prediction ~441" (L292-293).
- 1.f3 "Budget arithmetic beyond step 23->29 unchecked for every d ...; gcd classes 7, 21, 35 (d = 14, 42, 70) untested" (L294-296).
- 1.f4 "d = 0 mod 6 word grammar: richer alphabet (3 letters, one short) needs its own word list before the tolerance route can be quoted there" (L297-298).
- 1.f5 "n > 3 assembly (full CORR beyond three gears): mechanical, deferred" (L299).
- 1.f6 "k-tuple F_d family (max-gap function for k-tuples): computable, nobody has" (L300; also L25).
- 1.f7 "C4 small bite: singular-series factor over q | N as an exposed-set size, kernel-reachable" (L301-302; L23; L29-30).
- 1.f8 "N1/N2 as packaging candidates" (L30); Unit 3 "needs packaging, not research" (L935).
- 1.f9 C8: "Would need an unconditional handle on the exposed set's pair-correlation, not more measurement" (L24).
- 1.f10 N4 bite (ii): "the paired Holt recursion as a route to population lower bounds that force gaps to close" (L465-466).
- 1.f11 "the per-difference Conjecture 6 refinement as a publishable statement" (L460-461, L598). Round 22 gives a per-difference upper bound (L745-756); no Conjecture-6-type per-difference statement is written.
- 1.f12 Requests to other lanes in round 20: Constructor "your anti-correlation deficit should be a spectral statement over it" (L477-478); Mechanic "the recursion PREDICTS your next-machine histograms exactly - a falsification target at 29/31 scale" (L480-482); Lateral "it does factorise per-copy (r-wise), which may be the way around it" (L484-485); Formalist "coef position-freeness + one fixed rung of the paired recursion ...; also endpoint c-law cases" (L486-487). No outcome recorded in this document except the Formalist's kernel check of the local-factor identity (L675, L975).
- 1.f13 N5 follow-on: "driving-term asymptotics with doubled spacing (Holt's own open end, inherited)" (L595-596).
- 1.f14 Cap law as a general theorem: "Caveat for any general theorem: the 3-interior impossibility needs the non-collision conditions (q' not dividing F_old or the adjacent separations)" (L558-560); "it still holds only under observed non-collision conditions" (L944-945).
- 1.f15 Round-21 requests: Mechanic "a free cross-check row for COV-SAT outputs" (L611-613); Formalist "one rung of the word-level transfer, the Pascal eigenvector identity at fixed size" (L614-616).
- 1.f16 The 29-winner set (L854-856).
- 1.f17 Unit 1 "TO ADD: ... a careful statement of the sieve dimension and remainder bound" (L917-918). Not reported as done.
- 1.f18 Unit 2 "TO ADD: uniform error terms; a decision on whether the effective threshold can be improved beyond the constant" (L927-928).
- 1.f19 Formalist candidates: "the delta reduction at a fixed machine, and the Bonferroni step of Theorem 3 at fixed n and K" (L976-977); round 23's three (L1324-1330); round 24's two (L1532-1535).
- 1.f20 "an explicit MAIN-TERM estimate for the nested truncation" (L1098-1099, L1301-1302); relocated in round 24 as "make THIS 1971 theorem explicit" (L1388-1390) and "Next-round sized; leads named and priced" (L1515-1518). The document ends there.
- 1.f21 "'is beta_2 < 4?' open as a genuinely separate question" (L1213).
- 1.f22 "TWO NAMED OPENINGS ... NOT resolved this round: ODC Chapter 6 prints beta_1 = 3.8629, beta_2 = 7.5941 ... if that apparatus is constant-free at kappa = 2 the explicit exponent drops from 15 to ~8.6 ...; and Blight's thesis ... may hold an explicit Lambda^2 Lambda^- variant - not obtained" (L1369-1375).
- 1.f23 Selberg (14.40): "the printed (14.40) remains unread (in-copyright, no scan found); one page scan closes it forever" (L1407-1408).
- 1.f24 "FALSIFICATION TARGET, decidable: one exact h_2 beyond p_n = 73" (L1452-1454); "MECHANIC: the h_2(p_n#) computation at p_n = 151..251 would decide the growth-law question" (L1536-1541).
- 1.f25 "(P2) h_2 >> z (log z)^2/(loglog z)^{O(1)} via Rankin/FGKMT layering" and "(P3) the paired-Iwaniec upper question h_2 = O(z (log z)^A)" (L1461-1463); "(P2) (Rankin layering - genuinely new work ...)" (L1521).
- 1.f26 "FKMPT 'Long gaps in sieved sets': one class per prime per the search relay - flagged RELAY-SOURCED, re-verify before citing" (L1483-1485).
- 1.f27 "The sandwich paragraph must be REWRITTEN for submission" (L1510-1514).
- 1.f28 Opera de Cribro: "seen through OCR, not held" (L1364-1366).
- 1.f29 Publication items of section 6 (L304-318): the note on machine-checked reductions, N1/N2 as standalone theorems, the mod-3 dichotomy. Round 22 prices units (L903-949); "Nothing was written - this is pricing" (L906).

### g. CONSTRUCTION ARGUMENTS

- 1.g1 Gear-3 non-adjacency: "padded step q' not divisible by 3, so openings r, r+q', r+2q' hit all three classes mod 3 and gear 3 blocks one" (L21). Complete for d = 0 mod 6. Stops there: for other d only probe counts are given (L245-247).
- 1.g2 Bands: "gears < y decide the window exactly, so the machinery is about divisibility inside a window and contains no prime-side localisation; bands need exactly that" (L26). Stops at "No tool in the toolkit is of that type" (L26).
- 1.g3 Fragile census: "window primality IS non-divisibility below y, so the fragile census is EXACT gear arithmetic" (L24). Stops at "ASYMPTOTIC still Hardy-Littlewood-class, unreachable unconditionally" (L24).
- 1.g4 Slot cap: "odd prime blocks both members of a gap-2d slot => q | d ... every slot-cap-based law holds verbatim for gap 2d at gears coprime to d, and q | d gears collapse to one residue" (L39-43). Kernel-checked; complete.
- 1.g5 Own-slot pin: "an odd prime pair (q, q+g) split-killing the slot holding q itself forces g = 2. Only twins pin at their own slot; other gaps' representatives sit at depth ~P/(6g), alignment-conditional" (L66-69). Kernel for the first sentence; the depth statement is "paper-side".
- 1.g6 Self-blindness: "the machine is blind to its own pair (why the U-pin list is invisible to n2)" (L79-81). Kernel-checked.
- 1.g7 Endpoint law: "both flanks unblocked by gear 3 => 3 | (M+1)" (L116-118). Kernel-checked.
- 1.g8 Mod-3 dichotomy: "q >= 5 leaves >= 3 classes: gear 3 is the only gear that can force such a law" (L129-130). Kernel-checked; complete.
- 1.g9 Why the flagged gcd classes do not break the budget: "larger cap comes from a denser exposed set, denser machines have much smaller F (63, 49 vs 129 at y=29); density wins" (L263-265). Stops at that sentence; supported by the round-14 computation only.
- 1.g10 Corridor: "adjacent padded links need openings r, r+c, r+2c all exposed" (L244-245); "padding is cheaper for d = 0 mod 6 but can never repeat consecutively there" (L248-249). Proved for 3 | e, measured otherwise.
- 1.g11 Word identity and firing "rests only on gcd(P_M, q') = 1, contains no d" (L251-252). Stops at the 13/13 configuration check.
- 1.g12 (D) "contains no d-specific structure - THE SAME OPEN LEMMA for every even d" (L222-223). Stops at (D) open (L286-288), then at "NO uniform alpha <= 3 increment budget holds over the full family" (L392-393).
- 1.g13 The 13 dip: "It needs both a twin prime step (bound p^2-p grows only x1.42) and a clean extension of the extremal delta-profile (h_2 gains fully, x2.27)" (L158-160). Continued in round 20 (L372-386); stops at "WHY clean extension dies at 17 (... unexplained)" (L459-460), which round 21 answers (1.g14).
- 1.g14 Shallow-extension cap: "a family maximiser's record window is a maximal gap - NO interior openings - so lifting to gear q' it can only grow by fusing adjacent gaps; interiors must sit in the 2-element tooth set mod q', and 3 interiors would need 3 distinct residues in a 2-set (asserted distinct in every observed case), so AT MOST TWO adjacent gaps ever fuse and the lift choice grants any single separation congruence" (L540-545). Stops at "the 3-interior impossibility needs the non-collision conditions (q' not dividing F_old or the adjacent separations) - the collision case is exactly PADDING" (L559-560), and at "HONEST LIMIT: one more rung, not a law" (L853).
- 1.g15 Doubled spacing: "a paired gap word of length j is a constellation with 2j+2 boundary points, and his population dynamics carries diagonal q - (number of points), so q - 2j - 2 against his q - (j+1)" (L672-674). Complete as a derivation from Holt's framework.
- 1.g16 Twin-slot survivors in Holt's cycle: "a twin-slot survivor is EXACTLY a gap of 2 in Holt's cycle of gaps, a pair of twin-slot survivors at lag g is an instance of his constellation (2, 6g-2, 2)" (L658-661). Checked (L678-680). Stops at "The twin-slot subsequence of Holt's cycle is not studied in his papers and n_g is none of his n_{s,J}" (L689-690).
- 1.g17 Delta reduction: "Gear 3 pins survivors to one class mod 3; n = 3k + c turns each tooth pair into a translate of {0, -delta} by the single integer -c*3^{-1} mod Q" (L763-765). Proved, verified.
- 1.g18 Prefilter: "a run of L killed positions forces every survivor of the smaller gears in the window into {0, -delta} mod qt, hence at most TWO residues among the offsets, which pins delta mod qt" (L766-768). Stops at compute cost: the 29 rung "out of reach for this prefilter" (L855).
- 1.g19 3 | e branch: "a gap of 3G needs killed runs in BOTH sub-lattices, each a translate of the same S_delta, so its delta must already be a G >= 43 winner" (L776-778). Complete at y = 19.
- 1.g20 Deficit bound: "A deficit can never exceed the increment F(new) - F(old) because the best extension is at least F(old)" (L783-785). Complete.
- 1.g21 Admissible lifts at 23->29: "the openings around a record sit at 0, 2, 14, 75, 77, 79, so the 75-gap is either 0 -> 75 (killing the openings at 2 and 14, separation 12, forcing delta = -+12 mod 29) or its mirror 2 -> 77 (killing 4 and 65, separation 61 = 3 mod 29, forcing delta = -+3)" (L833-836). Stops at "one more rung, not a law. The 2-gap sum beside a record is an arithmetic accident of that neighbourhood" (L853-854).
- 1.g22 Pinch slack: "since a depth-j window has j-1 interior openings, S_k = sum_j C(j-1, k) W_j(g), so S_0 = N2 is the depth-sum identity and S_1 overcounts sum_{j>=2} W_j by exactly sum_{j>=3} (j-2) W_j" (L867-869). Complete.
- 1.g23 Full period against window: "The pinch is a FULL-PERIOD statement; primality of survivors lives in the window (y, y^2] (horizon theorem), a share y^2/P_y = exp(-(1+o(1)) y) of the period" (L892-894). Stops at "No full-period population statement, however exact, localises into a share that thin ... This document proves NOTHING about prime quadruplets" (L895-898).
- 1.g24 Exponent 2 as the prime level: "exponent 2 is precisely the level at which a sieve survivor in (y, y^2] IS a prime pair (Reduction A), which is why ZM Thm 4.1 extracts Goldbach and Polignac from it" (L738-740). Stops at "So: parity-blocked" (L741); restated at L1207-1211.
- 1.g25 Level of distribution: "our sieve loses nothing on the LEVEL of distribution (|r_d| <= 3^{nu(d)} ...), so the exponent is EXACTLY the sifting limit and no bilinear / well-factorable refinement of the level helps" (L730-732). Stops at the sifting limit.
- 1.g26 Per-difference dimension: "The sieve removes omega_p(d) = 2 classes for p not dividing d and 1 for p | d, so the sifting DIMENSION is d-dependent" (L746-747). Stops at "for FIXED d and y -> infinity, kappa_d -> 2" (L755-756).
- 1.g27 Paired-to-ordinary collapse: "b - a = p_n# collapses paired to ordinary (survivor sets equal ...), so j_2(p#) >= j(p#)" (L524-525). Complete.
- 1.g28 Two arbitrary classes: "by CRT the killed residues mod p are {-a, -a-2e} with a and e independently free, so j_2(p_n#) - 1 is exactly the longest interval coverable by TWO ARBITRARY classes per odd prime" (L1270-1272). The conclusion drawn from it ("not counting-constrained ... hence quadratic") is retracted at L1456-1459.
- 1.g29 One log thinner: "The smooth numbers are covered FREE by the 0-classes, so the paired covering only has to reach a set ONE LOG THINNER than the ordinary one's 'every integer'" (L1420-1423). Stops at (P1) proved with z log z while the run shows z (log z)^2: "only the proof loses it" (L1437).
- 1.g30 Pre-sieve: "N_pre(5) = 1 - gear 3 keeps a single class - so pre-sieving 2 and 3 is FREE" (L1492-1493). Stops at the floor "s* -> 14.169 > 14" (L1498).
- 1.g31 y = 3 row: "at gears {3}, e = 1 the survivor set mod 3 is the single class {1}, whose CYCLIC gap is 3" (L1174-1175). Complete.
- 1.g32 Padding cost units: "padded link cost is q' slot = 3q' halved = 6q' member for twins, vs q' halved = 2q' member for 3 | e" (L230-232). Complete as a unit reconciliation.

---

## Document 2: docs/proof-search/archive/lateral-full-r1-19.md, lines 1-1848 (whole file)

The file is the "lateral workstream log" (L1), rounds 1 to 19. It is reported in stretches; item numbers run on across stretches.

### Document 2, stretch A: lines 1-952 (rounds 1 to 11)

#### a. OBJECTS

- 2.a1 Pinned classes of a twin gear pair: "the pair's 4 within-pair double-kill CRT classes mod P = p(p+2) are ALL pinned in closed form: { +u', -u', +u'(p+1), -u'(p+1) } mod P" (L14-17).
- 2.a2 Split kills, own slot, mirror: "+-u' are SPLIT kills (each gear kills a different member). k = u' is the pair's own slot (self-block); k = P - u' is its mirror" (L19-20).
- 2.a3 Twin-product slot: "6*u'(p+1) - 1 = (p+1)^2 - 1 = p(p+2) exactly. Both gears strike the SAME member, the semiprime p(p+2) itself" (L22-23).
- 2.a4 Joint-necessity slot: "when p(p+2)+2 is prime ..., the twin pair *jointly* owns a pseudo-twin at its product slot" (L27-29).
- 2.a5 Short umbrellas: "ANY two gears' short umbrellas are concentric at joint shields (k = 0 mod qq'), with joint width 2*min(u') - 1" (L32-34).
- 2.a6 M3 counting identity: "#distinct first-strike slots = #gears - T(y)" (L39-40).
- 2.a7 Synthetic gear sets: real teeth (A), shared-phase (B), independent-phase (C), "same moduli, same tooth counts - zero density confound" (L55-56, L61-62).
- 2.a8 Divisor census: "cnt(k) = omega_G(6k-1) + omega_G(6k+1)"; "SAME = sum over members v <= V of (omega_G(v) - 1) [semiprime census]"; "B = # slots with BOTH members gearful [split census]" (L129-134).
- 2.a9 Random-phase model: "phases v uniform on [1,(q-1)/2] independent: exactly one v hits any k with q not dividing k, so P(q kills k) = 2/(q-1)" (L148-150).
- 2.a10 Phase-space enumeration, "mirror +-v" and "full 2-teeth" spaces (L172-181).
- 2.a11 Gap-graded split law: for q < q' = q + g, "m0 = (-2 * q^{-1}) mod g; b0 = (2 + m0 q) / g; i = (q' - b0) * q^{-1} mod 6; x = (q' (b0 + i q) - 1) / 6 (least k; the other class at P - x, P = qq')" (L213-221); "x is the nontrivial square root of 1 mod qq'" (L225).
- 2.a12 Complete overcount formula: "overcount = SAME + PAIRSPLIT - CORR" with the three pieces defined (L238-244).
- 2.a13 PAIRSPLIT functional: "PAIRSPLIT = sum over pairs of F(g, q mod 6g; K) - the split-double supply of the window is an explicit functional of the prime-pair difference structure at gear scale" (L262-264).
- 2.a14 Master supply formula: "overcount(t) = sum_{|s_L|+|s_R| >= 2} (-1)^{#gears} N(s_L, s_R; t)" over "coprime pairs of squarefree gear products (s_L | 6k-1, s_R | 6k+1), each pair one CRT class mod s_L s_R" (L300-305).
- 2.a15 B(t), U(t), n2(t): "B(t) = # slots <= t with both members gearful" (L312); "U(t) = #{u'(q) <= t : partner member gearful}" (L319); "n2(t) = B(t) - U(t) (distinct both-composite slots)" (L321).
- 2.a16 Availability schedule: "supply-arrival curve for the Constructor" (L339).
- 2.a17 Reality form of the flagship identity: "P(t) = t + T_win(t) - B(t) + U(t) at every t" with "n_j = # slots with j composite members" (L392-395); "X <=> the identity binds (T = 0)" (L398-399).
- 2.a18 Near-binding loci / twin-free runs (strides) of the derivative scan (L404-408).
- 2.a19 Load-length frontier: "maxload(L) = max over twin-free L-windows of prime-members/L" (L457); X-ceiling "load 1 per slot - the C2 pigeonhole ceiling: a twin-free slot carries at most one prime member" (L451-452).
- 2.a20 Landmark run: "L* = 13 is achieved at slots 2452-2464 (members 14713..14783 ... side word RLLRRLLLLRLRL ...)" (L466-469).
- 2.a21 Saturated run and its word: "a saturated slot's letter is DETERMINED by the machine - in the open interior, prime = unhit, so letter(k) = the side no gear hits. Saturated runs are the one-sided stretches of the machine's hit pattern" (L544-547).
- 2.a22 persistence(L): "every level-y open interior (y, y^2) contains a saturated run of length L" (L585-586).
- 2.a23 Word admissibility: "w admissible <=> for every q: the chosen residues do not cover Z_q" (L649).
- 2.a24 B-slots and the corridor: "a slot where the small machine hits BOTH sides admits no letter at all - and these B-slots are exactly the split/Bezout classes of gear pairs from round 3" (L651-653); "the (5,7) corridor" starting at k = 2 mod 35 (L669-670).
- 2.a25 Saturated-run language: "a finite tree with a wall" (L693-694), census table (L681-682).
- 2.a26 Unconditional load ceiling: "P_run <= L - minB(L)" (L708).
- 2.a27 Maximal-gap addresses: endpoint classes mod 35 / 385 / 5005 (L730, L744-748).
- 2.a28 Chain skeleton: "Every new maximum M_y -> M_y' is a merge of old gaps by an alternating chain of the new gear: kill sides strictly alternate ..., and the interior kill spacings are EXACTLY {2u', q-2u'} of the new gear" (L751-755).
- 2.a29 F, F2 and alpha1: "feed alpha1 (F2 - F <= alpha1*q)" (L732); table (L779-783).
- 2.a30 Relative grammar of top-gap neighbourhoods: "[small flank] [medium gaps] [rigid chain skeleton]" (L774-775).
- 2.a31 Neighbourhood word and pin: "The neighbourhood word of a near-top gap (openings in a window of 20 slots each side) determines its address mod 385 almost uniquely" (L814-815); "address = pin(word), not address = f(previous address)" (L850).
- 2.a32 Interior grammar: "A merge word with k interior kills is side-alternating with spacing word alternating sigma = 2u'_q and sigma-bar = q - sigma ... EXACTLY 2 candidates per k" (L882-886).
- 2.a33 Boundary grammar: "the pinning window, W = 20 ... CRT-admissibility cuts it to a machine-independent superset of 3798 half-shapes" (L891-893).
- 2.a34 Fuel site: "Phase-free site census over machine 29's full period (1.078e9): exactly 4 sites with spacing word (10,21,10)" (L906-907).
- 2.a35 k-graded tolerance lemma: "increment <= F_{k_max+1} - F <= alpha(k) q" (L935).

#### b. EXACT LAWS

- 2.b1 Pinned classes of a twin pair: "verified, 60/60 twin pairs to 2000" (L13-17).
- 2.b2 Conservation: "over a full period the survivor count is prod(q-2) regardless of phases" (L45-46). Stated as fact.
- 2.b3 Waste law: "E[waste_shared - waste_indep] = 1 - 2R/P, R = K mod P" (L49). Measured: 15 twin pairs, K = 60000, 400 draws; "measured B-C matches 1 - 2R/P pair by pair, including every predicted sign flip ... Totals: measured +2.03 vs predicted +1.91. Law confirmed" (L54-59).
- 2.b4 Max stride under sharing: "B-C = +0.02 +- 0.05; A sits at z = -0.6" (L73); part 4 "mean diff +0.08 +- 0.07 - null within error" (L89). Measured.
- 2.b5 Overcount identity: "overcount = SAME + B"; "marks 6127, overcount 335, survivors 54208, lone 5465 - all four EXACT matches (identity, not estimate)"; "SAME = 190 = exactly the number of gear pairs"; "B = 145 split slots, of which 10 are the twin own-slots" (L132-145).
- 2.b6 Random-side closed forms: E[marks] = 6126.22, E[overcount] = 287.13, E[lone] = 5560.57; "Monte Carlo (200 draws): all four metrics agree with the formulas at |z| < 1" (L153-158).
- 2.b7 Anomaly as a difference of formulas: "+47.87 overcount and ... -95.57 lone"; "Delta_lone = Delta_distinct - Delta_multi = -47.09 - 48.48 = -95.57" (L160-163).
- 2.b8 Extremality ranks by exact enumeration (table L175-181; window sweep L183-184).
- 2.b9 Gap-graded split law: "Verified against brute CRT for ALL 2850 prime pairs 5 <= q < q' <= 400, zero failures, mirror class = P - x always" (L223-224); at scale "law total == sieve incidence ... EXACTLY - 13,861 pairs (301,026 incidences) at y=1009, 753,378 pairs (43,908,326 incidences) at y=10007" (L381-383).
- 2.b10 Depth gradation: "g = 2 is the unique gap with b0 = 1 identically: its split rep is x = u' = round(q/6) ... Every other gap has b0 >= (2+q)/g, so its lowest possible split depth is ~P/(6g)" (L228-231). Derived from the law.
- 2.b11 Complete overcount formula: exact at y = 53 (399), y = 101 (1832), y = 211 (9833) (L250-252).
- 2.b12 Largest-pair hit rates: "y=101: twins 1/1 = 100% non-twin 21/33 = 63.6%; y=211: twins 4/4 = 100% non-twin 58/114 = 50.9%; y=503: twins 3/3 = 100% non-twin 274/539 = 50.8%" (L268-270). Measured.
- 2.b13 Master formula at prefix granularity: "y=101 (K=1700): 2940 terms; max over ALL t of |formula - census|: overcount 0, B 0, n2 0"; same at y=211 with 17022 terms (L333-335).
- 2.b14 Bridge: "n2(t) = B(t) - U(t)"; "overcount(t) = SAME(t) + U(t) + n2(t)" (L321-322); "bridge 6367+31+3435 = 9833 = overcount. OK" (L337).
- 2.b15 Onset: "First n2 slot at t=20 = (119,121) ... 119 = 7*17, 121 = 11^2" (L344-346); "n2 grows near-linearly (~0.463 per slot at y=211) after onset" (L351). Exact event list at y = 211.
- 2.b16 Reality form: "per-slot: dP = 1 + dT - dB + dU, max residual 0 at both scales" (L396), y = 1009 and y = 10007 (1.67e7 slots, L390).
- 2.b17 Derivative-scan measurements: "P-rate/ambient = 0.869 (y=1009), 0.901 (y=10007)" (L411-412); "hub-rate/ambient = 0.999 / 1.006" (L419); "max stride inside the first 1% of the window is half the global max (242 vs 478 at y=10007; 35 vs 242 at y=1009)" (L423-424). Measured.
- 2.b18 Frontier curve: maxload table for L = 1..478; "The frontier touches the X-ceiling exactly up to L* = 13"; "these values are IDENTICAL across all three scales" (L459-465). Measured at y = 1009, 3163, 10007.
- 2.b19 Renewability: "restricting run starts to depth >= 0.1 and >= 0.5 of the window still gives saturated (load-1) runs of length 9-12 at every scale" (L475-477). Measured.
- 2.b20 "Inside every record run the twin-free identity is visible exactly: P-rate + n2-rate = 1 per slot" (L501-502).
- 2.b21 Parity theorem: "(proved, 2 lines) ... odd-length saturated runs are NEVER self-mirror. Data: 0 odd palindromes (forced)" (L554-557).
- 2.b22 Mirror statistics: "TV distances at L=8 (N=250): 0.328 vs 0.564 vs 0.600; same ordering at L=9 and both scales ... Letter marginal 0.4996" (L559-564). Measured.
- 2.b23 Duplicate words: "recur at position differences divisible by 5 in 86% of duplicate pairs (baseline 20%), by 7 in 63% (baseline 17%), by 35 in 55% (baseline ~3%)"; "forced-letter fraction is 0.729 measured (gears <= 13; crude CRT prediction 0.703)" (L565-569). Measured.
- 2.b24 Strict-alternation cap: "= 6, PROVED ... gear 5 alone caps strict alternation at 6 slots (L-first) / 5 (R-first). Data: max strict alternation = 6, at slot 19125 at BOTH scales" (L572-577).
- 2.b25 persistence(L) equivalence to "6 r_{n+1} - 1 < (6 r_n + 1)^2" (L586-590); "persistence(1): THEOREM, unconditional" (L593).
- 2.b26 HORIZON THEOREM: "Gear pair (5,7) alone has B-classes {1, 34} mod 35 ... Max cyclic gap = 33, so ANY 33 consecutive slots contain a slot with both members composite. Hence every saturated run - at every scale, forever - has length <= 32. Two lines, unconditional"; "any run of consecutive slots each carrying >= 1 prime is also <= 32" (L658-664).
- 2.b27 Escalation: "L0 = 32 for {5,7}, {5,7,11}, {5,7,11,13} (period 5005, 730 B-slots, 4 surviving corridor phases), {..17} (85085), {..19} (1.6M), {..23} (37.2M, 8.6M B-slots)" (L666-669). Computed.
- 2.b28 Language census, gears <= 13, exact: |lang| = 2, 16, 30, 235, 474, 579, 1176, ~1140-1570, 2560, 2560, 0 at L = 1, 4, 5, 10, 13, 14, 17, 18..26, 31, 32, 33 (L681-682); "same-letter blocks cap at 4 - gear 5's law" (L685).
- 2.b29 Observed runs: "All 757 words ... are admissible - 0 failures"; coverage "L = 10: 199 distinct observed words / 235 in language = 84.7% ...; L = 13: 6/474 = 1.3%" (L698-701).
- 2.b30 Load ceiling table: 0.970, 0.920, 0.910, 0.880, 0.873 at L = 33, 50, 100, 200, 252; asymptote "1 - 730/5005 = 0.854" (L710-711). "First unconditional maxload < 1 beyond the horizon" (L713).
- 2.b31 Mirror pairing of maximal gaps: "(exact, all machines)" (L739-743).
- 2.b32 Address pinning: "Maximal gaps concentrate into 1-2 endpoint classes mod 35 (y=19: all twenty at left = 5, right = 30 = -5; y=23: {3,33}; y=29: {2,25}) and 2-6 classes mod 385 out of 135 available" (L744-747). Measured.
- 2.b33 Chain skeleton at maxima: spacings "(17: 6/11; 19: 13; 23: 8/15; 29: 10)" (L754-755). "theorem-matching".
- 2.b34 Growth stratum: "Old-gap sizes under new maxima: 0.16-0.68 F_old (chains k = 2-3), except two y=19 cases where an old MAXIMAL gap extends by k=1 (18+7)" (L757-759). Measured.
- 2.b35 alpha1 table: (F2-F)*3/q_next = 0.88, 1.11, 0.78, 0.52, 1.16 at y = 13..29; "All below the constructor's measured 1.24; no growth trend" (L779-785). Measured.
- 2.b36 LAW A word-pinning: "gear 5: pinned to EXACTLY ONE offset by every near-top word - 206/206 across all five machines; gear 7: unique for 94% of words, never more than 2 offsets; gear 11: unique for 90%, never more than 4; ... full mod-385 address: UNIQUE for 87% of words ..., <= 4 always"; "Containment is exact (0 fails in 206 words ...)" (L819-828). Status "ESTABLISHED" (L812).
- 2.b37 Top-stratum class count: "6-14 classes, FLAT from y=13 to 29, while near-top gap counts swing 20-106" (L831-832). Measured.
- 2.b38 Interior grammar bound: "|shapes(k)| <= 2 c^(k+1) - finite for each k, machine-independently"; "the interior grammar is finite iff k_max is bounded"; "k_max growing (2,2,3,2,4 by step)" (L886-889).
- 2.b39 Boundary grammar: "3798 half-shapes (enumerated exactly ...)"; "Cross-machine full-shape recurrence is ZERO at every machine (0/24, 0/20, 0/102, 0/30, 0/22); max flank part grows 7 -> 13 with y"; "Mirror closure exact everywhere" (L893-900).
- 2.b40 k=4 census at machine 29: "exactly 4 sites with spacing word (10,21,10) ... and ZERO sites for the grammar's other permitted k=4 word (21,10,21)" (L906-910).
- 2.b41 "PINNING HOLDS for the k=4 object: neighbourhood word pins the address to 3 phases mod 385 (<= 4), observed address in the set" (L922-924).
- 2.b42 Graded increments: (F_{k+1} - F)/q_next = 0.55, 0.83, 1.07, 1.48 at 23 and 0.71, 0.87, 1.35, 1.52 at 29 for k = 2..5 (L931-933). Measured from the Mechanic's spectra.

#### c. UNEXPLAINED REGULARITIES

- 2.c1 Max stride is unmoved by tooth-sharing: "Measured dead flat" (L100); "A's ... max stride dead average" (L112). No mechanism given.
- 2.c2 Non-twin largest pairs hit "at a residue-alignment rate that decays toward ~1/2" (63.6%, 50.9%, 50.8%) (L268-275). The value 1/2 is not derived.
- 2.c3 Mean in-window splits per pair by gap at y=211: "g=2: 43.8, g=4: 24.8, g=6: 26.7, g>12: 6.8" (L264-265). No law given for the non-twin values.
- 2.c4 "n2 grows near-linearly (~0.463 per slot at y=211) after onset" (L351). No mechanism given.
- 2.c5 Prime load in the most X-like stretches is "87-90% of ambient" with "its trend UP with scale (0.869 -> 0.901)" (L410-412, L433). Partly "conditioning ..., not a mechanism" (L431-432).
- 2.c6 "Hub ground is generic: hub-rate/ambient = 0.999 / 1.006" (L419). No mechanism given.
- 2.c7 "the bottom band is stride-hostile ... max stride inside the first 1% of the window is half the global max" (L422-424). No mechanism given.
- 2.c8 The frontier is absolute: "the record-holders are the SAME absolute integer landmarks" at all three scales; "The L=100 record sits at absolute slot ~31,350 at every y" (L465-471). Stated as "a property of the integers" (L471-472).
- 2.c9 Staircase of the frontier: "decays like a staircase of fixed rationals (20/25, 23/32, 52/100...)" (L463-464). No mechanism.
- 2.c10 Renewable saturated runs of length 9-12 at all depths tested (L475-478). "nothing known FORCES saturated runs to persist" (L479).
- 2.c11 "lpf of the interior composites: 57-70% are killed by gears <= 13 at every record examined" (L510-511). No mechanism.
- 2.c12 "RLLRRLLLLRLRL occurs exactly once (slot 2452) in 1.67e7 slots" (L570-571).
- 2.c13 "max strict alternation = 6, at slot 19125 at BOTH scales (another absolute landmark)" (L576-577). Cap proved; why one absolute slot is not discussed.
- 2.c14 "the (5,7) corridor survives every extension tested" through gear 23 (L666-669). "Whether lim L0 = 32 over ALL gears is a Jacobsthal-type question" (L674).
- 2.c15 Language plateau: "the ratio falls from 2.0 to ~1.0 by L = 18 and the language PLATEAUS (~1100-2600 words, L = 18..32)" (L687-688). No mechanism given.
- 2.c16 "The six L = 13 runs have six DISTINCT words at six different residues mod 35 (2,3,13,17,5,18)" (L701-703).
- 2.c17 Address pinning of maximal gaps to 1-2 classes mod 35 per machine, with the pinned address drifting between machines (L744-750). Round 10 gives pin(word) (L814-828); what selects the word is open (L855-857).
- 2.c18 "At y=23 and 29 the maximal gap is UNIQUE up to mirror" (L748-749). No mechanism.
- 2.c19 "new maxima grow from MEDIUM old gaps ... 0.16-0.68 F_old" (L757-761). No mechanism.
- 2.c20 "near-top neighbourhood word counts stay small and non-growing (14-42 distinct 5-gap words per machine, no trend from y=13 to 29)" (L772-773).
- 2.c21 (F2-F)*3/q_next "All below the constructor's measured 1.24; no growth trend (non-monotone)" (L785).
- 2.c22 Top-stratum class count flat at 6-14 (L831-832): "measured, mechanism = word-overlap on shared skeletons" (L835), not proved.
- 2.c23 Drift near-matches "47-2=45, 122-5=117, 115-5=110, 252-2=250, 322-2=320 at the first two steps" (L840-841). Called "real but coincidental to the flank regime" (L847-848).
- 2.c24 Only one of the two permitted k=4 words occurs: 4 sites for (10,21,10), zero for (21,10,21). "The grammar allowed two words; arithmetic selection realizes one" (L909-911). No mechanism.
- 2.c25 "k_max grows glacially and arithmetic-selected (not smoothly y-driven)": 2,2,3,2,4 by step (L889, L938-939).
- 2.c26 "Cross-machine full-shape recurrence is ZERO at every machine" (L896-897): "extreme-value selection roams inside the fixed admissible family without repeating" (L901-902).
- 2.c27 Joint-necessity cases "p = 5, 149, 179, 239, 269, 419, 569, 1289, 1319" (L27-28). Listed as a curiosity.

#### d. OWNER'S WORDS

No sentence in this stretch is attributed to the human owner by name. Each round opens with "Steering taken:"; the source of the steering is not named except "the coordinator" at L833 and "the briefed period" at L640.

- 2.d1 Round 1 premise: "Premise taken seriously: twins at scale sqrt(N) are exactly the tooth-sharing gear pairs of the machine deciding scale N (u'-column doubling, 17c/17d)" (L5-6). Source not named. Followed: three mechanisms M1-M3 formulated and tested; verdict L91-106.
- 2.d2 Round 2: "Steering taken: close the z = +6.1 / z = -5.9 anomaly before any grand probe" (L123). Followed: anomaly closed into two formulas (L127-168); the extremality probe was enumerated and cancelled (L170-191).
- 2.d3 Round 3: "Steering taken: derive where a gap-g gear pair's split slots sit, in closed form; assemble and test the complete overcount formula; state the payoff for the Constructor" (L207-209). Followed: split law (L213-234), formula exact at three scales (L246-252), payoff (L260-281).
- 2.d4 Round 4: "Steering taken: formula-ize CORR, prefix-grade everything, answer the multiplicity question" (L294-295). Followed (L298-337).
- 2.d5 Round 5: "Steering taken: pruning to reach scale, then the per-slot binding map" (L373). Followed (L376-427).
- 2.d6 Round 6: "Steering taken: map max prime load vs twin-free run length against the X-ceiling" (L450-451). Followed (L455-529).
- 2.d7 Round 8: "Steering taken: the full language of saturated-run side-words under small-gear CRT, its growth, and the emptiness question" (L638-639); "(Frame note: the briefed period 30030 is n-space; slot space is 5005.)" (L640). Followed: horizon at 32, language census (L656-694).
- 2.d8 Round 9: "Steering taken: (1) addresses of maximal gaps and their flanks mod 35/385/5005; (2) is the near-top gap language finite like the saturated-run language, or infinite like the antidictionary; feed alpha1 (F2 - F <= alpha1*q)" (L730-732). Followed: (1) L739-761; (2) "NOT finite in absolute terms" (L765); alpha1 table (L779-794).
- 2.d9 Round 10: "Steering taken: (1) is the pinned address a computable function of the machine (drift recursion)? (2) is the top-stratum class count uniformly bounded, with a proof-shaped reason?" (L807-809); "The uniformity the coordinator asked about lives here" (L832-833). Followed: (1) refuted (L837-850); (2) per-word pinning <= 4 established, class count flat measured (L812-835).
- 2.d10 Round 11: "Steering taken: is the near-top word-shape family finite a priori; does grammar finiteness reduce to the fuel bound; does the pinning law hold for the k=4 event?" (L876-878). Followed: two grammars (L880-902), k=4 dissected (L904-924).

#### e. CLOSINGS

- 2.e1 M2 (umbrella nesting): "Refuted-by-analysis as a separate mechanism ... M2 collapses into M1; there is one mechanism, not two" (L31-37). Class (ii), argument in the document.
- 2.e2 M3 (counting identity): "Recorded as an identity; no force found in it this round (see the conservation point below, which caps what any counting version can do)" (L39-41). Class (iv).
- 2.e3 Counting route through tooth-sharing: "limited by an exact counting event ... orders too small: net survivor gain from sharing is O(T(y)) per window against a needed ~K/log^2 ... The waste buys no new open slot at all. M1 cannot close the recursion by count" (L93-99). Class (iv), with measured data (L64-72).
- 2.e4 Sharing as a lever on max stride: "Tooth-sharing does not move max stride. Measured dead flat. Any recursion closure via sharing must find a different observable; stride is not it" (L100-101). Class (i): "B-C = +0.02 +- 0.05" (L73).
- 2.e5 Matched-real-primes experiment (part 4): "confound-dominated and shows nothing the synthetic design doesn't show cleanly" (L87-88). Class (i).
- 2.e6 Self-reference as a lower bound: "The self-reference is real but (so far) inert as a lower bound" (L106). Other: no reason beyond 2.e3.
- 2.e7 Extremality of the real phase vector: "refuted by exact enumeration ... merely high (top 10-25% on waste metrics), never extremal beyond the degenerate 2-gear mirror space ... Grand extremality probe cancelled" (L170, L186-191). Class (i), table L175-181.
- 2.e8 z = +6 anomaly: "closed" into two formulas, "One cause, two faces, zero mystery" (L160-166). Answered in-repo; class (i) nearest.
- 2.e9 Frontier at long runs: "For L >= 63 the gap exceeds 0.44 - no leverage there" (L488-490). Class (i).
- 2.e10 Forced renewability of saturated runs: "that persistence is itself a prime-constellation statement (HL-admissible, so expected true; no published method reaches it - an imported corpus limit, about methods, not about the machine)" (L480-482). Class (iii).
- 2.e11 persistence(2): "OPEN; strictly weaker than the twin conjecture ..., beyond published technology (best unconditional bounded gap: 246 - an imported corpus limit)" (L596-602). Class (iii).
- 2.e12 persistence(L >= 3): "disjunctive Hardy-Littlewood at tuple size L" (L603-610). Class (iii).
- 2.e13 Chain-condition analysis against the frontier: "The chain-condition analysis cannot see the frontier's binding region (L ~ 14-32), and the frontier analysis adds nothing to max-stride growth - complementary tools, not rivals" (L527-529). Other: stated as two different extremal families (L516-527).
- 2.e14 Load ceiling as a contradiction: "reality sits far below (0.52 at L = 100), and X's global demand (~0.33) is below the 0.854 asymptote too - the ceiling closes the L > 32 frontier, it does not create a contradiction" (L714-717). Class (i).
- 2.e15 A finite top-gap language: "NOT finite in absolute terms - gap values grow with y, there is no 32-cap analogue for the top of the gap spectrum" (L765-767). Class (i), values at L779-781.
- 2.e16 Corridor cap on F2 - F: "no corridor CAP on F2 - F was found; the corridor method delivers the addresses and the rigid skeleton, not the bound" (L789-791). Class (v): not found, no refuting instance.
- 2.e17 LAW B (drift recursion): "REFUTED as stated ... runs 18/20, 14/20, then 0/4 (step 19->23) and 1/2 (23->29)"; "A recursion through stratum addresses would have to carry the whole medium spectrum - not an induction anyone can close" (L837-847). Class (i).
- 2.e18 An a-priori list of occurring near-top shapes: "finite a-priori SUPERSET yes, a-priori list of OCCURRING shapes no" (L900-901). Class (i): "0/24, 0/20, 0/102, 0/30, 0/22" (L897).
- 2.e19 The flank alphabet {1..5}: "was a first-flank fact only - deeper parts track typical gap sizes"; "max flank part grows 7 -> 13 with y" (L897-899). Class (i).
- 2.e20 The k-graded lemma as an evasion: "a bound on F_{k+1} - F is spectrum flatness - the grading prices Wall V, it does not evade it. Machine-independent alpha1 remains open exactly there" (L940-941). Other: closed by the repo's own label "Wall V".

#### f. LOOSE ENDS

- 2.f1 "the joint-necessity slots (p(p+2)+2 prime) connect twin gears to the necessity law - census whether twin pairs are jointly necessary more or less often than generic pairs" (L117-119). Not picked up in this document.
- 2.f2 "the 8 triple-kill slots and 145 split slots all have exact addresses now - check where they sit relative to the bottom band" (L201-203). Round 4 gives the bottom-band event list for y=211 (L341-351); the 8 triple-kill slots are not revisited.
- 2.f3 "feed the Harvester: the per-slot identity P = t + T - B + U is kernel-checkable bookkeeping ..., a natural next Lean target coupling Census.lean to the supply side" (L444-446). No outcome recorded in this document.
- 2.f4 "(1) the load-length frontier" was done (round 6); "(1) exact census of saturated runs by length and depth ...; its count curve vs the inversion zone's R(t) may localize the fight" (L534-537). Round 8 uses 757 observed runs (L698); the count curve against R(t) is not reported.
- 2.f5 "L = 13 witnessed only at the absolute landmark; its next Bertrand band is unexplored" (L616-617). Round 8 reports six L = 13 runs "members to 7.2e10" (L698-703); the Bertrand band check is not reported.
- 2.f6 "(1) Jacobsthal push: does the 32-corridor survive gears <= 100?" (L721-723). Not picked up in this document.
- 2.f7 "(2) Hand the horizon theorem + language to the Formalist ... the cheapest unconditional theorem the programme has produced" (L723-726). No outcome recorded in this stretch.
- 2.f8 "The Mechanic's L = 14 hunt is sanctioned: 14 <= 32, and the language at 14 has 579 words" (L676-677). No outcome in this document.
- 2.f9 Medium-medium adjacency: "a finite check per machine of whether two such classes can sit adjacent ... a concrete next target but NOT closed this round" (L791-794, L798-802); round 10 restates it as "a finite check per word pair, no period scan" (L858-863) and offers "the word-pair CRT check" (L871-872). Not reported as run in this stretch.
- 2.f10 "Machine-independent alpha1 remains open exactly there" (L941).
- 2.f11 The honest note on CORR: "CORR is NOT small (it grows with scale because small gears stack omega on members)" (L254-256). Formula-ized in round 4; its growth is not studied.
- 2.f12 "Depth-binned ambient (100 bins) is a crude baseline" (L435-436).

#### g. CONSTRUCTION ARGUMENTS

- 2.g1 Twin pair shares teeth: "In centred coordinates every gear's teeth are +-u', so a twin pair (p, p+2) shares BOTH tooth values. Consequence ...: the pair's 4 within-pair double-kill CRT classes mod P = p(p+2) are ALL pinned in closed form" (L12-17); "at level y every twin gear pair donates >= 2 deterministic in-window wasted kills" (L24-25). Stops at "the two guaranteed wasted kills per twin pair land on slots that are already decided: the pair's own slot (already excised by self-blocking ...) and the twin-product slot (composite by construction). The waste buys no new open slot at all" (L95-99).
- 2.g2 Conservation: "sharing can never change HOW MANY slots survive a period, only WHERE. So any effect lives in sub-period windows" (L46-47). Stops at the law 1 - 2R/P and its size (L93-95).
- 2.g3 Umbrellas: "ANY two gears' short umbrellas are concentric at joint shields ... The only twin-specific fact is that the *edges* coincide (4 teeth on 2 edge slots), and those edge coincidences ARE the +-u' pinned classes of M1" (L32-36). Stops there (M2 collapses into M1).
- 2.g4 Semiprime alignment of the real machine: "for real gears every cross-pair coincidence class is pinned at slots of the semiprimes q*q' ..., and all products <= 6K+1 land in-window deterministically. The real machine is a maximally 'semiprime-aligned' phase configuration" (L75-79). Stops at round 2's "merely high ..., never extremal" (L186-187).
- 2.g5 SAME is deterministic: "every product qq' <= 6K+1 ... each lands exactly once as a member (multiples 2..4 of qq' are never == +-1 mod 6; 5qq' > V). Triple products >> V, so no higher terms" (L139-142). Complete for that window.
- 2.g6 Split depth by gap: "g = 2 is the unique gap with b0 = 1 identically ... the twin pin, inside every window at every scale, unconditionally. Every other gap has b0 >= (2+q)/g, so its lowest possible split depth is ~P/(6g), and even that is reached only when the alignment lands (i = 0)" (L228-232); "the law forces x = u' <= K always" (L273-274). Stops at "the rest of the supply is conditional on alignment" (L278).
- 2.g7 n2 from B and U: "In the window every composite member has a gear factor (horizon), and the only PRIME gearful members are the gears themselves, sitting at their self-block slots u'(q). Hence ... n2(t) = B(t) - U(t)" (L317-321). Complete.
- 2.g8 Onset: "Between t=1 and t=19 the ledger's entire double supply is prime-membered (U-type): under X, demand n2(t) = N(t) - P(t) has NO supply to draw on before t=20 at any y >= 211" (L347-349). Stops at "consistent with (and now explaining) the Constructor's onset findings" (L349-350).
- 2.g9 Binding defect: "P = 2n0 + n1, n2 = B - U, n0 = T_win, hence ... P(t) = t + T_win(t) - B(t) + U(t) ... The binding defect of the flagship identity IS the twin count. X <=> the identity binds (T = 0)" (L392-399). Stops at "the compression bound must be a statement about how much prime load a twin-free stretch can carry" (L440-441).
- 2.g10 Letters are machine output: "in the open interior, prime = unhit, so letter(k) = the side no gear hits ... their words are machine words, and the positional mirror law (k -> -k reverses order and swaps L/R) makes exact, testable predictions" (L545-549). Carried to the parity theorem (L554-556) and the mirror statistics.
- 2.g11 Strict alternation: "Strict LRLR... saturated runs correspond to primes at alternating gaps 8,4,8,4,...; the offset residues mod 5 cover all of Z/5 at length 7 (L-first phase) and length 6 (R-first), so gear 5 alone caps strict alternation at 6 slots" (L572-575). Complete.
- 2.g12 Tower bands: "Because tower bands tile - interior(y) is slots (y/6, y^2/6), interior(y^2) starts where it ends - persistence(L) is EQUIVALENT to ... 6 r_{n+1} - 1 < (6 r_n + 1)^2" (L586-589). Stops at persistence(2) "OPEN" (L598).
- 2.g13 persistence(1): "If all large primes had prime partners, twin density would equal prime density, contradicting Brun" (L593-594). Complete (uses Brun).
- 2.g14 Admissibility: "Each position forbids exactly one residue per gear, and per-gear allowed-phase sets combine freely by CRT" (L646-647). Complete.
- 2.g15 Horizon at 32: "Gear pair (5,7) alone has B-classes {1, 34} mod 35 ... Max cyclic gap = 33, so ANY 33 consecutive slots contain a slot with both members composite" (L658-660). Complete for the cap 32; stops at "Whether lim L0 = 32 over ALL gears is a Jacobsthal-type question" (L674) and at "it does not create a contradiction" (L716-717).
- 2.g16 Landmark location: "the corridor starts at k = 2 mod 35, and the L* = 13 landmark sits at slot 2452 = 2 mod 35 - AT THE CORRIDOR MOUTH ... The landmark lives where it does because that is the widest small-gear corridor" (L670-673).
- 2.g17 Load ceiling: "On any twin-free window, B-slots carry zero primes, so P_run <= L - minB(L)" (L708). Stops at L716-717.
- 2.g18 Mirror pairing: "slot 0 is a universal opening - the all-gears shield - so no gap straddles 0, and maximal gaps come in proper mirror pairs" (L740-742). Complete.
- 2.g19 Word pins address: "each opening must avoid both teeth of each small gear, forbidding 2 offsets per gear, and the ~10 openings around a top gap leave almost nothing" (L815-817). Stops at "[uniformity of the near-top word grammar itself - OPEN ...]" (L855-857).
- 2.g20 Why the drift recursion fails: "new maxima grow from DEEP-medium old gaps (0.16-0.68 F_old, round 9) that no near-top stratum tracks" (L844-845). Stops at "not an induction anyone can close" (L846-847).
- 2.g21 Interior grammar: "A merge word with k interior kills is side-alternating with spacing word alternating sigma = 2u'_q and sigma-bar = q - sigma, so the spacing pattern is determined by its initial type: EXACTLY 2 candidates per k" (L882-886). Stops at "with k_max growing (2,2,3,2,4 by step), the graded form below is the honest statement" (L888-889) and "the grading prices Wall V, it does not evade it" (L940-941).
- 2.g22 Mirror against the new gear: "The M29 mirror does NOT commute with gear 31's teeth (P29 is a unit mod 31), so fuel sites mirror-pair but REALIZED chains need not: 1 of 4 fires" (L914-916). The "1 of 4" conclusion is withdrawn in round 12 (L979-993).

### Document 2, stretch B: lines 953-1848 (rounds 12 to 18 and the section headed "Round 20")

Note on headings: the file has no "Round 19" heading. After "Round 18" (L1622) the next heading is "## Round 20 (2026-08-18): the n-point correlation, and the adjacent-gap exclusion law" (L1730), inside the file named r1-19.

#### a. OBJECTS

- 2.a36 Firing law: "word starts with s -> site fires iff p = -u (mod q'); word starts with q'-s -> site fires iff p = +u (mod q')" (L967-968); firing address "j = (fire - p) * P_old^{-1} (mod q'), firing position p + j*P_old" (L988).
- 2.a37 Graded table columns: incr/q, lemma1, excess, N3, N4 (L1011); "increment = F(M+q') - F(M) = [F2(M) - F(M)] + excess = lemma1 * q' + max_w [span(w) - deficit(w)]" (L1117-1118).
- 2.a38 k-site and the exact algorithm: "F(M+q') = max over k >= 1, over all k-sites, of ( o[i+k] - o[i-1] ) where a k-site is k consecutive OLD openings whose spacing word is one of q''s two alternating literal words (k=1: any opening), and o[i-1], o[i+k] bracket it" (L1054-1058).
- 2.a39 Excess and deficit: "excess = F_new - F2 = max over nonempty words w of [ span(w) - deficit(w) ]; deficit(w) := F2 - FS_max(w;M) (extreme-value deficit: a word with fewer occurrences samples worse flanks)" (L1065-1067); spans "k=2 -> {s, q'-s}, k=3 -> q', k=4 -> {q'+s, 2q'-s}, k=5 -> 2q', k=6 -> 2q'+s" (L1069-1070).
- 2.a40 Padded link: "two killed openings may also sit at the SAME tooth (spacing = 0 mod q', costing a gap >= q'), or at opposite teeth a full period further apart" (L1157-1160). Legal run: "spacings = 0 or +-2u mod q', with the non-zero letters alternating and 0's insertable freely" (L1165-1166).
- 2.a41 Slot-unit frame: "Slot k is the pair (6k-1, 6k+1); openings are surviving slots; a gap is a difference of slot indices. Conversions: member-space gap = 6 x slot gap; corpus halved-coordinate gap = 3 x slot gap" (L1350-1353).
- 2.a42 Exposed set mod 35: "Every opening lies in the 15-residue exposed set E mod 35 (avoiding the teeth of gears 5 and 7)" (L1378-1379).
- 2.a43 Padded-run shape (p padded links, j literal links between) with span ceiling "span <= (4+p)q' + 2s" (L1375, L1416-1418, L1459-1461).
- 2.a44 Unobstructed shape: "corridor-feasible AND spectrum-affordable (its cost <= F_j(M), necessary because the run's gaps are consecutive gaps of M)" (L1554-1555).
- 2.a45 GEAR x LAG autocorrelation: "let A_q = Z_q minus its two teeth be the exposed set (|A_q| = q-2), and define its autocorrelation at lag g: c_q(g) = |{ r in A_q : r + g in A_q }| = the number of phases keeping BOTH ends of a lag-g pair exposed" (L1634-1639).
- 2.a46 Residual demand: "D(g) = min over admissible phases of #{interior slots exposed to 5 and 7}" (L1685).
- 2.a47 Gap correlation function of the machine: "the full (g+1)-point correlation with 2 exposed ends and g-1 covered interiors" (L1718-1719). Named in round 18 as unbuilt.
- 2.a48 n-point correlation: "c_q(d_1..d_n) = q - 2n + O, O = #{ pairs with d_i - d_j = +-2u mod q }, exact whenever q >= 2n" (L1740-1741).
- 2.a49 Correlation ratio: "Lambda(g1,g2) = prod_q [ c_q(0,g1,g1+g2)*(q-2) / (c_q(0,g1)*c_q(0,g2)) ]" (L1752).
- 2.a50 Enhanced gear at a lag: "gear q is enhanced at lag g <=> q | 3g - 1 or q | 3g + 1" (L1787).
- 2.a51 Exact gap density: "density(gap exactly g) = sum over T subset of interior of (-1)^|T| D({0,g} u T), D(S) = prod_q c_q(S)/q" (L1809-1810), with Bonferroni truncation (L1816-1817).

#### b. EXACT LAWS

- 2.b43 Firing law: "derived, then verified with zero violations" (L960); "zero violations over 13,062 sites at 19->23 and 29->31. Measured per-window fractions: 428/13000 = 0.0329 vs 1/31 = 0.0323 (k=3)" (L975-976).
- 2.b44 Once per period: "every fuel site fires exactly once per new-machine period"; "Verified for all four k=4 sites: j = 12, 30, 0, 18" (L985-990).
- 2.b45 "realized k-chains per NEW period = N_k (exactly - no suppression)" (L1002).
- 2.b46 Graded table, six steps 13->17 .. 31->37: incr/q 0.412, 0.368, 0.391, 0.310, 0.484, 0.811; "Max increment/q' = 0.811 (31->37) against the 2.5 budget"; "excess overtakes lemma 1 exactly at the largest fuel population (0.541 vs 0.270 at 31->37, where N3 = 70,964 and N4 = 216)" (L1011-1022). Measured.
- 2.b47 Exact algorithm: literal-only version "Verified exactly at five steps: F_new = 18, 25, 34, 43, 58" (L1059-1060); corrected version (merge_correct.py) "verified at SIX steps: 18, 25, 34, 43, 58, 88" (L1213-1214).
- 2.b48 Deficit fit: "deficit ~ 2.52 * ln(openings / occurrences) - 1.17 (residual sd 3.4)" on 13 observations (L1085-1088). Measured fit; "calibrated on literal words only" (L1180-1181).
- 2.b49 "PROVIDED deficits are non-negative (measured: all 13 observations positive, but NOT proved ...)" (L1120-1123).
- 2.b50 Tolerance constant: "alpha*(y) grows like ln y (5.64 at y=101, 8.71 at 1e4, 13.3 at 1e6)" (L1131-1132).
- 2.b51 31->37 winner: "3 kills at 9,463,664,103, spacings (37, 12), span 49, flanks 28+11, padded links: [37]; excess = 20 (+0.541 q')"; "F_new = 88 exactly" (L1207-1212); "the first five steps have LITERAL winners (spans 11, 13, 23, 10, 10); 31->37 is the first padded winner" (L1225-1226).
- 2.b52 PADDING LEMMA: "If F_{j+2}(M) < 2q' + j*L for every j >= 0, then every legal killed run carries AT MOST ONE padded link. The j=0 case, F_2(M) < 2q', is the headline"; companion "if 2q' > F(M) then no gap of M is 2q', so every padded link has size EXACTLY q'" (L1260-1265). "exact, from the F_j spectrum" (L1248).
- 2.b53 Padding census: "19->23: gaps of 23: 86 adjacent padded pairs 0 max padded/run = 1; 23->29: gaps of 29: 6 ...; 29->31: gaps of 31: 2090 ..."; "Every padded gap found has size exactly q' - never 2q'" (L1283-1289); 31->37 "26,367 gaps of exactly 37, max 1 padded link per run, 0 adjacent padded pairs" (L1343-1344). Measured over full periods.
- 2.b54 Span ceiling with one padded link: "k <= 12 and span <= 2*(2q' + s) + q' = 5q' + 2s <= 6.35 q'" (L1300). Stated for the computed range (machines up to 31).
- 2.b55 Enabling ratios: F(M)/2q' = 0.32, 0.47, 0.54, 0.59, 0.69, 0.78, then 1.07 at 37->41; F2(M)/2q' = 0.47, 0.66, 0.67, 0.67, 0.89, 0.92, then 1.10 (L1312-1314).
- 2.b56 Frame check: "My measured padded values, all steps, are exactly q' in slots (23, 29, 31, 37) = 69, 87, 93, 111 halved = 3q'" (L1359-1360).
- 2.b57 Corridor exclusion at 37->41: "r, r+6, r+12 all in E has ZERO solutions over all 15 r in E. So two adjacent equal padded links are impossible at 37->41 by the (5,7) corridor alone" (L1383-1386). Exact.
- 2.b58 Feasibility by q' mod 35: "Exactly 12 of the 24 invertible classes mod 35 forbid it"; "whenever the (1,1) shape is feasible the unequal shapes (1,2) and (2,1) are infeasible, and whenever (1,1) is infeasible the unequal shapes have exactly 2 phases each" (L1399-1403).
- 2.b59 AP LEMMA: "No run of openings ever contains FOUR openings in arithmetic progression with common difference q' - for every prime q' > 5"; "Verified exhaustively over all (r, g) mod 5 with g invertible: zero exceptions" (L1451-1454).
- 2.b60 SHAPE LAW: "Two padded links in one run can only be separated by j = 0 or j = 1 literal links. Verified for every prime to 4000; j = 2 and j = 4 proven outright by the AP lemma" (L1477-1479); residue table j=0 50%, j=1 32%, j=2 0%, j=3 "4% of abstract pairs, but 0 of 546 actual primes 11..4000", j=4 0% (L1467-1472); "feasibility is a function of q' mod 210 (42 distinct residues, zero clashes)" (L1474).
- 2.b61 COMPLETENESS LEMMA: "A shape with n openings can be blocked by gear q only if q <= 2n ... a shape is corridor-feasible iff it is feasible gear by gear" (L1533-1537); "n = 4 or 5 -> only gears 5 and 7 can block" (L1539).
- 2.b62 Unobstructed-step table (L1557-1567); "41->43 is the first step with no obstruction of any kind, and the spectrum side is GUARANTEED" (L1573-1574).
- 2.b63 GENERALISED AP LEMMA: "Four openings at pure q'-multiples i*q' whose four values of i are DISTINCT mod 5 are impossible" (L1586-1587); triples (0,0) and (1,1) impossible, (0,1) and (1,0) "corridor-feasible for 4 of 27 primes tested, first at q' = 43 (also 47, 103)" (L1592-1598).
- 2.b64 Autocorrelation closed form: "c_q(g) = q - 2 if q | g; = q - 3 if g = +-2u_q (mod q); = q - 4 otherwise"; "derived from the tooth geometry, then brute-force verified over gears 5..31 at all lags, 0 mismatches" (L1641-1646).
- 2.b65 Endpoint phases mod 35: "exactly c_5(g) * c_7(g), ranging over {3, ..., 15}"; machine 23 histogram against c5*c7 (L1656-1662); regressions "machine 19: R^2 0.449 -> 0.463 ...; machine 23: R^2 0.856 -> 0.896 ...; machine 29: R^2 0.913 -> 0.934" (L1672-1674). Measured.
- 2.b66 Residual demand: "slack is positive at every g at both machines (8 to 16 spare kills)" (L1688-1689). Measured.
- 2.b67 Openings AP theorem: "an AP of L openings has common difference divisible by every gear q < L + 2"; "Verified on full periods of machines 13, 17, 19, 23, 29: zero violations" (L1700-1705).
- 2.b68 n-point closed form: "Verified brute force, 16,500 checks over gears 5..43 and n = 1..5, 0 mismatches" (L1743-1744).
- 2.b69 ADJACENT-GAP EXCLUSION LAW: "Three consecutive openings with gaps (g1, g2) are IMPOSSIBLE whenever (g1 mod 5, g2 mod 5) lies in {(1,1), (1,3), (2,4), (3,1), (4,2), (4,4)} - 6 of 25 classes"; "it is a proof, not a statistic"; cross-check "lag 1: 1,589 populated cells across six machines, ZERO in a forbidden class"; "lag >=2: the SAME classes are heavily populated, up to 35,798,770 counts at y=29" (L1748-1775).
- 2.b70 Enhanced-gear condition: "gear q is enhanced at lag g <=> q | 3g - 1 or q | 3g + 1. Verified, 0 mismatches"; table of 3q' +- 1 for q' = 23..43 (L1787-1798).
- 2.b71 Bonferroni table at machine 19 for g = 8, 12, 16, 20 against exact counts (L1820-1824); pruning shares "g=20: depth 2 36% pruned | depth 3 70% | depth 4 89% | depth 5 97%; g=16: depth 3 90% pruned | depth 4 98% | depth 5 99.6%" (L1831-1832). Measured.
- 2.b72 Branch-A ceilings: "p = 1: span <= 5q' + 2s = 233 = 5.68 q'; p = 2: span <= 6q' + 2s = 274 = 6.68 q'" (L1371-1372).

#### c. UNEXPLAINED REGULARITIES

- 2.c28 "Near-miss worth recording: the j=1 shape misses by EXACTLY ONE at two consecutive steps - 31->37 needs 86 against F_3(31) = 85, and 37->41 needs 96 against F_3(37) >= 95. Two one-unit misses in a row. I have no mechanism for that and flag it as an observation, not a law" (L1577-1580).
- 2.c29 All 13 measured deficits positive: "FS_max <= F2 is an empirical fact here, not an identity" (L1120-1123).
- 2.c30 The (1,1) / unequal-shape dichotomy over q' mod 35: "a perfect dichotomy in the table" (L1400-1403). Read off the table; no proof stated.
- 2.c31 j = 3 "feasible for 4% of abstract pairs, but 0 of 546 actual primes 11..4000 (v = s or q'-s is tied to q', not free)" (L1470-1471). Verified to 4000, not proved.
- 2.c32 "feasibility is a function of q' mod 210 (42 distinct residues, zero clashes)" (L1474-1475).
- 2.c33 "F and F2 grow superlinearly against the next prime, so once past 1 they stay past" (L1316-1317). The ratios in the table climb; no proof given.
- 2.c34 F_2/F ratio "across machines 13..31 runs 1.45, 1.39, 1.24, 1.15, 1.28, 1.17" (L1412-1413).
- 2.c35 The deficit fit "UNDER-predicts the 31->37 excess (it gives ~8, actual 20)" (L1097-1099).
- 2.c36 Autocorrelation accounts for "about a quarter of what was being called noise" (L1676-1678); "The rest lives in the interior condition" (L1711-1712).
- 2.c37 "Of the four gap values absent below F across the three machines, three carry the minimum value 3" (L1666-1667); gap 24 "absent at machines 19 AND 23" (L1664). Stated as "arithmetic selection plus rarity, not impossibility" (L1690).
- 2.c38 "the longest run of equal consecutive gaps is 3-4 at every machine with g = 5 exactly in every case" (L1706-1707).
- 2.c39 Padding supply "(86, 6, 2090, 26367)": "sigma(q') spans 3.3x while the supply share spans 330x, so the endpoint arithmetic accounts for roughly a tenth of that erraticity" (L1800-1802).
- 2.c40 "Depth needed grows roughly like g/4" for the Bonferroni expansion (L1826).
- 2.c41 The 31->37 census count 26,367 against the mechanic's 26,366: "presumably a period-wrap convention difference" (L1343-1346).

#### d. OWNER'S WORDS

- 2.d11 Round 12: "Steering taken: alignment fraction at the N4 populations, the law behind it, and what double rarity does to the graded constant" (L955-956). Source not named. Followed: firing law (L960-977); "NO multiplier (honest negative)" (L1000-1007).
- 2.d12 Round 13: "Steering taken: excess/lemma-1 split vs fuel population; one-off or trend; advance predictions for 37->41 and 41->43; restate the graded tolerance under the corrected firing model" (L1044-1046). Source not named. Followed, then corrected twice the same day (L1150-1241).
- 2.d13 Round 14: "Chunk: bound the padded runs" (L1245). Source not named. Followed: padding lemma and where it ends (L1248-1322).
- 2.d14 The coordinator, as named by the document: "Two options, coordinator's pick" (L1332); "That is the repulsion mechanism the coordinator asked for, and it is exact" (L1387-1388); "the coordinator's mod-385/1155 question has a clean structural answer rather than needing computation" (L1549-1550).
- 2.d15 The human's directive, as reported in round 18: "folding in the human's directive: build a NEW object out of RELATIONSHIPS between the machine's parts, and treat 'arithmetically selected, no smooth law' as a target rather than a verdict" (L1624-1626). Followed through: the GEAR x LAG object c_q(g) was built (L1631-1652) and the document writes "'No smooth law, only the histogram' is not right. There is a law; it is multiplicative and arithmetic rather than smooth, it has a three-line closed form, and it accounts for about a quarter of what was being called noise" (L1676-1678). The interior half was not built in round 18: "the interior condition does not factorise over gears ... it is the right next build, not a wall" (L1713-1722). The section headed Round 20 then gives the n-point form (L1737-1746), the adjacent-gap exclusion law (L1759-1766), the padded-lag condition (L1787) and the alternating expansion with pruning (L1807-1837).
- 2.d16 "(Tooling note: switched to `.venv/Scripts/python.exe` per the user.)" (L1628-1629). Followed.

#### e. CLOSINGS

- 2.e21 Round-11 claims "1 of 4 fired" and "sterile forever": "Both claims are wrong ... every fuel site fires exactly once per new-machine period" (L981-986); "Anything I said last round about fuel and records being decoupled is withdrawn" (L997-998). Class (i): positions "13,159,557,562 / 32,754,547,977 / 672,200,337 / 20,267,190,752" (L991).
- 2.e22 Double rarity as a free multiplier: "The hoped double rarity (fuel x alignment) does not exist: it is one rarity, counted twice" (L1006-1007). Class (ii), by the firing law in the document.
- 2.e23 31->37 site-residue histogram: "Not load-bearing now that firing is once-per-period by the law" (L1029-1030). Other: stated reason "not load-bearing".
- 2.e24 Literal-only algorithm: "came back at F_new = 71 against a known lower bound of 88" (L1152). Class (i).
- 2.e25 All-spacings algorithm (merge_general.py): "Too permissive ... Overshoots: 45 vs 43 at 23->29, on the illegal word (10,10)" (L1161-1164). Class (i).
- 2.e26 "longer literal words become profitable as lambda grows": "at best half the story" (L1179-1180); "the crossover is a PADDING ONSET, not the 'migration to longer literal words' I proposed earlier today" (L1226-1227). Class (i): winner "spacings (37, 12)" (L1208).
- 2.e27 Asymptotic safety of lemma 2: "WITHDRAWN ... Until padded runs are bounded, there is NO constant ceiling on excess/q' from this argument" (L1182-1189); "the ceiling really is gone: padding has no cap-6 analogue" (L1233). Class (ii), argument in the document. Round 14 restores a span ceiling for machines up to 31 (L1302-1306).
- 2.e28 A cheap counting bound on padded runs: "vacuous whenever F(M) > q'/3, i.e. always in this regime. No easy ceiling; the padded-run bound has to come from the arithmetic of how often gaps of exactly q' can chain, not from counting" (L1238-1241). Class (ii).
- 2.e29 The padding lemma beyond machine 31: "The padding ceiling is a small-machine phenomenon that ends exactly at 37->41 ... yes for machines up to 31, and no asymptotically" (L1317-1322). Class (i): ratios 1.07 and 1.10 (L1313-1314).
- 2.e30 The smooth supply^2/gaps model: "that model counts pairs without asking whether the corridor admits the shape" (L1427-1428); "the smooth supply^2/gaps model cannot predict it" (L1404). Class (ii).
- 2.e31 Corridor settling the 37->41 j=1 case: "NO, the corridor cannot settle it. Honest negative ... the cheap variant survives the corridor" (L1487-1494); "The j=1 shape is GENUINELY FEASIBLE. No corridor at any modulus kills it" (L1546). Class (ii), completeness lemma.
- 2.e32 p <= 2: "is NOT provable - honest negative ... the two survivors are corridor-feasible for 4 of 27 primes tested, first at q' = 43 (also 47, 103). So p = 3 is structurally permitted from 41->43 on" (L1582, L1597-1599). Class (i).
- 2.e33 Round-16 phrase "the ceiling stands on structure": "was too strong: the SHAPE law is permanent, the COUNT is not" with "span <= F + O(q'), not O(q')" (L1606-1610). Class (ii).
- 2.e34 "No smooth law, only the histogram": "is not right. There is a law" (L1676). An earlier closing re-opened, after the human's directive (2.d15).
- 2.e35 A covering obstruction for absent gaps: "the absences are NOT capacity-structural - gap 24's absence is arithmetic selection plus rarity, not impossibility. That is a clean negative and it tells the next investigator not to look for a covering obstruction" (L1689-1692). Class (i): "slack is positive at every g at both machines (8 to 16 spare kills)".
- 2.e36 Endpoint arithmetic as the explanation of padding supply: "accounts for roughly a tenth of that erraticity. The rest is the interior" (L1801-1803). Class (i).
- 2.e37 Exclusions at separation j >= 2: "Scope: adjacent gaps only. At separation j >= 2 the intervening openings are free, the offsets are not determined, and no exclusion follows" (L1765-1766). Class (i): "the SAME classes are heavily populated, up to 35,798,770 counts at y=29" (L1774-1775).

#### f. LOOSE ENDS

- 2.f13 "Two more steps of spectrum data (machines 37, 41) would settle whether the excess share saturates or keeps climbing" (L1036-1038); predictions "DISCRIMINATOR: F(41) <= 100 favours SAT; F(41) >= 103 favours CLIMB ... My own expectation ...: CLIMB at both steps" (L1104-1113), later "treat the H-CLIMB branch as a floor" (L1192-1193). No F(41) is recorded in this document. (Document 1 L360 lists "F(2,37)=264 / F(2,41)=273 / F(2,43)=309" in halved units; this document states halved = 3 x slot at L1352-1353.)
- 2.f14 "Prove or refute deficit >= 0, i.e. FS_max(w) <= F2 for every literal word w" (L1142-1148). Not picked up after the padding correction.
- 2.f15 "Still running at write-up time: the 31->37 site-residue histogram over the full 3.34e10 period" (L1027-1030). No result recorded.
- 2.f16 37->41 census: round 14 "I expect the first run with two padded links, and/or the first padded link of size 82. If the Mechanic's machine-37 scan finds neither ... there is a further mechanism suppressing padding" (L1324-1328); round 15 "My pre-registered prediction: NO double-padded run at 37->41" (L1425); round 16 "BANKED PREDICTION: the first double-padded run appears at 41->43, not at 37->41" (L1512-1513). No census outcome for 37->41 or 41->43 is recorded in this document.
- 2.f17 "The whole census outcome turns on one unit of F_3(37)" (L1420): the full-period F_3(37) is not recorded.
- 2.f18 "(2) Attack the flank half instead: ... the whole excess question reduces to FS_max, and my pinning/address machinery from rounds 9-10 applies directly to the two flank gaps of a winning run" (L1335-1338). Not done; the last lines of the document return to it: "the same closed form applies to FS directly ... it is where I would go next" (L1844-1848).
- 2.f19 "extend the corridor feasibility test to the full padded-run shape (p links, arbitrary sizes, with literal chains attached) so the ceiling (4+p)q' + 2s can be evaluated per q' mod 35 rather than per machine" (L1435-1438). Rounds 16-17 treat p = 2 and p = 3 shapes only.
- 2.f20 "The AP lemma is a two-line kernel target" (L1519-1523). No kernel outcome recorded here.
- 2.f21 "extend the AP lemma to gear 7 (which exposes 5 of 7) to see whether SIX openings in q'-AP are forbidden" (L1523-1525). Round 18 gives the general openings AP theorem (L1696-1703); its use on padded structure is not written.
- 2.f22 "the interesting quantity is the CHEAPEST surviving p-shape as a function of p, which is a finite computation per q' mod 210. If that cost grows faster than F_j(M), p is capped structurally after all" (L1617-1620). Not picked up.
- 2.f23 "41->43 ... Feasible is not the same as occurring: this removes every obstruction, it does not construct the run" (L1574-1575). No run exhibited.
- 2.f24 "The law of section B is a two-line kernel target ... and would be the first *forbidden-configuration* theorem in the Lean ledger" (L1841-1843). End of document.
- 2.f25 The pruned alternating expansion: "the exact object is computable term by term, rigorously truncatable, and sparse" (L1835-1837). No further use in this document.
- 2.f26 The one-count discrepancy 26,367 against 26,366: "worth one line from whoever cares" (L1345-1346).

#### g. CONSTRUCTION ARGUMENTS

- 2.g23 Firing residue: "Inside a chain of gear q', consecutive kills sit at the two teeth {u, -u} alternately, so a kill at u is followed by a step of -2u = q'-s and a kill at -u by a step of +2u = s ... The spacing word's FIRST entry therefore fixes the orientation and hence a SINGLE firing residue" (L962-965). Complete.
- 2.g24 Once per period: "The new machine's period is q'*P_old, and P_old is invertible mod q', so each site recurs at q' distinct residues across the q' phase windows: every fuel site fires exactly once per new-machine period" (L983-986). Stops at "Alignment is a DENSITY factor, never a count factor" (L1005).
- 2.g25 Record from the old machine alone: "Because every site fires exactly once per new period (round 12), residues drop out of the record question entirely" (L1051-1052). The first two implementations were wrong (L1156-1164); the legal-run form is verified at six steps (L1213-1214).
- 2.g26 Alternation of nonzero letters: "a +2u step goes -u -> +u, so it is only legal FROM tooth -u; two +2u steps in a row would land on +3u, not a tooth" (L1162-1164). Complete.
- 2.g27 Literal ceiling: "the cap-6 theorem gives an unconditional ceiling excess <= span_max = 2q' + s <= 2.67 q'" (L1123-1125). Stops at "that theorem is stated for LITERAL chains. Padded runs are not capped by it (each padded link buys span >= q' at the cost of needing a gap >= q' in M, which exists whenever F(M) >= q', true at every step from 23->29 on)" (L1183-1186).
- 2.g28 Padding price: "a padded link buys span q' at the price of needing a gap of exactly q' in M (share ~ e^{-q'/lambda}), so as lambda grows padding becomes affordable" (L1228-1230). Stops at "nothing in hand bounds excess/q'" (L1233-1234).
- 2.g29 Padding lemma: "A legal killed run of k kills occupies k+1 CONSECUTIVE gaps of M ..., so its merged gap obeys G <= F_{k+1}(M) ... Those j+2 links are j+2 consecutive gaps of M summing to at least 2q' + j*L" (L1250-1254). Stops at "ends exactly at 37->41" (L1317-1318).
- 2.g30 One-padded-link span: "a run is [literal chain] --q'-- [literal chain], and the cap-6 theorem applies to each literal segment separately" (L1295-1297). Stops at "this bounds the SPAN, not the increment; the flanks are still two gaps of M, each up to F(M), so a ceiling on excess/q' still needs the Constructor's FS_max bound" (L1303-1305).
- 2.g31 Corridor exclusion of adjacent padded links: "Two adjacent padded links of sizes a q', b q' put three consecutive openings at r, r+a g, r+(a+b) g mod 35 with g = q' mod 35. For q' = 41, g = 6, and r, r+6, r+12 all in E has ZERO solutions" (L1379-1383). Stops at "Exactly 12 of the 24 invertible classes mod 35 forbid it - a 50/50 property of q' mod 35" (L1399-1400).
- 2.g32 AP lemma: "Gear 5 exposes only 3 of its 5 residues: every opening has k mod 5 in {0,2,3} (teeth at 1 and 4). Four terms of an arithmetic progression with common difference coprime to 5 occupy four DISTINCT residues mod 5. Three residues cannot hold four" (L1446-1449). Carried to "j = 2 is impossible for every q'" and "p = 3 all-adjacent is impossible" (L1463-1464). Stops at "p <= 2 does not follow from the AP lemma" (L1599).
- 2.g33 Completeness: "Gear q has two teeth, so it forbids at most 2n phases out of q; if 2n < q, some phase always survives. Constraints from distinct gears are independent by CRT" (L1534-1536). Stops at "The j=1 shape is GENUINELY FEASIBLE. No corridor at any modulus kills it" (L1546).
- 2.g34 Monotone F: "adding a gear only deletes openings, so gaps only grow - hence F(41) >= F(37) = 88; and F_2 >= F always. Therefore F_2(41) >= 88 > 86 = 2 x 43" (L1569-1571). Stops at "Feasible is not the same as occurring" (L1574).
- 2.g35 Count cap: "p itself is capped only by the arithmetic count bound p <= F/q' + alpha/3, which grows with F/q'. So span <= (4+p)q' + 2s ... => span <= F + O(q'), not O(q')" (L1603-1607). The argument stops at this line.
- 2.g36 Tooth relationships: "the three cases of the autocorrelation are exactly the three tooth-relationships" (L1648-1649): same tooth pattern, opposite teeth, generic. Complete.
- 2.g37 Endpoint against interior: "Endpoint exposure is a conjunction ('open at 0 AND at g'), so it splits into a product over q by CRT ... The interior condition is a DISJUNCTION per slot ('killed by SOME gear'), and disjunctions do not factorise" (L1714-1717). Round 18 stops at "it requires inclusion-exclusion over which gear kills which interior slot rather than a per-gear product" (L1719-1721). The Round-20 section continues: "The disjunction does not factorise, but its EXPANSION is built entirely from factorising pieces" (L1813-1814), and stops at "Depth needed grows roughly like g/4" (L1826) with the pruning remark (L1827-1837).
- 2.g38 Openings in AP: "gear q leaves q-2 residues, and an L-term AP with gcd(d,q)=1 occupies min(L,q) distinct residues, so L > q-2 forces a tooth" (L1697-1698). Complete.
- 2.g39 n-point exposure: "n points at offsets d_1..d_n are all exposed to gear q iff the phase avoids the 2n classes {t - d_i}. Two classes coincide iff d_i - d_j = 0 or +-2u" (L1737-1738). Complete.
- 2.g40 Adjacent-gap exclusion: "By the completeness lemma a 3-point shape can only be blocked by gears q <= 2n = 6, so only gear 5 can ever do it ... A phase that fails mod 5 fails outright; CRT cannot rescue it" (L1754-1763). Stops at "Scope: adjacent gaps only" (L1765).
- 2.g41 Padded lag: "Since 2u_q = 2*6^{-1} = 3^{-1} (mod q), the enhancement condition g = +-2u_q becomes 3g = +-1" (L1784-1785). Stops at "the endpoint arithmetic accounts for roughly a tenth of that erraticity" (L1801-1802).
- 2.g42 Self-pruning: "c_5(S) = 0 whenever the point set occupies 4 or more residues mod 5, so most subsets contribute exactly zero" (L1827-1829). Stops at the measured pruning shares (L1831-1832).
- 2.g43 Branch A count: "Constructor's count cap gives p <= (F + 5q'/6)/q' = 2.98, so p <= 2 (p = 3 is arithmetically impossible). With F_2(37) < 123 both links must be exactly q'" (L1366-1368). Stated for 37->41 only.

---

## Document 3: docs/proof-search/archive/lateral-full-r20-24.md, lines 1-1303 (whole file)

The file is "lateral workstream log (compacted)" (L1): a compaction of rounds 1-18 and the verbatim "Round 20" of Document 2 (L1-486), followed by new sections headed Round 20 to Round 24 (L488-1303). Numbering note in the file: "the verbatim log's headings run Round 1..18 then 'Round 20' (no heading labeled 19); commit history calls the last entry round 19" (L4-6); "the FIRST section actually headed 'Round 20'; the earlier r20 tags above are round 19's work" (L488-489).

### Document 3, stretch A: lines 1-486 (the compaction)

Most items restate Document 2. Each is listed with its Document 3 lines; "= 2.x" points to the matching item above; wording that differs from the verbatim log is noted.

#### a. OBJECTS

- 3.a1 Slot, opening, gap and frame: "Slot k = the pair (6k-1, 6k+1). Opening = surviving slot. A gap is a difference of slot indices. FRAME: all lateral gap numbers are SLOT units; member-space gap = 6 x slot gap; corpus halved-coordinate gap = 3 x slot gap" (L17-20).
- 3.a2 Machine M_y: "gears = primes 5..y; gear q kills via teeth at +-u'(q), u' = round(q/6), in centred coordinates; window K = (y^2-1)/6, V = 6K+1; open interior = slots with both members > y" (L21-23).
- 3.a3 Exposed set: "A_q = Z_q minus the two teeth, |A_q| = q-2. Gear 5 exposes {0,2,3} mod 5" (L24-25).
- 3.a4 B-slot, U(t), n2(t), T(y): "B-slot: both members gearful (hit on both sides). U(t) = #{self-block slots u'(q) <= t with partner member gearful} ... n2(t) = distinct both-composite slots <= t. T(y) = twin count" (L26-28).
- 3.a5 Gap spectrum: "F(M) = max gap of M; F_j(M) = max sum of j consecutive gaps; F2 = F_2; lambda = mean gap of M" (L29-30).
- 3.a6 Merge step and links: "a killed run is k consecutive old openings killed by gear q'. Literal link: spacing s = 2u or q'-s mod q' (opposite teeth), letters must alternate. Padded link: spacing = 0 mod q' (same tooth), size a multiple of q', costs a gap >= q' in M. Legal run: spacings in {0, +-2u} mod q', nonzero letters alternating, zeros insertable freely" (L31-35).
- 3.a7 Saturated run and side word: "twin-free run of slots each carrying a prime member (load = primes/length = 1). Side word: letter per slot = which member is prime (L/R); the machine mirror k -> -k reverses order and swaps L/R (revcomp)" (L36-39).
- 3.a8 X: "the counterfactual twin-free window (the flagship identity's binding case)" (L40-41).

#### b. EXACT LAWS (the 26 "Established results", L43-326)

- 3.b1 TWIN PIN (r1), L45-52. "Verified 60/60 twin pairs to 2000". = 2.b1. Adds: "Generalises: every gear pair's cross coincidences pin at semiprime slots qq'".
- 3.b2 SHARING LAW (r1), L54-59. "Confirmed pair-by-pair (15 twin pairs ...), totals +2.03 vs +1.91". = 2.b2, 2.b3.
- 3.b3 OVERCOUNT CENSUS IDENTITIES (r2), L61-68. "exact against window arrays". = 2.b5 to 2.b7.
- 3.b4 GAP-GRADED SPLIT LAW (r3), L70-81. "Verified against brute CRT for ALL 2850 prime pairs ..., zero failures; re-verified at scale". = 2.b9, 2.b10, 2.b12.
- 3.b5 MASTER SUPPLY FORMULA (r4), L83-92. "Verified with max |formula - census| = 0 over EVERY prefix t at y=101 and y=211". = 2.b13 to 2.b15.
- 3.b6 FLAGSHIP REALITY IDENTITY (r5), L94-98. "per-slot residual 0 at y=1009 and y=10007, 1.67e7 slots"; "Kernel-checkable bookkeeping". = 2.b16.
- 3.b7 DERIVATIVE-SCAN GEOMETRY (r5), L100-106. Measured. = 2.b17.
- 3.b8 LOAD-LENGTH FRONTIER (r6), L108-119. Measured. = 2.b18 to 2.b20. Wording: "Saturated runs of L <= 10 renewable at all depths tested (to member 5e7)".
- 3.b9 WORD LAWS (r7), L121-130. Parity theorem "proved"; strict-alternation cap "PROVED"; mirror statistics and duplicates measured. = 2.b21 to 2.b24.
- 3.b10 HORIZON THEOREM (r8), L132-149. "unconditional, 2 lines". = 2.b26 to 2.b30.
- 3.b11 PERSISTENCE LADDER (r7), L151-159. "persistence(1) is a THEOREM (via Brun)". = 2.b25.
- 3.b12 TOP-GAP STRUCTURE (r9), L161-173. Mirror pairing "exact at every machine"; the rest measured. = 2.b31 to 2.b35. Wording: "(e) First-flank alphabet of near-top gaps = {1,2,3,4,5} slots (first flank only - deeper parts grow with y, r11)".
- 3.b13 WORD-PINNING LAW (r10), L175-183. "206/206 across five machines"; "containment exact (0 fails), tightness 71-85%". = 2.b36, 2.b37, 2.b41.
- 3.b14 INTERIOR GRAMMAR / GRADED FRAME (r11), L185-196. = 2.b38, 2.b40, 2.b42.
- 3.b15 FIRING LAW (r12, "exact"), L198-206. "Zero violations over 13,062 sites". = 2.b43 to 2.b45.
- 3.b16 EXACT MERGE ALGORITHM + EXCESS LAW (r13), L208-225. "Verified EXACTLY at six steps: F = 18, 25, 34, 43, 58, 88". = 2.b46 to 2.b48, 2.b51.
- 3.b17 PADDING LEMMA (r14), L227-238. "spectrum form - exact where it applies; scope later superseded by the residue laws of r15-r17". = 2.b52 to 2.b55. Wording: "matches the mechanic's 26,366 within one period-wrap unit".
- 3.b18 CORRIDOR LAW FOR ADJACENT PADDING (r15), L240-247. = 2.b57, 2.b58.
- 3.b19 AP LEMMA + SHAPE LAW (r16, "scale-free"), L249-258. "verified for every prime to 4000". = 2.b59, 2.b60.
- 3.b20 COMPLETENESS LEMMA and GENERALISED AP LEMMA (r17), L260-273. = 2.b61 to 2.b63.
- 3.b21 EXPOSED-SET AUTOCORRELATION (r18), L275-285. "Verified gears 5..31, all lags, 0 mismatches". = 2.b64, 2.b65.
- 3.b22 OPENINGS AP THEOREM (r18), L287-292. "Verified on machines 13..29, zero violations". = 2.b67.
- 3.b23 N-POINT CLOSED FORM (r20 tag), L294-299. "16,500 checks over gears 5..43 and n = 1..5, 0 mismatches". = 2.b68. Wording: here "O = #{pairs with d_i - d_j = 0 or +-2u mod q}" (L295); the verbatim log's formula line has "+-2u mod q" (Document 2 L1740).
- 3.b24 ADJACENT-GAP EXCLUSION LAW (r20 tag, "a proof, not a statistic"), L301-311. = 2.b69.
- 3.b25 ENHANCED-LAG LAW (r20 tag), L313-317. = 2.b70.
- 3.b26 INTERIOR EXPANSION (r20 tag), L319-326. "Bonferroni truncation is rigorous"; "g=20: 97% of terms pruned at depth 5". = 2.b71.

#### c. UNEXPLAINED REGULARITIES (as restated in the compaction)

- 3.c1 "Near-miss observation, no mechanism claimed: the j=1 shape misses by exactly ONE at two consecutive steps (needs 86 vs F_3(31) = 85; needs 96 vs F_3(37) prefix 95)" (L271-273). = 2.c28.
- 3.c2 "ZERO sites for the other permitted word (21,10,21) - grammar allows two, arithmetic selection realises one" (L191-193). = 2.c24.
- 3.c3 "L0 = 32 survives adding gears through 23 ... Whether lim L0 = 32 over all gears is a Jacobsthal-type finite-check question" (L136-140). = 2.c14.
- 3.c4 "Top-stratum class counts stay FLAT (6-14) from y=13 to 29 while gap counts swing 20-106 (word overlap on shared skeletons)" (L179-181). = 2.c22.
- 3.c5 "non-twin decaying to ~50.8%" (L79). = 2.c2.
- 3.c6 "maxload(L) over twin-free runs is ABSOLUTE - identical across scales because record-holders are the same integer landmarks" (L108-110). = 2.c8.
- 3.c7 "Perfect dichotomy: where (1,1) is feasible the unequal shapes (1,2)/(2,1) are infeasible and vice versa" (L243-245). = 2.c30.
- 3.c8 Autocorrelation "accounts for ~1/4 of what was called noise" (L284-285). = 2.c36.
- 3.c9 Enhanced lag "accounts for roughly a tenth of the 330x padding-supply erraticity - the rest is the interior condition" (L316-317). = 2.c39.
- 3.c10 "word counts are non-growing (20-106, no trend) but words are machine-relative" (L436-437). = 2.c20.

#### d. OWNER'S WORDS

- 3.d1 Standing directives in the mandate: "Standing directives: build NEW objects out of RELATIONSHIPS between the machine's parts; treat 'arithmetically selected, no smooth law' as a target, not a verdict; untested is not dead (abandoned angles stay listed)" (L11-13). The document does not name the speaker here; Document 2 L1624-1626 attributes the first two to "the human's directive". Followed through in this file: results 21 to 26 are the objects built (L275-326); a list "Abandoned but NOT refuted (untested is not dead)" is kept (L380-421); every later round ends with "untested angles left open" (L604, L738, L896, L1127, L1274).

#### e. CLOSINGS

The twelve "Refuted angles (kept as refuted - do not retry without new input)" (L328):

- 3.e1 Umbrella nesting (M2) (L330-333). Class (ii). = 2.e1.
- 3.e2 "Closing the recursion by tooth-sharing COUNT (r1): exact conservation + the sharing law give net gain O(T(y)) per window vs needed ~K/log^2 ... Also: sharing does not move max stride (B-C = +0.02 +- 0.05; real machine z = -0.6)" (L334-338). Class (iv) for the count; class (i) for max stride. = 2.e3, 2.e4.
- 3.e3 "Phase-vector extremality (r2): ... the real vector is top 10-25% on waste metrics, never extremal beyond the degenerate 2-gear mirror space. No variational handle exists" (L339-341). Class (i). = 2.e7.
- 3.e4 "Matched-real-primes RICH/POOR design (r1): confound-dominated by the kill-density mismatch" (L342-344). Class (i). = 2.e5.
- 3.e5 "Drift recursion ... (r10): striking early matches, then 0/4 and 1/2 reachability at steps 19->23, 23->29" (L345-348). Class (i). = 2.e17.
- 3.e6 "A-priori stabilisation of the near-top word-SHAPE family (r11): ... cross-machine full-shape recurrence is ZERO at every machine" (L349-353). Class (i). = 2.e18.
- 3.e7 "'1 of 4 fuel sites fire / fuel and records decoupled' (r11, withdrawn r12): one-window artifact" (L354-356). Class (i). = 2.e21.
- 3.e8 "Fuel x alignment 'double rarity' multiplier ... One rarity, counted twice. No free multiplier exists" (L357-359). Class (ii). = 2.e22.
- 3.e9 "Literal-only asymptotic safety of lemma 2 (r13, withdrawn same day) ... literal-only matching stalls at 71 vs the true 88" (L360-365). Class (i). = 2.e24, 2.e26, 2.e27.
- 3.e10 "'The ceiling stands on structure' (r16 phrasing, corrected r17) ... span <= F + O(q'), not O(q'). p <= 2 is NOT provable from the AP lemma" (L366-370). Class (ii) and (i). = 2.e32, 2.e33.
- 3.e11 "Covering/capacity explanation of absent gaps (r18): residual interior demand has positive slack (8-16 spare kills) ... Do not look for a covering obstruction" (L371-374). Class (i). = 2.e35.
- 3.e12 "Smooth supply^2/gaps prediction of padding events (r15): padding switches on/off with q' mod 35; it predicted ~5 double-padded runs at 37->41 where the corridor forbids the adjacent shape outright" (L375-378). Class (ii). = 2.e30.

Closings stated inside the established results:

- 3.e13 "persistence(2) = disjunctive Polignac over gaps {4,6,8} with side structure, OPEN, strictly weaker than twin; persistence(L >= 3) = disjunctive HL at tuple size L" (L154-156). Class (iii). = 2.e11, 2.e12.
- 3.e14 "the grading prices Wall V, it does not evade it" (L195-196). Other: repo's own label "Wall V". = 2.e20.
- 3.e15 "The lemma's threshold DIES at 37->41 (F(37) >= 88 > 82 = 2q' and F_2(37) >= 90 > 82): a small-machine phenomenon, exactly dated" (L236-238). Class (i). = 2.e29.

#### f. LOOSE ENDS

The eleven "Abandoned but NOT refuted (untested is not dead)" (L380). None is picked up in rounds 20 to 24 of this file.

- 3.f1 "Joint-necessity census (r1) ... never censused against generic pairs" (L382-384).
- 3.f2 "Jacobsthal push (r8): does L0 = 32 survive gears <= 100; is lim L0 = 32?" (L385-386).
- 3.f3 "Medium-medium adjacency at word level (r9-r10) ... Converted from a period scan to grammar-level arithmetic but never run. If pinned classes can never be adjacent, alpha1 follows per machine" (L387-391).
- 3.f4 "Extreme-value grammar (r10): characterise a priori which words CAN be near-top" (L392-394).
- 3.f5 "Excess-share pricing vs fuel census (r12): is excess/q' ~ c log(N3)/q' or spectrum-driven? Needs machine 37/41 spectra" (L395-396).
- 3.f6 "Deficit >= 0, i.e. FS_max(w) <= F2 for every word (r13): all 13 observations positive ... empirical, unproved" (L397-400).
- 3.f7 "The 37->41 knife-edge (r15-r17): the only surviving double-padding shape needs F_3(37) >= 96 against a 9.7%-prefix value of 95 ... Pre-registered prediction: NO double-padded run at 37->41; BANKED PREDICTION: first double-padded run at 41->43 ... F(41) discriminator <= 100 (saturation) vs >= 103 (climbing); expectation CLIMB" (L401-407; again at L438).
- 3.f8 "Gear-7 AP extension (r16): does gear 7 (exposes 5 of 7) forbid SIX openings in q'-AP" (L408-409).
- 3.f9 "Cheapest surviving p-shape cost (r17)" (L410-413).
- 3.f10 "Persistence(L) empirics (r7): L = 13 witnessed only at the absolute landmark; its next Bertrand band unexplored; L = 14 language has 579 words (Mechanic's hunt sanctioned, 14 <= 32)" (L414-416).
- 3.f11 "Kernel/Lean handoffs proposed from this lane, status not tracked here: horizon theorem ...; per-slot identity P = t + T - B + U; AP lemma; adjacent-gap exclusion law" (L417-421).
- 3.f12 "Machine-independent alpha1: the word-grammar-uniformity half (result 13) is still open" (L435-437). Not picked up in rounds 20 to 24.

Open items of L423-434 that the later rounds do pick up: "NEXT CONSTRUCT: c_q(g1, g2) ... Apply the closed form to FS directly" (L425-429) is item 31 (L580-593); "The full gap correlation function (interior disjunction)" (L430-432) is items 28 and 34(b) (L509-529, L708-717); "Autocorrelation of the exposed set against the padded lag q' itself" (L433-434) is item 30(d) (L573-578).

#### g. CONSTRUCTION ARGUMENTS (as restated)

- 3.g1 Twin pin: "A twin pair (p, p+2) shares tooth value u', so its 4 within-pair double-kill CRT classes mod P = p(p+2) are pinned in closed form" (L45-47). Stops at refuted angle 2: "the two guaranteed wasted kills land on already-decided slots (self-block and semiprime)" (L336-337). = 2.g1.
- 3.g2 Conservation: "sharing moves WHERE, never HOW MANY" (L55). = 2.g2.
- 3.g3 Split depth: "g = 2 is the UNIQUE gap with b0 = 1: its split rep is x = u' <= K, in-window at every scale unconditionally ... all others are alignment-rated" (L76-81). = 2.g6.
- 3.g4 Onset: "under X, demand n2(t) = N(t) - P(t) has no supply before t=20 at any y >= 211" (L90-92). = 2.g8.
- 3.g5 Binding defect: "X <=> the identity binds with T = 0: THE BINDING DEFECT OF THE FLAGSHIP IDENTITY IS THE TWIN COUNT - reality deviates by exactly one unit per twin slot" (L95-98). = 2.g9.
- 3.g6 Strict alternation: "gear 5 alone caps strict LRLR... at 6 slots (L-first) / 5 (R-first)" (L128-129). = 2.g11.
- 3.g7 Horizon: "Gear pair (5,7) has B-classes {1, 34} mod 35; max cyclic gap 33; so ANY 33 consecutive slots contain a both-composite slot" (L132-134). Stops at "Whether lim L0 = 32 over all gears is a Jacobsthal-type finite-check question" (L139-140). = 2.g15.
- 3.g8 Persistence caveat: "if persistence fails anywhere, the gap to X widens and every bound gets EASIER - the caveat cannot hurt the programme" (L158-159).
- 3.g9 Mirror pairing: "slot 0 is a universal opening; maximal gaps come in proper mirror pairs" (L162-163). = 2.g18.
- 3.g10 Firing: "the spacing word's first entry fixes the orientation and hence a SINGLE firing residue ... Across the new machine's full period every fuel site fires EXACTLY ONCE" (L198-204). Stops at "alignment is a DENSITY factor, never a COUNT factor" (L205-206). = 2.g23, 2.g24.
- 3.g11 Record from the old machine: "F(M + q') = max over maximal LEGAL killed runs of o[i+k] - o[i-1], computed from the OLD machine alone" (L209-210). = 2.g25.
- 3.g12 Padding lemma: stops at "The lemma's threshold DIES at 37->41" (L236-238). = 2.g29.
- 3.g13 Corridor: "r, r+6, r+12 all in the 15-residue exposed set mod 35 has ZERO solutions - adjacent padding impossible by the (5,7) corridor alone, no spectrum input" (L245-247). Stops at "IMPOSSIBLE for exactly 12 of the 24 invertible classes" (L241-242). = 2.g31.
- 3.g14 AP lemma: "Openings have k mod 5 in {0,2,3}; four terms of an AP with difference coprime to 5 occupy four distinct residues; three residues cannot hold four" (L249-251). Stops at refuted angle 10: "p <= 2 is NOT provable from the AP lemma" (L369). = 2.g32.
- 3.g15 Completeness: "two teeth forbid <= 2n of q phases; CRT makes gears independent" (L261-262). Stops at "the 37->41 j=1 shape (offsets 0, 41, 55, 96) is GENUINELY FEASIBLE at every modulus" (L263-264). = 2.g33.
- 3.g16 Monotone F: "With F monotone in the machine, F_2(41) >= F(37) = 88 > 86 = 2*43: 41->43 IS THE FIRST STEP WITH NO OBSTRUCTION OF ANY KIND (feasible, not thereby occurring)" (L268-270). = 2.g34.
- 3.g17 Openings AP: "An AP of L openings has common difference divisible by every gear q < L + 2" (L287-288). = 2.g38.
- 3.g18 Exclusion law: "by the completeness lemma only gear 5 can block a 3-point shape. Scope: ADJACENT gaps only (at separation j >= 2 no exclusion follows)" (L305-307). = 2.g40.
- 3.g19 Enhanced lag: "Since 2u_q = 3^{-1} mod q: gear q is enhanced at lag g <=> q | 3g - 1 or q | 3g + 1" (L313-314). Stops at "accounts for roughly a tenth" (L316). = 2.g41.
- 3.g20 Interior expansion: "every term closed-form from the n-point construct ... depth needed grows ~ g/4 (Brun's problem in the machine's own language). The construct prunes its own expansion: c_5(S) = 0 whenever S occupies >= 4 residues mod 5" (L321-326). = 2.g37, 2.g42.

### Document 3, stretch B: lines 487-1303 (the sections headed Round 20 to Round 24)

This stretch was read after the outage, from L480 to L1303 (end of file). It holds the numbered results 27 to 45. Each round ends with a list of "refuted angles (added to the standing list)", a list of "untested angles left open" and reproduction pointers. Item numbers run on from stretch A.

Names used in this stretch without a definition in it: "(D)" (first at L491; Document 1's wording is at 1.a15), "Wall V" (L608, L687-688, L956), "R33" (L591), "R37" and "R41" (L801-802), "C14" (L628), "CEGAR" (L1179), "frame 2" and "frame-1" (L531, L612), "the word-level H" (L689, L747, L823), "R(1)" (L564).

#### a. OBJECTS

- 3.a9 Window-sum count: "W_j(g) = # cyclic j-windows of consecutive gaps summing to g" (L499-500); "prod_q c_q(g) = N2(g)" (L499).
- 3.a10 Renewal decomposition and kappa: "W1(g) = N2(g) * prod_{t=1..g-1}(1 - N3(0,t,g)/N2(g)) * kappa(g): closed-form endpoint arithmetic x closed-form interior-independent product x measured remainder kappa" (L510-512).
- 3.a11 Gear transform: "The DFT factorises over gears and is REAL and closed-form: hat_q(0) = q-2, hat_q(j) = -2cos(2 pi j u/q)" (L532-533).
- 3.a12 Pair-renewal quantities: "kappa2/(kappa1*kappa1)" for bulk pairs (L558); "QUALIFYING pairs (size >= 2u', residue 0/+-2u' mod q')" and "measured R(1)" (L563-564).
- 3.a13 Flank shape: "A word occurrence with flanks is a 4-point shape {0, gL, gL+s, s+T} (s = span, T = FS)", with "TWO free phases (machine phase r, flank split gL)" (L581-584).
- 3.a14 Pole phase and bracket: "126 deg = 90 + 36 = arg(omega/(1-omega)) = arg(omega - 1), omega = e(1/5): the POLE PHASE of the one-sided integer lattice at frequency 1/5"; "H_p(k) = [omega/(1-omega)] * B, B = the differenced histogram's transform" (L636-639).
- 3.a15 Depth-family transform and spiral: "sum over ALL depths of What_j(omega)"; "the depth family's phases close a polygon; the j<=25 spiral is measured" (L652-655).
- 3.a16 Operators of the eigenvalue test: "The machine's unitaries (slot shift, renewal operator)" (L669-670); "The Hermitian circulant's spectrum (closed form, product multiset)" with the "desymmetrized consecutive-spacing-ratio <r~>" (L672-673); "det C_M" (L683).
- 3.a17 Moment LP: "f(x) = # openings in [x, x+W); moments m1..m4 exact closed forms (Stirling coefficients x N1..N4 tables; no scan; machines 13..41 including beyond-scan 37/41). LP: max # empty windows consistent with moments of order <= K" (L696-699).
- 3.a18 Exact run certificate: "E(L) = # runs of L consecutive blocked slots = IE over window subsets with hereditary-zero pruning (masks only shrink -> zero subtrees skipped exactly)" (L708-710).
- 3.a19 Schmidt rank across a gear cut: "The right dimension is the SCHMIDT RANK across a gear bipartition G1|G2: CRT makes any function on Z_P a d1 x d2 matrix, rank 1 = a product, rank r = a sum of r products and no fewer" (L765-767); "Certified tensor-rank lower bound TR_low" (L794).
- 3.a20 Blocking function and its operator: "b = 1 - (x)e_q" (L771); "BS = (x)S_q - (x)(E_qS_q)" (L773); "v_n(k) = prod_{i<n} b(k+i), F = min{n : v_n = 0}, (BS)^n = diag(v_n) S^n" (L785-786); "the non-tensor obstruction B = I - (x)E_q" (L687).
- 3.a21 Merge-cut matrix: "Cutting off the top gear, V[r,k] = prod over i with (k+i) OPEN in the old machine of [r+i in T_q']" (L777-779).
- 3.a22 Path operator: "A = BS + (BS)^T is the adjacency matrix of the graph on Z_P with edge {k,k+1} iff k+1 is blocked" (L807-809).
- 3.a23 Corridor phase chain: "the per-slot hazard is EXACTLY h(r) = rho [r in E], rho = prod_{q not | m}(1 - 2/q)"; "the phase chain M = (I - B)^{-1}O with B = S D_{1-h}, O = S D_h"; "LAMBDA_j = rho w_j / (1 - (1-rho) w_j), w_j = e(j/e)" (L834-843).
- 3.a24 Nilpotent operator N: "N = BS acts by N e_k = b(k+1) e_{k+1}, so its directed graph is the disjoint union of the chains of consecutive blocked slots" (L939-941).
- 3.a25 Kernel flag: "ker N^n is a COORDINATE subspace (verified m11), so the kernel FLAG is a nested family of SUBSETS of Z_P" (L979-980).
- 3.a26 Potential certificate: "For h: Z_P -> R with (*) h(k) - h(k-1) >= 1 at every BLOCKED slot, F <= 1 + osc(h)" (L989-990); "a LEVEL-1 (per-gear) potential" and "sigma(y) = sum_(5<=q<=y) 1/q" (L1003-1004); "required arity r*(y)" (L1037).
- 3.a27 Run ladder and merge perturbation: "tr(A^2t) = sum_L m_t(L) r_L where m_t(L) counts closed 2t-walks on Z of RANGE L and r_L = rank(N^L)" (L1057-1058); "A_new = A_old + Delta with Delta the edges whose right endpoint is newly blocked by q'" (L1065-1066).
- 3.a28 Exposed-step law: "let q(n) be the EXPOSED-STEP LAW - the distribution of how many exposed phases mod m one gap crosses" (L1076-1077); models M0 to M4 (L1093-1102).
- 3.a29 Machine-free system and its LP: "Constructor's machine-free system MF_m is a max-plus closure = longest-path problem, and its natural LP (potentials p with p_u >= R_u, p_u >= w_e + p_dst)" (L1169-1171).
- 3.a30 Covering CSP and its hierarchy: "F(M) = 1 + max coverable L is a covering CSP over one free offset per gear (Mechanic's cov_sat frame, no period, no scan)" (L1185-1187); "LEVEL 1 (fractional cover)" (L1189); "LEVEL 2 (pairwise moment LP over offset literals, matrix 1 + sum_q q, conditional covering with slack objective V(L))" and "L* = min{L : V(L) > 0}" (L1192-1194).
- 3.a31 Weighted sup-norm envelope: "For weighted sup-norms ||x||_w = max |x_k|/w_k ... writing w = 2^h: envelope constant C = 2^osc(h), rate lam = 2^{-min step}" (L1226-1229).

#### b. EXACT LAWS

Round 20 (items 27 to 31).

- 3.b27 DEPTH-SUM IDENTITY (item 27): "sum_{j>=1} W_j(g) = prod_q c_q(g) = N2(g)"; status "proved, one line; verified integer-exact machines 11-29, g = 1..64, zero mismatches; 214.7M openings at machine 29" (L497-499). "Corollary: W_j(g) <= prod_q c_q(g) for EVERY depth j - a depth-uniform closed-form upper bound on every window-sum count, no period scan, arbitrarily large machines" (L502-504).
- 3.b28 kappa at small g (28a): "kappa(1) = kappa(2) = 1 trivially; kappa(4) = 1 EXACTLY at machines 13-29 (integer-exact vs full inclusion-exclusion) while kappa(3) < 1" (L513-514). Measured exact, machines 13-29.
- 3.b29 kappa decay (28b): "kappa decays smoothly and log-CONVEXLY (accelerating tail); fitted slope stabilises ~ -0.16/slot at machines 23/29/31 (-0.164, -0.169, -0.156). With the 2-parameter kappa law the model explains 94.9-98.7% of the log-variance of the full histogram at machines 19-31" (L518-521). Measured fit.
- 3.b30 Wiggle test (28c): "dividing out N2 alone removes only 11-30% of the post-trend residual at machines 19-31 - barely more than r18's c5*c7 (24-28%) ... the remaining wiggle is INTERIOR arithmetic, and the full closed form (with 3-point interior products) captures it: see 29(d)" (L522-526). Measured. Item 29 as written has sub-items (a) to (c) only (L532-551).
- 3.b31 Gear DFT (29a): "global spectrum verified against FFT at machine 17 over all 85085 frequencies (dev 4e-11)" (L533-534). Heading status: "all exact" (L531).
- 3.b32 T3 LAW (29b): "3u = (q+1)/2 mod q for every prime q >= 5 (one line from 6u = 1; asserted to q = 100000): the tripled teeth are ADJACENT residues at the antipode, hat_q(3) = -2cos(pi/q) -> -2" (L535-537).
- 3.b33 GOLDEN SPECTRAL GAP (29c): "hat_5(2) = phi exactly; for every machine containing gear 5, max non-DC |hat|/DC = phi/3 = 0.539345, attained by gear 5's +-2 mode alone (full character enumeration, machines 13/17)" (L540-542).
- 3.b34 Spectral lines of the gap histogram (29c): "The gap histogram's dominant oscillatory line at machines 29/31 is this golden line (freq 2/5, power 0.169/0.112, largest by 2-4x) - and subtracting the FULL closed form removes 99.6%+ of its power (0.1687 -> 0.0006; 0.1116 -> 0.0004); other gear lines drop 36-94% at machine 31. Machine 23 is noisier (33 points) and only partially collapses" (L544-549). Measured.
- 3.b35 Exclusion law at machine 31 (30a): "ZERO counts in the 6 forbidden mod-5 classes (was verified to 29)" on "machine 31 = 6.2e9 adjacent pairs" (L555-557). Measured, zero exceptions.
- 3.b36 Bulk pairs (30b): "kappa2/(kappa1*kappa1) has count-weighted mean 0.99 at machines 29 and 31 ... but per-cell log-sd ~ 1.0-1.4 and machine-drifting median (2.1 -> 0.57): the naive factorisation is NOT a per-cell law" (L558-562). Measured.
- 3.b37 Qualifying pairs (30c): "measured R(1) sits x2.4-x6 BELOW the closed-form + factorising-renewal prediction (meas/pred 0.167, 0.302-0.309, 0.377-0.418 at machines 23, 29, 31) - and upgrading to the FULL 4-point interior predictor does not close it" (L563-567). Measured.
- 3.b38 Padded lag (30d): "the full closed-form predictor brings the padding-supply erraticity down to kappa(q') in [0.007, 0.107] across steps 19->23, 23->29, 29->31, 31->37 - a 15x residual spread where round 19's endpoint-only sigma explained ~1/10 of 330x" (L573-576). Measured.
- 3.b39 FLANK-SUM CORRIDOR LAW (item 31): "0 of the 1225 (s, T) mod-35 classes are blocked - EVERY flank-sum value above the (D) requirement is corridor-feasible for every span; checked against all 47 census word-steps: no (D)-critical interval contains a blocked T. BUT 51.6% of individual (gL, s, gR) mod-35 triples ARE blocked" (L584-588). Exact enumeration mod 35 (research/fs_corridor.py).

Round 21 (items 32 to 34).

- 3.b40 POLE-PHASE LAW (item 32): "Abel summation (exact identity): H_p(k) = [omega/(1-omega)] * B ...; pole phase = 90 + 180k/p deg for every gear p, frequency k" (L638-640).
- 3.b41 Measured bracket phase: "arg B(5,1) = +3.63, +3.65, +1.82, +0.33, +0.35, +0.06, -0.23, -0.34 at machines 11..37 - crossing 0 near m29-31; from m19 on, 100.00% of the freq-1 deviation energy lies in the 126-direction" (L641-644). Measured. Item 38 gives "measured arg B(5,1) = +4.70, +3.78, +1.81, +0.33, +0.35 at m11-23" (L866-867); the two lists differ at machines 11, 13 and 17.
- 3.b42 Two confirmations: "(i) freq 2's pole phase is -18 deg (mod 180) and the measured arg H_5(2) converges to it monotonically (-31.7 -> -5.7 over 8 machines) - a new measured regularity predicted by the frame; (ii) gear 7's bracket is NOT real (drifts -3 -> +17 deg): no pin, exactly Mechanic's observed mod-7 drift" (L644-648). Measured.
- 3.b43 Equivalent exact forms: "golden constraint phi^2(N0+N1) = (N2+N4) + 2 phi N3 on the residue-class counts; antisymmetry of the freq-1 deviation under v -> 1-v (mod 5) (swaps 0<->1, 2<->4, fixes 3)" (L648-651).
- 3.b44 Anchor: "(proved + integer-asserted 13-23): sum over ALL depths of What_j(omega) = (2-phi) prod_{q!=5}(q-2)^2 - N, REAL" (L651-653); "W_2's arm climbs toward the pole phase with machine size: 66.5 -> 87.7 -> 113.2 at 17/19/23" (L655-656), measured.
- 3.b45 Closed-form predictor of the phase: "the closed-form predictor N2 * prod(1-N3/N2) reproduces the measured phase to +-1.5 deg at 11-31 (gear 7 to +-2.5 incl. its drift) ... Pushed beyond all data (machines 37..499, pure closed form), the model phase does NOT pin: it crosses 126 at ~m31-47 and drifts (124.6 at y=97, 117.6 at y=499)" (L657-661). Model against measurement at machines 11-31; closed form only beyond.
- 3.b46 Clocks (33 i): "The machine's unitaries (slot shift, renewal operator) are exact CLOCKS: single-cycle permutations, eigenphases = all roots of unity, spacing = delta(s-1), r = 1 - the rigid extreme, proved" (L669-672).
- 3.b47 Circulant spacing statistics (33 ii): "<r~> = 0.3964, 0.3867, 0.3963, 0.3945, 0.3871, 0.3865, 0.3862 at machines 11..31 (130,636,800 exact levels at 31) vs Poisson 0.38629 / GOE 0.5359 / GUE 0.6027: POISSON TO FOUR FIGURES ... KS to Poisson 0.43 -> 0.0022 (m29); repulsion probe P(s<0.1) = 0.094 ~ Poisson's 0.0952 vs GOE's 0.0078 - no repulsion" (L673-678). Measured on exact closed-form spectra.
- 3.b48 Degeneracy law and determinant: "EXACT degeneracy law: full-spectrum tie count = P - prod (q+1)/2 at machines 11/13/17 EXACTLY (313/4501/80549) - the mirror symmetry accounts for every degeneracy, zero accidental collisions"; "Bonus exact: det C_M = prod(q-2) = open count" (L678-683).
- 3.b49 Moment LP (34a): "NEVER BITES - max p0 at K=4 is 67.6 (m13, W=F) growing to 4.3e10 (m41); at the (D) thresholds W = F_old + q' + 1: 112 (13->17) growing to 1.6e10 (37->41). Pair level (K=2, the true PSD content of Wiener-Khinchin) is 5-30x weaker still" (L699-703). Computed from closed-form moments, machines 13..41.
- 3.b50 Exact run certificate (34b): "E(F) = 0 and E(F-1) > 0 recovered EXACTLY (integers) at machines 13/17/19/23: F = 11/18/25/34 derived from position laws alone, NO period scan, with only 397 / 5,345 / 46,349 / 578,890 nonzero subsets (vs 2^F up to 1.7e10) ... Bonferroni truncations certify NOTHING short of full depth: first certifying depth k* = 8, 10, 12, 14 = max nonzero depth + 1 at all four machines (partial sums still 4 / 16 / 48 / 1154 at the deepest even truncation)" (L710-717).

Round 22 (items 35 to 38).

- 3.b51 Depth 1 (35a): "DEPTH 1 IS BOUNDED - A THEOREM ... SCHMIDT RANK OF B IS EXACTLY 2 AT EVERY CUT, EVERY MACHINE (exposure is rank 1); same for BS = (x)S_q - (x)(E_qS_q). Asserted over ALL bipartitions at machines 11/13/17" (L771-774).
- 3.b52 Merge cut (35b): "THE MERGE CUT IS LINEAR - A SECOND THEOREM ... rank_n = [n < F_old] + #singleton classes + #literal pairs <= 2n+1; measured == predicted at EVERY row, machines 11-23, n <= min(14,q')" (L777-782).
- 3.b53 Window depth (35c): "IE gives rank_n <= min(2^n, d1, d2). Measured exactly (mod-p ranks at two primes, agreeing): at the FIXED corridor cut {5,7} (d1 = 35 always) the peak is 15, 26, 33, 35 at m13/17/19/23 - it SATURATES. At EVERY fixed cut the peak rises m19 -> m23, and five cuts go FULL (peak = d1): {5,7} 33->35, {5,11} 48->55, {7,11} 69->77, {11,13} 126->143, {11,17} 140->187; others {13,17} 138->220, {13,19} 119->244, {17,19} 109->286, {5,7,11} 119->201; every SINGLE-GEAR cut is already FULL from m17 on ... Certified tensor-rank lower bound TR_low = 6, 17, 54, 161, 326 at m11/13/17/19/23" (L786-795); "(BS)^n has spectrum {0} at every depth" (L799).
- 3.b54 PATH-DECOMPOSITION THEOREM (item 36): "A is the disjoint union over the machine's GAPS of PATH graphs - a gap of g slots contributes P_g. Hence exactly spec(A) = union over g, with multiplicity W_1(g), of {2cos(pi j/(g+1))}. Verified: dense eigvalsh at m11 agrees to 1.3e-15; path bookkeeping (#paths = #openings, sum of lengths = P, longest = F) asserted at m13/17/19/23" (L809-814).
- 3.b55 Corollaries of the path theorem: "(i) #distinct eigenvalues = |Farey(F+1)| - 2 = sum_{b<=F+1} phi(b) = O(F^2) - 21/45/119/211/383/603/1085/2455 at m11..37 ...; (ii) ... spacings obey HALL's law with a HARD GAP: measured s_min/s_mean = 0.476, 0.386, 0.340, 0.333, 0.328, 0.321 descending to 3/pi^2 = 0.30396, P(s < 0.1 mean) = 0 exactly, and <r~> = 0.703 - ABOVE GUE's 0.6027; (iii) any diag(w) S^t + h.c. has max degree 2, so every such operator is a union of paths and cycles; (iv) the growing-rank operators are nilpotent; (v) the word-level H is triangular with an INTEGER diagonal" (L814-823); ordering "clock 1.000 > Farey-Chebyshev 0.703 > GUE 0.603 > GOE 0.536 > Poisson 0.386" (L827-828).
- 3.b56 Corridor resonance closed form (item 37): "Exact input (CRT, no fit): openings are exactly equidistributed over the exposed phase set E mod m ... One modelling step (slot independence) makes the phase chain M = (I - B)^{-1}O ... lambda^m = prod_s [lambda(1-h(s)) + h(s)] = lambda^{m-e} [(1-rho) lambda + rho]^e, e = |E| = prod_{q|m}(q-2) ... THE SPECTRUM IS A MOEBIUS IMAGE OF THE e-TH ROOTS OF UNITY, hence lies on ONE CIRCLE |z - (1-rho)/(2-rho)| = 1/(2-rho) through 1" (L833-845). Exact input, closed form under the independence step.
- 3.b57 Measured against closed form (item 37): "|l2| 0.9849/0.9634/0.9396/0.9125/0.8859 vs 0.9773/0.9487/0.9205/0.8900/0.8614, arg +29.27/+34.39/+38.67/+42.77/+46.31 vs +29.07/+33.88/+37.80/+41.48/+44.59 - within 0.008-0.025 in modulus and 0.20-1.71 deg ... mod 385 (e = 135) matches arg to 0.001 deg. Circle residual over ALL eigenvalues <= 0.15 R (mod 35), <= 0.10 R (mod 385)" (L848-854), machines 11-23. Closed-form values with no scan: "m29/31/37/41 mod 35 give |l2| 0.8366/0.8118/0.7900/0.7696, arg +47.09/+49.44/+51.40/+53.17, periods 7.65/7.28/7.00/6.77 lags - the resonance period SHORTENS with the machine" (L859-862).
- 3.b58 Bracket phase in the renewal model (item 38): "in the model arg B(5,1) spans 90 deg over a, and at the machines' own a values it sits at +11.0 -> +14.2 ... and arg B(7,1) sits at a nearly flat -19.5 -> -15.0", against measured "arg B(7,1) climbs -2.41 -> +14.31" (L866-874).

Round 23 (items 39 to 42).

- 3.b59 JORDAN = GAP HISTOGRAM (item 39, "A THEOREM PLUS A NEGATIVE", L937): "N is PERMUTATION-similar (hence unitarily equivalent) to (+)_g J_g^{(+) W_1(g)} - one nilpotent Jordan block per GAP. Equivalently rank(N^n) = sum_g W_1(g)(g-n)_+ (the histogram TAIL SUM) and #blocks of size exactly L = W_1(L), largest block = F. Verified as EXACT INTEGERS at m11/13/17/19, and the permutation is built explicitly at m11/13 with the permuted matrix asserted EQUAL to the block sum entry by entry" (L943-950).
- 3.b60 The negative: "EVERY UNITARY INVARIANT OF N IS A FUNCTION OF THE GAP HISTOGRAM ALONE - singular values, all Schatten norms, Jordan type, kernel-filtration dimensions, numerical range, resolvent norms, pseudospectra" (L951-954).
- 3.b61 Norm cliff (39 i): "N^n = diag(v_n)S^n is a PARTIAL ISOMETRY, singular values 0/1, so ||N^n||_op = 1 for n < F and 0 for n >= F ... any envelope ||N^n|| <= C lam^n (lam < 1) forces C >= lam^(1-F)" (L961-964).
- 3.b62 Numerical radius (39 ii): "w(N) = cos(pi/(F+1)) EXACTLY and the numerical RANGE is that disk (direction-independence verified to 6.7e-16 at m11), so F = pi/arccos(w) - 1 ... Checked two-sidedly at m11-19 with no eigensolver (path Perron weight as an exact Schur test, theta = 2cos(pi/(F+1)) to 1e-9)" (L966-971).
- 3.b63 Pseudospectrum (39 iii): "Spectrum {0}, but ||(zI-N)^-1|| = |z|^(-F)(1+O(|z|)) and r_eps = eps^(1/F)(1+o(1)); recovered exponent 25.782 -> 25.107 -> 25.005 at m19 for eps = 1e-6/1e-12/1e-24, monotone from above. With z = e^(-1/t) this is MASLOV DEQUANTISATION: t log||(zI-N)^-1|| -> F" (L972-976).
- 3.b64 Potential bound and tightness (item 40): "F <= 1 + osc(h), and it is TIGHT (h = distance back to the previous opening gives osc = F-1 exactly, asserted m11-19)" (L990-992).
- 3.b65 T1: "(one line, proved): a potential depending only on k mod m for a PROPER divisor m of P is infeasible - every class mod m contains a blocked slot (asserted m = 35, 385 at m11-19)" (L997-999).
- 3.b66 T2: "(MERTENS NO-GO, proved, exact rationals): a LEVEL-1 (per-gear) potential exists only if sigma(y) = sum_(5<=q<=y) 1/q < 1/2 ... sigma(11) = 167/385 = 0.4338 but sigma(13) = 2556/5005 = 0.5107, and sigma DIVERGES: ARITY-1 CERTIFICATES DIE AT MACHINE 13 AND NEVER RETURN" (L1003-1008).
- 3.b67 Measured ladder (LP, "every FEASIBLE verdict re-checked by rebuilding h and testing (*) at every blocked slot over the full period", L1009-1011): "y=11 F=7 : arity1 23.902 (3.41x), arity2 7.753 (1.11x), arity3 7.000; y=13 F=11: arity1 INFEASIBLE, arity2 17.980 (1.63x), arity3 11.000, arity4 (full) 11.000; y=17 F=18: arity1 INFEASIBLE, arity2 37.102 (2.06x); y=19 F=25: arity1 INFEASIBLE (1,237,940 rows, 110 s), arity2 FEASIBLE (... bound <= 195.5, not the optimum ...)" (L1012-1019).
- 3.b68 Threshold law, status "conjectured, derivation and its gap stated" (L1031): "LEVEL r DIES AT sigma(y) >= r/2, fitting every measured cell, with doubly exponential thresholds: level 1 at y=13, level 2 at y=109, level 3 at y=2741, level 4 at y=483281. So required arity r*(y) ~ 2 sigma(y) ~ 2 log log y ... it fits 8 of 8 measured cells" (L1034-1041).
- 3.b69 Moments reduce to the run ladder (41a): "tr(A^2t) = sum_L m_t(L) r_L ... Verified t = 1..6 at m11 (500, 1044, 2600, 7140, 20660, 61584, exact)" (L1057-1061).
- 3.b70 Weyl on the merge step (41b): "MEASURED: the longest run of consecutive newly-blocked slots is 1 at every step 11->13, 13->17, 17->19, 19->23, so lambda_max(Delta) = 1 exactly and the Weyl bound is 2.848, 2.932, 2.973, 2.985 - above 2 at every step, hence vacuous" (L1066-1070).
- 3.b71 Step-law identity (item 42): "lambda_2 = q-hat(1/e) = sum_n q(n) e(n/e) TO 1e-5, measured against the exact full-period chain: modulus residual 0.000000, 0.000011, 0.000032, 0.000065 and argument residual 0.000, 0.005, 0.009, 0.012 deg at m11/13/17/19 (mod 35); 0 to six decimals at mod 385. In the exposed-step coordinate a phase-blind chain is an exact CIRCULANT on Z_e, so its eigenvalues are exactly q-hat(j/e)" (L1079-1085).
- 3.b72 Models M0 to M4: "under independence the step law is GEOMETRIC(rho) and sum rho(1-rho)^(n-1) w^n = mu(w) - my Moebius form is exactly q-hat with q geometric" (L1087-1089); "Deficits (mod 35, m11..19): M0 +0.0076/+0.0146/+0.0192/+0.0225, M1 +0.0116/+0.0228/+0.0307/+0.0375, M2 +0.0140/+0.0287/+0.0394/+0.0487, M3 (exact gap law, phase-blind) +0.0176/+0.0169/+0.0175/+0.0185, M4 (exact STEP law, phase-blind) +0.0000/+0.0000/+0.0000/+0.0001" (L1099-1102). Measured.
- 3.b73 Step law in closed form: "its mean is EXACTLY 1/rho at every machine (CRT identity ...); and its first term is exact closed form, q(1) = avg over r in E of prod_(q not | m) c_q(d(r))/(q-2) with d(r) the slot distance to the next exposed phase - verified to 2.2e-16 at m11/13/17/19 (7/9, 0.6363636364, 0.5515151515, 0.4866310160). Shape: q(n)/geometric(n) is SUPPRESSED at n=1 (0.951, 0.919, 0.903, 0.890) and ENHANCED at n=2 (1.494, 1.378, 1.299, 1.247), then decays" (L1103-1110).

Round 24 (items 43 to 45).

- 3.b74 LP of the machine-free system (item 43, "A THEOREM", L1169): "its natural LP ... has optimum EXACTLY the closure value ... Verified 12/12 (both m at 5 steps, m=3 at 29->31 and 31->37): LP = closure to 0.00e0. COROLLARY: every relaxation sandwiched between the LP and the truth - every Lasserre level, every SDP - returns exactly the closure value ... Its 125-vs-74 gap at 29->31 is 100% EDGE SET (support), 0% relaxation gap" (L1170-1179).
- 3.b75 Level 1 of the covering hierarchy (44a): "LEVEL 1 (fractional cover) dies exactly at sigma(y) >= 1/2 - T2's Mertens threshold reappears on the covering side (uniform p_q covers everything as soon as 2 sigma >= 1). Machine 11 only; P2 confirmed" (L1189-1191).
- 3.b76 Level 2 exact (44b): "IS EXACT AT MACHINES 11, 13, 17: L* = min{L : V(L) > 0} = F exactly (7, 11, 18) ... Exact rational dual certificates (weak duality, integer-checked, clean process): 479/1152, 1041/2081, 1673/19767" (L1193-1198).
- 3.b77 Break at machine 19 (44c): "L*(19) = 27 vs F = 25, exact dual 2927/270613 at L = 27; V(25) = V(26) = 0. The PSD constraint does NOT repair it: at the truly-impossible L = 26 the cutting-plane loop CONVERGES to a PSD moment matrix with V = 0 (min eig -1.2e-14, 39 cuts) - the full level-2 SDP is FEASIBLE at an impossible length (numerical, flagged) - and at L = 25 it stalls (187 cuts, V = 0 throughout, eigenvalue not improving)" (L1199-1205).
- 3.b78 Vacuity growth (44d): "L*/F = 1.000, 1.000, 1.000, 1.080, 1.647, >= 1.721 (m23: L* = 56 vs 34, V(55) = 0, exact dual 3427/746861 at L = 56 ...; m29: V = 0 at every tested L <= 73, 5400 s cap, so L* >= 74) ... The exactness margin V(F) collapses first: 5/6, 1, 0.169, 0" (L1209-1216).
- 3.b79 Norm-cliff reduction (item 45, "part F, exact integers m11-17", L1226): "||N||_w = max over blocked k of w_{k-1}/w_k ... So 1 + log C / log(1/lam) = 1 + osc(h)/(min step) - IDENTICALLY the round-23 potential bound; verified exact (= F at every machine, tight h)" (L1227-1231).
- 3.b80 Pre-registered predictions "SCORED 5-2-1" (L1243): "P1 LP(MF) = closure: CONFIRMED 12/12"; "P2 LP1 dies at sigma >= 1/2 from m13: CONFIRMED"; "P3 SA2 finite at every machine 11..23: CONFIRMED (56 at m23); UNRESOLVED at 29"; "P4 SDP2 strictly improves SA2 somewhere: REFUTED everywhere tested"; "P5 SA2 at m13 within 2x of truth: CONFIRMED (exact, 1.00x)"; "P6 SA2 exactness breaks at or below m37: CONFIRMED, at m19"; "P7 PSD recovers >= 1 unit at the break: REFUTED"; "P8 soundness L* >= F always: CONFIRMED (asserted V(F-1) = 0 anchor at every machine; no soundness failure anywhere)" (L1246-1257).

#### c. UNEXPLAINED REGULARITIES

- 3.c11 "kappa(4) = 1 EXACTLY at machines 13-29 ... while kappa(3) < 1 - and the per-gear multiplicativity behind it is FALSE for q >= 7, so the exactness is a cross-gear cancellation (mirror symmetry suspected; open micro-question, kernel-checkable per machine)" (L513-517). Still listed open at L1293.
- 3.c12 kappa's "fitted slope stabilises ~ -0.16/slot at machines 23/29/31 (-0.164, -0.169, -0.156)" and decays "log-CONVEXLY" (L518-520). No mechanism given.
- 3.c13 "kappa2/(kappa1*kappa1) has count-weighted mean 0.99 at machines 29 and 31 - ON AVERAGE the irreducible correction factorises", while per cell it does not (L558-562). No mechanism given for the average.
- 3.c14 Qualifying pairs: "measured R(1) sits x2.4-x6 BELOW the closed-form + factorising-renewal prediction ... The residual factor shrinks monotonically toward 1 with machine size (3 points - watch, don't extrapolate)" (L563-569).
- 3.c15 "The 23->29 supply (6) sits BELOW its own machine's kappa trend; padding is renewal-suppressed beyond even the interior closed form" (L576-578), with "a 15x residual spread" left after the full closed form (L575).
- 3.c16 Gear 5's bracket is real and gear 7's is not: "arg B(5,1) = ... +0.33, +0.35, +0.06, -0.23, -0.34"; "from m19 on, 100.00% of the freq-1 deviation energy lies in the 126-direction"; "gear 7's bracket is NOT real (drifts -3 -> +17 deg)" (L641-648). "reproduced by closed form, not conceptually derived" (L739-740). After item 38: "the round-21 question narrows from 'why gear 5' to 'why does the interior correlation cancel the endpoint phase at p = 5 and not at p = 7'" (L880-882).
- 3.c17 "Amplitude near-law recorded: |H_5(1)|/H0 * mean_gap = 1.010..1.037 (+-1%, no trend) - unexplained" (L664-665); restated as "constant 1.015 +- 1%" (L741).
- 3.c18 "the j<=25 spiral is measured (irregular; W_2's arm climbs toward the pole phase with machine size: 66.5 -> 87.7 -> 113.2 at 17/19/23)" (L654-656). No mechanism given.
- 3.c19 "desym near-collisions at 1e-12: 6 at m29, 613 at m31, fraction <= 5e-6, unresolved" (L681-682); "algebraic cosine-product coincidences - finite, checkable" (L742-743).
- 3.c20 Run certificate sizes: "only 397 / 5,345 / 46,349 / 578,890 nonzero subsets (vs 2^F up to 1.7e10) - the feasible-pattern set is tiny"; "first certifying depth k* = 8, 10, 12, 14 = max nonzero depth + 1 at all four machines" (L712-716). No mechanism given for the counts or the depths.
- 3.c21 "THE SECTOR FILLS WHATEVER DIMENSION THE CUT PROVIDES" (L795); "Peaks reach 35/35 at {5,7} but 326/391 at {17,23}; the deficit's law is unknown" (L898-899).
- 3.c22 "The rank profile's PEAK DEPTH (6, 8, 10, 11 at {5,7} for m13/17/19/23) against F (11, 18, 25, 34) - the peak sits near 0.4F and drifting" (L900-902).
- 3.c23 Corridor residual: "it is positive at every machine (the real chain keeps MORE memory than independence) with decelerating increments 70,46,33,20 e-4" (L855-857). Round 23 restates the deficit as "ENTIRELY THE NON-GEOMETRICITY OF THE STEP LAW" (L1089-1090); see 3.c29 for what is left.
- 3.c24 "the same one-parameter model settles the mean-hazard quantity (lambda_2, to 1-2%) and is refuted by the fine phase quantity (arg B) - the two observables separate cleanly" (L878-880).
- 3.c25 Quality of a fixed-arity bound decays while it stays feasible: "the arity-2 bound is 1.11x, 1.63x, 2.06x the truth at m11/13/17" (L1028-1029); "the now-familiar law from a THIRD family: L*/F = 1.000, 1.000, 1.000, 1.080, 1.647, >= 1.721" (L1209-1210). No rate is derived.
- 3.c26 Threshold law "LEVEL r DIES AT sigma(y) >= r/2 ... fits 8 of 8 measured cells" (L1034-1041), with "the sign condition is the gap, named not hidden" (L1033-1034).
- 3.c27 "TWO UNRELATED CERTIFICATE FRAMES, THE SAME ARITY LAW r* proportional to sum_(q<=y) 1/q" (L1051-1052). The document names the source as "the divergence of sum 1/q" (L1053); the level-r derivation has the gap of 3.c26.
- 3.c28 "the longest run of consecutive newly-blocked slots is 1 at every step 11->13, 13->17, 17->19, 19->23" (L1066-1068). No mechanism given.
- 3.c29 Step-law shape: "q(n)/geometric(n) is SUPPRESSED at n=1 (0.951, 0.919, 0.903, 0.890) and ENHANCED at n=2 (1.494, 1.378, 1.299, 1.247), then decays" (L1109-1110). Only the mean and q(1) are given in closed form (L1103-1108). The phase-dependence residual "(1e-5, growing 0 -> 6.5e-5 over m11..19)" (L1141-1142) has no law.
- 3.c30 "The exactness margin V(F) = 5/6, 1, 54752/323401(num): closed form? Its collapse between 17 and 19 is the break's shadow and nothing in this round explains its VALUES" (L1283-1285).

#### d. OWNER'S WORDS

No sentence of the human is quoted verbatim in this stretch. Two items are attributed to the human by the document; the round briefs are quoted without a named author.

- 3.d2 Attributed to the human: "the human's COMPLEX-NUMBER frame (DFT of corridor, gap spectra, joint gap-pair distribution) re-entered with the round-19 objects" (L491-493); item 29 is headed "THE MACHINE IN FREQUENCY SPACE (human directive frame 2; all exact)" (L531). Followed through. What happened: the gear DFT is closed-form and real (L532-534); the T3 law (L535-539); the golden spectral gap, with the histogram's dominant line at frequency 2/5 removed to "99.6%+" by the closed form (L540-549); the document writes "'No smooth law, only the histogram' is now: histogram = closed-form arithmetic x smooth renewal, with named spectral lines" (L549-550). The joint gap-pair distribution is item 30 (L553-578). In round 21 the "+126 deg" phase is given as a pole phase (item 32, L635-665).
- 3.d3 Attributed to the human: "(b) the eigenphase statistics test vs GUE/Poisson (the human's Riemann-bridge hunch)" (L629-630). Followed through. What happened: item 33, "The Riemann-bridge test, run exactly" (L668-669): "POISSON TO FOUR FIGURES, trend toward Poisson, away from GUE" (L676-677); "VERDICT: clock and Poisson bracket GUE from both sides; neither approaches it ... The bridge fails at tensor operators; only the non-tensor sector (nilpotent BS, H's non-triangular part) could carry it" (L683-690). Round 22 item 36: "GUE is now bracketed THREE times and hit zero ... The Riemann bridge is closed at finite machines, with a reason rather than a statistic" (L826-829).
- 3.d4 Round-20 brief, author not named: "Brief: c_q(g1,g2) applied to (D)/flank sums + the padded lag" (L491). Followed: flank sums in item 31 (L580-593); padded lag in item 30(d) (L573-578).
- 3.d5 Round-21 brief, author not named: "(a) the C14 +126 deg machine-independent phase (Mechanic's handoff); (b) ...; (c) the PSD / large-sieve constraint - does positive-definiteness bite on (D)-violating windows. All three served" (L628-631). Followed: items 32, 33, 34.
- 3.d6 Round-22 brief, author not named: "(a) characterise the NON-TENSOR SECTOR as linear algebra - its rank / codimension against (x)E_q, and does it GROW with the machine (the round's spine, Constructor attacking the same question from the counting side); (b) the spectral statistics of that sector alone (the honest continuation of the round-21 Riemann-bridge refutation); (c) owed to Constructor, the closed form of their corridor-phase chain's complex lambda_2; (d) my own open item, why gear 5's pole bracket is real while gear 7's drifts. All four served" (L753-759). Followed: items 35, 36, 37, 38.
- 3.d7 Round-23 brief, author not named: "(a) WHAT REPLACES SPECTRUM IN A NILPOTENT SECTOR - build the object, measure it, say what it captures that the spectrum cannot; (b) push the round-22 path-decomposition theorem; (c) close the 0.029 modulus deficit in lambda_2 (Constructor's corridor pinning from my side). All three served" (L928-931). Followed: items 39 and 40 for (a), item 41 for (b), item 42 for (c).
- 3.d8 Round-24 brief, author not named: "THE SDP RELAXATION OF THE MACHINE-FREE SYSTEM - the smallest arity-independent statement that bounds osc(h); secondaries (c) the norm cliff as lower-bound technique or circularity, (d) the Maslov bridge if the SDP stalls" (L1156-1158). The document also quotes the brief's premise, "An SDP relaxation of the machine-free system is the natural next object" (L1262-1263), and its caveat, "if it does no better, the reason will matter" (L1265-1266). Followed. What happened: "THE LITERAL BRIEF TARGET IS EMPTY - A THEOREM" (L1169); "VERDICT FOR THE BRIEF: THE SDP DOES NOT BITE" (L1217); "ITEM (c) CLOSED - THE NORM CLIFF IS A REDUCTION, NOT A TECHNIQUE" (L1225); "(d) FOLLOWS FOR FREE" (L1237).
- 3.d9 A compute limit, author not named: "machine cap <= 4 threads respected (all scripts single-threaded numpy)" (L494-495); "Compute stayed within the thread cap" (L935). Followed as stated.

#### e. CLOSINGS

Round 20.

- 3.e16 A universal kappa curve: "Density rescaling g*rho collapses kappa curves only to first order - jagged residual arithmetic persists; NOT a clean universal curve (tested, refuted as stated)" (L527-529; list entry L601). Class (i); no figures for the residual are quoted in the document.
- 3.e17 "'Pair interaction reduces per-cell to endpoint arithmetic x singles': killed by log-sd ~1.2 and machine-drifting bias (30b); only the count-weighted average factorises" (L596-598). Class (i): "per-cell log-sd ~ 1.0-1.4 and machine-drifting median (2.1 -> 0.57)" (L561).
- 3.e18 3- and 4-point CRT arithmetic as the source of (D)'s anti-correlation: "THE ANTI-CORRELATION (D) NEEDS IS GENUINELY BEYOND 3- AND 4-POINT CRT ARITHMETIC" (L567-568). Class (i): "meas/pred 0.167, 0.302-0.309, 0.377-0.418 at machines 23, 29, 31" (L565-566).
- 3.e19 "'The full closed-form predictor explains the padding supply': 15x spread remains (30d)" (L599-600). Class (i): "kappa(q') in [0.007, 0.107]" (L574).
- 3.e20 A corridor proof of (D): "Consequence for Constructor: do not hunt a corridor proof of (D); the only route is counting/occurrence (R33 form). This is the r18 'selection plus rarity, not obstruction' lesson, now at the exact object (D) bounds" (L590-593); "'(D) might be corridor-forced at n = 4': decisively no - 0/1225 (31)" (L602). Class (ii), research/fs_corridor.py.

Round 21.

- 3.e21 "M2 corridor-hardness beta-model as the sole phase mechanism: phases -163..-169 deg at every beta for gear 5 - dead (c14_phase.py part 4)" (L728-729). Class (i).
- 3.e22 "'126 deg is an asymptotic arithmetic invariant': unsupported - within the model that reproduces all measured phases, the phase drifts through 126 (plateau, not pin); decidable at m41/43" (L730-732). Other: the stated reason is the closed-form model's values beyond the measured machines, "124.6 at y=97, 117.6 at y=499" (L661); the measured values at machines 11..37 are those of 3.b41.
- 3.e23 GUE at the machine's tensor operators: "VERDICT: clock and Poisson bracket GUE from both sides; neither approaches it. Structural reason: any CRT-product spectrum is Berry-Tabor/integrable -> Poisson by construction ... The bridge fails at tensor operators" (L683-688); "GUE drift of machine operator spectra: refuted with exact spectra (toward Poisson at every step, both KS and <r~>)" (L733-734). Class (i), values at L673-678; the structural reason is given with the outside name "Berry-Tabor/integrable".
- 3.e24 "PSD / bounded-moment bite on (D)-violating windows: refuted with margins (67.6 .. 4.3e10, growing)" (L735-736). Class (i).
- 3.e25 Bonferroni truncation as a certificate of F: "Bonferroni truncations certify NOTHING short of full depth" (L714-715). Class (i): "partial sums still 4 / 16 / 48 / 1154 at the deepest even truncation" (L716-717).
- 3.e26 "bounded-level covering LP bites weakly and dies at 29 (the parallel round-21 covering-lp-certificates entry, matrix_shapes.py - complementary, theirs uses generative phase structure)" (L718-721). Other: reported from another entry; no instance is quoted in this document.

Round 22.

- 3.e27 A fixed-arity rule, and a small non-tensor sector: "VERDICT: NO FIXED-ARITY RULE EXISTS for the window/realizability content; only an arity-free generator survives" (L797-798); "'the non-tensor sector is small': at depth 1 yes (rank exactly 2) but at window depth it saturates whole gear cuts - the bounded reading is wrong" (L885-886). Class (i), rank peaks at L788-793. The document ties it to "the same wall as R37's tropical boundary, R41's counting boundary, and my own r21 moment-LP non-bite, now with a dimension attached" (L801-803).
- 3.e28 "'a GUE-bearing operator lives in the non-tensor sector' (my own r21 localisation): refuted - the sector's Hermitian operators are path unions (Farey/Chebyshev, MORE rigid than GUE) and its high-rank operators are nilpotent (no spectrum)" (L887-890); "The Riemann bridge is closed at finite machines, with a reason rather than a statistic" (L828-829). Class (ii), path-decomposition theorem, docs/novel/farey-chebyshev-spectrum.md, with the measured "<r~> = 0.703" (L820).
- 3.e29 "'the corridor-renewal model explains the pole-bracket phase': refuted, wrong in the sign of drift at both gears 5 and 7 (item 38)"; "'arg B(5,1) is identically zero in the renewal model': pre-registered and falsified in the same script" (L891-894). Class (i): model "+11.0 -> +14.2 (moving AWAY from 0 while the machine moves TOWARD 0)" (L872-873).
- 3.e30 Machine 29 rank profile: "needs a streaming/bitset build, not the dense reshape used here) - deliberately scoped out this round" (L903-904). Other: the stated reason is the build needed.

Round 23.

- 3.e31 Unitary invariants of N as carriers of F: "the brief's candidate list is exhausted in one line: none of them can bound F except circularly. This is Wall V in invariant-theoretic form" (L954-956); "refuted as a class: they are all unitary invariants and every unitary invariant of BS equals the gap histogram (item 39)" (L1118-1121). Class (ii), docs/novel/nilpotent-invariants.md.
- 3.e32 Bounded-state potentials: T1, "this is why bounded-state certificates mod 35/385/5005 cannot bound F (Constructor's 23->29 failures explained structurally)" (L1000-1002). Class (ii), T1.
- 3.e33 Arity-1 certificates: "ARITY-1 CERTIFICATES DIE AT MACHINE 13 AND NEVER RETURN" (L1008). Class (ii), T2.
- 3.e34 "MY OWN PRE-REGISTERED P2 REFUTED: I wrote 'r*(19) >= 3' into the script docstring before running; arity 2 IS feasible at m19, so r*(19) = 2" (L1020-1021). Class (i).
- 3.e35 The optimal arity-2 bound at m19: "SCOPED OUT, with the cost measured ... exceeds memory, and the row-generation version did not converge within the round's budget while ~20 jobs from other lanes were running" (L1042-1045). Other: the stated reason is compute cost.
- 3.e36 "moment / exponential-sum bounds on lambda_max(A): reduce exactly to the r_L run ladder (41a) - no new information" (L1122-1123). Class (ii), identity "tr(A^2t) = sum_L m_t(L) r_L" verified at m11 (L1057-1061).
- 3.e37 "Weyl/eigenvalue-perturbation across the merge step: vacuous at every measured step (41b)" (L1124-1125). Class (i): "the Weyl bound is 2.848, 2.932, 2.973, 2.985 - above 2 at every step" (L1068-1069).
- 3.e38 "'the lambda_2 deficit is a 2-point (or 3-point) CRT anti-correlation effect' - my own pre-registered hypothesis, refuted in the SIGN by my own script; both corrections make the deficit worse" (L1114-1117). Class (i): "worsening the deficit by 52-67% and 83-117% respectively" (L1096-1097).
- 3.e39 The 0.029 modulus deficit: "ITEM (c) CLOSED - AND THE 0.029 WAS A COORDINATE, NOT A CORRELATION" (L1073). Answered in the document by the identity of 3.b71 and the M4 row of 3.b72; class (i) nearest.

Round 24.

- 3.e40 An SDP of the machine-free system: "NO CONVEX RELAXATION OF THE MACHINE-FREE SYSTEM CAN IMPROVE IT BY ONE UNIT ... 'SDP of the machine-free system' is answered: it exists, and it buys nothing, provably" (L1177-1182; list entry L1262-1266). Class (ii), item 43, research/sdp_cover.py part A.
- 3.e41 An SDP on the covering CSP: "VERDICT FOR THE BRIEF: THE SDP DOES NOT BITE ... on the covering CSP the gap that opens at m19 is an ARITY gap that PSD cannot cross. There is no small arity-independent convex statement bounding osc(h)" (L1217-1221); "'PSD strictly improves the pairwise covering LP' (my P4): refuted at every tested cell; at m19 L = 26 the SDP is feasible at an impossible length" (L1267-1269). Class (i): "L*(19) = 27 vs F = 25" (L1199-1200); the L = 26 verdict is marked "numerical, flagged" (L1204).
- 3.e42 "'The norm cliff converts into a lower-bound technique' (brief item c): refuted by exact identity - it reduces to the potential/arity ladder (item 45)" (L1270-1272). Class (ii), sdp_cover.py part F.
- 3.e43 The Maslov bridge: "The bridge is an isomorphism of bounds, not an amplifier; nothing to push through it until someone proves a max-plus-side bound that does not come from a potential" (L1239-1241). Class (ii), by the identity of item 45.

#### f. LOOSE ENDS

The eleven "Abandoned but NOT refuted" items and the alpha1 item of stretch A (3.f1 to 3.f12) do not reappear anywhere in L487-1303. The items below are from rounds 20 to 24.

Round 20.

- 3.f13 "Mechanism of exact kappa(4) = 1 (cross-gear cancellation; mirror symmetry suspected). Finite per machine; kernel-checkable" (L605-606). Carried to the last list as "kappa(4) = 1 mechanism" (L1293). Open at the end of the document.
- 3.f14 "kappa's log-convex TAIL as the residence of extreme-value structure: fit kappa on the top decile of g only, relate curvature to F - the Wall V content of this decomposition, not measured this round" (L607-609). Not picked up.
- 3.f15 "Lag >= 2 R prediction needs middle-gap-summed arithmetic - exactly a transfer-matrix product over the closed-form 3-point kernels (Constructor's frame-1 target; the kernels are ready here)" (L610-612). Not picked up.
- 3.f16 "The extra qualifying suppression (x2.4-x6, shrinking): constant, or -> 1? Needs machines 37/41 joint census (Mechanic)" (L613-614). Not picked up.
- 3.f17 "A genuine large-sieve inequality on W_j from the exact spectrum (29a) - named, not built: the power spectrum is closed-form, so a Beurling-Selberg-style bound on window counts is a finite construction" (L615-617). Round 21's brief names "the PSD / large-sieve constraint" (L630) and item 34 builds a moment LP and a run certificate (L693-725); the bound named here is not reported as built.
- 3.f18 "Definition flag: my measured machine-19 R(1) = 1.28 (positive!) vs Constructor's reported deficit range - their exact qualifying set needs stating (size-only gives 2.03 at 19; size+residue gives 1.28; neither matches)" (L569-572). No resolution recorded.

Round 21.

- 3.f19 "pin-vs-drift is DECIDABLE AT m41/43: model predicts 125.5-125.9 there; a return to 126.0 +- 0.1 falsifies the drift" (L662-664; again L732). No phase measurement at machines 41 or 43 is recorded.
- 3.f20 "WHY the gear-5 bracket is real (+-0.4 deg) while gear 7's drifts: reproduced by closed form, not conceptually derived. Finite per machine" (L739-740). Round 22 item 38 tests one hypothesis and refutes it (L864-882); carried as "The interior/kappa mechanism behind gear 5's bracket reality (item 38's narrowed question)" (L907-908) and to the last list as "gear-5 bracket reality" (L1293). Open at the end of the document.
- 3.f21 "The 1/mean_gap amplitude near-law (constant 1.015 +- 1%)" (L741); carried at L909, L1145, L1294. Open at the end of the document.
- 3.f22 "The 613 near-collisions in the m31 desymmetrized spectrum (algebraic cosine-product coincidences - finite, checkable)" (L742-743); carried at L910, L1145, L1294. Open at the end of the document.
- 3.f23 "Lipschitz/transfer strengthening of the moment LP (joint (f(x), f(x+g)) distributions, all closed-form): would sharpen (a) but was not built" (L744-745); carried at L910; absent from the carried lists of rounds 23 and 24 (L1143-1145, L1292-1294).
- 3.f24 "The machine-29 depth spiral (ladder run only to 23)" (L749); carried at L910-911; absent from the carried lists of rounds 23 and 24.
- 3.f25 "CROSS-LANE: the pruned DFS is a working zero-certificate pattern counter - Constructor's named blocker (qualmax_j = 0 without scan) is servable by seeding the DFS masks with required-open points; node counts above say the cost is 1e3-1e6, not 2^|Y|" (L721-725). No outcome recorded.

Round 22.

- 3.f26 "Is rank_n = min(2^n, d1, d2) EXACTLY in a range of n (is the sector generically full)? ... the deficit's law is unknown and is a finite computation per machine" (L897-899); carried at L1143 and as "rank_n law" at L1292. Open at the end of the document.
- 3.f27 "is peak depth a function of the mean gap?" (L900-902); carried as "the peak-depth law" at L1144; absent from the round-24 carried list (L1292-1294).
- 3.f28 "Machine 29 rank profile (P = 1.08e9; needs a streaming/bitset build ...)" (L903-904); carried at L1144 and L1292-1293. Open at the end of the document.
- 3.f29 The corridor chain at machine 29: "PRE-REGISTERED: machine 29 mod 35 measures |lambda_2| = 0.862 +- 0.004, arg = +49.2 +- 0.4 deg (closed form 0.8366 / +47.09)" (L857-859); "Whether the corridor lambda_2 residual saturates (+0.027) or grows: needs the m29 corridor chain, which is a full-period pass" (L905-906). Round 23 item 42 works at m11/13/17/19 (L1081-1083). No machine-29 chain measurement is recorded, and the closed-form values for m29/31/37/41 (L859-862) have no measured counterpart in the document.

Round 23.

- 3.f30 "Prove or refute the sigma >= r/2 arity threshold for r >= 2 (the sign condition on the a_U is the whole gap; it is a finite statement per r). The sharpest available test is the m19 arity-2 OPTIMUM (scoped out this round on cost) and the level-2 death predicted at y ~ 109 - out of scan reach, but the LP is over pairs only, so a smarter formulation might reach it" (L1128-1132). Round 24 carries "m19 arity-2 potential OPTIMUM" (L1292); the threshold for r >= 2 is neither proved nor refuted in the document.
- 3.f31 "TRANSPORT THE CERTIFICATE ACROSS A MERGE STEP: h_new from h_old plus a gear-q' part would be the merge law in certificate form, and the arity ladder says exactly how much room there is. Named, not built" (L1133-1135). Not picked up.
- 3.f32 "The numerical-radius SDP: does it admit ANY tensor-structured dual certificate (the arity ladder is the LP shadow of exactly this question)?" (L1136-1137). Round 24 treats the machine-free system and the covering CSP (items 43, 44); a dual certificate for the numerical-radius SDP is not reported.
- 3.f33 "The phase-dependence residual of the step law (1e-5, growing 0 -> 6.5e-5 over m11..19): is it O(1/e^2) or does it grow?" (L1141-1142). Not picked up.

Round 24. These are the last lines of the document; nothing later picks them up.

- 3.f34 "Partial level 3 (triple moments on chosen gear triples) at m19, L = 25/26: does arity 3 suffice, and which triple is the obstruction? Cost is one targeted lift, not a full level-3; the sharpest next probe of the arity law. Not built this round (round interrupted; completion prioritised)" (L1275-1279).
- 3.f35 "Exact rational PSD completion of the m19 L = 26 converged point (facial reduction) - would upgrade the SDP-feasibility verdict from numerical to exact" (L1280-1282).
- 3.f36 "The exactness margin V(F) = 5/6, 1, 54752/323401(num): closed form?" (L1283).
- 3.f37 "m29 L* (>= 74): each V(L) evaluation is 400-2000 s at this implementation; a sparse/dual-simplex reformulation would reach it" (L1286-1287); P3 "UNRESOLVED at 29 (cap hit at L = 73 with V still 0)" (L1249).
- 3.f38 "Level-2 exactness at m19 for SHORTER impossible lengths: V first becomes positive at 27; whether some other formulation of the same level (e.g. adding the g(i) witness variables of part C at scale) moves 27 to 26 is untested (part-C runs at m17+ were stopped for cost)" (L1288-1291).
- 3.f39 "nothing to push through it until someone proves a max-plus-side bound that does not come from a potential" (L1240-1241). No such bound appears in the document.
- 3.f40 A note about another lane's file: "research/data/survivor_31.log is NOT this lane's file (survivor_generator.py, another lane; it records an ArrayMemoryError at 2.5% of a segmented m31 pass - left untouched)" (L1165-1167). No follow-up recorded.

#### g. CONSTRUCTION ARGUMENTS

- 3.g21 Depth sum: "Every ordered opening pair at lag g is the endpoint pair of exactly one window (j <= g); CRT counts the pairs" (L500-502). Complete. It ends at the upper bound "W_j(g) <= prod_q c_q(g) for EVERY depth j" and "The whole spectrum family F_j lives inside one closed-form sum rule" (L502-505).
- 3.g22 Tripled teeth: "3u = (q+1)/2 mod q for every prime q >= 5 (one line from 6u = 1 ...): the tripled teeth are ADJACENT residues at the antipode ... at local frequency 3 every gear is nearly a single point in phase. Fourier avatar of the tooth law (teeth at +-60 deg) and of 2u = 3^{-1}" (L535-539). Complete.
- 3.g23 Gear 5's mode: "for every machine containing gear 5, max non-DC |hat|/DC = phi/3 = 0.539345, attained by gear 5's +-2 mode alone ... The spectral-gap form of gear-5 corridor dominance (AP lemma, exclusion law, pinning)" (L540-544). Complete as stated.
- 3.g24 Flank sums: "by the completeness lemma only gears 5, 7 can block it, so feasibility is decided mod 35 with TWO free phases (machine phase r, flank split gL)" (L582-584). Stops at "0 of the 1225 (s, T) mod-35 classes are blocked" (L584-585) and "more than half the splits are forbidden and the SUM survives through the split disjunction ... do not hunt a corridor proof of (D)" (L589-591).
- 3.g25 Pole phase: "Abel summation (exact identity): H_p(k) = [omega/(1-omega)] * B ... The measured constancy IS 'B is real'" (L638-641); "openings are exactly uniform on A_5, so the depth family's phases close a polygon" (L653-654). Stops at "the phase is CRT arithmetic. Pushed beyond all data ... the model phase does NOT pin" (L659-660) and at "reproduced by closed form, not conceptually derived" (L740).
- 3.g26 Clocks: "The machine's unitaries (slot shift, renewal operator) are exact CLOCKS: single-cycle permutations, eigenphases = all roots of unity" (L669-671). Complete.
- 3.g27 Product spectra: "any CRT-product spectrum is Berry-Tabor/integrable -> Poisson by construction; a GUE-bearing operator would need gear coupling - which is exactly the non-tensor obstruction B = I - (x)E_q (Wall V in operator form)" (L685-688). Stops at "The bridge fails at tensor operators; only the non-tensor sector (nilpotent BS, H's non-triangular part) could carry it" (L688-690); taken up again in 3.g32.
- 3.g28 Hereditary pruning: "masks only shrink -> zero subtrees skipped exactly" (L710); "F = 11/18/25/34 derived from position laws alone, NO period scan" (L712). Stops at "Bonferroni truncations certify NOTHING short of full depth" (L714-715).
- 3.g29 Depth 1: "b = 1 - (x)e_q reshapes to J - x y^T with x, y non-constant, so SCHMIDT RANK OF B IS EXACTLY 2 AT EVERY CUT, EVERY MACHINE (exposure is rank 1) ... The non-tensor sector at depth 1 is ONE rank-one correction - the difficulty of F is NOT dimensional there" (L771-776). Complete.
- 3.g30 Merge cut: "the column depends ONLY on the old machine's opening pattern O, and since |T_q'| = 2 it VANISHES unless |O| <= 2 (for n <= q'). Hence rank_n = [n < F_old] + #singleton classes + #literal pairs <= 2n+1 ... This is the merge law's old-machine-only character derived as a rank computation, and it prices it" (L779-784). Complete.
- 3.g31 Window depth: "v_n(k) = prod_{i<n} b(k+i), F = min{n : v_n = 0}, (BS)^n = diag(v_n) S^n; IE gives rank_n <= min(2^n, d1, d2)" (L785-787); "THE GROWTH IS IN THE NILPOTENT DIRECTION: (BS)^n has spectrum {0} at every depth, so the direction that grows is exactly the one with no eigenvalues and no bounded-order correlation signature" (L798-801). Stops at "the same wall as R37's tropical boundary, R41's counting boundary, and my own r21 moment-LP non-bite, now with a dimension attached" (L801-803).
- 3.g32 Path decomposition: "A = BS + (BS)^T is the adjacency matrix of the graph on Z_P with edge {k,k+1} iff k+1 is blocked, so A is the disjoint union over the machine's GAPS of PATH graphs" (L807-810); "any diag(w) S^t + h.c. has max degree 2, so every such operator is a union of paths and cycles" (L821-822). Stops at "THE DICHOTOMY: where the spectrum is rich the operator factorises (Poisson); where the operator does not factorise the spectrum is degenerate or empty" (L824-826).
- 3.g33 Corridor hazard: "openings are exactly equidistributed over the exposed phase set E mod m, so the per-slot hazard is EXACTLY h(r) = rho [r in E]" (L833-835); "The resonance is mod 15, not mod 35: e = |A_5||A_7| = 15, because the walk never visits a blocked phase - which is why the measured period is near 8 and not near 17" (L845-848). Stops at "One modelling step (slot independence)" (L836) and at "THE RESIDUAL IS THE ANTI-CORRELATION" (L854-855).
- 3.g34 Bracket reality: "So the gear-5 reality is NOT an endpoint/independence effect - it is produced by the slot-to-slot CORRELATION the model discards (the interior/kappa term)" (L875-877). Stops at "why does the interior correlation cancel the endpoint phase at p = 5 and not at p = 7" (L881-882).
- 3.g35 Jordan form: "N = BS acts by N e_k = b(k+1) e_{k+1}, so its directed graph is the disjoint union of the chains of consecutive blocked slots and N is PERMUTATION-similar (hence unitarily equivalent) to (+)_g J_g^{(+) W_1(g)} - one nilpotent Jordan block per GAP" (L939-944). Stops at "EVERY UNITARY INVARIANT OF N IS A FUNCTION OF THE GAP HISTOGRAM ALONE ... none of them can bound F except circularly" (L951-955).
- 3.g36 Norm cliff: "N^n = diag(v_n)S^n is a PARTIAL ISOMETRY ... a step function with no decay rate at all, and any envelope ||N^n|| <= C lam^n (lam < 1) forces C >= lam^(1-F): F SITS ENTIRELY IN THE CONSTANT. That is why every analytic decay frame has stalled, stated exactly" (L961-965). Stops in round 24 at "converts into NOTHING NEW: extracting the constant is re-deriving a potential, and the arity ladder already prices those" (L1235-1236).
- 3.g37 Three semirings: "THE (+,x) RESOLVENT COMPUTES THE (max,+) LONGEST PATH. Constructor's Kleene star, the Boolean window filtration and the analytic resolvent are ONE computation in three semirings" (L976-978). Stops at "The bridge is an isomorphism of bounds, not an amplifier" (L1239-1240).
- 3.g38 Kernel flag: "its dimensions are histogram tail sums (circular) while its POSITION against the CRT gear basis is not a unitary invariant at all - and that position is exactly round 22's Schmidt-rank profile, the part that GROWS" (L981-983). Stops at "invariants = histogram, growth = alignment of the kernel flag with the gear tensor basis" (L984-985).
- 3.g39 Potential frame: "it is TIGHT (h = distance back to the previous opening gives osc = F-1 exactly, asserted m11-19) ... The frame loses nothing - only ARITY can fail" (L990-994). Stops at "A fixed-arity certificate becomes asymptotically vacuous while remaining feasible" (L1029-1030).
- 3.g40 T1: "every class mod m contains a blocked slot ..., so (*) forces h(r) > h(r-1) all round the m-cycle and 0 >= m. A state that has forgotten a gear cannot see that a slot is blocked" (L998-1001). Complete.
- 3.g41 T2 and level r: "Proof by two CRT averages (over all slots, and over 'gear q at a tooth with all others exposed'), giving Sigma(1 - 2 sigma) >= 2 sigma with Sigma > 0" (L1004-1006). Complete at level 1. At level r: "the same averaging at level r gives sum_U |U| a_U <= (2A-2) sigma, which closes to a contradiction when sigma >= r/2 PROVIDED the a_U are non-positive - the sign condition is the gap, named not hidden" (L1031-1034). The argument stops at that line.
- 3.g42 Moments: "a closed walk's support is an interval, so it demands exactly an L-run of blocked slots" (L1058-1060). Stops at "No new information in the moment frame" (L1063-1064).
- 3.g43 Merge-step perturbation: "the longest run of consecutive newly-blocked slots is 1 at every step ..., so lambda_max(Delta) = 1 exactly ... The merge step's content is WHICH edges are added, never how many" (L1066-1071). The argument stops at that line.
- 3.g44 Step coordinate: "In the exposed-step coordinate a phase-blind chain is an exact CIRCULANT on Z_e, so its eigenvalues are exactly q-hat(j/e), and the 1e-5 residual is the whole of the phase-dependence" (L1083-1086); "They failed because they corrected the SLOT-LAG hazard, which double-counts the phase structure the corridor already carries" (L1097-1099). Stops at "The corridor pinning is therefore a one-dimensional measurable object" (L1110-1111).
- 3.g45 Machine-free LP: "the closure is the least fixed point and every feasible p dominates it by induction" (L1172-1173). Stops at "Its 125-vs-74 gap at 29->31 is 100% EDGE SET (support), 0% relaxation gap - which is exactly why CEGAR (deleting unrealised tuples) was the only lever that ever moved it" (L1178-1180).
- 3.g46 Level-1 cover: "uniform p_q covers everything as soon as 2 sigma >= 1" (L1190-1191). Complete at level 1.
- 3.g47 Three-gear information: "So every certificate of F(19) <= 26 requires THREE-gear information; pairwise reasoning, linear or semidefinite, provably (numerically at 26, measured at 25) cannot see the obstruction" (L1205-1208). Stops at "does arity 3 suffice, and which triple is the obstruction?" (L1276).
- 3.g48 Weighted norms: "Any envelope bound in a weighted norm IS a potential certificate of the same oscillation; any envelope in a unitarily invariant norm is histogram-circular by item 39" (L1232-1234). Stops at "converts into NOTHING NEW" (L1235).

LANE 45 COMPLETE
