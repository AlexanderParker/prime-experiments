# Lane 29 - reader report (review 2026-11-14)

Reader brief: report what is written; no evaluation, no outside knowledge. Line numbers are 1-indexed source lines of the named file.

## Files and line ranges read

File list source: research/proof/review_2026-11-14/lists/lane_29.txt (15 documents, all under docs/novel/). Read with the Read tool, in listed order, in chunks covering every line.

| # | file | lines read |
|---|---|---|
| 1 | docs/novel/product-measure-frontier.md | 1-628 (whole file) |
| 2 | docs/novel/qualifying-dictionary-rung.md | 1-286 (whole file) |
| 3 | docs/novel/reachability-landscape.md | 1-154 (whole file) |
| 4 | docs/novel/recursion-consistency-composition.md | 1-236 (whole file) |
| 5 | docs/novel/renewal-ladder.md | 1-142 (whole file) |
| 6 | docs/novel/restricted-covering-certificates.md | 1-710 (whole file) |
| 7 | docs/novel/saturation-theorem.md | 1-132 (whole file) |
| 8 | docs/novel/scanfree-certificate.md | 1-208 (whole file) |
| 9 | docs/novel/spectrum-bound-on-L.md | 1-153 (whole file) |
| 10 | docs/novel/spectrum-depth-certificate.md | 1-268 (whole file) |
| 11 | docs/novel/suppression-law.md | 1-305 (whole file) |
| 12 | docs/novel/survivor-generator.md | 1-243 (whole file) |
| 13 | docs/novel/tooth-counterfactual-percentile.md | 1-482 (whole file) |
| 14 | docs/novel/tooth-sharing-pinning.md | 1-207 (whole file) |
| 15 | docs/novel/twin-percentile.md | 1-257 (whole file) |

Every line in the lane list was read: YES. Nothing was skipped. No file outside the list was opened (no scripts, data, other lane files, fresh_eyes_2026-11-14.md, theory_tree.md or research/stack/r9/).

Notes on conventions used below:
- Items are numbered per document and per letter (a1, b1, ...). Status words (PROVED, SCRIPT-VERIFIED, MEASURED, kernel names) are the documents' own.
- Section d: no document in this lane quotes the human owner. Where a document cites a brief, the manager, or a "measurement directive" without naming the human, that is recorded as a note under d and not counted as an owner item.
- Section e: where a closing fits none of the five classes cleanly (for example a cell left on a cut-loop stall, or a line stopped on compute cost), that is said in the item instead of forcing a class.

---

## 1. docs/novel/product-measure-frontier.md (lines 1-628, whole file)

### a. OBJECTS

- a1. S_q(r) = "#{positions of [0,W) that gear q blocks at phase r}" (L36).
- a2. P_ij(u,v) = "the positions blocked by BOTH q_i (phase u) and q_j (phase v)" (L37).
- a3. n_ij(u,v) = "|P_ij(u,v)| - max over the phases of the gears BELOW q_i of the number of positions of P_ij those gears block (the Costello-Watts lowest-blocking-prime pair minimum)" (L38-40).
- a4. f(r) = "W - sum_q S_q(r_q) + sum_{i<j} n_ij(r_i, r_j) <= open(r)" (L41).
- a5. THE ROW = "sum_q E[S_q] - sum_{i<j} E[n_ij] >= W", "valid at every fully blocked window, i.e. E[f] <= 0" (L42-43).
- a6. E_u = "expectation under the UNIFORM product measure on phases" (L44).
- a7. s1 = sum_{5<=q<=y} 1/q; pi_i = prod_{k<i}(1 - 2/q_k); Pi(y) = prod_{5<=q<=y}(1 - 2/q) (L47-48). Machine M(y): gears q_0 = 5 < ... < q_{n-1} = y, "each gear has exactly two teeth" (L33-34).
- a8. N_+ = "sum_{1 <= i < j} E_u[n_ij] >= 0" (L52).
- a9. Delta(y,W) = sum_{i<j} (1/(q_i q_j)) sum_{u,v} [max_r |cov(P_ij(u,v); r)| - (1 - pi_i)|P_ij(u,v)|]; "the SUMMED EXCESS OF THE PHASE MAXIMUM OVER THE PHASE MEAN in the recursion's pair minima" (L68-73).
- a10. A(y) := 1 - 2 s1 + 4 sum_{i<j} pi_i/(q_i q_j) (L74).
- a11. W_u(y) = "min{ W : E_u[f](y, W) > 0 }", the finite threshold width (L81).
- a12. Budget width of the (D) ladder (L30, L86: 63, 74, 95, 129, 134, 150, 156 at y = 29..53).
- a13. FULL-COVER BACKTRACKER: "branch on which lower gear covers the first uncovered position and at which of its two phases" (L234-238).
- a14. REACHABLE-MASK SWEEP: "the set of achievable covered-masks has size at most prod_{k<i} q_k regardless of |P|" (L239-241).
- a15. STAR-3 / STAR-k / STAR-{5,7}: "Holding the k smallest gears' phases explicit" (L262-263, table L267-272).
- a16. CASE SPLIT: "holding gear 5's phase at w makes case w the SAME composed vehicle on the position set [0,W) minus what gear 5 blocks, and a certificate in every case is a certificate of the rung" (L311-314).
- a17. Convergence frontier (round 27 name): "a second, independent quantity ... bounds where it does so affordably" (L352-354).
- a18. Family of exactly valid degree-2 cuts "lam_0 + sum_{S subset x, S nonempty} lam_S >= 1 for every nonempty x" (L377-379).
- a19. LIFTED PROGRAM V* = max sum_j frow_j z_j over z >= 0 and p_i >= 0 on the 2^n - 1 nonempty subsets, subject to (B), (L), (N), (M) (L383-390).
- a20. Excess e_t = lp_max_t - V* (L419); decomposition lp_max_t - |pos| = (lp_max_t - V*) + (V* - |pos|) (L406-407).
- a21. Interior witness: "maximise t subject to the recursion row already clearing |pos| and p_{i,x} >= t at every atom of size <= 2 and at the full atom" (L430-433).
- a22. Companion program: "relax (N) to sum_x p_{i,x} = s_i in [0,1], impose the recursion row as a hard constraint, and maximise sum_i s_i" (L470-474).
- a23. G(y, k, W) = V*(y, k, W, case 0) - |pos| (L485).
- a24. W_c(y, k) = min{W : G < 0} (L509).
- a25. Increment width W_inc = F_2(M) + s_min(q'), set against F(q'), "the new machine's own record" (L563-565).
- a26. Offset V* - |pos|: "an integrality gap of the level-2 case-split relaxation" (L525-526).

### b. EXACT LAWS

- b1. L1: sum_{r in Z_q} S_q(r) = 2W for every gear q >= 5 and every W; E_u[S_q] = 2W/q exactly. Argued L142-145; "section L, asserted" (L140).
- b2. L2: sum_{u,v} |P_ij(u,v)| = 4W; n_0j = |P_0j| identically; E_u[n_0j] = 4W/(5 q_j) exactly (L147-150). Asserted (L140).
- b3. RESULT 1: E_u[f](y,W) = (6W/5)(7/10 - s1) + N_+ (L50-52). Follows by substitution (L152-153); "Asserted equal to the direct cell-by-cell computation at machines 11, 13, 17, 19, 23, 29, 31, 37, 41, 43 (exact rational equality at every one)" (L153-155). s1(23) = 0.665622680 < 7/10 < 0.700105439 = s1(29) (L59).
- b4. RESULT 2: E_u[f](y,W) = W*Pi(y) - Delta(y,W), Delta >= 0 (L66-70). IDENTITY A(y) = Pi(y): "PROVED" (L157-172, QED at L172); "The script asserts A(y) == Pi(y) as exact rationals at all 60 machines up to 300" (L173-174).
- b5. E_u[open] = W Pi(y) exactly; f <= open pointwise; hence E_u[f] <= W Pi(y) at every width (L176-180). Stated as argument.
- b6. A(y) is the exact limit of E_u[f]/W as W -> infinity (L75-76); argued L182-188; "Measured convergence (machine 31, A = 0.186275): E_u[f]/W = 0.027196, 0.055096, 0.078045, 0.107508, 0.132572 at W = 74, 148, 296, 592, 1184" (L189-191).
- b7. RESULT 3 thresholds, "exact values (this round)": W_u = 10, 48, 83, 135, 211, 362, 558 at y = 29, 31, 37, 41, 43, 47, 53; budget/W_u ratio 6.300, 1.542, 1.145, 0.956, 0.635, 0.414, 0.280 (L84-87). W_u "computed by bisection and then SHARPENED exactly: E_u[f] is asserted <= 0 at W_u - 1 and > 0 at each of W_u, ..., W_u + 6 (monotonicity is not assumed)" (L222-224).
- b8. Delta table, exact, machines 23-41 at three widths each (L199-214); "asserted equal to the direct computation" (L195-196). At machine 41 width 129: E_u[f] = -0.3646 (L212).
- b9. RESULT 4: "Under uniform phases EVERY position of the window carries the SAME degree-<=2 moment vector ... so one exact rational completion decides all W positions at once. Where the uniform point satisfies both the degree-2 cuts and the row, it is an exhibited exact feasible point of the FULL composition and the rung is REFUTED for that vehicle" (L93-99).
- b10. Exactness of n_ij: three routes "cross-checked against each other on 15,609 cells at machines 19/23/29 and two widths each; all agree" (L243-244); "the fallback fired nowhere in the tables above" (L245).
- b11. STAR-k: "n^K >= n pointwise, so E_u[f] can only rise" (L263-264). Measured exactly at budget widths, y = 37..53 (table L267-272): level 2 +0.4059, -0.3646, -2.9469, -5.9284, -9.4094; STAR-3 +8.0012, +8.8853, +6.6797, +5.0991, +3.1065; STAR-{5,7} +11.9812 .. +10.8054. "the measured bite is 42% of Delta at machine 41 (21.99 -> 12.74) and 71% for STAR-{5,7} (-> 7.33)" (L279-281).
- b12. Case split "strictly stronger than the STAR-3 LP (a family of case points always mixes into a STAR-3 point; a STAR-3 point does not condition into a family of case points)" (L314-316). Stated as argument.
- b13. 19 -> 23 at budget width 48: "ALL FIVE CASES CERTIFY at iteration zero, with no cut generation at all, 38,677 exact certificate operations in total" (L317-320).
- b14. Conditional product moments at machine 41: "at n = 10 (drop 5) and n = 9 (drop 5 and 7) the conditional product moments carry an exactly-verified violated degree-2 cut" (L326-328).
- b15. Case pre-test: "NOT ONE of the 5 / 35 / 385 cases at machines 41..53 (k = 1, 2, 3) has E_u[f_w] <= 0, and the case MEANS reproduce this table's STAR-k column exactly (gated)" (L335-337).
- b16. THEOREM 7.1: "The cut loop's LP maximum is >= V* at every pass, and equals V* at termination." Proof L393-397 (QED). Status "THEOREM (7.1, two lines) + SCRIPT-VERIFIED exact objects. Gate: research/gate_r28.py GATE" (L369-370). Consequence: "V* < |pos| (or the lifted polytope EMPTY) the cell IS certifiable; V* >= |pos| the cell is NOT, ever" (L399-402).
- b17. Machine 37, width 88, k = 2, case (0,0), |pos| = 38: loop "runs 24 passes in 259 s and stalls at LP maximum 40.4834. The lifted LP returns V* = 40.48344218 in 35 s" (L415-417). Offset V* - |pos| = +2.483 (L423).
- b18. Exact asymptote witness at that cell: t = 6.3139e-4 > 0, "the rationalised primal verifies EXACTLY: every block sums to 1, every consistency link holds, ALL 38 positions exactly completable, recursion row 38.5021 >= 38 = |pos|" (L434-437). "(It is certified at THREE held gears in every one of the 385 cases ...)" (L440-441).
- b19. Machine 43, width 117, k = 3, case (0,0,0), |pos| = 43: "THE LIFTED POLYTOPE IS EMPTY" (L449); "a float LP's infeasibility, hence a measurement; the EXACT form is a split": 13 sub-cases at k = 4, "13/13 CERTIFIED, all at iteration zero, 571,466 exact certificate operations, each re-verified from disk" (L457-462).
- b20. Companion program: "always feasible, its optimum is |pos| exactly when the lifted polytope is nonempty, and its duals carry the same cuts" (L470-474). "Seeded with those rows, EVERY certifiable cell measured this round certifies at ITERATION ZERO" (L476-477); m37 W=88 k=3 case (0,5,8): "mass optimum 28.98697 < 29 = |pos|, 29 seeded rows, 29,586 exact ops, iteration 0" (L478-479).
- b21. G table (L489-507), "exact rational |pos|, float V*; the crossing itself is then re-decided exactly by the certificate or the witness" (L486-487). "W_c(23, 1) = 41 exactly (F(23) = 34, budget 48), single crossing confirmed" (L512-513); sign pattern "ASSERTED width by width over a nine-wide band, not assumed monotone" (L509-511).
- b22. W_c(y,3) at the all-zero case: 13, 31, 46, 66, 81 at y = 23, 29, 31, 37, 41; F(y) = 34, 43, 58, 88, 91; ratio 0.382, 0.721, 0.793, 0.750, 0.890 (L540-543). "bisected and then asserted single-crossing over the band around the crossing" (L536-537). Case-0 cell at machine 41, k = 3 "certifiable down to 81, i.e. TEN BELOW F(41) = 91" (L551-552).
- b23. Increment-width table, steps 11->13 through 43->47 (L565-575): W_inc - F(q') = +4, +4, +6, +5, +6, +7, -8, +13, +14, +14. Offsets at the all-zero case: 31->37 (W 80): k=1 +9.0461, k=2 +3.7901, k=3 EMPTY; 37->41 (W 104): k=1 "n = 10, out of reach", k=2 +5.1667, k=3 EMPTY (L584-587).
- b24. 37 -> 41 increment width: "the full k = 3 split leaves only 9 of 385 cases with a positive offset (+0.54 to +1.83), and all 9 close when each is split once more on gear 13: 376 + 117 = 493 exact certificates over a partition, so the increment width at 37 -> 41 IS certified" (L594-598).

### c. UNEXPLAINED REGULARITIES

- c1. Delta's doubling factor "measured in [1.455, 1.682] at every one of the ten doublings taken, i.e. strictly below 2"; "that is a DESCRIPTION of the measured factors, not a fitted law, and no asymptotic form for Delta is claimed" (L216-220).
- c2. budget/W_u ratio "falls monotonically through 1 between machines 37 and 41" across seven machines (L84-89); no mechanism given for the monotone fall.
- c3. W_u single sign change: E_u[f] <= 0 at W_u - 1 and > 0 at W_u .. W_u + 6, "monotonicity is not assumed" (L222-224).
- c4. Excess e_t over 24 passes "GEOMETRIC, ratio about 0.75 per pass" (L419-422); no mechanism given for the ratio.
- c5. G(y,k,W) "falls with W and crosses once" (L485); single crossing asserted over a nine-wide band (L509-511); no mechanism given.
- c6. "The frontier moves DOWN with k" (L512).
- c7. "W_c(y, 3) IS STRICTLY MONOTONE IN y over the five machines" (L545-546); ratio W_c/F "RISING TOWARDS 1 (0.38 -> 0.89)" (L548), with "The ratio's own shape is not monotone (0.382, 0.721, 0.793, 0.750, 0.890), so no law is claimed for it - only the direction over five machines" (L556-557).
- c8. W_inc - F(q') is positive at nine of ten steps and negative at exactly one (31 -> 37, "the padded step") (L565-575, L601-602); the table gives the arithmetic, no reason why that step.
- c9. "NOT ONE of the 5 / 35 / 385 cases at machines 41..53 (k = 1, 2, 3) has E_u[f_w] <= 0" (L335-336).
- c10. At fixed k the offset grows: "+3.7901 -> +5.1667 at k = 2 ... Two points, one k" (L590-592).
- c11. At 37 -> 41, k = 3: "only 9 of 385 cases with a positive offset (+0.54 to +1.83), and all 9 close when each is split once more on gear 13" (L594-596).
- c12. The optimum "sits ON the completability boundary at 19-24 of the 38 positions" (L428-429).

### d. OWNER'S WORDS

none (the document quotes no instruction, idea or prediction of the human).

### e. CLOSINGS

- e1. Round 24 reading "the row's own vacuity frontier is machine 41" (L21): "That reading is wrong" (L23); "not a property of machine 41: it is the statement budget(41) = 129 < 135 = W_u(41)" (L90-91); "Round 24's frontier statement is CORRECTED" (L252). Class (ii): proved inside the repo via A(y) = Pi(y) > 0 (L157-172) plus exact thresholds (L84-87).
- e2. Level-2 vehicle at 37 -> 41, width 129: "an exact REFUTATION (the uniform product measure is an exhibited feasible point of the full composition at width 129), not an undecided cell" (L256-258); "proves it cannot reach 37 -> 41" (L296). Class (i). Later narrowed: "ROUND 25'S REFUTATION OF 37 -> 41 DOES NOT TRANSFER ... 37 -> 41 is an open cell again for the stronger species" (L324-329).
- e3. Level-2 full composition at 23 -> 29: "REFUTED by an exhibited exact feasible point, with the LP optimum sitting at t = +0.1363, nowhere near zero" (L115-118). Class (i).
- e4. Level-2 vehicle at 19 -> 23, width 48: "the cell round 25 REFUTED for the level-2 vehicle with an exhibited exact witness" (L318-319). Class (i). Scope then restated: "round 25's refutations bound the level-2 MEMBER, not the family" (L320-321).
- e5. STAR-3 run as an LP: "What was NOT answered is whether the STAR-3 composition, run as an LP, actually certifies anything new" (L306-308), then "The right object is not the STAR-3 LP but the CASE SPLIT" (L311). Reason given: case split "strictly stronger" (L314-316). No STAR-3 LP run is reported. Closest class (v) for the STAR-3 LP itself (superseded, with an argument, not run).
- e6. Case split at machine 41, budget width: "THE CASE SPLIT STILL DOES NOT REACH MACHINE 41 AT BUDGET WIDTH. Measured (not proved): ... a residual gap of 8.8 falling about 0.03 per pass. NECESSITY ONLY at m41." (L330-334). No refuting instance; stated as a measured stall. Fits none of (i)-(iv) cleanly; the document does not return to the full split at width 129 (section 7.8 treats the increment width 104).
- e7. Round 27's "convergence frontier" as a separate object: "THE CONVERGENCE FRONTIER, AS ROUND 27 POSED IT, DOES NOT EXIST AT THAT CELL" (L454-455); "not a separate species of obstruction at all" (L359-360). Class (ii) (Theorem 7.1, L392-397) with instance (i): lifted polytope empty and 13/13 exact certificates (L449, L458-462). The author's own round-27 reading is named wrong: "my round-27 reading was wrong" (L443).
- e8. Machine 37, width 88, two held gears: "can never be certified by this species, however long the cut loop runs" (L439-440). Class (i): exact rational interior witness (L434-437).
- e9. Rationalising the lifted optimum: "fails - the optimum sits ON the completability boundary at 19-24 of the 38 positions, and no denominator up to 10^10 repairs it" (L428-430). Class (i); replaced by the interior-point construction (L430-433).
- e10. Pre-registered E9 (W_c(y,3) not monotone): "that half of E9 is REFUTED by this table" (L546-547). Class (i).
- e11. Pre-registered E12 ("this offset grows with the machine"): "IT DOES NOT, and the reason is arithmetic rather than asymptotic" (L561-563); "true at fixed small k and is the wrong quantity to watch" (L600-601). Class (i) (tables L565-575, L584-587).
- e12. 31 -> 37 increment width 80: "a fully blocked window of that width exists and NO SOUND METHOD can certify it at any k" (L577-579); "no such k exists, because the obligation is false" (L598-599). Class (i): W_inc = 80 is 8 below F(37) = 88 (L572).
- e13. Lifted LP beyond n = 8-9 free gears: "It decides cells; it does not scale to the ladder's largest cells any more than the loop does" (L517-520); "k = 1 at machine 41 is n = 10 free gears, past the program's scaling wall" (L591-592). Stopped on cost; fits none of (i)-(iv).
- e14. Novelty of the lifted program: "NOT CLAIMED AS NEW MATHEMATICS ... the standard lift-and-project / Sherali-Adams move (Lovasz-Schrijver, Sherali-Adams, Balas) ... the textbook separation-equals-optimisation observation" (L607-612). Class (iii) (outside label, applied to the novelty claim).
- e15. Law for the ratio W_c/F(y): "no law is claimed for it - only the direction over five machines" (L556-557). Not pursued; class (v).

### f. LOOSE ENDS

- f1. "Prior-art check: NOT YET CHECKED (agent has no web access this round)" (L7); "NOT YET CHECKED (2026-08-29 ...)" (L606); two "Terms to search" lists (L620-628).
- f2. "Open, and now sharply posed: is Delta(y, W) = o(W) with an effective rate? A proved sublinear bound on Delta would turn 'W_u(y) is finite' from a measured fact into a theorem with an explicit W_u." (L300-302).
- f3. "W_c has no closed form here." (L521).
- f4. "The offset V* - |pos| is an integrality gap of the level-2 case-split relaxation. Bounding it in closed form is the same unsolved problem as bounding Delta, one relaxation stronger." (L525-527).
- f5. Full case split at machine 41 budget width 129: "NECESSITY ONLY at m41" (L334); nothing later in the document states the cell's final status at that width.
- f6. "the FULL split must fail below F(y) somewhere" (L553-555): where it fails is not located.
- f7. Lifted LP reach: "n = 9 costs 8-14 minutes at machine 43" (L518-519); steps 41 -> 43 and 43 -> 47 appear in the increment table (L574-575) but have no offset measurements in the table at L584-587; machine 43 width 117 is certified only for case (0,0,0) (L445-462).
- f8. "If that has an independent life, it is as a remark about when the Costello-Watts partition makes a second-order expansion tight." (L290-291); nothing later picks it up.
- f9. At fixed k = 2 the offset growth rests on "Two points, one k" (L592); k = 1 at machine 41 "out of reach" (L586-587).

### g. CONSTRUCTION ARGUMENTS

- g1. "position i is blocked by q at phase r iff r = t - i mod q for one of the two teeth t, and the two teeth u', -u' are distinct mod q for q > 2. Hence E_u[S_q] = 2W/q exactly." (L143-145). Complete.
- g2. "Gear 5 is the lowest gear, so for i = 0 the 'no lower gear blocks it' condition is vacuous and n_0j = |P_0j| identically" (L148-150). Complete.
- g3. "Every blocker other than the LOWEST one is a blocker strictly above the lowest, so pointwise B = 1{B >= 1} + #{blockers strictly above the lowest blocker}" ... "2 s1 = (1 - Pi(y)) + 4 sum_{i<j} pi_i/(q_i q_j)" (L161-172). Complete (QED L172).
- g4. "f <= open pointwise, and E_u[open] = W Pi(y) EXACTLY (each position survives all gears with probability prod(1 - 2/q), independently by CRT). So E_u[f] <= W Pi(y) at every width - the bound can never exceed the expected number of open slots" (L177-180). Complete as stated.
- g5. "P_ij is a union of at most four arithmetic progressions modulo q_i q_j and the lower gears' moduli are coprime to it, so CRT equidistributes. The maximum over the FIXED FINITE set of phase tuples therefore has the same limit" (L184-188). Stops at the limit: no rate; the finite threshold rests on "Delta grows sublinearly (measured ...)" (L79-80) and "no asymptotic form for Delta is claimed" (L219-220); open question at L300-302.
- g6. "Since Pi(y) > 0 at every finite machine, and Delta grows sublinearly ..., EVERY machine has a finite threshold" (L78-81). Stops at L301-302: "W_u(y) is finite" is called "a measured fact", not a theorem.
- g7. "Under uniform phases EVERY position of the window carries the SAME degree-<=2 moment vector (namely the product moments of p_q = 2/q), so one exact rational completion decides all W positions at once." (L94-97). Complete as stated.
- g8. "Holding the k smallest gears' phases explicit gives n^K >= n pointwise, so E_u[f] can only rise." (L263-264); "STAR-k does not change the asymptotic slope - it is still bounded by W Pi(y), because f <= open is what bounds it - so STAR-k buys FRONTIER, not slope" (L277-279). Stops at L306-308: "the uniform margin is a necessary condition only."
- g9. Case split: "a certificate in every case is a certificate of the rung" and "a family of case points always mixes into a STAR-3 point; a STAR-3 point does not condition into a family of case points" (L313-316). Stops at L330-334: "STILL DOES NOT REACH MACHINE 41 AT BUDGET WIDTH. Measured (not proved)".
- g10. Backtracker: "each gear's phase is chosen once, so the depth is at most the number of lower gears and the search is complete" (L236-237). Reachable masks: "size at most prod_{k<i} q_k regardless of |P|, so enumerating it is exact" (L239-241). Complete.
- g11. Theorem 7.1 proof: "(>=) the loop's rows are a subset of the valid cuts, so its feasible region contains the lifted projection. (<=) at termination the EXACT separation oracle has found no violated cut at any position, so every position's moment vector is completable, so the loop's optimal z lifts" (L393-397). Complete (QED).
- g12. "dual feasibility at the p-columns is literally the validity condition ... repaired to exact validity by raising lam_0 to the exact deficit, which only weakens the row" (L467-469). Complete as stated.
- g13. "The lifted program has 2^n columns per position, so it is affordable only while the FREE-gear count is small" (L517-518). Stops there (scaling wall, L519-520).
- g14. "the FULL split must fail below F(y) somewhere, because a fully blocked window of width F(y) - 1 exists and its held phases put it in SOME case" (L553-555). Stops there.
- g15. "At 31 -> 37 the increment width is EIGHT BELOW the truth, so a fully blocked window of that width exists and NO SOUND METHOD can certify it at any k" (L577-579). Complete as stated.
- g16. "flooring all 2^n - 1 atoms is infeasible because the pair moments are O(1/q_a q_b)" (L617-619). Stated in the prior-art section, no further working.

---

## 2. docs/novel/qualifying-dictionary-rung.md (lines 1-286, whole file)

### a. OBJECTS

- a1. Requirement (D) at a step M -> M + q': "every gap of the new machine is at most F(M) + q'" (L40-41).
- a2. Qualifying spectrum Q_j(M; a): "the largest sum of j consecutive gaps of M whose j-2 INTERIOR gaps all reach a", with "a = 2u'' ... the tooth floor of the gear after q'" (L54-56).
- a3. D_j(M; a) = "{ (g_n, ..., g_{n+j-1}) : g_{n+1}, ..., g_{n+j-2} >= a }", the family "of REALISED qualifying j-windows, one set per depth" (L62-64).
- a4. K = "the longest run of consecutive gaps of M that reach a" (L67).
- a5. The DICTIONARY: "a list of 15,860 short integer tuples that is all the certificate ever reads" (L44-46).
- a6. Census29 (and Census31): "the single unproved input - that those six lists CONTAIN every realised qualifying window of machine 29, and that no six consecutive machine-29 gaps reach 10" (L83-85).
- a7. Census29P: "Census29 with every clause restricted to opSeq29 n <= P - the 214,708,725 openings of one period" (L27-29).
- a8. Periodic.index_reduce: "every index's forward gap word is the forward gap word of an index whose opening lies in the first period" (L29-31).
- a9. The four gates: CHUNK INDEPENDENCE, CYCLIC SEAM, TRANSCRIPTION, CORPUS AGREEMENT (L149-163).
- a10. The STRATIFIED qualifying family (as the "right E" of verdict 15's "hE : realised ⊆ E" shape), set against the 4-tuple dictionary (L193-197).

### b. EXACT LAWS

- b1. MergeLaw.newgap_le_step "(R39, kernel-checked since round 22) turns F_2(M) <= B and Q_j(M; a) <= B for all j >= 3 into 'every gap of M + q' is at most B'" (L52-54).
- b2. "D_j = empty for j > K + 2, so Q_j is vacuous beyond that depth and the family has K + 1 members" (L68-69). Stated.
- b3. Machine 29, floor a = 10, budget B = 74: |D_j| = 730, 3,692, 6,688, 3,915, 789, 46, 0 for j = 2..8; Q_j = 55, 65, 68, 71, 71, 71; "15,860 tuples in all; max_j Q_j = 71 <= 74, margin 3" (L74-81). Script-verified over the full 1,078,282,205-slot period (L8-9, L146-147).
- b4. `theorem D_29_31 (h : Machine29.Census29) (n : ℕ) : Machine31.g31 n ≤ 43 + 31` (L88). "KERNEL-CHECKED given one named census hypothesis" (L3); axiom footprint [propext, Classical.choice, Quot.sound] (L5).
- b5. `theorem D_31_37` in proofs/Machine37.lean, same status (L4-5).
- b6. Round 26 kernel theorems: `census29_of_period (h : Census29P) : Census29`, `census31_of_period`, `LadderPeriod.D_29_31_period (h : Census29P) (n) : g31 n <= 43 + 31`, `LadderPeriod.D_31_37_period (h : Census31P) (n) : g37 n <= 58 + 37` (L22-25); "build green at 1426 jobs" (L20).
- b7. Twelve dictionary checks `Machine29.D2_ok .. D7_ok` and `Machine31.D2_ok .. D7_ok` "depend on NO AXIOMS AT ALL" (L6-7, L137-138).
- b8. Kernel list (L137-144): opSeq29_surj; spectrum29_two : SpectrumBound g29 2 55; qual29_all : ∀ j ≥ 3, QualBound g29 5 j 71; criterion_29_31 : max 55 71 ≤ 43 + 31; g31_le_of_census : g31 n ≤ 71. "zero sorries, no native_decide" (L134-135).
- b9. Gates, "ALL FOUR GATES GREEN" (L147): gap count "asserted equal to prod (q - 2) = 214,708,725" (L155-156); corpus agreement reproduces F_j(19) = 25, 31, 35, 38; Q_j(19; 8) = 31, 35, 37, 38; F_j(23) = 34, 39, 50, 58, 65, 77, 83, 88; Q_j(23; 10) = 39, 43, 50, 55, 60; F(29) = 43 (L159-163).
- b10. "F_2(29) = 55 exactly ... Three independent routes, one integer." (L171-173).
- b11. "Q_J(29; 10) = 55, 65, 68, 71, 71, 71 for J = 2..7 - EXACTLY the CORRECTED marked spectrum of round-24 verdict 12c ... including the J = 5 value 71 whose published predecessor (85) was the DP artefact" (L174-178).
- b12. Cost: "This certificate builds, from a cold .olean set, in under five minutes" against "about 170 hours of kernel time"; "the dictionary is 68,000 times smaller than the period" (L96-101).
- b13. Four-machine table (L249-253): machine 19 / 23 / 29 / 31; period 378,675 / 37,182,145 / 1,078,282,205 / 33,426,748,355; floor a 8 / 10 / 10 / 12; dictionary 990 / 2,911 / 15,860 / 43,185; K 3 / 4 / 5 / 5; max_j Q_j 38 / 60 / 71 / 91; budget 48 / 63 / 74 / 95.
- b14. "Q_j(31; 12) = 68, 85, 90, 91, 90, 88 for j = 2..7" (L269). Script-verified over machine 31's full period (L8-10).
- b15. 4-tuple dictionary: "45,854 rows, and its qualifying subgraph has CYCLES ... measured, research/a4_potential.py" (L194-196).
- b16. Stated as NOT proved: "Census29 itself. It is a full-period claim; no Lean kernel has seen machine 29's period and none is asked to." (L165-166); "Verdict 21 still stands: the census is not kernel-checked." (L35).

### c. UNEXPLAINED REGULARITIES

- c1. K "is small and does not grow with the machine the way the period does: measured 3, 4, 5 at machines 19, 23, 29" (L69-70); then "K is 3, 4, 5, 5" (L260-261).
- c2. "THE DICTIONARY GROWS ~3-5x PER GEAR WHILE THE PERIOD GROWS ~30x" - 990, 2,911, 15,860, 43,185 (L255-257; earlier "roughly 5x per gear", L119-121).
- c3. "Q_j saturates at 71 for j = 5, 6, 7 at machine 29 (and at 38 for j = 4, 5 at machine 19). Saturation of the qualifying spectrum before it goes vacuous is unexplained and looks structural." (L226-228).
- c4. "THE QUALIFYING SPECTRUM IS NOT MONOTONE" at machine 31: "it rises to a peak at j = 5 and then FALLS"; at 19, 23, 29 it "was non-decreasing and then saturated" (L267-274). A mechanism is proposed "to test" (L281-284) and not tested.
- c5. "the constraint that binds the 31->37 rung is a FIVE-gap window with three qualifying interiors" (L275-277).
- c6. max_j Q_j sits under the budget at all four machines (38/48, 60/63, 71/74, 91/95; L249-253); the table gives no mechanism for the margins.

### d. OWNER'S WORDS

none (L232 "Terms for the manager" addresses the manager; no words of the human are quoted).

### e. CLOSINGS

- e1. "it retires the 'each rung needs its own period scan' reading of round-22 verdict 9. That verdict said no function of the old machine's MARGINAL data supplies the next rung's input, and it stands - but a dictionary is not marginal data, and a dictionary is enough" (L189-192). Class (ii): the kernel rung D_29_31 (L88).
- e2. The 4-tuple dictionary as the right E: "its qualifying subgraph has CYCLES, so no potential over it is finite - measured" (L194-196). Class (i).
- e3. The published J = 5 value 85: "the DP artefact that had made the 29->31 rung look lost" (L176-177). Class (i) (scan gives 71, L174-178).
- e4. "Any argument that treats the two-gap statement as the whole obligation, or that assumes the binding depth is the last one, is false from machine 31 onwards." (L277-279). Class (i): Q_j(31;12) = 68, 85, 90, 91, 90, 88 (L269).
- e5. Per-rung period-scan vehicle: "Round-24 verdict 17 measured the per-rung period-scan vehicle at this step at about 170 hours of kernel time" (L96-97); replaced by the dictionary. Stopped on cost; fits none of (i)-(iv).
- e6. Kernel check of the census: "no Lean kernel has seen machine 29's period and none is asked to" (L165-166). Not attempted; class (v) (reason implied by period size only).

### f. LOOSE ENDS

- f1. "Prior-art check: NOT YET CHECKED (section 6)" (L13); "Not yet checked (agent without web access). Terms for the manager: ..." (L232-242); "The honest shadow to check: run-length / cluster expansions ..." (L128-130).
- f2. "does K (the longest qualifying run) stay small? ... If K grows like log, the dictionary family stays cheap forever; if it grows like the machine, this vehicle dies too" (L216-219). Section 7 adds one data point: "Two consecutive machines at K = 5 is weak evidence" (L263-264). Not settled.
- f3. "Chaining that - so that ONE census at a small machine underwrites every rung above it - is the construct this document does not build." (L223-225).
- f4. Saturation of Q_j "is unexplained and looks structural" (L226-228).
- f5. "There is a plain mechanism to test ... Whether the turnover point is a function of a and F alone is open and cheap to measure - it needs only the dictionaries this vehicle already produces." (L281-286).
- f6. Census29 / Census31 remain unproved inputs: "the unverified part is now finite as well as explicit" (L35-36).
- f7. "the Q_j ladder is a refinement of h_2 that is not tabulated anywhere we know" (L209-210).

### g. CONSTRUCTION ARGUMENTS

- g1. "The family is finite and short, because qualifying runs terminate. Let K be the longest run of consecutive gaps of M that reach a. Then D_j = empty for j > K + 2" (L66-69). Stops at L69-70: K's smallness is "measured 3, 4, 5"; open at L216-219.
- g2. "without the floor a, the analogous dictionary would have to describe every window and would be the period again. The floor is supplied by the NEXT gear's teeth, so the object that makes the certificate finite comes from one step further up the ladder" (L112-116). Stops there.
- g3. index_reduce "needs only that the opening PREDICATE is periodic (one omega per gear) - NO walk and NO base case - which is why it works at a machine whose period a kernel will never enumerate" (L31-33). Complete (kernel theorems L22-25).
- g4. "A window straddling a chunk junction ... cannot survive this: the two runs put their junctions in entirely different places." (L151-154).
- g5. "its qualifying subgraph has CYCLES, so no potential over it is finite" vs "the STRATIFIED qualifying family, which is three times smaller and acyclic by construction" (L194-197).
- g6. "the certificate at a step has size O(sum_j |D_j|), which is governed by the tail behaviour of the gap distribution above a and not by the primorial" (L117-119). Stops at "Empirically 990, 2,911, 15,860" (L119).
- g7. "the floor a rose from 10 to 12 between them, which is the effect that should suppress K" (L264-265). Stops there.
- g8. "as j grows the interiors are forced to be large (each at least a) AND numerous, and past some depth the arithmetic that permits many large gaps in a row also forces the two END gaps to be small. Q_j turning over is that trade crossing." (L281-284). Stops at L284-286 ("open and cheap to measure").

---

## 3. docs/novel/reachability-landscape.md (lines 1-154, whole file)

### a. OBJECTS

- a1. The walk from q^2 under the machine {5..q}: "runs along columns k_0 + i, k_0 = (q^2-1)/6, whose members are q^2 + 6i - 2 and q^2 + 6i. Gear g strikes the column at offset i iff q^2 = 2 - 6i or -6i (mod g)" (L9-11).
- a2. Bar(g): "the offset classes mod g that g can never reach" (L14-15).
- a3. Island for bound B: "an offset barred by every gear 5 <= g <= B" (L15-16).
- a4. Landscape mirror: "The map i -> d_g - i (mod g), d_g = 2 * 6^{-1} the gear's own tooth separation" (L29-30).
- a5. Island system: "a union of exactly prod_{5<=g<=B} |Bar(g)| residue classes modulo P_B = prod_{5<=g<=B} g" (L35-36); "explicitly {0, 2} mod 5 and {5, 10, 12, 17} mod 35" (L45).
- a6. The -6t^2 family: "the columns k_0 - 6t^2 whose member factors as (q-6t)(q+6t), all behind the walk" (L46-47).
- a7. Landing offset L (L51) and the order-one first-passage null: "each gear independent, p_g(i) = 2 chi_g(i)/(g-1)" (L54-55).
- a8. d = "2*6^{-1} mod q ... the top gear's forward tooth arc" (L60).
- a9. B = 7 island witness: an offset "= 5, 10, 12 or 17 (mod 35) inside [1, d)" that "is struck by no gear of {5..q} at all" (L58-61).
- a10. lambda(i), the parent branches' per-offset depth function: "this landscape's relief" (L123-124).

### b. EXACT LAWS

- b1. (A) |Bar(g)| = (g + 1 - chi_g(2) - chi_g(-2))/4; by g mod 8: (g-1)/4, (g+1)/4, (g+3)/4, (g+1)/4 for g = 1, 3, 5, 7 (mod 8). "Exact for all 2,260 gears to 20,000, 0 exceptions" (L18-25). PROVED and SCRIPT-VERIFIED (L108-110). "gear 5 can reach only the offsets 1, 3, 4 (mod 5) and gear 7 only 0, 1, 2, 4, 6 (mod 7), and no gear reaches every offset" (L26-27).
- b2. (B) Bar(g) "preserved exactly when g = 1 (mod 4) (1,125 of 1,125 gears) and is carried entirely into the reachable set when g = 3 (mod 4) (1,135 of 1,135)" (L31-33). PROVED (L108).
- b3. (C) Island counts 2, 4, 12, 48, 192, 960, 5,760 for B = 5..23; densities 0.4 .. 0.000155; max gap 3, 23, 77, 313, 1,687, 12,882, 49,357 (L38-43). PROVED (CRT) and "computed exactly by iterated CRT to B = 23" (L111-112).
- b4. "The only offsets reachable by every gear are i = -6t^2 (with g | 6t and g != +-1 mod 8 the sole exception)"; "No forward offset below 20,000 is reachable by all 2,260 gears." (L45-48). PROVED (L108).
- b5. (D) Landing is an island for B = 5, 7, 11, 13 at rates 0.6681, 0.3226, 0.1473, 0.0960 over 2,260 walks (q = 5..20000); "The four smallest islands 5, 10, 12, 17 are the four commonest landings and take 472 of 2,260 = 20.9%"; against the null "0.99, 0.93, 0.88, 0.92 of prediction" (L50-56). MEASURED (L115-116).
- b6. (E) "For every prime q in (1487, 20000] - 2,026 primes, 0 exceptions - at least one offset = 5, 10, 12 or 17 (mod 35) inside [1, d) ... is struck by no gear of {5..q} at all" (L58-61). MEASURED, "Not proved" (L117-119). Failing primes below the threshold: 17, 23, 29, 41, 53, 73, 113, 137, 173, 197, 233, 263, 353, 461, 683, 1151, 1487 (L64-65).
- b7. (F) "a large gear strikes islands at exactly the machine's own rate 2/g"; identity (strikes by gears > B on the islands of [1,d)) / (islands of [1,d)) = sum_{B<g<=q} 2/g (L67-74). Rate identity PROVED (CRT), four-digit agreement SCRIPT-VERIFIED (L113-114): mean ratio 0.9956 over 103,899 island sightings, 40 gears 17..199; "measured 2.703, 2.5212, 2.3616, 2.2426 against the exact sums 2.699, 2.517, 2.363, 2.246 at q ~ 15,000" (L69-77). Counting margin "crosses 1 at q = 53, 79, 113, 163 for B = 7, 11, 13, 17" (L79).
- b8. (G) "the number of classes r = q mod g at which gear g strikes offset i is exactly 2 chi_g(i), and is never odd. Exhaustive over every gear 5..500 and every offset class - 21,531 cells, 0 exceptions of either kind"; "sum_i chi_g(i) = g - 1" (L81-85). PROVED and SCRIPT-VERIFIED (L108-110).
- b9. "86.9% of its variance comes from the four gears {5, 7, 11, 13} alone" (variance of lambda(i); L124). Stated, no script named.

### c. UNEXPLAINED REGULARITIES

- c1. (E): 0 exceptions in 2,026 primes above 1487; "The slack grows: the minimum number of free islands by q band is 0, 0, 0, 4, 12 ...; median 38 in the top band" (L58-64). "Not proved" (L118).
- c2. The 17 failing primes (L64-65): listed with no rule.
- c3. (D) ratios to the order-one null 0.99, 0.93, 0.88, 0.92 (L55-56): read as "nothing above order one"; the shortfall below 1 at B = 7, 11, 13 is not discussed.
- c4. Island max gap column 3, 23, 77, 313, 1,687, 12,882, 49,357 (L43): no formula given.
- c5. Counting-margin crossings q = 53, 79, 113, 163 (L79): values only.

### d. OWNER'S WORDS

none.

### e. CLOSINGS

- e1. Landing-prefers-islands as a lever: "(D) shows the effect is exactly order one, closing it as a lever" (L125-126). No refuting instance; closed on agreement with a per-gear null (ratios 0.99, 0.93, 0.88, 0.92; L55-56). Closest class (iv).
- e2. Finishing the (E) reduction by counting: "item (F) is an exact proof that the reduction cannot be finished by counting" (L97-98); "a negative result for sieve-counting approaches to it on any sparse q-free target set" (L142-143). Class (ii): CRT rate identity (L67-79, L113).
- e3. Proof of (E): "Not proved: it is L < d on a restricted witness set, and L < d is itself unproved (a twin-Bertrand-strength statement at scale q/3)" (L118-119; again L141-142). Class (iii).
- e4. Reflection symmetry of the island set: "The island set therefore has no reflection symmetry from B = 7 on." (L33). Class (ii) (proved, (B)).

### f. LOOSE ENDS

- f1. "PRIOR ART CHECK not yet checked (no web access in this lane)" (L4-5, L147); "Terms a checker should try" (L152-154).
- f2. "What survives as a route-shaped object is (E) ... The smallest statement that would have to be proved becomes > for every prime q there is an i = 5, 10, 12 or 17 (mod 35) with 1 <= i < d such that q != +- s (mod g) for every gear g in (7, q] and every square root s of -6i or 2 - 6i modulo g" (L126-132); "a covering statement in which the sifted variable is q itself" (L134). Nothing later in the document works on it.
- f3. "L < d is itself unproved" (L119).

### g. CONSTRUCTION ARGUMENTS

- g1. "Since q^2 is a nonzero square modulo every gear below q, gear g can strike offset i for no prime q at all unless one of the two targets is a nonzero quadratic residue mod g. Which gears can ever reach an offset is therefore a property of the offset alone - a landscape free of q." (L11-14). Complete.
- g2. Mirror "sends the target pair (x, x+2) to (-(x+2), -x) and so multiplies both Legendre symbols by chi_g(-1). Hence Bar(g) is preserved exactly when g = 1 (mod 4)" (L29-32). Complete.
- g3. "Because the phase enters only as the square q^2, an admissible target contributes exactly its two square roots ... never odd"; "the bar concentrates a gear's strikes, it does not reduce them" (L81-87). Complete.
- g4. "By CRT the island set is a union of classes mod P_B and every gear g > B is coprime to P_B, so a large gear strikes islands at exactly the machine's own rate 2/g" ... "Restricting to islands divides targets and strikes by the same rho_B: the counting margin is identical to the unrestricted covering problem" (L67-79). Stops at L79 (the margin crosses 1) and L97-98 ("cannot be finished by counting").
- g5. "Such an offset is an opening, so this witnesses the walk's L < d on a fixed set of density 4/35 that does not depend on q" (L61-62). Stops at L118-119: "Not proved".
- g6. "The only offsets reachable by every gear are i = -6t^2 ... the columns k_0 - 6t^2 whose member factors as (q-6t)(q+6t), all behind the walk" (L45-47). Complete as stated.

---

## 4. docs/novel/recursion-consistency-composition.md (lines 1-236, whole file)

### a. OBJECTS

- a1. S_q(r) = "the count of window positions gear q blocks at phase r" (L99-100).
- a2. N_ij(r) = "the count blocked by both q_i and q_j and by NO gear below q_i (the Costello-Watts lowest-blocking-prime partition, Thms 3.1-3.2 transferred)" (L100-102).
- a3. n_ij(u, v) = "the exact MINIMUM of N_ij over the phases of the gears below q_i (an integer table, degree 2 in the phases, computed by an exact set-cover DP)" (L107-109).
- a4. f(r) = W - sum_q S_q(r_q) + sum_{i<j} n_ij(r_i, r_j) (L109); THE ROW: sum_q S_q(r_q) - sum_{i<j} n_ij(r_i, r_j) >= W (L112).
- a5. FULL COMPOSITION: "round 23's consistent degree-2 LP with this ONE extra row" (L114-115).
- a6. The two parents: the consistent degree-2 covering LP (round 23) and Costello-Watts' recursion "(its pair term is the exact survivor count of a smaller machine, unbounded effective degree)" (L90-97).
- a7. BLOCK-INDEPENDENT degree-2 relaxation vs CONSISTENT degree-2 relaxation (L40-41); W*_indep (L41, L194).
- a8. ROW-ONLY "(aggregated counting)" composition (L158-159).
- a9. W* = smallest certified width per machine; gap = W*/F (L159-161, L184-191).
- a10. Witness constructions: "margin-repair construction" (L63), "double-centred construction" (L65); "a global point (a rational mixture over full phase tuples)" (L81-82).
- a11. STAR-3: "triple blocks tying the smallest gear's phase across all pair terms; class built, never measured" (L222-223).
- a12. Budget ratio B(y)/F(y) (L128).

### b. EXACT LAWS

- b1. IDENTITY open(r) = W - sum_q S_q(r_q) + sum_{i<j} N_ij(r), "asserted at every phase tuple of machines 11 and 13, whole period" (L104-105).
- b2. f <= open pointwise; the row valid at every fully blocked window (L109-112). "Soundness of the row, asserted: f <= open at ALL phase tuples of m11, m13, m17 (W = 23 and 28) and m19 (W = 33 and 37) - full period, no sampling (85,085 and 1,616,615 tuples at m17/m19); plus 200+ n_ij cells re-derived by brute force ... at m23 (W=48) and m29 (W=63)" (L120-123).
- b3. C1 closed form E_u[f] = W*Pi(y) - Delta(y,W); "Exact: W_u = 10 / 48 / 83 / 135 / 211 / 362 / 558 at y = 29 / 31 / 37 / 41 / 43 / 47 / 53 against budgets 63 / 74 / 95 / 129 / 134 / 150 / 156" (L27-34).
- b4. C2: "an exact certificate of width 33 with no recursive row at all was produced this round (lhs 57481/2048 < rhs 114989/4096, 20,919 ops, 573 rows, 17 iterations)"; "W*_indep(19) = 36" (L41-44).
- b5. C3: "At m19 width 33 the composed certificate costs 19,653 ops against the consistent-only 20,919 - a factor of 1.06" (L49-50).
- b6. C4a exact rational feasible points of the full composition at budget width: 19 -> 23 width 48 (t = +0.0368, 1,640 rows, 54 iterations, row slack +0.5309); 23 -> 29 width 63 (t = +0.1363, 1,451 rows, 29 iterations, row slack +0.8384); "saved and re-verified from disk in a second pass from a clean process" (L61-69).
- b7. cw_decide25 route validated "in both directions at machine 13 (refutes at width 10, finds nothing at width 20 where a certificate exists)" (L84-86).
- b8. Parents: consistent degree-2 LP "has a FLAT integrality gap (1.00 / 1.27 / 1.28) and proves the (D) rungs 7->11 .. 17->19, but the uniform product measure satisfies every degree-2 cut from machine 29 on"; Costello-Watts "lands 3.2x-7.5x above true F - it proves no rung anywhere" (L90-97).
- b9. Budget ratio "B(y)/F(y) = 2.29, 1.82, 1.56, 1.48, 1.41, 1.47, 1.28, 1.08, 1.42 across 7->11 .. 37->41" (L128-129).
- b10. E1 "HELD - asserted exactly at m11/13/17" (L132-135).
- b11. E2 "The composition dominates both parents ... HELD - asserted exactly." (L136-138).
- b12. E3 "HELD - exactly 2/3 and 4/6 of the tables are zero; the improvement at m11/13/17 is ZERO units; gaps 1.000-1.320" (L139-144).
- b13. E4 exact E_uniform[f] at budget widths: m23 +3.46, m29 +3.27, m31 +2.01, m37 +0.41, m41 -0.36, m43 -2.95 (L147-148).
- b14. E6: ROW-ONLY "smallest certified width 11 / 21 / 29 / 51 / 90 / ~140 at m11..29, gap 1.57 -> 3.26"; FULL composition "W* = 7 / 14 / 23 / 33, gaps 1.000 / 1.273 / 1.278 / 1.320" (L158-161).
- b15. Rung table, full composition (L169-173): 7->11 budget 16 "14 < 16" 562 ops (consistent-only 464); 11->13 budget 20 "20 < 21" 1,456 (2,868); 13->17 budget 28 "29 < 146/5" 3,303 (9,091); 17->19 budget 37 "1207/32 < 1811/48" 8,179 (25,413).
- b16. Threshold table (L186-191): F = 7, 11, 18, 25; W* = 7, 14, 23, 33; consistent-only W* = 7, 14, 23, "not computed"; "falsification passed at W = F-1 per machine" (L184).
- b17. Round-24 statement on m19: "width 34 feasible with completion exhibited, width 36 infeasible by an 18,774-op certificate" (L194-196).
- b18. "The n_ij tables are exact everywhere reported (the DP's safe fallback never triggered below width 134)" (L227-228).

### c. UNEXPLAINED REGULARITIES

- c1. Flat gap of the full composition: 1.000 / 1.273 / 1.278 / 1.320 at m11..m19 (L161, L186-190); "FLATNESS BELONGS TO CONSISTENCY AND SURVIVES COMPOSITION" (L162) is stated with no mechanism.
- c2. The row-only gap "wanders and grows", 1.57 -> 3.26 (L158-160).
- c3. Certificate size: 2-3x smaller at budget widths (L170-173, L181-182) but factor 1.06 at m19 width 33; "The saving is a budget-width phenomenon." (L50-51). No mechanism given.
- c4. E3: improvement of composed W* over consistent W* at m11/13/17 "is ZERO units" (L143).

### d. OWNER'S WORDS

none attributed to the human. The entry quotes "the round-24 brief: does marginal consistency COMPOSED WITH the Costello-Watts recursion reach further than either alone?" (L16-17) and "the brief required it" (L127), author of the brief not stated. Outcome as written: "buys width at machine 19 - but no new machine" (L1); "THE VEHICLE PROVES NO NEW RUNG" (L53).

### e. CLOSINGS

- e1. C1, round-24 "ITS OWN UNIFORM FRONTIER IS MACHINE 41 - WRONG FRAME, RIGHT NUMBERS" (L25-36). Class (ii) (closed form, cited to product-measure-frontier.md).
- e2. C2, round-24 "CERTIFIES WIDTH 33 AT m19 WHERE NO DEGREE-2 CUT CERTIFICATE OF ANY KIND EXISTS - REFUTED, BY MY OWN LANE" (L38-39). Class (i): "lhs 57481/2048 < rhs 114989/4096" (L43). Consequence written: "the m19 width gain belongs to CONSISTENCY, not to the recursion" (L44-45).
- e3. C3, "CERTIFICATES 2-3x SMALLER - TRUE AT THE BUDGET WIDTHS, NOT IN GENERAL" (L48). Class (i): 19,653 vs 20,919 ops (L49-50).
- e4. C4a, rungs 19 -> 23 and 23 -> 29 for this vehicle: "BOTH OPEN RUNGS ARE NOW EXACTLY REFUTED ... NO CERTIFICATE OF THIS VEHICLE EXISTS AT EITHER STEP" (L53, L69-70); "the composition's rung ladder is closed at exactly the four rungs it already had" (L72-73). Class (i): exact witnesses (L61-68).
- e5. C4, the rationalise-and-repair witness route: "It happens to work at machine 13 and FAILS at machine 19 (the assertion fired)" (L79-80). Class (i).
- e6. Consistent degree-2 LP beyond machine 29: "the uniform product measure satisfies every degree-2 cut from machine 29 on, so it is VACUOUS there" (L92-93). Class (i) (uniform measure as feasible point; detail in companion entries).
- e7. Costello-Watts alone: "lands 3.2x-7.5x above true F - it proves no rung anywhere" (L97). Class (i) (measured ratio).
- e8. Row-only composition: "wanders and grows ... gap 1.57 -> 3.26" with the label "the recursion is a counting ingredient" / "(aggregated counting)" (L157-160). Measured values plus a counting label; closest class (iv).
- e9. Round 23's REFUTED status for 23 -> 29 reopened in round 24: "uniform NO LONGER REFUTES the cell ... so 23->29 is OPEN for this vehicle where round 23 had it REFUTED" (L177-179); re-closed by C4a (L64-65).

### f. LOOSE ENDS

- f1. "Prior-art check: NOT YET RE-CHECKED for the composition itself ... re-run before any publication use" (L7-9, L232-236); "the search has NOT been re-run for this specific object" (L208).
- f2. "Consistency INSIDE the recursion (STAR-3 ... class built, never measured) is the named next construct" (L221-225). Not picked up inside this document (the companion product-measure-frontier.md, section 1 of this report, measures STAR-3 margins at L259-282 there).
- f3. "Attribution at m19 (consistency alone vs composition at width 33) not run." (L226; also L197-199). Picked up by C2 (L38-46).
- f4. W*_indep(19) "is 35 or 36 ... the deciding run at 35 was resource-starved" (L194-196); section 0 states "W*_indep(19) = 36" (L41) without describing the run at 35.
- f5. Consistent-only W* at machine 19: "not computed (r23 stopped at m17)" (L190-191). C2 gives a consistent-only certificate at width 33 but no threshold.
- f6. "23 -> 29 ... NOT DECIDED (run starved by box-wide memory exhaustion at iteration 1 ...)" (L175-179). Picked up by C4a (L64-65).

### g. CONSTRUCTION ARGUMENTS

- g1. "f(r) ... satisfies f <= open pointwise, so every fully blocked window satisfies [THE ROW]" and "The row is valid, so every certificate remains a proof of F(M) <= W." (L109-115). Complete.
- g2. "the row is NOT a moment functional of the coverage indicators - its n_ij carry sub-machine survivor counts - so the uniform-product-measure vacuity argument does not apply to it." (L116-118). Stops at E4 (L148: "loses it at m41") and C4a (L69-73: no new rung).
- g3. E1: "CRT makes the phases independent, so max of the sum = sum of the maxes; all recoverable slack is in the pair term" (L132-134). Marked HELD.
- g4. E3: "(q_i q_j > W kills them)" - why at least two thirds of the i>=1 pair tables are identically zero (L139-142). Marked HELD.
- g5. E5: "the residual worst-casing inside n_ij (each pair term privately minimises the lower gears' phases) is the same consistency failure one level down" (L151-153). Stops at L221-225: STAR-3 "class built, never measured".
- g6. "the uniform product measure satisfies every degree-2 cut from machine 29 on, so it is VACUOUS there - consistency buys width, not machines" (L92-94).
- g7. C4: "the consistency links are sums that rounding does not preserve" ... "a global point ... whose degree-2 marginals come from one distribution and therefore satisfy every consistency link at every level" (L77-83). Complete as stated.
- g8. C1: "The gain is exactly linear in W and Pi(y) is positive at every machine, while Delta grows strictly sublinearly (measured ...), so EVERY machine has a finite threshold" (L29-32). Rests on the measured doubling factor (L30-31).
- g9. "the required budget ratio B(y)/F(y) ... means any vehicle must be NEAR-TIGHT EVERYWHERE" (L128-130).

---

## 5. docs/novel/renewal-ladder.md (lines 1-142, whole file)

### a. OBJECTS

- a1. Machine M = "gears (primes) 5 <= q <= y, period P = prod q, slot k exposed iff k != +-6^{-1} (mod q) for all gears" (L27-28).
- a2. Qualifying value set V(q') = "{v in [1, F(M)] : v mod q' in {0, 2c, -2c}} (the necessary residue condition for a merge-chain interior gap)", c = 6^{-1} mod q' (L28-30).
- a3. X = "{0, v_1, v_1+v_2, ..., v_1+..+v_m} (the m+1 opening offsets)" for a gap tuple (v_1..v_m) in V^m (L30-31).
- a4. Y = any chosen subset of the interior offsets to re-block; W'(X, Y) = {k mod P : X exposed, Y blocked} (L33-36, L41).
- a5. c_q(O) = "#{r mod q : r + o avoids both teeth of q for all o in O}" ("Lateral's multi-lag c_q") (L38-39).
- a6. run_m(M) and p_j = run_{j-2}/ngaps (L41, L50).
- a7. The ladder: nested Y, "a monotone ladder from the exposure bound (no points) down to the exact count (all points), with cost 2^(number of points)"; s = points per gap; "s = 0 (Y empty) is R32's exposure bound"; "Positions are chosen in balanced-bisection order so the rungs are nested" (L21-23, L45-46).
- a8. ZERO CERTIFICATE: "A total below 1 ...: no qualifying run of that depth exists anywhere in the period" (L46-47).
- a9. The "renewal" condition: the dropped "requirement that nothing between them is exposed" (L15-18).
- a10. The requirement: "(D) via the suppression law", which "still contains the fitted constant lambda" (L5-6).

### b. EXACT LAWS

- b1. #{k mod P : X exposed, Y blocked} = sum over T subseteq Y of (-1)^|T| prod_q c_q(X u T) (L35-36). PROVED (L97-99).
- b2. run_m(M) <= sum over tuples in V^m of #W'(X(tuple), Y) "for every choice of Y, monotone improving as Y grows (nested Y), equal to the exact count when Y = all interior offsets, and computable WITHOUT constructing the period" (L41-44). Status "PROVED (validity of every bound in the ladder - elementary inclusion-exclusion plus CRT)" (L3-4); proof L95-101.
- b3. Asserted: "Every #W' >= 0"; "every rung >= the exact census count at machines 19, 23, 29, 31" (L101-103).
- b4. Machine 23, j=6 (q'=29): "exposure s=0 gives p_6 <= 4.3e-3 (short x29 of the requirement 1.5e-4); s=3 gives 4.5e-6, s=5 gives 5.0e-7 - CLEARS x300. Exact: 0. One tuple survives the ladder: (10,29,10,10)." (L52-54).
- b5. Machine 29, j=5 (q'=31): "s=0 3.6e-2 (short x2.0 of requirement 1.8e-2); s=3 2.1e-3, s=5 2.0e-4 - CLEARS x91. Exact: 8 runs (all permutations of {10,10,21} - the machine's entire k=4 fuel)." (L55-57).
- b6. Machine 29, j=6: "s=5 1.4e-6 vs requirement 2.8e-3 - CLEARS x2000. Exact: 0." (L58). Machine 19, j=5, j=6: "clears (requirement was never binding). Exact: 0, 0." (L59).
- b7. Machine 31 (q'=37): "p_5 <= 1.4e-2 (exact 8.2e-8: 508 runs), p_6 <= 2.8e-3 (exact 0) - valid but loose." (L60-61).
- b8. Machine 37 (q'=41, period 1.24e12, "NO SCAN EXISTS"): "p_5 <= 3.4e-2, p_6 <= 9.8e-3" (L62-63).
- b9. Tightness above exact: "x40 at machine 29 m=2, x5,249 at m=3, x176,649 at machine 31 m=3"; "the smallest surviving total is 4 (machine 23, m=4, s=5, true count 0)" (L65-70).
- b10. Round-19 measurement cited: consecutive qualifying gaps "drastically rarer than independence predicts (x26-x1400 ...)"; X20: the exposure bound "fell short of the requirement by x2-x29 ... the missing factor is exactly the dropped 'renewal' condition" (L11-18).
- b11. "Three rungs (s = 3 points per gap) already clear the route's requirement at every constrained case, including both cases the exposure bound lost." (L23-25). Measured.
- b12. Cited: "the round-20 exact criterion (constructor R39: max(F2, qualmax_j) <= F + q')" (L116).

### c. UNEXPLAINED REGULARITIES

- c1. "the measured fact that three rungs suffice for the route's requirement" (L91; L23-25): no mechanism given for three.
- c2. Exact survivors are tiny, specific sets: one tuple "(10,29,10,10)" survives the ladder at machine 23 (L54); the 8 exact runs at machine 29 j=5 are "all permutations of {10,10,21} - the machine's entire k=4 fuel" (L56-57). No mechanism given.
- c3. Exact joint counts are 0 at machine 23 j=6, machine 29 j=6, machine 19 j=5 and j=6, machine 31 p_6 (L53-61), while "The ladder proves rate bounds, not absences" (L70).

### d. OWNER'S WORDS

none.

### e. CLOSINGS

- e1. The exposure bound (s = 0) as the anti-correlation supplier: "fell short of the requirement by x2-x29" (L17); at machine 23 "short x29", at machine 29 "short x2.0" (L52-55). Class (i).
- e2. The two cases R32 left open: "(machine 23 j=6, short x28.8; machine 29 j=5, short x2.0) are closed with factors x300 and x91 to spare" (L112-113). Closed positively by the proved bound (L41-44) and measured values; not a refutation.
- e3. Zero certificates at depth: "the 2^|Y| inclusion-exclusion cost bars Y = all interiors, so zero certificates at depth (totals < 1) were NOT reached - the smallest surviving total is 4 ... The ladder proves rate bounds, not absences." (L67-70). Stopped on cost; fits none of (i)-(iv).

### f. LOOSE ENDS

- f1. "Prior-art check: not yet checked" (L7); "Not yet checked (agent without web access this round). Suggested searches: ..." (L139-142).
- f2. "Zero-certification at depth (proving qualmax_j = 0 / Q_j = 0 without a scan) is the named next construct: it needs an exact counter that beats 2^|Y| - the natural candidates are a per-gear transfer DP or Mechanic's COV(M) CRT machinery." (L133-135).
- f3. The fitted constant: "The REQUIREMENT it is checked against ... still contains the fitted constant lambda - that caveat is inherited, not created here." (L5-7); "What remains heuristic in (D) is ... only the order-statistics step (lambda) connecting p_j to the qualifying maximum" (L113-115).
- f4. Machine 31 bounds are "valid but loose" (L61) and the machine 37 bounds (L62-63) are given with no requirement value beside them.

### g. CONSTRUCTION ARGUMENTS

- g1. "keep only the requirement that the run's endpoints be exposed, drop the requirement that nothing between them is exposed - factorises perfectly over the gears by CRT, but fell short of the requirement by x2-x29 (X20: the missing factor is exactly the dropped 'renewal' condition)" (L15-18).
- g2. "a run realising the tuple has all X exposed and ALL interiors blocked, hence all of Y blocked for any Y a subset of the interiors - so the run event is contained in W'(X, Y)" (L95-97). Complete.
- g3. "'exposed at every point of a set O' is a CONJUNCTION over gears, hence CRT-factorises as prod_q c_q(O)" (L98-99). Complete.
- g4. "tightness above the exact count degrades with machine size ... because a FIXED number of blocked points per gap covers a shrinking fraction of growing gaps; and the 2^|Y| inclusion-exclusion cost bars Y = all interiors" (L65-68). Stops at L70: "The ladder proves rate bounds, not absences."

---

## 6. docs/novel/restricted-covering-certificates.md (lines 1-710, whole file)

### a. OBJECTS

- a1. COMPOSED VEHICLE: "minimise the Costello-Watts lower bound f(r) = W - sum_q S_q(r_q) + sum_{i<j} n_ij(r_i, r_j) <= open(r) over the pairwise-consistent (Sherali-Adams level-2) polytope, together with the degree-2 covering cuts at every position of [0, W)" (L49-56).
- a2. RESTRICTED VEHICLE: a machine M, width W, "a set K of HELD gears (a prefix of the gear list) with a phase w_q for each, and a set OP of positions required to be OPEN"; pos = [0,W) minus held-blocked positions minus OP; dom(q) = "{phases r of q : q at phase r blocks no position of OP}"; n^{pos,dom}_ij (L65-75). THE RESTRICTED LP (L77-79).
- a3. (A) THE CASE SPLIT "(OP empty, K = the k smallest gears). Case w is exactly the composed vehicle on the sub-window U_w = [0,W) minus what the held gears block" (L92-94). CASE-SPLIT CERTIFICATE: "a finite family of exact rational dual vectors, one per phase of a held gear, together exhausting the phase space" (L560-562).
- a4. (B) THE WINDOWED STATEMENT "(K empty, OP = {0, a, W} in ambient width W+1) ... a certificate says: MACHINE M HAS NO ADJACENT GAP PAIR (a, W-a)" (L97-99).
- a5. Spectrum-hole instance: "With OP = {0, W} ... a certificate says 'machine M has no gap of size exactly W'" (L269-271).
- a6. The composition of the two restrictions: "prescribe the open positions AND hold a gear's phase" (L278-280).
- a7. STAR-3 LP of cw_consistent.Composed3, "which carries triple blocks (5, q_i, q_j) tied only to the singles" (L104-106).
- a8. Held-gear count k, "a ladder parameter" (L137, L177, L480).
- a9. BASE CUT `sum_i x_i >= 1`; flag `rows_all_base_cut` (L18-20, L381-389).
- a10. LOWEST-BLOCKER IDENTITY as the recursion row; `CaseSplit.lowest6/7` "(a 64-/128-case Boolean decision)" (L24-29).
- a11. Increment law (round-26 derivation block, "THE MANAGER'S INCREMENT LAW"): F(M + q') - F_2(M) <= s_min(q') = min(2u' mod q', (-2u') mod q'), u' = 6^{-1} mod q'; INCREMENT WIDTH W_inc = F_2(M) + s_min(q') (L314-323).
- a12. Realisability witness: `increment_cert_r27.witness_f2` "builds an explicit phase vector by an exact-cover backtrack over the gears (NO PERIOD SCAN)"; `check_witness` "re-checks it by CRT arithmetic on [0, s]" (L345-347).
- a13. Conditional pre-test E_u[f_w] per case (L180-183).
- a14. Verdict kinds: CERTIFIED (exact dual), REFUTED (exact in-polytope primal point), NOCERT/STUCK (undecided), ASYMPTOTE (float reading, "labelled, not a verdict") (L6-8, L410-414, L491-493).
- a15. MIRROR(ws) = ((1 - W - ws) mod q), with reflect(i) = W - 1 - i (L509-511).
- a16. MIXED-k SPLIT: "Refining only the cases that fail" (L528-546).
- a17. `zeta_fast` and `completable_fast` (L614-622).
- a18. Depth-J qualifying window OP = {0, a_1, a_1+a_2, ..., W} ("the depth-2 member of Mechanic's Q*_J family", L653-655).

### b. EXACT LAWS

- b1. SOUNDNESS "(proved, elementary)" of the restricted vehicle (L81-88).
- b2. RELATION TO STAR-3 "(proved)": "'all cases infeasible' implies 'STAR-3 infeasible' and not conversely" (L104-112).
- b3. Kernel: `CaseCert23.D_19_23_case (n) : Machine23.g23 n <= 25 + 23`, "axiom footprint the standard three, no native_decide, no census hypothesis and no period anywhere in the derivation" (L12-16).
- b4. "EVERY CERTIFIED CASE OF THE THREE LADDER RUNGS ON DISK USES ONLY THE BASE CUT (rows_all_base_cut, asserted for 5 + 35 + 35 cases ...)" (L18-21).
- b5. Recursion row = lowest-blocker identity, "sum_a |A_a| >= |pos| + sum_ab n_ab", formalised as CaseSplit.lowest6/7 (L24-29).
- b6. "n_ab is ZERO for 96.4% of the gear-index-1 columns at 29->31 (1,972 of 54,145 over the 35 cases)"; per-case check "from 9m01 to 4m10 solo"; 35-case rung "built in 47 minutes wall at two workers" (L30-35).
- b7. RESULT 1, 19 -> 23 at width 48, gear 5 held: |pos| = 29, 29, 29, 29, 28; cols 3381; cert ops 7,525 / 7,687 / 8,095 / 7,873 / 7,497, total 38,677; "ALL FIVE CASES CERTIFY - and at ITERATION ZERO"; case 0 "202/7 < 607/21"; recursion-row weights "yff = 8/21, 8/15, 9/16, 5/13, 1"; margins "451/15 < 452/15, 382/13 < 383/13, 282/7 < 286/7" (L121-135).
- b8. THE LADDER (L142-147), case-split certificates at budget width, "hypothesis-free": 19->23 W 48 held (5) 5 cases 38,677 ops; 23->29 W 63 (5,7) 35 cases 362,049 ops "25 < 26"; 29->31 W 74 (5,7) 35 cases 576,472 ops "92/3 < 94/3"; 31->37 W 95 (5,7,11) 385 cases 8,388,426 ops "32 < 34"; 37->41 W 129 (5,7,11) 385 cases 12,778,058 ops "95/2 < 97/2".
- b9. Stalls at smaller k (measured): "23->29 does NOT certify with one held gear (the LP maximum of the recursion row stalls at 38.316 against the 38 it must beat after 33 cut passes, 0.83% short), 31->37 does not certify with two (40.994 against 40, 2.5%), and 37->41 does not certify with one (86.756 against 78, 11.2%) or two (57.281 against 55, 4.1%)" (L154-158).
- b10. Tight on F: "F(19) <= 25 (107,188 ops), F(23) <= 34 (202,959 ops), F(29) <= 43 (373,775 ops)" with two held gears (L161-163); F(31) <= 58 at k = 3, "385/385 cases, 5,294,517 exact ops", fails at k = 2 "(19 of 35 cases)" (L369-371); F(37) <= 88 at k = 3, "ALL 385 CASES (8,512,816 exact certificate operations, every case at ITERATION ZERO ...)" (L426-429).
- b11. RESULT 2 table of E_u[f_w] at budget widths m41..m53 (L186-195); "NOT ONE CASE has E_u[f_w] <= 0" (L197). Degree-2 side: at machine 41 the unconditional uniform measure "IS completable (n = 11)"; conditional (n = 10, n = 9) "both give moment vectors with an exactly-verified violated degree-2 cut" (L200-204).
- b12. RESULT 3, machine 41 width 129 (L213-216): (5) |pos| 78, 87.0713 -> 86.7556 (10 passes, 855 rows), residual 8.76 (11.2%); (5,7) |pos| 55, 57.6287 -> 57.2808 (12 passes, 692 rows), residual 2.28 (4.1%); (5,7,11) |pos| 46 "CERTIFIED AT ITERATION ZERO, 34,774 ops, 2.1 s". Above the ladder: at k = 3 machine 43's first case certifies (49,699 ops), "machines 47 and 53 stall at 1.7% and 11.6%"; at k = 4 both first cases certify (54,757 and 81,337 ops); "A random sample of eight k = 4 cases certifies 8/8 at machine 47 and 6/8 at machine 53" (L219-223).
- b13. RESULT 4(a), machine 19: "Every span W in [32, 66] and every split a in [1, W-1]: 1,680 cells, of which 413 are killed outright ... and 1,267 carry an exact dual certificate. ZERO refuted, ZERO undecided; 2,760,053 certificate ops"; "F_2(19) <= 31 - and the true value is 31" (L229-236). Machine 23, gear 5 held: "spans [40,68] give 1,537 splits, 368 fully vacuous and 1,151 certified, with 18 left over ... those 18 all certify with gears 5 AND 7 held (1,009,730 ops, 28 s)"; "F_2(23) <= 39, the true value" (L238-242).
- b14. RESULT 4(b): "At span 31 = F_2(19) the vehicle fails on EXACTLY two splits - (10, 21) and (21, 10) - each by an exact in-polytope witness, and certifies the other 22 live splits"; full-period scan (1,616,615 slots): realised adjacent pairs of sum 31 "are exactly {(10,21), (21,10)}" (L243-247).
- b15. RESULT 4(c), machine 19 spans 20..31 against the 221 realised adjacent gap pairs: "NO UNSOUND CELL ANYWHERE ... 109 certified, 94 correctly refuted and 72 killed by gear 5"; "NINE unrealised cells are not certified, all at spans 28 and 30"; four with exact witnesses "(2,26) and (26,2) at row value 107/4 >= 26 with slack 3/4, and (4,26) and (26,4) at row value 28 >= 28 with slack 0"; "Holding gear 5 as well CLOSES THREE OF THE NINE ((2,28), (15,15), (28,2)) and leaves the other six" (L252-263).
- b16. RESULT 5, machine 19: exact gap-value set "{1..18, 20, 21, 22, 23, 25} (period scan)"; "the vehicle certifies 24, 27 and 29 - all genuine HOLES, two of them BELOW F(19) = 25 - and refuses at 22, 23, 25, which are attained" (L271-274).
- b17. RESULT 6, machine 23, span 40, split (2, 38): plain windowed vehicle "after 61 cut passes and 91 s its LP maximum is 39.7689 against the 38 it must beat, a 4.7% residual. With gear 5 held, three of the five cases are VACUOUS ... and the remaining two CERTIFY - in ONE SECOND" (L280-285).
- b18. RESULT 7, rung 41 -> 43, W 134, held (5,7,11): "ALL 385 CASES CERTIFY", 18,649,193 ops, "all 385 from disk"; case (0,0,0) "3523/128 < 1763/64"; "the SMALLEST margin over all 385 cases is 19/100000"; "371 certify at ITERATION ZERO ... and 14 need between 2 and 7 cut passes" (L294-303). "the ladder now stands at TEN rungs" (L310-312).
- b19. RESULT 8, increment width, six literal steps certify (L327-333): 11->13 (s_min 4, F_2 11, W_inc 15, k 1, 5 cases, 4,416 ops); 13->17 (6, 16, 22, k 1, 5, 10,620); 17->19 (6, 25, 31, k 1, 5, 22,409); 19->23 (8, 31, 39, k 2, 35, 203,921); 23->29 (10, 39, 49, k 2, 35, 365,473); 29->31 (10, 55, 65, k 2, 35, 574,172). "W_inc is strictly smaller at every step" (L323). 19 -> 23 "does NOT at W_inc = 39 [at k = 1] - case w = 0 stalls - certifying only at k = 2" (L336-338).
- b20. Realisability witnesses "at machines 11, 13, 17, 19, 23, 29 realise spans 11, 16, 25, 31, 39, 55 - the recorded F_2 values"; machine-19 witness split (10, 21); "the machine-29 witness independently reproduces the project's F_2(29) = 55 with no scan" (L347-352).
- b21. RESULT 8b: pre-registered E3 held (F(31) <= 58 at k = 3); E2 "held where tested: the 29 -> 31 rung at budget width 74, certified at k = 2, re-certifies at k = 3 (385/385, 5,220,357 ops)" (L368-377).
- b22. RESULT 9: "At 19->23 (5 cases) and 29->31 (35 cases) every case certifies at iteration zero, so every row of every certificate is the BASE CUT"; "The degree-2 structure of the vehicle enters these certificates ONLY through the recursion row's n_ij coefficients." (L379-387).
- b23. 2B.1: "SEEDED WITH THE LIFTED DUALS, EVERY CERTIFIABLE CELL CERTIFIES AT ITERATION ZERO"; "A CELL CAN NOW BE PROVED UNCERTIFIABLE"; "THE ROUNDS 26/27 'STALL = BUDGET, NOT REACH' RULE IS NOW A THEOREM WITH A TEST" (L407-416). Measured this round / theorem cited to product-measure-frontier.md section 7.
- b24. 2B.2: "The increment law F(M + q') <= F_2(M) + s_min(q') holds at eleven of twelve testable steps and fails at exactly one: 31 -> 37, where W_inc = F_2(31) + s_min(37) = 68 + 12 = 80 while the true F(37) = 88" (L420-422). At W = 88, k = 3: "in EVERY ONE of the 385 cases the LIFTED POLYTOPE IS EMPTY" (L430-432). At W = 80: "three cases of the k = 2 split ... carry exact in-polytope refutation witnesses (recursion row 36.0606 >= 35, 33.9455 >= 33, 36.7799 >= 36)" (L438-441); with one held gear "V* - |pos| = +9.05 (57.046 against 48)" (L442-444).
- b25. 2B.3 emitted increment certificates (L459-465): min margin 1, 2/3, 1/5, 1, 1/8, 1/384; witness splits (5,6), (5,11), (7,18), (10,21), (5,34), (20,35). GATE "re-verifies all 120 case certificates and all 6 witnesses FROM THE JSON ALONE in 35 s" (L467-471).
- b26. 2C, 31 -> 37 at budget width 95 (L488-496): k = 1 case (0) "V* = 63.7758 >= |pos| = 57 offset +6.776"; k = 2 "26 of 35 NOT certifiable, 22 of them with an EXACT in-polytope point (V* - |pos| from +0.798 to +2.172); 9 certifiable (lifted polytope EMPTY); 4 ASYMPTOTE with no exact witness constructed (a float reading at +0.456, labelled, not a verdict)"; k = 3 "ALL CERTIFIED, every one at ITERATION ZERO off the base cuts alone, 8,388,426 exact certificate ops, margin column min 1/5, max 3". "k = 3 IS THE SMALLEST k THAT CERTIFIES THIS RUNG" (L498).
- b27. MIRROR LEMMA: "reflect(hits(q, r, W)) = hits(q, (1 - W - r) mod q, W)"; V*, |pos| and certificate cost equal on mirror cases. "A LEMMA, NOT A MEASUREMENT", proof L514-517. Gate: machine 37, W = 95, k = 2, "the map preserves BOTH V* and |pos| at ALL 35 cases, and those 35 cases carry only 11 distinct (V*, |pos|) pairs" (L506-521).
- b28. Seventh increment step 37 -> 41 (W_inc = 104): "of the 385 k = 3 cases, 376 certify and 9 are refuted by exact in-polytope points; each of the 9 is split once more on gear 13's phases, and all 117 children certify"; "the 493 certificates prove F(41) <= 104 outright"; "an exhibited machine-37 configuration realising the adjacent pair (2, 88) - phases [0,3,1,6,11,7,15,27,25,18], checked by CRT with no period scan" (L530-539). Cost "385 + 117 = 502 cells against 5,005 for a uniform k = 4 sweep" (L544-546).
- b29. Gate `star_case.py GATE` items 1-7 (L585-600), including "RelaxStar(held=(), open=()) is IDENTICAL to round 25's RelaxCF at machines 11/13/17/19"; soundness check: "at machine 23 (F = 34) width 33 is not certified in any case" (L605-606).
- b30. completable_fast timings: "n = 8, 1.86 s -> 0.02 s; n = 9, 46.45 s -> 0.27 s; n = 11, a call that did not finish in ten minutes -> 16.7 s" (L619-620).
- b31. Cited: "F_2(47) = 134 cost a 529 s transfer scan, superseding a standing range [119,141]" (L648-649).
- b32. Two statements about exactness on the level-2 dictionary at machine 19 both appear: "the vehicle is NOT exact: NINE unrealised cells are not certified" (L255) and "on machine 19 the LP relaxation has NO INTEGRALITY GAP on that family over the range tested" (L569-570), "Measured exact at machine 19 over spans 20..66" (L686).

### c. UNEXPLAINED REGULARITIES

- c1. "Each extra held gear multiplies the case count by that gear and buys roughly a halving of the residual." (L158-159; L218-219: 11.2% -> 4.1% -> certified). Posed as open: "WHY does the residual halve with each held gear, and does it always cross?" (L692-693).
- c2. Iteration-zero certification: all cases at 19->23, 29->31 (L380-381), 31->37 k = 3 (L494-495), F(37) <= 88 (L427); 371 of 385 at 41->43 (L301-303). "the cut loop separated nothing at these widths" (L20-21).
- c3. Thin margins at every rung: "the budget width 134 is only just enough - as at every other rung" (L300-301); 19->23 "width 48 is only just enough" (L134-135).
- c4. Tightness on F itself at five machines (19, 23, 29 at k = 2; 31, 37 at k = 3) (L372-373, L428-429); open at L697-699.
- c5. Windowed vehicle at machine 19: "ZERO refuted, ZERO undecided" over 1,680 cells (L232); at span 31 it "fails on EXACTLY two splits", the two realised ones (L243-247): "IT LOCATES THE MAXIMISER" (L248).
- c6. The nine uncertified unrealised cells sit "all at spans 28 and 30", in mirror pairs plus (15,15), "the self-mirror split, which is exactly the palindromic case Lateral's mirror parity law singles out" (L255-265).
- c7. "the certificate's slack at the increment width collapses from 1 to 1/384 over six steps" (L473-474); column is 1, 2/3, 1/5, 1, 1/8, 1/384 (L460-465).
- c8. "THE TIGHTER WIDTH COSTS EXACTLY ONE HELD GEAR, AND ONLY WHERE THERE WAS ROOM FOR IT TO" (L335-340).
- c9. "The value classes are COARSER than the mirror orbits (orbits of size 4 where the mirror gives 2); that extra coincidence is NOT explained here, and it is not a translation" (L523-526).
- c10. Increment law "holds at eleven of twelve testable steps and fails at exactly one: 31 -> 37" (L420-421).
- c11. At machine 37, W = 88, k = 3 "in EVERY ONE of the 385 cases the LIFTED POLYTOPE IS EMPTY - level-2 consistency alone excludes a fully blocked window of width 88, before the recursion row is consulted at all" (L430-432).
- c12. Spectrum holes at machine 19: certifies exactly the tested holes 24, 27, 29 and refuses exactly the tested attained values 22, 23, 25 (L271-274).
- c13. At 37 -> 41 W_inc: 9 failing k = 3 cases of 385, all closed by one more split on gear 13 (L531-533).

### d. OWNER'S WORDS

none from the human. Recorded for traceability (not the human's): "THE MANAGER'S INCREMENT LAW" (L314-318), "The round-26 derivation block conjectured F(M + q') - F_2(M) <= s_min(q')"; what happened as written: upper half certified at six literal steps (L325-333) and at 37 -> 41 by the mixed split (L528-540), lower half by witnesses (L342-353), and the law "fails at exactly one: 31 -> 37" (L420-422).

### e. CLOSINGS

- e1. Round 25's closing of the composed vehicle's ladder at four rungs (L57-59), class (i) for the level-2 member (exhibited exact feasible points; uniform product measure), is reopened here: "The composed vehicle's ladder is NOT closed at four rungs ... Round 25's refutations remain correct as statements about the LEVEL-2 member; they do not bound the family." (L634-637).
- e2. Round 25's refutation of 37 -> 41: "DOES NOT TRANSFER TO THE CASE SPLIT: that cell is open again for the stronger species" (L205-207); then certified at k = 3 (L147).
- e3. 31 -> 37 at k = 1 and k = 2 (budget width 95): "the smaller ones are REFUTED rather than merely unfinished" (L498-499). Class (i): k = 2 "22 of them with an EXACT in-polytope point" (L489-490); k = 1 by V* = 63.7758 >= 57 (L488). Four k = 2 cases remain "ASYMPTOTE ... labelled, not a verdict" (L491-493).
- e4. 23 -> 29 at k = 1 and 37 -> 41 at k = 1, 2: "does NOT certify" on cut-loop stalls (L154-158, L213-215). The document later says "A stall is an undecided cell." (L483-484); no exact witness for these cells is reported here. Fits none of (i)-(iv).
- e5. Increment width at 31 -> 37 (W = 80): "'no fully blocked window of width 80' is FALSE and no sound method can certify it at any k" (L434-436). Class (i): "three cases of the k = 2 split at width 80 carry exact in-polytope refutation witnesses" (L438-441); F(37) = 88 (L422).
- e6. Increment law at 31 -> 37: "fails at exactly one: 31 -> 37, where W_inc ... = 80 while the true F(37) = 88" (L420-422). Class (i).
- e7. Windowed vehicle exactness below F_2 at machine 19: "the vehicle is NOT exact: NINE unrealised cells are not certified"; four are "genuine INTEGRALITY GAPS of the relaxation, not budget artefacts; the other five stall" (L255-261). Class (i) for the four with exact witnesses; the five stalls unclassified.
- e8. The cut loop as part of the vehicle: "THE CUT LOOP IS NOT PART OF THE VEHICLE" (L393); "Round 28 shows the loop is dispensable." (L397-398). Class (ii) (theorem cited to product-measure-frontier.md section 7).
- e9. 41 -> 43 at W_inc = 117: "NOT REACHED ... Priced, not attempted." (L355-366). Stopped on cost in this document; fits none of (i)-(iv).
- e10. Sweeps above the ladder: "Full sweeps above 37 -> 41 were not run" (L224-225); "The cost is a primorial in the number of held gears, so k = 4 (5,005 cases) is affordable and k = 6 (1,616,615) is not - a NEW KIND OF LIMIT for this project" (L682-684). Stopped on cost.
- e11. Round-26 partial sweep of 41 -> 43: "STOPPED: 157 certified, six stalled at a 45 s/case budget ... A partial sweep, not a rung." (L679-682); finished in round 27 (L291-294).
- e12. Translation as the source of the coarser value classes: "it is not a translation - no ws -> ws + t preserves V* except t = 0 (tested at all 35)" (L525-526). Class (i).
- e13. Round 25's loop objective (a common additive slack): "conflates the coverage rows ... with the recursion row ...; measured at m41 the common slack sat at exactly +0.221818 for six passes" (L623-627). Class (i); replaced.
- e14. A dual certificate for the lower half of the increment law: "is a REALISABILITY statement and no dual certificate can carry it" (L342-344). Closed by argument inside the document; discharged by witnesses instead.
- e15. Constructor's CRT closure at 41 -> 43: "reported as NOT CERTIFIED in round 26, oracle-bound at arity 4" (L308-310). Reported from another lane; no detail here.
- e16. F(31) <= 58 at k = 2: "FAILS at k = 2 (19 of 35 cases)" (L369-370); mode of failure (stall or witness) not stated.
- e17. Plain windowed vehicle at machine 23 span 40 split (2,38): stalls at "a 4.7% residual" (L281-283); resolved by composing with a held gear (L283-285).

### f. LOOSE ENDS

- f1. "Prior-art check: NOT YET CHECKED" (L10, L703); terms to search (L704-710).
- f2. "Whether that exactness is a machine-19 accident or a law is the entry's main open question." (L570-571); "IS THE WINDOWED VEHICLE EXACT ON THE LEVEL-2 DICTIONARY IN GENERAL? ... Machine 23 and above are open." (L685-688).
- f3. "Open, and now sharply posed: WHY does the residual halve with each held gear, and does it always cross?" (L692-696).
- f4. "Is F(M) <= F(M) certifiable at every machine for k large enough?" (L697-699). (The clause "and not at 31" at L698 is followed in the file order by Result 8b, L368-373, which reports F(31) <= 58 at k = 3; and L426-429 reports machine 37.)
- f5. "Open: ... 43 -> 47 and 47 -> 53" (L676-678); "47 -> 53 looks like a k = 5 problem" (L224); machine 53 k = 4 sample "6/8" (L223).
- f6. 41 -> 43 at W_inc = 117: "Priced, not attempted" (L365-366); not picked up later in this document.
- f7. Value classes coarser than mirror orbits: "that extra coincidence is NOT explained here" (L524-525).
- f8. The remaining uncertified cells below F_2(19): "the other five stall" (L261); after holding gear 5, "leaves the other six" (L262-263).
- f9. 31 -> 37, k = 2: "4 ASYMPTOTE with no exact witness constructed" (L491-493).
- f10. "A (D) rung with NO census hypothesis at all is therefore plausibly in reach for the Lean lane, where the rungs from 29 -> 31 on are currently hypothesis-explicit on censuses." (L644-646). The round-27 addendum reports the kernel check at 19->23 (L12-16) and a 29->31 build time (L34-35); kernel status of later rungs is not stated in this document.
- f11. "generalises to it verbatim: OP = {0, a_1, a_1+a_2, ..., W} is a depth-J qualifying window" (L653-659); no depth-J run is reported.
- f12. "Q*_max = F(M + q') (Mechanic's registered conjecture, exact at two anchors): the windowed vehicle computes exactly the quantities that conjecture is about" (L689-691); not run here.
- f13. "If the exactness of Result 4 survives at larger machines, the statement is that the Sherali-Adams level-2 relaxation of a covering problem becomes integral once the ground set is punctured at a prescribed pattern" (L666-669).
- f14. "(15,15) ... the self-mirror split, which is exactly the palindromic case Lateral's mirror parity law singles out" (L263-265); noted, not followed.
- f15. "If the halving is a law, the number of held gears needed at machine y is O(log of the level-2 residual) ... which would turn 'does the vehicle reach machine y' into an explicit arithmetic question" (L693-696).

### g. CONSTRUCTION ARGUMENTS

- g1. SOUNDNESS: "Any actual configuration of M in which the held gears sit at w, every position of OP is open, and every position of pos is blocked, induces a 0/1 point of this polytope ... Restricting the lower gears to their domains only RAISES n_ij (a minimum over fewer phases) and n_ij <= N_ij still holds at the actual tuple, because that tuple's phases are in the domains." (L81-88). Complete.
- g2. "A certificate in EVERY case is a CASE-SPLIT CERTIFICATE of F(M) <= W, because every real window puts the held gears at some phase." (L94-95). Complete.
- g3. "A family of feasible case points always MIXES into a feasible STAR-3 point (completability is convex, and in a case where a held gear blocks the position the moment vector is trivially completable; the row is an average of satisfied rows), but a STAR-3 point does NOT condition into a family of case points, because its conditionals need not be pairwise consistent." (L106-111). Complete.
- g4. "at a real configuration each position contributes d - 1 to sum_{a<b} n_ab because only the lowest blocker can be the a of a counted pair" (L25-27). Complete (kernel, L27-29).
- g5. "n_ab is ZERO for 96.4% of the gear-index-1 columns ... because the single gear below can cover the whole overlap" (L30-32).
- g6. "413 are killed outright (gear 5 has no phase leaving all three required-open positions open)" (L230-231); "Since every adjacent gap pair has both gaps at most F(19), and round 25's composed certificate gives F(19) <= 33, hence F_2 <= 66, this is a COMPLETE SCAN-FREE LP PROOF THAT F_2(19) <= 31" (L233-235). Complete.
- g7. "three of the five cases are VACUOUS (that phase of gear 5 blocks a required-open position, so the configuration is impossible outright) ... prescribing open positions does not merely shrink the obligation, it deletes whole branches of the case split for free" (L283-287).
- g8. "W_inc is strictly smaller at every step, so this is a STRICTLY HARDER obligation than the corresponding (D) rung and is not implied by it." (L323-325); "The OTHER half of the increment law ... is a REALISABILITY statement and no dual certificate can carry it." (L342-344).
- g9. "since a pair column's mask is not a singleton, the cut rows contribute NOTHING to pair columns ... The degree-2 structure of the vehicle enters these certificates ONLY through the recursion row's n_ij coefficients." (L383-387).
- g10. "A fully blocked window of width 87 exists at machine 37 (F(37) = 88), so 'no fully blocked window of width 80' is FALSE and no sound method can certify it at any k." (L433-436). Complete.
- g11. "an exhibited rational point of the level-2 polytope with every block summing to 1, every consistency link exact, every position exactly completable and the recursion row cleared is a proof that no dual certificate exists in that case, however many cuts are generated." (L499-502); "(Widths above 95 are irrelevant to the rung, and G falls with W with the single crossing asserted, so 95 is the easiest width that proves it.)" (L503-504).
- g12. Mirror lemma proof: "i is blocked by q at phase r iff i = t - r (mod q) for a tooth t. The teeth are {u', q - u'}, so t -> -t permutes them." (L514-517). Complete. Stops at L523-526: the value classes are coarser than the mirror orbits, "NOT explained here".
- g13. "The 376 k = 3 tuples and the 117 k = 4 tuples PARTITION prod(Z_5 x Z_7 x Z_11) - each refined 3-tuple carries all 13 phases of gear 13, no tuple is in both roles, and the union is the whole product - so the 493 certificates prove F(41) <= 104 outright." (L533-537). Complete.
- g14. "in the unconditional LP gear 5's blocking is a fractional variable that the adversary spreads; conditioning removes those positions from the obligation outright." (L556-559). Offered as "The reason is structural"; no further working.
- g15. "Each held gear roughly halves the relative residual while multiplying the case count by that gear; the third one crosses." (L218-219). Stops at L692-693: "WHY does the residual halve with each held gear, and does it always cross?"
- g16. "The cost is a primorial in the number of held gears, so k = 4 (5,005 cases) is affordable and k = 6 (1,616,615) is not" (L682-683). Stops there. The mixed split is offered as the change to the cost curve: "(cases at k) + q_{k+1} x (failures at k) rather than the primorial" (L543-544).

---

## 7. docs/novel/saturation-theorem.md (lines 1-132, whole file)

### a. OBJECTS

- a1. F(M): "the machine's largest gap between openings (the paired Jacobsthal object in the 6k+-1 frame)" (L5-6).
- a2. F2(M): "the largest sum of two ADJACENT gaps" (L6); "the maximum over the old gap word of the sum of two adjacent gaps" (L20).
- a3. Chain with k deletions; a k = 1 chain is "a single deleted opening, merging its two adjacent gaps" (L47-50).
- a4. Merge transform and its laps: "each opening of M is deleted in some lap of the merge transform" (L50-51).
- a5. The two regimes: saturated (q - 1 > F(M)) and the consecutive chain (q' = next prime after y, where "one always has q' < F(M)") (L22-23).
- a6. Deletion-spacing lemma (deletion-spacing.md): an interior gap "0 or +-1 mod q and at least 3, hence at least q - 1" (L47-49).

### b. EXACT LAWS

- b1. Theorem (saturation): "Let M be a machine with maximum gap F(M), and let q be a prime coprime to M's period with q - 1 > F(M). Then F(M+q) = F2(M)" (L15-20). Status "PROVED (elementary, from the chain condition and the deletion-spacing lemma); SCRIPT-VERIFIED over 48 pairs with zero violations. Not kernel-checked." (L44-45).
- b2. "F(M+q) >= F2(M) always (a k = 1 chain needs no interior structure)" (L28-29, L74). Stated as elementary.
- b3. "along the consecutive chain (q' = next prime after y) one always has q' < F(M), so the theorem covers far-gear additions only" (L22-24), cited to constructor.md R15.
- b4. Corollary, checked directly: "machine {5, 7} plus any of q = 11, 13, 17, 19, 23, 29, 37, 41, 53 gives F = 21, increment 6 every time" (L60-61; L39-40).
- b5. "F2 is independently computable by search (rust2/src/bin/holegap.rs), validated against the pattern in all seven cases y = 7..29" (L62-64).
- b6. Adjacent kernel material: "proofs/Spectrum.lean (merged_eq, merged_le_spectrum: merged length is a window sum, F(M+q) <= F_{k_max+1}(M))" (L65-66).
- b7. "for every prime q > F(M) + 1 coprime to the period, the paired Jacobsthal value of M+q equals F2(M)" (L81-82).

### c. UNEXPLAINED REGULARITIES

- c1. "along the consecutive chain ... one always has q' < F(M)" (L22-23): stated as always, by citation (R15); no mechanism in this document.

### d. OWNER'S WORDS

none.

### e. CLOSINGS

- e1. The reading "increment ~ q" as a law about q: "it corrected a wrong reading of the measured increment law - 'increment ~ q' is not a law about q but the small-gear regime" (L72-73); "'increment ~ q' is a statement about the small-gear regime only" (L10-11). Class (ii) (the theorem, L15-20) with instance (i) (F = 21 for nine values of q, L60-61).
- e2. Mechanical (residue-free) arguments for the route: "it marks the exact boundary of what mechanical (residue-free) arguments deliver: the same two inequalities that prove saturation above the threshold are vacuous below it (constructor.md X10 - the saturation regime is disjoint from the consecutive chain the route needs)" (L75-78); "the theorem proves alpha = 1 automatically in a regime PROVABLY disjoint from the one the route needs" (L88-89). Class (ii), cited to R15 / X10.
- e3. Lean formalisation: "Lean: not formalised." (L65). Not done, no reason given; class (v).

### f. LOOSE ENDS

- f1. "the saturation equality itself and the deletion-spacing lemma it rests on are paper proofs only" (L67-68).
- f2. "The one-tooth analogue (with the same proof shape) would evaluate ordinary g(P*q) for all large q from the gap word of P" (L82-83; L93-94); "in the ordinary one-class frame the analogous statement looks derivable from Holt & Rudd's machinery with modest effort" (L130-131). Not carried out.
- f3. "gives exact h_2-type values on sparse gear sets (primorial-over-q moduli) for free, a family the computational literature never touches" (L90-92). Not followed.

### g. CONSTRUCTION ARGUMENTS

- g1. "above q - 1 > F(M) no chain of two or more deletions can exist (its interior gap would have to be 0 or +-1 mod q and at least 3, hence at least q - 1 > F(M), impossible), while every adjacent pair of old gaps IS merged somewhere (each opening is deleted in some lap), so the maximum saturates at F2(M) exactly" (L32-35); proof text L47-52. Complete (QED L52).
- g2. "F(M+q) >= F2(M) always (a k = 1 chain needs no interior structure)" (L28-29). Complete as stated.
- g3. "the same two inequalities that prove saturation above the threshold are vacuous below it" (L76-77); "the compliant and the needed regimes are disjoint" (L23-24). Stops at L89: "sharpening where the difficulty lives (the q' < F(M) regime)".

---

## 8. docs/novel/scanfree-certificate.md (lines 1-208, whole file)

### a. OBJECTS

- a1. Requirement (D): "adding one gear to a sieve machine cannot grow its largest gap by more than the gear itself: F(M + q') <= F(M) + q'" (L17-19).
- a2. THE REALISABILITY CSP: "Slot k is blocked by gear q exactly when k = +-u_q mod q, u_q = 6^{-1} mod q. By CRT a slot is the same thing as a phase vector (a_q)_q, a_q = k mod q"; prefix-sum points X = {0, v_1, v_1+v_2, ...}; interior points Y = (0, span) \ X; constraints (open) and (cover) (L32-43).
- a3. The oracle (crt_dict.py): backtracking with "(i) bitmask coverage, (ii) branching on the uncovered point with fewest live options, and (iii) a CAPACITY BOUND" (L49-53).
- a4. THE DICTIONARY: "D_1 = {v : realised}, D_m = {t + (v) : t in D_{m-1}, t[1:]+(v) in D_{m-1}, realised}"; "F_j(M) = max span in D_j" (L59-62).
- a5. Overlap lemma R45: "every contiguous sub-tuple of a realised tuple is realised" (L56-57).
- a6. THE CERTIFICATE: "The counterexample-guided loop over the machine-free system MF_4 (R52)" with the CSP oracle "where round 24 had the dump" (L65-67).
- a7. History abstraction A_4 of R49 (L62-63), "the exact-F engine" chain_a4.py (L11, L135).
- a8. THE TWO-GAP LAW, COVERING FORM: "For every pair (g1, g2) with g1 + g2 > F(M) + q', the system 'the three points 0, g1, g1+g2 open, all g1+g2-2 interior points covered by the gears <= y' is INFEASIBLE." (L164-166).
- a9. Three "machine-free instruments": CAPACITY "(the counting side)"; THE FIRST MOMENT "(independence model, rho = prod (1 - 2/q))"; ASYMPTOTICS (L168-188).

### b. EXACT LAWS

- b1. THEOREM (realisability = feasibility): (v_1,..,v_m) occurs as m consecutive gaps of M = {5..y} iff the (open)/(cover) system has a solution. "Proof: immediate from CRT plus the definition of blocking" (L38-47).
- b2. Oracle exactness gate: decision == (count > 0) "on every gap tuple of arity 1, 2 and 3 at machines 11, 13, 17" against R43's counter, and "against nine published anchors" (L99-105).
- b3. Corpus ladder recovered with no scan, machines 11..37: F = 7, 11, 18, 25, 34, 43, 58, 88 "all == corpus"; F_2 = 11, 16, 25, 31, 39, 55, 68, 90 "all == corpus / Mechanic" (L109-111).
- b4. "the scan-free D_4 is a SUPERSET of the round-24 full-period dumps with ZERO missing tuples (361 / 962 / 3430 dumped, T3-filtered)" at machines 19, 23, 29; "F_1..F_4 = [25,31,35,38], [34,39,50,58], [43,55,65,70]" (L113-117).
- b5. Certificate vs round-24 dump, query for query (L123-126): 19->23 181 queries, bound 48, budget 48, 181/181; 23->29 90 queries, bound 63, budget 63, 90/90; 29->31 955 queries, bound 74, budget 74, 955/955.
- b6. "31 -> 37 CERTIFIED, bound 95 <= budget 95, 3,399 queries, 356 s, oracle time 267 s. No scan and no dumped dictionary exists at this step." (L131-133).
- b7. "A_4 built over the scan-free D_3, D_4 returns F(M + q') EXACTLY at 19->23, 23->29, 29->31 (34, 43, 58), reproducing R49's numbers and, at machine 29, R49's exact system size (3,513 edges)" (L135-138).
- b8. "R58's slack sweep showed the obligation is EXACTLY F_2(M) <= F(M) + q'." (L161).
- b9. CAPACITY: "kills 5 of the 15 over-budget pairs at m23 and 0 of 3 / 78 / 231 / 1128 / 1176 at m19 / m29 / m31 / m37 / m41, with the worst-case ratio climbing 1.33, 0.98, 1.04, 1.11, 1.15, 1.20" (L171-173). Measured exactly (L168-169).
- b10. FIRST MOMENT: "model increment F_2 - F = 5, 6, 9, 11, 12, 14, 16, 18, 19 against q' = 13..43, ratio a flat 0.35-0.48; true increment 4, 5, 7, 6, 5, 12, 10, 2, 12, ratio 0.05-0.39" (L177-180).
- b11. ASYMPTOTICS (first-moment model): "the model increment is ~ log(F)/log(1/(1-rho)), i.e. O(log^3 y) against a budget q' ~ y. Measured decay of incr/q': 0.385 (y=11), 0.103 (1487), 0.047 (5261), 0.0189 (20509), 0.0145 (29917)" (L183-186).
- b12. Round-24 counts: "181, 90 and 955 questions at the three steps"; "machine 31 has 3.34e10 slots, machine 37 has 1.24e12" (L22-24).

### c. UNEXPLAINED REGULARITIES

- c1. The certified bound equals the budget at all four steps (48/48, 63/63, 74/74, 95/95; L123-126, L132); no comment in the document.
- c2. The true two-gap increment stays below q' at all nine machines (true increment 4, 5, 7, 6, 5, 12, 10, 2, 12; ratio 0.05-0.39; L179-180); the first-moment model "gets the two-gap law RIGHT at every machine" (L177-178), with "the missing step" named at L191-193.
- c3. Capacity "kills only pairs with BOTH gaps near F and never the asymmetric ones" (L173-174).
- c4. "Unlike the histogram (X35) and the corridor (X34), which both saturate at 2F, independence does not saturate." (L181-182).

### d. OWNER'S WORDS

none (L199 "Terms for the manager" addresses the manager).

### e. CLOSINGS

- e1. The period-scan route: "the scan route was declared dead at ~170 h per rung" (L24-25); "the per-rung scan vehicle, declared dead at ~170 h for 29->31, is replaced" (L147-148). Closed on cost; fits none of (i)-(iv).
- e2. CAPACITY as supplier of the two-gap law: "NOT a supplier, but not vacuous either" (L174-175). Class (i): "0 of 3 / 78 / 231 / 1128 / 1176 at m19 / m29 / m31 / m37 / m41" (L172). The instrument is labelled "(the counting side)" (L171).
- e3. Turning the first moment into a bound: "the missing step is not a better inequality but an unconditional transfer of that first moment into a bound - which no rearrangement-invariant (X35) and no congruence potential (X32) can perform. That is exactly the extreme-value control of Wall V, now with its scale named." (L191-195). Class (ii) by citation (X35, X32), ending on the project label "Wall V".
- e4. Histogram (X35) and corridor (X34): "both saturate at 2F" (L181-182). Cited closings, class (ii) by citation.

### f. LOOSE ENDS

- f1. "Prior-art check: NOT YET CHECKED (section 6)" (L13); "Not yet checked (agent without web access). Terms for the manager: ..." (L199-208); "Classical shadow to check" (L89-93).
- f2. "an unconditional transfer of that first moment into a bound" (L192-193): named as the missing step; nothing later in the document.
- f3. "every deletion the certificate makes is a small, independently checkable arithmetic refutation - the shape a kernel proof wants" (L153-154); no kernel proof of this certificate is reported here.
- f4. "the ladder is self-propelling" (L150-152); the document runs it through 31 -> 37 only (L131-133), and the exact-F engine through 29 -> 31 only (L135-138).
- f5. The 31 -> 37 run has no independent gate: "No scan and no dumped dictionary exists at this step." (L133); gates against dumps cover "the first three" steps (L4-5).

### g. CONSTRUCTION ARGUMENTS

- g1. "By CRT a slot is the same thing as a phase vector ... k + i is blocked by q iff a_q = +-u_q - i. The period never appears; only pi(y) - 2 variables with domains of size <= q do." (L33-47). Complete (QED L47).
- g2. Capacity bound: "if the unassigned gears cannot cover the still-uncovered points even at their individually best phases, the node is dead" (L51-53).
- g3. "Every deletion is licensed by an exhaustive refutation, so the running bound is an upper bound on F(M+q') at every stage, and an UNDECIDED query (node budget exceeded) deletes nothing." (L68-70). Complete as stated.
- g4. "the input each rung consumes is only (y, q', F(M)), and F(M) is itself an output of the previous rung (A_4 over the previous dictionary), so the ladder is self-propelling" (L150-152). Stops at the last step run (31 -> 37, L131-133).
- g5. "the two-gap law is comfortably true for a FIRST-MOMENT reason with a polylog-vs-linear margin, and the missing step is not a better inequality but an unconditional transfer of that first moment into a bound" (L190-193). Stops at L194-195: "That is exactly the extreme-value control of Wall V".

---

## 9. docs/novel/spectrum-bound-on-L.md (lines 1-153, whole file)

### a. OBJECTS

- a1. Word: "the gaps between the deleted openings, each of which must be 0 or +-d' modulo the new gear q', with the two nonzero classes strictly alternating" (L9-11).
- a2. L(M) = "the length of the longest such word that is actually realised in M" (L11-12); "it equals A_kill - 1 and J_max - 2 (kernel-checked, proofs/WordLegal.lean, R89)" (L31-32).
- a3. Hypothesis (B): "L(M) <= c_B for an absolute constant c_B" (L98; L12-13).
- a4. Notation: q' = nextprime(y); u "the small representative of 6^{-1} mod q'"; d' = 2u; a = d', b = q' - a "(so a + b = q' and 3a = q' -+ 1)"; a_min = min(a, b); G = F(M + q'); p padded letters (0 mod q'), n = m - p nonzero letters; T = floor((G - 2)/q') (L17-21).
- a5. T3: "the tooth-transition condition ... says the nonzero-class letters strictly alternate, padded letters being transparent" (L54-56).
- a6. THE ATTAINMENT THEOREM R68: "If consecutive openings x_0 < ... < x_J of M have a legal middle-gap word then x_J - x_0 <= F(M + q')." (L66-68).
- a7. EXPCAP (Constructor R100): "exposure at word length m is decided by the gears <= 2m + 2" (L42-43).
- a8. c_A (constant in "G <= F_2(M) + c_A L"), eps of a letter, (A) and (A-pad) (L104, L117-121).
- a9. "Jacobsthal-square condition F(M) <~ q'^2/8" (L114).
- a10. The tooth-counterfactual family (165,584 rows) (L92-93).

### b. EXACT LAWS

- b1. (SIMPLE) "L(M) <= 2T + 1, and, letter-aware, L(M) <= 2T + 1 - p" (L23). Status "PROVED (paper), SCRIPT-VERIFIED at 12 corpus machines and 165,584 counterfactual machines" (L3-4); proof L49-82.
- b2. (PARITY) "L(M) <= max( 2T, 2*floor((G - 2 - a_min)/q') + 1 )" (L24). Same status.
- b3. "L(M) <= 2 F(M+q')/q' + 1" (L26).
- b4. (*) span(word) >= p*q' + floor(n/2)*q' + [n odd]*a_min (L64); (**) span(word) <= G - 2 (L73).
- b5. R68: "proved; Constructor R68 = R46's Kleene-star identity, verified exactly at eight steps" (L66-67). T3 "kernel-checked as part of R89's word reduction" (L54-55).
- b6. "STATUS. Unconditional given R68 (proved) and T3 (kernel-checked)." (L84).
- b7. Script gates: "corpus (173 assertion gates)"; "family (22 gates) checks (SIMPLE), (PARITY) and the padded-aware form at every one of 165,584 rows of the tooth-counterfactual family - zero violations, including the family's L = 5 member, where (PARITY) equals 5 exactly" (L88-94).
- b8. EXPCAP "exceeds the true L by 16 and 18 at m37 and m53, where the spectrum bound gives 5 at both" (L44-45).
- b9. Closure: "G <= F_2(M) + c_A L and L <= 2(G-2)/q' + 1 ==> G <= ( q'(F_2 + c_A) - 4 c_A ) / ( q' - 2 c_A ) for q' > 2 c_A", which "for c_A = 4 delivers the increment inequality (D) ... whenever 8 F(M) <= q'^2 - (F_2(M) - F(M) + 12) q' + 16" (L104-109).
- b10. "Measured at the corpus, this holds at 8 of the 13 steps m11..m59 - failing only at the five small ones ... F divided by the right-hand side falls from 0.87 at m41 to 0.57 at m59"; "the corpus sitting at F/q'^2 = 0.038 .. 0.052 throughout" (L111-115).
- b11. "c_A = 4 is measured on LITERAL letters only; the padded letter at m31 has eps = -17 (Constructor R101/C6, the F_3-wall event), and with c_A = 17 the closure needs q' > 34 and is vacuous where it applies." (L117-119).
- b12. The bound "is TIGHT at m11, m13 and m29, and at 13-87% of counterfactual machines" (L138-140).
- b13. "the counterfactual family reaches L = 5 where the real machine has 2" (L100-101).

### c. UNEXPLAINED REGULARITIES

- c1. "the corpus sitting at F/q'^2 = 0.038 .. 0.052 throughout" (L115); "measured, the corpus is a factor 2.4-3.3 inside it" (L135-136). No mechanism.
- c2. "c_A = 4 is measured on LITERAL letters only" (L117): a measured constant.
- c3. The real machine's L is 2 while the counterfactual family reaches 5 (L100-101).
- c4. "the margin grows: F divided by the right-hand side falls from 0.87 at m41 to 0.57 at m59" (L112-113).

### d. OWNER'S WORDS

none.

### e. CLOSINGS

- e1. Hypothesis (B) as an absolute constant: "Lateral's round 30 showed it is not structural (the counterfactual family reaches L = 5 where the real machine has 2). The bound replaces (B) with a theorem" (L99-101); title "O(F/q'), not O(1)" (L1). Class (i), on a counterfactual-family instance (not a real machine).
- e2. EXPCAP as the bound on L: "exceeds the true L by 16 and 18 at m37 and m53" (L44-45). Class (i).
- e3. The closure of (D) with the padded letter included: "with c_A = 17 the closure needs q' > 34 and is vacuous where it applies. The closure is therefore conditional on (A) holding with a small constant over the whole chain, which is exactly Constructor's open (A-pad)." (L118-121). Class (i): "the padded letter at m31 has eps = -17" (L118).
- e4. The residual condition: "of the same order as the best known upper bounds for the Jacobsthal function of a primorial (which are quadratic in y), but needs an explicit constant below 1/8 ... Any explicit quadratic Jacobsthal bound with a good constant would close the gap." (L133-137). Class (iii).

### f. LOOSE ENDS

- f1. "Prior art: not yet checked." (L4); "Not yet checked (agent has no web access). Terms a check should try: ..." (L144-153).
- f2. "Constructor's open (A-pad)" (L120-121).
- f3. The Jacobsthal-square condition "F(M) <~ q'^2/8" (L114) with "an explicit constant below 1/8" needed (L135).
- f4. The closure "fail[s] only at the five small ones, where q' is too close to 2 c_A" (L111-112); nothing further on those five steps.

### g. CONSTRUCTION ARGUMENTS

- g1. "the nonzero-class letters strictly alternate, padded letters being transparent. Hence in any legal word, consecutive nonzero letters lie in opposite classes, so any two consecutive nonzero letters sum to at least a + b = q'" (L55-57), giving (*) (L60-64). Complete.
- g2. "A realised legal word of m letters occupies m+1 consecutive openings; take one further opening on each side to get the window x_0 < ... < x_{m+2}, whose m middle gaps are exactly the word. Hence before + span(word) + after <= G, before, after >= 1" (L68-73). Complete given R68.
- g3. "Combining (*) and (**): p + floor(n/2) <= (G - 2)/q', and since the left side is an integer, p + floor(n/2) <= T. Then L = n + p <= ... <= 2T + 1" (L75-82). Complete.
- g4. "The 'sum to exactly q'' step is special to the twin-tooth pair {+6^{-1}, -6^{-1}}: the pair of legal gap classes is +-2*6^{-1}, and those two smallest values are complementary mod q' by construction, not by accident." (L36-38).
- g5. "because it is linear in G = F(M + q'), it can be substituted back into R99 without circularity" (L101-105). Stops at L117-121 (the padded letter, eps = -17; "conditional on (A) holding with a small constant over the whole chain").
- g6. "No use is made of the cover half of the realisability CSP, of phase saturation, or of any property of the gears of M beyond 'openings are distinct integers'." (L84-86).

---

## 10. docs/novel/spectrum-depth-certificate.md (lines 1-268, whole file)

### a. OBJECTS

- a1. Q*_J(M; q'): "the word-legal J-window maximum (defined in per-j-window-analogues.md)" (L17-18).
- a2. F_j(M): "the j-th spectrum value (max sum of j consecutive gaps)" (L18-19).
- a3. J_max(M) = "the largest J with a word-legal J-window ( = A_kill(M) + 1 )" (L21).
- a4. The spectrum-plus-depth certificate: "how long a run of j consecutive gaps can be (its spectrum F_j), and how deep a merge can go at all (one emptiness certificate)" (L12-14).
- a5. Upward-closed emptiness of word-legal windows (L35-38).
- a6. THE DELETION-LADDER CAP: F_j(M) <= F(M + {the next j-1 primes}) (L116-119).
- a7. THE HYPOTHESIS LEDGER: "H1 merge law + T2/T3; H2 the attainment theorem; H3 Q*_J <= F_J; H4 upward-closed emptiness; plus the three F_J(43) values and A_kill(43 -> 47) = 3" (L112-114).
- a8. margin(M -> q') = F(M) + q' - F_{A_kill(M -> q') + 1}(M) (L161).
- a9. SUBADDITIVITY ceiling "F_{a+b} <= F_a + F_b" (L152).
- a10. "fuel census" / shallow steps: "it certifies exactly the steps whose fuel census is shallow" (L175-176).
- a11. Mechanic's screened superset of realised 3-tuples (L47-49); the overlap-filtered candidate set of 5-tuples (L87-89).
- a12. The machine-47 maximiser "exhibited as a SLOT, not a phase vector" (L153-156).

### b. EXACT LAWS

- b1. THEOREM (spectrum-plus-depth certificate): F(M + q') <= max_{2 <= J <= J_max(M)} F_J(M) (L23-27). "PROVED from R68 + two elementary lemmas" (L207); proof L29-40.
- b2. R68's attainment theorem "(proved both ways, round 22; verified at eight steps): F(M + q') = max_J Q*_J(M; q')" (L31-32).
- b3. "Q*_J <= F_J by definition" (L33-34).
- b4. "Emptiness is upward closed" - "PROVED (one line from T2/T3)" (L35-38, L208).
- b5. Ninth rung inputs (L46-52): F_2(41) = 103 EXACT; F_3(41) <= 117 upper bound; F_4(41) = 118 EXACT ("Mechanic, round 27, first computation, 602 core-s"); Q*_5(41) = -inf ("every word-legal 5-window candidate refuted, by phase saturation or by an exact CRT decision, zero undecided"; SCRIPT-VERIFIED, L209). "F(43) = max_J Q*_J <= max(103, 117, 118) = 118 < 134"; "(D) AT 41 -> 43 IS CERTIFIED, margin +16" (L54-56).
- b6. "A_kill(41) = 3 exactly - Q*_5(41) = -inf gives <= 3, R45's realised padded 2-words give >= 3" (L61-62). SCRIPT-VERIFIED (L210). "F(43) <= 118 (... the true value is 103)" (L60-61).
- b7. Nine-step table (L69-78), SCRIPT-VERIFIED (L212): bound/budget/verdict 16/20 +4; 23/28 +5; 28/37 +9; 38/48 +10; 50/63 +13; 85/74 FAILS -11 (29->31); 92/95 +3; 105/129 +24; 118/134 +16. J_max = 3, 3, 3, 4, 3, 5, 5, 4, 4.
- b8. "F_5(29) = 85" first computation; "the m29 spectrum is now 43, 55, 65, 70, 85"; "(428 tuples of sum > 84) ... every larger candidate refuted, 0 undecided"; "The four maximisers are two mirror pairs - (27,3,7,30,18), (30,4,3,30,18) and their reverses" (L86-92). SCRIPT-VERIFIED (L211). "F_5(29) = 85 but Q*_5(29) = 55" (L81).
- b9. Tenth rung (L100-107): F_2(43) = 116, F_3(43) = 125, F_4(43) = 132, "EXACT, unconditional"; J_max(43) = 4; "F(47) <= max(116, 125, 132) = 132 < 150"; "(D) AT 43 -> 47 IS CERTIFIED, MARGIN +18".
- b10. DELETION-LADDER CAP "(proved, three lines)"; "At m43: F_2 <= F(47) = 118, F_3 <= F(53) = 145, F_4 <= F(59) = 161." (L116-120).
- b11. Price of the independent version: J = 2: 812 candidates, 614 survive phase saturation; J = 3: 18,068 / 7,948; J = 4: 130,983 / 29,510; "TOTAL 38,072 exact CRT decisions at a measured 30-46 s per instance at a 300,000-node budget, at which budget only about a quarter are decided at all" (L134-140).
- b12. Eleventh rung: "A_kill(47 -> 53) = 5 EXACT (the project's only 5-chain), so J_max(47) = 6, and F_6(47) = 177 EXACT and unconditional vs budget F(47) + 53 = 171 FAILS by 6" (L145-148). Witness: "machine 47, k = 46,615,676,895,423,125, seven consecutive openings at offsets [0, 42, 70, 103, 107, 115, 177], gap word [42, 28, 33, 4, 8, 62], all 171 other slots of the span blocked, re-checked at machine 47 from the definition" (L153-156). Status "script-verified, exact integers, exhibited witness" (L189).
- b13. Margins sorted by A_kill (L165-168): A_kill = 2: +5, +9, +13; A_kill = 3: +10, +16, +18, +24; A_kill = 4: -11 (29->31), +3 (31->37); A_kill = 5: -6 (47->53). "EVERY A_kill <= 3 STEP CERTIFIES" (L170).
- b14. Measured increments F_{J+1} - F_J: "m37 [2,7,8,8,7], m41 [12,7,8,10], m43 [13,9,7], m47 [16,11]"; budget gain q' - q'_prev "4 to 6 at this end of the ladder" (L172-175).
- b15. "R68's attainment theorem plus the corpus value F(53) = 145 gives max_J Q*_J(47) = 145 <= 171, margin 26" (L181-182).
- b16. "F_J is non-decreasing in J" (L158-159); "F(47) = 118 <= F(43) + 47 = 150; F(53) = 145 <= 171" (L223-224).

### c. UNEXPLAINED REGULARITIES

- c1. Word-legality "is doing thirty units of real work" at 29 -> 31 (F_5 = 85, Q*_5 = 55; L81-82) and "32 units of work" at 47 -> 53 (L182-183). Sizes reported, no mechanism for them.
- c2. A_kill "is arithmetic-selected and not monotone (C10)" (L176): the values 2, 3, 4, 5 per step are given, their selection is by citation only.
- c3. Level increments of the F ladder "7-16 units" (L172-174): measured lists, no law.
- c4. Maximisers come as mirror pairs (L90-92); attributed to "Lateral's mirror theorem".
- c5. "the single +3 squeaker" at 31 -> 37 (bound 92, budget 95; L76, L170-171).

### d. OWNER'S WORDS

none.

### e. CLOSINGS

- e1. The criterion at 29 -> 31: "FAILS -11" (L75); "there F_5(29) = 85 but Q*_5(29) = 55, thirty under the spectrum" (L81-82). Class (i).
- e2. The criterion at 47 -> 53: "does NOT certify ... F_6(47) = 177 ... vs budget ... 171 FAILS by 6" (L145-148), with exhibited slot (L153-156). Class (i). Scope as written: "This is a scope statement, not a refutation" (L177-178); "it will fail again at the next A_kill >= 4 step" (L177).
- e3. Rung ten as an independent bound on F(47): "So rung ten is not a logically independent bound on F(47) - and neither is any rung below m59, since the corpus knows F outright there." (L123-125). Class (ii): the deletion-ladder cap (L116-123). "Recording this is the round's correction to the round-28 framing, which did not separate the two claims." (L127-128).
- e4. The independent version of rung ten: "That is the number, and it is why the independent version was not bought this round." (L140-141). Stopped on cost; fits none of (i)-(iv).
- e5. R31's heuristic depth correction ("corrected flatness": F_j - F <= q' + lambda(j-2)L): "the correction is not needed" (L194-195). Class (ii) (the theorem, L23-40).
- e6. The CEGAR loop at 41 -> 43: "left open by R72 (round 26), R79 (round 27) and by this round's own CEGAR attempt" (L57); "the loop was reconstructing the spectrum bound edge by edge from a 1.7M-state abstraction, while the actual missing fact was a single yes/no question about depth 5" (L230-232). Replaced; no refuting instance.
- e7. Project item O7: "This closes the project's open item O7 without needing F_3(41) exactly." (L62-63). Closed positively (A_kill(41) = 3).
- e8. The "8 of 9, one exception" reading of section 1.2: "reads as an exception because eight of the nine steps happen to have A_kill <= 3 or a large q'" (L178-179). Class (i) (margin table sorted by A_kill, L165-168).

### f. LOOSE ENDS

- f1. "Cheapest next test of the reading: 53 -> 59, where A_kill = 4, J_max(53) = 5, budget F(53) + 59 = 204, and F_4(53), F_5(53) are not on record." (L184-185).
- f2. The independent (cap-free) version of rung ten "was not bought this round" (L140-141).
- f3. F_3(41) is only an upper bound, "<= 117" (L47-49).
- f4. "it will fail again at the next A_kill >= 4 step" (L177): a prediction with no test in this document.
- f5. "project items O7 (closed) and O2" (L239): O2 is named, not described.
- f6. "Hagedorn 2009 ... NOT OBTAINED (two HTTP 403s, re-tried 2026-09-03)" (L259).
- f7. Section 4 (round-28 text) says "53 -> 59 decided by Mechanic in round 27" (L224) while section 1.4 names 53 -> 59 as the next test of the criterion with F_4(53), F_5(53) "not on record" (L184-185).

### g. CONSTRUCTION ARGUMENTS

- g1. "a word-legal J-window IS a window of J consecutive gaps of M, so its span is at most the j = J spectrum value" (L33-34). Complete.
- g2. "deleting either flank of a word-legal J-window leaves a word-legal (J-1)-window - the surviving middles are a sub-sequence of the old ones, so T2 holds pointwise and T3's nonzero-class alternation is inherited. Hence if no word-legal J_0-window exists, none exists at any J >= J_0" (L35-38). Complete.
- g3. "a superset of the realised 3-tuples, so its max is an upper bound on F_3" (L48-49).
- g4. "a realised 5-tuple has both of its 4-sub-tuples realised, so Mechanic's exact 4-tuple census gives an overlap-filtered candidate set" (L87-88).
- g5. Deletion-ladder cap: "by CRT some translate x + t.P(M) has x_i + t.P(M) = c_i mod q'_i for every interior i at once, so every interior opening is killed and F_j(M) <= F(M + {the next j-1 primes})" (L117-119). Complete; its consequence stops the rung's independence at L123-126.
- g6. "The criterion ... discards legality, and at one step in nine that costs too much." (L82-84).
- g7. "Since F_J is non-decreasing in J, the criterion's margin at a step is exactly ..." and "one extra unit of A_kill admits one more level of the F ladder, which costs 7-16 units ..., while the budget gains only q' - q'_prev, which is 4 to 6 at this end of the ladder" (L158-175). Stops at L175-177: "the honest scope of the criterion is 'it certifies exactly the steps whose fuel census is shallow' ... it will fail again at the next A_kill >= 4 step".
- g8. "what is needed is that the depth RANGE terminate, which is a combinatorial fact about the two-tooth alternation and can be certified with no census" (L195-197).

---

## 11. docs/novel/suppression-law.md (lines 1-305, whole file)

### a. OBJECTS

- a1. Slot frame: "slot k stands for the pair (6k-1, 6k+1), the 'machine' M(y) is the set of gears (primes) 5..y, gear q blocks the slots k = +-(6^{-1} mod q) (mod q), and the surviving slots ('openings') form a periodic pattern whose gaps are the object of study" (L11-14; L31-33).
- a2. F_j(M) = "max over the period of the sum of j consecutive gaps (the gap spectrum); F = F_1" (L34-35).
- a3. QUALIFYING-SIZE gap: ">= 2u'", u' = round(q'/6), "the interior-gap floor: an interior gap of a merged run must be >= 2u', a proved theorem of the project" (L36-38).
- a4. j-window, its INTERIOR ("the j-2 middle gaps"), and "the window QUALIFIES iff every interior gap is qualifying-size" (L39-40).
- a5. p_1 = "density of qualifying-size gaps in the period"; p_j = "fraction of j-windows that qualify"; L = ln(1/p_1); lambda = "the exponential scale of the window-sum tail (fitted; 2.73 at machine 29 ...)" (L41-44).
- a6. qualmax_j = "max window sum over QUALIFYING j-windows (equivalently Q_j, the qualifying spectrum at threshold a = 2u')" (L45-46).
- a7. R(g) = "P(both gaps at separation g qualifying)/p_1^2" (L56).
- a8. suppression(j) = F_j - qualmax_j (L67).
- a9. The extremal shape: "two near-maximal flanks with the machine's smallest gaps interior" (L75-76).
- a10. Suppression-corrected flatness: "F_j(M) - F(M) <= q' + lambda*(j-2)*L for every j >= 2" (L82-83).
- a11. ADJACENT-GAP EXCLUSION LAW (lateral r20) (L130-133).
- a12. Qualifying-gap partial map A_V and its nilpotency index (L277-279).
- a13. The exact one-step transfer matrix on gap values (L280-282).
- a14. The exact criterion "max(F_2, max_j qualmax_j) <= F + q'" (L296).
- a15. "par trading": "gain per added link = spectrum increment ..., loss per link = lambda*L" (L157-159).

### b. EXACT LAWS

- b1. Statement A (exact censuses): against p_1^(j-2), deficits "x26 at machine 23, j = 4; x6.7 at machine 29, j = 4; x1400 at machine 29, j = 5" (L48-53). Censuses SCRIPT-VERIFIED exact full-period (L124-125).
- b2. Lag-resolved R(g): "at machines 11-17 the lag-1 value is EXACTLY ZERO ..., 0.039-0.638 at machines 19-29; a rebound above independence at lag 2 (up to 1.897); independence restored by lag 4-5" (L56-60).
- b3. "at machine 29, p_5/p_1^3 = 7.1e-4 against the pairwise prediction 2.2e-2 - a further x30" (L60-62).
- b4. Statement B (suppression law): suppression(j) = F_j - qualmax_j ~ lambda*(j-2)*ln(1/p_1); "Observed suppressions 7, 15, 30 against predicted 9.0, 21.7, 42.5 at the three constrained machine-depth cases" (L64-71). Status "MEASURED (not proved)" (L3); "lambda is FITTED"; "The step ... to Statement B's formula is a HEURISTIC (extreme-value reasoning)" (L126-129).
- b5. Statement C (exact exhibition): "Of the 132 windows attaining F_j at machines 19/23/29 (full-period census), ZERO are literal and ZERO are qualifying"; "machine 29, F_5 = 85 at k = 772,741,833: flanks (30,18), interior (4,3,30); machine 23, F_3 = 50: flanks (23,23), interior (4)" (L73-78).
- b6. Corrected flatness "holds at all 15 measured machine-depth pairs (corrected margins 4.7-20.8, bounded, non-growing in j) where raw spectrum flatness F_j - F <= q' fails at 5 of 15" (L83-85).
- b7. Proved fragments: adjacent-gap exclusion law - "three consecutive openings with gaps (g1, g2) are impossible whenever (g1 mod 5, g2 mod 5) is in a listed 6 of 25 classes; complete for 3-point shapes by the completeness lemma"; "The interior-gap floor >= 2u' ... is also a proved theorem." (L130-135).
- b8. lambda 2.73 against "the independently fitted flank order-statistic coefficient 2.77" (L126-127).
- b9. "gain per added link = spectrum increment (5-15), loss per link = lambda*L (4.2, 5.5, 9.0)" (L157-158).
- b10. R32: "independence would clear every constrained case by x170-x201,381" (L161-162).
- b11. Round 20, machine 31 (q' = 37), exact full period: "p_1V = 0.018445; runs of 2/3/4 consecutive qualifying gaps = 502,708 / 508 / 0 against independence 2,118,360 / 39,073 / 721 - deficits x4.2, x77, and an exact zero" (L273-275).
- b12. DEPTH CAPS "(exact, all machines): the longest run of consecutive residue-qualifying gaps is 1 at machines 11-17, 2 at 19-23, 3 at 29, 3 at 31 - equivalently the qualifying-gap partial map A_V is NILPOTENT of index 2/2/2/3/3/4/4 (verified as operator identities ...), and k_max <= index(A_V) at every step" (L275-279).
- b13. Not Markov: transfer matrix "OVER-predicts deep runs by growing factors - x49 at machine 29 depth 3 (predicted 391, exact 8), x4.4 at machine 31 depth 3 (predicted 2,242, exact 508); at size floors the over-prediction grows x4.4 -> x12.6 -> x40 with depth at machine 29"; "P(next qualifying | 1 previous) = 5.5e-3, P(| 2 previous) = 1.8e-4" (L280-286).
- b14. Lag-2 rebound: Markov chain "predicts a rebound (1.27-1.41) but understates the measured one (1.53 at 29, 1.90 at 23); and at machine 31 the measured rebound is GONE (R(2) = 0.71 < 1 vs predicted 1.36)"; "|lambda_2| = 0.55-0.66 across machines 11-31" (L289-294).
- b15. Exact criterion "holds at all seven steps 11->13 .. 31->37 with margins 0.52-0.69 q' at literal steps and 0.19 q' at the padded step 31->37, and the criterion value EQUALS F(M+q') at six of the seven steps (slack 2 at 23->29)" (L295-300).

### c. UNEXPLAINED REGULARITIES

- c1. The deficits themselves (x26, x6.7, x1400; x4.2, x77 at machine 31): "MEASURED, NOT PROVED" (L48-53, L122, L273-275).
- c2. Lag-1 exactly zero at machines 11-17 (L57-58); the proved exclusion law "proves a piece of the lag-1 deficit but not its magnitude" (L133-134).
- c3. Lag-2 rebound above independence, "up to 1.897" (L59), then "GONE" at machine 31 (R(2) = 0.71), "a regime change coinciding with padding onset" (L291-293).
- c4. Statement C: 132 of 132 record windows have the same shape (L73-76).
- c5. Corrected flatness holds 15 of 15 (L83-85), with a fitted lambda.
- c6. "each added link is ~30x more suppressed than the last" (L286-287); "the memory is longer" (L288).
- c7. Depth caps 1, 1, 1, 2, 2, 3, 3 and nilpotency index 2/2/2/3/3/4/4 (L275-279): verified, no mechanism given for the values.
- c8. The exact criterion's value "EQUALS F(M+q') at six of the seven steps (slack 2 at 23->29)" (L299-300).
- c9. "The full chain's spectral gap is stable: |lambda_2| = 0.55-0.66 across machines 11-31." (L293-294).
- c10. Gain per link (5-15) and loss per link (4.2, 5.5, 9.0) "approximately equal, which is why merged records are nearly depth-independent" (L157-159).
- c11. Statement B is "conservative (over-predicting) at depth": 7, 15, 30 against 9.0, 21.7, 42.5 (L69-71).
- c12. Agreement of the two fitted constants 2.73 and 2.77 (L43-44, L126-127).

### d. OWNER'S WORDS

none.

### e. CLOSINGS

- e1. Raw spectrum flatness F_j - F <= q': "fails at 5 of 15" (L85); "round 17's refutation of spectrum flatness" (L151). Class (i). Stated as repaired by the corrected form (L151-153).
- e2. The route's round 8-17 assumption: "Reverses the route's round 8-17 assumption: lemma 1 (F2 - F <= q') is the j = 2 case, and DEEPER cases are the EASIER ones" (L154-156). Reversed on the measured law; no single refuting instance quoted.
- e3. A Markov / transfer-matrix description: "NO fixed-order Markov chain (hence no finite transfer matrix on gap values) reproduces the law; the memory is longer." (L287-288). Class (i): "predicted 391, exact 8"; "predicted 2,242, exact 508" (L282-283). The measurements quoted are for the one-step matrix.
- e4. The lag-2 rebound as structure: "partly a renewal artifact ... at machine 31 the measured rebound is GONE (R(2) = 0.71 < 1 vs predicted 1.36)" (L289-292). Class (i).
- e5. The heuristic order-statistics step: "THE HEURISTIC STEP IS NOW BYPASSED at measured steps" by the exact criterion (L295-301). Bypassed, not proved or refuted; "Statement B's constants remain the asymptotic reading" (L300).
- e6. Proof of the law: "Status: MEASURED, NOT PROVED." (L122); placed under "Wall V (extreme-value control of sieve patterns), the project's named obstruction" (L186-187). Class (iii) (a project label; no refuting instance).

### f. LOOSE ENDS

- f1. "the suppression law is the current working form of (D), and the anti-correlation law is what would make it rigorous" (L176-178). The round-20 addendum points to renewal-ladder.md for "The rate side" (L302-304).
- f2. The magnitude of the lag-1 deficit is not proved (L133-134).
- f3. The machine-31 loss of the lag-2 rebound: "a regime change coinciding with padding onset" (L292-293); nothing further.
- f4. "the memory is longer" (L288): what the memory is, is not stated.
- f5. "a sieve-pattern testbed where those correction terms can be checked exactly, at an extreme threshold no prime data reaches" (L184-185). Not done.
- f6. "Outside the project, if proved: ... an extremal-shape theorem for record windows" (L165-168). Statement C is an exhibition (132 windows), not a theorem.
- f7. lambda is fitted (L43, L126); "Statement B's constants remain the asymptotic reading" (L300).

### g. CONSTRUCTION ARGUMENTS

- g1. "The interior-gap floor >= 2u' forbids exactly that shape, so the record windows are structurally the wrong shape to qualify - the same fact Statement A measures as a rate deficit." (L78-80). Stops at L122 ("MEASURED, NOT PROVED") and L133-134 ("proves a piece of the lag-1 deficit but not its magnitude").
- g2. "at machines 11-17 the lag-1 value is EXACTLY ZERO (two qualifying-size gaps cannot be adjacent there at all)" (L57-58).
- g3. "gain per added link = spectrum increment (5-15), loss per link = lambda*L (4.2, 5.5, 9.0) - approximately equal, which is why merged records are nearly depth-independent" (L157-159). Rests on the fitted lambda.
- g4. "the qualifying-gap partial map A_V is NILPOTENT of index 2/2/2/3/3/4/4 ..., and k_max <= index(A_V) at every step" (L277-279).
- g5. "NO fixed-order Markov chain (hence no finite transfer matrix on gap values) reproduces the law; the memory is longer." (L287-288). Stops there.
- g6. "(D) needs almost nothing: independence would clear every constrained case by x170-x201,381; the needed fact is only 'no >~x170 positive correlation', far weaker than the measured law" (L161-163).
- g7. Folklore stated: "a long gap 'uses up' blocked residues" (L113).

---

## 12. docs/novel/survivor-generator.md (lines 1-243, whole file)

### a. OBJECTS

- a1. The Kleene generator (R46): "F(M + q') = L (x) K* (x) R, where the states are (killed opening, tooth), K carries the legal spacings between consecutive killed openings, and L, R are the two flanking old gaps" (L91-95).
- a2. Letters "a = 2u', b = q' - 2u'" with c = 6^{-1} mod q', u' = round(q'/6); cls(v) = "the class of a spacing v mod q' (0, a, b, or none)" (L101-104).
- a3. The SKIP transition "SIGMA[(i,s),(i+2,s')] = d_i + d_{i+1} whenever cls(d_i) is ILLEGAL out of tooth s (so the opening i+1 SURVIVES gear q'), and cls(d_i + d_{i+1}) is LEGAL out of tooth s with landing tooth s'" (L104-109).
- a4. The survivor-extended generator: L (x) K* (x) (SIGMA (x) K*)^{j-1} (x) R (L113-115).
- a5. History abstraction A_m of R49, "whose entire machine input is the dictionary of REALISED gap m-tuples of M" (L145-146); A_4: "states are realised gap 3-tuples of M, ordinary edges are realised 4-tuples, and SKIP transitions are COMPOSED from two realised 4-tuples" (L192-194); A_5 (L199).
- a6. The two-gap statement as "layer 0": F_2(M + q') <= F(M + q') + q'' (L142-144).
- a7. Kernel objects at 11 -> 13: `gen` ("a bounded walk over 135 bases x 13 free phases"), `gw11`, `walk`, the SENTINEL 999, `no_truncation` (L12-23, L59-61).
- a8. `proofs/DepAudit.lean`: "computes the transitive constant closure of generator_sound ... with eleven POSITIVE CONTROLS that must be reached" (L65-70).

### b. EXACT LAWS

- b1. THEOREM (SURVIVOR IDENTITY): F_2(M + q') = L (x) K* (x) SIGMA (x) K* (x) R, "and more generally F_j(M + q') = L (x) K* (x) (SIGMA (x) K*)^{j-1} (x) R" (L113-115). Status "PROVED (the survivor identity, all j) + SCRIPT-VERIFIED exactly at j = 2 ONLY, full period, at all six scannable consecutive steps 11->13 .. 29->31" (L3-4).
- b2. Kernel, round 25: `theorem gen_zero : gen 0 = 11`, `theorem gen_one : gen 1 = 16`, `theorem no_truncation`; "axiom footprint [propext] alone" (L12-22).
- b3. Kernel, round 26: `theorem generator_sound` - SpectrumBound Machine13.g13 1 11, 2 16, 3 23, 4 26, "i.e. F_1..F_4(13) <= 11, 16, 23, 26 - the exact values - PROVED" (L36-45); ingredients `Gen11.gAt_succ`, `Machine11.opSeq_shift`, `Gen11.walk_sound` (L47-57); "gen 2 = 23 and gen 3 = 26" (L62).
- b4. DepAudit: closure "3,858 constants"; "none of machine 13's fifteen period-scan constants ... is among them" (L65-69).
- b5. "F_2(29) = 55 INDEPENDENTLY CONFIRMED A THIRD TIME"; "Q_J(29; 10) = 55, 65, 68, 71, 71, 71 for J = 2..7" (L75-80).
- b6. "Machine 29's period carries prod (q - 2) = 3*5*9*11*15*17*21*27 = 214,708,725 gaps, not 214,709,355" (L82-84).
- b7. Step table (L178-184), F(M), F_2(M) | F(M+q'), F_2(M+q') | A_4 bound: 11->13: 7, 11 | 11, 16 | 16 EXACT; 13->17: 11, 16 | 18, 25 | 25 EXACT; 17->19: 18, 25 | 25, 31 | 31 EXACT; 19->23: 25, 31 | 34, 39 | 42; 23->29: 34, 39 | 43, 55 | 57; 29->31: 43, 55 | 58, 68 | 93. Columns asserted against the known ladder and Mechanic's pair census (L186-189).
- b8. A_4 "is exact at the first three steps and loose by +3, +2, +25 at the last three; at every step it clears the next step's two-gap budget F(M+q') + q'' (margins +12, +12, +17, +21, +17, +2)" (L195-197).
- b9. "A_5 (realised 5-tuples) RESTORES EXACTNESS at all three steps where A_4 is loose: 39, 55, 68" ("91,708 states / 14,779 + 20,943 edges"); "the plain system (whose A_4 is exact 7/7, R49)" (L199-203).
- b10. COROLLARY: "the two-gap statement is layer 0, one gear down ... the realised-PAIR sub-dictionary of A_m IS F_2(M)" (L142-149).
- b11. "Machine 11's cyclic gap word is 135 letters over 385 slots and gear 13 kills slot residues 2 and 11" (L13-14).
- b12. Cited: "counterexample-guided refinement certifies (D) at 29->31 with 955 realisability queries and NO given integer" (L213-215).

### c. UNEXPLAINED REGULARITIES

- c1. "order m = 5 IS exact for the survivor system at every step tested (39, 55, 68), as m = 4 is for the plain one - the 'one more order per skip' pattern" (L229-231). No mechanism given.
- c2. A_4 loose "by +3, +2, +25" (L195): sizes not explained.
- c3. A_4 clears the next step's two-gap budget at all six steps, margins +12, +12, +17, +21, +17, +2 (L196-197).

### d. OWNER'S WORDS

none attributed to the human. The entry says it answers "the brief 'what machine-independent fact substitutes for the single integer F_2(29) = 55'" (L6-7), author of the brief not stated. Outcome as written: "A_5(23) delivers the literal round-23 integer F_2(29) = 55 with no machine-29 scan" (L204-205).

### e. CLOSINGS

- e1. The two-gap statement as a separate obligation: "is not a separate obligation - it descends to the previous step's dictionary" (L210-212). Class (ii) (the corollary, L142-149).
- e2. Round-25 scope limit: "what is kernel-checked is that the generator COMPUTES these integers, not that it MUST" (L24-25); "[SUPERSEDED IN ROUND 26 - the bridge exists ...]" (L28). Reopened and resolved by `generator_sound`.
- e3. A_4 for the survivor system: "loose by +3, +2, +25 at the last three" (L195); replaced by A_5. Class (i).
- e4. Section 3's gap count 214,709,355: corrected to 214,708,725 (L82-85). Class (i).
- e5. First version of the dependency audit: "passed vacuously because ConstantInfo.value? does not return a THEOREM's proof term in this toolchain" (L71-73). Class (i).

### f. LOOSE ENDS

- f1. "Prior-art check: NOT YET CHECKED" (L8); "Not yet checked (agent without web access). Terms for the manager: ..." (L236-243); "Classical shadows to check" (L168-171).
- f2. "the script verifies j = 2 only - the deeper layers are NOT yet script-checked" (L116-117).
- f3. "whether F_3 needs m = 6 is the next instance, untested" (L231-232).
- f4. Kernel soundness is reported at 11 -> 13 only (L30-31).
- f5. "Polignac (the same automaton with a different letter set)" (L228-229). Not followed.
- f6. "which is what closes an induction that otherwise needs one period scan per rung" (L165-166): the induction itself is not carried out in this document.

### g. CONSTRUCTION ARGUMENTS

- g1. Proof of the survivor identity: "A window of j consecutive gaps of M + q' is exactly a window of consecutive openings of M in which every interior opening is killed by q' except j-1, which survive. All killed openings in the window sit at the SAME q'-phase, so by the two-teeth kill-spacing law ... their consecutive spacings lie in {0, a, b} mod q' with strictly alternating nonzero signs"; "Between the last killed opening of one run and the first of the next there is EXACTLY ONE old opening (any other opening there would itself be killed and would belong to a run, contradicting maximality of the runs)"; "the intermediate opening i+1 survives precisely when d_i alone is NOT a legal transition out of the current tooth, since x_k = ±c forces x_k + d_i = ±c exactly when d_i in {0, ∓2c}"; "Conversely any word accepted by the expression is realised by choosing the CRT copy of q' that kills the required openings" (L119-132). Complete (QED L136); script check stops at j = 2 (L116-117).
- g2. Endpoint relaxation: "enlarging a window with j-1 interior survivors only enlarges the enclosing j-gap window of M + q', so the maximum is unchanged" (L133-136).
- g3. "the 'extra integer' a certificate at step M -> M + q' needs is not an extra hypothesis, it is a projection of the dictionary that same certificate is already querying" (L147-149).
- g4. "the automaton does not grow with j, only the word does" (L158).
- g5. "gen maximises over all 135 bases and a rotation permutes them" (L50-51); "no_truncation shows the walk's fuel exits by the span cap and never by exhaustion, so these are maxima over ALL windows of span <= 30" (L20-22).
- g6. SKIP transitions "COMPOSED from two realised 4-tuples (so no 5-tuple fact is ever used)" (L193-194). Stops at L195 (A_4 loose at the last three steps) and L199-203 (A_5 needed).

---

## 13. docs/novel/tooth-counterfactual-percentile.md (lines 1-482, whole file)

### a. OBJECTS

- a1. The twin tooth: "gear q blocks slot k exactly when 6k = +-1 mod q, i.e. at k = +-v_q with v_q = 6^{-1} mod q" (L11-12).
- a2. The counterfactual family: "keep the gears, keep the mirror symmetry (teeth at +-v_q ...), and let the half-width v_q range freely: V(y) = prod_{q <= y} {1, 2, ..., (q-1)/2}, |V| = 30, 180, 1440, 12960 at y = 11, 13, 17, 19" (L15-20).
- a3. The twin's percentile in V(y) for a statistic (L31-35).
- a4. The sharing law: "phases move where survivors are, never how many" (L23).
- a5. Angular dispersion / ANGULAR COHERENCE (P11): "the twin vector has v_q/q ~ 1/6 at every gear, the smallest angular dispersion in the family" (L106-107).
- a6. The m-parametrisation: "every symmetric tooth vector is v_q = m^{-1} mod q for some integer m, and the twin machine is m = 6" (L116-117).
- a7. Step statistics: F_2; the INCREMENT F(M+q') - F_2(M); budget slack F(M+q') - F(M) - q'; law margin s_min - inc; #gap values (L137-140, L147, L194-195).
- a8. Full family (A) and pinned family (B): "(B) pins v_q' to the twin's own value" (L188-192).
- a9. One-way variance decomposition (eta^2) and the conditioning ladder (L241-247, L256-261).
- a10. THE RECORD LAW: max( F_2(M), max_{J >= 3} Q*_J(M; q') ) = F(M + q') (L284-288); Q*_J = "the maximal span of a word-legal J-window (middles 0 or +-2v_q' mod q', nonzero classes strictly alternating, padded middles transparent)" (L292-293).
- a11. Pcong := F(M) mod q' in {0, A, B}, A = 2v_q' mod q', B = q' - A (L305).
- a12. P3 := Q*_3 > F_2 + s_min (L323).
- a13. THE PEEL BOUND: "a depth-3 window's span is at most F_2 + min(g_L, g_R)" (L340-341).
- a14. SPEC_J := max(F_2 .. F_J) <= F_2 + s_min (L354).
- a15. L(M; q') = "the longest run of consecutive gaps of M with residues mod q' in {0, +d, -d} (d = 2v_q') whose nonzero classes strictly alternate = D_g - 1 = A_kill - 1 = J_max - 2" (L398-400).
- a16. Admissible (a,b,a): "some residue mod 5 (and mod 7) carries the partial sums r, r+a, r+a+b, r+2a+b outside the gear's tooth pair" (L421-422).
- a17. Depth-2 slack = F(M) + q' - F_2(M) (L445).
- a18. The self-mirror 2-window, d_0, wrap-pair members (L459-464).

### b. EXACT LAWS

- b1. Result, exhaustive over V(y) (L31-35): y = 11, 13, 17, 19: F(twin) 7, 11, 18, 25; min 6, 10, 14, 20; median 8, 13, 19, 28; max 11, 25, 32, 43; twin's percentile 20.0%, 18.1%, 26.4%, 17.1%. "SCRIPT-VERIFIED (exhaustive, exact)" (L3). "it is never the minimum" (L39).
- b2. Asserted: "(a) the true tooth vector is a member of the family, (b) every member has exactly prod (q-2) openings" (L63-65).
- b3. "F is invariant under k -> +-k + b but NOT under k -> ck" (L25-26).
- b4. P11 measurement: "Spearman correlation between F and angular dispersion is -0.14 / -0.20 / -0.11 at m13/m17/m19"; lowest-dispersion quartile has the highest mean F "(28.56 vs 27.69 at m19)"; within it the twin is at "15.6% / 20.8% / 10.5%" (L108-113).
- b5. P13 measurement at m19, m = 1..60: "median 28.0 - EXACTLY the full family's median - with m = 1 giving 33, m = 2 giving 34 and m = 4 giving 32, while the sweep's minimum F = 20 is at m = 12, not at the twin's m = 6 (F = 25)" (L119-122).
- b6. 5A.1 percentiles (L148-152), F / F_2 / F_3 / #gap values: m7 66.7 / 41.7 / 91.7 / 33.3; m11 20.0 / 46.7 / 75.0 / 43.3; m13 18.1 / 34.2 / 61.1 / 8.3; m17 26.4 / 47.6 / 15.2 / 38.3; m19 17.1 / 12.3 / 6.3 / 10.5.
- b7. m23 pinned family, 12,960 members (L170-173): F twin 34, min 27, median 37, max 57, percentile 11.9%; F_2 twin 39, min 35, median 45, max 65, 3.1%; increment twin 3, min 0, median 2, max 24, 56.0%; budget slack twin -14, min -22, median -14, max 9, 49.3%. "The full family (A) at m23 is NOT measured." (L167).
- b8. "the twin's 19->23 increment is 3 against a cap of 8" (L182-184).
- b9. 5A.2 step table (L196-200), (A)/(B) percentiles of F(M+q'), increment, budget slack, and law margin (A): 5->7: 66.7/75.0, 66.7/75.0, 83.3/75.0, 41.7; 7->11: 20.0/25.0, 25.0/25.0, 15.0/25.0, 83.3; 11->13: 18.1/15.0, 23.6/21.7, 32.5/28.3, 78.9; 13->17: 26.4/28.3, 61.5/60.8, 59.0/58.6, 66.8; 17->19: 17.1/17.9, 14.9/13.9, 37.2/38.7, 82.2.
- b10. "Over the full family [the increment law] is VIOLATED by 0 / 13.3 / 13.9 / 14.5 / 21.7 percent of members at the five steps" (L211-213); "Pinning v_q' to round(q'/6) ... drops the violation rate to 0 / 0 / 0 / 1.1 / 6.5 percent" (L216-218).
- b11. Third mechanism measurement (L244-254): most-explanatory gear "gear 7 at m13/m17 (eta^2 = 0.092 / 0.091) and gear 11 at m19 (0.066). It is NEVER gear 5"; "The twin's own v_q is the argmin of the marginal F profile for 0 of 4, 0 of 5 and 1 of 6 gears ... On gears 5 and 7 it is the ARGMAX"; class (v_5, v_7) = (1,1) "has the HIGHEST mean F of all six classes at m13 (14.57 vs family 12.94) and m17 (22.12 vs 19.65), and is joint-highest at m19 (28.48 vs 27.90)"; "Inside that worst class the twin is at the 1.7 / 6.9 / 4.6 percentile".
- b12. Conditioning ladder at m19: "17.1% -> 11.4% -> 4.6% -> 7.1% -> 26.4% -> 22.2% -> 50%"; "Pinning the LARGE gears instead keeps it at 17.9-33.3%" (L256-261).
- b13. THE RECORD LAW IS FAMILY-WIDE: "Asserted at 30 + 180 + 1440 + 12960 + 12960 = 27,570 counterfactual machines, zero exceptions." (L284-290).
- b14. Pcong over the pinned family (L309-311): 13->17: 2/180 violators, sensitivity 0.0%, PPV 0.0%, specificity 88.8%; 17->19: 94/1440, 34.0%, 9.8%, 78.2%; 19->23: 745/12960, 5.6%, 6.5%, 95.0%; best "F mod q' in S" 88.5%, 64.6%, 57.9%. "94.4% of the residual violators have F(M) NOT congruent to a legal letter" (L313-314).
- b15. P3 "is SOUND - it implies violation at all 27,570 members, zero false positives - but INCOMPLETE" (L323-325): agreement 100.000% / 97.569% / 95.949%; violators needing J >= 4: 0, 35 of 94 (37%), 525 of 745 (70%); attaining depth at 19->23 "J=3:176 J=4:425 J=5:136 J=6:8" (L328-331).
- b16. PEEL BOUND: "Q*_3 > F_2 + s_min forces MIN FLANK > s_min at the attaining window. Asserted at all 27,570 members."; "41-100% of depth-3 violators have their middle equal to the MINIMAL legal letter s_min" (L343-347).
- b17. SPEC over the pinned family (L357-359): SPEC_3 holds 85.0% / 79.5% / 87.7% (unsound at 0 / 30 / 437); SPEC_4 22.8% / 20.6% / 14.5% (unsound at 0 / 0 / 5); SPEC_5 0.6% / 1.1% / 0.3% (unsound at 0). "SPEC_5 is sound at every step tested and certifies 0.3-1.2% of the family; word-legality certifies 96-100%." (L361-362).
- b18. Cross-checks: "400/400 agree"; pinned violation rates "0 / 0 / 1.11 / 6.53 / 5.75 percent reproduce round 28's 0 / 0 / 1.1 / 6.5 / 5.7" (L371-373).
- b19. 5C.1 table of L (L404-409): rows 30 / 180 / 1,440 / 12,960 / 142,560 / 8,414 (S); max L full 1, 3, 3, 3, 5, 3; max L pinned 1, 2, 1, 3, 4, 3; REAL L 0, 1, 1, 1, 2, 1. Family L "reaches 5 at 19->23 (J_max = 7, A_kill = 6; member (1,2,5,2,1,5), v_23 = 9, word [5,18,5,18,5])"; "Every deepest word at every step is literal." (L411-414).
- b20. 5C.2 admissibility table (L425-428): P(L>=3 | admissible) 0.0061, 0.1008, 0.2724, 0.3196 (S); P(L>=3 | not) 0.0000, 0.0000, 0.0001, 0.0000; bare-letter L>=3 words not admissible "0 of 4", "0 of 605", "0 of 19,408 (15 more use a+q')", "0 of 1,340". "The real machine's alternation is NOT admissible at 13->17 (6,11,6), 17->19 (6,13,6) and 23->29 (10,19,10) ... and IS admissible at 19->23 (8,15,8)." (L430-433). "gear 5's tooth explains 17.3% of L's variance at 17->19 (more than the incoming tooth's 12.5%; all 22 pinned L = 3 rows have v_5 = 2) while every old gear above 7 explains under 1%" (L433-435).
- b21. 5C.3 depth-2 slack over V(y) (L448-453): min 7, 6, 6, 5, -1, 9 (S); median 8.5, 9.5, 12.0, 14.0, 17.0, 22.0; max 10, 12, 16, 18, 22, 28; slack<=0 count 0, 0, 0, 0, 1, 0; REAL 9, 9, 12, 12, 17, 24. "the tail reaches zero exactly once in 14,616 exhaustively enumerated old machines: V(19)'s (1,1,4,3,5,2), F = 26, F_2 = 50" (L456-457).
- b22. "F_2 >= 2 d_0 at every member (gated, 15,217 machines)"; "the failing member has d_0 = 25 against F = 26. Excluding wrap-pair members the minimum slack is 8 / 6 / 6 / 5 / 4 / 9"; "The real machine's d_0 = 2,3,3,5,5,5 is a closed form (Mechanic's wrap-gap identity, r25)." (L459-465).
- b23. "(D) itself fails at only 0.0-0.6% of the family (0 / 1 / 1 / 36 / 203 rows at the five steps ...), while the increment law fails at 13-22%" (L469-471).

### c. UNEXPLAINED REGULARITIES

- c1. "THE TWIN MACHINE'S RECORD GAP IS IN THE BOTTOM FIFTH TO QUARTER OF ITS OWN COUNTERFACTUAL DISTRIBUTION AT EVERY MACHINE TESTED" (L37-38); "Mechanism: NOT explained" (L4); "The ~20% plateau holds (11.9% against 20.0 / 18.1 / 26.4 / 17.1 ... five machines, no drift toward the median)" (L175-176).
- c2. Depth trend: at m19 "17.1% for F, 12.3% for F_2, 6.3% for F_3" (L156-157); at m23 F_2 "at the 3.1 percentile, far below F's own 11.9%"; "while m13/m17 said the opposite" (L177-179).
- c3. "the twin vector is a low-F outlier INSIDE the high-F class on every axis anyone has proposed" (L263-265): lowest-dispersion quartile (L110-114), class (1,1) (L250-254), letter class at 23->29 (L437-440).
- c4. Law margin: twin "at the 66.8-83.3 percentile of it at the four non-degenerate steps" (L205-207).
- c5. Increment-law violation rate over the full family "GROWS with the machine" (0 / 13.3 / 13.9 / 14.5 / 21.7; L212-213).
- c6. The most-explanatory gear is "NEVER gear 5, and eta^2 is NOT monotone in q"; on gears 5 and 7 the twin's value is the ARGMAX of the marginal F profile (L244-249).
- c7. The conditioning ladder "DEEPENS while the pinned set is small and then dilutes" (L257-260).
- c8. {5,7} admissibility: "a measured near-perfect necessary condition (one exception class, the shifted letter), not a theorem" (L477-479); 0 of 4 / 605 / 19,408 / 1,340 bare-letter deep words not admissible (L425-428).
- c9. "Every deepest word at every step is literal." (L414); family max L "is non-decreasing in the step" (L413-414).
- c10. "Deep words need one SMALL common letter (b = 3 or 5 maximises the mean L at every step from 13->17); the twin tooth is never the minimiser" (L436-437).
- c11. The increment (56.0%) and the budget slack (49.3%) "are undistinguished" at m23 (L179-180); budget slack 59.0% and 37.2% at the two largest steps (L223-225).
- c12. Depth 4 "is the MODE at 19->23, and depth 6 is populated" among residual violators (L333).
- c13. "(D) itself fails at only 0.0-0.6% of the family" (L469).
- c14. "Pinning v_q' (column B) never moves any placement by more than about 2 percentile points except at the degenerate 2-gear step." (L231-232).
- c15. "41-100% of depth-3 violators have their middle equal to the MINIMAL legal letter s_min" (L346-347).

### d. OWNER'S WORDS

none quoted. The document refers twice to "the project's own measurement directive" ("a real, exactly-measured, consistently-signed anomaly with no mechanism, which by the project's own measurement directive is a target rather than a wall", L126-128; again L267-268), without quoting it or naming its author. Followed as written: three candidate mechanisms were tested and refuted (L105-123, L234-254) and the anomaly is kept open as "the target".

### e. CLOSINGS

- e1. P11, angular coherence: "REFUTED, and refuted in the SIGN: Spearman correlation between F and angular dispersion is -0.14 / -0.20 / -0.11" (L108-110). Class (i).
- e2. P13, "m is small": "REFUTED ... Small m is not low-F, and 6 is not distinguished among small m." (L118-123). Class (i).
- e3. U12(ii), localisation in (v_5, v_7): "REFUTED, and in the same direction as the first candidate." (L241). Class (i) (L244-254).
- e4. Constructor's congruence shape Pcong: "REFUTED AS A CHARACTERISATION" (L301); "94.4% of the residual violators have F(M) NOT congruent to a legal letter" (L313-314). Class (i).
- e5. The author's pre-registration that the middle must exceed s_min: "which is false: g_L and g_R are at lag 2, not adjacent. Scored REFUTED, by my own gate." (L347-349). Class (i).
- e6. "L(M) bounded" from structure: "does not follow from the structural theorems (CRT, the mirror, T2/T3, R89/R90, the record law), all of which hold at every member. It needs the teeth." (L414-417); "THE DEPTH CAP IS NOT STRUCTURAL" (L396). Class (i): counterfactual member with L = 5 (L412-413).
- e7. A generic proof of the increment law: "So no argument that uses only 'same gears, same density, symmetric teeth' can prove it: the law needs the arithmetic." (L213-214). Class (i): violation rates 13.3-21.7% (L212).
- e8. The purely spectral certificate on the family: SPEC_3 "unsound at" 30 and 437 members, SPEC_4 at 5; SPEC_5 "certifies 0.3-1.2% of the family" (L357-362). Class (i).
- e9. P3 as the characterisation of violators: "SOUND ... but INCOMPLETE, and increasingly so" (L323-325). Class (i): 525 of 745 need J >= 4 (L330).
- e10. Budget slack as a favourable statistic: "THE BUDGET SLACK IS THE UNFAVOURABLE ONE - the honest negative." (L223). Class (i).
- e11. Naive significance: "a naive '0.264^4 = 0.005' significance calculation is WRONG" (L73-74), because the four percentiles are nested. Closed by argument in the document.
- e12. The round-29 sentence "(D) and the increment law fail at 13-22%": "should be read as the increment law only" (L471-473). Class (i) ((D) fails at 0.0-0.6%).
- e13. Earlier closings cited and reopened: round 2's waste-metric enumeration with "no variational handle" (L54-56) - "This is the same parameter space with F itself as the objective, and it separates"; and "The project's standing verdict on erratic quantities is 'arithmetic luck, not structure'. Here the arithmetic luck has a sign and a size." (L93-95). The earlier verdict is a label, class (iii).
- e14. The full family V(23) in round 28: "it did NOT complete: the box ran the round at 96% of its commit limit" (L162-164). Stopped on resources; the 19->23 full family is enumerated in round 30 for L (L391, L408).

### f. LOOSE ENDS

- f1. "MECHANISM: OPEN" (L105); "Three candidate mechanisms are now dead and the anomaly stands unexplained" (L266-267); "it is an interaction spread over the whole vector" (L265-266) is not identified further.
- f2. Percentiles of F and F_2 over the FULL family at m23: "The full family (A) at m23 is NOT measured." (L167); "The FULL (unpinned) family at 19->23 is still not measured." (L374). Round 30 enumerates the full 19->23 family for L (L391, L408) and does not report those percentiles.
- f3. "If the percentile is stable (~20%) the twin machine is a fixed distance into the tail of its own family; if it drifts to 50% the twin's advantage is a small-machine effect." (L89-91). Five machines reported; nothing beyond m23.
- f4. "the extremal problem 'which symmetric tooth vector maximises / minimises the maximal gap' (... the minimum is attained away from the twin vector at every machine tested)" (L99-102). Not pursued.
- f5. "Prior-art check" - "Not yet checked. Terms to run: ..." (L378-386); "not yet checked" (L479-482).
- f6. The 23->29 rows are a 601-member / 8,414-row SAMPLE (L392, L409, L453).
- f7. The {5,7} admissibility statement is "not a theorem" (L477-479); "15 more use a+q'" (L427).
- f8. "Letter counts predict L weakly (spearman 0.2-0.4); the remainder is adjacency." (L440-441). Not developed.
- f9. "the general question of how much of the twin problem's difficulty is generic-sieve difficulty" (L102-103).
- f10. "the budget-slack null model is the manager's item U13 and this row is offered as an independent replication, not as a claim of that item" (L227-229).

### g. CONSTRUCTION ARGUMENTS

- g1. "the tooth positions are FORCED by the twin constellation, since gear q blocks slot k exactly when 6k = +-1 mod q" (L10-12).
- g2. "Every member of V(y) has the SAME period P, the SAME number of openings prod (q-2) ... F is invariant under k -> +-k + b but NOT under k -> ck (scaling is not an isometry of Z_P), so F genuinely varies over V(y)." (L22-26).
- g3. P11: "coherent teeth should pack better" (L107-108). Stops at L108: "REFUTED, and refuted in the SIGN".
- g4. P13: "By CRT every symmetric tooth vector is v_q = m^{-1} mod q for some integer m, and the twin machine is m = 6" - predicted "the feature is 'm is small'" (L116-118). Stops at L118-123: REFUTED.
- g5. U12(ii): "gears 5 and 7 decide every <= 5-point shape (the completeness lemma), so the effect should be localised in (v_5, v_7)" (L237-239). Stops at L241: REFUTED.
- g6. "Constructor's attainment theorem (R68) proves this for the TWIN machine from CRT plus the two-tooth structure; both ingredients survive moving the teeth, so the theorem should be family-wide - and it is." ... "the RECORD LAW is structural, and only the SIZE of Q*_J is arithmetic." (L294-298). Family-wide statement rests on the assertion at 27,570 machines (L289-290).
- g7. "F_2 >= g_L + w and F_2 >= w + g_R, so a depth-3 window's span is at most F_2 + min(g_L, g_R). Hence Q*_3 > F_2 + s_min forces MIN FLANK > s_min" (L340-343). Complete.
- g8. "'L(M) bounded' ... does not follow from the structural theorems ..., all of which hold at every member. It needs the teeth." (L414-417). Stops there.
- g9. "its L <= 2 there is decided by gears 5 and 7 alone (R74's proxy doing real work)" where the alternation is not admissible (L431-432). Stops at L477-479: "not a theorem".
- g10. "By the mirror the gaps around slot 0 are (d_0, d_0), so F_2 >= 2 d_0 at every member ..., and the depth-2 half can fail by that window alone when 2 d_0 > F + q'" (L459-462); "the only depth-2 failure mode is the one depth at which the mirror lever needs its hypothesis d_0 != F" (L465-467).
- g11. "So no argument that uses only 'same gears, same density, symmetric teeth' can prove it: the law needs the arithmetic." (L213-214); "The new gear's tooth position carries most of the law, the old machine's arithmetic the rest" (L218-219).
- g12. "The twin tooth vector at m19 is the m17 vector with one coordinate appended, and so on down, so the four percentiles are nested" (L72-73).

---

## 14. docs/novel/tooth-sharing-pinning.md (lines 1-207, whole file)

### a. OBJECTS

- a1. Slot frame: "slot k = the pair (6k-1, 6k+1); gear q blocks the two residue classes k = +-(6^{-1} mod q) mod q" (L9-10).
- a2. Twin gear pair (p, p+2) with u' = (p+1)/6 and P = p(p+2) (L21-22).
- a3. SHARED TOOTH: "the two gears' teeth carry the same numeric value u' (u' = 6^{-1} mod p and u' = -6^{-1} mod (p+2))" (L24-26).
- a4. PINNED DOUBLE-KILL CLASSES: "k = +u', -u', +u'(p+1), -u'(p+1) (mod P)"; equal-sign classes are SPLIT kills, mixed classes are SAME-MEMBER kills (L28-38).
- a5. TWIN-PRODUCT SLOT: "At k = u'(p+1) both gears kill the SAME member, the semiprime p(p+2)" (L38-45).
- a6. WASTE COROLLARY: "every twin gear pair donates >= 2 deterministic in-window wasted kills" (L47-50).
- a7. Roots-of-unity law (constructor R6): "for ANY gear pair (q, q'), slot k is hit by both iff 36 k^2 = 1 (mod qq')" (L52-53).
- a8. SHARING LAW (lateral r2): "survivors per full period = prod(q-2) regardless of phases" (L110-111).
- a9. Self-block census U(t) and "the flagship identity P(t) = t + T(t) - B(t) + U(t) (lateral r5)" (L119-120).
- a10. Joint-necessity census: "twin pairs jointly own a pseudo-twin at the product slot when p(p+2) + 2 is prime" (L141-143).
- a11. T1 twin-dead-centre law (mechanic, round 10): "its product slot k = 6m^2 sits at offset T/2 exactly" (L144-146).

### b. EXACT LAWS

- b1. (a) Shared tooth. PROVED (L82-87).
- b2. (b) The four double-kill classes mod P. PROVED (L88-92); "all four classes checked against brute-force double-kill enumeration for all 60 twin pairs with p < 2000, 60/60 exact" (L98-100).
- b3. (c) "6 u'(p+1) - 1 = (p+1)^2 - 1 = p(p+2)"; the upper member p(p+2) + 2 "is coprime to both" (L41, L93-96). PROVED.
- b4. (d) Waste corollary, "follows by the size bounds stated" (L47-50, L96).
- b5. Overall status: "PROVED (elementary proof below; script-verified 60/60 twin pairs to 2000; not kernel-checked)" (L3-4).
- b6. R6: slot k hit by both gears iff 36 k^2 = 1 (mod qq') (L52-54). Cited.
- b7. Sharing law: "the sub-period expectation E[waste_shared - waste_indep] = 1 - 2R/P was confirmed pair-by-pair against this pinning" (L112-113).
- b8. Flagship identity P(t) = t + T(t) - B(t) + U(t), "exact per-slot at every tested scale" (L119-121). Cited.
- b9. "The g = 2 case is the unique gap class whose split-double supply is unconditionally in-window at every scale (lateral r3): b0 = 1 only at g = 2" (L122-124). Cited.
- b10. "a small deterministic pro-survivor bias, quantified by the sharing law as ~ +1.3 survivors per 10 twin pairs" (L136-137).

### c. UNEXPLAINED REGULARITIES

- c1. T1: "every twin dead-centres the thinnest layer band above it - its product slot k = 6m^2 sits at offset T/2 exactly; the same product-slot landmark appearing in the descent frame" (L144-147). Cited, no mechanism given here.
- c2. p(p+2) + 2 prime at "p = 5, 149, 179, 239, ..." (L143): listed, "never censused".

### d. OWNER'S WORDS

none.

### e. CLOSINGS

- e1. Tooth-sharing as a way to close the recursion: "Honest negative already recorded (lateral refuted angle 2): the two guaranteed wasted kills land on already-decided slots (the self-block slot and the semiprime slot), so tooth-sharing COUNT alone gains only O(T(y)) per window against a needed ~K/log^2 - this identity does not close the recursion" (L114-118). Class (iv).
- e2. The joint-necessity census: "Abandoned-but-not-refuted thread (lateral) ... never censused against generic pairs." (L141-143). Class (v).
- e3. Lean check: "Not kernel-checked (listed as a proposed Lean handoff in docs/proof-search/lateral.md, status untracked)" (L100-101). Class (v).
- e4. Scope statement: "Mostly of expository/structural value unless combined with a counting mechanism." (L129-130); verdict "it should be presented as a structural observation, not a deep result" (L206-207). No refuting instance; closed on a classical label ("The algebraic core ... is classical/textbook", L197-198). Class (iii).

### f. LOOSE ENDS

- f1. "Abandoned-but-not-refuted thread (lateral): the joint-necessity census - twin pairs jointly own a pseudo-twin at the product slot when p(p+2) + 2 is prime (p = 5, 149, 179, 239, ...) - never censused against generic pairs." (L141-143).
- f2. "listed as a proposed Lean handoff ..., status untracked" (L100-101).
- f3. "T1 twin-dead-centre law ...: the same product-slot landmark appearing in the descent frame." (L144-147). Named, not connected further here.
- f4. "unless combined with a counting mechanism" (L130): no combination is reported.

### g. CONSTRUCTION ARGUMENTS

- g1. "6u' = p+1 = 1 (mod p), so u' = 6^{-1} = c_p (mod p) ... Also 6u' = p+1 = -1 (mod p+2), so u' = -6^{-1} = -c_{p+2} (mod p+2)" (L82-85). Complete.
- g2. "four sign patterns, hence exactly four classes mod P ... p+1 = +1 (mod p) and p+1 = -1 (mod p+2), so u'(p+1) = +u' (mod p) and = -u' (mod p+2)" (L88-92). Complete.
- g3. "6u' = p+1 gives 6u'(p+1) - 1 = (p+1)^2 - 1 = p(p+2). Both p and p+2 divide the lower member of slot k = u'(p+1); the upper member ... is coprime to both" (L93-96). Complete.
- g4. "Since u' <= (y+1)/6 and p(p+2) < y^2 for every twin pair with p+2 <= y, the classes +-u' and the product slot all appear inside the working window at every level: every twin gear pair donates >= 2 deterministic in-window wasted kills." (L47-50). Stops at L114-118: "tooth-sharing COUNT alone gains only O(T(y)) per window against a needed ~K/log^2 - this identity does not close the recursion".
- g5. "sharing moves WHERE the waste lands, never HOW MANY survive" (L111-112).
- g6. "b0 = 1 only at g = 2, the split representative x = u' <= K. The pinning is why." (L123-124).

---

## 15. docs/novel/twin-percentile.md (lines 1-257, whole file)

### a. OBJECTS

- a1. F_e(y): for the machine of primes <= y and each even difference 2e, "the maximal window length avoiding a slot with both members coprime to the primorial (the per-difference paired-Jacobsthal quantity ...)" (L16-19).
- a2. The coprime class: "the 2,880 differences e coprime to P = 15015 - the hardest gcd class, the one containing the twin difference" (L19-21).
- a3. The twin's rank / percentile inside that class (L24); tie-aware bookkeeping below / ties / above (L125-131).
- a4. delta_q(e) = min(e mod q, q - e mod q) and the delta-profile; the twin "is the maximally clustered member of the family" (L30-32).
- a5. F_max/lambda, "extreme over mean gap", per gcd class (L43).
- a6. Reduction A: "the twin case of Ziller-Morack's Conjecture 6" (L35-36).
- a7. The fixed-twin ladder F(2,y) and the family max = h_2/2 from Ziller-Morack's table "as an EXTERNAL denominator"; the extreme/twin ratio (L107-115).
- a8. kappa_d, "the per-difference sieve dimension" (coprime class = kappa_d = 2) (L229-230, L253-255).

### b. EXACT LAWS

- b1. y = 13, coprime class, exhaustive: "F_e ranges 30..75, mean 38.83, median 39; the twin difference gives F = 33 - rank 385 of 2,880, the 13.3rd percentile; 77.2% of coprime differences have a strictly LARGER maximal gap; the extremal differences reach 75 = 2.27x the twin value" (L23-26). Status "COMPUTED (exhaustive finite computation, script-verified; not a theorem)" (L3).
- b2. y = 17: "twin 54 vs family max 96 (1.78x), the 21st percentile (coprime class ...)" (L28-29).
- b3. "the twin difference has delta_q(e) ... = 1 for EVERY gear q"; extremal profiles "(1,1,1,3,6) at <= 13, (1,1,2,4,6,8) / (1,1,2,3,4,3) at <= 17" (L30-33).
- b4. Companion measurement: "Across the 31 gcd classes at gears <= 13, F_max/lambda ... ranges 2.88 (gcd = 5005) to 7.52 (gcd = 3)" (L42-44).
- b5. "the uniform bound p_n^2 - p_n has, at y = 13, a factor-4.7 slack at the twin difference (156/33) but only 2.08 at the family extreme (156/75)" (L97-99).
- b6. Twelve-machine table, y = 5..43 (L112-115): twin F 6, 15, 21, 33, 54, 75, 102, 129, 174, 264, 273, 309; max F 9, 15, 33, 75, 96, 129, 183, 225, 285, 354, 447, 522; extreme/twin 1.50, 1.00, 1.57, 2.27, 1.78, 1.72, 1.79, 1.74, 1.64, 1.34, 1.64, 1.69. "The twin difference attains the family maximum only at y = 7"; "from y = 11 on the extreme runs 1.34x-2.27x the twin value (median 1.70x over y >= 11)" (L117-119).
- b7. Tie-aware rows (L128-131): y=13 coprime (n=2,880) below 384 (13.3%), ties 272 (9.4%), above 2,224 (77.2%); y=13 full (n=7,507) below 4,519 (60.2%), ties 396, above 2,592 (34.5%); y=17 coprime (n=46,080) below 9,824 (21.3%), ties 4,640 (10.1%), above 31,616 (68.6%); y=17 full (n=127,627) below 84,859 (66.5%), ties 6,920, above 35,848 (28.1%).
- b8. Round-23 referee pass: "Independent code recomputed the per-difference family arrays from scratch at y = 13 and y = 17 ... compared elementwise and found IDENTICAL"; "NO defect was found in this document." (L236-249).
- b9. Round 22: Ziller-Morack's ancillary files "publish maximisers, not a per-difference ranking" (L218-223); "the family extreme is 1.3x-2.3x the twin case at every machine" (L230-231).
- b10. "The one high twin share (0.746 at y = 37) is the twins' own near-budget jump 2.432 q' at 31->37 - the corpus's known outlier - and it relaxes back to ~0.6 immediately after." (L119-121).

### c. UNEXPLAINED REGULARITIES

- c1. The twin difference at the 13.3rd (y = 13) and 21st (y = 17) percentile of its own gcd class (L24, L28-29): "Not a theorem - the numbers are facts, the reading 'twins are the easy end' is an interpretation of two data points of y plus the delta-profile structure" (L74-76).
- c2. Extreme/twin ratio between 1.34x and 2.27x at every machine from y = 11 to 43, median 1.70x (L115-119).
- c3. "The twin difference attains the family maximum only at y = 7" (L117).
- c4. "two classes with the same mean gap can differ by more than 2x in maximal gap" (F_max/lambda 2.88 to 7.52; L43-45).
- c5. "every extremal profile spreads its deltas" (L32-33): profiles listed, no rule.
- c6. The 31->37 jump "2.432 q'", "the corpus's known outlier" (L119-121).

### d. OWNER'S WORDS

none.

### e. CLOSINGS

- e1. The folklore "that all members are 'equally hard' (the parity barrier blocks them all uniformly)" (L9-10): "'the method handles the twin case; the general case is similar' is measurably false inside this family" (L39-40). Class (i): twin 33 against extreme 75 at y = 13 (L24-26).
- e2. Density as the determinant of the extreme: "density does not determine the extreme" (L42); "the percentile is not derivable from it" (L197-198). Class (i): F_max/lambda 2.88 to 7.52 (L43-44).
- e3. Standing as a result: "Not a theorem" (L74); "THE PUBLICATION PRICING IS DOWNGRADED. This is data with no theorem attached ... It is not a unit on its own." (L225-231). Reason given in the text; no refutation.
- e4. The y = 13 ratio as the trend: "The y = 13 point (2.27x) is the family's extremal-jump step ..., not the trend." (L121-123). Class (i) (twelve-machine table, L112-115).
- e5. Ziller-Morack's framework for this question: "their framework cannot even ASK where a given difference sits in the family" (L53-54). Stated from a reading of their papers (L159-166).

### f. LOOSE ENDS

- f1. "whether the lemma-(D) constants degrade monotonically with percentile rank is open; the extremal delta-profiles are the stress test" (L148-149).
- f2. "Stability question: does the twin percentile converge as y grows ... the percentile itself still needs per-difference scans beyond 17" (L150-153).
- f3. "suggesting a per-difference refinement of the conjecture as the natural sharper statement" (L146-147). Not written out here.
- f4. "Any method strong enough to handle the EXTREMAL differences of the family would give all of Polignac at once" (L38-39). No follow-up.
- f5. The delta-profile reading (clustered vs spread) is given as "Structural reading" (L30) with scripts named (L81-82) and no stated law.
- f6. Placement: "It belongs as a section inside the paired-Jacobsthal upper-bounds note" (L227-228); "this is a SECTION of Unit 1, not a unit" (L252-253).

### g. CONSTRUCTION ARGUMENTS

- g1. "the twin difference has delta_q(e) = min(e mod q, q - e mod q) = 1 for EVERY gear q - it is the maximally clustered member of the family, while every extremal profile spreads its deltas" (L30-33). Stops at L74-76: "Not a theorem ... an interpretation of two data points of y plus the delta-profile structure".
- g2. "two classes with the same mean gap can differ by more than 2x in maximal gap. The d-dependence is genuine second-order structure that the density heuristic (Hardy-Littlewood singular series) misses." (L44-46).
- g3. "the full family is easier on average than the coprime class (most non-coprime classes are denser machines with smaller F), which is why the full-family percentile is higher" (L135-138).
- g4. "The percentile also explains why the corridor/cap machinery generalises easily (it was built at the easy end) while per-d constants degrade toward the extremal differences." (L91-94).
- g5. "the coprime class is exactly the kappa_d = 2 class of the per-difference sieve-dimension corollary in j2-upper-bound.md, so 'the twin difference is at the 13th percentile of the hardest class' and 'the hardest class is the one where the proved exponent is worst' are the same statement" (L253-257).

---

LANE 29 COMPLETE
