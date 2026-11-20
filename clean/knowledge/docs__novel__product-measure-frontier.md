# docs/novel/product-measure-frontier.md

## Objects

- a1. S_q(r) = "#{positions of [0,W) that gear q blocks at phase r}" (L36).
- a2. P_ij(u,v) = "the positions blocked by BOTH q_i (phase u) and q_j (phase v)" (L37).
- a3. n_ij(u,v) = "|P_ij(u,v)| - max over the phases of the gears BELOW q_i of the number of positions of P_ij those gears block (the Costello-Watts lowest-blocking-prime pair minimum)" (L38-40).
- a4. f(r) = "W - sum_q S_q(r_q) + sum_{i<j} n_ij(r_i, r_j) <= open(r)" (L41).
- a5. THE ROW = "sum_q E[S_q] - sum_{i<j} E[n_ij] >= W", "valid at every fully blocked window, i.e. E[f] <= 0" (L42-43).
- a6. E_u = "expectation under the UNIFORM product measure on phases" (L44).
- a7. s1 = sum_{5<=q<=y} 1/q; pi_i = prod_{k<i}(1 - 2/q_k); Pi(y) = prod_{5<=q<=y}(1 - 2/q) (L47-48). Machine M(y): gears q_0 = 5 < ... < q_{n-1} = y, "each gear has exactly two teeth" (L33-34).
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
- a25. Increment width W_inc = F_2(M) + s_min(q'), set against F(q'), "the new machine's own record" (L563-565).
- a26. Offset V* - |pos|: "an integrality gap of the level-2 case-split relaxation" (L525-526).

## Laws, each with its status

- b1. L1: sum_{r in Z_q} S_q(r) = 2W for every gear q >= 5 and every W; E_u[S_q] = 2W/q exactly. Argued L142-145; "section L, asserted" (L140).
- b2. L2: sum_{u,v} |P_ij(u,v)| = 4W; n_0j = |P_0j| identically; E_u[n_0j] = 4W/(5 q_j) exactly (L147-150). Asserted (L140).
- b3. RESULT 1: E_u[f](y,W) = (6W/5)(7/10 - s1) + N_+ (L50-52). Follows by substitution (L152-153); "Asserted equal to the direct cell-by-cell computation at machines 11, 13, 17, 19, 23, 29, 31, 37, 41, 43 (exact rational equality at every one)" (L153-155). s1(23) = 0.665622680 < 7/10 < 0.700105439 = s1(29) (L59).
- b4. RESULT 2: E_u[f](y,W) = W*Pi(y) - Delta(y,W), Delta >= 0 (L66-70). IDENTITY A(y) = Pi(y): "PROVED" (L157-172, QED at L172); "The script asserts A(y) == Pi(y) as exact rationals at all 60 machines up to 300" (L173-174).
- b5. E_u[open] = W Pi(y) exactly; f <= open pointwise; hence E_u[f] <= W Pi(y) at every width (L176-180). Stated as argument.
- b6. A(y) is the exact limit of E_u[f]/W as W -> infinity (L75-76); argued L182-188; "Measured convergence (machine 31, A = 0.186275): E_u[f]/W = 0.027196, 0.055096, 0.078045, 0.107508, 0.132572 at W = 74, 148, 296, 592, 1184" (L189-191).
- b7. RESULT 3 thresholds, "exact values (this round)": W_u = 10, 48, 83, 135, 211, 362, 558 at y = 29, 31, 37, 41, 43, 47, 53; budget/W_u ratio 6.300, 1.542, 1.145, 0.956, 0.635, 0.414, 0.280 (L84-87). W_u "computed by bisection and then SHARPENED exactly: E_u[f] is asserted <= 0 at W_u - 1 and > 0 at each of W_u, ..., W_u + 6 (monotonicity is not assumed)" (L222-224).
- b8. Delta table, exact, machines 23-41 at three widths each (L199-214); "asserted equal to the direct computation" (L195-196). At machine 41 width 129: E_u[f] = -0.3646 (L212).
- b10. Exactness of n_ij: three routes "cross-checked against each other on 15,609 cells at machines 19/23/29 and two widths each; all agree" (L243-244); "the fallback fired nowhere in the tables above" (L245).
- b11. STAR-k: "n^K >= n pointwise, so E_u[f] can only rise" (L263-264). Measured exactly at budget widths, y = 37..53 (table L267-272): level 2 +0.4059, -0.3646, -2.9469, -5.9284, -9.4094; STAR-3 +8.0012, +8.8853, +6.6797, +5.0991, +3.1065; STAR-{5,7} +11.9812 .. +10.8054. "the measured bite is 42% of Delta at machine 41 (21.99 -> 12.74) and 71% for STAR-{5,7} (-> 7.33)" (L279-281).
- b12. Case split "strictly stronger than the STAR-3 LP (a family of case points always mixes into a STAR-3 point; a STAR-3 point does not condition into a family of case points)" (L314-316). Stated as argument.
- b13. 19 -> 23 at budget width 48: "ALL FIVE CASES CERTIFY at iteration zero, with no cut generation at all, 38,677 exact certificate operations in total" (L317-320).
- b14. Conditional product moments at machine 41: "at n = 10 (drop 5) and n = 9 (drop 5 and 7) the conditional product moments carry an exactly-verified violated degree-2 cut" (L326-328).
- b15. Case pre-test: "NOT ONE of the 5 / 35 / 385 cases at machines 41..53 (k = 1, 2, 3) has E_u[f_w] <= 0, and the case MEANS reproduce this table's STAR-k column exactly (gated)" (L335-337).
- b16. THEOREM 7.1: "The cut loop's LP maximum is >= V* at every pass, and equals V* at termination." Proof L393-397 (QED). Status "THEOREM (7.1, two lines) + SCRIPT-VERIFIED exact objects. Gate: research/gate_r28.py GATE" (L369-370). Consequence: "V* < |pos| (or the lifted polytope EMPTY) the cell IS certifiable; V* >= |pos| the cell is NOT, ever" (L399-402).
- b17. The lifted LP returns V* = 40.48344218 in 35 s" (L415-417). Offset V* - |pos| = +2.483 (L423).
- b18. Exact asymptote witness at that cell: t = 6.3139e-4 > 0, "the rationalised primal verifies EXACTLY: every block sums to 1, every consistency link holds, ALL 38 positions exactly completable, recursion row 38.5021 >= 38 = |pos|" (L434-437). "(It is certified at THREE held gears in every one of the 385 cases ...)" (L440-441).
- b19. Machine 43, width 117, k = 3, case (0,0,0), |pos| = 43: "THE LIFTED POLYTOPE IS EMPTY" (L449); "a float LP's infeasibility, hence a measurement; the EXACT form is a split": 13 sub-cases at k = 4, "13/13 CERTIFIED, all at iteration zero, 571,466 exact certificate operations, each re-verified from disk" (L457-462).
- b20. Companion program: "always feasible, its optimum is |pos| exactly when the lifted polytope is nonempty, and its duals carry the same cuts" (L470-474). "Seeded with those rows, EVERY certifiable cell measured this round certifies at ITERATION ZERO" (L476-477); m37 W=88 k=3 case (0,5,8): "mass optimum 28.98697 < 29 = |pos|, 29 seeded rows, 29,586 exact ops, iteration 0" (L478-479).
- b21. G table (L489-507), "exact rational |pos|, float V*; the crossing itself is then re-decided exactly by the certificate or the witness" (L486-487). "W_c(23, 1) = 41 exactly (F(23) = 34, budget 48), single crossing confirmed" (L512-513); sign pattern "ASSERTED width by width over a nine-wide band, not assumed monotone" (L509-511).
- b22. W_c(y,3) at the all-zero case: 13, 31, 46, 66, 81 at y = 23, 29, 31, 37, 41; F(y) = 34, 43, 58, 88, 91; ratio 0.382, 0.721, 0.793, 0.750, 0.890 (L540-543). "bisected and then asserted single-crossing over the band around the crossing" (L536-537). Case-0 cell at machine 41, k = 3 "certifiable down to 81, i.e. TEN BELOW F(41) = 91" (L551-552).
- b23. Increment-width table, steps 11->13 through 43->47 (L565-575): W_inc - F(q') = +4, +4, +6, +5, +6, +7, -8, +13, +14, +14. Offsets at the all-zero case: 31->37 (W 80): k=1 +9.0461, k=2 +3.7901, k=3 EMPTY; 37->41 (W 104): k=1 "n = 10, out of reach", k=2 +5.1667, k=3 EMPTY (L584-587).
- b24. 37 -> 41 increment width: "the full k = 3 split leaves only 9 of 385 cases with a positive offset (+0.54 to +1.83), and all 9 close when each is split once more on gear 13: 376 + 117 = 493 exact certificates over a partition, so the increment width at 37 -> 41 IS certified" (L594-598).

## Regularities whose mechanism is open

- c1. Delta's doubling factor "measured in [1.455, 1.682] at every one of the ten doublings taken, i.e. strictly below 2"; "that is a DESCRIPTION of the measured factors, not a fitted law, and no asymptotic form for Delta is claimed" (L216-220).
- c2. budget/W_u ratio "falls monotonically through 1 between machines 37 and 41" across seven machines (L84-89); mechanism: open for the monotone fall.
- c3. W_u single sign change: E_u[f] <= 0 at W_u - 1 and > 0 at W_u .. W_u + 6, "monotonicity is not assumed" (L222-224).
- c4. Excess e_t over 24 passes "GEOMETRIC, ratio about 0.75 per pass" (L419-422); mechanism: open for the ratio.
- c5. G(y,k,W) "falls with W and crosses once" (L485); single crossing asserted over a nine-wide band (L509-511); mechanism: open.
- c6. "The frontier moves DOWN with k" (L512).
- c7. "W_c(y, 3) IS STRICTLY MONOTONE IN y over the five machines" (L545-546); ratio W_c/F "RISING TOWARDS 1 (0.38 -> 0.89)" (L548), with "The ratio's own shape is not monotone (0.382, 0.721, 0.793, 0.750, 0.890), so no law is claimed for it - only the direction over five machines" (L556-557).
- c8. W_inc - F(q') is positive at nine of ten steps and negative at exactly one (31 -> 37, "the padded step") (L565-575, L601-602); the table gives the arithmetic, reason: open why that step.
- c9. "NOT ONE of the 5 / 35 / 385 cases at machines 41..53 (k = 1, 2, 3) has E_u[f_w] <= 0" (L335-336).
- c10. At fixed k the offset grows: "+3.7901 -> +5.1667 at k = 2 ... Two points, one k" (L590-592).
- c11. At 37 -> 41, k = 3: "only 9 of 385 cases with a positive offset (+0.54 to +1.83), and all 9 close when each is split once more on gear 13" (L594-596).
- c12. The optimum "sits ON the completability boundary at 19-24 of the 38 positions" (L428-429).

## Construction arguments

- g1. "position i is blocked by q at phase r iff r = t - i mod q for one of the two teeth t, and the two teeth u', -u' are distinct mod q for q > 2. Hence E_u[S_q] = 2W/q exactly." (L143-145). Complete.
- g3. "Every blocker other than the LOWEST one is a blocker strictly above the lowest, so pointwise B = 1{B >= 1} + #{blockers strictly above the lowest blocker}" ... "2 s1 = (1 - Pi(y)) + 4 sum_{i<j} pi_i/(q_i q_j)" (L161-172). Complete (QED L172).
- g4. "f <= open pointwise, and E_u[open] = W Pi(y) EXACTLY (each position survives all gears with probability prod(1 - 2/q), independently by CRT). So E_u[f] <= W Pi(y) at every width - the bound can never exceed the expected number of open slots" (L177-180). Complete as stated.
- g5. "P_ij is a union of at most four arithmetic progressions modulo q_i q_j and the lower gears' moduli are coprime to it, so CRT equidistributes. The maximum over the FIXED FINITE set of phase tuples therefore has the same limit" (L184-188).
- g6. "Since Pi(y) > 0 at every finite machine, and Delta grows sublinearly ..., EVERY machine has a finite threshold" (L78-81).
- g7. "Under uniform phases EVERY position of the window carries the SAME degree-<=2 moment vector (namely the product moments of p_q = 2/q), so one exact rational completion decides all W positions at once." (L94-97). Complete as stated.
- g8. "Holding the k smallest gears' phases explicit gives n^K >= n pointwise, so E_u[f] can only rise." (L263-264); "STAR-k does not change the asymptotic slope - it is still bounded by W Pi(y), because f <= open is what bounds it - so STAR-k buys FRONTIER, not slope" (L277-279).
- g9. Case split: "a certificate in every case is a certificate of the rung" and "a family of case points always mixes into a STAR-3 point; a STAR-3 point does not condition into a family of case points" (L313-316).
- g10. Backtracker: "each gear's phase is chosen once, so the depth is at most the number of lower gears and the search is complete" (L236-237). Reachable masks: "size at most prod_{k<i} q_k regardless of |P|, so enumerating it is exact" (L239-241). Complete.
- g11. Theorem 7.1 proof: "(>=) the loop's rows are a subset of the valid cuts, so its feasible region contains the lifted projection. (<=) at termination the EXACT separation oracle has found no violated cut at any position, so every position's moment vector is completable, so the loop's optimal z lifts" (L393-397). Complete (QED).
- g12. "dual feasibility at the p-columns is literally the validity condition ... repaired to exact validity by raising lam_0 to the exact deficit, which only weakens the row" (L467-469). Complete as stated.
- g13. "The lifted program has 2^n columns per position, so it is affordable only while the FREE-gear count is small" (L517-518). Stops there (scaling wall, L519-520).
- g15. "At 31 -> 37 the increment width is EIGHT BELOW the truth, so a fully blocked window of that width exists and NO SOUND METHOD can certify it at any k" (L577-579). Complete as stated.
- g16. "flooring all 2^n - 1 atoms is infeasible because the pair moments are O(1/q_a q_b)" (L617-619).

## The owner's words

none (the document quotes no instruction, idea or prediction of the human).

## Open leads

- f1. "NOT YET CHECKED (2026-08-29 ...)" (L606); two "Terms to search" lists (L620-628).
- f2. "Open, and now sharply posed: is Delta(y, W) = o(W) with an effective rate? A proved sublinear bound on Delta would turn 'W_u(y) is finite' from a measured fact into a theorem with an explicit W_u." (L300-302).
- f3. "W_c has no closed form here." (L521).
- f4. "The offset V* - |pos| is an integrality gap of the level-2 case-split relaxation. Bounding it in closed form is the same unsolved problem as bounding Delta, one relaxation stronger." (L525-527).
- f5. Full case split at machine 41 budget width 129: "NECESSITY ONLY at m41" (L334); nothing later in the document states the cell's final status at that width.
- f7. Lifted LP reach: "n = 9 costs 8-14 minutes at machine 43" (L518-519); steps 41 -> 43 and 43 -> 47 appear in the increment table (L574-575) but have no offset measurements in the table at L584-587; machine 43 width 117 is certified only for case (0,0,0) (L445-462).
- f8. "If that has an independent life, it is as a remark about when the Costello-Watts partition makes a second-order expansion tight." (L290-291); nothing later picks it up.
- f9. At fixed k = 2 the offset growth rests on "Two points, one k" (L592); k = 1 at machine 41 "out of reach" (L586-587).
