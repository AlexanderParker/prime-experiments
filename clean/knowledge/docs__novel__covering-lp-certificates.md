# docs/novel/covering-lp-certificates.md

## Objects

1. The exact covering IP: "For gears q with tooth sets T_q = {u_q, -u_q}: width W is coverable iff there exist phases r_q in Z_q with, for every i in [0, W), some q having (r_q + i) mod q in T_q. Coverable(W) iff W <= F(M) - 1." (L33-35).
2. Level-1 LP: "Fractional phases z_{q,r} >= 0, sum_r z_{q,r} = 1, coverage constraint sum_q [z_{q,(u-i) mod q} + z_{q,(-u-i) mod q}] >= 1 per position" (L37-38).
3. Level-2 LP with the KOUNIAS CUT: "Add one joint distribution per gear PAIR and the KOUNIAS CUT ...: for every distinguished gear k, 1{covered} <= sum_j 1{A_j} - sum_{j != k} 1{A_j and A_k}" (L40-44).
4. Dual (Farkas) certificate: "finite lists of rational weights whose verification is pure linear arithmetic and which prove 'no window of width W is fully covered', i.e. F(M) <= W - with no period scan" (L29-31).
5. `W*` and integrality gap `W*/F` per machine (L55-72).
6. A (D) step and its budget: "A certificate at machine M+q' of width W = F(M) + q' proves the (D) step F(M+q') <= F(M) + q' outright, with no period of M+q' built" (L80-81).
7. Pair visibility: "q_a q_b > 4W => the pair is INVISIBLE to the level-2 LP" (L124).
8. The STAR case of marginal consistency (`k = 5`): `sum y < max over PHASE TUPLES of [ S_5(r5) + sum_j (S_j(rj) - P_j(r5,rj)) ]` (L248-251).
9. Consistency potential `nu`: "one rational per (block, sub-tuple), which shifts each column's weight before the per-block maximum is taken" (L276-278).
10. Costello-Watts objects, "in their notation": `phi(b,m,k)`, `phi_min(m,k)`, `h(k)`, the dilation lemma, the correction `E` (L339-366).
11. Self-similar pair restriction: "the slots blocked by BOTH gear q_i and gear q_j are four arithmetic progressions mod d = q_i q_j, and under t |-> (a - c)/d each of them, seen by the gears below q_i, is again a TWO-TEETH MACHINE - gear q keeps a symmetric tooth pair {s_q +- v_q} with half-width v_q = (6 q_i q_j)^{-1} mod q determined and centre s_q free" (L376-380).
12. The RESTRICTED (case-split) species: "holding the phases of the smallest gears and certifying every case separately" (L443-445).
13. `pos`: "a LITERAL LIST in the Lean file", with `gb5 w (pos t) = false` for every `t` (L462-464).
14. The recursion row `frow`: "carries a coefficient `n_ab` per gear pair, defined in the LP thread's code as a MAX-COVER over the phases of the gears below `a`" (L477-479).
15. Base cut: "The coverage row is `sum_q [q blocks i] >= 1`, which is exactly the hypothesis 'the window is fully blocked'" (L470-471).

## Laws, each with its status

1. Kernel, machine 19: `CoveringCert.F19_le_37` and `CoveringCert.D_17_19_lp`: "`F(19) <= 37 = F(17) + 19`, axiom footprint the standard three, `cert_signs` on NO axioms" (L3-5; `proofs/CoveringCert.lean`, "zero sorries, no `native_decide`", L223-224).
2. "Because CRT realises every combination of per-gear phases, choosing the window's position IS choosing one phase per gear - so F(M) - 1 = the largest W for which the phase-covering integer program is feasible, EXACTLY (not a model)" (L25-28). Asserted: "IP width = F - 1 at machines 7..19 (period sieve)" (L200-201).
3. The Kounias cut "is a POINTWISE identity of 0/1 indicators (brute-verified over all patterns on <= 6 events)" (L41-42).
4. Result 1: "Uniform fractional phases give coverage exactly sum_q 2/q at every position of every width; sum 2/q >= 1 from machine 13 (5112/5005) onward, so the level-1 LP is feasible at EVERY width ... At machine 11 (sum = 334/385 < 1) the threshold is finite: W* = 8 exactly, so F(11) <= 8 by LP duality alone (true 7)." (L48-53).
5. Result 2, Kounias-family thresholds, "both endpoints exact": machine 11 `W* = 8` (F 7); 13: 21 (F 11); 17: 31 (F 18); 19: 37 (F 25); 23: 90 (F 34, "SOLVER-discovered + exact Farkas only") (L55-75). Round-24 relabelling: "the sharp block-independent degree-2 threshold at machine 17 is W* = 30 ...; at machine 19 it is 35 or 36 (34 feasible with completion exhibited, 36 infeasible exactly)" (L61-65).
6. Result 3, round-22 (D) table: 7->11 PROVED; 11->13 "missed by 1"; 13->17 "missed by 3"; 17->19 "(D) PROVED, EXACTLY TIGHT"; 19->23 "missed" (L83-88). "F(19) <= 37 = F(17) + 19 from 37 nonnegative rationals ... Verification cost 1,480 rational operations against a 1,616,615-slot period scan (1,092x fewer operations)" (L90-94).
7. Round-23 consistent degree-2 certificates: 7->11 `9 < 10`; 11->13 `660/37 < 664/37`; 13->17 `2533/96 < 5081/192`; 17->19 `258513/8192 < 64637/2048` (L103-107). SCRIPT-VERIFIED exact.
8. Result 4, pair-visibility theorem: `q_a q_b > 4W` implies invisibility; "Asserted exhaustively"; "at W = F the level-2 LP sees 0 of 6 pairs at machine 13, 1 of 10 at 17, 3 of 15 at 19, 6 of 21 at 23" (L116-128). "The theorem is true exactly as stated" (L132).
9. Result 5, closed-form corollary: "if for some gear k: sum_q 2*ceil(W/q) - 4*sum_{j != k} floor(W/(q_j q_k)) < W then F(M) <= W. Values: F(13) <= 35, F(17) <= 65, F(19) <= 110, F(23) <= 285" (L142-151).
10. Result 6, the ceiling: "NO degree-2 inequality of any kind can certify anything from machine 29 on ... The degree a certificate must carry grows like 2*S1(y) ~ 4 log log y." (L160-164; details in `moment-degree-ceiling.md`).
11. Three facts from the kernel check of the machine-19 certificate (L227-238): "SUPPORTED ON A SINGLE DISTINGUISHED GEAR" (all 37 weights on rows `(i, 5)`; 6 single-gear maxima, 5 phase-pair minima; `(7,11)` and `(7,13)` get weight 0); "IT IS A PALINDROME - `y_i = y_{36-i}` exactly"; scaled to integers "denominator 1101 ... `12489 < 9757 + 2749`, margin 17 out of 12489 (0.14%)".
12. Second kernel check, `proofs/CoveringCert2.lean` (`D_11_13_lp` / `D_13_17_lp` / `lp_ladder`), star form: 11->13 width 20, "20 integers, EIGHTEEN 1s", sum 22, max over tuples 21, margin 1; 13->17 width 28, "28 integers, all in [2,5]", 94, 92, margin 2; 17->19: 9757, 9740, margin 17 (L240-258). "Both new vectors are palindromes again. So the vehicle now proves THREE CONSECUTIVE (D) RUNGS in the kernel" (L261-262).
13. Kernel cost: "the 72 single-phase and 335 phase-pair evaluations of a 37-term sum are 11 `decide +kernel` declarations that elaborate in seconds" (L266-268).
14. Consistent certificate form `theorem cert : sum_S (max over the phase tuples of S of a_j) < sum_r y_r * (1 - lam^r_0) := by decide` (L280-284); "Smallest instance: machine 11, 26 integers, 464 rational operations, proving F(11) <= 16 = F(7) + 11. Machine 13: 106 integers over denominator 37, 2,868 operations, proving the rung the (D) ladder records as TIGHT (margin 0)." (L286-288).
15. Costello-Watts transfer, "Measured, not asserted (`research/cw_transfer.py`, end-to-end soundness checked against brute force over whole periods): the transferred bound proves F(13) <= 35, F(17) <= 65, F(19) <= 110, F(23) <= 230, F(29) <= 322 - ... 3.2x to 7.5x above the true F" (L387-391).
16. Self-similarity law (object a.11): "Asserted term by term" (L382).
17. "For weights 4/(q_i q_j) the maximum spanning tree is the star at the smallest gear, so Hunter-Worsley collapses to Kounias with k = 5 here." (L411-412).
18. Round 27, KERNEL-CHECKED (`proofs/CaseSplit.lean`, `proofs/CaseCert23*.lean`): `theorem CaseCert23.D_19_23_case (n : ℕ) : Machine23.g23 n ≤ 25 + 23`, with `CaseCert23.F_le : Machine23.g23 n ≤ 48` and `CaseCert23.no_run : 1 ≤ p → ∃ i < 48, Machine23.Exposed23 (p + i)`. "No census hypothesis, no period, no `native_decide`; the inputs are the seven primes 5..23 and 574 small integers per case." (L432-454).
19. LOWEST-BLOCKER LEMMA: "If position x is blocked by at least one free gear, then 1 + #{(a,b) : a < b, both block x, no gear below a blocks x} = #{a : a blocks x}"; summed, `sum_a |A_a| >= |pos| + sum_{a<b} n_ab`. In Lean `CaseSplit.lowest6`, `lowest7`, "NO AXIOMS AT ALL" (L482-492).
20. "THE CUTS ARE NEVER USED. All 75 certified cases of rungs 19->23, 23->29 and 29->31 have every coverage row equal to the base cut" (L496-498); `rows_all_base_cut` "asserted for all 75 cases" (L468-469). Zero exceptions in 75 cases.
21. "THE RECURSION ROW IS 96% A KOUNIAS ROW AT THE SMALLEST FREE GEAR. At 29->31, `n_ab = 0` for 52,173 of the 54,145 gear-index-1 columns" (L501-503).
22. Cost table: 19->23: 5 cases, 6 free gears, |pos| 28-29, 574 numerals/case, ~55 s/case; 29->31: 35 cases, 7 free gears, |pos| 30-33, 978 numerals/case, 4m10 solo; "the 35-case rung built in 47 MINUTES WALL" (L511-516).

## Regularities whose mechanism is open

1. The star-form certificate at 11->13 is "20 integers, EIGHTEEN 1s", margin 1; at 13->17 "28 integers, all in [2,5]", margin 2 (L256-257). mechanism: open for these shapes.
2. The consistent certificates' "weights snap to ONE COMMON DENOMINATOR" (L274); machine 13 denominator 37 (L287); machine-19 certificate denominator 1101 (L236); case certificates "denominators <= 5 bits" (L521-522). mechanism: open.
3. Round 22's `W*` at 17->19 equals the budget exactly: "(D) PROVED, EXACTLY TIGHT" (37 = 37, L87); margin "17 out of 12489 (0.14%)" (L238). mechanism: open (later relabelled "a Kounias-family statement", L66).
5. All star-form and machine-19 dual vectors are palindromes (L234-235, L261). The document attributes it to "the machine's mirror symmetry `k -> -k` appearing in the dual" (L235); stated, not derived.
6. Machine 13's rung is one "the (D) ladder records as TIGHT (margin 0)" (L288).

## Construction arguments

1. "Because CRT realises every combination of per-gear phases, choosing the window's position IS choosing one phase per gear - so F(M) - 1 = the largest W for which the phase-covering integer program is feasible, EXACTLY (not a model)." (L25-28). Completed.
3. Pair visibility: "Pair variables enter the level-2 LP only NEGATIVELY, so if some phase pair of (q_a, q_b) blocks no common position of [0,W), putting all that pair's mass there makes its contribution identically zero ... Each of the 4 tooth combinations rules out at most W phase pairs, hence q_a q_b > 4W => the pair is INVISIBLE" (L118-124).
4. The palindrome: "`y_i = y_{36-i}` exactly - which is the machine's mirror symmetry `k -> -k` appearing in the dual" (L234-235). Stated.
5. The star form: "bounding `max_r S_5(r)` and `min_(r5,rj) P_j(r5,rj)` separately lets gear 5 use two different phases. Keeping the phases under ONE quantifier ... is the `k = 5` STAR case of marginal consistency, available precisely because the optimum is supported on one distinguished gear" (L244-251).
6. Self-similarity: "the slots blocked by BOTH gear q_i and gear q_j are four arithmetic progressions mod d = q_i q_j, and under t |-> (a - c)/d each of them, seen by the gears below q_i, is again a TWO-TEETH MACHINE ... So the twin machine is self-similar under 'restrict to a pair modulus', at the cost of a different tooth separation." (L376-382).
7. Lowest blocker: "only the LOWEST blocker can be the `a` of such a pair, and it pairs with each of the other blockers exactly once" (L485-486). Completed (kernel, no axioms).
8. "one gear below suffices to cover the whole two-gear overlap. Only the pairs whose lower gear is the SMALLEST free gear (which has nothing below it) carry a systematically nonzero coefficient." (L503-505). Stated as the reason for the 96%.
9. "Domains shrink only when OPEN positions are prescribed (the windowed instance); a case split prescribes none, so every gear ranges over all its phases." (L465-467). Completed.
10. Scaling of the case-split vehicle: the block maxima grow "like the sum of products of pairs of free gears: about x2 per rung, against the case count's primorial" (L524-527). The line

## The owner's words

1. "Established round 21 (human matrix directive: "try different matrix shapes and operations")" (L11-13).

## Open leads

1. Machine 23 Kounias threshold: "the feasible endpoint at 89 was not recomputed exactly in round 22" (L74-75).
2. Sharp block-independent degree-2 threshold at machine 19: "it is 35 or 36" (L64-65) in this document.
3. "The live next construct is MORE CONSISTENCY (Sherali-Adams level 2), which costs columns, not moment degree" (L323-324). Not carried out in this document.
4. "It does name the next construct: replace the LP's crude pair term by the recursive exact one - column generation by self-similarity." (L401-403).
5. "THE E-TERM IDEA: two worst cases that cannot be attained simultaneously, worth one unit each. That is exactly the species of argument our tolerance route keeps needing." (L383-385). Nothing later picks it up.
6. "A SELF-SIMILARITY LAW FOR OUR MACHINE" (L375-382): stated and asserted; no later use in the document beyond naming the next construct.
7. Kernel-checkable candidate not reported as done: "the closed-form corollary at a fixed machine (one line of integer arithmetic per W)" (L218-219).
8. Rungs 23->29 and 29->31: "All 75 certified cases of rungs 19->23, 23->29 and 29->31" exist on disk (L496-497) and 29->31 has a build time (L513-516), but the only kernel theorem displayed is `D_19_23_case` (L449); the kernel status of 23->29 and 29->31 is not stated as a theorem here.
9. Scaling: "In the kernel the case count, not the column count, is what will bite - at the measured 1.34 min/case throughput (two workers), k = 3 (385 cases) is ~8.6 h and k = 4 (5,005 cases) is ~5 days." (L527-529). The document ends there.
10. "NOT independently confirmed." (L428).
11. "Jacobsthal upper bounds: the mechanism produces certified h-type upper bounds for arbitrary gear sets (nothing here is twin-specific)." (L314-315).
