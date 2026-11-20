# docs/novel/recursion-consistency-composition.md

## Objects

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

## Laws, each with its status

- b1. IDENTITY open(r) = W - sum_q S_q(r_q) + sum_{i<j} N_ij(r), "asserted at every phase tuple of machines 11 and 13, whole period" (L104-105).
- b2. f <= open pointwise; the row valid at every fully blocked window (L109-112). "Soundness of the row, asserted: f <= open at ALL phase tuples of m11, m13, m17 (W = 23 and 28) and m19 (W = 33 and 37) - full period, no sampling (85,085 and 1,616,615 tuples at m17/m19); plus 200+ n_ij cells re-derived by brute force ... at m23 (W=48) and m29 (W=63)" (L120-123).
- b3. C1 closed form E_u[f] = W*Pi(y) - Delta(y,W); "Exact: W_u = 10 / 48 / 83 / 135 / 211 / 362 / 558 at y = 29 / 31 / 37 / 41 / 43 / 47 / 53 against budgets 63 / 74 / 95 / 129 / 134 / 150 / 156" (L27-34).
- b4. C2: "an exact certificate of width 33 with no recursive row at all was produced this round (lhs 57481/2048 < rhs 114989/4096, 20,919 ops, 573 rows, 17 iterations)"; "W*_indep(19) = 36" (L41-44).
- b5. C3: "At m19 width 33 the composed certificate costs 19,653 ops against the consistent-only 20,919 - a factor of 1.06" (L49-50).
- b6. C4a exact rational feasible points of the full composition at budget width: 19 -> 23 width 48 (t = +0.0368, 1,640 rows, 54 iterations, row slack +0.5309); 23 -> 29 width 63 (t = +0.1363, 1,451 rows, 29 iterations, row slack +0.8384); "saved and re-verified from disk in a second pass from a clean process" (L61-69).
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

## Regularities whose mechanism is open

- c1. Flat gap of the full composition: 1.000 / 1.273 / 1.278 / 1.320 at m11..m19 (L161, L186-190); "FLATNESS BELONGS TO CONSISTENCY AND SURVIVES COMPOSITION" (L162) is stated with mechanism: open.
- c2. The row-only gap "wanders and grows", 1.57 -> 3.26 (L158-160).
- c3. Certificate size: 2-3x smaller at budget widths (L170-173, L181-182) but factor 1.06 at m19 width 33; "The saving is a budget-width phenomenon." (L50-51). mechanism: open.
- c4. E3: improvement of composed W* over consistent W* at m11/13/17 "is ZERO units" (L143).

## Construction arguments

- g1. "f(r) ... satisfies f <= open pointwise, so every fully blocked window satisfies [THE ROW]" and "The row is valid, so every certificate remains a proof of F(M) <= W." (L109-115). Complete.
- g2. "the row is NOT a moment functional of the coverage indicators - its n_ij carry sub-machine survivor counts - so the uniform-product-measure vacuity argument does not apply to it." (L116-118).
- g3. E1: "CRT makes the phases independent, so max of the sum = sum of the maxes; all recoverable slack is in the pair term" (L132-134). Marked HELD.
- g4. E3: "(q_i q_j > W kills them)" - why at least two thirds of the i>=1 pair tables are identically zero (L139-142). Marked HELD.
- g5. E5: "the residual worst-casing inside n_ij (each pair term privately minimises the lower gears' phases) is the same consistency failure one level down" (L151-153).
- g7. C4: "the consistency links are sums that rounding does not preserve" ... "a global point ... whose degree-2 marginals come from one distribution and therefore satisfy every consistency link at every level" (L77-83). Complete as stated.
- g8. C1: "The gain is exactly linear in W and Pi(y) is positive at every machine, while Delta grows strictly sublinearly (measured ...), so EVERY machine has a finite threshold" (L29-32). Rests on the measured doubling factor (L30-31).
- g9. "the required budget ratio B(y)/F(y) ... means any vehicle must be NEAR-TIGHT EVERYWHERE" (L128-130).
---

## The owner's words

none attributed to the human. The entry quotes "the round-24 brief: does marginal consistency COMPOSED WITH the Costello-Watts recursion reach further than either alone?" (L16-17) and "the brief required it" (L127), author of the brief not stated.

## Open leads

- f1. "the search has NOT been re-run for this specific object" (L208).
- f2. "Consistency INSIDE the recursion (STAR-3 ... class built, never measured) is the named next construct" (L221-225). Not picked up inside this document (the companion product-measure-frontier.md, section 1 of this report, measures STAR-3 margins at L259-282 there).
- f3. "Attribution at m19 (consistency alone vs composition at width 33) not run." (L226; also L197-199). Picked up by C2 (L38-46).
- f4. W*_indep(19) "is 35 or 36 ... the deciding run at 35 was resource-starved" (L194-196); section 0 states "W*_indep(19) = 36" (L41) without describing the run at 35.
- f5. Consistent-only W* at machine 19: "not computed (r23 stopped at m17)" (L190-191). C2 gives a consistent-only certificate at width 33 but no threshold.
- f6. "23 -> 29 ... NOT DECIDED (run starved by box-wide memory exhaustion at iteration 1 ...)" (L175-179). Picked up by C4a (L64-65).
