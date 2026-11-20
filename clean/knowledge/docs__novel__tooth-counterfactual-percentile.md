# docs/novel/tooth-counterfactual-percentile.md

## Objects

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
- a13. THE PEEL BOUND: "a depth-3 window's span is at most F_2 + min(g_L, g_R)" (L340-341).
- a14. SPEC_J := max(F_2 .. F_J) <= F_2 + s_min (L354).
- a15. L(M; q') = "the longest run of consecutive gaps of M with residues mod q' in {0, +d, -d} (d = 2v_q') whose nonzero classes strictly alternate = D_g - 1 = A_kill - 1 = J_max - 2" (L398-400).
- a16. Admissible (a,b,a): "some residue mod 5 (and mod 7) carries the partial sums r, r+a, r+a+b, r+2a+b outside the gear's tooth pair" (L421-422).
- a17. Depth-2 slack = F(M) + q' - F_2(M) (L445).
- a18. The self-mirror 2-window, d_0, wrap-pair members (L459-464).

## Laws, each with its status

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

## Regularities whose mechanism is open

- c1. "THE TWIN MACHINE'S RECORD GAP IS IN THE BOTTOM FIFTH TO QUARTER OF ITS OWN COUNTERFACTUAL DISTRIBUTION AT EVERY MACHINE TESTED" (L37-38); "Mechanism: NOT explained" (L4); "The ~20% plateau holds (11.9% against 20.0 / 18.1 / 26.4 / 17.1 ... five machines, no drift toward the median)" (L175-176).
- c2. Depth trend: at m19 "17.1% for F, 12.3% for F_2, 6.3% for F_3" (L156-157); at m23 F_2 "at the 3.1 percentile, far below F's own 11.9%"; "while m13/m17 said the opposite" (L177-179).
- c3. "the twin vector is a low-F outlier INSIDE the high-F class on every axis anyone has proposed" (L263-265): lowest-dispersion quartile (L110-114), class (1,1) (L250-254), letter class at 23->29 (L437-440).
- c4. Law margin: twin "at the 66.8-83.3 percentile of it at the four non-degenerate steps" (L205-207).
- c5. Increment-law violation rate over the full family "GROWS with the machine" (0 / 13.3 / 13.9 / 14.5 / 21.7; L212-213).
- c6. The most-explanatory gear is "NEVER gear 5, and eta^2 is NOT monotone in q"; on gears 5 and 7 the twin's value is the ARGMAX of the marginal F profile (L244-249).
- c7. The conditioning ladder "DEEPENS while the pinned set is small and then dilutes" (L257-260).
0 of 4 / 605 / 19,408 / 1,340 bare-letter deep words not admissible (L425-428).
- c9. "Every deepest word at every step is literal." (L414); family max L "is non-decreasing in the step" (L413-414).
- c10. "Deep words need one SMALL common letter (b = 3 or 5 maximises the mean L at every step from 13->17); the twin tooth is never the minimiser" (L436-437).
- c11. The increment (56.0%) and the budget slack (49.3%) "are undistinguished" at m23 (L179-180); budget slack 59.0% and 37.2% at the two largest steps (L223-225).
- c12. Depth 4 "is the MODE at 19->23, and depth 6 is populated" among residual violators (L333).
- c14. "Pinning v_q' (column B) never moves any placement by more than about 2 percentile points except at the degenerate 2-gear step." (L231-232).
- c15. "41-100% of depth-3 violators have their middle equal to the MINIMAL legal letter s_min" (L346-347).

## Construction arguments

- g1. "the tooth positions are FORCED by the twin constellation, since gear q blocks slot k exactly when 6k = +-1 mod q" (L10-12).
- g2. "Every member of V(y) has the SAME period P, the SAME number of openings prod (q-2) ... F is invariant under k -> +-k + b but NOT under k -> ck (scaling is not an isometry of Z_P), so F genuinely varies over V(y)." (L22-26).
- g3. P11: "coherent teeth should pack better" (L107-108).
- g4. P13: "By CRT every symmetric tooth vector is v_q = m^{-1} mod q for some integer m, and the twin machine is m = 6" - predicted "the feature is 'm is small'" (L116-118).
- g5. U12(ii): "gears 5 and 7 decide every <= 5-point shape (the completeness lemma), so the effect should be localised in (v_5, v_7)" (L237-239).
- g6. "Constructor's attainment theorem (R68) proves this for the TWIN machine from CRT plus the two-tooth structure; both ingredients survive moving the teeth, so the theorem should be family-wide - and it is." ... "the RECORD LAW is structural, and only the SIZE of Q*_J is arithmetic." (L294-298). Family-wide statement rests on the assertion at 27,570 machines (L289-290).
- g7. "F_2 >= g_L + w and F_2 >= w + g_R, so a depth-3 window's span is at most F_2 + min(g_L, g_R). Hence Q*_3 > F_2 + s_min forces MIN FLANK > s_min" (L340-343). Complete.
- g8. It needs the teeth." (L414-417). Stops there.
- g9. "its L <= 2 there is decided by gears 5 and 7 alone (R74's proxy doing real work)" where the alternation is not admissible (L431-432).
- g11. "So no argument that uses only 'same gears, same density, symmetric teeth' can prove it: the law needs the arithmetic." (L213-214); "The new gear's tooth position carries most of the law, the old machine's arithmetic the rest" (L218-219).
- g12. "The twin tooth vector at m19 is the m17 vector with one coordinate appended, and so on down, so the four percentiles are nested" (L72-73).
---

## Open leads

- f1. "MECHANISM: OPEN" (L105); "Three candidate mechanisms are now dead and the anomaly stands unexplained" (L266-267); "it is an interaction spread over the whole vector" (L265-266) is not identified further.
- f2. Percentiles of F and F_2 over the FULL family at m23: "The full family (A) at m23 is NOT measured." (L167); "The FULL (unpinned) family at 19->23 is still not measured." (L374). Round 30 enumerates the full 19->23 family for L (L391, L408) and does not report those percentiles.
- f3. "If the percentile is stable (~20%) the twin machine is a fixed distance into the tail of its own family; if it drifts to 50% the twin's advantage is a small-machine effect." (L89-91). Five machines reported; nothing beyond m23.
- f4. "the extremal problem 'which symmetric tooth vector maximises / minimises the maximal gap' (... the minimum is attained away from the twin vector at every machine tested)" (L99-102).
- f5. Terms to run: ..." (L378-386); "not yet checked" (L479-482).
- f6. The 23->29 rows are a 601-member / 8,414-row SAMPLE (L392, L409, L453).
- f7. The {5,7} admissibility statement is "not a theorem" (L477-479); "15 more use a+q'" (L427).
- f8. "Letter counts predict L weakly (spearman 0.2-0.4); the remainder is adjacency." (L440-441). Not developed.
- f9. "the general question of how much of the twin problem's difficulty is generic-sieve difficulty" (L102-103).
- f10. "the budget-slack null model is the manager's item U13 and this row is offered as an independent replication, not as a claim of that item" (L227-229).
