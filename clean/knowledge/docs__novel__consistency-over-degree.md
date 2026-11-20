# docs/novel/consistency-over-degree.md

## Objects

1. `F(M) - 1`: "the widest window of slots that can be fully blocked"; "'is a window of width W blockable?' is an integer program whose LP relaxations give scan-free certificates" (L19-21).
2. Relaxation of DEGREE l: "keeps, per l-subset of gears, a joint distribution over those gears' phases" (L21-22).
3. MARGINAL CONSISTENCY: the requirement that the pair block (a,b)'s "marginal on gear a equal gear a's own phase distribution" (L32-37).
4. BLOCK-INDEPENDENT degree-l relaxation: "One distribution z_S per gear subset S, |S| <= l, over the distinct sets of window positions that all of S block simultaneously. Row per (position i, cut lam): sum_S lam_S m_S(i) >= 1 - lam_0, for every polynomial cut lam of degree <= l with lam(x) >= 1 at every nonempty atom x" (L70-74).
5. CONSISTENT degree-l relaxation: "The same, but the columns are genuine PHASE TUPLES and every block of size k is forced to agree with each of its (k-1)-subsets" (L76-78).
6. `W*`: "the smallest width at which the relaxation is infeasible; the integrality gap is W*/F" (L85-86).
7. Budget `B(y) = F(prev prime) + y`: the certificate width a rung landing at machine y needs (L204-205).
8. INFEASIBLE certificate: weights `y_r >= 0` on cut rows, `mu_S` on block rows, `nu` on consistency rows; infeasible if `sum_S max_{j in S} a_j < sum_r y_r (1 - lam^r_0)` (L266-272).
9. FEASIBLE verdict: "an exact rational point whose degree-<=l moment vector at EVERY position of [0,W) extends to a distribution on {0,1}^gears with zero mass on the empty atom" (L158-160).
10. PAIR-VISIBILITY phenomenon (round 22): "q_a q_b > 4W => the pair drops out of the LP entirely, '0 of 6 pairs visible at machine 13'" (L196-197).
11. Uniform product measure: "a GLOBAL distribution, hence a feasible point of the consistent relaxation too" (L225-226).

## Laws, each with its status

1. `F(13) <= 20 = F(11) + 13`, "(D) AT 11 -> 13, PROVED" (L39); certificate "106 nonzero weights over a single denominator (37), verified by 2,868 rational operations" (L41-42). Document status: "SCRIPT-VERIFIED with EXACT rational arithmetic on both sides" (L3).
2. "By CRT, choosing a window position IS choosing one phase per gear independently, so max blockable width = F(M) - 1 EXACTLY" (L66-68; validity chain (a) L260-261, "Asserted against period sieves in round 22").
3. Both relaxations valid: "a blocked window gives an integral feasible point of each, so infeasibility at width W certifies F(M) <= W in both" (L80-81; chain (b) L262-265).
4. "infeasibility is monotone in W (a feasible point at W' restricts to one at every W <= W')" (L86-87).
5. Exact `W*` table (L90-94): machine 11: F 7, indep 8, cons 7; 13: F 11, indep 21, cons 14; 17: F 18, indep 30 (r24; was 31), cons 23; 19: F 25, indep 36, cons <= 33. "Both endpoints exact at every entry" (L88).
6. Round 25: consistent degree-2 relaxation INFEASIBLE at width 33 at machine 19, "lhs 57481/2048 < rhs 114989/4096, 20,919 ops, 573 rows, 17 cut iterations"; `W*_cons(19) <= 33` while `W*_indep(19) = 36` (L96-101).
7. Round-24 correction: "The true sharp block-independent degree-2 threshold at machine 17 is W* = 30, not 31: an exact certificate at width 30 ... and an exact feasible point at 29 whose completion is exhibited" (L117-120); "round 22's 8/21/31/37 are correct only as KOUNIAS-FAMILY thresholds" (L122-123).
8. "At machine 11 the consistent degree-2 relaxation is EXACT - W* = F = 7, gap 1" (L132-133).
9. Measured exact, machine 13 width 20: block-independent degree 2, 3, 4 FEASIBLE; CONSISTENT degree 2 INFEASIBLE, "sum of block maxima 660/37 < 664/37" (L144-150).
10. Measured exact, machine 17 width 28: block-independent degree 2, 3 FEASIBLE; CONSISTENT degree 2 INFEASIBLE, "2533/96 < 5081/192" (L152-156); degree 4 FEASIBLE (round 24, `decide_direct`, L293-298).
11. Consistent degree-3 LP "proves the same rungs (machine 11: 9 < 10; machine 13: 1305/128 < 1309/128)" (L164-166).
13. Certificate cost table (L48-54): ops versus period slots at machines 11, 13, 17, 19 (ratios 0.8x, 1.7x, 9.4x, 63.6x; round-22 consistency-free at 19: 1,092x).
14. "CONSISTENCY BUYS WIDTH, NOT MACHINES, and the round-22 vacuity ceilings all stand unchanged for the consistent hierarchy" (L227-228; repeated L324-326).
15. Falsification test: "at width F(M) - 1 a blocked window exists, so no certificate may be produced. Machines 11, 13, 17, 19 all return 'feasible', as they must" (L279-281).
16. Budget ratio `B(y)/F(y)` a rung needs: "2.29, 1.82, 1.56, 1.48 at the steps landing on 11, 13, 17, 19"; "never exceeds 1.48 again further up the ladder and dips to 1.08 at 31 -> 37" (L135-138).

## Regularities whose mechanism is open

1. The consistent gap is flat: "the consistency-free gap wanders (1.14, 1.91, 1.67) while the consistent gap is flat at 1.27-1.28. That flatness is the whole story" (L133-134); machine 19 at "<= 1.320" (L103). "the flat gap is exactly the property that would have to survive" (L139-140). mechanism: open for the flatness (machines 13, 17, and a bound at 19; machine 11 is 1.000).
2. The certificate weights "snap to a single common denominator (machine 13: denominator 37)" (L273-274; also L41, L313). mechanism: open.
3. Round 22's miss "by EXACTLY ONE unit (it proved F(13) <= 21 where 20 was needed)" (L23-24): the document attributes the missing unit to consistency (L251-252); reason: open for the size being exactly one.

## Construction arguments

1. "By CRT, choosing a window position IS choosing one phase per gear independently, so max blockable width = F(M) - 1 EXACTLY" (L66-68). Completed (used as validity chain (a), L260-261).
2. Why degree cannot substitute for consistency: "A degree-l cut is a statement about ONE POSITION ... Marginal consistency is a statement ACROSS BLOCKS: it forbids gear a's own phase distribution and the pair (a,b)'s phase-pair distribution from being different objects. Without it the LP can have gear a spread its phase to cover well while the pair block simultaneously pretends a and b are arranged to overlap as little as possible - and no per-position moment inequality detects that" (L173-184). An argument about the LP vehicle; completed.
3. "Under consistency no pair can leave the LP, because it cannot choose a zero-overlap phase pair unless its marginals allow it" (L199-200). Completed.
4. Where the vehicle stops: "The uniform product measure is a GLOBAL distribution, hence a feasible point of the consistent relaxation too - so CONSISTENCY BUYS WIDTH, NOT MACHINES" (L225-227). The line

## The owner's words

none quoted. The document refers to "the brief" - "since the brief asked for it as a table of machines against degree" (L230-231) - without attributing it to the human; the response written is "the axis is FLAT ... it never started" (L231-234).

## Open leads

1. `W*_cons(19)` exact value: "NOT pinned - a bisection below 33 needs an exact FEASIBLE verdict at the trial width ... rationalising the LP's own point does not reliably land exactly in the consistent polytope ... The sound route is a global point, consistent by construction; see the round-25 correction C4 in `recursion-consistency-composition.md`. Recorded as an open cell rather than guessed." (L103-111).
3. "The right direction is more consistency (Sherali-Adams level 2 and up), which costs columns rather than moment degree." (L310-311). Not carried out in this document.
4. Formalisation leads: "round 22's consistency-free certificate is the better object by a factor of 17 and should be the one formalised" (L56-57); "It gives the formalist a smaller certificate species ... the Lean object is a list of INTEGERS plus one denominator" (L312-314).
5. "How far up the ladder does one level of consistency reach?" (L318-319).
6. "Is there a machine at which consistency at degree 2 stops but consistency at degree 3 continues? The columns make this expensive above machine 19." (L320-321).
7. "the flat gap is exactly the property that would have to survive" (L139-140): no test of whether it survives beyond machine 19.
