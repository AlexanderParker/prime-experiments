# docs/novel/covering-hierarchy-exactness.md

## Objects

1. The covering CSP: "slot position i of a candidate run is covered by gear q iff i = c_q +- u_q (mod q) with one free offset c_q per gear (u_q = 6^{-1} mod q), and by CRT F(M) = 1 + max{ L : [0, L) coverable }" (L11-14).
2. LEVEL 1 "(fractional cover): one distribution per gear" (L19).
3. LEVEL 2 "SA2" "(pairwise / Sherali-Adams)": "a pseudo-moment matrix Y over the offset literals (q, c), with Y[a,a] = Y[0,a], per-gear exactly-one, full marginalisation ..., and CONDITIONAL covering ... slacks t >= 0 marginalising like moments. Objective V(L) = min sum_i t[i,0]. V(L) > 0 proves RUN(L) impossible, hence F(M) <= L. Matrix size 1 + sum_q q (73 at machine 19, 193 at 37)" (L20-26).
4. LEVEL 2 + PSD "SDP2": "additionally Y >= 0, imposed soundly by eigenvector cutting planes v'Yv >= 0" (L27-28).
5. Soundness anchor `V(F-1) = 0`; `L*(y) = min{L : V(L) > 0}`, so `F <= L*` (L30-31).
6. Exactness margin `V(F)` (L59-60).
7. The machine-free max-plus system `MF_m` with its "EXACT LP formulation (longest-path LP = Kleene closure ...)" (L99-101).

## Laws, each with its status

1. "(a) EXACTNESS THROUGH MACHINE 17. L* = F exactly at machines 11, 13, 17 (7, 11, 18). The pairwise LP - no PSD needed - COMPUTES the Jacobsthal-type maximum of these gear systems." Certified by "exact rational dual certificates verified in integer arithmetic" (L35-38).
2. "(b) THE BREAK AT MACHINE 19 ... L*(19) = 27 against F(19) = 25: V(25) = V(26) = 0." (L40-41). Status: "The SA2 verdicts V = 0 are LP-feasibility statements (solver-exact to 1e-15 residuals)" (L51-52).
4. "every certificate of F(19) <= 26 must use THREE-gear (arity-3) information; no pairwise-consistent reasoning, linear or semidefinite, suffices" (L47-48). Status as items 2-3 (LP part solver-exact, SDP part numerical).
5. "(c) VACUITY GROWTH. L*/F = 1.000, 1.000, 1.000, 1.080, 1.647, >= 1.721 at machines 11..29 (m23: L* = 56 vs 34; m29: V = 0 at every tested L <= 73, so L* >= 74; run terminated at its 5400 s cap)" (L54-56).
6. "The exactness margin V(F) collapses smoothly first: 5/6, 1, 0.169, 0, ... at 11/13/17/19" (L59-60).
7. "Soundness of V(L) > 0 => F <= L: PROVED (one paragraph ...)"; "Anchored by assert V(F-1) = 0 at every machine 11..23 and by the brute-force identity maxrun + 1 = F at machines 11..19" (L77-80).
8. Exact rational dual certificates: "m11, L=7 : bound 479/1152 > 0; m13, L=11: bound 1041/2081 > 0; m17, L=18: bound 1673/19767 > 0; m19, L=27: bound 2927/270613 > 0; m23, L=56: bound 3427/746861 > 0"; "Every positive number above was re-derived in a clean process on 2026-08-28" (L85-89).
10. `MF_m`: "12/12 steps integer-equal, so every convex relaxation of it - every Lasserre level, every SDP - returns exactly the closure value: the machine-free gap is 100% edge-set (support), 0% relaxation gap" (L100-103).

## Regularities whose mechanism is open

1. Exactness of the pairwise LP at machines 11, 13, 17: "The exactness itself is surprising: a polynomial-size LP computing h(P(17)-ish) exactly is not implied by anything we know" (L68-69). mechanism: open.
2. The exactness margin `V(F)` = 5/6, 1, 0.169 (54752/323401 numerical), 0 at 11/13/17/19 (L59-60, L125-126): "Its collapse to 0 between 17 and 19 is the mechanism's shadow" (L126); no closed form.

## Construction arguments

1. "slot position i of a candidate run is covered by gear q iff i = c_q +- u_q (mod q) with one free offset c_q per gear ..., and by CRT F(M) = 1 + max{ L : [0, L) coverable }. No period, no scan, no machine input beyond the prime list." (L11-16). Completed.
2. Soundness: "a genuine covering assignment induces a feasible point with t = 0; monotone; RUN feasibility downward closed" (L77-78). Completed (PROVED).
3. "every certificate of F(19) <= 26 must use THREE-gear (arity-3) information" (L47).
4. "Any route to (D) must grow arity with the machine or import realised-tuple (machine) facts - consistent with Constructor's CEGAR sizing (6,395 facts at 29->31)." (L106-108). The line

## The owner's words

none quoted. The document answers "the brief": "THE BRIEF'S ANSWER: there is no small arity-independent convex statement bounding osc(h)." (L98-99); the brief is not attributed to the human and its wording is not quoted.

## Open leads

1. "The construct that would make the L = 26 verdict exact: rational PSD completion / facial reduction of the converged point." (L90-91). Not built.
2. "m29: V = 0 at every tested L <= 73, so L* >= 74; run terminated at its 5400 s cap" (L55-56). `L*(29)` not determined.
4. "Does partial level 3 (triple moments on selected gear triples) certify L = 25 at m19, and WHICH triple is the obstruction? (Named construct, not built this round.)" (L121-122).
5. "Is there a hierarchy-exactness law: level r exact until some threshold y_r, with y_2 between 17 and 19? Level-3 exactness death would need m19+ level-3 runs." (L123-124).
6. "Does the exactness margin V(F) admit a closed form at 11/13/17 (5/6, 1, 54752/323401 numerical)?" (L125-126).
