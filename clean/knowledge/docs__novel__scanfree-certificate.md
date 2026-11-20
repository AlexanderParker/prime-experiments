# docs/novel/scanfree-certificate.md

## Objects

- a2. THE REALISABILITY CSP: "Slot k is blocked by gear q exactly when k = +-u_q mod q, u_q = 6^{-1} mod q. By CRT a slot is the same thing as a phase vector (a_q)_q, a_q = k mod q"; prefix-sum points X = {0, v_1, v_1+v_2, ...}; interior points Y = (0, span) \ X; constraints (open) and (cover) (L32-43).
- a3. The oracle (crt_dict.py): backtracking with "(i) bitmask coverage, (ii) branching on the uncovered point with fewest live options, and (iii) a CAPACITY BOUND" (L49-53).
- a4. THE DICTIONARY: "D_1 = {v : realised}, D_m = {t + (v) : t in D_{m-1}, t[1:]+(v) in D_{m-1}, realised}"; "F_j(M) = max span in D_j" (L59-62).
- a5. Overlap lemma R45: "every contiguous sub-tuple of a realised tuple is realised" (L56-57).
- a7. History abstraction A_4 of R49 (L62-63), "the exact-F engine" chain_a4.py (L11, L135).
- a8. THE TWO-GAP LAW, COVERING FORM: "For every pair (g1, g2) with g1 + g2 > F(M) + q', the system 'the three points 0, g1, g1+g2 open, all g1+g2-2 interior points covered by the gears <= y' is INFEASIBLE." (L164-166).
- a9. Three "machine-free instruments": CAPACITY "(the counting side)"; THE FIRST MOMENT "(independence model, rho = prod (1 - 2/q))"; ASYMPTOTICS (L168-188).

## Laws, each with its status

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

## Regularities whose mechanism is open

- c1. The certified bound equals the budget at all four steps (48/48, 63/63, 74/74, 95/95; L123-126, L132); no comment in the document.
- c2. The true two-gap increment stays below q' at all nine machines (true increment 4, 5, 7, 6, 5, 12, 10, 2, 12; ratio 0.05-0.39; L179-180); the first-moment model "gets the two-gap law RIGHT at every machine" (L177-178), with "the missing step" named at L191-193.
- c3. Capacity "kills only pairs with BOTH gaps near F and never the asymmetric ones" (L173-174).
- c4. "Unlike the histogram (X35) and the corridor (X34), which both saturate at 2F, independence does not saturate." (L181-182).

## Construction arguments

- g1. "By CRT a slot is the same thing as a phase vector ... k + i is blocked by q iff a_q = +-u_q - i. The period never appears; only pi(y) - 2 variables with domains of size <= q do." (L33-47). Complete (QED L47).
- g4. "the input each rung consumes is only (y, q', F(M)), and F(M) is itself an output of the previous rung (A_4 over the previous dictionary), so the ladder is self-propelling" (L150-152).
- g5. "the two-gap law is comfortably true for a FIRST-MOMENT reason with a polylog-vs-linear margin, and the missing step is not a better inequality but an unconditional transfer of that first moment into a bound" (L190-193).

## Open leads

- f1. "Not yet checked (agent without web access). Terms for the manager: ..." (L199-208);
- f2. "an unconditional transfer of that first moment into a bound" (L192-193): named as the missing step; nothing later in the document.
- f4. "the ladder is self-propelling" (L150-152); the document runs it through 31 -> 37 only (L131-133), and the exact-F engine through 29 -> 31 only (L135-138).
- f5. The 31 -> 37 run has no independent gate: "No scan and no dumped dictionary exists at this step." (L133); gates against dumps cover "the first three" steps (L4-5).
