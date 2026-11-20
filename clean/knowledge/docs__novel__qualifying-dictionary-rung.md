# docs/novel/qualifying-dictionary-rung.md

## Objects

- a1. Requirement (D) at a step M -> M + q': "every gap of the new machine is at most F(M) + q'" (L40-41).
- a2. Qualifying spectrum Q_j(M; a): "the largest sum of j consecutive gaps of M whose j-2 INTERIOR gaps all reach a", with "a = 2u'' ... the tooth floor of the gear after q'" (L54-56).
- a3. D_j(M; a) = "{ (g_n, ..., g_{n+j-1}) : g_{n+1}, ..., g_{n+j-2} >= a }", the family "of REALISED qualifying j-windows, one set per depth" (L62-64).
- a4. K = "the longest run of consecutive gaps of M that reach a" (L67).
- a5. The DICTIONARY: "a list of 15,860 short integer tuples that is all the certificate ever reads" (L44-46).
- a6. Census29 (and Census31): "the single open input - that those six lists CONTAIN every realised qualifying window of machine 29, and that no six consecutive machine-29 gaps reach 10" (L83-85).
- a7. Census29P: "Census29 with every clause restricted to opSeq29 n <= P - the 214,708,725 openings of one period" (L27-29).
- a8. Periodic.index_reduce: "every index's forward gap word is the forward gap word of an index whose opening lies in the first period" (L29-31).
- a9. The four gates: CHUNK INDEPENDENCE, CYCLIC SEAM, TRANSCRIPTION, CORPUS AGREEMENT (L149-163).
- a10. The STRATIFIED qualifying family (as the "right E" of verdict 15's "hE : realised ⊆ E" shape), set against the 4-tuple dictionary (L193-197).

## Laws, each with its status

- b1. MergeLaw.newgap_le_step "(R39, kernel-checked since round 22) turns F_2(M) <= B and Q_j(M; a) <= B for all j >= 3 into 'every gap of M + q' is at most B'" (L52-54).
- b3. Machine 29, floor a = 10, budget B = 74: |D_j| = 730, 3,692, 6,688, 3,915, 789, 46, 0 for j = 2..8; Q_j = 55, 65, 68, 71, 71, 71; "15,860 tuples in all; max_j Q_j = 71 <= 74, margin 3" (L74-81). Script-verified over the full 1,078,282,205-slot period (L8-9, L146-147).
- b4. `theorem D_29_31 (h : Machine29.Census29) (n : ℕ) : Machine31.g31 n ≤ 43 + 31` (L88).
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
- b16. Stated as OPEN: "Census29 itself. It is a full-period claim; no Lean kernel has seen machine 29's period and none is asked to." (L165-166); "Verdict 21 still stands: the census is not kernel-checked." (L35).

## Regularities whose mechanism is open

- c1. K "is small and does not grow with the machine the way the period does: measured 3, 4, 5 at machines 19, 23, 29" (L69-70); then "K is 3, 4, 5, 5" (L260-261).
- c2. "THE DICTIONARY GROWS ~3-5x PER GEAR WHILE THE PERIOD GROWS ~30x" - 990, 2,911, 15,860, 43,185 (L255-257; earlier "roughly 5x per gear", L119-121).
- c3. "Q_j saturates at 71 for j = 5, 6, 7 at machine 29 (and at 38 for j = 4, 5 at machine 19).
- c4. "THE QUALIFYING SPECTRUM IS NOT MONOTONE" at machine 31: "it rises to a peak at j = 5 and then FALLS"; at 19, 23, 29 it "was non-decreasing and then saturated" (L267-274). A mechanism is proposed "to test" (L281-284) and not tested.
- c5. "the constraint that binds the 31->37 rung is a FIVE-gap window with three qualifying interiors" (L275-277).
- c6. max_j Q_j sits under the budget at all four machines (38/48, 60/63, 71/74, 91/95; L249-253); the table gives mechanism: open for the margins.

## Construction arguments

- g1. "The family is finite and short, because qualifying runs terminate. Let K be the longest run of consecutive gaps of M that reach a. Then D_j = empty for j > K + 2" (L66-69).
- g2. "without the floor a, the analogous dictionary would have to describe every window and would be the period again. The floor is supplied by the NEXT gear's teeth, so the object that makes the certificate finite comes from one step further up the ladder" (L112-116). Stops there.
- g3. index_reduce "needs only that the opening PREDICATE is periodic (one omega per gear) - NO walk and NO base case - which is why it works at a machine whose period a kernel will never enumerate" (L31-33). Complete (kernel theorems L22-25).
- g4. "A window straddling a chunk junction ... cannot survive this: the two runs put their junctions in entirely different places." (L151-154).
- g5. "its qualifying subgraph has CYCLES, so no potential over it is finite" vs "the STRATIFIED qualifying family, which is three times smaller and acyclic by construction" (L194-197).
- g6. "the certificate at a step has size O(sum_j |D_j|), which is governed by the tail behaviour of the gap distribution above a and not by the primorial" (L117-119).
- g7. "the floor a rose from 10 to 12 between them, which is the effect that should suppress K" (L264-265). Stops there.
- g8. "as j grows the interiors are forced to be large (each at least a) AND numerous, and past some depth the arithmetic that permits many large gaps in a row also forces the two END gaps to be small. Q_j turning over is that trade crossing." (L281-284).

## The owner's words

none (L232 "Terms for the manager" addresses the manager; no words of the human are quoted).

## Open leads

- f1. "Not yet checked (agent without web access). Terms for the manager: ..." (L232-242); "The honest shadow to check: run-length / cluster expansions ..." (L128-130).
- f2. "does K (the longest qualifying run) stay small? ... Section 7 adds one data point: "Two consecutive machines at K = 5 is weak evidence" (L263-264). Not settled.
- f3. "Chaining that - so that ONE census at a small machine underwrites every rung above it - is the construct this document does not build." (L223-225).
- f4. Saturation of Q_j "is unexplained and looks structural" (L226-228).
- f5. "There is a plain mechanism to test ... Whether the turnover point is a function of a and F alone is open and cheap to measure - it needs only the dictionaries this vehicle already produces." (L281-286).
- f7. "the Q_j ladder is a refinement of h_2 that is not tabulated anywhere we know" (L209-210).
