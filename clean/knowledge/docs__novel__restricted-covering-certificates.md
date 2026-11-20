# docs/novel/restricted-covering-certificates.md

## Objects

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
- a15. MIRROR(ws) = ((1 - W - ws) mod q), with reflect(i) = W - 1 - i (L509-511).
- a17. `zeta_fast` and `completable_fast` (L614-622).
- a18. Depth-J qualifying window OP = {0, a_1, a_1+a_2, ..., W} ("the depth-2 member of Mechanic's Q*_J family", L653-655).

## Laws, each with its status

- b1. SOUNDNESS "(proved, elementary)" of the restricted vehicle (L81-88).
- b2. RELATION TO STAR-3 "(proved)": "'all cases infeasible' implies 'STAR-3 infeasible' and not conversely" (L104-112).
- b3. Kernel: `CaseCert23.D_19_23_case (n) : Machine23.g23 n <= 25 + 23`, "axiom footprint the standard three, no native_decide, no census hypothesis and no period anywhere in the derivation" (L12-16).
- b4. "EVERY CERTIFIED CASE OF THE THREE LADDER RUNGS ON DISK USES ONLY THE BASE CUT (rows_all_base_cut, asserted for 5 + 35 + 35 cases ...)" (L18-21).
- b5. Recursion row = lowest-blocker identity, "sum_a |A_a| >= |pos| + sum_ab n_ab", formalised as CaseSplit.lowest6/7 (L24-29).
- b6. "n_ab is ZERO for 96.4% of the gear-index-1 columns at 29->31 (1,972 of 54,145 over the 35 cases)"; per-case check "from 9m01 to 4m10 solo"; 35-case rung "built in 47 minutes wall at two workers" (L30-35).
- b7. RESULT 1, 19 -> 23 at width 48, gear 5 held: |pos| = 29, 29, 29, 29, 28; cols 3381; cert ops 7,525 / 7,687 / 8,095 / 7,873 / 7,497, total 38,677; "ALL FIVE CASES CERTIFY - and at ITERATION ZERO"; case 0 "202/7 < 607/21"; recursion-row weights "yff = 8/21, 8/15, 9/16, 5/13, 1"; margins "451/15 < 452/15, 382/13 < 383/13, 282/7 < 286/7" (L121-135).
- b8. THE LADDER (L142-147), case-split certificates at budget width, "hypothesis-free": 19->23 W 48 held (5) 5 cases 38,677 ops; 23->29 W 63 (5,7) 35 cases 362,049 ops "25 < 26"; 29->31 W 74 (5,7) 35 cases 576,472 ops "92/3 < 94/3"; 31->37 W 95 (5,7,11) 385 cases 8,388,426 ops "32 < 34"; 37->41 W 129 (5,7,11) 385 cases 12,778,058 ops "95/2 < 97/2".
- b11. RESULT 2 table of E_u[f_w] at budget widths m41..m53 (L186-195); "NOT ONE CASE has E_u[f_w] <= 0" (L197). Degree-2 side: at machine 41 the unconditional uniform measure "IS completable (n = 11)"; conditional (n = 10, n = 9) "both give moment vectors with an exactly-verified violated degree-2 cut" (L200-204).
- b12. RESULT 3, machine 41 width 129 (L213-216): (5) |pos| 78, 87.0713 -> 86.7556 (10 passes, 855 rows), residual 8.76 (11.2%); (5,7) |pos| 55, 57.6287 -> 57.2808 (12 passes, 692 rows), residual 2.28 (4.1%); (5,7,11) |pos| 46 "CERTIFIED AT ITERATION ZERO, 34,774 ops, 2.1 s". "A random sample of eight k = 4 cases certifies 8/8 at machine 47 and 6/8 at machine 53" (L219-223).
- b16. RESULT 5, machine 19: exact gap-value set "{1..18, 20, 21, 22, 23, 25} (period scan)"; "the vehicle certifies 24, 27 and 29 - all genuine HOLES, two of them BELOW F(19) = 25 - and refuses at 22, 23, 25, which are attained" (L271-274).
- b17. RESULT 6, machine 23, span 40, split (2, 38): plain windowed vehicle "after 61 cut passes and 91 s its LP maximum is 39.7689 against the 38 it must beat, a 4.7% residual.
- b18. RESULT 7, rung 41 -> 43, W 134, held (5,7,11): "ALL 385 CASES CERTIFY", 18,649,193 ops, "all 385 from disk"; case (0,0,0) "3523/128 < 1763/64"; "the SMALLEST margin over all 385 cases is 19/100000"; "371 certify at ITERATION ZERO ... and 14 need between 2 and 7 cut passes" (L294-303). "the ladder now stands at TEN rungs" (L310-312).
- b19. RESULT 8, increment width, six literal steps certify (L327-333): 11->13 (s_min 4, F_2 11, W_inc 15, k 1, 5 cases, 4,416 ops); 13->17 (6, 16, 22, k 1, 5, 10,620); 17->19 (6, 25, 31, k 1, 5, 22,409); 19->23 (8, 31, 39, k 2, 35, 203,921); 23->29 (10, 39, 49, k 2, 35, 365,473); 29->31 (10, 55, 65, k 2, 35, 574,172). "W_inc is strictly smaller at every step" (L323).
- b20. Realisability witnesses "at machines 11, 13, 17, 19, 23, 29 realise spans 11, 16, 25, 31, 39, 55 - the recorded F_2 values"; machine-19 witness split (10, 21); "the machine-29 witness independently reproduces the project's F_2(29) = 55 with no scan" (L347-352).
- b21. RESULT 8b: pre-registered E3 held (F(31) <= 58 at k = 3); E2 "held where tested: the 29 -> 31 rung at budget width 74, certified at k = 2, re-certifies at k = 3 (385/385, 5,220,357 ops)" (L368-377).
- b22. RESULT 9: "At 19->23 (5 cases) and 29->31 (35 cases) every case certifies at iteration zero, so every row of every certificate is the BASE CUT"; "The degree-2 structure of the vehicle enters these certificates ONLY through the recursion row's n_ij coefficients." (L379-387).
- b23. 2B.1: "SEEDED WITH THE LIFTED DUALS, EVERY CERTIFIABLE CELL CERTIFIES AT ITERATION ZERO"; "A CELL CAN NOW BE PROVED UNCERTIFIABLE"; Measured this round / theorem cited to product-measure-frontier.md section 7.
- b25. 2B.3 emitted increment certificates (L459-465): min margin 1, 2/3, 1/5, 1, 1/8, 1/384; witness splits (5,6), (5,11), (7,18), (10,21), (5,34), (20,35). GATE "re-verifies all 120 case certificates and all 6 witnesses FROM THE JSON ALONE in 35 s" (L467-471).
- b26. 2C, 31 -> 37 at budget width 95 (L488-496): k = 1 case (0) "V* = 63.7758 >= |pos| = 57 offset +6.776"; k = 2 "26 of 35 NOT certifiable, 22 of them with an EXACT in-polytope point (V* - |pos| from +0.798 to +2.172); 9 certifiable (lifted polytope EMPTY); 4 ASYMPTOTE with no exact witness constructed (a float reading at +0.456, labelled, not a verdict)"; k = 3 "ALL CERTIFIED, every one at ITERATION ZERO off the base cuts alone, 8,388,426 exact certificate ops, margin column min 1/5, max 3". "k = 3 IS THE SMALLEST k THAT CERTIFIES THIS RUNG" (L498).
- b27. MIRROR LEMMA: "reflect(hits(q, r, W)) = hits(q, (1 - W - r) mod q, W)"; V*, |pos| and certificate cost equal on mirror cases. "A LEMMA, NOT A MEASUREMENT", proof L514-517. Gate: machine 37, W = 95, k = 2, "the map preserves BOTH V* and |pos| at ALL 35 cases, and those 35 cases carry only 11 distinct (V*, |pos|) pairs" (L506-521).
- b29. Gate `star_case.py GATE` items 1-7 (L585-600), including "RelaxStar(held=(), open=()) is IDENTICAL to round 25's RelaxCF at machines 11/13/17/19"; soundness check: "at machine 23 (F = 34) width 33 is not certified in any case" (L605-606).
- b30. completable_fast timings: "n = 8, 1.86 s -> 0.02 s; n = 9, 46.45 s -> 0.27 s; n = 11, a call that did not finish in ten minutes -> 16.7 s" (L619-620).
- b31. Cited: "F_2(47) = 134 cost a 529 s transfer scan, superseding a standing range [119,141]" (L648-649).
- b32. Two statements about exactness on the level-2 dictionary at machine 19 both appear: "the vehicle is NOT exact: NINE unrealised cells are not certified" (L255) and "on machine 19 the LP relaxation has NO INTEGRALITY GAP on that family over the range tested" (L569-570), "Measured exact at machine 19 over spans 20..66" (L686).

## Regularities whose mechanism is open

- c1. "Each extra held gear multiplies the case count by that gear and buys roughly a halving of the residual." (L158-159; L218-219: 11.2% -> 4.1% -> certified). Posed as open: "WHY does the residual halve with each held gear, and does it always cross?" (L692-693).
- c2. Iteration-zero certification: all cases at 19->23, 29->31 (L380-381), 31->37 k = 3 (L494-495), F(37) <= 88 (L427); 371 of 385 at 41->43 (L301-303). "the cut loop separated nothing at these widths" (L20-21).
- c3. Thin margins at every rung: "the budget width 134 is only just enough - as at every other rung" (L300-301); 19->23 "width 48 is only just enough" (L134-135).
- c4. Tightness on F itself at five machines (19, 23, 29 at k = 2; 31, 37 at k = 3) (L372-373, L428-429); open at L697-699.
- c6. The nine uncertified unrealised cells sit "all at spans 28 and 30", in mirror pairs plus (15,15), "the self-mirror split, which is exactly the palindromic case Lateral's mirror parity law singles out" (L255-265).
- c7. "the certificate's slack at the increment width collapses from 1 to 1/384 over six steps" (L473-474); column is 1, 2/3, 1/5, 1, 1/8, 1/384 (L460-465).
- c8. "THE TIGHTER WIDTH COSTS EXACTLY ONE HELD GEAR, AND ONLY WHERE THERE WAS ROOM FOR IT TO" (L335-340).
- c9. "The value classes are COARSER than the mirror orbits (orbits of size 4 where the mirror gives 2); that extra coincidence is NOT explained here, and it is not a translation" (L523-526).
- c11. At machine 37, W = 88, k = 3 "in EVERY ONE of the 385 cases the LIFTED POLYTOPE IS EMPTY - level-2 consistency alone excludes a fully blocked window of width 88, before the recursion row is consulted at all" (L430-432).
- c12. Spectrum holes at machine 19: certifies exactly the tested holes 24, 27, 29 and refuses exactly the tested attained values 22, 23, 25 (L271-274).
- c13. At 37 -> 41 W_inc: 9 failing k = 3 cases of 385, all closed by one more split on gear 13 (L531-533).

## Construction arguments

- g1. SOUNDNESS: "Any actual configuration of M in which the held gears sit at w, every position of OP is open, and every position of pos is blocked, induces a 0/1 point of this polytope ... Restricting the lower gears to their domains only RAISES n_ij (a minimum over fewer phases) and n_ij <= N_ij still holds at the actual tuple, because that tuple's phases are in the domains." (L81-88). Complete.
- g2. "A certificate in EVERY case is a CASE-SPLIT CERTIFICATE of F(M) <= W, because every real window puts the held gears at some phase." (L94-95). Complete.
- g3. "A family of feasible case points always MIXES into a feasible STAR-3 point (completability is convex, and in a case where a held gear blocks the position the moment vector is trivially completable; the row is an average of satisfied rows), but a STAR-3 point does NOT condition into a family of case points, because its conditionals need not be pairwise consistent." (L106-111). Complete.
- g4. "at a real configuration each position contributes d - 1 to sum_{a<b} n_ab because only the lowest blocker can be the a of a counted pair" (L25-27). Complete (kernel, L27-29).
- g5. "n_ab is ZERO for 96.4% of the gear-index-1 columns ... because the single gear below can cover the whole overlap" (L30-32).
- g6. "413 are killed outright (gear 5 has no phase leaving all three required-open positions open)" (L230-231); "Since every adjacent gap pair has both gaps at most F(19), and round 25's composed certificate gives F(19) <= 33, hence F_2 <= 66, this is a COMPLETE SCAN-FREE LP PROOF THAT F_2(19) <= 31" (L233-235). Complete.
- g8. "W_inc is strictly smaller at every step, so this is a STRICTLY HARDER obligation than the corresponding (D) rung and is not implied by it." (L323-325); "The OTHER half of the increment law ... is a REALISABILITY statement and no dual certificate can carry it." (L342-344).
- g9. "since a pair column's mask is not a singleton, the cut rows contribute NOTHING to pair columns ... The degree-2 structure of the vehicle enters these certificates ONLY through the recursion row's n_ij coefficients." (L383-387).
- g11. "an exhibited rational point of the level-2 polytope with every block summing to 1, every consistency link exact, every position exactly completable and the recursion row cleared is a proof that no dual certificate exists in that case, however many cuts are generated." (L499-502); "(Widths above 95 are irrelevant to the rung, and G falls with W with the single crossing asserted, so 95 is the easiest width that proves it.)" (L503-504).
- g12. Mirror lemma proof: "i is blocked by q at phase r iff i = t - r (mod q) for a tooth t. The teeth are {u', q - u'}, so t -> -t permutes them." (L514-517). Complete.
- g13. "The 376 k = 3 tuples and the 117 k = 4 tuples PARTITION prod(Z_5 x Z_7 x Z_11) - each refined 3-tuple carries all 13 phases of gear 13, no tuple is in both roles, and the union is the whole product - so the 493 certificates prove F(41) <= 104 outright." (L533-537). Complete.
- g14. "in the unconditional LP gear 5's blocking is a fractional variable that the adversary spreads; conditioning removes those positions from the obligation outright." (L556-559). Offered as "The reason is structural"; no further working.
- g15. "Each held gear roughly halves the relative residual while multiplying the case count by that gear; the third one crosses." (L218-219).
- g16. "The cost is a primorial in the number of held gears, so k = 4 (5,005 cases) is affordable and k = 6 (1,616,615) is not" (L682-683). Stops there. The mixed split is offered as the change to the cost curve: "(cases at k) + q_{k+1} x (failures at k) rather than the primorial" (L543-544).
---

## The owner's words

none from the human. Recorded for traceability (not the human's): "THE MANAGER'S INCREMENT LAW" (L314-318), "The round-26 derivation block open F(M + q') - F_2(M) <= s_min(q')";

## Open leads

- f2. "Whether that exactness is a machine-19 accident or a law is the entry's main open question." (L570-571); "IS THE WINDOWED VEHICLE EXACT ON THE LEVEL-2 DICTIONARY IN GENERAL? ... Machine 23 and above are open." (L685-688).
- f3. "Open, and now sharply posed: WHY does the residual halve with each held gear, and does it always cross?" (L692-696).
- f4. "Is F(M) <= F(M) certifiable at every machine for k large enough?" (L697-699). (The clause "and not at 31" at L698 is followed in the file order by Result 8b, L368-373, which reports F(31) <= 58 at k = 3; and L426-429 reports machine 37.)
- f5. "Open: ... 43 -> 47 and 47 -> 53" (L676-678); "47 -> 53 looks like a k = 5 problem" (L224); machine 53 k = 4 sample "6/8" (L223).
- f6. 41 -> 43 at W_inc = 117: "Priced, not attempted" (L365-366); not picked up later in this document.
- f7. Value classes coarser than mirror orbits: "that extra coincidence is NOT explained here" (L524-525).
- f9. 31 -> 37, k = 2: "4 ASYMPTOTE with no exact witness constructed" (L491-493).
- f10. "A (D) rung with NO census hypothesis at all is therefore plausibly in reach for the Lean lane, where the rungs from 29 -> 31 on are currently hypothesis-explicit on censuses." (L644-646). The round-27 addendum reports the kernel check at 19->23 (L12-16) and a 29->31 build time (L34-35); kernel status of later rungs is not stated in this document.
- f11. "generalises to it verbatim: OP = {0, a_1, a_1+a_2, ..., W} is a depth-J qualifying window" (L653-659); no depth-J run is reported.
- f12. "Q*_max = F(M + q') (Mechanic's registered conjecture, exact at two anchors): the windowed vehicle computes exactly the quantities that conjecture is about" (L689-691); not run here.
- f13. "If the exactness of Result 4 survives at larger machines, the statement is that the Sherali-Adams level-2 relaxation of a covering problem becomes integral once the ground set is punctured at a prescribed pattern" (L666-669).
- f14. "(15,15) ... the self-mirror split, which is exactly the palindromic case Lateral's mirror parity law singles out" (L263-265); noted, not followed.
- f15. "If the halving is a law, the number of held gears needed at machine y is O(log of the level-2 residual) ... which would turn 'does the vehicle reach machine y' into an explicit arithmetic question" (L693-696).
