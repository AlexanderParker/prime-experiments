# Lane 37 reader report (review 2026-11-14)

## Files and line ranges read

Source list: `research/proof/review_2026-11-14/lists/lane_37.txt`.

1. `docs/proof-search/formalist.md` : lines 1-3949 (whole file) - read in full, in order.
2. `docs/proof-search/harvester.md` : lines 1-927 only (the file has 3150 lines; the rest belongs to another lane) - read in full, in order.

Every line in the lane list was read. Nothing was skipped. Details and item counts are in the completion block at the end of this file.

Conventions used below. "L123" is the source line number in the document being reported. Items are numbered per letter per document (A1.., B1.., ...). Quotes are verbatim from the cited lines (ASCII substituted for a few mathematical symbols). Under letter d the report separates what the document attributes to the human owner from what it attributes to a round brief or to the manager; the document does not say the briefs are the human's words, so they are listed in a separate sub-list and labelled.

---

## Document 1: `docs/proof-search/formalist.md`, lines 1-3949

What the document says it is: "Formalist workstream - cumulative findings, rounds 1-24" (L1), "Compacted 2026-08-29 into one cumulative summary over all 24 rounds" (L3), followed by appended rounds 25 (L1524), 26 (L1910), 27 (L2286), 28 (L2576), 29 (L2965), 30 (L3356), 31 (L3653). Mandate: "kernel-check the twin-prime proof-search results in Lean 4 / mathlib - exact statements, zero sorries, axiom-audited; verify every claim against the `research/*.py` tooling BEFORE formalising; record honest \"will not close\" verdicts as first-class outputs." (L8-11).

### a. OBJECTS

- A1. Open window, interior form: "gears strictly below y decide the OPEN window (y, y*y)" (L207).
- A2. Slot and census counters: "Slot k carries (6k-1, 6k+1) as `lo`/`hi`; counters tied to real `Nat.Prime`, all over arbitrary `T : Finset Nat`" (L273-274); counters `n0 T`, `n1 T`, `n2 T`, `primesIn T`, `compsIn T` (L277-286).
- A3. `members (T) := T.image lo ∪ T.image hi` (L295).
- A4. Per-gear ledger line: `def R (q) (S) := (S.filter fun m => not m.Prime and m.minFac = q).card` (L314, L318-319).
- A5. `partners q S` := the image under `(. / q)` of the fiber of q in S (L341-342).
- A6. `slotOf m := (m + 1) / 6` - "covers both sign classes with no case split" (L356-357, L365).
- A7. Corridor exposure: `Exposed k := not 5|lo k and not 5|hi k and not 7|lo k and not 7|hi k`; `exposedSet = {0,2,3,5,7,10,12,17,18,23,25,28,30,32,33}` (L411-412).
- A8. `allowed3 g1 g2` := residues r in exposedSet with (r+g1)%35 and (r+g1+g2)%35 in exposedSet (L420-421).
- A9. Literal-chain walk: `sOf`, `wpos`, `run7`, `member r q u ph i` (L465-479); `runL`, `hasRunL`, `capC` "the explicit 48-class table" (L499-501).
- A10. The word list: "alternating words over `{2u', q'-2u'}`, two per length, lengths `1 .. capC-1`" (L530-531).
- A11. Tier A: `offsets` "partial sums", `carrier (steps)` "residues carrying the chain", `flanked F w := F :: (w ++ [F])` (L554-558).
- A12. Halved-coordinate frame (PolignacCap): "position n is the pair (2n+1, 2n+1+2e) for d = 2e; gear q blocks n = 0, -e (mod q); gear 3 FILTERS the candidate list" (L591-593); root object `capOf` (L590).
- A13. `windowSum g a j := sum over i in range j of g (a + i)`; `SpectrumBound g j Fj := forall a, windowSum g a j <= Fj` (L619-620).
- A14. `Qualifying g u a j := forall i, 1 <= i -> i + 1 < j -> 2 * u <= g (a + i)`; `QualBound g u j Qj` (L632-635), "mechanic's Q_j" (L631).
- A15. Merge-law objects: "`pos` = the old machine's opening enumeration, `kap` = the kill predicate on opening indices, teeth `{u, q-u}`" (L662-664); `MergedWindow kap a j` (L670-671).
- A16. `Kill q u x := x % q = u or x % q = q - u` (L703).
- A17. Machine enumeration: `nextOp k := Nat.find (exists_exposed_above k)`, `opSeq` "the openings in increasing order", `g19 n := opSeq (n + 1) - opSeq n` "the gap word", the `seekT` walk (L729-737).
- A18. Per-gear kill/exposure/gap triples: `Killed23`/`Exposed23`/`g23` (L812-814); `Killed29`/`Exposed29`/`g29` (L827-830); `Killed31`/`Exposed31`/`g31` (L1588-1590); `Killed37`/`g37` (L1842-1843); `Exposed41 .. Exposed59` with "teeth {7,34}, {36,7}, {8,39}, {9,44}, {10,49}" (L3519-3521).
- A19. Position-indexed encoding: "`w19 a b c d e f k` = offset of the k-th machine-19 opening after the base" (L153-155); `qsliceIdx`, `W x k`, `NS` (L854-863).
- A20. Depth-sum objects: `reachSet` (L949); `cq`, `nuq`, `pairCount13`; "`c_q(g) = q - nu_q({0, 2, 6g, 6g+2})`" (L957-964, L969-970).
- A21. `IsPotential Step d e h B` (three one-step inequalities) (L982-984); potentials `h19` "the qualifying tail from i" (L1008-1014), `h11`, `h13`, `h17` (L1021-1023).
- A22. Covering certificate: `ywList` "37 weights", `totY`, `S` "single-gear sum", `PP` "pair sum" (L1058-1061).
- A23. Phase-tied consistent certificate: "`sum y <= max over PHASE TUPLES of [ S_5(r5) + sum_j (S_j(rj) - P_j(r5,rj)) ]`" (L1101-1102).
- A24. Infrastructure objects: `research/lean_babysitter.py` "Keeps at most `MAX_RUN`(=2) `lean.exe` RUNNING, SUSPENDS the rest, resumes longest-suspended-first" (L94-96); skip-if-built resume loops (L105-108); sorry'd-assembly dry-check, mega-dry file, axiom-stubbed dry file (L182-196).
- A25. Stratified qualifying family: "`D_j` = the realised `j`-windows with qualifying interiors, one list per depth, and the family TERMINATES at `j = K + 2` where `K` is the longest qualifying run" (L1555-1557).
- A26. `Census29` "THE ONLY UNPROVED INGREDIENT" with clauses E2..E7 and `run` (L1576-1580); `Census31` (L1835); `Census29P` "every clause restricted to opSeq29 n <= 1078282205" and `Census31P` (L2072-2075).
- A27. `research/qual_dict.py` with four gates: chunk independence, cyclic seam, transcription, corpus agreement (L1639-1658).
- A28. The generator at machine 11: `gw11` "135 gaps, the machine-11 cyclic word", `gAt`, `off`, `kil13`, `walk` "pass killed, stop at the (ns+1)-st survivor", `gen ns` "max over 135 bases x 13 phases, span cap 30" (L1682-1688); bail value changed to sentinel `999` (L2025-2029).
- A29. `Periodic.lean`: `next_shift`, `op_shift`, `index_reduce` over an abstract predicate E, `next`, `op` (L1930-1948, L2063-2065); kernel walks `ow`, `ow13` (L1961-1963), `ow17` (L3831-3832).
- A30. `DepAudit.lean`: "walks the transitive constant closure of the proof term and fails elaboration if `Machine13.qasm`, `qslice`, ... are reachable" (L2038-2047).
- A31. Mirror objects: the map k -> P - k on slots; antipodal slot s with `2 * s = P + 1` (L2104-2118); `L2 t = g11 t + g11 (t + 1)` "the depth-2 window length" and `mir2 t = (266 - t) % 135` "the mirror on window indices" (L2613-2614).
- A32. LP case-split certificate: per case "29 cut rows x 22 rational entries + 29 row weights (`y`) + 450 link weights (`nu`) + 1 recursion weight (`yff`)" (L2228-2230); recursion row `frow` with coefficient `n_ab` "defined in the LP thread's code as a MAX-COVER over the phases of the gears BELOW `a`" (L2349-2350); `CaseSplit.lowest6/lowest7`, `mxr`/`mxr2`, `ind_low2` (L2354-2371).
- A33. `AdjPair E a b c` = "a, b, c are three CONSECUTIVE openings of E" (L2670); increment certificates `IncCert23`, `IncCert29`, `IncCert31` "35 exact dual certificates each" (L2675-2676); increment width column `W_inc` = F_2(M) + s_min (L2682-2685).
- A34. Scratch economics modules `Econ0` "the same imports and NO declarations", `Econ1` "one case body", `Econ5` "five case bodies concatenated" (L2787-2791).
- A35. `OnTeeth (u x : ZMod g) := x = u or x = -u`; `DeletedAt (d r x) := x = r or x = r + d` (L3087-3088).
- A36. Hop walk: "`M` the lower opening predicate, `H` the new gear's hit predicate"; `nextM`, `nextG` (L3127-3134).
- A37. Phase record at 17: `mg r` "endpoint-minus-endpoint" (L3155); `surv r y`, `tOf r = ((31 - r) * 5) % 17` (L3170-3173).
- A38. Alternation order: `aMod`, `fitsAt`, `fits`, `survMin`, `survMax`, `psMin`, `psMax` (L3206-3215); `ARelax : N -> N` carried with hypothesis `hred` (L3244-3246).
- A39. Tiered root `CaseCert37T<j>` "for the 35 residue tuples of the held gears {5, 7} (each importing its 11 cases ...)" (L3416-3420); the commit watch (L3381-3384).
- A40. Word-legality objects: `Cls = {pad, up, down}` with `Cls.val c : 0, 2c, -2c`; `Alt t w`; `Legal w := exists t, Alt t w`; `KilledAt c r x`; `gapRes`; `WordAt`; `RealisedWord`; `WindowLegal`; `QstarNonempty c op J` ("Q*_J > -inf"); `Chain c op k n` (L3460-3469).
- A41. Residue tests `Open37/41/53/59` (L3521-3523); `Consec E [..]` "each open, nothing open strictly between" (L3529-3530).
- A42. Bare alternation: `Blocks E g u`, `fitsB g u offs`, `offsets gs` "the prefix sums of the value word `gs`", `GapWordAt op i gs` "a REALISED word in gap VALUES" (L3681-3688); `altWord a b m`, `bareFits`, `bareAdmAB` (L3705-3707); `aOfClass c`, `bOfClass c` (L3718-3719); the set `S` of 28 classes mod 210 (L3733-3734); `psord c` "the longest admissible bare alternation in LETTERS" (L3756-3757).

### b. EXACT LAWS (with stated status)

Status words are the document's. "kernel" = listed as a kernel-checked Lean theorem with the name given. Global status lines: round-24 close "Build **GREEN at 1372 jobs** ... **zero sorries**" and "Axiom audit over **273 declarations**: standard three or smaller" (L15-17); later closes 1410 jobs (L1533), 1426 (L1918), 1521 (L2289), 1749 and 405 declarations (L2579-2581), 2616 jobs and 468 declarations (L3618-3621), 2624 jobs and 508 declarations (L3661-3662).

Headline laws (section 0):
- B1. "(D) at alpha = 3 kernel-proved, hypothesis-free, at FIVE consecutive steps: 11->13, 13->17, 17->19, 19->23, 23->29" (L21-22). Kernel: `D_at_11_13`, `D_at_13_17`, `D_at_17_19`, `Machine23.D_at_19_23`, `Machine23.D_23_29` (L921-922).
- B2. "17->19 proved twice (merge law; a 37-integer LP covering certificate) sharing only the definition of the machine. 11->13 and 13->17 also have second covering-certificate proofs." (L23-25).
- B3. "(D) has a depth-quantifier-free form, with exhibited potentials h11, h13, h17, h19 at all four scannable rungs." (L26-27).

Horizon / Layer / Supply / Census / Bridge / Gear / Placement (kernel, L205-380):
- B4. `Horizon.exists_prime_factor_lt`, `prime_of_no_prime_factor_lt`, `twin_of_no_prime_factor_lt` : no prime factor below y for m and m+2 in (y, y*y) gives a twin (L211-219). Kernel.
- B5. `Layer.slot_cap` (q >= 3 cannot divide both m and m+2), `minFac_lt_or_eq`, `eq_mul_prime_of_minFac_eq`, `layer_novelty` (L228-243). Kernel; "Bertrand avoided by carrying `y'^2 <= y^3` as an explicit hypothesis" (L224-225).
- B6. `Supply.minFac_mem_gears`, `card_composites_eq_sum_roots`, `card_eq_primes_add_sum_roots`, `roots_ne` (L252-268). Kernel.
- B7. `Census.census_partition` (n0 + n1 + n2 = |T|), `comps_eq`, `primes_add_comps`, `primes_eq`, `n0_eq_zero_iff` ("exactly Condition X", L274), `census_pinned`, `census_pinned_add`, `census_pinned_prefix` (L277-286). Kernel.
- B8. `Bridge.card_members`, `card_comps_members`, `card_primes_members`, `sum_roots_eq_census`, `sum_roots_pinned`, `slot_roots_ne` (L297-309). Kernel.
- B9. `Gear.supply_eq_sum_R`, `sum_R_eq_census`, `R_le_card_multiples`, `R_prefix_le` (R <= 6t/q + 2), `sq_le_of_minFac_eq`, `R_eq_zero_of_below_sq`, `semiprime_of_fiber`, `not_prime_mul`, `minFac_mul`, `R_eq_card_partners` ("unconditional"), `mem_partners`, `window_bounds` (L321-348). Kernel. "below q^3 one gear's line IS a prime count" (L314-315).
- B10. `Placement.prime_mod_six`, `sign_law`, `unit_mul`, `lo_slotOf`, `hi_slotOf`, `mem_members_iff_slot`, `slot_injOn_partners`, `card_slots_of_line`, `R_slots_eq` (L360-379). Kernel.

Corridor (kernel, "Cross-verified against `research/topgap_endpoint_law.py`", L386-387):
- B11. The 32-cap: `exists_class_in_run`, `both_composite_of_class`, `both_composite_in_run`, `double_slot_in_run`, `prime_adjacent_run_le` (L <= 32) (L391-400).
- B12. The pin: `product_slotOf`, `product_slotOf_sq`, `twin_product_pin` (L403-408).
- B13. Endpoint/adjacency laws: `exposed_iff_mem`, `endpoint_law`, `endpoint_law_34` (a % 35 = 3 or 18 or 33), `adjacency_law`, `no_chain_of_forbidden`, `forbidden_first_examples`, `forbidden_pairs_count` (= 294, "kernel `decide` - no `ofReduceBool`" L432) (L414-426).
- B14. `n2_packing : W / 33 <= Census.n2 (Finset.Ico a (a + W))` (L428); "uses `Classical.choice` via `choose`" (L431).

Machine 13 / MaxGap / literal caps:
- B15. `Machine13.gap_le` (F_k(13) <= 11), `pair_sum_le` (<= 16), `gap11_realized`, `pair16_realized`, `alpha1_certificate`, `lemma1_at_13`, `tierA_forbidden`, `tierA_kills / no_11_11_chain` (L441-448). Kernel; "Verified against `research/strata_adjacency.py` on all 5005 residues first" (L436).
- B16. `MaxGap.uncovered_span_mod_three`, `F_zero_mod_three` (3 | M+1 = F), `M_two_mod_three`, `not_max_of_mod_three` (L453-455). Kernel, with "Search bookkeeping ... taken as hypotheses" (L456-457).
- B17. `LiteralCap.no_run_seven` ("THE FINITE CHECK"), `s_eq`, `literal_chain_le_six` ("THE CAP", L <= 6), `cap_six_classes_sharp` (= {37, 53, 83, 127, 157, 173}) (L469-483). Kernel; "Verified against `research/literal_cap_gap_d.py` first (48 invertible classes mod 210, cap spectrum {2:24, 3:4, 4:14, 6:6})" (L461-462).
- B18. `LiteralCapTable.cap_table_maximal`, `cap_table_realized`, `literal_chain_le_capC`, `word_length_lt_capC`, `cap_two_classes` (24 classes), `cap_three_classes` ({29, 59, 151, 181}), `cap_four_classes` (14 classes), `cap_six_classes`, `no_cap_five`, `cap_spectrum_counts` (24/4/14/6), `hasRunL_mono`, `capC_le_six` (L503-524). Kernel; "**(A) is FULLY kernel-checked.**" (L532); cross-check "48/48 classes, zero mismatches" (L493).
- B19. `tripled_teeth_antipode` "the T3 law, for 6u = q -+ 1: {3u, q - 3u} = {(q-1)/2, (q+1)/2} -- exact integers, every gear" (L526-527). Kernel ("two-line omega proof"); "upgrades what lateral asserted numerically to 100,000" (L533-534).
- B20. `Machine17.gap_le` (<= 18), `pair_sum_le` (<= 25), `alpha1_certificate`, `lemma1_at_17` (L542-545). Kernel; "The 25 is tight (24 fails)" (L539).

Tier A / PolignacCap:
- B21. `TierA.mem_carrier_of_chain`, `no_chain_of_carrier_empty`, `no_maximal_flanks`, `padding_count_le`, `padding_at_most_one_below_onset`, `no_adjacent_equal_padded`, `no_adjacent_padded_41`, `equal_padding_forbidden_classes` (= {1, 4, 6, 9, 11, 16, 19, 24, 26, 29, 31, 34}), `equal_padding_forbidden_card` (12), `padding_shape_dichotomy`, `onset_gate`, `padding_three_not_excluded` (L556-573). Kernel.
- B22. Flank steps "closed by corridor arithmetic alone: 11->13 (w=(4),F=7), 13->17 (w=(6),F=11), 17->19 (w=(13),F=18), 23->29 (w=(19),F=34), 29->31 (w=(10),F=43)" (L576-577). Kernel; "Carriers checked against `research/flank_tierA_fix.py`" (L580-581).
- B23. `flanks_19_23_nonempty : carrier (flanked 25 [8]) = {0, 5, 7, 12}` (L579-580). Kernel.
- B24. PolignacCap: cap by gcd(e,105) = 1/5/7/3/21/35/15/105 is 6/6/6/6/6/6/10/12 (L596-597); `capOf_le_twelve`; "Each cap numerically sharp (scan fails at cap-1)" (L599); "**12 is the absolute ceiling over all Polignac gaps**" (L600-601). Kernel (eight theorems, no axioms L1149-1150).
- B25. "|E_e| matches Hardy-Littlewood: prod over q in {3,5,7} of (q - r_q), r_q = 1 if q | e else 2" (L602-603). Stated as a match; no theorem name given.
- B26. `exists_mul_mod_eq` (coprime step hits every residue) (L606-607). Kernel.

Spectrum / MergeLaw / TwoTeeth (kernel, abstract):
- B27. `Spectrum.merged_eq`, `merged_le_spectrum`, `merged_le_spectrum_succ`, `merged_le_of_shallow`, `qualifying_of_word`, `merged_le_qual`, `merged_le_of_qual_flat`, `merged_le_of_qual_flat_all`, `merged_le_of_corrected`, `alphabet_ge_floor`, `padded_ge_floor` (L622-651). Kernel; "Nothing empirical is assumed inside the file" (L615-616).
- B28. `MergeLaw.sub_mod_eq`, `interior_gap_mod` ("RESIDUE NECESSITY": interior gaps are 0, 2u or q - 2u mod q), `floor_of_mod`, `newgap_le` ("THE CORE"), `newgap_le_max` ("R39 verbatim"), `D_of_qualmax`, `pos_le_add`, `windowSum_telescope`, `newgap_le_step` (L668-694). Kernel.
- B29. `TwoTeeth.next_kill_of_lo`, `next_kill_of_hi`, `kill_spacing` ({2u', q'-2u'}), `kill_spacing_min`, `kill_period` (pairs sum to q'), `gear_side`, `teeth_letters` (T1), `spacing_from_lo` (T2+T3), `spacing_from_hi`, `kills_gap_ge` (T4), `fuel_span_cap` (T5), `fuel_le` (L704-716). Kernel; "Verified numerically first for every prime gear 5..199 (`check_two_teeth.py`, zero mismatches)" (L699-700).

Per-machine scans:
- B30. Shared enumeration: `seek_next`, `opSeq_surj`, `windowSum_g19` (L733-737). Kernel.
- B31. `Machine19.sliceAll` ("[propext] ONLY"), `gap_le` (F_k(19) = 25), `pair_sum_le` (31), `quad_sum_le` (38), `alpha1_certificate`, `lemma1_at_19`, `shallow_flatness`, `spectrum_four`, `spectrum_four_flat`, `D_of_shallow_word` (L740-750). Kernel, 323 slices of 5005 tuples.
- B32. `Machine19Q.qsliceAll`, `chain_facts`, `no_big_run` ("Q_6 = 0"), `spectrum_ladder` (F_1..F_5 <= 25, 31, 35, 38, 47), `qual_bound_all` (47), `qual_five_flat`, `D_of_word` (L753-762). Kernel. "`D_of_word` is (D) at alpha = 3 at machine 19 for EVERY word length" (L788).
- B33. `Machine11.qasm`, `chain_facts`, `spectrum_ladder` (7, 11, 16, 18), `qual_bound_all` (20) (L765-771). Kernel, "ONE 385-tuple kernel check, NO AXIOMS".
- B34. `Machine13Q.qasm`, `chain_facts`, `spectrum_ladder` (11, 16, 23, 26), `qual_bound_all` (26) (L774-778). Kernel, "ONE 5005-tuple kernel check, NO AXIOMS".
- B35. `Machine17Q.qsliceAll`, `chain_facts`, `spectrum_ladder` (18, 25, 28, 33, 35), `qual_bound_all` (35) (L781-785). Kernel.
- B36. Full-period ladder table for machines 11, 13, 17, 19, 23 (F_1..F_8, Q_j, max run) "all independently measured in Python first" (L792-799). Measured, full period, no exception count applicable.
- B37. `Machine23.merge_alphabet` (y - x = 8 or 15 or 23), `g23_le` (<= 47), `D_at_19_23` (L815-818); `Machine23Q.opSeq23_strict_mono`, `windowSum_g23`, `opSeq23_surj` (L821-824). Kernel; "No m23 period scan was needed for `D_at_19_23`" (L842).
- B38. `Machine29.killed29_iff`, `merge_alphabet` (10, 19, 29), `g29_le` and `D_at_23_29` with hypotheses `hF2`, `hQ` (L831-838). Kernel, hypothesis-explicit.
- B39. `Machine23.qsliceIdxAll`, `qokIdxAll`, `W_eq`, `next23_step`, `chain_facts23`, `spectrum23_one` (F(23) <= 34), `spectrum23_two` (F_2(23) <= 39), `qual23_all` (60), `D_23_29` ("(D) at 23->29, NO HYPOTHESES"), `g29_le_60` (L854-879). Kernel, 323 slices; "The scan covers the full period exactly" (L883); values read off "`F_1..F_6(23) = 34, 39, 50, 58, 65, 77`" (L890).
- B40. `Ladder.D_at_11_13`, `D_at_13_17`, `D_at_17_19`, `D_ladder`, `g13_le` (20), `g17_le` (26), `g19_le_of_17` (35), `criterion_arith`, and hypothesis-explicit `D_at_23_29`, `D_at_37_41` (L898-918). Kernel. Criterion table: 11->13 margin "0 TIGHT", 13->17 margin 2, 17->19 margin 2, 19->23 margin 1, 23->29 margin 3 (L924-929).
- B41. Re-derived full-period values at m23: "F(23) = 34, F_2(23) = 39, Q_j(23;10) = 43, 50, 55, 60, 0 for j = 3..7, longest run of gaps >= 10 is 4" (L936-937). Measured; "the pre-2026-08-24 row 50/50/49/0/0 is confirmed wrong" (L938).

DepthSum / Potential / covering certificates:
- B42. `DepthSum.window_depth_unique`, `mem_reachSet`, `depth_partition`, `local_factor_5/7/11/13`, `depth_sum_at_13`, `depth_sum_hl_form` (L946-964). Kernel ("NO AXIOMS" for the RHS at machine 13); "Both halves of `sum_j W_j(g) = prod_q c_q(g)`, kernel-checked; the glue is not" (L942-943). "**the machine's transfer diagonal IS the Hardy-Littlewood prime-quadruplet local factor**, at four gears" (L970-971).
- B43. `Potential.chain_le_potential`, `D_of_potential`, `windowSum_succ_left`, `tail_le_potential`, `merged_le_of_potential` (L985-999). Kernel; "Kernel-checked is the direction that does proof work" (L978).
- B44. `h19_C1/C2/C3`, `D_of_word_potential`; `h11/h13/h17 C1..C3`, `D_of_word_11/13/17`, `potential_ladder` (L1015-1030). Kernel. Table: tail depths 4, 3, 5, 4 at rungs 11->13 .. 19->23 (L1033-1037).
- B45. `CoveringCert.tot_eq` (9757), `S5_le .. S19_le`, `P7_ge .. P19_ge`, `cert_signs`, `kounias`, `cover_bound`, `no_cover`, `no_37_run`, `F19_le_37`, `D_17_19_lp` (L1062-1078). Kernel; "11 `decide +kernel`, SECONDS" (L1089).
- B46. `CoveringCert2.cert13`, `cover13`, `no_20_run`, `F13_le_20`, `D_11_13_lp`, `cert17`, `F17_le_28`, `D_13_17_lp`, `lp_ladder` (L1108-1123). Kernel; certificate table margins 1, 2, 17 (L1126-1129); "Verified exactly over every phase tuple before formalising" (L1134).
- B47. Axiom-audit classes (no axioms / propext alone / propext + Quot.sound / standard three) listed by declaration (L1146-1186).

Verdict-level exact statements (section 4):
- B48. Corrected marked spectrum table Q_J for five steps; "**The corrected marked spectrum equals the exact `Q_J(new)` in all 30 entries of all five steps**" (L1271-1285). Measured (re-derived "from the written DEFINITION, not the code", L1269); "constructor proved the SANDWICH LEMMA forcing the equality (`Q_J(new) <= Q^[J](old) <= max_{j<=J} Q_j(new)` ...)" (L1295-1297) - stated as proved by another lane, not kernel.
- B49. Rung-ratio row "`B(y)/F(y)` = 2.29, 1.82, 1.56, 1.48, 1.41, 1.47, 1.28, 1.08, 1.42" (L1263-1264). Measured (LP-duality thread).
- B50. "`F(29) = 43`, not 46" adopted correction (L1446).

Round 25:
- B51. `Machine29D2..D7` `Dj_ok` (e.g. `D4_ok`), "NO AXIOMS AT ALL" (L1567-1569); `opSeq29_surj` "NO SCAN" (L1572-1573). Kernel.
- B52. `spectrum29_two (h : Census29)` (55), `qual29_three..seven` (65/68/71/71/71), `qual29_all` (71), `criterion_29_31 : max 55 71 <= 43 + 31` ("NO AXIOMS") (L1581-1585). Kernel under hypothesis `Census29`.
- B53. `Machine31.merge_alphabet` (10, 21, 31, 41), `D_at_29_31`, `g31_le_71`, `D_29_31 (h : Census29)` ("THE SIXTH RUNG"), `g31_le_of_census` (L1591-1598). Kernel under hypothesis.
- B54. Machine 29 dictionary table |D_j| = 730, 3,692, 6,688, 3,915, 789, 46, 0 and Q_j = 55, 65, 68, 71, 71, 71, "max 71, margin 3" (L1560-1562). Measured over the full period by `research/qual_dict.py`, "ALL FOUR GATES GREEN" (L1639-1640); "`Census29` ... is NOT kernel-checked" (L1637-1638).
- B55. "`F_2(29) = 55` exactly ... three independent routes, one integer" (L1661-1662). Measured.
- B56. Gap count of machine 29's period: "**214,708,725** = `3*5*9*11*15*17*21*27` = `prod (q-2)`, asserted by the gate" (L1672-1673). Measured/asserted.
- B57. `Gen11.gw11_len` (135), `gw11_sum` (385), `gw11_max` (F(11) = 7), `no_truncation`, `gen_zero` (= 11), `gen_one` (= 16), `generator_matches_machine13` (L1690-1698). Kernel; "`gen 0` / `gen 1` are `[propext]` ALONE" (L1701).
- B58. Machine 31 dictionary table: |D_j| = 1,253, 8,155, 18,566, 13,049, 2,120, 42, 0; Q_j = 68, 85, 90, 91, 90, 88; "max 91 <= 95, margin 4"; "F_j(31) = 58, 68, 85, 90, 92, 97, 104, 110, 115, 131"; "longest run of gaps >= 12: 5" (L1777-1783). Measured over the full period (33,426,748,355 slots), gated "MACHINE-31 GATE GREEN" (L1819-1825).
- B59. `opSeq31_surj`, `spectrum31_two (h : Census31)` (68), `qual31_five` (91, "BINDS"), `qual31_all`, `criterion_31_37`, `Machine37.merge_alphabet` (12, 25, 37, 49), `D_at_31_37`, `g37_le_91`, `D_31_37 (h : Census31)` ("THE SEVENTH RUNG"), `g37_le_of_census` (L1833-1851). Kernel under hypothesis `Census31`.
- B60. Rung table through 31->37 with margins 0, 2, 2, 1, 3, 3, 4 and |D| = 990, 2,911, 15,860, 43,185 (L1854-1861). Mixed kernel/measured as per rows.

Round 26:
- B61. `Periodic.next_shift`, `op_shift` (plus `op_shift_mul`, `gap_shift`, `gap_shift_mul`, `gap_mod`, `windowSum_shift`, `pred_shift_mul`, `next_shift_mul`) (L1930-1948). Kernel, "no machine, no gears, nothing but `omega`" (L1927).
- B62. `Machine11Per`: `opSeq_zero` (= 3), `opSeq_eq_ow`, `ow_135 : ow 135 = 385` ("NO AXIOMS"), `opSeq_shift (n) : opSeq (n + 135) = opSeq n + 385`, `g11_shift / g11_mod`; `Machine13Per`: `ow13_1485 : ow13 1485 = 5005`, `opSeq_shift : opSeq (n + 1485) = opSeq n + 5005`, `g13_shift / g13_mod`, `windowSum_g13_shift` (L1960-1971). Kernel.
- B63. `Gen11Sound.word_check`, `gAt_succ`, `walk_sound`, `spectrum_of_gen`, `generator_sound` (F_1..F_4(13) <= 11, 16, 23, 26) (L1993-2010); "`gen 2 = 23`, `gen 3 = 26`" (L2030-2031). Kernel; "**derived from machine 11's 135-letter word, with machine 13's 5,005-slot period nowhere in the derivation.**" (L2013-2015); "DEP AUDIT GREEN" (L2041-2043).
- B64. `Periodic.index_reduce`; `Machine29.exposed29_period`, `index_reduce29`, `census29_of_period`; `Machine31.census31_of_period`; `LadderPeriod.D_29_31_period`, `D_31_37_period`, `g31_le_of_period / g37_le_of_period` (L2063-2080). Kernel under hypotheses `Census29P` / `Census31P`.
- B65. `Mirror.mirror_gear`, `mirror_exposed11`, `mirror_exposed29`, `antipode_open`, `antipode_exposed11` (slot 193), `antipode_exposed29` (slot 539141103), `self_mirror_unique`, `periods_odd` (L2104-2118). Kernel, "axiom footprint `[propext, Quot.sound]`" (L2100).

Round 27:
- B66. `CaseCert23.D_19_23_case`, `F_le` (g23 <= 48), `no_run` (L2317-2320). Kernel, "hypothesis-free, no period, no census, standard-three axiom footprint" (L2322).
- B67. `CaseSplit.lowest6 / lowest7` ("NO AXIOMS AT ALL"): "if some gear blocks x, then 1 + #{(a,b) : a < b, both block x, no gear below a blocks x} = #{a : a blocks x}" (L2354-2357); `mxr`, `le_mxr`, `ind_low2`, `ind_nonneg`, `degpos6/7` (L2367-2371). Kernel.
- B68. `CaseCert31.D_29_31_case (n) : Machine31.g31 n <= 43 + 31` (L2402). Kernel, "WHICH HAS NO HYPOTHESIS AT ALL" (L2407).
- B69. "`rows == base_cut` for all 75 cases of 19->23, 23->29 and 29->31" (L2337-2338). Measured (asserted by the lane's transcription), 0 exceptions.
- B70. "`n_ab = 0` FOR 96.4% OF THE GEAR-INDEX-1 COLUMNS (52,173 of 54,145 over the 35 cases)" (L2415-2416). Measured.
- B71. `Mirror.even_card_involution`, `window_count_even`, `adjacent_equal_even`, `none_of_at_most_one` (L2439-2449). Kernel (standard three).

Round 28:
- B72. `Machine11.opSeq_mirror` (opSeq n + opSeq (133 - n) = 385), `g11_mirror`, `L2_mirror`, `window2_even` (g != 6), `adjacent_max_none_of_at_most_one` (L2603-2611); `adjacent_max_none` (L2645). Kernel.
- B73. Depth-2 length histogram of machine 11's period: lengths 3,4,5,6,7,8,10,11 with counts 20,18,40,11,26,8,6,6; "EXACTLY ONE ODD ENTRY, at length 6" (L2637-2640). Measured; "The theorem predicts the parity of eight counts and gets eight for eight." (L2641-2642).
- B74. `Increment.increment_19_23` (+8), `increment_23_29` (+10), `increment_29_31` (+10), `increment_law_literal_steps` (six steps conjoined) (L2658-2668). Kernel.
- B75. `IncCert23/29/31.F_le`: hypothesis-free bounds F(23) <= 39, F(29) <= 49, F(31) <= 65 against "true F" 34, 43, 58 (L2682-2688). Kernel.
- B76. F_2 lower-bound realisers at machines 11, 13, 17, 19, 23, 29 (values 11, 16, 25, 31, 39, 55 with explicit openings) (L2707-2712). Kernel.
- B77. `Increment.pair_attained`; `f2_19_sharp`, `f2_23_sharp`, `f2_29_sharp` (L2726-2732); `increment_23_29_index` (L2737-2739). Kernel.
- B78. `CaseSplit.lowest5`, `degpos5` (no axioms, L2907-2908) (L2755-2757). Kernel.
- B79. Cross-check "120 of 120 cases agree" as exact rationals; "minimum margin collapses 1 -> 1/384 over the six steps"; "the 29->31 `cert` decides `518 < 519` after scaling by 31" (L2747-2750). Measured.

Round 29:
- B80. `AnchorChain.teeth_eq_phase`, `chain_law`, `copy_phase`, `phase_bijective`, `no_two_up`, `no_two_down` (L3090-3099). Kernel (round 29 files audited L3325-3327); "theorems for every gear at once" (L3083).
- B81. `neighbour_of_hit` (from `6 * u = 1`, `5 <= g`: a hit's +1 neighbour is not a hit) (L3117-3118). Kernel.
- B82. `hop_zero`, `hop_iter`, `hop_one` (L3130-3134). Kernel; "Proved once, for every layer of every machine, by induction on `nextM`'s minimality" (L3138-3139).
- B83. `AnchorRecord17.record_max : (forall r, r < 17 -> mg r <= 18) and mg 2 = 18`; `mg0 .. mg16` values "16 16 18 18 18 16 18 18 16 15 16 18 18 16 18 18 18" (L3157-3162). Kernel.
- B84. `AnchorRecord17.surv_shift`, `phase_is_machine` (L3170-3173). Kernel.
- B85. `AnchorRecord17.gap18_realized`, `F17_eq_18` - "**A NEW CORPUS FACT FELL OUT: `F(17) = 18` EXACTLY.**" (L3179-3186). Kernel.
- B86. `AlternationOrder.ps_min_le_five`, `ps_min_five_iff` ({37, 53, 83, 127, 157, 173}), `ps_min_four_iff` ({23, 187} + those six), `ps_min_counts` (24/16/2/6), `ps_max_eq_capC` ("ALL 48 CLASSES"), `ps_max_le_six` (L3220-3225). Kernel, "all `decide`".
- B87. `arelax_le_five`, `arelax_le_four` with hypothesis `hred` (L3244-3247). Kernel, hypothesis-explicit; "`hred` is R74's own reduction ... and is the only thing not checked here" (L3249-3251).
- B88. "`A_relax <= psMin` holds at all nine measured machines (psMin 2,2,2,4,3,3,5,2,2 against A_relax 1,2,2,3,2,3,4,2,2 at q' = 13..43)" (L3262-3263). Measured, 9 machines, 0 exceptions.
- B89. 31->37 by case split: 385 cases gated "385/385 agree", "margins 1/5 .. 3" (L2971-2974, L3019-3029). Round 29 status per manager note: "THE 31 -> 37 ROOT IS NOT IN THE KERNEL" (L3322), "385/385 cases in the kernel and 0/1 roots" (L3348-3349).

Round 30:
- B90. `CaseCert37.F_le (n) : Machine37.g37 n <= 95`, `CaseCert37.D_31_37_case` (L3445-3446). Kernel (tiered root, "rc=0, 83 s, peak lean commit 4.01 GB" L3362); "hypothesis-free and scan-free, the second kernel proof of the 31 -> 37 rung" (L3448).
- B91. `WordLegal.legal_iff_noRepeat`, `alt_iff_prefixSum`, `killable_iff`, `chain_iff_word`, `word_of_window`, `window_of_word`, `qstar_iff_word`, `realisedWord_mono`, `jmax` (= R89, under `hper`), `akill` (= R89), `sum_eq_tooth_sub`, `endTooth_eq_iff`, `same_tooth` (= R90, under `2c != 0`), `middle_span`, `same_tooth_window` (= R90), `literal_even_span`, `two_mul_ne_zero`, `four_mul_ne_zero`, `val_injective` (L3462-3491). Kernel.
- B92. `WordLegal11.L11`, `jmax11` (J_max(11) = 3), `akill11` (A_kill(11->13) = 2) (L3507-3510). Kernel. "R81's first table row ... is a kernel fact." (L3512).
- B93. `MachineUp.exposed_q_iff` (L3523). Kernel.
- B94. `CrtSlots.f2_37` (F_2(37) >= 90), `f2_41` (>= 103), `f2_53` (>= 159), `f2_59_A`, `f2_59_B` (>= 173), `mirror_59` (y_A + y_B + 173 = product), `period_59` (L3535-3545). Kernel.
- B95. "F_2(41) = 103 and F_2(53) = 159 are exact both ways (upper halves from the deletion-ladder caps F(43) = 103, F(59) = 161)" (L3547-3548). Stated in "the file header and NOT in any theorem" (L3547).

Round 31:
- B96. `BareAlt.fitsB_of_open`, `open_of_gapWord`, `no_gapWord` (L3690-3695); `no_bare_run`, `no_bare_run_ge` (L3709-3712). Kernel.
- B97. `aOfClass_mod_five`, `aOfClass_mod_seven`, `bOfClass_mod_five`, `bOfClass_mod_seven`, `fitsB_map_mod / fitsB_congr / fitsB_bare3_congr / bareAdmAB_congr` (L3726-3729). Kernel.
- B98. `bareAlt_inadmissible_iff` (by decide), `S_card` (28), `S_mirror`, `S_half_mirror` (L3736-3743). Kernel.
- B99. `bareFits_eq_fits`, `bareAdm_eq_survMax`, `inadmissible_iff_psMax`, `inadmissible_iff_capC` ("S IS EXACTLY THE SET OF CLASSES WHOSE LITERAL CAP IS <= 3") (L3747-3752). Kernel.
- B100. `psord_le_five`, `psord_ne_four` ("PSORD = 4 IS EMPTY"), `psord_eq_one_iff` (24 classes), `psord_eq_two_iff` ({29, 59, 151, 181}), `psord_eq_five_iff` ({37, 53, 83, 127, 157, 173}), `S_iff_psord`, `psord_succ_eq_psMax` (L3756-3764). Kernel.
- B101. `no_bare3_of_class_mem` (L3774-3776); `BareAltInst.m23_no_bare3`, `m23_no_bare_ge` (L_bare(23) <= 2), `m37_no_bare2` (L_bare(37) <= 1), `m41_no_bare_offsets(_B)`, `m43_no_bare_offsets(_B)` (L3784-3791). Kernel.
- B102. `WordLegal13.L13` (L(13) = 1), `jmax13` (J_max = 3), `akill13` (A_kill(13->17) = 2); `WordLegal17.L17` (L(17) = 1), `akill17` (A_kill(17->19) = 2) (L3824-3828). Kernel.
- B103. Table of q' in S, PSORD, L and "L > PSORD" for M = 11..53 (L3844-3849). PSORD = "the kernel's `psord`"; L is corpus data (measured).

Internal status discrepancy as written (reported, not evaluated): L878-879 list `D_23_29 ... NO HYPOTHESES` and `g29_le_60` and L876 lists `spectrum23_two : Spectrum.SpectrumBound g23 2 39` as kernel theorems; L2684 gives for 23->29 "none hypothesis-free" as the best previous kernel F(q'), L2687-2688 say "at machine 29 it is the FIRST hypothesis-free kernel bound at all (`Machine29.g29_le` carries a census hypothesis ...)", and L2955-2957 say "the matching upper halves (`SpectrumBound g23 2 39`, `SpectrumBound g29 2 55`) are still census hypotheses".

### c. UNEXPLAINED REGULARITIES

- C1. The literal-cap spectrum has a hole: "`no_cap_five : ... = empty -- the spectrum {2,3,4,6} has a hole`" (L522); and again "`psord_ne_four      PSORD = 4 IS EMPTY`" (L3759). Kernel `decide` over 48 classes; no mechanism given.
- C2. "The cap depends only on gcd(e,105)" (L593-594) and "gcd = 3 (densest gaps) still caps at 6" (L601-602). Eight kernel theorems; no mechanism given.
- C3. "11->13 is EXACTLY tight: `Q_5(11; 4) = 20 = F(11) + 13`" (L931). No mechanism given.
- C4. The criterion stays inside the budget at every rung checked: margins 0, 2, 2, 1, 3, 3, 4 at 11->13 .. 31->37 (L1855-1861). Seven rungs, 0 exceptions; no mechanism given.
- C5. "the patched depth moves UP with the machine" - the qualifying restriction first bites at depth 5 at m11 and depth 6 at m17 (L801-806). No mechanism given.
- C6. "**(C2) holds with EQUALITY in every branch at every machine**" (L1039). The document ties the deepest branch to `no_big_run` (L1040-1041); no mechanism is given for equality in every branch.
- C7. "every machine scanned has such a J (11: J=6, 13: J=5, 17: J=7, 19: J=6, 23: J=7)" for `Q_J = 0` (L1046-1047), and "**Tail depths do NOT grow with the machine: 4, 3, 5, 4.**" (L1048). No mechanism given.
- C8. Longest qualifying run K: "(3, 4, 5, 5 at m19, m23, m29, m31)"; "did NOT grow from machine 29 to machine 31 ... the first evidence on the open question this vehicle's lifetime depends on" (L1868-1871). No mechanism given.
- C9. "THE DICTIONARY GROWS ~3-5x PER GEAR WHILE THE PERIOD GROWS ~30x: 990 / 2,911 / 15,860 / 43,185 tuples at m19 / m23 / m29 / m31" (L1866-1868). No mechanism given.
- C10. "**THE QUALIFYING SPECTRUM TURNS OVER.** `Q_j(31; 12)` rises 68, 85, 90, 91 and then FALLS BACK to 90, 88. At machines 19, 23 and 29 it was non-decreasing and then saturated" (L1785-1788). "This is a new measurement of a new object" (L1793-1794); no mechanism given.
- C11. Covering certificate at 17->19 "supported on ONE distinguished gear - all 37 weights on rows `(i, 5)`, Kounias with `k = 5` everywhere (the 222-row 7-pair LP optimum uses 37 rows, 5 pairs)" (L1084-1087). No mechanism given.
- C12. Certificates are palindromes: "`y_i = y_{36-i}` - the machine's mirror symmetry in the dual" (L1087-1088); "Both new ones are PALINDROMES again" (L1131). Attributed in one phrase to mirror symmetry; no derivation given.
- C13. The 11->13 phase-tied certificate is "20 small integers, eighteen of them 1" (L1133; table L1127). No mechanism given.
- C14. Covering margins "4.5%, 2.1%, 0.14% - shrinking exactly as predicted" (L1267); rung-ratio row B(y)/F(y) non-monotone "2.29, 1.82, 1.56, 1.48, 1.41, 1.47, 1.28, 1.08, 1.42" (L1263-1264). No mechanism given for the values.
- C15. "MF_3 mod 35 = MF_3 mod 385 = MF_4 mod 35 at all seven steps, 15/31/47/111/105/125/211" (L1326-1327). Seven steps, 0 exceptions; no mechanism given.
- C16. "every row is the base cut": "`rows == base_cut` for all 75 cases of 19->23, 23->29 and 29->31: the separation loop never fired at these widths" (L2337-2338); again "every cut row asserted EQUAL to the base cut (385/385)" (L3022). 460 cases, 0 exceptions; no mechanism given.
- C17. "the recursion row is, numerically, almost entirely a KOUNIAS ROW AT THE SMALLEST FREE GEAR - the only pairs with a systematically nonzero coefficient are those whose lower member has nothing below it" (L2423-2425); 96.4% zero columns (L2415). The document gives "one gear below suffices to cover the whole two-gear overlap" (L2416) as the reading; no proof.
- C18. "THE INCREMENT WIDTH IS SLACK AT THE SMALL MACHINES AND KNIFE-EDGE AT THE LARGE ONES, and the crossing is at machine 23" (L2695-2696; verdict 33 L2871-2875); "minimum margin collapses 1 -> 1/384 over the six steps" (L2748-2749). No mechanism given.
- C19. The increment law itself holds at all six literal steps (every gap of the new machine <= a realised adjacent pair's span + s_min(q')) (L2658-2673). Proved per step by certificates; no general mechanism given.
- C20. Axiom footprints: "The standard three enter only in the extraction above the scan; which mathlib lemma introduces them was not traced, so no cause is claimed." (L1190-1191).
- C21. "max over phases = F(17) + 1" - "verified IN THE KERNEL AT BOTH ENDS ... rather than derived from one to the other" (L3188-3190). One machine; derivation not written.
- C22. `ps_max_eq_capC` at all 48 classes: "two invariants the project found independently, five rounds apart, are one object" (L3229-3230); "the two sides share no code" (L3230-3231). Kernel identity by `decide`; the document quotes R74's "the same arithmetic seen from two sides" (L3227-3229) and gives no derivation.
- C23. "S IS EXACTLY THE SET OF CLASSES WHOSE LITERAL CAP IS <= 3" (L3752) and `psord_succ_eq_psMax  psord c + 1 = AlternationOrder.psMax c` (L3764). Kernel by `decide`, 48 classes; no derivation given.
- C24. R74's exceptional six classes {37, 53, 83, 127, 157, 173} recur as cap-6 classes (L483, L521), psMin = 5 classes (L3221), PSORD = 5 classes "(R74's exceptional six again)" (L3762). No mechanism given for why these six.
- C25. Case-module cost: "1.26x the positions cost 3.2x the time" (L3046-3047). Two data points; no mechanism given.
- C26. The realising gap 6 at machines 13 and 17: "`g13 16 = 6` (openings 52, 58)" and "`g17 15 = 6` (openings 52, 58 again)" (L3830-3833). Noted with "again"; no comment.
- C27. `L > PSORD` exactly at m37, m41, m43, m53 (L3849-3851). Explained in part: "the deep words there are provably NOT bare" (L3852), confirmed at m37 by one record (L3853-3855); no rule given for which machines.
- C28. "at most 4 m19 positions separate consecutive m23 openings" (L888-889). Certified by the scan itself; no mechanism given.

### d. OWNER'S WORDS

Attributed to the human owner: none. The document contains no sentence attributed to the owner or to a human user.

Attributed to a round brief or to the manager (the document does not say who authored the briefs):

- D1. Round 25 brief (L1526-1531): "(1) A_4 at 29->31 via the dictionary-transfer superset ... (2) Constructor's `A_5(23)` closure = 55 as the cheaper input; (3) the 11->13 survivor identity = 16 as the first kernel statement of the generator; (4) Lateral's m13 covering dual." Follow-through: (1) "The vehicle is NOT the 4-tuple dictionary the brief pointed at. Measuring first ... killed that" (L1544-1545), replaced by the stratified qualifying family and `D_29_31 (h : Census29)` (L1552, L1597); (2) "delivered as `spectrum29_two` ... rather than as a separate closure computation" (L1663-1664); (3) `Gen11.lean` (L1675-1699); (4) "NOT ATTEMPTED" (L1715).
- D2. Round 26 brief (L1912-1916): "(1) THE SOUNDNESS BRIDGE - one abstract lemma discharging both the generator's bridge (verdict 20) and the depth-sum glue (verdict 11); (2) `Census29`/`Census31` from hypotheses toward kernel facts; (3) the eighth rung 37->41 IF other lanes' inputs land in the `hE` shape; (4) Lateral's parity theorem. No per-rung period scan (brief instruction)." Follow-through: (1) `Periodic.lean`, "ONE lemma, two machines, as the brief predicted" (L1975-1976) and "verdict 20 closed" (L1987); (2) census reduced to one period, "Verdict 21 STANDS" (L2091); (3) "THE EIGHTH RUNG WAS NOT ATTEMPTED" (L2135); (4) arithmetic halves done, counting half "NOT DONE" (L2129), done in round 27 (L2433).
- D3. Brief prediction: "ONE lemma, two machines, as the brief predicted." (L1975-1976). Outcome: confirmed (`Machine11.opSeq_shift`, `Machine13.opSeq_shift`).
- D4. "the brief says explicitly \"do NOT start any per-rung period scan\"" (L2145-2146). Follow-through: machine 37's qualifying family not scanned; rung eight not built (L2143-2157).
- D5. Round 27 brief: "My brief said: check `research/data/r27/` early, and if the LP thread's JSON is not there by mid-round, transcribe from the round-26 pickles and flag the gap." (L2375-2376). Follow-through: "It was not there at my first look, so I wrote `research/lp_cert_lean.py`" (L2377); the emission "then landed mid-round" and the two agree "for all five cases as exact rationals" (L2393-2396).
- D6. Round 27 brief on rung eight: "My brief made this conditional on Constructor's emission landing in the `hE` shape." (L2465-2466). Outcome: "NOT ATTEMPTED, PRECONDITION ABSENT" (L2463).
- D7. Round 28 brief question: "THE QUESTION AS BRIEFED: can case modules share elaboration, and is there a 2x in it?" (L2783-2784). Outcome: "sharing gives 1.12-1.24x and cannot give more than 1.40x" (L2784-2785); "THE BRIEF'S 2x IS NOT AVAILABLE FROM SHARING ELABORATION" (L2810-2811); priority found worth 8.9x instead (L2815-2816).
- D8. Round 29 brief: "The brief said: check `agents-shared.md` for an \"LP-duality thread round 29\" block; if the emission is there, build the rung; if not, prepare the checker." (L2989-2990). Outcome: "THE BLOCK WAS NOT THERE ... THE EMISSION WAS" (L2991-2992); "I built it rather than only preparing the checker" (L3007); root not built in round 29 (L3322), built in round 30 (L3370).
- D9. Round 29 brief numbers: "The brief asked for `F(17) + 1 = 25` gated against `chain_depth.py`'s `F_17 = 24`." (L3144-3145). Outcome: "the brief's numbers were off by one machine, which the gate caught in thirty seconds" (L3141-3142); "24/25 is the LAYER-19 line" (L3152); the lane formalised `mg r <= 18` at machine 17 (L3157-3158). Verdict 37: "A BRIEF'S NUMBERS ARE DATA, NOT AXIOMS" (L3280).
- D10. Round 29 brief offer: "The brief offered an unregistered file with a labelled `sorry` if the definition is not machine-checkable." (L3236-3237). Outcome: not used; "state the missing step as an explicit hypothesis" (L3241-3242), `arelax_le_five` with `hred` (L3244-3246).
- D11. Brief instruction on resumes and commits: "every resume was answered by checking the process list and the oleans before relaunching anything, per the brief" (L3575-3576); "Not committed, per the brief." (L3651, L3949). Followed as stated.
- D12. Round 31 brief question: "B'S FORMULA AND WHAT IS CLASS-DETERMINED (the brief's question)." (L3721). Outcome: "`b = q' - a` and `a = (q' -+ 1)/3` are functions of `q'`, NOT of `c` ... `a % 5`, `a % 7`, `b % 5`, `b % 7` ARE class-determined" (L3721-3724), with four kernel lemmas (L3726-3727).
- D13. Manager note (L3319-3353), "written by the manager: the lane's session was killed twice": "THE 31 -> 37 ROOT IS NOT IN THE KERNEL." (L3322); "The relaunch was the manager's error." (L3337); "WHAT WOULD CLOSE IT (priced, not done): a tiered assembly - 35 sub-roots of 11 cases each" (L3344-3345); "VERDICT 45 (manager). A ROOT'S MEMORY SCALES WITH ITS IMPORT COUNT" (L3351). Follow-through: tiered root built in round 30 (L3361-3362); verdict 45's mechanism corrected - "it scales with the number of BRIDGES ELABORATED IN ONE PROCESS times the size of their proof terms; the imports are 1.4 GB for all 385" (L3411-3414; verdict 46 L3588-3591).
- D14. "The coordinator's resume messages (\"nothing of yours is on disk yet\", \"WordLegal.lean was elaborating at 21:12\") were stale relative to the transcript" (L3574-3575).
- D15. "the manager redirected its brief mid-round to the spectrum bound" (said of Lateral's brief, L3769-3770). Outcome for this lane: "there is no third field entry to compare" (L3770).

### e. CLOSINGS

Classification key: (i) refuting instance in the repo's own data, quoted; (ii) proved impossible inside the repo, cited; (iii) closed by a label; (iv) closed as "a count"; (v) dropped without a reason. Where the document's stated reason is none of these (measured cost, missing input), that is said.

- E1. Tier A as a route to 19->23. "**Tier A does not close 19->23.** `flanks_19_23_nonempty : carrier (flanked 25 [8]) = {0, 5, 7, 12}` - a theorem, not an omission." (L1198-1199). Class (ii), kernel theorem cited; the carrier value is the instance.
- E2. Both-flanks-maximal exclusion as a route to (D). "Measured FS_max is attained at MID-SIZE flanks, never maximal ones (29->31: max FS = 48 at flanks (18,30), F = 43)." (L1201-1203). Class (i).
- E3. Monotone-envelope / F_j spectrum route. "Flatness FAILS at 29->31 (the 5-window max sits 42 above F where 31 is allowed), so `F_j` was deliberately not formalised in that form." (L1205-1207). Class (i).
- E4. Residue laws as size caps. "**Residue laws cannot cap sizes** - the mod-105 / mod-385 corridor transfer is not a route to size bounds." (L1210-1211). No instance and no proof cited at this line: class (v) as written here.
- E5. "Cap <= 6 for ALL (t,s) pairs mod 35" - "FALSE: over all 1225 pairs the spectrum runs {2,3,4,5,6,8,10,140}" (L1212-1213). Class (i).
- E6. "q < y <= q^2 is insufficient for the c-prime semiprime conclusion (counterexample q = 5, y = 25, m = 175 = 5*35)" (L1215-1216). Class (i).
- E7. Tier-C wall "no further than machine 19" - later re-opened: "R15's \"no further than machine 19\" was an encoding artefact" (L1218-1219). An earlier closing reversed; the original closing's reason was cost.
- E8. Merge law as a multi-step vehicle. "**THE MERGE LAW IS ONE-STEP - structural, not budgetary.**" (L1227); "R39 gives `g23 <= 47`, so the best merge-law-only bound on `F_2(23)` is `2*47 = 94` against the `<= 63` required (true value 39)" (L1230-1231); "three qualifying m19 blocks admit `47+10+47 = 104` against the true `Q_3(23;10) = 43`" (L1233-1234). Class (i) for the quoted instances; the general sentence "**No function of the old machine's marginal data supplies the next rung's input; each rung needs its own scan.**" (L1234-1236) has no proof cited.
- E9. Doubling shortcut. "`F_2(23) <= 63` cannot be got from `F(23) <= 34` by doubling - ... `2*34 = 68 > 63`" (L1313-1314). Class (i).
- E10. Covering vehicle beyond 19->23. "**it cannot reach 23->29** (verdict 12b)" (L1139); "**23->29 is VACUOUS at degree 2** (the uniform product measure is a global distribution, hence feasible for the CONSISTENT relaxation too)" (L1260-1262); target "WITHDRAWN, refuted by the LP-duality thread" (L1515-1516). Class (ii), argument cited to the LP-duality thread.
- E11. Published marked-spectrum verdict at 29->31 - reversed. "**the 29->31 verdict REVERSES** - corrected `max = 71 <= 74`, so the rung is NOT lost by this route, and the J = 5 entry that carried the whole verdict was the DP artefact" (L1292-1294). The earlier closing rested on a number produced by a code defect ("ONE LINE OF A DP", L1285).
- E12. Kleene identity and converse of the potential form. "**The Kleene identity itself was NOT formalised, nor the converse of the potential form.**" (L1247-1248); "**Only the certificate direction is claimed**" (L1252). Reason given: needs "max-plus matrix machinery" (L1249). Not attempted; not (i)-(iv).
- E13. Bounded-state certificates at 29->31. "bounded-state certificates certify 19->23 (45 <= 48) and FAIL at 29->31 (99/99/91 against a budget of 74)" (L1255-1256). Class (i).
- E14. Machine-free MF closures. "constructor's own machine-free result in the same report is a NEGATIVE (MF_3 mod 35 = MF_3 mod 385 = MF_4 mod 35 at all seven steps, 15/31/47/111/105/125/211 against budgets 20/28/37/48/63/74/95)" (L1325-1327). Class (i).
- E15. A_4's soundness in the kernel at machine 29. "a full-period claim about 1,078,282,205 slots, uncertifiable in the kernel by any method in the lane" (L1320-1321). Reason given is size/cost; not (i)-(iv).
- E16. Per-rung period-scan vehicle. "**THE PER-RUNG SCAN VEHICLE ENDS AT 23->29, AND THE REASON IS THE PERIOD, NOT THE ENCODING.**" (L1335-1336); "a FLOOR of 134 h, and **~170 h**" (L1341). Reason given is measured cost ("Measured verdict, not a judgment", L1349-1350); not (i)-(iv).
- E17. A_4 abstraction for the qualifying-tail potential. "over machine 29's exact 45,854-row 4-tuple dictionary the qualifying-tail potential is INFINITE - the qualifying subgraph of the A_4 state digraph has CYCLES" (L1545-1547); verdict 19 "contains a CYCLE at m23 (15,696 edges), m29 (45,854) and m31 (115,193)" (L1739-1740). Class (i). Also "**A_5 would not fix m29 either** (the run is 5, so the fact is a 7-tuple fact)" (L1744-1745) - argument, no instance.
- E18. m13 covering dual. "NOT ATTEMPTED. Reason, not judgment: ... the DUAL VECTOR IS NOT ON DISK" (L1715-1717). Missing input. Carried as "blocked" at L1906 and L2215, then absent from the round-28 and round-29 priority lists (L2553-2574, L2939-2963): class (v) for the final disappearance.
- E19. Dictionary-transfer superset as E. "NOT used as the `E` in the end. Measured reason: ... `dict_transfer.py` at `out_m = 7` is far past the cost it was built for." (L1727-1730). Reason given is cost.
- E20. Kernel-checking the census. "**`Census29` is not, and will not be, kernel-checkable at this machine.**" (L1760). Reason given is size (L1637-1638). Later made optional at 29->31: "at this rung it is now optional" (L2408).
- E21. Assumption that Q_j is monotone. "Any argument that assumes `Q_j` is monotone in `j`, or that the binding depth is the last non-vacuous one, is false from machine 31 on." (L1791-1793). Class (i): "`Q_j(31; 12)` rises 68, 85, 90, 91 and then FALLS BACK to 90, 88" (L1785-1786).
- E22. Rung eight (37->41) on the merge-law vehicle. "THE EIGHTH RUNG WAS NOT ATTEMPTED - the reason, not a judgment" (L2135); "NOT ATTEMPTED, PRECONDITION ABSENT" (L2463); "PRECONDITION ABSENT FOR THE THIRD ROUND" (L2763); "MISSING INPUT, not a judgment and not a will-not-close" (L2770-2771). Missing input plus the brief's no-scan instruction (L2145-2146). Never built in this document.
- E23. Mechanic's m41 superset as input. "the WRONG OBJECT for this vehicle twice over: it is a dictionary of machine 41 (the NEW machine) ... and it is 4-tuples" (L2150-2153). Reason given (shape mismatch); not (i)-(iv).
- E24. Lifting A_relax to nilpotency. "do NOT lift it to \"A_m nilpotent for m >= 6\", which their padded-cycle example refutes" (L2478-2479). Class (i), instance cited to Constructor, not quoted here.
- E25. Case-count wall. Verdict 29 "k = 4 (5,005) is ~5 days and out of reach" (L2509); revised by verdict 35 "THE CASE-SPLIT'S KERNEL LIMIT IS NOT THE CASE COUNT, IT IS CPU STARVATION AT NORMAL PRIORITY" (L2881-2882) and verdict 41 "PRICE A RUNG BY |pos|, NOT BY THE CASE COUNT" (L3297). A cost closing revised twice.
- E26. Three small-step increment certificates. "deliberately did NOT build them: a kernel module whose statement is implied by a one-line consequence of an existing theorem is ledger weight with no content" (L2698-2700). Reason given (redundant).
- E27. Batching case modules. "I did not adopt batching: 1.2x is not worth losing one-module-per-case resumability" (L2811-2812). Reason given.
- E28. Deriving chain depth D_g from residue algebra. "**the chain DEPTH `D_g` is not an algebraic consequence.** A run in a two-class set alternates freely between the two classes, so nothing in the residue arithmetic bounds its length; `D_g` ... stays a per-machine measurement." (L3109-3113). Closed by a prose argument; no theorem and no instance cited.
- E29. Phase reduction as a kernel saving. "IT DOES NOT TRANSFER TO THIS KERNEL ENCODING: ... 17 x 5,069 = 86,173 kernel slot tests, 1.01x the direct scan" (L3196-3198). Closed on an operation count; "Named, not done" (L3200).
- E30. Defining A_relax in Lean. "I did not invent a definition for another lane's object" (L3240). Carried as hypothesis `hred`.
- E31. Flat 385-import root. "elaborating the root in one lean.exe reached 38 GB ... 53.7 GB ... crashed Windows" (L3332-3335). Re-opened and closed as built in round 30 (L3362).
- E32. F_2(59) upper half. "the F_2(59) upper half deliberately NOT stated" (L3375); "`F_2(59) <= 173` carries Mechanic's span condition \"no 2-window of machine 59 has span in (173, 220]\" until F(61) is a number" (L3549-3551). Reason given (unproved condition).
- E33. The machine-11 argument at m13/m17. "the m11 argument does NOT repeat" (L3810); "At m13 and m17 both literal letters are realisable" with "the gaps 6 AND 11 (60 and 12 per period)" (L3815, L3818). Class (i); the rows were then closed by the bare lemma (L3824-3828).
- E34. Closing R81's rows 4 onward by the bare lemma. "WHERE THIS STOPS, EXACTLY: `F(M) < q'` ... FAILS at m19 (25 > 23). So R81's rows 4 onward cannot be closed this way" (L3837-3839). Class (i).
- E35. Bare cap as a cap on L. "At m37, m41, m43 and m53 the machine's realised `L` EXCEEDS the kernel-checked bare cap" (L3851); m37's "realised depth-2 word as `(14, 41)`" (L3853). Class (i). "Nothing in this file bounds `L`." (L3857).
- E36. Harvester's paired-Holt coef rung; suppression-corrected flatness at a further machine; CRT single-cycle reduction. Listed as open targets 6-8 (L1501-1511), then "Unchanged." (L1907-1908), then absent from every later priority list (L2187-2215, L2553-2574, L2939-2963). Class (v).
- E37. LP-duality thread's composed certificates "2-3x SMALLER than r23's" (L1472-1474) and Lateral's "LP(MF) = closure at one step" (L1470-1471): "received r24, none actioned" (L1450). The composed certificates and the LP(MF) duality do not reappear by those names. Class (v).
- E38. "The (A) word-list enumeration gap - DONE" (L1519-1520). Closed as proved (kernel `LiteralCapTable`).
- E39. Verdict 20 (generator soundness bridge) - "verdict 20 closed" (L1987). Closed as proved (kernel `Gen11Sound.generator_sound`).
- E40. First `pairT` formulation. "`decide` reported it FALSE (1296 counterexamples confirmed)" (L1433-1434). Class (i).

### f. LOOSE ENDS

Items the document names as open/next/not done and that nothing later in the document picks up.

- F1. "a potential valid at every machine at once is still NOT known" (L1049-1050).
- F2. The Kleene identity `F(M+q') = L^T (x) K* (x) R` as an equality, and the converse "a potential always exists" - not formalised (L1247-1252).
- F3. "Honest range 7->11 .. 17->19, 19->23 undecided" for the covering-certificate vehicle (L1138).
- F4. The sandwich lemma formalised: open target 2 (L1487-1494); "still the only route that removes the census hypothesis altogether" (L1904-1905); "unchanged" at L2213-2214, L2574, L2963.
- F5. "Discharge `Census29` from `Census23` by the dictionary transfer" (L1889-1895); "blocked on `dict_transfer.py` at `out_m = 7`" (L2184-2185); "unchanged" at L2568, L2960.
- F6. The depth-sum re-indexing bijection at machine 13: "`Finset.range 1485` window starts vs the 5,005 residues of `pairCount13` ... what remains is Finset bookkeeping" (L2205-2207); "unchanged" at L2572, L2961.
- F7. "The generator at 13 -> 17 by the `Gen11Sound` template ... If it works, the generator - not the dictionary - becomes the ladder's vehicle" (L2208-2212); "unchanged" at L2573, L2962.
- F8. Rung eight 37->41 and "Machine 37's qualifying dictionary, scan-free" (L2194-2196, L2566-2567, L2952-2954); "The binding question is whether `K` stays at 5." (L1902-1903). Not answered in the document.
- F9. Hypothesis-explicit `D_at_37_41` exists (L915-918) with inputs F_2(37) = 90 and Q_j <= 91; its hypotheses are not discharged anywhere in the document.
- F10. "THE MIRROR LEVER WHERE IT PAYS. ... Machine 13 is the next rung with a computable walk ...; at machine 29 the base case is not reachable by a walk and the lever needs a different route to `opSeq (N-1)` - naming that is the real question" (L2939-2944). Not picked up in rounds 29-31.
- F11. "The remaining `F_2` upper halves ... a certificate ask, not a scan" (L2955-2959). Not picked up.
- F12. "`A_relax(M) <= 5`" - built only hypothesis-explicit; `hred` "is the only thing not checked here" (L3249-3251).
- F13. "that would need a correctness proof of the walk against `Machine17.nextOp`, which is not written" (L3190-3192).
- F14. "To collect the reduction in the kernel the walk must run over the OPENING LIST, which means the opening list has to become a kernel object. Named, not done." (L3198-3200).
- F15. "NOT DONE: `f2_37_sharp` ... needs `Machine37.opSeq37_surj`, which the ledger does not have ...; one afternoon of `opSeq_reach` boilerplate, not started." (L3552-3554).
- F16. "`jmax17` is NOT proved: `WordLegal.jmax` needs `hper`, machine 17 has no period module" (L3833-3835).
- F17. R81's table rows 4 onward: "The other rows need each machine's realised word dictionary at length L+1 (`L = 1,1,1,2,1,3,3,2` at m11..m37)" (L3512-3513); "at m23 the lemma gives only `L_bare(23) <= 2` while `L(23) = 1` needs the padded letter handled" (L3839-3840).
- F18. Lateral's item 84, "the spectrum bound `L <= 2 F(M+q')/q' + 1`": "NAMED NEXT CONSTRUCT, not attempted." (L3883-3888).
- F19. "`F_2(59) <= 173` carries Mechanic's span condition ... until F(61) is a number" (L3549-3551).
- F20. The m13 covering dual: "if Lateral saves the dual vector, the denominator and the row generator, the Lean side is an afternoon" (L1724-1726); last listed at L2215.
- F21. Harvester's paired-Holt coef rung: "likely much easier than its size suggests" (L1501-1504); last listed L1907.
- F22. "Suppression-corrected flatness wired at a further machine ... at 31/37/41, contingent on mechanic's two halves surviving there" (L1505-1507); last listed L1907.
- F23. "CRT collapse / single-cycle reduction ... On the shelf for any machine truly out of reach otherwise." (L1508-1511); "on the shelf, unused" (L610-611); last listed L1907-1908.
- F24. LP-duality thread's composed certificates "2-3x SMALLER" and Lateral's "LP(MF) = closure at one step, a longest-path duality over an explicit integer digraph" (L1470-1474). Not actioned.
- F25. Constructor's `A_5(23)` survivor closure as "a finite integer digraph yielding the R53 integer `F_2(29) = 55` with no machine-29 scan" (L1462-1463): delivered only as `spectrum29_two` under `Census29` "rather than as a separate closure computation" (L1663-1664).
- F26. A_4/A_5 "as a longest-path certificate, on MECHANIC's transferred edge set" (L1481-1486): replaced by the stratified family; the longest-path certificate itself was not built.
- F27. Tier A's `padding_three_not_excluded`: "once F >= (13/6)q the budget stops excluding three padded links (lateral's p = 3 at 41->43)" (L584-585). No later treatment.
- F28. "If wanted: replace the literal 2 in `Machine17.pair25T` by j." (L1207-1208).
- F29. "`n2_packing` uses `Classical.choice` via `choose` (a `Nat.find` variant would be choice-free)" (L431-432).
- F30. "which mathlib lemma introduces them was not traced" (L1190-1191).
- F31. "k = 4 (5,005 cases) is ~34 h at two workers - still out of reach for one round" (L2834-2835).
- F32. "`interval_cases` on 2e20 bounds was judged fragile (JUDGMENT, NOT RESULT - it was not measured)" (L3581-3582).
- F33. "Ask every lane that reports a \"witness\" what its CRT slot is." (L2895-2896).
- F34. "Round 32: write the file first." (L3914); the document ends at round 31.
- F35. `W_1(g)` even for every g >= 2 "once the instantiation of R27.5 exists" (L2485-2486): round 28 instantiates the depth-2 window family at machine 11 (L2603-2611); the depth-1 statement is not listed as landed.
- F36. Parity lever at machines above 11: "It buys something at a machine where the direct bound is out of reach" (L2648-2650). No such machine instantiated.
- F37. After round 28 the document gives no further "open formalisation targets" list; rounds 29, 30 and 31 end without one (L3278-3353, L3586-3651, L3892-3949).

### g. CONSTRUCTION ARGUMENTS

Each item: the argument as written, then the line where it stopped.

- G1. Open window: "gears strictly below y decide the OPEN window (y, y*y)" (L207); kernel `twin_of_no_prime_factor_lt` (L217-219). The document gives no continuation and no stopping line for this argument; the section ends with the theorem.
- G2. One gear cannot take both members of a pair: `slot_cap {q m} (hq : 3 <= q) : not (q | m and q | m + 2)` (L228). Kernel. No continuation.
- G3. Semiprime fiber: "below q^3 one gear's line IS a prime count" (L314-315). Stopped at verdict 6: "q < y <= q^2 is insufficient ... Honest regime m < q^3" (L1215-1216).
- G4. 32-cap: every run of 33 slots contains a slot of class 1 or 34 mod 35 with both members composite, so a prime-adjacent run has L <= 32 (L391-400). Kernel. No continuation.
- G5. F = 0 mod 3: "two distinct blocked classes mod 3 leave one, so any two survivors are congruent" (L453-454). Stopped: "Search bookkeeping - maximality forcing both bounding positions uncovered, gear 3 active - taken as hypotheses." (L456-457).
- G6. Literal cap: "At most 6 members, at every gear, NO bound on q'; 6 attained at exactly six classes, so it cannot be lowered." (L486-487). Kernel finite check mod 210. Stopped at verdict 5: "The restriction to invertible classes mod 210 does real work - the cap is not a property of the exposed set alone." (L1213-1214).
- G7. Onset gate: "a padded link's interior gap is a positive multiple of q' and is one of M's gaps, so q' <= F(M) - **padding cannot exist below onset**" (L581-583). Stopped: "`padding_count_le` is `p <= F/q + 5/6`, a bound that GROWS; `padding_three_not_excluded`: once F >= (13/6)q the budget stops excluding three padded links" (L583-585).
- G8. Tier-A flanks: "Flank steps closed by corridor arithmetic alone" at five steps (L576-577). Stopped at 19->23: "`flanks_19_23_nonempty : carrier (flanked 25 [8]) = {0, 5, 7, 12}`" (L579-580); and at verdict 2: it "rule[s] out a configuration that never binds" (L1203-1204).
- G9. Polignac frame: "gear q blocks n = 0, -e (mod q); gear 3 FILTERS the candidate list. The cap depends only on gcd(e,105)" (L592-594). Kernel in eight classes. No continuation.
- G10. Merged window: "a word of l gaps plus its two flanks spans exactly l+2 = k+1 CONSECUTIVE gaps, so merged length is a window sum bounded by the spectrum value" (L654-655). Stopped: the criterion is "`Q_j <= F + q'` at every depth gives (D)" (L656-657), and its inputs are "`SpectrumBound`/`QualBound` instances the per-machine scans provide" (L664-665).
- G11. Residue necessity: interior gaps of a merged window are 0, 2u or q - 2u mod q (`interior_gap_mod`, L672-673); "the point of a rung is that the merge law reaches the next machine without seeing it" (L933-934). Stopped at verdict 9: "produces a bound on the NEW machine's SINGLE gaps - not the form the next rung needs" (L1228-1230).
- G12. Two teeth: kills of one gear are spaced `{2u', q'-2u'}`, alternate, and "pairs sum to q'" (L706-708); fuel `k <= 1 + (x (k-1) - x 0) / (2*u)` "~3L/q'" (L716). Kernel, every gear by hypothesis `6u = q -+ 1`. No continuation in the section.
- G13. Sub-machine: "m23's openings are m19's off gear 23's teeth; `next23_step` is the whole content" (L890-891); "at most 4 m19 positions separate consecutive m23 openings, so fuel 5 never hits the sentinel" (L888-889). Stopped at verdict 17: "there is no 323-slice m23 slice family to reuse" (L1339).
- G14. Depth bijection: "every opening pair at lag g is the endpoint pair of exactly one window" - "no machine, no arithmetic, just strict monotonicity" (L967-969). Stopped at verdict 11: "The depth-sum identity's glue was not built." (L1242); periodicity half later done (L1974-1975), re-indexing still open (L2205-2207).
- G15. Tail potential: "floor gaps in a row force the next not to qualify, so the tail terminates" (L1041); "at any machine whose qualifying runs are bounded ... the TAIL FUNCTION unfolded to depth J-2 IS a potential" (L1045-1048). Stopped: "Each is a separate finite object; a potential valid at every machine at once is still NOT known" (L1048-1050).
- G16. Covering certificate: a fully blocked window would force `totY + pair sums <= single-gear sums`, contradicted by `cert_signs` (L1067-1076). Stopped: "it cannot reach 23->29" (L1139); "a certificate vehicle must be NEAR-TIGHT at every step, so any bound whose gap grows with the machine stops proving rungs long before it stops proving anything" (L1264-1266).
- G17. Phase tying: "`CoveringCert.cover_bound` bounds each block separately, letting gear 5 use one phase in `S_5` and another in the pair minima. **The fix keeps the phases under one quantifier**" (L1099-1101). Stopped: "consistency buys WIDTH, not MACHINES" (L1262).
- G18. A_4 state: "A_4 cannot see that a run of six gaps `>= 10` is impossible (that is a 7-tuple fact)" (L1547-1549); "a 4-tuple cannot express \"no six consecutive gaps reach the floor\"" (L1742-1743). Stopped: replaced by stratifying by depth (L1745).
- G19. Stratified family: "`Q_j` quantifies ONLY over windows whose interiors reach the floor `a = 2u''`. So the whole input is `D_j` ... and the family TERMINATES at `j = K + 2`" (L1553-1557). Stopped: "`Census29` is a full-period claim about 1,078,282,205 slots and is NOT kernel-checked" (L1637-1638); and "The binding question is whether `K` stays at 5." (L1902-1903).
- G20. Dictionary transfer: "A window of M+q' is an M-window plus one free phase, kills decided by partial sums mod q', so walking machine M's dictionary in its order-m closure yields a certified SUPERSET of machine (M+q')'s m-tuple dictionary WITH NO SCAN." (L1453-1456). Stopped: "`dict_transfer.py` at `out_m = 7` is far past the cost it was built for" (L1729-1730).
- G21. Sandwich lemma (reported from Constructor): "`Q_J(new) <= Q^[J](old) <= max_{j<=J} Q_j(new)` ... The `<=` half is a relaxation argument; the `>=` half (extend a relaxed window to the nearest survivor on each side) is the content." (L1487-1493). Stopped: not formalised; "unchanged" at L2963.
- G22. Generator at 11->13: "the phase `c` mod 13 is free because `gcd(385, 13) = 1`. Constructor's generator is then a bounded walk." (L1678-1679); invariant "no machine-13 opening can hide between consecutive machine-11 openings" (L2034-2035). Proved at 11->13 (`generator_sound`, L2006-2010). Stopped: at 13->17 "If it works ..." (L2208-2212), unchanged to the end.
- G23. Periodic enumeration: "periodicity makes `next k + P` an `E`-point above `k + P`, and pulling `next (k+P)` back by `P` makes one above `k`, so the two minimalities pin the values to each other" (L1942-1944); "slot `0` carries `(0, 1)` rather than `(-1, 1)`, so `Exposed 0` is FALSE while `Exposed P` is TRUE at every machine in this ledger" (L1950-1952). Stopped: "`op_shift` needs the base case `op N = op 0 + P` - a walk of `N` steps, which is 135 at machine 11 and 214,708,725 at machine 29" (L2083-2085); `index_reduce` avoids the base case but "Verdict 21 STANDS" (L2091).
- G24. Mirror: "the mirror EXCHANGES the slot's two members and blocking is symmetric in them" (L2121-2122); antipode "`6 * ((P+1)/2) = 3P + 3`, so the antipodal slot's members are `3P + 2` and `3P + 4` and a gear would have to divide `2` or `4`" (L2124-2125). Stopped (round 26): "NOT DONE, and it is the half the lever needs" (L2129); (round 27) "that composition is not built" (L2460); (round 28) "at machine 11 the lever is not yet BUYING anything" (L2647-2648) and "at machine 29 the base case is not reachable by a walk" (L2942-2943).
- G25. Enumeration reversal: "`385 - opSeq (132 - n)` is exposed (set-closure), lies above `opSeq n`, and has nothing exposed strictly between it and `opSeq n` (the mirror image of an empty interval is empty) - which is exactly `nextOp`'s defining property, so it IS `opSeq (n + 1)`" (L2623-2626); "transfers to any machine that has a kernel base case" (L2631-2632). Stopped: instantiated at machine 11 only.
- G26. Lowest blocker: "only the LOWEST blocker can be the `a` of such a pair, and it pairs with each of the other blockers exactly once" (L2358-2359). Kernel (`lowest5/6/7`). Stopped on cost: "IN THE KERNEL IT IS THE CASE COUNT THAT BITES" (L2431), later "PRICE A RUNG BY |pos|" (L3297); last rung built 31->37.
- G27. Realisers: "CRT turns each phase vector into a single slot of the real machine, and that slot is what the kernel checks" (L2704-2705). Carried to F_2 lower bounds at machines 11..29 (L2707-2712) and 37, 41, 53, 59 (L3535-3544). Stopped: the upper half at 59 "stays out of the kernel" (L3605).
- G28. Copies realise every phase: "the deleted set in copy `j` IS the two-class set at phase `-u - jP`, and `j -> -u - jP` is a bijection whenever the lower period is invertible mod `g`" (L3104-3106); "a run inside one two-class set cannot take two steps the same way" (L3106-3107). Stopped: "**the chain DEPTH `D_g` is not an algebraic consequence.** ... nothing in the residue arithmetic bounds its length; `D_g` is a fact about the lower gap SIZES ... and stays a per-machine measurement." (L3109-3113).
- G29. Neighbour of a hit: "`d = 2u = 3^{-1}`, so `d = +-1` would force `g | 2` or `g | 4`" (L3120-3121). Kernel, every gear. No continuation.
- G30. Hop: "the enlarged machine's next opening is the lower machine's `nextM` iterated past the hit run, and the `D_g`-term cap in the formula is the `k` of this statement" (L3136-3138). Kernel for every layer. Stopped: the cap `D_g` "stays a per-machine measurement" (L3113; see G28).
- G31. Phase is the machine: "`5005 = 7 mod 17` and `7^{-1} = 5 mod 17`, so phase `r` IS machine 17, shifted by `tOf r` whole lower periods" (L3175-3176). Kernel (`phase_is_machine`). Stopped: "verified IN THE KERNEL AT BOTH ENDS ... rather than derived from one to the other - that would need a correctness proof of the walk against `Machine17.nextOp`, which is not written" (L3189-3192).
- G32. Alternation points: "an m-letter word forces `m+1` consecutive openings, so its first `m` offsets are a necessary condition" (L3264-3265); "a cycle in the operator forces BOTH rotations of the alternation, which is why the minimising convention is the right one" (L3249-3250). Stopped: `hred` "is the only thing not checked here" (L3251).
- G33. Word legality at machine 11: "every gap is in [1, 7] ... so the only legal letter is the gap 4 (class `down`), two `down`s never alternate" (L3503-3504). Kernel (`L11`, `jmax11`, `akill11`). Stopped: "At m13 and m17 both literal letters are realisable, so \"two of the only letter never alternate\" is unavailable." (L3818-3819).
- G34. Necessary condition: "a realised word puts its prefix-sum offsets on open slots, so its offset set must fit inside every gear's exposed set" (L3667-3668); "CONSECUTIVENESS IS NEVER USED" (L3698). Kernel. With "every gap is smaller than `q'`, so the padded letter ... and every non-bare literal ... are out of range - EVERY LEGAL LETTER IS BARE" (L3819-3821). Stopped: "WHERE THIS STOPS, EXACTLY: `F(M) < q'` is what makes \"every legal letter is bare\" true, and it holds at m11 (7 < 13), m13 (11 < 17), m17 (18 < 19) and FAILS at m19 (25 > 23)." (L3837-3838); "Nothing in this file bounds `L`." (L3857).
- G35. Class-determination: "`fitsB` sees the offsets only mod 5 and mod 7, and 5 and 7 divide 210, so `a % 5`, `a % 7`, `b % 5`, `b % 7` ARE class-determined" (L3723-3724). Kernel. No continuation needed.
- G36. Mirror of S: "`c -> 210 - c` sends `a -> 70 - a`, `b -> 140 - b`, so both offset sets negate mod 35 and each tooth pair is closed under negation" (L3741-3743). Kernel (`S_mirror`, `S_half_mirror`).
- G37. Per-rung period factorisation: "The position-index fix does not repeat: its saving came from sharing ONE m19 walk across 23 phases, and that walk gets ~23x longer at the next machine." (L1343-1345). Stopped there (verdict 17).

---

## Document 2: `docs/proof-search/harvester.md`, lines 1-927 (of 3150; lines 928-3150 belong to another lane and were not read)

What the document says it is: "Harvester workstream - side theorems and adjacent conjectures (COMPACTED, r1-24)" (L1); "Compacted 2026-08-29 into ONE cumulative summary over all 24 rounds ... Nothing below is new. Where a later round corrected an earlier one the LATER statement is given and the earlier appears in section 6 - never silently deleted." (L3-7). Mandate: "statements weaker or adjacent to twin primes where the session's machinery yields actual results, priced honestly (\"not reachable\" = not reachable with currently published methods - an imported corpus limit, distinct from any event in the machine itself)." (L9-12).

Note on scope for letter f: "nothing later picks it up" is judged inside lines 1-927 only.

### a. OBJECTS

- A1. `P(z)`/`p_n#`: "primorial over odd primes <= z = p_n; `m` the modulus sifted" (L17).
- A2. Ordinary Jacobsthal `j(n)`: "largest gap between consecutive integers coprime to n - one killed class per prime" (L17-19).
- A3. Paired Jacobsthal `j_2(n)`: "largest gap between consecutive n with BOTH n and n+E coprime to the modulus, maximised over even E - TWO killed classes per odd prime; `h_2(p_n#) = j_2(p_n#)`" (L19-21).
- A4. `F_d(y)`: "our per-difference family - maximal gap of the two-residue sieve by gears q <= y at fixed even d = 2e, halved (slot) coordinates; `h_2 = 2 max_e F_e`; `F(2,y)` the fixed-twin member" (L22-24).
- A5. Delta profile `delta_q(e) = min(e mod q, q - e mod q)`; delta reduction "collapses e to `delta = e*3^{-1} mod Q`, `Q = prod_{5<=q<=y} q`" (L25-26).
- A6. "MACHINE M_y = sieve by all odd primes <= y; SLOT k <-> pair (6k-1, 6k+1); SURVIVOR, TOOTH, OPENING, WORD, LETTER, PADDED/LITERAL LINK = covering-word vocabulary of the twin route" (L26-29).
- A7. `omega(p)` "classes removed mod p (2 for p not dividing d, 1 for p | d, 1 at p = 2)"; `V(z) = prod(1 - omega(p)/p)`; sifting dimension `kappa` "(= 2 here)"; `beta_kappa` "the sifting limit" (L29-31).
- A8. `n_g(M)` "population of gap g between consecutive twin-slot survivors"; `c_q(g)` "its per-gear transfer diagonal"; `N_k(...)` "closed-form CRT products"; `W_j(g)` "depth-j window count" (L31-33).
- A9. Brun sums `E_K = sum_{j<=K} e_j(omega(p))`, `R_K = sum_{j>K} e_j(omega(p)/p)` (L72-74).
- A10. Pre-sieving factor `N_pre = prod_{p<p_0}(p - omega(p))` (L129-130).
- A11. Nested truncation: "nu(d restricted to primes above z^{alpha_j}) <= H_j, nested, H_j = 2h_j+1 lower / 2h_j+2 upper" (L191-192); per-band product truncation "{d : nu(d_j) <= K_j for all j}" (L189).
- A12. Restatement object: "`j_2(P(z)) - 1 = the longest [1, L] such that for some even E, every z-ROUGH n has n+E divisible by some p <= z.`" (L205-206); killed residues "{-a, -a-2e} with a and e independently free" (L209-210).
- A13. (P1) construction: "GREEDY PHASE (each odd p <= z^{1-eps} kills the largest nonzero class of the surviving rough numbers ...) + MATCHING PHASE (one unused prime per survivor) + CRT for E" (L217-219).
- A14. Parameter-free extreme-value model "~2.56 z (log z)^2" (L241-242).
- A15. `research/j2_referee.py` "STANDING ARTEFACT. Recomputes every recomputable numerical claim of Unit 1 by INDEPENDENT code" (L351-352).
- A16. `G(delta)` "the maximal cyclic gap of {k : k != 0, -delta mod q}" (L434-435); "HELD-OUT-TOP-GEAR PREFILTER" (L436-438).
- A17. Winner sets in delta space (L427); winning delta profiles such as "(1,1,1,3)" (L457-460).
- A18. Slack `B - h_2`, margin, and `r = Delta(maxF)/q'` (L468, L475).
- A19. Cap law object: "`best extension = F_old + best adjacent 2-gap sum`" (L491); "`deficit = increment - (record's best adjacent 2-gap sum)`" (L500-501).
- A20. Boundary set `H_g` = "{0, 2, 6g, 6g+2}" and constellation "(2, 6g-2, 2)" (L546-547).
- A21. Paired Holt recursion: "n_g(M+q') = sum_w coef(w) n_w(M) with POSITION-FREE coef(w) = #{r in Z_q' : flanks alive, interiors in T}" (L569-570); word census `n_w` (L574); eigenvectors "v^(k)_j = (-1)^(k-j) C(k-1, j-1)" (L579).
- A22. Bonferroni sums: "S_k = sum over 0 < t_1 < ... < t_k < g of N_{k+2}(0,t_1,...,t_k,g)" (L581-582); the pinch "`N2(g) - sum_t N3(0,t,g) <= n_g <= N2(g)`" (L585).
- A23. `y_0(g)` "the least y at which the lower bound is positive" (L592).
- A24. Exposed set `E_d` mod 105 and the universal cap table (L618-628).
- A25. The tolerance route as a schema with parts (A), (B), (C), (D), (E); `FS_max(w)` (L632-639).
- A26. Per-difference sifting dimension "`kappa_d = 2 - (1/log y) sum_{p | d, p <= y} log p / p`" (L682).
- A27. Publication units 1, 2, 3 (L832, L850, L858).

### b. EXACT LAWS (with stated status)

Upper ladder:
- B1. Theorem 1 (r21): "`j_2(p_n#) <= 2*3^(n-1)/V_n + 1`"; "`j_2(p_n#) < 3^(n+1)(log p_n)^2` for n >= 3 (n = 2: exact 37)" (L61-63). Proved; "verified with exact V_n through n = 4203, worst ratio 0.8627 at n = 3" (L67-68).
- B2. Theorem 3 / 3E: "for every ODD K with R_K < V_n, `j_2(p_n#) <= E_K/(V_n - R_K) + 1`" (L72); "j_2(p_n#) < p_n^{9.30 log log p_n} for every n >= 3, with the ASYMPTOTIC constant identified EXACTLY as C_infinity = 2 lambda_* = 7.182242..." (L82-84). Proved; "Checked against brute-force survivor counts on 1800 real paired windows (n = 3..6, odd K = 1..n+1), tightest ratio 0.54" (L78-80).
- B3. "the rule \"least odd K with R_K <= V_n/2\" picks the SAME K as r22's numerical optimisation at every n, ratio 1.000x" (L92-93). Measured.
- B4. Theorem 2E (r23): "j_2(p_n#) <= 1.0963e10 * p_n^19 * (log p_n)^10 + 1, p_n >= 285, every constant stated, NO ineffective threshold"; "j_2(p_n#) << p_n^s for every real s > 18.308" (L99-101). Proved from cited "Friedlander-Iwaniec, Opera de Cribro, Theorem 7.7" (L104-105) and "Dudek & Dunn ... Lemma 2.1" (L110-111).
- B5. "K = 3 is exact and BEST POSSIBLE (grid search over all (w,z), w,z < 2e5, returns exactly 3.000000 ...)"; "the bracket only turns positive at s* = 18.30802" (L117-120). Re-derived numerically.
- B6. 2E' (p_0 = 5): "j_2(p_n#) <= 3.5301e9 p_n^17 (log p_n)^10 + 1, p_n >= 285"; 2E'' (p_0 = 13): "j_2(p_n#) <= 7.2671e11 p_n^15 (log p_n)^10 + 1, p_n >= 285" (L133-137). Proved (r24).
- B7. "**EXPONENT 15 IS THE SMALLEST INTEGER FI 7.7 CAN EVER GIVE at kappa = 2**, and p_0 = 13 attains it" (L139-140). Computed (s* -> 14.169 > 14).
- B8. "**Rung 2 by citation: `j_2(p_n#) <<_eps p_n^{beta_2+eps}`, beta_2 = 4.266**" (L145). By citation, not explicit (L158-159).
- B9. "|r_d| <= 3^{nu(d)}, so sum_{d<D}|r_d| << D log^2 D and D = m^{1-o(1)} - the exponent is EXACTLY the sifting limit" (L162-163). Stated.
- B10. "**THE LOWER-BOUND CONSTANT B IS ZERO WHENEVER kappa >= 1/2**" (L180). Read off ODC Thms 11.12/11.13 (cited).
- B11. Nested truncation validity: "168,400 (depth pattern, bad-count) configurations over 1, 2, 3 partition points, ZERO violations of Lambda^- <= [survives] <= Lambda^+, against 36 failures for the per-band form" (L193-195). Tested, 0 exceptions; main term "is the open piece" (L188).
- B12. "V(z) >= 0.3905/(log z)^2" (L127); the earlier 0.3908 "DOES NOT FOLLOW from the stated ingredients" (L772); "exact V_n log^2 p_n >= 0.4048 over 285 <= p_n <= 2731" (L775). Proved with the safe constant.

Lower ladder:
- B13. Restatement 3a: "proved; brute-forced exact against ZM at z = 3..13" (L204-206).
- B14. Theorem (P1): "h_2(P(z)) >= (1/(2 e^{-gamma} C_2) + o(1)) z log z = (1.349 + o(1)) z log z." (L215). Proved (r24); "Certificates built and re-verified BY INDEPENDENT SIEVE (disjoint code path) at z = 13..10^5; at every z with known h_2, L <= h_2" (L221-222).
- B15. Lower transfer (r21): "b - a = p_n# collapses paired to ordinary (survivor sets equal, verified exactly n = 3,4,5), so j_2(p#) >= j(p#)" (L226-227).
- B16. Growth measurements: "L/(z log^2 z) settles near 0.7 over z = 10^3..10^5 (spread < 1.25x) while L/(z log z) climbs 4.7 -> 8.5" (L223-224); "paired-minus-ordinary local exponent gap, is 0.33-0.75 on every range tested" (L244); "measured local exponent 1.75-1.95" (L234). Measured.

Verification record:
- B17. ODC thresholds table: Thm 6.9 s > 28.986 / 18.926; Cor 6.10 s > 37.360 / 26.294; Thm 7.7 s > 18.308 / 14.532 (L286-289). Re-derived.
- B18. "**lambda* = 0.2533219, u = 7.971954833**, asserted in research/j2_presieve.py P4" (L302-303). Re-derived from printed conditions.
- B19. "optimal a = 1/4, threshold d = -7/72, constant EXACTLY 19/36" (L315). Re-derived in exact rationals.

Kernel-checked (proofs/Polignac.lean unless noted; "ledger green, zero sorry", L382-383):
- B20. `slot_cap_gap` "(an odd prime blocking both members of a gap-2d slot => q | d)" (L384). Kernel.
- B21. `gapPairs_infinite_iff_survivor_in_window (d)` "THE PER-GAP IFF: Polignac for 2d <=> \"every scale has a window (y, y^2] containing a gap-2d survivor of the gears <= y\", both directions, every d" (L387-389). Kernel.
- B22. `goldbach_of_survivor` + `survivor_of_goldbach_rep` (L390). Kernel.
- B23. `own_slot_pin_gap_two` "(UNIQUENESS: an odd prime pair (q, q+g) split-killing the slot holding q itself forces g = 2 ...)" (L391-392); `twin_pin`, `twin_pin_self_block` (L392-394). Kernel.
- B24. `card_class_Ico`, `twoSided_class`, `three_gear_master` "(END-TO-END 26-term subtraction-free identity ...)" (L394-397). Kernel.
- B25. `endpoint_run_mod_three` "(THE ENDPOINT LAW: both flanks unblocked by gear 3 => F(2,y) = 0 mod 3 ...; all thirteen known exact values 33..309 comply)" (L398-400). Kernel.
- B26. Left-taut equivalence "(paper proof; every gear drops offsets q-2, q-1; exhaustive y <= 17)" (L400-401). Paper proof + exhaustive check.
- B27. "MOD-3 DICHOTOMY FOR F_d - the complete sharp iff `3 | F_d(y) for every gear set <=> d != 0 mod 6`, verified 15/15 gap classes first" (L401-402). Kernel.
- B28. N1 "universal Polignac cap <= 12 | DONE - standalone finite theorem, kernel-checked" (L43); N2 "gear-3 non-adjacency, d = 0 mod 6 | DONE - one-line unconditional proof" (L44).

Computed values and structure:
- B29. h_2 table: h_2 = 2, 6, 18, 30, 66, 150, 192, 258, 366 at y = 2, 3, 5, 7, 11, 13, 17, 19, 23; Conjecture 6 "FAILS BY EQUALITY" at y = 2, 3 and holds from 5 with margins 10.0%, 28.6%, 40.0%, 3.8%, 29.4%, 24.6% (L410-419). "an exact independent REPLICATION, not a first computation" (L421).
- B30. "**h_2(19) = 258** by exhaustive family scan in delta space"; "**h_2(23) = 366** EXHAUSTIVELY (... the prefilter keeps 128 of 37,182,145 deltas ...)"; "**h_2(29) = 450** given an independent explicit LOWER-BOUND WITNESS" (L422-426).
- B31. Winner-set ladder "**8, 16, 64, 64, 128** at y = 11,13,17,19,23" (L427-428). Exhaustive.
- B32. Delta reduction: "for 3 not dividing e, F_e(y) depends on e ONLY through delta = e*3^{-1} mod Q and equals 3*G(delta)" (L433-434). "Validated against brute force in delta space at y = 13 and 17" (L438-439).
- B33. ZM cross-check: patterns = nseq "EXACT at all five" (L447-454).
- B34. Delta-profile law: "(1,1,1,3) at gears <= 11 (8 winners, F = 33), (1,1,1,3,6) at <= 13 (16 of 7507, all F = 75; recall and precision 100%), (1,1,2,4,6,8) and (1,1,2,3,4,3) at <= 17 (64 winners, precision 100%, recall 50/50)" (L457-460). Measured.
- B35. Fixed-twin ladder "F(2,37) = 264, F(2,41) = 273, F(2,43) = 309, F(2,53) >= 426" (L463).
- B36. Why 13, four events: quantisation "The minimum is attained at p = 5 and p = 13 ONLY, through 73" (L468-470); step law "margin falls at ALL 6 twin steps (>= 13), rises at ALL 5 gap-6 steps, gap-4 mixed (3 up, 2 down)" (L471-472); unique jump "r = ... 3.231 at 11->13 is the unique value > 2.6 in all 18 steps" (L475-476); last clean-extension step (L477-481). Measured on ZM's 18 steps.
- B37. Cap law "(proved under stated non-collision conditions)": "AT MOST TWO adjacent gaps ever fuse" (L486-491).
- B38. "THE EXACT 9 (13->17)": "the exhaustive extension value set over 272 lifts is exactly {81, 84, 87}"; "**THE 9 = 96 - (6+75+6)**" (L494-497). Exhaustive.
- B39. Deficit ladder "**9, 18, 36, 0** at 13->17, 17->19, 19->23, 23->29"; identity "survives intact, 2-gap sums 12, 15, 18, 42" (L499-501). Measured over complete winner sets.
- B40. 23->29: "over the complete 128 winners x 29 lifts EVERY one reaches G = 75, each at exactly the same four lift residues r in {3, 12, 17, 26} mod 29 = {+-3, +-12} - 512 pairs, no other r works" (L506-508). Exhaustive; witness certified (L502-506).
- B41. Twin percentile: "twin F = 33 = **13.3rd percentile** (rank 385 of 2880)" at gears <= 13; "**21.3rd percentile**" at <= 17; "F_max/lambda ranges 2.88 (gcd = 5005) to 7.52 (gcd = 3) over the 31 gcd classes"; "twin attains the max only at y = 7" over 12 machines (L519-529). Measured.
- B42. Holt correspondence checks: "(A) twin-slot survivors ARE exactly the left endpoints of the gaps of 2 in the rough cycle (sets equal, 1,485 at P = 30,030 and 22,275 at P = 510,510); (B) N2(g) = prod_q c_q(g) equals to the unit Holt's right-hand side at every g <= 6 and both machines; (C) ... machine 17, g = 5: n_g = 4,230 vs Holt's n_{s,J} = 0" (L557-561). Checked.
- B43. Paired Holt recursion "EXACT for every gap value at 4 rungs" (L570-571); word-level transfer "exact for all 6714 words (sum <= 24) at 5005 -> 85085 and 10489 at 85085 -> 1616615" (L574-575); transfer "generically diag(q-2j-2) + superdiag(2j) (sporadic share 6.9% at +17 ...)" with q-independent Pascal eigenvectors (L577-580). Measured/exact rationals.
- B44. Bonferroni series: "EXACTLY `n_g = sum_{k>=0} (-1)^k S_k`"; "S_k = sum_j C(j-1,k) W_j(g)"; "Verified by full sieve at machines 13/17/19" (L583-588). Proved + verified.
- B45. "**PAIRED HARDY-LITTLEWOOD CONJECTURE B HOLDS PROVABLY INSIDE THE SIEVE**: fixed-gap population ratios converge AT RATE 1/log^2 y ...; n_5/n_4 -> 3.150, pinched to [3.06, 3.22] at y = 10^6" (L588-591). Stated as proved.
- B46. Effective Polignac in the paired sieve: table of y_0(g) at orders 1 and 3; "**y_0(g) = exp(Theta(sqrt g)), NOT polynomial in g**" with "log y_0(g)/sqrt(g) in [1.305, 1.531] at order 1 and about 1.08 at order 3" (L591-601). Stated; table computed.
- B47. Universal cap table by gcd(e,105): max caps 6, 6, 6, 6, 6, 6, 10, 12 with spectra (L618-626); "48-class mod-105 invariance, zero mismatches, q' <= 1200" (L616); "**12 IS THE ABSOLUTE CEILING OVER ALL POLIGNAC GAPS** (N1)" (L630).
- B48. Route-transfer audit: (A) "48 classes, zero mismatches"; (C) "8/8 zero violations"; (E) "forbidden for 68-82% of probes across d = 2,4,6,12" (L633-637); budget "all 35 (d, step) pairs pass at alpha = 2.5 and 3" (L640-641). Measured.
- B49. "F(M+q') = max(F2(M), tiers) and the firing law rest only on gcd(P_M, q') = 1 and contain no d - transfer verbatim, 13/13 configurations"; "F(M+q') = max legal-run span from the OLD machine alone (14/14 exact ...)" (L649-654). Measured, 0 exceptions.
- B50. Corridor law d-analogue: impossible "for d = 2 in 34/74 probes ..., d = 4: 40/74, d = 6 and 12: 74/74, d = 30: 72/72; for 3 | e it is a THEOREM (N2), unconditional" (L659-662).
- B51. `kappa_d` formula and "F_d(y) <<_eps y^{beta(kappa_d)+eps}" (L682-683). Stated.
- B52. "Conjecture 6 FAILS BY EQUALITY at n = 2 (and at n = 1: h_2(2) = 2 = 2^2-2), which means **ZM's \"n >= 3\" hypothesis is SHARP**" (L764-765).
- B53. "Maximiser persistence is NOT monotone in y - it fails at 17, 19, 23 and returns at 29." (L792-793). Measured.

### c. UNEXPLAINED REGULARITIES

- C1. Winner-set sizes "8, 16, 64, 64, 128" (L427-428). Exhaustive; no mechanism given for the sizes.
- C2. "Every winning profile begins delta_3 = delta_5 = 1." (L460). No mechanism given; "\"Maximally spread at the top\" fits some maximisers, not all - description, not law" (L460-461).
- C3. Slack minimum "attained at p = 5 and p = 13 ONLY, through 73" (L469-470).
- C4. Step law: "margin falls at ALL 6 twin steps (>= 13), rises at ALL 5 gap-6 steps"; "absolute slack falls ONLY at twin steps" (L471-473). A heuristic crossover is given (L473-474); "gap-4 mixed (3 up, 2 down)" is not accounted for.
- C5. "r ... = 3.231 at 11->13 is the unique value > 2.6 in all 18 steps (runner-up 2.553 at ->47)" (L475-476). No mechanism given for the outlier.
- C6. "all 16 13-winners have the SAME local context (..6,3,6,[75],6,3,6..)" (L494). No mechanism given.
- C7. Clean extension: "Winners extend winners at 7->11 and 11->13 ..., and NEVER again" (L477-478), then full persistence returns at 23->29 (L502-508); "it fails at 17, 19, 23 and returns at 29" (L792-793). The document lists "WHY clean extension dies at 17 as a profile-collision mechanism" as still live (L898).
- C8. 2-gap sums beside the record "12, 15, 18, 42" (L501, L789): "the 2-gap sum beside a record is an arithmetic accident of that neighbourhood" (L515).
- C9. "the 19-winners are NOT lifts of the 17-winners" (L428). No mechanism given.
- C10. Greedy construction: "L/(z log^2 z) settles near 0.7 over z = 10^3..10^5 ... the CONSTRUCTION already tracks the one-extra-log law; only the PROOF loses it" (L223-225).
- C11. "K* = 3,5,7,9,11,13 over p_n = 5..27449" (L76) and the explicit rule matching the optimiser "at every n, ratio 1.000x" (L92-93).
- C12. "twin attains the max only at y = 7; extreme runs 1.34x-2.27x twin" over 12 machines; "**density does NOT determine the extreme.**" (L525-528). No mechanism given for what does.
- C13. "the 0.746 share at 37 is twins' own 2.432 q' outlier jump, relaxing immediately" (L528-529).
- C14. "sporadic share 6.9% at +17" in the aggregated transfer (L577-578). Carried exactly by the word-level transfer; no description of the sporadic part.
- C15. "log y_0(g)/sqrt(g) in [1.305, 1.531] at order 1 and about 1.08 at order 3"; "the square root is not a union-bound artefact" (L600-602). No mechanism given for the square root.
- C16. "the spectrum depends only on gcd(e,105)" with "48-class mod-105 invariance, zero mismatches, q' <= 1200" (L615-616).
- C17. Word-list sizes "{1,2,3,5,8} for 3 not dividing e, {11,12,20,21,23} for gcd = 3, {43..56} for gcd = 15" (L634-635). No comment on the values.
- C18. "all 35 (d, step) pairs pass at alpha = 2.5 and 3, twins' own measured 2.432 at 31->37 the one near-budget corpus value" (L640-642).
- C19. "the known argmax jumps are non-decreasing (3.23, 3.95, 4.43)" (L646-647). Three points; no mechanism given.
- C20. Corridor d-analogue outside the theorem case: "impossible for d = 2 in 34/74 probes ..., d = 4: 40/74" (L660-661). No rule for which probes.
- C21. "h_2/(z^2-z) falls 0.962 -> 0.499, h_2/(z log^2 z) rises 1.754 -> 1.951"; "measured/model 0.78-0.92 (ordinary j: 0.34-0.47 of ITS model ...)" (L240-243).
- C22. "The 13 dip is \"one quantum above equality\": omega_2(6) = 24 = cap 25 - 1." (L470).
- C23. The extension multiset "{81:208, 84:32, 87:32}" over 272 lifts (L358). Counts given; no mechanism for the split.
- C24. "the Pascal eigenvectors" are "q-INDEPENDENT ..., IDENTICAL to Holt's one-residue system" (L579-580). The doubled level spacing is "DERIVED not observed" (L553); the identity of the eigenvectors is reported from exact rationals at q in {17,19,101,997}.

### d. OWNER'S WORDS

Attributed to the human owner: none in lines 1-927. The document names three other sources of direction:

- D1. Coordinator: "Rounds 3-14 were twin-route support by coordinator steering; back on this lane's own mandate from round 15." (L12-13). Outcome: results of rounds 10-15 are in 5g (L614-664); the round-1 ranking "was superseded by the round-15 re-ranking" (L52-53).
- D2. Manager: "**\"Ziller-Morack compute no h_2 values\" - FALSE** (manager correction, 2026-08-23)." (L695). Outcome: "our five values are an exact independent REPLICATION, not a first computation; their h_2(19) = 258 < 342 SETTLED our open y = 19 question ...; the 3.8% dip at 13 remains the UNIQUE extreme through p_n = 73 in their full table" (L698-702).
- D3. A collaborator's lead: "corrected in the same round after a collaborator's lead was verified against actual text" (L798-799); "Every figure reproduces an external collaborator's to three decimals from own code." (L293); the 7.972 lead "is confirmed independently of whoever first reported it" (L303-304). Outcome: Theorem 2E / 2E' / 2E'' (L95-137); "**the 7.972 lead is REAL, DERIVED NOT PRINTED, and the exponent-8 route is an EXPLICITNESS problem.**" (L297-298), still open (L882-887).

The lane's own predictions recorded in this range (not the owner's): "the r17 \"~250\" prediction right" (L700); "PREDICTED Conjecture 6 breach at y = 17 ... REFUTED same round" (L704-705); "THE PRE-REGISTERED DEFICIT PREDICTION 21 AT 23->29 WAS WRONG: measured ZERO" (L788); "pre-registered check 1, PASSED" (L451-452); "PRE-REGISTERED GUESS that monotone depths h_j are needed for validity - REFUTED" (L803).

### e. CLOSINGS

The document's own definition applies to several items: "\"not reachable\" = not reachable with currently published methods - an imported corpus limit, distinct from any event in the machine itself" (L10-12).

- E1. C1 Legendre / Oppermann / Brocard bands. "STRUCK. Horizon theorem, one line: gears < y decide the window exactly, so the machinery is about divisibility inside a window and has no prime-side localisation; bands need exactly that (exponent 0.5 vs published 0.525, Alweiss-Luo)." (L49); "C1 band statements: STRUCK after twelve rounds moved nothing." (L722). Class (iii): a one-line argument plus an outside published exponent; no refuting instance.
- E2. C2 Polignac at fixed even gap. "CONJECTURE UNMOVED (parity barrier)." (L45). Class (iii).
- E3. C8 constant-2 fragile law. "ASYMPTOTIC remains Hardy-Littlewood-class, unreachable." (L47). Class (iii).
- E4. C5 quadruplets / k-tuples. "STRUCK as publishable (re-derives classical admissibility)" (L48). Class (iii).
- E5. C9 onset bound. "already in-corpus (Brun-Titchmarsh class)" (L50). Class (iii).
- E6. Exponent 2 for j_2 (ZM Conjecture 6 by sieve). "**WHAT ACTUALLY BLOCKS IT IS PARITY** ... a dimension-2 lower-bound sieve at that level would manufacture two simultaneous primes - what Selberg's parity example forbids" (L171-174); "the beta-sieve's lower bound is IDENTICALLY ZERO ... the natural tool cannot reach the natural target" (L181-183). Class (iii).
- E7. Explicit constants at exponent 4.266. "**THE EXPLICITNESS BOUNDARY**, stated so nobody re-attempts it ... **There is no explicit-constant sieve AT its sifting limit for any kappa > 1.**" (L153-157). Class (iii) (outside literature state).
- E8. More pre-sieving below exponent 15. "s* -> 14.169 > 14, so **EXPONENT 15 IS THE SMALLEST INTEGER FI 7.7 CAN EVER GIVE** ... The route below 15 is the explicitness question of 7c, not more pre-sieving." (L139-143). Class (ii): computed in the repo.
- E9. Per-band product truncation. "NOT a valid lower-bound sieve - 36 explicit counterexamples" (L189-190). Class (i) (count given; the instances are not quoted in this range).
- E10. ODC (7.122) and Corollary 7.8. "SAME-PAGE DEAD ENDS, closed with numbers: **(7.122)** is a LOOSE sufficient condition - ... = **21.6** at our k = 3.0986, weaker than the exact s* = 18.308; **Corollary 7.8** is asymptotic-in-k and buys nothing at k ~ 3.1" (L278-281). Closed on computed numbers.
- E11. "Nathanson Ch. 6 is a DEAD END (no general-dimension sieve at all)" (L338-339); "DO NOT use Yamada arXiv:1511.03409 Theorem 3.1 as an alternative explicit sieve (unproved as stated)" (L348-349). Class (iii).
- E12. n > 3 gear assembly. "the 3-gear assembly line is CLOSED, n > 3 mechanical and deferred" (L397). Closed by the word "mechanical"; no instance. Class (v)/label.
- E13. "WHY 13 IS EXTREMAL - CLOSED as four exact events (r20)." (L467). Closed as explained by four measured events.
- E14. "\"Maximally spread at the top\" fits some maximisers, not all - description, not law." (L460-461). No instance quoted. Class (v) as written.
- E15. Cap law as a law beyond 23->29. "HONEST LIMIT: one more rung, not a law - the 2-gap sum beside a record is an arithmetic accident of that neighbourhood, and the 29-winner set would be a 1.08e9-delta scan, out of reach for this prefilter" (L514-517). Closed by a phrase ("arithmetic accident") plus cost; no refuting instance.
- E16. "\"the method handles the twin case; the general case is similar\" is MEASURABLY FALSE" (L533-534). Class (i): percentiles 13.3 and 21.3, extreme 1.34x-2.27x twin (L521-528).
- E17. Novelty of the local-factor identity, the depth-sum identity, "doubled level spacing". "are Holt arXiv:2502.20470 (5f). Proofs and values unaffected; novelty labels are not." (L735-736). Class (iii) (a novelty closing by outside name).
- E18. Novelty of the delta reduction and prefilter. "NOT a contribution: the reduction is essentially ZM Proposition 1.5(2)" (L730-731); "struck entirely (6.11)" (L864-865). Class (iii).
- E19. The pinch as a source for the j_2 lower ladder. "**NEGATIVE, PRICED SO NOBODY RE-DERIVES IT**: every gap <= G(y) occurring gives F(2,y) >= 3 G(y) ~ c (log y)^2 - 60, 90, 180, 240 at y = 10^3..10^6 against a truth of order y^2; the pinch contributes NOTHING to the j_2 lower ladder" (L603-606). Closed on a growth comparison with numbers quoted.
- E20. Full-period population statements as a route to primes. "the pinch is a FULL-PERIOD statement while primality lives in the window (y, y^2], a share y^2/P_y = exp(-(1+o(1)) y) of the period - 2.2e-4 at y = 19, 1.1e-9 at y = 37, 2.6e-34 at y = 101. No full-period population statement, however exact, localises into a share that thin." (L607-610). Class (iv): closed as a count (a share of the period).
- E21. A uniform alpha <= 3 budget over the full family. "fixed differences exist with single-step increments 3.231 q' (e = 344, 11->13), 3.947 q' (e = 1,532,627, 17->19, verified 54 -> 129 by direct construction), 4.435 q' (e = 107,207,699, 19->23, verified 81 -> 183): NO uniform alpha <= 3 budget holds over the full family" (L643-645). Class (i).
- E22. Section 6 item 2: "PREDICTED Conjecture 6 breach at y = 17 ...: REFUTED same round - h_2(17) = 192, 29.4% margin" (L704-705). Class (i).
- E23. Item 3: gcd(e,105) = 15 and 105 "\"exactly where a budget could fail\": REFUTED by the r14 computation - those classes have the SMALLEST increments (0.632, 0.483 vs 1.235 twins)" (L707-709). Class (i).
- E24. Item 4: "\"Tooth alternation FAILS for 3 | e\" (r13-era): WRONG LAW TESTED - under the corrected merge law a same-tooth adjacency is a legal PADDED link, not a violation." (L711-712). An earlier closing reversed.
- E25. Item 5: "\"No padded gap at all for d = 2\" vs mechanic's census of thousands: BOTH TRUE - measured below the padding onset (F < 3q') vs machine 31 above it." (L714-715).
- E26. Items 6, 7: own bugs - "73/73 \"mismatches\" from comparing letter VALUES where the claim is about RESIDUES" (L718-719); "Wrap-around artefacts (twice)" (L720-721).
- E27. Item 9: "Mirror-canonical o5 pruning: UNSOUND with left-tautness (maps left-taut to right-taut coverings); removed, nothing lost." (L723-724). Reason given.
- E28. Item 10: "\"The y = 19 exhaustive scan is out of reach (2,424,922 differences)\" (r17): superseded by the r22 delta reduction + prefilter - minutes" (L725-726). A cost closing reversed.
- E29. Item 13: "\"a paired Iwaniec bound is PARITY-CRITICAL; the Iwaniec-analogue is the open wall\": WRONG SLOT, self-caught in r22" (L740-741). A label closing reversed.
- E30. Item 14: "**THE ROUND-22 \"2 kappa IMPOSSIBILITY\" PARAGRAPH IS RETRACTED (r23).** \"NO SIEVE ATTAINS 2 kappa FOR ANY kappa > 1\" was written as an impossibility theorem. IT IS AN OPEN PROBLEM ..., and FALSE as a blanket statement" (L744-748). A label closing retracted; "What survives is the PARITY form (2e)." (L751).
- E31. Item 15: the y = 3 row "h_2 = 0" was "a code artefact"; "The truth is **h_2 = 6 = p^2 - p exactly**" (L759-763). Class (i).
- E32. Item 20: "THE ROUND-20 CAP GUESS (best extension = g_L + F + g_R only) was WRONG; ... one-sided two-gap chains beat both-flank fusion from 19 on." (L781-782). Class (i).
- E33. Item 21: "**THE DEFICIT DOUBLING (9, 18, 36) IS REFUTED** - by arithmetic, before any computation ... A288815's increments 21, 33, 54, 42, 60, 69 show the 23->29 increment COLLAPSING to 42 < 72" (L783-786). Class (i).
- E34. Item 22: "THE PRE-REGISTERED DEFICIT PREDICTION 21 AT 23->29 WAS WRONG: measured ZERO (certified, 5d)." (L788). Class (i).
- E35. Item 23: "\"from 17 on the argmax trajectory is forced to abandon its ancestors; a record window is self-limiting; each new gear's winner is a fresh deep resonance\": REFUTED at 23->29 by explicit certificate." (L790-792). Class (i). "The mechanism (cap law) was right; the extrapolation from three points was not." (L793-794).
- E36. Item 24: "\"RUNG 2 CANNOT BE MADE EXPLICIT\" (first pass) - WRONG; ... The mistake was looking for a FUNDAMENTAL LEMMA; the tool is an explicit Selberg sieve" (L798-800). A literature-absence closing reversed.
- E37. Item 25: "\"A VALID NESTED TRUNCATION IS THE MISSING CONSTRUCT\" - WRONG; validity is settled (2f)." (L801).
- E38. Item 26: "PRE-REGISTERED GUESS that monotone depths h_j are needed for validity - REFUTED ...: 0 violations over all 271 non-monotone patterns." (L803-804). Class (i).
- E39. Item 28: "**\"THE TRUTH IS h_2 ~ (p^2 - p)/2\" IS RETRACTED.** Unsupported by its own data" (L810). Retraction on the lane's own measurements (L810-814).
- E40. Item 29: "**THE COVERING-CAPACITY ARGUMENT IS RETRACTED.** ... WRONG - **capacity is not scale-free**: the ordinary covering reaches the same capacities at z ~ 4e3..6e6 with its answer still z^{1+o(1)}." (L815-820). A counting argument refuted by instance; class (i).
- E41. Item 30: two overstatements "CAUGHT BY THEIR OWN ASSERTION GATES IN-ROUND": "h_2/(z^2-z) decreases MONOTONICALLY from z = 13 - false (8 of 15 steps down; it DRIFTS)"; "h_2/j \"tracks W/V within 1.3x\" - false (1.33x..2.51x ...)" (L823-827). Class (i).
- E42. r23's named open problem "h_2 >> p^{1+delta}": "asked for something probably false" (L253); "PROBABLY FALSE; replaced by (P2)/(P3)" (L821). Closed on the model of 3c, not on an instance.
- E43. Unit 2: "A SHORT NOTE, not a paper (downgraded r22 by 6.12 ...)" (L850). Class (iii) (prior art).
- E44. "one unreviewed Zenodo preprint (Ojaroudi 2026, claimed unconditional twin prime theorem) assessed as claim class far beyond method" (L673-675). Class (iii).
- E45. "everything on the twin route (other lanes), and the kernel work on our identities" - "NOT OURS TO PUBLISH" (L868-869). A lane-boundary closing.
- E46. Item 1 (premise): "\"Ziller-Morack compute no h_2 values\" - FALSE" (L695). Refuted by an outside document (ZM's companion note), per the manager correction.

### f. LOOSE ENDS (within lines 1-927)

- F1. "(P2)/(P3) open." (L40); (P2) "`h_2 >> z (log z)^2/(loglog z)^{O(1)}` via Rankin/FGKMT LAYERING" and (P3) "the paired-Iwaniec UPPER question `h_2 = O(z (log z)^A)`" (L251-254); 7c.3 (L888-890).
- F2. Nested truncation main term: "REMAINING GAP, exactly one object: an explicit MAIN-TERM estimate for the nested truncation ...; own level/error accounting says exponent ~9 is reachable" (L196-200); "**make THIS 1971 theorem explicit.**" (L306); 7c.2 "Named, priced, next-round sized." (L887).
- F3. "FALSIFICATION TARGET, decidable and named: **one exact h_2 beyond p_n = 73**" (L246-248); 7c.4 "**h_2 at p_n = 151..251** - the decisive computation for the growth law ... A compute decision, not this lane's alone" (L891-893).
- F4. "**BLIGHT'S THESIS** ... may hold an EXPLICIT Lambda^2 Lambda^- variant - NOT OBTAINED. Cheapest route below exponent 15." (L880-881).
- F5. "the printed Selberg (14.40) remains unread (in-copyright, no scan found); one page scan closes it forever" (L320-322); 7c.5 (L894).
- F6. "\"is beta_2 < 4?\" genuinely separate" (L177).
- F7. ODC Theorem 7.7 "seen through OCR, not held" (L277).
- F8. "FKMPT \"Long gaps in sieved sets\": one class per prime per the search relay - flagged RELAY-SOURCED, re-verify before citing." (L264-265).
- F9. "**(D), the flank bound** - the single open lemma of the tolerance route, same for every even d ..., now known to need per-d constants or an explicit family-argmax exclusion (5g). The twin route is not closed." (L895-897).
- F10. "WHY clean extension dies at 17 as a profile-collision mechanism" (L898).
- F11. "F(2,53) termination (>= 426, needs <= 486, prediction ~441)" (L899; L463-464).
- F12. "budget arithmetic beyond step 23->29 for every d" (L899-900).
- F13. "gcd classes 7, 21, 35 (d = 14, 42, 70) untested" (L900).
- F14. "the d = 0 mod 6 word grammar (3 letters, one short) needs its own word list before the tolerance route can be quoted there" (L900-902).
- F15. "n > 3 assembly (mechanical, deferred)" (L902; L397).
- F16. "the k-tuple F_d family (computable, nobody has)" (L902-903; L48).
- F17. "the C4 bite (singular-series factor over q | N as an exposed-set size, kernel-reachable)" (L903-904; L46).
- F18. "the 29-winner set would be a 1.08e9-delta scan, out of reach for this prefilter" (L516-517).
- F19. "a polynomial threshold needs a different argument" (L603).
- F20. Unit 1 "STILL TO DO: the sandwich paragraph must be REWRITTEN ...; plus a careful statement of the sieve dimension and remainder bound, and honest positioning of the computational half" (L842-848).
- F21. Unit 2 "TO ADD: uniform error terms; a decision on whether the effective threshold's CONSTANT can be improved." (L855-856).
- F22. Unit 3 "needs packaging, not research" (L861).
- F23. "(P4) on this model ZM Conjecture 6 is TRUE WITH ROOM" (L254-255). A model statement with no test attached other than F3.
- F24. Left-taut equivalence is "(paper proof ...; exhaustive y <= 17)" (L400-401), not listed among the kernel theorems.
- F25. The cap law holds "only under observed non-collision conditions" (L866-867); "the collision case is exactly PADDING" (L493). No treatment of the collision case in this range.
- F26. "Holt's programme lives on arXiv and primegaps.info rather than in journals, which affects where a note would go." (L677-678).
- F27. "gap-4 mixed (3 up, 2 down)" in the step law (L472). Not followed up in this range.

### g. CONSTRUCTION ARGUMENTS

- G1. Horizon: "gears < y decide the window exactly, so the machinery is about divisibility inside a window and has no prime-side localisation; bands need exactly that" (L49). Stopped there: C1 "STRUCK" (L49).
- G2. Uniformity in d: "Worst case over differences is omega = 2 at every odd prime (per-prime E/V factor 3p/(p-2) > 2p/(p-1) always), so the bound is uniform in d and p | d differences get better constants." (L64-66). Carried into Theorem 1.
- G3. Free pre-sieve: "N_pre(5) = 1 - gear 3 keeps a single class - so pre-sieving 2 and 3 is FREE" (L131). Stopped at the floor: "s* -> 14.169 > 14" (L139).
- G4. Level: "|r_d| <= 3^{nu(d)}, so sum_{d<D}|r_d| << D log^2 D and D = m^{1-o(1)} - the exponent is EXACTLY the sifting limit; no bilinear or well-factorable refinement of the level helps." (L162-164).
- G5. Parity at exponent 2: "exponent 2 is exactly the level at which a survivor in (y, y^2] IS a prime pair (horizon theorem / Reduction A), so a dimension-2 lower-bound sieve at that level would manufacture two simultaneous primes - what Selberg's parity example forbids" (L171-174). Stopped at the label "PARITY" (L171); "leave \"is beta_2 < 4?\" genuinely separate" (L176-177).
- G6. One log thinner: "Smooth numbers are covered FREE by the 0-classes, so the paired covering only has to reach a set ONE LOG THINNER than the ordinary problem's \"every integer\" - that factor, one logarithm once, is the whole structural separation between j and j_2." (L206-209); "By CRT the killed residues mod p are {-a, -a-2e} with a and e independently free, so j_2(p_n#) - 1 is exactly the longest interval coverable by TWO ARBITRARY classes per odd prime." (L209-211). Stopped: (P1) proves z log z; "the CONSTRUCTION already tracks the one-extra-log law; only the PROOF loses it" (L224-225); (P2) open (L251).
- G7. Collapse: "b - a = p_n# collapses paired to ordinary (survivor sets equal ...), so j_2(p#) >= j(p#)" (L226-227).
- G8. Transfer condition: "an odd prime blocking both members of a gap-2d slot => q | d ... every slot-cap law holds verbatim for gap 2d at gears coprime to d, and q | d gears collapse to one residue (the HL factor, mechanically)" (L384-386). Kernel.
- G9. Self-blindness: "the twin pair IS slot u = (p+1)/6 ... the machine is blind to its own pair" (L392-394); "an odd prime pair (q, q+g) split-killing the slot holding q itself forces g = 2; other gaps sit at depth ~P/(6g)" (L391-392). Kernel. No continuation in this range.
- G10. Endpoint law: "both flanks unblocked by gear 3 => F(2,y) = 0 mod 3" (L398-399); dichotomy "`3 | F_d(y) for every gear set <=> d != 0 mod 6`" (L402). Kernel.
- G11. The 3 | e branch: "for 3 | e a gap of 3G needs killed runs in BOTH sub-lattices, each a translate of the same S_delta, so its delta must already be a G >= 43 winner; checking those 64 gives best F = 44 against 129" (L429-431). Closed exhaustively at y = 19.
- G12. Delta reduction: "gear 3 pins survivors to one class mod 3; n = 3k+c turns each tooth pair into a translate of {0, -delta}" (L435-436); prefilter "a run of L killed positions forces every survivor of the smaller gears in the window into {0, -delta} mod qt, pinning delta mod qt" (L437-438). Stopped: exhaustive to y = 23; "the 29-winner set would be a 1.08e9-delta scan, out of reach for this prefilter" (L516-517).
- G13. Cap law: "a maximiser's record window is a maximal gap - NO interior openings - so lifting to gear q' it can only grow by FUSING adjacent gaps; interiors must sit in the 2-element tooth set mod q', and 3 interiors would need 3 distinct residues in a 2-set, so AT MOST TWO adjacent gaps ever fuse and the lift choice grants any single separation congruence" (L487-491). Stopped: "CAVEAT: the 3-interior impossibility needs the non-collision conditions (q' not dividing F_old or the adjacent separations) - the collision case is exactly PADDING." (L492-493); "The winner 96 is a 4-5-gap DEEP fusion on mediocre bases" (L496-497); "HONEST LIMIT: one more rung, not a law" (L514-515).
- G14. Admissible lifts at 23->29: "Those residues are precisely the two interior separations available in the fused word (openings at 0, 2, 14, 75, 77, 79: the 75-gap is 0 -> 75, killing 2 and 14, separation 12, forcing delta = -+12; or its mirror 2 -> 77, killing 4 and 65, separation 61 = 3 mod 29, forcing delta = -+3)." (L508-512). Stopped at this rung (L514).
- G15. Quantisation and step law: "The slack B - h_2 is quantised mod 6 (min admissible 6 for p = 1 mod 6, 2 for p = 5 mod 6)" (L468-469); "d(B)/B ~ 2g/p vs d(h_2)/h_2 ~ 2r/p, so the sign flips at gap ~ r (mean ~2). A dip needs r >> g." (L473-474). Stopped at "CLOSED as four exact events" (L467).
- G16. Deficit bound: "a deficit can never exceed the increment F(new) - F(old) because the best extension is at least F(old)" (L784-785). Used to refute the doubling (L783).
- G17. Holt identification: "A twin-slot survivor is EXACTLY a gap of 2 in Holt's cycle of gaps, so a pair of twin-slot survivors at lag g is an instance of his constellation (2, 6g-2, 2) with boundary points {0, 2, 6g, 6g+2}" (L545-547); "a paired gap word of length j is a constellation with 2j+2 boundary points and his dynamics carries diagonal q - (number of points), so q - 2j - 2 against his q - (j+1)" (L553-555). Stopped: "n_g counts CONSECUTIVE TWIN-SLOT SURVIVORS - no twin candidate between, ordinary rough numbers allowed ... n_g is none of his n_{s,J}" (L563-565).
- G18. Bonferroni / effective Polignac: "inclusion-exclusion over which interior offsets are open gives EXACTLY `n_g = sum_{k>=0} (-1)^k S_k`" (L582-583); "gap g occurs in M_y for EVERY y >= y_0(g), unconditionally, no scan" (L592-593). Stopped: "higher Bonferroni orders improve the CONSTANT but not the SHAPE ... a polynomial threshold needs a different argument" (L601-603).
- G19. Window share: "the pinch is a FULL-PERIOD statement while primality lives in the window (y, y^2], a share y^2/P_y = exp(-(1+o(1)) y) of the period ... No full-period population statement, however exact, localises into a share that thin." (L607-610). Stopped there: "nothing here proves anything about prime quadruplets and no prime-side consequence was found" (L611-612).
- G20. Exposed-set size: "|E_d| = prod over q in {3,5,7} of (q - r_q), r_q = 1 iff q | e (... the HL factor and the exposed-set size are the same object)" (L628-629).
- G21. Firing for general d: "g = 0 mod q' => padded link, g = +-e mod q' => literal, else illegal; alternation forced; F(M+q') = max legal-run span from the OLD machine alone" (L652-653); these "rest only on gcd(P_M, q') = 1 and contain no d" (L650). Stopped: "**(D) flank bound FS_max(w) <= F + (alpha/3)q' - span(w) contains no d-specific structure - THE SAME OPEN LEMMA for every even d.**" (L637-639), and "NO uniform alpha <= 3 budget holds over the full family" (L645).
- G22. Gear-3 non-adjacency (N2): "the padded step q' is not divisible by 3, so r, r+q', r+2q' hit all three classes mod 3 and gear 3 blocks one" (L662-663); "padding is cheaper for d = 0 mod 6 but can never repeat consecutively there" (L664). Proved for 3 | e; for d = 2 and 4 only probe counts (L660-661).
- G23. Padding units: "a padded link costs q' slot = 6q' member for twins vs 2q' member for 3 | e; factor 3 cheaper absolute for d = 0 mod 6 ...; moves padding onset from the sixth step (twins, 31->37) to the FIRST (d = 12 at 11->13)" (L654-658).
- G24. Dimension by difference: "The sieve removes omega_p(d) = 2 classes for p not dividing d and 1 for p | d, so the sifting DIMENSION is d-dependent" (L680-681). Stopped: "HONEST CAVEAT: for FIXED d and y -> infinity, kappa_d -> 2, so this is about differences that GROW with the machine" (L687-688).
- G25. Density: "Larger cap comes from a denser exposed set and denser machines have much smaller F (63, 49 vs 129 at y = 29); density wins." (L709-710).
- G26. The y = 3 row: "at gears {3}, e = 1 the survivor set mod 3 is the single class {1}, whose CYCLIC gap is 3" (L762-763).
- G27. Capacity (retracted): "the ordinary covering is COUNTING-CONSTRAINED where exact values exist and the paired one is not, hence quadratic" (L817-818). Stopped by retraction: "**capacity is not scale-free**" (L818).

---

## Completion block

Every line in the lane list was read: `docs/proof-search/formalist.md` lines 1-3949 (in 16 consecutive chunks), `docs/proof-search/harvester.md` lines 1-927 (in 5 consecutive chunks). Nothing in the list was skipped. Nothing outside the list was read (harvester.md lines 928-3150 not read; no other documents, scripts or data opened). The harvester range ends at line 927, so loose ends reported for it may be picked up in the unread remainder.

Item counts: Document 1 - a 42, b 103, c 28, d 15 (0 attributed to the human owner; 15 attributed to round briefs, the manager or the coordinator), e 40, f 37, g 37. Document 2 - a 27, b 53, c 24, d 3 (0 attributed to the human owner; 3 attributed to coordinator, manager, collaborator), e 46, f 27, g 27. Totals - a 69, b 156, c 52, d 18, e 86, f 64, g 64.

LANE 37 COMPLETE
