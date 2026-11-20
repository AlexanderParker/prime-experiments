# Lane 44 reader report

Files and line ranges in this lane (from `research/proof/review_2026-11-14/lists/lane_44.txt`):

1. `docs/proof-search/archive/formalist-full-r1-19.md` : whole file, lines 1-1368
2. `docs/proof-search/archive/formalist-full-r20-24.md` : whole file, lines 1-2189
3. `docs/proof-search/archive/harvester-full-r1-19.md` : whole file, lines 1-1381

READ STATUS: every line in the list was read, in the order listed, with the Read tool in consecutive chunks. Document 1: lines 1-1368. Document 2: lines 1-2189. Document 3: lines 1-1381. Nothing in the list was left unread. No file outside the list was opened (other than the list file itself).

Item counts (documents 1 / 2 / 3 = total): a. objects 37 / 55 / 34 = 126; b. exact laws 38 / 67 / 38 = 143; c. unexplained regularities 11 / 26 / 16 = 53; d. owner's words 3 / 3 / 4 = 10; e. closings 18 / 37 / 26 = 81; f. loose ends 18 / 19 / 21 = 58; g. construction arguments 25 / 41 / 33 = 99.

Note on subsection d across the lane: none of the three documents contains a sentence quoted from the human. The d items are reported actions, rules or "directives" whose issuer the documents either do not name or name as the coordinator; each item says which.

Note on Document 2's layout: it was written up in three stretches (lines 1-613, 614-1348, 1349-2189), each with subsections a, b, c, d, e, g, and one subsection f for the whole document at the end.

Item numbering: `D<document>.<letter><n>`. Line numbers are source line numbers in the named document.

---

## Document 1: docs/proof-search/archive/formalist-full-r1-19.md, lines 1-1368 (whole file)

Note on what the file contains: round headings present are Round 1 (L3), 2 (L76), 3 (L150), 4 (L224), 5 (L292), 6 (L362), 7 (L427), 8 (L500), 9 (L570), 10 (L640), 11 (L713), 13 (L814), 15 (L917), 16 (L1014), 17 (L1115), 18 (L1231). There is no heading for rounds 12, 14 or 19 in this file. All rounds are dated 2026-08-18 in their headings.

### a. OBJECTS

- D1.a1 (L7-8, L28-31) Horizon window. `proofs/Horizon.lean`. "gears strictly below `y` decide the open window `(y, y*y)`" - the interior form with strict bound `p < y`, "sharper than `BlockedSlots.survivor_iff_twin` which uses `q ≤ y` and the closed window `m + 2 ≤ y * y`".
- D1.a2 (L68-71) Layer novelty. "one layer's novelty in stepping the horizon from `y` to `y'` is `{y^2} ∪ {y*c : c prime, y < c, y*c < y'^2}` - i.e. a composite that first becomes visible when the horizon passes `y` has least prime factor exactly `y` (when `y` is prime)."
- D1.a3 (L109-112, L116-118) Layer hypotheses: `hthin` = "the thin-layer bound `y'^2 ≤ y^3`"; `hnext` = the gap hypothesis `∀ q, q.Prime → y < q → q < y' → False`, "phrased exactly like `BlockedSlots.survivor_step`'s gap hypothesis".
- D1.a4 (L88, L122-123) Slot cap. `¬ (q ∣ m ∧ q ∣ m + 2)` for `3 ≤ q`.
- D1.a5 (L164-171, L185-189) Root / gear partition. Root of a composite `m` = `Nat.minFac m`; gears = `(Finset.range y).filter Nat.Prime`; composites in a window are partitioned by root ("the overlap-free supply identity sum_q R(q) = 2N - P", L145).
- D1.a6 (L196-199) Window `S`: any Finset with the per-member hypothesis `∀ m ∈ S, y < m ∧ m < y * y`, "so S need not be an interval".
- D1.a7 (L236-240) Slot and census counters. "Slot `k` carries the pair `(6k−1, 6k+1)` (`lo`/`hi`). Per-slot counters `slotPrimes k`, `slotComps k` (0/1/2 ...)"; over a Finset `T` of slots: `primesIn` (= P), `compsIn` (= C), `n0`/`n1`/`n2` = card of the filter `slotComps k = 0/1/2`, N = `T.card`.
- D1.a8 (L217, L249, L271) Condition X: "no twin in the window"; formally `n0 T = 0 ↔ ∀ k ∈ T, ¬ ((lo k).Prime ∧ (hi k).Prime)`.
- D1.a9 (L304) `members (T) := T.image lo ∪ T.image hi`.
- D1.a10 (L373-374, L391-394) `R q S := (S.filter fun m => ¬ m.Prime ∧ m.minFac = q).card` - "a named handle on one gear's ledger line".
- D1.a11 (L402-403) Shadow law: "a gear's ledger line is empty below `q²`".
- D1.a12 (L449-450) `partners q S := (S.filter fun m => ¬ m.Prime ∧ m.minFac = q).image (· / q)`.
- D1.a13 (L464-465) Large-gear regime: "every member `< q³` (window form: `y² ≤ q³`, i.e. gears `q ≥ y^(2/3)`)".
- D1.a14 (L517, L536-538) `slotOf m := (m + 1) / 6`, "works for BOTH sign classes".
- D1.a15 (L513-514) Sign law: `(a * b) % 6 = 1 ↔ a % 6 = b % 6` for units mod 6.
- D1.a16 (L545-547) Slot interval `Ico 1 t` (not `range t`): "slot 0 is degenerate (members 0 and 1, and 1 < m fails)".
- D1.a17 (L570, L584-592) The (5,7) corridor and the 32-cap: classes `k % 35 = 1 ∨ k % 35 = 34` force both members composite; a prime-adjacent run of slots has length `L ≤ 32`.
- D1.a18 (L595-600) Twin product pin: for `6u = p + 1`, `slotOf (p*(p+2)) = u*(p+1) = 6*(u*u)` and `lo (u*(p+1)) = p*(p+2)`.
- D1.a19 (L653-654) `Exposed k := ¬5∣lo k ∧ ¬5∣hi k ∧ ¬7∣lo k ∧ ¬7∣hi k`; `exposedSet := {0,2,3,5,7,10,12,17,18,23,25,28,30,32,33}` (residues mod 35).
- D1.a20 (L662-663) `allowed3 g1 g2 := exposedSet.filter fun r => (r+g1)%35 ∈ exposedSet ∧ (r+g1+g2)%35 ∈ exposedSet`; a pair `(g1,g2)` is forbidden when `allowed3 = ∅`.
- D1.a21 (L717-718, L729-736) Machine 13 certificate (`proofs/Machine13.lean`): `F_k(13)` (max gap between openings) and `F2_k(13)` (max sum of two consecutive gaps), "alpha1 certificate" `3 * (c - a) <= 3 * 11 + 1 * 17`.
- D1.a22 (L739-744) Tiers A/B/C of the certificate. Tier A = forbidden chains by corridor arithmetic ("machine-free ... the piece that scales to machines whose period is beyond kernel reach"); B and C = "the class-disjointness argument plus the 4 direct checks", subsumed at y=13 by the period scan.
- D1.a23 (L751-759) CRT-tuple scan: quantify `forall a < 5, forall b < 7, forall c < 11, forall d < 13` "with the opening test `expT a b c d` and shifts taken modulo each gear separately".
- D1.a24 (L782-788) `MaxGap.lean` objects: uncovered span `M`, `F = M+1`; "a length not = 2 mod 3 can never be maximal".
- D1.a25 (L831-833, L825) Literal-cap objects: `sOf c` (closed form for `2u' mod 35` from the class `c = q' mod 210`), `wpos t s r ph i` (walk position mod 35), with `6u' = q' -+ 1`.
- D1.a26 (L842-845, L852-853) Literal chain: a run of `L` consecutive exposed walk members `member r q u ph i`; "literal chains have at most 6 members, at every gear, with NO bound on q'".
- D1.a27 (L943-947) Tier A general objects: `offsets` ("partial sums"), `carrier (steps)` ("residues carrying the chain"), `flanked F w := F :: (w ++ [F])`.
- D1.a28 (L949, L1024, L1291-1292) Padded link: "A padded link's interior gap is a positive multiple of `q'`, and it is one of `M`'s gaps".
- D1.a29 (L1048-1050) `FS` / `FS_max` (flank sum; constructor's quantity, used here without a definition): "FS_max is attained at MID-SIZE flanks, never maximal ones".
- D1.a30 (L1058-1061, L1143-1147) Harvester's halved coordinates: "position `n`, pair `(2n+1, 2n+1+2e)`; gear `q` blocks `n = 0` and `n = -e (mod q)`; a literal chain is a maximal run of consecutive frame-admissible `q'`-kills (kills that survive gear 3) all exposed to gears 5 and 7", "with gear 3 FILTERING the candidate list rather than breaking runs".
- D1.a31 (L1086-1088) Walk state space: "`(position mod 105, parity)` is a SINGLE cycle of length 210".
- D1.a32 (L1149-1153, L1160) `capOf` / the eight `cap_gcd_*` values indexed by `gcd(e,105)`.
- D1.a33 (L1177, L1227-1229) `E_e`: the exposed set in the halved frame for gap `d = 2e`; `|E_e| = prod over q in {3,5,7} of (q - r_q)`, `r_q = 1` if `q | e` else `2`.
- D1.a34 (L1241-1242) `windowSum g a j := ∑ i ∈ Finset.range j, g (a + i)`; `SpectrumBound g j Fj := ∀ a, windowSum g a j ≤ Fj` (the spectrum value `F_j`).
- D1.a35 (L1254-1256) Merged length: "a word occupying `l` consecutive gaps, together with its two flanks, spans exactly `l + 2 = k + 1` CONSECUTIVE gaps."
- D1.a36 (L1276-1283) The five-part factorisation of (D): (A) finite word list from `q' mod 210`; (B) literal span `<= 5` letters; (C) padded span: count bound + onset gate; (E) both-flanks-maximal exclusion; (D) the target the parts decompose (the table lists A, B, C, E; D is named at L1238, L1258).
- D1.a37 (L1288, L1291-1292) Onset gate: `q ∣ g`, `0 < g`, `g ≤ F` gives `q ≤ F`.

### b. EXACT LAWS

Kernel = "Build completed successfully", "zero sorry" stated in the round; axioms as listed in the round.

- D1.b1 (L17-25, L51-64) `Horizon.exists_prime_factor_lt`, `Horizon.prime_of_no_prime_factor_lt`, `Horizon.twin_of_no_prime_factor_lt`. Kernel, zero sorry, axioms `[propext, Classical.choice, Quot.sound]`.
- D1.b2 (L88-103, L127, L133-139) `Layer.slot_cap`, `Layer.minFac_lt_or_eq`, `Layer.eq_mul_prime_of_minFac_eq`, `Layer.layer_novelty`. Kernel, zero sorry. `slot_cap` on `[propext, Quot.sound]`.
- D1.b3 (L110-111) "For consecutive primes it [`y'^2 ≤ y^3`] holds from y = 3 on; the caller discharges it". Status: stated, not kernel-checked in this file ("this file never needs Bertrand").
- D1.b4 (L164-181, L203, L209-212) `Supply.minFac_mem_gears`, `Supply.card_composites_eq_sum_roots`, `Supply.card_eq_primes_add_sum_roots`, `Supply.roots_ne`. Kernel, zero sorry.
- D1.b5 (L245-254, L276, L281) `Census.census_partition`, `comps_eq`, `primes_add_comps`, `primes_eq`, `n0_eq_zero_iff`, `census_pinned`, `census_pinned_add`, `census_pinned_prefix`. Kernel, zero sorry ("All seven checked Census theorems", L281; eight names are listed at L245-254).
- D1.b6 (L306-318, L342-343, L351) `Bridge.card_members`, `card_comps_members`, `card_primes_members`, `sum_roots_eq_census`, `sum_roots_pinned`, `slot_roots_ne`. Kernel, zero sorry.
- D1.b7 (L376-386, L410-415) `Gear.supply_eq_sum_R`, `sum_R_eq_census`, `R_le_card_multiples`, `R_prefix_le` (`≤ 6 * t / q + 2`), `sq_le_of_minFac_eq`, `R_eq_zero_of_below_sq`. Kernel, zero sorry. "Sharpness not fought for (per instructions)" (L399-401).
- D1.b8 (L441-456, L482-488) `Gear.semiprime_of_fiber`, `not_prime_mul`, `minFac_mul`, `R_eq_card_partners` ("UNCONDITIONAL", L472), `mem_partners`, `window_bounds`. Kernel, zero sorry. Consequence stated L492-493: "R_q in the large-gear regime IS a prime count: `R q S = #{c prime : q ≤ c, q*c ∈ S}`".
- D1.b9 (L512-531, L553-559) `Placement.prime_mod_six`, `sign_law`, `unit_mul`, `lo_slotOf`, `hi_slotOf`, `mem_members_iff_slot`, `slot_injOn_partners`, `card_slots_of_line`, `R_slots_eq`. Kernel, zero sorry. `sign_law` on `propext` only; `prime_mod_six` on `[propext, Quot.sound]` (L548-549).
- D1.b10 (L583-592, L620-628) The 32-cap: `Corridor.exists_class_in_run`, `both_composite_of_class`, `both_composite_in_run`, `double_slot_in_run`, `prime_adjacent_run_le` (`L ≤ 32`). Kernel, zero sorry; all but `double_slot_in_run` on `[propext, Quot.sound]`.
- D1.b11 (L595-600, L613-616) The pin: `Corridor.product_slotOf`, `product_slotOf_sq`, `twin_product_pin`. Kernel.
- D1.b12 (L656-660, L689-690) `Corridor.exposed_iff_mem`, `endpoint_law`, `endpoint_law_34` (`a % 35 = 3 ∨ 18 ∨ 33` when `G % 35 = 34`). Kernel. Cross-verified against `research/topgap_endpoint_law.py` before formalising: "E-set match, A(34) = {3,18,33}, forbidden count = 294, first examples (1,1),(1,3),(1,6) all forbidden" (L645-647).
- D1.b13 (L664-668, L680-683) `Corridor.adjacency_law`, `no_chain_of_forbidden`, `forbidden_first_examples`, `forbidden_pairs_count` (= 294 of the 1225-pair table). Kernel (`decide +kernel`), standard axioms, no `ofReduceBool`.
- D1.b14 (L670, L684-688) `Corridor.n2_packing`: `W / 33 ≤ Census.n2 (Finset.Ico a (a + W))` for `2 ≤ a`. Kernel; uses `Classical.choice` via `choose`.
- D1.b15 (L729-737, L792-797) Machine 13: `gap_le` (`F_k(13) <= 11`), `pair_sum_le` (`F2_k(13) <= 16`), `gap11_realized` (openings 122,133), `pair16_realized` (openings 117,122,133), `alpha1_certificate`, `lemma1_at_13`, `tierA_forbidden`, `tierA_kills` / `no_11_11_chain`. Kernel, zero sorry; "`Machine13.w11` and `Machine13.w16` ... depend on NO axioms at all". "Tier status: A + B + C ALL CLOSED" (L739).
- D1.b16 (L721-724) Verified against `research/strata_adjacency.py` before formalising: "the residue predicate matches the tool's exposed array on all 5005 residues, F_k = 11, F2_k = 16, dangerous/tier split 14 = 5 + 5 + 4 with none realized, witnesses 122 (gap 11) and 117 (pair 5+11) from its period scan." Status: measured, one period (5005 residues), zero mismatches.
- D1.b17 (L782-788) `MaxGap.uncovered_span_mod_three`, `F_zero_mod_three` (`3 | M+1 = F`), `M_two_mod_three`, `not_max_of_mod_three`. Kernel on `[propext, Quot.sound]`, with "The search bookkeeping - maximality forcing both bounding positions uncovered, gear 3 active - ... taken as hypotheses".
- D1.b18 (L835-849, L903-906) `LiteralCap.no_run_seven`, `s_eq`, `literal_chain_le_six` (`L ≤ 6`), `cap_six_classes_sharp` (cap-6 classes `= {37, 53, 83, 127, 157, 173}`). Kernel, standard three axioms, no `native_decide`.
- D1.b19 (L822-826) Measured before formalising (against `research/literal_cap_gap_d.py` and the constructor's table): "48 invertible classes mod 210, cap spectrum {2:24, 3:4, 4:14, 6:6}, max cap 6, cap-6 classes exactly {37, 53, 83, 127, 157, 173}; `6u' = q' -+ 1` and the closed form for `2u' mod 35` checked against every prime to 5000, zero mismatches."
- D1.b20 (L862-865) Refuted statement: "cap <= 6 for ALL (t,s) pairs mod 35 ... is FALSE - over all 1225 pairs the spectrum runs {2,3,4,5,6,8,10,140}, the 140 being degenerate walks (t = 0)".
- D1.b21 (L880-883) Machine 17 constants "verified numerically (F = 18, F2 = 25, budget 26.44, integer form 9*F2 <= 9*F + 4*q' i.e. 225 <= 238; the 25 is tight, 24 fails)". Status in round 13: numeric, file written but NOT registered.
- D1.b22 (L934-937, L1000-1003) Machine 17 in round 15: `gap_le` (`<= 18`), `pair_sum_le` (`<= 25`), `alpha1_certificate` (`9 * (c - a) <= 9 * 18 + 4 * 19`), `lemma1_at_17`. Kernel; `w18All`, `w25All` on `[propext]` only.
- D1.b23 (L943-949, L1001-1002) `TierA.mem_carrier_of_chain`, `no_chain_of_carrier_empty`, `no_maximal_flanks`, `padding_count_le` (no axioms), `padding_at_most_one` (`[propext, Quot.sound]`). Kernel.
- D1.b24 (L979-987) Tier A flank closures by corridor arithmetic: "11->13 (w=(4), F=7), 13->17 (w=(6), F=11), 17->19 (w=(13), F=18), 23->29 (w=(19), F=34), 29->31 (w=(10), F=43)" (the sentence says "Four of the measured steps"; five are listed). `flanks_17_19`: "each flank ALONE is feasible mod 35 ..., both together are not". Kernel.
- D1.b25 (L989-992) `TierA.flanks_19_23_nonempty : carrier (flanked 25 [8]) = {0, 5, 7, 12}` - "Tier A does NOT close `19 -> 23`". Kernel. Carriers checked against `research/flank_tierA_fix.py` (L994-996).
- D1.b26 (L957-970) Kernel scan cost rule. Measured (table of four shapes): "keep each DECLARATION at or below roughly 5x10^3 tuples, and add declarations to scale"; ~16 s per 5005-tuple slice.
- D1.b27 (L1024-1040) `TierA.no_adjacent_equal_padded`, `no_adjacent_padded_41` (`carrier [41, 41] = ∅`), `equal_padding_forbidden_classes` (`= {1, 4, 6, 9, 11, 16, 19, 24, 26, 29, 31, 34}`), `equal_padding_forbidden_card` (= 12), `padding_shape_dichotomy` (proved as an iff for all `g < 35` coprime to 35). Kernel. Checked against lateral.md first.
- D1.b28 (L1048-1051) Constructor's measurement, quoted here: "FS_max is attained at MID-SIZE flanks, never maximal ones (at `29 -> 31` the max FS = 48 sits at `(18, 30)` with F = 43; largest single flank runs 0.16F to 0.81F across all 15 word-steps)". Status: measured, 15 word-steps.
- D1.b29 (L1063-1072) d != 2 literal cap table, reproduced numerically in round 16 for all 8 gcd classes: `gcd(e,105)` 1, 5, 7, 3, 21, 35, 15, 105 with max cap 6, 6, 6, 6, 6, 6, 10, 12; twin row `{2:24, 3:4, 4:14, 6:6}` reproduced.
- D1.b30 (L1091-1093) Single-walk reduction "is exact (single-walk max run equals all-starts max run, zero mismatches over all 8 classes x 48 classes of `t`)". Status: numerical fact, round 16.
- D1.b31 (L1120-1121, L1217) `exists_mul_mod_eq` (in `PolignacCapCore`): coprime `t` hits every residue mod `n`. Kernel, standard three.
- D1.b32 (L1149-1162, L1216-1219) Eight `cap_gcd_*` theorems and `capOf_le_twelve` ("12 is the absolute ceiling over all Polignac gaps"). Kernel; "depend on NO AXIOMS AT ALL". "Each cap was also checked numerically to be SHARP (the scan fails at `cap - 1`)" (L1164-1166).
- D1.b33 (L1227-1229) "`|E_e|` matches the Hardy-Littlewood prediction `prod over q in {3,5,7} of (q - r_q)` ... for all eight classes (15/20/18/30/36/24/40/48)". Status: confirmed numerically, 8 of 8 classes.
- D1.b34 (L1186-1197) File-splitting rule (measured): "bound the work per DECLARATION (~5e3 tuples) and bound the number of heavy declarations per MODULE (a handful)."
- D1.b35 (L1244-1264, L1315) `Spectrum.merged_eq`, `merged_le_spectrum`, `merged_le_spectrum_succ`, `merged_le_of_shallow`. Kernel, standard three. `merged_le_of_shallow` "derives (D) at `alpha = 3` from the two empirical halves - `k_win <= 3` ... and shallow flatness `F_4 <= F + q'`"; "both halves stay hypotheses".
- D1.b36 (L1288-1292, L1315) `TierA.onset_gate`: `q ≤ F`. Kernel, `[propext]` only.
- D1.b37 (L1302-1309) `padding_count_le` documented as `p <= F/q + 5/6`, "a bound that GROWS"; new `padding_three_not_excluded : 13 * q ≤ 6 * F → 6 * (3*q) ≤ 6*F + 5*q`; `padding_at_most_one` renamed `padding_at_most_one_below_onset`. Kernel.
- D1.b38 (L1278-1283) Audit status table: (A) PARTIAL ("The enumeration of the word list itself is computed, not checked"); (B) "FULLY kernel-checked, and now universally"; (C) count bound checked, onset gate "Closed this round"; (E) kernel-checked "but recorded off-target for (D)".

### c. UNEXPLAINED REGULARITIES

- D1.c1 (L824-825, L847-849) Cap spectrum over the 48 invertible classes mod 210 is `{2:24, 3:4, 4:14, 6:6}` and the cap-6 classes are exactly `{37, 53, 83, 127, 157, 173}`. Established by finite check; no mechanism is given for the values or for which classes attain 6. The only remark is L865-867: "the cap is not a property of the exposed set alone, it needs the arithmetic of q'."
- D1.c2 (L667-668) 294 of the 1225 gap pairs mod 35 are forbidden. Count by kernel table; no mechanism given.
- D1.c3 (L723-724) Machine 13: "dangerous/tier split 14 = 5 + 5 + 4 with none realized". No mechanism given in this document.
- D1.c4 (L979-992) Tier A closes 11->13, 13->17, 17->19, 23->29, 29->31 and fails only at 19->23 (`carrier (flanked 25 [8]) = {0, 5, 7, 12}`). No mechanism given for why that step alone is not closed.
- D1.c5 (L985-987) `flanks_17_19`: "each flank ALONE is feasible mod 35 ..., both together are not". Shown by table; no mechanism.
- D1.c6 (L1026-1040) Equal-padding forbidden classes are exactly 12 of the 24 invertible classes mod 35, and the dichotomy `carrier [g, g] = ∅ ↔ carrier [g, 2g] ≠ ∅ ∧ carrier [2g, g] ≠ ∅` holds for all of them, with "exactly 2 phases each". Proved by `decide`; no mechanism given.
- D1.c7 (L1048-1051) "FS_max is attained at MID-SIZE flanks, never maximal ones ... largest single flank runs 0.16F to 0.81F across all 15 word-steps." Measured, zero exceptions in 15 word-steps; no mechanism given here.
- D1.c8 (L1152-1158) The cap stays 6 for gcd(e,105) in {1, 5, 7, 3, 21, 35} and rises only at 15 (10) and 105 (12). The rise is attributed to "exactly where `e` absorbs the small gears and enlarges the exposed set"; no mechanism is given for why 6 persists across the other six classes (including gcd = 3, "the densest Polignac gaps").
- D1.c9 (L862-865) Over all 1225 `(t,s)` pairs mod 35 the cap spectrum is `{2,3,4,5,6,8,10,140}`; restriction to invertible classes mod 210 cuts it to max 6. No mechanism given beyond "doing real work".
- D1.c10 (L880-881) Machine 17: "the 25 is tight, 24 fails" and 225 <= 238 holds; at 13 the certificate is `48 <= 50` (`3*16 <= 3*11 + 17`, L733). The certificate inequality holds at both machines; no mechanism is given for why the pair sum stays inside the budget.
- D1.c11 (L110-111) "For consecutive primes it [`y'^2 ≤ y^3`] holds from y = 3 on". Asserted; carried as a hypothesis, no proof in the document.

### d. OWNER'S WORDS

No sentence in this document is a direct quotation of the human. The human appears only in these reported forms:

- D1.d1 (L919-923) Reported, not quoted directly: "the SUMMARY I re-read at the start of this round states \"NO ROUND 15 WAS BRIEFED - the human stopped the loop after round 14\". This round was briefed to me by the coordinator, not by the human." What happened: round 15 was carried out anyway ("technical formalisation only (no git, no scope breach)"), and "the discrepancy is flagged rather than silently absorbed". No resolution of the discrepancy is recorded in this document; rounds 16, 17, 18 follow.
- D1.d2 (L1331-1332) "Per the standing directive, a cost wall is an engineering problem". The document does not say who issued the directive. Followed through at L1329-1368: the round-15 and round-16 kernel cost walls are re-projected with the round-16/17 encodings (machine 19 "should land in single-digit minutes", machine 23 "an overnight job"); no new scan is run in this document.
- D1.d3 (L400, L687) "per instructions" (twice: "Sharpness not fought for (per instructions)"; "Uses Classical.choice via `choose` - flagged per instructions"). Issuer not named in the document.

### e. CLOSINGS

- D1.e1 (L461-466) The coordinator's regime `q < y ≤ q²` for the c-prime conclusion. Class (i): "counterexample: q = 5, y = 25, m = 175 = 5·35 is rooted at 5 with composite cofactor 35". Replaced by the regime "every member `< q³`".
- D1.e2 (L402-406) Shadow law without the guard `1 < m`. Class (i): "`minFac 0 = 2`, so without `1 < m` the number 0 lands in gear 2's class and the law is false."
- D1.e3 (L467-471) Decomposition `m = q·c` with `c > q`. Class (i): "`m = q²` is rooted at q but is not `q·c` with `c > q`"; restated with `q ≤ c`.
- D1.e4 (L545-547) Placement over `range t`. Class (i): "slot 0 is degenerate (members 0 and 1, and 1 < m fails)"; replaced by `Ico 1 t`.
- D1.e5 (L705-711) Transfer of the corridor to higher moduli (105 / 385). Class (ii) by citation only: "per constructor 20.2 residue laws cannot cap sizes, so the higher-value target is probably the demand-side assembly". The cited argument is not reproduced in this document.
- D1.e6 (L774-778) First `pairT` formulation (all window starts rather than openings). Class (i): "`decide` reported the proposition FALSE. Python confirmed 1296 counterexamples."
- D1.e7 (L748-751) Direct `decide` over residues mod 5005. Reason given is cost, not one of (i)-(iv): "DOES NOT TERMINATE in practice - two shapes were tried ..., both killed after 5+ minutes with no progress". Replaced by the CRT-tuple scan.
- D1.e8 (L862-867) "cap <= 6 for ALL (t,s) pairs mod 35". Class (i): "It is FALSE - over all 1225 pairs the spectrum runs {2,3,4,5,6,8,10,140}".
- D1.e9 (L964-970) "Tier C is formalisable up to about machine 19 and no further by this route." Reason given is extrapolated cost ("machine 23 (37.2M) needs ~7400 slices ~ 33 h - not practical"), not one of (i)-(iv). Reopened at L1336-1359: "tier C is NOT capped at machine 19 - that number was an artefact of the encoding of the day".
- D1.e10 (L989-992) Tier A as a closure of every step. Class (i): "`flanks_19_23_nonempty : carrier (flanked 25 [8]) = {0, 5, 7, 12}`. Tier A does NOT close `19 -> 23`".
- D1.e11 (L1045-1054, L1283) Tier B (mod 385) for `19 -> 23`, and the both-flanks-maximal exclusion as a route to (D). "dropped mid-round by the coordinator". Class (i), measurement quoted from constructor: "FS_max is attained at MID-SIZE flanks, never maximal ones (at `29 -> 31` the max FS = 48 sits at `(18, 30)` with F = 43 ...). So the both-flanks-maximal exclusion ... rules out a configuration that never binds. Those theorems stay as corridor facts but are OFF-TARGET for part (D)."
- D1.e12 (L1074-1078) Model in which gear 3 breaks a run. Class (i): "That is WRONG: gear 3 filters the CANDIDATE list ... The wrong model gives max caps 2/4 instead of 6/10/12."
- D1.e13 (L1127-1132) `Fin n` injective-implies-surjective route to the coprime lemma. Reason given is tooling, not one of (i)-(iv): "`Mathlib.Data.Finite.Basic` is NOT in this project's mathlib cache ... Dead end here".
- D1.e14 (L1199-1212) Monotone envelope / formalising the spectrum `F_j`. "assessment, nothing built". Class (i), quoting constructor 34.2: "spectrum flatness FAILS at `29 -> 31` (the 5-window max sits 42 above F where 31 is allowed). So formalising `F_j` would formalise a route already known not to close (D)." ... "pointed at a dead route, so it was not built."
- D1.e15 (L1294-1311) "Padding is count-capped" (round-15 heading and docstring). Class (i): "lateral's `p = 3` from `41 -> 43`"; "their own bound was always step-dependent (`p <= F/q' + alpha/3`, giving `3.1` at `41 -> 43`)". Section restated; theorem renamed `padding_at_most_one_below_onset`.
- D1.e16 (L74, L148, L222, L290, L360, L425, L498, L568) "`h(2) ≥ d`'s product inequality", listed as the alternative next target in rounds 1-8 (L568: "long-standing alternative"). Class (v): never taken up and not mentioned again after L568; no reason given.
- D1.e17 (L705-711) Round 10's own proposed next target, "under X, P(t) ≥ t − t/33-ish (the prime-density floor X forces), one lemma from existing pieces". Class (v): round 11 turns to the y=13 certificate; the lemma is not mentioned again in this document and no reason is given.
- D1.e18 (L1182-1184) The single-walk cycle reduction for the cap: not used. Reason given: "the exposed-set restriction is cheaper to justify. The lemma is kept as a reusable piece."

### f. LOOSE ENDS

- D1.f1 (L74 ... L568) `h(2) ≥ d` product inequality: proposed eight times as an alternative, never done in this document (same item as D1.e16).
- D1.f2 (L146-147, L220-221) Formalisation of C2 (prefix pigeonhole): "it is what C2 (prefix pigeonhole) formalisation would sit on"; "That is the formal substrate C2 (prefix pigeonhole) sits on." The substrate (Census) was built; C2 itself is not formalised anywhere later in this document.
- D1.f3 (L358-360) "connecting to the deletion-spacing law; that is the first step toward the supply side's freedom-free semiprime arithmetic." Round 6 proved the per-gear caps; no later statement names a connection to the deletion-spacing law.
- D1.f4 (L496-498) "the first step toward the placement (not just count) side of the X-equation". Placement was formalised (round 8); the X-equation's placement side is not assembled later in this document.
- D1.f5 (L636-638) "the tolerance lemmas' arithmetic skeletons (top-gap anti-clustering inequality shell) if the Constructor lands the statement shape." Not picked up by name later.
- D1.f6 (L687-688) "a Nat.find variant could remove it [Classical.choice in `n2_packing`] if anyone ever needs the packing choice-free." Not picked up.
- D1.f7 (L705-711) "under X, P(t) ≥ t − t/33-ish" demand-side assembly lemma. Not picked up (same item as D1.e17).
- D1.f8 (L707-708) "transfer to modulus 105 (gears 5,7 + 3 is degenerate; 5,7,11 gives mod 385)" for the exposed/endpoint/adjacency laws. Not done for the twin corridor in this document (tier B mod 385 was dropped, D1.e11).
- D1.f9 (L808-812) "it [machine 17] is the first machine where tier B/C genuinely separate from the scan, so it would test whether the certificate structure generalises as the constructor's table predicts." Machine 17 landed by chunked scan (round 15); a tier B/C (non-scan) certificate at 17 is not built.
- D1.f10 (L1010-1012) "tier B (mod 385) for the `19 -> 23` gap that tier A leaves open - the carrier construction generalises verbatim to any modulus". Dropped (D1.e11); the `19 -> 23` step is left without a tier-A closure.
- D1.f11 (L919-923) The process discrepancy ("the human stopped the loop after round 14" versus rounds 15-18 briefed by the coordinator). Flagged; no resolution recorded.
- D1.f12 (L1206-1212) The `F_j` one-parameter generalisation of the machine certificates ("Replacing the literal `2` by `j` gives exactly `F_j(M) <= B`"). Not built.
- D1.f13 (L1262-1264) "both halves stay hypotheses, which is exactly right while mechanic tests them at machines 31/37/41." The outcome of mechanic's test of `k_win <= 3` and `F_4 <= F + q'` is not recorded in this document.
- D1.f14 (L1321-1323) "The remaining (A) gap: the word LIST enumeration as a function of `q' mod 210` (currently computed, not checked)." Proposed as next target at the end of round 18; nothing later in this document.
- D1.f15 (L1324-1327) "wire `merged_le_of_shallow` to a concrete machine by proving a `SpectrumBound g 4 F4` instance from a period scan". Nothing later in this document.
- D1.f16 (L1353-1359) Machine 19 "should land in single-digit minutes"; machine 23 "an overnight job rather than an impossibility". Projections only; neither scan is run in this document.
- D1.f17 (L1361-1368) The single-cycle reduction as "the named construct for anyone pushing past machine 23". Not used in this document.
- D1.f18 (L799-805, L814-815) Round 11 proposes the 48-class cap "as next round's first item"; the next heading in the file is Round 13. Nothing in the file says what round 12 was. Likewise round 14 and round 19 (named in the file title) have no section.

### g. CONSTRUCTION ARGUMENTS

- D1.g1 (L28-40) Gears strictly below `y` decide the open window `(y, y*y)`: a composite `m` has `minFac² ≤ m < y²`, so `minFac < y`. Runs to the end: kernel theorem `twin_of_no_prime_factor_lt` (L23-25).
- D1.g2 (L122-123) A gear `q ≥ 3` cannot hit both members of a slot: "`q ∣ m ∧ q ∣ m+2` gives `q ∣ 2`". Runs to the end (`slot_cap`).
- D1.g3 (L69-73, L108-115) "a composite that first becomes visible when the horizon passes `y` has least prime factor exactly `y`", and its cofactor is prime because "a composite `c` with all prime factors `≥ y` ... would need `y*y ≤ minFac c ^ 2 ≤ c` - contradiction". Stops at the carried hypothesis `hthin`: "carrying the thin-layer bound `y'^2 ≤ y^3` as an explicit hypothesis ... the caller discharges it" (L109-112).
- D1.g4 (L193-195) The two members of a slot have different roots: "a shared root would be a gear ≥ 3 (odd m rules out 2) dividing both m and m+2, killed by `Layer.slot_cap`". Runs to the end (`roots_ne`, `slot_roots_ne`).
- D1.g5 (L217-220, L250-254, L285-290) "under Condition X (no twin in the window), every slot has ≥ 1 composite member, so ... the census pinning n1(t) = P(t), n2(t) = N(t) − P(t)". Proved as a conditional (`census_pinned_prefix`). The line continues to the supply side (`sum_roots_pinned`, L315-316) and stops there: L355 "The X-consistency equation now has its LHS skeleton formal end to end"; no right-hand side or contradiction from X is derived in this document.
- D1.g6 (L402-406) "a gear's ledger line is empty below `q²`" (`Nat.minFac_sq_le_self`). Runs to the end with the guard `1 < m`.
- D1.g7 (L461-471, L492-493) In the regime "every member `< q³`", gear q's class is exactly `q*c` with `c` prime, `q ≤ c`. Runs to the end in that regime; stops at the regime boundary: "The coordinator's suggested regime `q < y ≤ q²` is not sufficient" (L461-462).
- D1.g8 (L542-544) "Injectivity of placement is the slot cap in action: two partners in one slot means q divides both members at distance 2 - the mixed-sign cases land exactly on `Layer.slot_cap`, the same-sign cases are cancellation." Runs to the end (`slot_injOn_partners`).
- D1.g9 (L605-612, L632-633) Gears 5 and 7 force a both-composite slot in every 33 consecutive slots ("5 ∣ 6k−1 from k ≡ 1 mod 35"), so a prime-adjacent run is at most 32. Runs to the end for (5,7). The extension stops at L707-709: "transfer to modulus 105 ... - but per constructor 20.2 residue laws cannot cap sizes".
- D1.g10 (L613-616) The product of a twin pair sits at a fixed slot: "`slotOf (p(p+2)) = ((p+1)² )/6 = u(p+1)`". Runs to the end (`twin_product_pin`).
- D1.g11 (L656-668, L735-736) Openings must sit on exposed residues mod 35, so gap endpoints and adjacent gap pairs are constrained; forbidden chains "cannot exist at all". Runs to the end for the (5,7) corridor.
- D1.g12 (L740-744) "at fixed y the strata census is itself a one-period fact, so scanning the period is strictly stronger than the class-disjointness argument plus the 4 direct checks. Tier A is kept separate because it is machine-free and is the piece that scales to machines whose period is beyond kernel reach." Stops at L989-992 (tier A fails at `19 -> 23`) and at L1051-1054 (the configuration it excludes "never binds").
- D1.g13 (L782-788) "two distinct blocked classes mod 3 leave one, so any two survivors are congruent", hence `3 | M+1 = F`. Stops at L785-787: "The search bookkeeping - maximality forcing both bounding positions uncovered, gear 3 active - is taken as hypotheses".
- D1.g14 (L852-853, L868-871) A literal chain has at most 6 members at every gear because the tooth step depends only on `q' mod 210`: "`6u' = q' -+ 1` gives `2u' = (q' -+ 1)/3`, and the discarded multiple of 210 contributes a multiple of 70, hence nothing mod 35." Runs to the end (`literal_chain_le_six`). Noted limit, L865-867: "the cap is not a property of the exposed set alone, it needs the arithmetic of q'."
- D1.g15 (L892-899) "at machine 17 the period scan does not stop being viable for mathematical reasons - the certificate structure is unchanged - it stops being viable for KERNEL EVALUATION reasons, at around 10^5 cases." Resolved by slicing in round 15 (L962).
- D1.g16 (L985-987) "the two flanks cannot both be near-maximal at a pinned separation" (`flanks_17_19`). Stops at L989-992 (`flanks_19_23_nonempty`) and is set aside at L1051-1054.
- D1.g17 (L1035-1037) "two adjacent equal padded links are impossible at `q' = 41` by the (5,7) corridor alone - no spectrum input". Runs to the end for the 12 forbidden classes; for the other 12 classes the dichotomy gives the mixed shapes nonempty (L1030-1038).
- D1.g18 (L1074-1078, L1146-1147) "gear 3 filters the CANDIDATE list, so a 3-inadmissible kill is skipped and the run continues across it." Stated as the required semantics; runs to the end in the cap theorems.
- D1.g19 (L1086-1100) "The walk's state space `(position mod 105, parity)` is a SINGLE cycle of length 210, because two steps advance the position by `t` and `gcd(t,105) = 1`. So one walk of 260 steps from a single start sees every state". Stops at L1093-1096: "What blocks using it is that the reduction is currently a numerical fact: to be rigorous the file needs gcd(t,105) = 1 → ∀ r < 105, ∃ j < 105, (j * t) % 105 = r". The lemma is proved in round 17 (L1120-1121) but the reduction is then not used (L1182-1184).
- D1.g20 (L1149-1158) "Since `105 = 3*5*7` has exactly eight divisors and the cap depends only on `gcd(e,105)`, eight theorems cover EVERY even gap `d`"; "The ceiling breaks only at `gcd = 15` (10) and `gcd = 105` (12), exactly where `e` absorbs the small gears and enlarges the exposed set." Runs to the end (`capOf_le_twelve`).
- D1.g21 (L1176-1179) "a run begins at an exposed position, so starts outside `E_e` need not be scanned". Used as the scan bridge; runs to the end.
- D1.g22 (L1254-1264) "a word occupying `l` consecutive gaps, together with its two flanks, spans exactly `l + 2 = k + 1` CONSECUTIVE gaps. Hence merged length is a window sum and is bounded by the spectrum value." Stops at the two hypotheses of `merged_le_of_shallow`: "`k_win <= 3` ... and shallow flatness `F_4 <= F + q'`" - "Nothing empirical is assumed inside the file; both halves stay hypotheses".
- D1.g23 (L1288-1292) "A padded link's interior gap is a positive multiple of `q'`, and it is one of `M`'s gaps, so `q' <= F(M)`: padding cannot exist below onset." Runs to the end (`onset_gate`).
- D1.g24 (L1302-1306) The padding count is budget arithmetic that grows: "once `F >= (13/6) q` the budget stops excluding three padded links". Stops there: the count bound "is NOT constant" (L1302).
- D1.g25 (L1346-1349) "a run begins at an opening, so non-opening starts need not be scanned. At machine 19 the opening density is `prod (1 - 2/q)` over `{5,...,19}` = 0.234". Projection only (L1353-1359).

---

## Document 2: docs/proof-search/archive/formalist-full-r20-24.md, lines 1-2189 (whole file)

Layout of this section. The document is long, so it was written up in three stretches as it was read: stretch 1 = lines 1-613 (the compacted restatement of rounds 1-19), stretch 2 = lines 614-1348 (rounds 20-22), stretch 3 = lines 1349-2189 (rounds 23-24). Each stretch has subsections a, b, c, d, e, g. Subsection f (loose ends) is given once for the whole document, after stretch 3, because whether something is picked up later can only be said after the last line.

### Document 2, stretch 1: lines 1-613 (header, infrastructure, compacted rounds 1-19, verdicts 1-8, lessons, open targets)

This stretch restates Document 1 in compacted form. Items are listed with this document's line numbers; where an item is the same as a Document 1 item the D1 number is given.

#### a. OBJECTS (stretch 1)

- D2.a1 (L47-48) Horizon interior form: "gears strictly below y decide the open window (y, y*y)". (= D1.a1)
- D2.a2 (L64-66, L69) Layer: "the thin-layer bound y'^2 <= y^3 as an explicit hypothesis (holds for consecutive primes from y = 3 on; the caller discharges it)"; `slot_cap`. (= D1.a3, a4)
- D2.a3 (L89-90) "Root partition by minFac. The window hypothesis is per-member, so S need not be an interval." (= D1.a5, a6)
- D2.a4 (L114-116) "Slot k carries (6k-1, 6k+1) as `lo`/`hi`; counters tied to real `Nat.Prime`"; "`n0_eq_zero_iff` is exactly Condition X". (= D1.a7, a8)
- D2.a5 (L133-137) `members`; "Supply side (root partition over members) connected to demand side (slot census) - the X-consistency equation's LHS skeleton". (= D1.a9)
- D2.a6 (L156-161, L183-184, L193-195) Per-gear ledger line `R`, cap, onset (shadow law), `partners`; "below q^3 one gear's line IS a prime count". (= D1.a10-a13)
- D2.a7 (L199-202, L210) `slotOf m = (m+1)/6`; "Placement statements prefer `Ico 1 t` (slot 0 is degenerate)". (= D1.a14, a16)
- D2.a8 (L229-232, L257-258, L266-267) The (5,7) corridor: 32-cap, twin-product pin, `Exposed`, `exposedSet`, `allowed3`. "Slot 1 IS the twin (5,7) - the unique class slot with both members prime, hence the `k >= 2` guards." (= D1.a17-a20)
- D2.a9 (L281-299) Machine 13 alpha1 certificate; tiers A/B/C ("at fixed y the period scan subsumes B and C; tier A kept separate: machine-free, scales"). (= D1.a21, a22)
- D2.a10 (L301-308) MaxGap objects: `F`, `M`, "a length not = 2 mod 3 can never be maximal". (= D1.a24)
- D2.a11 (L316-318, L337-340) `sOf`, `wpos`, literal chain. (= D1.a25, a26)
- D2.a12 (L344-345) Machine 17 scan as "34 explicit slice theorems assembled with `interval_cases`".
- D2.a13 (L359-369) `carrier` ("generalises `Corridor.allowed3` to a chain of any length"), `offsets`, `flanked`. (= D1.a27)
- D2.a14 (L400-410) Onset gate and padding budget; padded link. (= D1.a28, a37)
- D2.a15 (L418-424) Harvester's halved-coordinate frame; cap as a function of `gcd(e,105)`. (= D1.a30, a32)
- D2.a16 (L442-444) Single-cycle reduction: "one orbit-length walk replaces the whole start set - a 37x cut, verified exact". (= D1.a31)
- D2.a17 (L451-452, L464-469) `windowSum`, `SpectrumBound`, merged length. (= D1.a34, a35)
- D2.a18 (L471-482) Five-part factorisation (A), (B), (C), (E) of (D), with formal status. (= D1.a36)
- D2.a19 (L9-12) The lane's mandate: "kernel-check the twin-prime proof-search results in Lean 4 / mathlib - exact statements, zero sorries, axiom-audited; verify every claim against the research/*.py tooling BEFORE formalising; record honest \"will not close\" verdicts as first-class outputs."

#### b. EXACT LAWS (stretch 1)

- D2.b1 (L45-60) Horizon.lean, 968 jobs: `exists_prime_factor_lt`, `prime_of_no_prime_factor_lt`, `twin_of_no_prime_factor_lt`. Kernel. (= D1.b1)
- D2.b2 (L62-85) Layer.lean, 970 jobs: `slot_cap`, `minFac_lt_or_eq`, `eq_mul_prime_of_minFac_eq`, `layer_novelty`. Kernel. (= D1.b2)
- D2.b3 (L87-110) Supply.lean, 974 jobs: `minFac_mem_gears`, `card_composites_eq_sum_roots`, `card_eq_primes_add_sum_roots`, `roots_ne`. Kernel. (= D1.b4)
- D2.b4 (L112-129) Census.lean, 976 jobs: eight theorems incl. `census_pinned_prefix`. Kernel. (= D1.b5)
- D2.b5 (L131-152) Bridge.lean, 981 jobs: `card_members` ... `slot_roots_ne`. Kernel. (= D1.b6)
- D2.b6 (L154-195) Gear.lean, 988 jobs: `R` laws, `R_prefix_le`, shadow law, semiprime refinement, `mem_partners`, `window_bounds`. Kernel. (= D1.b7, b8)
- D2.b7 (L197-225) Placement.lean, 990 jobs: `prime_mod_six`, `sign_law`, `slot_injOn_partners`, `card_slots_of_line`, `R_slots_eq`. Kernel. (= D1.b9)
- D2.b8 (L227-279) Corridor.lean, 992 jobs: 32-cap, pin, `exposed_iff_mem`, `endpoint_law`, `endpoint_law_34`, `adjacency_law`, `forbidden_pairs_count` (= 294), `n2_packing`. Kernel. (= D1.b10-b14)
- D2.b9 (L281-299) Machine13.lean, 996 jobs: `gap_le` (11), `pair_sum_le` (16), realised witnesses, `alpha1_certificate`, `lemma1_at_13`, `tierA_forbidden`, `no_11_11_chain`. Kernel; `w11`, `w16` no axioms. (= D1.b15)
- D2.b10 (L301-308) MaxGap.lean: four theorems on `[propext, Quot.sound]`, search bookkeeping as hypotheses. (= D1.b17)
- D2.b11 (L310-340) LiteralCap.lean, 998 jobs: `no_run_seven`, `s_eq`, `literal_chain_le_six`, `cap_six_classes_sharp`. Kernel. (= D1.b18)
- D2.b12 (L342-355) Machine17.lean, 1002 jobs: `gap_le` (18), `pair_sum_le` (25), `alpha1_certificate` (225 <= 238), `lemma1_at_17`. Kernel; scan on `[propext]` only. "The 25 is tight (24 fails)." (= D1.b22)
- D2.b13 (L357-410) TierA.lean: `carrier` laws, flank closures at five steps, `flanks_19_23_nonempty`, padding corridor law (12 forbidden classes, dichotomy), `onset_gate`, `padding_three_not_excluded`, `padding_count_le` (`p <= F/q + 5/6`). Kernel. (= D1.b23-b25, b27, b36, b37)
- D2.b14 (L412-444) PolignacCap, 1252 jobs: eight `cap_gcd_*` and `capOf_le_twelve`, no axioms; `exists_mul_mod_eq` (standard three). "Each cap checked numerically sharp (scan fails at cap - 1)"; "|E_e| matches Hardy-Littlewood". (= D1.b31-b33)
- D2.b15 (L446-469) Spectrum.lean, 1254 jobs: `merged_eq`, `merged_le_spectrum`, `merged_le_spectrum_succ`, `merged_le_of_shallow`. Kernel. (= D1.b35)
- D2.b16 (L29-36) Measured kernel-scan scaling rules and build times: "~5e3 tuples per DECLARATION max, and only a handful of heavy `decide +kernel` declarations per MODULE"; machine-13 scans 12.4 s; `forbidden_pairs_count` 22 s; machine-17 ~16 s per slice; PolignacCap classes 17-60 s "after the 38x speedup (10 min 48 s before)". (= D1.b26, b34)
- D2.b17 (L471-482) Five-part factorisation, formal status at round 18: (A) PARTIAL, (B) FULLY kernel-checked universally, (C) both checked, (E) kernel-checked "but OFF-TARGET for (D)". (= D1.b38)

#### c. UNEXPLAINED REGULARITIES (stretch 1)

- D2.c1 (L312-313, L332-338) Cap spectrum `{2:24, 3:4, 4:14, 6:6}`; "6 is attained at exactly six classes". (= D1.c1)
- D2.c2 (L373-378) Tier A closes five flank steps; `19->23` alone has a nonempty carrier `{0, 5, 7, 12}`. (= D1.c4)
- D2.c3 (L386-392) 12 of 24 classes forbid equal padding; the dichotomy iff. (= D1.c6)
- D2.c4 (L423-431) Cap 6 for six gcd classes, 10 and 12 for the other two; "gcd = 3 (the d = 0 mod 6 case, densest gaps) still caps at 6". (= D1.c8)
- D2.c5 (L491-492) "FS_max is attained at MID-SIZE flanks, never maximal ones". (= D1.c7)
- D2.c6 (L503-506) `(t,s)` spectrum `{2,3,4,5,6,8,10,140}` over all 1225 pairs versus max 6 on invertible classes. (= D1.c9)

#### d. OWNER'S WORDS (stretch 1)

- none quoted. Related lines: L4-5 "Rounds 12, 14 and 19 have no entries in that log - the lane was not briefed those rounds" (no statement of who decided). The mandate at L9-12 is given without an author.

#### e. CLOSINGS (stretch 1)

The stretch has a section "Honest \"will not close\" verdicts" (L484-523), numbered 1-8.

- D2.e1 (L486-489) Verdict 1, "Tier A does not close 19->23." Class (i): "`flanks_19_23_nonempty : carrier (flanked 25 [8]) = {0, 5, 7, 12}`". (= D1.e10)
- D2.e2 (L490-494) Verdict 2, "(E) both-flanks-maximal exclusion is off-target for (D)." Class (i): "Constructor measured FS_max is attained at MID-SIZE flanks, never maximal ones (at 29->31, max FS = 48 at flanks (18,30) with F = 43)." (= D1.e11)
- D2.e3 (L495-500) Verdict 3, "The monotone-envelope / F_j spectrum route will not close (D)." Class (i): "Spectrum flatness FAILS at 29->31 (the 5-window max sits 42 above F where 31 is allowed) - so F_j was deliberately NOT formalised." (= D1.e14)
- D2.e4 (L501-502) Verdict 4, "Residue laws cannot cap sizes (constructor 20.2) - the mod-105 / mod-385 corridor transfer is not a route to size bounds." Class (ii) by citation only; the argument is not reproduced here. (= D1.e5)
- D2.e5 (L503-506) Verdict 5, "\"Cap <= 6 for ALL (t,s) pairs mod 35\" is FALSE". Class (i): "over all 1225 pairs the spectrum runs {2,3,4,5,6,8,10,140}". (= D1.e8)
- D2.e6 (L507-509) Verdict 6, "The regime q < y <= q^2 is insufficient for the c-prime semiprime conclusion". Class (i): "counterexample: q = 5, y = 25, m = 175 = 5*35". (= D1.e1)
- D2.e7 (L510-518) Verdict 7, "Tier-C wall, measured then REVISED." Closed in round 15 on projected cost; reopened: "The wall was an artefact of the encoding, not the mathematics". (= D1.e9)
- D2.e8 (L519-523) Verdict 8, round-15 padding claims corrected: "the count bound is budget arithmetic, NOT constant". Instance in this document at L409-410: "once F >= (13/6) q the budget stops excluding three padded links - lateral's p = 3 at 41->43". Class (i). (= D1.e15)
- D2.e9 (L552-557) Direct `decide` over residues mod 5005. Closed on cost ("does not terminate ... killed after 5+ min"); not one of (i)-(iv). (= D1.e7)
- D2.e10 (L558-567) Three scan shapes at 85085 tuples and eight `decide +kernel` in one file. Closed on measured cost / memory; not one of (i)-(iv).
- D2.e11 (L577-579) First `pairT` formulation. Class (i): "`decide` reported it FALSE (1296 counterexamples confirmed)". (= D1.e6)
- D2.e12 (L580-582) Gear 3 treated like gears 5/7. Class (i): "gives max caps 2/4 instead of 6/10/12". (= D1.e12)
- D2.e13 (L583-584) Shadow law without `1 < m`. Class (i): "`minFac 0 = 2`: without `1 < m`, 0 lands in gear 2's fiber and the shadow law is false." (= D1.e2)
- D2.e14 (L587-591) `Finite.injective_iff_surjective` route. Closed on tooling ("missing `Finite (Fin n)` instance"); not one of (i)-(iv). (= D1.e13)

#### g. CONSTRUCTION ARGUMENTS (stretch 1)

All are restatements of Document 1 arguments; the stopping lines in this document are:

- D2.g1 (L47-48) Gears below y decide the open window (y, y*y). Runs to the end. (= D1.g1)
- D2.g2 (L64-66) Layer novelty; stops at the carried hypothesis: "the caller discharges it" (L66). (= D1.g3)
- D2.g3 (L133-134, L148-149) Census pinning under Condition X joined to the root partition; stops at "the X-consistency equation's LHS skeleton, end to end" (L134). (= D1.g5)
- D2.g4 (L193-195) Square boundary and the `1 < m` guard: "`minFac 0 = 2`, so the `1 < m` guard is required or gear 2's fiber absorbs 0." (= D1.g6, g7)
- D2.g5 (L284-285) "at fixed y the period scan subsumes B and C; tier A kept separate: machine-free, scales". Stops at verdicts 1 and 2 (L486-494). (= D1.g12)
- D2.g6 (L303-308) F = 0 mod 3: "two distinct blocked classes mod 3 leave one, so any two survivors are congruent". Stops at L306-307: "Search bookkeeping ... taken as hypotheses". (= D1.g13)
- D2.g7 (L337-340) "Literal chains have at most 6 members, at every gear, NO bound on q'". Runs to the end; limit noted at L505-506: "the cap is not a property of the exposed set alone, it needs the arithmetic of q'". (= D1.g14)
- D2.g8 (L395-396) "Two adjacent equal padded links are impossible at q' = 41 by the (5,7) corridor alone". (= D1.g17)
- D2.g9 (L404-410) Onset gate: "a padded link's interior gap is a positive multiple of q' and is one of M's gaps, so q' <= F(M) - padding cannot exist below onset"; padding count "a bound that GROWS". (= D1.g23, g24)
- D2.g10 (L418-421) Halved frame: "gear 3 FILTERS the candidate list (does not break runs). The cap depends only on gcd(e,105), so eight theorems cover EVERY even gap". (= D1.g18, g20)
- D2.g11 (L442-444, L516-518) Single-cycle reduction, "on the shelf for machines past 23"; "removes the scan entirely if a machine is ever truly out of reach". Not used. (= D1.g19)
- D2.g12 (L464-469) Merged length is a window sum; stops at the two hypotheses "k_win <= 3 and shallow flatness F_4 <= F + q'" - "Both halves stay hypotheses". (= D1.g22)

### Document 2, stretch 2: lines 614-1348 (rounds 20, 21, 22)

#### a. OBJECTS (stretch 2)

- D2.a20 (L634-636) `runL (t s r ph L)` ("run6/run7 at any length"), `hasRunL (c L)`, `capC (c)` ("the explicit 48-class table").
- D2.a21 (L662-664) The word list of (A): "alternating words over `{2u', q'-2u'}`, two per length, lengths `1 .. capC-1`", "a kernel-checked function of `q' mod 210` alone".
- D2.a22 (L668-671) The T3 law `tripled_teeth_antipode`: "For `6u = q -+ 1`: `{3u, q - 3u} = {(q-1)/2, (q+1)/2}` in exact integer form, every gear forever".
- D2.a23 (L676-685) The qualifying spectrum `Q_j`: "max sum of j consecutive gaps whose j-2 MIDDLE gaps are all >= the floor a = 2u'"; `Qualifying g u a j := forall i, 1 <= i -> i + 1 < j -> 2 * u <= g (a + i)`; `QualBound g u j Qj := forall a, Qualifying g u a j -> windowSum g a j <= Qj`.
- D2.a24 (L729-733) Machine 19's "REAL gap sequence": `nextOp k := Nat.find (exists_exposed_above k)`, `opSeq` ("the openings in increasing order"), `g19 n := opSeq (n + 1) - opSeq n` ("the gap word").
- D2.a25 (L713-717) Machine 19 scan: "323 slices of 5005 CRT tuples"; census values "F_1..F_5 = 25, 31, 35, 38, 47; openings 378,675; fuel row (19,23) N3 = 62, k_max = 3".
- D2.a26 (L827-835) MergeLaw frame: "`pos` = the old machine's opening enumeration, `kap` = the kill predicate on opening indices, teeth `{u, q-u}`"; `MergedWindow kap a j := 0 < j and not kap a and not kap (a + j) and forall i, 0 < i -> i < j -> kap (a + i)`.
- D2.a27 (L859-872) `Kill q u x := x % q = u or x % q = q - u`; the kill-spacing law T1-T5 (letters `{2u', q'-2u'}`, alternation "pairs sum to q'", minimum "~ q'/3", fuel "~3L/q'").
- D2.a28 (L880-888) `seekT` walk: "ONE five-step `seekT` walk per opening reads off `F_3 <= 35` ..., `F_5 <= 47` ... and the `Q_6 = 0` carrier (the next four gaps never all >= 8)".
- D2.a29 (L917-919) Machine 23 objects: `Killed23 k := k % 23 = 4 or k % 23 = 19` ("teeth {u', 23-u'}"), `Exposed23 k := Exposed19 k and not(23 | lo k) and not(23 | hi k)`, `g23`.
- D2.a30 (L821) Merge-depth histogram at 19->23: "j=1..4 = 7206695/733672/11746/62".
- D2.a31 (L1007-1032) The (D) ladder (`proofs/Ladder.lean`): one statement per step `old -> new` of the form "new machine's gap <= F(old) + q'", with the criterion `max(F2, max_j Q_j)`, budget `F+q'`, margin, and floor `2u'` tabulated.
- D2.a32 (L1039-1054) `MergeLaw.newgap_le_step`: "the per-step bookkeeping factored out once, so a rung is now a 15-line instantiation" (old enumeration, new enumeration, step relation, teeth, `F2` and `Q` bounds).
- D2.a33 (L1089-1112) Machine11 ("gears {5,7,11}, period 385"), Machine13Q (period 5005), Machine17Q (period 85085; 17 slices): gap sequences `g11`, `g13`, `g17`, their spectrum ladders and qualifying bounds.
- D2.a34 (L1125-1129) Full-period ladder table per machine: `F_1..F_8`, `Q_j(floor)`, max run.
- D2.a35 (L1137-1170) Depth-sum identity `sum_j W_j(g) = prod_q c_q(g)` at machine 13: `reachSet`, `cq`, `nuq`, `pairCount13`; `c_q(g) = q - nu_q({0, 2, 6g, 6g+2})`.
- D2.a36 (L1176-1189) Potential: Constructor's Kleene generator "`F(M+q') = L^T (x) K* (x) R`"; `IsPotential Step d e h B := (forall x, d x <= h x) and (forall x y, Step x y -> d x + h y <= h x) and (forall x, e x + h x <= B)`.
- D2.a37 (L1215-1221, L1237-1242) `h19` "the qualifying tail from i"; in general "the TAIL FUNCTION unfolded to depth `J-2`".
- D2.a38 (L1266-1270) Marked qualifying spectrum (named, not built): "`Q^[j]` = max window sum over old-machine windows carrying `j - 1` MARKED interior openings at mutual distance `>= 2u''`, all unmarked interiors killed."

#### b. EXACT LAWS (stretch 2)

- D2.b18 (L638-659) LiteralCapTable.lean: `cap_table_maximal`, `cap_table_realized`, `literal_chain_le_capC` (`L <= capC (q % 210)`), `word_length_lt_capC`, `cap_two_classes` (24 classes), `cap_three_classes` (`{29, 59, 151, 181}`), `cap_four_classes` (14 classes), `cap_six_classes` (`{37, 53, 83, 127, 157, 173}`), `no_cap_five`, `cap_spectrum_counts` (24 / 4 / 14 / 6), `hasRunL_mono`, `capC_le_six`. Kernel (round 20, 1276 jobs).
- D2.b19 (L626-631) Verified before formalising: "48/48 classes, zero mismatches" against `research/literal_cap_gap_d.py`; "every realized chain length in research/data/fuel_census.csv respects its class cap, saturating it at q' = 19 and 31". Measured.
- D2.b20 (L662-666) "(A) FULLY kernel-checked" - the word list "COMPLETE as a kernel-checked function of `q' mod 210` alone, exact in both directions".
- D2.b21 (L668-672) `tripled_teeth_antipode` (T3 law). Kernel ("Two-line omega proof"); previously "lateral had asserted it numerically to 100,000".
- D2.b22 (L687-709) Spectrum.lean round-20 block: `qualifying_of_word`, `merged_le_qual`, `merged_le_of_qual_flat`, `merged_le_of_qual_flat_all`, `merged_le_of_corrected`, `alphabet_ge_floor` (`2 * u <= q - 2 * u`), `padded_ge_floor` (`2 * u <= q`). Kernel. `merged_le_of_qual_flat_all`: "`Q_j <= F + q'` at every depth gives (D) for every floor-respecting word of every length".
- D2.b23 (L720-740) Machine19: `sliceAll` (`[propext]` only), `gap_le` (`F_k(19) = 25`), `pair_sum_le` (31), `quad_sum_le` (`F4_k(19) = 38`), `alpha1_certificate` (279 <= 317), `lemma1_at_19`, `shallow_flatness` (38 <= 48), `windowSum_g19`, `spectrum_four`, `spectrum_four_flat`, `D_of_shallow_word`. Kernel. "`D_of_shallow_word` is (D) at alpha = 3 at machine 19 as a theorem about the machine's own gap word ... the ONLY remaining hypothesis is the word's shallowness" (L742-745).
- D2.b24 (L745-749) Measured (full-period Python, floor 8): "Q_4(19) = 37, Q_5(19) = 38, Q_6(19) = 0 - the qualifying criterion holds at EVERY depth with margin >= 10"; "k_max = 3 at 19->23 and the winning word (8,15) has l = 2".
- D2.b25 (L832-845) MergeLaw.lean: `sub_mod_eq`, `interior_gap_mod` ("RESIDUE NECESSITY": interior gap `% q` is `0`, `2*u` or `q - 2*u`), `floor_of_mod`, `newgap_le` ("THE CORE"), `newgap_le_max` ("R39 verbatim": `windowSum g a j <= max F2 Qmax`), `D_of_qualmax`. Kernel (round 21, 1302 jobs). "Nothing empirical inside."
- D2.b26 (L849-851) "with Mechanic's F_3(37) = 97 and Constructor's R44, R39 is now DECIDED at 37->41". Stated; the values are attributed to other lanes.
- D2.b27 (L859-876) TwoTeeth.lean: `next_kill_of_lo`, `next_kill_of_hi`, `kill_spacing`, `kill_spacing_min`, `kill_period`, `gear_side` (`0 < u and 4*u < q`), `teeth_letters` (T1), `spacing_from_lo` (T2+T3), `spacing_from_hi`, `kills_gap_ge` (T4), `fuel_span_cap` (T5), `fuel_le`. Kernel. "Verified numerically first for every prime gear 5..199 ..., zero mismatches".
- D2.b28 (L891-912) Machine19Q: `seek_next`, `chain_facts`, `no_big_run` ("Q_6 = 0"), `spectrum_ladder` (`F_1..F_5 <= 25, 31, 35, 38, 47`), `qual_bound_all` (`QualBound g19 4 j 47` for all `j >= 3`), `qual_five_flat`, `D_of_word`, `opSeq_surj`. Kernel; `qsliceAll` on `[propext]` only (L816). "`D_of_word` is (D) at alpha = 3 at machine 19 for EVERY word length".
- D2.b29 (L917-935) Machine23.lean: `merge_alphabet` (two kills within 25 are at distance 8, 15 or 23), `g23_le` (`g23 n <= 47`), `D_at_19_23` (`g23 n <= 25 + 23`). Kernel; "the first machine step where (D) at alpha = 3 is FULLY kernel-checked with no hypotheses at all". "census cross-check F(23) = 34".
- D2.b30 (L818-822) Census inputs verified against full-period Python before formalising: "F ladder 25/31/35/38/47, ZERO 4-runs of gaps >= 8, Q_3..Q_6(floor 8) = 35/37/38/0, 19->23 letters exactly {8,15,23}, merge-depth histogram j=1..4 = 7206695/733672/11746/62, F(23) = 34". Measured over one full period.
- D2.b31 (L1016-1037) Ladder.lean: `D_at_11_13` (`g13 n <= 7 + 13`), `D_at_13_17` (`g17 n <= 11 + 17`), `D_at_17_19` (`g19 n <= 18 + 19`), `D_ladder`, `g13_le` (20), `g17_le` (26), `g19_le_of_17` (35). Kernel, "no hypotheses at all" (round 22, 1322 jobs). Table L1028-1032: criterion/budget/margin 20/20/0 TIGHT, 26/28/2, 35/37/2, 47/48/1; floors 4, 6, 6, 8. "The 11->13 rung is EXACTLY tight: `Q_5(11; 4) = 20 = F(11) + 13`."
- D2.b32 (L1043-1054) `MergeLaw.pos_le_add`, `windowSum_telescope`, `newgap_le_step`. Kernel.
- D2.b33 (L1057-1069) Hypothesis-explicit rungs `D_at_23_29` (assumes teeth 5/24 mod 29, `F_2(23) = 39`, `Q j <= 60`; concludes `<= 34 + 29`) and `D_at_37_41` (assumes teeth 7/34 mod 41, `F_2(37) = 90`, `Q j <= 91`; concludes `<= 88 + 41`); `criterion_arith : max 39 60 <= 34 + 29 and max 90 91 <= 88 + 41` (no axioms). Kernel as conditionals.
- D2.b34 (L1072-1077) "INDEPENDENT CONFIRMATION OF THE CORRECTED C13 ROW": over the full 37,182,145-slot period, "F(23) = 34, F_2(23) = 39, Q_j(23; 10) = 43, 50, 55, 60, 0 for j = 3..7, longest run of gaps >= 10 is 4. Mechanic's corrected row 43/50/55/60/0 reproduces EXACTLY; the pre-2026-08-24 row 50/50/49/0/0 is confirmed wrong. Criterion 60 <= 63, margin 3." Measured, one full period.
- D2.b35 (L1089-1112) Machine11 (`qasm`, `chain_facts`, `spectrum_ladder` `7, 11, 16, 18`, `qual_bound_all` `QualBound g11 2 j 20`, `opSeq_surj`; no axioms); Machine13Q (`spectrum_ladder` `11, 16, 23, 26`, `qual_bound_all` `QualBound g13 3 j 26`; no axioms); Machine17Q (`qsliceAll` on `[propext, Quot.sound]`, `spectrum_ladder` `18, 25, 28, 33, 35`, `Q_6 <= 34`, "no five consecutive gaps all >= 6", `qual_bound_all` `QualBound g17 3 j 35`). Kernel.
- D2.b36 (L1115-1129) Measured full-period ladders: machine 11 `F_1..F_8 = 7, 11, 16, 18, 23, 26, 28, 30`, `Q = 16, 18, 20, 0 (fl 4)`, max run 3; machine 13 `11, 16, 23, 26, 28, 31, 34, 38`, `Q = 18, 23, 0 (fl 6)`, max run 2; machine 17 `18, 25, 28, 33, 35, 40, 43, 48`, `Q = 28, 31, 32, 34, 0 (6)`, max run 4; machine 23 `34, 39, 50, 58, 65, 77, 83, 88`, `Q = 43, 50, 55, 60, 0 (10)`, max run 4. "at machine 11 it first bites at depth 5 (F_5 = 23 > 20, Q_5 = 20); at machine 17 at depth 6 (F_6 = 40 > 37, Q_6 = 34)".
- D2.b37 (L1143-1172) DepthSum.lean: `window_depth_unique`, `mem_reachSet`, `depth_partition`; at machine 13 `local_factor_5`, `local_factor_7`, `local_factor_11`, `local_factor_13`, `depth_sum_at_13`, `depth_sum_hl_form`, all for `gap < 40`, "NO AXIOMS". Kernel for both halves; "the glue is not" (L1139-1140). "Verified first over the full period for g = 0..59 (depthsum13.py, zero mismatches on both halves)."
- D2.b38 (L1183-1209) Potential.lean: `chain_le_potential`, `D_of_potential`, `windowSum_succ_left`, `tail_le_potential`, `merged_le_of_potential`. Kernel. "`merged_le_of_potential`'s hypotheses contain NO quantifier over `l`; its conclusion holds for every `l`."
- D2.b39 (L1211-1235) Potential19.lean: `h19_C1`, `h19_C2`, `h19_C3` (`g19 i + h19 (i+1) <= 25 + 23`), `D_of_word_potential`. Kernel. "(C2) holds with EQUALITY in every branch".
- D2.b40 (L1238-1240) "every machine scanned so far has such a `J` [with `Q_J = 0`] (11: J=6, 13: J=5, 17: J=7, 19: J=6, 23: J=7)". Measured; 5 machines, 0 exceptions (machines 11, 13, 17, 19 kernel-checked; 23 from the Python period scan at this point).
- D2.b41 (L1294-1298) Recorded "verbatim from Constructor": "the generator is arity-free but NOT YET machine-free - bounded-state certificates certify 19->23 (45 <= 48) and FAIL at 29->31 (99 / 99 / 91 against a budget of 74)."
- D2.b42 (L751-753, L1131-1135) Measured scan costs: machine 19 "~13 s per 5005-tuple slice ... whole machine ~70 min of kernel time"; machine 13 5005 tuples 37 s; machine 17 "~35 s/slice".

#### c. UNEXPLAINED REGULARITIES (stretch 2)

- D2.c7 (L657) "`no_cap_five` ... the spectrum {2,3,4,6} has a hole". Kernel fact over 48 classes; no mechanism given.
- D2.c8 (L630-631) Every realised chain length in `fuel_census.csv` respects its class cap, "saturating it at q' = 19 and 31". No mechanism for where saturation occurs.
- D2.c9 (L1238-1240, L1125-1129) Every machine scanned has a depth `J` with `Q_J = 0` (qualifying runs bounded): J = 6, 5, 7, 6, 7 at machines 11, 13, 17, 19, 23; max run 3, 2, 4, (3), 4. 5 machines, 0 exceptions. No mechanism given; the text calls it "exactly how mechanic's tables behave" (L708-709).
- D2.c10 (L1028-1034, L1077) The criterion `max(F2, max_j Q_j)` stays at or below the budget `F + q'` at every step examined: margins 0 (11->13, "EXACTLY tight"), 2, 2, 1, and 3 at 23->29. 5 steps, 0 failures at this point in the document. No mechanism given for why the margin is non-negative.
- D2.c11 (L1115-1122) "the criterion is NOT a uniform improvement - it is a one-or-two-depth patch on the unconditional spectrum, and the depth it patches moves UP with the machine (5, -, 5, 6, then 19->23's depth 5-6 pattern)". Measured; no mechanism.
- D2.c12 (L1229-1233) In `h19`, "(C2) holds with EQUALITY in every branch". Observed in the proof; no comment on why.
- D2.c13 (L1275-1278) "Every rung produces a true but untight bound (20 vs F(13) = 11; 26 vs 18; 35 vs 25; 47 vs 34)." No mechanism for the size of the slack.
- D2.c14 (L1167-1172) `c_q(g) = q - nu_q({0, 2, 6g, 6g+2})` holds for all `gap < 40` at gears 5, 7, 11, 13 (kernel) and g = 0..59 (Python), zero mismatches. The text identifies it by an outside name ("the machine's transfer diagonal IS the Hardy-Littlewood prime-quadruplet local factor"); no derivation is given in this document.
- D2.c15 (L821) Merge-depth histogram at 19->23, "j=1..4 = 7206695/733672/11746/62". Reported as a census input; no mechanism.

#### d. OWNER'S WORDS (stretch 2)

- none quoted. (Requests in this stretch are attributed to lanes or the coordinator: "constructor's request" L789; "pickup from lateral's round-20 list" L617-618; "the coordinator's cross-lane routing of Constructor's R46" L1176-1177; "the brief's critical input" L1072.)

#### e. CLOSINGS (stretch 2)

- D2.e15 (L714-715) "Round 15's \"tier C caps at machine 19\" wall is formally dead." A closing reversed by doing it (machine 19 certified).
- D2.e16 (L757-765) Parallel 16-target slice build. Closed on measured memory ("10 of 16 targets failed; every failed target succeeds standalone"); not one of (i)-(iv).
- D2.e17 (L975-977) "Machine-23 period scan: deliberately NOT run - the merge law made it unnecessary for (D)". Reason given; the scan is superseded, not refuted.
- D2.e18 (L806-807 versus L981-990) "Constructor's renewal-ladder validity (finite IE + CRT, per step)" is target 6 after round 20 and is absent from the round-21 and round-22 target lists. Class (v): no reason given.
- D2.e19 (L1248-1265) Verdict 9: "23->29 CANNOT BE MADE HYPOTHESIS-FREE BY THIS ROUTE, and the reason is structural, not budgetary: THE MERGE LAW IS ONE-STEP." Class (i), numbers quoted: "R39 gives `g23 <= 47`, so the best merge-law-only bound on `F_2(23)` is `2 * 47 = 94`, against the `<= 63` the 23->29 rung requires (true value 39)"; "three qualifying blocks of machine 19 admit `47 + 10 + 47 = 104` against the true `Q_3(23; 10) = 43`". The same lines also attach a label: "This is Constructor's counting boundary (R41) in its formal-lane form: **no function of the old machine's marginal data supplies the next rung's input; each rung needs its own scan.**" (L1258-1260).
- D2.e20 (L1261-1265) Machine 23's own period scan for the 23->29 rung: "~150-200 hours of kernel time - a multi-day job, not a round-scale one. Deliberately not started (job-completion rule)." Closed on cost; not one of (i)-(iv).
- D2.e21 (L1279-1285) Verdict 11: "The depth-sum identity's glue was not built." Reason given: "Routine but real; it was not affordable alongside the ladder and is named rather than half-done." Not one of (i)-(iv).
- D2.e22 (L1287-1298) Verdict 12: "The Kleene identity itself was NOT formalised, nor the converse of the potential form." Reason given: it "needs max-plus matrix machinery plus the machine's own `K`"; "Only the certificate direction is claimed". Not one of (i)-(iv).
- D2.e23 (L1294-1298) Bounded-state certificates as a machine-free proof of (D). Class (i), quoted from Constructor: "bounded-state certificates certify 19->23 (45 <= 48) and FAIL at 29->31 (99 / 99 / 91 against a budget of 74). The files make the target statement precise; they do not prove (D)."
- D2.e24 (L1275-1278) Verdict 10: "A rung's bound is not the machine's F." Exactness is set aside: "(D) at alpha = 3 is all that is claimed, and all that the route needs".

#### g. CONSTRUCTION ARGUMENTS (stretch 2)

- D2.g13 (L628-630) "equivalence of start-anchored and anywhere-in-walk runs holds because a shifted start is another (r, ph) pair". Used to justify the table; runs to the end.
- D2.g14 (L701-709) Both literal letters and padded letters meet the floor (`2 * u <= q - 2 * u`, `2 * u <= q`), so "`Q_j <= F + q'` at every depth gives (D) for every floor-respecting word of every length - NO k_win, NO fuel, NO word list in the statement". Stops at the two hypotheses of `merged_le_of_qual_flat_all` (`hQ`, `hflat`, L693-695): the bounds `Q_j <= F + q'` must be supplied per machine.
- D2.g15 (L742-749) At machine 19 the flatness half "is discharged by the kernel scan, and the ONLY remaining hypothesis is the word's shallowness". Stopped at L746: "A deep word (l >= 3) is not covered". Removed in round 21 (D2.g19).
- D2.g16 (L789-793) "every new gap is a window sum of old gaps whose interiors are q'-killed, hence residue-qualifying". Carried out in MergeLaw (L832-845): interior gaps are `0`, `2u` or `q - 2u` mod `q` (`interior_gap_mod`), hence `>= 2u` (`floor_of_mod`), hence the merged window is qualifying and bounded by `max F2 Qmax` (`newgap_le_max`). Runs to the end as an abstract two-machine statement; stops at its inputs: `SpectrumBound` / `QualBound` instances "which the per-machine scans provide" (L847-848).
- D2.g17 (L859-873) Two teeth: a gear's kills sit on residues `u` and `q - u`, so consecutive kills are at spacing `2u` or `q - 2u`, alternating ("pairs sum to q'"); any two kills are at least `2u` apart (T4); `k` kills need span `>= 2u(k-1)` (T5). Runs to the end, "every gear" (`gear_side`: `0 < u and 4*u < q` for `q >= 5`).
- D2.g18 (L886-888) "`seek_next` proves the walk computes `nextOp` exactly (fuel 25 suffices by round 20's `gap_le`), so the chain IS the consecutive openings." Runs to the end.
- D2.g19 (L906-912) (D) at machine 19 for every word length: "depths 2-5 flat under 48 by the kernel ladder, F_5 = 47 needing no qualifying constraint at all; depths >= 6 empty by `no_big_run`". Runs to the end at this one machine; "Only the letter floor remains - and `Machine23.lean` discharges even that."
- D2.g20 (L926-935) "every machine-23 gap is a merged window of machine 19, its interiors killed by gear 23's teeth, hence residue- and size-qualifying, hence <= max(F2, max_j Q_j) = 47." Runs to the end for the step 19->23 (`D_at_19_23`, no hypotheses). "No machine-23 period scan was needed - the merge law replaced a 37.2M scan".
- D2.g21 (L1034-1037) "the point of a rung is that the merge law reaches the next machine without seeing it" (`g19_le_of_17` from machine 17's scan alone). Runs to the end for the four scanned steps; above them it stops at L1057-1058: "Above the scannable range, hypothesis-explicit instantiations with the census values named in the statement".
- D2.g22 (L1084-1086) "Each scan's FIRST check is `o1 <= F`, which re-derives `F_1` from the same walk and is what makes the fuel provably sufficient". Runs to the end.
- D2.g23 (L1164-1166) "`window_depth_unique` IS Lateral's one-line bijection (\"every opening pair at lag g is the endpoint pair of exactly one window\") ... no machine, no arithmetic, just strict monotonicity." Stops at verdict 11 (L1279-1283): "`depth_partition` counts window STARTS in an index range; `depth_sum_at_13` counts openings in a SLOT range. Relating them needs ... `opSeq (n + 1485) = opSeq n + 5005`".
- D2.g24 (L1178-1184, L1207-1209) "(D) holds IFF a POTENTIAL `h` exists satisfying three ONE-STEP, ONE-OPENING inequalities"; kernel-checked in one direction: "a potential CERTIFIES the bound, at every chain length, by one induction." Stops at L1287-1293 (the converse and the Kleene identity not formalised) and at L1242-1244: "What is NOT known, and what Constructor's negative at 29->31 is about, is a potential valid at every machine at once."
- D2.g25 (L1229-1242) The tail function is a potential wherever qualifying runs are bounded: "three floor gaps in a row force the fourth not to qualify, so the tail terminates"; "at any machine whose qualifying runs are bounded - which is exactly what `Q_J = 0` says ... the TAIL FUNCTION unfolded to depth `J-2` IS a potential, (C2)'s deepest branch is the `Q_J = 0` refutation, and (C3)'s cases are the machine's own spectrum ladder." Stops at L1242-1244 (per machine only; `Q_J = 0` itself comes from the scan).
- D2.g26 (L1248-1260) "THE MERGE LAW IS ONE-STEP. R39 consumes an `F_2` and a qualifying spectrum of the OLD machine and produces a bound on the NEW machine's single gaps - which is not of the form the next rung needs"; "a depth-j window of machine 23 relaxes to a machine-19 window with `j - 1` unconstrained interior points, and the loss compounds linearly in j". Stops at L1259-1260: "each rung needs its own scan."
- D2.g27 (L1266-1274) The marked qualifying spectrum: "`Q_j(new) <= Q^[j](old)` by construction, and `Q^[j]` is scannable at the OLD machine, so it would make the ladder chainable from one scan." Stops at L1271-1274: "Measured obstruction: the relaxation forgets WHICH openings the new gear kills, and the estimates above say the loss already exceeds the budget at `j = 2`. Worth one census (Mechanic or Constructor) before anyone formalises it."

### Document 2, stretch 3: lines 1349-2189 (rounds 23, 24)

#### a. OBJECTS (stretch 3)

- D2.a39 (L1368-1373) Step labels: "the step everyone had been calling \"23->29\" in the failure discussion is 29->31 (budget `F(29) + 31 = 74`); both objects are indexed by their OLD machine, 29 for Constructor's abstraction and 23 for the marked spectrum, so one step carried two names."
- D2.a40 (L1378-1398) Marked qualifying spectrum `Q^[J](old)` as computed: table of exact `Q_J(new)`, Mechanic's published row and the corrected row at five steps (11->13, 13->17, 17->19, 19->23, 29->31), J = 2..7.
- D2.a41 (L1428-1430) Constructor's SANDWICH LEMMA: "`Q_J(new) <= Q^[J](old) <= max_{j<=J} Q_j(new)`, hence `max_J Q^[J](old) = max_J Q_J(new)` always".
- D2.a42 (L1450-1459, L1470-1472) Machine 23 / 29 enumerations: `opSeq23`, `g23`; "gear 29's teeth are {5, 24} (6 * 5 = 30 = 29 + 1)", `Killed29 k := k % 29 = 5 or k % 29 = 24`, `Exposed29 k := Exposed23 k and not (29 | Census.lo k) and not (29 | Census.hi k)`, `g29`; machine 29's period `1,078,282,205 = 37,182,145 * 29`.
- D2.a43 (L1484-1511) Covering certificate (`proofs/CoveringCert.lean`): `ywList` (37 weights), `totY`, `S bq r` ("single-gear sum"), `PP bq r5 rq` ("pair sum"), the `kounias` cut, `cover_bound`, `no_cover`; "`F(19) <= 37 = F(17) + 19` from THIRTY-SEVEN INTEGERS, with no period of machine 19 built".
- D2.a44 (L1548-1564) Potentials `h11` (floor 4, unfolds <= 4), `h13` (floor 6, <= 3), `h17` (floor 6, <= 5): each "machine's qualifying tail"; table of rung / potential / floor / tail depth / budget.
- D2.a45 (L1583-1594) Phase factorisation of machine 23's period: "`1,616,615 * 23`, so scan the 323 slices machine 19 ALREADY uses, each with an inner 23-fold loop over the gear-23 PHASE `g = k % 23`"; the `chain23` Bool.
- D2.a46 (L1614-1617, L1931-1938) Position index: "`w19 a b c d e f k` = the k-th machine-19 opening after the base, which is `g`-free for literal `k` and therefore shared"; in round 24, `nsurv` / `NS` "steps forward until it finds a position whose opening survives gear 23, and survival at offset `t` is the two-comparison test `(g + t) % 23 not in {4, 19}`"; `W x k`, `qokIdx`, `qsliceIdx`.
- D2.a47 (L1629-1638) Constructor's `A_4`: "state = last three GAP VALUES, phase-free, 14,368 states / 3,513 edges at m29, exact at all seven scannable steps", with edge relation "this 4-tuple of consecutive gaps is REALISED in the period"; the proposed theorem shape `D_of_A4 (E) (hE) (hlp : longest path over E <= 58)` (L1703-1704).
- D2.a48 (L1640-1642) Constructor's machine-free quantities `MF_3 mod 35`, `MF_3 mod 385`, `MF_4 mod 35` (used here without definition).
- D2.a49 (L1716-1751) Consistent (phase-tied) covering certificate: "KEEP THE PHASES UNDER ONE QUANTIFIER ... `sum y <= max over PHASE TUPLES of [ S_5(r5) + sum_j (S_j(rj) - P_j(r5,rj)) ]`", "the `k = 5` STAR case of marginal consistency".
- D2.a50 (L1815-1816) The LP thread's rung-ratio row `B(y)/F(y)` = 2.29, 1.82, 1.56, 1.48, 1.41, 1.47, 1.28, 1.08, 1.42.
- D2.a51 (L2083-2103) `research/lean_babysitter.py`: keeps at most `MAX_RUN` (=2) `lean.exe` workers running and suspends the rest, scaling by available RAM.
- D2.a52 (L2052-2064) `DryScan2.lean`: an unregistered dry file containing `axiom qsliceIdxAll ...` ("the slice assembly STUBBED").
- D2.a53 (L2136-2147) Mechanic's dictionary-transfer superset (`research/dict_transfer.py`): "a window of M+q' is an M-window plus one free phase, kills decided by partial sums mod q', so walking machine M's dictionary in its order-m closure yields a certified SUPERSET of machine (M+q')'s m-tuple dictionary WITH NO SCAN".
- D2.a54 (L2148-2152) Constructor's "`A_5(23)` survivor closure = 55" and "the survivor identity at 11->13, a finite max-plus closure equal to 16".
- D2.a55 (L2153-2158) Lateral's m13 covering dual ("weights over a 793-row system with denominator 2081") and "**LP(MF) = closure at one step**, a longest-path duality over an explicit integer digraph".

#### b. EXACT LAWS (stretch 3)

- D2.b43 (L1383-1402) "THE CORRECTED MARKED SPECTRUM EQUALS THE EXACT `Q_J(new)` IN ALL 30 ENTRIES OF ALL FIVE STEPS." Measured (Python, full periods); 30 entries, 0 exceptions.
- D2.b44 (L1404-1412) Diagnosis of the published marked-spectrum table: `research/marked_qspec.py` "never checks that the interiors AFTER the last mark are killed"; "Re-running MY code with that one check disabled REPRODUCES THE PUBLISHED ROW DIGIT FOR DIGIT at every step (16/23/23/0, 25/28/32/33, 31/35/38/38, 39/50/50/55/60/0)". Measured.
- D2.b45 (L1415-1423) Corrected values: at 19->23 "published `max_J Q^[J](19) = 60 <= 63`, corrected also 60"; at 29->31 published `Q^[J](23) = 55 65 68 85 73 73` (max 85, budget 74), corrected "over machine 23's full 37,182,145-slot period (7,952,175 openings, 191 s) gives **`55 65 68 71 71 71`, `max = 71 <= 74`**". Measured.
- D2.b46 (L1425-1430) Sandwich lemma. Status as written: "Constructor ... proved the SANDWICH LEMMA"; not kernel-checked in this lane (open target, L1695-1701).
- D2.b47 (L1450-1453) Machine23Q.lean: `opSeq23_strict_mono`, `windowSum_g23`, `opSeq23_surj`. Kernel (round 23, "no new scan").
- D2.b48 (L1460-1475) Machine29.lean: `killed29_iff`, `merge_alphabet` (two kills of gear 29 within 34 are at distance 10, 19 or 29; `[propext, Quot.sound]`, L1357), `g29_le` and `D_at_23_29` as conditionals on exactly two hypotheses (`SpectrumBound g23 2 39` and `QualBound g23 5 j 60` for `j >= 3`). Kernel.
- D2.b49 (L1477-1482) Verified over the full machine-23 period (second independent run): "`F_1..F_8 = 34, 39, 50, 58, 65, 77, 83, 88`; `Q_j(23; 10) = 39, 43, 50, 55, 60, 0` for `j = 2..7`; longest run of gaps `>= 10` is 4. Criterion `max(39, 60) = 60`, budget 63, margin 3." Measured.
- D2.b50 (L1495-1519) CoveringCert.lean: `tot_eq` (`totY = 9757`), `S5_le` ... `S19_le` (six), `P7_ge` ... `P19_ge` (five), `cert_signs` (`3905+2796+1821+1648+1204+1115 < 9757 + (1101+552+548+276+272)`, NO AXIOMS), `kounias`, `cover_bound`, `no_cover`, `no_37_run`, `F19_le_37`, `D_17_19_lp` (`g19 n <= 18 + 19`). Kernel. "the 17->19 rung of the (D) ladder now has TWO kernel proofs whose only common ancestor is the definition of the machine."
- D2.b51 (L1521-1532) Facts about the 17->19 certificate: "supported on ONE distinguished gear" (all 37 nonzero dual weights on rows `(i, 5)`; "The 222-row, 7-pair LP optimum uses 37 rows and 5 pairs"); "a palindrome, `y_i = y_{36-i}` exactly"; "Scaled to integers (common denominator 1101) it reads `12489 < 9757 + 2749`, margin 17 out of 12489 = 0.14%".
- D2.b52 (L1548-1574) PotentialLadder.lean: `h11_C1/C2/C3`, `h13_C1/C2/C3`, `h17_C1/C2/C3`, `D_of_word_11` (`<= 7 + 13`), `D_of_word_13` (`<= 11 + 17`), `D_of_word_17` (`<= 18 + 19`), `potential_ladder`. Kernel. "(C2) holds with EQUALITY in every branch at every machine"; "THE TAIL DEPTHS DO NOT GROW WITH THE MACHINE: 4, 3, 5, 4."
- D2.b53 (L1591-1602) `chain23` "is true at all 7,952,175 machine-23 openings" (simulated exhaustively, two implementations). Measured kernel cost on mini-slices: 0.7 s / 1.0 s / 12 s; "a real 5005-tuple slice is ~420 s and the 323 slices are ~38 h sequential".
- D2.b54 (L1608-1613, L1655-1661, L1787-1795) Kernel term sharing, measured: "23 identical iterations cost 1x, 23 nearly-identical ones cost 21x"; at `cert17` "only 53 distinct `S` sums and 240 distinct `P` sums are ever evaluated". "The rule of thumb is about DISTINCT sub-computations, not about the quantifier's range".
- D2.b55 (L1625-1628) Verdict 14 arithmetic: "`2 * 34 = 68 > 63` (and with round 21's `g23 <= 47` it is 94)".
- D2.b56 (L1630-1633, L1640-1642) Quoted from Constructor: `A_4` "exact at all seven scannable steps"; "MF_3 mod 35 = MF_3 mod 385 = MF_4 mod 35 at all seven steps, 15/31/47/111/105/125/211 against budgets 20/28/37/48/63/74/95". Measured by another lane.
- D2.b57 (L1754-1785) CoveringCert2.lean: `cert13` (`... < 22`, over 5,005 tuples), `cover13`, `no_20_run`, `F13_le_20`, `D_11_13_lp` (`g13 n <= 7 + 13`), `cert17` (`... < 94`, over 85,085 tuples), `F17_le_28`, `D_13_17_lp` (`g17 n <= 11 + 17`), `lp_ladder`. Kernel (1334 jobs). Table L1774-1777: widths 20 / 28 / 37; sums 22 / 94 / 9757; max over tuples 21 / 92 / 9740; margins 1 / 2 / 17. "Both new ones are PALINDROMES again." "20 integers, EIGHTEEN 1s".
- D2.b58 (L1722-1725) The LP thread's finding, quoted: restoring marginal consistency "at degree 2 closes 11->13 and 13->17, which no amount of DEGREE does (at machine 13 the inconsistent relaxation is feasible at degree 2, 3 AND 4)".
- D2.b59 (L1803-1806) "`F(29) = 43`, not 46." Correction adopted from the routing.
- D2.b60 (L1807-1814) "23->29 is VACUOUS at degree 2 (the uniform product measure is a global distribution, hence feasible for the CONSISTENT relaxation too)"; "The covering vehicle's honest range is 7->11 .. 17->19, with 19->23 undecided." Attributed to the LP-duality thread.
- D2.b61 (L1815-1820) Rung-ratio row and the lane's margins "4.5%, 2.1% and 0.14% at the three rungs".
- D2.b62 (L1871-1897, L1899-1914) Machine23Scan.lean (round 24, 1372 jobs): `qsliceIdxAll` (`[propext]` alone), `qokIdxAll`, `W_eq`, `next23_step`, `chain_facts23`, `spectrum23_one` (`F(23) <= 34`), `spectrum23_two` (`F_2(23) <= 39`), `qual23_all` (`QualBound g23 5 j 60`), `D_23_29` (`Machine29.g29 n <= 34 + 29`, "NO HYPOTHESES"), `g29_le_60`. Kernel. "THE FIFTH RUNG OF THE (D) LADDER, HYPOTHESIS-FREE" (L1845-1846).
- D2.b63 (L1921-1929) Coverage arithmetic: "17 modules x 19 slices = 323 slices; 323 slices x 5,005 machine-19 tuples = 1,616,615 CRT tuples; x 23 gear-23 phases = 37,182,145 = 5*7*11*13*17*19*23 ... each residue once. The openings inside it number 3*5*9*11*15*17*21 = 7,952,175, and the chain Bool is true at every one."
- D2.b64 (L1940-1947) Sized in numpy over the full period: "at most 4 machine-19 positions separate consecutive machine-23 openings, so fuel 5 never reaches the sentinel"; `F_1..F_6(23) = 34, 39, 50, 58, 65, 77`. Measured; the fuel fact is also certified inside the scan ("THE SCAN CERTIFIES ITS OWN FUEL").
- D2.b65 (L1956-2010) Measured A/B on one slice (e=16, f=18): position-indexed 65 s / 81 s, 5.38 GB; offset-walk ">= 1,780 s" (aborted), 8.80 GB; "per-slice speedup is >= 22x"; whole scan "3 h 36 min" at MAX_RUN=2; "~5 GB per lean worker, so the parallelism budget is 2 on this box".
- D2.b66 (L2031-2051) Verdict 17 arithmetic: `1,078,282,205 = 37,182,145 x 29`; outer index "37,182,145 / 5,005 = 7,429 slices"; "At this round's MEASURED 65 s per slice that is a FLOOR of 134 h, and ~170 h once the inner loop is 29-fold". (The later target list at L2178 says "measured dead at ~610 h for the next rung".) Correction: round 23's "7,434 slices" is 7,429.
- D2.b67 (L2136-2165) Quoted from other lanes: Mechanic's superset at 29->31 "715,697 rows, containment proved by construction and verified exhaustively"; Constructor's "`A_5(23)` survivor closure = 55" giving "`F_2(29) = 55`"; survivor identity at 11->13 "equal to 16"; LP thread's operation counts "562 / 1,456 / 3,303 / 8,179 ops vs 464 / 2,868 / 9,091 / 25,413". Not checked in this lane ("None was actioned", L2132).

#### c. UNEXPLAINED REGULARITIES (stretch 3)

- D2.c16 (L1400-1402) The corrected marked spectrum equals the exact `Q_J(new)` entry by entry, 30 of 30 entries at five steps. The mechanism cited (the sandwich lemma, L1428-1430) is stated for the maxima: "hence `max_J Q^[J](old) = max_J Q_J(new)` always". No separate statement is given for entrywise equality.
- D2.c17 (L1523-1528) The 17->19 covering certificate "is supported on ONE distinguished gear" (gear 5; "the Kounias cut is used with `k = 5` at every position and never with any other"). No mechanism given.
- D2.c18 (L1529-1530, L1779) Certificates at 11->13, 13->17 and 17->19 are all palindromes. One line of mechanism is given: "the machine's mirror symmetry `k -> -k` appearing in the dual".
- D2.c19 (L1775, L1781) The 11->13 certificate is "20 small integers, eighteen of them 1". No mechanism given.
- D2.c20 (L1566-1574) "(C2) holds with EQUALITY in every branch at every machine" and "THE TAIL DEPTHS DO NOT GROW WITH THE MACHINE: 4, 3, 5, 4." Four machines, zero exceptions; no mechanism given.
- D2.c21 (L1477-1482, L1890-1891) Machine 23: longest run of gaps `>= 10` is 4 (`Q_7 = 0`), and the criterion margin at 23->29 is 3; with D2.c9 and D2.c10 this extends "every machine has a `J` with `Q_J = 0`" and "criterion <= budget" to the fifth rung. Kernel-checked at this machine (`chain_facts23`, `D_23_29`); no mechanism given.
- D2.c22 (L1418-1423) After correction the marked spectrum also clears the budget at 29->31 (71 <= 74, margin 3). Measured; no mechanism.
- D2.c23 (L1640-1642) "MF_3 mod 35 = MF_3 mod 385 = MF_4 mod 35 at all seven steps". Seven steps, zero exceptions, reported from Constructor; no mechanism given here.
- D2.c24 (L1632) `A_4` (state = last three gap values) is "exact at all seven scannable steps". Reported from Constructor; no mechanism given here.
- D2.c25 (L1943-1945) "at most 4 machine-19 positions separate consecutive machine-23 openings". Full period, zero exceptions; no mechanism given.
- D2.c26 (L1815-1820) The covering certificates' margins shrink 4.5%, 2.1%, 0.14% across three rungs, "exactly as that row [B(y)/F(y)] predicts". The row itself (2.29 ... 1.42) is given as data.

#### d. OWNER'S WORDS (stretch 3)

No sentence is attributed to the human. Rules are cited without an author:

- D2.d1 (L2008-2010) "The global memory rule (\"total <= 16 cores, memory is the binding constraint\") is right in general; this is its concrete value for Lean kernel scans." Author of the rule not named. Followed through: the round measured "~5 GB per lean worker, so the parallelism budget is 2 on this box" (L2006-2008) after "~10.75 h of six-way parallel building produced ZERO completed modules" (L2078).
- D2.d2 (L1265, L1602, and the recurring line "Every job the round launched finished before this write-up", L822-823, L1004-1005, L1359-1360) "job-completion rule". Author not named. Followed: the machine-23 scan was "Deliberately not started (job-completion rule)" in round 22 and judged "not honestly startable under the job-completion rule" in round 23; it was run to completion in round 24.
- D2.d3 (L1977, L2115) "MECHANIC'S STANDING RULE 17" ("the log line dates the wrapper, not the job"). A lane rule, not the human's.

#### e. CLOSINGS (stretch 3)

- D2.e25 (L1362-1366, L1578-1624) Verdict 13: the 23->29 rung's scan "IS NOT ROUND-SCALE ON THIS MACHINE". Closed in round 23 on measured kernel cost ("~38 h sequential, ~13 h at the 2-3 parallel targets"); not one of (i)-(iv). Reopened and completed in round 24 (L1844-1846, L2187-2188).
- D2.e26 (L1414-1423) Mechanic's published verdict that the marked spectrum "buys EXACTLY ONE RUNG" (fails at 29->31 with max 85 against 74). This earlier closing is REVERSED by recomputation, class (i) against the closing: "`55 65 68 71 71 71`, `max = 71 <= 74` - the rung is NOT lost by this route, and the J = 5 entry that carried the whole verdict was the DP artefact."
- D2.e27 (L1625-1628) Verdict 14: `F_2(23) <= 63` from the single-gap bound by doubling. Class (i): "`2 * 34 = 68 > 63` (and with round 21's `g23 <= 47` it is 94)."
- D2.e28 (L1629-1639) Verdict 15: kernel-checking `A_4`'s soundness at machine 29. Closed on size: "Realisability is a full-period claim about machine 29 - 1,078,282,205 slots - so the edge set cannot be certified in the kernel by any method now in the lane." Not one of (i)-(iv); reshaped as a hypothesis-explicit target. Later softened at L2136-2147 (Mechanic's superset "discharges `hE` without the 1.08e9-slot realisability claim that made verdict 15 a negative").
- D2.e29 (L1639-1642) A machine-free bound via Constructor's `MF`. Class (i), quoted: "Constructor's own machine-free result in the same report is a NEGATIVE (MF_3 mod 35 = MF_3 mod 385 = MF_4 mod 35 at all seven steps, 15/31/47/111/105/125/211 against budgets 20/28/37/48/63/74/95)."
- D2.e30 (L1799-1800) "The thread's fourth rung, 7->11, was not stated (it is the cheapest and least interesting)." Dropped with that reason.
- D2.e31 (L1807-1814, L1830-1831) Round-23 open target 4 ("a level-2 covering certificate at machine 23 at width 63") "WITHDRAWN, refuted by the LP-duality thread". Class (ii) by citation, with the argument in one parenthesis: "23->29 is VACUOUS at degree 2 (the uniform product measure is a global distribution, hence feasible for the CONSISTENT relaxation too), so \"consistency buys WIDTH, not MACHINES\"".
- D2.e32 (L1965-1971) The round-23 offset-walk encoding (`qslice23`). Replaced on measurement: ">= 1,780 s (ABORTED, unfinished)" against 65-81 s.
- D2.e33 (L2014-2030) Verdict 16: "A_4 AT 29->31 IN THE HYPOTHESIS-EXPLICIT SHAPE WAS NOT STARTED." Stated as "a not-attempted, not a will-not-close"; reason: "the round was consumed by item (1) ... and the agent was killed by an API limit before reaching item (2)".
- D2.e34 (L2031-2047) Verdict 17: "THE 23->29 RUNG'S SCAN IS NOT REUSABLE AS A TEMPLATE FOR 29->31 ... **The per-rung scan vehicle ends here.**" Closed on measured cost ("a FLOOR of 134 h, and ~170 h"; L2178 "~610 h"); "This is a measured verdict, not a judgment." Not one of (i)-(iv).
- D2.e35 (L2074-2082) Six-way parallel build. Closed on measurement: "~10.75 h of six-way parallel building produced ZERO completed modules".
- D2.e36 (L2132-2134) Four cross-lane offers: "None was actioned - the round ended at item (1)". Offers 1 and 2 are carried into the final target list (L2169-2181); offers 3 (Lateral's m13 covering dual, "LP(MF) = closure at one step") and 4 (LP-duality thread's composed certificates) are not in that list. Class (v) for offers 3 and 4: no reason given beyond the ordering "by this lane's judgment of value per line".
- D2.e37 (L609-612 versus L787-807 and all later lists) "CRT collapse / single-cycle reduction" is open target 4 at the end of the compacted section and is absent from every target list from round 20 on. Class (v): no reason given. (The round-24 position-index encoding is a different construct.)

#### g. CONSTRUCTION ARGUMENTS (stretch 3)

- D2.g28 (L1404-1409) What a marked window must satisfy: the feasibility search "never checks that the interiors AFTER the last mark are killed. So it accepts windows whose tail contains an opening that is neither marked nor killed - a configuration the definition forbids." Runs to the end as a diagnosis (reproduced digit for digit, L1409-1412).
- D2.g29 (L1425-1439, L1695-1701) Sandwich: "a sound relaxation CANNOT report 85"; "`Q_J(new) <= Q^[J](old) <= max_{j<=J} Q_j(new)`"; "The `<=` half ... is a one-line relaxation argument. The `>=` half is the content" - "extend a relaxed window to the nearest survivor on each side" (L1699-1700). Stops at L1695-1701 / L2175-2179: not formalised in this lane; "With it the marked spectrum supplies EVERY rung from the OLD machine's period".
- D2.g30 (L1470-1482) The 23->29 rung: "Everything else is discharged: machine 29's own opening enumeration ..., the teeth, the containment `Exposed29 -> Exposed23`, machine 23's enumeration completeness, and the merge-law wiring"; "the 23->29 merge letters are exactly `{10, 19, 29}`, all at or above the floor `2u'' = 10`." Stopped in round 23 at L1474-1475: "\"`F_2(23) <= 39` and `Q_j(23; 10) <= 60`\", both decidable." Completed in round 24 (D2.b62).
- D2.g31 (L1500-1519) Covering certificate: if 37 consecutive slots were all covered by the six gears (`hcov`), the Kounias cut at each position gives `totY + (pair sums) <= (single-gear sums)` (`cover_bound`), which the certificate arithmetic `cert_signs` contradicts (`no_cover`), so every 37-run contains an opening (`no_37_run`), so `g19 n <= 37`. "depend on NOTHING except the certificate arithmetic and `Machine19.exposed19_iff` (the definition of an opening as a CRT tuple)". Runs to the end at 17->19. The vehicle stops at L1807-1814: "23->29 is VACUOUS at degree 2 ... The covering vehicle's honest range is 7->11 .. 17->19, with 19->23 undecided. It cannot reach the rung my scan is for."
- D2.g32 (L1733-1751) Where the relaxation loses: bounding each block separately "lets gear 5 use one phase in `S_5` and a different one in the pair minima. That IS the missing consistency"; fix: "KEEP THE PHASES UNDER ONE QUANTIFIER ... only gear 5's marginal is tied, because every row of the certificate uses gear 5 as its distinguished event". Runs to the end at 11->13 and 13->17 (`cert13`, `cert17`).
- D2.g33 (L1566-1574) Potential at every scanned rung: "(C2) ... its deepest branch is always exactly that machine's `no_big_run`; (C3)'s cases are always that machine's own spectrum ladder, with the DEEPEST case at machines 11 and 17 supplied by the CONDITIONAL rung of `chain_facts`". Stops at L1573-1574: "Each is a separate finite object; a potential valid at every machine at once is still not known."
- D2.g34 (L1583-1587, L1604-1605) "machine 23's period is `1,616,615 * 23` ... This is EXACT - not the marked relaxation - because for a fixed machine-19 tuple the phase is the only remaining freedom"; "gear 23 kills only 2 of 23 phases at any one opening". Stopped in round 23 at the kernel cost (L1600-1602); completed in round 24.
- D2.g35 (L1608-1624) What a kernel term can share: "the walks after the first hop are not identical - they are indexed by `g` even where they compute the same number - and a pure term-rewriting kernel has no way to say \"evaluate once, then branch\""; "the corrected marked spectrum does NOT remove this: it replaces the phase quantifier by a phase MAXIMUM, which in a functional kernel encoding still costs one walk per phase."
- D2.g36 (L1625-1628) "The depth-2 fact genuinely needs its own scan; there is no free ride from the single-gap bound." Stops there.
- D2.g37 (L1815-1820) "a certificate vehicle must be NEAR-TIGHT at every step, so any bound whose gap grows with the machine stops proving rungs long before it stops proving anything."
- D2.g38 (L1931-1954) Round 24 bridge: "machine 23's openings are machine 19's openings off gear 23's two teeth, so the k-th machine-19 opening after a base is a machine-23 opening exactly when its offset avoids the teeth mod 23, and `NS` steps to the next position where it does." With `w19` "INDEXED BY POSITION ... all 23 phases reduce the SAME closed term". Runs to the end (`next23_step`, `D_23_29`).
- D2.g39 (L1940-1947) "THE SCAN CERTIFIES ITS OWN FUEL ... Each opening's clause is preceded by its position check `p_i <= p_(i-1) + 5`, which is literally \"`nsurv` did not reach its sentinel\"." Runs to the end.
- D2.g40 (L2031-2047) "The position-index fix does not repeat, because its saving came from sharing ONE machine-19 walk across 23 phases and that walk gets ~23x longer at the next machine. **The per-rung scan vehicle ends here.** Everything past 23->29 must come from the sandwich lemma (which supplies every rung from the OLD machine's period) or from a certificate over a bounded-state abstraction." Stops there.
- D2.g41 (L2136-2147) Mechanic's transfer: "a window of M+q' is an M-window plus one free phase, kills decided by partial sums mod q', so walking machine M's dictionary in its order-m closure yields a certified SUPERSET ... Superset edges keep the max-plus closure sound, so this discharges `hE`". Stops at L2132-2133: "None was actioned".

### Document 2: f. LOOSE ENDS (whole document, lines 1-2189)

Open at the last line of the document (final target list, L2167-2189):

- D2.f1 (L2169-2174) "A_4 / A_5 as a longest-path certificate, on MECHANIC's transferred edge set" - top target; not started (verdict 16, L2014-2016: "there is nothing on disk").
- D2.f2 (L2175-2179; first named L1695-1701) "The SANDWICH LEMMA, formalised (Constructor R51)" - "the ONLY route past 23->29 that does not need a per-rung scan"; not formalised.
- D2.f3 (L2180-2181) "The survivor identity at 11->13 ... the first Lean statement of the generator." Not done. (The Kleene identity and the converse of the potential form were left unformalised at L1287-1293.)
- D2.f4 (L2182; first named L1279-1285, L1338-1339) "The depth-sum glue at m13" (`opSeq (n + 1485) = opSeq n + 5005`). Listed "unchanged" in rounds 22, 23, 24; not done.
- D2.f5 (L2183-2186; first named L804-806) "Harvester's paired-Holt coef rung (5005 -> 85085)". Listed "unchanged" in every list from round 20 to round 24; not done.
- D2.f6 (L2189) "Housekeeping: delete `proofs/DryScan2.lean`" - a file containing an `axiom` left in `proofs/` (L2063-2068).

Named earlier and not picked up by anything later in the document:

- D2.f7 (L609-612) CRT collapse / single-cycle reduction, "The named construct for pushing past machine 23". Never used (D2.e37).
- D2.f8 (L807) "Constructor's renewal-ladder validity (finite IE + CRT, per step)". Not mentioned again (D2.e18).
- D2.f9 (L1242-1244, L1573-1574) "a potential valid at every machine at once is still not known." Stated twice; no target in any list addresses it directly.
- D2.f10 (L1065-1069, L849-851) `D_at_37_41` is hypothesis-explicit (assumes `F_2(37) = 90`, `Q j <= 91`); "R39 is now DECIDED at 37->41". The 37->41 hypotheses are never discharged and the step is not mentioned after round 22. Likewise the steps 29->31 and 31->37 have no rung statement in the kernel.
- D2.f11 (L604-605, L467-469) "Contingent on mechanic's two halves surviving at machines 31/37/41" (`k_win <= 3`, `F_4 <= F + q'`). The outcome of that test is not recorded in this document.
- D2.f12 (L1813-1814) Covering vehicle: "with 19->23 undecided". Not picked up.
- D2.f13 (L1799-1800) The LP thread's rung 7->11 "was not stated". Not picked up.
- D2.f14 (L2153-2165) Cross-lane offers 3 and 4 (Lateral's m13 covering dual and "LP(MF) = closure at one step"; the LP-duality thread's smaller composed certificates). Recorded "as round-25 input"; absent from the final target list.
- D2.f15 (L976-977, L988-989) "Machine 23 exact certificate (F, F2, F4) if the route wants exactness rather than bounds." Round 24 gives upper bounds `F(23) <= 34`, `F_2(23) <= 39` in the kernel (L1892-1893); realised-witness (exactness) theorems and `F_4(23)` are not stated.
- D2.f16 (L277-278) "a Nat.find variant would make it [`n2_packing`] choice-free if ever needed." Not picked up.
- D2.f17 (L1913-1914) "I did not trace which mathlib lemma introduces them [the standard three axioms above the scan], so no cause is claimed here." Not traced.
- D2.f18 (L1529-1530) "the machine's mirror symmetry `k -> -k` appearing in the dual" - noted as the reason for the palindromes; nothing later uses the symmetry (for example to halve a certificate or a scan).
- D2.f19 (L2024-2025) "round 25 should take their offers rather than rebuild the input". Round 25 is not in this document.

Document 1 loose ends that this document picks up: D1.f14 (word-list enumeration) at L624-666; D1.f15 (wire `merged_le_of_shallow` to a machine) at L711-749; D1.f16 (machine 19 scan) at L711-753; D1.f12 (`F_j` ladders, by a different encoding) at L897, L1095-1110. Document 1 loose ends not mentioned anywhere in this document: D1.f1 (`h(2) ≥ d`), D1.f2 (C2 prefix pigeonhole), D1.f3 (deletion-spacing law), D1.f4 (placement side of the X-equation), D1.f5 (tolerance lemmas), D1.f7 (`P(t) ≥ t − t/33`), D1.f9 (tier B/C at machine 17), D1.f11 (the round-14 stop).

---

## Document 3: docs/proof-search/archive/harvester-full-r1-19.md, lines 1-1381 (whole file)

Notes on what the file contains. Sections are numbered 1-21; the last round heading is "Round 17" (section 21, L1249). There is no section for rounds 18 or 19, although the file name says r1-19. Round cross-references inside the text do not always match the section headings: the section headed "Round 11" (L735) opens with "SELF-CORRECTION of round 13's chunk 2" (L739) for a result reported under the heading "Round 10" (L698-706); the section headed "Round 12" (L824) speaks of "my round-14 wording" (L849) and "My round-14 formula" (L877) for text under the heading "Round 11"; the section headed "Round 8" cites "ROUND-11 NEWS" (L522). Items below use the document's own headings and line numbers.

### a. OBJECTS

- D3.a1 (L3-6) The lane's mission and its meaning of "not reachable": "statements weaker or adjacent to twin primes where this session's machinery yields actual results"; "\"not reachable\" always means \"not reachable with currently published methods\" - an imported corpus limit, stated as such, distinct from any event in the machine itself."
- D3.a2 (L10-21) C1 band statements (Legendre / Oppermann / Brocard): "a prime ... in every band. This is the team's own T1, the terminus of the layer-band descent"; tools "margin census (M(t) law, li-model to 0.1%), band tiling, exact censuses to 6.67e9 slots".
- D3.a3 (L26-28, L33-34) General gap `2d`: "the class count prod(q - r_q), r_q = 1 iff q | d - the Hardy-Littlewood factor from the blocking rule alone"; "the blocked-residue structure is isomorphic up to the q | d collapse".
- D3.a4 (L36-39, L135-145) Per-gap reduction: `SurvivorGap d y m` ("the gap-2d survivor predicate"); "{p : p, p+2d both prime} is infinite IFF every scale has a window (y, y^2] containing a gap-2d survivor of the gears <= y"; transfer law "an odd gear blocks both members of a gap-2d slot iff q | d (slot-cap generalised)".
- D3.a5 (L54-57) Goldbach window reduction: "if some n in (sqrt N, N - sqrt N) has n and N - n free of prime factors <= sqrt N, then N is a sum of two primes", converse exact on central representations.
- D3.a6 (L61-64) Quadruplets as "width-2 umbrellas"; alignment-count laws "p(x) = prod(q - 2 + 2x), positions with k consecutive exposed = prod(q - 2k) with exact validity condition q >= 6(k-1)".
- D3.a7 (L71-74) Overcount census: "machine overcount = SAME + PAIRSPLIT - CORR, with SAME = squarefree-product floor counting, PAIRSPLIT = the gap-graded split-class law"; "closed-form split representative x = (q'(b0 + iq) - 1)/6".
- D3.a8 (L80-87) g=2 pinning: for prime pairs (q, q+g) below y, `m0`; "only twin pairs have their split double-kill class pinned at depth u' <= (y+1)/6 in every window at every scale; all other gaps enter at depth ~P/(6g) conditionally on mod-6 alignment".
- D3.a9 (L91-93) Constant-2 fragile law: "fragile * pi_win / (twins * W1) -> 2".
- D3.a10 (L102-103) Universal double-onset bound `L0(y) <= 27129`.
- D3.a11 (L106-108) The `F(2,y)` table: "difference-2 paired-Jacobsthal values".
- D3.a12 (L166-167) "the one genuinely twin-specific object in the corpus is the phase vector +-u' (self-blocking at u' = round(q/6)) and its g=2 pinning".
- D3.a13 (L193-207) Twin pin: "the pair IS slot u = (p+1)/6: 6u-1 = p, 6u+1 = p+2"; split class `k = u mod p(p+2)`; mirror slot at `P - u`; product slot `kp = u(p+1)`, "where 6kp - 1 = p(p+2) exactly - the machine re-ingesting its own output".
- D3.a14 (L237-252) Slot-class primitives: `six_mul_class` ("{k : 6k = c mod m} is exactly one class mod m"), `card_class_Ico` ("THE FLOOR COUNT": `#{k in [1,t] : k = a mod m} = (t + m - a)/m`); SAME-side pair census; composite root law "Exactly once if it fits"; "acts at its own value".
- D3.a15 (L254-257, L475-476) `twin_pin_self_block`: "the machine is blind to its own pair"; the U-pin list ("the finite u'-pin list U in the round-4 master formula (n2 = B - U, U confined to the bottom y/6 slots)").
- D3.a16 (L282-296) PAIRSPLIT class: "the slots where q strikes the LEFT member and r the RIGHT (q | 6k-1, r | 6k+1) are exactly ONE CRT class mod qr"; `split_rep_twin_eq_pin`; `twin_split_count`.
- D3.a17 (L328-349) `twoSided_class` ("THE GENERAL BOTH-SIDED TERM"); the general CORR term "N(s_L, s_R; t) for coprime squarefree gear products (s_L, s_R), total >= 2 gears, sign (-1)^{#gears}".
- D3.a18 (L384-394, L425-432) Mark sets `M_q = {k : q | 6k-1 or q | 6k+1}`; the 26-term master identity "distinct + 12 pair side classes = 6 single side classes + 8 triple side classes".
- D3.a19 (L488-509) Covering-search objects: the maximal coverable run `M`, `F = M+1`; left-taut covering ("position -1 uncovered"); offsets `o`; "mirror-canonical o5 halving"; the `A(G)` mod-35 right-endpoint refinement.
- D3.a20 (L540-542) `AdjBlocked q o i`: "gear q at offset o blocks the ADJACENT pair {o, o+1} mod q".
- D3.a21 (L590-607) Literal chain for gap d: "an interleaved two-phase walk with PERIOD 70 mod 35"; exposed set `E_d` mod 35; walk step "u'_d(q') = least positive representative of +-e*6^{-1} mod q' (twin case: round(q'/6))".
- D3.a22 (L636-649) Halved coordinates: "position n, pair (2n+1, 2n+1+2e), gear q blocks n = 0, -e mod q, e = d/2 - the universal frame in which gear 3 is EXPLICIT"; frame-free literal chain: "a maximal run of CONSECUTIVE frame-admissible q'-kills ... all exposed to gears 5, 7".
- D3.a23 (L691-716) Word identity objects: merge/tier decomposition; "F(M+q') = max(F2(M), max over k>=2 tiers)"; frame letters; tooth alternation; the degenerate case `q' | e` ("gear q' has ONE tooth").
- D3.a24 (L749-762) Firing law for general d: teeth "A: n = 0 and B: n = -e (mod q')"; `g = 0 (mod q')` PADDED link (same tooth), `g = +-e (mod q')` LITERAL link (opposite teeth), otherwise ILLEGAL; "F(M+q') = max over LEGAL runs of span = o[i+k] - o[i-1] (k >= 0) from the OLD machine alone".
- D3.a25 (L780-786, L845-849) Padded-link cost and its units: "q' in SLOT units, 3q' in HALVED units, 6q' in MEMBER units"; for `3 | e` the cheapest padded link "costs exactly q'" (halved).
- D3.a26 (L858-864) Padding supply versus padded links: "that number is the SUPPLY (gaps of M equal to exactly q' ...), not the number of padded LINKS; a link additionally needs its endpoint on a tooth, which is 2/37 of the supply".
- D3.a27 (L889-898) `c_d` (padded cost: `6q'` or `2q'` in member units) and the count bound `p <= F(M+q') / c_d`.
- D3.a28 (L908-973) The five-part route for general d: (A) finite word list from a fixed modulus, (B) literal span, (C) padded count, (E) both-flanks-maximal exclusion, and "(D), the flank bound FS_max(w) <= F + (alpha/3)q' - span(w)".
- D3.a29 (L994-999) Budget measure `incr/q'` in halved (= adjacent) coordinates against `alpha = 2.5` and `3`.
- D3.a30 (L1079-1082) `F_d`, "the paired-Jacobsthal family"; labels N1 (universal Polignac cap), N2 (gear-3 non-adjacency for d = 0 mod 6), N3.
- D3.a31 (L1113) `GearSurvivor q e n` - "survivor of gear q in the separation-2e pattern".
- D3.a32 (L1156-1166) `h_2`: "h_2 (integer scale) = 2 x max_e F_e"; Ziller-Morack "h_2(n) = j_2(p_n#) as the max over ALL even differences", Conjecture 6 "h_2(n) < p_n^2 - p_n for n >= 3".
- D3.a33 (L1255-1263) Shape statistic "delta_q(e) = min(e mod q, q - e mod q) - the separation between gear q's two blocked residues 0 and -e"; delta-profile; "The twin difference has delta_q = 1 for EVERY gear".
- D3.a34 (L1322-1327) The y = 19 lift: "each of the top 60 differences carried through all 19 residues mod 19, i.e. 1140 targeted candidates".

### b. EXACT LAWS

- D3.b1 (L134-160) `proofs/Polignac.lean`, round 1: `prime_of_no_factor_le_sqrt`, `survivorGap_one_iff`, `slot_cap_gap`, `slot_cap_twin`, `survivorGap_iff_pair`, `gapPairs_infinite_iff_survivor_in_window (d)` ("THE per-gap iff"), `goldbach_of_survivor`, `goldbach_rep_of_survivor`, `survivor_of_goldbach_rep`. Kernel ("BUILDS CLEAN ... zero sorry", standard axioms). Checked first: "windowed iff for d in {0,1,2,3,5,6}, y in {13,23,47}, zero fails; Goldbach frame exact for all even N < 2000; slot cap exact for d < 20, q < 100" (L149-152).
- D3.b2 (L61-64) Alignment-count laws `p(x) = prod(q - 2 + 2x)` and `prod(q - 2k)` with `q >= 6(k-1)`: "already session-proven" (as stated). Measured alongside: "six quadruplets of the 47-window, 180504 at y=100003, share ~1.7% steady".
- D3.b3 (L72-74) Overcount = SAME + PAIRSPLIT - CORR: "verified exactly at three scales". Measured.
- D3.b4 (L81-85) "ONLY g = 2 has m0 = 0": "the CRT computation already verified on all 2850 pairs to 400". Measured; the own-slot uniqueness is kernel-checked in D3.b7.
- D3.b5 (L92-93) Fragile law: "exact to 0.43% at y=50021, Poisson-clean per gear band with the size-corrected form". Measured.
- D3.b6 (L103-104) "L0(y) <= 27129 for every y via Montgomery-Vaughan. Already proved in-corpus".
- D3.b7 (L193-223) Round 2: `twin_mod_six`, `twin_pin`, `twin_pin_le`, `twin_split_class_iff`, `twin_mirror_slot`, `twin_product_slot`, `own_slot_pin_gap_two`. Kernel. Checked first: "all 81 twin pairs to 3000 ... and the uniqueness scan over all prime pairs q < q' <= 400 (20 own-slot pins found, all g = 2): zero fails."
- D3.b8 (L237-266) Round 3: `six_mul_class`, `left_dvd_iff`, `right_dvd_iff`, `card_class_Ico`, `same_left_census`, `same_right_census`, `same_census_once`, `same_left_own_value`, `class_rep_unique`, `not_dvd_six`, `twin_pin_self_block`. Kernel (988 jobs). Checked first on "105 prime pairs (5 <= q < r < 60) ...: zero fails".
- D3.b9 (L282-316) Round 4: `split_class`, `split_rep_twin_eq_pin`, `twin_split_count` ("equal to 1 exactly on u <= t < u + p(p+2)"). Kernel. Checked first on "210 ordered prime pairs ...: zero fails"; "cross-consistent with Lateral's closed form (split_gap_law.py: g=2 has m0 = 0, b0 = 1, x = u')".
- D3.b10 (L328-369) Round 5: `twoSided_class`, `corr_triple_class`, `corr_triple_signed`, `six_coprime_prime`. Kernel (990 jobs). Checked first on "20 triples from {5..19}, all 3 role splits each (60 two-sided cases) ...: zero fails". Not formal: "the statement that the assembled signed sum equals the census overcount (Lateral verified it exact at every prefix at two scales)" (L353-355).
- D3.b11 (L380-415) Round 6: `three_sets_ie`, `three_preds_ie`, `three_gear_assembly`, `card_marks_eq`, `card_pair_inter_eq`, `card_filter_or_of_excl`. Kernel (992 jobs). Numerics: "overcount = sum(12 pair classes) - sum(8 triple classes) with EVERY term equal to its floor formula (... 4 gear triples x 6 window lengths, zero fails)".
- D3.b12 (L420-442, L466-473) Round 7: `card_triple_inter_eq`, `three_gear_master` (26 filter-card terms, "for any distinct odd primes q, r, s"). Kernel. Checked first: "5 gear triples x 5 window lengths to t = 5005 ...: zero fails". Polignac.lean = 44 theorems.
- D3.b13 (L490-496) Mod-3 endpoint law for the covering search: "M = 2 (mod 3) and F = 0 (mod 3) UNCONDITIONALLY. All thirteen known exact values comply (33..309, all = 0 mod 3)." Proved by argument in round 8; number-theory core kernel-checked in round 9 (D3.b16).
- D3.b14 (L497-502, L555-564) Left-taut equivalence: "for every L, coverable(L) <=> coverable(L) with position -1 uncovered." Proved by argument; "Verified exhaustively y <= 17, every L" (L562; L532-535: "at EVERY L from 1 to F+2, zero mismatches"). Not kernel-checked ("HANDED TO FORMALIST", L552).
- D3.b15 (L511-518) Pruned search equals the original: y = 11, 13, 17, 19, 23, 29, 37 give 21, 33, 54, 75, 102, 129, 264 in both ("EXACT MATCH, all = 0 mod 3"). Measured (the text at L485 says "six exact values"; the table has seven columns).
- D3.b16 (L540-550) Round 9: `free_class_three`, `free_class_unique_three`, `endpoint_run_mod_three` ("if a run of M positions has both flanks unblocked by gear 3, then 3 | (M+1)"). Kernel, `[propext, Quot.sound]`.
- D3.b17 (L573-596) Literal cap for d = 2, 4, 8, 16, 10, 20, 14, 28 "over every prime q' in (d, 2000]": spectra `{2:24, 3:4, 4:14, 6:6}` (d = 2, 4, 8, 16), `{4:24, 6:24}` (d = 10, 20), `{2:24, 4:12, 6:12}` (d = 14, 28); max cap 6 in every row; "class invariance ... verified per d over ~300 primes each, zero mismatches". Measured.
- D3.b18 (L598-605) `|E_d| = prod over {5,7} of (q - r_q), r_q = 1 if q | e else 2` - "15 (generic), 20 (5 | e), 18 (7 | e), 24 (35 | e). The measured column above matches this formula exactly." The collapse condition is kernel (`slot_cap_gap`); the size formula is measured.
- D3.b19 (L651-682) Full gcd table "for every prime q' <= 1200 coprime to 105": gcd(e,105) = 1, 5, 7, 3, 21, 35, 15, 105 with `|E_d|` = 15, 20, 18, 30, 36, 24, 40, 48, spectra `{2:24, 3:4, 4:14, 6:6}`, `{4:24, 6:24}`, `{2:24, 4:12, 6:12}`, `{4:36, 5:4, 6:8}`, `{4:36, 6:12}`, `{6:48}`, `{6:8, 7:8, 8:24, 10:8}`, `{12:48}`, max cap 6, 6, 6, 6, 6, 6, 10, 12. "cap is a function of q' mod 105 only, zero mismatches for every d tested"; "the cap SPECTRUM depends only on gcd(e, 105) - verified by e = 45 reproducing e = 15 and e = 7 reproducing d = 14"; "12 IS THE ABSOLUTE CEILING OVER ALL POLIGNAC GAPS". Measured here; L1080 records the ceiling as kernel-checked (`capOf_le_twelve`).
- D3.b20 (L691-716) Word identity, 13 configurations: W1 "Y in 13/13"; W2 "Y in 13/13 ... tier_1 = F2(M) exactly in every row (33/48/75/30/48/22/30/45/27/18/35)"; W3 Y in the `3 does-not-divide e` rows, "N in 3 of 5 tested 3 | e cases"; W4 "holds"; W5 "F(M+q') = F2(M) exactly in both cases". Measured.
- D3.b21 (L747-771) Firing law for general d, 14 configurations: "SOUNDNESS ... 0 violations / 14 rows; FIRING ... 0 misses / 14 rows; CONVERSE ... 0 / 14 rows; IDENTITY ... 14 of 14 EXACT". Measured.
- D3.b22 (L780-786) Padding cost proposition: "(proved, one line each way)" - `3 does not divide e`: "the cheapest padded link costs 3q'"; `3 | e`: "costs exactly q'".
- D3.b23 (L788-798) Measured minimum padded gaps: none for d = 2, 4, 10 at these machine sizes; d = 6: 17 at q'=17, 19 at q'=19; d = 12: 13 at q'=13, 19 at q'=19 with "the WINNER ... PADDED at BOTH steps"; d = 30: 17 at q'=17. "for twins the first padded winner is at 31->37 (Lateral, sixth step); for d = 12 a padded run WINS at 11->13".
- D3.b24 (L830-864) Explicit instance at machine 31 (search over 60,000,000 slots): slot gap 37 between k1 = 8,288,068 and k2 = 8,288,105, "both endpoints: k = 31 mod 37 - the SAME tooth"; halved gap 111, member gap 222. Supply cross-check: "26,184 gaps of exactly 37 over the full period 33,426,748,355, against mechanic's 26,366 - agreement to 0.7%"; links "about 1,400".
- D3.b25 (L866-887) Contrast in member units: padded link cost 222 = 6q' (twins) vs 74 = 2q' (d = 0 mod 6); mean gap 32.21 vs 16.11; cost/lambda 6.89 vs 4.59; "factor 3 in absolute terms, 1.5 in scale-relative terms, ~10x in availability at machine 31". Measured / computed.
- D3.b26 (L889-902) Count bound `p <= F(M+q') / c_d`: "Measured over 8 configurations (d = 2, 4, 6, 12, 30): no violations."
- D3.b27 (L914-947) Route-transfer audit: (A) "48 classes, 73 repeat tests per d, ZERO mismatches, for d = 2, 4, 6, 12, 30", list sizes "{1,2,3,5,8} for 3 not dividing e, {11,12,20,21,23} for gcd(e,105) = 3, {43..56} for gcd = 15"; (B) "literal span <= ceil((cap_d - 1)/2) x q'"; (C) "8/8 configurations, zero violations"; (E) forbidden "d = 2: 662/980 (68%), d = 4: 696/980 (71%), d = 6: 2412/2940 (82%), d = 12: 2308/2940 (79%)". Measured.
- D3.b28 (L949-962) Corridor law for gap d: two adjacent padded links impossible for "34/74 probes" (d = 2, "INCLUDING q' = 41"), 40/74 (d = 4), 74/74 (d = 6, 12), 72/72 (d = 30), all probes q' < 400. "NEW THEOREM (one line, from the computation)": for every q' and every d = 0 mod 6 two padded links can never be adjacent. Status: proved by a one-line argument (recorded "DONE" at L1081); no kernel name is given.
- D3.b29 (L1001-1014) Budget table: d = 2, 4, 6, 10, 12, 30, 210, steps 11->13 to 23->29; max `incr/q'` = 1.235, 1.846, 0.947, 1.421, 1.538, 0.632, 0.483. "All 35 (d, step) pairs pass at alpha = 2.5 AND alpha = 3". "Exact full-period computations, no sampling."
- D3.b30 (L997-999, L1042-1044) Twin ladder "F(2,y) = 21, 33, 54, 75, 102, 129 for y = 11..29"; "incr/q' = 0.923 at 11->13"; "Twins' own worst step is 31->37 at 2.432 ... the corpus's, not mine."
- D3.b31 (L1089-1121) Mod-3 dichotomy for the family: "3 | F_d(y) for every gear set <=> 3 does not divide e <=> d != 0 mod 6". Kernel: `three_survivors_congr`, `three_dvd_gap`, `three_survivors_adjacent`, `no_mod_law_above_three` (`[propext, Quot.sound]`; ledger 1252 jobs). Verified first: "15 of 15 gap classes obey it, with no exceptions" on machines y = 11..23.
- D3.b32 (L1162-1178) First exact values of `h_2`: y = 3, 5, 7, 11, 13, 17 give h_2 = 0, 18, 30, 66, 150, 192 against `p_n^2 - p_n` = 6, 20, 42, 110, 156, 272; Conjecture 6 holds in every row; margins 10.0%, 28.6%, 40.0%, 3.8%, 29.4%. "Exact, exhaustive over every even difference". Maximising differences at y = 13: e = 344, 734, 839, 916, 2164.
- D3.b33 (L1197-1207, L1364-1365) Twin position in the family: at gears <= 13 over the 2880 differences coprime to P, "F_e range 30 .. 75, mean 38.83, median 39"; twin F = 33 at the "13.3rd PERCENTILE (rank 385 of 2880)"; extremal 2.27x the twin value; at gears <= 17 twin 54 against 96 (1.78x), "the twin difference at the 21st percentile". Measured exhaustively.
- D3.b34 (L1217-1229) `F_max/lambda` over the 31 gcd(e,P) classes at gears <= 13 "ranges 2.88 (gcd = 5005) ... 7.52 (gcd = 3) - a factor 2.6 spread". Measured.
- D3.b35 (L1265-1281) Delta-profile signature: gears 3..11 maxF 33, 8 winners, profile (1,1,1,3); gears 3..13 maxF 75, 16 winners, (1,1,1,3,6); gears 3..17 maxF 96, 64 winners, (1,1,2,4,6,8) and (1,1,2,3,4,3); precision 100% in all three, recall 100% / 100% / 50-50%. "e is extremal <=> (delta_3, ..., delta_13) = (1,1,1,3,6) satisfied by 16 of the 7507 differences, all 16 attaining F = 75." Measured.
- D3.b36 (L1293-1309) Persistence and growth: "the champions of gears <= 13 land at the 99.3-99.8th percentile at gears <= 17, but none stays maximal"; maxF 33 -> 75 (x2.27), 75 -> 96 (x1.28); bound x1.42 at 11->13, x1.74 at 13->17. Measured.
- D3.b37 (L1322-1339) y = 19 lift: "best F found 111 at e = 1,335,364 => h_2(19) >= 222 against the bound 342" (64.9%). Lower bound only, 1140 candidates.
- D3.b38 (L1066) F(2,53): "the search is past 423, bound now >= 426" (earlier ">= 420", L108, L410). Lower bound from the running search.

### c. UNEXPLAINED REGULARITIES

- D3.c1 (L20-21) "The machine-side event underneath (thinnest bands sit exactly at twin endpoints) remains uninterrogated as a mechanism."
- D3.c2 (L91-99) The constant 2 in the fragile law, "exact to 0.43% at y=50021". A reason is sketched but not written out: a conditional derivation "would explain the constant 2 as the two ways a lone-composite member pairs with a prime".
- D3.c3 (L61-62) Quadruplet umbrellas "share ~1.7% steady". No mechanism given.
- D3.c4 (L576-596, L651-657) The ceiling 6: max cap is 6 for every d tested with d != 0 mod 6 and for gcd classes 1, 5, 7, 3, 21, 35; "\"Literal chains have at most 6 members, for every gear, forever\" appears to be separation-INDEPENDENT." No mechanism for the common value 6 (the two exceptions, 10 and 12, are attributed to a "denser exposed set", L680-682).
- D3.c5 (L662-665) For gcd(e,105) = 3 the spectrum is `{4:36, 5:4, 6:8}`: "the FLOOR rises from 2 to 4 and a cap of 5 appears (never present in the twin table)". No mechanism given.
- D3.c6 (L675-677) "the cap SPECTRUM depends only on gcd(e, 105)". Checked on two repeats (e = 45 vs 15, e = 7 vs d = 14); no mechanism given.
- D3.c7 (L941-947) Both-flanks-maximal exclusion rates 68%, 71% (3 not dividing e) versus 82%, 79% (3 | e): "comparable for twins, STRONGER for 3 | e". No mechanism given.
- D3.c8 (L952-954, L960-962) Adjacent padded links are impossible for 34 of 74 twin probes and 40 of 74 for d = 4. The text says only that "the exclusion must come from gears 5,7"; which probes and why is not stated here.
- D3.c9 (L1012-1020) All 35 (d, step) pairs sit under both budgets, worst 1.846; "The spikes exist, they are structural, and every one of them clears both budgets with room." No mechanism for staying under budget.
- D3.c10 (L1042-1045) "The twin value 2.432 [31->37] is the only measured number anywhere near the alpha = 2.5 budget". Reported, not explained here.
- D3.c11 (L1169-1175) Ziller-Morack Conjecture 6 holds at all six computed machines (0 exceptions), with margin 3.8% at 13. No mechanism for the bound holding; the dip is discussed at L1291-1314 (D3.g33).
- D3.c12 (L1265-1281) The maximisers are exactly the differences with one or two specific delta-profiles: "Precision is 100% in all three cases". No mechanism for why those profiles win; "every winning profile begins delta_3 = delta_5 = 1" (L1287-1288); "stated as a description, not a law" (L1289).
- D3.c13 (L1199-1207) The twin difference sits at the 13.3rd percentile of its family (21st at gears <= 17). One line of reason is given at L1370-1371: "Clustered forbidden pairs cover the line efficiently and leave short gaps behind; spread-out ones leave long gaps."
- D3.c14 (L1217-1232) "DENSITY DOES NOT DETERMINE THE EXTREME: two difference classes with the same mean gap can differ by a factor >2 in their maximal gap." Called "a genuine second-order structure"; no mechanism given.
- D3.c15 (L1293-1297) "Extremality is a stable property of a difference's shape, yet which shape wins changes with the machine." No rule given for which shape wins.
- D3.c16 (L1195) "the corpus has form on such anomalies turning out structural (the gear-37 anomaly)". The gear-37 anomaly is named, not described, in this document.

### d. OWNER'S WORDS

No sentence in this document is attributed to the human. Steering is attributed to "coordinator" or "manager", and two "directives" are cited without an author:

- D3.d1 (L1151-1153) "Directive taken literally: F_d is a relationship-between-parts object (difference d x gear set x blocking structure in one function), it has a name and a literature, and the literature has measured it far less than we now can." Issuer not named. Followed through in rounds 16-17: h_2 values (L1162-1178), the twin percentile (L1197-1215), `F_max/lambda` (L1217-1232), the delta-profile (L1253-1289), the step explanation of the dip (L1291-1318), the y = 19 lift (L1320-1339, "UNDECIDED").
- D3.d2 (L1240-1246) "Per the directive, naming constructs rather than only limits: (a) C8's asymptotic would come into reach given a CONDITIONAL-DENSITY construct ... (b) C5 would need a construct that distinguishes admissible tuples by SIZE of their maximal gap ...". Issuer not named. Followed to the point of naming the two constructs; neither is built in this document.
- D3.d3 (L1070-1072) "Coordinator's standing change recorded: rounds 3-14 were twin-route support by their steering, not my initiative; from here the mandate is side theorems and adjacent conjectures only." Attributed to the coordinator. Followed: rounds 15-17 re-rank the candidates and work on the `F_d` family.
- D3.d4 (L3-6) The standing wording rule for "not reachable" ("an imported corpus limit, stated as such, distinct from any event in the machine itself"). No author named. Applied at L18-21, L29-31, L94-97.

### e. CLOSINGS

- D3.e1 (L17-23; struck at L1131-1136) C1 band statements. Class (iii): "the published localisation exponent stops at 0.525 (Alweiss-Luo, anchored at Baker-Harman-Pintz); needed 0.5. Not implied by RH. IMPORTED CORPUS LIMIT ... the gears frame is a sieve reparametrisation and inherits it unchanged"; then "STRUCK. Twelve rounds of new machinery moved nothing ... Band statements need exactly that localisation (exponent 0.5 vs 0.525). No tool in the toolkit is of that type; none is likely to be." No refuting instance. The same entry leaves the machine-side event "uninterrogated as a mechanism" (L20-21).
- D3.e2 (L29-34; struck at L1142-1143) C2 Polignac for fixed d. Class (iii): "the parity barrier per fixed d - an imported corpus limit (about sieve methods as published, not the machine)"; "STRUCK as a bite (it is Polignac)."
- D3.e3 (L52-53) C4's conjecture side (Goldbach / ZM Conjecture 6 for h_2). Class (iii): "Reduction-A class or harder (h_2 is a max over all differences). Not reachable by published methods."
- D3.e4 (L65-69; L1085; struck at L1137-1139) C5 quadruplets / k-tuples. Class (iii): "their external novelty is low (standard sieve-support counting)"; "MOVED INTO \"KNOWN\": that theorem is the classical admissibility criterion ... Machinery re-derives a classical fact."; "Nothing new to the world."
- D3.e5 (L94-100; L1084; struck at L1140-1141) C8 constant-2 fragile law, unconditional form. Class (iii): "a Hardy-Littlewood-class asymptotic ... unconditional proof sits beyond currently published technology - an imported corpus limit, not a fact about the law itself"; the conditional derivation is set aside as "an exercise in heuristic bookkeeping, not a theorem of independent standing"; "STRUCK. Only the exact inclusion-exclusion restatement survives, as a remark."
- D3.e6 (L102-104) C9 onset bound. Class (iii): "it is a Brun-Titchmarsh corollary, known-class. Diagnostic value only. Low."
- D3.e7 (L320-324) F(2,53) in round 5: "stays shelved as the rank-5 data item" because "the F(2,53) search is open-ended compute". Closed on cost; restarted in round 8 (L482-526).
- D3.e8 (L435-438; also L300-302, L398-401) n > 3 gears and full closed-form CORR: "assessed and not forced ... nothing conceptually new, deferred until the team needs it". Reason given is volume; not one of (i)-(iv).
- D3.e9 (L210-212, L478-480) The quantitative half of the g=2 distinguishing fact (depth ~P/(6g) for g > 2, the alignment rate): "stays paper-side"; "priced as paper-side, not kernel-side, for now". Deferred with no further reason.
- D3.e10 (L503-506) Mirror-canonical o5 halving in the search. Class (ii), argument in the document: it "maps left-taut to RIGHT-taut coverings under reflection - the two prunings are UNSOUND together. Removed the canonicalisation".
- D3.e11 (L507-509) The A(G) mod-35 right-endpoint refinement. Class (ii), argument in the document: "it conditions on the gap length G and is only valid at the maximum, not per-L; using it in the incremental loop would be unsound."
- D3.e12 (L552-554) Formalising the left-taut equivalence: "NOT taken myself because it quantifies over coverings and wants the search formalized, which is their Machine-file machinery". Handed to another lane.
- D3.e13 (L698-706, reversed at L739-745) "Alternation is a twin-FRAME fact, not a separation-independent one" / "tooth alternation FAILS for 3 | e". Reversed by the lane itself: "that label was wrong: a same-tooth adjacency is a legal PADDED link (letter = 0 mod q'), not a violation. The OBSERVATION was real and reproducible; the LAW I tested it against was the pre-padding one."
- D3.e14 (L707-712) Two apparent failures of W4. Class (i): "WRAP-AROUND ARTIFACTS of my letter extractor ... twins q'=17 realized letters {18,33} = the frame letters exactly; e=6 q'=17 realized {6,11,23} with 23 = 11+6+6 a padded link."
- D3.e15 (L772-776) "a first pass showed 1-2 violations in four rows" of the firing law. Class (i): "all four were WRAP-AROUND artifacts ... counts went to zero."
- D3.e16 (L800-809, corrected at L881-887) "cap-ESCAPE ... is exponentially cheaper for d = 0 mod 6", argued from a gap-share density model ("With gap-value share ~ e^(-g/lambda)"). Corrected: "~10x in availability at machine 31 ... not the exponential chasm my round-14 phrasing suggested". The statement rests on a density estimate in both versions.
- D3.e17 (L828-856) The conflict between "gap of exactly q'" and "at least 3q'". Class (i): the explicit instance at machine 31 written in three frames (slot gap 37, halved 111, member 222); "The conflict DISSOLVES as a conflict".
- D3.e18 (L921-924) First pass "73/73 mismatches (\"not a function\")" for the word list. Class (i): "That was my bug - letters are q'-sized values, and the corpus's claim is about their RESIDUES. Corrected, the answer is zero mismatches."
- D3.e19 (L980-985, refuted at L1022-1033) The flag that gcd(e,105) = 15 or 105 is "exactly where a budget could fail". Class (i): "those two classes have the SMALLEST increments of all d tested - max 0.632 (d = 30) and 0.483 (d = 210), against 1.235 for twins."
- D3.e20 (L1186-1191) The lane's own prediction that Conjecture 6 would fail at y = 17 ("extrapolating the h_2 ratio (~330) would BREACH the bound 272"). Class (i): "h_2(17) = 192 exactly ... holding with 29.4% margin."
- D3.e21 (L1316-1318) The alternative that the dip at 13 belongs to a difference class. Class (i): "the gears <= 13 champions are merely 99th percentile at 17, not extremal."
- D3.e22 (L1283-1289) The narrative "clustered on small gears, maximally spread on large gears". Class (i): "It does NOT fit the co-winning shape (1,1,2,3,4,3), whose top entry 3 is far from the maximum 8." Kept "as a description, not a law".
- D3.e23 (L1322-1323) Exhaustive scan at gears <= 19: "out of reach (P = 4,849,845; 2,424,922 differences; ~1.2e13 array operations)". Closed on cost; replaced by the lift.
- D3.e24 (L1041-1047) Budget checks beyond 23->29 and for gcd classes 7, 21, 35: "NOT VERIFIED (stated plainly)"; reason: "period ~1e11, past this tool's reach". Closed on reach.
- D3.e25 (L1070-1072) The d-transfer / twin-route support line (rounds 3-14) ends by the coordinator's standing change: "from here the mandate is side theorems and adjacent conjectures only". The line's own open items (D3.f9, f10) are left as they stood.
- D3.e26 (L610-615) d = 0 mod 6 excluded in round 9 ("Not computed here; flagged as the one genuine d-specific gap"). Picked up and settled in round 10 (L643-682).

### f. LOOSE ENDS

- D3.f1 (L20-21) "thinnest bands sit exactly at twin endpoints" - "remains uninterrogated as a mechanism". C1 is later struck (L1131-1136) without this being examined.
- D3.f2 (L97-99, L1240-1243) The conditional derivation of the constant 2 ("looks writable") and the "CONDITIONAL-DENSITY construct" - "what is missing is an unconditional handle on the pair-correlation of the exposed set". Neither is written or built.
- D3.f3 (L67-68, L1243-1246) "The k-tuple version of C3's reduction is a mechanical extension ... if ever wanted"; "the F_d family generalised from 2-tuples to k-tuples, a computation this machinery can now do and nobody has". Not done.
- D3.f4 (L107-110, L184, L407-410, L1066) F(2,53): "stands unfinished"; "Needs <= 486 for the tolerance constant"; last record "bound now >= 426. PID 94812 alive." No final value in this document; "package table for OEIS" (L184) not done.
- D3.f5 (L172-175, L1146) "A publishable unit exists if the manager wants one"; N1, N2 "as packaging candidates". No packaging recorded.
- D3.f6 (L210-212, L478-480) The quantitative half of g=2 pinning (depth ~P/(6g) for g > 2 and the alignment rate) - "stays paper-side". Not formalised.
- D3.f7 (L350-358, L398-401, L435-438) Full CORR: n-ary inclusion-exclusion for n > 3 gears and "the statement that the assembled signed sum equals the census overcount". "deferred until the team needs it".
- D3.f8 (L552-564) The left-taut equivalence "HANDED TO FORMALIST (exact statement, in agents-shared ...)". This document has no record of it being formalised. (In Documents 1 and 2 the formalist's `MaxGap.lean` takes "Search bookkeeping ... as hypotheses", D1 L785-787, D2 L306-307, and no left-taut theorem is listed.)
- D3.f9 (L1041-1047, L1061-1063) "NOT VERIFIED (stated plainly): steps beyond 23->29 for any d"; "Also unchecked: gcd classes 7, 21, 35 (d = 14, 42, 70)". Not picked up.
- D3.f10 (L969-973, L986-987) "(D), the flank bound FS_max(w) <= F + (alpha/3)q' - span(w) ... THE SAME OPEN LEMMA for every even d"; "(D) is open". Left open in this document.
- D3.f11 (L1083, L1145) C4 "NEW small bite available: the singular-series arithmetic factor over q | N IS an exposed-set size - kernel-reachable". On the live list at L1145; not done.
- D3.f12 (L1329-1339) h_2(19): "the honest status is UNDECIDED"; "a sharper attack would enumerate candidate delta-profiles directly by CRT - 2^7 differences per profile - and evaluate only those, which is a few thousand evaluations and well within reach for a future round." Not done. Predictions left on record: "h_2(19) should land near 288 (margin ~16%) ... if it must compromise as at 17, nearer 250 (~27%)".
- D3.f13 (L1283-1297) Why the winning delta-profiles are what they are, and which shape wins at each machine: "stated as a description, not a law"; "which shape wins changes with the machine". No follow-up.
- D3.f14 (L1228-1232) "The d-dependence of F is a genuine second-order structure that the density heuristic misses - and it is exactly the structure my mod-3 law (round 15) and the cap table (round 10) begin to describe." A lead; not developed beyond the delta-profile.
- D3.f15 (L1331-1332) "Since 17 -> 19 is the next twin step (bound x1.26 only), 19 is the next candidate for a 13-style squeeze". Not tested (same computation as D3.f12).
- D3.f16 (L815-818, L885-887) "Any tolerance argument that leans on \"padding is expensive\" ... must be re-priced for the densest Polignac gaps"; "the re-pricing is a factor ~1.5 in the exponent's coefficient". No tolerance argument is re-priced in this document.
- D3.f17 (L722-725) "For d = 0 mod 6 the grammar has a richer letter alphabet (3 letters, one of them short) and needs its own word list before the tolerance route can be quoted there." Round 13 (A) gives the list sizes for gcd = 3 and 15 (L919-920); the word lists themselves are not given.
- D3.f18 (L168-171) "Condition X for gap 2d has the same zero-slack census with doubles counted by the d-pattern's split classes". Stated as vocabulary; not developed.
- D3.f19 (L956-962, L1081) The gear-3 non-adjacency theorem (N2) is "DONE ... one-line proof"; no kernel statement of it is recorded in this document.
- D3.f20 (L1195) "the gear-37 anomaly" is cited as precedent; nothing in this document says what it is or connects it to the dip at 13.
- D3.f21 (file as a whole) Rounds 18 and 19, named in the file title, have no section.

### g. CONSTRUCTION ARGUMENTS

- D3.g1 (L15-21, L1131-1136) Why the machinery does not reach band statements: "the margin is gear-blind ... and the bands are invisible to it at 1e-4"; "the gears frame is a sieve reparametrisation and inherits it unchanged"; "gears < y decide the window EXACTLY, so the machinery is a statement about divisibility inside a window and contains no prime-side localisation." Stops at L1135-1136: "No tool in the toolkit is of that type; none is likely to be."
- D3.g2 (L36-39, L137-141) "an odd gear blocks both members of a gap-2d slot iff q | d"; "every law whose proof uses slot-cap holds verbatim for gap 2d at the gears coprime to d, and the q | d gears collapse to one residue (the HL factor, mechanically)". Runs to the end (`slot_cap_gap`).
- D3.g3 (L40-41, L164-167) "BlockedSlots.lean's twin proof is gap-agnostic in all but bookkeeping; Horizon's per-member argument never sees the gap." Runs to the end (the per-gap iff, L143-145); the stated remainder is "the one genuinely twin-specific object ... the phase vector +-u'".
- D3.g4 (L194-204) The pin: "the pair IS slot u = (p+1)/6 ... existence trivialised by the self-block identity (the pin is the pair)"; "below-the-pin slots are impossible because p+2 would divide a positive number smaller than itself." Runs to the end (`twin_pin`, `twin_split_class_iff`).
- D3.g5 (L206-207) "the same-member double at kp = u(p+1), where 6kp - 1 = p(p+2) exactly - the machine re-ingesting its own output". Runs to the end (`twin_product_slot`).
- D3.g6 (L208-212) "a prime pair (q, q+g), both odd, that split-kills the slot holding q itself forces g = 2. Only twins pin at their own slot; every other gap's split representative is strictly deeper". Stops at L210-212: "in the full law: ~P/(6g), mod-6-alignment-conditional - that quantitative half stays paper-side".
- D3.g7 (L254-257) "the pin slot u of a twin pair ... is never a BlockedSlots.Survivor of any machine with divisor bound >= p: the machine is blind to its own pair. This is the formal reason the U-pin list is invisible to n2." Runs to the end (`twin_pin_self_block`).
- D3.g8 (L245-251) Two gears q, r on the same member hit one CRT class mod qr; "a <= t < a + P => count exactly 1. \"Exactly once if it fits\""; "when qr = 5 mod 6 the class representative IS the slot holding qr itself". Runs to the end.
- D3.g9 (L389-394, L425-438) "|M_q| = |left class| + |right class| - disjoint by slot cap"; every term of the 3-gear overcount "is one CRT class whose count is closed-form floor arithmetic". Stops at L435-438: "n > 3 was assessed and not forced".
- D3.g10 (L490-496) "at the maximal coverable run M, both bounding positions -1 and M are uncovered (else the run extends) and gear 3 is always used at the max (an unused gear 3 could cover position M); gear 3's single uncovered residue class must contain both -1 and M, so M = 2 (mod 3) and F = 0 (mod 3) UNCONDITIONALLY"; "Coverability is monotone in L, so every L != 0 (mod 3) below F is coverable WITHOUT SEARCH". The arithmetic core runs to the end in the kernel (`endpoint_run_mod_three`, L547-550); the search-side steps (maximality, gear 3 used, monotone coverability) are argued in prose only.
- D3.g11 (L497-502, L555-564) "the maximal run's witness cannot cover -1 (else an (M+1)-run is covered) and restricts to a left-taut witness of every prefix length. So every gear bars its two offsets covering -1 (o = q-2, q-1): gear q never covers positions = -1 (mod q)". Stops at L552-554: handed to the formalist, not kernel-checked.
- D3.g12 (L503-509) What may not be combined: the mirror halving "maps left-taut to RIGHT-taut coverings under reflection"; the A(G) refinement "is only valid at the maximum, not per-L". Both removed / not used.
- D3.g13 (L590-592) "a literal chain is an interleaved two-phase walk with PERIOD 70 mod 35, so the cap is a function of q' mod 210 ONLY - the same 48-invertible-class finite check, per d". Runs to the end as a finite check per d.
- D3.g14 (L598-605) "gears 5, 7 block +-e*6^{-1}, and gear q's two blocked residues COLLAPSE TO ONE exactly when q | e ... so the sizes are forced: |E_d| = prod over {5,7} of (q - r_q)"; "The Hardy-Littlewood factor and the exposed-set size are the same object."
- D3.g15 (L610-615, L638-640) For d = 0 mod 6: "gear 3 keeps TWO free classes instead of one ..., the single-slot-frame collapse fails, and the walk lives mod 105 with two subframes"; "The twin slot frame quotients gear 3 away only because 3 blocks two of three classes when 3 does not divide e." Stopped in round 9 ("Not computed here"); carried through in round 10 in halved coordinates.
- D3.g16 (L668-682) "for ODD q', q' mod 210 is determined by q' mod 105, so Constructor's mod-210 statement and this mod-105 one are THE SAME CHECK"; "Since 105 has exactly 8 divisors and all 8 are computed above, THE TABLE IS COMPLETE OVER ALL EVEN d"; the constant grows "exactly where e absorbs the small gears (denser exposed set)". Runs to the end as a finite table.
- D3.g17 (L686-697) "the phase loop IS Constructor's \"the q' copies realize every residue shift\""; "The lower-bound mechanism rests on gcd(P_M, q') = 1, which contains NO d at all: it transfers verbatim, and so does the identity's shape." Checked 13/13; no general proof is written in this document.
- D3.g18 (L700-706) "the frame letter SEQUENCE is strictly two-letter alternating when 3 does not divide e ... but has FOUR letters per cycle with a SHORT letter when 3 | e ... A short letter makes single-kill skips cheap, and an odd skip flips the tooth parity - so same-tooth adjacency occurs." Later re-read as a legal padded link (L741-745).
- D3.g19 (L713-716) Degenerate `q' | e`: "gear q' has ONE tooth ... chains become plain arithmetic progressions, no k >= 2 tier is needed, and F(M+q') = F2(M) exactly".
- D3.g20 (L749-762) Firing law: between adjacent kills of a run the M-gap is `0` (same tooth) or `+-e` (opposite teeth) mod q', "otherwise -> ILLEGAL (the two cannot both be kills)"; "non-zero letters ALTERNATING in sign ... alternation is forced, not assumed"; hence `F(M+q')` is the max legal-run span "from the OLD machine alone; k = 0 gives F(M), k = 1 gives F2(M)". Verified 14 of 14. Stops there: the law computes `F(M+q')` from the old machine's gap sequence; no bound on it is derived in this document.
- D3.g21 (L780-786) "gear 3 blocks the two distinct classes 0 and -e mod 3, so ALL survivors lie in ONE class mod 3 and EVERY M-gap is divisible by 3. Hence g = 0 mod q' forces g = 0 mod 3q'"; for `3 | e` "survivors occupy TWO classes mod 3 ... the cheapest padded link costs exactly q'." Runs to the end.
- D3.g22 (L797-798) "Necessary condition for padding: the value q' (3 | e) resp. 3q' (3 does not divide e) must occur in M's gap spectrum, so F(M) >= q' resp. 3q'."
- D3.g23 (L800-809) "Padded runs are not exposure-limited at all - each padded link buys span >= q' and is limited only by the SUPPLY of gaps = 0 mod q'." Stops at L805-809, where the supply is estimated from a density model ("With gap-value share ~ e^(-g/lambda) ...") rather than derived.
- D3.g24 (L889-898) "Each padded link consumes one M-gap = 0 mod q', hence contributes >= c_d to the run's span ... A run of span <= F(M+q') therefore carries p <= F(M+q') / c_d". Runs to the end as a bound in terms of `F(M+q')`.
- D3.g25 (L927-935) "the two primitive literal letters sum to the frame period ..., so k letters span ceil(k/2) periods", giving "literal span <= ceil((cap_d - 1)/2) x q'".
- D3.g26 (L956-962) "for 3 | e the padded cost is c = q' with q' not divisible by 3, so r, r+q', r+2q' occupy ALL THREE classes mod 3 - and gear 3 blocks one of them. Hence FOR EVERY q' AND EVERY d = 0 mod 6, TWO PADDED LINKS CAN NEVER BE ADJACENT". For twins the same argument stops at L960-962: "the step is 3q' = 0 mod 3, all three openings share the class, gear 3 says nothing, and the exclusion must come from gears 5,7 - which is why it holds for only 34 of 74 twin probes."
- D3.g27 (L969-979) "(D) ... contains no d-specific structure at all - it is a statement about F, q' and flanks, so it is THE SAME OPEN LEMMA for every even d". Stops at L986-987: "The twin route is itself not closed - (D) is open. The schema says \"closing D closes every d\", not \"every d is closed\"."
- D3.g28 (L1028-1033) "a larger cap comes from a DENSER exposed set ..., and a denser machine has much smaller gaps ... The cap bounds chain LENGTH in a frame whose period is smaller, so the two effects pull opposite ways and DENSITY WINS." Given as the reason for a measured table; stops at the measured range (L1041-1047).
- D3.g29 (L1097-1104) "At q = 3 that is decisive because 3 - 2 = 1: when 3 does not divide e gear 3 leaves a SINGLE class, so every survivor is congruent mod 3 and every gap - the maximal one included - is a multiple of 3. When 3 | e it leaves two classes and survivors one apart exist. For q >= 5 at least q - 2 >= 3 classes survive, so no gear above 3 can pin survivors to one residue." Runs to the end (four kernel theorems, L1113-1121).
- D3.g30 (L1084) "window primality IS non-divisibility below y, so the fragile census is EXACT gear arithmetic". Stops in the same row: "ASYMPTOTIC still HL-class, still unreachable".
- D3.g31 (L1167) "e and P-e are reflections, so e = 1..P/2 is complete" (the exhaustive range for h_2).
- D3.g32 (L1260-1263, L1367-1371) "The twin difference has delta_q = 1 for EVERY gear: twins are the maximally clustered member of the family, at every scale at once"; "Clustered forbidden pairs cover the line efficiently and leave short gaps behind; spread-out ones leave long gaps." Stops at L1287-1289: "\"Maximally spread at the top\" describes some maximisers, not all - stated as a description, not a law."
- D3.g33 (L1299-1314) "the winning profile at 13, (1,1,1,3,6), is the winning profile at 11, (1,1,1,3), with the new gear's entry appended at its MAXIMUM value 6 - the optimum extends with no concession below. At 17 it cannot"; "Conjecture 6's right-hand side p^2 - p depends only on the largest prime, so its growth across a step is governed by the PRIME GAP ... The dip at 13 is a property of the STEP 11 -> 13". Stops at L1330-1332: "19 is the next candidate for a 13-style squeeze, and the honest status is UNDECIDED."

LANE 44 COMPLETE
