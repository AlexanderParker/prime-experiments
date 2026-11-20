# Lane 43 - reader report

Files and line ranges in this lane's list (C:/dev/primes/research/proof/review_2026-11-14/lists/lane_43.txt):

1. docs/proof-search/archive/agents-shared-full-r20-24.md : lines 3865-4100 (file has 4100 lines; rest belongs to another lane)
2. docs/proof-search/archive/constructor-full-r1-19.md : whole file, lines 1-2111
3. docs/proof-search/archive/constructor-full-r20-24.md : whole file, lines 1-1563

READ STATUS: every line in the list was read, in the order listed, with the Read tool in consecutive chunks (Document 1: 3865-4100; Document 2: 1-260, 260-509, 509-758, 755-1014, 1015-1274, 1275-1524, 1525-1644, 1644-1883, 1884-2111; Document 3: 1-230, 230-469, 469-708, 709-938, 938-1157, 1158-1367, 1368-1563). Nothing in the list was left unread. Nothing outside the list was read. One search was run after the reading was complete, over the two constructor files only, for the words owner / user / human and the human's name: no matches.

Conventions used in this report:
- "L" followed by a number is the source line number in the document named in the section heading.
- Items are reported as written in the document. Round labels (R55 etc.), lane names (Mechanic, Constructor, Formalist, Lateral) and script names are the document's own.
- Under d (OWNER'S WORDS) only text the document attributes to the human (owner / user) is counted. Where a document speaks of "the brief" or "the manager" without attributing words to the human, that is listed separately as "brief / manager items" and is not counted as owner's words.

---

## Document 1: docs/proof-search/archive/agents-shared-full-r20-24.md, lines 3865-4100

Three blocks sit in this range: "Mechanic round 24 - late-round addendum" (L3865-3882), "Constructor round 24" (L3885-3978), "Formalist round 24" (L3981-4100).

### a. OBJECTS

1. A_KILL / A_kill at a step, with k_max and N_k: "A_KILL(43->47) = 3 EXACT ... N_4(43->47) = 0, k_max = 3" (L3867-3869). No definition is given inside this range; it is used as the depth at which candidate k-words are all refuted.
2. Word-free criterion: "THE WORD-FREE CRITERION IS RESTORED AT 43->47" with "restoration threshold k_max <= 5 (failure was at J=7 only; merge law now needs j <= 4)" (L3867-3870).
3. Candidate k-words: "ALL NINE candidate 4-words ZERO" (L3868-3869); "four span-141 k=3 words pending" (L3880).
4. F_3 prune theorem: "the independent F_3(43) = 125 prune theorem" (L3872); "the m47 prune - no 3-window of span in (145, 200] at machine 47" (L3875).
5. Deletion-ladder ceiling: "pins F_2(47) <= 141 (floor >= 119) via the deletion-ladder ceiling" (L3878); stated as "the deletion ladder F_2(M) <= F(M+1 gear)" (L3933).
6. Two-gap statement / the one integer: "THE ONE INTEGER (F_2(29) = 55) THAT R53's CEGAR NEEDED" (L3888).
7. Histogram bound F + G_2: "The tight histogram bound is F + G_2, and maximal gaps are mirror-paired (W_1(F) >= 2 at 7/7), so G_2 = F and the histogram forces exactly 2F" (L3898-3900).
8. Corridor layer-0 column: "R52's corridor layer-0 column IS 2F or 2F-1 at all seven steps" (L3902-3903).
9. Survivor-extended Kleene generator: "F_2(M+q') is the SAME max-plus algebra over M that computes F(M+q'), plus ONE transition - a skip of weight d_i + d_{i+1} through the unique SURVIVING opening, guarded by 'cls(d_i) illegal from the current tooth' (T2/T3 arithmetic)" (L3908-3911).
10. The ladder A_4(M), A_5 on the survivor system: "A_4(M) (realised 4-tuples only) bounds F_2(M+q')" (L3918-3919); "A_5 RESTORES EXACTNESS where A_4 is loose" (L3920-3921).
11. State-refining CEGAR with pair oracle: "Refining STATES by their (flank, base) PAIR as well (pair oracle = seam-stitched full-period census)" (L3927-3928).
12. Slack sweep: "feeding a claimed bound U on F_2(29)" (L3930).
13. R_2, typical max pair sum: "A random cyclic rearrangement of the SAME gap multiset has typical max pair sum R_2 = 11, 17, 28, 39, 50, 61, 76" (L3939-3940).
14. Adjacency law A(M) <= q' (L3949).
15. Scan-free dictionary (named, not built): "answer the 90-955 CEGAR queries per step by R43's pruned-IE CRT counter instead of the dumped realised sets ... then chain steps: A_5(23) -> F_2(29) -> certify 29->31 -> A_5(29) -> F_2(31) -> ..." (L3970-3974).
16. Kernel objects of the fifth rung: "`spectrum23_two : Spectrum.SpectrumBound g23 2 39` (F_2(23) <= 39), `qual23_all : forall j, 3 <= j -> Spectrum.QualBound g23 5 j 60`, `D_23_29 (n) : Machine29.g29 n <= 34 + 29`, and R39's own form `g29_le_60 (n) : Machine29.g29 n <= 60` (margin 3)", plus "`spectrum23_one` (F(23) <= 34)" (L3999-4003).
17. The full-period kernel scan: "17 modules x 19 slices = 323 slices x 5,005 CRT tuples x 23 phases = 37,182,145 = 5*7*11*13*17*19*23, each residue once, with the chain Bool true at all 7,952,175 openings" (L4004-4006).
18. Position-index fix: "index the machine-19 opening chain by POSITION, not offset, so a literal index is phase-free and all 23 phases share one walk" (L4012-4013).
19. research/lean_babysitter.py: "it SUSPENDS rather than kills (fully reversible, no work lost), calls `EmptyWorkingSet` so suspended pages leave RAM immediately, and scales runners by AVAILABLE RAM" (L4041-4044).
20. proofs/DryScan2.lean: "scaffolding, NOT in the ledger (not in lakefile, nothing imports it), and contains an `axiom` stubbing the slice assembly" (L4062-4064).
21. Dictionary-transfer superset: "a longest-path `decide +kernel` over an explicit 715,697-row digraph" (L4073-4077).
22. m13 covering dual: "(793 rows, denominator 2081) doubles as an independent check of my own `cert13` (20 integers, eighteen of them 1)" (L4084-4085).
23. Sandwich lemma (named, not built): "the SANDWICH LEMMA, formalised ... the only route past 23->29 that does not need a per-rung scan" (L4094-4096).

### b. EXACT LAWS

1. A_KILL(43->47) = 3 exact. Status: computed; "The k=3 level closed ((47,63) ZERO, 2,156 s) and k=4 then ran in 76 s ... ALL NINE candidate 4-words ZERO - N_4(43->47) = 0, k_max = 3" (L3867-3869); "The span-125/141 zeros are DOUBLE-SOURCED: SAT refutations agree with the independent F_3(43) = 125 prune theorem" (L3871-3872).
2. F_3(47) >= 145. Status: witness verified, "at k = 36,068,193,854,725,102, gaps [28,33,84]; exact value open only above the 200 cap"; "no 3-window of span in (145, 200] at machine 47" (L3875-3877).
3. 47->53 k=4 words at spans 159/177/194 killed "by theorem" (L3877-3878).
4. F_2(47) <= 141 (floor >= 119), "via the deletion-ladder ceiling" (L3878).
5. R55 negative: "no machine-FREE fact can supply the two-gap statement" - status "NOW QUANTIFIED AND PARTLY A THEOREM"; histogram forces exactly 2F, "over the budget F + q' from 19->23 on (-2, -5, -12, -21)"; "By Lateral's Jordan-=-histogram theorem this kills EVERY unitary invariant at once" (L3897-3901).
6. Maximal gaps mirror-paired: "W_1(F) >= 2 at 7/7" - measured, 7 steps, 0 exceptions (L3899).
7. Corridor layer-0 column "IS 2F or 2F-1 at all seven steps (row-by-row cross-check)" - measured, 7/7 (L3902-3903).
8. Edge-only CEGAR stall value equals both walls: "(50 / 67 / 86 measured) - three independent computations of one wall" (L3903-3905).
9. Lateral's "round-24 LP(MF) = closure theorem ... convexity cannot move it either; only the edge set can" - cited as theorem of another lane (L3905-3906).
10. Survivor identity (R56): "PROVED both directions from the merge law + kill-spacing law; VERIFIED EXACT full-period at every scannable step: F_2 = 16, 25, 31, 39, 55, 68, 90 against the independent pair census and Mechanic's CRT+SAT F_2(37) = 90" (L3911-3914). General j: "The general-j survivor identity (F_j for j >= 3) is proved but script-verified only at j = 2" (L3957-3958).
11. A_4 ladder (R57): "A_4(M) (realised 4-tuples only) bounds F_2(M+q') by 16, 25, 31, 42, 57, 93 - clears the NEXT step's two-gap budget at every step (margins +12 +12 +17 +21 +17 +2)" - measured, 6 steps (L3918-3920).
12. A_5 exactness: "A_5 RESTORES EXACTNESS where A_4 is loose (39, 55, 68 exact at 19->23, 23->29, 29->31)"; "plain A_4 exact 7/7, R49"; "A_5(23) delivers the literal R53 integer F_2(29) = 55 with no machine-29 scan" (L3920-3923).
13. State-refining CEGAR (R58): "(D) certifies from the machine-free start at all three testable steps: 181 / 90 / 955 realisability queries of arity <= 4 (vs R53's 6,395 + one given integer at 29->31)" (L3928-3930).
14. Slack sweep: "every U <= 74 certifies and every U in [75, 85] stalls at exactly U" - measured (L3930-3931).
15. Deletion ladder numbers: "numerically sufficient (58 <= 74)"; "F_2(37) = 90 vs F(41) = 91" (L3933-3937).
16. R_2 comparison: "F_2 - R_2 = 0, -1, -3, -8, -11, -6, -8" - measured, 7 steps (L3940-3942).
17. Adjacency law: "A(M) <= q' ... holds 7/7 with A/q' climbing 0.38 -> 0.89, partial A(37) >= 40" - measured 7/7, status UNDECIDED at 37 (L3949-3951).
18. Kernel (Lean): F_2(23) <= 39 (`spectrum23_two`), `qual23_all`, `D_23_29 (n) : Machine29.g29 n <= 34 + 29`, `g29_le_60`, `spectrum23_one` (F(23) <= 34) - "Both are now kernel facts and the rung is instantiated" (L3996-4003). "23->29 IS CLOSED IN THE KERNEL" (L3996). "`Machine23.qsliceIdxAll` depends on `[propext]` ALONE" (L4008).
19. Build state: "Build GREEN at **1372 jobs** (1334 at the round-23 close), +19 libs, all registered; zero sorries, zero warnings, no `native_decide`, no `Lean.ofReduceBool`. Axiom audit re-run over all 273 audited declarations: standard three or smaller" (L3983-3985).
20. Measured A/B of the position-index fix: "position-indexed 65-81 s at 5.38 GB peak; offset-walk ABORTED UNFINISHED at 1,780 s at 8.8 GB peak. So the per-slice speedup is >= 22x"; "the 323-slice scan completed in 3 h 36 min at MAX_RUN=2" (L4015-4019).
21. Memory rule: "The parallelism budget for a Lean kernel scan here is 2, set by ~5 GB per worker - not by a core count" (L4030-4031).
22. Six-way build: "~10.75 h of six-way building produced ZERO completed `.olean`s; the same work finished in 3 h 36 min once serialised to 2" (L4037-4039).
23. Cost of the next rung by the same vehicle: "37,182,145/5,005 = 7,429 outer slices, not 323 ... a FLOOR of 134 h at this round's measured 65 s/slice, ~170 h with the inner-loop factor" (L4055-4058); elsewhere "measured dead at ~610 h for the next rung" (L4097).

### c. UNEXPLAINED REGULARITIES

1. "maximal gaps are mirror-paired (W_1(F) >= 2 at 7/7)" (L3898-3899) - stated as measured at 7/7; no mechanism given in this range.
2. "the real F_2 sits AT OR BELOW that typical value (F_2 - R_2 = 0, -1, -3, -8, -11, -6, -8): the machine is anti-correlated beyond random at the pair level" (L3941-3943) - 7/7, no mechanism given.
3. Adjacency law "A(M) <= q' ... holds 7/7 with A/q' climbing 0.38 -> 0.89" (L3949-3950) - no mechanism; predicted to die at 37, undecided.
4. "the survivor system needs one more order of history than the plain system (plain A_4 exact 7/7, R49)" (L3921-3922) - stated; no reason given.
5. A_4 "clears the NEXT step's two-gap budget at every step (margins +12 +12 +17 +21 +17 +2)" (L3919-3920) - measured at 6 steps; last margin +2; no mechanism.
6. "at 37 the maximiser CONTAINS the max gap with the minimal partner, unlike m29/31 (mid-size pairs (20,35), (33,35)) - the regime flipped" (L3952-3953) - no mechanism.
7. Edge-only CEGAR stall value coinciding with the histogram wall and the corridor wall, "(50 / 67 / 86 measured)" (L3903-3905) - reported as three computations agreeing.

### d. OWNER'S WORDS

None quoted. No text in this range is attributed to the human.

Brief / manager items (not attributed to the human in the document):
- "The brief asked one question: WHAT IS THE WEAKEST MACHINE-INDEPENDENT FACT THAT SUBSTITUTES FOR THE ONE INTEGER (F_2(29) = 55) THAT R53's CEGAR NEEDED?" (L3887-3888). Followed through: "Answered in both directions, with the negative proved and the positive verified exact" (L3888-3889).
- "Brief item (b): the deletion ladder F_2(M) <= F(M+1 gear) is numerically sufficient (58 <= 74) but CIRCULAR for induction" (L3933-3934).
- Formalist: "Brief item (1) LANDED WHOLE; item (3) was already discharged by this lane's round-23 addendum; item (2) NOT STARTED" (L3986-3987).
- "(Manager note: this append was filed by the manager from the lane's completed draft at research/data/r24/r24_draft.md - the agent was lost after drafting but before filing. Text verbatim from the draft.)" (L3978).

### e. CLOSINGS

1. The 43->47 candidate words at k=3 and k=4: "(47,63) ZERO ... ALL NINE candidate 4-words ZERO" (L3868-3869). Class (ii): "SAT refutations agree with the independent F_3(43) = 125 prune theorem" (L3871-3872).
2. The 47->53 k=4 words at spans 159/177/194: "kills the 47->53 k=4 words at spans 159/177/194 by theorem" (L3877-3878). Class (ii): cited to the m47 prune, "no 3-window of span in (145, 200] at machine 47" (L3875).
3. Machine-free route to the two-gap statement: "no machine-FREE fact can supply the two-gap statement" (L3897-3898). Class (ii) with the repo's own numbers: "the histogram forces exactly 2F - over the budget F + q' from 19->23 on (-2, -5, -12, -21). By Lateral's Jordan-=-histogram theorem this kills EVERY unitary invariant at once" (L3899-3901); "convexity cannot move it either; only the edge set can" (L3906).
4. Prediction P2 second half, "(A_4 exact) REFUTED - A_5 is the exact order" (L3947). Class (i): A_4 gives "16, 25, 31, 42, 57, 93" against exact "39, 55, 68" at 19->23, 23->29, 29->31 (L3919-3922).
5. Prediction P4, "(slack threshold 60-68) REFUTED - the threshold is the budget itself, 74" (L3948-3949). Class (i): "every U <= 74 certifies and every U in [75, 85] stalls at exactly U" (L3931).
6. Prediction P6, "(F_2(37) maximiser avoids the max gap) REFUTED by Mechanic's own witness [2, 88]" (L3951-3952). Class (i).
7. Deletion ladder as an induction route: "numerically sufficient (58 <= 74) but CIRCULAR for induction - it prices F_2(29) by the F(31) being certified" (L3934-3935). Closed by a one-clause argument inside the document; no refuting instance and no kernel citation. Nearest class (ii).
8. Six-way parallel Lean build: "MADE NEGATIVE PROGRESS - 11 HOURS, ZERO MODULES" (L4035). Class (i): the repo's own run data, "~10.75 h of six-way building produced ZERO completed `.olean`s" (L4037-4038).
9. The per-rung kernel scan vehicle past 23->29: "THE PER-RUNG SCAN VEHICLE ENDS AT 23->29, and this is MEASURED, not judged" (L4054). Closed on a cost extrapolation from measured timings: "a FLOOR of 134 h at this round's measured 65 s/slice, ~170 h with the inner-loop factor" (L4056-4057); restated "the scan vehicle is measured dead at ~610 h for the next rung" (L4097). None of classes (i)-(v) fits exactly; it is a measured-cost closing, not a refuting instance or an impossibility proof.
10. Re-formalising the smaller composed LP certificates: "worth re-formalising only if a fifth rung comes with it; at the existing four it would replace working proofs with smaller ones" (L4090-4092). Dropped, with that reason stated.
11. Offset-walk encoding: "offset-walk ABORTED UNFINISHED at 1,780 s at 8.8 GB peak" (L4017). Class (i): measured run.

### f. LOOSE ENDS

(The shared file ends at L4100, so nothing later in this document picks any of these up.)

1. "STILL OPEN: A_kill(47->53) - four span-141 k=3 words pending, then k=4 (now only spans <= 145 need SAT); restoration there needs k_max <= 4. Orchestrator running, resumable" (L3880-3882).
2. F_3(47): "exact value open only above the 200 cap" (L3876-3877).
3. "P3 (equal nilpotency orders) not decided (m = 3 untested)" (L3947-3948).
4. "P5 ... UNDECIDED - needs Mechanic's m37 pair census" (L3949-3951).
5. "The general-j survivor identity (F_j for j >= 3) is proved but script-verified only at j = 2" (L3957-3958).
6. "MECHANIC - the machine-37 full-period (or COV-SAT) pair census decides P5, and the m37 4/5-tuple dictionary extends the survivor chain to 37->41" (L3961-3962).
7. "FORMALIST - two finite kernel candidates: (i) the survivor identity at one small step (11->13: a finite max-plus closure equal to 16); (ii) the A_5(23) survivor closure = 55" (L3963-3966).
8. "LATERAL - your LP(MF) theorem + my R55 are the same wall from two sides; the SDP-representable w(N) route and this negative should be merged into one statement ('nothing invariant OR convex sees past 2F')" (L3966-3968).
9. "NAMED NEXT CONSTRUCT (not built this round, and why): THE SCAN-FREE DICTIONARY ... Not built because the round's spine was the identity and the obligation measurement; the counter integration is a well-defined next job" (L3970-3975).
10. "A_4 AT 29->31 (brief item 2) NOT STARTED - nothing on disk, `grep A4` in proofs/ is empty, no `Machine31` module. Not a will-not-close" (L4050-4053).
11. "`proofs/DryScan2.lean` is scaffolding ... Flagged, recommended for deletion" (L4062-4066).
12. Dictionary-transfer superset: "Taking it first in round 25" (L4073-4079).
13. "`A_5(23)` survivor closure = 55 ... I will try it first if the 715,697-row digraph does not fit in one declaration. The survivor identity at 11->13 ... queued as target 3" (L4080-4083).
14. "the m13 covering dual ... LP(MF) = closure at one step ... Both accepted as candidates" (L4084-4087).
15. "NAMED NEXT CONSTRUCT (not built this round, and why): the SANDWICH LEMMA, formalised ... Not built because the round was consumed by the scan it makes unnecessary" (L4094-4098).
16. "four lanes filed Formalist-directed offers; none actioned (the round ended at item 1), all recorded as round-25 input" (L4071-4072).

### g. CONSTRUCTION ARGUMENTS

1. "maximal gaps are mirror-paired (W_1(F) >= 2 at 7/7), so G_2 = F and the histogram forces exactly 2F" (L3898-3900). Where it stopped: "convexity cannot move it either; only the edge set can" (L3906).
2. "F_2(M+q') is the SAME max-plus algebra over M that computes F(M+q'), plus ONE transition - a skip of weight d_i + d_{i+1} through the unique SURVIVING opening, guarded by 'cls(d_i) illegal from the current tooth' (T2/T3 arithmetic). PROVED both directions from the merge law + kill-spacing law" (L3908-3912). Where it stopped: "proved but script-verified only at j = 2" (L3958); the chaining of steps is "Not built" (L3974).
3. "So the two-gap statement at a step is LAYER 0 OF THE PREVIOUS STEP'S GENERATOR: R53's 'one extra integer' is a projection of the dictionary the certificate already queries, not a hypothesis" (L3914-3916). Where it stopped: needs the m37 dictionary to extend "the survivor chain to 37->41" (L3962).
4. "R53's loop refined only EDGES, so layer 0 (which uses no edge) was invisible - that is all the 'extra integer' ever patched" (L3925-3926). Where it stopped: "certifies from the machine-free start at all three testable steps" (L3928-3929) - three steps only.
5. "The needed fact is 'not worse than typical' - which no rearrangement-invariant quantity can express; that is WHY the invariant wall is 2F" (L3943-3944). Stopped at that sentence.
6. Deletion ladder: "CIRCULAR for induction - it prices F_2(29) by the F(31) being certified; the survivor route is the non-circular replacement, one gear DOWN and sharper (55). Its slack also thins (F_2(37) = 90 vs F(41) = 91) where the survivor route's does not" (L3934-3937).
7. Scan vehicle (about the Lean scan, not the machine): "The fix does not repeat, because sharing one machine-19 walk across 23 phases and that walk gets 23x longer at the next machine. Everything past 23->29 must come from the sandwich lemma or from a certificate over a bounded-state abstraction" (L4058-4061).

---

## Document 2: docs/proof-search/archive/constructor-full-r1-19.md, lines 1-2111

This document is long; it is reported in stretches, each with the seven lettered subsections. Item numbers restart in each stretch.

## Document 2, stretch 2.1: lines 1-754 (Constructor rounds 1, 2, 3, 4, 5, 6)

Note: the headings run "Constructor round 1" (L1), "round 2" (L195), "round 3" (L323), "round 4 (flagship, with Lateral)" (L456), "round 5" (L551), "round 6" (L658), then "round 8" (L756). No "round 7" heading appears between L658 and L756.

### a. OBJECTS

1. Slot: "Slot `k` = the pair `(6k-1, 6k+1)`. Gear `q` (prime >= 5) **blocks** `k` iff `k = +-c_q (mod q)`, `c_q = 6^{-1} mod q` - equivalently iff `q` divides a member" (L9-10).
2. Window: "`W(y)` = `{k : y < 6k-1 and 6k+1 < y^2}` (both members strictly inside `(y, y^2)`). `N = |W(y)|`. `P` = prime members among the `2N` members, `C = 2N - P` composite members" (L11-13).
3. Root kill: "a composite member `m` of the window is killed at its root by the unique gear `lpf(m) <= sqrt(m) < y`" (L14-15).
4. Census: "`n0 / n1 / n2` = slots with `0 / 1 / 2` composite members (**twin / fragile / double**)" (L17-18).
5. Condition X: "there exists a window `W(y)` containing no twin - every slot of `W(y)` has at least one composite member, i.e. receives at least one root kill" (L20-22).
6. R(q): "number of window members whose least prime factor is `q`" (L33-34), with "R(q) = [y < q^2 < y^2] + #{r prime > q : y < qr < y^2} + H(q), square + coprimes + higher-order `H(q)`" (L46-48).
7. PT(q): "number of `q`'s root kills whose slot partner is prime" (L75).
8. Prefix margin and run excess: "the prefix margin `N(t) - P(t) = n2(t) - n0(t)`" (L73); "the run excess `max_I [P(I) - N(I)]`" (L89-90).
9. Pair-coincidence bound: "n2 <= L * s(z) + g(g-1), s(z) = (sum 1/q)^2 - sum 1/q^2 over gears 5..z" (L153).
10. The double set D: "one fixed subset `D = {k : both 6k+-1 composite}` of the integers, the union of the pinned `+-r_{qq'}` classes; a window merely slides along it" (L221-222).
11. Onset lag: "`k_start(y)` = first window slot, `k1(y)` = first double slot at or above `k_start`, and the **onset lag** `L0(y) = k1 - k_start`" (L228-229).
12. L*: "`L0(y) <= L* = 27129` for every `y`" (L240).
13. Descent step and layer band: "every twin of W(y') lies in `(y', y]`" (L288); "layer band `(y'^2, y''^2)` (y'' = nextprime(y'))" (L292).
14. Statement CUM: "For every prime y >= 5, the window (y, y^2) contains a run I of consecutive slots with P(I) > N(I)" (L333-334); CUM_band: "the run can be demanded inside the bottom band (y, y + Delta)" (L336-338); "E(y) := max over runs of [P(I) - N(I)]" (L344).
15. Tower of inputs T1 / T2 / T3 (L431-439).
16. Gear-mark types: "type 0 (no mark) <=> both members prime (twin) ... type 1 (one mark) <=> exactly one prime (fragile) ... type 2 (both marked) <=> both composite (double)" with "d_k = [k is type 2], D(t) = sum d_k, and p_k = # prime members" (L469-473).
17. X-consistency equation: "X(y) (zero twins in the window) holds iff P(t) = t - D(t) for every t in [1, N] iff p_k + d_k = 1 at every slot" (L477-479).
18. Supply decomposition: "D(t) = (guaranteed part, from the twins below y) + (alignment-rated part, from all other prime pairs below y)" (L489-491); closed form "x = (q'(b0 + iq) - 1)/6, b0 = (2 + m0 q)/g, m0 = (-2 q^{-1}) mod g, i = the mod-6 alignment" (L484-485).
19. Headroom ratio: "rho(t) = (t - D(t)) / (2H/lnH)" (L519).
20. Multiplicity and moments: "m_k = omega_L(k) * omega_R(k) ... S1(t) = sum m_k (the cross-root hit schedule; Mechanic's S_pair), M2(t) = sum m_k^2 (second moment), n2(t) = #{m_k >= 1}" (L560-565).
21. Compression form: "M(t) = M_X(t) := S1(t) / (t - P(t))"; "M_real(t) = S1(t)/n2(t)" (L570-572).
22. C_CS: "ceiling C_CS = M2/S1" (L591).
23. Inversion zone: "define R(t) = (S1^2/M2)/(t - P). Wherever R(t) > 1, moment arithmetic alone forces n2 > t - P, i.e. n0 > 0 - X refuted with no twin exhibited" (L608-610).
24. eff and boost: "R = eff * boost: eff = (S1^2/M2)/n2 (Cauchy-Schwarz efficiency ...) and boost = n2/(t-P) = 1 + n0/(t-P) (the twin surplus, the zone's only fuel)" (L667-669).
25. Mirror involution: "The involution k -> -k (any period) maps members 6k+-1 to -(6k-+1), so it swaps omega_L and omega_R and fixes m(k)" (L713-714).
26. LP moment-problem ceilings C2_int, C3(capped), with "the arithmetic cap m <= (log_5 y^2)^2 is a theorem" (L720-722).

### b. EXACT LAWS

1. L1 (slot cap): "No gear blocks both members of a slot: `q | 6k-1` and `q | 6k+1` imply `q | 2`, impossible for `q >= 5`" - proved in the text (L26-30).
2. L2 (partition of supply): "sum_q R(q) = C = 2N - P (asserted in the script, all y) with **zero double-counting**" (L32-38).
3. Horizon: "the top gear contributes nothing interior; verified `R(top) = 0`" (L15-16).
4. Census identities: "`n0 + n1 + n2 = N`, `n1 + 2 n2 = C`, `P = n1 + 2 n0`, and therefore N - P = n2 - n0" - "hold always, asserted" (L54-57).
5. Zero-slack theorem: "Under X (`n0 = 0`) the census is *forced*, globally and in every prefix `(y, t]`: n1(t) = P(t), n2(t) = N(t) - P(t) = C(t) - N(t)" (L59-62).
6. C1-C4 stated as exact consequences (L68-81); C2 prefix form "P(t) <= N(t)" (L85-87).
7. Computed at y = 13, 23, 47: table L96-99; per-gear supply L103-109; "deficit `= 2 n0` exactly (18 at y=13, 42 at y=23, 122 at y=47)" (L111-112).
8. "At `y = 13` and `y = 23`, **C1 already fails**: `P - N = +7` in both windows" (L118); at y = 47 "C2 still fails by 7: the run of 39 slots with members in `(53, 283)` carries 46 primes" (L125-127).
9. "`(119,121)` is the first double-composite slot in the whole integer line - every slot `k <= 19` has a prime member" (L130-132).
10. 5a equivalence: "some run has `P(I) > N(I)` iff the window has a twin" (L138).
11. 5b computed: "`s(127) = 0.959`, `s(139) = 1.005`" (L156).
12. Roots-of-unity law: "slot k is hit by both iff `36 k^2 = 1 (mod qq')`"; "A slot is double (both members composite) iff `6k` lands on a nontrivial root of unity mod qq' for some active pair" - proved in the text; "Verified both directions on the full window of y = 47 (359 slots)" (L203-217).
13. Onset law: "Unconditionally, `n2 = 0` on the first `L0(y)` slots of the window" (L231).
14. Unconditional cap: "`L0(y) <= L* = 27129` for every `y` (`6 L* + 2 = 162776`, `e^12 = 162755`)" - from Montgomery-Vaughan / Brun-Titchmarsh (L237-242).
15. Measured onset census, 442 windows, 13 <= y <= 3163: "max L0 = 17 (at y = 13); L0 = 0 in 153/442 windows ...; >= 1 twin strictly before the first double in 132/442 windows" (L244-252); "In 310 of 442 real windows the onset prefix contains *no* twin" (L268).
16. Descent step (exact): "If W(y) is twin-free, then for every prime y' with `sqrt(y) < y' < y`: every twin of W(y') lies in `(y', y]` - the window W(y') ends in a terminal twin-free run of `(y'^2 - y)/6` slots" (L287-289).
17. Layer-band slack, measured: "y' = 97: band 132 slots, stride ~60, ratio 2.2; y' = 997: band 4012 slots, stride ~206, ratio 19.4; y' = 9973: band 113220 slots, stride ~489, ratio 231.4" (L312-314).
18. CUM equivalence: "CUM is exactly equivalent to Reduction A" - "proved both ways in two lines each" (L340-348).
19. Full-window margin table y = 47..5003: E(y) = 7, 4, 3, 3, 3, 3, 3 (L371-378); "min M(t): -7 (47), -4 (101), -1 (199), 0/-1 from 503 up, always within the first few slots (Mechanic: no negativity at t >= 5 for y >= 1e4, 125/125 windows)" (L380-381).
20. Band length: thinnest "when (y', y'') is itself a twin pair ... exactly 4*sqrt(x) + 4" (L405-406).
21. "Computed curiosity: x^0.525 < 4*sqrt(x) until x = 4^40 ~ 1.2e24" (L424).
22. Arithmetic census theorem (unconditional): "P(t) = t - D(t) + n0(t) for every prefix t (identity, no hypothesis)" (L466-475).
23. "g = 2 pairs (twins below y) are the unique gap class with m0 = 0, pinning at u' <= (y+1)/6 - anchored at the window's bottom edge, unconditionally" (L486-488).
24. Computed y = 101, 211, 503: table L495-499 ("all assertions pass at every one of the N prefixes", L493); "the equation fails everywhere, by exactly the twin count" (L502-503).
25. "the headroom ratio rho(t) ... is provably <= 1 ... and measured at max 0.47-0.48, drifting monotonically toward 1/2" (L519-521).
26. Compression identity: "M_X / M_real = 1 + n0/(t-P)" (L572-573).
27. Tool inventory table y = 211..5003 (L581-585); "Bonferroni-2 ... VACUOUS at every scale and every checkpoint tested" (L589-590); "C_CS/M_X is 1.26 -> 1.58 and GROWING" (L594-595).
28. Inversion zone: "the zone {t : R(t) > 1} is NONEMPTY at every y tested" - 7 values y = 101..10007, table L612-619. "Worked instance (y=503, t=4): prefix moments S1=3, M2=5 give n2 >= 9/5 > t-P = 1 - the twin (521,523) forced by arithmetic plus the prime count, not found by search" (L621-622).
29. Zone ladder to y = 10^7 (L672-684): "EMPTY (T = 200000)" at y = 5000011 and y = 10000019.
30. Revival: "found and verified at y = 5000087, 5000101, 5000539 (twin within <= 4 slots; sup R = 1.923, eff 0.962, boost 2.0 ...)" (L697-699).
31. "'the zone revives for infinitely many y' is equivalent to the twin prime conjecture" (L701-702).
32. Mirror theorem: "Every mirror-augmented prefix-pair moment is therefore exactly twice the original, P doubles too, and every ratio in this programme (R, eff, boost, M_X, every ceiling) is invariant" (L714-716).
33. LP ceilings table (L724-728); "at the y=10007 zone edge ... n2 >= 7744 > 7702 = demand" (L730-732); "at y=50021's band the bound reaches 25,093 vs demand 25,157: short by 64" (L735-736).

### c. UNEXPLAINED REGULARITIES

1. "In all three windows the violating run lives entirely **below member 283** - the bottom band. The first twin arrives at slot #1 or #2 of the window every time" (L128-129).
2. "E(y) collapses to a flat 3 and the realising runs shrink to 3-5-slot dense clusters a bounded-looking distance above y (283, 1277-1303, 2657-2713, 5639-5659 - always within ~700 of y in these samples; measured, no law claimed)" (L383-385).
3. "min M(t) ... always within the first few slots (Mechanic: no negativity at t >= 5 for y >= 1e4, 125/125 windows)" (L380-381).
4. rho "measured at max 0.47-0.48, drifting monotonically toward 1/2" (L520-521); the text's comment is "the parity factor 2, photographed live in the ledger" (L522).
5. g = 2 share "measured at 5-9% of split incidences at every scale and depth tested" (L535-536).
6. "the alignment i = 0 lands (~51% of large pairs, measured by Lateral)" (L489).
7. "The forced twin-free run exceeds every measured stride by a growing factor - the input is measured-true with widening slack and proven nowhere" (L316-317).
8. Inversion zone "NONEMPTY at every y tested" for y = 101..10007 (L610), "persistent through y = 10007" (L631-632); then "revives sporadically" (L689).
9. "Order 3 with conservative tail handling adds NOTHING (LP2 = LP3 everywhere; the cubic never enters the optimal basis)" (L733-734).
10. "thinnest bands occur exactly at twin endpoints, the self-reference sitting at the binding case - remains uninterrogated as a mechanism" (L449-450).
11. Onset lag "measured collapsing to 0 (max 17, at y = 13)" (L274).

### d. OWNER'S WORDS

None attributed to the human in this stretch.

Brief / manager items (the document says "the manager"; no words are attributed to the owner):
- "Proposed round 2 (two concrete chunks) - as steered by the manager, executed in sections 7-9" (L174). Both chunks were executed (sections 7-10) and each ended at a stated limiting event (L273-278, L317-319).
- "The descent, stated exactly and stopped (one page, per manager's caution)" (L285).
- "this is the manager's ~1/2-window stride event" (L290).
- "**The manager's expectation 'the ceiling lands at exactly 2x the need' is settled negatively by computation - the measured behaviour is the opposite.**" (L592-594). Followed through: computed, "C_CS/M_X is 1.26 -> 1.58 and GROWING" (L594-595).
- "Answers to the mandate" (L686); "The revival law, and the adversarial conclusion the manager ordered" (L696); "Maximum-skepticism verdict, as demanded" (L703).

### e. CLOSINGS

1. C3 as an independent test: "the deficit *is* twice the twin count, so C3 is a restatement, useful as attribution ... rather than as an independent test" (L112-114). Class (ii): by the identity "deficit `= 2 n0` exactly" (L111).
2. The run condition as a shortcut: "5a. The run condition is an equivalence, not a shortcut" (L137). Class (ii): "A twin slot is itself a run with excess +1" (L137-138).
3. Pair-coincidence doubles bound: "limited by an exact empty-intersection event" (L147). Class (iii) with computed numbers: "`s(127) = 0.959`, `s(139) = 1.005`" against "(Brun-Titchmarsh)" (L156-161); "Same shape as corpus 5.2" (L161).
4. Count layer past the density crossover: "by 5a proving they always exist is Reduction-A-strength" (L167-168). Class (iii).
5. Double-onset route: "The double-onset route cannot produce the contradiction by itself" (L273). Class (i): "In 310 of 442 real windows the onset prefix contains *no* twin: the perfect prime/composite alternation X demands there is actually realised" (L268-269). The named missing fact carries a label as well: "a **superdense short-interval prime lower bound at density 1/6**, Hensley-Richards strength" (L262-263).
6. Descent: "as first sketched the descent re-derives Reduction A at constant ~1/2 and proves nothing new" (L297-298); "Paused here: the limiting event is the absence of any bounded-gap localisation theorem at exponent 1/2 (an imported corpus limit ...), not a fact about the machine" (L317-319). Class (iii).
7. CUM: "Verdict: CUM is exactly equivalent to Reduction A. Not a strengthening, not a weakening, not a new statement" (L347-348). Class (iii) ("this is the conjecture"), supported by the two-line equivalence proof at L342-345. Residual: "diagnostic ... and bibliographic ... - not logical leverage" (L390-392).
8. Layer-band route: "Scoping verdict ... (density: already proven, with room to spare) + (localisation: a Legendre-class open problem, exponent deficit 0.025 anchored at the BHP floor) + (parity: the full 246 -> 2 step, no partial result)" (L441-444); "Stop." (L452). Class (iii): Legendre, Baker-Harman-Pintz, Alweiss-Luo, Maynard-Tao, Zhang named (L412-439).
9. X-consistency overdetermination: "Verdict: the equation is satisfiable, for an exact reason ... every unconditional ceiling sits a parity factor above it" (L526-528). Class (ii) by the in-text argument (L507-524) with a label ("parity factor"); "It quantifies the recursion; it does not close it, because the alignment-rated 91-95% is empirically ample and nothing unconditional forbids it from covering the loss" (L538-540).
10. Count-level attack via the MV constant: "that constant's rigidity is itself parity-class (improving Brun-Titchmarsh uniformly is known to force Siegel-zero consequences - Motohashi's classical observation ...)" (L544-546). Class (iii).
11. Union bound: "never a ceiling; no forcing content" (L587-588). Bonferroni-2: "VACUOUS at every scale and every checkpoint tested" (L589-590). Class (i), measured.
12. Second-moment ceiling at 2x the need: "settled negatively by computation" (L593-594). Class (i): table L581-585, "C_CS/M_X is 1.26 -> 1.58 and GROWING" (L594-595).
13. Large sieve / Selberg: "same content as C_CS"; "the WRONG direction against X, which asserts n0 = 0; no upper bound on n0 contradicts 0" (L601-605). Class (ii) by in-text argument.
14. Turning the inversion zone into a theorem: "needs P(t) > t - S1^2/M2 - a short-prefix prime LOWER bound ... superdense class; nothing unconditional is published below the 0.525 exponent (imported corpus limit)" (L623-627). Class (iii).
15. Inversion zone as a certificate for all y: "no certificate 'R(t*) > 1 for all y' can exist short of the conjecture itself - the inversion zone is a DETECTOR of bottom twins ... never a generator" (L703-706). Class (iii) ("the conjecture itself"), together with class (i) instances: "EMPTY (T = 200000)" at y = 5000011 and y = 10000019 (L682, L684).
16. Third-moment front: "opened, computed, closed" (L710). Class (i): "LP2 = LP3 everywhere" (L733); "<3% movement against a 48% gap" (L747-748).
17. Mirror-awareness at the moment level: "**Mirror-awareness is vacuous at the moment level**" (L717). Class (ii): the mirror theorem, L712-716.
18. The compression frontier / the twin mass: "The twin mass is a reporting metric - the exactness scoreboard - not a mechanism" (L744-745); "The count/moment yields are banked; the open mechanisms belong to the structural workstreams" (L751-752). Nearest class (iv): closed as a metric / count.

### f. LOOSE ENDS

1. "Prefix double censuses are therefore computable by semiprime arithmetic alone, with no primality testing (handed to the Mechanic)" (L222-224). Not picked up again in this document.
2. "the adjacent MACHINE event - thinnest bands occur exactly at twin endpoints, the self-reference sitting at the binding case - remains uninterrogated as a mechanism and is a candidate reopening" (L448-450). Not picked up again in this stretch.
3. "The genuinely open middle ground remains the review's multiplicative tail bound, which CUM neither implies nor needs" (L392-394). Picked up in round 8 (L756 on).
4. "Mechanic's per-gear R_q(t) CSV was not yet posted at computation time ... the per-gear refinement composes with theirs when it lands" (L459-462). Not picked up in this stretch.
5. "any edge from the mirror must use positions jointly with signs, not moments of any order" (L717-718). Not picked up in this stretch.
6. "forcing must come from placement/pin/alternation-level structure" (L745-746); "the open mechanisms belong to the structural workstreams" (L751-752).
7. "an improvement of the MV/Brun-Titchmarsh constant 2 toward 1 at H ~ y^2 would squeeze the measured rho -> 1/2 against the ceiling" (L542-544). Priced, not pursued.
8. Round-1 lead "the bottom band is the proof target" (L133) and "the next layer must use placement in the bottom band" (L168): picked up in round 2 (L176-182, L226-278) and ended at L273.
9. Round-2 redirection "from 'first double' to 'doubles deficit over cumulative prefixes'" (L283): picked up in round 3 (CUM, L333) and ended at L347.
10. Round-5 "one unexhausted direction": "positional (mirror-aware) third-moment bounds on the starved bottom band" (L651-652): picked up in round 6 and ended at L739-750.
11. Round-2 item "check whether the layer law ... can turn the descent into an induction" (L188-191): picked up in section 10 (L300-319) and section 12, ended at "Stop." (L452).

### g. CONSTRUCTION ARGUMENTS

1. Slot cap: "No gear blocks both members of a slot: `q | 6k-1` and `q | 6k+1` imply `q | 2`" (L26-27). Complete as stated.
2. Double onset in the integer line: "the first double cannot arrive before `k = 20` ... The race C2 monitors (doubles vs twins from the bottom) is lost immediately in every real window" (L129-133). Where it stopped: "Past the density crossover (`y > ~403`) the *average* no longer forces excess runs, and by 5a proving they always exist is Reduction-A-strength" (L166-168).
3. Admissibility: "no congruence obstruction can block it: the 46-prime pattern of `[53, 283]` is admissible as a constellation ... nothing mechanical forbids an excess run from recurring above any height" (L141-145). Stopped at that sentence.
4. Doubles pinned: "the doubles' locations carry **no freedom at all** - they are one fixed subset `D` ... a window merely slides along it" (L220-222). Carried into the onset law (L231).
5. Onset: "no gear pair can place a double there - the nearest pinned landing is at `k1`. Hence **under X the onset prefix is perfectly fragile**" (L231-234). Where it stopped: "In 310 of 442 real windows the onset prefix contains *no* twin ... The onset prefix is therefore **consistent** with X, and no theorem can refute X inside it" (L268-270).
6. Descent: "X at y forces every layer band `(y'^2, y''^2)` ... lying above y to be twin-free" (L291-293); "inside it, by the layer law + horizon theorem, twinhood is decided by the gears `<= y'` except at an explicit list of at most a few semiprime slots" (L304-305). Where it stopped: "It remains bounded-gap strength and unproven" (L308-309); "Paused here" (L317).
7. Two sides one arithmetic: "the census theorem makes the demand side ITSELF gear arithmetic (the horizon theorem is precisely the statement that primality above y = non-divisibility below y) ... The equation system collapses back to 'n0(t) = 0 for all t' with no residual structure" (L511-514).
8. Guaranteed supply line: "a twin-free window above requires, among its doubles, the pins manufactured by the twins below. It quantifies the recursion; it does not close it, because the alignment-rated 91-95% is empirically ample and nothing unconditional forbids it from covering the loss" (L537-540).
9. Compression: "X demands compression harder than reality by exactly the twin share. **A contradiction requires an unconditional ceiling C(t) on achievable mean multiplicity with C(t) < M_X(t) somewhere.**" (L573-575). Where it stopped: "At window scale the ceiling is 5.24 vs need 3.54 - the ~48% chasm is untouched" (L736-737).
10. Bottom-band starvation: "the bottom band is structurally n2-starved - no double before absolute slot 20, and the guaranteed g=2 supply lands prime-membered (U-pins), subtracted from n2 exactly where X's demand starts. This starvation is what CREATES the inversion zone" (L640-643). Where it stopped: "the inversion zone is a DETECTOR of bottom twins ... never a generator" (L704-706).
11. Mirror: "The involution k -> -k ... swaps omega_L and omega_R and fixes m(k) = omega_L*omega_R ... **Mirror-awareness is vacuous at the moment level**" (L713-717).
12. Revival self-reference: "every twin (p, p+2) lies in the first slots of the window of any prime y just below p, so **'the zone revives for infinitely many y' is equivalent to the twin prime conjecture**" (L700-702).

## Document 2, stretch 2.2: lines 755-1549 (Constructor rounds 8, 9, 10, 11, 12, 13, 14, 15)

### a. OBJECTS

1. F(2,y), the exact consecutive-machine chain (adjacent frame): "F(2,y) = 6, 15, 21, 33, 54, 75, 102, 129, 174, 264, 273, 309, 354 at y = 5..47 ... F(2,53) >= 420 partial" with "requirement F(2,y) < (y^2-y)/2" (L758-763).
2. Step ratio and budget: "r = F'/F per consecutive step, against the window budget (q'/q)^2" (L767-768).
3. Increment law / tolerance hypothesis: "F(M+q) - F(M) <= alpha*q ... at every consecutive-gear step with q > 47" (L800); critical constant "alpha*(y) = [(y^2-y)/2 - 354]/[S(y) - 328]" (L808).
4. Saturation regime "(q - 1 > F(M))" and in-range regime "(q <= F(M))" (L825, L832).
5. Decomposition "incr = (F2 - F) + excess" and the fuel gate: "excess > 0 requires a chain word ((s, q-s) alternation among consecutive openings) present in the current gap word" (L834-838).
6. Lemma 1 "(a) top-gap anti-clustering: F2 - F <= alpha1*q" and lemma 2 "(b) fuel-merge control: excess <= alpha2*q" (L841-846).
7. The "FOURTH wall ... **extreme-value control of sieve patterns**" (L860-861); called "Wall V" from L951.
8. Exposed set E: "exposed slots lie in the 15-residue set E mod 35 (gears 5, 7)" (L888-889).
9. Endpoint set A(G): "a mod 35 in A(G) = {r in E : r+G mod 35 in E}" (L892); adjacency set "A3(G1, G2)" (L897-898).
10. Escape distance: "every (G1, G2) is within L1 distance 1 of a corridor-ALLOWED pair" (L909-910).
11. Local capacity cap: "rho*S - 1 <= sum 2*ceil(S/q), so F2_k(y) <= (2#K + 1)/(rho - 2 sum 1/q)" (L921-922).
12. Frames: "k-frame below; adjacent/halved = 3 x k-frame" (L882-883).
13. Top stratum: "the top stratum (maximal gaps) occupies 4-6 classes mod 385" (L967-968).
14. Dangerous pair and tiers: "dangerous pair (s1,s2) = adjacent gap sizes with s1+s2 > F_k + alpha1*q'/3" (L974-975); tier A "(A3 empty)", tier B "(385-disjoint)", tier C "residual" (L977-978).
15. Excess: "excess(M, q') := F(M+q') - F2(M)" (L996); k-chain: "k consecutive M-openings all deleted by q'" (L997-998).
16. Consecutive-sum spectrum: "F_j(M) = max sum of j consecutive gaps (F_1 = F, F_2 = F2)"; "k_max = the longest realized chain" (L1017-1023).
17. Tail run: "T = the longest run of consecutive gaps >= 2u'", 2u' = "the smallest positive representative of +-3^{-1} mod q'" (L1069-1075).
18. Literal chain: "interior spacings exactly the alternating {2u', q'-2u'}" (L1080); litcap = "a function of q' mod 210 ONLY" (L1083).
19. Padded link: "a qualifying spacing outside the literal pair, hence >= q'" (L1099-1100); restated "A padded link is two kills at the same tooth, so its interior gap is = 0 mod q', i.e. >= q'" (L1347-1348).
20. Q_{k+1}: "max sum of k+1 consecutive gaps with middles >= 2u'" (L1104-1105); Q^qual: "restricts the round-11 spectrum to windows whose interiors are all in V(q') = {v = 0, +-2c mod q'} with at least one padded" (L1362-1364).
21. Word set W(q') and compatibility: "the alternating words in {a,b} of length <= L-1 together with the padded words ... Call w COMPATIBLE if some tooth residue r in {c, q'-c} has all partial sums r + (prefix of w) again in {c, q'-c}" (L1160-1164).
22. FS_max: "FS_max(w; M) = max over occurrences of w in M's gap word of (gap before + gap after)" (L1169-1170).
23. Word-indexed formula: "F(M+q') = max( F2(M), max over COMPATIBLE w in W(q') of [ span(w) + FS_max(w; M) ] )" (L1166-1167).
24. Carrier: "S_m(w) = {r in E_m : every partial sum r + w_1..w_j in E_m}" (L1258); tier-A feasibility of a flank pair (L1260-1261).
25. phi: "FS_max(w; M) <= F(M) + phi(q'), phi(q') <= 2.5q'/3 - span(w)" (L1315).
26. Parts (A)-(E) of the tolerance hypothesis (L1458-1466).

### b. EXACT LAWS

1. Ratio table, 12 steps 5->7 .. 43->47 (L770-783): "Per-step multiplicative bounds of the exact budget shape r <= (q'/q)^2 are FALSE at 6 of 12 steps" (L785-786); "cumulative: sum ln r = 4.078 vs budget 4.481; margin ratio flat at 0.32-0.44" (L783).
2. "Uniform ratio caps r <= c > 1 cannot close, by exact counting: pi(y) steps against a y^2 budget force the per-step geometric mean to 1" (L787-788).
3. Tolerance theorem (conditional): "If the increment law F(M+q) - F(M) <= alpha*q holds at every consecutive-gear step with q > 47 ... then F(2,y) <= 354 + alpha*(S(y) - 328) < (y^2 - y)/2 for every prime y >= 53 ... Checked exactly at every prime y in [53, 10^6]: zero failures, worst ratio 0.6557 at y = 113 (alpha = 3); beyond 10^6 by Rosser-Schoenfeld" (L799-806).
4. "alpha*(y) ... = 5.64 at y = 101, 8.71 at 10^4, 13.3 at 10^6 - asymptotically ln y" (L808-809).
5. Saturation regime: "YES, a theorem. No two consecutive openings can both be deleted (deletion spacing >= q-1 adjacent), so F(M+q) = F2(M) [gear-recursion, proved], and incr = F2 - F <= F < q" (L825-828).
6. In-range regime, measured: "(F2-F)/y <= 1.24; excess/q <= 1.62, both at their separate maxima"; fuel census "11808/62/0 at gears<=19; k=4 first at gears<=29 ... 70,964 pairs at gears<=31/q=37" (L835-839).
7. Endpoint law and adjacency law: "proven, one line each; verified at every gap in five full periods" (L887-888); "G = 34 mod 35 forces a in {3, 18, 33}" (L893); "**294 of the 1225 length-pairs mod 35 have A3 empty**" (L898-899).
8. Escape distance = 1, "Computed over all 1225 pairs" (L908-910).
9. Local capacity caps, computed: "base {5,7} -> F2_k(11) <= 12 (actual 11 - TIGHT); F2_k(13) <= 54 (actual 16); y = 17: VACUOUS ... base {5..17} -> F2_k(23) <= 72 (actual 39); F2_k(29) <= 11441 (near-vacuous); y = 31: VACUOUS" (L925-928).
10. Record census, measured: "4-20 maximal gaps per period (mirror-paired), and the minimum separation between record gaps is **0.45-2.29% of the entire primorial period**" (L935-937); alpha1 evidence "0.92, 0.88, 1.10, 0.78, 0.52 (gears<=11..23), corpus continuation 1.16 max at add-31, 0.15 min at add-41" (L940-942).
11. Top-stratum adjacency: "At every machine y = 13, 17, 19, 23 ... the class-level adjacency test ... returns EMPTY at all four machines. Two maximal gaps can never be adjacent, certified by class arithmetic alone (given the address census, one period scan each)" (L967-972).
12. alpha1 three-tier check: dangerous pairs 14 / 38 / 78 / 230 at machines 13 / 17 / 19 / 23, "realized NONE - closes" at all four (L977-982).
13. Full merge census, five steps 11->13 .. 23->29 (L1002-1008): excess_k = 0, 2, 0, 3, 4; "The identity excess = interior_sum - (F2 - g_L - g_R) verified at all five steps" (L1013-1014).
14. Spectrum reduction, "rigorously": "F(M+q') <= F_{k_max+1}(M) and excess <= F_{k_max+1}(M) - F2(M)" (L1019-1021); measured spectrum table j = 1..6, machines <=11..<=23 (L1025-1029); "k_max <= 3 at all five steps, increment sums 9-19 against budgets 2.5q' = 32-72" (L1043-1044).
15. Tail-run cap theorem: "k_max(M, q') <= T(M, 2u') + 1"; "Measured T = 3, 2, 4, 3, 4, 5 across steps 11->13 .. 29->31" (L1068-1076).
16. Literal cap theorem: "Computed exactly over all 48 invertible residue classes (verified as a class function against every prime to 5000, zero mismatches): cap 2: 24 classes, cap 3: 4 classes, cap 4: 14 classes, cap 6: 6 classes (q' = 37, 53, 83, 127, 157, 173 mod 210)"; "**Literal chains have at most 6 members, for every gear, forever**" (L1079-1091).
17. "k_max by step = 2, 2, 3, 2, 4 at gears with caps 2, 2, 4, 3, 4"; "**k=5 at q' = 31 is FORBIDDEN mod 35**" (L1093-1096).
18. Residue-free ceiling Q: "EXCEEDS the 2.5q' budget at 4 of 6 steps" (L1104-1114).
19. Word-indexed identity (24.1), with proof sketch "Why an identity" (L1172-1178); verified: "The identity holds exactly at every step, and **every step is WITHIN the 2.5q' budget**" - six steps 11->13 .. 29->31 (L1183-1192).
20. Flank margins, measured: "+7.2 to +21.2 at every word of every step"; "**no top-stratum gap ever flanks a compatible-word occurrence** (counts L 0, R 0 at all 17 word-step pairs), and the largest single flank runs 0.43-0.81 of F" (L1203-1206); count corrected to 16 at L1245-1247.
21. Firing: "Firing is binary, not fractional" (L1218); "at 29->31 the k=4 word (10,21,10) is compatible and does fire, but its tier is 55 < 58" (L1223-1224).
22. Tier-A machine-free theorem: "joint ('both flanks maximal'): FORBIDDEN machine-free at 14 of 16 word-step pairs; marginal ('one flank maximal'): FORBIDDEN machine-free at 9 of 16"; exceptions "w = (8) and w = (15) at step 19->23" (L1269-1274).
23. "gcd(35, q') = 1: the tooth condition defining COMPATIBILITY is CRT-independent of S(w), so firing and tier A never interact" (L1261-1263).
24. Tier A escape re-test: "of the 1225 (gL, gR) residue pairs at w = (10), 408 are tier-A-forbidden, but the **maximum L1 slide to a feasible pair is 1**"; "**every left-flank size 1..60 is tier-A-feasible**" (L1287-1292).
25. Tier B: "at all 16 pairs tier B adds EXACTLY ZERO new exclusions", moduli "35 -> 385 -> 5005 -> 85085 -> 1616615" (L1299-1302).
26. Padding arithmetic: "FS_max <= F + (5/6)q' - span <= F - (p - 5/6)q' - (ell-p)q'/3"; "p <= (F + (5/6)q')/q' ~ F/q' ... (at 31->37: p <= 2.40, so p = 3 is arithmetically impossible ...)" (L1353-1361).
27. Padded tier, measured (L1368-1375): padded gaps "0 of 135", "0 of 1,485", "0 of 22,275", "86 of 378,675 (0.023%)", "6 of 7,952,175", "2,090 of 214,708,725"; "Only the exact value q' ever occurs as a padded gap; no k >= 3 padded window exists anywhere" (L1377-1378).
28. 31->37: "word [pad 37][literal 12], span 49, flanks summing 39, merged 88 = F_k(37), against the requirement FS <= 58 + 30.83 - 49 = 39.83" (L1380-1381); "**The corpus's gear-37 anomaly is the onset of padding.**" (L1383).
29. Non-clustering margins, measured: "minimum opening-distance from a maximal gap to a padded gap = 710 (19->23), 558,331 (23->29), 47,729 (29->31)" (L1406-1407).
30. "The hypothesis incr <= 2.5q' HOLDS at all seven measured steps ... comfortable (37-58% of budget) at the six literal steps, and **2.7% at 31->37**" (L1415-1418).
31. Status table (L1458-1466): (A) word list "PROVEN (r11-12)"; (B) literal span "PROVEN (r11)"; (C) padded span "PROVEN (r14 + mechanic)"; (D) flank bound "OPEN - the sole gap"; (E) both-flanks-maximal "PROVEN (r13)".
32. Constants per measured step, seven steps (L1471-1478); "**FS can exceed F** - at 13->17 and 29->31 the flank sum is 1.09 F and 1.12 F" (L1485).
33. Binding step: "At alpha = 2.5 the requirement is FS <= 39.83 against an actual 39 ... At alpha = 3 ... FS <= 46 against 39 - **margin 7, i.e. 19% of q'**" (L1492-1495).
34. Mechanic's onset rule: "padded supply > 0 requires F(M) >= q', so the first three steps have none by impossibility"; "their literal-only check at 31->37 (71 vs 88 - the record is unreachable without the padded link)" (L1437-1440).

### c. UNEXPLAINED REGULARITIES

1. "margin ratio flat at 0.32-0.44" over the 12 steps (L783).
2. "Measured concentration goes BEYOND the forcing: at gears<=23 (F = 34) the four record gaps sit at {3, 33} - two of the three allowed; at gears<=19 (F = 25, nine residues allowed) all twenty records sit at the SINGLE residue 5" (L893-896).
3. "the minimum separation between record gaps is **0.45-2.29% of the entire primorial period** ... near-maximal gaps are astronomically anti-clustered in reality, five-plus orders beyond what the lemma needs" (L936-939).
4. alpha1 evidence "bouncing, never above 1.2, no growth" (L942).
5. "the isolation law - minimal flanks at maximal gaps - is the empirical reason, but corpus's own correction notes F2 lives at medium gap pairs" (L842-844).
6. Top-stratum classes mod 385 never adjacent at machines 13, 17, 19, 23 (L967-972); "the uniformity-in-y question (the drift of pinned addresses) remains exactly as Lateral posed it" (L990-991).
7. "interior gaps are LITERAL {2u', q'-2u'} at every step with excess > 0 ... interior residues sit exactly on the teeth; and g_L + g_R <= F2 at every argmax" (L1010-1013).
8. "the increments are q/3-SCALE, not F-scale: the best j-window cannot extend by a large gap - the isolation law generalised to all depths, measured" (L1032-1034).
9. "The deep windows exist in the gap word but are not realized (e.g. 29->31: Q_5 = 71 = F+28 vs realized 58 = F+15) - the residue selection carries real weight, factor ~2 at the top" (L1116-1118); "Q plateaus at Q_5 = Q_6 = Q_7 at 29->31" (L1131-1132).
10. "those occurrences sit among small flanks" (L1196); "long words have small flanks" (L1226).
11. "FS_max - F measures -6 to +5, i.e. FS_max <= F + 0.16q' in range against the ~0.5q' allowance" (L1207-1208).
12. "Through 29->31 the padded tier sits a flat +6 above F" (L1378-1379).
13. "Only the exact value q' ever occurs as a padded gap" (L1377).
14. "**the span and the flank trade off**: the two steps with span >= q' (19->23, 31->37) are exactly the two with the most negative (FS - F)/q'; the steps with tiny span carry the big flanks" (L1482-1484).
15. FS at padded occurrences "8, 11, 18 at steps 19->23, 23->29, 29->31 (0.32, 0.32, 0.42 of F) but **39 at 31->37 (0.67 of F)** - the ratio roughly doubles between consecutive steps" (L1505-1507).
16. Corpus increments at the neighbours of gear 37: "(0.220q, 0.837q adjacent) suggest the padded tier is intermittent rather than growing" (L1540-1541).

### d. OWNER'S WORDS

None attributed to the human in this stretch.

Brief / manager items (the document says "the manager" or "the mandate"):
- "Wall verdict, per the map's discipline" (L851).
- "Verdict (honest, per the mandate)" (L944).
- "Verdict on corridor-reachability (the mandate's question)" (L1046).
- "the mandate's test case is answered: **k=5 at q' = 31 is FORBIDDEN mod 35**" (L1095-1096).
- "The machine-free theorem (the derivation asked for)" (L1265); "tier A is the only tier worth formalising, exactly as the mandate anticipated" (L1309-1310).
- "the manager's normalisation fix - my round-13 '~3x margin' was read off the six steps I had computed, which exclude the true binding step 31->37, where the margin is **2.432 vs 2.5 = 2.7%**" (L1340-1342). Followed: "The re-price below uses the binding step" (L1342-1343).
- "The mandate's hypothesis was that a padded link needs a gap of *exactly* q', 'a different and much more common object'. Measured: padded gaps are **rare**, 0.001-0.023% of all gaps" (L1389-1392). Outcome: "the premise is wrong but the conclusion survives, weakened" (L1389).

### e. CLOSINGS

1. Per-step multiplicative budget bound: "FALSE at 6 of 12 steps" (L785-786). Class (i): rows marked OVER in the table L771-782.
2. Uniform ratio caps: "cannot close, by exact counting: pi(y) steps against a y^2 budget force the per-step geometric mean to 1" (L787-788). Class (ii), in-text argument.
3. Saturation theorem as a route for the chain: "the compliant regime and the needed regime are disjoint. The saturation theorem covers far-gear additions, never the chain the conjecture walks" (L829-831). Class (i): "q < F(M) throughout (47 < 354)" (L829).
4. A-priori cap in the in-range regime: "NO a-priori cap" (L832); "corpus 5.5 proved gap structure alone CANNOT bound k in this regime" (L847-848). Class (ii), cited to corpus 5.5.
5. Multiplicative route wall verdict: "The obstruction is a FOURTH wall, distinct from the map's three: **extreme-value control of sieve patterns**" (L860-861), with the comparison "sharper than Iwaniec's theorem - unproven even where parity does not obstruct" (L858-859). Class (iii).
6. Residue laws capping sizes: "The decisive negative: residue laws cannot cap sizes ... No alpha1 follows from bounded-modulus arithmetic, however many corridor levels are stacked" (L908-916). Class (ii): escape distance computed "over all 1225 pairs" plus the bounded-modulus argument (L913-914).
7. Local capacity: "it dies on Wall I" (L918-919). Class (i): "y = 17: VACUOUS (2 sum 1/q = 0.453 > 3/7)", "y = 31: VACUOUS" (L926-928), with label "the two-scale squeeze of corpus 5.2 in local form. Wall I" (L931-932).
8. Corridor method for alpha1: "The corridor method does NOT give alpha1 ... which is exactly the extreme-value structure of Wall V" (L944-951). Class (iii) (the repo's own wall label), resting on closings 6 and 7.
9. Adjacency of two top-stratum classes: "NO" (L964); "returns EMPTY at all four machines" (L970). Class (ii) per machine (class arithmetic given the address census).
10. Size half of lemma 2: "the escape-distance obstruction applies verbatim to spectrum increments ... flatness = Wall V proper, unified with lemma 1" (L1050-1054). Class (iii), citing the round-9 argument.
11. "fuel does not fold into flatness for free" (L1103). Class (i): the Q-ceiling "EXCEEDS" rows at 11->13, 17->19, 23->29, 29->31 (L1109-1114).
12. Literal k = 5 at q' = 31: "FORBIDDEN mod 35 (the word (10,21,10,21) needs 5 walk members; cap(31) = 4)" (L1096-1097). Class (ii).
13. Firing ratio as a strengthening: "The firing ratio does not strengthen the ceiling (honest answer). Firing is binary, not fractional" (L1217-1218). Class (ii), in-text argument.
14. Trivial flank bound: "the trivial bound FS <= 2F is useless (gives incr = O(F), not O(q'))" (L1213-1214). In-text.
15. Tier A for the sum bound: "Why tier A stops short ... tier A cannot see sizes" (L1284-1285). Class (i)/(ii): "maximum L1 slide to a feasible pair is 1" (L1288-1289); "every left-flank size 1..60 is tier-A-feasible" (L1292).
16. Tier B: "**B is not a tier at all here**" (L1308). Class (i): "at all 16 pairs tier B adds EXACTLY ZERO new exclusions" (L1301-1302), with structural reason at L1302-1305.
17. Tier C: "provable only by the full period scan (... 3.3e10 at 31->37, already past kernel reach)" (L1306-1307); "unscalable" (L1309). Closed on cost.
18. Remaining content of the tolerance route: "near-maximal gaps do not cluster, at pinned addresses ... it is Wall V with bounded complexity" (L1329-1331). Class (iii) (repo's wall label).
19. "Lateral's withdrawal (the cap-6 theorem covers LITERAL chains only; padded links have no analogue)" (L1338-1340). A withdrawal recorded; no instance quoted here.
20. Mandate premise that a q'-gap is "much more common": "the premise is wrong" (L1389). Class (i): "padded gaps are **rare**, 0.001-0.023% of all gaps" (L1391-1392).
21. Padding as a different attack: "This is still the non-clustering family - Wall V - so padding does not open a different attack" (L1399-1400); "The alternatives were checked and fail: rarity alone cannot bound a max; tier A is size-blind (round 13); tier B is dead (round 13); tier C is the unscalable period scan" (L1403-1405). Class (iii) with internal citations.
22. "the tempting clean bound 'FS <= F' is FALSE" (L1486). Class (i): "at 13->17 and 29->31 the flank sum is 1.09 F and 1.12 F" (L1485).
23. "Does the padded winner cap its own flank? NO" (L1500). Class (i): "measured FS at padded occurrences is 8, 11, 18 ... but **39 at 31->37 (0.67 of F)**" (L1505-1506).
24. Round-15 verdict: "**Equal in kind.** The residue is still a max-of-gap-sums statement: Wall V" (L1530). Class (iii).

Reopening recorded (not a closing): "**Per-step increment bounds DO deliver - corpus 6a's closure holds only for the elementary odd-sum chain.**" (L811-812).

### f. LOOSE ENDS

1. F(2,53): "the running search sits at >= 420 (incr >= 66 = 1.245q so far, unfinished)" (L816-818). Not resolved in this stretch.
2. "Amendment filed to the attempts map" (L863).
3. Endpoint and adjacency laws "kernel-checkable - offered to Formalist/Harvester" (L903-904). (L1255-1256 later says the A3 shape was "the 3-point no_11_11_chain shape Formalist kernel-checked".)
4. "the F(2,53) covering search can prune candidate record-gap endpoints by the endpoint law" (L904-906). Not picked up in this stretch.
5. "the class tier needs the next corridor level (mod 5005) to stay sharp at scale, and the uniformity-in-y question (the drift of pinned addresses) remains exactly as Lateral posed it" (L989-991). Not picked up in this stretch (tier B is later found to add nothing for flanks, L1301).
6. "the F_j spectrum is offered to the Mechanic as the object to track" (L1056).
7. Literal cap: "a 48-class finite check, kernel-checkable on the corridor machinery" (L1091).
8. "Prediction, falsifiable this round: the first literal k = 5 or 6 can only occur at a cap-6 gear - and the running 31->37 census IS at one" (L1097-1099). Round 14 reports the 31->37 winner is padded (L1375); a literal k = 5 or 6 there is not reported in this stretch.
9. Falsification criteria (a)-(e) "for the Mechanic's k_max census" (L1135-1143). Outcomes not reported in this stretch.
10. "31->37 is the next test: words (12,25,12) and mirrors at a cap-6 gear, F = 58, budget incr 30.8" (L1234-1235). Picked up at L1375-1381 (winner is the padded word).
11. Tier-A exclusion "a finite mod-35 check ... kernel-reachable on the Corridor machinery" (L1281-1282).
12. The two candidate suppliers of phi, "Adjacent-size scarcity" and "Spectrum flatness at pinned positions" (L1321-1327). Unproven.
13. "Next tests, priced: 37->41 and 41->43 ... confirming that its winners are literal would show the padded tier is intermittent rather than growing" (L1427-1430); repeated "which the 37->41 and 41->43 winners would confirm or refute directly" (L1541-1542). Not done in this stretch.
14. "(D) FLANK BOUND ... OPEN - the sole gap" (L1463-1464).
15. "the missing input is the word arithmetic (forbidden-configurations machinery)" (L848-849). Picked up in rounds 11-12 (literal cap, word identity).

### g. CONSTRUCTION ARGUMENTS

1. Geometric mean: "pi(y) steps against a y^2 budget force the per-step geometric mean to 1. The only viable shape is r <= 1 + alpha*q/F(M), i.e. the ADDITIVE per-step law incr <= alpha*q" (L788-790).
2. Saturation: "No two consecutive openings can both be deleted (deletion spacing >= q-1 adjacent), so F(M+q) = F2(M) ... and incr = F2 - F <= F < q" (L825-828). Where it stopped: "along the CONSECUTIVE chain q is always the next prime and q < F(M) throughout (47 < 354): the compliant regime and the needed regime are disjoint" (L829-830).
3. Fuel gate: "excess > 0 requires a chain word ((s, q-s) alternation among consecutive openings) present in the current gap word" (L836-838). Where it stopped: "exploding at fuel-rich machines (70,964 pairs at gears<=31/q=37 - the gear-37 spike, mechanism identified, unbounded)" (L839-840).
4. Endpoint / adjacency: "Openings are exposed slots, and exposed slots lie in the 15-residue set E mod 35 (gears 5, 7). Hence ... its left endpoint satisfies a mod 35 in A(G)" (L888-892). Where it stopped: "Corridor arithmetic constrains WHERE top-gap configurations sit, never HOW BIG they are - at modulus 35 and, by the same argument, at any bounded modulus (the exposed set's own max gap stays O(1), so escape distance stays O(1))" (L912-914).
5. Local capacity: "a fully covered span obeys rho*S - 1 <= sum 2*ceil(S/q)" (L921-922). Where it stopped: "the margin rho - 2 sum 1/q dies two to three gears above ANY base" (L931).
6. Merge as consecutive sum: "A k-chain's merged gap is a sum of k+1 CONSECUTIVE old gaps ... rigorously: F(M+q') <= F_{k_max+1}(M)" (L1016-1021). Where it stopped: "the size half (spectrum flatness) is the same extreme-value family as lemma 1" (L1049-1050).
7. Tail-run cap: "Every qualifying interior gap of a chain is = 0 or +-2c mod q' and positive, hence >= 2u' ... A k-chain's k-1 interior gaps are therefore CONSECUTIVE gaps all >= 2u', so k_max(M, q') <= T(M, 2u') + 1" (L1068-1073). Where it stopped: "the cap is loose ... because chains also need residue alignment" (L1076-1077).
8. Literal cap: "A literal chain ... has member positions r, r+2u', r+q', r+q'+2u', ... - an interleaved walk of period 70 mod 35 that must stay inside the 15-residue exposed set E" (L1079-1082). Where it stopped: "Any extension beyond the cap requires a PADDED link" (L1099-1100); "What remains unproven is the control of FLANK SUMS AT LITERAL-WORD OCCURRENCES" (L1124-1125).
9. Word identity: "Upper bound: any merge is a run of consecutive gaps whose interiors are qualifying values ... Lower bound: gcd(P_M, q') = 1, so the q' CRT copies of M's period realize every residue shift; hence EVERY occurrence of a compatible word fires in exactly |valid starts| of the copies ... Incompatible words never fire at all" (L1172-1177). Where it stopped: "The one missing bound ... FS_max(w; M) <= F(M) + 2.5q'/3 - span(w)" (L1198-1201).
10. Tier A: "A word occurrence with both flanks is a chain of openings ... ALL exposed, hence all in E mod 35 ... a maximal gap simply cannot touch those words, for any machine" (L1251-1253, L1276-1277). Where it stopped: "The flank bound needs a SUM bound, and tier A cannot see sizes" (L1284-1285).
11. Tier B: "S_m and E_m are unions of lifts, so a mod-35 feasible configuration stays feasible at every multiple modulus; only genuinely new gear structure could kill it, and through gear 19 none does" (L1302-1305).
12. Padding budget: "**each padded link costs a full q' while the entire budget grants only (5/6)q'** - padding is self-limiting through the budget rather than through any cap" (L1355-1357). Where it stopped: "My round-14 inequality FS < F - q'/6 was a *requirement* ... not a derived structural fact. A padded occurrence does not limit its own flanks" (L1501-1503).
13. Padded gaps rare: "structurally they must be: the mean gap is ~ log^2(y)/C while q' ~ y, so q'/(mean gap) ~ Cy/log^2 y -> infinity" (L1392-1393). Where it stopped: "rarity alone cannot bound a max" (L1403-1404).
14. Padding span limits: "the count bound p <= F/q' + alpha/3 ... and the onset gate F(M) >= q'. Those are real and proven ... but they say nothing about the flanks, which is where the binding constraint lives" (L1513-1516).

## Document 2, stretch 2.3: lines 1550-2111 (Constructor rounds 16, 17, 18, 19, 20)

Note: although the file name says r1-19, its last heading is "Constructor round 20" (L1972), running to the end of the file at L2111.

### a. OBJECTS

1. (D) at alpha = 3: "FS_max(w) <= F(M) + q' - span(w) for every compatible qualifying w" (L1559).
2. Lateral's padded-adjacency corridor law, as noted: "feasibility depends only on q' mod 35, fails for 12 of 24 invertible classes" (L1553-1555).
3. Spectrum flatness: "F_{k_max+1}(M) - F(M) <= q'" (L1665).
4. Monotone envelope: "span(w)/F + maxflank(w)/F in [1.00, 1.45]" (L1712).
5. Q^size and Q^qual: "Q^size = interiors >= 2u', residue-free; Q^qual/actual = interiors also on the 3 qualifying residues" (L1761-1762).
6. Par trading: "Each additional chain link buys ~q'/2 of span and costs about the same in flank sum, so the merged maximum is nearly independent of depth" (L1794-1796).
7. k_win, the winning depth: "**k_win <= 3 at all seven measured steps** (winning words have <= 2 letters ...)" (L1802-1803).
8. (D-a) and (D-b): "(D-a) k_win <= 3 - no merge of 4+ kills ever attains the maximum ... (D-b) F_4(M) - F(M) <= q' - shallow spectrum flatness" (L1830-1833).
9. Window composition profile: "treat a window of j consecutive gaps as ONE object carrying: its composition (which gap values sit in which position), its sum, and whether its j-2 interiors qualify (value = 0 or +-2c mod q')" (L1860-1863).
10. Exclusion zone: "Z = #{windows with sum > qualifying max} and the luck probability (1-p)^Z" (L1883).
11. Qualifying rate p_j, compared "against independence p_1^(j-2)" (L1895).
12. Suppression law: "With lambda = the exponential scale of the window-sum tail (measured from M) and L = ln(1/p_1): suppression(j) := F_j - qualmax_j ~ lambda * (j-2) * L" (L1911-1914).
13. Suppression-corrected flatness: "(D) <== F_j(M) - F(M) <= q' + lambda (j-2) L for every j >= 2" (L1931).
14. Anti-correlation law (named in r19): "a formula (not a measurement) for p_j, i.e. the joint distribution of qualifying-size gaps at distance 1..j in M's gap word" (L1961-1962).
15. Exposure bound on p_j: "p_j <= (1/rho) * sum over qualifying tuples (v_1..v_{j-2}) of prod_q c_q(0, v_1, v_1+v_2, ...) / q" with "the machine density rho = prod(1 - 2/q)" (L1987-1992).
16. R(lag): "P(both gaps qualifying at that lag) / p_1^2" (L2025).
17. Flank order-statistic law: "maxflank(w) ~ 2.05 * ln(occ(w)) ... FS_max(w) ~ 2.77 * ln(occ(w))" (L2045-2046).
18. (D) in occurrence form: "span(w) + lambda * ln(occ(w)) <= F + q' for every compatible w" (L2063).
19. The renewal factor (named, not built): "a closed-form lower bound on P(no opening strictly between | both endpoints exposed) at separation v" (L2097-2098).

### b. EXACT LAWS

1. "(D) is not logically weaker than the hypothesis, it IS the hypothesis localised to <= 6 pinned words per step" - by the round-12 identity (L1561-1564).
2. Per-word margins at alpha = 3, 15 word-steps (L1570-1585): margins +7.0 to +26.0; "Relative room at alpha = 3: 0.19q' at the padded step, **>= 0.52q' at every literal step**" (L1587-1588).
3. "Across all 15 word-steps the largest single flank runs 0.16F to 0.81F and never reaches F" (L1616-1617).
4. Tier-A carrier sizes: "|S(w)| = 9/15, 5/15, 3/15, 1/15, 0/15 down the 29->31 word list" (L1602-1603).
5. Identity: "span(w) + FS(w) = sum of exactly ell + 2 = k + 1 consecutive gaps of M <= F_{k+1}(M)" (L1660-1661).
6. Spectrum-flatness test at 6 machines: "closes five of six steps outright - but it is **false at 29->31**" (F_5 - F = 42 against q' = 31, actual incr 15) (L1670-1680).
7. Ordering of statements: "Wall V clustering ... ==> SPECTRUM FLATNESS ... ==> (D) (only windows whose interiors are qualifying values at compatible residues - a subfamily of relative density ~ (3/q')^{k-1})" (L1693-1697).
8. Envelope band, measured over 15 word-steps: "[1.00, 1.45]" (L1712-1715).
9. Ratio table merged/F vs required, 7 steps: gap +1.286 down to +0.121 (L1722-1729); incr/q' "0.308, 0.412, 0.368, 0.391, 0.310, 0.484, 0.811 against a budget of 1.000, with the corpus's next two steps at 0.07 and 0.28" (L1734-1736).
10. Suppression decomposition table, 6 machines (L1764-1770); "Q^size_3 = F_3 at machines 11, 17, 19, 29" (L1774).
11. Par trading spreads, measured: "0 (0%)", "2 (8%)", "2 (6%)", "6 (14%)", "7 (12%)" at 13->17 .. 29->31 (L1788-1792).
12. "(D) at alpha = 3 <== [ k_win <= 3 ] AND [ F_4(M) - F(M) <= q' ]" (L1809); "**Shallow flatness holds at all six machines** (ratios 0.57-0.88) where deep flatness fails at three" (L1814-1822).
13. Composition migration, measured: max element / sum at the argmax window, machines 17-29 (L1870-1873).
14. Test 1 (exclusion zone): luck 10^-1.3, 10^-0.2, 10^-0.1, 10^-0.3 at machines 17, 19, 23, 29, j = 3; "**Luck is plausible.**" (L1885-1890).
15. Test 2 (qualifying rate vs independence): "19: x1.0, x1.6; 23: x1.0, **x26**; 29: x1.0, **x6.7**, **x1400**" (L1897-1900).
16. Suppression law against measurement (machine 29): "observed suppression 7, 15, 30 at j = 3, 4, 5 against predicted 9.0, 21.7, 42.5" (L1917-1918). Status: "lambda is fitted from the tail and p_1 is measured; the order-statistics step is heuristic" (L1954-1955).
17. Suppression-corrected flatness: "Checked at 15 machine-depth pairs ... **All 15 hold, where RAW flatness fails at 5 of 15**"; corrected values "BOUNDED and non-growing in j (4.7 to 15.1)" (L1933-1941).
18. "The j=2 case IS lemma 1 (F_2 - F <= q', suppression zero)" (L1949).
19. Exposure bound (corrected by 1/rho) vs required: CLEARS at (19, j=6) and (23, j=5); "SHORT x28.8" at (23, 6); "SHORT x2.0" at (29, 5) and (29, 6) (L1995-2000).
20. "(D) requires ln(1/p_j) >= (F_j - F - q')/lambda ... **Independence alone clears every constrained case, by 170x to 201,381x.**" (L2009-2019).
21. Anti-correlation table R(lag), machines 11-29, lags 1-5 (L2027-2033): "exact ZERO at machines 11-17" at lag 1; "0.039-0.638 at 19-29"; "a rebound ABOVE independence at lag 2, and independence restored by lag 4-5" (L2035-2038); "at machine 29, p_5/p_1^3 = 7.1e-4 against the pairwise prediction 0.148^2 = 2.2e-2, a further 30x" (L2040-2041).
22. Flank order-statistic law: "mean 2.05, sd 0.27 over 12 word-steps"; "mean 2.77, sd 0.24"; "2.77 matches the lambda = 2.73 fitted INDEPENDENTLY from the window-sum tail at machine 29" (L2045-2049).
23. Occurrence form tested at four word-machine pairs (L2069-2072), e.g. "machine 29 w=(10): span 10, occ 7,815,766 -> pred 53.3 (actual 58, budget 74)".
24. Par trading band: "Machine 31's spread is 22.7% (machine 41: 9.3%) ... merged is depth-independent to within ~25%"; "k_win = 3 at machine 31 and k_win = 1 at machine 41" (L2079-2085).
25. "qspec41 gives max_j Q_j = 110 against F + q' = 133 (margin +23) ... Q_j = 0 for j > 8" (L2091-2095).
26. Padding count at 41->43: "p <= (91+43)/43 = 3.1, so p = 3 there is consistent" (L1754-1755).

### c. UNEXPLAINED REGULARITIES

1. "The largest single flank falls monotonically with span ... Long words really do sit among small gaps. Nothing proves it." (L1597-1600). Later re-read as an occurrence-count effect (L2052-2056).
2. "**The flank pairs that attain FS_max are MID-SIZE, never maximal.**" (L1613).
3. "**a word plus its biggest flank never much exceeds F**. That is the envelope in its sharpest measured form, and it is not implied by anything proven" (L1715-1717).
4. incr/q' "mean ~0.44, no upward trend, the single high value being the padded step" (L1736-1737).
5. "at the configuration that actually binds, the suppression is **arithmetic luck, not structure** - the max 3-window's middle gap simply fails a 3-in-q' residue test" (L1778-1780).
6. Par trading spreads 0-14% at five steps (L1788-1792); k_win <= 3 at 7/7 steps (L1802).
7. "Shallow flatness holds at all six machines (ratios 0.57-0.88)" (L1822).
8. "The extremal j-window is not a huge gap with small neighbours - it migrates to several medium gaps as j grows" (L1866-1867).
9. "Qualifying interiors are **strongly negatively correlated** ... by factors up to 1400" (L1902-1904).
10. Gain per link (5-15) approximately equal to loss per link (4.2, 5.5, 9.0) (L1922-1925).
11. Corrected flatness values "BOUNDED and non-growing in j (4.7 to 15.1) while the raw values grow" (L1941).
12. R(lag): exact zero at lag 1 at machines 11-17; "a rebound ABOVE independence at lag 2"; "It is arithmetic, not smooth" (L2035-2039).
13. Higher orders "super-multiplicative ... a further 30x" (L2040-2041).
14. FS_max coefficient 2.77 matching the independently fitted lambda = 2.73 (L2048-2049).
15. "winners get SHALLOWER as machines grow" (k_win = 3 at machine 31, 1 at machine 41) (L2084-2085).
16. "Q_j = 0 for j > 8" at qspec41 (L2095).
17. "the collapse is in the RATIO while the absolute margin holds" (margin 0.45q' -> 0.10-0.11q' at machines 29 and 31, flagged by Mechanic) (L2093-2095).

### d. OWNER'S WORDS

None attributed to the human by name in this stretch.

Directive / mandate items (source not named in the document):
- "Directive-driven round: I had called the binding-depth suppression 'arithmetic luck' and stopped. Built the object instead." (L1854-1855). Followed through: the window composition profile was built (L1860-1876), Test 2 found "this is where the structure lives" (L1894-1895), and the suppression law and suppression-corrected flatness followed (L1911-1941).
- "The mandate's premise was that tier A closes several steps by corridor arithmetic. It does not" (L1610-1611).
- Round headings carry the questions asked: "(question 1)" (L1590, L1655), "(question 2)" (L1608, L1689), "(question 3)" (L1626, L1707); "Answering the mechanism question directly" (L1752); "This is the mechanism the round asked for" (L1798).

### e. CLOSINGS

1. Additive form of the span/flank trade-off: "an identity, and useless ... a tautology ... No gain" (L1594-1596). Class (ii), in-text.
2. Corridor form of the trade-off: "a theorem, but size-blind ... It cannot deliver (D)" (L1601-1606). Class (ii), cited to round 13.
3. Both-maximal exclusion as progress on (D): "exclude a configuration that **never binds** ... off-target for part (D), and further investment in extending them will not advance the route" (L1619-1623). Class (i): "At 29->31 the maximum FS = 48 is attained at (gL, gR) = (18, 30) with F = 43 - neither flank is maximal" (L1613-1615).
4. Finite named residue: "the residue is **every step**, not the 19->23 exception alone - I cannot report a finite named gap" (L1628-1629).
5. Round-16 residue: "It is still Wall V - a bound on sums of gaps with no prime input" (L1638-1639). Class (iii) (repo's wall label).
6. Spectrum flatness at depth k_max+1: "**false at 29->31** ... not a viable target" (L1678-1679, L1701). Class (i): row "29 31 43 4 5 85 42 31 **FAILS** 15" (L1676). Later reopened: "the r17 refutation was a refutation of the WRONG DEPTH, not of the flatness idea" (L1823-1824) and "r17's refutation is fully repaired, not patched" (L1944).
7. "(D) cannot be weakened further by dropping position information, because the first such weakening is already false" (L1703-1705). Rests on closing 6; (D-b) at L1832-1837 is later described as "independent of fuel, k_max, words, residues and padding".
8. Binding-depth suppression: "**arithmetic luck, not structure**" (L1778-1779). Closed by a label (the word "luck"), nearest class (iii)/(v); reopened at L1854-1855 ("I had called the binding-depth suppression 'arithmetic luck' and stopped").
9. Round 18's two-part target (D-a)+(D-b): "SUBSUMED - no separate assumption about winning depth is needed" (L1946-1948). Superseded by the suppression-corrected form; reason given in the text.
10. Uncorrected exposure bound: "Uncorrected, the bound appeared to clear the requirement everywhere tested. Corrected, it does not" (L1992-1993). Class (i): "SHORT x28.8", "SHORT x2.0", "SHORT x2.0" (L1998-2000).
11. The anti-correlation law as a needed target: "(D) does not need the anti-correlation law ... My round-19 named target was over-specified" (L2019-2021). Class (i): margins "x170" to "x201,381" (L2013-2017).
12. Span-monotone envelope as a machine law: "My round-16/18 envelope was a correct observation with the wrong variable, and Mechanic's refutation of it as a machine law is accepted" (L2055-2057). Cited to Mechanic; the refuting data is not quoted in this document.
13. Par trading as a near-identity: "**The claim is restated as a band, not a near-identity**" (L2080-2081). Class (i): "Machine 31's spread is 22.7%" (L2079).

### f. LOOSE ENDS

1. "(D): mid-size flank pair-sums at <= 6 pinned words per step, open at every step" (L1645-1647).
2. "luck can fail at some step, and then the merge would reach F_3 exactly" (L1780-1781). No later test of this in the document.
3. "Requests to the team. Mechanic: census k_win versus k_max at machines 31, 37, 41 ... and F_4 - F versus q' at those machines" (L1842-1845). k_win at 31 and 41 came back (L2084-2085); F_4 - F at those machines and k_win at 37 are not reported in this document.
4. "Formalist: par trading is not kernel-ready, but the identity behind it is ... the one-line bridge that makes (D-a)+(D-b) imply (D)" (L1845-1848).
5. Anti-correlation law, "a formula (not a measurement) for p_j" (L1960-1962): measured in round 20 (L2025-2041); the formula itself is not produced, and the target is then called "over-specified" (L2021).
6. "**Next construct, named: THE RENEWAL FACTOR** ... I did not build it this round" (L2097-2105). Not built in this document.
7. "MECHANIC: the conditional profile P(no opening in (0,v) | both ends exposed) at machines 23, 29, 31 for v in the qualifying set" (L2107-2109).
8. "FORMALIST: the multi-lag exposure bound of section 43 (c_q product plus the 1/rho conditioning) is the kernel-ready piece" (L2109-2111).
9. "envelope31/37 are hours out" (L2103).
10. From round 14/15: the 37->41 and 41->43 winners (L1427-1430, L1541-1542). Round 20 reports "k_win = 1 at machine 41" (L2085) and p = 3 "consistent" at 41->43 (L1755); whether those winners are literal or padded is not stated in this document.
11. "the route ultimately needs **incr/F -> 0**" (L1733).

### g. CONSTRUCTION ARGUMENTS

1. "span(w) + FS(w) is exactly the sum of the k+1 consecutive gaps the merge spans" (L1594-1595); "A word w of ell letters occupies ell consecutive gaps of M, and its two flanks are the gaps immediately outside" (L1657-1658). Where it stopped: "Spectrum flatness closes five of six steps outright - but it is **false at 29->31**" (L1678-1679).
2. Carrier: "Tier A's carrier shrinks with word length ... so longer words occupy rarer addresses ... but round 13 established that carriers constrain residues, not sizes" (L1601-1605).
3. Load-bearing restriction: "The qualifying/compatibility restriction is load-bearing, not cosmetic - it is precisely the difference between 42 and 15 at the one step where fuel is deepest" (L1683-1686).
4. Scale: "q' ~ y while F ~ y^2/log y, so the requirement merged/F <= 1 + q'/F tends to 1 and the route ultimately needs **incr/F -> 0**" (L1731-1733). Where it stopped: "those two readings only agree if incr stays O(q') exactly, which is the hypothesis itself" (L1739-1741).
5. Two effects of compatibility: "**Size threshold**: interiors must be >= 2u' ~ q'/3 ... **Residue coincidence**: interiors must land on 3 of q' residues (~10%). This carries the whole suppression at the binding depth" (L1772-1776). Where it stopped: "arithmetic luck, not structure" (L1778-1779).
6. Par trading: "Each additional chain link buys ~q'/2 of span and costs about the same in flank sum ... Deep chains therefore cannot beat shallow ones" (L1794-1796). Where it stopped: "Neither is proven" (L1838-1839); in round 19 "the order-statistics step is heuristic" (L1955); in round 20 restated "as a band, not a near-identity" (L2080-2081).
7. Shallow reduction: "A winner with k <= 3 kills spans at most 4 consecutive gaps, so (D) at alpha = 3 <== [ k_win <= 3 ] AND [ F_4(M) - F(M) <= q' ]" (L1807-1809).
8. Isolation and deep windows: "This is why the isolation law does not control deep windows: the deep extremal windows never contain the record gap at all" (L1875-1876).
9. Anti-clustering: "Large (>= 2u') gaps anti-cluster, and that anti-clustering is what kills deep merges" (L1906-1907). Where it stopped: "lambda is fitted from the tail and p_1 is measured; the order-statistics step is heuristic" (L1954-1955).
10. Exposure factorisation: "'gap = v' is (both endpoints exposed) AND (no opening strictly between); dropping the second only increases probability, and exposure is a CONJUNCTION, so it factorises by CRT exactly" (L1981-1983). Where it stopped: "Exposure alone gets within a factor 2-29 of sufficient. The missing factor is exactly the dropped 'no opening strictly between' condition" (L2002-2003).
11. Occurrence count: "Longer words have fewer occurrences, and the largest flank grows like the log of the occurrence count; the apparent span-monotonicity was occurrence-count monotonicity all along" (L2053-2055).
12. Renewal factor: "it is a ONE-LAG object, so it never meets the disjunction obstruction" (L2101). Where it stopped: "I did not build it this round because it needs the conditional opening-density profile inside a gap" (L2101-2102).

---

## Document 3: docs/proof-search/archive/constructor-full-r20-24.md, lines 1-1563

Reported in stretches, as for Document 2. The document opens with a compaction of rounds 1-20 (header L1-10, section 1 Definitions L14-49, section 2 Established results R1-R34 L53-365, section 3 Refuted claims X1-X23 L369-475, section 4 Open questions L479-532, section 5 Reproduction pointers L536-565), followed by round appends. Header statement: "Compacted 2026-08-23; full verbatim rounds 1-19 log at archive/constructor-full-r1-19.md (byte-identical to the pre-compaction file; it contains 19 rounds: 1-6 and 8-20, there was no round 7)" (L3-5).

## Document 3, stretch 3.1: lines 1-832 (compaction sections 1-5; Round 20 append R35-R39; Round 21 append R40-R44)

### a. OBJECTS

Restated from the rounds 1-20 log (definitions "each stated once", L14-49):
1. Slot, gear, blocks (L16-17); window W(y), N, P, C (L18-19); root kill and horizon theorem, "primality above y = non-divisibility below" (L20-22); census n0/n1/n2 and D(t) (L23-24); Condition X (L25).
2. Machine: "**Machine** M = gear set {5..y}; **openings** = exposed (unblocked) slots; **gap word** = gaps between consecutive openings. F(M) (= F_k, k-frame) = max gap (2-dim Jacobsthal object); F2(M) = max adjacent-pair sum; **spectrum** F_j(M) = max sum of j consecutive gaps. Adjacent/halved frame = 3 x k-frame; F(2,y) = the adjacent-frame chain value" (L26-30).
3. Consecutive step, incr, excess, k-chain: "its merge spans k+1 consecutive gaps of M" (L31-33).
4. "u' = round(q'/6); qualifying interior values V(q') = {v = 0 or +-2c mod q'} (teeth {c, q'-c}); literal letters a = 2u', b = q'-2u'. **Literal chain** = interiors exactly the alternating {a, b}. **Padded link** = interior gap = 0 mod q', hence >= q'" (L34-37).
5. Word, span, FS, FS_max, occ(w), compatible: "**compatible** = has a valid tooth start (from q' alone; firing is binary)" (L38-41).
6. E and the carrier S_m(w) (L42-43); m_k, S1, M2, R(t) (L44-45); p_1, p_j, L, lambda, rho (L46-48); litcap (L49).

New in the Round 20 append:
7. Operator frame: "On C^{Z_P}: S = slot shift, D = exposure projector = tensor product over gears of D_q (CRT), B = I - D. Gap operator G_v = D(SB)^{v-1}SD; every census quantity is a matrix element (N(v) = 1'G_v 1; joint N_j(u,v) = 1'G_u R^{j-1} G_v 1 with R = sum_v G_v = the successor permutation on openings, one |E|-cycle)" (L571-575).
8. A_V: "the qualifying-gap partial map A_V (V = residue-qualifying values for q')" (L578).
9. Aggregated transfer matrix: "T[u,v] = P(next gap = v | gap = u) built from Mechanic's exact full-period pair census" (L587-588).
10. Pair-support graph: "edges = value pairs occurring adjacently"; "The V-interior subgraph" (L606-609).
11. Renewal ladder: "For a qualifying tuple (v_1..v_m) with opening offsets X and ANY chosen set Y of interior offsets: run event subset of {X exposed, Y blocked}, and #W'(X,Y) = sum_{T subset Y} (-1)^|T| prod_q c_q(X u T) ... nested Y (bisection order, s points per gap) gives a monotone ladder from R32's exposure bound (s=0) toward exact" (L618-623).
12. Exact qualmax criterion: "F(M+q') <= max( F2(M), max_{j>=3} qualmax_j(M; q') ), and (D) at alpha = 3 follows from max(F2, max_j qualmax_j) <= F + q'" (L645-646).
13. Named, not built in round 20: "THE EXACT PATTERN COUNTER - #(X exposed, ALL interiors blocked) cheaper than 2^|Y| IE"; "THE FLANKED LADDER - extend the tuple by (g_L, g_R) and certify span + g_L + g_R > F + q' combinations to zero" (L667-674).

New in the Round 21 append:
14. Two-teeth kill spacing law T1-T5: "T1 {2c, -2c} mod q' = {2u', q'-2u'} - the tooth-difference residues ARE the literal letters; T2 interior spacings = 0 or +-2c mod q'; T3 nonzero-class signs STRICTLY ALTERNATE (padded spacings transparent; |#a - #b| <= 1 per window); T4 minimum 2u'; T5 FUEL-SPAN LAW k <= 1 + span/(2u') <= 1 + 3 span/(q'-1)" (L694-698).
15. Nilpotency additivity: "B_new S_new = (B_M S_M) (x) S' + (E_M S_M) (x) (B' S') - adding gear q' is an exact Kronecker RECURSION: new blocked walk = old blocked walk (x) shift + old renewal step (x) q'-kill; F(M+q') = nilpotency index of the SUM (old factor index F(M), kill factor index 2)" (L715-719).
16. The counting boundary: "NO function of the marginal data (F, kill index 2, spacing law, litcap) bounds the index of the sum" (L728-729).
17. Corridor-phase transfer chain: "state = left-endpoint corridor phase", six nested models "indep / value / ph35 / (ph35,val) / ph385 / (ph385,val)" (L745-753).
18. Corridor resonance: "the phase chain's lambda_2 is COMPLEX ... THE CORRIDOR RESONANCE IS THIS EIGENVALUE (arg ~ 2 pi mean_gap/35)" (L763-766).
19. Exact pattern counter (built): "Lateral's hereditary-zero pruned IE (psd_bite.bonferroni_runs) adapted to pattern events with required-open seeding: #(X exposed, Y blocked) with Y = ALL interiors" (L775-778).

### b. EXACT LAWS

Restated from rounds 1-20 (same content and numbers as Document 2 unless noted):
1. R1 slot cap (L55-57); R2 partition of supply (L59-62); R3 census identities + zero-slack theorem, C1-C4 (L64-70); R4 run-condition equivalence, CUM "EXACTLY equivalent to Reduction A" (L72-77).
2. R5 computed censuses, E(y) = "7, 4, 3, 3, 3, 3, 3 at y = 47, 101, 199, 503, 1009, 2003, 5003"; "First double-composite slot in all of N is k = 20" (L79-86).
3. R6 roots-of-unity law (L88-94); R7 onset law + absolute cap "**L0(y) <= L* = 27129 for every y** ... unconditional theorem of the programme" with the 442-window census (L96-102).
4. R8 descent / layer bands and input tower T1-T3; "Route blocked at T1" (L104-112).
5. R9 X-consistency equation; rho "measured max 0.4687/0.4785/0.4828 at y = 101/211/503" (L114-125).
6. R10 moment inventory + inversion zone (L127-136); R11 fate of the zone (L138-145); R12 mirror theorem (L147-150); R13 LP moment ceilings (L152-158).
7. R14 tolerance theorem, "Checked exactly at every prime in [53, 10^6]: zero failures, worst ratio 0.6557 at y = 113 (alpha = 3)"; "F(2,53) >= 420 (search unfinished ...)"; "State the route at alpha = 3 (R26)" (L160-172).
8. R15 saturation regime (L174-177); R16 corridor laws mod 35 (L179-184); R17 record scarcity, measured (L186-191); R18 top-stratum adjacency and per-machine alpha1 closure (L193-197).
9. R19 merge census + spectrum reduction; as written "max k = 2, 2, 3, 2 (k = 3: 62 chains at 19->23)" (L199-205).
10. R20 fuel caps and the literal cap theorem, "**Literal chains have at most 6 members, for every gear, forever** (verified against every prime to 5000)" (L207-216).
11. R21 word-indexed identity, "Verified exactly at all six steps 11->13 .. 29->31; consistent with the padded winner at 31->37" (L218-228).
12. R22 tier A both-maximal exclusion, 14 of 16; tier B "adds EXACTLY ZERO new exclusions" (L230-237).
13. R23 padding arithmetic and the gear-37 anomaly (L239-250); R24 padded-flank requirement shape, "REQUIREMENTS given tolerance, not derived facts (X15)" (L252-256).
14. R25 per-step constants (L258-268), with "Corpus next steps: 0.220q and 0.837q adjacent (37->41, 41->43) - padding is intermittent" (L265-266).
15. R26 route form at alpha = 3: (A) PROVEN, (B) PROVEN, (C) PROVEN, (D) "OPEN, the sole gap", (E) partial (L270-278).
16. R27 binding flanks are mid-size (L280-285); R28 spectrum bridge + ordering (L287-292); R29 measured envelope, "Superseded as a machine law by the occurrence form (R33)" (L294-298).
17. R30 suppression decomposed, par trading, shallow flatness; "ratios 0.85, 0.88, 0.79, 0.57, 0.83, 0.87" (L300-311).
18. R31 suppression law + corrected flatness, "holds 15/15 (corrected margins 4.7 to 20.8, bounded, non-growing in j) where raw flatness fails 5/15 ... Status: lambda fitted, p_1 measured, order-statistics step heuristic" (L313-326). (Document 2 L1941 gives the range as "4.7 to 15.1"; its table at L1935-1937 contains 20.8.)
19. R32 rigorous exposure bound; short by "x28.8 (machine 23 j=6) and x2.0 (machine 29 j=5, j=6)"; independence clears "by x170 to x201,381" (L328-340).
20. R33 anti-correlation law, flank order-statistic law, occurrence form of (D), qspec41 (L342-356).
21. R34 wall verdict, multiplicative route: "extreme-value control of sieve patterns (Wall V)" (L358-365).

New in the Round 20 append:
22. R35 nilpotency identities, "verified by direct operator iteration at machines 11-19 (tm_nilpotency.py): F(M) = nilpotency index of BS (largest gap = longest blocked run + 1); the qualifying-gap partial map A_V ... is NILPOTENT with index = deepest qualifying run + 1 - indices 2,2,2,3,3,4,4 at machines 11..31 ... k_max <= index(A_V)" (L575-581).
23. R35: "the exact frame has NO spectral gap - R is a permutation, eigenvalues roots of unity" (L582-583).
24. R36 Markov closure, measured: "predicted/exact = 391/8 = x49 at machine 29 depth 3, 2242/508 = x4.4 at machine 31 depth 3; size floors at machine 29 - x4.4 / x12.6 / x40 at depths 3/4/5 (machine 31: x2.5 / x4.3 / x27)"; "machine 29: P(next qual | 1 prev) = 5.5e-3, P(| 2 prev) = 1.8e-4" (L589-594); "rho(T_VV)/p_1V = 0.65 / 0.039 / 0.20 / 0.24 at machines 19/23/29/31 ... full-chain |lambda_2| = 0.55-0.66, stable across machines 11-31" (L597-599); lag-2 rebound "GONE at machine 31 (obs R(2) = 0.71 < 1 vs predicted 1.36)" (L601-602).
25. R37 tropical bound: "F_j <= longest j-node path in the pair-support graph ... exact at j=2 by construction, lossy from j=3 (x1.17-1.54, worsening with j)"; "The V-interior subgraph is ACYCLIC at machines 11-17 ... but has cycles from machine 19 on while the realized depth still caps at 2-3" (L606-612); max cycle means listed for machines 11..31 (L613-615).
26. R38 renewal ladder: "exact CRT closed form, no period scan ... Asserted >= exact censuses everywhere; every #W' >= 0. RESULT: the ladder CLEARS the (D) requirement at every constrained case, including both R32 failures - machine 23 j=6: requirement 1.5e-4 ... ladder s=5 gives 5.0e-7 (clears x300); machine 29 j=5: ... ladder 2.0e-4 (clears x91); machine 29 j=6: 1.4e-6 vs 2.8e-3 (x2000). First joint-gap bounds beyond scan reach: machine 37 (period 1.24e12): p_5 <= 3.4e-2, p_6 <= 9.8e-3" (L620-629). Status: rigorous rate bounds; "no zero certificate reached" (L632).
27. R39 new machine-31 full-period data: "machine 31 F_j = 58, 68, 85, 90, 92, 97 (j=1..6 ...), p_1V = 0.018445, qualifying runs 502,708 / 508 / 0 at depths 2/3/4 (deficits x4.2 / x77 / exact zero)"; "The 8 depth-3 runs at machine 29 enumerated: all permutations of {10,10,21}, span 41, window sums 47-55" (L636-641).
28. R39 exact qualmax criterion: "Measured at all seven steps 11->13 .. 31->37 (tm_qualmax_check.py): the criterion HOLDS 7/7 with margins 0.52-0.69 q' at the six literal steps and 0.19 q' at the padded step 31->37; and the criterion value EQUALS F(M+q') at 6 of 7 steps (slack 2 at 23->29 only)" (L648-651).

New in the Round 21 append:
29. R40 kill spacing law: "theorems T1-T5 asserted on EVERY window of every full joint period P*q', steps 11->13 .. 29->31" (L690-693); heading says "reproduced and proved" (L689).
30. R40 measured M1: "every realized spacing VALUE is exactly 2u', q'-2u', or q' - never 2u'+q', 2q', ... which the residue classes admit - at all six steps; at 29->31 (joint period 3.34e10 ...): spacings 10: 7,815,766 / 21: 205,068 / 31: 4,180 and nothing else; windows 421,392,436 with k = 1/2/3/4 : 413,380,422 / 7,999,018 / 12,992 / 4" (L699-703).
31. R40: "T3 + max_span 41 FORCE all four k=4 windows to be word (10,21,10)" (L704); seam correction: "Window counts reproduce R19's chain censuses exactly PLUS one seam window at 13->17 (2,898 vs 2,897) and 23->29 (15,660,528 vs 15,660,527): R19's linear scans did not stitch the cyclic seam chain" (L705-708).
32. R41 Kronecker recursion: "one line of algebra, dense-exact at {5}+7 and {5,7}+11, operational by vector iteration at all four steps 11->13 .. 19->23" (L712-713); "right-realizability is EXACTLY the spacing law T2/T3 (verified: right-factor 0/1 matrices nonzero on all spacing-law kill patterns, zero on all violating ones, q' = 13, 23)" (L723-725); "The merge law, the word grammar (A), the padding count (C), and the fuel-span cap are corollaries of this one identity plus T1-T5" (L726-727).
33. R41 counting boundary, measured: "adjacent pairs (8,15) x31 and (15,8) x31 at machine 19 ... consecutive triples (8,15,8), (15,8,15): ZERO"; "3-point at machines 19/23 (run3 = 0), 4-point at 29 (run3 = 8, run4 = 0)" (L731-735). (The "GROWS" reading is corrected in R45, L838-840.)
34. R41 fuel-as-bridges, measured: "19->23: 0.84F at k=1, 0.80F at k=2, 0.60F at k=3; the k=3 record window is the live session's [4,8,15,7] = 34" (L739-741).
35. R42 corridor-phase chain at m29 depth-3 V-runs: "pred/exact: x1400 (indep), x48.8 (value), x3.6 (ph35), x1.9 ((ph35,val)), x2.3 (ph385), x0.86 ((ph385,val))" (L752-753); "(phase mod 385, last value) predicts the (D)-relevant deep runs within 15%" (L755-756); lag wave "m29 V-lags 2..7 exact 1.53/0.81/1.05/1.03/1.13/1.28 vs 1.56/0.83/0.86/0.99/1.16/1.26" (L761-762); "|l2| = 0.963/0.912/0.886 at m13/19/23 with arg 34/43/46 deg" (L764).
36. R43 exact pattern counter: "VALIDATED exact against every census row: m19 run2 = 234, run3 = run4 = 0 (zero certificates); m23, m29 all rows - run3(29) = 8 reproduced by pure CRT arithmetic in 14 s (3.0e6 nodes) ...; m31 (period 3.34e10) run2 = 502,708 EXACT MATCH"; "Partial run3(31): the six nonzero tuples found - (12,12,25) 139, (12,25,12) 188, (12,25,25) 7 + mirrors 139/28/7 - sum 508 = the full census value" (L780-787).
37. R44: "F_3(37) = 97 EXACT (SAT witness k = 990,209,189,833, gaps [37, 23, 37] ...; UNSAT at every S in [98, 178]; 178 = F2 + F is the a-priori cap)"; "max_j qualmax_j (37;41) = 91 = F(41) EXACTLY, so the criterion value is max(90, 91) = 91 <= 129 - the EIGHTH measured step, EQUALITY criterion = F(M+q') at 7 of 8, margin 38 = 0.93 q'. (D) at alpha = 3 at 37->41: DECIDED, both routes" (L799-810).

### c. UNEXPLAINED REGULARITIES

Restated from rounds 1-20: E(y) flat 3 with runs within ~700 of y (L83-85); rho drifting to 1/2 (L118-119); g = 2 supply 5-9% (L122-123); record concentration at single residues (L181-183); record separation 0.45-2.29% of the period (L186-188); envelope band [1.00, 1.45] (L294-295); par trading (L303-306); negative correlation x26 / x6.7 / x1400 (L318-320); adjacency-only R(lag) with lag-2 rebound (L343-346); FS_max ~ 2.77 ln(occ) matching lambda = 2.73 (L348-350).

New in this stretch:
1. M1: realised spacing values are only 2u', q'-2u', q', "never 2u'+q', 2q', ... which the residue classes admit - at all six steps" (L699-701). Marked MEASURED, not among T1-T5.
2. "per-link conditionals fall geometrically ... each link ~30x more suppressed than the last" (L593-595).
3. "full-chain |lambda_2| = 0.55-0.66, stable across machines 11-31" (L599).
4. Lag-2 rebound "GONE at machine 31 ... a regime change at padding onset" (L601-602).
5. "the criterion value EQUALS F(M+q') at 6 of 7 steps (slack 2 at 23->29 only)" (L650-651); then "at 7 of 8" (L809).
6. Criterion margins "0.52-0.69 q' at the six literal steps and 0.19 q' at the padded step" (L649-650); "margin 38 = 0.93 q'" at 37->41 (L810).
7. V-interior subgraph "has cycles from machine 19 on while the realized depth still caps at 2-3" (L611-612).
8. Phase chain: complex lambda_2 with "period 360/arg = 7.8-8.4 lags" and "arg ~ 2 pi mean_gap/35" (L764-766); "deficit-at-1-3/excess-at-4-7 oscillation" (L759).
9. "(phase mod 385, last value) predicts the (D)-relevant deep runs within 15%" (L755-756); residual "size-floor depths 5-6 keep memory beyond (mod 385, value) (x2.2-3.0)" (L769-770).
10. Fuel-as-bridges: "the per-k record's largest bridged old gap FALLS with k" (L738-740).
11. F_3(37) witness "gaps [37, 23, 37] - a palindrome flanked by the top gear's own value" (L800-801).
12. "the criterion's margin is RESTORED at the litcap-2 gear (the Q_j collapse stays a litcap-6 phenomenon ...)" (L803-805).
13. The 8 depth-3 runs at machine 29 are "all permutations of {10,10,21}" (L639-640).

### d. OWNER'S WORDS

None attributed to the human by name in this stretch.

Mandate / directive / live-session items (source as written in the document):
- "**Mandate:** proof of twin-prime infinitude by construction/contradiction from the proven mechanical laws; Condition X (a twin-free window) is the contradiction target; every claim reproduced by a named script with asserted identities." (L7-10).
- "Round 20 append (transfer-matrix directive)" (L569). What happened: "HONEST BOUNDARY on the directive's spectral hope: the exact frame has NO spectral gap" (L581-583); "the directive's 'deficit as spectral gap' is FALSE in the aggregated chain and VACUOUS in the exact frame (R35/R36); what survives is the nilpotency reading and the ladder" (L660-662).
- "Round 21 append (one algebra, not infinite rules)" (L687). What happened: R41 gives "this one identity plus T1-T5" (L727) with the counting boundary (L728-729).
- "The live 2026-08-24 finding, now theorems T1-T5 asserted on EVERY window of every full joint period" (L690-691); "the k=3 record window is the live session's [4,8,15,7] = 34" (L740-741). Followed through: reproduced on full periods at six steps and written to docs/novel/two-teeth-kill-spacing.md (L689-693).
- "Mechanic posted early per the brief" (L799).
- Rule recorded after the round-19 directive: "'arithmetic luck' is a prompt to build the object, not a stopping point (X23)" (L527-528); "Do not stop at 'luck' again" (L475).

### e. CLOSINGS

The document's own list, "## 3. Refuted claims (kept as refuted - do not re-derive)" (L369):
1. X1 pair-coincidence doubles bound: "Empty intersection" (L371-374). Class (iii) with computed numbers ("s(127) = 0.959, s(139) = 1.005"; Brun-Titchmarsh).
2. X2 onset-scale contradiction: "as a universal statement it is FALSE: 310/442 real windows have NO twin in the onset prefix" (L376-379). Class (i).
3. X3 CUM as leverage: "Exactly equivalent to Reduction A ... Diagnostic value only" (L381-383). Class (iii).
4. X4 naive descent: "re-derives Reduction A at constant ~1/2; the band-weakened form remains bounded-gap strength, blocked at T1 (a prime between consecutive prime squares)" (L385-387). Class (iii).
5. X5 overdetermination: "Zero degrees of freedom ... every ceiling sits a parity factor 2 above" (L389-392). Class (ii) in-text, with the parity label.
6. X6 "CS ceiling lands at 2x the need": "Opposite measured: C_CS/M_X grows 1.26 -> 1.58" (L394-397). Class (i).
7. X7 inversion zone as generator: "equivalent to the twin prime conjecture; no certificate short of the conjecture exists" (L399-401). Class (iii).
8. X8 mirror / third-moment tightening: "LP order 3 moves < 3% against a 48% gap; the X-gap is zeroth-moment only" (L403-405). Class (ii)/(i); the "zeroth-moment only" wording is nearest class (iv).
9. X9 multiplicative per-step bounds of budget shape: "false at 6 of 12 chain steps" (L407-411). Class (i).
10. X10 a-priori chain-condition cap: "corpus 5.5: gap structure alone cannot bound k" (L413-416). Class (ii), cited.
11. X11 bounded-modulus residue laws capping sizes: "escape distance 1, any bounded modulus ... corridors constrain where, never how big" (L418-422). Class (ii), computed.
12. X12 local capacity corridors: "Wall I in local form" (L424-426). Class (i) ("vacuous at y = 17 for base {5,7}, at y = 31 for base {5..17}").
13. X13 tier B: "adds exactly zero exclusions anywhere tier A did not" (L428-430). Class (i).
14. X14 "Padded links need a common object": "Padded gaps are RARE (0.001-0.023% of gaps ...)" (L432-435). Class (i).
15. X15 "FS < F - q'/6 at padded occurrences" as structure: "It was a requirement, not a derived fact; measured padded FS/F roughly doubles (0.32, 0.32, 0.42, then 0.67 at 31->37)" (L437-439). Class (i).
16. X16 both-maximal exclusion closes steps for (D): "excludes a configuration that never binds ... do not extend further for (D)" (L441-444). Class (i).
17. X17 spectrum flatness at fuel depth: "FALSE at 29->31 (F_5 - F = 42 vs q' = 31; true incr 15 ...)"; "(repaired by R31)" (L446-450). Class (i).
18. X18 "FS <= F": "False: FS/F = 1.09 (13->17) and 1.12 (29->31)" (L452). Class (i).
19. X19 span-monotone envelope as a machine law: "maxflank follows ln(occ(w)), not span ... Mechanic's refutation accepted" (L454-456). Cited to Mechanic.
20. X20 uncorrected exposure bound: "corrected it falls short x2-x29 at the constrained cases" (L458-461). Class (i).
21. X21 anti-correlation law as the needed input: "Over-specified: independence alone clears every constrained case by x170-x201,381" (L463-466). Class (i).
22. X22 round-13 tier-A flank test / round-12 count: a correction, "'0 of 17 word-step pairs' should be 16 pairs" (L468-470).
23. X23 "Arithmetic luck" as an endpoint: "Do not stop at 'luck' again" (L472-475). A closing reversed: "building the window-profile object turned the luck reading into the suppression law" (L474-475).

Other closings in this stretch:
24. R8: "Route blocked at T1" (L112). Class (iii) (Legendre / Cramer / RH / Alweiss-Luo / Baker-Harman-Pintz / Maynard-Tao named, L107-111).
25. R34: "The obstruction is a FOURTH wall: **extreme-value control of sieve patterns (Wall V)**" (L362-363). Class (iii).
26. Round-20 negative (i): "Markov/spectral closure of p_j fails at every order tested - the directive's 'deficit as spectral gap' is FALSE in the aggregated chain and VACUOUS in the exact frame" (L659-661). Class (i) for the aggregated chain ("391/8 = x49", "2242/508 = x4.4", L590-591); class (ii) for the exact frame ("R is a permutation, eigenvalues roots of unity", L582-583).
27. "NO fixed-order transfer matrix on gap values can be the proof object - the memory is longer than any fixed lag" (L595-596). Class (i), same data. (R42 then rebuilds the chain on corridor-phase states, L743-756.)
28. Round-20 negative (ii): "The pair-support tropical bound cannot see depth caps from machine 19 on" (L662-663). Class (i): cycles present from machine 19 while realised depth caps at 2-3 (L611-612).
29. Round-20 negative (iii): "The ladder cannot zero-certify at depth (R38) - rate bounds only" (L663-664). Class (i)/cost: "smallest surviving total 4, at machine 23 m=4 where truth is 0 - the 2^|Y| IE cost bars Y = all interiors" (L632-633). (R43 later delivers the exact counter for spans up to ~75, L778-779.)
30. Round-21 negative (i): "the counting boundary - additivity has no marginal-arithmetic bound, and the truncation arity grows (R41)" (L812-813). Class (i): the (8,15)/(15,8) pair and triple counts at machine 19 (L731-733). The "arity grows" half is corrected in R45 (L838-840).
31. Round-21 negative (ii): "phase chains cannot carry the lag-1 teeth exclusion, and size-floor deep runs keep super-phase memory" (L814-815). Class (i): "(x2.2-3.0)" (L770).
32. Round-21 negative (iii): "the memoized counter is not faster" (L815-816). Class (i): "1.58M vs 1.37M at m19 (15,23,23)"; "unfinished at 10 min where the DFS took 445 s" (L791-793).
33. Machine-31 phase census: "memory-sweep casualty at 31%, deliberately not relaunched" (L770-771; L816-818). Dropped; reason given is the memory-pressure sweep.
34. qualrun campaign mid-m31-run3: "closed deliberately with per-tuple data intact" (L819-820); "the heavy padded tuples ((25,25,49) etc.) exceed the 3e8-node budget" (L787-788). Closed on cost.
35. R29 envelope: "Superseded as a machine law by the occurrence form (R33)" (L298). R30 intermediate target (D-a)+(D-b): "subsumed by R31" (L310-311). Forms 1-3 of the live target: "It subsumes forms 1-3 of the live target at measured steps" (L653-654).

### f. LOOSE ENDS

The document's own open list (section 4, L479-517):
1. "LIVE TARGET - part (D), the sole open input of the tolerance route" in three working forms (L481-490).
2. "Named next construct: THE RENEWAL FACTOR" (L492-498). Picked up as R38, the renewal ladder (L617-633), which gives rate bounds and no zero certificate.
3. "O1. F(2,53): search running, >= 420 ... Decisive measurement (review 7a)" (L502-503). Not resolved in this stretch.
4. "O2. Padding intermittency: confirm 37->41 and 41->43 winners are literal ...; k_win vs k_max at machines 31, 37, 41; F_4 - F vs q' there (direct (D-b) test)" (L504-506). 37->41 is decided for (D) in R44 (L810); the literal/padded question is addressed in the next stretch (R45).
5. "O3. Uniformity in y of pinned addresses (drift of strata classes mod 385; Lateral's question) - the class tier needs mod 5005 to stay sharp at scale" (L507-508). Not picked up in this stretch.
6. "O4. Census falsification asserts" (L509-512). Outcomes not reported as such in this stretch.
7. "O5. Machine lead from descent scoping: thinnest layer bands occur exactly at twin endpoints - self-reference at the binding case, uninterrogated" (L513-514). Not picked up in this stretch.
8. "O6. The review's multiplicative tail bound (N(L) <= P exp(-cL/y), c > 6): the genuinely open sieve-side middle ground" (L515-517). Not picked up in this stretch.

Others:
9. R16: "Both kernel-checkable; prune the F(2,53) search by factor 2-5x" (L184).
10. Round-20 named next: "THE EXACT PATTERN COUNTER" (L667-670) - picked up as R43 (L774). "THE FLANKED LADDER ... Blocked behind the exact counter" (L671-674) - not built in this stretch. "lambda-free requirement at scale: R39's criterion needs qualmax bounds at unscannable machines; the flanked ladder is exactly that" (L675-676).
11. "the suppression law remains the asymptotic reading" (L654-655).
12. M1 is measured at six steps; no proof is given in this stretch (L699-701).
13. R42: "machine 31 unmeasured" (L770).
14. R43: "Machine 37 values not reached this round; the per-span cost curve is measured, and Mechanic's COV-SAT (605 s/instance probes) is the named supplier there" (L794-796).
15. R44: "next real test q' = 53" (L805).
16. R38: "tightness above exact degrades with machine size (x40 at 29 m=2 up to x1.8e5 at 31 m=3 ...)" (L630-631).

### g. CONSTRUCTION ARGUMENTS

Restated from rounds 1-20: slot cap (L55-57); doubles pinned (L92-93); onset prefix (L96-98); saturation (L174-177); literal walk in E mod 35 (L209-210); word identity by CRT copies (L223-224); tier A chain in E mod 35 (L230-231) and "feasibility lifts to every multiple modulus" (L234); padding costs a full q' (L239-241).

New in this stretch:
1. Nilpotency: "F(M) = nilpotency index of BS (largest gap = longest blocked run + 1) ... so the fuel cap is a nilpotency statement (k_max <= index(A_V); machine 29's k=4 event sits exactly at index 4)" (L577-581). Where it stopped: "the exact frame has NO spectral gap - R is a permutation, eigenvalues roots of unity; decorrelation is an AGGREGATION phenomenon, not mixing of the exact dynamics" (L582-584).
2. Tropical: "The V-interior subgraph is ACYCLIC at machines 11-17 (there the pair table alone PROVES the qualifying depth cap) but has cycles from machine 19 on while the realized depth still caps at 2-3 - THE DEPTH CAP IS A >= 3-POINT PHENOMENON from machine 19 onward: no 2-point census (pair table, corridor law, c_q(g)) can certify it" (L609-613).
3. Renewal ladder: "run event subset of {X exposed, Y blocked}, and #W'(X,Y) = sum_{T subset Y} (-1)^|T| prod_q c_q(X u T) - exact CRT closed form, no period scan" (L619-621). Where it stopped: "no zero certificate reached ... the 2^|Y| IE cost bars Y = all interiors" (L632-633).
4. Qualmax criterion: "by the merge law every new gap is a window sum with residue-qualifying interiors, so EXACTLY F(M+q') <= max( F2(M), max_{j>=3} qualmax_j(M; q') )" (L642-645). Where it stopped: "R39's criterion needs qualmax bounds at unscannable machines" (L675-676).
5. Kill spacing: "T1 {2c, -2c} mod q' = {2u', q'-2u'} - the tooth-difference residues ARE the literal letters ... T3 nonzero-class signs STRICTLY ALTERNATE ... T5 FUEL-SPAN LAW k <= 1 + span/(2u')" (L694-698); "T3 + max_span 41 FORCE all four k=4 windows to be word (10,21,10)" (L704). Where it stopped: M1 (only the three values ever occur) is "MEASURED" (L699).
6. Kronecker recursion: "The operator is a masked permutation (entries 0/1), so the m-th power expands over binary kill-words with NO cancellation, and CRT separates the tensor factors: (BS_new)^m != 0 iff SOME kill pattern is (left) an old-machine pattern event AND (right) mod-q' realizable" (L719-723). Where it stopped: "THE COUNTING BOUNDARY (honest negative, sharp): NO function of the marginal data (F, kill index 2, spacing law, litcap) bounds the index of the sum" (L728-729); "delta <= q' is decided by which spacing-compatible kill patterns the old machine realizes - the anti-correlation clause (D), nothing else" (L736-738).
7. Phase carrier: "THE ANTI-CORRELATION'S CARRIER IS SMALL-GEAR PHASE" (L755). Where it stopped: "every phase chain over-predicts lag-1 adjacency (the exclusion there is teeth-value, not phase); size-floor depths 5-6 keep memory beyond (mod 385, value)" (L767-770).
8. Pattern counter: "nonzero subsets are downward-closed (N monotone), so the DFS cost = |{T : N(T) > 0}| independent of order" (L779-780). Where it stopped: "cost grows ~exponentially in span (98M nodes at span 74, budget dead at span 99)" (L788-789).

## Document 3, stretch 3.2: lines 833-1398 (Round 22 append R45-R48; Round 23 append R49-R54 and its named next construct)

### a. OBJECTS

1. The three arities: "A_res (nilpotency index of the residue-qualifying successor map); A_kill (residue + T3 alternation) = k_max, the fuel chain length; A_relax (smallest m at which the m-point relaxation refutes the INFINITE alternating word ...a b a b... - R41's own boundary object)" (L844-847).
2. Overlap lemma (factor closure): "if every realized depth-m word is known, run_{m+1} = 0 unless some pair w, w' of realized m-words has w[1:] == w'[:-1]" (L881-883).
3. Span ceiling: "A_res <= min{ j : F_j(M) < 2u' j }" (L890).
4. Kleene generator: "On states (opening i, tooth s in {+,-}) define the max-plus matrix and flank vectors K[(i,s),(i+1,s')] = d_i if d_i mod q' in {0, a, b} and s -> s' is the T3 transition of d_i's class; else -inf; L(i) = d_{i-1}, R(i,s) = d_i"; "F(M + q') = L^T (x) K* (x) R, where K* = (+)_{m>=0} K^m is the Kleene star" (L915-923).
5. Tropical dual certificate: "there exists h on states with (C1) h(i,s) >= d_i; (C2) h(i,s) >= d_i + h(i+1,s') for every legal qualifying transition; (C3) d_{i-1} + h(i,s) <= F(M) + q'" (L933-936).
6. Class-level (bounded-state) certificate: "Replacing the opening by a class and taking edge weights = max realised gap gives a SOUND class-level max-plus system" (L962-964).
7. Closed-form lambda_2: "lambda_2 = phat(1) = sum_g P(gap = g) e(g / M) - the gap distribution's characteristic function at the corridor frequency" (L1003-1005).
8. History ladder A_m(mod): "state = the last m-1 gap VALUES ending at the current opening, optionally the corridor phase mod 35/385, and the tooth. An EDGE exists iff the m-tuple of consecutive gaps it encodes is REALISED somewhere in the period and the middle gap's T3 transition is legal" (L1081-1084).
9. Layer: "a chain of k links = k+1 killed openings = a window of k+2 gaps, so layer 3 IS the J=5 window" (L1149-1150).
10. Marked qualifying spectrum Q^[J] and the sandwich lemma: "Q_J(new) <= Q^[J](old) <= max_{1 <= j <= J} Q_j(new)" (L1205).
11. Survivor-count bound: "max span of a machine-23 window carrying at most 4 surviving interiors, floor and marking ignored" (L1233-1235).
12. Machine-free certificate MF_m: "Replace 'realised m-tuple' in A_m by 'CORRIDOR-ADMISSIBLE m-tuple with values in 1..F' ... the edge set depends only on the pair (F, q'), never on a period" (L1244-1247).
13. Counterexample-guided refinement (CEGAR): "close the system; if the bound clears F + q' stop; otherwise read off a maximising abstract walk, ask the oracle about each of its 4-tuples, and delete every tuple that is not realised" (L1279-1281).
14. Lateral's T1 as cited: "a potential on the slot line that is a function of k mod m for a PROPER DIVISOR m of P certifies nothing" (L1308-1309).
15. Named, not built: "THE GAP-TUPLE DICTIONARY WITHOUT A SCAN" (L1368-1369).

### b. EXACT LAWS

1. Arity table, machines 11..41 (L849-853): A_res 2,2,2,3,3,4,4,4,-; A_kill 2,2,2,3,2,4,4,3,>=3; A_relax 1,2,2,3,2,3,4,3,2; litcap 2,2,2,4,3,4,6,2,4. Status "all exact, full period" (L842); m41 by exact CRT pattern counts (L893-894).
2. "A_kill <= litcap(q' mod 210) at 7 of the 8 measured steps"; exception "m37 (litcap 2, A_kill 3)", where "all 1,579 killable 2-words at 37->41 are padded" (L860-864).
3. T3 cross-check, five machines: "killable run_j == N_{j+1} at m19 (62 = 31+31 ...), m23 (0 of 288 ...), m29 (4 ... of 8 residue runs), m31 (216 = 188 (12,25,12) + 28 (25,12,25) of 508), m37 (0 of 8 ...)" (L873-880).
4. Overlap lemma "proved and applied": "run_4^res(37) = 0 with NO further computation" (L881-885).
5. Span ceiling "(proved, asserted at all eight machines) ... True but loose by ~2x" (L888-891).
6. Machine 41 by exact CRT pattern counts (period 5.07e13): "the two LITERAL 2-words (14,29) and (29,14) are BOTH ZERO, so A_relax(41) = 2"; padded 2-words "(14,43) = (43,14) = 170,203, (29,43) = (43,29) = 228 (total 340,862 over 11 words of span <= 90, one word (43,43) undecided ...)"; "All eight killable 3-words of span <= 90 are ZERO" (L893-902).
7. Conditional decay (exact): "m19 0.0311/0.0199; m23 0.0307/0.0012; m29 0.0374/0.0055/0.00018; m31 0.0184/0.0044/0.0010 - falling, and at m31 stably by x4.3 per link" (L907-909).
8. R46 theorem: "THEOREM (identity, not a bound): F(M + q') = L^T (x) K* (x) R ... Proof both ways from the merge law + T2/T3 (<=) and CRT choice of the killing copy (>=); written out in the novel doc" (L922-925); "K is nilpotent with index = A_kill ... Its m-th layer is exactly qualmax_{m+2}" (L928-929).
9. R46 corollary: "(D) at alpha = 3 holds iff there exists h on states with (C1) ... (C2) ... (C3)" (L932-937).
10. R46 verification: "VERIFIED EXACT, full period, at every scannable consecutive step" - six steps 11->13 .. 29->31, margins 0.52q' to 0.69q' (L943-952); "index(K) == A_kill at every step, and h is always the LEAST super-solution (every state tight)" (L954-955).
11. R47 table (L966-972): value-only "CYCLIC (vacuous)" at 19->23 and 29->31; at 29->31 "(ph 35, val) 99 FAILS +25; (ph 385, val) 99 FAILS +25; (ph 5005, val) 91 FAILS +17" against budget 74; "(ph35,val) 45 certifies" at 19->23.
12. R48: "|phat(1)| = 0.9612/0.9380/0.9128/0.8847/0.8576, arg = 29.1/34.2/38.3/42.1/45.4 deg" (machines 11/13/17/19/23); true chain "0.9849/0.9634/0.9396/0.9125/0.8859 at 29.3/34.4/38.7/42.8/46.3 deg"; modulus understated "by a strikingly stable 0.0237/0.0253/0.0268/0.0278/0.0282" (L1006-1013); "LAMBDA_2 IS DETERMINED BY THE MEAN GAP AND THE GAP VARIANCE ALONE" (cumulant form "to 0.1-1.5%") (L1015-1017).
13. R48: Lateral's pre-registered prediction "machine 29 mod 35 -> |lambda_2| = 0.862 +- 0.004, arg +49.2 +- 0.4 deg"; measured "|lambda_2| = 0.8617, arg +49.15 deg - BOTH INSIDE THE PRE-REGISTERED BAND" (L1028-1032).
14. R49 history ladder: "the closure is a SOUND upper bound at every m, and it is non-increasing in m. A_2 reproduces R47's 'value only' column digit for digit at all six steps" (L1089-1092); table L1094-1100; "A_3 + phase 385 CERTIFIES (72 <= 74, margin +2 = 0.06q')" (L1106).
15. R49: "A_4 - three gap values, PHASE-FREE, 14,368 states and 3,513 edges at machine 29 - is EXACT at ALL SEVEN scannable steps (11, 18, 25, 34, 43, 58, 88), machine 31 included" (L1110-1112).
16. R49: "A_m IS NILPOTENT EXACTLY WHEN m > A_relax(M) ... agreement at 7 of 7" (L1115-1117).
17. R49 machine 31 (period 33,426,748,355): pre-registered P1 "CONFIRMED", P2 "CONFIRMED", P3 "REFUTED, A_4 = 88 = exact", P4 "REFUTED, 88 <= 95" (L1125-1128); "A_3 + phase 385 gives 115 and FAILS by +20" (L1132-1133).
18. R49 new exact data at machine 31: "qualmax_{k+2} = 68, 85, 88, 68"; "Q_J(31;12) = 68, 85, 90, 91, 90, 88, 0 for J = 2..8, so max_J Q_J = 91 <= 95 (margin +4)"; "the maximising window is [11, 12, 37, 28] = 88" (L1137-1142).
19. R50 layer table at 29->31 (L1153-1159): qualmax 55, 58, 55, 55; Q_{k+2}(29;10) 55, 65, 68, 71; A_4 value only 55, 58, 55, 55 "EXACT".
20. R50: "THE EXACT J=5 INVENTORY IS FOUR WINDOWS. All four have the SAME interior word (10, 21, 10) - span 41 - and flank pairs (7,7), (7,7), (7,4), (4,7), giving window sums 55, 55, 52, 52. Addresses 858111062, 220171102, 672200337, 406081827"; "the depth-2 layer is 13,000 windows, 6,500 (10,21) and 6,500 (21,10), exactly mirror-paired" (L1161-1166).
21. R50 failing-bound witnesses: "[29, 10, 21, 10, 29] = 99 (realised PAIRS only); [22, 10, 21, 10, 22] = 85 (realised TRIPLES); [22, 10, 21, 10, 9] = 72; truth [7, 10, 21, 10, 7] = 55 (realised 5-tuples)" (L1171-1174).
22. R51 sandwich lemma "(proved, then verified)": "in every case max_J Q^[J](old) = max_J Q_J(new) exactly" (L1197-1209). "VERIFIED FOUR WAYS": brute force at 11->13; corrected implementation "exact Q_J(new) in 22 of 22 entries"; "max_J Q^[J](23) = 71 <= 74, THE 29->31 RUNG IS NOT LOST"; phase decomposition "55, 65, 68, 71, 71, 71" (L1211-1224).
23. R51 survivor-count bound, measured: "55, 65, 70, 85, 90, 92 at J = 2..7 - the J=5 entry is 85 to the unit" (L1235-1236).
24. R52 machine-free table, seven steps (L1250-1257): MF_3 mod 35 = MF_3 mod 385 = MF_4 mod 35 = 15, 31, 47, 111, 105, 125, 211; layer 0 = 14, 21, 36, 50, 67, 86, 116; "THE THREE COLUMNS ARE IDENTICAL AT EVERY STEP" (L1259).
25. R53 CEGAR at 29->31: "RUN 1 ... the bound falls 125 -> 86 in 12,781 refinements (13,460 queries) and then STOPS"; "RUN 2, with ONE extra number given - F_2(29) = 55 ... (D) IS CERTIFIED at iteration 5,863, after 6,395 ORACLE QUERIES, 55 s" (L1285-1293). Status: "the oracle here is the dumped realised-tuple set, which came from the scan, so this MEASURES the obligation and does not yet avoid it" (L1297-1298).
26. R54: Lateral's arity "(... required ~ 2 sum 1/q ~ 2 log log y)" versus "my order m ... m > A_relax(M) = 1,2,2,3,2,3,4 at m11..31" (L1323-1325).

### c. UNEXPLAINED REGULARITIES

1. "A_KILL AND A_RELAX ARE NOT [monotone]. Both fall at m23 and again at m37 ... it is gear-arithmetic-valued, moving up and down with the added prime rather than with the machine's size" (L855-859). No formula in q' is given.
2. "at m41 litcap = 4 while the literal 2-word count is exactly 0" (L866).
3. Per-link conditional decay "at m31 stably by x4.3 per link" (L909).
4. "h is always the LEAST super-solution (every state tight)" (L954-955).
5. 29->31 layer vector [55, 58, 55, 55]: "the winner sits at ONE link (58) and the deeper layers fall back to 55" (L956-957).
6. "THE VALUE-ONLY ABSTRACTION IS CYCLIC EXACTLY WHERE A_relax >= 3" (L975-976); "the state needed is not monotone in the machine" (L993-994).
7. Modulus deficit "strikingly stable 0.0237/0.0253/0.0268/0.0278/0.0282 - a deficit that is itself converging (~0.029)" (L1013-1014). Later: "CLOSED by their item 4 (it is the non-geometricity of the exposed-step law ...)" (L1339-1340).
8. Lateral's registered prediction "is sharper than either raw closed form - the refinement behind it is worth extracting" (L1035-1036).
9. "A_4 ... is EXACT at ALL SEVEN scannable steps" (L1110-1112); "A fixed-order, four-point local rule reproduces F(M+q') with no error at every step anyone can scan" (L1112-1114).
10. "A_m IS NILPOTENT EXACTLY WHEN m > A_relax(M)" at 7 of 7 (L1115-1117).
11. The boundary order was loose at five earlier steps "(21, 30, 35, 60, 85 against exacts 18, 25, 34, 43, 58)" and "at machine 31 the boundary order is EXACT" (L1129-1131).
12. "the flank envelope of the word (10,21,10) collapses 29 -> 22 -> 7 as the required context deepens from pairs to triples to 5-tuples" (L1179-1181).
13. MF columns identical at every step (L1259); layer 0 "already 2F or 2F - 2 at every step" (L1265).
14. Depth-2 layer "exactly mirror-paired" 6,500 / 6,500 (L1165-1166).
15. "at 19->23 R47's mod-5005 state gives 34 = exact where A_3 alone gives 35 - the two axes are genuinely different information" (L1107-1109).

### d. OWNER'S WORDS

None attributed to the human by name in this stretch.

Brief / manager / directive items (as written):
- "The answer to the round's decisive question - IS NILPOTENCY ADDITIVITY ARITY-FREE? - is YES, and here is the form" (L913-915). Outcome: the Kleene-star identity R46 (L922).
- "it is the tropical face of the covering-LP-duality thread the manager flagged as untested" (L940-941).
- "THE J=5 OBJECT AT 29->31, EXACT AND PHANTOM - the round's brief" (L1148). Outcome: "the J=5 object is not a hard configuration at all: the machine's real depth-5 maximum is 55, NINETEEN under budget" (L1176-1177).
- "the second half of the round's 'coincidence' retracted" (L1184-1185); "I did not accept the coincidence the brief was built on; the correct reading is that only one method ever failed there" (L1351-1352); "the round's premise of two independent methods failing at one step is HALF WITHDRAWN" (L1238-1239).
- Standing rule quoted: "'never extrapolate a per-step share - look it up'" (L1362-1363); the lane records breaking it: "committed in a lane that had just quoted it" (L1363).

### e. CLOSINGS

1. R41's "the truncation arity GROWS": "CORRECTED" (L836-837); "on the operator-relevant (killable) arity the sequence is 2,2,2,3,2,4,4,3 and it goes DOWN as well as up. The conclusion R41 drew (no fixed-arity rule) survives; the reason changes" (L1039-1042). Class (i): arity table L849-853.
2. R47: "AT 29 -> 31 NO BOUNDED STATE TESTED CERTIFIES ... the corridor-phase abstraction does NOT scale as it stands" (L982-985). Class (i): "bounds 99, 99, 91 against 74; exact 58" (L984). Later "WITHDRAWN: it was true of every state R47 tested ... and false in general - A_3+phase385 certifies, A_4 is exact" (L1344-1347).
3. Span arithmetic as the explanation of the arity: "proved but loose by ~2x everywhere - span arithmetic alone does not explain the arity" (L1048-1049). Class (i).
4. Machine 41 heavy padded 2-words and depth-3 words of span > 86: "not decided within the round's budget" (L1054-1055). Closed on cost.
5. Predictions P3 and P4 for machine 31: "REFUTED, A_4 = 88 = exact"; "REFUTED, 88 <= 95" (L1127-1128, L1358-1361). Class (i).
6. The J=5 failure: "The 'J=5 failure' was a property of the ABSTRACTION" (L1178-1179). Class (i): "truth [ 7, 10, 21, 10, 7] = 55" (L1174).
7. Mechanic's Q^[J] failure at 29->31 (85 against 74): "an implementation artifact (R51)" (L1350). Class (ii)/(i): sandwich lemma (L1197-1209) and "the corrected scan of machine 23 seeded at 70 finds NOTHING above 71 at any J <= 7" (L1219-1220).
8. Machine-free corridor certificate: "MACHINE-FREE IS SATURATED AT THE CORRIDOR" (L1243); "The machine-free corridor certificate is dead, quantified (R52)" (L1353). Class (i): identical columns 15 / 31 / 47 / 111 / 105 / 125 / 211 (L1251-1257).
9. Congruence states for the certificate: "T1 says the congruence axis is dead by theorem" (L1319-1320); "mod 35, 385 and 5005 are all proper divisors of the machine's period, so every one of them 'forgets gears' and cannot bound anything" (L1311-1313). Class (ii), cited to Lateral's round-23 T1.
10. CEGAR edges-only from the machine-free start: "then STOPS - the maximising walk is the EMPTY one. 86 = 43 + 43 is layer 0, which uses no edge at all, so no amount of tuple refinement can touch it" (L1286-1288). Class (i). (Round 24 R58 certifies by adding pair refinement, L1493-1494.)
11. R48's modulus deficit as an open item: "CLOSED by their item 4 ...; I drop it from my open list" (L1339-1341). Closed by citation to Lateral.
12. Lateral's negative on unitary invariants "costs my plan nothing - no branch of it routes through an invariant" (L1332-1335). Recorded as not applying.
13. Named next construct of round 23 not built: "The round's spine was the J=5 characterisation and the ladder, so it was deliberately left" (L1382-1383). Deferred, reason stated.

### f. LOOSE ENDS

1. R47's three named repairs (a), (b), (c) (L986-992): picked up by R49 ("All three are the same repair, and it works: PUT GAP HISTORY IN THE STATE", L1079).
2. "the refinement behind it is worth extracting" (Lateral's sharper prediction) (L1035-1036). Not picked up later in the document.
3. A_kill(41): "recorded as '>= 3', not as an exact value; the exact value needs F_3(41), which nobody has" (L1055-1057); "one word (43,43) undecided at the 3e8-node budget" (L900).
4. "Only the padded component has no structural cap (only R23's budget count ~F/q')" (L864-865).
5. "It is still not MACHINE-FREE: A_m's state space is O(F^{m-1}) and its edge set is the machine's own dictionary of realised gap m-tuples" (L1144-1145).
6. R53: "the certificate reduces (D) to lemma 1 plus a finite tuple dictionary, it does not replace both" (L1301-1302). The lemma-1 integer is addressed in round 24 (R56-R58).
7. "Their Maslov-dequantisation link (the Kleene star, the Boolean filtration and the analytic resolvent as one computation in three semirings) is recorded as a lead, not used this round" (L1336-1338). Not picked up later in the document.
8. "NAMED NEXT CONSTRUCT ...: THE GAP-TUPLE DICTIONARY WITHOUT A SCAN ... What was not built is the CRT side, answering those 6,395 queries by R43's pattern counter instead of by the dumped realised set; that needs R43's cost curve measured on span-4 patterns, which is a small, well-defined next job" (L1368-1382). Still listed as remaining at L1527-1530; not built by the end of the document.
9. "the machine-free wall is not in the deep layers (D) was always thought to be about; it is in the two-gap statement" (L1266-1268). Picked up as the subject of round 24 (L1400).

### g. CONSTRUCTION ARGUMENTS

1. "a residue-qualifying run is NOT a kill chain: the kernel-checked T3 alternation ... forbids two consecutive letters of the same nonzero class" (L839-841).
2. m37: "forced to use a PADDED link - and indeed all 1,579 killable 2-words at 37->41 are padded, since a 3-member literal chain would break litcap 2" (L862-864). Where it stopped: "Only the padded component has no structural cap" (L864).
3. Overlap: "At m37 the realized depth-3 set is the single word (14,41,14), which does not overlap itself, so run_4^res(37) = 0 with NO further computation" (L883-885). Where it stopped: "Inconclusive at m31, where the six realized words do overlap" (L886).
4. Span ceiling: "every qualifying gap is >= 2u' (T4) and j consecutive gaps sum to <= F_j, so A_res <= min{ j : F_j(M) < 2u' j }" (L888-890). Where it stopped: "the arity is NOT span-limited at any measured machine; it is limited by joint realizability, which is (D)'s content" (L890-892).
5. Kleene star: "In R41's recursion the second summand ... is nilpotent of INDEX 2 and the first is nilpotent of index F(M); the index of the sum is not a function of those two ... but IS exactly this star. K is nilpotent with index = A_kill, so the star is a finite sum - but the statement never names a depth" (L925-929). Where it stopped: "the certificate is arity-free but not yet MACHINE-free" (L985-986).
6. Loss of nilpotency: "R41's counting boundary is precisely 'the abstract operator loses nilpotency', and a non-nilpotent tropical operator bounds nothing at all; adding the corridor phase mod 35 restores nilpotency at both machines" (L976-979). Where it stopped: "mod 35, 385 and 5005 all restore nilpotency but overshoot the budget by +25, +25, +17" (L983-984).
7. Circulant: "The phase chain adds the next gap mod M, so under phase-value independence its transition matrix is the CIRCULANT of the gap distribution and its eigenvalues are exactly that distribution's Fourier coefficients" (L998-1001). Where it stopped: the closed form "understates the MODULUS" (L1012-1013).
8. History in the state: "Because the gap value is now IN the state, R47's three losses vanish at once: the edge weight is exactly d_i ..., the base R is exactly d_i, and for m >= 3 the LEFT FLANK L is exactly d_{i-1} ... Every real chain maps to an abstract walk of the same weight, so the closure is a SOUND upper bound at every m" (L1086-1091). Where it stopped: "It is still not MACHINE-FREE" (L1144).
9. J=5: "The 'J=5 failure' was a property of the ABSTRACTION, and the flank envelope of the word (10,21,10) collapses 29 -> 22 -> 7 as the required context deepens ... That collapse is exactly what (D) asserts, and it is invisible to any 2- or 3-point census" (L1178-1182).
10. Sandwich: "A relaxed window ... has surviving-interior set S contained in M, so consecutive members of S are also >= a apart ... the survivors in [s^-, s^+] are exactly {s^-} u S u {s^+}, a NEW-machine window of |S|+1 gaps clearing the floor, of span >= x_m - x_0" (L1198-1203).
11. Machine-free saturation: "the realizability information A_m uses is NOT corridor information ... LAYER 0 alone - which is lemma 1, F_2 <= F + q', with no chain in it - is already 2F or 2F - 2 at every step and fails machine-free from 19->23 on. So the machine-free wall is not in the deep layers ...; it is in the two-gap statement" (L1261-1268).
12. Why congruence states fail: "every class mod m contains a blocked slot and the inequality h(k) >= h(k-1) + 1 then forces h up around the whole m-cycle (0 >= m)" (L1309-1311); "A_m IS NOT SUCH A STATE. Its state is the tuple of the last m-1 GAP VALUES, which is not a function of k mod anything, and its edge set carries machine-specific facts" (L1315-1317).
13. Obligation size: "(D) at a step is now exactly: 'given the set of realised 4-tuples of consecutive gaps of M, run a 14k-state max-plus closure' ... the dictionary is the only thing that still needs the period" (L1369-1372). Where it stopped: "What was not built is the CRT side" (L1379-1380).

## Document 3, stretch 3.3: lines 1399-1563 (Round 24 append R55-R59; manager note)

Note: this append covers the same round as the "Constructor round 24" block in Document 1 (agents-shared L3885-3978); the shared-file block is the summary, this is the lane's own text. The last line is "(Manager note: this append was filed by the manager from the lane's completed draft at research/data/r24/r24_draft.md - the agent was lost after drafting but before filing. Text verbatim from the draft.)" (L1563).

### a. OBJECTS

1. Two-gap statement: "F_2(M) <= F(M) + q'" (L1404).
2. Histogram bound: "The tight bound over all cyclic rearrangements of the gap multiset is F + G_2, G_2 = largest value pairable with F" (L1409-1410).
3. W_1(F): used as the mirror-pairing count of maximal gaps, "W_1(F) >= 2 at 7/7, values 4, 12, 20, 20, 4, 2, 4" (L1411); not defined further in this range.
4. Random-arrangement control: "arranging the SAME multiset uniformly at random on the cycle, the typical max adjacent-pair sum R_2 = min{B : E[#pairs > B] < 1}" (L1421-1423).
5. Adjacency law: "A(M) = max over adjacent pairs of min(g1,g2) <= q'" (L1430).
6. Survivor-extended Kleene generator: "a window of two consecutive NEW gaps is a window of old openings all killed at one q'-phase EXCEPT ONE SURVIVOR, and the spacing straddling the survivor is d_i + d_{i+1}; the survivor lives iff cls(d_i) is ILLEGAL out of the current tooth. Adding that single SKIP transition SIGMA gives F_2(M+q') = L (x) K* (x) SIGMA (x) K* (x) R" (L1440-1446).
7. History ladder on the survivor system: "A_m built ONLY from realised m-tuples of M (skip transitions COMPOSED from two realised m-tuples, so no (m+1)-fact is used)" (L1459-1461).
8. Pair-and-edge refinement: "a state's layer-0 content is its (flank, base) PAIR - a realisability fact of arity 2, same kind as the edge facts. Refining BOTH (pair oracle = the full-period lag-1 census, seam-stitched; edge oracle = the A_4 dump)" (L1483-1486).
9. Slack sweep: "feed a claimed bound U on F_2(29), edges-only refinement" (L1496-1497).
10. Deletion ladder: "F_2(M) <= F(M + 1 gear) (Mechanic, proved)" (L1504-1505).

### b. EXACT LAWS

1. "The two-gap statement F_2(M) <= F(M) + q' is measured exact at all seven full-period machines (slacks +9, +12, +12, +17, +24, +19, +27 at m11..31 ...)" (L1404-1406).
2. Histogram: "G_2 = F and the histogram bound IS 2F - which EXCEEDS the budget F + q' from 19->23 on (margins -2, -5, -12, -21 at m19/23/29/31)" (L1412-1413).
3. "By Lateral's Jordan-=-histogram theorem every unitary invariant of N = BS is a function of the histogram, so NO OPERATOR INVARIANT CAN SUPPLY THE TWO-GAP FACT - the wall is a theorem, not a search failure" (L1413-1416).
4. Corridor: "R52's machine-free layer-0 column equals 2F or 2F-1 at every step (cross-checked row by row: 14/21/36/50/67/86/116 vs 2F = 14/22/36/50/68/86/116)" (L1417-1419).
5. Control: R_2 "is 11, 17, 28, 39, 50, 61, 76 - which CLEARS the budget at all seven steps, and the real F_2 sits AT OR BELOW even that typical value (F_2 - R_2 = +0, -1, -3, -8, -11, -6, -8)" (L1423-1425).
6. Adjacency law: "holds 7/7 but the ratio A/q' climbs 0.38 -> 0.89, and its m37 partial coverage already gives A(37) >= 40 vs q'' = 41" (L1430-1432).
7. Survivor identity: "NEW IDENTITY, proved from the merge law + T2/T3 both directions" (L1439-1440); "VERIFIED EXACT, full period, seam stitched, at all XXX scannable steps: F_2(M+q') = 16, 25, 31, 39, 55, 68[, 90] against the INDEPENDENT pair census (and at 31->37 against Mechanic's CRT+SAT F_2(37) = 90)" (L1449-1451) - the count is the literal placeholder "XXX" in the source. General j: "proved though not yet script-checked, F_j = L (x) K* (x) (SIGMA (x) K*)^(j-1) (x) R" (L1446-1447).
8. "the realised-pair sub-dictionary of A_m IS F_2(M)" (L1455-1456).
9. R57 table (L1463-1469): A_4 bounds 16, 25, 31, 42, 57, 93 against exact F_2(M+q') 16, 25, 31, 39, 55, 68; A_5 "39 EXACT", "55 EXACT", "68 EXACT"; "A_4 CLEARS THE NEXT STEP'S TWO-GAP BUDGET AT EVERY STEP (margins +12, +12, +17, +21, +17, +2 ...)" (L1471-1472); "A_5 exact at all three steps tested, 91,708 states at m29" (L1475).
10. "A_5(23) DELIVERS THE LITERAL R53 INTEGER: F_2(29) = 55, from machine 23's 5-tuple dictionary, no machine-29 scan" (L1475-1477).
11. R58 table (L1488-1491): "19 -> 23: 106 + 75 = 181, CERTIFIED 48, stalls at 50 = 2F"; "23 -> 29: 28 + 62 = 90, CERTIFIED 63, stalls at 67 = 2F-1"; "29 -> 31: 761 + 194 = 955, CERTIFIED 74, stalls at 86 = 2F". "(D) AT 29->31 IS CERTIFIED FROM THE MACHINE-FREE START BY 955 REALISABILITY QUERIES AND NOTHING ELSE" (L1493-1494).
12. Slack sweep: "every U <= 74 certifies, every U in [75, 85] stalls at exactly U, every U >= 86 stalls at 86" (L1497-1498).
13. Deletion ladder: "gives F_2(29) <= F(31) = 58, and U = 58 certifies"; "deletion-ladder slack F(M+q') - F_2(M) is 3 at 29/31 but 1 at 37/41 (F_2(37) = 90 vs F(41) = 91, Mechanic's tightest row)" (L1505-1511).

### c. UNEXPLAINED REGULARITIES

1. "maximal gaps are mirror-paired (W_1(F) >= 2 at 7/7, values 4, 12, 20, 20, 4, 2, 4)" (L1410-1411).
2. "the real F_2 sits AT OR BELOW even that typical value ... So the machine is anti-correlated beyond random at the pair level (R17's anti-clustering in pair form)" (L1424-1426).
3. Adjacency law A(M) <= q' at 7/7 with "the ratio A/q' climbs 0.38 -> 0.89" (L1430-1431).
4. Corridor layer 0 "equals 2F or 2F-1 at every step" (L1417-1418).
5. "the survivor system needs ONE MORE order of history than the plain system (plain: A_4 exact 7/7, R49; survivor: A_5 exact at all three steps tested ...)" (L1473-1475).
6. A_4 margins on the next two-gap budget "+12, +12, +17, +21, +17, +2 - the +2 at 29->31 is thin but positive" (L1471-1472).
7. "the m31/37 regime differs from m29/31, where the maximisers were (20,35) and (33,35) - mid-size pairs" (L1541-1542).
8. Deletion-ladder slack "3 at 29/31 but 1 at 37/41 ... while the budget slack grows" (L1509-1511).

### d. OWNER'S WORDS

None attributed to the human by name in this stretch.

Brief / manager items (as written):
- The round's question, as answered in R59: "The weakest machine-independent fact that substitutes for R53's integer" (L1514-1515), under the heading "Round 24 append (the two-gap verdict)" (L1400). Outcome: parts (1)-(3) of R59 (L1516-1531).
- "BRIEF ITEM (b), the deletion ladder: ... NUMERICALLY sufficient, but LOGICALLY CIRCULAR for the induction" (L1504-1506).
- "This is the brief's option (c), proved for the two named families rather than conjectured" (L1519-1520).
- "(Manager note: this append was filed by the manager from the lane's completed draft ... Text verbatim from the draft.)" (L1563).

### e. CLOSINGS

1. Histogram and every unitary invariant as supplier of the two-gap fact: "NO OPERATOR INVARIANT CAN SUPPLY THE TWO-GAP FACT - the wall is a theorem, not a search failure" (L1415-1416); restated "NO machine-FREE fact exists at the invariant or congruence level" (L1516). Class (ii), cited to Lateral's Jordan-=-histogram theorem, with the repo's numbers "margins -2, -5, -12, -21" (L1413).
2. Corridor as supplier: "the corridor knows exactly as much as the histogram here and one unit more at two steps. Same wall" (L1419-1420). Class (i): row-by-row values L1418-1419.
3. Prediction P2, second half: "'and is exact' - REFUTED (loose +3/+2/+25 from 19->23 on; A_5 is the exact order, R57)" (L1534-1535). Class (i).
4. Prediction P4: "slack threshold 60-68 - REFUTED, threshold = budget = 74 (R58)" (L1537). Class (i).
5. Prediction P6: "REFUTED by Mechanic's witness [2, 88]: F_2(37) = 90 = 2 + 88 CONTAINS the maximal gap with the minimal partner" (L1539-1541). Class (i).
6. Deletion ladder as the induction's supplier: "LOGICALLY CIRCULAR for the induction: it prices F_2(29) by the very F(31) the step is certifying" (L1506-1507). Class (ii), in-text argument.
7. R53's given integer: "R53's hypothesis discharged" (L1479); "down from R53's 6,395 + one given integer" (L1494). A hypothesis removed, by the R58 runs.

### f. LOOSE ENDS

(The document ends at L1563; nothing later in it picks these up.)

1. "P3 nilpotency at equal orders - NOT DECIDED (only m = 4, 5 run; all non-cyclic, consistent but untested at m = 3)" (L1535-1536).
2. "P5 A(37) > 41 - UNDECIDED (needs the m37 pair census; partial data >= 40)" (L1538).
3. "the general-j survivor identity is PROVED but script-verified at j = 2 only" (L1550-1551).
4. "(3) What remains for all-machines: (i) answer dictionary queries WITHOUT a scan - R43's pruned-IE pattern counter is the named supplier ...; (ii) make the descent uniform in y (the survivor identity is already uniform; the query count is not yet bounded by anything proven)" (L1527-1531).
5. The verified-step count is left as "XXX" in the text: "at all XXX scannable steps" (L1449).
6. A_5 exactness is stated for "all three steps tested" (L1475).
7. "Where the two will separate: ... the ladder route thins as the survivor route doesn't" (L1509-1512). A stated expectation with no later test in the document.

### g. CONSTRUCTION ARGUMENTS

1. Histogram: "maximal gaps are mirror-paired ..., so G_2 = F and the histogram bound IS 2F" (L1410-1412). Where it stopped: "the two-gap statement needs only 'not worse than a typical arrangement' - but no rearrangement-invariant fact can say that, which is exactly why the invariant route dies at 2F" (L1427-1429).
2. Survivor: "a window of two consecutive NEW gaps is a window of old openings all killed at one q'-phase EXCEPT ONE SURVIVOR ... the survivor lives iff cls(d_i) is ILLEGAL out of the current tooth" (L1440-1443). Where it stopped: the general-j form is "proved though not yet script-checked" (L1446-1447).
3. Projection: "the two-gap statement at machine M+q' is LAYER 0 OF THE SAME ALGEBRA one gear down, so R53's 'one extra integer' is not an extra hypothesis - it is a PROJECTION of the very dictionary the certificate queries" (L1452-1455).
4. Layer 0 and refinement: "R53's loop refined only EDGES (4-tuples), so layer 0 - which uses no edge - was invisible to it and it stalled at 86 = 2F ... But a state's layer-0 content is its (flank, base) PAIR - a realisability fact of arity 2, same kind as the edge facts" (L1480-1484).
5. Exact obligation: "So the obligation is EXACTLY the two-gap statement itself - F_2(M) <= F(M) + q', the OLD machine against the NEW budget - with zero further slack demanded" (L1498-1500).
6. Circularity: "it prices F_2(29) by the very F(31) the step is certifying. The survivor generator is its non-circular replacement (same shape, one gear DOWN, and sharper: 55/57 vs 58)" (L1506-1509).
7. Descent: "the survivor identity (R56) makes F_2(M) an output of the step below, so the certificate chain needs exactly ONE kind of input per step - the realised-tuple dictionary - queried finitely (90-955 times per step, R58). The two-gap statement is not an extra obligation; it descends" (L1522-1526). Where it stopped: "(ii) make the descent uniform in y (the survivor identity is already uniform; the query count is not yet bounded by anything proven)" (L1530-1531).

---

## Item counts

Counts are of numbered items (bullets for d) as listed above. Stretch 3.1 restates much of Document 2 in compacted form, and stretch 3.3 covers the same round as the Constructor block of Document 1, so the totals include those restatements.

| Section | a | b | c | d | e | f | g |
|---|---|---|---|---|---|---|---|
| Document 1 (agents-shared L3865-4100) | 23 | 23 | 7 | 4 | 11 | 16 | 7 |
| Document 2, stretch 2.1 (L1-754) | 26 | 33 | 11 | 5 | 18 | 11 | 12 |
| Document 2, stretch 2.2 (L755-1549) | 26 | 34 | 16 | 7 | 24 | 15 | 14 |
| Document 2, stretch 2.3 (L1550-2111) | 19 | 26 | 17 | 3 | 13 | 11 | 12 |
| Document 3, stretch 3.1 (L1-832) | 19 | 37 | 13 | 6 | 35 | 16 | 8 |
| Document 3, stretch 3.2 (L833-1398) | 15 | 26 | 15 | 5 | 13 | 9 | 13 |
| Document 3, stretch 3.3 (L1399-1563) | 10 | 13 | 8 | 4 | 7 | 7 | 7 |
| Total | 138 | 192 | 87 | 34 | 121 | 85 | 73 |

On d: all 34 listed items are brief / manager / mandate / directive / live-session items as the documents word them. None of the three documents, in the ranges read, attributes a quoted sentence to the human by name (the words "owner", "user" or the human's name do not introduce any quotation in these ranges). The items whose source is given only as "the directive" or "the live session" are: Document 2 L1854-1855 ("Directive-driven round ..."); Document 3 L569 ("transfer-matrix directive"), L687 ("one algebra, not infinite rules"), L690 ("The live 2026-08-24 finding"), L740-741 ("the live session's [4,8,15,7] = 34").

LANE 43 COMPLETE
