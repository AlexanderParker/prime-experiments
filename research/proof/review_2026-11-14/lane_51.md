# Lane 51 reader report

## Files and line ranges read

- research/proof/theory_tree.md : lines 6138-6899 (the only entry in lists/lane_51.txt)

Coverage: every line of the list (lines 6138-6899) is covered by this finished file; nothing in the list was left unread. Two readers wrote it. The first reader covered lines 6138-6536 (Stretches 1 and 2) and was cut off by an outage; the second reader read lines 6537-6899 completely, in order, and wrote Stretches 3 to 6 (6537-6631, 6632-6771, 6772-6856, 6857-6899). The second reader did not re-read lines 6138-6536 of the source; it read the first reader's two sections and took their headings as their coverage. The excluded material (the 2026-11-14 log line and node R5.f.xxxv.c.xl) does not occur in the file: the last line, 6899, is dated 2026-09-27 (node R5.f.xxxv.c.xxxix). The same statement, with the read chunks, is repeated at the foot.

Items are numbered with one running index per letter across the whole lane (a1.., b1.., and so on) so that the counts can be read off the last index. Line numbers are those of research/proof/theory_tree.md. "In range" means inside lines 6138-6899; neither reader's report draws on anything outside that range.

---

# Document: research/proof/theory_tree.md, lines 6138-6899

The range holds three parts: "Dead ends on record" (6138-6145), "Standing directions (the human's)" (6147-6169), and "Log" (6171-6899). The report is written in stretches, each with subsections a to g.

## Stretch 1: lines 6138-6396 (dead ends, standing directions, log 2026-09-04 and 2026-09-05)

### a. OBJECTS

- a1. Window / stretch (6153): "Window = certified range; stretch = sliding run; the budget inequality is a target, not a law."
- a2. One-hole record (6181-6183): "The one-hole record is its own extremal object; the statement to prove is about it directly: the longest one-hole stretch exceeds the longest zero-hole stretch by less than the next prime." At m29 "the one-hole record 55 is the pair (30, 25), neither a record gap (F = 43)".
- a3. W^-(x), W^+(x) at an opening x (6188, 6196): the two sides of an opening; "the mirror W^-(x) = W^+(-x)".
- a4. Tooth offsets at an opening (6194-6196): "at an opening x, gear g's two teeth sit at right offsets {t, t + a_g} and left offsets {g - t - a_g, g - t} (mod g)".
- a5. Chain statement, chain violators, pinned / free tooth (6213-6215): "Chain violators on the family 1/180, 1/1440, 36/12960, 193/142560 (free tooth), 0, 0, 3, 46 pinned". The chain statement itself is not defined in range.
- a6. Adjacent teeth (6216-6217): "a gear with ADJACENT teeth (2u_q = +-1, impossible for real gears: AnchorChain.neighbour_of_hit)".
- a7. d_0 (6222-6223): "d_0 = the first open column after 0 = the column of the first twin prime pair above p (2,3,3,5,5,5,7,7,7,10 at p = 7..41)".
- a8. Pair statement at column 0 (6223-6224): "The pair statement at column 0 is 2 d_0 <= F + q': the window's first opening within half the budget."
- a9. 3-run and its record F_3 (6234-6237): "every 3-run whose middle gap is >= q'"; "the 3-run RECORD F_3 always has a tiny middle between two big flanks".
- a10. Padded statement P (6237-6239): "flanks of a gap j q' sum to <= F - (j-1) q'".
- a11. (D), the per-step ladder (6242-6243): "ANY per-step increment bound F(M+q') <= f(F(M), q')"; "The ladder (D)".
- a12. Branch 3 statement (6243-6244): "an opening in (y, y^2], i.e. F(y) < y^2/6 (branch 3), which localises the next twin only below y^2".
- a13. COV(M), the SAT instrument (6253-6254): "COV(M) was BUILT in round 20 (mechanic.md K1, research/cov_sat.py, m41 complete)".
- a14. Coherent spacings (6265-6267, 6271): "The real machine's tooth spacings are one rational for every gear (d_g = 3^-1 mod g: the teeth split each gear 1:2)"; "a counterfactual member has arbitrary spacings"; coherent vectors "(v_g = (c/2d) mod g for rationals c/d, d <= 30)".
- a15. Suppression law and renewal ladder (6287-6290): "adjacent large gaps anti-correlated, deficits x26..x1400 vs independence, lag-1 only, rebound at lag 2"; renewal ladder = "closed-form CRT upper bounds on joint qualifying-gap counts, nested, converging to exact".
- a16. Golden spectral gap (6297-6298): "gear 5's local frequency +-2 mode is phi exactly and phi/3 is a machine-independent spectral gap".
- a17. Corridor resonance (6300-6303): "big gaps recur at slot separations 35, 70, 105 with almost no damping, left endpoints pinned to residues {10, 12, 18} mod 35 at every machine; the process is not Markov to order 4, the memory is the corridor phase".
- a18. Square gate (6316-6317): "one or two top gears make none at Q = 59, 173, 499, decided by g^2-2 and gQ'+-2 primality: the square gate".
- a19. Effective machine at a column (6325-6326): "exclusive kills start at g^2, so the effective machine at column k is {5..sqrt(6k+1)}".
- a20. Cycles as the unit, dead-cycle record F_c(M) (6330, 6333): "the dead-cycle record is F_c(M) = floor((F(M) - 2)/5) exactly".
- a21. Six-residue hit set (6339-6340): "the six-residue hit set is R_g = -30^-1 x {11,13,17,19,29,31} mod g, class-free".
- a22. Anchor pattern in the window, anchor rigidity (6341-6346): "the anchor is rigid inside the window - the openings of {5..13} sorted modulo any higher gear deviate from their fair share by less than 30 in every window".
- a23. Removal curve (6347-6349): "What each later gear removes follows a curve in t = ln g / ln Q' alone (1.000 of fair share for t < 0.55, 0.957 at t = 0.62, 1.87 as t -> 1), same for every anchor".
- a24. The human's proof shape (6354-6355): "three parts: the pattern repeats (exact), its survivors in the window are twins (kernel), it lands in the window (open)".
- a25. Record frame of three gears (5d.i) and deletion profile, period versus window (5d.ii) (6361); "record-frame completions", "window holders", "zero-drop gears" (6365-6368) are named, not defined in range.
- a26. Coverage-maximal phase and the gear-5 lock (6372-6374): "every maximal blocked stretch of every machine at every length has gear 5 at its coverage-maximal phase".
- a27. Hinge column / hinge gear (6371, 6378-6379): "opened 5g (coverage profile, hinge column)"; "hinge gear falls as q grows at fixed L". Not defined further in range.
- a28. Walk from q^2 and the walk-frame rules W1-W4 (6383-6387): "the walk from q^2 starts on the top gear's tooth and is struck by it once; deepest hopping layer is the top gear iff q^2 - 2 is prime; a level-free transfer rule for which gears carry over from a birth column into the pair's own walk, admissible set {7, 17, 31} at the nearest offset; the next level's walk starts at 6k^2 - 2k".
- a29. Fusion of ordinary gaps at junctions (6389-6392): "the record is made of the ENDS: ordinary lower gaps fused at their junctions by exactly three top gears (m29: 10 + 10 + 23 of {5..23}; m31: 23 + 10 + 25 of {5..29})".

### b. EXACT LAWS

- b1. (6191-6194) Branch 5b, measured: "F_2 actual 11, 16, 25, 31, 39 at m11..m23 against the same gaps shuffled 12-14, 18-22, 27-36, 36-43, 50-55 (20 shuffles); E[gap after a gap >= 0.7F] = 2.77, 3.07, 3.44, 3.52, 3.09 vs mean gap 2.85, 3.37, 3.82, 4.27, 4.68; after the record 2.0, 3.0, 3.7, 2.6, 3.0." Status: "STRONG as a pattern".
- b2. (6198-6199) Worked gear-5 table at an opening: "x = 0 mod 5 -> right strikes {1,3}, left {2,4}; x = 2 -> {1,4} both sides; x = 3 -> right {3,5}, left {2,5} (neither side's column 1 is struck by 5)." Status: worked table, no status word.
- b3. (6205-6206) One-hole identity, cited as in print: "Hagedorn 2009 Prop 2.5 (Haugland): k holes with r-k primes <=> no holes with r primes."
- b4. (6213-6215) Chain violators on the family, measured: "1/180, 1/1440, 36/12960, 193/142560 (free tooth), 0, 0, 3, 46 pinned; the pair statement holds at every violator but one".
- b5. (6216-6217) Kernel fact: adjacent teeth "(2u_q = +-1, impossible for real gears: AnchorChain.neighbour_of_hit)".
- b6. (6217-6218) Branch 2f, measured: "the sub-family with no adjacent teeth AND 3a = q' -+ 1 has ZERO chain violators in 2,568 exhaustive rows to m19 and a 600-row sample at m23 (min margin 2)". Status "STRONG"; later "REFUTED" at 6277 (see e).
- b7. (6227-6228) Pair statement away from column 0: "a one-hole Jacobsthal statement, FREE through m31 (F_2 <= F + min flank, L2), content from m37."
- b8. (6230-6232) "Lemmas proved: L2, L3 (column-0 equivalence), L4 (every gear is a sole striker in any above-record stretch, teeth-free, both worlds; single-gear re-phasing certificate), L5, L6 (left tiling = negated right tiling, equal iff g | x)." Status: proved (research/proof/pair_statement.md).
- b9. (6234-6237) Branch 5c, measured on full periods, both worlds: "every 3-run whose middle gap is >= q' stays within F + q' (P_5..P_8 and m11..m19, max 3-run with big middle 22, 28, 34, 42 and 32 against budgets 27, 39, 45, 57, 48)". Status: "STRONG as a pattern, unproved, no mechanism" (6239).
- b10. (6237-6239) Padded statement P: "0 failures in ~130k family rows, margin 0 once, no teeth". Measured.
- b11. (6240-6241) "F(M+q') >= F_2(M) >= 2 d_0(M) is a theorem (deletion ladder + mirror)".
- b12. (6254-6256) SAT lane: "New verified lower bounds F(61) >= 171, F(67) >= 175, F(71) >= 185; 15 two-sided decisions all equal to the corpus; Q*_5(29) witness (7,10,21,10,7) reproduced."
- b13. (6259-6263) Prover D: "the two-class transfer gives F(y) <= C y^{4.27+eps}, not C_2 y^2. Explicit finite certificates: one-class 0.67 -> 0.19 p^2; two-class 1.7x -> 35x OVER budget, growing as z^3.68."
- b14. (6266-6268) "'gear g double-strikes at distance w' is the multiplicative event g | 3w(3w-1)(3w+1)"; "Inside the window a gear q' strikes at most three columns (layer law)". No status word beyond "layer law".
- b15. (6297-6299) Golden spectral gap: "proved + T3 law kernel-checked".
- b16. (6300-6302) Corridor resonance: "measured, exact counts".
- b17. (6307-6314) Writer lane, status corrections to seven recorded proofs: "(1) the per-J flank envelope Phi_J <= F_2 + s_min - m_min(J) assumes the MEASURED Delta_J <= s_min; proved is only Phi_J <= Q*_J - m_min(J)"; "(2) saturation needs F(M) < 2u_q in column units"; "(3) the attainment identity has no Lean theorem, its sharp direction is a written assembly"; "(4) the record law at 17 is verified at both ends, not derived"; "(5) the Polignac cap's reduction to 8 representatives is a written step"; "(6) the alignment law now has a full CRT proof (04) where the record had a check on 103 gear sets"; "(7) the mod-35 completeness lemma holds for n <= 5 by the q <= 2n bound (14)".
- b18. (6316-6317) 7d(1), measured: "Every gear makes an exclusive kill in the window at Q = 997 (one or two top gears make none at Q = 59, 173, 499 ...)".
- b19. (6319) 7d(2): "F(M minus g) < F(M) for every g, m7..m23" - called "a theorem with no position in it"; the range given is m7..m23.
- b20. (6322-6324) 7d(3), measured: "d_0 = column of the first twin above q at every level to 33,317, d_0 <= q'; the mirror forces F_2 >= 2 d_0 only, slack growing to 8x at m53."
- b21. (6324-6327) 7d(4), measured: "The stretch (0,W] has FEWER openings than a random stretch of its length (ratio to the period mean 0.94 at Q = 997 -> 0.79; below all 1,000 random stretches from Q = 401)"; "the count is 0.79 x the effective product at every Q >= 100 (Mertens bias)".
- b22. (6330-6332) N1: "a record gap can start only on the twin slot that F mod 5 dictates (F = 1 mod 5: slot 11|13; F = 4: 17|19; F = 2, 3: mirror pairs on {29|31, 17|19} and {29|31, 11|13}; F = 0: any), exact at all eight full periods {5..7}..{5..31}; position content only."
- b23. (6333-6334) N2: "the dead-cycle record is F_c(M) = floor((F(M) - 2)/5) exactly, proved from gear 5's teeth, the mirror and 5 | P, exact to {5..31} (6.7e9 cycles)."
- b24. (6335-6338) At the record {5..29}: "an 8-run of cycles, live cycles each with one open slot 29|31, gear 29 taking consecutive entries of its open-multiplier list (2u' apart), 79/79 glue kills literal at all machines. Dead cycles need three distinct gears except j = 2 mod 7 where gear 7 takes two slots (persists at every machine)." Measured.
- b25. (6342-6343) 7b gate: "Gate held at all 400,000 gear-rows: survivors = twins in every window and section; gear g strikes no survivor below column (g^2-1)/6."
- b26. (6343-6346) Anchor rigidity: "deviate from their fair share by less than 30 in every window (proved from the interval discrepancy of the 180 re-toothed anchors; real teeth 7.54, worst 14.09; measured <= 11.4 at W = 4.2e6 columns)".
- b27. (6347-6350) Removal curve, measured: "1.000 of fair share for t < 0.55, 0.957 at t = 0.62, 1.87 as t -> 1"; "The residual after that curve is white (z mean 0.02, sd 1.004, max 4.02 over 105,919 gear-rows)."
- b28. (6350-6351) Measured: "The real tooth pair is the most-struck of all (g-1)/2 pairs for 99.9% of gears in (Q/4, Q/2], the unfavourable direction. No mod-30, anchor-class or mirror structure in the discrepancies."
- b29. (6364-6369) 5d.i / 5d.ii "New exact facts: record-frame completions 2/1/1 at m23/m29/m31, 115x rarer than independence at m31; coverage-maximality split (gear 5 always at its coverage-maximal phase in a record, top gears never); period record needs every gear, window record a chosen fifth; period deletion profile falls with g with gear 5 on top; window holders ordered by column position; zero-drop gears jointly essential; square gate exact but weak; nested-decreasing holder law (proved)."
- b30. (6372-6374) "THE GEAR-5 LOCK PROVED - every maximal blocked stretch of every machine at every length has gear 5 at its coverage-maximal phase (five-case proof from the teeth {+-1} mod 5 and the flanking openings; exhaustive to L = 2000; 1.7 million window stretches, no exception); 5e is the same theorem read at the start."
- b31. (6375-6377) "Records: every gear at its coverage maximum subject to keeping its sole columns (340/348); the gears below maximum are middle ones, and the top gear is at maximum at m13 and m17 (5d.i's 'top never' corrected)." Measured, 8 exceptions of 348.
- b32. (6383-6388) R2.a: "four exact walk-frame rules W1-W4 ... zero exceptions in 667 walks and 832,915 checks; chain of landings has no rule; register entry docs/novel/walk-tooth-frame.md".
- b33. (6389-6393) R3.h, status "Both FACT": "ordinary lower gaps fused at their junctions by exactly three top gears (m29: 10 + 10 + 23 of {5..23}; m31: 23 + 10 + 25 of {5..29}), no lower record inside at the top three layers, never corridor-extremal; in the window the longest stretch is a two-piece fusion at every rung and the top gear never removes a survivor from it; a four-piece fusion never occurs in any window".

### c. UNEXPLAINED REGULARITIES

- c1. (6185-6187) "An independent-gaps model puts the one-hole excess near ln ln N typical gaps (2-3 here); the machine is BELOW that at every machine." A mechanism hypothesis follows at 6194-6197, marked "(residue-exact, unproved as a bound)".
- c2. (6214-6215) "the pair statement holds at every violator but one". No mechanism given.
- c3. (6234-6239) Branch 5c: 3-runs with middle >= q' stay within F + q'; F_3 "always has a tiny middle between two big flanks (2 between 12,12; 2 between 16,16; 6 between 22,12; 2 between 22,22; 7 between 10,18)". Stated "STRONG as a pattern, unproved, no mechanism."
- c4. (6237-6239) Padded statement P: "0 failures in ~130k family rows, margin 0 once, no teeth". No mechanism given.
- c5. (6274-6276) "The real machine's 1/3 spacing sits at the 14th (m13) and 22nd (m17) percentile of the random family. Coherence per se explains nothing; the outlier's mechanism stays open (record 9.3 item 22)."
- c6. (6300-6303) Corridor resonance: big gaps recur at slot separations 35, 70, 105, "left endpoints pinned to residues {10, 12, 18} mod 35 at every machine". The only reason given is "the memory is the corridor phase".
- c7. (6319-6322) Record set degeneracy: "m17: 10 non-mirror pairs agree at (5,7,11,17); m19: all 20 records share one phase mod 35; m23: the two non-mirror pairs agree at (5,7,23)". Corrected at 6363-6364 as "an m19/m23 artefact".
- c8. (6330-6332) N1, the slot rule by F mod 5: "exact at all eight full periods"; no derivation is given in range (N2 beside it is "proved").
- c9. (6337-6338) "Dead cycles need three distinct gears except j = 2 mod 7 where gear 7 takes two slots (persists at every machine)."
- c10. (6350-6351) "The real tooth pair is the most-struck of all (g-1)/2 pairs for 99.9% of gears in (Q/4, Q/2], the unfavourable direction." No mechanism given.
- c11. (6365) "record-frame completions 2/1/1 at m23/m29/m31, 115x rarer than independence at m31".
- c12. (6375-6376) "every gear at its coverage maximum subject to keeping its sole columns (340/348)".
- c13. (6391-6393) "in the window the longest stretch is a two-piece fusion at every rung and the top gear never removes a survivor from it; a four-piece fusion never occurs in any window but that does not bound F_W."

### d. OWNER'S WORDS

- d1. (6148) Standing direction: "Read docs/novel/README.md before opening any branch (two 2026-09-04 branches were rediscoveries)." Followed through: the rule is restated by the manager at 6296 ("Rule from now on: read docs/novel/README.md's index before opening any branch"); the two rediscoveries are named at 6283-6291.
- d2. (6149-6150) "Use the machine to find NEW rules and relationships; note known results in a line, never rewrite them into machine analogy unless it seeds a machine-driven investigation and is labelled as such." What happened in range: branch 7b was stopped on it (6352-6353, "the branch re-derives a known one-prime identity gear by gear; stopped there per the human's direction").
- d3. (6151-6152) "Describe a mechanism before naming a theorem it resembles; 'explained by CRT' is a description, not a proof the object persists."
- d4. (6152-6153) "Every branch is judged by whether it moves toward the target object. Window = certified range; stretch = sliding run; the budget inequality is a target, not a law."
- d5. (6154-6163) "FINALISATION PHASE (2026-09-11, owner: 'focus everything on resolving step 8'): the single document is research/proof/proof_skeleton.md (Parts I-IV); every lane's result is written into it or it did not happen." Kept and retired rules listed (6156-6163), including "forbidden words window / rung / ladder / descent", "no bigger iterations (a larger-q table is not a route; proofs are closed-form statements from proven mechanics)", and retired: "the objects-ledger gate (open since 2026-09-07), the clutch strategy (the valves are built), budget mode (limits lifted 2026-09-11), the breadth rule (depth only, on step 8's three faces)". "Lanes are judged by one question: does the deliverable change Part III or Part IV of the proof document?" Follow-through is in later stretches.
- d6. (6165-6169) "2026-09-19 (owner): no 'honest' difficulty statements or onus-shifting in chat or records - they poison the context and compound; work the proof as in the Conway-conjecture vibe-proof workflow (https://overreacted.io/how-i-vibed-a-proof-of-conways-conjecture/): fresh-context lanes in math / red / Lean roles, small plain claims in standard terminology each with a test, Lean closing behind the maths, audit-and-salvage rather than accumulate, objections read as inputs to reformulation." Follow-through is in later stretches.
- d7. (6352-6353) "stopped there per the human's direction" (branch 7b). Followed: "Branch 7b DEAD as a route."
- d8. (6354-6360) "The human's proof shape has three parts: the pattern repeats (exact), its survivors in the window are twins (kernel), it lands in the window (open)." What happened: "The anchor frame does not change the third part"; "Candidate objects for 'always in the window' produced this round, none yet shown forced".
- d9. (6382, 6389-6393) "R3.h (ends or middles, the human's question on the exact records)". Followed through: "the human's question answered - the record is made of the ENDS" (6389); filed as "FACT" (6393).

### e. CLOSINGS

The "Dead ends on record" list (6138-6145, headed "do not re-enter; alignment-rules.md section 6 and 8"). Each entry is quoted with the reason the line itself gives:

- e1. (6139) "Residue arithmetic at any bounded modulus (escape distance 1)". Reason is a phrase; no instance quoted and no citation on the line. Nearest class: (ii) without citation.
- e2. (6139-6140) "gears 5,7 capping the padded depth past 53->59 (CORRCAP infinite)". Class (i): instance named (53->59), no numbers quoted.
- e3. (6140) "fixed-depth counting (kills nothing)". Class (iv).
- e4. (6140-6141) "pairwise convexity / SDP (stops at m19)". Class (i): instance named, no numbers.
- e5. (6141) "capacity and overlap counting (nearly achievable, no slack)". Class (iv).
- e6. (6141-6142) "transfer matrices over the gap word (refuted twice)". Class (i), instance not quoted on the line.
- e7. (6142) "symmetry levers beyond the mirror (group is Z/2)". Class (ii), no citation on the line.
- e8. (6142-6143) "letter size as the driver of L (refuted on the family)". Class (i), instance not quoted on the line.
- e9. (6143) "congruence-class potentials (certify nothing)". Reason is a phrase only.
- e10. (6143-6144) "class-count-only sieve bounds at the window's scale (dimension-2 limit)". Class (iii).
- e11. (6144) "coherent spacings". No reason on the line; the reason is at 6271-6276 (e20).
- e12. (6144-6145) "the cycle frame as a route". No reason on the line; the reason is at 6334-6340 (e26).
- e13. (6145) "the region past zero as a source of openings". No reason on the line; see 6324-6328 (e25).
- e14. (6145) "the phase vector being a square (real vectors fail the island witness exactly as often as locally-square and random ones)". Class (i); data at 6427-6433 (Stretch 2).

Closings in the log:

- e15. (6174-6179) Branch 1a descent "DEAD". Class (i): "F(M) <= F_2(M^-) fails at m17 (18 > 16) and m23 (34 > 31)"; "Likewise F_2(M) <= F_3(M^-) fails at m17, m19, m23." "What survives of 1a: the tiling observation (branch 5). No bound."
- e16. (6180-6181) "'join cost = record + ordinary neighbour' is too narrow". Class (i): "at m29 the one-hole record 55 is the pair (30, 25), neither a record gap (F = 43)."
- e17. (6211-6213) Prover B: "2a par trading DEAD as a consequence of the invariant ingredients (eps in [-21, +15] on the family vs s_min 8)" - class (i); "2c DEAD (no base: q' > F(M^-) fails from m29)" - class (i); "2d DEAD (layers non-monotone)" - class (i), no numbers quoted; "pair => chain has no proof from the shared ingredients" (6215).
- e18. (6221-6233) Branch 1 pair statement "NOT PROVED, obstruction exact". Class (iii): "Every route to it is twin-Bertrand (d_0 <= q', i.e. a twin pair in (p, 6q'], OPEN) or a Rankin-type lower bound on F against a bound on the first twin (the twin conjecture, quantitative)"; "Branch 1 status: OPEN, at least as hard as twin-Bertrand". Also (6228-6229): "Branch 5b's adjacency correlation is structural (95% of family members) but cannot be the route (at column 0 it is +1)" - class (i).
- e19. (6240-6248) Manager, STRATEGIC: "branches 1-2 (pair, chain) cannot be proved without twin-Bertrand"; "The per-step formulation over-asks by exactly a twin-Bertrand statement." Class (iii), reached from the theorem at 6240-6241. "Caveat (mine): branch 3 at scale y^2 sits below the dimension-2 sieve limit".
- e20. (6271-6276) Branch 6 coherent spacings "DEAD". Class (i): "the same F distribution as random symmetric vectors at m13 (n = 77: min 10, median 13, max 20 vs random min 10, median 13, max 20) and m17 (n = 62: 15/19/25 vs 14/19/30); every coherent member below the real machine has a degenerate gear (adjacent teeth)."
- e21. (6259-6264) Branch 3a "DEAD". Class (iii) with figures: "the engine (Rosser's linear sieve) becomes a dimension-2 sieve whose DHR lower function vanishes for s <= beta_2 = 4.27 while the window sits at s = 2"; "Class-count-only methods bound ZM's h_2, and h_2 <= 6 C_2 y^2 with C_2 < 1/6 IS the twin prime conjecture. Branch 3 survives only through the specific teeth." Recorded again at 6283-6286 as a rediscovery of docs/novel/j2-upper-bound.md rounds 22-25 ("the blocker is parity via ZM Thm 4.1").
- e22. (6277-6282) Branch 2f "REFUTED". Class (i): "Member teeth (1,1,4,2,7,1,5): gears 5 and 7 real, no adjacent teeth, incoming tooth pinned; F = 32, F_2 = 48, budget 61; literal depth-4 run (18) + [10, 19] + (15) = 62 ... so F(M + 29) >= 62 > 61. Phi(a, b) = 33 > F = 32 (statement L2 fails; the pair statement holds)."
- e23. (6256-6258) SAT lane: "Counting fallback vacuous from m37 (sum 2/q > 1). Status: the instrument gives lower bounds only beyond the wall." Class (iv) with a stated inequality.
- e24. (6303-6306) Self-similarity items: "both are POSITION facts (where extreme gaps sit, how they recur), subject to the escape-distance-1 ceiling; the spectral large-sieve route would give COUNT bounds and meets the same rate-to-maximum step as the renewal ladder. Real self-similarity, no size lever found in them. Kept as breadth items, not opened as branches." Class (iv) for the spectral route; the two items are closed as "POSITION facts".
- e25. (6315-6328) Branch 7d: "no lever on existence"; "(5) DEAD: any statement about (0,W] provable from tooth positions is a statement about twins below Q'^2, and the one forcing an opening in (q/6, W] is twin-Bertrand at scale Q'^2." Class (iii). The region past zero: "FEWER openings than a random stretch of its length (ratio to the period mean 0.94 at Q = 997 -> 0.79 ...)" - class (i) for e13.
- e26. (6334-6340) Branch 7a "DEAD as a route". "the cycle frame is F/5 in disguise, so no cycle increment bound below q'/5 exists that is not a sharpened budget inequality" - class (ii), from N2 (proved). "REFUTED: q'/15 as increment bound (8 of 13 rungs), the wall bound H_1 as a certificate, any class q' mod 30 dependence (the six-residue hit set is ... class-free)" - class (i) for q'/15; class (ii) for the mod 30 dependence; H_1 has no instance quoted.
- e27. (6352-6353) Branch 7b "DEAD as a route". "STOP LINE: from the second gear on the branch re-derives a known one-prime identity gear by gear; stopped there per the human's direction." Class (iii).
- e28. (6362-6370) 5d.i and 5d.ii "Both DEAD/WEAK as routes". Class (i): "the record set collapses to one mirror pair at m29 and four stretches at m31 with only the top two gears free, so 'middle gears free' was an m19/m23 artefact and the frame/filling theory has no object." Also: "Neither branch bounds the largest twin gap below q'^2, which is the root."
- e29. (6378) "Counting half stopped (capacity 54% loose, overlap lower bound is the dead end)." Class (iv).
- e30. (6378-6379) "Hinge DEAD as a length lever, with a reason that closes the family (hinge gear falls as q grows at fixed L)." Reason stated as a mechanism phrase; no instance quoted.
- e31. (6379-6382) R3 line verdict: "the structure-of-the-record line yields forced POSITION objects (lock, corridor, slot rule) and no length lever; three rounds of depth under node 5 confirm it." Closed as "position objects"; no refuting instance.
- e32. (6387-6389) R2.a: "FACT, not a route (the walk is made by the old gears; L < d is twin-Bertrand at scale q/3)." Class (iii).
- e33. (6393-6396) Standing verdict: "every formulation tried (per-step, whole-window, record structure, anchor frame, walk frame) yields exact position and mechanism facts and stops at the same length statement".

### f. LOOSE ENDS

- f1. (6256-6257) "no upper bound past m41, so the pair statement is untested past m31 and F_2(59) <= 173 stays conditional."
- f2. (6239) Branch 5c: "Status STRONG as a pattern, unproved, no mechanism." Not picked up again by name in range.
- f3. (6275-6276) "the outlier's mechanism stays open (record 9.3 item 22)".
- f4. (6281-6282) Chain half: "Status: OPEN, no ingredient set with zero counterexamples short of the real machine itself."
- f5. (6292-6293) "NEW LEADS not in the tree: (a) renewal ladder + SAT zero-certification for prover C's flank statements at finite machines". Not picked up by name in range.
- f6. (6293-6295) Lead (b), third item: "kleene/survivor generators (the depth family as one max-plus algebra)". The first two items of (b) are read at 6297-6306; this one is not mentioned again in Stretch 1.
- f7. (6295) Lead "(c) breadth: eigenvalue-statistics (GUE), nontensor-sector, farey-chebyshev-spectrum." Not picked up in Stretch 1.
- f8. (6299-6300) Golden spectral gap: "its named open construct is a large-sieve inequality on window counts from the exact spectrum"; "Kept as breadth items, not opened as branches" (6305-6306).
- f9. (6310-6313) Writer lane: "(3) the attainment identity has no Lean theorem, its sharp direction is a written assembly (08); (4) the record law at 17 is verified at both ends, not derived (09); (5) the Polignac cap's reduction to 8 representatives is a written step (13)".
- f10. (6358-6360) "Candidate objects for 'always in the window' produced this round, none yet shown forced: the record's phase structure (anchor + gear 7 + top gear fixed, middle gears free; every gear needed), the slot rule for where a record can start (F mod 5), the anchor's in-window rigidity (exhausted at the first gear)." The first is corrected at 6363-6364; the slot rule and the rigidity are not taken further in Stretch 1.
- f11. (6387) "chain of landings has no rule".
- f12. (6395-6396) "the tree needs a formulation in which length is the primary object, or a new observation." (Also 6370: "the tree needs a new observation, not a new sibling"; 6381: "Next: change formulation, not sibling.")

### g. CONSTRUCTION ARGUMENTS

- g1. (6187-6190, 6194-6197) Left side fixed by the right side: "for each gear the nearest kills on the two sides of x are at distances d^- + d^+ = +-a_g (mod g), so one side's kill pattern fixes the other's per gear"; "the left tiling is the negated right tiling gear by gear (the mirror W^-(x) = W^+(-x)); a good tiling of the right is generically not self-dual, so the left ends sooner." Stopped at: 6194 "(residue-exact, unproved as a bound)" and 6228-6229 "cannot be the route (at column 0 it is +1)".
- g2. (6215-6219) Adjacent teeth: "every pinned violator has a gear with ADJACENT teeth (2u_q = +-1, impossible for real gears: AnchorChain.neighbour_of_hit) ... Theory: the chain statement follows from the invariant ingredients plus those two kernel facts." Stopped at: 6277-6282, the member teeth (1,1,4,2,7,1,5) with "F(M + 29) >= 62 > 61"; "I + (T) + (L) is not sufficient; the chain half needs the higher gears' real teeth too."
- g3. (6221-6227) The mirror at column 0: "The mirror makes column 0's pair (d_0, d_0) with d_0 = the first open column after 0 ... The pair statement at column 0 is 2 d_0 <= F + q'". Stopped at: 6224-6226 "Every route to it is twin-Bertrand ... or a Rankin-type lower bound on F against a bound on the first twin"; 6226-6227 "the real teeth enter the pair statement at column 0 AS twin existence."
- g4. (6240-6246) Per-step bound forces a first-twin bound: "F(M+q') >= F_2(M) >= 2 d_0(M) is a theorem (deletion ladder + mirror), and d_0 is the column of the first twin pair above p. So ANY per-step increment bound F(M+q') <= f(F(M), q') implies d_0 <= f(F, q')/2". Stopped at: 6242-6243 "a twin-Bertrand postulate, open."
- g5. (6265-6270) Coherent spacings: "The real machine's tooth spacings are one rational for every gear ... so 'gear g double-strikes at distance w' is the multiplicative event g | 3w(3w-1)(3w+1) ... Inside the window a gear q' strikes at most three columns (layer law), so chains are a full-period object, not a window object." Stopped at: 6271-6275 "same F distribution as random symmetric vectors"; "Coherence per se explains nothing".
- g6. (6316-6318) "Every gear makes an exclusive kill in the window at Q = 997 ..., so no proper subset of gears determines the window's openings." Stopped there (stated as 7d(1), under "no lever on existence").
- g7. (6318-6319) "The record stretch is never inside any gear's clean end zone because every gear is needed for the record (F(M minus g) < F(M) for every g, m7..m23) - a theorem with no position in it". Stopped at "no position in it".
- g8. (6324-6328) Region past zero: "exclusive kills start at g^2, so the effective machine at column k is {5..sqrt(6k+1)} and the count is 0.79 x the effective product at every Q >= 100 (Mertens bias)." Stopped at: 6327-6328 "any statement about (0,W] provable from tooth positions is a statement about twins below Q'^2".
- g9. (6333-6335) Cycle frame: N2 "proved from gear 5's teeth, the mirror and 5 | P ... Consequence: the cycle frame is F/5 in disguise, so no cycle increment bound below q'/5 exists that is not a sharpened budget inequality". Stopped at 6334-6335.
- g10. (6343-6347) Anchor rigidity: "proved from the interval discrepancy of the 180 re-toothed anchors ... That rigidity is exhausted at the first gear above the anchor: after it the survivors are the lower machine's pattern, not the anchor's." Stopped at 6346-6347 and the STOP LINE at 6352.
- g11. (6347-6349) Removal curve: "mechanism: where the multiplier columns m = (6k -+ 1)/g sit relative to g^2 (primes near g dense, thin near g^2)." Stopped at 6352 (STOP LINE).
- g12. (6372-6381) Gear-5 lock: "every maximal blocked stretch of every machine at every length has gear 5 at its coverage-maximal phase (five-case proof from the teeth {+-1} mod 5 and the flanking openings ...)". Stopped at: 6379-6381 "forced POSITION objects (lock, corridor, slot rule) and no length lever".
- g13. (6378-6379) "Hinge DEAD as a length lever, with a reason that closes the family (hinge gear falls as q grows at fixed L)."
- g14. (6383-6389) Walk frame: "the walk from q^2 starts on the top gear's tooth and is struck by it once ... FACT, not a route (the walk is made by the old gears; L < d is twin-Bertrand at scale q/3)." Stopped at 6388-6389.
- g15. (6389-6393) Record made of ends: "ordinary lower gaps fused at their junctions by exactly three top gears ... a four-piece fusion never occurs in any window but that does not bound F_W." Stopped at 6393.

## Stretch 2: lines 6397-6536 (log 2026-09-05/06 to 2026-09-07)

### a. OBJECTS

- a30. The path from q^2 taken apart (6398-6405): "anchor slot and gear-5 offsets pinned by q mod 30", "each gear two progressions with square phase", "the quadratic-residue bar (which gears can reach an offset is q-free; at i = 0 exactly gears = +-1 mod 8)", "Depth profile dip-plateau-spike with per-offset mean depth a fixed function of the offset".
- a31. Reachability landscape, islands, the CANDIDATE OBJECT (6407-6411): "for every prime q from 1489 to 19,997 some offset in the fixed set {5, 10, 12, 17} mod 35 past the square, below the top gear's next tooth, is struck by no gear"; "Islands are exact CRT classes".
- a32. Island witness (6413-6416): "the witness is about integers coprime to 30, not primes"; "the free island sits inside 0.152 d and its absolute offset never exceeds 2,392".
- a33. Cover number K(d) (6416-6422): "Cover number K(d) = 3, 4, 6, 9, 14, 20 at d = 35..1120 (ILP-certified)"; "a cover is realised by exactly 2^K classes modulo a product above q^2 (a failure pins q^2 as an integer)".
- a34. Three phase vectors (6426-6428): "Real, locally-square and random phase vectors" tested against the island witness ("the three-vector experiment").
- a35. Flank brick and junctions (6436-6443): "the two flanks of a record are walks from a top-gear tooth in the machine below"; "junctions are ordinary openings; the flank brick IS F_2(M)"; "the window has at most two junctions (the column of q' and the column of q'^2), with the bottom flank equal to d_0 and the top flanks equal to the walk from q'^2".
- a36. Neighbour-sum profile N(v) and the glue lemma (6445-6447): "CRT re-phasing under a two-colouring glues the two flanks into an adjacent pair, so F_2 is the natural cap".
- a37. Shadow lemma, move lemma, J-run outer law (6451-6454): "the glue buys one column, the shadow"; "the J-run outer law g_1 + g_J <= F_2 for runs with middles >= 6".
- a38. Leg(v) (6458): "Leg(v) = {g | 3v +- 1} exact".
- a39. Arc, arc multiset, A(K), adversarial covering with free gear sets (6461-6464): "a gear beyond its umbrella is a bare domino of size a_g; twin gears share arcs"; "A(K) < (p_{K+1}^2 - 1)/6 is the clean open lemma".
- a40. All-teeth column (6465): "a column struck by every gear, 2^m per period".
- a41. Distortion engine, collapse lemma, block second moment, rho_g (6473-6475, 6479-6482): "the single inequality sum (4/g^2) rho_g^2 < 1 (rho the in-window strike-rate excess on survivors)".
- a42. Half-column map (6475-6477): "the fibre theorem, the fixed-point theorem (fixed points are twin columns), the uncoupled classification (the even distances a machine cannot couple are twice the twin columns above it)".
- a43. Spectrum recursion and phase holes (6486): "the spectrum recursion made exact to m31 with A(v) = prod c_q(v) explaining most of the depletion; every hole is a phase hole".
- a44. Theorem A, Theorem B, span lemma, head collision (6487): "no K <= 10 primes with fixed-separation pairs cover the next prime's window"; "A(K) exact to K = 6".
- a45. Sub-machine fibres and SF-CAP (6488): "the exact budget is monotone in the cut; the admissible cut buys one gear".
- a46. The machine's parity bit (6488): "the XOR of the gears' masks is the parity of the striker count, and in the window that is the Liouville function of 36k^2 - 1 (Omega(N_k) = 2 + depth(k) for squarefree columns)".
- a47. Collision laws (6489): "shared-arc law and arc floor"; "the block-matching bound".
- a48. Merge forest, branching identity, frontier and Rest (6490-6492): "orders = second difference of chain counts"; "the frontier F(M+q') = max_a (a + Rest(a))"; "Rest(F_old) = the old record's largest single neighbour, or its neighbour sum when F_old is a letter".
- a49. Period-scale formulation R4, the two machines, the clutch, the four cells (6493, 6497): "the second machine decomposes into coherent twisted copies of the first"; "the clutch's coupling is entirely in the both-open cell; the window is the clutch's zero-interaction region".
- a50. Availability gate, gate ladder, level-2 dictionary, short-letter row (6492, 6494, 6498): "the gate is one row of the level-2 dictionary with the closed form a_hasM <= F_2 - a_L".
- a51. Pinned letter (6498): "the pinned letter F <= a_L + r(a_L) <= F + 3".
- a52. Ladder closure as an instrument (6502): "reaches F(37) = 88 and F(41) = 91 exactly from m23's period alone with every gate exact"; "the span-threshold prune (lemma) is the tool".
- a53. Position-length frontier, theorem (E), R_min(L) (6503, 6505): "theorem (E) proved (the effective machine at a column is exact)"; "the window statement reduces exactly to d_0 <= W, the initial run of the bottom machine's diagonal".
- a54. Top machine / domino machine (6506): "the top machine on its own terms is a domino machine (partner law), with the forbidden gap 4, the parity law F_top = 2m - (m mod 2), the tiling characterisation, universal record multiplicity, the spectrum as a second difference, and the conjugacy n -> 6^-1(n+1) onto the bottom's coordinate".
- a55. Mex form (6510): "The next open pair after x is x + mex{(-x) mod g, (-x-2) mod g} when every gear exceeds 2m"; "the next twin candidate (run of three) is x + mex over three residues when every gear exceeds 3m, with record exactly 3m".
- a56. Zone law, smooth zone, quiet zone (6512, 6514): "the in-use record is the largest gap of the q-smooth-pair list below Q (zone law, proved, exact in value and position)"; "The rule n = smooth times at most one prime above Q holds on all of [1, Q^2]".
- a57. The stack, the exhaust, CutMono, the exhaust cap (6516, 6518): "stride containment two tiers down, non-containment one tier down, the exhaust cap (home strike or echo on (C, C^2], primality of the exhaust gear not needed)"; "CutMono is a prime-density hypothesis".
- a58. Loaded record rule (6517): "F_top = max{L : min_U D_L(U) <= #{g > L + 1}}".
- a59. Gap census law L22 / W22 (6509, 6522): "exact inclusion-exclusion product, 0 mismatches to the full period".
- a60. Law register and the three ordered records (6519-6520): "real ...; the project's adversary of docs/proofs/20 (free primes, D = 2) ...; free two-class (A072753)".
- a61. Cover polynomial (6523, 6525): "the cover polynomial gives the whole universal signature and N_d as a t-th difference formula"; identified as "the edge cover polynomial of a path with two pendant singletons".
- a62. Manifold census, bottom stratum, pure-air pair (6524, 6527): "in the bottom stratum only primes and q-smooth numbers are open"; "one pure-air pair (850,500 = 2^2 3^5 5^3 7 open for q = 7 only)".
- a63. Order law and the monotone functional (6528): "the interaction order the budget needs is exactly L(M) + 1"; "Phi = B_{L+1} is the monotone functional".
- a64. Padded word cap E1 and the pullback machine (6529): "the padded word capped uniformly over the small alphabet"; "the mechanism is the pullback machine's cover of the multipliers, gear 7 the capper".
- a65. The valves: ten interface objects I1-I10 (6530) and the valve mechanism (6531): "Each family is a valve with an imprint (proved, both lanes), a port (class mod 6 fixed by its air, proved), an onset (it opens at the turn equal to its air ...), a yield (a local density, measured; Bateman-Horn). The pure charge is the valve with no air: no onset, in every turn, the same count for every engine."
- a66. Turn ledger, V1, V2, P_m, A(m) (6532): "the turn ledger is exact (V1, 0 exceptions in 600 turns)".
- a67. The descent / self-similar map and Omega (6533-6535): "turn m of Q is the top 1/(m + 1) of the window at sqrt((m + 1) Q), exact via theorem (E)"; "its dual Omega, the rich-interval function of the pullback".
- a68. Existence in the valve (6536): "a twin anywhere in (Q, Q^2] = the engine's window nonempty at some scale in [sqrt(2Q), Q]".

### b. EXACT LAWS

- b34. (6399-6402) Walk path, "Parts proven: anchor slot and gear-5 offsets pinned by q mod 30 (never slot 11|13; offset 1 always struck; L never 1 mod 5; 15-class law mod 35), each gear two progressions with square phase, the quadratic-residue bar (which gears can reach an offset is q-free; at i = 0 exactly gears = +-1 mod 8), the top gear inert beyond offset 0, q^2 the unique sole-striker tooth of q in its window."
- b35. (6402-6405) Measured: "the path uses only proven order-two laws, thinly (two-piece fusion at 2,234 of 2,259). Depth profile dip-plateau-spike with per-offset mean depth a fixed function of the offset; landing avoids high-depth offsets."
- b36. (6407-6410) Candidate object, measured: "(0 exceptions above 1487; 17 failures below; slack growing). Islands are exact CRT classes; large gears strike them at exactly 2/g".
- b37. (6413-6417) Island witness, measured: "0 failures in 52,574 above 2849; every multiple of 5 fails by a proved relocation law"; "0 exceptions in 17,748 primes to 200,000 with the minimum open-island count strictly increasing; one class i = 12 mod 35 suffices from 5477"; "Cover number K(d) = 3, 4, 6, 9, 14, 20 at d = 35..1120 (ILP-certified)".
- b38. (6419-6422) "K(d) exact at 23 arcs to 1,330, growth d/(ln d)^3"; "Proved: a cover is realised by exactly 2^K classes modulo a product above q^2 (a failure pins q^2 as an integer)."
- b39. (6427-6432) Square vector, measured: "fail the island witness at the same rate (0.9984 +- 0.0033 over 6.3 million vectors each); index parity worth 1%; reachability mod 24 i exact and spent"; "(16.51 predicted failures against 17 observed)"; "82 failing locally-square vectors, 0 with a square CRT lift; the square condition is implied by the range condition."
- b40. (6434-6436) Measured: "K_real is the mode of the random distribution at every arc; the island target has zero to one gear of slack".
- b41. (6439-6443) Flank walk: "the junction theorem (junctions are ordinary openings; the flank brick IS F_2(M)); L6 exact at 10.3 million pairs with its two forced consequences; three gear bands, the length decided in the middle band at a constant strike rate 0.796; flanks coupled by the anchor mod 5 and 35; the window has at most two junctions".
- b42. (6445-6447) "N(v) <= F_2(M) for v >= 6, exceptionless to m31, with a PROVED mechanism (the glue lemma ...)".
- b43. (6453-6455) "Kept: the shadow lemma and the move lemma (proved), the J-run outer law g_1 + g_J <= F_2 for runs with middles >= 6 (3.3 million runs, 0 exceptions), and the first face-C exception: the real teeth are atypical in gluability (99.6th percentile)."
- b44. (6457-6459) "shared gears are 5 and 7, the top gears are the free ones; the one-third separation maximises sharing; Leg(v) = {g | 3v +- 1} exact; the resistant m29 run is the m31 record class; face C's exception shrinks to a factor 2.4 at matched cells."
- b45. (6460-6464) "forced gears saturate at 2q/3"; "the adversarial covering with free gear SETS is strictly stronger than the root (best 4 gears block 16, not 11)".
- b46. (6465) "the blocked run through an all-teeth column is always exactly 1 (both neighbours open, since 6(k +- 1) = +-1 +- 6 mod g vanishes only if g divides 4 or 8)" - "provable in a line".
- b47. (6468-6472) "A(K) exact to K = 12 with the open lemma holding at margin 2.7-3.8 flat"; "Kept: the type lemma, the MILP certificate tool, the coupling-gear divisor law, the sub-Poisson count with its mechanism."
- b48. (6473-6477) Distortion: "outcome (c) by the collapse lemma; the engine applies to the machine with budget sum 4/g^2 < 0.365; localised it proves A(K) < window for K <= 10 and fails from 11" - withdrawn at 6487 ("the distortion lane's positive withdrawn (its localised inequality is false)"). Half-column map: "the fibre theorem, the fixed-point theorem (fixed points are twin columns), the uncoupled classification ..., records in columns 5 and 6".
- b49. (6479-6485) Block moment: "the exact budget on the real window is 0.36, but the a priori budget busts at the sixth gear and the fair-share hypothesis is false; what survives is the single inequality sum (4/g^2) rho_g^2 < 1 ..., exact head 0.31-0.36, trivial tail short by a factor 2 to 3.7". Second check (6485): "the one-block inequality is trivially valid (each term is alpha_g^2) and its content is the survivor lower bound itself; the 'factor 3.7' assumed the fair share in the denominator and is withdrawn."
- b50. (6486) "the spectrum recursion made exact to m31".
- b51. (6487) "THEOREM A proved (no K <= 10 primes with fixed-separation pairs cover the next prime's window; certified 0/1 infeasibility, corroborated four ways) and THEOREM B proved (A(K) exact to K = 6 by reasoning and proved-complete case lists)"; "K = 5 optimum corrected to {5,7,11,23,29}". docs/proofs/20.
- b52. (6488) "SF-CAP theorem (thresholds better by 3-801 orders, still exp(q^0.6))"; "Omega(N_k) = 2 + depth(k) for squarefree columns".
- b53. (6489) "shared-arc law and arc floor proved; twin pairs collide earliest; the block-matching bound proves the adversarial lemma by reasoning at K = 4, 5, 6; the required interaction order grows like K - 3".
- b54. (6490) "the pole-phase law (real teeth: each gear's Fourier coefficient at a is nearly a function of a mod 6)". No status word.
- b55. (6491-6492) "branching identity proved (orders = second difference of chain counts; mean order q'/(q'-2) teeth-free)"; "Rest(F_old) <= 7; rest <= q' fails only at 29->31"; "the top law (...) and the fusion-rate identity proved"; "the uncovered band at m31 is [15, 25] and holds the record maximiser".
- b56. (6494) "the gate ladder proved ... a_hasM <= F_2 - a_L, useful only when F_2 - F < a_L (fails 17->19, 29->31 ...); the band [15, 35] at m31 holds the record maximiser and does not shrink."
- b57. (6495) "the branching identity proved in general; C_r = W_{r-1} + Z_{r-1} (legal words plus all-pad) proved; second moment in closed form (the teeth live in the variance); the size side proved with eps in {0,1,2}; closure at depth K_m <= m J_max proved (finite depth, not finite state)."
- b58. (6497) R4: "the two machines built exactly to q = 23; level 1 exact; the clutch's coupling is entirely in the both-open cell; the window is the clutch's zero-interaction region; placement residue law".
- b59. (6498) "the gate's residual PROVED scan-free by LP duality at m19, m23, m29; the pinned letter F <= a_L + r(a_L) <= F + 3 at 8 of 8 rungs and confirmed out of sample at 31 -> 37 (r(12) = 46, a_L + r = 58 = F exactly); the pair filter and the closer law proved".
- b60. (6499-6500) "the spare-gear lemma proved; every gear is a sole striker at the attaining 2-run of every realised size"; "the pinned letter's lower half REFUTED out of sample at 37 -> 41 (77 against 88); the upper half survives with growing slack; the real-teeth input is the single coordinate n = 6k with teeth at +-1; four exceptionless laws; the CRT row search reaches one machine beyond every scan."
- b61. (6501) "record saturation (every gear a sole striker inside the record gap, 68 of 68); the top of the spectrum is pinned to F_2 not F; the switch to ordinary pieces is sharp at 19 -> 23; ... (slack non-decreasing 10 -> 39); ... m37 top band certified scan-free."
- b62. (6502) "F(37) = 88 and F(41) = 91 exactly from m23's period alone with every gate exact; m41's record is one of 3,052 fourfold fusions among 8.5 trillion gaps; ... budget slack 14, 20, 16, 7, 38 along the extended ladder".
- b63. (6504) "the islands indistinguishable from ordinary corridor columns, 1.006 +- 0.005"; "gear 7 barred at the column-0 offset iff q = +-2 mod 7."
- b64. (6505) "theorem (E) proved (the effective machine at a column is exact); R_min(L) >= 3.25 L for L >= d_0 and = 1 below, 0 exceptions; from q = 1427 the longest run of the prefix is the initial run; the window statement reduces exactly to d_0 <= W ... with all of [q/6, W] provably safe."
- b65. (6506) Top machine laws listed (partner law, forbidden gap 4, parity law F_top = 2m - (m mod 2), tiling characterisation, universal record multiplicity, spectrum as a second difference, conjugacy n -> 6^-1(n+1)).
- b66. (6507-6508) Kernel: "laws L1-L8, L10, L12, L13, L17 (upper bound), L19 kernel-checked in two new libraries, 59 declarations, zero sorries, standard axioms"; round 33, proofs/TopMachineCrt.lean: "exists_crt (Finset CRT), parity_attained and parity_law (F_top = 2m - (m mod 2) as an equality), affine_group / exists_symmetry / sign_count (the symmetry group is exactly (Z/2)^m). Build green at 1392 jobs"; "except L16 (tiling characterisation, written proof), L18 (multiplicity, measured) and the counting laws by CRT."
- b67. (6509) TM2: "The gap census law L22 (exact inclusion-exclusion product, 0 mismatches to the full period), W1 closed (gaps 3 and 5 share a polynomial; 7 is the unique separating gear), L18 derived from the census (L25), the forbidden gap 4 explained ... (L26), the origin as the unique total collision with the clump its shadow (L29), the record of small wheels decided by whether 7 is a gear (L30, exhaustive), F_top depends on m and the gears below F_top + 1 only (L31), ... (L32), no top anchor exists and why (L34-L36), the removal law (L37/L38)."
- b68. (6510-6511) Mex form: "(proved, sharp, 0 mismatches in 1.45 million positions)"; kernel, proofs/TopMachineWalk.lean: "mex_form ..., triple_mex_form and triple_law (the run-of-three record is exactly 3m; attainment needs no size hypothesis), no_start_gap, pair_corr. Green at 1394 jobs, standard axioms, zero sorries; 158 declarations". Also (6510): "the layered walk collapses to hop chains of length at most 2; the walk distribution is the dual of the run spectrum; the spectrum cannot decide the record; XOR bounds the record from below, tight."
- b69. (6512) "the in-use record is the largest gap of the q-smooth-pair list below Q (zone law, proved, exact in value and position)"; "union bounds provably cannot reach the truth"; "above the zone the record is a different, small object (24-419) with no proved bound".
- b70. (6513) TM5: "the mex form's true hypothesis is F_top < q'; the parity threshold is 2m + 1 (even m) / 2m + 3 (odd m); the symmetry group is absolute from 3; ... the bottom's next-opening formula as a self-certified mex over truncated progressions (exact, 890,501 walks). The anchor rescaling law is the fold as a coordinate identity."
- b71. (6514) TM6: "The rule n = smooth times at most one prime above Q holds on all of [1, Q^2] (0 exceptions, 45 machines)"; "alignments always occur with a proved prime-gap floor; the record (183-419 at Q = 10^4, sitting at 1.35-2.63 Q)".
- b72. (6516) Kernel, proofs/MachineStack.lean, docs/proofs/23: "stride containment two tiers down, non-containment one tier down, the exhaust cap ..., open iff twin prime on the window, the smooth and quiet zone laws. Gap stated: CutMono is a prime-density hypothesis, false at q = 2, 3, proved only for the first step (Bertrand)."
- b73. (6517) TM7: "The loaded record rule proved both ways (..., 0 mismatches on 6,659 gear sets), the parity law and its sharp threshold derived as corollaries (one parity bit is the whole + 2), the moment vanishing proved with r(d) = D(d - 1) and the forbidden gap 4 absorbed as the degenerate case, the census law in kernel shape."
- b74. (6518) EX1: "Self-similarity of tier 3 confirmed on full periods (0 exceptions in 18 million residues) ...; CutMono is a theorem from q = 5 (cut_{k+1} > 4 cut_k, dyadic Bertrand; the base step fails at q = 2, 3, 4 exactly); the redundancy lemma in range form needs no primality; the exhaust makes no strike below q#, only home strikes and echoes on the window (57,344 of 57,344), its first non-redundant strike is exactly p_1^2 ...; the regime law F_range = max(F_smooth, F_quiet)."
- b75. (6519-6520) Register: "W1-W85, X1-X8 with prior-art verdicts (14 known, 18 known variant, 38 new, 22 standard tool, 1 refuted: W9 fails once N_1 = 0, W67 is the true form)". Three ordered records at K = 1..5: "real 1, 4, 6, 10, 17; the project's adversary of docs/proofs/20 (free primes, D = 2) 1, 4, 6, 15, 21; free two-class (A072753) 2, 4, 10, 24, 31; the real twin-candidate gap at p_n# equals 6 F(M) for n = 3..9 (12, 30, 42, 66, 108, 150, 204 by direct sieve to 223,092,870)"; "F(M) - 1 <= A072753 with equality at {5, 7} alone".
- b76. (6521) Kernel, proofs/TopMachineRecord.lean: "the loaded record rule is a theorem both ways, necessity with no hypothesis and sufficiency with coprimality alone; ... a gear strikes both ends of the window iff g = L + 1 exactly ...; CutMono unconditional for prime q >= 5 by a halving induction on Bertrand ... Green at 2246 jobs, standard axioms, zero sorries; 269 declarations."
- b77. (6522) Kernel, proofs/TopMachineCensus.lean: "the gap census law W22 is a theorem with gears positive and coprime only; ... the forbidden gap 4 derived from the formula's algebra. Green at 2248 jobs, standard axioms, zero sorries; 310 declarations."
- b78. (6523) TM8: "Non-cancellation proved (every minimum cover has sign (-1)^r; M_{r(d)} = (-1)^r r! C_r with C_r closed-form by d mod 4, the eight multiplicities 8 of 8); the cover polynomial gives the whole universal signature and N_d as a t-th difference formula (0 mismatches, 27 cases); ... the parity-refined capacity bound proved, exact below core density 0.376."
- b79. (6524, 6527) Manifold census, measured: "The quiet-zone record at Q = 10^5 is the same gap at the same place for q = 5, 7, 11, 13 (924 after 187,907, a twin-prime gap in the bottom stratum)"; "family (1, 1) identical across engines (27,411,455; 203,707,420)"; "gap 4 absent in billions; gap 3 = gap 5 approximately whenever 7 is not a gear"; "identical at 14 of 19 values of Q from 20,000 to 200,000 ... W103 (measured, ROOT)."
- b80. (6525) Register: "rows W86-W102 and X9-X24 registered (126 rows in all; the new rows 6 known, 7 known variant, 14 new, 6 standard tool)"; "the loaded record rule W88 is a KNOWN VARIANT ..."; "the difference formula W98 is NEW as an identity".
- b81. (6528) "THE ORDER LAW, the interaction order the budget needs is exactly L(M) + 1 (B_{L+1} <= F + q' at 9 of 9, B_L > F + q' at 7 of 7, 0 exceptions); Phi = B_{L+1} is the monotone functional, the only one of eleven that bounds the next record and is budget-monotone; ... the band check at 29 -> 31 passes with margin 16 by complete enumeration". Status: "item 3 found (measured)".
- b82. (6529) "the padded word capped uniformly over the small alphabet (E1, proved, <= 8, 0 exceptions on 14 rungs; every measured padded word is in that class); the skip half is ROOT (a constant cap is equivalent to F(M + q') <= C q')".
- b83. (6530-6531) Valves: imprint "proved, both lanes"; port "proved"; onset "proved as a bound, exact as measured"; yield "measured; Bateman-Horn". "Turns 1 and 2 carry no fuelled valve but (1, 1), the rest are embers."
- b84. (6532) "the turn ledger is exact (V1, 0 exceptions in 600 turns)"; V2 "BY PROOF"; "Measured: the first two turns never empty for Q > 9 to 10^5 (min P_1 = 25 at Q = 1031); the valve count A(m) exact with its recursion; the pure share tends to the engine's own pair density in m, not to 0."
- b85. (6533) "turn m of Q is the top 1/(m + 1) of the window at sqrt((m + 1) Q), exact via theorem (E)".
- b86. (6534) "gears 5, 7, 11 decide Omega; the sharpened cap equals E3 value for value; records sit at the richest translate at 4 of 7 rungs and the start class is not a formula; E4 proved (the arc floor holds for any separations with arcs >= 2)".
- b87. (6536) "Exact weakening: a twin anywhere in (Q, Q^2] = the engine's window nonempty at some scale in [sqrt(2Q), Q]."

### c. UNEXPLAINED REGULARITIES

- c14. (6402-6405) "two-piece fusion at 2,234 of 2,259"; "per-offset mean depth a fixed function of the offset; landing avoids high-depth offsets".
- c15. (6407-6409, 6413-6416) The candidate object: "0 exceptions above 1487; 17 failures below; slack growing"; then "0 exceptions in 17,748 primes to 200,000 with the minimum open-island count strictly increasing; one class i = 12 mod 35 suffices from 5477; the free island sits inside 0.152 d and its absolute offset never exceeds 2,392." Its "proof obstruction" is stated at 6422-6425.
- c16. (6416-6417, 6419) "Cover number K(d) ... grows while the counting requirement stays bounded"; "growth d/(ln d)^3".
- c17. (6434-6435) "K_real is the mode of the random distribution at every arc".
- c18. (6440-6441) "the length decided in the middle band at a constant strike rate 0.796; flanks coupled by the anchor mod 5 and 35".
- c19. (6453-6454) "the J-run outer law g_1 + g_J <= F_2 for runs with middles >= 6 (3.3 million runs, 0 exceptions)". No mechanism stated on the line (the glue lemma is given for N(v) <= F_2 at 6446-6447).
- c20. (6454-6455, 6458-6459) "the real teeth are atypical in gluability (99.6th percentile)"; "face C's exception shrinks to a factor 2.4 at matched cells".
- c21. (6468-6469) "A(K) exact to K = 12 with the open lemma holding at margin 2.7-3.8 flat".
- c22. (6490) Pole-phase law: "each gear's Fourier coefficient at a is nearly a function of a mod 6".
- c23. (6491) "rest <= q' fails only at 29->31".
- c24. (6498-6500) Pinned letter: "F <= a_L + r(a_L) <= F + 3 at 8 of 8 rungs and confirmed out of sample at 31 -> 37"; "a real-teeth law (family violates the constant), unproved"; lower half refuted at 37 -> 41, "the upper half survives with growing slack".
- c25. (6500) "four exceptionless laws" (not named on the line).
- c26. (6501) "record saturation (every gear a sole striker inside the record gap, 68 of 68)"; "the switch to ordinary pieces is sharp at 19 -> 23". (L4 at 6230 is a proved statement about sole strikers in above-record stretches; the line at 6501 gives no derivation.)
- c27. (6505) "R_min(L) >= 3.25 L for L >= d_0 and = 1 below, 0 exceptions; from q = 1427 the longest run of the prefix is the initial run".
- c28. (6512, 6514) "above the zone the record is a different, small object (24-419) with no proved bound"; "the record (183-419 at Q = 10^4, sitting at 1.35-2.63 Q)".
- c29. (6528) Order law: "B_{L+1} <= F + q' at 9 of 9, B_L > F + q' at 7 of 7, 0 exceptions" - "(measured)"; "L(M) bounded stays OPEN".
- c30. (6532) "the first two turns never empty for Q > 9 to 10^5 (min P_1 = 25 at Q = 1031)"; "the pure share tends to the engine's own pair density in m, not to 0."

### d. OWNER'S WORDS

- d10. (6397) "opened R2.a.i (the path taken apart) at the owner's direction; two provers, breadth of analysis on the walk from q^2." Followed through at 6398-6425: parts proven, then R2.a.i.a, R2.a.i.a.1, R2.a.i.a.1.a; ended "Paused for the owner's direction: the next interaction as posed is circular" (6425).
- d11. (6426) "opened R2.a.i.a.1.b (squares are even) at the owner's suggestion; one prover, the three-vector experiment." Followed through at 6427-6433: "'squares are even' decided - OUTCOME C ... Dead end: the phase vector being a square. The obstruction is transfer, not structure."
- d12. (6436-6438) "Next brick (the owner's bricks-and-mortar reading of R3.h): the two flanks of a record are walks from a top-gear tooth in the machine below; open as R3.h.i." Followed through at 6439-6444: "W5 closed: the flank brick is the pair statement itself."
- d13. (6490) "toolbox pass (option 2 chosen by the owner)". Followed: four tools named with what each "lands on"; "The one object the tools reach that is unexploited: the merge forest (node 4 WEAK, untested). Opened 4.i"; 6491 "node 4 refuted".
- d14. (6493) "owner: the period-scale formulation (R4)." Manager's reading given on the same line. Followed at 6497; ended "Parked under R4 per the owner."
- d15. (6496) "owner: 'not a route is a bold claim'." What happened: "Node 4.i.b corrected to route-shaped; opened the ladder instrument (4.i.b.i) and named the functional search (4.i.b.ii)." The ladder instrument reports at 6502; the monotone functional at 6528.
- d16. (6503) "owner: one more round on location inside the window with the lower machine only; opened R2.e.i (the position-length frontier) and R2.e.ii (structured families); if neither closes, the top machine is next." Followed: 6504 "structured families DEAD by identity"; 6505 "The round did not close it; per the owner, the top machine is next"; 6506 onward the top machine.
- d17. (6510-6511) "the owner's deliverable found. The next open pair after x is x + mex{(-x) mod g, (-x-2) mod g} when every gear exceeds 2m"; "the owner's closed form is a theorem" (Formalist round 34). What happened next: "In use the mex form is exact but its proved bound is vacuous past 10^6" (6510); "open above the zone" (6512).
- d18. (6514) "the owner's g_0^2 is the true lower edge of the zone's record region, Q - sqrt Q is not".
- d19. (6515) "owner's standing order: no clutch until motor, wheels and exhaust are fully understood (objects ledger as the gate); the clutch to be built piecewise as interface objects, each with a proof and ideally a closed form; when stuck, find the shadow of the object the blocker traces and reopen construction of any part; partial interfaces kept, never dismissed." Followed: 6529 "THE GATE OPENS: engine, manifold and exhaust have no open structural item that is not ROOT. Next per the owner's plan: the valves' hybrid first step"; 6530-6531 the valves lanes. Listed as RETIRED at 6160-6161.
- d20. (6518) "the owner's saturation prediction refuted into the regime law F_range = max(F_smooth, F_quiet)."
- d21. (6526) "cleanup of old contexts (owner's request)". Done on the same line.
- d22. (6527) "(manifold_census_large.md addendum, owner's question): the identical record across four engines is a mechanism, not a coincidence". Answered on the line; filed "W103 (measured, ROOT)".
- d23. (6535) "owner: the LADDER is the problem as an analogy: it forces building the proof upward, where unseen rungs could kill the conjecture; the exhaust says the ladder never has to reach beyond the window, and the manifold's back pressure on the valves says the same from below." What happened: "Ladder retired as a proof framing; kept only as the name of the certified record table (rungs = its entries)."
- d24. (6536) "owner: existence suffices (wall 5m) and the position can be in the valve, not the engine's window." What happened: "Opened R4.c.iii, existence in the valve." (Outcome in Stretch 3.)

### e. CLOSINGS

- e34. (6409-6411) "large gears strike them at exactly 2/g so counting through islands gives nothing new". Class (iv).
- e35. (6422-6425) Cover number: "Obstruction named exactly: 2.7^m covers against a 2^K class density, vacuous by 10^24 at d = 1,120"; "Paused for the owner's direction: the next interaction as posed is circular." Class (iv), with the figure quoted.
- e36. (6427-6433) "squares are even": "OUTCOME C ... Dead end: the phase vector being a square." Class (i): "fail the island witness at the same rate (0.9984 +- 0.0033 over 6.3 million vectors each)"; "82 failing locally-square vectors, 0 with a square CRT lift".
- e37. (6434-6436) "W1 dead, W3 answered, W2 is the root in covering language." Class (i) for the separation: "K_real is the mode of the random distribution at every arc".
- e38. (6443-6444) "the inverse-shape bucket bound refuted. W5 closed: the flank brick is the pair statement itself." No instance quoted for the bucket bound; W5 closed by identification with the pair statement.
- e39. (6445-6448) "F + 1 law dead at m29 by 4 at the letter" - class (i). "The F_2 cap cannot close the chain statement (needs F_2 - F <= a, fails at m17, m29)" - class (i).
- e40. (6450-6453) "Both DEAD as routes: the glue covering statement is false where it matters (the glue buys one column, the shadow; the m29 run (18,10,30) resists every construction); separation compatibility is a liability, not a protection (fully compatible members violate the budget at m11, m17)." Class (i).
- e41. (6456-6457) "thin place 6 DEAD; gluability is not separability (counting forbids disjoint flank covers below y = 109)". Class (iv).
- e42. (6460-6461) "thin place 1 dead in its proven form (forced gears saturate at 2q/3; forced is not needed)".
- e43. (6465) "thin place 3's sharp reading is DEAD - the distance from every record and near-record stretch to the nearest all-teeth column ... is random (median equal to the random expectation at m11..m23)". Class (i).
- e44. (6466-6468) "Arc multiset DEAD as a handle and the reading reversed (twins are the cheapest small gears; de-twinning LOWERS the record; which arcs is worth nothing, the count everything; the real machine is an optimal 10-gear blocker)".
- e45. (6469-6470) "Second moment DEAD by proof (a bound below 1 on the failing fraction is the conjecture)." Class (iii). "Every thin place of the wall has now been tested; every one reduces to face A (capacity with a gear count) or face D/E."
- e46. (6473-6475, 6487) Distortion: "localised it proves A(K) < window for K <= 10 and fails from 11"; then "the distortion lane's positive withdrawn (its localised inequality is false)".
- e47. (6477-6478) Half-column map: "dead as a route (coupling constrains strikes, endpoints are openings)".
- e48. (6479-6485) Block moment: "the a priori budget busts at the sixth gear and the fair-share hypothesis is false"; "Round closed; every named lead and child run; the wall's statement stands in its sharpest form"; then "the one-block inequality is trivially valid ... its content is the survivor lower bound itself; the 'factor 3.7' ... is withdrawn."
- e49. (6486) "sum rule DEAD (identities cannot force depletion)".
- e50. (6488) "sub-machine fibres DEAD as a route (the exact budget is monotone in the cut; the admissible cut buys one gear) ... the residual is level of distribution 1/2 at every modulus and class in dimension 2." Class (iii) for the residual. Same line: "the machine's parity bit is a Chowla-type object; recorded, not opened" - class (iii).
- e51. (6489) "the required interaction order grows like K - 3, so no bounded-order law reaches all K."
- e52. (6490) Toolbox pass: "bitwise lands on Liouville of 36k^2 - 1 (Chowla) and the bucket vector; inclusion-exclusion is Brun; the merge recursion as an operator is the renewal ladder". Class (iii).
- e53. (6491) "node 4 refuted". No instance quoted on the line.
- e54. (6494) Availability gate: "useful only when F_2 - F < a_L (fails 17->19, 29->31: the same obstruction as the F_2 cap)". Class (i).
- e55. (6495) "The count side of the spectrum's evolution is now closed-form; the size side's extremes are the chain statement."
- e56. (6497) R4: "placement residue law (dimension 1 vs 2 = the parity barrier named); exactness buys nothing (Brun's main terms alternate at s = 2). Parked under R4 per the owner." Class (iii).
- e57. (6499) Pinned letter: "the glue route dead". No reason on the line; class (v) at this line.
- e58. (6500) "the pinned letter's lower half REFUTED out of sample at 37 -> 41 (77 against 88)". Class (i).
- e59. (6501) "the record as a 2-run is not where the difficulty lives (slack non-decreasing 10 -> 39)".
- e60. (6502) "F(43) needs about 10^8 dictionary rows. The window's leads are now run to their verdicts."
- e61. (6504) "structured families DEAD by identity (a family defined mod the lower machine's period cancels its own saving; every family carries twins at the window's own rate; the islands indistinguishable from ordinary corridor columns, 1.006 +- 0.005)". Class (ii) with a measured figure.
- e62. (6505) "The round did not close it; per the owner, the top machine is next."
- e63. (6512) "so it is linear in the largest gear and no bound in (q', m) exists; ... union bounds provably cannot reach the truth". Class (ii).
- e64. (6514) "no upper bound because the bottom stratum is the twin primes above Q themselves (L65)". Class (iii).
- e65. (6517) "Four items genuinely open on the wheels alone; two are the conjecture in a range coordinate." Class (iii) for the two.
- e66. (6518) "its own record is ROOT; the owner's saturation prediction refuted into the regime law F_range = max(F_smooth, F_quiet)."
- e67. (6519) Register: "1 refuted: W9 fails once N_1 = 0, W67 is the true form".
- e68. (6519-6520) Manager correction of the register's reading that "their Conjecture 6 IS the window statement": class (i), "the real twin-candidate gap at primorials is 6 F(M) (12, 30, 42, 66, 108, 150 by direct scan), strictly below h_2 from p = 11 (42 against 66; 528 against 708 at 37). So Conjecture 6 is the ADVERSARIAL window statement, stronger than ours and implying it."
- e69. (6523) "the core minimisation reduced to two windows of one core wheel, classes provably not decouplable, no polynomial algorithm claimed ... The wheels have no open structural item on paper."
- e70. (6524, 6527) "the manifold's record is a twin gap, the ROOT verdict at scale"; "W103 (measured, ROOT)". Closed by the word ROOT; the instance quoted is the gap "924 after 187,907".
- e71. (6525) "the exhaust's first pass adds no new mathematics (Bertrand iterated, Eratosthenes to the root in range form)". Class (iii).
- e72. (6528-6529) "L(M) bounded stays OPEN (L_pad uncapped)"; "the skip half is ROOT (a constant cap is equivalent to F(M + q') <= C q') ... measured half proved, remaining half the conjecture in disguise." Class (iii).
- e73. (6532) "the wall reappears at it BY PROOF (V2): a counterfactual fuel set obeying every proved valve law has zero pure charge in every turn, so imprint, onset, port, inventory and ember cannot force P_m > 0; the wall at the ledger is face A and nothing else." Class (ii).
- e74. (6533) "every valve object descends to the engine's record at a lower rung ...; adversaries with balance, mirror closure and one tooth per gear still empty the pure charge, so what remains is the real fuel's phase zero at every prime".
- e75. (6534) "ROOT honestly (Omega is a max over translates, every cap linear in F/q'). The dual coordinate is the record's cap restated, sharper by a constant and not in shape."
- e76. (6535) "Ladder retired as a proof framing; kept only as the name of the certified record table".

### f. LOOSE ENDS

- f13. (6404-6405) "First unproven interaction: the length (unbounded-order covering)."
- f14. (6422-6425) The candidate object "with 0 exceptions to 200,000 and its proof obstruction stated in the machine's terms. Paused for the owner's direction: the next interaction as posed is circular."
- f15. (6436) "W2 is the root in covering language."
- f16. (6463-6464, 6468-6469, 6489) "A(K) < (p_{K+1}^2 - 1)/6 is the clean open lemma"; measured to K = 12; proved for K <= 10 (Theorem A, 6487); "no bounded-order law reaches all K" (6489).
- f17. (6488) "the machine's parity bit is a Chowla-type object; recorded, not opened."
- f18. (6490) The pole-phase law is stated once and not taken up again in this stretch.
- f19. (6501) "the tightness sits in 3- and 4-runs of ordinary sizes with a letter middle".
- f20. (6502) "F(43) needs about 10^8 dictionary rows."
- f21. (6508) "except L16 (tiling characterisation, written proof), L18 (multiplicity, measured) and the counting laws by CRT." L18 is derived at 6509 (L25); L16 is not named again in this stretch.
- f22. (6512) "open above the zone"; "above the zone the record is a different, small object (24-419) with no proved bound".
- f23. (6520) "Follow-up flagged: sweep docs/novel/j2-lower-ladder.md and j2-upper-bound.md for any sentence reading the project's F as h_2."
- f24. (6525) "Web-search budget exhausted mid-pass: Hagedorn, Iwaniec, Akbari-Oboudi texts and OEIS not read this round; listed in the register."
- f25. (6526) "the engine's Lean corpus has no total on record".
- f26. (6528) "its theorem implies the budget at every rung and needs a cap on L plus one fusion lemma". The cap is taken at 6529; the "one fusion lemma" is not named again in this stretch.
- f27. (6532) "Shadow: the fuel's pair correlation across the engine-open classes, i.e. the primes' own twin structure."
- f28. (6500) "the upper half survives with growing slack" (pinned letter); not taken further in this stretch.

### g. CONSTRUCTION ARGUMENTS

- g16. (6399-6405) The path from q^2: parts proven (pinning by q mod 30, two progressions per gear with square phase, the quadratic-residue bar, "the top gear inert beyond offset 0, q^2 the unique sole-striker tooth of q in its window"). Stopped at 6404-6405: "First unproven interaction: the length (unbounded-order covering)."
- g17. (6409-6411) "Islands are exact CRT classes; large gears strike them at exactly 2/g so counting through islands gives nothing new; the interaction to prove is stated with q as the sifted variable." Stopped there.
- g18. (6419-6423) Cover number: "growth bought by one phase per gear and the fixed separation, not by the strike budget. Proved: a cover is realised by exactly 2^K classes modulo a product above q^2 (a failure pins q^2 as an integer)." Stopped at 6422-6423: "2.7^m covers against a 2^K class density, vacuous by 10^24 at d = 1,120".
- g19. (6431-6433) "the square condition is implied by the range condition ... The obstruction is transfer, not structure." Stopped there.
- g20. (6439-6444) Flank brick: "junctions are ordinary openings; the flank brick IS F_2(M) ... the window has at most two junctions (the column of q' and the column of q'^2), with the bottom flank equal to d_0 and the top flanks equal to the walk from q'^2; the brick recurses". Stopped at 6443-6444: "the flank brick is the pair statement itself."
- g21. (6446-6451) Glue: "CRT re-phasing under a two-colouring glues the two flanks into an adjacent pair, so F_2 is the natural cap." Stopped at 6448 "needs F_2 - F <= a, fails at m17, m29" and 6450-6451 "the glue buys one column, the shadow; the m29 run (18,10,30) resists every construction".
- g22. (6461-6464) Arc: "a gear beyond its umbrella is a bare domino of size a_g; twin gears share arcs, so the real machine must buy both members of every twin pair". Stopped at 6466-6468: "the reading reversed (twins are the cheapest small gears; de-twinning LOWERS the record ...)".
- g23. (6465) All-teeth column: "the blocked run through an all-teeth column is always exactly 1 (both neighbours open, since 6(k +- 1) = +-1 +- 6 mod g vanishes only if g divides 4 or 8)." Completed in the line; the route it served is closed on the same line ("the record is not anchored at the machine's alignment points").
- g24. (6477-6478) Half-column map: "dead as a route (coupling constrains strikes, endpoints are openings)".
- g25. (6488) Sub-machine fibres: "the exact budget is monotone in the cut; the admissible cut buys one gear". Stopped at "the residual is level of distribution 1/2 at every modulus and class in dimension 2".
- g26. (6488) Parity bit: "the XOR of the gears' masks is the parity of the striker count, and in the window that is the Liouville function of 36k^2 - 1". Stopped at "a Chowla-type object; recorded, not opened."
- g27. (6489) "twin pairs collide earliest; the block-matching bound proves the adversarial lemma by reasoning at K = 4, 5, 6; the required interaction order grows like K - 3, so no bounded-order law reaches all K."
- g28. (6497) "the clutch's coupling is entirely in the both-open cell; the window is the clutch's zero-interaction region". Stopped at "exactness buys nothing (Brun's main terms alternate at s = 2)."
- g29. (6504) "a family defined mod the lower machine's period cancels its own saving; every family carries twins at the window's own rate".
- g30. (6505) "theorem (E) proved (the effective machine at a column is exact) ... the window statement reduces exactly to d_0 <= W, the initial run of the bottom machine's diagonal, with all of [q/6, W] provably safe. Location pinpointed: the bottom." Stopped at "The round did not close it".
- g31. (6506, 6508) Top machine: "a domino machine (partner law)" giving "the parity law F_top = 2m - (m mod 2)"; closed in the kernel at 6508.
- g32. (6510, 6512) Mex form: "The next open pair after x is x + mex{(-x) mod g, (-x-2) mod g} when every gear exceeds 2m". Stopped at 6510 "its proved bound is vacuous past 10^6" and 6512 "it is linear in the largest gear and no bound in (q', m) exists".
- g33. (6514) Quiet zone: "The rule n = smooth times at most one prime above Q holds on all of [1, Q^2]". Stopped at "no upper bound because the bottom stratum is the twin primes above Q themselves (L65)."
- g34. (6516, 6518) Exhaust: "the exhaust cap (home strike or echo on (C, C^2], primality of the exhaust gear not needed)"; "the exhaust makes no strike below q#, only home strikes and echoes on the window (57,344 of 57,344), its first non-redundant strike is exactly p_1^2". Stopped at 6518: "its own record is ROOT".
- g35. (6527) Identical record across engines: "in the bottom stratum only primes and q-smooth numbers are open, and the record twin gap contains no smooth number with a prime neighbour ... every exception is a smooth number with a prime neighbour splitting the twin gap." Stopped at "W103 (measured, ROOT)".
- g36. (6529) Padded word: "the mechanism is the pullback machine's cover of the multipliers, gear 7 the capper." Stopped at "the skip half is ROOT (a constant cap is equivalent to F(M + q') <= C q')".
- g37. (6530) Valves: "the column coordinate is not a definition but the first valve (gears 2 and 3 fold); the manifold's metric laws (dominoes, chains, gap 4, parity record) never reach the valves' domain; every tier strikes its own twins as home strikes so the valves never see a smooth-zone twin."
- g38. (6531-6532) Pure charge: "The pure charge is the valve with no air: no onset, in every turn, the same count for every engine." Stopped at 6532 (V2): "a counterfactual fuel set obeying every proved valve law has zero pure charge in every turn, so imprint, onset, port, inventory and ember cannot force P_m > 0".
- g39. (6533, 6535) Descent: "turn m of Q is the top 1/(m + 1) of the window at sqrt((m + 1) Q), exact via theorem (E)"; "the object at scale Q is the object at scale sqrt(Q); not an ascent but a self-similar map". Stopped at 6533: "adversaries with balance, mirror closure and one tooth per gear still empty the pure charge, so what remains is the real fuel's phase zero at every prime".
- g40. (6534) Omega: "gears 5, 7, 11 decide Omega". Stopped at "ROOT honestly (Omega is a max over translates, every cap linear in F/q')."

## Stretch 3: lines 6537-6631 (log 2026-09-07 to 2026-09-13)

(Stretches 3 onward were written by a second reader after the first was cut off; the running indices continue.)

### a. OBJECTS

- a69. Frontier constant (6538): "a frontier constant c certifies the turns m < c"; "the frontier's constants 4.625 and 3.25 are the twin gaps 661 -> 809 and 73 -> 101".
- a70. Prefix frontier and the straddling condition (6539): "the frontier for all rungs reduces (E8) to the straddling condition, a bound on the twin gap across each prime square"; "The frontier's constants are eleven twin gaps on a staircase; 4.625 from rung 23, never undercut."
- a71. Home column and square column of a new gear (6540): "the exact exception set new_iff: the home column d_0(M) iff (q', q'+2) is twin, the square column iff q'^2 - 2 is prime"; "the new home column IS d_0(M)".
- a72. The manifold's opening, slot-holding opening (6542): "The manifold's longest opening ... holds at most ceil(L/6) slots"; "a slot-holding opening below Q^2 is a twin".
- a73. Phase zero as saturation, the slice profile, the Liouville-signed charge census (6543): "phase zero is exactly saturation (the open set closed under divisors and multiplication by air ...)"; "The slice profile is new: poor at the bottom (onset), rich in the middle (Buchstab), flat at the top".
- a74. The stack by squares (6544-6545): "stack machines by squares (machine 2 = primes q' to q'^2 run to q#, machine 3 from the next prime to its square, ...)"; "Vocabulary: machine 1 (the engine), machine 2 (formerly the manifold's first block), machine k; square part; band."
- a75. Base link (6546): "the base link is [3, 9) with twin gears (3, 5), (5, 7); the step is exact by S7".
- a76. Long arc and blind classes (6548-6549): "Above every prime square ... the first twin lies below the top gear's long arc"; "(offset < (2q + 1)/3 columns, i.e. within about 4q of q^2)"; "the witness's four classes mod 35 are exactly the offsets gears 5 and 7 can never strike relative to a square".
- a77. Chain, link, cut, section, composite record (6551, 6554): "chain from base 3 to 260,467,321"; "inside each section the composite record of the machines below (the longest twin-free run)"; "the record inside a section is its largest twin gap".
- a78. Core, tail, the core's leftover K_L (6555-6557): "the tail gears strike those leftovers exactly once each"; "A twin gap is a below-average core leftover plus an exact finish by the tail"; "min K_L = 0 iff the core's own run R(6L + 1) >= L (S12, exact, L_0 = 278)".
- a79. Leftover types (6558): "the core's leftover slots have members that are primes or products of exactly two primes above 6L + 1"; types "PP", "P+C", "C+C".
- a80. Leftover at depth u, Omega-census (6562): "the general object is the Omega-census of core-free members at depth u, P against P1P2 being one link's slice".
- a81. One window function under three names (6563): "(the core leftover K_L, W101's two windows, the pullback's Omega), the record its min and Omega its max with no bound between".
- a82. Section record as an extreme value, S18 (6564): "record = c ln^2(cut)/(2 C_2) ln T with median c = 0.983 flat to 1% over three decades"; E10 "L_s = L_top + L_1 - 1".
- a83. Covering-problem instrument for D_k (6566): "D_k membership decided by a covering problem per window, no scan, no dictionary, gated on three exact checks".
- a84. Closed form for the nth prime (6569): "p_n = c_k + W_k(n - N_k), the certified walk of the section's machine indexed by the machine's count"; "the stretch count pi(x + 6L) - pi(x) = Omega_core - S_tail in two finite sums under x + 6L < (6L + 1)^3".
- a85. Phi, R, maximal words (6570): "Phi = B_{L+1} = max(F(M + q'), R) PROVED with R = max over maximal words of P + |m| + S (Theorem A)".
- a86. Step 8 and the finer statement (6573, 6577): "step 8 (a twin between every cut and its square)"; "the finer statement (a twin between consecutive prime squares), not step 8 of the skeleton, whose sections run from p_k^2 to nextprime(p_k^2)^2 (a number to about its square)".
- a87. First-realisation column (6573): "the first column at which {5..p} realises a run of the section's length".
- a88. L_1(p) and l_p (6575): "step 8 at the cut p <=> L_1(p) < l_p exactly (the run through the square column shorter than the section)".
- a89. Covering set K_p (6576): "step 8 at the cut p reads: the residue vector of p modulo the gears is not in the covering set K_p".
- a90. Two-tooth family (6575, 6581): "two-tooth engines with the same gears"; "the two-tooth family FamilyBlocked with the real teeth as its special case".
- a91. Parity twin O^- (6582): "O^- (open columns with Liouville product -1) is empty below (q'^2 - 1)/6 and sieve-indistinguishable from the open set".
- a92. Dilation form (6583-6584): "the struck set on the fold's survivors S is the union of the dilates g.S, the gears the survivors themselves"; "the struck set is the disjoint union of the dilates g.R_g".
- a93. Third counter-machine (6584): "the monoid generated by 5 and the primes = 1 mod 6".
- a94. Two-class monoids and the thinned primes (6585, 6587): "thinned two-class monoids"; "thinning the primes by exactly the twin lowers".
- a95. FIELDS (6586): "field 1 the primes / home strikes; the square field; field j the products of exactly j primes"; "field j = the union of the dilates p . field_{j-1}"; "the mirror law of a dilate about the multiples of 6g".
- a96. D3, the composites' location rule (6590): "n = g . m = g^2 + g (m - g), g the least prime factor, m open below g; each gear's new strikes start at its square".
- a97. Fields programme A-F, joint field-index table, the (1, 1) cell (6594-6595): "step 8 is its (1, 1) cell being non-empty (F5)".
- a98. Gear field (6597): "the gear fields (least-factor partition) ... periodic with period the product of the gears to g, 2 prod (h - 1) hits per period, mirror about 0, gap spectrum the lower survivors' gaps scaled by g / 6".
- a99. Smooth field C_g and its layer L_g (6598): "the smooth field C_g (composites with all factors <= g) and its layer L_g (largest factor g)".
- a100. The fourth field kind (6600): "a gear's multiples split exactly into itself-and-higher (new strikes), itself-and-lower (the smooth layer) and mixed (echoes), with the pure powers in both".
- a101. Squared residue vector, the hand-up in phase form (6602): "the new range's twins are the lower wheel's openings at the squared residue vector of the newest gear".
- a102. Failing set of phases (6603): "a vector fails iff it is the phase just before a struck run of the wheel of length >= L".
- a103. Top gears' comb (6604): "gear g - t strikes above the square at e = s (g - t) - t^2 for the s with g + t + s in S".
- a104. Blind set to all gears <= c (6605).
- a105. Caustic / band parabola (6608): "for every gear h above sqrt(g), with g = q h + r, the first strike above g^2 is at e = s h - r^2 (least valid s)"; "within a band q the offsets are a downward parabola in h with apex at the harmonic g/(3q)".
- a106. Exclusion budget and the bands (6609): "The bands' kills are the products h x m of a prime h near g/q and a survivor m near q g".
- a107. Offset progressions from the square (6611): "gear h: c0_h + j h and c2_h + j h with the phases (-g^2) 6^-1 and (2 - g^2) 6^-1 mod h".
- a108. The owner's construction as a view (6612): "fields as grids of gear rows against the natural numbers, one row per gear taking part in the strike; the fields: multiples of each gear, squares, products of j gears up to the last count with a kill, and per gear the composites of itself with higher gears, with only higher gears, with lower gears, with only lower gears".
- a109. Layer and toll (6613-6614): "a layer is window(g') minus window(g)"; "the new row's toll on the old-open columns is located (g m, m a survivor of a stretch of length (g'^2 - g^2)/g)".
- a110. Order ceiling (6616): "j_max(window) = floor(2 log_5 q)"; "cycle ceiling floor(log_5 q#) about 0.62 q".
- a111. The standing frame, the owner's boxing (6617): "the window statement alone (a twin in (q, q^2] for every prime q) proves step 8 and infinitude; no layers, cycles or lookahead".
- a112. Anchors and the walk network (6618-6619): "square anchors", "blind classes", "caustic anchors"; rule names "keep", "carry1", "free".
- a113. The locator (6620, 6623): "the column at a fixed offset i after every square"; "g = first prime above sqrt q, i = smallest offset the strike law allows against the gears below g".
- a114. True mirror walk, alternating sum A, landing family (6624-6625): "from home, one flip about k M lands on (2kM - 1, 2kM + 1), open to S by the mirror"; "the end of any walk is a reflection about or a slide by the alternating sum A of the real axes".
- a115. The m-line and R(q) (6626): "on the m-line the landing family is (12m - 1, 12m + 1) with teeth -+12^-1 per gear, termination = an unpainted m in (q/12, q^2/12)".
- a116. L(q), the zone start and its paint (6630-6631): "a painted run anchored at the zone start, L(q), the twin gap above q in m-line columns"; "row h painted at d = -q mod h".

### b. EXACT LAWS

- b88. (6537) Kernel, proofs/ArcFloor.lean, 66 declarations: "E4 the arc floor in the kernel for any separations with arcs >= 2 (collision_eq_zero_of_arcs ...; collision_two_of_arc_one)"; "file 21's claim that any proof must use 3a = g -+ 1 is refuted in the kernel"; "File 21's Theorem 1 (collision_add ...) and E5 (coincidence_add, the min form) proved". "green at 1231 jobs; audit: standard axioms; zero sorries."
- b89. (6538) "V8 proved that a frontier constant c certifies the turns m < c, giving turn 1 for every Q in [30, 1859] from the certified ladder and turns 1-4 to 8 x 10^7 from the measured prefix floor; V9 exact". V8 corrected at 6539: "a hidden hypothesis and, above Q = 148, the certification is the share form."
- b90. (6539) "theorem (E) at one step proved with its exact two-column exception set (E6); the prefix frontier inherited exactly up the ladder (E7, 0 exceptions in 8,152 cells) ... while on the full period the sentence is false (8 of 11 steps, order-2-4 merges)".
- b91. (6540) Kernel, proofs/OneStepE.lean, 32 declarations: "blocked_succ_iff"; "new_iff"; "home_isLeast_open"; "maxRun_succ"; "E_needs_prefix"; "blocked_iff_sqrt". "green at 740 jobs; audit standard axioms; zero sorries."
- b92. (6542) AL1, measured: "The manifold's longest opening is present below Q^2 (6 of 7 runs) ... holds at most ceil(L/6) slots, and is slot-free in 62% of cases at (5, 10^4); alignment of openings with the engine's slots is exactly uniform and phase-blind over full periods and 0.78-1.0 of uniform on the quiet zone"; "twins sit in openings of length 1 in 92-95% of cases; slot-holding long openings need turn >= 12 or an ember (V22, exact)."
- b93. (6543) PZ1: saturation "proved, 0 violations in 107,750,211 tests"; "Law table: 13 phase-free by the translation lemma, 10 phase-zero, 3 beyond multiplicativity and all three are saturation"; "The Liouville-signed charge census is 0.1% against a pure share of 8.2%".
- b94. (6545) SQ1: "The band structure holds with 0 exceptions (half-open square parts; every prime's square is a twin slot, S1); the count of machines is 1 + floor(log2(theta(q)/ln q')); no gear >= 7 closes a cycle alone and every closed cycle uses >= 3 gears (S3); on a band a machine's open numbers are exactly the smooth numbers and smooth-times-one-prime (S4) ...; every square-built machine has Mertens product 1/2 (S5) ...; the gears of machine k + 1 are the primes of band k and the twins of band k are its double-home slots (S7, exact); the joint-open ratio is P(prime | rough)/P(open) (S6)."
- b95. (6548-6549) First-twin scan: "Above every prime square to 10^4 the first twin lies below the top gear's long arc (0 exceptions in 1,226)"; "a gear strikes offset i relative to q^2 iff -6i or 2 - 6i is a nonzero square mod g"; "FIRST-TWIN SCAN TO q = 200,000 (17,981 primes) ... 0 exceptions; median offset 0.09% of the arc, 90% 0.5%, 99% 3.7%, worst 77% at q = 53"; "The blind-class formula (1 + the number of pairs of nonzero squares differing by 2) verified against brute force at 76 primes to 400, 0 mismatches."
- b96. (6550) Census, q to 20,000: "Twins below the arc above squares 322,186 against 321,052 above control starts of the same size (ratio 1.0035)"; "per-class counts above squares are exactly the availability fractions its residues allow (21,500 in the four 5/7-blind classes, always available; 14,400, 10,800, 7,100, 3,500 for classes available to 2/3, 1/2, 1/3, 1/6 of the q)"; "Empty arcs: 0 above squares, 4 above controls (small q; noted, not a claim)."
- b97. (6551-6553) "every computed link of every chain holds twins with the first twin at most 160 numbers above the cut"; scan to 10^6 "(78,495 primes) ... 0 exceptions; median offset 0.02% of the arc, worst 77% at q = 53"; scan to 10^7 "(664,576 primes) has 0 exceptions with the worst case unchanged at q = 53"; "the blind-class preference fades toward uniform (30.0%, 28.9%, 28.1% against 26.7%)".
- b98. (6554) "the composite record of the machines below ... is 4, 46, 579 slots along the base-3 chain against sections of 19, 2,668, 43,408,532 slots (ratio 0.21 to 1.3 x 10^-5)". Measured.
- b99. (6555-6556) Record cover, measured and corrected: "The small gears cover their ordinary share (5 covers 2/5 of the run, 7 covers 2/7)"; the "31% leftover" reading withdrawn; "the core's leftover is typically 20 (max 56) and 12 at the record (base 3, section 4); the tail's strikes typically 199 and 181 at the record; supply exceeds demand in 100% of windows yet exactly one window is twin-free."
- b100. (6557) BC4: "z about -4.5 for real phases, random phases and integer sets alike"; "the real minimum is 3 against a free-phase 0 on the base-3 section"; "min K_L = 0 iff the core's own run R(6L + 1) >= L (S12, exact, L_0 = 278)"; "A pairwise-coprime replacement core cannot exist (S11, proved)."
- b101. (6558) Leftover types, measured: "the record stretch (base 3) has 0 PP, 9 P+C, 3 C+C against 13.9 / 5.6 / 0.7 on random stretches".
- b102. (6560) Spot checks: "base 7 section 3: the prime share among core-free members is 0.80 in every depth bin; tail strikes on core-free numbers mean 6.4, 8 at the record; the identity 'tail strikes on core-free = the core-free complement' holds".
- b103. (6561) Kernel, proofs/CoreLeftover.lean, "green at 1036 jobs, standard axioms, zero sorries": "S11 rigidity ..., the two-prime lemma (B-rough below B^3 is a prime or a two-prime product), the depth lemma in slot and column forms, S12 the crossing ..., and the section identity (leftover = twin count below the square)."
- b104. (6562) "identity verified at 44.7 million starts"; "the depth law S15 proved (kernel), S16 proved forward".
- b105. (6563) Review: "twelve verdict mismatches"; "F(59) stated as 161 <= F(59) <= 178 pending a certificate"; "the step at link k is the window statement at rung p_{k+1} up to the home column, and E8's straddling run is the twin-free run across the cut"; "the certified ladder proves the step at exactly three links (base 3, 5, 7, link 1)".
- b106. (6564) E11, measured to 10^7: "THE FRONTIER FLOOR 4.625 CARRIES TO EVERY PRIME CUT TO 10^7 (664,576 cuts; E11): E8's proviso bites at exactly 24 cuts, the last p = 487 ...; minimum ratio over the claimed cuts (p >= 23) 6.7273 at p = 31; max tau = 0.083333 at p = 31"; "max fraction 0.7714 at p = 53"; "d_0 = p/6 (median ratio 1.0000) against L_s ~ ln^2(p^2), max L_s/d_0 above p = 487 is 0.826". Part II: "3,397 sections to 10^9, none twin-free, largest record/length 0.6667 at q = 29 ([841, 961))"; "the saturated counter-machine is separable from the real set by its own class census (161 sd)".
- b107. (6565) DU1: "twin-free runs sit on the independent count at 2 <= u < 3 (+0.55 sd over 184,398 runs) and at u >= 3 (+0.61 sd over 409,251)"; "Omega thresholds exact at nextprime(t')^j (S17, proved)."
- b108. (6566) Order law out of sample: "B_3 = 98 <= 129, B_2 = 161 > 129, k* = 3 = L + 1; 10 of 10 steps, 0 exceptions; the binding word (21, 14, 41, 22) is the deepest fusion".
- b109. (6569) "exact at 15 of 15 checks (n to 58175, four sections)"; "exact at 12 of 12 (Meissel's formula read on the machine, KNOWN VARIANT)".
- b110. (6570-6571) "Phi = B_{L+1} = max(F(M + q'), R) PROVED ... (Theorem A); the fusion lemma is equivalent to the budget AND R <= F + q' (Theorem C)"; "the remainder holds 10 of 10 but fails on 8.6% / 18.3% of budget-holding tooth-family machines"; "P(43, 43) = 5 in m41, so R = 118 and Phi = B_3(m41; 43) = 118 <= 134 ... 11 of 11 steps".
- b111. (6572) "N(v) <= F_2 holds at m37 (87 <= 90, eight machines, 0 exceptions) and the J-run outer law at J = 3, 4 (J = 5 undecided between 90 and 105, solver wall)"; "D_3(m37) built complete (30,325 rows, loss 0)"; W32 "on the phase-zero prefix at N >= 10^5 it is within one unit at 12 of 13, so W32 is a large-N law (register rider)".
- b112. (6573) "at 7 of 11 cuts from 13 to 53 the machine {5..p} has a fully struck run longer than the whole section (e.g. p = 41: section 28 slots, F = 91; p = 53: 112 against 145) and realises it elsewhere in its period, never inside the section (inside, the longest gap is 28 at p = 53)". Stated at 6577 to be about the finer statement.
- b113. (6574) "B_3(m43; 47) = 153 > 150, exact and certified by explicit columns"; "the budget itself holds (118 <= 150)"; "47 -> 53 holds with B_5 = F(53) = 145"; "the budget (12 of 12) and the flank identity survive as FACT".
- b114. (6575) "step 8 at the cut p <=> L_1(p) < l_p exactly"; "two-tooth engines with the same gears strike the whole section at p = 17, 29 and every cut 37..53"; "New record positions m37 (0.0734 of the period) and m41 (0.0124)."
- b115. (6576) "gear g strikes offset i from the square iff p^2 = -6i or 2 - 6i mod g".
- b116. (6577) "F(q) < q^2/6 suffices, the certified records sit at 0.28-0.39 of the square and fall with q, three links proved, none beyond 59".
- b117. (6581) Kernel, proofs/SquareColumn.lean, 40 declarations, "built 1096 jobs ... propext / Classical.choice / Quot.sound only, 0 sorries": "S0 the record route (section_twin_of_unstruck, section_twin_of_record, section_twin_of_record_W ...); S1 square_column; S2 offset_strike / offset_strike_modEq / blind_class / strikesZ_iff_root ...; S3 section_open_iff_twin; S4 L_lt_iff, twin_in_section_iff_L_lt (8 <=> L_a < l); S5 the two-tooth family FamilyBlocked".
- b118. (6582) "0 of 1,326 cells above 3 sd"; "the real teeth add only the one-third separation (factor 1.3-1.8, never an exponent)"; "(x/L >= 384,679)"; "Any C < 1/6 implies twin primes".
- b119. (6584) "the owner's nesting is TRUE and exact (the struck set is the disjoint union of the dilates g.R_g, 0 mismatches over 198,798 members)"; the monoid counter-machine "fails step 8 at [25, 961)"; "smallest instance where the real teeth (not free classes) hold a section: p = 17 finer section, columns 49..59; at p = 29 a single tooth change kills."
- b120. (6587) "every two-class monoid is transparent (8 holds on it iff it keeps a twin lower, proved, 0 mismatches over 7,309 sections)".
- b121. (6588) "every field is the primes dilated; no field periodic; the class rule; the mirror law about 6 g m with the twin as radius 1; the deep fields confined to the small gears below p'^2; the square field empty in every finer section and equal to the construction's cuts"; "(2 -> 46.8 -> 110,944 pairs per axis)"; "the mirror about 6 g m preserves divisibility by every prime of 6 g m (12 of 12 cells, two ways)".
- b122. (6592) Location rules, measured: "nine candidate location rules ... tested on 165 finer sections to 10^6: every one fails at a section with p <= 13; success fractions 0.6% to 10% = the twin density, i.e. chance; the first-twin offset is blind to the small gears in 1 of 165 sections."
- b123. (6593) Kernel, proofs/Fields.lean, "1097 jobs, 54 declarations, axioms propext / Classical.choice / Quot.sound only, 0 sorries": "field 1 = the primes >= 5 and the prime field never kills"; "square_column_unique, square_column_eq_W"; "squares_cannot_cover, squares_cannot_cover_W"; "class_rule, class_rule_field"; "mirror_law_*, mirror_dilate"; "field_dilate, field_succ_eq_union, field_inter_five"; "overlay_iff_composite, twin_iff_not_hits_overlay, blocked_iff_hits_overlay".
- b124. (6595) Joint table, measured: "the twin cell sits at 0.86, 0.86, 0.99, 0.92, 0.93 of independence, scattering about the Hardy-Littlewood factor with the fold's primes removed, prod_{p >= 5}(1 - 1/(p-1)^2) = 0.8802 (KNOWN)".
- b125. (6596) Kernel, proofs/FieldsB.lean, "1098 jobs ... standard axioms, 0 sorries": "D3 field_empty_below and five_pow_mem_field; D4 field_least_factor_le, field_confined ...; D5 field_index_le; B5 squareField_empty_between, squareField_cuts; E6 overlay_periodic ..., field_not_periodic."
- b126. (6597) Gear field in isolation, "exact"; Kernel, proofs/FieldsC.lean "1291 jobs ... standard axioms, 0 sorries": "the gear field defined, its square first, the least-factor partition, disjointness, periodicity, the mirror, the count per period by the totient, gap scaling. Programme part G-alone PROVED." Square field: "26 members on [121, 16129), all right members".
- b127. (6598) Smooth field: "4 to 365 members, the layer 4 to 55"; "C_g is the exponent lattice of {5..g} under exponentiation (closed under multiplication, class by D2, count a polynomial in log x of degree pi(g) - 2, KNOWN)".
- b128. (6599) Closed forms: "the square field CLOSED (columns (p^2 - 1)/6; none between consecutive squares); the gear field of g CLOSED as the wheel {5..g-1} scaled by g ...; the smooth field and its layer CLOSED ...; the factor-count fields CLOSED RELATIVE TO the primes ... and not in n".
- b129. (6600) "'strictly higher' is g times the survivors of the wheel {5..g}, closed (period g x prod of primes in [5, g], 2 prod (h - 1) per period, verified at g = 7, 11)".
- b130. (6601) Machine map, machines 5..23: "every kill is by the gear field of a gear of the machine; the square field kills one column per gear; field 2 carries nearly every kill, field 3 enters at 125, field 4 at 625".
- b131. (6602) Unwind: "every kill in a new range (g^2, g'^2) is a lower element carried up by one gear (below h^3 a lower prime), the newest gear enters at g g' (offset g (g' - g)/6), every gear's strikes sit at offsets fixed by g^2 mod h".
- b132. (6603) "when L exceeds the wheel's record no vector fails (g = 7, 11, 13, 19; the record route); when L is below the record (g = 17: 12 < 18) the failing set is 370 of 85,085 phases, 14 square origins, 3 with roots coprime to every gear"; "random squared and free vectors leave a blind offset at 99.3-100% and the real vector's blind count sits inside the random spread at 27 of 27 steps".
- b133. (6604) "(M1) the blind classes of the small gears ... carry the twins 2.4-3.6 x above their share over 424 steps and 53,867 twins, the first twin blind to 5, 7 in 37% of steps against 11% by share"; "(M2) the top gears' comb, exact ... (28 of 28 pairs), sparse"; "(M3) ... (means 3.7-5.4 across d = 2..28, no trend)".
- b134. (6605) "the blind set to all gears <= c thins geometrically (11.5% of offsets at c = 7, 1.0% at 13, 0.01% at 23, empty from 37) while the twin enrichment grows slowly (2.3 x, 3.8 x, 5.2 x); a twin blind to every gear <= 7 exists in 230 of 233 ranges, <= 13 in 191, <= 23 in 4; the first twin is never blind past 19."
- b135. (6606) Two batteries, 544 ranges: "autocorrelation -0.02"; "the constant 7.89 = 6 x 2 C_2 = 7.92 (Hardy-Littlewood exactly), least-factor strike rates exactly the independent products (0.8, 0.686, 0.623, ...), the first twin below the new gear's first strike in 542 of 544, a twin's neighbours killed by gear 5 at 67.5% (the teeth at +-1, W4, known)".
- b136. (6607) "pairs with gear 5 enriched 1.30-1.35 over the product of marginals, with 7 about 1.10, large pairs depleted to 0.91, the diagonal empty by the fold".
- b137. (6608) "NEW exact law of the square origin: ... verified 61,772 of 61,772 at g in [300, 2500]"; "the pile-up at the apex is measured (18% of a band's s = 2 first strikes in the last tenth); no twin desert below the apexes (ratios 1.09, 1.02, 1.00)".
- b138. (6609) Exclusion budget over 661k offsets: "the small wheel 5..13 removes 70.3%, the middle gears 17..sqrt g 11.2% (37.7% of the rest), the BANDS above sqrt g 14.5% = 78.4% of what remained, the newest gear 0.03%; the survivors of the three are twins 99.7% of the time."
- b139. (6610) Band kills (492,766): "uniform across the range (10% per tenth), shares by band fall like 1/q (16% at q = 1, 58% at q >= 6), cofactors prime 89% and centred in their strips"; "(33% against 42%)".
- b140. (6611) "the offsets in no progression are exactly the twins, at g = 101 (12, 17, 22, 38, 43, 50, 55) and at every range from g = 17 to 1499, 233 ranges, 0 disagreements."
- b141. (6613-6614) Layers: toll "zero in 118 of 166 layers"; "Row g's own strikes in its layer are g times the next primes up to g'^2/g (closed form)"; "first twin after g^2 within 3.05 g (ordinary, ln^2 g growth), last twin within 938 of g'^2".
- b142. (6615) Window fields: "in cycle 1 the window is closed by the machine alone ...; from cycle 2 the only change is the machine's openings being eaten by higher:g fields of the gears above q, one field per opening, first eater always q'; periodic = higher:g (g <= q) and the machine's rows ...; mirror exact for the machine's fields only; window twins at the mirror 2/2, 3/4, 2/7 ... 1/30."
- b143. (6616) "j_max(window) = floor(2 log_5 q), exact at 18 machines"; "orders 2 and 3 hold 90-99% of the kills".
- b144. (6617) "a mirror or translation keeps a gear's openness iff the gear divides the axis product". Status "by proof".
- b145. (6618-6619) "kill side exact (killer onto its own pair); square anchors certify every twin for every gear (residue rule with witnesses); blind classes carry 5 and 7 together; caustic anchors carry dozens of gears per column and halve the walk"; network: "keep impossible beyond 7, carry1 productive, free wasteful, caustic anchors cheapest".
- b146. (6620) "offset 2 open to 5 always, to 7 unless g = +-2 mod 7"; "every machine 11..20000 has a located twin at offset 2 (and 10, 17) after the square of a gear between sqrt q and q; hit gears chain under squaring."
- b147. (6622) "first gear g above sqrt q avoiding its teeth at offset 10, one flip onto (g^2 + 58, g^2 + 60), 2253 of 2258 machines to 20000, the 5 misses at q <= 23 with g = 5 self-striking. Mechanism exact: h strikes iff h divides r^2 + 6i - 2 or r^2 + 6i with r = g mod h".
- b148. (6623) "2258 of 2258 machines to 20000, offset at most 27 columns. Exact lemma: every column in (g^2, g g') missed by the gears below g and by g is a twin (8194 columns to 1500, 0 exceptions)".
- b149. (6624-6625) "S = {2,3}: every machine 11..20000, landing just above q"; "composition law exact"; "from home every walk lands on (2A - 1, 2A + 1); two-step rule lands on a twin at every machine to 5000."
- b150. (6626) "the mirrors can carry only the gears whose primorial stays below q^2/2 (7 gears by q = 3000 against hundreds)"; "records R(q) = 4 .. 278 against windows 9 .. 750250 to q = 3001, share falling to 0.0004".
- b151. (6628) Kernel, proofs/MirrorWalk.lean, round 45, "built green, 0 sorries, standard axioms only": "the axis rule (flip_carries), the composition law (walk_eq), what a walk carries (openTo_walk_iff), the landing family from home, the landing lemma on the m-line (landing_twin, via SquareColumn.section_twin_of_unstruck) and termination from the m-line record (walk_lands_of_record)."
- b152. (6630-6631) "L(q), the twin gap above q in m-line columns, mean 8.7 and max 55 to 20000 against zones of millions"; "only gears up to (q + d)/5 reach offset d; the run at the zone start is painted by the machine of size sqrt(2q) as smallest factors (machines 29..20000, run at most 0.36 q, smallest gears at most 0.78 sqrt(2q))".

### c. UNEXPLAINED REGULARITIES

- c31. (6548-6549, 6552-6553, 6564) The first twin above every prime square lies below the long arc: 0 exceptions in 1,226, then 17,981, 78,495 and 664,576 primes; "worst 77% at q = 53 (unchanged since 10^4)". What the record says of it: "the arc bound is a count with a margin growing like q / ln^2 q, ROOT as a mechanism" (6553).
- c32. (6539, 6564) The frontier floor: "4.625 from rung 23, never undercut"; "E8's proviso bites at exactly 24 cuts, the last p = 487". Reason given at 6564: "why it stops biting: d_0 = p/6 (median ratio 1.0000) against L_s ~ ln^2(p^2)".
- c33. (6551) "every computed link of every chain holds twins with the first twin at most 160 numbers above the cut".
- c34. (6556) "supply exceeds demand in 100% of windows yet exactly one window is twin-free."
- c35. (6557) "the real minimum is 3 against a free-phase 0 on the base-3 section; the record stretch is not the minimum (12, the 2nd percentile) but the one the tail finishes".
- c36. (6558) "the record stretch (base 3) has 0 PP, 9 P+C, 3 C+C against 13.9 / 5.6 / 0.7 on random stretches".
- c37. (6564) "3,397 sections to 10^9, none twin-free, largest record/length 0.6667 at q = 29".
- c38. (6565-6566) "one deviation recorded (base 3, L' = 400, gap band [400, 450): 66 against 38.6, z +4.3, surviving two re-measurements, localised to one band, not explained)"; "a single-band excess with no positional or length structure; filed as an unexplained fluctuation, not a claim". Closed at 6568 (see e).
- c39. (6570) "the remainder holds 10 of 10 but fails on 8.6% / 18.3% of budget-holding tooth-family machines, so it is a real-teeth fact with no mechanism".
- c40. (6573) "realises it elsewhere in its period, never inside the section (inside, the longest gap is 28 at p = 53)".
- c41. (6574) "the budget (12 of 12) ... survive as FACT."
- c42. (6603) "the real origin 17^2 is not among them" (the failing set of 370 of 85,085 phases); "Nothing structural excludes a prime's square from the failing set".
- c43. (6604) "the blind classes of the small gears ... carry the twins 2.4-3.6 x above their share over 424 steps and 53,867 twins".
- c44. (6606) "the first twin below the new gear's first strike in 542 of 544".
- c45. (6609) "the survivors of the three are twins 99.7% of the time."
- c46. (6619) "the located places are the (g^2 + 10, g^2 + 12) columns when twins (g = 13, 97, 379)".
- c47. (6620) "every machine 11..20000 has a located twin at offset 2 (and 10, 17) after the square of a gear between sqrt q and q; hit gears chain under squaring."
- c48. (6622-6623) "2253 of 2258 machines to 20000, the 5 misses at q <= 23"; "2258 of 2258 machines to 20000, offset at most 27 columns"; "the rule never left that zone."
- c49. (6624-6625) "S = {2,3}: every machine 11..20000, landing just above q"; "two-step rule lands on a twin at every machine to 5000."
- c50. (6626, 6630-6631) "records R(q) = 4 .. 278 against windows 9 .. 750250 to q = 3001"; "mean 8.7 and max 55 to 20000 against zones of millions"; "run at most 0.36 q, smallest gears at most 0.78 sqrt(2q)".

### d. OWNER'S WORDS

- d25. (6541) "owner: the record's 'window' and the descent to rungs were a regression; the solution space is horizontal, the manifold (fully understood) and its interaction with the engine, with the exhaust as the known upper limit; derive the manifold's behaviour from scratch instead of translating back." Followed: "Manager: accepted; the descent stays a fact, not a tool; opened R4.c.iv, phase zero in the manifold's own terms, with window / rung / ladder / descent forbidden." What happened: AL1 (6542) "the statement is the conjecture restated"; PZ1 (6543) "ROOT".
- d26. (6542) "the owner's alignment mechanism measured." What happened: "alignment of openings with the engine's slots is exactly uniform and phase-blind over full periods and 0.78-1.0 of uniform on the quiet zone".
- d27. (6544) "owner: revisit the construction; stack machines by squares (machine 2 = primes q' to q'^2 run to q#, machine 3 from the next prime to its square, ...), classify each machine's anchor cycles as open / closed / mixed on its square part and its band, across q, then relate the machines and connect to machine 1's cycles." Followed: "Opened R4.d, builder running"; built at 6545; "ROOT: every band holds a twin is twin-Bertrand between consecutive squares."
- d28. (6546) "owner: pursue the base case; the smallest machine that builds a twin pair is 2, 3." Followed: "opened R4.d.i"; "parked before any computation" (6547); the manager's local runs 6548-6558; lanes at 6559-6566; 6563 "the certified ladder proves the step at exactly three links (base 3, 5, 7, link 1)".
- d29. (6547) "owner: pause until Friday 2026-09-11". And the plan on resume: "then the owner's next step in the plan, the pattern across machines' rules and the connection to machine 1's cycles." The first part was followed (lanes relaunched 6559); the "pattern across machines' rules and the connection to machine 1's cycles" is not named again in this stretch.
- d30. (6548) "the owner's 'squares are even' made exact" - "the section's start is governed by quadratic residues". What happened: richness half refuted (6550); "closes as FACT (blind classes exact) and ROOT (existence in the arc)" (6553).
- d31. (6569) "owner's request: a closed form for the nth prime from all the work". What happened: two closed forms, "exact at 15 of 15 checks" and "exact at 12 of 12"; "no formula in n alone on the record, the obstruction being the iterated mex = the step's object. Node R4.d.ii opened as FACT".
- d32. (6573) "owner: the goal is the proof; proof_skeleton.md section 13". Followed; the manager's sections 13-15 are corrected at 6577.
- d33. (6577) "Owner's hunch parked (not pursued, on the owner's instruction): the machine is self-similar; the fold 2, 3 creates a left/right open pattern no higher gear can cancel (no prime above 3 is a multiple of 2 or 3), later gears only cover some of its runs, so the patterns are nested fragments of the lower pattern." Later taken up: 6583 "the owner's nesting hunch as a testable statement"; 6584 "the owner's nesting is TRUE and exact (... 0 mismatches over 198,798 members) but relabels the union without changing it".
- d34. (6579) "owner: testing bigger and bigger machines cannot find the proof (every machine to infinity would have to be tested); proofs are closed-form statements from proven mechanics." Followed: "The records-by-SAT lane stopped before producing numbers".
- d35. (6580) "owner: bring it all together in one place; are the old mandates still useful". Followed: "proof_skeleton.md rewritten as the single proof document, Parts I ... IV"; "Standing directions amended: finalisation phase, kept and retired mandates listed."
- d36. (6585) "owner: pursue a new mechanic from the fold." Followed: fold_mechanic.md; result 6587 "ROOT; the missing axiom cannot be a property of the gear set".
- d37. (6586) "owner's idea: split the hits into separate FIELDS (field 1 the primes / home strikes; the square field; field j the products of exactly j primes) and analyse each field's own structure, the relations between fields, the section against each field, and the fields on the 6-cycle (mirror symmetry, bifurcation of the fold), to find location rules per field for twin gaps." Followed: fields.md; result 6588 "ROOT; the fields are exact ..., the owner's growing mirror symmetry is real (2 -> 46.8 -> 110,944 pairs per axis) and is the Goldbach pairing of the primes with the twin as its innermost radius".
- d38. (6589) "owner: the fields view simplifies: the prime field is the primes, the square field the squares of primes; neither can kill a twin gap, nor both together; build those proofs to move the wall inward, then the composite fields one by one, with a twin field as the control." Followed: Formalist round 42; kernel at 6593 ("the prime field never kills"; "squares_cannot_cover"); composite fields at 6597-6600. "a twin field as the control" is not named again in this stretch.
- d39. (6590) "owner: we need LOCATION rules, not counts; the composites are located offset to their prime and square factors." Followed: location_rules lane launched, stopped at 6591, run locally at 6592: "every one fails at a section with p <= 13".
- d40. (6591) "owner: stop everything (limits near; lanes waste 200k tokens reading before acting)." Followed: both lanes stopped; "re-briefed as execution specs"; 6596 "execution-spec brief, 122k tokens against 300-400k for the reading-list briefs".
- d41. (6594) "owner: build the fields construction systematically, prove each field's behaviour, then the relationships bit by bit, no handwaving." Followed: fields_construction.md, "the programme as a statement list A-F with status per statement".
- d42. (6597) "owner: each field in isolation first, no combining, the square field on its own, and a field per gear from its square." Followed: local runs and Formalist round 44; "Programme part G-alone PROVED."
- d43. (6598) "owner: a new class of field, the composites of a gear and the lower gears." Followed: smooth_fields.py; "never near covering a section. Programme part H."
- d44. (6599) "owner: closed forms for every field type, for locating hits and opens." Followed: fields_closed_forms.md; "the prime field and the overlay's opens (the twins) closed only as the certified mex walk, the latter being step 8."
- d45. (6600) "owner: a fourth field kind, each gear's composites of itself and only higher gears." Followed: "Programme part I."
- d46. (6601) "owner: start with machine {5} below 25 across all fields, then bigger machines, see which fields locate the twins." Followed: machine_map.py; "below the next square the twin locator is closed and is the sieve. Programme part J."
- d47. (6602) "owner: CRT and the sieve are imprints, not mechanisms; unwind step by step, fields advancing per gear, numerical offsets from an origin that point to the openings." Followed: unwind_steps.py, programme part K; "step 8 in phase form".
- d48. (6603) "owner: find which squared vectors leave a blind offset inside a stretch as long as g's square gap." Followed: programme part L; "Nothing structural excludes a prime's square from the failing set".
- d49. (6604) "owner: it has to have an answer, keep looking." Followed: programme part M.
- d50. (6605) "owner asked why 13 (no reason: the cut of the measurement) and said go ahead." Followed: blind_depth.py, part N; "The pointer is real and shallow; it fades rather than sharpening".
- d51. (6606) "owner: try different measurements between different parts." Followed: part O; "The range after a square is ordinary beyond the two combs of part M."
- d52. (6608) "owner: focus on what is structurally new." Followed: caustics.py, part Q; "NEW exact law of the square origin".
- d53. (6609) "owner: each structure says where twins are not; use all of them." Followed: exclusion_map.py, part R.
- d54. (6611) "owner: the results must be locations, not density trends." Followed: locations.py, part T; "233 ranges, 0 disagreements."
- d55. (6612) "THE OWNER'S CONSTRUCTION, built as a view"; "The owner: 'this construction is now close to what I have in my imagination when I'm talking about pattern searching.'" Recorded consequence: "Pattern work from here is done on this construction, not on the 6k +- 1 fold."
- d56. (6613) "owner: now that we look at the same picture, re-read one or two items closed as "no pattern", "just CRT" or "a count, not a location" on the construction; a sample run; and add a skill for the construction." Followed: fields_sample_run.md and the skill; "Item 1 (the witness after a square) re-opened as a located object"; "Item 2 (location rules) closed again in one line".
- d57. (6614) "owner: try the layer grids next (which old row closes each column at what offset from g^2)." Followed: layer_fields.py; "Node R4.d.i.i.a stays OPEN."
- d58. (6615) "owner: run the layers again but look at what fields kill in the window over many cycles, which rows kill, which fields never kill / are periodic / become periodic / never; the gears per field per machine layer; the window's twins at the mirror; which fields mirror." Followed: window_fields.md; node R4.d.i.i.b.
- d59. (6616) "owner: the order ceiling gives an exact shape of which composites can kill, an upper edge of the area to explore, and the zone looks narrow." Followed: window_fields.md section 6.
- d60. (6617) "owner shared the mirror-walk idea (teleport by mirrors about products of gear subsets, final flip into the window on an all-gear axis)." What happened: "Manager: DEAD by proof, node R4.d.i.i.c". Later: the owner corrects the walk at 6624; the walk enters the kernel at 6628.
- d61. (6617) "Owner's boxing of the proof (2026-09-13) recorded as the standing frame: the window statement alone (a twin in (q, q^2] for every prime q) proves step 8 and infinitude; no layers, cycles or lookahead; walls exact (no gear above q below q^2, squares one per gear, orders at most floor(2 log_5 q)); the work is a locator for an open column from the rows of orders 2 and 3, whose kills are gears times the window's own openings."
- d62. (6618) "owner: the walk's steps must offset from a known location and land in a known place; build backwards from a window twin to a gear pair; then for killed candidates; then forward with 2, 3 and non-killers; then try squares, blind classes and caustics as anchors with one-off lanes." Followed: anchors_walk.md; "the walk is a checker ... Lanes closed." (corrected by the owner, d65).
- d63. (6619) "owner: build the network of walks breadth-first (start at a gear pair, a child per anchor option per rule, path-unique nodes, no immediate return, stop at destination) and see which rules work most efficiently." Followed: walk_network.md; "no rule produced a destination the anchors did not contain."
- d64. (6620) "owner: we just need one location, do the locator." Followed: locator.md; node R4.d.i.i.f.
- d65. (6621) "owner corrected the manager's assessment of the walk: it is not a mere checker; it is a working locator algorithm (steps proved, lands on a twin on every machine tried, to 20000 in reduced form) whose missing piece is a termination proof for all q, which is exactly step 8." Followed: "Nodes R4.d.i.i.d and R4.d.i.i.e amended to say so."
- d66. (6622) "owner: build a deterministic walk with stepwise rules, no network, no pre-checking, certify afterwards; and read the longer paths of the network across machine sizes." Followed: rule_walk.py, path_grammar.py; "2253 of 2258 machines to 20000"; "longer walks add nothing."
- d67. (6623) "owner's guess: anchor decisions from squares and roots plus a start rule navigate straight to a twin." What happened: "built without search ... 2258 of 2258 machines to 20000, offset at most 27 columns."
- d68. (6624) "owner corrected the walk: axes must be real mirrors of gear combinations (multiples of the product of the chosen gears), no offsets." Followed: true_mirror_walk.py; node R4.d.i.i.i.
- d69. (6625) "owner: build the multi-step mirror walks." Followed: multi_mirror_walk.py.
- d70. (6626) "owner: both (carry many gears; the termination statement with the fields)." Followed: carry_many.py, mline_records.py.
- d71. (6627) "owner: how do we stand in relation to the proof; update it." Followed: "Part V added to the proof document".
- d72. (6628) "owner: go for it (the walk into the kernel)." Followed: proofs/MirrorWalk.lean.
- d73. (6629) "owner: the proof document needs a full rewrite, it mixes approaches and carries stale content." Followed: "proof_skeleton.md rewritten around one chain".
- d74. (6630) "owner: not covering versus capacity; show nothing stops the walk by identifying which fields each step passes through and why each steers to the landing zone." Followed: walk_fields.md; node R4.d.i.i.j; "the walk is stopped only by a painted run anchored at the zone start".
- d75. (6631) "owner: draw and read the paint just above q." Followed: zone_start_field.html; zone_start.py.

### e. CLOSINGS

- e77. (6538) VE1: "existence in the valve is the window statement at some rung (the freedom of the turn is worth three integers), ROOT". Class (iii).
- e78. (6539) NP1: "on the full period the sentence is false (8 of 11 steps, order-2-4 merges)" - class (i); "the frontier for all rungs reduces (E8) to the straddling condition, a bound on the twin gap across each prime square, ROOT in face E's sense" - class (iii).
- e79. (6540) "theorem (E) as phrased in position_frontier.md is false outside the prefix (refuting instance q = 5, k = 8 in the kernel, E_needs_prefix)". Class (i), instance in the kernel.
- e80. (6541) The record's 'window' and the descent retired on the owner's word: "the descent stays a fact, not a tool". Reason given is the owner's ("a regression"); no refuting instance.
- e81. (6542) AL1: "a slot-holding opening below Q^2 is a twin, so the statement is the conjecture restated." Class (iii); beside it the measured "exactly uniform and phase-blind".
- e82. (6543) PZ1: "The Liouville-signed charge census is 0.1% against a pure share of 8.2%: the parity barrier in one number. ROOT." Class (iii) with a figure.
- e83. (6545) SQ1: "ROOT: every band holds a twin is twin-Bertrand between consecutive squares." Class (iii).
- e84. (6550) "THE HOT LEAD'S RICHNESS HALF IS REFUTED. Twins below the arc above squares 322,186 against 321,052 above control starts of the same size (ratio 1.0035)". Class (i). "Verdict on R4.d.i.a: the island witness = the blind classes (structural, proved by the quadratic-residue formula) plus the ordinary twin density in the arc (a count); existence in every arc is ROOT." Class (iv).
- e85. (6551) "the start-of-section excess is engagement, a count"; "candidate 11a is a density correction, not a forcing". Class (iv).
- e86. (6553) "the arc bound is a count with a margin growing like q / ln^2 q, ROOT as a mechanism ... The square-start lead R4.d.i.a closes as FACT (blind classes exact) and ROOT (existence in the arc)." Class (iv).
- e87. (6554) "The step holds at every computed link with a margin widening like the square of the cut against log-squared twin gaps: the count again, as a record." Class (iv).
- e88. (6556) "A twin gap is a below-average core leftover plus an exact finish by the tail: a coincidence of K placements, the count in the construction's terms. Supply against demand cannot close the step". Class (iv), with the instance "supply exceeds demand in 100% of windows yet exactly one window is twin-free".
- e89. (6557) BC4: "the core's real-phase leftover is an extreme value of a count ... ROOT; no candidate." Class (iv).
- e90. (6558) "the exact finish is 'every leftover slot has a two-large-prime member': the parity barrier's object inside the construction." Class (iii).
- e91. (6562) "the manager's '40x rarer' lead refuted (starts counted against runs)". Reason given; no figures.
- e92. (6564) "the review's 'record near the top of the section' was a two-example artefact (median position 0.480)". Class (i).
- e93. (6565) "the leftover at depth u is ROOT in (L, u): twin-free runs sit on the independent count ..., so crossing the depth where P-against-P1P2 fails changes nothing a count sees". Class (iv).
- e94. (6566, 6568) The base-3 band deviation: "filed as an unexplained fluctuation, not a claim"; then "every band with expected >= 10 within ordinary spread (largest 20 against 12.7), no counterpart of the base-3 bump (66 against 35.9). The one deviation is a fluctuation of one band on one section; closed unless a mechanism singles out the base-3 section." Closed on the absence of a counterpart on five other sections.
- e95. (6570) "the budget half is ROOT". Class (iii).
- e96. (6572) "'falls with J' false at m31"; "W32's first-hit exactness REFUTED on the engine's window (4 of 13, 5 of 43 sections): small-N bias plus the nested window's inherited record"; "Neither a route." Class (i).
- e97. (6573) "Count routes (record, leftover, supply, order law) measure length and are closed as FACT; the order-law lane finishes its document and the thread stops there." Class (iv), with the instance "at 7 of 11 cuts from 13 to 53 the machine {5..p} has a fully struck run longer than the whole section". Corrected at 6577: "For step 8 the record route is open and already on record".
- e98. (6574) "THE ORDER LAW IS FALSE at 43 -> 47: B_3(m43; 47) = 153 > 150 ... Phi = B_{L+1} DEAD as a law ... Thread closed (length, not position)." Class (i).
- e99. (6575) first_realisation: "ROOT; the position floor refuted at p = 29 (the engine's first run of the section's length lies BELOW the square, step 8 holding anyway)"; "No route; the wall's shape sharpened." Class (i) for the position floor.
- e100. (6577) "the general bound of exponent 2 on the paired record is Ziller-Morack Conjecture 6 in free-phase form, sieve-blocked at exponent 4.27 (parity)." Class (iii).
- e101. (6577) "Owner's hunch parked (not pursued, on the owner's instruction)". Reopened at 6583.
- e102. (6579) "The records-by-SAT lane stopped before producing numbers". Reason: the owner's statement that "testing bigger and bigger machines cannot find the proof".
- e103. (6582) "the length face F(q) < q^2/6 is ROOT with the parity twin built: O^- ... sieve-indistinguishable from the open set (0 of 1,326 cells above 3 sd), so no sieve input separates the target from a set that violates it by the section's length". Class (iii), with a constructed object and a measured figure.
- e104. (6584) "the origin is ROOT too: the dilation form is exact and is the real teeth; the owner's nesting is TRUE and exact ... but relabels the union without changing it; a NEW third counter-machine ... fails step 8 at [25, 961), so the missing axiom is the finite fold itself, which enters only as the sieve's input". Class (i) for the axiom set (the counter-machine).
- e105. (6587) fold mechanic: "ROOT; the missing axiom cannot be a property of the gear set: thinning the primes by exactly the twin lowers keeps every gear-set property (both classes at every scale, equidistribution) and kills every section". Class (ii), by a constructed counter-set inside the repo.
- e106. (6588) fields: "ROOT; ... is the Goldbach pairing of the primes with the twin as its innermost radius; the split is exactly the one a sieve cannot make (the Omega-strata of the overlay; the column sign is the parity of the field-index sum)." Class (iii).
- e107. (6591) "Formalist round 42 and the location-rules lane stopped before producing anything". Reason: the owner's stop; both are run later (6592, 6593).
- e108. (6592) Location rules: "every one fails at a section with p <= 13; success fractions 0.6% to 10% = the twin density, i.e. chance ... FACT: the composites are located exactly (D3), the gap is not located by any rule from the lower primes' positions; a name that avoids the dilates is the CRT computation." Class (i) for the nine rules (no single section quoted); the general sentence is closed by the label "the CRT computation", class (iii). Re-read at 6613 and "closed again in one line".
- e109. (6595) "the fields' interaction at the twin cell is the singular series, and the programme lands step 8 at the positivity of that cell on a section." Class (iii).
- e110. (6598) Smooth field: "never near covering a section."
- e111. (6599) "the prime field and the overlay's opens (the twins) closed only as the certified mex walk, the latter being step 8." Class (iii).
- e112. (6601) "below the next square the twin locator is closed and is the sieve." Class (iii).
- e113. (6603) "Nothing structural excludes a prime's square from the failing set; for step 8 the failing set is empty iff F(q) < q^2/6, the length face again." Instance: "the real vector's blind count sits inside the random spread at 27 of 27 steps". Class (i) for a square-vector distinction; class (iii) for "the length face again".
- e114. (6604) M1: "but no guarantee (steps with no blind twin exist)"; M3 "(means 3.7-5.4 across d = 2..28, no trend)". Class (i), instances not listed.
- e115. (6605) "The pointer is real and shallow; it fades rather than sharpening, and the deeper gears' phases decide." Class (i): "<= 23 in 4; the first twin is never blind past 19."
- e116. (6606) "no class effect (g mod 6, g mod 35), no mirror symmetry about the range's centre, no dependence ... (autocorrelation -0.02) ... The range after a square is ordinary beyond the two combs of part M." Class (i) by measurement; one item carries the label "(Hardy-Littlewood exactly)".
- e117. (6608) "no twin desert below the apexes (ratios 1.09, 1.02, 1.00), the caustic being sparse." Class (i).
- e118. (6610) "No position preference beyond the first-strike parabolas." Class (i) by measurement.
- e119. (6613) "Item 2 (location rules) closed again in one line: a twin's flank strikers are the wheel's open-column pattern to three decimals."
- e120. (6614) "no mirror centre beyond chance; closing rows at the wheel's shares."
- e121. (6615) "everything built on a factor count, a largest factor or a square is never periodic and nothing becomes periodic".
- e122. (6617) Mirror-walk idea: "DEAD by proof, node R4.d.i.i.c; a mirror or translation keeps a gear's openness iff the gear divides the axis product, so all-gear-preserving moves are the wheel's own symmetries mod q# and move the open set onto itself; the window's content is unchanged." Class (ii). Reopened in another form at 6624 after the owner's correction.
- e123. (6618) "the walk is a checker, the locator form is which anchor choices compose below q^2. Lanes closed." Reversed at 6621 on the owner's correction.
- e124. (6619) "no rule produced a destination the anchors did not contain."
- e125. (6620) "the existence per window is a sieve on the gear line with ~2 classes per gear (quadratic-polynomial primes, open)." Class (iii).
- e126. (6622) "the residue-blind rules fail at named teeth"; "Path grammar: no shared sequence, every path ends in a caustic zone, longer walks add nothing."
- e127. (6624) "Termination = existence of the multiple k, the twin sieve on multiples of M with S removed." Class (iii).
- e128. (6626) "the mirrors can carry only the gears whose primorial stays below q^2/2 (7 gears by q = 3000 against hundreds), so the roots do the work at every size"; "the termination statement is step 8 in run form on the m-line." The first is class (ii) (a size argument with a figure); the second class (iii).
- e129. (6630-6631) "the open statement is now the first aligned twin above q lying below q^2, decided by the paint just above q"; "the open statement read at the zone start is the painted run of the small gears at phase -q, the twin gap above q." Restatement of the open statement; nothing closed by instance.

### f. LOOSE ENDS

- f29. (6547) "then the owner's next step in the plan, the pattern across machines' rules and the connection to machine 1's cycles." Not named again in this stretch.
- f30. (6563) "nothing on record bounds the composite record on a section beyond F({5..q}) at its rung; the smallest missing lemma is min K > 0 at the section length."
- f31. (6563, 6578-6579) "F(59) stated as 161 <= F(59) <= 178 pending a certificate"; the lane that had "F(59) decided" as a gate (6578) "stopped before producing numbers" (6579).
- f32. (6564) "a segment-boundary fault in generated.py found and stated." Not named again in this stretch.
- f33. (6572) "J = 5 undecided between 90 and 105, solver wall".
- f34. (6574) "ol2_core.decide_many's persistent pool can hang (guard before any long run)."
- f35. (6584) "Named next construct: a non-count use of the tail pins g x m with m a small prime." Not named again in this stretch.
- f36. (6589) "with a twin field as the control". Not named again in this stretch.
- f37. (6594) "Next steps in proof order: ... C6/D6 stated as counts with Landau cited; F2 as a kernel identity". D3-D5, B5, E6 and the joint table are done at 6595-6596; C6/D6 and F2 are not named again in this stretch.
- f38. (6604) "The steps without a blind-class twin are decided by the middle gears' phases g^2 mod h, 13 < h < g." Followed only by the depth scan at 6605.
- f39. (6613-6614) "the remaining unknown is the old wheel's opens in the layer at the square origin, by row and offset"; "the open count of the old rows in the layer remains the unknown. Node R4.d.i.i.a stays OPEN."
- f40. (6620) "hit gears chain under squaring"; "(quadratic-polynomial primes, open)".
- f41. (6623) "Termination for all q is now one line: the wheel of the gears below g leaves a column open in the first g (g' - g)/6 columns after g^2, with the teeth fixed by the roots of g."
- f42. (6627) "standing: one open statement" (termination = the record on the m-line below the window).

### g. CONSTRUCTION ARGUMENTS

- g41. (6538) "the frontier's constants 4.625 and 3.25 are the twin gaps 661 -> 809 and 73 -> 101, fixed for all larger machines because new gears lengthen runs rather than precede them." Stopped at 6539: "on the full period the sentence is false (8 of 11 steps, order-2-4 merges); the frontier for all rungs reduces (E8) to the straddling condition ... ROOT in face E's sense".
- g42. (6540) Theorem (E) at one step: a new gear's exception set is "the home column d_0(M) iff (q', q'+2) is twin, the square column iff q'^2 - 2 is prime". Stopped at: "theorem (E) as phrased in position_frontier.md is false outside the prefix (refuting instance q = 5, k = 8 ...); the true form needs 6k + 1 < q'^2".
- g43. (6543) "phase zero is exactly saturation (the open set closed under divisors and multiplication by air ...), which no adversary has, and which does not force a pure pair (the saturated sieve with the twins added as gears has none: what excludes it is the cut)." Stopped at "ROOT."
- g44. (6545) Stack by squares: "no gear >= 7 closes a cycle alone and every closed cycle uses >= 3 gears (S3)"; "the gears of machine k + 1 are the primes of band k and the twins of band k are its double-home slots (S7, exact)". Stopped at "ROOT: every band holds a twin is twin-Bertrand between consecutive squares."
- g45. (6548) "a gear strikes offset i relative to q^2 iff -6i or 2 - 6i is a nonzero square mod g: the section's start is governed by quadratic residues". Stopped at 6550: "the ordinary twin density in the arc (a count); existence in every arc is ROOT."
- g46. (6551) "the newest machine engages only from the next cut, so the start-of-section excess is engagement, a count".
- g47. (6553) "What no counter-machine reproduces is the recursion: a machine's gears are the survivors below." Stopped at 6557: "the recursion's only trace is the origin's density deficit, lowering the minimum. ROOT; no candidate."
- g48. (6555-6556) Core and tail: "The step at a link is 'the tail cannot finish the core's leftovers on any run as long as the section'". Stopped at 6556: "supply exceeds demand in 100% of windows yet exactly one window is twin-free ... Supply against demand cannot close the step".
- g49. (6558, 6562) "the exact finish is 'every leftover slot has a two-large-prime member'"; "the step at the core reads 'the products of two of the core's survivors cannot meet every core-open slot of a stretch as long as the section's record'". Stopped at 6562 "the count side is fully independent" and 6565 "ROOT in (L, u)".
- g50. (6573) "Step 8 is a position statement: the first column at which {5..p} realises a run of the section's length lies above p'^2 / 6." Stopped at 6575 "the position floor refuted at p = 29" and at the correction 6577.
- g51. (6575) "two-tooth engines with the same gears strike the whole section at p = 17, 29 and every cut 37..53, so step 8 is a fact of the real teeth 6^-1 mod g, not of the gear set." Stopped at "No route".
- g52. (6576) "gear g strikes offset i from the square iff p^2 = -6i or 2 - 6i mod g, so every strike near a square is a statement about p^2 mod g ...; step 8 at the cut p reads: the residue vector of p modulo the gears is not in the covering set K_p." Stopped at the correction 6577; the strike law is in the kernel at 6581.
- g53. (6582) "the real teeth add only the one-third separation (factor 1.3-1.8, never an exponent) and break the sign symmetry in exactly one place, the origin, where every section sits and no record run does (x/L >= 384,679)." Stopped at "ROOT with the parity twin built".
- g54. (6577, 6583-6584) The owner's nesting: "the fold 2, 3 creates a left/right open pattern no higher gear can cancel (no prime above 3 is a multiple of 2 or 3), later gears only cover some of its runs, so the patterns are nested fragments of the lower pattern." Stopped at 6584: "TRUE and exact ... but relabels the union without changing it"; "a NEW third counter-machine ... keeps dilation, hand-up and the square-root rule and fails step 8 at [25, 961)".
- g55. (6585, 6587) Class reading: "its irreducibles beyond 5 are all = 1 mod 6, so no twin is possible for a class reason; the sharpened axiom is gears from BOTH classes of the fold at every scale". Stopped at 6587: "thinning the primes by exactly the twin lowers keeps every gear-set property ... and kills every section"; "The axiom is the line itself: every survivor of the fold is a gear or a multiple of a smaller gear".
- g56. (6589, 6593) "the prime field is the primes, the square field the squares of primes; neither can kill a twin gap, nor both together". Proved in the kernel at 6593 ("the prime field never kills"; "squares_cannot_cover"). The composite fields stop at 6594-6595: "step 8 is its (1, 1) cell being non-empty (F5)"; "the programme lands step 8 at the positivity of that cell on a section."
- g57. (6590) D3: "n = g . m = g^2 + g (m - g), g the least prime factor, m open below g; each gear's new strikes start at its square". Stopped at: "what is not on record is a location rule for the GAP, a column written in the lower primes' positions that is a twin in every section"; 6592.
- g58. (6601) "every kill is by the gear field of a gear of the machine ... the twins are exactly the wheel's open columns (the CRT complement of the gear fields' residues) plus the home columns of the machine's twin gears, at every machine, so below the next square the twin locator is closed and is the sieve."
- g59. (6602) "every kill in a new range (g^2, g'^2) is a lower element carried up by one gear ..., so adding gear g reads every lower gear field at the SQUARED phase of g's own residue". Stopped at: "step 8 in phase form: the squared residue vector of a prime is never a covering vector over a stretch as long as its own square gap"; then 6603 "Nothing structural excludes a prime's square from the failing set".
- g60. (6603) "a vector fails iff it is the phase just before a struck run of the wheel of length >= L; when L exceeds the wheel's record no vector fails". Stopped at "the failing set is empty iff F(q) < q^2/6, the length face again."
- g61. (6608-6610) The caustic law "e = s h - r^2" and the band parabolas. Stopped at 6608 "no twin desert below the apexes ..., the caustic being sparse" and 6610 "No position preference beyond the first-strike parabolas."
- g62. (6611) "every structure's kill set written as explicit offset progressions from the square ..., generated with no factoring; the offsets in no progression are exactly the twins". Stopped at the check "233 ranges, 0 disagreements".
- g63. (6613-6614) Layer: "twins in the layer = old-open columns - toll". Stopped at 6614: "the open count of the old rows in the layer remains the unknown."
- g64. (6615) "in cycle 1 the window is closed by the machine alone ...; from cycle 2 the only change is the machine's openings being eaten by higher:g fields of the gears above q, one field per opening, first eater always q'".
- g65. (6616-6617) Walls of the window: "j_max(window) = floor(2 log_5 q)"; "walls exact (no gear above q below q^2, squares one per gear, orders at most floor(2 log_5 q)); the work is a locator for an open column from the rows of orders 2 and 3, whose kills are gears times the window's own openings."
- g66. (6617) "a mirror or translation keeps a gear's openness iff the gear divides the axis product, so all-gear-preserving moves are the wheel's own symmetries mod q# and move the open set onto itself; the window's content is unchanged."
- g67. (6620) Locator: "struck by any other gear only from the square-root classes of -(6i-2) and -6i mod h, blind gears never". Stopped at "the existence per window is a sieve on the gear line with ~2 classes per gear (quadratic-polynomial primes, open)."
- g68. (6622) "h strikes iff h divides r^2 + 6i - 2 or r^2 + 6i with r = g mod h, so gears just below g (r = the gap) are harmless. Termination reduces to the prime line near sqrt q."
- g69. (6623) "every column in (g^2, g g') missed by the gears below g and by g is a twin". Stopped at: "Termination for all q is now one line: the wheel of the gears below g leaves a column open in the first g (g' - g)/6 columns after g^2, with the teeth fixed by the roots of g."
- g70. (6624-6625) True mirror walk: "one flip about k M lands on (2kM - 1, 2kM + 1), open to S by the mirror; the remaining gears' teeth on k are two classes each (the roots) ...; the landing is a twin by construction whenever k exists". Stopped at "Termination = existence of the multiple k, the twin sieve on multiples of M with S removed."
- g71. (6626) "the mirrors can carry only the gears whose primorial stays below q^2/2 (7 gears by q = 3000 against hundreds), so the roots do the work at every size". Stopped at "the termination statement is step 8 in run form on the m-line."
- g72. (6630) "only the multiples rows paint the landing zone, everything else is a relabelling; rows independent mod the product of the gears; the walk is stopped only by a painted run anchored at the zone start". Stopped at "the open statement is now the first aligned twin above q lying below q^2, decided by the paint just above q."
- g73. (6631) "row h painted at d = -q mod h; only gears up to (q + d)/5 reach offset d; the run at the zone start is painted by the machine of size sqrt(2q) as smallest factors". Stopped at "the open statement read at the zone start is the painted run of the small gears at phase -q, the twin gap above q."

## Stretch 4: lines 6632-6771 (log 2026-09-13 to 2026-09-19: the walk, the spiral, the loop entries to 109)

### a. OBJECTS

- a117. The sub-machine's wheel at phase -q (6632): "below 2q painted = painted by the gears up to sqrt(2q), so the zone-start run is the sub-machine's run at phase k_0 and is bounded by its record".
- a118. The record as a field, double teeth (6633): "each gear paints in double teeth (the two classes -+12^-1 sit close), a record run is a near-exact tiling by double teeth (single painters 68-100%)".
- a119. Paint budget and R_y (6634): "The one open statement stands: R_y < y^2/12 for y >= 7."
- a120. The walk as parts, the landing law, the joint step (6635): "the landing law (h strikes the landing iff 2a = n + 2 or n mod h)"; "the one open part is the joint step: one axis in the window settling every remaining gear at once".
- a121. Greedy settle walk (6637): "move only when the next gear strikes, stride the product of the settled gears".
- a122. Repair walk (6638): "smallest striking gear, smallest clearing move, 1 or 2 columns".
- a123. The spiral (6640, 6642): "from home, one flip per gear with the mirror set {2, g} for g = q down to 3, directions alternating, then one flip of 2 or 3 onto a twin"; "E = -1 + 4 (q - p' + p'' - ... +- 3)"; "closed form E = -1 + 4 A(q)".
- a124. The primorial spiral (6649): "base product at most q/2, spiral over the rest descending"; "named by the owner the same day".
- a125. Final step, forbidden classes, passing h (6652): "for the mirror {3, h} from E each gear forbids two classes of h computed from E (6h = -E, -(E+2) mod g up; E, E+2 down); the high gears avoiding every class are exactly the hits".
- a126. Gear roles (6656): "base (classes = column h), sub non-base (E-dependent), high (own field, order 2 or 3)"; the "band" (6657).
- a127. Field type on the landing line (6658): "field type (g, member, order j) on the landing line = one class of h mod g, one cofactor line c = c_0 + 6t (a column line one level down), one factor shape of c (j - 1 primes at least g)".
- a128. Positions view (6669-6671): "gear rows against high-gear columns with teeth L/R placed by E"; "retired as an instrument, kept as the imprint check".
- a129. Spirals over one gear type (6673-6674): "sqin (gears above sqrt q only)"; "sqout (gears at most sqrt q)"; "coltwin, twinmem, solo"; "leftsq, rightsq".
- a130. The recursive walk, levels, E_1, b_k (6675-6678): "the iterated sub-machine spiral (levels, base always holding 2 and 3)"; "origin, levels, one level's spiral, landings, final flip, target zone".
- a131. Three-column pattern (6679): "(h, E_1 + 6h, E_1 + 6h + 2)".
- a132. Primorial descent, P_s, the t-line (6683-6686): "landing 2 t P_s - 1 with P_s the first primorial above q/2, open to the base by construction"; "each gear's two teeth are t and -t mod g (right = -left)"; "the L-to-R gap = P_s^{-1} mod g".
- a133. Slip (6687, 6696-6697): "sum the slips of the gear sets between steps"; "slip = difference of the products of two gear sets"; "cycle slip = difference of periods, machine slip = period mod new gear".
- a134. Mirror overlays, the stack, span 0, holes (6691-6693): "layer g = columns 2kPg - 1 in the window; a column 2mP - 1 is in layer g iff g | m"; "holes = twins where every gear's layer still covers; false holes where a layer has ended".
- a135. Stack locator (6694): "first hole of span 0 with the largest base the window allows".
- a136. The loop and its walks (6698): "algorithms that carry residues by mirrors to an open flip without secret knowledge"; "the scoring pick-up walk"; "a flexibility score and two repair flips".
- a137. Reach of mirror walks (6701): "mirror walks reach exactly -1 + 2 G Z and guarantee openness exactly for the gears of G, G at most (q^2+1)/2 inside the window".
- a138. Settle walk, keeping move, free regime, StepOpen, handover (6708-6723): "prefix (proved) -> handover column -> one step of 2K candidates -> twin".
- a139. One-flip locator (6727, 6729): "from home, one flip about {2, 3, g} with g the first gear above sqrt q and period up to (ln q)^3"; "the flip sends home (-1,+1) to (12 g k d - 1, 12 g k d + 1), column 2 g k d".
- a140. Chain of landings (6730): "the pair (t-1, t+1) is in the window of every q with sqrt(t) <= q < t-1".
- a141. Carry wall (6731): "a landing inside the window forces 2M <= q^2, so a mirror carries at most log2(q^2) gears".
- a142. The certificate (6732, 6736-6737): "four landings (12, 108, 11352, 128845110)"; later five and six links.
- a143. Multiplicative chain and enriching chain (6733-6734): "from a landing t, flip about the mirror whose product is t/2 ..., giving the candidates t*j".
- a144. Anatomy of the failures, four stops, four requirements (6740): "requirement 3 - name a candidate, not a population".
- a145. Free configuration and the adversary (6749-6751): "The adversarial form (teeth chosen rather than arithmetic)"; "free configuration of the teeth".
- a146. Adversarial residue vector (6758): "one free shift per gear with the tooth pair rigid".
- a147. Stretch, killer configuration, plug (6761-6762, 6767): "consecutive-gear stretches"; "killer configurations exist in the residue space from p = 17 on"; "the new gear plugs the base's holes only at p_2 times a prime at least p_3".
- a148. The owner's four-line argument and the Survival lemma (6770): "for every gear p with next gear q, some column strictly inside (p^2, q^2) escapes every gear up to p".
- a149. The primorial family (6771): "the gears 7..p lay one fixed pattern on the t-line of 30t +- 1 and the machine only selects the range [p^2/30, q^2/30]".

### b. EXACT LAWS

- b153. (6632) "sub-machine records exact to y = 29 (2 .. 43, growing like y^2)"; "the prime phase is not special (runs at prime phases match all phases)". Measured.
- b154. (6634) "the paint budget is proved (two lemmas, a theorem) and gives R_5 <= 2, R_7 <= 8, R_11 <= 36, nothing from 13 on (2 sum 1/h exceeds 1)".
- b155. (6635) Kernel MirrorWalkParts round 46: "nine parts proved in the kernel, including the landing law ..., one gear never blocks a step (settled within three consecutive multiples), and the carry cap".
- b156. (6636) Kernel MirrorWalkSettle round 47: "anchor_certifies proved (origins certify by the class of L + v + 2)"; "settle_two proved (two gears within k_0 + 2 + 2h), stride version of the one-gear step proved"; measured "40 of 429 at 3001".
- b157. (6637) "lands inside the window at 236 of 426 machines to 3000 and outside at 190". Measured.
- b158. (6638) Repair walk: "2258 of 2258 machines to 20000 land on a twin inside the window, never passing an open column; kernel round 48 proves the clearing step and that such a walk reaches the first open column".
- b159. (6639) "700 rules on machines 11..3000 plus 288 q-dependent ones; none perfect"; "0.10-0.13, the random rate 0.068 times the factor the carried gears buy (about 2.3)".
- b160. (6640) Spiral: "between 1.4q and 2.7q at every machine to 5000"; "the closing flip reaches a twin within 6 at 8 of 8 machines to 29, then 7/15, 47/143, 113/501 up to 5000, the distance to the nearest twin growing (median 14, max 100)".
- b161. (6642) Kernel MirrorWalkSpiral round 49: "closed form E = -1 + 4 A(q) proved; carried gears = divisors of A proved; E < 4q < q^2 proved; E > q measured to 20000 (between 1.40 q and 2.71 q); E mod 6 uniform over 1, 3, 5."
- b162. (6643-6648) Spiral variants, measured: "E a twin at 22 of 666 machines to 5000"; "{2,3,g} spiral lands at about 6q ... a twin at 60 of 666"; "inside at 9 of 299 machines to 2000"; "inside the window 36 of 299 to 2000, against 289 with all layers starting up"; base 2,3,5 "lands at 30q (inside from q = 31), twin at 0.099"; base 2,3,5,7 "lands at about 211q, inside from q = 181, twin at 0.108 against 0.116".
- b163. (6649-6651) Primorial spiral: "lands inside the window at 2258 of 2258 machines to 20000 (ceiling proved from A <= q and P <= q/2), base sizes 1..5 changing at q = 13, 61, 421, 4621, twin at 0.091, carried beyond the base 1.17"; base flips "reach a twin at the first flip at 546 of 2258 machines to 20000, within three at 1062, all within 34; median 4"; the stack "(E + 1 = 4 A1 + 2 P A2), carried gears fall from 3.85 to 1.54, twins from 205 to 29 of 2258".
- b164. (6652-6653) Final step: "(0 mismatches, machines 11..199)"; "(98 of 100 machines to 569 with {3, h})"; Kernel "MirrorWalkFinal round 50 proves the forbidden classes and that an avoiding high gear lands on a twin"; "a passing high gear at 2257 of 2258 machines to 20000 (none at 11), smallest passing h about 1.85 sqrt q at the median".
- b165. (6654-6655) Killer map: "86,396 candidates to 2000, 3,639 pass, kills by field 5: 42,041, 7: 14,584, 11: 5,325, ... in the fields' own proportions; orders 2 and 3 take 81 percent, none above 7; squares never strike a landing; left and right equal"; "higher:5 leaves 44,355; with higher:7 29,771; the sub-machine (gears up to sqrt q) leaves 13,334; pass 3,639"; "what takes a survivor is always a high gear's own field, order 2 (9,139) or 3 (556), never more."
- b166. (6656) "the landing of the final step is column h modulo the spiral's base, exactly (E = -1 mod P)"; "base gears' forbidden classes are +-6^{-1} mod g, independent of E and direction; kernel MirrorWalkColumn round 51 (built, 0 sorries, standard axioms); 0 mismatches to 2000."
- b167. (6657) "E mod g for band gears takes every residue with no shape (g = 11: 20, 30, 19, 24, 20, 20, 32, 22, 23, 33, 30 over 273 machines)".
- b168. (6659-6661) Kernel MirrorWalkFieldType round 52 "(built, 0 sorries)": "class h = a mod g with 6a = -E; line E + 6h = g(c_0 + 6t); shape = c_0 + 6t prime"; "left_order_three_iff"; "quotient_on_line"; "right member (class of E + 2), down step ..., and a high gear's type alone (order at most 3, g^4 <= g c <= q^2 < g^4) in the kernel".
- b169. (6663-6667) Kernel: "teeth_five, teeth_seven, pair_five_seven"; "own gear strikes its own landing iff h | E or h | E + 2 (own_landing_iff, kernel)"; "triple_five_seven_iff"; "tooth_unique and tooth_at_most_two". Measured beside them: "eight classes of h mod 35 hold every gear the pair leaves, identical at q = 499, 997, 1999"; "58 survivors over 51 classes mod 143"; "26, 41, 76 survivors".
- b170. (6666, 6668-6669) q = 499 gear by gear: "base 5 takes 43 of 87, 7 takes 13, band 11, 13, 17, 19 take 5, 6, 4, 1, then nine high gears take one each (31 takes two), all order 2; 6 pass"; "15 standing after the sub-machine, 6 pass"; "q = 997 (16 standing after the sub-machine, 2 pass) and 1999 (33 standing, 20 pass)".
- b171. (6673-6676) Spiral types, measured: "cut 86,396 candidates to 30,390, the E-placed gears still take 26,751 of those, 3,639 pass, no machine but 11 without a pass"; "sqin ... passes at every one of 299 machines including 11; sqout ... lands on a twin itself at 135 of 295"; "Only descending-first-up stays in the window"; "(open 286/286, by5 286/286, by7 222/222, by57 222/222)"; "passes at all 299 machines including 11, its level-1 landing in the sub-window is a twin at 99 of 294"; "292 of 294 (the two failures have b_1 = 5, E_1 overshoots)".
- b172. (6677) Kernel MirrorWalkLevels round 53: "spiralP_eq, spiralP_modEq, spiralP_left_member, spiralP_le, final_flip_below_square, final_flip_above_q; built, 0 sorries, standard axioms".
- b173. (6678-6682) Levels, measured: "level rule b_k >= 11 removes every failure: all 299 top-level, all 273 sub-machine parts"; "q = 499 first pass h = 83 -> (569, 571), q = 1999 first pass 307 -> (2081, 2083)"; "locates h at 25 of 273"; "135 of 273 with {3, h''} and 232 of 273 with {2, 3, h''}"; "242 ... 254, any small mirror 264 of 273 (failures 127 to 167 where the sub-machine is {5, 7, 11})"; "either family 273 of 273".
- b174. (6683-6686) Primorial descent: "a twin among the landings at all 299 machines; the forbidden classes of t are +-(2 P_s)^{-1} mod g, fixed by the gear and P_s alone (no E)"; Kernel MirrorWalkDescent round 54 "(descentEnd_eq, descentEnd_form, descent_open_base, descent_strikes_iff, descent_in_window; built, 0 sorries)"; "descent_teeth_symmetric and descent_reflect"; "descent_gap and descent_gap_one in the kernel (gap between a gear's teeth = P_s^{-1} mod g; adjacent when P_s = 1 mod g)".
- b175. (6688-6689) "first gap of each primorial's stripes ...: t = 1, 1, 2, 3, 4, 12, 2, 8, 11, 2 for 5# to 37#, reach at q_min 2, 8, 38, 355, 3534, ... growing as 2 P_prev / p_s"; "no periodic gear reaches, since the first gap (t <= 12) is below the smallest gear above the base at every primorial to 31#."
- b176. (6693-6694) Stack: "holes = twins exactly in span 0 at every base (exact by construction); with the spiral base span 0 = (q, 2 P_s - 1] holds a twin at every machine 11 to 5000 except 27 machines just below 2 P_s (11, 41-59, 347-419, 4547-4603)"; "locates a twin at all 665 machines to 5000, 5 slots at the median, 29 at most; correct by section_twin_of_unstruck".
- b177. (6695-6697) Slip, measured: "twin at 13 to 29 of 299 against 39 for E itself"; "twin at 20 to 48 of the machines in the window against 39 for the landing"; "the column at twice the sum (50, 51 of 299) low in the window".
- b178. (6698-6700) Loop entries 1-15: "the scoring pick-up walk (220 of 299) and, with a flexibility score and two repair flips, 299 of 299 machines to 2000"; "561 of 561"; "745 of 745 (every machine to 5000, every 20th prime to 19891)". Status at 6699: "met as a measurement (860 machines, no failure); the invariant's persistence is not proved."
- b179. (6701) Kernel MirrorWalkReach round 55: "mirror walks reach exactly -1 + 2 G Z and guarantee openness exactly for the gears of G, G at most (q^2+1)/2 inside the window."
- b180. (6702-6706) Searches, measured: "160,000 fixed rules"; "twins by chance at bases 6, 30, 210, dead from 2310"; "the spiral island sits at the base-open share (streak 29, total 73 of 288)"; "plateau at the base-open share (32 of 88)"; "full memory needed: 204 of 204 to 3947; memory 89 reaches 1223".
- b181. (6707) Kernel MirrorWalkInWindow round 56 "(in_range_move, window_move, base_fits, stays_in_range; built, 0 sorries)": "the spiral base fits for every gear with 2g + 3 <= q".
- b182. (6708-6709) Settle walk: "77 of 80 failing steps have at most three candidates in range"; "with the mirror shrunk to {2, 3, g} and forty periods each way, a keeping move exists at every step of every machine 29 to 1500 and every landing is a twin (230 machines)"; Kernel "MirrorWalkSettleFree round 57, mex_form on a progression"; "every machine 29 to 2000 ... (294 machines)".
- b183. (6710-6712) "eighty candidates L +- 84k, one open to every gear 5..q; margin 3 to 14 at q near 1000, first success within 12 periods"; "the free-regime lemma covers a fraction ln q/(ln q + 2) of the walk's steps (70.5% at q = 1000, 84.3% at 10^6)"; "StepOpen at all 90 machines 400 to 1000 with the smallest working period at most 4".
- b184. (6713) Kernel lemma "mirror_times_candidates": "carried gears times candidates is bounded by the window"; measured "twin at 87 of 225".
- b185. (6714-6716) "StepOpen's margin thins with a fixed family (mean 2.97 at q = 1000 to 0.92 at 3 x 10^5) and is flat when the period count grows as (ln q)^2 / 4 (min 2 to 3, mean about 10 at every q to 3 x 10^5)"; "worst span 0.90 of q^2 at q = 1000, 0.44 at 10^6"; "StepOpen holds at every tail step, and already at the tail's first step, at all 79 machines 200 to 700 (minimum 1 open candidate, mean 2.14)".
- b186. (6717-6718) "extra strides cannot move the free-regime cut (the stride count cancels ...)"; "no visiting order moves the free-regime cut (after n steps the memory's smallest gear is at most the n-th largest, attained by descending order)". Stated as results; no kernel name on the lines.
- b187. (6720-6722) "each gear's two teeth sit a fixed distance -2 s^{-1} mod h apart"; "the prefix's last step reaches only 11.7 percent of the admissible residue triples mod 5, 7, 11 (none of 77 machines reaches all)"; "at all 108 machines 200 to 900".
- b188. (6723) Kernel MirrorWalkTheorem round 59: "Handover, construction_twin, window_statement_of_stepOpen - if every machine's walk meets StepOpen at its handover, the window statement follows. StepOpen measured at the tail's first step at all 150 machines 200 to 1200."
- b189. (6724-6726) "the gears above the cut still strike 22.5 of 75.8 candidates ..., the tail gears strike 48.4 more, 55 distinct gears strike in all, and 4.92 candidates survive"; "one flip from home with the best of eight strides gives 7.31 open candidates against the full walk's 4.92"; "margin holds at 30 to 50 open columns when the candidate count grows like (ln q)^2 or better".
- b190. (6727) Kernel proofs/OneFlipLocator.lean, round 60, 0 sorries: "oneFlip, OneFlipOpen, oneflip_twin, window_statement_of_oneflip".
- b191. (6728-6729) Teeth law: entry 66 (kernel "strike_iff_scaled, oneflip_teeth, oneflip_members, round 61") corrected by entry 67: "True teeth law, proved: a gear dividing the stride never strikes, every other gear strikes at k = +v and -v modulo h with v the inverse of 12 g"; measured "Mirror {2,3,5} wins at every machine (72 open of 638 at q=20011 against 41 for the sqrt mirror), every machine 11 to 20011 has an open column, and the periods needed are the window's own start (k = q/60) plus an offset measured at 0 to 34 out to q = 2000003."
- b192. (6730) Kernel proofs/MirrorWalkChain.lean, 0 sorries: "chain_covers, window_statement_of_chain"; measured "the first twin landing sits at period k = 1,1,2,3,4,12,2,8,... for B = 5..127; all 28 consecutive pairs chain, covering every machine from 8 to 4.8e49"; "the kills are products:2 and products:3 with smallest gear higher1:7, higher1:11, higher1:13".
- b193. (6731) Kernel proofs/MirrorWalkCarry.lean, 0 sorries: "carried_le_log, mirror_in_window_carries_le, uncarried_card"; measured "at q = 1000003 the machine has 78499 gears, the largest mirror that fits carries 11".
- b194. (6732, 6736-6737) Kernel proofs/MirrorWalkCertificate.lean, 0 sorries: "four landings (12, 108, 11352, 128845110) prove the window statement unconditionally for every machine from 11 to 128845108 (window_statement_below ...)"; five links "for every machine from 11 to 16601062113221680"; six links "to every machine from 11 to 275595263287044304869593048464768, i.e. below 2.76e32, from six twin pairs". "On paper nine landings settle every machine to 10^259".
- b195. (6733-6735) "mult_chain_window, proofs/MirrorWalkChain.lean, 0 sorries"; "landing_gear_never_strikes, mult_carried_monotone, 0 sorries"; measured "over every twin centre to 20000: smallest j is 2 to 96, mean 15.2, 0.66% of the allowance at worst"; "the greedy chain reaches a 62-digit landing with 24 gears in 21 steps"; "over all 80 twin centres from 12 to 3000 the working multipliers number 3 to 284 ... and no landing has none; the smallest margin anywhere is 3, at the chain's own start t = 12 (multipliers 5, 6, 9)".
- b196. (6738) Kernel: "keeping_move_free_sharp (gears {5,7,11}, start 370: every candidate of k = 0..6 struck ...) and free_regime_unreachable with small_gear_uncarried"; "carried_le_log, gcdL_dvd_combo and mirror_times_candidates".
- b197. (6739) Kernel proofs/WindowFromCount.lean, 0 sorries: "exists_in_window_of_count and chen_window_of_count"; "chenPair_of_twin"; measured "the first Chen pair sits 2 to 34 past the window's start at every machine to 1e6".
- b198. (6740-6741) Kernel: "silence_costs_primorial, primorial_le_of_silence, 0 sorries"; "perfect_power_landing: the only perfect-power landing is 4, with three_dvd_two_pow_add_one and not_prime_of_pow, proofs/LandingForms.lean, 0 sorries"; "openness_periodic"; measured "structured 2^a 3^b landings need mean multiplier 38.4 against 15.2 for controls with twice the gears".
- b199. (6742) Kernel proofs/JacobsthalWindow.lean, 0 sorries: "window_of_column_gap and window_statement_of_gap_law ... derive the window statement from a bound on the longest run of struck columns, i.e. from j2(q#) < q^2 - q"; measured "longest run 34 to 251 for q = 101 to 2003 against windows of 1,684 to 668,335 columns".
- b200. (6743) Kernel proofs/ClassIndistinguishable.lean, 0 sorries: "class_has_closed_column and no_class_of_twins ...: every residue class, of every modulus, contains columns whose lower member is composite, as far out as one likes, by an explicit CRT witness."
- b201. (6744-6748) Kernel proofs/AlignmentLimit.lean, 0 sorries: "open_columns_for_any_gears"; "no_column_open_to_all_gears"; "aligned_neighbour_factor"; "gears_above_every_bound"; "zero_not_invertible"; "window_has_prime ... proves every window holds a prime by Bertrand". Measured: "the pair either side of the primorial is a twin only at P = 3, 5, 11 up to 53".
- b202. (6749-6751) Adversary, measured: "a greedy adversary leaves 5 to 9 percent of the window uncovered at q = 29 to 149, and the real arithmetic leaves about twice that"; "an annealing adversary over the free configuration never reaches zero uncovered columns (8 of 135 at q = 29, 86 of 1683 at q = 101) though the sum of 2/h exceeds 1"; "the closest real calls to 10^7 are a distance of 1722 at q = 9923987 (6.6 (ln q)^2, 1.75e-11 of the window)"; "exact search shows no free configuration of the teeth covers the window for any machine up to 19 (q = 23: no free configuration covers   5   634,932,505 (708 s); q = 29: still running ...)"; "the machine's own longest struck runs for gears to 23 are 33 columns".
- b203. (6752) Kernel proofs/FailureConditions.lean, 0 sorries: "top_gear_cofactor ...: a top gear strikes a survivor only through the gear itself or the gear times one prime in (q/2, 2q)"; measured "ratios are 0.81, 1.11, 1.03, flat in q" against a needed "factor 6.4 at the cut q/2, 2.3 at q^0.75 for q = 5003".
- b204. (6753-6756, 6759) Kernel proofs/FieldBlocking.lean, 0 sorries: "square_is_upper_member"; "lower_on_survivor_is_power"; "square_lone_killer_iff"; "power_member_side". Measured: "higher:g takes exactly its lattice share of the survivors below it (1.000 to three decimals below sqrt q, band mean 1.00 above)"; pairs "ratio 1.000 to four decimals", "(0.882 at q = 1009, 0.889 at 2003)"; triples "1.000 ... 0.997 ... 1.03 ... 0.72 to 0.85 against independence but 0.90 to 0.97 against the pairs on counts of 42 and 31"; quadruples "1.00 within 0.05 ... 0.88 and 0.82".
- b205. (6757-6758) Kernel proofs/ManyBody.lean, 0 sorries: "no_gear_both_members", "no_three_large_on_member", "joint_strike_class", "teeth_separation". Exact search: "no residue vector kills any window for machines 11 to 31 (37: no residue vector kills, fewest uncovered 21) ...; the fewest uncovered columns grow with q (6, 3, 7, 6, 8, 14, 14)."
- b206. (6760) Kernel proofs/AlignmentLimit.lean, 0 sorries: "open_run_lt_gear, open_run_after_alignment ...: the longest open run is exactly the smallest gear less one and recurs at every common multiple."
- b207. (6761, 6765-6767, 6769) Kernel proofs/StretchRule.lean, 0 sorries: "new_gear_only_square"; "open_at_multiple_of_product"; "rough_member_form"; "plug_law"; "kill_needs_run". Measured: "over all 666 consecutive-gear stretches below 5000, none is twin-free, fewest twins 2"; "26987^2 starts 40 columns fully struck by the gears up to 59; its own stretch is 53,980 columns"; "to 200,000 the record run above a square is 703 columns against a stretch of 1,027,452, the largest share ever covered 0.32 at p = 19, records at 2 to 5 (ln p)^2".
- b208. (6762-6763) Killers, exact counts: "(376 of 85,085 at 17-19, 1.7 million of 1.08 billion at 29-31, none at 19-23, 23-29, 31-37)"; "All 2260 stretches to 20000 have twins, fewest 2, fewest above p = 10000 is 147"; "at 29..31 48,896 prime-compatible killers exist and 29's vector is two residues from one"; "falls like exp(-c p / ln^2 p), c about 2.3 (2.7e-3 at 29 to 5e-6 at 107, none sampled from 137), a heuristic recorded as one."
- b209. (6764) Kernel proofs/KillPositions.lean, 0 sorries: "strike_after_square_isSquare, square_neighbour_killers: p^2 - 2 only by gears 1 or 7 mod 8, next_lower_killers: p^2 + 4 only by gears 1 mod 4".
- b210. (6768) Measured: "over 2260 triples the consecutive product is base-open 12.4 percent against 15.5 to 16.6 for non-consecutive products and 19.7 for free residues".
- b211. (6770-6771) Kernel proofs/OwnerArgument.lean, 0 sorries: "twins_unbounded_of_survival"; "product_kill_square_law - a straddling product (p-a)(p+b) lands on offset (b-a)p - ab with (b-a)^2 - 4o a square modulo p"; "survival_of_family"; measured "the run at the square is an ordinary run of the pattern (18 against random 6 to 21 at 1009; 1 against 25 to 54 at 19997)".

### c. UNEXPLAINED REGULARITIES

- c51. (6638) The repair walk: "2258 of 2258 machines to 20000 land on a twin inside the window"; "open: that this happens before q^2."
- c52. (6640, 6642) "E > q measured to 20000 (between 1.40 q and 2.71 q)". The ceiling is proved; the floor is measured.
- c53. (6653-6655) "a passing high gear at 2257 of 2258 machines to 20000 (none at 11)"; "Sub-machine survivors exist at every machine but 11"; "the fields account for every failure and do not yet say why the traces never cover the high-gear line."
- c54. (6673-6676, 6678) "sqin ... passes at every one of 299 machines including 11"; "passing at every machine with gears of the type"; "level rule b_k >= 11 removes every failure: all 299 top-level, all 273 sub-machine parts".
- c55. (6682) "two flips from E_1 with {3, h} locate the final gear at 264 of 273, with {2, 3, h} at 263, either family 273 of 273".
- c56. (6683) "a twin among the landings at all 299 machines".
- c57. (6693) "span 0 = (q, 2 P_s - 1] holds a twin at every machine 11 to 5000 except 27 machines just below 2 P_s (11, 41-59, 347-419, 4547-4603)".
- c58. (6698-6700) The flex pick-up walk: "299 of 299", "561 of 561", "745 of 745"; "the invariant's persistence is not proved."
- c59. (6708-6709) "a keeping move exists at every step of every machine 29 to 1500 and every landing is a twin (230 machines)"; "(294 machines)".
- c60. (6714) "The walk's period law": the margin "is flat when the period count grows as (ln q)^2 / 4 (min 2 to 3, mean about 10 at every q to 3 x 10^5)".
- c61. (6716, 6722-6723) StepOpen "at all 79 machines 200 to 700", "at all 108 machines 200 to 900", "at all 150 machines 200 to 1200".
- c62. (6729) "every machine 11 to 20011 has an open column, and the periods needed are the window's own start (k = q/60) plus an offset measured at 0 to 34 out to q = 2000003."
- c63. (6730) "all 28 consecutive pairs chain, covering every machine from 8 to 4.8e49, with slack growing (at B=23 the period could have been 1.2e8 instead of 2)".
- c64. (6733, 6735) "smallest j is 2 to 96, mean 15.2, 0.66% of the allowance at worst"; "no landing has none; the smallest margin anywhere is 3".
- c65. (6739) "the first Chen pair sits 2 to 34 past the window's start at every machine to 1e6."
- c66. (6742) "the truth measured inside the windows is polylogarithmic (longest run 34 to 251 for q = 101 to 2003 ...)".
- c67. (6750-6751) "an annealing adversary over the free configuration never reaches zero uncovered columns ... though the sum of 2/h exceeds 1"; "no free configuration of the teeth covers the window for any machine up to 19".
- c68. (6754) "pairs of two large gears overlap 11 percent less (0.882 at q = 1009, 0.889 at 2003) through the rigid pattern of two large-prime products two apart".
- c69. (6758) "no residue vector kills any window for machines 11 to 31 ...; the fewest uncovered columns grow with q (6, 3, 7, 6, 8, 14, 14)."
- c70. (6761-6762) "none is twin-free, fewest twins 2"; "each stretch has one realisable vector, p's own, the killers are a few tenths of a percent where they exist ..., and p never lands on one."
- c71. (6763) "29's vector is two residues from one, but 29 is the only prime with that gear set".
- c72. (6769) "the record run above a square is 703 columns against a stretch of 1,027,452, the largest share ever covered 0.32 at p = 19".

### d. OWNER'S WORDS

- d76. (6632) "owner: go (the sub-machine's wheel at phase -q)." What happened: "Every coordinate leads to the record route; it is the invariant form of the one open statement."
- d77. (6633) "owner: go the field (the record as a field)." What happened: record_field.html; "the growth reading is the budget inequality in field form, mechanism not proof."
- d78. (6634) "owner: given the mechanism for growth, make a proof for the bound." What happened: record_bound_attempt.md; "the mechanism explains the growth and proves the bound at y = 5 only."
- d79. (6635) "owner: counting will never work, do not attempt it; work the walk as parts (origin pair, step rules, each landing and its relation to the last step, target zone), each with its own proof, never the walk as one object." Followed: walk_parts.md; "nine parts proved in the kernel"; "the one open part is the joint step"; "Memory saved: no counting proofs."
- d80. (6636) "owner: both (the origin lever; the joint step for small sets)." Followed: kernel round 47; "The joint step remains the open part."
- d81. (6637) "owner: does the unrestricted sequential walk land inside the window?" Answered: "Answer: no." (236 of 426 inside).
- d82. (6638) "owner: do not rule the sequential walk out; look for a consistent origin type with a consistent per-step rule." Followed: "the repair walk ... is consistent: 2258 of 2258 machines to 20000"; "open: that this happens before q^2."
- d83. (6639) "owner: mirrors are transport; search for a one-flip gear-selection rule (origin pair, extra gears such as q or the gear before q, multiple) that always lands on a twin in the window." What happened: "none perfect"; "A perfect one-flip rule would have to carry every gear, which the carry cap forbids inside the window."
- d84. (6640) "owner found a spiral by hand on the flip explorer (machines 5..23): from home, one flip per gear with the mirror set {2, g} for g = q down to 3, directions alternating, then one flip of 2 or 3 onto a twin." What happened: formula for E; "the closing flip reaches a twin within 6 at 8 of 8 machines to 29, then 7/15, 47/143, 113/501 up to 5000".
- d85. (6641) "owner: the closing move after the spiral may depend on whether q is a twin member." What happened: "no; ... the closing distance is the twin gap near 2q."
- d86. (6642) "owner: define and formalise the spiral objectively, the best lead, as the launch point for further exploration." Followed: spiral.md; kernel MirrorWalkSpiral round 49; node R4.d.i.i.m.
- d87. (6643) "owner: stepping through every gear may rule out residues at the spiral endpoint; try the spiral with 2 and 3 in every step." What happened: "no residue trace, every gear strikes the endpoint at its ordinary rate 2/h".
- d88. (6644) "owner: try spiral orders (the striking order: gears by inverse-modulo remainder plus the gear), the gear set below sqrt q, stacked spirals with growing bases; test separately." What happened: "only the descending order lands in the window every time"; "Carried gears stay near one per machine in every variant."
- d89. (6645) "owner corrected: base = all gears below sqrt q, spiral over the gears above." What happened: "the base's product outgrows the window from q = 29; inside at 9 of 299 machines to 2000".
- d90. (6646) "owner: stacking with the initial direction alternating per layer." What happened: "the layers cancel".
- d91. (6647-6648) "owner: spiral with base 2,3,5."; "owner: spiral with base 2,3,5,7." What happened: "the base is carried and nothing more"; "the base is carried, nothing more."
- d92. (6649) "owner: build the spiral with the base = all lower gears whose product stays below the window." What happened: "lands inside the window at 2258 of 2258 machines to 20000 ..., twin at 0.091".
- d93. (6650) "owner named the max-base spiral the primorial spiral, and suspected the closing jump is a flip about the base mirror." What happened: "reach a twin at the first flip at 546 of 2258 machines to 20000, within three at 1062, all within 34; median 4, no preferred direction".
- d94. (6651) "owner: stack the spiral and the primorial spiral." What happened: "the stack loses the base ...; the primorial spiral alone is strictly better."
- d95. (6652) "owner: the final step's high gear must sit in an open residue against the composite killers; knowing the killers, pick a gear that is not one." What happened: "made exact by the landing law"; "existence of a passing h is the second-sieve statement".
- d96. (6653) "owner: all three (kernel, table to 20000, explorer button)." Followed.
- d97. (6654) "owner: link the forbidden classes to the proved field shapes." Followed: killer map; "The residue test is exactly: the landing lies in no higher:g field".
- d98. (6655-6657) "owner: go ahead (fields one at a time on the high-gear line)."; "owner: go (recursion shape)."; "owner: proceed (band classes)." Followed on each line.
- d99. (6658) "owner: pure powers are composites; the band is an aggregate with conditional members, solve each field type separately." Followed: band_field_traces.py.
- d100. (6659) "owner: I group fields then get stuck on the group (memory one-field-at-a-time)." Followed: "one type alone, (g, left, order 2) on the landing line, kernel MirrorWalkFieldType round 52".
- d101. (6660-6669) A run of approvals, each followed on its own line: "owner: go (next type)."; "owner: continue."; "owner: ok (first pair)."; "owner: ok (pairs)."; "owner: ok (fourth pair)."; "owner: continue (triple)."; "owner: continue (one gear at a time)."; "owner: go (teeth as positions)."; "owner: go (band teeth as positions)."; "owner: go (positions at more machines, view)."
- d102. (6670) "owner: label consistently." Followed: "positions view relabelled with the fields explorer's ids"; "memory consistent-field-labels".
- d103. (6671) "owner: the fields construction is the basis for every walk rule; the recent class/teeth/positions work looked at its residue imprint instead." What happened: "Manager: agreed; the final step put back into the fields: field 'final' in research/tools/fields_twin.py and the fields view"; "Positions view retired as an instrument".
- d104. (6672) "owner: do not add the final field to the fields explorer; no unasked work." Followed: "fields_view.html and fields_twin.py restored to before 3effe2a".
- d105. (6673-6682) Approvals and directions on the spiral constructions, each followed on its line: "owner: both approaches by field type."; "owner: keep trying spiral constructions."; "owner: go for both (column groups, sub of sub)."; "owner: both (final step one level down; sqout at level 0)."; "owner: go (recursive walk as parts)."; "owner: go (level edge, final flip in the fields)."; "owner: go (stretch rows)."; "owner: go (pattern one level down by the same walk)."; "owner: keep going (locating flip, wider mirrors)."; "owner: keep going (chained flips)." Where it stood at 6682: "no single rule; same shape as the network result."
- d106. (6683) "owner: a walk on primorials that converges in the window (flip on q#, flip back on partial primorials)." What happened: "primorial descent built ...; a twin among the landings at all 299 machines".
- d107. (6684-6686, 6690) "owner: go (descent kernel and teeth)."; "owner: go (symmetry lemma, t-line as fields)."; "owner: go (gap lemma, grid at 30030)."; "owner: go (descent as parts)." Followed; 6690 "open statement isolated: a gap in the stripes of P_s at some t within the machine's reach."
- d108. (6687) "owner (parked idea, current line kept): in the spiral, sum the slips of the gear sets between steps (each set slips ahead or behind as they cycle each other); the summed slip may point to an open twin. Not yet run." Run at 6695-6697.
- d109. (6691) "owner: walk ruled out; mirror overlays instead (layers of landings per gear from the origin, stacked, compared with the open twins)." Followed: layer_stack.py.
- d110. (6692) "owner: the stack, one mirror per layer (gear selection as the spiral; each layer = gear g's sieve mirrored once about P g, ending at its landing 2Pg - 1; stack = layers over each other; holes = twins where every gear's layer still covers; false holes where a layer has ended)." Followed: stack_one_mirror.py.
- d111. (6693) "owner: analyse the stack across machine sizes and base sets including the null set." Followed: stack_bases.py.
- d112. (6694) "owner: can we build a locator." What happened: "the stack locator ... locates a twin at all 665 machines to 5000 ...; existence = a twin in (q, 2 P g_min - 1], the window statement; and it is a slot-by-slot scan."
- d113. (6695) "owner: try the spiral with the slip." What happened: "no pointer. Closed."
- d114. (6696) "owner: slip = difference of the products of two gear sets." What happened: "no pointer."
- d115. (6697) "owner: I explained slip weeks ago." What happened: "found in docs/handover.md 0.3 and 2.1"; "the spiral run with machine slips (four readings, plain and signed): no candidate above the landing's rate except the column at twice the sum (50, 51 of 299) low in the window."
- d116. (6698) "owner: loop - algorithms that carry residues by mirrors to an open flip without secret knowledge." Followed: loop_algorithms.md, entries 1 onward; 6699 "Loop target met as a measurement (860 machines, no failure); the invariant's persistence is not proved"; 6701 "The loop's target as posed (mirrors only, provable, no teeth) is closed by this theorem."
- d117. (6707) "owner: one piece at a time, the walk proven in the window." Followed: MirrorWalkInWindow round 56.
- d118. (6709) "The owner's softer target (q, q#] measured: loses certification, no higher rate."
- d119. (6746) "The self-defeat the owner spotted is general - a framework with a largest number is not the framework that has the primes, so the exercise decides the answer by choosing its axioms."
- d120. (6760) "the owner's argument that no gear set kills forever, checked - every step true, and the open-run step now proved both ways". What happened: "The argument proves the infinite statement (open_columns_for_any_gears); the window statement needs the open run inside (q, q^2], and the guaranteed one sits at the product of the gears, beyond the carry wall."
- d121. (6770) "the owner's four-line argument as the spine - lines 1, 2 proved, line 4 proved from line 3 (twins_unbounded_of_survival ...), and line 3 named as the Survival lemma". The four lines are not quoted in range.

### e. CLOSINGS

- e130. (6632) "Every coordinate leads to the record route; it is the invariant form of the one open statement."
- e131. (6634) "nothing from 13 on (2 sum 1/h exceeds 1); the overlap-corrected count is the sieve, positive only from length y^4.27 against the needed y^2/12". Class (iv), with the label "the sieve".
- e132. (6635) Counting closed on the owner's word: "counting will never work, do not attempt it".
- e133. (6637) Sequential walk: "Answer: no." Class (i): "inside the window at 236 of 426 machines to 3000 and outside at 190". Reopened by the owner at 6638.
- e134. (6638) "product-stride variants all inconsistent". No figures.
- e135. (6639) "none perfect ... A perfect one-flip rule would have to carry every gear, which the carry cap forbids inside the window." Class (ii) (the carry cap is in the kernel, 6635).
- e136. (6641) "no; left members, right members and isolated q all need one or two flips at about 30 percent of machines to 5000". Class (i).
- e137. (6643) "no residue trace, every gear strikes the endpoint at its ordinary rate 2/h ... The endpoint carries exactly the divisors of the alternating sum and nothing else." Class (i) by measurement.
- e138. (6644-6648) Spiral variants: "the striking and other orders land below q or outside at half the machines"; "the base's product outgrows the window from q = 29"; "the layers cancel"; "the base is carried and nothing more". Class (i).
- e139. (6650) "the base-mirror landings are base-open slot columns at the base-adjusted twin rate". Closed as a rate.
- e140. (6651) "the primorial spiral alone is strictly better." Class (i): "twins from 205 to 29 of 2258".
- e141. (6652) "the final-step algorithm is a residue sieve on the high gears, blind to primality; existence of a passing h is the second-sieve statement". Class (iii).
- e142. (6657) "The band is forced by the window, not the spiral: E = -1 mod every gear up to sqrt q would need the primorial of sqrt q to divide E + 1, above q^2 once sqrt q >= 11." Class (ii), a size argument stated on the line.
- e143. (6671-6672) "Positions view retired as an instrument, kept as the imprint check"; then the 'final' field removed: "fields_view.html and fields_twin.py restored to before 3effe2a". Both on the owner's word.
- e144. (6679-6680) "the final flip from E_1 is the window statement of the machine of size about 2.6 sqrt q with the three-column pattern"; "not a closing rule; open item unchanged." Class (iii) for the first.
- e145. (6682) "no single rule; same shape as the network result."
- e146. (6691) "owner: walk ruled out; mirror overlays instead". Closed on the owner's word; the settle walk continues at 6707.
- e147. (6693) "null and {2} bases mark nothing in the window"; "twin-gear spans show nothing in aggregate."
- e148. (6694) "existence = a twin in (q, 2 P g_min - 1], the window statement; and it is a slot-by-slot scan." Class (iii).
- e149. (6695-6697) Slip: "twin at 13 to 29 of 299 against 39 for E itself; no pointer. Closed."; "twin at 20 to 48 of the machines in the window against 39 for the landing; no pointer"; "no candidate above the landing's rate except the column at twice the sum". Class (i).
- e150. (6699) "Loop target met as a measurement ...; the invariant's persistence is not proved. Loop stopped".
- e151. (6701) "settle-and-grow walks (each settle step provable, chains of 7 to 8 twins, stopped at the gcd wall)"; "The loop's target as posed (mirrors only, provable, no teeth) is closed by this theorem." Class (ii), kernel MirrorWalkReach.
- e152. (6702-6705) Searches: "best fixed rules are per-range constants (twins by chance at bases 6, 30, 210, dead from 2310); evolution reaches the same and no further"; "(twins at five bases by chance, dead from base 510510)"; "every winner a lookup table (base or sqrt q keyed) or the base-open share. Evolutionary line closed; loop stopped"; "plateau at the base-open share (32 of 88) ... Loop stopped." Class (i) by measurement.
- e153. (6706) "whole-field-set single flips overshoot or land at the base-open share. Loop stopped after 32 entries; the successful run under the fitness is the full-memory settle walk, a sieve on the candidate." Class (iii) for "a sieve on the candidate".
- e154. (6709) "The owner's softer target (q, q#] measured: loses certification, no higher rate."
- e155. (6711) "the spacing/density route reaches less far and is not admissible; the tail cannot be collapsed into one flip (its mirror would be the primorial of q/4)." Class (iv) for the first; class (ii) for the second.
- e156. (6717-6718) "the cut is exactly where pigeonhole stops, and below it the survivor needs the strikes to overlap, which is the twin statement"; "the proved prefix is the largest any pigeonhole argument reaches on this construction." Class (ii) as stated (no kernel name on the lines); "which is the twin statement" is class (iii).
- e157. (6719) "settle by exclusion ... keeps only {5} or {5,7} inside the window, the carried base again; every way of spending the window has now been tried and each buys the same amount."
- e158. (6720-6721) "no forced gap follows, since the placements are the column's residues"; "choosing them freely would need periods of the order of the tail primorial, past q^2 by the trade lemma. The tail's placements are given, not chosen." Class (ii), by mirror_times_candidates.
- e159. (6724) "no small set of gears is responsible for the covering." Class (i): "55 distinct gears strike in all".
- e160. (6725) "the settle walk's prefix is WORSE than no prefix at all - one flip from home with the best of eight strides gives 7.31 open candidates against the full walk's 4.92 ... The construction reduces to the one-flip locator". Class (i).
- e161. (6729) "entry 66's form was degenerate (5 always divided one member at g=5) and its mirror numbers are void." Class (i).
- e162. (6732) "the certificate's length grows like log log X, so it verifies the construction rather than closing the open statement."
- e163. (6735, 6737) "The kernel certificate cannot pass its fourth link with norm_num" (lifted at 6736 by Lucas certificates); "The seventh link needs the factorisation of a 130-digit p-1, which is hard".
- e164. (6738) "With carried_le_log, gcdL_dvd_combo and mirror_times_candidates, the four mechanisms the machine has cannot force the step; a proof needs something outside that list." Class (ii), kernel names given.
- e165. (6739) "the twin half of Chen's theorem has the explicit constant 1.205 C_2 x/(log x)^2 (Bordignon-Starichkova 2024) but no computable threshold, and the explicit Goldbach-half thresholds start at exp(exp(32.7)) against our certificate's 2.76e32, so loosening to analysis does not give a proof for every machine even of the weakened statement." Class (iii).
- e166. (6740-6741) "four stops, one root ... requirement 3 - name a candidate, not a population - is the one no route has met"; "Both stop at about 2 log2 q gears, so the carry wall is not an artifact of preferring divisibility." Class (ii), kernel silence_costs_primorial and openness_periodic.
- e167. (6742) "Needed exponent 2; the project's ladder proves 4.266; the sifting floor is 4, so the gap is parity ... The implication is cheap and proved, the input is what no sieve can give." Class (iii).
- e168. (6743) "Since every mechanism the machine has names a class (carrying, the period rule, a walk's gcd), no mechanism can name a twin column; what separates twins inside a class is invisible to residues. Requirement 3 of the anatomy is therefore an impossibility, not a gap." Class (ii), kernel class_has_closed_column and no_class_of_twins.
- e169. (6744-6747) Infinity lines: "The alignment holds at every finite level and nowhere in the limit: the quantifiers do not commute"; "vacuous in the extended reals ..., and equivalent to the conjecture itself in the nonstandard integers by transfer"; "a framework with a largest number is not the framework that has the primes"; "defining n/0 moves the obstruction rather than removing it". Class (ii) for the kernel statements; class (iii) for "equivalent to the conjecture itself".
- e170. (6748) "sifting dimension 1 against 2, and parity bites only at 2." Class (iii).
- e171. (6749) "a total kill is impossible by density ..., so any counterexample is local and is the run-length question. The adversarial form ... is the paired Jacobsthal extremal problem, whose bounds straddle q^2." Class (iii) for the second sentence.
- e172. (6753-6756) "No field has a member that can enter a blocking state"; "No pair can combine into a blocking state."; "No triple can combine into a blocking state."; "No quadruple can combine into a blocking state; each level above the second adds nothing or makes the coincidences rarer." Each closed on kernel lemmas for single fields and on measured ratios for pairs, triples and quadruples.
- e173. (6757) "None coordinates gears across a window; a block needs a relation among one integer's residues modulo different gears, and there is none beyond size, so the question is whether a small integer can carry an adversarial residue vector - the free-configuration question."
- e174. (6759) "no verdict changes."
- e175. (6760) "The argument proves the infinite statement (open_columns_for_any_gears); the window statement needs the open run inside (q, q^2], and the guaranteed one sits at the product of the gears, beyond the carry wall." Class (ii).
- e176. (6762) "so the protection is not in the constraint's shape". Class (i): "killer configurations exist in the residue space from p = 17 on (every stretch from p = 37)".
- e177. (6763-6764) "a heuristic recorded as one. A proof needs a property separating the class of a prime of the gear set's own size from the killer classes"; "The six proved rules governing a kill do not forbid a dead stretch - the killer configurations of entry 100 obey all six - so a permanent-kill impossibility would be a seventh rule tying a prime's residues away from its stretch's killers, which the machine's interactions do not carry." Class (i) for the six rules (the killer configurations).
- e178. (6765) "an infinite dead run is an unending sequence of stretch handovers, each finite, which is the conjecture's negation." Class (iii).
- e179. (6768) "concept 3 closed - ... size structure plus the consecutive-prime residue correlation of Lemke Oliver and Soundararajan, a Hardy-Littlewood-type law outside the machine's rules." Class (iii).
- e180. (6769) "concept 1 closed ... The plan of attack is closed: plugs and interleave rest on a conjectural distribution law outside the rules, killer vectors on the run-length exponent, strays on the identity." Class (iii), with the measured "703 columns against a stretch of 1,027,452".
- e181. (6771) "so the location law does not protect the stretch - the runs are short everywhere, polylog against a span of exponent 1." Class (i): "18 against random 6 to 21 at 1009; 1 against 25 to 54 at 19997".

### f. LOOSE ENDS

- f43. (6638) "open: that this happens before q^2. Node R4.d.i.i.l."
- f44. (6642) "E > q measured to 20000" (stated as measured beside three proved items).
- f45. (6654-6655) "the fields account for every failure and do not yet say why the traces never cover the high-gear line"; "Open item splits: sub-machine leaves survivors; high gears' fields do not take them all."
- f46. (6677) "Open: existence of a passing h at the final flip, the same statement at every level."
- f47. (6690) "open statement isolated: a gap in the stripes of P_s at some t within the machine's reach."
- f48. (6692) "stack_one_mirror.py, pictures at 31, 37, span tables at 101 to 1999." No reading is stated on the line.
- f49. (6697) "except the column at twice the sum (50, 51 of 299) low in the window." Not named again in this stretch.
- f50. (6699) "the invariant's persistence is not proved."
- f51. (6727) "17 the one open hypothesis" (OneFlipOpen).
- f52. (6733) "The open content is then one sentence with no machines or windows in it: for every twin centre t, some j <= t-3 has t*j a twin centre."
- f53. (6737) "a certificate-friendly chain would search for a landing whose lower member minus one also factors."
- f54. (6751) "q = 29: still running in the background ... and is left to finish on its own". No result for the free-configuration search at 29 is given in this stretch.
- f55. (6763) "A proof needs a property separating the class of a prime of the gear set's own size from the killer classes."
- f56. (6770) "line 3 named as the Survival lemma".

### g. CONSTRUCTION ARGUMENTS

- g74. (6632) "below 2q painted = painted by the gears up to sqrt(2q), so the zone-start run is the sub-machine's run at phase k_0 and is bounded by its record". Stopped at: "the sufficient condition is the record route at the sub-machine; the prime phase is not special".
- g75. (6633-6634) Double teeth: "a record run is a near-exact tiling by double teeth"; the paint budget "gives R_5 <= 2, R_7 <= 8, R_11 <= 36". Stopped at 6634: "nothing from 13 on (2 sum 1/h exceeds 1)".
- g76. (6635-6636) "one gear never blocks a step (settled within three consecutive multiples)"; "settling in sequence costs the product of the settled gears, so two to five gears fit in the zone." Stopped at: "The joint step remains the open part."
- g77. (6637) "it leaves when a later gear strikes after the stride has passed the window and then cannot come back".
- g78. (6638) "kernel round 48 proves the clearing step and that such a walk reaches the first open column". Stopped at: "open: that this happens before q^2."
- g79. (6639) "A perfect one-flip rule would have to carry every gear, which the carry cap forbids inside the window."
- g80. (6642-6643) Spiral: "carried gears = divisors of A proved; E < 4q < q^2 proved". Stopped at 6643: "The endpoint carries exactly the divisors of the alternating sum and nothing else."
- g81. (6649) Primorial spiral: "lands inside the window ... (ceiling proved from A <= q and P <= q/2)". Stopped at "twin at 0.091, carried beyond the base 1.17".
- g82. (6652) "each gear forbids two classes of h computed from E ...; the high gears avoiding every class are exactly the hits". Stopped at: "existence of a passing h is the second-sieve statement".
- g83. (6656-6657) "The E-dependent band is the price of the landing ceiling"; "The band is forced by the window, not the spiral: E = -1 mod every gear up to sqrt q would need the primorial of sqrt q to divide E + 1, above q^2 once sqrt q >= 11."
- g84. (6658-6661) Field types on the landing line: "Order 2 = h and c both prime along t"; "order 3 is order 2 one level down, order j is the same descent repeated"; "a high gear's type alone (order at most 3, g^4 <= g c <= q^2 < g^4)". No stop line is stated; the thread moves to pairs at 6662.
- g85. (6677) "Alignment needed is only E = 5 mod 6, carried by 2 and 3 at every level; the machine's base gears no longer see column h." Stopped at: "Open: existence of a passing h at the final flip, the same statement at every level."
- g86. (6679) "on (q, 7q] the deciding rows are the gears up to sqrt(7q); each row paints two classes of h fixed by E_1". Stopped at: "the final flip from E_1 is the window statement of the machine of size about 2.6 sqrt q".
- g87. (6683-6686, 6689-6690) Descent: "open to the base by construction"; "the forbidden classes of t are +-(2 P_s)^{-1} mod g, fixed by the gear and P_s alone (no E), so the twin t list is the same for every machine sharing P_s"; "below the first gap every painter is a gear whose tooth sits exactly at t". Stopped at 6690: "a gap in the stripes of P_s at some t within the machine's reach."
- g88. (6691-6694) Stack: "a column 2mP - 1 is in layer g iff g | m"; "holes = twins exactly in span 0 at every base (exact by construction)". Stopped at 6694: "existence = a twin in (q, 2 P g_min - 1], the window statement; and it is a slot-by-slot scan."
- g89. (6701) "mirror walks reach exactly -1 + 2 G Z and guarantee openness exactly for the gears of G, G at most (q^2+1)/2 inside the window." Stopped there: "The loop's target as posed ... is closed by this theorem."
- g90. (6710) "the walk lands on the twin at the gear-7 step, carried there by the one-step lookahead (a candidate with options at the gear-5 step must be open to 5)."
- g91. (6711) "the free-regime lemma covers a fraction ln q/(ln q + 2) of the walk's steps ...; the tail cannot be collapsed into one flip (its mirror would be the primorial of q/4). The residual is one progression statement."
- g92. (6713) "carried gears times candidates is bounded by the window."
- g93. (6717-6718) "the stride count cancels: it multiplies candidates and strikes alike"; "after n steps the memory's smallest gear is at most the n-th largest, attained by descending order". Stopped at: "the cut is exactly where pigeonhole stops, and below it the survivor needs the strikes to overlap, which is the twin statement."
- g94. (6720-6721) "each gear's two teeth sit a fixed distance -2 s^{-1} mod h apart, fixed by the gear and the stride; only the pair's position moves with the column." Stopped at: "no forced gap follows, since the placements are the column's residues"; "The tail's placements are given, not chosen."
- g95. (6725) "the prefix spends window room on settling that does not survive the next line."
- g96. (6729) "a gear dividing the stride never strikes, every other gear strikes at k = +v and -v modulo h with v the inverse of 12 g - a symmetric pair about home."
- g97. (6730) "the pair (t-1, t+1) is in the window of every q with sqrt(t) <= q < t-1 - so the machines are covered by a chain of landings with each below the square of the one before". Stopped at 6732: "the certificate's length grows like log log X, so it verifies the construction rather than closing the open statement."
- g98. (6731) "a landing inside the window forces 2M <= q^2, so a mirror carries at most log2(q^2) gears and every other gear stays live ... logarithmic gain, geometric cost."
- g99. (6733-6734) "a gear dividing the landing cannot strike its multiples and the carried set grows along the chain". Stopped at 6733: "for every twin centre t, some j <= t-3 has t*j a twin centre."
- g100. (6738) "a mirror that fits the window always leaves a small gear live, so the free-regime hypothesis fails for every mirror". Stopped at: "the four mechanisms the machine has cannot force the step; a proof needs something outside that list."
- g101. (6740-6741) "divisibility is the machine's only lever on a gear"; "openness to a gear set depends only on the column modulo the product of that set, so a choice over gears up to X names a class of period X#. Both stop at about 2 log2 q gears".
- g102. (6743) "every residue class, of every modulus, contains columns whose lower member is composite ... Since every mechanism the machine has names a class ..., no mechanism can name a twin column".
- g103. (6744-6745) "for every finite gear set and every bound there are columns beyond it open to all of them"; "no column is open to every gear, since the member above 1 has a prime factor"; "alignment never removes a factor, it pushes it above the aligned set, and only the square-root rule converts that into primality, only below B squared."
- g104. (6748) "a gear strikes one class of a single number and two of a pair: free-regime cut n against 2n, reciprocal deficit log against log squared".
- g105. (6749) "a total kill is impossible by density (uncovered columns have density the product of (1-2/h) > 0, a union of classes mod the primorial), so any counterexample is local and is the run-length question."
- g106. (6752) "a top gear strikes a survivor only through the gear itself or the gear times one prime in (q/2, 2q)".
- g107. (6753) "lower:g reaches the smaller gears' survivors only at powers of g"; "a block needs the shares to stop overlapping, a many-body property no single field carries."
- g108. (6757) "five and only five: member coprimality ..., stacking bounded by size ..., joint strikes one class (..., CRT, so lattices carry no interaction), truncation (fixed by q's residues, the only source of deviation), and the cofactor recursion". Stopped at: "there is none beyond size, so the question is whether a small integer can carry an adversarial residue vector".
- g109. (6760) The owner's argument: "the longest open run is exactly the smallest gear less one and recurs at every common multiple." Stopped at: "the guaranteed one sits at the product of the gears, beyond the carry wall."
- g110. (6761) "for consecutive gears p < q a member in (p^2, q^2] divisible by q is q^2 or already struck by a gear at most p, so the arriving gear closes only its own square's column and every slot is decided by the gears up to its square root."
- g111. (6762-6764) "each stretch has one realisable vector, p's own"; "a gear strikes p^2 + a only if -a is a square modulo it". Stopped at 6764: "The six proved rules governing a kill do not forbid a dead stretch - the killer configurations of entry 100 obey all six".
- g112. (6765) "a dead run of a fixed gear set is shorter than the gears' product ...; from P = 17 the rigid runs are long enough for a twin-gear stretch, so position, not length, protects it - the run would have to start at p^2".
- g113. (6766-6767) "above p^2 and below p^3 a member no gear up to p strikes is prime, a prime square, or a product of two primes above p, so later gears never kill singly"; "the new gear plugs the base's holes only at p_2 times a prime at least p_3". Stopped at 6767: "position permits, length forbids, and the length is the exponent gap."
- g114. (6769) "a dead stretch is a struck run from the square at least as long as the stretch". Stopped at: "killer vectors on the run-length exponent".
- g115. (6770-6771) The owner's four-line argument: "lines 1, 2 proved, line 4 proved from line 3". Stopped at line 3, "the Survival lemma"; 6771 "the conjecture is that the pattern's struck run from the square's position is shorter than the span".

## Stretch 5: lines 6772-6856 (log 2026-09-19 to 2026-09-20: loop entries 110-123, nodes R5.d, R5.e, R5.f.i to R5.f.xxxiv.r)

### a. OBJECTS

- a150. SurvivalInf and the strong Survival (6773): "SurvivalInf (some stretch above every bound survives)"; "the strong Survival is Legendre-type for twins, strictly stronger".
- a151. The counter-machine M_G and abstract lines (6774-6775): "M_G with the twin lowers removed from the generators"; "abstract lines (multiplicative sets of fold survivors), gears = irreducibles"; "real_column (every j is a column)"; "Admissibility test: delete the open columns and rerun."
- a152. Two layers of a stretch and the plug run K(p) (6777): "base gears <= q^(2/3), top gears in (B, p] whose strikes are pinned products g x r with r prime"; "K(p), the longest run of consecutive base-open columns all plugged by the top layer".
- a153. Kill distance d(p) (6779): "least number of gears re-phased to strike every column, abandoned lone kills included".
- a154. Shift-rigid record (6781-6782): "every shift vector is a window position of the real pattern (CRT), so F_shift = F(M)".
- a155. Rung, locator in centre coordinates, canonical twin ladder (6789-6790): "the locator (small gears pre-cleared by a congruence on the offset, phases from s^2 mod g)"; "the canonical twin ladder from (5, 7)".
- a156. Sieve-form rung law and the index (6791, 6794): "first twin among the sqrt(s)-rough offsets at index ~4"; "index law i <= 4 ln P".
- a157. LadderHyp, the fixed-depth rung, NTH_61 (6797-6800): "critical path LadderHyp -> twins unbounded"; "the fixed-depth rung (depth 61, F exact)"; "NTH_61 = the twin analogue of Cramer's conjecture at N = s^2".
- a158. Universal clearance classes U_g and the rung forest (6801): "universal clearance classes U_g (offsets no gear strikes at any twin centre)"; "the rung graph is a forest with unique parents".
- a159. The (5,7) tree and the depth form (6803): "the depth form is the weakest hypothesis, in words: an infinite chain of twin pairs each between the squares of the preceding pair".
- a160. DepthHyp, ChainHyp, AlmostAll (6809, 6812): "chains of every finite length anywhere in the rung forest give twins unbounded"; "AlmostAll c delta eta (twin count >= X^(1-eta), exceptional rung-poor twin centres <= X^(1-delta))".
- a161. Product forest, ProductHyp, SixHyp (6815): "windows ((s-1)(t-1), (s+1)(t+1)) for twin centres s <= t"; "SixHyp (a twin centre within ratio 7/5)".
- a162. RegionHyp and WindowHyp (6820): "RegionHyp (a twin centre between every pair of consecutive prime squares) -> LadderHyp -> WindowHyp (a twin centre in [q, (q+1)^2) for every q >= 6)".
- a163. Parity-twisted sets Q and M' (6821).
- a164. Leaf ledger, dichotomy lemma, Euclid device (6822-6823): "leaf ledger identity r = |R_61| - T_61 + X_61"; "no consecutive leaves + no single rung -> chains of every length"; "a gear dividing the offset never strikes the lower member".
- a165. Chen ledger (6827): "T = |R_{s/3}| - N_semi".
- a166. Free covering route, CoveringHyp, MaxGapHyp (6830, 6832, 6834): "CoveringHyp (no two classes per gear cover the window of q)"; "MaxGapHyp (the machine's longest struck run of gears 5..q is shorter than the window of q)".
- a167. Gear-role composition law (6836): "36c*^2 - 1 = (36c^2-1)(36(2c)^2-1)^2 at c* = 3c(48c^2-1) (Chebyshev cube), G(c*) = G(c) + G(2c)".
- a168. The field proof draft, lemmas A-E (6837): "A, B, C1-C5, D1, E1 proved, E2-E4 the lemmas to establish, E4 = MaxGapHyp".
- a169. Holes, aligned hole pairs, G_k, the record sandwich (6839-6841): "a new record is old runs joined at the new gear's teeth"; "G_1(q) <= F(q') <= G_{2 ceil(F/q')}(q)".
- a170. S_t*(q), the thin band, (U') (6844-6845, 6856): "S_t*(q), the longest stretch of machine q with hole gaps >= (q'-1)/3"; "every window of q'^2/6 columns of machine q with more than 2 ceil(q'/6) holes gives E4(q') by the one-gear thin band".
- a171. Window count law (6850): "T(q') = T(q) - [q'+2 prime] + N(q^2, q'^2]".
- a172. The stretch in the products field (6851-6852): "base-open = twins + plugs"; "two-prime members are partitions of 2m (m from s to s^2/B)".

### b. EXACT LAWS

- b212. (6772) "the j_2 ladder (explicit 19, 17, 15, 8.04, non-explicit 4.266)"; "the layered lower bound j_2 >> x (log x)^3 makes the stretch-level survival FALSE in the free two-class model". Cited as "already on record".
- b213. (6773) Kernel proofs/OwnerArgument.lean, 0 sorries: "SurvivalInf ... proved EQUIVALENT to twins unbounded (survivalInf_iff_twins_unbounded ...; converse by the largest prime below the twin's square root and Bertrand)".
- b214. (6774-6775) Counter-machine: "every section fully struck (85 columns, 0 pairs at [49, 2809); 0 mismatches over 7,309 sections)"; Kernel proofs/CounterMachine.lean, 0 sorries: "square-root rule and twin-of-surviving proved for every line; ... the counter line (twin lowers removed from the generators) never survives any stretch."
- b215. (6777-6778) Plug-run law, measured: "K(p) ... is 3 to 4 ln(nb) (records 21 at 433, 24 at 2477, 32 at 5717)"; corrected: "no clustering - the record plug run 32 is below the whole-sample independent expectation 35.0"; independence law: "13 neighbour patterns and 12 distance buckets, all within 1.5 sigma of 0.6463 over 4.27 million columns".
- b216. (6779-6780) "under the rigid tooth pair, single-gear killers of a stretch exist only at p = 17 (gear 17) and p = 41 (gear 11), none to 3,000"; "kill distance exact by ILP to p = 109 - the stretches at p = 7, 11, 13, 19, 23, 31 are UNKILLABLE by any rigid re-phasing (open under every phase vector); from 37 on killers exist and the distance from the real configuration is d = twins/2 (0.33-0.67, mean 0.50, no drift)". Status "FACT".
- b217. (6781-6783) "33, 42, 57, 87, 90 at p = 23..41 all agreeing with the certified ladder"; Kernel RigidShift.lean (0 sorries): "window_realises_shift and shifted_pattern_is_window"; "runs 1, 4, 6, 10, 17, 24, 33, 42, 57, 87, 90, 102, 117, 144 at p = 5..53 (144 at 53 NEW, certified at window x = 1249461754311661376); F(59) in [161, 164]; F / (p ln p) rising 0.3 to 0.69".
- b218. (6784) "square-class (location-law) shift vectors kill stretches exactly where unrestricted ones do, p = 7..83 (ILP)".
- b219. (6785, 6790) "F({5..59}) = 160 exact (161 in the ladder's convention ...; 161 and 162 proved uncoverable by HiGHS), F({5..61}) >= 179 certified at x = 13169725611018917022346, 210 uncoverable"; "F({5..61}) = 179 exact (180, 181 proved uncoverable; 179 certified)".
- b220. (6786) "the certified record windows' start residues lie in the square class at 37 of 70 gears (0.529), no gear systematically avoided".
- b221. (6787) "adjacent stretches share phases exactly at the gears dividing (q-p)(q+p) (0-5 of them); detrended twin-density residuals of adjacent stretches uncorrelated (r = -0.02, p > 2000) and unshifted by the number of shared gears (1.004 to 0.997). FACT".
- b222. (6788) R5.f.i: "the first lane's three claims hold at every p from 37 to 19,997 - square-scale transfer ..., single-plug column in every stretch with every cofactor prime, near pairs with the separation law exact. FACT".
- b223. (6789) R5.f.iii: "contains a twin centre at every twin lower to 200,000 under the y-rule; clean rungs from P = 271; the exact-count ratio min 0.472 at P = 71. FACT."
- b224. (6790, 6793) Canonical ladder: "reaches a 417-digit twin lower in nine rungs, offsets 1, 4, 6, 77, 44, -829, 3605, 28145, -6965, ratio 6|j|/(ln P)^2 in [0.18, 2.9]"; "under the lane's rule reaches a 378-digit twin lower in nine rungs; ratio 6|j|/(ln P)^2 without drift; phase locks exactly at the gears dividing 6j. FACT."
- b225. (6791-6792) "the sieve-form rung law (first twin among the sqrt(s)-rough offsets at index ~4, max 34, never absent) holds to 10^5; steering by 35 from P = 2,383"; "base-struck runs at most 0.43 of 0.7 x ln x; base-open counts 2.25x the heuristic"; "first twin index mean 4.00, max 29 to 10^5, constant 24 refuted, geometric tail"; "A FACT, B OPEN in mechanism."
- b226. (6794) "index law i <= 4 ln P holds at all 8,168 twin lowers to 10^6 (max i/ln P = 3.29 at 646,421); square-phase eligibility exact; gear reuse at 0.41-0.49 of the crude independent estimate to 10^5."
- b227. (6795-6796) "steering does not lower the first-twin index (4.53 +- 0.21); no impossible block of 2, 3, 4 base-open offsets"; "the pigeonhole supply side of the index bound holds at every twin from s = 12,162 to 10^6, with eight small exceptions verified directly".
- b228. (6798-6799) Fixed depth 61: "first-twin index among the 61-rough offsets is 0.064 (ln s)^2 on average, flat by decade, max 0.598 (ln s)^2 (line 0.6 held by a hair); the candidate supply is unconditional at this depth"; "B = 0.0695 (ln s)^3 (maximum to 10^6 predicted 85-120, observed 107; no breach of 0.07 (ln s)^3)"; "path form added to the kernel".
- b229. (6800) "every twin lower's stretch holds a twin (8,168 twins, 0 failures); worst nearest-twin ratio 13.27 at P = 646,421; at least 3 twins per stretch from 41. The ladder hypothesis holds at every twin below 10^6."
- b230. (6801-6802) "universal clearance classes U_g ... exact to 61 with 0 violations, rung rate inside A_13 enhanced 3.21x; the rung graph is a forest with unique parents (identity 440 = 440 at 10^6)"; "the cyclotomic offsets j = +-c have identity-forced roughness at a quarter of all gears but enhancement 0.89 = the singular series' 0.878".
- b231. (6803, 6810) "conservation law - each gear strikes exactly two of every g consecutive offsets"; "the (5,7) tree enumerated to depth 3 (1, 2, 5, 182 nodes)"; "child counts of the 182 depth-3 nodes are Poisson about the twin-constant law (std 0.0092 = 1/sqrt(T)); no excess variance."
- b232. (6804, 6806-6808) Depths 4 to 8, measured: "the offset ratio (max 10.6), the 61-rough index (max 430 against the cube ~1,850) and the sqrt(s)-rough index (mean 5.8, max 24)"; "mean is 205 against the law's 203, max 894 against the cube ~11,000"; "(854 vs 928; 3,959 vs 3,710)"; "depth 8 (seven nodes, 400-digit members): every node has a rung; index mean 23,140 against the law ~15,000 (+1.4 SE) ...; the index laws hold from 10^2 to 10^200."
- b233. (6809, 6812-6814) Kernel: "twins_unbounded_of_chains"; "DepthHyp -> ChainHyp"; "LadderAlmostAll.lean (0 sorries, standard axioms)"; "LadderShortInterval.lean (0 sorries, standard axioms) - a twin pair in every (x, x + x^theta] with theta <= 1 - 1/e gives every large twin centre an exponent-e rung"; "LadderInfinite.lean - the (5,7) rung tree is infinite iff it has a node at every depth (no Koenig) ...; 0 sorries."
- b234. (6815-6816) Product forest: "exactly three roots (6, 12, 18) to 10^6, never empty over 20,100 pairs; kernel LadderProduct.lean: LadderHyp -> ProductHyp -> twins unbounded, SixHyp ... -> ProductHyp. Consecutive-product windows generic (0 empty of 462)"; red lane: "multiplier-6 windows never empty (min 2 at 6, 12, 18); the multiplier-6 family does not cover u = 138 (needs (12,12)); r_p = p(p^2-6p+10)/(p-2)^3 exact, K = 0.823103, residual z = -1.73 inside Poisson."
- b235. (6817-6818) "inherited local factor identically 1, no slope on omega(6j) or j mod 30 ...; sub-Poisson spread 0.82 matched by non-stretch windows 0.79"; "dispersion index of twin counts in windows x^delta falls 0.926 -> 0.742 from delta 0.3 to 0.7".
- b236. (6819-6820) "3,398 regions between consecutive prime squares to 10^9, none empty; the gap-2 regions (twin stretches) carry the smallest counts and ratios (0.573 at p = 29)"; Kernel LadderRegion.lean (0 sorries).
- b237. (6821) "Index law to 10^7: max 0.6885 (ln s)^2 at s = 5,042,928, the 0.6 line breached as a geometric tail predicts, the cube envelope holds."
- b238. (6822-6824) "gap A-2 (big gears strike the s/3-rough columns fewer times than their number, 256 vs 100 at 10^4)"; Kernel LadderDichotomy.lean; Kernel LadderEuclid.lean; audit: "no vacuous, subtraction, endpoint or direction defects; ... chainHyp_of_path, chainHyp_of_ladderHyp_above ...; twins_unbounded_of_windowHyp and lower_member_rough_upto added."
- b239. (6801-6802, 6825-6826, 6828, 6843) Records: "F(67) >= 213 certified"; "F(67) in [213, 217]"; "F(67) = 213 EXACT (two-class covering record for the gears 5..67; 214 and 215 uncoverable in 9,981 s and 11,285 s); increment 34 from F(61) = 179; F/(p ln p) = 0.756"; "F(71) in [222, 259]"; "F(71) in [229, 259] (run convention 229)".
- b240. (6826) "both dichotomy hypotheses hold to 10^6 (minimum 3 rungs from s = 42)."
- b241. (6827) "the Chen ledger T = |R_{s/3}| - N_semi exact at 118 twin centres to 5000; rough columns are about 60% rungs, 40% large-semiprime columns (share 0.28-0.67)".
- b242. (6829) Literature register, as stated on the line: "maximal twin gap 35,640 at 7 x 10^16 so SixHyp/LadderHyp hold to 10^16".
- b243. (6830, 6832-6834) "OEIS A072753 < window at every known q <= 73, tightest 24 vs 26 at q = 13"; Kernel LadderCovering.lean (0 sorries); Kernel LadderMaxGap.lean; "the rigid F table beats the window by 2.5x or more at every computed q <= 67".
- b244. (6836) "G(c*) = G(c) + G(2c), 0 violations to 3000".
- b245. (6838) "E2 PROVED - F({g,h}) = 4 iff {5,7}, 3 iff one of them is 5 or 7, else 2 (tooth distance inv3 = +-2 only at 5, 7); exact to 101, 0 violations; ... initial segments F = 1, 4, 6, 10, 17, 24, 33 (run convention) for p = 5..23."
- b246. (6839-6841) "E3 exact - ... (h <= 2 ceil(F/p) holes filled, 1-3 observed), F(q') <= (h+1)F(q) + h"; "the record recursion verified exactly for q' = 7..23"; "aligned pairs 3-5x rarer than (2/q')^2"; "aligned hole pairs = the hole-gap census at inv3 and q'-inv3 divided by q' (exact by CRT); the record sandwich G_1(q) <= F(q') <= G_{2 ceil(F/q')}(q) proved and exact at every step 7..23 (equality F(q') = G_1(q) at 11, 13, 19)".
- b247. (6842, 6844-6846) "E4c proved - in a covered window of q' the interior hole gaps of machine q are at least (q'-1)/3 ... and alternate between two residues"; "E4d proved - F(q') <= S_t*(q) ...; ratios S_t*/window 0.39-0.73 on 5..23, no fall yet"; "thin-band bound proved from the shapes - F(19) <= 42, F(29) <= 89 with one top gear"; "residue-collapse census exact (14 of 14 checks)".
- b248. (6847-6848) Kernel LadderFields.lean "E1, E2 (4 / 3 / 2 with the {5,7} exception), E4c, the sandwich upper half and the thin-band bound, 0 sorries"; Kernel LadderWidening.lean "Lemma B (widening, twin slots persist) and the sandwich's lower half".
- b249. (6849-6850) "F(q') <= q'(F_T + 1) proved, vacuous"; "origin square lemma proved (the next gear fills only the square column among old holes, 75 pairs verified) and the window count law T(q') = T(q) - [q'+2 prime] + N(q^2, q'^2]".
- b250. (6851-6853, 6855-6856) Products field, measured: "plugs share 0.63-0.81 at B = sqrt(2s), P_2 dominant"; "(exact, 74 centres)"; "plug share law 1 - 0.79 ln^2 B/ln^2 s verified"; "worst-window hole share 0.87 at scale B^2, 0.7 at B^2/3, 0.43-0.64 at B^2/6 where the worst window keeps 4-8 holes for B <= 23"; (U') "verified 19, 23, 29".

### c. UNEXPLAINED REGULARITIES

- c73. (6777) "the record plug runs use distinct top gears from the whole layer (32 of 32 at 5717), each once."
- c74. (6780) "the stretches at p = 7, 11, 13, 19, 23, 31 are UNKILLABLE by any rigid re-phasing"; "d = twins/2 (0.33-0.67, mean 0.50, no drift)".
- c75. (6783) "from p = 37 the record exceeds most stretches, so the pattern has fully struck windows longer than the stretch and the squares are never at them."
- c76. (6788) "single-plug column in every stretch with every cofactor prime".
- c77. (6789) "contains a twin centre at every twin lower to 200,000 under the y-rule".
- c78. (6790, 6793) "ratio 6|j|/(ln P)^2 in [0.18, 2.9]"; "without drift".
- c79. (6791-6792, 6794) "never absent"; "first twin index mean 4.00, max 29 to 10^5 ... B OPEN in mechanism"; "index law i <= 4 ln P holds at all 8,168 twin lowers to 10^6".
- c80. (6798-6799) "0.064 (ln s)^2 on average, flat by decade"; "no breach of 0.07 (ln s)^3".
- c81. (6800) "every twin lower's stretch holds a twin (8,168 twins, 0 failures) ...; at least 3 twins per stretch from 41."
- c82. (6804-6808) "every node has a rung"; "the index laws hold from 10^2 to 10^200."
- c83. (6815-6816) "exactly three roots (6, 12, 18) to 10^6, never empty over 20,100 pairs"; "multiplier-6 windows never empty (min 2 at 6, 12, 18)".
- c84. (6819) "3,398 regions between consecutive prime squares to 10^9, none empty".
- c85. (6826) "both dichotomy hypotheses hold to 10^6 (minimum 3 rungs from s = 42)."
- c86. (6830, 6834) "OEIS A072753 < window at every known q <= 73, tightest 24 vs 26 at q = 13"; "the rigid F table beats the window by 2.5x or more at every computed q <= 67".
- c87. (6839) "the old runs used are well below the old record".
- c88. (6841) "equality F(q') = G_1(q) at 11, 13, 19".

### d. OWNER'S WORDS

- d122. (6774) "the owner's line 3 against the record's counter-machine". What happened: "So SurvivalInf does not follow from the mechanics; a proof must use the line's completeness (every j is a column) in a way that is neither a free-phase cover nor a count."
- d123. (6820) "the owner's window statement is a kernel consequence of the ladder." (RegionHyp -> LadderHyp -> WindowHyp, kernel LadderRegion.lean.)

### e. CLOSINGS

- e182. (6772) "the layered lower bound j_2 >> x (log x)^3 makes the stretch-level survival FALSE in the free two-class model, so any proof at the stretch must use the rigid configuration; the window form (exponent 2) is the free-compatible one and is where parity blocks sieves." Class (iii).
- e183. (6773) "Entry 110's domino-cost program withdrawn: the stretch is longer than every gear, so the loaded record rule's tail is empty and the rule reduces to the survival statement itself. Five reformulations now on record, each equivalent or stronger; none lowers the weight." Class (ii) for the withdrawal.
- e184. (6774-6775) "So SurvivalInf does not follow from the mechanics"; "Survival is independent of the mechanics of striking; the only difference between the lines is real_column". Class (ii), kernel CounterMachine.lean, with the instance "(85 columns, 0 pairs at [49, 2809)".
- e185. (6776) "a table of seven angles each closed on record (cover/run bound, rigid record tools, mechanics alone, analytic, chain, pins, bilinear switching)". The reasons are not on the line.
- e186. (6778) "correction to 115 (no clustering ...)"; "The two layers of a stretch do not interact; survival is carried by independence, the sieve's picture on the rigid teeth." Class (i) for the clustering ("32 is below ... 35.0"); the last phrase is class (iii).
- e187. (6779) "(the record's p = 29 killer was a free two-class tooth)"; "base case d >= 1 is the conjecture". Class (iii) for the second.
- e188. (6784) "the location law removes no killer. DEAD as protection." Class (i), "p = 7..83 (ILP)".
- e189. (6786) "Prediction (no relation) held; DEAD." Class (i): "37 of 70 gears (0.529)".
- e190. (6787) "raw r = 0.92 was the 1/(ln p)^2 trend, a confound in the pre-registration."
- e191. (6791) "progression form DEAD as stated; forced offsets closed." No instance on the line; class (v) at this line.
- e192. (6792) "constant 24 refuted". Class (i): "max 29 to 10^5".
- e193. (6796) "the reuse deficit was the statistic (sum C(k,2) = 2,057 vs 1,929 expected, +6.6%)"; "the remaining hypothesis stated in the literature's words (twin pair between P^2 and (P+2)^2, or in [s^2 - H, s^2 + H] with H ~ N^(1/4) log N)." Class (iii) for the second.
- e194. (6799) "NTH_61 = the twin analogue of Cramer's conjecture at N = s^2 (interval 0.38 (log N)^3) ...; depth cancels; the reduction is complete". Class (iii).
- e195. (6801-6803) "neighbour-forced phases carry no rung information"; "parenthood and child counts are generic (the twin constant)"; "enhancement 0.89 = the singular series' 0.878 - no gain"; "conservation law - each gear strikes exactly two of every g consecutive offsets, so offset selection cannot raise the expected rung count". The last is class (ii) as stated; the others are measured, with the label "the singular series".
- e196. (6805) Contradiction lane: "a leaf of a finite (5,7) tree is exactly sieve data ..., violates no exact law, is untouched by every proved theorem (BHP silent - the stretch is shorter than N^0.525; Legendre open even under RH; parity applies in full)". Class (iii).
- e197. (6811) "the pointwise/almost-all line falls between DepthHyp and ChainHyp; no primes-only hypothesis reaches any form." Class (iii).
- e198. (6815) "Near-gear confinement refuted as stated, corrected k-rule is the difference-of-squares families again (rediscovery, closed)."
- e199. (6817-6818) "the forest is exactly residues"; "(Montgomery-Soundararajan shape; stopped as known)". Class (iii) for the second.
- e200. (6821) "every exact law on the record (...) holds equally for the parity-twisted sets Q and M'; only 'the members of a twin centre are prime' separates the twins"; "the 0.6 line breached as a geometric tail predicts". Class (ii) by constructed sets for the first; class (i) for the 0.6 line ("max 0.6885 (ln s)^2 at s = 5,042,928").
- e201. (6822) "the same ledger fails in the square window."
- e202. (6826) "correction: the Euclid device is the universal clearance class j = 0 (lower member) in kernel form, not a new primality-using law".
- e203. (6827) "two placed numbers refuted." No figures on the line.
- e204. (6828, 6843) "the L = 241 ILP killed for memory after 3 h"; "before the system killed it for memory". Stopped by the machine, not by a result.
- e205. (6829) "no twin-pair result in any short interval, not even almost all; Chen pairs at theta 0.97, bounded gaps at theta 0.525, GEH gives 6 (parity-optimal)". Class (iii).
- e206. (6831, 6833) "CANDIDATE - the one route whose wall is not parity"; then "Iwaniec's P^2 is the linear sieve's limit s = 2, not the large sieve; two classes give only P^4.27 (beta_2 = 4.266); the covering route's wall is parity in covering clothes - 'not parity' withdrawn". Class (iii).
- e207. (6835) "REDISCOVERY: the covering route is the project's rounds 21-27 line (docs/covering-bound-route.md, Ladder.lean's (D) ladder, novel j2-upper-bound with the beta_2 ceiling and Ziller-Morack Conjecture 6, j2-lower-ladder); the standing rule to grep docs/novel first was not followed; closed as a route, kernel files kept as the general form of the (D) step." Closed as a repeat of an earlier closed line.
- e208. (6836) "no route whose first step is not a sifted-set bound; every candidate traced to one; ... upward only, not a route."
- e209. (6845, 6849) "vacuous with a two-gear band"; "F(q') <= q'(F_T + 1) proved, vacuous (F_T is F's size); the form re-encodes the joint alignment; step 1's shape routes exhausted at the same point as 5a and 5b."
- e210. (6850) "the field programme meets RegionHyp; the lemma left is a twin between consecutive prime squares." Class (iii).
- e211. (6851-6853) "Chen's switching frame at a level where the stretch has no lower-bound sieve"; "the products field of the stretch is Goldbach"; "the base/plug comparison has no admissible level (base lower bound only below s^0.234, plug constant e^gamma at level x^1/2); the lemma's exact obstruction in the products frame." Class (iii).
- e212. (6854) "region lemma = uniformity (a) + EH-level plug bound (b); the field draft is complete with the one lemma open in four exact forms." Class (iii).

### f. LOOSE ENDS

- f57. (6776) "a proof must be a use of the line's completeness that dies when the open columns are deleted and is neither cover nor count."
- f58. (6777) "next probe: whether consecutive plugs share the prime cofactor r." Not named again in this stretch.
- f59. (6788) "the lane is lifting claim 1 to the level where it is used."
- f60. (6792) "A FACT, B OPEN in mechanism."
- f61. (6797) "the serious flag that the candidate supply is conditional on a run bound F(x) < 2x^2/3"; "six-rung Pratt certificate to a 48-digit twin centre building."
- f62. (6805) "the route's one asset is the existential-per-level form (twins in the union of a level's stretches)."
- f63. (6822) "gap A-2"; "Six-window ledger closes SixHyp for t >= 10^15 under a per-gear discrepancy bound".
- f64. (6826, 6828, 6843) "bisection continuing"; "F(71) in [229, 259]".
- f65. (6837, 6854) "E4 = MaxGapHyp"; "the field draft is complete with the one lemma open in four exact forms."
- f66. (6844) "ratios S_t*/window 0.39-0.73 on 5..23, no fall yet; E4 = S_(q'/3)(q) < q'^2/6."
- f67. (6856) "(U') asks q/3 holes against a mean of q^2/(2.4 ln^2 q)."

### g. CONSTRUCTION ARGUMENTS

- g116. (6772) "the layered lower bound j_2 >> x (log x)^3 makes the stretch-level survival FALSE in the free two-class model, so any proof at the stretch must use the rigid configuration". Stopped at: "the window form (exponent 2) is the free-compatible one and is where parity blocks sieves."
- g117. (6773) "the stretch is longer than every gear, so the loaded record rule's tail is empty and the rule reduces to the survival statement itself."
- g118. (6774-6775) "M_G ... has every striking mechanic (dilation, hand-up, square-root rule, one least factor per composite, both classes at every scale) and every section fully struck ... So SurvivalInf does not follow from the mechanics; a proof must use the line's completeness (every j is a column) in a way that is neither a free-phase cover nor a count."
- g119. (6777-6778) Two layers: "top gears in (B, p] whose strikes are pinned products g x r with r prime". Stopped at 6778: "The two layers of a stretch do not interact; survival is carried by independence".
- g120. (6781-6782) "CRT: every shift vector is a window position of the real pattern ... The re-phasing adversary never leaves the machine."
- g121. (6783-6784) "from p = 37 the record exceeds most stretches, so the pattern has fully struck windows longer than the stretch and the squares are never at them." Stopped at 6784: "the location law removes no killer. DEAD as protection."
- g122. (6787) "adjacent stretches share phases exactly at the gears dividing (q-p)(q+p)". Stopped at "uncorrelated (r = -0.02, p > 2000)".
- g123. (6803) "each gear strikes exactly two of every g consecutive offsets, so offset selection cannot raise the expected rung count".
- g124. (6823) "a gear dividing the offset never strikes the lower member (it would divide a twin prime), strikes the upper iff it divides s^2 + 1". Stopped at 6826: "not a new primality-using law".
- g125. (6830) "if two free classes per gear cannot cover the q^2/6 columns of the window of q ..., the window holds a twin by the square-root rule alone". Stopped at 6833: "two classes give only P^4.27 (beta_2 = 4.266); the covering route's wall is parity in covering clothes".
- g126. (6838) E2: "F({g,h}) = 4 iff {5,7}, 3 iff one of them is 5 or 7, else 2 (tooth distance inv3 = +-2 only at 5, 7)".
- g127. (6839-6841) "a new record is old runs joined at the new gear's teeth (h <= 2 ceil(F/p) holes filled ...)"; "alignment needs the hole gap to equal inv3 mod q' exactly". Stopped at 6841: "E4 = the overlap statement - the new gear's teeth never fill all holes of a window of length q'^2/6."
- g128. (6842, 6844-6845) "in a covered window of q' the interior hole gaps of machine q are at least (q'-1)/3 (tooth distance inv3 = (q'+-1)/3 or (2q'+-1)/3) and alternate between two residues; a covered window is a sparse-hole stretch of density at most 3/q'." Stopped at 6845: "vacuous with a two-gear band; E4 = the overlap statement."
- g129. (6848) "a single hole is always alignable, by periodicity and CRT".
- g130. (6850) "the next gear fills only the square column among old holes". Stopped at: "the lemma left is a twin between consecutive prime squares."
- g131. (6851-6853) "base-open = twins + plugs ...; the region lemma is the comparison plugs < base-open". Stopped at 6853: "the base/plug comparison has no admissible level".
- g132. (6856) "every window of q'^2/6 columns of machine q with more than 2 ceil(q'/6) holes gives E4(q') by the one-gear thin band". Stopped at: "(U') asks q/3 holes against a mean of q^2/(2.4 ln^2 q)."

## Stretch 6: lines 6857-6899 (log 2026-09-21 to 2026-09-27: node R5.f.xxxv, the range line, to the end of the file)

### a. OBJECTS

- a173. T, the twisted machine, tiers, the tower (6857): "one gear of T reads q's cycle re-indexed by g (twisted machine)"; "the twins of each tier of the range are exactly the openings of the tier-root machine (13 / 167 / 173 at q = 13)".
- a174. Copies of the known opening (6858): "the known opening's copies k P_L (k < q)".
- a175. Machine 5 as the cycle, copies, overlay gears, the range (6859): "machine 5 as the cycle, overlay every gear above 5: overlay gear g strikes copies (30k-+1) at k = +-30^-1 mod g (two classes, distance 15^-1 mod g)"; "every range (q, q#]".
- a176. Lap machine, lap window, lap record (6860): "lap machine 7..q on the copies 30k+-1 has an open lap in its window (q/30, q'^2/30)".
- a177. Holes, doublers, the hole machine, the staircase (6861-6862): "gear 7 cuts adjacent lap pairs every 7 laps with 5-lap holes; a run is 7's pairs with holes filled by 11..q (doublers only 11, 23, 29, 31, 59, 61)"; "gear 13 is the holes' adjacent gear (ten consecutive holes as a staircase)".
- a178. Centre of the lap period and the central run (6864): "lap at offset j/2 struck by g iff g | 15j-+1; centre pair always 7's adjacent pair".
- a179. Hole words, the word solver, waste (6868, 6871-6873): "five holes per class at step 7^-1 with positions 5..1 ..., palindromic under the lap mirror"; "waste exactly 0, 1, 2 in every record run".
- a180. Clash rule, dead block, double-window lock, chain ladder (6874): "the dead block of three silent holes needs four gears twice over".
- a181. Blocks on the full opening set (6876-6877): "machine 5 leaves three open classes (n = 0, 2, 3 mod 5)"; "gear 5 cuts blocks of three"; "F(q) = 5 x chain + ends".
- a182. Leg rule on blocks and the bridging set (6878): "g strikes two blocks D apart iff g divides one of 5D +- 1, 2, 3 or 15D +- 1, 2, 4, 5, 7, 8, 10 (plus 7 when 7 | D)".
- a183. Dead-pair reduction, orphan law, N(k), k_max, K, k_req (6879, 6881): "chain(q) <= 7 k_max + 7 with k_max = max{k : N(k) <= pi(q) - 4}"; "the lemma at q is exactly K(pi(q)-4) < k_req(q)".
- a184. The range object restated, Path A and Path B (6885-6886): "laps (30k +- 1), overlay every gear above 5 below sqrt(q#)"; "Path A is EXACTLY the window statement at the cut isqrt(q#)".
- a185. Congruence-locator closure, squaring law, supply law (6886): "a class silent against [7,X] has modulus divisible by X#/30, so it certifies at most one lap, inside the window"; "the squaring law j^2 = a_g^2; the supply law (dropping p multiplies live copies by p - 2, not p)".
- a186. Acting, the blame map, the c_g family (6887): "acting is cofactor order (the gear is the smaller factor of its leg)"; "a total blame map b(j) = lpf(30j-1)".
- a187. Shelves, missed copy, revealed copy, cofactor spokes (6888): "missed-copy law with reciprocity reach per leg; own-shelf silence"; "cofactor spokes {1,7,11,13}".
- a188. Hand-off chain, escape classes, inert set (6889): "the revealed gears form an infinite chain with g_{i+1}^2 + B <= (g_i^2 + A)#".
- a189. The derived machine (6890): "(0/2/4-class strikers, quartic pair rule, special strikers)"; "top live row lambda(g)"; "sharing law S(D) and privacy H(w)".
- a190. Copy map J, live anchors, tower limit (6892): "tower limit as a digit shift on {1,4,11,14}^N with fixed points 1 and 29".
- a191. Node chain, Gain and Loss, mirror height split (6893-6895): "RANGE <=> reach from 29 unbounded"; "not-Range iff Loss empty and unstruck survivors lie in Gain"; "Gain = (S_Q minus S_Q*) in the high half".
- a192. Generality ledger and the wall inequality (6896-6897): "the wall nextprime(X)^2 < X# for X >= 7".
- a193. K, the keystone (6898): "K (every twin node s >= 29 has its next twin below s#)". Stops named at 6899: "(*)+, W2, H3, H_t, T"; "W_E0, W_c".

### b. EXACT LAWS

- b251. (6857) "two per run only at the leg distances, bound 3F+4; pairs of large gears coincide on four residues mod gg'; a run needs mu_T(w) gears". No status word.
- b252. (6858) "the known opening's copies k P_L (k < q) hold no twin at q = 43, 71, 79, 113; the family has about 3 ln^2 q / q twin copies".
- b253. (6859-6860) Measured: "every range (q, q#] to q = 79 holds a twin copy, the first at k = 1, 2 or 5"; "an open lap in its window (q/30, q'^2/30) for every q <= 300 (first open lap k <= 14); lap records 2, 4, 5, 7, 12, 18 for q = 7..23".
- b254. (6861-6862) "leg rule on laps g | D, 15D-1 or 15D+1"; "each class of gear g hits five of every g holes in a progression with step 7^-1 mod g, positions descending"; "longest chain of filled holes 0, 1, 2, 3 at q <= 17, 19, 23, 29; lap record 25 at q = 29 = 15 + 8 + 2."
- b255. (6863-6865) "Q1-Q6 carry to the laps (30 for 6, 15 for 3); mirror k -> -k fixes every class pair"; "central run 4 / 10 / 16 / 34 laps for q = 11..17 / 19..37 / 41..113 / 127; at q = 11 the record is the central run; origin always open, centre always struck"; "centre run vs record (laps) 4/4, 4/5, 4/7, 10/12, 10/18, 10/25 for q = 11..29".
- b256. (6866-6870) "staircase rule - gears other than 13 hit at most one of three consecutive holes per class; chains of 13 holes need 8 gears (q >= 41)"; "all 14 observed holes obey; one 2+2 seen (q = 37, 11 with 23 at p = 3)"; "forced fills confirmed exactly at q = 19 (11 doubles in every filled hole) and q = 23 (11 in a 3-window in 34 of 36 chains); word bound 1, 2, 5, 7, 10, 15, 28 for q = 19..43, no bound from q = 47"; "q = 19 filled holes = 12 diagrams x 8 CRT classes".
- b257. (6871-6872) "word solver reproduces the lap records 2..25 for q = 7..29 with no scan and gives 31 laps at q = 31 (new exact); record/window on laps 4/5 .. 31/45"; "all record runs - 4, 22, 2 per period at q = 19, 23, 29, mirror-closed; waste exactly 0, 1, 2 in every record run; ends on 13 or 7; no single gear stops a run."
- b258. (6873) "the forced-gear rule: gear g must strike any run longer than g - d_g."
- b259. (6874-6875) "clash rule 11 vs 13 (20 of 143 residues, every phase pair clashes at m = 9); 13 plus two doubles each runs at most 2 holes"; "the double-window lock proves chain 3 at q = 29 and 4 at q = 31 from the words; chain ladder 1, 2, 3, 4, 5, 6, 8, 9 for q = 19..47 against window 2.52..13.38 holes"; "every chain-ladder entry constructed explicitly by an independent set-cover search".
- b260. (6876-6877) "measured 2.7 times tighter on every q from 7 to 31"; "ONLY gear 7 can double (positions 1, 2 at b = 4 mod 7), every gear from 29 up misses neighbouring blocks; chain ladder 0, 1, 1, 3, 4, 6, 8, 11 for q = 7..31 against window 4.0..45.6 blocks (ratio 0.10 to 0.25); F(q) = 5 x chain + ends confirmed".
- b261. (6878) "leg rule on blocks PROVED ...; checked against direct search to gear 500 for D = 0..12; the bridging set is finite and independent of q, and a gear above 15m - 5 puts at most one cell into a chain of m blocks."
- b262. (6879) "the orphan law (verified from columns to gear 2000) gives N(1) = 4"; "measured N = 4, 5, 6, 7, 8, 9, 10, 10, 11, 12, 12 for k = 1..11; q = 53 needs only N(16) >= 13. Chain ladder extends to 17 at q = 37."
- b263. (6881) "N exhaustive to k = 14 (4, 5, 6, 7, 8, 9, 10, 10, 11, 12, 12, 12, 13, 14) and N(k) >= 15 for k >= 18 (cut-free)".
- b264. (6882) "the q-free statement lives with 210k + 79 in place of 210(k+1), the reduction proved; the two-cells-in-an-m-window rule is now a theorem (g <= 15m - 5) and contains the orphan law's gear list; the doubler pool is frozen at 11, 13, 17, 19, 23 forever with longest doubled run exactly 6."
- b265. (6883) "K(14) = 14 exactly - N(15) = 15 proved by twelve cut-free exhaustive cases and re-decided by a second engine. The margin k_req - K runs 2, 4, 4, 4, 6 at q = 43..61 and is WIDENING. Surplus N(k) - k is 0 from k = 12 through k = 15."
- b266. (6884) "N(k) <= 574 + k/2 for every k; N(100) <= 49, N(200) <= 70"; "N(k) >= 3.23 sqrt(k) for k >= 23, constant sharp at q = 109, reduction effective and unconditional. Skeleton S1-S7, S9 proved; S8 open"; "the square-root rule fails at exactly one column of the closed window, 6n+1 = q'^2, verified q = 7..113"; "k_req(61) = 21, not 20."
- b267. (6885-6886) "(2 to 5 tiers at q = 5..89, growing like log q)"; "path B is FALSE (the three offsets of the 2,3,5 cycle are one pattern in three positions, exact translates by -e x 5^-1)"; the congruence-locator closure, the squaring law and the supply law, stated as "NEW".
- b268. (6887) "PROVED: acting is cofactor order ...; the first-strike law (k0 = min(u, 30-u) in {1,7,11,13}, every gear strikes below its square except 7 and 11); the exact separation law with four slopes by p mod 15; the fibre value is always a square so no quadratic character gates striking; THE BARRIER ...; the MACHINE-GEARS-ONLY THEOREM (some copy of the range is struck by no gear at or below q, verified q = 7..17); the c_g family; the symmetry closure; complete own-shelf silence."
- b269. (6888) "PROVED: missed-copy law with reciprocity reach per leg; own-shelf silence as a theorem with the deferral law; silent runs <= 2; cofactor spokes {1,7,11,13} ...; survivor classes, their stabiliser and the (p-2)-to-1 refinement by the next gear; gears above q refine and never delete a class; gear-pair joint classes."
- b270. (6889) "Path A PROVED: exclusion tables and independent characters, escape classes non-empty at every finite level, the hand-off equivalence (...; 327 hand-offs hold below 200,000), the neighbour kill rule h | d^2 + A', dormancy, Pell recurrences of the inert set."
- b271. (6890) "c_g revealed iff g in the escape classes up to its top live row lambda(g) > 2g/3; RANGE <=> chain over all revealed copies, each serving [sigma(p+2), p); monotone slack; comb structure of the stretch field; sharing law S(D) and privacy H(w)."
- b272. (6891-6892) Kernel: "RangeCopies, RangeLocator, RangeMissed, RangeHandoff, 0 sorries, reviewer-checked, including range_implies_unbounded"; "kernel batch 2 (missed-copy reveal rule, the copy map J, chain => range => unbounded twins, all 0 sorries)"; "the derivation operator is idempotent with D the least fixed point".
- b273. (6893-6895) "total blame iff every copy's least prime factor is a machine gear or acts; joint redundancy of non-acting strikes; translate/phase bijection with C_7^free and C_11^free empty"; "kernel batch 3 (region law via minFac, centre law, the twin-node reach chain: RANGE iff every node good iff reach from 29 unbounded)"; "kernel batch 4 (acting pair law, mirror pair legs/shared striker/height split, range-window blame form)"; "runs of 5, 6, 7 at q = 89..293".
- b274. (6896-6897) "18 general kernel entries (RangeGen1-5 new: height split, Gain, mirror under acting, total-blame anatomy, acting vs acting-free, all for every q), general scratch-Lean results ..., 11 claimed-general items with their gaps, 43 refuted-as-general with counterexamples"; "the wall nextprime(X)^2 < X# (X >= 7), near-kill windows and top-band law now kernel theorems; C7 (M(G) >= G'^4), C8 (below-square count), C11 (mod 15d), C12 (twin strikers) proved for every q/g; X10 strict increase proved only under Legendre; C1E reduced to the top gear per side."
- b275. (6898-6899) "range_proof.md written: Lemmas 1-28 proved, final theorem conditional on K"; "N1-N28 general statements proved by argument; range_proof.md 4.10."

### c. UNEXPLAINED REGULARITIES

- c89. (6859) "every range (q, q#] to q = 79 holds a twin copy, the first at k = 1, 2 or 5."
- c90. (6860) "an open lap in its window (q/30, q'^2/30) for every q <= 300 (first open lap k <= 14)".
- c91. (6864) "origin always open, centre always struck."
- c92. (6872) "waste exactly 0, 1, 2 in every record run; ends on 13 or 7; no single gear stops a run." (The waste prediction built on it is refuted at 6873.)
- c93. (6877) "chain ladder 0, 1, 1, 3, 4, 6, 8, 11 for q = 7..31 against window 4.0..45.6 blocks (ratio 0.10 to 0.25)".
- c94. (6883) "The margin k_req - K runs 2, 4, 4, 4, 6 at q = 43..61 and is WIDENING. Surplus N(k) - k is 0 from k = 12 through k = 15."
- c95. (6884) "supply-constrained LP flattens at 11.77 while the integer optimum is 16 - the growth is integral."
- c96. (6889) "327 hand-offs hold below 200,000"; "NOT ESTABLISHED: the hand-off chain is infinite."

### d. OWNER'S WORDS

- d124. (6882) "counterpoint pass on the owner's instruction - NINE OF TWELVE refutations were wrong or partly wrong." What happened: the N(15) certificate reinstated, the q-free statement kept "with 210k + 79 in place of 210(k+1)"; "Method now derive-refute-defend-adjudicate."
- d125. (6885) "DRIFT CORRECTION on the owner's instruction - the manager swapped the range statement for the window statement at node c.xvi without flagging it, so c.xvii to c.xxiv are window work." What happened: "Active line returns to the range"; 6886 "the range answered."
- d126. (6896) "generality ledger on the owner's rule". Followed: the ledger with "18 general kernel entries ..., 11 claimed-general items with their gaps, 43 refuted-as-general with counterexamples, instance data separated as checks."
- d127. (6898) "keystone round on the owner's direction to finish". What happened: "K ... isolated as the single unproved statement; six strategies, 0 proofs, 6 partials"; 6899 "eight mechanism hypotheses ..., 0 proofs, 8 partials".

### e. CLOSINGS

- e213. (6858) "refuted as a guaranteed survivor." Class (i): "hold no twin at q = 43, 71, 79, 113".
- e214. (6865) "centre is the phase-0 run, a lower bound, exact only at q = 11." Class (i): "4/5, 4/7, 10/12, 10/18, 10/25".
- e215. (6869) "no bound from q = 47: only phases limit chains beyond."
- e216. (6873) "waste prediction (gears above 7 minus 4) REFUTED at q = 31 - minimal waste 6, not 3". Class (i).
- e217. (6874) "+1-per-gear refuted at q = 43." Class (i): "chain ladder 1, 2, 3, 4, 5, 6, 8, 9 for q = 19..47".
- e218. (6876) "the lap route follows only n = 0, so it is a strict restriction of the range statement - measured 2.7 times tighter on every q from 7 to 31". Class (ii) with a measured figure.
- e219. (6877) "density proves the lemma to q = 23 and dies at q = 29." Class (iv).
- e220. (6879) "Counting closed: the reciprocal sums cross one half at q = 29 and q = 47." Class (iv).
- e221. (6880) "PRIOR-ART CHECK - c.xix's N(k) reduction is the wall's W2 (K_columns(d) > pi(sqrt(6d))) transported by d = 35k; the project already posed it and measured its constant at 24 against a target 6 (7 to 11 on islands) ... Branch continues, but as W2." Identified with an earlier line of the repo; not closed.
- e222. (6881) "the q-free surrogate is refuted; counting closed by LP measurement (root saturates at 10.6, every rung is enumeration). The route reaches q = 61 while the project's F ladder already reaches q = 67, so its per-q verdicts add nothing and its value is the structure." Class (iv) for counting; the "q-free surrogate is refuted" is itself revised at 6882.
- e223. (6882) "NINE OF TWELVE refutations were wrong or partly wrong. The N(15) certificate was killed by a three-gear transcription error and is valid; four-gears was a confirmation not a refutation". Earlier closings reversed.
- e224. (6883) "Enumeration is closed as a route to a theorem; the target is now one sentence: N(k) >= k - c for every k."
- e225. (6884) "N(k) >= k - c REFUTED by proof and raw certificates (N(k) <= 574 + k/2 for every k; N(100) <= 49, N(200) <= 70)." Class (i) and (ii). "Counting closed from a fifth direction (supply-constrained LP flattens at 11.77 while the integer optimum is 16)". Class (iv).
- e226. (6885-6886) "The manager's own tier framing in c.xxv is withdrawn"; "path B is FALSE (... exact translates by -e x 5^-1)"; "the congruence-locator closure ... kills the whole locator family at once"; "Same wall, now one inequality X# > nextprime(X)^2." Class (ii) for the locator family and path B.
- e227. (6887) "THE BARRIER (the untruncated machine satisfies every strike-relation rule and admits a total blame map b(j) = lpf(30j-1), so no strike-relation rule can forbid one)". Class (ii). "CORRECTION: 'a gear does not strike below its square' is FALSE (gear 13 strikes copy 3, 91 = 7 x 13 < 169)". Class (i).
- e228. (6888) "REFUTED: silence propagation, a revealed copy on every shelf, and others listed." Instances are in the cited record, not on the line.
- e229. (6889) "Path B: four transfer statements REFUTED with instances". Instances not on the line.
- e230. (6890) "REFUTED: capped-strip reduction, the orbit statement (q = 19)." Class (i) for the orbit statement.
- e231. (6892) "base-6 rule-level refutation". No detail on the line.
- e232. (6893) "Acting enters only through trial division; no standing statement forbids a total blame map."
- e233. (6894-6895) "the 2k run bounds REFUTED at k = 1 (q = 47), 2 and 3 (q = 37)"; "runs of 5, 6, 7 at q = 89..293, so no constant bound c <= 6 on B_1". Class (i).
- e234. (6896) "43 refuted-as-general with counterexamples". Class (i), counterexamples in the ledger, not on the line.
- e235. (6897) "X10 strict increase proved only under Legendre". Class (iii).
- e236. (6898-6899) "six strategies, 0 proofs, 6 partials each stopping at S1 at twin-node sizes or at K"; "eight mechanism hypotheses (four copy, four twin), all tested exact, 0 proofs, 8 partials; new stops (*)+, W2, H3, H_t, T; W_E0, W_c and five sub-claims refuted with counterexamples". Class (i) for the refuted hypotheses, counterexamples not on the line.

### f. LOOSE ENDS

- f68. (6866) "observed chains 4 at q = 31, 37 (partial)".
- f69. (6884) "S8 open and needs GROWTH, first failing at q = 67 (N(23) >= 16 against a standing 15)." Not named again after the drift correction at 6885.
- f70. (6887) "NOT PROVED: any property forbidding a total blame assignment."
- f71. (6888) "NOT ESTABLISHED: infinitely many revealed c_g; full-range density; an acting-based blame obstruction."
- f72. (6889) "NOT ESTABLISHED: the hand-off chain is infinite."
- f73. (6890) "NOT ESTABLISHED: RANGE => missed-copy chain, doomed classes."
- f74. (6891) "Open items: RANGE <=> chain over missed copies plus the non-dominated tails, converse reduced to live anchors; doomed classes <=> classes with no prime g having both legs prime, doom has no finite-row certificate".
- f75. (6896-6897) "11 claimed-general items with their gaps"; "X10 strict increase proved only under Legendre; C1E reduced to the top gear per side."
- f76. (6898-6899) "K (every twin node s >= 29 has its next twin below s#) isolated as the single unproved statement"; "new stops (*)+, W2, H3, H_t, T". These are the last lines of the range; nothing later in range picks them up.

### g. CONSTRUCTION ARGUMENTS

- g133. (6857) "one gear of T reads q's cycle re-indexed by g (twisted machine) ...; the twins of each tier of the range are exactly the openings of the tier-root machine". Stopped at: "the range statement is the disjunction of the tower's window statements."
- g134. (6859) "overlay gear g strikes copies (30k-+1) at k = +-30^-1 mod g (two classes, distance 15^-1 mod g) - a machine of the same shape with 5 in the base".
- g135. (6861-6862, 6866) "gear 7 cuts adjacent lap pairs every 7 laps with 5-lap holes; a run is 7's pairs with holes filled by 11..q ...; the record is the longest chain of filled holes"; "gears other than 13 hit at most one of three consecutive holes per class; chains of 13 holes need 8 gears (q >= 41)". Stopped at 6869: "word bound 1, 2, 5, 7, 10, 15, 28 for q = 19..43, no bound from q = 47: only phases limit chains beyond."
- g136. (6873) "the forced-gear rule: gear g must strike any run longer than g - d_g."
- g137. (6874) "13 plus two doubles each runs at most 2 holes; the dead block of three silent holes needs four gears twice over; the double-window lock proves chain 3 at q = 29 and 4 at q = 31 from the words". Stopped at: "+1-per-gear refuted at q = 43."
- g138. (6876) "machine 5 leaves three open classes (n = 0, 2, 3 mod 5) and the lap route follows only n = 0, so it is a strict restriction of the range statement".
- g139. (6877-6878) "gear 5 cuts blocks of three, ONLY gear 7 can double ..., every gear from 29 up misses neighbouring blocks"; "the bridging set is finite and independent of q, and a gear above 15m - 5 puts at most one cell into a chain of m blocks." Stopped at 6877: "density proves the lemma to q = 23 and dies at q = 29."
- g140. (6879) "gear 7 is silent on adjacent blocks 6, 0 mod 7, the orphan law ... gives N(1) = 4, and chain(q) <= 7 k_max + 7 ... The lemma for every q >= 13 reduces to ONE q-free statement, N(k) >= pi(sqrt(210(k+1))) - 3". Stopped at 6880 ("the wall's W2 ... transported by d = 35k") and 6884 ("S8 open and needs GROWTH, first failing at q = 67").
- g141. (6882) "the doubler pool is frozen at 11, 13, 17, 19, 23 forever with longest doubled run exactly 6."
- g142. (6886) "a class silent against [7,X] has modulus divisible by X#/30, so it certifies at most one lap, inside the window"; "the range is weaker by exactly one thing - the certifying gear set is chosen after the lap - and extra length is not freedom since the range is exactly one period." Stopped at: "Same wall, now one inequality X# > nextprime(X)^2."
- g143. (6887) "the untruncated machine satisfies every strike-relation rule and admits a total blame map b(j) = lpf(30j-1), so no strike-relation rule can forbid one"; "the fibre value is always a square so no quadratic character gates striking". Stopped at: "NOT PROVED: any property forbidding a total blame assignment."
- g144. (6888) "gears above q refine and never delete a class".
- g145. (6889) "range for all q via missed copies iff the revealed gears form an infinite chain with g_{i+1}^2 + B <= (g_i^2 + A)#". Stopped at: "NOT ESTABLISHED: the hand-off chain is infinite."
- g146. (6893) "total blame iff every copy's least prime factor is a machine gear or acts ... Acting enters only through trial division; no standing statement forbids a total blame map."
- g147. (6894-6895) "not-Range iff Loss empty and unstruck survivors lie in Gain"; "S_Q misses the low half and S_Q* the high half." Stopped at 6898: "K ... isolated as the single unproved statement".

---

## Coverage statement (foot)

- Lines 6138-6536 of research/proof/theory_tree.md are covered by Stretches 1 and 2, written by the first reader of this lane before it was cut off. The second reader read those two sections of this report in full and accepted their headings as the statement of what they cover, as instructed; it did not re-read lines 6138-6536 of the source.
- Lines 6537-6899 were read by the second reader with the Read tool in eight consecutive chunks (6537-6586, 6587-6631, 6632-6681, 6682-6726, 6727-6771, 6772-6811, 6812-6856, 6857-6899), every line, in order, and are covered by Stretches 3 to 6.
- Line 6899 is the last line of the file (the file has 6899 lines). The last log entry in range is dated 2026-09-27 and is node R5.f.xxxv.c.xxxix. A pattern search that returned match positions only found no line in the file carrying the date 2026-11-14 or the node R5.f.xxxv.c.xl, so the excluded material does not occur in this range and nothing was skipped on its account.
- Every line of the list is covered by this file. Nothing in the list was left unread.
- No file outside the list was read, apart from the list itself and this report's own partial text.

Item totals (last index per letter): a 193, b 275, c 96, d 127, e 236, f 76, g 147. Documents: 1.

LANE 51 COMPLETE
