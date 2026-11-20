# research/proof/opening_alignment.md

## Objects

- a1. "ENGINE (primes <= q; twin slots = engine-open pairs, a fixed residue pattern mod q#)" (lines 15-16); twin slots "(pairs (n, n + 2) with both members coprime to q#)" (lines 10-11).
- a2. "MANIFOLD (primes in (q, Q], teeth 0 and -2 on pairs, dominoes {x, x + 2})" (lines 16-17).
- a3. "OPENING (a maximal run of L consecutive manifold-open pairs n, n + 1, ..., n + L - 1)" (line 17).
- a4. "the run ceiling q' - 3 (L10, kernel `run_lt`, `run_attained`)" (line 18).
- a5. "smooth zone [1, Q], quiet zone (Q, Q^2], TURN m = (mQ, (m + 1)Q] (the scratch lane's word), charge s x P (air s, fuel P)" (lines 18-19).
- a6. Block form: "An opening of length L >= 2 at n is the same thing as a maximal block of L + 2 consecutive manifold-open INTEGERS n, n + 1, ..., n + L + 1"; "An opening of length 1 is an open pair (n, n + 2) whose middle n + 1 may be struck" (lines 32-38).
- a7. Per-gear factor: "f(k) = prod_g (g - k)/g, and the count of openings of exactly L >= 2 per period is the second difference W [f(L + 2) - 2 f(L + 3) + f(L + 4)] (L11)" (lines 41-45).
- a8. "S_L = {r mod q# : some r + i, 0 <= i < L, is a slot}" (line 51).
- a9. Smooth vector: "an open integer m in turn t is s x P with q-smooth s <= t (or an ember), so a block of consecutive open integers carries a SMOOTH VECTOR (s_0, ..., s_{L+1})" (lines 58-60). Ember: "(a q-smooth number above Q)" (lines 262-263).
- a10. Aligned opening / slot-holding block: "A block holds a slot iff s_i = s_{i+2} = 1 for some i <= L - 1 (both members coprime to q#), i.e. iff it holds a twin prime pair (below Q^2)" (lines 61-62).
- a11. Models: "`real` = phase zero, `rand:<seed>` = every gear strikes one random class of integers, `adv` = the V12 one-tooth adversary on the fuel with the phases saved by research/valves/r2" (lines 146-147).
- a12. The V12 adversary: "one-tooth free-phase adversary (each gear removes one class of the FUEL, phases chosen greedily to empty the pure charge in turns 1..60)" (lines 378-379).
- a13. Onset threshold: "the minimum of max_i s_i over all blocks" of L + 2 consecutive integers, slot-holding and slot-free (lines 150-152, 249-250).
- a14. Exhaust cap: "an engine-and-manifold-open pair below Q^2 is a twin (exhaust cap)" (lines 11-12).

## Laws, each with its status

- b1. "V20 (openings are blocks; EXACT, proof above). Opening of length L >= 2 = maximal block of L + 2 consecutive manifold-open integers; per-gear factor (g - L - 2)/g" (lines 406-407; 175-180).
- b2. "V21 (period alignment uniform and phase-blind; EXACT, CRT). Over a period q# W, openings of length L start in every class mod q# exactly count(L) times; |S_L| / q# of them hold a slot; the same at every phase. 0 mismatches in 15 stages x 3 phase sets x 3 engines" (lines 408-410; 336-353).
- b3. "V22 (onset of openings; EXACT, 0 exceptions in 65,115). An ember-free opening with smooth vector (s_i) lies in turn >= max s_i. Thresholds: slot-free openings from turn L + 2; slot-holding from turn 6 (L = 2), 12 (3 <= L <= 8), 16 (L = 9), 18 (L = 10)" (lines 411-413; 245-263). Thresholds "searched to n = 2 x 10^7" (lines 249-250).
- b4. "V23 (the quiet-zone excess; MEASURED with mechanism). The opening count in (Q, Q^2] exceeds CRT by a factor rising with L (1.09 to 1.38 at (5, 10^4), to 4.2 at L = 10, (11, 10^4)); the free-phase copy is at 1.00" (lines 414-417; 212-226).
- b5. "V24 (alignment on the zone generic; MEASURED). The fraction of openings of length L holding a slot is 0.78 to 1.0 times |S_L| / q#, every run, every length with >= 100 openings; no length is always aligned; slots per opening at most ceil(L / 6)" (lines 418-420; 302-315).
- b6. "Law (measured, 7 of 7): the ceiling is attained below Q^2 whenever the CRT count of the ceiling length is at least 1, and the measured count is 1.1 to 4.6 times the CRT count"; "the one absence is (11, 10^3)" (lines 234-237). Density of a block of q' - 1 consecutive open integers "is exactly prod_{g in (q, Q]} (1 - (q' - 1)/g)" (lines 228-229).
- b7. Run ceiling: "No opening exceeds the ceiling q' - 3 in any real or random-phase run (0 of 5.4 million at (5, 10^4), 0 of 316 million at (5, 10^5))" (lines 163-165); kernel `run_lt`, `run_attained` (line 18).
- b8. Engine facts (exact, mod q#): "3 slots mod 30 (11, 17, 29), longest blocked run of pairs 11; 15 slots mod 210, longest blocked run 29; 135 slots mod 2310, longest blocked run 41"; |S_L| values (lines 167-171).
- b9. Period fractions: "at q = 5: |S_L| = 3L for L <= 4, i.e. exactly 1/10, 1/5, 3/10, 2/5 of the openings of length 1, 2, 3, 4 hold a slot, and 3/5 of the LONGEST openings hold none" (lines 52-53).
- b10. Slots per opening: "0 or 1 for every length up to 6 in every run; two slots in 1 opening of length 7 at (7, 10^4) and in 4, 3, 2 openings of lengths 7, 8, 9 at (11, 10^4); never three" (lines 277-278).
- b11. Twins by length of opening: "(5, 10^4): 404,635 of 440,107 (91.9 %) in openings of length 1 ..."; "Per pair of an opening the slot rate is flat: 0.081, 0.092, 0.097, 0.095 at (5, 10^4)" (lines 325-332). Measured.
- b12. First aligned opening of length 4 "at 20,476 / 185,529 / 1,885,304 for Q = 10^3, 10^4, 10^5 (turn 20, 18, 18)" (line 138; lines 366-376). Measured.
- b13. Adversary: aligned fractions uniform "0.097, 0.201, 0.304, 0.408 (L = 1..4) at (5, 10^4)"; "first aligned opening of every length <= 4 is in turn 61"; "it breaks the run ceiling (1,809 openings over the ceiling at (5, 10^4), longest 9 ...)" (lines 382-389). Measured.
- b14. Validation: open-pair counts equal "the scratch lane's charge counts exactly"; slot-holding openings sum to "the twin counts" 8,134 / 440,107 / 27,411,455 (lines 159-163).

## Regularities whose mechanism is open

- c1. Law of the longest "(measured, 7 of 7)": ceiling attained below Q^2 whenever the CRT count is at least 1 (lines 234-235). Measured.
- c3. V24 deficit: "the 0.8 deficit at L = 1" (line 477); values 0.80, 0.81, 0.84 / 0.82, 0.79 / 0.83, 0.78 (lines 304-305).
- c4. The turn of the first aligned opening of length 4: "pinned just above the onset threshold 12 of V22 by the density of slot-holding blocks there" (lines 374-375); turns 20, 18, 18 (line 465).
- c5. Onset thresholds of slot-holding blocks: "the data says 12 for 5 <= k <= 10 and 16, 18 for k = 11, 12" (lines 481-482); no closed form.
- c6. Largest lengths at q = 7, 11: "hold a slot in 11 of 14 and 5 of 6 cases, which is 0.79 and 0.83 against uniform 0.54 and 0.55 (small counts; the random-phase copy gives 4 of 7 and 4 of 11 at the same lengths)" (lines 321-323).
- c7. "The slot's position inside an aligned block is uniform: L = 4 at (5, 10^4): 341, 363, 359, 324 at positions 0..3" (lines 312-313).
- c8. "The member between the twin carries air 6 most often (307 of the 1,387 aligned length-4 openings at (5, 10^4), then 12: 162, 18: 131, 30: 136, 24: 74)" (lines 313-315).
- c9. "The first slot-holding openings of length 2 are ember-seeded at every Q: 2,591 (with 2,592 = 2^5 3^4), 21,598 (with 21,600 = 2^5 3^3 5^2)" (lines 270-272).
- c10. "the first opening of length 4 at q = 5 is slot-free in all three runs" (lines 265-266).
- c11. Per-pair slot rate "flat: 0.081, 0.092, 0.097, 0.095" (lines 330-331).

## Construction arguments

- g1. Block form: "pairs n and n + 1 open give the integers n, n + 1, n + 2, n + 3 open, and inductively the block; maximality of the pair run is maximality of the integer block because n + 1 and n + L are open, so the struck member of the bounding pairs n - 1 and n + L is n - 1, respectively n + L + 2" (lines 33-36). "The run ceiling L <= q' - 3 is the integer statement 'no gear q' misses q' consecutive integers' read on blocks" (lines 38-39).
- g2. Per-gear factor: "A gear g misses k consecutive integers in exactly g - k of its g phases (for k <= g)" (lines 41-42); "adding a gear g multiplies the number of blocks of length k, aligned or not, by exactly g - k" (lines 339-340).
- g3. Period alignment: "The engine's slot set is q#-periodic, the manifold's opening set is W-periodic, gcd(q#, W) = 1. In one period q# W the starts n of the openings of length L hit every residue class mod q# exactly count(L) times. Hence the fraction of openings of length L holding at least one slot is exactly |S_L| / q#" (lines 47-50); "So whatever 'structured alignment' exists can only live on a RANGE" (lines 57-58).
- g4. Onset law on blocks: "an open integer m in turn t is s x P with q-smooth s <= t (or an ember) ... no block with a given vector exists before turn max s_i" (lines 58-61); "An ember-free opening of length L in turn t has every member s_i x P_i with P_i a prime above Q, so t >= max_i s_i" (lines 245-246).
- g5. A-P3: "for L >= 2 the block contains an even integer, so turn >= 2; for L >= 4 the block has three evens, one a multiple of 4 and one a multiple of 6, so turn >= 6 at q = 5 unless an ember lands in it" (lines 81-83).
- g6. V22 mechanism: "the member between the twin is a multiple of 6 with air 6 only if it is 2 mod 4 and not 0 mod 9, and then the even two steps away is 0 mod 4 and carries air 4 x 5 = 20 when it is also 0 mod 5, or the block's other multiple of 6 is 0 mod 4 and carries 12; every slot-holding block of 5 or more consecutive integers pays air 12 somewhere. So the SLOT-HOLDING long openings enter the quiet zone TWICE as late (turn 12) as the slot-free ones" (lines 257-262).
- g7. Slots per opening: "an opening of length L holds at most ceil(L / 6) slots because consecutive slots are at least 6 apart, and the ceiling q' - 3 is below the mean slot spacing 10, 14, 17.1" (lines 279-281).
- g8. V23 mechanism: "with every phase zero the fuel is the primes above Q, whose density at height y is 1/log y ... an open integer with smooth part s has its fuel at height y / s, where primes are denser still. A block of L + 2 consecutive open integers carries L + 2 such factors ... so the excess compounds with L" (lines 215-220).
- g9. V24 deficit: "a slot-holding block has two members with air 1 (the twin), which get no height boost, while a slot-free block of the same length can put air on every member" (lines 306-308).
- g10. Longest openings sit high: "a block of 10 or 12 consecutive open integers must fuel every member, and the multiples of 8, 9, 12, 7 x 6, ... among 12 consecutive integers have large air" (lines 242-243).
- g11. A-P4 prover's argument: "the earliest long blocks start at residues whose forced smooth parts are smallest, and those blocks, e.g. 1..6 mod 30 with smooth parts (1, 2, 3, 4, 5, 6), hold no slot; a slot-holding block of 6 needs its middle multiple of 6 fuelled at s >= 6 and its other evens at s >= 2, 4, so it enters later" (lines 90-93).
- g12. Adversary and phase zero: "a gear g at nonzero phase kills the fuel class c_g and lets the multiples of g through, so the adversary is a machine on the fuel, not a manifold on the integers" (lines 389-391); "the real manifold cannot steer because every phase is zero" (line 398).

## The owner's words

- d1. Lines 3-7: "Spawned by the owner's mechanism of 2026-09-07: the manifold has periods of alignment, runs of gaps and openings, evidenced by the longest gap being the period of its first gear (all teeth aligned) and the longest opening being the arc of its first gear; if the longest opening aligns over the engine's twin slots, which occur at a definite frequency that phase-aligns one or more slots, that is the proof, within or outside the certified range."
- d2. Lines 9-13: "Deliverable in the owner's words: whether the manifold's openings (maximal runs of consecutive manifold-open pairs on the raw line) align with the engine's twin slots (pairs (n, n + 2) with both members coprime to q#) so that some opening below Q^2 must hold a slot; an engine-and-manifold-open pair below Q^2 is a twin (exhaust cap), so an aligned opening below Q^2 is a twin prime pair sitting inside a manifold opening."
- d3. Lines 85-87 (A-P4, "the owner's prediction on the scorecard"): "Owner: long openings always contain a twin slot, and there is a threshold L* below the ceiling above which every opening holds one."
- d4. Line 132 (scorecard row): "Owner: the slot frequency phase-aligns with the opening pattern so an opening must hold a slot below Q^2". Prover's prediction "generic, not forced"; verdict "GENERIC" (as d2).
- d5. Line 15: "Vocabulary (the owner's, canonical)".
- d6. Attributed to "the manager", not the owner: "the manager's size fact (ii) 'may not occur below Q^2 at all for large q'" (lines 76-77); scorecard rows "Manager (i): the longest opening q' - 3 is far shorter than the engine's longest blocked pair run" - "HOLDS, exact" (line 129) and "Manager (ii): the longest opening is rare, density about exp(-(q' - 1) sum 1/g), may be absent below Q^2 for large q" - "HALF" (line 130).

## Open leads

(Judged within this document.)
- f1. "Genuinely open on the part alone: a closed form for the onset threshold of a slot-holding block of k consecutive integers as a function of k and the engine (the data says 12 for 5 <= k <= 10 and 16, 18 for k = 11, 12; the attack is the exact minimisation over residue patterns mod 2^a 3^b 5^c, a finite computation per engine, and its formalisation)" (lines 480-483).
- f2. "whether V23's excess factor at the ceiling length has a closed form in u = log x / log Q and the block's smooth vector (an integral of prod 1/log(x/s_i) over the zone against the CRT product)" (lines 483-486).
- f3. The turn of the first aligned opening: "what is bounded is its TURN, pinned just above the onset threshold 12 of V22 by the density of slot-holding blocks there" (lines 373-375).
- f4. Ember seeding: "the first twins in long openings are ember-seeded" (line 402); "below turn 6 a twin can sit in an opening of length 2 only next to an ember" (line 273).
- f5. The top lengths at q = 7, 11 above uniform (11 of 14, 5 of 6; "small counts") (lines 321-323). Not taken further.
- f6. The adversary's excess over CRT "by a different mechanism (the rough parts (m + i)/s_i of a block are not consecutive, so one class per gear covers fewer of them than g - k phases would)" (lines 391-393): stated, not tested.
- f7. Outputs "gitignored" (line 26).
