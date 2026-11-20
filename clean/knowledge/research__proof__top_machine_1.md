# research/proof/top_machine_1.md

## Objects

1. The line (l. 32): "The integers, unfolded. No anchor 2, 3, 5; no 6-fold; no columns."
2. The gears (l. 34): "The primes in (q, Q]. Gear g strikes every multiple of g."
3. Pair (l. 36-42): "A *pair* is (n, n + 2). The pair is indexed by its lower member n, so the pair coordinate IS the raw line." Gear g strikes the pair n iff "n = 0 (mod g) or n = -2 (mod g)"; "every gear has exactly **two teeth**, at 0 and at -2, of **separation 2**, and g - 2 open residues."
4. Open pair (l. 42): "A pair struck by no gear of the machine is **open**."
5. The wheel (l. 44-47): "The wheel of a gear set G is W = prod_{g in G} g; the open pairs are a W-periodic set. The wheel of the smallest three (or four) gears is the top machine's own anchor" (1001, 2431, 4199; 17017, 46189, 96577).
6. Slot (l. 50): "an open residue class of the wheel".
7. Run (l. 50): "maximal block of consecutive open pairs".
8. Record F_top (l. 51): "longest block of consecutive n with NO open pair".
9. Gap (l. 51-52): "difference of consecutive open pairs; gap = record block length + 1".
10. Letter (l. 52-53, 106, 284): "a spacing class of a gear's teeth"; "The letters of gear g are a = 2 and b = g - 2 (a + b = g)."
11. Domino, of open pairs (l. 53, 294-296): "two adjacent open pairs n, n + 1, i.e. the quadruple (n, n+2, n+3)"; second kind (l. 295-296): "Open pairs sharing a member, n and n + 2 (the triple n, n+2, n+4)".
12. Distance-2 domino of a gear's struck set (l. 268-270): "The struck set of any single gear is a disjoint union of **distance-2 dominoes {x, x + 2}**".
13. The mirror (l. 55-56): "n -> -n - 2 exchanges the two members of a pair; it is the top machine's reflection."
14. The arcs (l. 70-72, 189-191): open residues of one gear "form exactly two arcs, of lengths **g - 3** and **1**. The singleton arc is the residue -1."
15. The always-open pair / the shield (l. 78-79, 218, 423-424): "n = -1 (mod W) is open for every gear set (members -1 and +1)"; "the singleton arc is n = -1, the **shield**".
16. The origin clump (l. 227-231): "every pair n with -(q' - 1) <= n <= q' - 3 is open except n = 0 and n = -2"; "not one slot but a clump of 2(q' - 3) + 1 slots."
17. The antipode (l. 222-226): "n = 2 (members 2, 4) and n = -4 (members -4, -2) are open for every gear set ... exchanged by the mirror."
18. The symmetry group (l. 232-236): affine maps "n -> c(n + 1) - 1 with c = +-1 (mod g) for each gear g"; "(Z/2)^m and the adjacency-preserving group is Z/2."
19. The conjugacy (l. 242-246): "The map n -> k = 6^{-1}(n + 1) (mod W) carries the top machine's open-pair set exactly onto the opening set of the same gears written with teeth +-6^{-1}".
20. A(L) and the run spectrum (l. 200-203): "A(L) = prod_g (g - 2 - L), the number of starts of L consecutive open pairs"; the run spectrum is its second difference.
21. Step-2 chain (l. 296-301): "chain n, n+2, n+4, ... of open pairs"; starts of a step-2 chain of L number prod(g - 1 - L).
22. The record as a covering problem (l. 309-312): "A run of L consecutive struck pairs exists in the period iff [0, L) can be covered by choosing, for each gear g, a phase s_g and taking S_g = {x in [0,L) : (x + s_g) mod g in {0, g-2}}."
23. The pieces (l. 315-319): a gear contributes "a **domino {x, x + 2}** or a singleton", or for g <= L + 1 "the **long letter {x, x + g - 2}**".
24. The ladder (l. 339-349): "gears added one at a time from q'", F_top listed by top gear Q for q' = 7, 11, 13, 17, 19, 23.
25. Fixed-gear-set machine on a range and the in-use machine (l. 369, 382): "(a) A fixed gear set, wheel far above the range"; "(b) The machine as used, gears (q, sqrt(N)]. Here the gear set grows with the range".
26. The gear zone (l. 401-406): "For n <= Z the pair n is open iff both n and n + 2 are q-smooth ... So [1, Z] is almost entirely struck - the gears strike their own homes".

## Laws, each with its status

1. L1 two teeth, separation 2 (l. 420-421): "Proof: g | n or g | n + 2." Register W1 per header.
2. L2 the arcs (l. 423-426): lengths g - 3 and 1; proof given (teeth 0 and g - 2 cut Z_g); "Verified: 12 wheels, every gear, 0 exceptions."
3. L3 the partner law (l. 428-432; first stated l. 267-271): "Proved in one line; 0 exceptions in 5.6 million struck residues over 8 wheels."
4. L4 the forbidden gap (l. 434-437; l. 273-275): "A gap of exactly 4 between consecutive open pairs is impossible in any top machine." Proof given; "0 occurrences in 12 wheels and 27 range machines to N = 10^7."
5. L5 the wheel count (l. 439-440): prod(g - 2) open pairs; "12 of 12." (no proof written under the law).
6. L6 the always-open pair and the origin clump (l. 442-446): "12 of 12."
7. L7 the mirror (l. 448-449): "0 mismatches in 12 wheels." Fixed point the shield n = -1 (argument at l. 220-221).
8. L8 the symmetry group (l. 451-454): "Proved in a line; brute-force verified at W = 1,001 (8 of 8 maps)."
9. L9 mirror parity of the gap census (l. 456-457): "Every gap length has an even count per wheel except length 1. 12 of 12."
10. L10 the alignment law (l. 459-463): longest run of consecutive open pairs exactly q' - 3; longest step-2 chain exactly q' - 2; "Both attained in 12 of 12. Counts: prod(g - 2 - L) starts of a run of L, prod(g - 1 - L) starts of a chain of L; 0 mismatches over all L."
11. L11 the run spectrum (l. 465-468): second difference of prod(g - 2 - L); "arithmetic progression of common difference exactly 6 for three-gear wheels whatever the gears; the top length q' - 3 occurs exactly prod(g - q' + 1) times. 0 mismatches, 12 wheels." (top-length count "at the four wheels checked", l. 207).
12. L12 chain law (l. 470-472): "0 exceptions in 118,341 pairs."
13. L13 merge law (l. 474-475): "0 exceptions in 34,646 gaps."
14. L14 letters and alternation (l. 477-480): "0 exceptions in 816 runs.
15. L15 dominoes (l. 482-483): adjacent open pairs number prod(g - 4); open pairs sharing a member number prod(g - 3); "12 of 12 each."
16. L16 the record is a cover (l. 485-488): "Exact; validated against the full-period scan 15 times out of 15."
17. L17 the parity law (l. 490-492; statement and proof l. 321-333): "If every gear exceeds 2m + 1 then F_top = 2m - (m mod 2). Proved; 170 cases, 0 exceptions. Increments therefore alternate +3, +1 in that regime."
18. L18 universal record multiplicity (l. 494-495; l. 361-365): "18, 24, 480, 720 for m = 3, 4, 5, 6. 0 exceptions in 14 wheels." Measured; no proof written.
19. L19 the conjugacy (l. 497-500; proof l. 244-246): "0 mismatches in 12 wheels, 2.2 million residues."
20. L20 no fold (l. 502-504): "equidistributed mod 2, mod 3 and mod 6 to within 2 in every class, in every wheel." Measured.
21. L21 the gear zone (l. 506-508): open iff both members q-smooth for n <= Z (reason given l. 401-402); "the machine's longest pair-free run on [1, N] lies in [1, Z] at every q and N tested (18 of 18 range machines)."
22. Two gears (l. 261-265): "Over the period gh the pairs both strike number exactly 4, for every pair tested ... **including twin gears**"; exactly-one counts 2(h - 2), 2(g - 2); open (g - 2)(h - 2). "All matched." Seven gear pairs tested.
23. Increment bound, measured (l. 351-354): "Over all 69 exact ladder steps the increment F_top(M + g) - F_top(M) never exceeds **7**, against new gears of size up to 97."
24. Coordinate-unmoved gears (l. 255-257): "The only gears unmoved by the change of coordinate are g = 5 and g = 7, the two with u_g = 1". Stated, no count.
25. Range, in-use machine, measured (l. 393-399): "(i) The density **exceeds** the CRT product by 5-17% at every q and every N"; "(ii) The block densities fall monotonically after the first block"; "(iii) **Every record sits below Z**" (six machines at N = 10^7 tabulated l. 386-391).
26. Range, fixed gear set, measured (l. 371-380): density ratio to prod(1 - 2/g) 0.9996, 0.9998, 1.0003; "Its 20 block densities are flat to 0.1%."

## Regularities whose mechanism is open

1. W1 (l. 512-516; data l. 211-214): "The counts of gap 3 and gap 5 are exactly equal in every wheel whose gears all exceed 7 (9 wheels) and unequal exactly when 7 is a gear (3 wheels)." Residue characterisation given; "Mechanism open." (Header l. 4-6 says this is closed at register W24; the closing is not in this document.)
2. W2 (l. 518-520): range record of a fixed-gear machine "climbs 21, 24, 27 (gears 7..31) and 15, 16, 17 (gears 13..41) as N goes 10^5, 10^6, 10^7, against wheel records 32 and 18". Listed under "Two measured facts kept without mechanism" (l. 510). (Header says closed at register W32.)
3. L18 universal record multiplicity (l. 361-365, 494-495): 18, 24, 480, 720 for m = 3, 4, 5, 6, "0 exceptions in 14 large-gear wheels"; also "the counts just below the record for even m (m = 4: 96, 24, 24 at gaps 7, 8, 9 in all three wheels; m = 6: 6,480, 1,440, 720 at gaps 11, 12, 13 in both)". mechanism: open.
4. L20 no fold (l. 193-198, 502-504): six classes mod 6 "differ from equality by at most 2" in every wheel. mechanism: open.
5. L9 (l. 214, 456-457): "Every gap length has an even count except length 1, in every wheel." Titled "mirror parity"; no derivation written.
6. Increment never exceeds 7 in 69 exact ladder steps (l. 351-354); outside the large-gear regime no rule for the increment is given.
7. Strike count per gear in the optimal cover "is about 2L/g" (l. 356-359), one cover quoted ({7,...,31}, L = 32). mechanism: open.
8. Near multiples of the small gears' wheel (l. 408-412): density in a window of +-5 is "1.62, 1.20, 1.05 times the mean; at +-20 it is 1.16, 1.09, 1.15; at +-100 and +-500 it is 1.00." Described as "the origin clump, repeated"; no derivation of the factors.
9. In-use density above the CRT product by 5-17% at every q and N (l. 393-394); named "the Buchstab excess", mechanism: open.
10. Gap-3 / gap-5 inequality when 7 is a gear (l. 213-214): "32 vs 34, 538 vs 590, 9,604 vs 10,766". mechanism: open.

## Construction arguments

1. Two teeth (l. 36-42, 420-421): the gear strikes pair n iff g | n or g | n + 2, so it has exactly two teeth at 0 and -2. Complete as written.
2. Arcs (l. 423-425): "the teeth 0 and g - 2 cut Z_g into the runs 1..g-3 and {g-1}." Complete as written.
3. Partner law (l. 267-271): a strike never comes alone because "the teeth are 0 and -2, so n = 0 forces n - 2 = -2 and n = -2 forces n + 2 = 0." Complete as written.
4. Forbidden gap (l. 273-274): a gap of 4 cannot occur because "it would need n + 2 struck with n and n + 4 both open, but the striker of n + 2 also strikes n or n + 4." Complete as written.
5. Origin clump (l. 78-82, 227-231): "every n whose two members have no prime factor in G is open, so near the origin the wheel carries a forced clump". Complete as written.
6. Mirror fixed point (l. 220-221): "W odd, so 2n = -2 has one solution". Complete as written.
7. Symmetry group (l. 236-238): "an affine map preserves the open set iff it permutes each gear's tooth pair {0, -2}, which forces (c, b) = (1, 0) or (-1, -2) modulo that gear." Brute force only at W = 1,001.
8. Conjugacy (l. 244-246): "n = 0 (mod g) iff 6k = 1, and n = -2 (mod g) iff 6k = -1 ... 6 is invertible mod W because every gear is at least 7." Its consequence (l. 250-253), "Every **metric** law ... does not [transfer], because the conjugating map is not an isometry", is stated as the organising principle and
9. Two-gear both-strike count (l. 261-264): exactly 4 because "the four classes are n = 0/-2 (mod g) crossed with n = 0/-2 (mod h)."
11. Two ceilings (l. 296-305): from the counts prod(g - 2 - L) and prod(g - 1 - L), "Hence two ceilings", longest run q' - 3 and longest step-2 chain q' - 2. The no-bottom-analogue remark: "the bottom's anchor contains 3, so a triple of open columns cannot become a prime triple."
12. Run spectrum (l. 202-206): "Because A is a polynomial of degree m in L, the run spectrum is a polynomial of degree m - 2", so a three-gear wheel gives an arithmetic progression of common difference 6.
13. Record as an exact cover (l. 309-312): "CRT makes every phase vector realisable, so this is an exact characterisation."
14. The pieces (l. 315-319): "A gear g > L + 1 can only contribute a **domino {x, x + 2}** or a singleton inside the window (its teeth are 2 apart; the other route between them, g - 2, is longer than the window) ... So the record block is a tiling of L consecutive integers by the gears' letters ... there are no flanks."
15. Parity law (l. 321-333): "with all gears large every piece is a distance-2 domino or a singleton, so L <= 2m; a distance-2 domino never crosses parity, so the evens of [0, L) and the odds of [0, L) must each be partitioned by same-parity dominoes plus singletons".
16. Gear zone (l. 401-406): "For n <= Z the pair n is open iff both n and n + 2 are q-smooth, because any prime factor of a member that exceeds q is itself a gear. So [1, Z] is almost entirely struck". The further claim "the longest pair-free run of the in-use machine is always in the gear zone"
17. In-use non-uniformity (l. 396-397): the in-use machine "is strongly non-uniform - because its gear set is tied to the range, not because a gear machine is non-uniform."
18. The one-sentence difference (l. 549-553): "the top machine's gears have their teeth **two apart**, so each gear contributes a domino and a blocked stretch is a *tiling by dominoes* - which is why the top machine's record is 2m - (m mod 2), decided by counting and parity, and not by the sizes of the gears at all."
---

## The owner's words

1. (l. 8-10) Reported, not directly quoted: "the owner's CONSTRUCTION RULE of 2026-09-06: study the top machine on its own, on the raw line, not in the bottom's coordinate and not against the bottom's kills."
2. (l. 10-12) Reported: "the owner's analogy: the bottom machine is the motor, understood in depth; the top machine is the wheels, so far inferred only from the motor's odd behaviour. This branch builds the wheels."

## Open leads

1. W1 "Mechanism open." (l. 516); "as far as this branch got" (l. 618). Not picked up inside this document; the header (l. 4-6) points to register W24.
2. W2 "kept without mechanism" (l. 510, 518-520). Not picked up inside this document; header points to register W32.
3. Ladder rungs left as lower bounds (l. 339-340, 344-345): "37: >= 39" and "47: >= 37". 625-626) names six cut-off lengths "(L = 40, 38, 39, 41, 44, 46)", while l. 339-340 says "every value exact except the last rung of the first two".
4. "No interpretation against the twin conjecture is offered here; the clutch comes later." (l. 587).
5. L18 universal multiplicity and the below-record counts (l.
6. The gear-zone record location (L21) rests on "18 of 18 range machines" (l. 507-508); the statement "always in the gear zone" (l. 403-404) is open in this document.
