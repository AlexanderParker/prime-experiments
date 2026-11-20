# Lane 21 reader report (review 2026-11-14)

Files and line ranges read (paths relative to C:/dev/primes):

| # | file | range listed | range read |
|---|---|---|---|
| 1 | research/proof/top_machine_1.md | 1-626 | 1-626 |
| 2 | research/proof/top_machine_2.md | 1-1002 | 1-1002 |
| 3 | research/proof/top_machine_3.md | 1-983 | 1-983 |
| 4 | research/proof/top_machine_4.md | 1-786 | 1-786 |
| 5 | research/proof/top_machine_5.md | 1-890 | 1-890 |

Coverage: every line in the lane 21 list was read, in the order listed, with the Read tool in consecutive chunks (4,287 lines in all). Nothing in the list was left unread. Nothing outside the list was read apart from the list file itself (research/proof/review_2026-11-14/lists/lane_21.txt).

Item counts (numbered items under each letter):

| document | a objects | b laws | c regularities | d owner's words | e closings | f loose ends | g construction arguments |
|---|---|---|---|---|---|---|---|
| top_machine_1.md | 26 | 26 | 10 | 2 | 14 | 6 | 18 |
| top_machine_2.md | 22 | 20 | 10 | 3 | 12 | 9 | 20 |
| top_machine_3.md | 22 | 18 | 9 | 2 | 12 | 10 | 23 |
| top_machine_4.md | 16 | 14 | 9 | 3 | 16 | 10 | 11 |
| top_machine_5.md | 18 | 15 | 10 | 2 | 26 | 13 | 20 |
| total | 104 | 93 | 48 | 12 | 80 | 48 | 92 |

Notes on the classification used under letter e: where a closing fits none of the brief's classes (i)-(iv) and the document gives a reason (cost, budget, "not re-entered", or the line was proved rather than refuted), the entry says so in words instead of forcing a class. Under letter d, only document 5 quotes the owner verbatim; the other four report the owner's rule or direction in the document's own words, and two entries in document 4 are attributed by the document to "the brief" with no author named.

Conventions in this report: "(l. N)" is the source line number in the document of that section. Items are numbered within each letter so they can be counted. Quotes are verbatim from the document.

---

## Document 1: research/proof/top_machine_1.md, lines 1-626

Title (l. 1): "The top machine on its own terms (branch R4.b)". Header note (l. 3-6): law numbers map to the register, "L1-L21 = W1-W21"; the two facts called "W1" and "W2" in section 4 "are NOT register entries W1 and W2; they are closed at register W24 and W32 respectively."

### a. OBJECTS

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

### b. EXACT LAWS (with stated status)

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
14. L14 letters and alternation (l. 477-480): "0 exceptions in 816 runs. The fuel cap becomes k <= (x_k - x_0)/2 and is vacuous."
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

### c. UNEXPLAINED REGULARITIES

1. W1 (l. 512-516; data l. 211-214): "The counts of gap 3 and gap 5 are exactly equal in every wheel whose gears all exceed 7 (9 wheels) and unequal exactly when 7 is a gear (3 wheels)." Residue characterisation given; "Mechanism open." (Header l. 4-6 says this is closed at register W24; the closing is not in this document.)
2. W2 (l. 518-520): range record of a fixed-gear machine "climbs 21, 24, 27 (gears 7..31) and 15, 16, 17 (gears 13..41) as N goes 10^5, 10^6, 10^7, against wheel records 32 and 18". Listed under "Two measured facts kept without mechanism" (l. 510). (Header says closed at register W32.)
3. L18 universal record multiplicity (l. 361-365, 494-495): 18, 24, 480, 720 for m = 3, 4, 5, 6, "0 exceptions in 14 large-gear wheels"; also "the counts just below the record for even m (m = 4: 96, 24, 24 at gaps 7, 8, 9 in all three wheels; m = 6: 6,480, 1,440, 720 at gaps 11, 12, 13 in both)". No mechanism written.
4. L20 no fold (l. 193-198, 502-504): six classes mod 6 "differ from equality by at most 2" in every wheel. No mechanism written.
5. L9 (l. 214, 456-457): "Every gap length has an even count except length 1, in every wheel." Titled "mirror parity"; no derivation written.
6. Increment never exceeds 7 in 69 exact ladder steps (l. 351-354); outside the large-gear regime no rule for the increment is given.
7. Strike count per gear in the optimal cover "is about 2L/g" (l. 356-359), one cover quoted ({7,...,31}, L = 32). No mechanism written.
8. Near multiples of the small gears' wheel (l. 408-412): density in a window of +-5 is "1.62, 1.20, 1.05 times the mean; at +-20 it is 1.16, 1.09, 1.15; at +-100 and +-500 it is 1.00." Described as "the origin clump, repeated"; no derivation of the factors.
9. In-use density above the CRT product by 5-17% at every q and N (l. 393-394); named "the Buchstab excess", no mechanism written.
10. Gap-3 / gap-5 inequality when 7 is a gear (l. 213-214): "32 vs 34, 538 vs 590, 9,604 vs 10,766". No mechanism written.

### d. OWNER'S WORDS

1. (l. 8-10) Reported, not directly quoted: "the owner's CONSTRUCTION RULE of 2026-09-06: study the top machine on its own, on the raw line, not in the bottom's coordinate and not against the bottom's kills." Followed through: the whole document is built on the raw line (l. 32), bottom-machine documents used as "Inspiration only ... never compared during construction" (l. 20); result is laws L1-L21 (l. 416-508) and the comparison table of section 5 (l. 528-547).
2. (l. 10-12) Reported: "the owner's analogy: the bottom machine is the motor, understood in depth; the top machine is the wheels, so far inferred only from the motor's odd behaviour. This branch builds the wheels." Followed through: yes, this branch; verdict "A domino machine" (l. 566).

### e. CLOSINGS

1. P10 "top gears make it" (l. 604, 619-621). Class (i): "at {7,...,31}, L = 32, the strikes are 7:9, 11:6, 13:6, 17:4, 19:4, 23:4, 29:2, 31:2" (l. 357-358); "Refuted by the composition of the optimal covers: strikes per gear go as 2L/g."
2. P11 for a fixed gear set (l. 605, 622-624). Class (i): densities 0.310320 / 0.310458, 0.477890 / 0.478000, 0.584660 / 0.584475 (l. 373-375); "density flat to four or five figures on a range 10^4 times below the wheel."
3. P12 for the in-use machine (l. 606). Class (i): "at N = 10^7 the record positions are 161, 449, 1,079, 2,001, 2,549, 2,661 against Z = 3,137" (l. 398-399).
4. Gap of exactly 4 (l. 273-275, 434-437). Class (ii): proved impossible, L4.
5. Fuel cap as a brake in the top machine (l. 289-292). Class (ii): "On the raw line a = 2, so the cap reads k <= (x_k - x_0)/2 and is vacuous".
6. A fold / six-fold in the top machine (l. 196-198, 542). Class (i): "248, 247, 248, 248, 247, 247 of 1,485"; "**There is no fold.**"
7. A budget of size g for the record (l. 351-354). Class (i): "the increment ... never exceeds **7**, against new gears of size up to 97. There is no sign of a budget of size g".
8. A bijection for W1 by shift or reflection (l. 515-516, 615-618). Class (i): "all W shifts and all W reflections were tested at {11,13,17}, {13,17,19}, {17,19,23} and none carries one set to the other." Then: "The residue characterisation ... is as far as this branch got."
9. Asymptotics of the record (l. 555-558). Class (iii): "Prior art met and stopped: the longest pair-free run of a set of primes is the two-class Jacobsthal problem (one class: Jacobsthal 1961; Iwaniec 1978 for the bound). Nothing above re-derives an asymptotic for it".
10. The counts prod(g - 2), prod(g - 3), prod(g - 4) (l. 558-560). Class (iii): "the standard Hardy-Littlewood / Schemmel local factors ... used here as bookkeeping and not claimed."
11. The in-use density excess (l. 393-394). Class (iii): named "the Buchstab excess of a set defined by 'no prime factor in (q, Z]', not a two-tooth sieve deficit."
12. Scanning the period for the ladder (l. 612-614). Reason given, none of (i)-(iv): "Abandoned at seven gears (period 10^9 and rising). Replaced by the covering formulation (L16)".
13. The largest ladder rungs (l. 625-626). Reason given, none of (i)-(iv): "The covering search was cut off at one length per ladder (L = 40, 38, 39, 41, 44, 46); those rungs are lower bounds, not records".
14. "The top machine is non-periodic on a range" (l. 622-624). Class (i), same data as item 2; "The non-uniformity belongs to the *in-use* machine".

### f. LOOSE ENDS

1. W1 "Mechanism open." (l. 516); "as far as this branch got" (l. 618). Not picked up inside this document; the header (l. 4-6) points to register W24.
2. W2 "kept without mechanism" (l. 510, 518-520). Not picked up inside this document; header points to register W32.
3. Ladder rungs left as lower bounds (l. 339-340, 344-345): "37: >= 39" and "47: >= 37". The dead-ends list (l. 625-626) names six cut-off lengths "(L = 40, 38, 39, 41, 44, 46)", while l. 339-340 says "every value exact except the last rung of the first two".
4. "No interpretation against the twin conjecture is offered here; the clutch comes later." (l. 587).
5. L18 universal multiplicity and the below-record counts (l. 361-365) have no proof and no follow-up in this document.
6. The gear-zone record location (L21) rests on "18 of 18 range machines" (l. 507-508); the statement "always in the gear zone" (l. 403-404) is not proved in this document.

### g. CONSTRUCTION ARGUMENTS

1. Two teeth (l. 36-42, 420-421): the gear strikes pair n iff g | n or g | n + 2, so it has exactly two teeth at 0 and -2. Complete as written.
2. Arcs (l. 423-425): "the teeth 0 and g - 2 cut Z_g into the runs 1..g-3 and {g-1}." Complete as written.
3. Partner law (l. 267-271): a strike never comes alone because "the teeth are 0 and -2, so n = 0 forces n - 2 = -2 and n = -2 forces n + 2 = 0." Complete as written.
4. Forbidden gap (l. 273-274): a gap of 4 cannot occur because "it would need n + 2 struck with n and n + 4 both open, but the striker of n + 2 also strikes n or n + 4." Complete as written.
5. Origin clump (l. 78-82, 227-231): "every n whose two members have no prime factor in G is open, so near the origin the wheel carries a forced clump". Complete as written.
6. Mirror fixed point (l. 220-221): "W odd, so 2n = -2 has one solution". Complete as written.
7. Symmetry group (l. 236-238): "an affine map preserves the open set iff it permutes each gear's tooth pair {0, -2}, which forces (c, b) = (1, 0) or (-1, -2) modulo that gear." Brute force only at W = 1,001.
8. Conjugacy (l. 244-246): "n = 0 (mod g) iff 6k = 1, and n = -2 (mod g) iff 6k = -1 ... 6 is invertible mod W because every gear is at least 7." Its consequence (l. 250-253), "Every **metric** law ... does not [transfer], because the conjugating map is not an isometry", is stated as the organising principle and stops at the statement.
9. Two-gear both-strike count (l. 261-264): exactly 4 because "the four classes are n = 0/-2 (mod g) crossed with n = 0/-2 (mod h)."
10. Fuel cap (l. 289-292): "On the raw line a = 2, so the cap reads k <= (x_k - x_0)/2 and is vacuous ... a single gear can sweep half of any stretch." Stops there.
11. Two ceilings (l. 296-305): from the counts prod(g - 2 - L) and prod(g - 1 - L), "Hence two ceilings", longest run q' - 3 and longest step-2 chain q' - 2. The no-bottom-analogue remark: "the bottom's anchor contains 3, so a triple of open columns cannot become a prime triple."
12. Run spectrum (l. 202-206): "Because A is a polynomial of degree m in L, the run spectrum is a polynomial of degree m - 2", so a three-gear wheel gives an arithmetic progression of common difference 6.
13. Record as an exact cover (l. 309-312): "CRT makes every phase vector realisable, so this is an exact characterisation."
14. The pieces (l. 315-319): "A gear g > L + 1 can only contribute a **domino {x, x + 2}** or a singleton inside the window (its teeth are 2 apart; the other route between them, g - 2, is longer than the window) ... So the record block is a tiling of L consecutive integers by the gears' letters ... there are no flanks."
15. Parity law (l. 321-333): "with all gears large every piece is a distance-2 domino or a singleton, so L <= 2m; a distance-2 domino never crosses parity, so the evens of [0, L) and the odds of [0, L) must each be partitioned by same-parity dominoes plus singletons". Stops at its hypothesis "If every gear exceeds 2m + 1" (l. 321): once gears are small enough to reach across the block the document gives only the ladder table (l. 344-349), the measured bound 7 (l. 351-352), and the remark that the smallest gear "suppl[ies] the long letters that let the record exceed 2m" (l. 578-579).
16. Gear zone (l. 401-406): "For n <= Z the pair n is open iff both n and n + 2 are q-smooth, because any prime factor of a member that exceeds q is itself a gear. So [1, Z] is almost entirely struck". The further claim "the longest pair-free run of the in-use machine is always in the gear zone" stops at the measurement "18 of 18 range machines" (l. 507-508).
17. In-use non-uniformity (l. 396-397): the in-use machine "is strongly non-uniform - because its gear set is tied to the range, not because a gear machine is non-uniform." Stops at the statement.
18. The one-sentence difference (l. 549-553): "the top machine's gears have their teeth **two apart**, so each gear contributes a domino and a blocked stretch is a *tiling by dominoes* - which is why the top machine's record is 2m - (m mod 2), decided by counting and parity, and not by the sizes of the gears at all."

---

## Document 2: research/proof/top_machine_2.md, lines 1-1002

Title (l. 1): "The wheels, second pass (branch R4.b.ii)". Header (l. 3-4): "L22-L38 = W22-W38". Parent (l. 6-13): first pass, "21 laws L1-L21, two open facts W1 and W2"; "Three things it left standing: the pairwise laws were never pushed to three and four gears at once; W1 ... had a residue characterisation and no mechanism; W2 ... was a measurement at three values of `N` with no rule."

### a. OBJECTS

1. The real triple (l. 34-39): "The top machine's gears have **no free phase**. Every gear's two teeth are pinned at `n = 0` and `n = -2` of the *same* raw line ... A **real triple** is three distinct primes `g < h < k` ... with those pinned teeth, considered modulo `g h k`."
2. The joint census of a tuple (l. 41-49): residues split by "struck by all three / exactly two / exactly one / none (open)".
3. Total collision and mixed collision (l. 55-58, 304-309): all `m` gears strike on `2^m` classes, of which two, `n = 0` and `n = -2`, "have every gear using the *same* tooth, so that all `m` dominoes coincide"; "Every other all-struck class is a *mixed* collision, where the gears share the position but not the domino."
4. Trace (l. 61-63, 313-314): "In a window of `L` consecutive positions with every gear `> L + 1`, a gear's trace is empty, a singleton (cut by the window edge) or a domino `{x, x + 2}`."
5. Waste in a record cover (l. 66-68, 322-338): multiply-covered positions; table of pieces, coverage, waste by `m`.
6. The long letter as the parity-crossing piece (l. 79-82, 355-358): "`g - 2` is **odd** for every odd gear, so the long letter is the only piece in the machine that crosses parity."
7. The small part `S` (l. 368-369): "`S = {g in G : g <= F(G) + 1}`".
8. Gap of length `d` at `n`, forbidden set, marked/required classes (l. 95-108): "`n` open, `n + d` the next open pair"; per-gear forbidden classes and "some gear at class c" requirements.
9. `N_d(G)` and `E_g(S)` (l. 401-408): number of gaps of length `d` per wheel, as an inclusion-exclusion "over the set `S` of interior positions left uncovered".
10. Universal signature `c_e(d)` (l. 415-416, 486-488): "If every gear exceeds `d + 2` no class collapses, `|E_g(S)|` is the same integer `e(S)` for every gear, and `N_d` is a universal polynomial in the gears".
11. Moments `M_k(d)` and `r(d)` (l. 486-490): "`M_k(d) = sum_e c_e(d) e^k`"; "`r(d)` is the number of **vanishing moments**".
12. The parity covering number (l. 504-508): "the number of distance-2 dominoes needed to cover `d - 1` consecutive positions."
13. Free versus closed boundaries (l. 510-513): "the **record's** covering problem (L16) has *free* boundaries ... the **gap's** covering problem has *closed* boundaries".
14. `c(d)` and `F_range(N)` (l. 540-542): "`c(d)` the number of gaps `>= d` per period"; "`F_range(N) = max { d : W / c(d) <= N } - 1`". (Pre-registered form l. 154-158 uses gaps of length `> L`.)
15. Record blocks and first-occurrence positions (l. 569-573): the eight record blocks of `{7..31}` listed by position.
16. The corridor (l. 614-615): "Every open pair of every larger wheel must sit in an open residue of the smallest gears' wheel; that corridor is exactly the small wheel's own slot set".
17. Anchoring gear (l. 638): "An anchoring gear needs `g - 2 <= 2`, i.e. `g <= 4`." (l. 805: "one that folds the line").
18. Uniform descent (l. 190-192, 645-649): each corridor slot "carries exactly `prod_{g outside the small wheel} (g - 2)` open pairs of the larger wheel".
19. The cyclic gap word (l. 194-195, 651-654): "The cyclic gap word of the small wheel, read from the shield `n = -1`".
20. The metric anchor (l. 199-203, 665-667): "`q'` alone fixes every local metric quantity, and `m` alone fixes the record."
21. Removal and nesting (l. 208, 226-227): "`G' = G \ {q'}` (raising the split)"; "`Open(G) subset Open(G')`".
22. The in-use machine, extended (l. 589-590): "gears `(q, Z]`, `Z = floor(sqrt N)`, at `N = 10^7, 10^8, 10^9`".

### b. EXACT LAWS (with stated status)

1. L22 the gap census law (l. 708-718): formula for `N_d(G)`. "*Proof:* ... inclusion-exclusion over the uncovered interior positions, then CRT. *Verified:* 15 wheels, every gap length, and the exact full-period census of an eight-gear wheel to `d = 16` - **0 mismatches**." Not in the kernel (l. 991-994).
2. L23 the universal signature and collapse threshold (l. 720-723): "*Verified for `d <= 16`. New.*" Universal polynomials `N_1..N_7` written out at l. 418-424.
3. L24 W1 closed (l. 725-733): `N_3` and `N_5` same universal signature; "16 of 16 wheels including the eight-gear full period"; "`(3, 5)` is the **only** pair of gap lengths with identical universal polynomials, and 4 the only identically zero length, for `d <= 16`. *The first pass's W1 is proved.*"
4. L25 the degree law and universal record multiplicity (l. 735-742): "`N_d` has degree `m - r(d)` in the gears"; gear-independent "exactly when `r(d) = m`, with value `(-1)^m M_m(d)`"; "*Verified:* 0 mismatches over `m = 3, 4, 5`, `d = 1..14`, three disjoint gear sets each." The vanishing of the moments is "verified to `d = 16` and not proved" (l. 995).
5. L26 `r(d)` is the parity covering number; L4 is a boundary condition (l. 744-750): "For every `d <= 16` except `d = 4`"; "the two agree on the record itself in 15 of 15 wheels."
6. L27 L9 by arithmetic (l. 752-754): "`N_d` is odd iff `sum over even e of c_e(d)` is odd, which happens only at `d = 1`. `d <= 16`. *Second, independent proof of L9.*"
7. L28 joint census = CRT product; origin the only total collision (l. 756-762): "deviation 0 in 14 tuples"; `2^m` all-struck classes, exactly two with every gear on the same tooth. "*The count is standard CRT bookkeeping; the identification of the origin as the unique total collision is new.*"
8. L29 the collision law and the waste in a record (l. 764-771): proof given; "0 exceptions over all windows `L <= 12` and 1,354 triples"; waste rule "11 of 11, `m = 2..12`."
9. L30 the record of a triple or quadruple (l. 773-781): 5 / 6 and 8 / 9 by whether 7 is a gear; 1,540 triples and 7,315 quadruples of odd primes 7..97; "**0 exceptions.**"
10. L31 the sub-threshold reduction (l. 783-786): "`F_top(G)` is a function of `m = |G|` and of the sub-multiset `{g in G : g <= F_top(G) + 1}` alone"; "**90 comparable cases, 0 exceptions**, `m = 3..8`, large gears from four disjoint pools." Measured; the function is "tabulated, not derived" (l. 1000-1001).
11. L32 the range record is a first hit on the wheel's census (l. 788-794): "Agreement within one unit at 19 of 21 checkpoints over three eight-gear machines and `N = 10^4 .. 10^10`; first-occurrence positions within a factor of about 3 of `W / c(d)`." Wheel record reached at "10.9% of the period for `{7..31}`, 0.037% for `{13..41}`, 0.005% for `{19..47}`."
12. L33 the record blocks are pinned modulo the small gears (l. 796-799): "exactly **two** residues mod 1001 (a mirror pair, 308 and 660), one residue mod 11, one mod 17; the twelve blocks at `F - 1` occupy two residues mod 1001 and one mod 13. They form mirror pairs summing to `W - 33`. *Measured, exact over a full period; new.*"
13. L34 the corridor, and no anchor (l. 801-808): corridor `= prod (g - 2)` slots (7 small wheels, l. 950); uniform descent "5 of 5 wheels, 0 deviation"; "**No set of top gears can anchor, for any split.**"
14. L35 no direction (l. 810-811): gap word a palindrome; "6 of 6 wheels."
15. L36 the metric anchor (l. 813-818): "14 of 14 wheels, 0 exceptions."
16. L37 the removal law (l. 820-825): "16 removal steps over four chains and 3 of 3 nesting tests, 0 deviation."
17. L38 removal independence (l. 827-830): "In the large-gear regime `F_top(G \ {g})` is the same for every choice of `g`: 9 of 9 sets. It fails exactly outside the regime (`{7,11,13,17}`: 5 if 7 goes, 6 otherwise)."
18. L5 over a full period (l. 957): "open pairs `= prod (g - 2)` over a full 6.7e9 period | 1 eight-gear wheel | **0**".
19. In-use machine, measured (l. 592-605): "at `q = 5` the record run is `[161, 31,721]`, which is 99.8% of `[1, Z]`"; record "at `10^-5` to `10^-7` of the range" (8 machines tabulated).
20. Section 8 (l. 931-960) repeats each law with range and "**0**" exceptions; the one stated with slack is L32 (l. 959-960).

### c. UNEXPLAINED REGULARITIES

1. Vanishing moments (l. 995-997): "`M_k(d) = 0` for `k < r(d)` is verified to `d = 16` and not proved".
2. `r(d)` equals the parity covering number (l. 504-508): "15 of 15" for `d = 1..16`, `d != 4`. The equality of the moment count and the domino count is measured; no derivation written.
3. The top moments `(-1)^r M_r` (l. 496): 1, 2, 2, -, 2, 18, 96, 24, 24, 480, 6480, 1440, 720, 25200, 645120, 120960. Tabulated; no formula.
4. Signature sum over even `e` (l. 519-520): "`1` at `d = 1` and `0, 2, 0, 2, -4, 0, -8, 8, 0, 32, 0, 32, -64, 0, -128` afterwards - **even at every `d > 1`**". Computed to `d = 16`; no general argument.
5. `(3, 5)` the only coincident pair and 4 the only zero length (l. 476-478): by comparison of signatures over `d = 1..16`; no general argument.
6. L31's function (l. 380-397, 1000-1001): e.g. `m = 6`, small part `7, 11, 13` gives 19; `m = 8`, small part `7, 11, 13, 19, 23` gives 31. "tabulated, not derived".
7. L33 pinning (l. 579-587): single residue mod 11 and mod 17, two values mod 7, 13, 19, 23, four mod 29, 31; at `F - 1` single residue mod 13, six mod 17, 29, 31. One sentence of mechanism ("the record tiling assigns each small gear one specific piece, and that fixes its phase", l. 586-587); which gears are single-valued is measured at one wheel.
8. L32 scatter (l. 556-559): ratio `first / (W/c)` "runs `0.26, 1.91, 0.52, 0.89, 1.46, 0.93, 1.52, 2.78, 0.87` over `d = 25..33` - exponential-waiting scatter about 1, and nothing else."
9. In-use record start positions (l. 594-601): 161 at `q = 5` for all three `N`; 8,749, 19,601, 21,295, 13,311, 13,719 at `q = 7..19`, `N = 10^9`. No rule given for the positions.
10. Slope of the fixed-machine range record (l. 566-567): "about `+3` per decade for `{7..31}` and `+1.5` per decade for `{13..41}`".

### d. OWNER'S WORDS

1. (l. 7-8) Reported: "the owner's direction of 2026-09-06: **understand the wheels fully before the clutch**." Followed through: this branch; "No clutch in this branch, no interpretation against the twin conjecture" (l. 16-17); closes with "No interpretation against the twin conjecture is offered; no clutch." (l. 903). Result: laws L22-L38.
2. (l. 15-16) Reported: "Construction rule (R4, owner): the top machine on the **raw line**, on its own, with the bottom machine as inspiration only." Followed through: yes; the one table that sets the bottom's anchor beside the corridor is flagged "an arithmetic remark about the formula `g - 2`, not a comparison of machines" (l. 627-628).
3. (l. 848) Reported: "\"its own anchor is the wheel of its smallest gears\" (the construction rule's open question)". Followed through: predictions P12-P15 (l. 180-204) and section 3.8 (l. 612-667). What happened: "**answered, negatively and exactly** (L34): the corridor is the small wheel's own slots, of density at least 0.58, uniformly filled; anchoring needs `g <= 4`; and the small wheel is a palindrome (L35), so there is no direction either. What the smallest gear does instead is fix the metric (L36)".

### e. CLOSINGS

1. W1 (l. 474 "**W1 is closed.**", 725-733, 840). Closed as proved inside the document (L22-L24), with 16 of 16 wheels; not one of (i)-(v).
2. W2 "hard ceiling approached slowly" (l. 563-565, 793-794, 841). Class (i): "`{7..31}` reaches 32 at `N = 7.3e8`, 10.9% of its period ... W2's 'hard ceiling approached slowly from below' was an artefact of stopping at `N = 10^7`".
3. P5 as written, threshold `2m + 3` (l. 366-368, 915, 971-975). Class (i): "12 exceptions in 70: at `m = 7` with small part `{7, 13}` the record is 20 with large gears `19..37` and 19 with large gears `73..97`".
4. The hand-derived `N_6` (l. 918, 966-970). Class (i): "the true signature is `+1, -1, -3, +5, -2` at `e = 4..8`".
5. A top-machine anchor (l. 638-643, 801-808, 848, 889-890). Class (iv) in the document's own wording: "the obstruction is a count, not an accident of which primes were chosen, and it cannot be removed by choosing a different split"; "**There is no top-machine anchor, and the obstruction is a count.**" The count argument is given in the document (class (ii)): "An anchoring gear needs `g - 2 <= 2`, i.e. `g <= 4`."
6. A preferred direction in the small wheel (l. 651-656, 810-811). Class (ii) with data: palindrome "6 of 6 wheels"; "The mirror fixes the shield and reverses the cycle".
7. A deviation of the joint census of real triples/quadruples from the CRT product (l. 300, 756-762, 875-877). Class (ii) with data: "**Total deviation over the fourteen tuples: 0.**"; "CRT is a bijection ... that carries the pinned phases along with it". Labelled "standard CRT bookkeeping" (l. 761-762).
8. Removal independence outside the large-gear regime (l. 693-694, 828-829). Class (i): "`{7,11,13,17}` gives 5 if 7 goes and 6 otherwise, `{7,11,13,17,19}` gives 8 if 7 goes and 9 otherwise."
9. The census law by transfer matrix or DP (l. 976-979). Reason given, none of (i)-(iv): "`2^{d-1}` states and is no cheaper than the inclusion-exclusion; for `d > 20` neither is usable".
10. Searching for a bijection behind W1 (l. 980-983). "Not re-entered"; class (i) inherited: "the first pass had already refuted every shift and every reflection of `Z_W`", plus the in-document reason "the equality is an equality of per-gear class counts, not of sets".
11. Prior art (l. 851-858). Class (iii): "the standard Hardy-Littlewood / Schemmel local factors and ordinary inclusion-exclusion; the record itself is a two-class Jacobsthal function (Jacobsthal 1961, Iwaniec 1978 for the one-class bound). Nothing here is an asymptotic."
12. Interpretation against the twin conjecture and the clutch (l. 16-17, 903). Not worked by rule of the branch: "No interpretation against the twin conjecture is offered; no clutch."

### f. LOOSE ENDS

Section 10 (l. 987-1002) is headed "Left open, stated plainly and not worked":

1. "**L22 in the kernel.** ... the natural next Lean target: it would carry L4, L9, L15 and L18 with it, and it needs the same `Finset`-indexed CRT lemma that the first pass's two open items (L8's group count, L17's attainment) are blocked on." (l. 991-994)
2. "**The vanishing moments.** `M_k(d) = 0` for `k < r(d)` is verified to `d = 16` and not proved; a proof would make L25 (and therefore L18) a theorem, and would probably also give `r(d)` in closed form and hence a second proof of the parity law." (l. 995-997)
3. "**The census beyond `d = 20`.** Both known routes are exponential in `d`; the long tail of a wheel's census is currently only obtainable by scanning the period." (l. 998-999)
4. "**L31 as a formula.** ... the function itself is tabulated, not derived. The mechanism (only the odd long letter crosses parity) suggests a parity-refined covering bound per small gear, which was not attempted." (l. 1000-1002)

Elsewhere in the document:

5. "No literature search has been run for the top machine as an object; all of the above is prior art **not checked** except the two lines just given." (l. 857-858)
6. L23, L24's uniqueness clause, L26 and L27 are stated "for `d <= 16`" only (l. 723, 731-733, 744, 753).
7. L33 is measured at one wheel (`{7..31}`); no general statement of which gears pin (l. 796-799).
8. L32's two checkpoints off by two units are left as slack (l. 556, 959-960).
9. Two figures for the wheel of gears `7..31` are written: "`W = 6,692,988,905`" in P10 (l. 164) and "`W = 6,685,349,671`" in the results (l. 412, 530).

### g. CONSTRUCTION ARGUMENTS

1. Pinned phases (l. 34-39, 50-52, 279-281): "The top machine's gears have **no free phase** ... The only place the pinning is visible is the **origin**, where all three gears' teeth coincide; everywhere else CRT decouples them." The joint census must equal the CRT product "because CRT is a bijection `Z_{ghk} -> Z_g x Z_h x Z_k` and the pinned phases are carried along by it."
2. Origin as the unique total collision (l. 304-309): only `n = 0` and `n = -2` have every gear on the same tooth; "The origin clump (L6) is therefore not a separate fact: it is the shadow of the machine's single point of total collision."
3. Collision law (l. 63-66, 316-320): "pairwise intersecting distance-2 dominoes at positions `a <= b <= c` force `c - a <= 2`, so all three positions lie in `{a, a + 2}` and two of the three traces are the same trace ... **three gears can share a position only if two of them are doing exactly the same job.**" Hypothesis where it stops: "every gear `> L + 1`" (l. 313).
4. Waste (l. 322-338): with every gear large the record window is covered by `r` distance-2 dominoes, so even `m` is "a perfect tiling with no collision at all; the odd case carries exactly one unit of waste." Checked "11 of 11 cases".
5. The long letter breaks the parity bound (l. 355-362): "It breaks exactly when a gear is small enough to show its **long letter** `g - 2` inside the window, i.e. when `g <= L + 1`; and `g - 2` is **odd** for every odd gear, so the long letter is the only piece in the machine that crosses parity." Worked instance: "`[0, 6)` is covered by 7's long letter `{0, 5}` plus two dominoes `{1, 3}` and `{2, 4}`; at `L = 7` gear 7 repeats but still contributes only 2 positions, so `7 > 2 + 2 + 2` and the record stops at 6." The general argument stops at l. 1000-1002: "the function itself is tabulated, not derived ... a parity-refined covering bound per small gear, which was not attempted."
6. Why the `2m + 3` threshold failed (l. 366-368): "once `F` is much larger than `2m` a gear of size 19 or 23 is still inside the window and still shows its long letter."
7. Gap 3 and gap 5 forced classes (l. 100-108, 427-432): e.g. "`n + 1` struck needs `n = -1` or `-3`; `-3` would strike `n + 3`, so **`n = -1`**"; for `d = 5` "a gear at `n = -3`, which then strikes `n + 1` and `n + 3`, and a gear at `n = -4`, which then strikes `n + 2` and `n + 4`".
8. Why 7 and only 7 (l. 436-439): "A gear `g` can change `|E_g(S)|` only by dividing a difference of two of the classes involved ... For `d = 5` they are `2, 3, 5, 7`, so among gears (`g >= 7`) **only `g = 7`**, where `-7 = 0`."
9. Census law (l. 401-410, 714-716): open/struck conditions are per-gear residue conditions; each interior position needs some gear on one of two classes; inclusion-exclusion then CRT.
10. Degree law (l. 482-490): expanding in elementary symmetric polynomials, `N_d` "is a pure constant, independent of the gears entirely, exactly when `r(d) = m`". Stops at l. 995: the vanishing of the moments is "verified to `d = 16` and not proved".
11. Gap 4 as a boundary condition (l. 510-514): "`L = 3` is coverable by a domino plus a singleton, while the **gap's** covering problem has *closed* boundaries - the singleton's partner would have to fall on `n` or `n + 4`, which must be open."
12. L9 by arithmetic (l. 517-520): "Every gear is odd, so `prod (g - e)` is odd iff `e` is even." Stops at the computed sums for `d = 1..16`.
13. Range record as first hit (l. 540-544, 161-162, 566): "the record climbs when the prefix is long enough to expect one block of that length"; "a prefix record cannot fall". Stops at agreement within one or two units.
14. Record blocks pinned (l. 584-587): "This is the covering formulation read backwards: the record tiling assigns each small gear one specific piece, and that fixes its phase." Stops at that sentence.
15. In-use record in the gear zone (l. 603-608): "At larger `q` the record starts further into the zone and covers less of it ..., because more small primes are left out of the gear set and more `q`-smooth pairs survive." Stops at the statement.
16. No anchor (l. 180-187, 638-643): "The primes that can anchor are exactly 2 and 3, and 2 only because it is the unique prime dividing the tooth separation, which collapses its two teeth into one. Every top gear has `g >= 7`, hence `g - 2 >= 5` slots ... **No set of the lowest top gears can play the role 2, 3, 5 play**".
17. No direction (l. 654-655): "The mirror fixes the shield and reverses the cycle, so the top machine's small wheel has no left/right asymmetry at all."
18. Uniform descent (l. 648-649): "the small gears constrain *where* the open pairs are and not at all *how many* sit in each place." Rests on 5 of 5 wheels.
19. Removal (l. 698-700): "`N_1 = prod (g - 4)` divides exactly, by `q' - 4`. `N_2, N_3, N_5, ...` are sums of several products and do **not** divide by anything - their removal rule is term by term".
20. Removal independence (l. 690-696, 829): "**The record does not know which gear left, only that one did.**" Stops at the regime boundary: "It fails exactly where the regime fails".

---

## Document 3: research/proof/top_machine_3.md, lines 1-983

Title (l. 1): "The walk and the transforms of the top machine (branch R4.b.iii)". Header (l. 3-5): "L30-L45 = W39-W54. This document's L30-L38 CLASH with `top_machine_2.md`'s L30-L38; the register resolves the clash." Law numbers below are this document's own.

### a. OBJECTS

1. Pair view (l. 34-37): "`O = {n : forall g, n mod g not in {0, g - 2}}`, `|O| = prod (g - 2)` per wheel".
2. Single-number view (l. 38-39): "The object is the integer `n`; gear `g` strikes `n` iff `g | n`: **one tooth, at `0`.** Open integers `S = {n : forall g, n mod g != 0}`."
3. Twin candidate and `T` (l. 39-43): "A **twin candidate** is a run of three consecutive open integers `n, n + 1, n + 2`; it contains the open pair `(n, n + 2)`"; "`T = {n : forall g, n mod g not in {0, g - 1, g - 2}}`: **three teeth, at `0`, `-1`, `-2`, solid.**"
4. Gapped domino versus solid triomino (l. 45-46): "The pair view's teeth are a *gapped* domino `{0, -2}`; the triple view's are a *solid* triomino `{0, -1, -2}`. That difference is the branch's main mechanism."
5. The walk `L(x)` (l. 50): "`L(x) = min { j >= 0 : x + j in O }` the walk to the next open pair".
6. The twin-candidate walk `R(x)` and `F_3(G)` (l. 51-55): "`R(x) = min { j >= 0 : x + j in T }`"; "`max_x R(x) =: F_3(G)` is the longest stretch with no twin candidate."
7. The transforms (l. 57-61): Fourier "`f^(a) = (1/W) sum_n f(n) omega_W^{-a n}`"; bitwise "gear `g` is the periodic mask with ones at `0` and `-2`; blocked `= OR`, open `= AND` of complements, and `XOR` is the parity of the striker count."
8. mex (l. 65-66): "the least non-negative integer not in a given set".
9. `a_g`, `b_g`, `c_g^i` (l. 78, 99): "`a_g = (-x) mod g` and `b_g = (-x - 2) mod g`"; "`c_g^i = (-x - i) mod g` for `i = 0, 1, 2`".
10. All-struck count `C(j)` (l. 116): "`C(j) = #{x in Z_W : x, x + 1, ..., x + j - 1 all struck}`, `C(0) = W`".
11. `T(j, k, e)` (l. 134-135): "the number of `k`-subsets `S` of `[0, j)` with exactly `e` elements `s` such that `s - 2` is also in `S`."
12. General mex form and its AP terms (l. 153-155): "`L(x) = mex ( union_g ( {a_g, b_g} + g Z_{>=0} ) )`", with "`2 sum_g ceil((B + 1)/g)` terms".
13. `H_S` and the counting bound (l. 158): "`H_S = sum_{g in G, g <= L} 1/g`".
14. Landing, hop, hop chain, double hop (l. 176-185): "`y = x + L_G(x)`"; "`g` hops at `y` iff `y mod g in {0, g - 2}`"; `d1`, `d2` "the `G`-gap at `y`" and "at `y + 2`" (l. 189).
15. The nested form `W(i, x)` (l. 730-732): "`W(i, x) = y - x` where `y` starts at `x + W(i-1, x)` and is pushed to `(y + 1) + W(i-1, y+1)` while gear `i` strikes it."
16. Per-gear transform `u_g^(a)` and the shield coordinate (l. 207-211, 746): "`n' = n + 1` (the teeth become `+1` and `-1`, symmetric)".
17. Run indicator (l. 224-227): indicator of "a run of `L` open pairs starts here"; per-gear factor "a Dirichlet kernel of length `L + 2`".
18. Striker-parity bit (l. 238-239, 773-774): "The XOR of the gears' masks is the parity of the number of striking gears (a Liouville-type bit restricted to `G`)."
19. Correlation `B(d)` and `c_g(d)` (l. 261-262): "`B(d) = #{n : n and n + d both open} = prod_g c_g(d)`".
20. Holes (l. 269-272, 807-810): distances absent from the consecutive (gap) census.
21. Exact cover of a record block (l. 531-549, 785-786): a record block "struck **exactly once at every cell**"; table of "blocks covered exactly once".
22. The mean walk (l. 383-385): "`(1/W) sum_{j>=1} C(j)`".

### b. EXACT LAWS (with stated status)

None of L30-L45 is in the kernel in this document; l. 879-884 lists them as "Kernel-checkable next".

1. L30 the mex form (l. 578-595): "If every gear exceeds `2m`, then for every `x` `L(x) = mex { a_g , b_g : g in G }`". Proof written, QED. "0 mismatches over 1,448,287 positions in nine wheels. **Sharp**: at `{7,11,13,17}` (`q' = 7 < 2m = 8`) the identity fails at 36 positions."
2. L31 the location bound (l. 597-608): "If every gear is odd and exceeds `2m + 1` then `L(x) <= 2m - (m mod 2)`". Proof written. "Attained in every wheel satisfying the hypothesis".
3. L32 the general mex form (l. 610-620): for any gear set. Proof "Identical to L30 without the truncation step." "24,000 in-use walks, gear sets of 160-443 gears, `N = 10^6` and `10^7`, **0 mismatches**; 107 to 7,914 terms."
4. L33 the counting bound (l. 622-633): "`L <= 2m / (1 - 2 H_S)` provided `H_S < 1/2`". Proof written. "True at all twelve in-use machines; non-vacuous at two of them".
5. L34 the twin-candidate mex form (l. 635-644): "if every gear exceeds `3m`". Proof written. "0 mismatches in six large-gear wheels (1,397,654 positions) and in `{11,13,17}`." (Section 8, l. 951: "1,400,085 positions, 7 wheels".)
6. L35 the triple record (l. 646-664): "If every gear is at least `3m + 3` then `F_3(G) = max_x R(x) = 3m` exactly." Proof written (upper bound and attainment by CRT). "`m = 3, 4, 5`: `F_3 = 9, 12, 15`, seven wheels, 0 exceptions."
7. L36 walk distribution and gap census as second difference (l. 666-683): five identities, "exactly, for every gear set". Proof written. "0 mismatches on all five identities in ten wheels."
8. L37 the closed form of `C` (l. 685-709): "If every gear is at least `j + 2`, `C(j) = sum_{k, e} (-1)^k T(j, k, e) prod_g (g - 2k + e)`". Proof written. "0 mismatches in the six wheels where the hypothesis holds; `T` verified against brute force for `j = 0..12`."
9. L38 the hop law and the collapse (l. 711-728): "If `g > F_G + 3` the hop chain has length **at most 2**, a double hop occurs **iff** `y = -2 (mod g)` and the `G`-gap at `y` is exactly 2". Proof written. "Twelve layers, 391,048 positions: hop law 0 exceptions, longest chain exactly 2 in every layer, the double-hop rule 0 exceptions (3,280 double hops), the one-line formula 0 mismatches."
10. L39 the nested form and its cost (l. 730-738): "Exact against the scan in seven wheels; the mean number of hops per walk is below 1 in the large-gear regime (0.38 to 0.90 measured, against `sum_g 2/g` = 0.31 to 0.62)". No proof block.
11. L40 the per-gear transform (l. 740-759): proof written. "Exact DFT at five wheels, 32,077 frequencies, max error 1.1e-16; the shifted transform real to 1.1e-16."
12. L41 full spectral support (l. 761-771): "`O^(a) != 0` for every `a`, because `cos(2 pi a/g) = 0` needs `4a = g (mod 2g)` and `g` is odd." "Minimum magnitudes 3.3e-07 to 3.1e-05 over five wheels, never 0".
13. L42 the striker-parity bit (l. 773-783): "`#{even} = (W + prod(g - 4))/2`". Proof written. "10 wheels, exact."
14. L43 the record block is an exact cover; the XOR run reaches the record (l. 785-794): "In every wheel tested at least one record block is struck **exactly once at every cell**"; longest XOR run equals `F_top` "10 of 10, at both parities of `m`." Measured.
15. L44 the correlation is a true product (l. 796-805): proof written. "400 values, 10 wheels, 0 mismatches."
16. L45 the holes (l. 807-817): pair view "the only gap hole below the record is `d = 4` (L4), 10 of 10"; triple view holes `d = 2` and `d = 3`, proof written; "10 of 10."
17. Mean-walk identity (l. 383-395, 849-851): "`sum_x L(x) = sum_{j >= 1} C(j)` exactly"; "Verified to six decimals in seven wheels."
18. Section 8 (l. 944-966) lists seventeen statements, each with count and "0" exceptions.

### c. UNEXPLAINED REGULARITIES

1. L43 existence of an exactly-covered record block (l. 548-549, 785-786): "So an exactly-covered record block always exists" rests on "10 wheels"; no proof written. For odd `m` "two thirds of them are" (12 of 18 at four three-gear wheels, l. 536-539); the fraction has no derivation.
2. Mean hops per walk (l. 485-487): "about 1.24 to 1.45 times `sum_g 2/g` (the independent-hit expectation) - the excess is the double hops, which the chain law makes correlated." The factor is measured.
3. Double-hop counts per layer (l. 450-461): 2, 20, 224; 2, 32, 544; 2, 44, 896; 2, 56, 1,456. Exact counts, no formula given.
4. Tail of `C` (l. 366-378): the last values are 18 in all five three-gear wheels (including `{7,11,13}` at `C(5) = 18`) and "216, 72, 24" in the three four-gear wheels from 11 up; the document says only "The last nonzero value is the universal record multiplicity of L18 (18 at `m = 3`, 24 at `m = 4, 5`) reappearing as `C(F)`."
5. `F_3 = 9` at `{11,13,17}` although the hypothesis `>= 3m + 3` fails (l. 352, 356-357): "The hypothesis is sufficient, not necessary". No statement of the exact threshold.
6. Collapse holding outside its hypothesis (l. 471): lower machine `11,13`, gear 7 added last, "`g > F_G + 3`: no", longest hop chain 2, "holds". No comment.
7. Triple-view extra holes (l. 567-569): "`{16, 19, 20}` at `{7,11,13,17}`, `{14}` at `{11,13,17,19}` - a sparseness, not a structure."
8. In-use walk statistics (l. 405-423, 430-432): "median 2 to 10, 99th percentile 19 to 66, against records of 71 to 3,006." Measured; no rule.
9. Where the in-use machines cross `H_S = 1/2` (l. 439-441): "between `q = 19` at `10^6` and `q = 19` at `10^7`".

### d. OWNER'S WORDS

1. (l. 16-17) Reported: "Construction rule (R4, owner): the top machine on the **raw line**, on its own; the bottom machine as inspiration only; no clutch; no interpretation against the twin conjecture." Followed through: yes; closing line "No interpretation against the twin conjecture is offered; the clutch comes later." (l. 915).
2. (l. 19-20) Reported: "Deliverable (owner, this round): **a closed form for locating the next opening from any position, with a proof.**" Followed through: L30 (mex form, proof, every gear `> 2m`), L32 (general mex form for any gear set, proof), L34 (twin-candidate mex form), stated as "**The deliverable.**" at l. 823-833. What happened: exact with 0 mismatches in every test; in use "the form survives and only the cost changes" (l. 900), 107 to 7,914 terms; the in-use record is left: "this branch does not close it" (l. 905-906).

### e. CLOSINGS

1. The mex form outside `q' > 2m` (l. 325, 331-334, 593-594). Class (i): "at `{7,11,13,17}` (`q' = 7 < 2m = 8`) the identity fails at 36 positions."
2. Largest-first order for the layers (l. 463-469, 727-728). Class (i): "adding gear 7 last to `{11,13,17}`, `{13,17,19}`, `{17,19,23}` gives hop chains of length 3."
3. "vacuous at every in-use `q` and `N`" (l. 437-438, 928). Class (i): "**refuted at two of the twelve machines**", bounds "4,289 and 753 against records 136 and 71".
4. "The counting bound decides the in-use record." (l. 975-978). Class (i): "At `N = 10^7` every `q` tested has `H_S > 1/2` and the bound says nothing" (l. 436-437; `H_S` 1.311 to 0.507, l. 407-412).
5. "For odd `m` the XOR run falls short of the record." (l. 938, 979-981). Class (i): longest XOR run 5 = `F_top` 5 at four three-gear wheels, 10 = 10 at `m = 5` (l. 519-527).
6. Run-indicator spectral zeros (l. 509-512, 935, 982-983). Class (ii): "a nonempty run needs `L <= q' - 3` (L10), so `L + 2 <= q' - 1 < g` for every gear and no gear can divide `L + 2`."
7. A product formula for the walk-length distribution (l. 146-148, 706-709, 972-974). Class (ii) as written, by a stated reason and not by a quoted instance: "There is none, and the reason is structural: 'all struck' is a union condition, not a per-gear one, so `C(j)` is an alternating sum (L37)."
8. Reading the record off the spectrum (l. 230-234, 765-768, 974). Class (ii) as written, one-sentence reason: "it **cannot decide the blocked record** `F_top`, because `C(j)` is a signed sum of products (L37) and its positivity is not a support question."
9. The in-use record (l. 160-164, 903-906, 977-978). Set aside under an in-repo name, no refuting instance for a mechanism: "the in-use record is not a covering phenomenon but a gear-zone one (L21), and this branch does not close it."
10. Triple-view isolated holes under the record (l. 567-569). Class (v) with a phrase: "a sparseness, not a structure."
11. Prior art (l. 869-877). Class (iii): "The mex of a union of arithmetic progressions is the standard 'first uncovered point of a covering system'; nothing asymptotic is claimed. `F_top` is the two-class Jacobsthal function of the gear set and `F_3` its three-class analogue (Jacobsthal 1961; Iwaniec 1978 for the asymptotic) ... `prod(g-2)`, `prod(g-3)`, `prod(g-4)` are the usual Schemmel / Hardy-Littlewood local factors, used as bookkeeping."
12. Dirichlet-kernel form at `L = 1` (l. 507-509). Class (ii): "At `L = 1` the interval form does not apply (the two teeth are the *gapped* domino `{0, -2}`, not an interval)".

### f. LOOSE ENDS

1. "**Kernel-checkable next**, in order of cheapness: L30 and L34 ...; L45's triple-hole proof ...; L44 ...; L35's upper bound (... its attainment needs the same missing `Finset`-indexed CRT lemma as L17's); L36's identities ...; L42" (l. 879-884). Not done in this document.
2. The in-use record: "this branch does not close it" (l. 905-906).
3. L43: existence of an exactly-covered record block is measured at 10 wheels, not proved (l. 785-790).
4. L39: the nested form has evidence ("seven wheels") and no proof block (l. 730-735).
5. L37's closed form outside its hypothesis: "0.909091 (hypothesis fails at `j = 6`)" at `{7,11,13}` (l. 389); no form given when a gear is below `j + 2`.
6. The triple walk at `m = 5` (`{19,23,29,31,37}`): "(record only)", mex form not compared with the scan (l. 351).
7. The in-use test of the general mex form covers the pair walk `L` only (l. 399-401); the statement that the twin-candidate form is "exact for every gear set at all" with progressions (l. 829-830) has no in-use table.
8. Q7's prediction is worded for "every step of every ladder from `q' >= 7`" (l. 173-174); the test is twelve layers on machines of at most four gears (l. 445-461).
9. Numbering clash with `top_machine_2.md` L30-L38 (l. 4-5), deferred to the register.
10. "No interpretation against the twin conjecture is offered; the clutch comes later." (l. 915)

### g. CONSTRUCTION ARGUMENTS

1. The spawning observation (l. 9-13): "a gear's struck set is a disjoint union of dominoes `{x, x + 2}` ... If the blocked stretch is that rigid, then **the walk from an arbitrary position to the next opening should be computable from the residues alone**, without scanning the line."
2. Mex form (l. 82-85, 586-591): "a set of at most `2m` numbers cannot contain all of `0, 1, ..., 2m`, so `M <= 2m < g` for every gear ... the congruences are equalities, so no gear strikes `x + M`." Stops at its hypothesis "every gear exceeds `2m`"; l. 332-333: "it fails exactly where the small gear repeats inside the window."
3. Location bound (l. 91-96, 600-605): "If both `a_g` and `b_g` lie in `[0, 2m]` then `b_g = a_g - 2` ... So the listed numbers inside `[0, 2m]` form at most `m` pairs of equal parity, plus singletons." Hypothesis: every gear odd and `> 2m + 1`.
4. General mex form (l. 610-617): for any gear set, "Identical to L30 without the truncation step"; needs "any bound with `L(x) <= B`" to truncate.
5. Counting bound (l. 627-630): "Gear `g` strikes at most `2 ceil(L/g)` of `L` consecutive positions ... `L <= sum_{g > L} 2 + sum_{g <= L} (2L/g + 2) = 2m + 2 L H_S`." Stops at "provided `H_S < 1/2`" (l. 625); l. 436-437: "At `N = 10^7` every `q` tested has `H_S > 1/2` and the bound says nothing."
6. Triple record (l. 651-662): "since `g >= 3m + 3 >= L + 2`, at most one block meets the window and the window cannot split one, so the trace is a *solid* interval of at most 3 cells. Hence `L <= 3m`. Attainment: assign gear `i` the block `[3i, 3i + 3)` ... CRT realises the phase vector". "*The parity defect is a property of the separation, not of the tooth count.*" Hypothesis: every gear `>= 3m + 3`.
7. Pair piece cannot tile (l. 658-660): "The pair machine's piece is the **gapped** domino `{x, x + 2}`, which lies in one parity class and therefore cannot tile an interval; that is the whole source of the `- (m mod 2)`."
8. Walk distribution (l. 675-677): "Inside a gap of length `d` beginning at an open `a`, the values of `L` are `0, d-1, d-2, ..., 1`".
9. `C` is not a product (l. 706-709, 844-847): "'all struck' is not a per-gear condition, while 'all open' is. That is the exact reason the walk's distribution is harder than the run spectrum, and the reason the record cannot be read off a product (L41)." Stops at the statement.
10. Closed form of `C` (l. 694-698): "`|U(S)| = 2|S| - e(S)` because the only coincidence `-s = -s' - 2` is `s' = s - 2` (the other, `s' - s = g - 2`, needs `g <= j + 1`)." Stops at hypothesis "every gear is at least `j + 2`".
11. Hop law and collapse (l. 189-192, 721-723): "The teeth are `0` and `-2`, so from a strike at `y = 0` the next strike of the same gear is at `y + g - 2 > y + F_G + 1`, past the next `G`-opening; from `y = -2` it is at `y + 2`, which is a `G`-opening only if `d1 = 2`, and the strike after that is at `y + g > y + F_G + 3`." Stops at hypothesis "`g > F_G + 3`".
12. Smallest-first (l. 169-173, 737-738): "adding gears in increasing order makes the new gear the largest so far ...; largest-first would put the small gears, the only ones with a long letter inside the window, last, where they break every bound."
13. Mean hops (l. 199-201): "each gear hits a given landing with probability `2/g`, so the expected number of hops is `sum_g 2/g < 1` for large-gear sets". Measured value is 1.24 to 1.45 times that (l. 485-487); the argument stops at "the excess is the double hops, which the chain law makes correlated."
14. Per-gear transform and shield coordinate (l. 750, 752-756): "`sum_r u(r) omega^{-ar} = 0 - 1 - omega^{2a}`"; "the top machine is the `u = 1` machine, and the bottom's fold is replaced by one translation."
15. Full support (l. 220-222, 761-762): "`cos(2 pi a/g) = 0` needs `4a = g (mod 2g)` and `g` is odd."
16. Run-indicator zeros unreachable (l. 509-512): "a nonempty run needs `L <= q' - 3` (L10), so `L + 2 <= q' - 1 < g` for every gear".
17. What the spectrum can decide (l. 765-768): "`A(L) = prod(g - 2 - L)` is a product, and a product vanishes iff a factor does, at `L = q' - 2` - and it **cannot decide the blocked record** `F_top`, because `C(j)` is a signed sum of products (L37) and its positivity is not a support question." Stops at the statement.
18. Parity bias (l. 781): "`sum_n (-1)^{number of strikers}` factors over the gears as `prod_g ((g - 2) - 2)`."
19. XOR bound from below (l. 249-250, 786-790): "since `{XOR = 1}` is contained in `{blocked}`, the longest run of ones of the striker-parity bit equals `F_top` exactly". The equality rests on the measured existence of an exactly-covered block ("In every wheel tested"); for odd `m` "the 'one unit of waste' of L17 is paid by a gear whose second tooth falls outside the window, not by a doubly covered cell." Stops at the measurement.
20. Correlation product (l. 801-802): "'Both open' is a per-gear condition forbidding `{0, -2} u {-d, -d-2}`, whose size is 4 minus the overlaps, and the only overlaps are `d = 0, +-2 (mod g)`."
21. Holes (l. 807-808, 812-815): "Since `c_g(d) >= g - 4 > 0`, the correlation never vanishes"; triple view: "so `x = -3 (mod g)`, and that gear then strikes `x + 1, x + 2, x + 3`. So the next twin candidate is at `x + 1`, or at `x + 4` or beyond."
22. In-use cost (l. 428-430): "a gear larger than the record contributes a term only when its residue happens to land inside the window".
23. Verdict (l. 892-895): "the whole metric behaviour of the machine - the record `2m - (m mod 2)`, the increments `+3, +1`, the impossibility of a gap of 4 - is the combinatorics of those `2m` numbers falling into same-parity pairs `{a, a - 2}`."

---

## Document 4: research/proof/top_machine_4.md, lines 1-786

Title (l. 1): "The in-use next-opening bound (branch R4.b.iii.a)". Header (l. 3-5): "L46-L56 = W55-W65. This document's L50-L56 CLASH with `top_machine_5.md`'s L50-L56; the register resolves the clash." Spawned by (l. 8-13) "the one open item that branch left": the covering bound "goes vacuous inside the range where the machine is actually used".

### a. OBJECTS

1. The in-use machine (l. 15-20): "The top machine with the gear set it is used with: `G = {primes in (q, Q]}`, acting on the pair coordinate over a range `[1, N]`, with `Q = floor(sqrt(N))` in the standard use."
2. Core and tail (l. 38-40): gears `{g in G : g <= F_top + 1}` - "Call those the **core** gears and the rest the **tail**, of size `t = m - |core|`."
3. The domino cost `D(U)` (l. 46-50, 569-570): "`U` is the set of cells of `[0, L)` that no core gear strikes"; `D(U)` is "the sum, over the maximal step-2 runs of `U` inside each parity class, of `ceil(run/2)`".
4. The additive form and the capacity form (l. 59-67): "`F_top` = (the core's own record) + `2t` - (parity defect)"; "`F_top ~ max{L : L - K(L) <= 2t}` with `K(L)` the core's best coverage of `[0, L)`".
5. `S(q, Q)` (l. 77, 488): "`S(q, Q) = {n <= Q - 2 : n, n + 2 both q-smooth} = {s_1 < ... < s_k}`".
6. `s(q)` (l. 91-92): "the largest `n` with `n` and `n + 2` both `q`-smooth (finite, Stormer)".
7. `u` (l. 131, 488-489): "the first open pair at or after `s_k + 1`"; in P7 "the (measured) distance from `Q` to the first opening above it".
8. `F_zone(q, Q)` (l. 308, 491): the zone record, "blocks starting at or below `Q`".
9. `A(q, N)` (l. 143-144, 308-309): "the maximum walk over `x in (Q, N]`"; "the above-zone record `A(q, N)` (blocks starting above `Q`)".
10. `L*(q)` (l. 113-115): "`L*(q) = exp exp ( 1/2 + sum_{p <= q} 1/p - M )`, `M = 0.26149721` (Mertens)".
11. The smooth-pair (Stormer) list (l. 210-224): "The openings below `Q` are a *finite* list - the solutions of the Stormer problem 'both members `q`-smooth'".
12. The first-hit model (l. 331-333): "`ln(Np) / (-ln(1-p))`" with `p` the density.
13. Certified cover (l. 426-427): "An explicit cover of `[0, L)` - one phase per gear, built greedily smallest gear first - is a certificate that `F_top >= L` (L16)."
14. Covering pattern and its union bound (l. 446-452): "a pattern using the gear set `U` admits at most `2^{|U|}(N / prod U + 1)` positions `x <= N`".
15. The covering engine (l. 190, 390): "core traces enumerated exactly, tail counted by the domino cost".
16. The crossover `N` (l. 328-329, 618): "Each `q` has one crossover `N`, after which the zone wins at every larger `N`".

### b. EXACT LAWS (with stated status)

1. L46 the gear-zone identity (l. 473-485): "For every `n` with `1 <= n <= Q - 2`, the pair `n` is open **iff** `n` and `n + 2` are both `q`-smooth." Proof written, QED. "36 in-use machines, 53 to 1,226 gears, `N = 10^5..10^8`: 130,230 cells and 4,019 openings, **0 exceptions**."
2. L47 the in-use record is the largest gap of a finite list (l. 487-501): `F_zone(q, Q) = max ( max_i (s_{i+1} - s_i - 1) , u - s_k - 1 )`; `F_range(N) = max(F_zone(q, Q), A(q, N))`. "*Proof of the zone part.* Immediate from L46". "Value **and** position, 36 machines, **0 exceptions**; and at all 24 points of the `Q` sweep at fixed `N = 10^7`."
3. L48 the proved lower bound (l. 503-516): `F_range(N) >= max ( max_i (s_{i+1} - s_i - 1) , Q - 2 - s_k )`; for `Q > s(q)`, "`F_range(N) >= sqrt(N) - s(q) - 2`". Proof written; "unconditional". "True at all 36 machines; ratio true/bound **1.000 to 2.000**, and **exactly 1.000 at 17 of 36**."
4. L49 no bound in `q'` and `m` of the parity kind (l. 518-528): "`F_range(N) >= (m log m)/2 (1 + o(1)) - s(q)`"; "Measured `F_range / 2m` at `q = 5`: 1.50, 2.60, 3.39, **4.02** at `N = 10^5..10^8`"; "36 machines; the ratio is monotone in `N` at every `q <= 11`."
5. L50 where the covering bound dies (l. 530-542): alive "exactly while `H_S = sum_{q < g <= F} 1/g < 1/2`", in "Mertens form" `F < L*(q)`, values `L*(5) = 35` ... `L*(37) = 514`. "The criterion classifies **35 of 36** machines correctly; the single miss is `q = 19`, `N = 10^7`". "Where the bound is alive it is **40 to 50 times loose**."
6. L51 the ceiling on union bounds (l. 544-557): "`d <= 2 log N / log q'`". Proof written. "Measured, the in-use record exceeds that ceiling by a factor **4 to 520**."
7. L52 in use the tail is empty (l. 559-566): "an explicit cover certifies `F_top(G) >= L` with `L` from 974 to 104,259, in every case at least `Q - 1`"; "26 of 27 in-use machines (the exception has the weakest certificate)."
8. L53 the core/tail rule for the wheel record (l. 568-586): `F_top(G) = max { L : min over core phase vectors of D(U) <= t }`. Proof written. "**0 mismatches on 13 independently known records** ...; and exact decisions on 89 consecutive-prime sets."
9. L54 the additive form holds exactly when the core is empty (l. 588-596): "agrees at **64 of 89** consecutive sets, and those 64 are precisely the sets with an empty core ... It fails at **all 25** sets with a nonempty core."
10. L55 no saturation; the record is linear in the largest gear (l. 598-612): "at `q = 5` it is `Q - 160 - u` for every `Q` from 316 to `10^6`"; "24 sweep points at fixed `N = 10^7` ...; 12 further points on the fixed region." Measured, with a two-part mechanism stated.
11. L56 the two regimes and the crossover (l. 614-623): "`F_range(N) = max(F_zone, A)`"; first-hit model "to within a factor **0.97 to 2.38**"; "The zone wins in **26 of 36** machines; the above-zone record wins in 10, all with `q >= 13` and `N <= 10^6`."
12. THEOREM "the in-use walk in the gear zone; proved" (l. 629-646): for `1 <= x <= Q - 2`, "`L(x) = min { n in S : n >= x } - x` if such an n exists, and otherwise `L(x) = u - x`"; "Only the number `u` ... is not determined by `q`".
13. The smooth-pair lists (l. 199, 214-224): "computed complete below `10^13`"; largest members 160, 8,748, 19,600, 246,400, 672,280, 23,718,420, 23,718,420, 354,365,440, 9,447,152,317 for `q` = 5, 7, 11, 13, 17, 19, 23, 29, 37.
14. Section 9 (l. 754-765): eight statements with counts; exceptions 0 except "in use the tail is empty ... 1 (weakest certificate)" and "the covering bound alive iff `F < L*(q)` ... 1 (boundary, `H_S = 0.507`)".

### c. UNEXPLAINED REGULARITIES

1. `s(19) = s(23) = 23,718,420` (l. 221-222): the two lists end with the same two members; no comment.
2. Identical zone records at different `q` (l. 247-253): `q = 13` and `q = 17` at `N = 10^8` both "2,141" at "6,049"; `q = 23` and `q = 29` at `N = 10^8` both "735" at "7,039". No comment.
3. Above-zone record against the first-hit model (l. 343-345): "Ratio 0.97 to 2.38 over all 36, drifting upward with `q` and with `N`: the openings above the zone are more clustered than independent". The clustering has no mechanism written.
4. Above-zone records coinciding across `q` (l. 317-321, 339-340): 66 at 1,793 for `q = 23` and `q = 29` (`N = 10^6`); 203 for `q = 19` and `q = 29` (`N = 10^8`). No comment.
5. Fixed region `(10^6, 10^7]` (l. 375-384): record 200, 203, 252, 266, 419, 1,511 at `q = 5`; "Same at `q = 19` (86, 89, 136, 203, 419, 1,511)" - the last two values coincide. The merge law is named as mechanism; no rule for the values.
6. `F_range / 2m` at `q = 5`: "1.50, 2.60, 3.39, **4.02**" (l. 524), "the ratio is monotone in `N` at every `q <= 11`" (l. 528). Measured.
7. Certified `F_top / 2m` "runs 3.1 to 42.5 and grows with `N`" (l. 442, 564). These are greedy lower-bound certificates; the true `F_top` of the in-use sets is not computed.
8. The crossovers (l. 328-329): "`q = 13` and `17` between `10^5` and `10^6`, `q = 19, 23, 29, 37` between `10^6` and `10^7`, `q = 5, 7, 11` never". Measured.
9. "The worst ratios (1.9 to 2.0) are all at `N = 10^5, 10^6` with `q >= 23`" (l. 280-281).

### d. OWNER'S WORDS

1. (l. 22-23) Reported: "Construction rule (R4, owner): the top machine on the raw line, on its own; no clutch; no bottom machine; no interpretation against the twin conjecture." Followed through: yes; "No interpretation against the twin conjecture is offered; the clutch does not appear." (l. 732).
2. (l. 59-60) "The shape the brief pre-registers - `F_top` = (the core's own record) + `2t` - (parity defect)". The document attributes this to "the brief" and does not say who wrote the brief. Followed through: tested on 89 sets (L54). What happened: "agrees at **64 of 89** ... precisely the sets with an empty core ... fails at **all 25** sets with a nonempty core" (l. 589-591).
3. (l. 149-158, 610-611) "the brief's expectation" of a smallest-gear ceiling and of saturation in the largest gear (section heading "The smallest-gear ceiling and saturation"; "Predicted correction to the brief's expectation"). Again attributed to "the brief". Followed through: `Q` swept from 100 to `10^6` at fixed `N = 10^7` and a fixed region `(10^6, 10^7]`. What happened: "**The expected saturation does not occur, in either form.**" (l. 610-611); "There is no ceiling in `q'`, and none in `m`." (l. 694).

### e. CLOSINGS

1. The additive form (l. 59-63, 419-422, 588-596). Class (i): "`{13, ..., 41}` has `m = 8`, `F_top = 18` ... the additive form gives `5 + 10 = 15 != 18`"; "fails at **all 25** sets with a nonempty core, and by a lot (15 against 18, 20 against 27, 22 against 32)."
2. `s(7) = 448` (l. 226-228, 744). Class (i): "the list continues to 4,800 and 8,748".
3. P3, tail nonempty in use (l. 559-566, 742). Class (i): certified covers "with `L` from 974 to 104,259, in every case at least `Q - 1`"; "the tail is *empty* in 26 of 27 machines".
4. P7's ratio `[1.00, 1.05]` (l. 746). Class (i): "the ratio is 1.000-2.000".
5. P8, record block at `s(q) + 1` (l. 258-259, 747). Class (i): "at `q = 13` it moves from 485 to 2,001 to 6,049 as `Q` grows past successive members of the list."
6. P9, `A < F_range` and `A <= 400` (l. 326, 345-346, 748). Class (i): "the above-zone record wins in **10**"; "`A` reaches 419 at `N = 10^8` - the pre-registered ceiling of 400 is **refuted by 19**."
7. P10 second half, `A` saturates (l. 372-386, 749). Class (i): "on a fixed region above every zone the record still climbs 200 -> 1,511".
8. Saturation in the largest gear (l. 367-370, 779-782). Class (i): "186, 858, 3,006, 9,846, 31,560, 99,990, 999,876 against `Q` = 316, ..., 1,000,000."
9. "The record always sits in the first stretch." (l. 783-786). Class (i): "False at 10 of 36 machines, all with `q >= 13` and `N <= 10^6`".
10. A bound on the in-use walk in `q'` and `m` (l. 518-526, 771-774). Class (ii) from L48 plus the relation "`Q ~ (m/2) log m`", with data: "`F_range / 2m` is measured at 1.5, 2.6, 3.4, 4.0 and still climbing. The covering bound is the wrong shape, not merely loose."
11. A union-bound proof of the in-use bound (l. 544-552, 775-778). Class (ii): L51, "It stops at `2 log N / log q'` (10 to 19 on the machines measured, against records of 113 to 9,846)". Also worded as counting, class (iv): "**The in-use next-opening bound is not reachable by counting.**" (l. 554); "**Where every counting proof must stop.**" (l. 688).
12. An upper bound on the walk above `Q` (l. 122-126, 554-557, 651-656). Class (iii): "the above-zone half is the existence of a pair `n, n + 2` both free of primes in `(q, Q]` inside a short interval - a two-dimensional sieve lower bound"; "it is measured, not bounded."
13. The covering/parity apparatus in use (l. 564-566, 720-722). Class (i) via the certificates: "*the parity law and the covering bound are statements about the tail, and in use there is no tail.*"
14. L50's single miss (l. 301-302, 537-538). Closed with a phrase, class (v): "a boundary case of the asymptotic constant".
15. L52's single exception (l. 440-441, 563). Closed with a phrase, class (v): "the exception is the weakest certificate".
16. Prior art (l. 696-701). Class (iii): "`F_top` is the two-class Jacobsthal function of the gear set (Jacobsthal 1961; Iwaniec 1978 for the asymptotic) and is not what the in-use range record measures. The finiteness ... is Stormer's theorem (1897), made effective by Lehmer (1964); the lists here are computed complete below `10^13` and used as data. Mertens' constant supplies the closed form `L*(q)`."

### f. LOOSE ENDS

1. "**What is not proved, and why.** An upper bound valid for `x > Q` ... is measured, not bounded." (l. 651-656)
2. The number `u`: "Only the number `u` - the first opening above the zone - is not determined by `q`" (l. 645-646).
3. The true `F_top` of the in-use gear sets: only greedy certificates (l. 426-442); the machine `q = 37`, `N = 10^6` is left with "four gears above the certified bound" (l. 440-441).
4. Clustering above the zone: "more clustered than independent" (l. 343-345), not followed.
5. "`A` grows like a power of `log N`" (l. 619-620; P9 "polylog growth", l. 177): stated; no fit is tabulated and the P9 scorecard line (l. 748) does not score it.
6. The capacity form "`F_top ~ max{L : L - K(L) <= 2t}`" (l. 65-67) is predicted and has no scorecard line of its own.
7. The lists are "computed complete below `10^13`" (l. 199); that nothing lies above `10^13` rests on the cited theorem, not on a computation in this document.
8. "18 of the 36 rows shown; the other 18 also agree" (l. 256); the rest are in untracked results (l. 185).
9. Numbering clash with `top_machine_5.md` L50-L56 (l. 4-5), deferred to the register.
10. "No interpretation against the twin conjecture is offered; the clutch does not appear." (l. 732)

### g. CONSTRUCTION ARGUMENTS

1. Gear-zone identity (l. 85-87, 477-479): "let `n` be open and let `p > q` divide `n` or `n + 2`. Both are at most `Q`, so `p <= Q`, so `p in (q, Q]` is a gear and strikes `n` - a contradiction." Stops at `n <= Q - 2` ("the two boundary cells `Q - 1`, `Q` can be open through a prime factor in `(Q, Q + 2]`", l. 484-485).
2. Record as the largest gap of a finite list (l. 496-497): "inside `[1, Q - 2]` the open cells are exactly `S(q, Q)`, so the pair-free blocks are exactly its gaps."
3. Lower bound (l. 263-266, 510-513): "Consecutive members `a < b` of the smooth-pair list below `Q - 2` bound a block every cell of which is struck ... and beyond the last member `s_k` every cell up to `Q - 2` is struck".
4. No parity-kind bound (l. 107-112, 518-523): "Since `Q ~ (m/2) log m`, L48 gives ... so the in-use record exceeds the large-gear parity value `2m` by an unbounded factor, and no bound linear in `m` can hold."
5. Core/tail rule (l. 52-56, 574-580): "A gear `g > L + 1` shows within the window either the domino `{x, x + 2}` or, at the ends, one cell; a domino covers two cells of one parity class, adjacent in that class, so pieces are never shared between runs and a run of `k` needs at least `ceil(k/2)` of them ... A gear `g <= L + 1` has a `g`-periodic trace which must be taken as it is, so those are enumerated." Stops at the enumeration of core phase vectors (no closed form for the minimum).
6. Why the additive form fails (l. 63-65, 593-595): "A core gear placed in a window longer than its own record contributes `2 ceil(L/g)` cells, not the two it contributes inside its own record, so its help grows with the window it is helping to fill; the additive form assumes it is constant."
7. In use there is no tail (l. 559-566): certified covers give `F_top >= Q - 1`, "so `{g in G : g > F_top + 1}` is **empty**: every gear is a core gear ... the parity law and the covering bound are statements about the tail". Rests on certificates at 26 of 27 machines.
8. Union-bound ceiling (l. 446-452, 548-552): "consistency pins `x` in at most two classes mod `g`, and the positions `x <= N` carrying a given pattern number at most `2^{|U|}(N/prod U + 1)`, informative only while `prod U <= N`. Each gear covers at most two cells of a window shorter than itself, so `|U| >= d/2` and `prod U >= q'^{d/2}`." The line stops at l. 555-557: "the above-zone half is ... a two-dimensional sieve lower bound - and the union bound stops four to five hundred times short of the truth", and l. 656: "it is measured, not bounded."
9. No saturation (l. 604-607): "(i) The gear zone is `[1, Q]`, not `[1, sqrt N]`: for `n <= Q` a prime factor above `q` is at most `n <= Q` and hence a gear, so L46 holds with `Q` whatever `N` is. (ii) Above the zone each new gear strikes `2N/g` cells of any region and every strike can merge two blocks into one (L13), so no gear size is ever without effect."
10. Where the covering bound survives (l. 541-542): "The bound survives only at large `q` and small `N` - exactly where the record has left the gear zone (3.5) and is a first-hit object. It never sees the gear-zone record."
11. Zone versus above-zone (l. 326-328, 618-620): the above-zone record wins "exactly where `Q` is still small enough that the `q`-smooth pairs are dense"; "`F_zone` grows like `Q` while `A` grows like a power of `log N`". Stops at the measurement.

---

## Document 5: research/proof/top_machine_5.md, lines 1-890

Title (l. 1): "Sliding the split down (branch R4.b.v)". Header (l. 3-6): "L50-L59 = W66-W75. This document's L50-L56 CLASH with `top_machine_4.md`'s and its L57-L59 with `top_machine_6.md`'s; the register resolves the clash." Because of the clashes "every citation below names the document" (l. 24-26). Law numbers below are this document's own unless a document is named.

### a. OBJECTS

1. The machine with a small gear (l. 32-34): "Gear set `G` of pairwise coprime integers, each `>= 2`. Gear `g` strikes the pair `n = (n, n + 2)` iff `n = 0` or `n = -2 (mod g)`."
2. The three tooth regimes (l. 36-48): `g = 2`: "the two teeth **coincide** (`0 = -2 mod 2`)", "a single cell, every 2"; `g = 3`: "the two teeth are **adjacent** (`-2 = 1 mod 3`)", "a **solid** domino `{x, x + 1}`"; `g >= 5`: "a **gapped** domino `{x, x + 2}`". "Gear 5 is the first gear whose domino is gapped *with the gap inside the period*".
3. The two coordinates (l. 54-57): "Pair coordinate: the raw line, teeth `{0, -2}`. Column coordinate: `k` with members `6k - 1`, `6k + 1`; gear `g` strikes column `k` iff `k = +-u_g (mod g)` with `u_g = 6^{-1} mod g`. The conjugacy ... exists iff `gcd(6, W) = 1`."
4. The three transitions T5, T3, T2 (l. 69-98): "gear 5, the gapped domino appears"; "gear 3, the domino becomes solid"; "gear 2, the teeth coincide".
5. The five definitions of "retains the simplicity" (l. 166-187): (a) the mex closed form is exact; (b) the parity law holds; (c) the record is a tiling by free dominoes; (d) the symmetry group is exactly `(Z/2)^m`; (e) the record depends on `m` and on the gears `<= F + 1` only.
6. "rel" (l. 102): "the law's truth is a relation between `q'` and `m`, not an absolute floor."
7. `t_g` and "the corrected form" (l. 253-257, 590): "`t_g = |{0, -2} mod g|` (2 for `g >= 3`, 1 for `g = 2`)"; "the constant is replaced by `|{0, -2} mod g|` ... that is the only change made."
8. `q_odd` (l. 589): "the smallest odd gear".
9. `M(x)` (l. 592-593): "`M(x) = mex {(-x) mod g, (-x - 2) mod g : g in G}`".
10. The mirror-self-paired gap (l. 612-614): "the gap `[a, a + d]` with `2a + d + 2 = 0 (mod W)`, the one carried to itself by `n -> -n - 2`."
11. The sub-lattice coordinate, `F_r(G)` and `F_col` (l. 528-530, 687-689): "the record of the same gear set in the sub-lattice coordinate - the machine with teeth `{0, -2 r^{-1}}` modulo each gear - and `F_col = F_6` is the bottom machine's record in **columns**."
12. `M_B(x)` with a cut-off `B`, and its certificate (l. 541-545, 700-707): "`M_B(x) = mex ( union_g { a_g + k g , b_g + k g : k >= 0 , term <= B } )`; `M_B(x) <= B ==> the next open column after x is exactly x + M_B(x)`", with `a_g = (u_g - x) mod g`, `b_g = (-u_g - x) mod g`.
13. Anchoring gear (l. 396-398, 729-730): "A gear folds the line - leaves exactly one open residue - iff `g - t_g = 1`".
14. The forward letter of the landing's tooth (l. 507, 720-722): "`2` in the pair coordinate ..., `2u_g` or `g - 2u_g` in the column coordinate, according to which tooth was hit."
15. Structure versus value (l. 786-794): "One half is *structure* ... The other half is *value* ... Those need a floor on `q'`".
16. Composite-gear probes (l. 175-176, 248): "odd composite but pairwise coprime gears (`9, 15, 21, 25, 27`) so that the boundary can be hit at every `m`."
17. The bottom machine as a top machine (l. 197-198, 485): "the gear set `{5..q}` in the column coordinate is the bottom machine's anchor-235 machine".
18. The fixed gear set on a range (l. 570): "Fixed gear set `{q'..97}` on `[1, 10^7]`".

### b. EXACT LAWS (with stated status)

1. L50 the sharp mex criterion (l. 592-610): "`M(x) < q' ==> L(x) = M(x)`, and consequently `F_top(G) < q'` implies the mex closed form is exact at every position." Proof written, QED. "**94,774 positions with `M(x) < q'` across 18 wheels with `q'` from 2 to 13, 0 exceptions**"; "The criterion `F < q'` predicts '0 failures' correctly in **26 of 26** gear sets".
2. L51 exactly one odd gap length (l. 612-622): "In every wheel exactly one gap length has an odd count, and it is the length of the unique **mirror-self-paired** gap". Evidence only: "15 wheels, `q'` from 2 to 13". "it needs no hypothesis at all".
3. L52 every counting law is a tooth-count law (l. 624-642): nine formulas with `t_g`; "exact for **every** gear set of pairwise coprime integers `>= 2`". "23 wheels: wheel count 23 of 23, run counts 138 of 138 ..., step-2 chain counts 92 of 92 ..., `N_1` ... 23 of 23, the census law every `d <= 12` - **0 mismatches in all of them**; **720 correlation values in 18 wheels, 0 mismatches**; **59,141 frequencies in 17 wheels, max error 6.7e-16**; the parity bias exact in 18 of 18".
4. L53 the two ceilings, corrected (l. 644-652): longest run "`max(q' - 3, 1)`"; longest step-2 chain "`q_odd - 2`". Mechanism stated. "run: 23 wheels; chain: **14 of 14, 0 exceptions**".
5. L54 the symmetry group, corrected (l. 654-662): order "`2^{#{g in G : g odd}}`", adjacency subgroup `Z/2`. Mechanism stated. "brute force over all `W^2` affine maps of `Z_W` at `W = 30, 70, 105, 165, 210, 286, 385`".
6. L55 the sharp parity threshold (l. 664-678): `F_top(G) = 2m - (m mod 2)` iff the record cover is a tiling by free distance-2 dominoes, exactly when "`q' >= 2m + 1` (m even), `q' >= 2m + 3` (m odd)". Mechanism stated. "35 gear sets, `m = 2..8` ...: **7 boundary pairs, 0 exceptions**. The tiling/parity equivalence: **28 of 28**."
7. L56 the anchor rescaling law (l. 680-698): "`F(G + {2}) = 2 F_2(G) + 1`, `F(G + {3}) = 3 F_3(G) + 2`, `F(G + {2, 3}) = 6 F_col(G) + 5`". Mechanism stated. "**30 of 30 exact**, 10 base gear sets and three anchors each, records from 5 to 107."
8. L57 the next open column of the bottom machine (l. 700-716): Proof written, QED. "**890,501 certified walks, 0 mismatches**, over `{5..q}` for `q = 7..31`; `B = F` certifies every position at 4 to 70 terms, `B = 2m` certifies 99.2-99.7% at 4 to 34 terms."
9. L58 the hop collapse transfers; the double-hop rule changes (l. 718-727): "pair coordinate: 18 ladder steps including `M` containing 2 and 3, longest chain exactly 2 in every one ... Column coordinate: 4 layers of `{5,7,11,13,17}`, **10,860 hits, 0 exceptions** to the modified rule, longest chain 2."
10. L59 the anchoring dichotomy (l. 729-741): a gear folds the line iff `g = 3` or `g = 2`; "Evidence. the whole of 3.1 and 3.2".
11. The law table (l. 270-335): for each law of documents 1-3, the "smallest smallest-gear at which the law **as written in its document** is still true", over "23 wheels ...; plus 18 ladder steps, 6 range machines to `N = 10^7`, and 8 column machines `{5..q}`" (l. 265-266). Measured floor 2: L1 teeth, L2 shield, L3, L4, L7 mirror, L11 (corrected), L12, L13, L14, L16, L22, L28 (both parts), L31 (document 2), L35 (document 2), L37 `W` divides, L32 general mex, L36 `C`-identities, L38 hop chain bound, L39, L40/L42/L44 (corrected), L41, L45 pair hole. Floor 3: L1 slot count, L5, L6 antipode and clump, L7 unique fixed point, L8, L10 chain, L37 open divides. Floor 5: L2 arcs, L9, L10 run, L15, L19, L20, L27, L34, L36 (document 2), L37 `N_1` divides, L33 counting bound ("5, and only for small `m`"), L34/L45 triple view. Floor 7: L30 (document 2). Floor 11: L24. "rel": L17, L18, L23, L25, L26, L29, L37 `F` step, L38 (document 2), L30/L31/L35/L37/L43 (document 3). "not tested" / "untested here": L21, L32, L33 (document 2).
12. Kernel names cited with their hypotheses (l. 15, 104-128): "The conjugacy L19 (kernel-checked, `TopMachine.conjugacy`)"; `card_open_residues` (`3 <= g`), `open_residues` (`3 <= g`), `not_strikes_neg_one` (`2 <= g`), `partner`, `strikes_iff_domino`, `no_gap_four` (none), `wheel_count` (gears `>= 3`, coprime), `two_open` (gears `>= 5`), `origin_clump` (gears `>= q' >= 3`), `open_mirror` (none), `affine_group` (gears prime, `>= 5`), `no_long_run` (`5 <= q'`), `chain_law`, `merge_law` (none), `parity_law` (odd, `> 2m + 1`), `exists_column` (`gcd(6, W) = 1`).
13. The conjugacy checked directly (l. 486-488): "**0 mismatches** at `{5,7}`, `{5,7,11}`, `{5,7,11,13}`, `{5,7,11,13,17}`, `{7,11,13}`".
14. The fixed sets on a range (l. 570-583): density against the corrected CRT product, "ratios 0.9998 to 1.0016"; gaps of 4: 0 at every `q'`; gaps of 1: 0 at `q' = 2, 3`.
15. Section 8 (l. 838-870): twenty-nine statements, each with range and "**0**" exceptions.

### c. UNEXPLAINED REGULARITIES

1. L51 (l. 612-618): "exactly one odd length and exactly one self-paired gap, the two agreeing every time" in 15 wheels; no proof block. "The odd length is `1` for every `q' >= 5` ..., `3` or `15` or `21` at `q' = 3`, and `6` at `q' = 2`"; no rule for which.
2. The hop chain bound below its hypothesis (l. 327): "**the bound holds at every `q'`**: 18 ladder steps, longest chain exactly 2 everywhere". No mechanism written for the bound outside `g > F_G + 3`.
3. The mex form exact with `F = q'` (l. 420-421, 609-610): "`{6,7,11}` and `{10,11,13,17,19}` have `F = q'` and the form is still exact." No account.
4. (b) and (c) the same condition (l. 425-429): "These two turned out to be **the same condition**: over 28 gear sets ... **28 of 28, 0 exceptions.**" Measured equivalence.
5. Certification rate at `B = 2m` (l. 561-562): "certifies 99.2% to 99.7% of positions". Measured.
6. Mex failure rates by `q'` (l. 407-414): 30.3% to 69.6% at `q' = 2`; 22.7% to 45.4% at 3; 2.86%, 6.25%, 3.08% at 5; 0.21%, 0.65% at 7; 0.042% at 9. Measured.
7. Records with small parts (l. 468-470): "every `m = 4` set with small part `{2,3}` has `F = 17`; every `m = 5` set with small part `{2,3,5}` has `F = 29`; every `m = 6` set with small part `{2,3,5}` has `F = 41`." Tabulated values of the L31 function.
8. Record multiplicity at `q' = 5` (l. 294): "`{5,7,11,13}` has 4 record blocks, `{5,11,13,17}` 2, against 24 for large-gear `m = 4`". "Not pursued" (l. 885).
9. The column run ceiling (l. 505): "**measured 2 for every `{5..q}`, `q <= 31`** - the bottom's alignment law".
10. Density of the fixed sets on `[1, 10^7]` (l. 572-581): ratio to the corrected CRT product 1.0009, 1.0016, 1.0014, 1.0007, 1.0001, 0.9998.

### d. OWNER'S WORDS

1. (l. 9-13) Quoted verbatim, "the owner's question of 2026-09-06": "I wonder how much we learned about the top machine can apply to the bottom one; a way to try that would be to imagine a top machine that starts at gear 2, then 3, then 5, etc. and see if the proofs hold true there (what is the smallest top machine that retains the simplicity)." Followed through: the whole branch - a law-by-law table at `q' = 2, 3, 5, 7, 11, 13` (l. 270-335), five definitions of "retains the simplicity" with measured thresholds (l. 402-481), and a transfer list to the bottom machine (l. 483-519). Predictions were "derived from each law's stated mechanism and from the exact hypothesis its Lean statement carries ..., not from any measurement" (l. 63-65); the results are measurements on wheels. What happened: "**The smallest top machine that retains the simplicity is `q' = 5` for everything structural and for the conjugacy, `q' = 3` for the symmetry group, and nothing absolute for the record.**" (l. 796-797); "**The anchor rescaling law** (L56): `F(G + {2,3}) = 6 F_col(G) + 5`, exact, 30 of 30 - the quantitative answer to the owner's question about the record." (l. 755-756); "**What the record theory gives the bottom machine is a rescaling, not a transfer.**" (l. 803); "**The one record law that transfers whole is the sub-threshold reduction** ... That is the law to carry across the split." (l. 811-814). Three rows of the table were left unmeasured (l. 887-890).
2. (l. 21-22) Reported: "Construction rule (R4, owner): the machine on the raw line, on its own. No clutch beyond the conjugacy itself; no interpretation against the twin conjecture." Followed through: yes (l. 816).

### e. CLOSINGS

1. "The parity law fails first at `q' = 2m + 1`." (l. 829, 876-878). Class (i): "`{9,11,13,17}` F = 8, **yes**" (l. 438); "it fails there only at odd `m`."
2. "The record is a free-domino tiling iff `q' > F + 1`." (l. 830, 879-881). Class (i): "Refuted at `{5,7}`, `{9,11,13,17}`, `{13,17,19,23,29,31}` and `{17,19,23,29,31,37,41,43}`, where `q' = F + 1` and the tiling is still free."
3. "The mex form needs `q' > 2m`." (l. 418-419, 882-883). Class (i): "**`{6, 11, 13}`** has `q' = 6 = 2m` ... but `F = 5 < 6` and the mex form is exact at all 858 positions."
4. The record theory at `q' = 5` (l. 354-357). Class (i): "`F` is 9, 13, 10, 24 at `{5,7,11}`, `{5,7,11,13}`, `{5,11,13,17}`, `{5,7,11,13,17}` against the parity values 5, 8, 8, 9 ... The mex form fails at 2.9% to 6.3% of positions."
5. Transfer of the parity law and the mex closed form to the bottom machine (l. 803-805). Class (i): "The parity law and the mex closed form both fail at `{5..q}` for `m >= 3`, because the small gears recur inside the window".
6. The universal record multiplicity below `q' = 7` (l. 294, 884-886). Class (i): "`{5,7,11,13}` has 4 record blocks and `{5,11,13,17}` has 2, both `m = 4`. Not pursued; it is document 2's L25 with the gear-independence hypothesis broken".
7. Document 2's L32 and L33 and document 1's L21 at small `q'` (l. 297, 309-310, 887-890). Class (v) with a reason: "Not tested in this branch - they need whole-period scans of wheels containing 2 and 3 ... and were out of budget here. Left open".
8. The conjugacy below `q' = 5` (l. 295, 351-352). Class (ii): "the map does not exist for `q' <= 3` because `gcd(6, W) > 1`".
9. The twin-candidate view when 2 or 3 is a gear (l. 323, 374-375). Class (ii) with data: "`{0, -1, -2} = Z_3`, so no `n` starts three consecutive open integers. Measured 0 in every wheel containing 3."
10. Document 1's L9 as written (l. 284, 618-619). Class (i): "at `q' <= 3` the count at `d = 1` is 0"; "false as soon as `N_1 = 0`; L51 is the true statement".
11. "No fold" at `q' <= 3` (l. 296, 370). Class (i): "`q' = 2`: every open pair odd; `q' = 3`: every open pair `= 2 (mod 3)`".
12. The group `(Z/2)^m` with gear 2 (l. 283, 384-386). Class (i): "orders 4, 4, 8, 4, exactly `2^{#odd gears}`".
13. Value formulas written with the constant 2 at `g = 2, 3` (l. 278, 280, 285, 291). Class (i): "at `q' = 2` the product is 0 and the truth is `prod (g - |teeth|)`"; clump "`q' = 2`: measured 1, formula gives `-1`"; run "`q' = 3` and `q' = 2` give 1". Replaced by L52 and L53.
14. Document 2's L26 at `q' = 5` (l. 302). Class (i): "gives 5 for `{5,7,11}` against the true 9".
15. Document 2's L30 (one bit) with small gears (l. 307). Class (i): "5 (`{11,13,17}`), 6 (`{7,11,13}`), 9 (`{5,7,11}`), 11 (`{2,3,5}`), 14 (`{3,5,7}`)".
16. Document 3's L35 (`F_3 = 3m`) at `q' = 5` (l. 324). Class (i): "`F_3 = 18, 34, 28` against `3m = 9, 12, 12`".
17. Document 3's L43 with small gears (l. 332). Class (i): "fails at `{5,7,11,13}` (10 v 13), `{3,5,7}` (5 v 14), `{2,3,5}` (3 v 11)".
18. Document 3's double-hop rule below its hypothesis (l. 327). Class (i): "`{2,3,5}+7`, `{3}+5`, `{3,5}+7`, `{3,5,7}+11` have double hops that are not 'tooth `-2` and lower gap 2'".
19. Document 3's L45 holes with small gears (l. 334-335). Class (i): "at `q' = 3` the holes are every `d` not divisible by 3, at `q' = 2` every odd `d`"; triples "at `q' = 5` the holes are `d = 2, 3 (mod 5)`, not `{2,3}`".
20. The counting bound with gear 2 (l. 322, 390-391). Class (ii): "**vacuous for every gear set containing 2**, because `1/2` alone reaches the threshold"; also "dead at `{5,7,11,13}` (`H_S = 0.511`)".
21. The uncorrected two-per-gear column mex (l. 559, 563-566). Class (i): "24,102 wrong" of 200,000 at `{5..31}`; "wrong at 12% of positions".
22. The forbidden gap 4 in the column coordinate (l. 515). Class (i): "**`{5,7,11}` has no hole at all** - every gap from 1 to 6 occurs."
23. The partner law and the parity law (with L26, L29) in the column coordinate (l. 514, 517). Closed by a one-sentence reason each, no instance quoted: "the partner of a strike is at distance `2u_g`, which differs from gear to gear"; "a distance-`2u_g` piece does not lie in one parity class, so there is no parity obstruction to tiling".
24. The origin clump and the gear zone in the column coordinate (l. 516, 519). Closed with a phrase, class (v): "a distance on the raw line"; "a smoothness statement about the raw line".
25. Four predicted floors of the law table (l. 824). Class (i), by measurement: "L6's antipode holds at `q' = 3` ...; L14's alternation holds at `q' = 2` (predicted 3); L40, L42, L44 hold at `q' = 2` once the per-gear factor is written with the actual tooth set (predicted 3); L38's hop bound holds at every `q'` (predicted relative)".
26. Prior art (l. 776-780). Class (iii): "The rescaling `F(G + {2,3}) = 6 F_col(G) + 5` is the familiar observation that a Jacobsthal-type function of a sifted set scales with the modulus of the fold; it is used here as an exact identity between two machines, not as an asymptotic. `prod (g - 2)`, `prod (g - 3)`, `prod (g - 4)` are the usual Schemmel / Hardy-Littlewood local factors."

### f. LOOSE ENDS

1. "**Document 2's L32 and L33 ..., and document 1's L21 (the gear zone), at small `q'`.** Not tested in this branch ... Left open, and noted as the only rows of the law table with no measurement." (l. 887-890)
2. The universal multiplicity at `q' = 5`: "Not pursued" (l. 884-886).
3. L51 has evidence (15 wheels) and no proof block; the odd length at `q' = 3` ("`3` or `15` or `21`") has no rule (l. 616-618).
4. L50 is "*Not necessary*" (l. 609-610); the exact condition for the mex form is not given.
5. The hop chain bound at every `q'` (l. 327) has no proof outside `g > F_G + 3`; no corrected pair-coordinate double-hop rule is stated for the four small-gear cases listed there.
6. L53, L54, L55, L56 carry "*Mechanism*" and "*Evidence*", L58 and L59 "*Evidence*" only; in this document only L50 and L57 carry "*Proof*".
7. Kernel hypotheses reported as not sharp, with no kernel change recorded here: `two_open` "The Lean hypothesis `5 <= g` is **not sharp**; 3 suffices" (l. 279); `affine_group` "is the odd-gear case" (l. 661-662).
8. S11's prediction "`B = 2m` suffices at every `x`" and "10^6 positions per gear set" (l. 215-216); measured: `B = 2m` certifies 99.2-99.7%, and the larger wheels were taken "at 200,000 evenly spaced positions of `[0, 10^6)`" (l. 547-548, 561-562).
9. Two growth-rate predictions have no scorecard line: T3(ii) "the record grows like `3` per gear rather than `2`" (l. 82) and T2(vii) "the record grows by about 6 per further gear" (l. 97-98).
10. "That is the law to carry across the split." (l. 813-814), said of the sub-threshold reduction; no follow-up in this document.
11. Column-coordinate tests stop at `q <= 31` (l. 547) and at "4 layers of `{5,7,11,13,17}`" (l. 725-726).
12. Numbering clashes (l. 4-6, 24-26), deferred to the register.
13. "No interpretation against the twin conjecture is offered; no clutch beyond the conjugacy itself." (l. 816)

### g. CONSTRUCTION ARGUMENTS

1. When the conjugacy exists (l. 15-19, 349-352): "the map `n -> 6^{-1}(n + 1)` exists exactly when `6` is invertible modulo the wheel, i.e. exactly when neither 2 nor 3 is a gear"; "Below 5 there is no column coordinate to be conjugate to, because 2 and 3 are the gears that *make* it."
2. The three tooth regimes (l. 36-48): what `{0, -2}` looks like modulo `g` fixes the piece: one cell at `g = 2`, a solid two-cell block at `g = 3`, a gapped domino from `g = 5`.
3. Gear 3 (l. 77-87, 359-375): "`-2 = 1 (mod 3)`, so gear 3's struck set is `{n = 0, 1 (mod 3)}` - a **solid** two-cell block ..."; hence "no two open pairs are ever adjacent", "the piece **crosses parity**, which is why the parity law's mechanism is gone", "`{0, -1, -2} = Z_3`, so no `n` starts three consecutive open integers."
4. The forbidden gap survives small gears (l. 83-84, 276, 367-368): "the partner law is still true (`0 -> -2 = 1 -> 0`)"; "`0 -> -2` is a strike at distance 2 for `g = 3` (`-2 = 1`) and for `g = 2` (`-2 = 0`) too".
5. Gear 2 (l. 89-96, 377-391): "one tooth, one slot"; "**all open pairs are odd**, so every gap is even"; "the mirror has **two** fixed points (`W` even)"; "`c = +1` and `c = -1` are the same map modulo 2"; the counting bound is vacuous "because `1/2` alone reaches the threshold".
6. Gears 2 and 3 together (l. 96-97, 392-393): "**with 2 and 3 together the open pairs are exactly `n = 5 (mod 6)`** - one slot in six, the bottom machine's anchor recovered as a two-gear top machine."
7. The anchoring dichotomy (l. 396-398): "A gear folds the line (leaves one slot) iff `g - |teeth| = 1`, i.e. `g = 3` (two teeth, adjacent) or `g = 2` (one tooth). Every `g >= 5` leaves at least 3 slots. So **the two anchoring gears are 2 and 3 and there are no others**".
8. The sharp mex criterion (l. 599-603): "since `j < q' <= g` and both sides lie in `[0, g)`, the congruence is an equality"; "Conversely `M(x) >= q'` forces `L(x) >= q'`, so every failure of the mex form sits at a position whose walk is at least `q'`." Stops at the "*Not necessary*" cases (l. 609-610).
9. The parity threshold (l. 449-456, 670-673): "To beat the parity value the machine must cover `L = F + 1` cells, and the only parity-crossing piece is a gear's long letter `g - 2` (odd), available iff `g <= L + 1`. For **even** `m` ... `m + 1` gears in all, one too many. For **odd** `m` ... `m` gears exactly. **The long letter is worth a cell only at odd `m`.**" The written count considers spending one long letter.
10. The two ceilings (l. 648-650): "A run of `L >= 2` needs every gear to miss `L + 2` consecutive residues, impossible unless `g >= L + 3`; a run of 1 always exists. A step-2 chain lives inside one parity class, on which gear 2 imposes nothing at all, so gear 2 is invisible to the chain ceiling."
11. The symmetry group (l. 658): "Modulo 2 the two signs coincide, so gear 2 contributes one sign choice, not two."
12. The anchor rescaling (l. 691-695): "If a gear leaves one slot mod `r`, every open pair lies in that class, so a maximal struck run is exactly `r` times a struck run of the sub-lattice machine plus the `r - 1` positions of the class that fall outside it at the two ends. The sub-lattice machine has teeth `{0, -2}` rescaled by `r^{-1}`; for `r = 6` that is precisely `+-6^{-1}`, the column coordinate, which is L19."
13. The column mex and its recurrences (l. 563-566, 709-711): "Every `j <= B` is correctly classified ... So if the mex of the listed set is at most `B`, it is the true walk"; "**the small gears 5, 7, 11, 13 recur inside the window and each contributes `2 floor(B/g) + 2` numbers, not 2.**"
14. Why the record theory fails at `q' = 5` (l. 354-357): "because gear 5 (and 7, 11, 13) sits inside the record window and shows its long letter."
15. What transfers (l. 200-207, 510-519): counting and symmetry laws transfer "because the conjugacy is a bijection of residues"; the partner law does not because "the partner of a strike is at distance `2u_g`, which differs from gear to gear, so the struck set is not a union of dominoes of one width"; the parity law does not because "a distance-`2u_g` piece does not lie in one parity class"; "The forbidden gap dies with the first gear whose `u_g > 1`."
16. The tooth-count substitution (l. 253-257): "every count law of the three documents is written with the constant `2` ... because a gear was assumed to have **two distinct teeth**. In the scripts the constant is replaced by `|{0, -2} mod g|`".
17. The census law at small gears (l. 298): "the inclusion-exclusion is written with `|E_g(S)|` and so absorbs every collapse at `g = 2, 3` automatically".
18. The odd gap length (l. 612-622): the one odd count belongs to "the unique **mirror-self-paired** gap"; at `{7,11,13}` it is "`[499, 500]` ...: **the antipodal adjacent open pair, identified as a property of the machine rather than of a coordinate.**" Stops at evidence (15 wheels).
19. The double-hop rule in two coordinates (l. 507, 718-722, 727): "a double hop occurs iff the `G`-gap at the landing equals the **forward letter of the landing's tooth**"; "*The chain bound survives the change of coordinate; the rule that names the number 2 does not.*"
20. Triple holes at `q' = 5` (l. 335): "gear 5's triomino makes the next twin candidate `1` or `4, 5, 6` away".

---

## Cross-document note (within this lane's five files only)

Letter f asks for loose ends "that nothing later picks up". A reader of this lane can check that only against the later files of the same lane. What the later files say:

- Document 1 f1 (W1, mechanism open): taken up in document 2, L22-L24, "**W1 is closed.**" (doc 2 l. 474).
- Document 1 f2 (W2, kept without mechanism): taken up in document 2, L32, "**replaced**" (doc 2 l. 841).
- Document 1 f5 (L18, no proof): taken up in document 2, L25, "**derived**" (doc 2 l. 845); the vanishing of the moments it rests on is "verified to `d = 16` and not proved" (doc 2 l. 995).
- Document 1 f6 (record in the gear zone, measured): taken up in document 4, L46-L48 (proved iff, record as the largest gap of a finite list); document 4 also reports the record outside the zone at 10 of 36 machines (doc 4 l. 326).
- Document 1 f3 (ladder rungs left as lower bounds): document 4 says 89 consecutive-prime sets "`q' = 7..41`, `m = 3..12`, all decided exactly" (doc 4 l. 407); the values of the two rungs are not printed in any of the five files.
- Document 1 f4, document 2 e12, document 3 f10, document 4 f10, document 5 f13 (the clutch; interpretation against the twin conjecture): not taken up in any of the five files.
- Document 2 f1 (L22 in the kernel): not taken up in documents 3-5.
- Document 2 f2 (vanishing moments), f3 (census beyond `d = 20`), f5 (literature search not run): not taken up in documents 3-5.
- Document 2 f4 (L31 as a formula): taken up in document 4, L53, "*This is L31 (`top_machine_2.md`) made into a formula*" (doc 4 l. 584-586), with the core phase vectors enumerated; confirmed down to `q' = 2` in document 5 (doc 5 l. 308).
- Document 2 f7 (L33 pinning measured at one wheel): "untested here" in document 5 (doc 5 l. 310).
- Document 3 f1 (kernel-checkable next list): not taken up in documents 4-5.
- Document 3 f2 (the in-use record): taken up in document 4; the half above `Q` is left "measured, not bounded" (doc 4 l. 656).
- Document 3 e1 / g2 (the mex hypothesis `q' > 2m`): sharpened in document 5, L50 (`M(x) < q'`), with "*Not necessary*" cases left (doc 5 l. 609-610).
- Document 3 c6 (collapse holding outside its hypothesis): document 5 reports the chain bound "holds at every `q'`" on 18 ladder steps (doc 5 l. 327), with no proof.
- Document 3 f3 (L43, exact cover measured): document 5 reports L43 failing with small gears (doc 5 l. 332); no proof in either.
- Document 4 f1, f2, f3, f4, f5 (bound above `Q`; `u`; true in-use `F_top`; clustering; growth of `A`): not taken up in document 5.
- Document 5's loose ends have no later file in this lane.

LANE 21 COMPLETE
