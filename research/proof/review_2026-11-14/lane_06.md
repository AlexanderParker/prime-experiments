# Lane 06 reader report (review of 2026-11-14)

Reader: lane 06, fresh context. Source list: research/proof/review_2026-11-14/lists/lane_06.txt.
Readers report what is written; line numbers are source line numbers of the named document.

## Read log

Files and line ranges covered by this file (all seven entries of the lane list, in list order):

1. research/proof/base_and_step.md, lines 1-605 (whole file) - section 1
2. research/proof/block_moment.md, lines 1-708 (whole file) - section 2
3. research/proof/branching_identity.md, lines 1-760 (whole file) - section 3
4. research/proof/chain_from_teeth.md, lines 1-351 (whole file) - section 4
5. research/proof/chain_statement.md, lines 1-312 (whole file) - section 5
6. research/proof/collision_laws.md, lines 1-615 (whole file) - section 6
7. research/proof/compatibility_chain.md, lines 1-483 (whole file) - section 7

Every line in the lane list is covered by this file: yes. Nothing in the list was left unread.

Two readers wrote this file. An earlier reader of this lane wrote sections 1-6 and was cut off by an
outage before filling this log; each of those sections is headed with its whole-file line range and
carries all seven lettered subsections. The resuming reader (fresh context) read that partial file in
full, then read research/proof/compatibility_chain.md lines 1-483 in full with the Read tool (chunks
1-170, 170-329, 329-483) and wrote section 7 and this log. The resuming reader did not re-read
documents 1-6; their coverage is as stated by their section headings, and sections 1-6 were not
rewritten.

Nothing outside the lane list was read, apart from the list file itself and this output file.

---

## 1. research/proof/base_and_step.md (lines 1-605, whole file)

Header (lines 1-11): "The base case and the step (branch R4.d.i)", prover, round 2 of the stack line,
2026-09-07; Part II (line 164) is branch R4.d.i.b, 2026-09-09; Part II's scorecard was filled on
2026-09-10 by a later lane from result files (line 344).

### a. OBJECTS

- a1. Link k (line 29): "Link k is the square interval [g_k, g_k^2) with g_{k+1} = nextprime(g_k^2)."
  Base chain g_1 = 3, g_2 = 11, g_3 = 127 (lines 29-31).
- a2. Base machine (line 31): "The base machine is {2, 3, 5, 7} (2, 3 the fold, (3, 5) and (5, 7) its
  twin gears)."
- a3. The step (lines 32-33): "machines 1..k, each with twin gears, leave a slot open on band k."
- a4. Square zone Z_k (lines 51-52): "Z_k = [g_k^2, g_k g_k') (g_k' = nextprime(g_k))", in which
  "machine k strikes the rough set exactly once, at g_k^2".
- a5. Excess ratio and the coordinate u (lines 53-55): "The excess ratio joint / product of S6 is
  therefore P(both prime | both rough) / P(slot open under k)"; "u = ln x / ln g_k".
- a6. j(g#) (lines 113-114): "The Jacobsthal function of the primes below g, j(g#) (the longest run of
  integers with a factor below g)".
- a7. Raw line, cycle, slot (lines 180-181): "the raw line with the anchor 2, 3, 5 as the clock (cycle
  j = the numbers 30j .. 30j + 29, three slots per cycle at 30j + 11/13, 17/19, 29/31)".
- a8. Cut, section, machines, lower product (lines 181-185): "cut c_{k+1} = p_k^2 with p_k the first
  prime at or above c_k; section k + 1 = [c_{k+1}, c_{k+2}); machine 1 = the primes from 7 up to c_2,
  machine k + 1 = the primes of section k + 1"; "P_k = their product times 30 is 'the lower product'".
- a9. Generated survivor set G (lines 168-169, 214-215): "machine k + 1's gears are the survivors of
  machines 1..k in section k + 1"; "Machine k + 1 = {n in [p_k^2, p_{k+1}^2) : gcd(n, P_k) = 1}".
- a10. The comparison sets B, C, D (lines 272-275): "(b) the saturated counter-machine's survivors
  B = G minus the twin members, (c) a random subset C of G with |C| = |B|, (d) the parity set D =
  {s P in the section : P prime >= p_{k+1}, s coprime to 30 with an even number of prime factors}
  (the Liouville-negative charges, which contain G)".
- a11. Properties (M) and (I) (lines 220-224): "(M) MAXIMALITY, every number of the section coprime
  to P_k is a member"; "(I) the gear set is an INITIAL SEGMENT of the primes, every prime below the
  cut is a gear and no prime above it".
- a12. Section record / composite record (lines 235-237, 253-254, 300-302): "THE LONGEST RUN OF
  CONSECUTIVE STRUCK SLOTS OF MACHINES 1..k INSIDE SECTION k + 1"; "the largest twin-free run of
  slots in [p_k^2, p_{k+1}^2)"; in the scan "counting the runs from the section's start to the first
  twin and from the last twin to its end".
- a13. R(P_k) and h_2 (lines 237-240): "the real-phase full-period record R(P_k) of the composite
  machine (the longest run of struck slots anywhere in its period), and the free-phase two-class
  covering record h_2 of the same gear sizes (any phases; Ziller-Morack's function)".
- a14. mu(x), T, c (lines 559-563): "mu(x) = ln^2 x / (2 C_2) for the Hardy-Littlewood mean twin gap
  at height x and T for the number of twins in the section"; "record = c x mu(q^2) x ln T".
- a15. Chain pairs (lines 308, 492-493): "r, r'' = nextprime(r^2), nextprime(r''^2)" with
  "nextprime(r''^2)^2 <= 10^9".

### b. EXACT LAWS (with stated status)

- b1. S7, cited (lines 6, 14): "the twins of band k are the twin-gear pairs of machine k + 1";
  status as cited: "the band structure and S7 (stacked_squares.md, exact)".
- b2. P1, link counts (lines 150-153): "P1 CONFIRMED (3,401 bases g with g^2 <= 10^9; 1 empty link,
  the trivial [2, 4); 0 empty links from g = 3 on ... link counts 276 at [127, 16129), 1,028,184 at
  [16141, 16141^2) as filed, against 289 and 1,029,119 from the Hardy-Littlewood integral)". Measured.
- b3. P2, first twin above g_k (lines 153-158): "P2 REFUTED in its number": base chain distances "0,
  0, 10, 0, 0, 1170, 478, 30004, 156214, 143958 for k = 1..10" are "within 3 ln^2 g; but over ALL
  bases g <= 31622 the maximum of (first twin above g^2 - g^2) / ln^2(g^2) is 7.32 at g = 8699
  (distance 2410), above the refutation line 5".
- b4. P4 and P6, the gear zone (lines 91-95, 104-111, 158-160): "P4 and P6 CONFIRMED (0 coincidence
  failures, 0 in-zone failures, 0 rough composites in any zone, minimum zone twin count 1 at g = 11
  and 17, over 9,589 primes g <= 10^5 and 3,242 zones g <= 30,000)". Measured.
- b5. P7 (lines 113-120, 161): "P7 CONFIRMED from the known values (j(11#) = 34 > 22)".
- b6. T5 (lines 214-217, 445-448): "Machine k + 1 = {n in [p_k^2, p_{k+1}^2) : gcd(n, P_k) = 1}";
  verdict "T5 stands, sharpened by the census finding above."
- b7. T6 (lines 233-241): "the step at link k is exactly: THE LONGEST RUN OF CONSECUTIVE STRUCK SLOTS
  OF MACHINES 1..k INSIDE SECTION k + 1 IS SHORTER THAN THE SECTION"; "section record <= R(P_k) <=
  h_2(gears) + O(1)". Stated in the pre-registered theory; no kernel name given.
- b8. Q1, the explicit construction (lines 335, 364-373): "CONFIRMED"; "1,333,333,231 numbers coprime
  to 30: 0 mismatches"; "0 of 104,251 members not prime, 0 of 104,426 non-members prime".
- b9. Q2 (M) (lines 381-389): "0 for G at 11 of 11, 0 for D at 11 of 11. For B the count is 2 x
  (twins of G) exactly at 8 of the 11 and 2 x twins + 1 at three"; "The excess is exact and
  explicable" (mechanism given, lines 384-388).
- b10. Q2 (I) (lines 391-395): "0 for G, B, C at 11 of 11; positive for D at 9 of 11 ... and 0 at the
  two smallest sections".
- b11. Q2 forbidden patterns (lines 397-403): "Triples n, n+2, n+4: 0 for all four sets at 11 of 11";
  class 0 of a lower gear "0 for G, B, C at 11 of 11"; "(2, 4) or (4, 2): REFUTED as a forbidden
  pattern - it is legal and common".
- b12. Q2 reflection (lines 405-416): "REFUTED as pre-registered"; the count "is the Hardy-Littlewood
  Goldbach count" with "ordered hits 64,574 = 0.4761 of chance against the prediction ... = 0.4771"
  and "1,021,230 = 0.3509 against 0.3522. Agreement to 0.2 % and 0.4 %."
- b13. Q2 class census (lines 424-435): "G at most 0.46 over all 11 sections, C at most 1.82"; "B
  REFUTED: 3.09 ... 161.15 at [29929, 896822809), growing with the section"; "The mechanism is exact".
- b14. Q2 ties and characters (lines 437-443): "none of the 33 values is zero"; "all 33 of G's
  character sums are negative, at every section and every modulus."
- b15. Q3, the ends (lines 337, 452-460): smallest member p_{k+1} "at 16 of 16 runs (true by
  construction and confirmed)"; first twin offset max "exactly the predicted 160" at the 11 full
  sections; "REFUTED" at the prefixes ("+268"); last twin gap largest "362".
- b16. Q4 (lines 338, 464-471): struck-slot record = twin-free record "at 16 of 16 runs, 0
  mismatches"; "27 of 1,601 = 1.686 %"; "[25, 841): 14 of 82 slots ... REFUTED".
- b17. Q5, the scan (lines 339, 475-488): "3,397 sections"; "0 empty sections. The record is shorter
  than the section at every one of the 3,397 cuts"; "Largest ratio record/section: 0.6667 at q = 29";
  three numerical clauses "REFUTED". Measured.
- b18. Q6 (lines 340, 492-498): "REFUTED"; "5 pairs"; ratios "13.500, 7.143, 9.500, 12.852, 9.714".
- b19. Q7 (lines 241-245, 341, 502-522): "h_2({5, 7}) = 30 < 112, h_2({5..23}) = 366 < 816,
  h_2({5..47}) = 1,284 < 2,760: the first link of the chains from 3, 5 and 7 holds by the free-phase
  covering record alone" (status in T6, line 241: "PROVED by the covering record alone"); full-period
  records table {7}: 2 slots ... {7..23}: 19 slots, 204 numbers (lines 508-515).
- b20. O3 (lines 342, 524-535): "CONFIRMED as far as computed: record < section at all 3,397 cuts and
  all 16 chain runs, margin 1.500 (q = 29) to 1,493.8 (q = 31,397); the recursion gives no bound".
- b21. S18 (lines 558-570): "S18 (THE SECTION RECORD IS AN EXTREME VALUE; measured over 3,397
  sections, mechanism known)"; "record = c x mu(q^2) x ln T, c with median 0.9831 over the 3,397
  sections"; "7 sections above 2 and the maximum 3.3599 at q = 29".
- b22. S19 (lines 599-605): "S19 (THE FIRST TWIN ABOVE THE CUT AND THE LAST BELOW THE END; measured on
  the whole scan)": first twin "at most 2,410 numbers above it (at q = 8,699 ...), with median 172;
  the last twin lies at most 2,534 numbers below the section's end (at q = 15,107)".
- b23. Record position (lines 592-597): "Over all 3,397 sections the record's start is uniform in the
  section: median position 0.480, mean 0.485, 48.1 % in the top half". Measured.

### c. UNEXPLAINED REGULARITIES

- c1. No empty link / no empty section (lines 150-151, 477-478, 554): "0 empty links from g = 3 on"
  over 3,401 bases; "No section had no twin: 0 of 3,397." The document's own reading: "A margin that
  grows is what a count gives; it is not a proof" (lines 589-590). No mechanism given.
- c2. The first rough pair above g^2 lies inside Z_g: "0 in-zone failures ... over 9,589 primes g <=
  10^5" (lines 158-160). T4 (lines 60-63) says no structural quantity of the lower machines bounds
  it; no mechanism given for the zero.
- c3. G's class census (line 425): "G at most 0.46 over all 11 sections" (largest deviation of a
  nonzero class mod 7, 11, 13 from the mean, in standard deviations). No mechanism given for G's
  figure (the mechanism given at lines 428-431 is for B).
- c4. Character sums (lines 441-443): "all 33 of G's character sums are negative, at every section
  and every modulus. That is the Chebyshev bias, a known result; recorded, not opened." A name is
  given, no mechanism in the machine's terms.
- c5. The constant c of S18 (lines 565-568): "median 1.2411 / 0.9789 / 0.9791 / 0.9853 on the four
  decades of q above, i.e. constant to 1 % over three decades"; explained only as "the Gumbel form
  for the maximum of about T roughly exponential gaps, with coefficient 1" and "the known heuristic"
  (line 572). Stated as new: "it is exact on the STACK's slices ... with no visible contribution from
  the cut being a square" (lines 573-575).
- c6. The five chain pairs (lines 494-498): ratios "13.500, 7.143, 9.500, 12.852, 9.714", "residual
  Spearman correlation ... 0.90"; fits "log(previous record) = -1.040 + 1.923 log r, log(next
  record) = 1.347 + 1.893 log r". No mechanism; set aside on sample size (see e12).
- c7. First twin above the cut at the 11 full sections: "the maximum is exactly the predicted 160, at
  base 7 section 2 (cut 2809, first twin 2969)" (lines 455-457). No mechanism.
- c8. Base-chain first-twin distances "0, 0, 10, 0, 0, 1170, 478, 30004, 156214, 143958 for k =
  1..10", each "within 3 ln^2 g" (lines 153-156). No mechanism.
- c9. Last twin "within 1,000 numbers of the end at every full section: the largest gap is 362"
  (lines 458-460). No mechanism.

### d. OWNER'S WORDS

- d1. Line 5, direction of 2026-09-07: "definitely worth pursuing the base case; the smallest machine
  that builds a twin pair is 2, 3." Followed through: this branch (R4.d.i) was opened on it; recorded
  as O1 (lines 124-126) "the base is exact (link 1 holds (3, 5) and (5, 7)) and every link holds a
  twin"; verdict "O1 CONFIRMED as far as computed (every link of every base holds a twin)" (lines
  161-162).
- d2. Heading "The chain, in the owner's words" (line 27) over the link definition of lines 29-33
  (link k, the base machine {2, 3, 5, 7}, the step). Followed through: P1 computed the chains (b2).
- d3. O2, "implicit in the brief" (lines 127-130): "The start-of-band excess is a mechanism: at the
  band's start only machine k's smallest gears have acted, so the open slots near g_k^2 are the lower
  machines' rough pairs thinned only by gears up to x / g_k; the brief asks whether this forces a twin
  near every band's start." What happened: "O2 not tested by that lane" (line 162); P5 (the excess)
  "not run" (lines 160-161). Part II does not return to O2 by name.
- d4. O3, "as read from the brief" (lines 324-329): "IF the real record of the composite machine is
  below the section length, the step holds at that k by the record alone", and "the question whether
  the recursion (each machine's gears are the previous section's survivors, whose gaps are bounded by
  the previous record) gives the record a bound." What happened (lines 342, 524-535): "CONFIRMED as
  far as computed"; "On the second half: the recursion gives the record no bound."

### e. CLOSINGS

- e1. T2, collision cycles (lines 46-47): "which is the neighbour-of-a-hit law (a known result; noted,
  not pursued)". Class (iii), closed by a label. (P3, its test, was not run: lines 160-161.)
- e2. T3, the excess (line 56): "The excess is a density, not a forcing (ROOT if used as a count)."
  Class (iv), closed as a count; also carries the outside name "Buchstab's" (line 55).
- e3. T4 / P7 (lines 61-63, 117-118): "the lower machines' pattern contains rough-free stretches
  longer than Z_k (Jacobsthal), so the pattern alone cannot force a rough number, let alone a pair,
  into Z_k"; "the pattern alone cannot force a rough number into Z_g; ROOT". Verdict "CONFIRMED from
  the known values (j(11#) = 34 > 22)" (line 161). Class (iii): outside name and outside table of
  "known values j(p#)" (lines 119-120); the one instance quoted is j(11#) = 34 against zone 22.
- e4. P2 (lines 153-158). Class (i): "the maximum ... is 7.32 at g = 8699 (distance 2410), above the
  refutation line 5".
- e5. T6 from link 2 on (lines 245-251): "from link 2 on the reduction is the target statement at the
  cut (ROOT) and is the README's recorded 'Conjecture 6 implies the target' read in the stack's
  coordinate. The recursion adds nothing to the record". Class (iii).
- e6. Q2 "(2, 4) or (4, 2)" as forbidden (lines 399-403). Class (i): "10 at [9, 121), 135 at [121,
  16129), 245,016 at [16129, 260467321), 691,971 at [29929, 896822809)".
- e7. Q2 reflection at the chance rate (lines 405-418). Class (i) for the pre-registered clause
  ("ordered hits 64,574 = 0.4761 of chance"); then the reflection line itself is closed, class
  (iii)/(iv): "Conditioned on that, the count is the Hardy-Littlewood Goldbach count"; "That is a
  known count and it is filed as known, not pursued."
- e8. Q2 class census clause for B (lines 426-428). Class (i): "161.15 at [29929, 896822809)".
- e9. Q2 character sums (lines 441-443): "A pattern worth naming and not pursuing ... That is the
  Chebyshev bias, a known result; recorded, not opened." Class (iii).
- e10. Q3 at the prefixes (lines 457-458). Class (i): "base 5's prefix from 727,609 has its first twin
  at 727,877, +268".
- e11. Q4 fourth clause (lines 470-471). Class (i): "[25, 841): 14 of 82 slots".
- e12. Q5 three numbers (lines 479-488). Class (i): "0.6667 at q = 29"; "653 of the 3,232 sections
  with q >= 1000 are above it"; "the share is 23.31 %".
- e13. Q6 (lines 492-498). Class (i) for the median ("median 9.714, outside [2, 8]"). The 0.90
  correlation is then set aside: "on five points it carries no weight and should not be read as a
  finding" (lines 496-497) - none of (i)-(iv); a reason (sample size) is given, nothing further done.
- e14. Q7 last clause (lines 520-522). Class (i): "base 3 link 1 has section record 2 and full-period
  record 2, equal."
- e15. S18 (line 572): "The extreme-value form is the known heuristic for maximal gaps and is filed as
  known." Class (iii).
- e16. "Does the recursion give the step" (lines 579-586): "By S18 the record is an extreme value of a
  count, and an extreme value has no unconditional upper bound ... So Part II's answer to 'does the
  recursion give the step' is no, and the reason is not that the recursion is weak but that the object
  to be bounded is a maximum, while everything the recursion supplies is a set property." Class (iv)
  (the record read as "an extreme value of a count"); no refuting instance.
- e17. The margin (lines 587-590): "The margin is enormous and it is not the point ... A margin that
  grows is what a count gives; it is not a proof". Class (iv).
- e18. tree_review.md 2.9 "sits near the TOP of the section" (lines 592-597). Class (i): "Over all
  3,397 sections the record's start is uniform in the section: median position 0.480 ... The two
  examples were a coincidence".

### f. LOOSE ENDS

- f1. P3 and P5 (lines 160-161): "P3 and P5 were not run (bandstep.py and excess.py have no result
  files); left unfilled." Nothing later in the document runs them.
- f2. O2 (line 162): "O2 not tested by that lane." Not picked up later in the document.
- f3. The class-census separation of B from G (lines 431-435): "it is the first separating property on
  this branch that is measurable on the set alone, without reference to the coprime set it came
  from." Nothing later uses it.
- f4. All 33 character sums negative: "recorded, not opened" (line 443).
- f5. The measurement fault in generated.py (lines 418-422): "counts a same-segment reflection pair
  twice and a cross-segment pair once, so its reported ratio halves on every section longer than one
  2^24 segment". No fix is recorded.
- f6. Law numbering (lines 360-362): "S17 is reserved by leftover_depth.md, so tree_review.md's
  instruction 'it must start at S15' is stale."
- f7. The (M) excess at three sections is tied to another file and left there (lines 388-389): "It is
  the same phenomenon that research/proof/frontier_floor_1e7.md measures at 11.27 % of all cuts to
  10^7."
- f8. The five chain pairs' correlation 0.90 and the two fits (lines 495-498): set aside, not
  extended to more pairs ("the cap forces r <= 13", line 340).
- f9. S18's own refutation line (lines 565-570): the text gives the first-decade median as "1.2411"
  and the line as "Refuted by a decade whose median c leaves [0.9, 1.1], or by a section above c =
  4"; the document does not comment on the first decade against that line.
- f10. S19's refutation line "Refuted by a first-twin offset above the section's own record" (lines
  604-605) is the document's last sentence; no test of it is reported beyond "the head and tail runs
  are the record at only 39 of the 3,397 sections".
- f11. Base 11 and base 13 first links (lines 316-318): "no exact h_2 is on record, the proved bound
  is far above the section, and the measured growth (about 2.5 z ln^2 z: 6,300 and 11,000) sits below
  the section." Not picked up.

### g. CONSTRUCTION ARGUMENTS

- g1. T3 (lines 49-56): "At height x on band k, a gear g of machine k has struck a g_k-rough number
  iff g g_k <= x, and has made a NEW strike (least prime factor g) iff g^2 <= x. So in the square zone
  ... machine k strikes the rough set exactly once, at g_k^2, and the twins of Z_k are exactly the
  pairs the lower machines leave open there". Stopped at line 56: "The excess is a density, not a
  forcing (ROOT if used as a count)."
- g2. T4 (lines 58-63): the first twin above g_k^2 "is the first pair open under machines 1..k-1
  above g_k^2, whenever that pair lies in Z_k; its distance from g_k^2 is a property of the lower
  machines' residue pattern at the square, not of machine k." Stopped at lines 61-63: "the pattern
  alone cannot force a rough number, let alone a pair, into Z_k; only the position of g_k^2 could."
- g3. O2 as read (lines 127-130): "at the band's start only machine k's smallest gears have acted, so
  the open slots near g_k^2 are the lower machines' rough pairs thinned only by gears up to x / g_k".
  Stopped at line 162: "O2 not tested by that lane."
- g4. T5 (lines 214-231): the recursion gives the coprime set, hence (M) and (I); "Every
  forbidden-configuration law of the manifold ... is inherited by every SUBSET of the coprime set, so
  the counter-machines (b) and (c) satisfy all of them". Stopped at lines 228-231: "No census, mirror
  or character identity is exact on a slice: the section is a slice of length about p_k^4 in a period
  of length exp(p_k^2), it is not self-mirrored, and every class count on it deviates from the period
  average by a square-root fluctuation."
- g5. T6 (lines 233-251): "on section k + 1 a slot is open under machines 1..k iff it is a twin prime
  pair ... If h_2 of the primes below the cut is shorter than the section, the step at that link is
  PROVED by the covering record alone". Stopped at lines 249-251: "The recursion adds nothing to the
  record: the record of a machine is a function of its gear sizes and phases, the recursion fixes the
  sizes to be the initial segment of primes and the phases to be zero, and that is the definition of
  the real machine."
- g6. The (M) excess of B (lines 384-387): "the section's top is p_k^2 and the pair (p_k^2 - 2, p_k^2)
  survives the LOWER gears (the only divisor of p_k^2 is p_k, which is not one of them), so when
  p_k^2 - 2 is prime the member p_k^2 - 2 is flagged as a twin member although its partner lies
  outside the section." Complete as stated (three sections, line 387).
- g7. The reflection ceiling (lines 409-411): "M is a multiple of 30, so the image M - 2 - n is
  coprime to 30 for only 3 of the 8 classes mod 30 (n = 11, 17, 29): the ceiling on ordered hits is
  3/8 of the naive chance." Stopped at line 418: "That is a known count and it is filed as known, not
  pursued."
- g8. The census of B (lines 428-431): "B removes the twin members, and a twin's lower member is
  barred from two residues mod every gear g (class 0 and class -2), so the removed set is class-biased
  and its removal prints that bias onto B." Stopped at lines 433-435 (recorded as a separating
  property; not used further).
- g9. The recursion and the record (lines 532-535): "the recursion gives the record no bound. Q2 is
  the evidence - what the recursion supplies is (M) and (I), two set-theoretic properties, and neither
  is an inequality on a run length; nothing in the scan or the properties table produced one."
  Restated and stopped at lines 584-586: "the object to be bounded is a maximum, while everything the
  recursion supplies is a set property."
- g10. The margin and the prime gap (lines 529-532): "the section's slot count is (q'^2 - q^2)/10 and
  is therefore set by the prime gap q' - q, which fluctuates - the margin's minimum sits where the gap
  is 2 (q = 29, section 12 slots) and its maximum where the gap is 72 (q = 31,397 ...)". Stopped at
  lines 589-590: "A margin that grows is what a count gives; it is not a proof".

---

## 2. research/proof/block_moment.md (lines 1-708, whole file)

Header (lines 1-12): "The second moment over arithmetic blocks", prover lane, round 52, branch node
R2.c.i, parent research/proof/distortion_method.md (node R2.c). Verdict paragraph lines 14-42:
"Outcome (C) with a real positive".

### a. OBJECTS

- a1. The machine (line 50): "The machine M = {5..q}: for each prime 5 <= g <= q the two column
  classes +-6^{-1} (mod g)."
- a2. The interval and the window (lines 51-52): "I = an interval of L consecutive columns (for the
  real machine, the window W(q) = (q'^2-1)/6)."
- a3. The budget eta and alpha_i (lines 56-59): "eta = sum_i min{ M_i^(1), M_i^(2) / (4 delta_i (1 -
  delta_i)) } < 1"; "alpha_i(x) is the proportion of the PART containing x that gear i strikes."
- a4. Congruence fibres and the collapse lemma of r51 (lines 59-62): "the parts are the congruence
  fibres (classes mod Q_{i-1} = g_1...g_{i-1}) ... once Q_{i-1} >= L each part is a single column,
  alpha in {0,1}, M^(2) = M^(1), and the method degrades to the union bound sum 2/g, which busts 1 at
  four gears."
- a5. Arithmetic blocks (lines 64-68): "I is cut into n = ceil(L/beta) consecutive runs of beta
  columns, and alpha_i(B) is the fraction of block B struck by gear i among the columns of B still
  uncovered before gear i"; three rules for beta (fixed; c g_i; geometric mean of the gears used).
- a6. S_i, C_i, U_i, B_i and the reweighted measure P_i (lines 180-188): "S_i the set of columns gear
  i strikes, C_i = S_1 ∪ ... ∪ S_i, U_i = I \ C_i the survivors, and B_i = S_i \ C_{i-1} the columns
  NEWLY covered at stage i"; P_i defined part by part at lines 186-188.
- a7. The block budget eta_B and the block inequality (BI) (lines 190-193).
- a8. rho, the strike-rate excess (lines 228-229, 252-253): "alpha_i(B) = |U_{i-1} ∩ S_i ∩ B| /
  |U_{i-1} ∩ B| = (2/g_i) rho_i(B)"; "rho_i = alpha_i g_i/2".
- a9. The three envelopes (lines 367-369): "LD = the generous local-density reading, CAP = the only
  unconditional reading s = beta - sum_{j<i} 2 ceil(beta/g_j), CRT+LD = LD with the terms 4/g^2
  wherever Q_{<g} g <= beta is provable".
- a10. The a priori (phase-adversarial) term (lines 104-107, 346): "alpha_i(B) <= min(1, 2
  ceil(beta/g_i) / s_{i-1}(B))"; with fair density "the term is ((2/g)/Pi_{<g})^2".
- a11. beta_c, beta*, L* (lines 282-283, 34-35, 406): "beta_c = least block length above which eta_B
  stays below 1, by an integer scan"; block threshold beta* against r51's fibre L*.
- a12. A(K) and the gate (lines 419-423): "A(K) (arc_multiset.md R1) is the longest opening-free
  STRETCH, i.e. the gap between consecutive openings, so K primes actually cover A(K) - 1 consecutive
  columns"; "An envelope is REFUTED if it says an interval of A(K) - 1 columns cannot be covered."
- a13. Head, room, tail (lines 504-517): head = "the gears with Q_{<g} g <= L, for which the block
  contains every class mod Q_{<g} g and alpha = 2/g up to an edge error"; room = 1 - head.

### b. EXACT LAWS (with stated status)

- b1. Block inequality for any partition (lines 190-215, 672): "proved, per-part algebra" (mass
  preservation; loss bound, BBMST Lemma 3.3; distortion, BBMST Lemma 3.5). E1 "CONFIRMED" (line 146).
- b2. Lemma (support) (lines 240-243, 673): "With delta_i = 1/2, if alpha_j(B) <= 1/2 at every earlier
  stage then P_{i-1} is uniform on U_{i-1} ∩ B and zero on B \ U_{i-1}"; "proved, one line".
- b3. eta_B(beta = 1) = the covered fraction (lines 248-250, 674): "proof + 12 checks", "exact
  identity"; values "0.84918, 0.88005, 0.91512, 0.93858, 0.95117 at q = 59..997".
- b4. eta_B(beta = L) = sum_i (2/g_i)^2 rho_i^2 (lines 251-253, 537).
- b5. eta_B(beta = L) < 1 on the window with real teeth (lines 338-339, 675): "q = 5..599, all 107
  primes ... exact, 0 exceptions, max 0.36673".
- b6. eta_B(beta = L) - sum 4/g^2 <= 0.0197 (line 676): "q = 5..599 | 107 | exact, worst at q = 29".
- b7. eta_B(beta = L) < eta_I(fibre) (line 677): "q = 7..599 | 106 | exact, ratio 1.047 -> 4.796".
- b8. eta_B >= 1 on a fully covered stretch (lines 450-464, 678): "m11..m31, all tested beta | 63 |
  exact, no failure"; "The bound is never tight above beta = 1: the smallest value above beta = 1 is
  1.183 (m13, beta = 3)."
- b9. The a priori block budget >= 1.078 after six gears (lines 360-361, 679): "every machine {5..q},
  q >= 19, every beta, every L | proof (terms positive, cumulative 1.07813 at g = 19) | exact". E3
  "CONFIRMED to the fourth decimal" (line 148).
- b10. Block term exceeds collapsed fibre term (lines 396-398, 680): "13 <= g <= 467 | all 86 primes
  in range (contiguous; below at g = 5, 7, 11 and again from g = 479) | exact". E4 "CONFIRMED".
- b11. CAP envelope passes the gate (line 681): "K = 1..12 | 12 | exact"; "CAP is vacuous from K = 4
  and from m13 onwards ... Its whole reach is beta* = 3, 9, 72 at K = 1, 2, 3" (lines 444-446).
- b12. LD envelope fails the gate (lines 433-439, 682): "K = 2 ({5,7}), beta = 4 | 1 | exact, refuting
  instance 0.944 < 1 against 4 columns covered"; CRT+LD also refuted at K = 4 (beta = 11).
- b13. Gear ordering (lines 475-477, 683): "moves the block budget by <= 1.15x and the fibre L* by >=
  10^13 | q = 59..997 | 5 | exact". E6 "CONFIRMED".
- b14. E2 (line 147): "HALF CONFIRMED, half REFUTED"; "eta_B > 1 at short beta (max 1.311 at beta = 7,
  q = 997)"; crossing "beta_c = 1, 5, 12, 20, 26".
- b15. E5 (line 150): "CONFIRMED for the exact budget, REFUTED for the local-density envelope".
- b16. E7 (line 152): "CONFIRMED"; "The unconditional HEAD of the budget is 3-5 gears (0.275 .. 0.312
  of the budget) and the adversary is 1.77x to 3.19x over the room left".
- b17. The ceiling and the conditioning (lines 221-232, 498): "The ceiling is free" (0.36404 to
  0.36407 at q = 997, measured); "The ceiling costs the fifth decimal; the conditioning costs a factor
  7 to 8.5." "A block is a union of full classes mod Q_{i-1} g_i exactly when Q_{i-1} g_i | beta, and
  then rho = 1 is a theorem; otherwise it is an assumption."
- b18. (BI-unconditional) (lines 636-641): "unconditional (no equidistribution input) and its reach is
  beta <= 72 at three gears and nothing at four or more ... it covers 0% of the window at every
  machine from m13 on."
- b19. (BI-conditional) (lines 643-648): "the machine {5..q} leaves an opening in its window whenever
  sum_{5<=g<=q} (4/g^2) rho_g^2 < 1. Unconditional for the gears with Q_{<g} g <= W(q) (three to five
  gears, worth 0.275 .. 0.312)"; conditional for the rest.
- b20. Longest blocked run (lines 420-422): "the longest blocked RUN is 1, 4, 6, 10, 17, 24 at m5..m19,
  one less than F = 2, 5, 7, 11, 18, 25" ("verified against the exact period scan").

### c. UNEXPLAINED REGULARITIES

- c1. rho_g near 1 beyond the provable range (lines 659-660): "rho_g = 1.000 to three decimals for
  every gear up to 23 at q = 997 (far beyond the provable range, which stops at 17)". No mechanism.
  Table of first departures (lines 521-526): "first g with |rho-1| > 1% / 5% / 20%" = "53 / 79 / 197"
  at q = 997.
- c2. The three-band shape of rho_g (lines 528-535, 660-664): rho "rises to 1.2 - 1.5 in the middle
  band, and falls below 0.5 for the top gears - the same three-band shape (head, middle band striking
  at a constant rate, top gears) the flank decomposition found in the wall's section 5b." For the top
  gears only: "by the time the top gears act, most of what they would strike is already struck"
  (lines 540-541). Middle band: no mechanism.
- c3. eta_B(L) flat at sum 4/g^2 (lines 338-340, 676): "107 machines, eta_B >= 1 at none of them; the
  largest excess over sum 4/g^2 is 0.01969 at q = 29"; "the block budget is flat at 0.365". The
  identity eta_B(L) = sum (4/g^2) rho_g^2 is given; why the weighted rho stays near 1 is not.
- c4. max rho below the threshold (lines 537-539): "Measured maxima 1.349 (q = 199) and 1.520 (q =
  997)" against "1/sqrt(sum 4/g^2) = 1.6631". Measured at five machines (table lines 521-526: max rho
  1.4901, 1.4823, 1.3489, 1.4587, 1.5203); no mechanism.
- c5. The machine's use of the room (lines 514-517): "the real machine's gears above it use 0.053 to
  0.084 of that room (a thirteenth to an eighth)". No mechanism.
- c6. beta_c (lines 301-303): "beta_c is tiny: 12 columns at q = 199, 26 at q = 997 ... The exact
  budget is below 1 for blocks far shorter than the record." No mechanism.
- c7. Variable rules (lines 308-317): "beta_i = 16 g_i is within 0.008 of the whole-interval optimum
  at every machine"; the fibre-length rule has true loss ".400" at all five machines. No mechanism
  beyond "it is the arithmetic-block image of the fibre partition".
- c8. The head ratio (line 365): "(2/g)/Pi_{<g} sits at 0.40 +- 0.04 for the whole head". The decay
  "Pi_{<g} ~ c/(log g)^2" is named; the near-constancy over the head is not derived.

### d. OWNER'S WORDS

none. (No words of the human are quoted. The document refers to "the brief" at lines 219, 245 and
498-499 - "named as the brief asks", "the plain counting fraction the brief defines", "That answers
the brief's question 4 with numbers" - without quoting it or attributing it. The quotation at lines
4-8 is from the parent document distortion_method.md.)

### e. CLOSINGS

- e1. "Blocks restore the second moment, so the localised distortion method works." (lines 689-692):
  "DEAD as an unconditional statement ... Every phase-adversarial version busts at the sixth gear
  (cumulative 1.07813 at g = 19, R3)." Class (ii): cited as "proof (terms positive, cumulative 1.07813
  at g = 19)" (line 679).
- e2. "Assume each block holds its fair share beta prod(1-2/g) of survivors." (lines 693-696): "DEAD,
  refuted by the real machine {5,7}: 4 consecutive columns are covered (F(7) = 5) while the hypothesis
  gives a budget of 0.944 < 1 at beta = 4." Class (i).
- e3. "Choose beta well." (lines 697-700): "DEAD: the best fixed beta is the whole interval at every
  machine, and the a priori budget's failure (1.078 at six gears) has no beta in it at all." Class
  (ii), by R1 and R3 of the same document.
- e4. "Reorder the gears to keep more of them uncollapsed." (lines 701-704): "DEAD for blocks (there is
  no collapse to avoid; ordering moves eta_B by at most 1.15x, R7)." Class (i), the R7 table.
- e5. "The block bound is a cheap certificate." (lines 705-708): "DEAD as stated: at beta = 1 the
  inequality is the identity 'the covered fraction is below 1' and at beta = L it is 'a product of (1
  - alpha_i) is positive'. Both are tautologies given the counts." Class (ii), section 2.4.
- e6. E2's clause "below 1 at every beta" (lines 147, 154-157). Class (i): "max 1.311 at beta = 7, q =
  997".
- e7. The crack itself (lines 234-236, 574-577): "the crack, followed to its provable end, closes back
  onto the fibre partition it was meant to escape". Class (ii), section 2.3 ("CONDITIONING is free
  exactly when Q_{<g} g | beta").
- e8. The residual (lines 39-42, 231-232, 650-653): "rho is the added hypothesis, and it is a level of
  distribution at dimension 2 localised to one block"; "So the residual IS a level of distribution at
  dimension 2, as r51 said ... Nothing between the two is decided by any counting argument on the
  tree; deciding it is deciding the root." Class (iii), closed by a label, with the gap priced (factor
  8 to 13 inside the room, 1.8 to 3.2 outside).
- e9. Outcome (C) (lines 169-172, 629-632): "no valid a priori bound survives, and the hypothesis that
  would supply one is false at the scale where it is needed." Rests on e1 (ii) and e2 (i).
- e10. Better-of-both-partitions (lines 398-400): "Since the budget is dominated by the head, the
  better-of-both-partitions bound is r51's fibre bound and the change of partition buys nothing a
  priori." Class (i)/(ii): the R4 table of the same document.
- e11. The nearest index entries (lines 590-594): "a different object with a suggestively parallel
  conclusion, and is noted, not re-derived." Class (v): set aside, the only reason given being that
  the object differs.

### f. LOOSE ENDS

- f1. The rho profile (lines 659-664): "That profile has structure worth a child branch ... Whether
  rho_g is a function of g/q alone is the obvious first question and is not answered here."
- f2. The undecided gap (lines 650-653): "the machine is a factor 8 to 13 inside the room, the
  adversary a factor 1.8 to 3.2 outside it. Nothing between the two is decided by any counting
  argument on the tree".
- f3. The gap between eta_B and the true loss (lines 154-157, 297-300): "the gap between eta_B and the
  true loss is the object the method actually pays for" - named, not taken further.
- f4. The parallel with consistency-over-degree / moment-degree-ceiling (lines 590-594): "noted, not
  re-derived".
- f5. The count of gate evaluations is written three ways: "60 evaluations, R6" (line 150), "63
  evaluations, no failure" (line 462), and the R6 table rows list 6, 7, 9, 9, 11, 11, 11 values (lines
  454-460); section 7 uses 63 (line 678).
- f6. R6 "Longest covered run found by scanning columns 1..2x10^7" (line 451): at m29 "run found 37"
  against "F(M) 43", at m31 "44" against "58" (lines 459-460); the document does not say whether the
  full records were sought.
- f7. Line 398 writes the crossover condition as "(2/g)/Pi^2 < 1" while the term elsewhere is
  "((2/g)/Pi_{<g})^2" compared with "2/g" (lines 107, 115-116); left as written.

### g. CONSTRUCTION ARGUMENTS

- g1. The fibre collapse (lines 550-552): "A congruence fibre of the interval has L/Q_{<g} columns and
  shrinks by a factor g_j at every gear, so it is a single column after four or five gears and alpha
  is {0,1}-valued: the second moment IS the first moment (r51's collapse)." Complete as stated.
- g2. Blocks never shrink (lines 552-554): "An arithmetic block never shrinks - it has beta columns
  for ever - so alpha_i(B) stays a genuine fraction at every gear, and if the survivors are struck at
  their fair rate it stays at 2/g_i." Stopped at lines 559-562: "A block is not, so the strike rate on
  the block's SURVIVORS is (2/g) rho, and rho is unknown. The only bound available a priori is that
  all 2 ceil(beta/g) strikes could land on survivors".
- g3. CRT on a fibre (lines 212-214): "a fibre is a full class mod Q_{i-1}, so by CRT it meets each
  class of g_i equally often and alpha_i = 2/g_i on every fibre, for free." Complete as stated.
- g4. The ceiling (lines 221-225): "A block of beta consecutive columns meets each class mod g either
  floor(beta/g) or ceil(beta/g) times, so |S_i ∩ B| = 2 beta/g_i + theta, |theta| <= 2". Ends "The
  ceiling is free."
- g5. The conditioning (lines 226-236): "rho_i(B) = 1 only if the survivors of the lower gears are
  equidistributed in the classes of g_i INSIDE the block. A block is a union of full classes mod
  Q_{i-1} g_i exactly when Q_{i-1} g_i | beta, and then rho = 1 is a theorem; otherwise it is an
  assumption." Stopped at lines 235-236: "The block partition buys nothing that the fibre partition
  does not already have, unless rho is supplied."
- g6. The a priori budget (lines 361-365): "alpha is a CONDITIONAL rate, so its numerator is a share of
  the block and its denominator is a share of the survivors, and the survivors thin out like Pi_{<g} ~
  c/(log g)^2 while the strikes do not." Ends at the sixth gear: cumulative "1.07813" (line 356).
- g7. Ordering (lines 477-480): "Increasing order is optimal for fibres, because the collapse count at
  length L is #{i : g_1...g_{i-1} >= L} and the small gears delay it. For blocks the ordering is nearly
  irrelevant ... there is no collapse point to move."
- g8. Top gears (lines 540-541): "by the time the top gears act, most of what they would strike is
  already struck." Not taken further (see f1).
- g9. Why the fair-share substitute fails (lines 579-584): "on a short interval the phases are chosen,
  and a chosen phase beats its average - but here it appears in a new place: not in the strike rate
  but in the SURVIVOR COUNT, which the adversary depresses below beta Pi in the block it is
  attacking." Stopped there; the instance is {5,7} at beta = 4.
- g10. The gate (lines 419-422): "A(K) ... is the longest opening-free STRETCH, i.e. the gap between
  consecutive openings, so K primes actually cover A(K) - 1 consecutive columns".

---

## 3. research/proof/branching_identity.md (lines 1-760, whole file)

Header (lines 1-14): "Node 4.i.a - THE BRANCHING IDENTITY, PROVED IN GENERAL, AND THE SPECTRUM'S
EVOLUTION"; parent node 4.i, the merge forest (research/proof/merge_forest.md); scripts in
research/anchor235/r57/. Verdict (line 710): "PROVED, and a FACT about the machine; not a route."

### a. OBJECTS

- a1. Machine, openings, gaps (lines 25-27): "Machine M with gears 5 <= q <= y, period P, openings
  op(0) < op(1) < ... < op(N-1) in [0, P) extended P-periodically, cyclic gap sequence gap(n) =
  op(n+1) - op(n) (N gaps per period, sum gap = P)."
- a2. New gear, copies, deletion phase (lines 27-30): "New gear q', c = 6^{-1} mod q', d = 2c, teeth
  {c, -c}. Adding q' makes q' copies of M's period; copy j realises deletion phase r_j = -c - jP (mod
  q') and j -> r_j is a bijection of Z_{q'}".
- a3. Letters and legal words (lines 32-34): "A gap value v is PAD if v = 0 (mod q'), UP if v = +d,
  DOWN if v = -d, BAD otherwise; a word of letters is legal if no two consecutive nonzero letters are
  equal, pads transparent".
- a4. L, J_max, A_kill (lines 34-35): "L(M) is the longest realised legal word of consecutive gap
  letters, J_max = L + 2, A_kill = L + 1".
- a5. The walk coordinate t (lines 37-40): "Write x = r + c + t c with t in {-1, +1} ... PAD keeps t,
  UP takes t from -1 to +1, DOWN from +1 to -1."
- a6. C_r (lines 44-46): "C_r := # { (phase p, index n) : op(n), op(n+1), ..., op(n+r-1) all struck in
  phase p }", "C_0 = q' N".
- a7. n_J, order (lines 46-47): "n_J is the number of gaps of M + q' of order J (fusions of exactly J
  old gaps) per period of M + q'."
- a8. The weight eps_J(n) (lines 49-51): "the number of copies in which those J gaps fuse into exactly
  one gap of M + q': the J - 1 interior openings all struck, the two endpoints not struck."
- a9. The dictionaries (lines 53-56): "D_K(M) is the set of realised K-tuples of consecutive gap sizes;
  D_K^#(M) is the same with multiplicity and in position order ... K_m(M -> q') is the largest number
  of consecutive old gaps spanned by m consecutive new gaps."
- a10. W_m, Z_m (lines 224-226): "W_m is the number of cyclic gap positions at which the m gaps ...
  form a legal word, and Z_m <= W_m the number at which they are all PAD. W_0 = Z_0 = N."
- a11. A_0, A_d (lines 248-250): "A_0 = #{gaps = 0 (mod q')}"; "A_d = #{gaps = +d or -d}".
- a12. S (line 291): "S := (1/N) sum_{r >= 2} C_r".
- a13. Proviso (H) (line 160): "Some gap of M is not = 0, +d or -d (mod q')."
- a14. Q*_J (line 506): "The largest span a J-run of positive weight attains is Q*_J(M; q')".
- a15. The z-walk (lines 543-546): "for each position and each z in Z_{q'} it reads directly which of
  the following openings survive (an opening at offset o is struck iff z + o in {0, d} (mod q') ...)".
- a16. The counterfactual family (lines 416-418): "20 random members plus the real machine ... teeth at
  +- v_g, v_g uniform in 1..(g-1)/2".

### b. EXACT LAWS (with stated status)

- b1. Lemma A (lines 167-184): "a new gap of order J in copy p is a zero followed by exactly J - 1
  ones." Proved by the merge law (docs/proofs/05 (D)).
- b2. Theorem 1, the branching identity (lines 186-211, 636): "n_J = C_{J-1} - 2 C_J + C_{J+1}", "C_0 =
  q' N"; "PROVED (2.2) + verified", "8 of 8 rungs, 3 routes; 42 of 42 counterfactual member-rungs".
- b3. Conservation corollary (lines 215-218): "C_1 = 2N ... sum_J n_J = C_0 - C_1 = (q'-2) N the mean
  order is q'/(q'-2)" - "merge_forest's identity, cited in one line"; line 642 "identity (merge_forest,
  cited)".
- b4. Theorem 2 (lines 220-239, 637): "C_r = W_{r-1} + Z_{r-1}" for r >= 1; "PROVED (2.3) + verified",
  "8 of 8 rungs, r = 0..5".
- b5. Derived closed forms (lines 247-262, 638): "C_1 = 2N, C_2 = 2A_0 + A_d, C_3 = W_2 + Z_2, C_4 =
  W_3 + Z_3, C_r = 0 for r > L+1"; "8 of 8 | PROVED (2.3) + verified".
- b6. Tail form (lines 272-282, 639): "sum_{J' >= J} n_{J'} = C_{J-1} - C_J; merges = 2N - 2A_0 - A_d;
  merge fraction = 2/(q'-2) - C_2/((q'-2)N)"; "PROVED (2.4) + verified".
- b7. Max order (lines 283-285, 640): "max order = 1 + D = L + 2 = J_max"; "8 of 8 | PROVED (2.4,
  joining merge_forest and docs/proofs/10)".
- b8. Theorem 3, second moment (lines 287-301, 641): "sum_J J^2 n_J = q'N + 4N + 2 sum_{r>=2} C_r; Var
  = 2[(q'-4) + S(q'-2)]/(q'-2)^2"; "8 of 8 rungs and 42 of 42 member-rungs | PROVED (2.5) + verified".
- b9. Theorem 4, the size side (lines 309-348, 643): "m_{M+q'}(v) = sum_J sum_{span v} eps_J, eps_J in
  {0,1,2} for J >= 2"; "every value at 7 rungs against the direct build; every corpus gate at m31 |
  PROVED (2.6) + verified". Also "eps_J = 0 whenever the first or last gap of the window is PAD |
  structural | PROVED (2.6)" (line 648).
- b10. Least depth (lines 475-476, 644): "the least depth that reproduces the next spectrum is exactly
  J_max = L + 2 | 8 of 8 (3, 2, 3, 3, 3, 4, 3, 5), and J_max - 1 fails at 8 of 8 | PROVED + verified".
- b11. Truncation error (lines 477-480, 645): "the depth-K truncation error is C_K - C_{K+1} | 8 of 8
  rungs, every K | PROVED (2.4) + verified".
- b12. Theorem 5, closure (lines 532-541, 646): "depth-m dictionary of M + q' from depth-K_m of M, K_m
  <= m J_max | 7 rungs, m = 1, 2, 3, EXACT against the direct build at every one | PROVED (5.1) +
  verified".
- b13. K_m tracks J_max (lines 561-564, 647): "7 rungs | measured, 0 exceptions".
- b14. (H) (lines 162-165): "verified at all 8 rungs", A_0 + A_d against N "2 / 3, 0 / 15, 6 / 135,
  72 / 1,485, 1,088 / 22,275, 11,784 / 378,675, 243,816 / 7,952,175, 8,022,924 / 214,708,725".
- b15. P6, variance percentile (lines 116, 420-433): "CONFIRMED: 0.190 at both rungs, both statistics;
  closed form exact 42 of 42".
- b16. Record law on the dictionary (lines 506-507, 606-608): "F(M + q') = max_{J <= J_max} Q*_J(M;
  q')", "the record law (docs/proofs/09) read on the dictionary"; P10 "CONFIRMED, and made exact"
  (line 120).
- b17. Dictionary sizes (lines 486-502, 685-686): "|D_6(m29)| = 720,527 and |D_4(m29)| = 45,854 are
  new; |D_5(m29)| = 208,668 reproduces the value on record by a different vehicle." Measured.

### c. UNEXPLAINED REGULARITIES

- c1. The values of L (lines 367-381): L = 1, 0, 1, 1, 1, 2, 1, 3 and J_max = "3, 2, 3, 3, 3, 4, 3, 5"
  at the 8 rungs. No mechanism; "L bounded is open (docs/proofs/10)" (line 619).
- c2. The budget inequality at the 8 rungs (table lines 509-518; line 612): F(M+q') against F(M) + q'
  is 5/9, 7/16, 11/20, 18/28, 25/37, 34/48, 43/63, 58/74. "The budget inequality is max_J Q*_J(M) <=
  F(M) + q' ... nothing above bounds an extreme" (lines 611-613). No mechanism.
- c3. K_m (lines 561-568, 647): "K_m tracks J_max, not the rung | 7 rungs | measured, 0 exceptions";
  "each further new gap costs one or two more old gaps of depth, well short of the worst case J_max
  per new gap." No mechanism for the shortfall.
- c4. Deep word counts (lines 367-379): A_0 = 0 at the first five rungs, then 86, 6, 2,090; "C_3 ...
  values 0, 0, 0, 0, 0, 62, 0, 13,000"; C_4 "all 0 except 4 at the top rung". No mechanism.
- c5. Which J carries the record (lines 520-524, 621-622): "J = 2, 2, 3, 2/3, 4, 3, 3 from 7 -> 11
  up"; at the top rung "Q*_3 = 58 beats it: the record at 29 -> 31 is a triple, and depths 4 and 5
  exist but fall back to 55". No mechanism (see f1).
- c6. Dictionary growth (lines 497-501): "geometric with a falling ratio (m29: 17.8, 9.8, 6.4, 4.6,
  3.5) ... the legality and the sizes both bite"; "a factor 1.7-2.6 per rung at J = 2". Named, not
  derived.
- c7. The family percentile (lines 420-423): the real machine at "0.190" at both rungs 11->13 and
  13->17. The equality of the two percentiles is explained (lines 429-430); the mechanism offered for
  the low value is line 410-412 (see g4); tested at two rungs only.

### d. OWNER'S WORDS

- d1. Lines 6-7: "The owner flagged the identity as interesting." (Reported, not quoted.) Followed
  through: this branch; outcome lines 710-711 "The branching identity is now a theorem in general",
  with Theorems 1-5; and line 722-724 "it leaves the size question exactly where it found it."
- (The document also cites "the brief": line 569 "the brief's scan range for the depth-2 question was
  J = 2, 3, 4, 5; at 19 -> 23 the least depth is K_2 = 6, OUTSIDE that range"; line 632 "item 6". Not
  attributed to the human and not quoted.)

### e. CLOSINGS

- e1. A route to a bound (lines 102-105, 611-628, 720-722): "A recursion computes; it does not bound";
  "The residual, named ... That is node R1.2's chain statement, unchanged ... This branch adds no
  route and says so." Class (iii): closed by naming the chain statement; three reasons "each visible
  in the tables" (dictionary size grows; L bounded is open; the max is attained at different J); no
  refuting instance.
- e2. L bounded (lines 66-67, 575-576, 619-620): "docs/proofs/10's open rider and not one step
  nearer"; "this branch does not touch it". Class (v): left, with only the pointer to docs/proofs/10.
- e3. The comparison with dictionary-monotonicity-onset (lines 579-591, 758-760): "Sub-question
  stopped."; "Stopped in a paragraph rather than developed". Class (v) with the stated reason that it
  "computes a different, richer object".
- e4. "The order distribution needs the sizes." (lines 740-743): "False ... n_J is a function of the
  old machine's gap RESIDUES mod q' alone (Theorem 2)". Class (ii), Theorem 2.
- e5. "The factor 2 in C_2 = 2A_0 + A_d is a small-r artefact." (lines 744-746): "False: it is
  Z_{r-1}". Class (ii), Theorem 2.
- e6. "The depth-J_max dictionary suffices only in the aggregate." (lines 747-749): "False ... J_max -
  1 fails at every rung". Class (i), table lines 464-473 (e.g. "29->31 ... K = 4 ... 4").
- e7. "Closure at bounded depth would make the spectrum a finite-state recursion" (lines 750-754):
  "Half true and pre-registered as a negative (P10): the recursion is finite-DEPTH but its state is
  the dictionary, which grows (4.3: 41, 730, 7,184, 45,854, 208,668, 720,527 at m29). A finite-state
  recursion would need a finite summary closed under the step, and none is exhibited here." Class
  (i) for the growth figures; the finite summary is stated as not exhibited, not as impossible.
- e8. "K_m grows by one per rung (an open hierarchy)." (lines 755-757): "Refuted: K_2 = 4, 4, 4, 4, 6,
  5 in rung order". Class (i).
- e9. Prior art outside (lines 700-701): "Not checked (no web access this round). The run-length
  inversion ... is elementary and certainly classical". Class (iii) for the inversion; the check
  itself was not made.

### f. LOOSE ENDS

- f1. The child (lines 726-734): "Child named ... is max_{J <= J_max} Q*_J(M; q') bounded by F(M) + q'
  for every M, given that the depth is L + 2 and the weights eps_J are 0, 1 or 2? ... The natural next
  step is the pair (J, span) frontier - for each J, the largest span with eps_J > 0 - whose values are
  tabulated in 4.4 and whose collapse at J = 4, 5 at the top rung (58 -> 55 -> 55) is the same
  collapse merge_forest measured in Rest(a)." Not picked up in this document.
- f2. A finite summary of the state (lines 616-618): "a bound would need a finite summary of the state
  that is closed under the step"; "none is exhibited here" (line 754).
- f3. L bounded (lines 575-577): "this branch does not touch it. What it does settle is that nothing
  else stands in the way: there is no second, independent source of depth growth."
- f4. Outside prior art "Not checked" (line 700).
- f5. The family was run "at rungs 11 -> 13 and 13 -> 17" only (line 416); closure (z-walk) at "rungs
  5->7 .. 23->29" only (line 139), the top rung not included.
- f6. The scorecard gives "K_2 - K_1 = 1, 1, 1, 1, 1, 2, 2" (line 119); the text gives "K_2 - K_1 = 1,
  2, 1, 1, 1, 2, 2" (line 565) and the table's 7->11 row has K_1 = 2, K_2 = 4 (line 551).
- f7. Line 520: "The record is never carried by J = 1 (a corollary of F strictly increasing)" - stated
  in one clause, the cited fact not located.

### g. CONSTRUCTION ARGUMENTS

- g1. (H) (lines 162-163): "(H) says exactly that not every opening of M can be struck in one phase,
  since if all were, every gap would be a letter." Verified at 8 rungs; no general proof of (H)
  stated.
- g2. Lemma A (lines 170-184): "By the merge law ... the openings of M + q' inside copy p are exactly
  the n with s_n = 0 ... the gap sequence is N-periodic in the tiled index ... because the copies are
  consecutive blocks of the same period." Complete.
- g3. The phase count (lines 232-239): "A legal word with at least one nonzero letter admits exactly
  one starting tooth ...; an all-PAD word admits both, and the two give distinct phases because d != 0
  (mod q'). So the count per position is 2 (all pad), 1 (legal, some nonzero letter) or 0 (illegal)".
  Complete.
- g4. The small variance (lines 409-412): "the real teeth have 3a = q' -+ 1, so a is about q'/3 and the
  letters are never the common small sizes. That is the whole mechanism of the small variance". Stops
  there; measured against the family at two rungs.
- g5. What enters the order distribution (lines 264-268): "Nothing else about M enters: not its sizes,
  not its period, not its record."
- g6. The endpoints (lines 337-348): "x_0 = x_1 - g_1 is struck iff g_1 = (t_1 - t_0)c for some t_0 in
  {-1, +1}, i.e. iff g_1 = 0 (PAD) or g_1 = t_1 d"; "x_0 and x_1 are each struck in exactly 2 of the q'
  copies and their struck sets overlap in 2, 1 or 0 copies". Complete.
- g7. Closure (lines 536-541, 573-577): "Each J_i <= J_max, so K <= m J_max." Stopped at lines 575-576:
  "the bound is uniform in the rung once L is bounded. L bounded is docs/proofs/10's open rider; this
  branch does not touch it."
- g8. Why the recursion does not bound (lines 611-623): "the recursion's state is the whole dictionary,
  whose size grows (4.3) - it is a finite-depth recursion, not a finite-STATE one"; "the depth J_max =
  L + 2 is bounded only if L is ... the bare half of L is capped forever (docs/proofs/12) and the
  padded half is not"; "a per-J bound would have to hold at every J <= J_max simultaneously - which is
  exactly the chain statement, node R1.2." Stopped at line 628: "This branch adds no route and says
  so."
- g9. The onset (lines 584-589): the existing transfer's "over-generation is exactly the closure's
  fault ... the onset measures the cost of forgetting which windows are realised together, not the
  cost of the free phase." Stopped at line 591: "Sub-question stopped."
- g10. No one-class counterpart (lines 702-704): "in one class every deleted point is = 0 mod the new
  prime, so there are no letters and no alternation".
- g11. The child's leverage (lines 729-731): "the whole object is now local: the maximum is over
  realised K-windows with a {0,1,2}-valued weight, so a bound on the extremes is a statement about the
  old dictionary's realised windows, not about the period." Stopped there (child named, not worked).

---

## 4. research/proof/chain_from_teeth.md (lines 1-351, whole file)

Header (lines 1-7): "The chain statement from the teeth: I + (T) + (L)", Prover C, round 33
(2026-09-04), branch 2f of research/proof/theory_tree.md. Line 6-7: "The budget inequality is the
target, never a law." Verdict (line 15): "NO PROOF."

### a. OBJECTS

- a1. (T) (lines 9-10): "no gear has adjacent teeth, 2v_q != +-1 mod q for every old gear (kernel:
  AnchorChain.neighbour_of_hit, from 6u = +-1)."
- a2. (L) (lines 10-11): "the letter identity 3a = q' -+ 1, a = 2 round(q'/6), b = q' - a = 2a -+ 1."
- a3. The claim under test (lines 11-13): "for every machine satisfying I + (T) + (L), every realised
  legal word w has Phi(w) <= F + q' - span(w), i.e. Q*_J(M) <= F(M) + q' for all J >= 3."
- a4. The mirror-symmetric (tooth-counterfactual) family (lines 32-33): "the letters are {2v', q' -
  2v'} and a = min of the two"; teeth +-v_q per old gear (line 82).
- a5. Tooth separation (lines 37-39): "sep_q = min(2v_q mod q, q - 2v_q mod q) (the shorter arc between
  the two teeth): (T) is sep_q >= 2, the real teeth have sep_q = 2 u_q ~ q/3 (2, 2, 4, 4, 6, 6, 8 at
  5..23)." Own letter a_q = sep_q (lines 82-83).
- a6. Degenerate gear (lines 88-90): v_q = (q-1)/2, i.e. "2v = -1 mod q".
- a7. The flank statements (lines 55-56, 172): "S1 (Phi(a) <= F + b), S2 (Phi(q') <= F), S3 (Phi(a,b)
  <= F)"; "S1b (Phi(b) <= F + a)". Phi (line 171): "max flank sum over occurrences of the exact gap
  value(s)".
- a8. Padded depth-3 cell (line 98): "g_L + w + g_R <= F + q' for a gap w = 0 mod q' of M".
- a9. Chain margin (line 65): "F + q' - max_J Q*_J".
- a10. Sole coverers / tiling of a flank (lines 114-116, 223-225): "both flanks are tilings with sole
  coverers".
- a11. The equality member (lines 218-222): "Teeth (1,1,4,5,1,2), q' = 23, a = 8, b = 15: F = 25, F_2
  = 32, budget 48; Q*_3 = (18) + [8] + (15) = 41, Q*_4 = (18) + [8, 15] + (7) = 48 = F + q'."

### b. EXACT LAWS (with stated status)

- b1. (T) (lines 9-10): kernel "AnchorChain.neighbour_of_hit".
- b2. Lemma 1 (lines 85-95): "PROVED." (a) "(L) holds iff v' = round(q'/6)"; (b) "(T) at gear q holds
  iff a_q >= 2, iff v_q != (q-1)/2"; (c) "At gear 5, (T) forces the REAL tooth v_5 = 1 ... At gear 7
  it allows v_7 in {1, 2}"; (d) "(T) + (L) = 'no gear, old or new, has letter 1, and the incoming
  letter is (q' -+ 1)/3'."
- b3. Lemma 2 (lines 97-101): "PROVED." "(L) cannot enter any padded depth-3 statement".
- b4. Lemma 3, CRT recombination of two flanks (lines 103-117): "PROVED; and MEASURED not to apply."
- b5. Lemma 4 (lines 283-294): "PROVED (by exhaustion of the routes), and VACUOUS."
- b6. Chain violators by slice, exhaustive (lines 132-140): "all, tooth free 1/180, 1/1440, 36/12960,
  193/142560"; "(T)+(L) 0/8, 0/40, 0/280, 0/2240"; "(T) at 5,7 only + (L) 0/10, 0/60, 0/480, 0/4320";
  "(T) at >= 11 only + (L) 0/24, 0/120, 3/840, 25/6720"; "min chain margin, (T)+(L) 6, 4, 4, 0".
  Measured.
- b7. Letter table at m19 (lines 155-161): violators by a = 1..11: "2, 3, 12, 2, 7, 1, 6, 0, 2, 12, 5";
  "a = 8 ... is the ONLY letter with no violator". Measured, 2,240 rows per letter.
- b8. Flank statements at m19 (lines 174-180): S1 3 fails of 142,554; S1b 11 of 138,503; S2 0 of
  125,928; S3 71 of 93,254; "general padded J=3 125,928 0"; "general literal J=3 142,560 15"; column
  "both" (with (T) and (L)) = 0 in every row. Measured.
- b9. P (padded) (lines 300-303): "For every gap w = j q' of M: g_L + g_R <= F - (j-1) q'. Holds on the
  ENTIRE tooth-counterfactual family at m11..m19 (0 failures in 4,581 + 125,928 evaluated rows),
  minimum margin 0 at m19." Measured.
- b10. L1, L1b, L2 (lines 304-309): L1 "Fails at 3 rows of 142,560 ... never pinned"; L1b "Fails at 11
  rows"; L2 "Fails at 71 rows (21 with (T), 12 pinned, 0 both); EQUALITY on the sub-family at m19".
  Measured.
- b11. The real machine, exact, m11..m23 (lines 199-204): table of q', a, b, F, F_2, budget, Phi
  values, chain margin "12, 10, 12, 14, 20".
- b12. The depth table (lines 250-254): "the literal depth admitted by gear 5 alone is 1 for q' = 11,
  13, 17, 19 mod 30, 3 for q' = 29, 1 mod 30, 5+ for q' = 23, 7 mod 30; with gear 7 (real) the pinned
  literal depth is 1, 1, 1, 1, 3, 2, 3, 5, 1, 1, 1, 5 at q' = 11 .. 53"; kernel reference
  "BareAlternation.lean, bareAlt_inadmissible_iff".
- b13. Decomposition at m19 (lines 311-313): "The chain statement on the sub-family at m19 is exactly P
  + L1 + L1b + L2 + the depth-5 cell (a,b,a) (21 rows, margins >= 5) + the padded depth-4 cells (73
  rows)."
- b14. Pre-registration scoring (lines 328-337): PC1 CONFIRMED; PC2 CONFIRMED; PC3 "see 2.6"; PC4
  "REFUTED on both sub-clauses"; PC5 HALF; PC6 "CONFIRMED and vacuous (46 / 46)"; PC7 "CONFIRMED
  nominally (14.4 vs 14.9) and the hypothesis behind it refuted"; PC8 "CONFIRMED: no proof".

### c. UNEXPLAINED REGULARITIES

- c1. The (T)+(L) sub-family has no chain violator: "0/8, 0/40, 0/280, 0/2240" (line 136), "with ZERO
  slack" (line 16). No proof ("NO PROOF", line 15).
- c2. The padded cells (lines 185-189, 300-303): "The padded depth-3 cells hold on the whole family at
  every level, with margin exactly 0 somewhere at m19 - they need neither (T) nor (L) ... a
  family-wide truth with no proof and no slack"; "Needs no tooth fact; follows from nothing on
  record."
- c3. The letter table (lines 159-167): "a = 8 (the pinned letter, 3a = 24 = q' + 1) is the ONLY letter
  with no violator and the only one with non-negative minimum margin ... So (L) does something beyond
  fixing the admissible depth at gears 5 and 7, and nothing on record says what."
- c4. The literal statements "fail with (T) alone (free tooth) AND with (L) alone (degenerate 5 or 7),
  never with both" (lines 189-190; column "both" = 0, lines 175-180). No mechanism for the depth-3
  cells (line 260: "It does NOT explain the depth-3 cells").
- c5. Where (T) acts (lines 142-147): "Every one of the 46 + 3 pinned violators has v_5 = 2 or v_7 = 3
  ... gear 7 in 45 of 46"; "(T) at 5 and 7" + (L): 0 violators in 4,800 rows (lines 18-19). The
  mechanism given (section 3 (ii)) covers "the DEEP violators" only (lines 256-261).
- c6. Phi(a) on the real machine (lines 206-208): "Phi(a) ~ F (4/7, 12/11, 17/18, 25/25, 33/34): the
  two flanks of a letter-a gap sum to about ONE record, against the target F + b." Labelled "the
  isolation of large gaps (branch 5b) seen at the letter a"; no mechanism.
- c7. Binding occurrences (lines 111-117): "at EVERY binding occurrence examined ... both flanks are
  tilings with sole coverers, and the sole-coverer gear sets of the two flanks INTERSECT". No
  mechanism.
- c8. The zero slack (lines 218-222): a (T)+(L) member with "Q*_4 = ... 48 = F + q'" and "Phi(a,b) = 25
  = F exactly"; minimum margin on the sub-family exactly 0, never negative.

### d. OWNER'S WORDS

No words are attributed to the human in this document. The document quotes "the brief" (author not
stated); listed here because they are quoted instructions, with what happened:

- d1. Brief candidate (i) (lines 236-237): "(T) forbids two consecutive strikes by one gear inside the
  flank; does that cap the flank?" Outcome: "REFUTED as a bound; CONFIRMED as a tautology."
- d2. Brief candidate (ii) (line 247): "(L) makes the middles alternate a, b with a + b = q'; what does
  3a = q' -+ 1 force?" Outcome (lines 248-249): "TAKEN as far as the record allows; it is the round-31
  bare-alternation lemma, and it stops at depth."
- d3. Brief candidate (iii) (lines 265-266): "The padded flank Phi(q') <= F is a two-point statement
  about phases q' apart; prove it by CRT." Outcome: "REFUTED on the data (Lemma 3)."
- d4. Brief candidate (iv) (line 272; also line 34-35): "If a route needs one more fact about real
  teeth, name it and test with and without it." Outcome (line 273): "NAMED: the fact is (T) at gears 5
  and 7, nothing above."
- d5. Line 6-7, a standing rule stated without attribution: "The budget inequality is the target,
  never a law."

### e. CLOSINGS

- e1. Route (iii), the CRT recombination (lines 103-117, 265-270): "Route (iii) of the brief is dead
  in this form." Class (i): "real m19 Phi(a): left {11, 19}, right {5, 7, 11, 13, 17, 19}; the
  equality member: left {5, 7, 11, 17, 19}, right {5, 7}".
- e2. Candidate (i) (lines 236-245): "REFUTED as a bound; CONFIRMED as a tautology ... No capacity
  argument can turn 'no adjacent strikes' into a flank bound: the coverage capacity sum_q 2n/q is
  unchanged by moving teeth (dead end 'capacity and overlap counting', nearly achievable, no slack),
  and (T) machines reach F = 32 at m17 against the real 18." Class (i) (the F = 32 instance) together
  with class (iv) (the appeal to the capacity count).
- e3. Candidate (ii) (lines 247-263): "it stops at depth ... It does NOT explain the depth-3 cells ...
  and it does not explain the letter table of 2.2. Beyond depth, 3a = q' -+ 1 says only that x + 3a is
  the column adjacent to x + q' ...; no old gear reads that." None of (i)-(iv) exactly; stopped where
  "the record allows", nearest (v).
- e4. Separation at the higher gears as the carrier (lines 147-151, 275-276): "Separation at the higher
  gears is NOT the driver"; "PC3's separation hypothesis is the wrong shape". Class (i): "the violators
  sit at min_{q >= 11} sep_q = 1, 2, 3, 4 (21, 14, 6, 5 of them) - all with a degenerate 5 or 7 - and
  the mean margin barely moves with min sep/q (14.0 / 12.6 / 14.5 / 14.9 / 14.8 ...)".
- e5. The letter dependence as the round-31 depth table (lines 163-166). Class (i): "at m19 the letters
  a = 4 and a = 9 have bare literal depth 1 at (5, 7) with the real teeth, yet violate".
- e6. Lemma 4 (lines 283-294): every bound from I + (T) + (L) "by the routes on record" is vacuous.
  Class (ii) as stated ("PROVED (by exhaustion of the routes)"); one of the three routes is "(c) the
  counting bounds (capacity, overlap, fixed-depth), all recorded as slack-free or dead" (class (iv)
  inside it).
- e7. The residue (lines 22-26, 207-208, 302-303): "they are the isolation of large gaps (branch 5b) at
  the letters"; "This is the isolation of large gaps in its purest form." Class (iii): closed by the
  name of another branch.
- e8. PC4 second half and PC5's padded half (lines 193-194, 185-187, 331-334). Class (i): "S3 is
  vacuous at 0 of 2,240 rows"; S2 "never fails".
- e9. The whole branch (line 15, 336-337): "NO PROOF"; "PC8 CONFIRMED: no proof; the statements of
  section 4 and the equality member are the obstruction."

### f. LOOSE ENDS

- f1. Section 2.6, the 23->29 sweep (lines 227-232): "PENDING AT THE TIME OF WRITING - filled in
  section 2.6"; section 2.6 reads only "(filled when the sweep completes)". PC3 is scored "see 2.6"
  (line 329); line 350 "m23 sweep see 2.6". Never filled in this document.
- f2. What (L) does (lines 166-167): "(L) does something beyond fixing the admissible depth at gears 5
  and 7, and nothing on record says what."
- f3. The padded statement P (lines 187-189, 269-270): "a family-wide truth with no proof and no
  slack"; "a proof of them would use no tooth fact at all, and none is on record."
- f4. v_7 (lines 276-279): "at gear 7 the choice v_7 in {1, 2}, which the m19 data does not separate".
- f5. The depth-3 cells (lines 260-261): "2 pinned violators at m19, 1 at m17, 4 (T)-only at m19, all
  flank statements" - not explained by the depth mechanism.
- f6. Section 5, "What to kernel-check, if anything" (lines 315-324): Lemma 1 (b), (c) "two lines of
  decide"; Lemma 3 "optional"; no record here that either was done.
- f7. The real machine's margins are written three ways: "S1 margins 12, 10, 14, 15, 20" (line 126),
  "margins 12, 10, 14, 14, 20" (line 191), and the table's chain margin column "12, 10, 12, 14, 20"
  (lines 200-204).
- f8. The equality member (lines 222-223): "any proof must be exact at this member" - no proof
  attempted at it beyond the coverage picture.

### g. CONSTRUCTION ARGUMENTS

- g1. (L) is the pinned tooth (lines 32-35, 86-87): "Since q' is odd, a = 2 round(q'/6) holds iff v' =
  round(q'/6): (L) is exactly 'the incoming tooth is pinned'." Complete (Lemma 1 (a)).
- g2. (T) at gears 5 and 7 (lines 90-93): "At gear 5, (T) forces the REAL tooth v_5 = 1 (the only other
  value, 2, is degenerate). At gear 7 it allows v_7 in {1, 2}". Complete.
- g3. Padded cells and the incoming tooth (lines 40-41, 97-101): "A padded depth-3 cell ... mentions M
  and q' only. Hence (L) cannot enter any padded depth-3 statement; if such a cell fails on the
  family, only (T) can rescue it." Ends: "no padded depth-3 cell fails anywhere on the family, so
  neither fact is needed there."
- g4. CRT recombination (lines 104-109): "If the gears split as A | B with the A-gears alone striking
  every column x-1 .. x-g_L+1 and the B-gears alone striking every column x'+1 .. x'+g_R-1, then the
  column y ... (CRT; the period is squarefree) is an opening with left gap >= g_L and right gap >=
  g_R". Stopped at lines 111-117: "the split does not exist even in the weak two-class form: both
  flanks are tilings with sole coverers, and the sole-coverer gear sets of the two flanks INTERSECT".
- g5. No adjacent strikes (lines 237-245): "(T) is precisely 'no gear strikes two consecutive columns
  anywhere' ... a degenerate gear strikes an adjacent pair in every stretch of length >= q + 1."
  Stopped at lines 243-245: "No capacity argument can turn 'no adjacent strikes' into a flank bound:
  the coverage capacity sum_q 2n/q is unchanged by moving teeth".
- g6. Where (T) and (L) meet (lines 249-263): "(T) fixes the teeth of 5 and 7, (L) fixes the letters'
  residues there, and together they decide which words can occur at all"; the deep violators are "the
  degenerate gear 7 opening a run of 7 - 2 = 5 consecutive open residues through which the letters a =
  b = 1 mod 7 walk". Stopped at lines 260-263: "It does NOT explain the depth-3 cells ... no old gear
  reads that."
- g7. Gear 5 and the pair (a, b) (lines 194-195): "gear 5 with v_5 = 1 forbids (a, b) outright for q' =
  19". Complete for that q'.
- g8. Congruence conditions and run length (lines 284-286): "(T) and (L) are congruence conditions at
  the moduli 5, 7, .., p and q'; by the recorded escape-distance-1 property ... they constrain WHERE a
  column is struck, never how long a struck run is." Stopped at lines 290-294: "every bound obtainable
  ... is one of B's Lemma 3 bounds ... The equality member of 2.5 shows there is no constant to lose:
  a proof must be exact."
- g9. The padded occurrence (lines 266-270): "At the padded occurrence x, x + q' the gears' phases at
  the two openings differ by q' mod q, and a proof by CRT would recombine the left flank of x with the
  right flank of x + q' at a third column; that needs a split of the gears, and at every binding
  occurrence the two flanks share sole coverers."

---

## 5. research/proof/chain_statement.md (lines 1-312, whole file)

Header (lines 1-6): "The chain statement: Q*_J(M) <= F(M) + q' for every M and every J >= 3", Prover
B, round 32 (2026-09-04). Line 6: "Nothing here calls the budget inequality a law." Verdict heading
(line 239): "no proof lands; the obstruction and the smallest unproved statement". (The file's sections
run 1, 2, 3, 4, 5, 7, 6 in that order.)

### a. OBJECTS

- a1. Machine and letters (lines 48-49): "Machine M = {5..p}, next prime q', u' = round(q'/6) (so 6u' =
  q' -+ 1), letters a = 2u', b = q' - a (a + b = q', 3a = q' -+ 1, a < b)."
- a2. Legal letter, legal word (lines 49-52): "A gap value v is a legal letter iff v mod q' in {0, a,
  b}; 0 is padded, a/b literal. A legal word is a run of consecutive gaps of M, all legal letters,
  whose nonzero classes strictly alternate (T3, padded letters transparent)."
- a3. Word-legal J-run and Q*_J (lines 52-53): "J consecutive gaps (g_L, w_1..w_{J-2}, g_R) whose J-2
  middles form a legal word; Q*_J(M) is its maximal span, -inf if none."
- a4. The chain statement (line 55): "Q*_J(M) <= F(M) + q' for every M and every J >= 3."
- a5. The pair statement (line 57): "F_2(M) <= F(M) + q'".
- a6. Literal / padded (lines 60-61): "A word-legal J-run is LITERAL if every middle is a or b mod q',
  PADDED if some middle is 0 mod q'."
- a7. Flank envelope (lines 71-72): "Phi(w) = max over occurrences of (g_L + g_R)".
- a8. Ingredient set I (lines 96-98): "every gap <= F; every two adjacent gaps sum <= F_2; T1-T3; the
  class minima a, b, q'; the peel bound; the middle-sum and same-tooth lemmas; the mirror; attainment;
  the realisability CSP."
- a9. The tooth-counterfactual family (lines 13-15, 111-112): "same gears, mirror-symmetric teeth at
  +-v_q, v_q ranging over 1..(q-1)/2", incoming tooth free or pinned to "v_{q'} = round(q'/6)".
- a10. Degenerate gear (lines 129-131): "DEGENERATE if v_q = (q-1)/2 (its two teeth adjacent, 2v = -1
  mod q; the antipode is struck)".
- a11. Per-word slack (line 184): "F + q' - span(w) - Phi(w)".
- a12. Par trading step eps (lines 202-208): "Phi(u.x) <= Phi(u) - x + c"; "eps = Phi(u) - Phi(v) - x";
  "the chain step Q*_J - Q*_{J-1} = -eps"; "eps = d - g_out".

### b. EXACT LAWS (with stated status)

- b1. Attainment identity (lines 57-58): "max(F_2(M), max_{J >= 3} Q*_J(M)) = F(M + q') (R68, both
  directions)"; with the pair statement the chain statement "is the budget inequality exactly".
- b2. Middle-sum lemma (lines 63-64): middle sum "S is >= k q' (J even) or >= k q' + a (J odd)
  (middle-sum lemma, Theorem A)".
- b3. Lemma 1 (lines 74-84): "(exact restatement). PROVED. The chain statement at (M, q') holds iff
  Phi(w) <= F(M) + q' - span(w) for every realised legal word w of M". Line 274-275: "not yet a named
  declaration" in the kernel.
- b4. Lemma 2 (lines 88-92): "(the floors and the onset). PROVED (on record: T2-T4, R90, onset gate)."
- b5. Lemma 3 (lines 94-107): "PROVED, and INSUFFICIENT": "Q*_3 <= F_2 + min(g_L, g_R) at the argmax <=
  F_2 + F", "Q*_J <= (J/2) F_2 (J even)", "Q*_J <= ((J-1)/2) F_2 + F (J odd)", "and nothing sharper".
- b6. Lemma 4 (lines 109-127): "(the obstruction is exact). EXACT, exhaustive on the family": chain
  violators free 1/180, 1/1440, 36/12960, 193/142560; pinned 0/30, 0/180, 3/1440, 46/12960; "Max
  excess Q*_J - F - q': 1, 1, 6, 11 (free) and 0, 0, 3, 9 (pinned) at m11..m19 - growing."
- b7. Violator classification (lines 134-149): non-degenerate pinned "0 of 8 rows", "0 of 40", "0 of
  280", "0 of 2240"; "This is a measurement, not a law: the smallest ingredient set with no known
  counterexample to the chain statement is I + {2u_q != +-1 mod q for every gear} + {3a = q' -+ 1};
  both extra facts are consequences of 6u = +-1, and both are already in the kernel."
- b8. Lemma 5 (lines 170-178): "(the real old gears carry the statement, whatever the incoming
  letters). EXACT, m11..m23": "worst margins F + q' - max_J Q*_J are 4 (m11, a = 6), 5 (m13, a = 5), 9
  (m17), 9 (m19, a = 2, where L = 3), 13 (m23)"; "Measured, five machines; not a law."
- b9. Lemma 6 (lines 180-198): "(the real machine, and where it is tight). EXACT, m11..m37"; smallest
  slack 12, 10, 12, 14, 20, 16, 7, 38 at m11..m37; "The minimum slack in the corpus is 7, at the
  padded 2-word (12,37) of m31 (the F_3-wall event); the literal cells never go below 10. The binding
  word is always of length 1 or 2."
- b10. Kernel references (lines 131, 247-248, 275): "AnchorChain.neighbour_of_hit", "Mirror.antipode_
  open", "WordLegal.chain_iff_word".
- b11. The m23 sample (lines 295-300): "600 members, q' = 29, v' = 5 (a = 10): chain violators 0; pair
  violators 0; margin ... min 2, median 16, max 27"; "nothing here is a law."
- b12. Scoring (lines 279-287): P1-P5 CONFIRMED; "P6 REFUTED"; P7 CONFIRMED; "P8 half".

### c. UNEXPLAINED REGULARITIES

- c1. The non-degenerate pinned sub-family (lines 143-144, 298-300): "NO violator found in 2,568 rows
  to m19"; plus "600 sampled rows at m23 - with a margin of 2 at one m23 member". No mechanism: "the
  two facts are needed TOGETHER, and no mechanism on record combines them" (lines 253-254).
- c2. Every pinned violator has an adjacent-teeth gear (lines 141-142, 249-250, 280-281): "3 of 3 at
  m17, 46 of 46 at m19"; "the unpredicted rider".
- c3. Lemma 5 (lines 172-178): with the real old teeth the chain statement "holds at every (M, v'),
  m11..m23", for every incoming tooth; "Measured, five machines; not a law." No mechanism.
- c4. The real machine's slack (lines 187-198): non-negative at all eight machines m11..m37, minimum 7;
  "The binding word is always of length 1 or 2." No mechanism.
- c5. The pair statement at chain violators (lines 114-122, 281-282): "pair holds at 1 / 1 / 36 / 192
  of 1 / 1 / 36 / 193 violators".
- c6. Near-constancy of the layer step on the real machine (lines 236-237): "the observed
  near-constancy Delta_J in [-3, +4] on the real machine is a cancellation (d = 27 against g_out = 28
  at m31), not an algebraic property of the operator." The cancellation itself has no mechanism given.
- c7. Isolation of large gaps (lines 226-228): "'a gap of size q' has small neighbours', the isolation
  of large gaps, on record as unexplained."
- c8. The violator shape (lines 156-158): "the violating run is the odd-J palindrome (a, b, a) with b
  the old record - the shape the record already named for the counterfactual increment violators."

### d. OWNER'S WORDS

none. (No words of the human are quoted or attributed. Line 6 states a rule without attribution:
"Nothing here calls the budget inequality a law.")

### e. CLOSINGS

- e1. A proof from I alone (lines 140, 164-165). Class (i): "m13, teeth (v_5, v_7, v_11, v_13) = (1, 2,
  3, 1), q' = 17, v' = 7 ... budget 31; the literal J = 5 run (7) + (3, 14, 3) + (5) has span 32."
- e2. A proof from I + the pair statement (lines 164, 218-219). Class (i): "on the family the pair
  statement holds at EVERY chain violator (Lemma 4)" (table: 192 of 193 at m19 free).
- e3. A proof from I + 3a = q' -+ 1 alone (lines 141, 161-165). Class (i): "m17 PINNED ... teeth (2, 3,
  3, 2, 4), F = 16, F_2 = 23, budget 35; literal J = 5: (9) + (6, 13, 6) + (4) = 38, excess 3."
- e4. I + "no gear has adjacent teeth" (lines 142-143, 251-253). Class (i): "m19 teeth (1,1,1,2,1,5),
  v' = 5, a = 10: (5) + (13,10,13,10) + (2) = 53 > 50".
- e5. Route (i), par trading (lines 202-210): "REFUTED as a consequence of I." Class (i): "ranges over
  [-13, +10] at m17 (free) and [-11, +7] at m17 pinned, against s_min = 6; on the real machine it is
  -20 once (m31, padded)". Ends: "Par trading is the statement to be proved, restated per letter."
- e6. Route (ii), literal case with the pair statement as a black box (lines 212-220): "REDUCED, not
  closed ... Exactly what must be added is Phi(w) <= F + q' - span(w) for the literal words - i.e. the
  literal chain statement itself". Class (iii)-type: closed as "the statement itself"; supported by e2.
- e7. Route (iii), the padded case one level down (lines 222-229): "REDUCED, not closed." Class (i) for
  the recursion ("q' > F(M^-) fails from m29 on (F(23) = 34 < 37, F(29) = 43 > 37); the recursion has
  no base"); then class (iii): "the isolation of large gaps, on record as unexplained."
- e8. Route (iv), contraction across layers (lines 231-237): "REFUTED." Class (i): "real machine Q*_3,
  Q*_4 = 33, 34 (m19), 58, 55, 55 (m29), 85, 88, 68 (m31); family steps in [-13, +10]."
- e9. P6 (lines 283-284): "REFUTED: the real old gears satisfy the chain statement for EVERY incoming
  tooth at m11..m23 (worst margin 4)." Class (i).
- e10. P8's last clause (lines 285-287): "the minimum is 7 (m31), never <= 4". Class (i).
- e11. The full m23 sweep (lines 291-292): "costs ~3 core-hours (period 223M each) and was out of
  budget; a fixed-seed sample was run instead". Class (v) with a cost reason.

### f. LOOSE ENDS

- f1. Where a proof would live (lines 256-258): "A proof, if there is one, lives in the interaction
  between the incoming letters a = (q' -+ 1)/3 and the old gears' non-adjacent teeth - i.e. in the
  arithmetic of the real tooth 3^{-1} at every level at once." Not picked up in this document. (Within
  this lane, chain_from_teeth.md, section 4 above, is the round that took it up; its verdict is "NO
  PROOF".)
- f2. "The smallest unproved statement" (lines 260-272): the three flank statements for a, q' and (a,b)
  - "each fails on a counterfactual machine satisfying I."
- f3. Lines 253-256: "no mechanism on record combines them: the corridor's size-blindness (escape
  distance 1) is on record, and nothing on record converts 6u_q = +-1 into a flank bound."
- f4. The corridor (lines 246-249): among the ingredients that use the teeth, "the corridor E_35 itself
  (the specific exposed set, not merely some exposed set)" - named, not used.
- f5. Kernel (lines 274-275): "Lemma 1 (the equivalence) is a two-line consequence of
  WordLegal.chain_iff_word and the attainment theorem, and is not yet a named declaration."
- f6. The m23 sub-family (lines 291-300): full sweep "out of budget"; sample minimum margin 2, "so the
  statement is not comfortably true there either". (chain_from_teeth.md 2.6 lists the full sweep as
  pending and does not fill it.)
- f7. Lemma 5's contrast (lines 175-178): "a property of the old gears' actual teeth 6u_q = +-1, not of
  the incoming tooth - the opposite of the increment law, where the record found the incoming tooth
  carrying most of it." Not followed.
- f8. The classification table's note "50 (9 more have a = 1)" at m19 (line 138): the nine are not
  described further.
- f9. Binding cell at m17: the table gives smallest slack "12" with word "(13)" (line 190); lines
  219-220 and 268-269 say "The a-cell is the binding literal cell at m11..m29 (slacks 12, 10, 14, 15,
  20, 16 for the letter a ...)". Left as written.

### g. CONSTRUCTION ARGUMENTS

- g1. The split (lines 63-69): "Literal: the middles alternate between the classes a and b ... the
  middle sum S is >= k q' ... Padded: some middle is a positive multiple of q', so the run contains an
  old gap >= q' and q' <= F(M) is necessary (onset gate)." Ends as Lemma 2: "they are floors, not
  obstructions" (line 92).
- g2. Lemma 1 (lines 79-84): "A gap of M + q' with >= 2 deletions is a word-legal J-run with J >= 3 by
  T2 + T3 (necessity), and every word-legal J-run is a stretch inside a gap of M + q' at some
  translate (attainment, CRT)." Complete.
- g3. Lemma 2 (line 90): "Literal J >= 4: x_3 - x_1 = w_1 + w_2 = 0 mod q' is a 2-run of M, so q' <=
  F_2(M)." Complete.
- g4. Lemma 3 (lines 100-107): bounds from I by peel and pairing; "nothing sharper: these are attained
  by abstract gap sequences satisfying I." Stopped at lines 105-106: "short by at least F_2 - q' + min
  flank at J = 3 and by 2F_2 - F - q' at J = 4 (the 2F wall)."
- g5. The family satisfies I (lines 111-112): "I is proved from CRT and two symmetric teeth". Hence any
  member is a legitimate test of a proof from I.
- g6. Par trading (lines 203-210): "Iterating it from Phi(empty) = F_2 gives Q*_J <= F_2 + (J-2) c ...
  The decomposition lemma eps = d - g_out says why: eps is the difference of two flank order
  statistics, each of size up to F, and I bounds neither the difference nor the flank g_out below F."
  Stopped at line 209-210: "Par trading is the statement to be proved, restated per letter."
- g7. Pair statement as a black box (lines 213-217): "g_L <= F + q' - w_1 and g_R <= F + q' - w_{J-2},
  hence g_L + g_R <= 2F + 2q' - w_1 - w_{J-2}; at (a,b) that is 2F + q' against the needed F." Stopped
  there.
- g8. The padded recursion (lines 223-226): "A padded middle w = j q' is an old gap >= q'. It is a
  merge at the previous step only if w > F(M^-) ... the recursion has no base and, where it applies,
  it lower-bounds w by old gaps rather than upper-bounding the flanks."
- g9. Layers (lines 232-237): "A layer-to-layer map that appends a letter x and swaps one flank has
  weight x + g_new - g_old, unbounded in sign under I; there is no contraction constant".
- g10. What a proof must use (lines 245-256): "Any proof must use the OLD gears' teeth 6u_q = +-1 mod q
  (Lemma 5 says those alone carry it at m11..m23, for every incoming letter pair)." Stopped at lines
  254-256: "nothing on record converts 6u_q = +-1 into a flank bound."

---

## 6. research/proof/collision_laws.md (lines 1-615, whole file)

Header (lines 1-11): "Branch - COLLISION LAWS FOR GEAR PAIRS"; parent
research/proof/small_K_theorem.md / docs/proofs/20-adversarial-lemma-small-K.md (the head collision);
scripts research/anchor235/r55/. Verdict (lines 582-601): "STRONG."; "And the branch closes its own
route."; "CANDIDATE, weak."

### a. OBJECTS

- a1. Column, gear, separation, phase (lines 19-20): "Column k is the pair (6k-1, 6k+1). A gear is a
  prime g >= 5 with separation s_g; it strikes the columns k = c_g, c_g + s_g (mod g), where c_g is
  its phase."
- a2. Real separation and short arc (lines 21-22): "The real machine has s_g = 3^{-1} (mod g) (file
  02); the short arc is a_g = min(s_g, g - s_g), and for the real separation 3 a_g = g -+ 1".
- a3. Run (line 24): "A run of L is L consecutive columns."
- a4. max_g(L) (lines 26-32): "the most columns gear g can strike on a run of L, over its phases";
  "max_g(L) = 2 floor(L/g) + e, e = 2 if (L mod g) > a_g, 1 if 1 <= (L mod g) <= a_g, 0 if L mod g =
  0."
- a5. joint_max (lines 34-35): "the most columns the pair can strike together (the union), over both
  phases, computed exactly."
- a6. The three deficits (lines 37-47): "c(g, h; L) = max_g(L) + max_h(L) - joint_max(g, h; L) (the
  collision deficit)"; "c_max ... (deficit under joint maximality)"; "c_dis ... (deficit under
  disjointness)"; "c = min(over everything) <= min(c_max, c_dis)".
- a7. The one-orbit reduction (lines 49-54): "by CRT (c_g, c_h) = (t, t) for a unique t (mod gh), so
  quantifying over both phases is the same as sliding a window of length L over one period of the
  fixed pattern U = ({0, s_g} + gZ) u ({0, s_h} + hZ)."
- a8. Onset and permanent onset (lines 56, 221-222): "The onset L0(g, h) is the least L >= 2 with c(g,
  h; L) > 0"; "the permanent onset L1 = 1 + (last zero in [1, gh])".
- a9. Twin pair (lines 58-60): "(g, g+2) with both prime. For the real separation twin gears share the
  short arc ... a_g = a_{g+2} = (g+1)/3".
- a10. Block deficit (lines 62-67): "c_B(L) = sum_{g in B} max_g(L) - joint_max(B; L)".
- a11. The record's price (lines 349-351): "D = sum_g max_g(R) - R is the whole price the record pays;
  O = sum_g n_g - R is the overlap it actually pays and M = sum_g (max_g(R) - n_g) the shortfall from
  per-gear maximality; D = M + O"; C_all, C_match (lines 355, 363).
- a12. bound_b(K, L) (lines 396-398): "the maximum over every K-set of primes (gears >= L granted 2
  strikes each with no deficit ...) of the best block-b value."
- a13. rho_b(S) (lines 425-428): "sum_g 2/g - max over partitions into blocks of size <= b of sum_B
  (rate of B)", "the asymptotic form of the bound".
- a14. Coherent families c/r (line 303): "s_g = c r^{-1} (mod g) at every gear".

### b. EXACT LAWS (with stated status)

- b1. Capacity formula (lines 26-32): "Cited, file 20 Lemma 2 (capacity), and it holds verbatim for any
  separation".
- b2. Head collision reproduced (lines 186-189, 147): "c(5, 7; 16), c(5, 7; 22), c(5, 7; 28) = 1, 1,
  2"; "c_max = 1, 1, 2 while c_dis = 1, 2, undefined - at L = 28 gears 5 and 7 cannot strike
  disjointly at all". P1 "CONFIRMED".
- b3. Permanent collision of (5,7) (lines 197-200): "positive at every L >= 21 without exception (the
  last zero of c(5,7;.) in [1, 35] is at L = 20, and R2 makes c >= 4 above 35)."
- b4. Collision period law (lines 204-214, 566-567): "c(g, h; L + gh) = c(g, h; L) + 4 for all L >= 1",
  every pair, every pair of separations; "Proof, one line"; "248,334 instances over 228 real pairs, 0
  exceptions; 67,400 instances with random separations, 0 exceptions". P2 "CONFIRMED, exceptionless
  and proved".
- b5. c(g,h;gh) = 4 (lines 214, 568): "228 pairs | 0".
- b6. c(g,h;L) >= 4 floor(L/gh) (lines 220, 569): "66 pairs, 134,380 instances | 0".
- b7. Block growth law (lines 224-226, 570): "c_B(L + P) = c_B(L) + sum_{g in B} 2P/g - (P - prod_{g in
  B}(g - 2))"; triples "4(g + h + k) - 8", "20 triples, 61,980 instances | 0".
- b8. The arc floor (lines 232-235, 571): "For the real separation, c(g, h; L) = 0 for every 2 <= L <=
  max(a_g, a_h) ... (253 of 253 pairs, 5,009 instances, 0 exceptions. It is a property of the real
  separation: with random separations it fails on 134 of 759 draws.)" The verdict (lines 582-585)
  lists it among those "proved rather than measured".
- b9. The shared-arc law (lines 237-246, 572): "If a_g = a_h = a then c(g, h; a + 1) >= 1"; "14,340
  shared-arc configurations ... 0 exceptions; the value is 1 in 13,328 of them and 2 in 1,012";
  "Mechanism, and it is a proof".
- b10. Twin onset (lines 248-257, 573-574): "every twin pair collides at L = (g + 4)/3"; "onset L0 ...
  = a + 1, 7 of 7"; "7 of 7 twin pairs have L0 < g; 0 of 246 non-twin pairs do".
- b11. Shared arc and earliest onset under random separations (lines 291-293, 575): "every one of the
  154 with a_g = a_h has the earliest possible onset, while only 441 of the 2,246 without do".
- b12. Real against random (lines 280-289): normalised onset, real twins "1.000 at all 6", real
  non-twin "median 3.100", random "median 1.171". P4 "twins CONFIRMED; non-twins REFUTED - real is
  LATER, not typical".
- b13. Triples (lines 321-327): rate "4/(gh) + 4/(gk) + 4/(hk) - 8/ghk"; "c_3 < c_{gh} + c_{gk} +
  c_{hk} at 59,378 lengths, = at 2,252, and > at 350". P5 "CONFIRMED in the rate, not exceptionless at
  finite L".
- b14. Block rate (line 331): "rate of a block B = sum_{g in B} 2/g - ( 1 - prod_{g in B} (1 - 2/g) )".
- b15. The record decomposed (lines 342-353): table m11..m23, "D = 1, 2, 5, 10, 15", "M = 0, 1, 0, 1,
  2", "C_all = 1, 0, 5, 12, 14", "C_match = 1, 0, 2, 3, 4"; exact, full period. P8 "REFUTED in
  direction, confirmed in size".
- b16. The all-pairs form (lines 374-384): "refuted"; K = 9: covered 67, "bound" 65; K = 10: covered
  87, "bound" 78.
- b17. The block bound (lines 386-394, 576): "L = |union| <= sum_{blocks B} joint_max(B; L)", "for every
  partition"; "the block bound is never violated by an explicit cover | the 7 recorded covers, blocks
  of size 2 | 0". Section title (line 372): "the block form is a theorem".
- b18. What the block bound proves (lines 401-421): "The matching collision bound proves the
  adversarial lemma at K = 4 ... bound_2(4, 48) = 46 < 48, the maximum over all 1,093 four-sets";
  "bound_4(5, 60) = 55 < 60 and bound_4(6, 88) = 87 < 88". P7 "REFUTED, and better".
- b19. The block-size ladder (lines 430-445, 541-543): "least b with rho_b < 1: K=3:1 K=4:2 K=5:2 K=6:3
  K=7:4 K=8:5 K=9:6 K=10:7 K=11:8 K=12:8"; "no interaction law of bounded order can prove the
  adversarial lemma for all K". Computed for the K smallest gears, K = 3..12.
- b20. The induction increment (lines 466-492): new gear's net rate "(2/q') ( 1 - 2 sum_{g in M} 1/g )",
  "negative from the fourth old gear on"; measured sum_g c(g,q';280) = "21, 23, 16, 13, 12" against
  predicted "25.7, 24.1, 20.2, 18.2, 17.3". P9 "CONFIRMED".

### c. UNEXPLAINED REGULARITIES

- c1. The arc floor under the real separation (lines 232-235): 0 exceptions on 253 pairs, yet "with
  random separations it fails on 134 of 759 draws". The mechanism given is one line (lines 507-508):
  "below the larger short arc neither gear can be forced onto the other, so the deficit is 0"; which
  property of the real separation it uses is not stated.
- c2. Twin pairs and the permanent onset (lines 269-271): "L1/gh has median 0.424 over the 253 pairs
  and the twin pairs sit at the very top of that range (0.600 to 0.658). A twin pair collides first
  and settles last." No mechanism for "settles last"; twin L1 = "21, 89, 205, 581, 1149, 2361, 3409"
  (line 255) with no formula.
- c3. Real non-twin pairs: first collision later than random, permanent collision earlier (lines
  282-286, 298-301): normalised onset "median 3.100" against "1.171"; "66 of 114 non-twin pairs have
  their real L1 below the random median, L1/gh 0.360 real against 0.433 random". The shared-arc count
  is given as what decides L0 (lines 313-314); nothing is given for L1.
- c4. The eight coherent families (lines 306-314): "The real family has the latest first collision of
  the eight and the earliest permanent collision (every L1 ratio >= 1)"; "1/5 and 2/5 match the real
  onset exactly while 4/7 collides at 0.575 of it."
- c5. Pairs on the floor (lines 266-267): "53 of 253 pairs have L0 = max(a_g, a_h) + 1 exactly, and
  they are the pairs whose two arcs are close." No mechanism.
- c6. The record is maximal gear by gear (lines 351-353): "M = 0, 1, 0, 1, 2 against R up to 33, and at
  m17 every one of the five gears strikes its exact maximum. The record's price is overlap and nothing
  else." No mechanism.
- c7. The pairwise sum and the record's deficit (lines 355-361): "C_all ... 1, 0, 5, 12, 14 against D =
  1, 2, 5, 10, 15"; "the record's whole shortfall from counting is pairwise collision, and the pairwise
  collision numbers predict its size." No mechanism.
- c8. The 350 super-additive lengths (lines 325-327): "> at 350 ... super-additive lengths exist"; not
  located or characterised.

### d. OWNER'S WORDS

No words are attributed to the human. One formula is attributed to "the brief" (author not stated):

- d1. Lines 110-112: "The brief's form L <= sum_g max_g(L) - sum_{pairs} c(g, h; L) is not valid:
  subtracting every pairwise overlap over-subtracts". What happened: refuted by the recorded covers at
  K = 9 and 10 (lines 374-384); replaced by the block form (lines 386-392). (The document also refers
  to the brief's "item 3" and "item 5", lines 62, 273, 335.)

### e. CLOSINGS

- e1. "The all-pairs collision bound" (lines 607-609): "FALSE, with two refuting instances: the
  recorded 9-gear cover of 67 columns (bound 65) and the 10-gear cover of 87 (bound 78)." Class (i).
- e2. "A pairwise-only route to the adversarial lemma beyond K = 5." (lines 610-611): "rho_2 >= 1 from
  K = 6, so the pairwise bound is vacuous there at every L". Class (ii), the rho table of R7 (rho_2 =
  1.090 at K = 6).
- e3. Any bounded-order interaction law (lines 440-445, 490-492, 590-593): "no interaction law of
  bounded order can prove the adversarial lemma for all K ... it is exact: it comes from the identity
  rate(B) = sum 2/g - (1 - prod (1 - 2/g)), i.e. from Bonferroni truncation"; "The induction step the
  tree has been looking for is not a pairwise law, and cannot be made one." Class (ii) as stated; the
  table behind it is the K smallest gears at K = 3..12 (lines 430-438).
- e4. "Onset as a function of g and h for non-twin pairs." (lines 612-613): "No shape: L0/gh spreads
  over a factor of twenty (0.011 to 0.208) with no dependence on the arcs beyond the floor." Closed as
  "no shape"; none of (i)-(iv) exactly, nearest (v). (Compare c5, line 266-267.)
- e5. "The real separation is typical at the pair level" (lines 614-615): "false in both directions
  (R4), but the two directions cancel, so it does not reopen W3." Class (i) for the claim (1.000 /
  3.100 against 1.171); W3 left closed on the cancellation.
- e6. P3, non-twin half (lines 262-264). Class (i): "L0/gh ... min 0.011, median 0.071, max 0.208".
- e7. P7 (lines 153, 413-416). Class (i), in the favourable direction: "bound_2(4, 48) = 46 < 48".
- e8. P8's one-sidedness (lines 357-359). Class (i): "C_all is above D at m19, below at m23, equal at
  m11 and m17, and 0 against 2 at m13".
- e9. Prior art (line 530): "Prior art not checked." Not a closing of a line; recorded under f.

### f. LOOSE ENDS

- f1. The candidate (lines 595-601): "CANDIDATE, weak. The one object here that could still carry weight
  toward the root is the permanent onset ... A statement of the form 'at every L, some Omega(K)
  disjoint pairs of the machine's gears are past their permanent onset' would give a deficit growing
  with K rather than a fixed one ... nothing measured here forbids it, and nothing here supplies it
  either ... Not yet shown."
- f2. Larger blocks (lines 461-464): "block size 5 would reach K = 7 and block size 6 or 7 would reach
  K = 8 if the maximum over all K-sets behaves as the smallest set does (not computed - the exhaustive
  maximum at those sizes is out of budget)".
- f3. "Prior art not checked." (line 530).
- f4. The arc floor's status: counted "253 pairs, 5,009 instances | 0" (line 571) and called "a property
  of the real separation" (line 234); the verdict calls it "proved rather than measured" (line 583);
  the only argument written is the line at 507-508.
- f5. The 350 super-additive lengths (line 325) - not followed.
- f6. The twin permanent onsets (line 255) and "collides first and settles last" (line 271) - no law
  sought.
- f7. Line 355-356: "C_all ... tracks D to within 20% at every rung and to within 1 at four of the
  five: 1, 0, 5, 12, 14 against D = 1, 2, 5, 10, 15" (repeated at line 547 as "to within one unit at
  four of five rungs"). Left as written.
- f8. Line 441: "b >= K - 3 from K = 6 on", beside the list "K=11:8 K=12:8" (line 438). Left as
  written.
- f9. Pair counts differ by statement: "g < h <= 97 (253 pairs)" (line 171), growth law "228 pairs"
  (lines 213, 566), floor bound "66 pairs" (line 569); R4 uses "g < h <= 61 (120 pairs)" and 6 twin
  pairs against 7 in R3.
- f10. Line 449-450: "blocks whose period exceeds 9,000,000 are not evaluated, which only weakens the
  bound".

### g. CONSTRUCTION ARGUMENTS

- g1. Two gears are one rigid object (lines 498-503): "By CRT their phase pair is a diagonal translate,
  so a pair of gears has exactly one configuration up to sliding the window ... a fixed periodic
  pattern of period gh with 2g + 2h - 4 marks. Four residues mod gh carry both gears' teeth - the
  four-point shape {0, S_g, S_h, S_g + S_h} - and they are the entire source of collision."
- g2. The growth law (lines 207-211): "adding one full period to the window adds exactly |U| = 2g + 2h
  - 4 to every window count, so the maximum rises by exactly that; and 2h + 2g - (2g + 2h - 4) = 4."
  Complete.
- g3. The shared-arc law (lines 242-246): "a run of a + 1 columns has room for exactly one arc of
  length a, at its two ends. A gear of short arc a strikes two columns of that run only as {t, t + a},
  the two ends. So if both gears are maximal they strike the same two columns ... Either way the
  deficit is at least 1." Complete.
- g4. Twin gears share the arc (lines 58-60, 248-249): "3 a_g = g + 1 and 3 a_{g+2} = (g+2) - 1 give
  a_g = a_{g+2} = (g+1)/3"; hence "every twin pair collides at L = (g + 4)/3". Complete.
- g5. The arc floor (lines 507-508): "below the larger short arc neither gear can be forced onto the
  other, so the deficit is 0". One line; see c1, f4.
- g6. The real arcs (lines 275-277, 286-289): "a random separation may have arc 1 (two adjacent teeth),
  which the real separation never has (a_g is even, file 20 Lemma 1)"; "the real arcs are (g -+ 1)/3,
  equal on a twin pair and never equal otherwise".
- g7. The block bound (lines 386-392): "Partition the gear set S into blocks; the union of all strikes
  is inside the union of the blocks' unions". Stopped at lines 440-445: "The order of interaction
  needed grows with K ... no interaction law of bounded order can prove the adversarial lemma for all
  K".
- g8. Why the all-pairs form fails (lines 110-112, 485-488): "Bonferroni runs the other way"; "from M =
  {5,7,11,13} on it subtracts more than a gear brings, so it would 'prove' statements that are false."
- g9. The induction increment (lines 488-492): "Under the block form each gear sits in one block and
  collides with at most b - 1 old gears, and the increment stays positive". Stopped at lines 490-492:
  "The induction step an interaction law would need therefore does not exist at any fixed order: what
  a new gear costs the adversary is not a bounded number of pairwise collisions but a share of every
  higher-order overlap."
- g10. The mechanism of the negative result (lines 512-520): "capacity grows like sum 2/g ~ 2 log log,
  the truncated tail like sum_{pairs} 4/(gh) ~ 2 (sum 2/g)^2 only when all pairs are allowed, and a
  partition allows only K/b of them. The adversary is not beaten by any bounded slice of the
  interactions."
- g11. The candidate (lines 596-601): each pair "is in permanent collision above an exactly computed L1
  <= gh"; "some Omega(K) disjoint pairs ... past their permanent onset would give a deficit growing
  with K". Stopped at line 601: "Not yet shown."
- g12. The record's overlaps (lines 368-370): "The record's actual pairwise overlaps sum to 1, 1, 7, 12,
  16 against O = 1, 1, 5, 9, 13; the difference is the columns three or more gears strike."

---

## 7. research/proof/compatibility_chain.md (lines 1-483, whole file)

Header (lines 1-14): "Branch 2f.i - separation compatibility as the chain statement's ingredient";
parent "node 2f of research/proof/theory_tree.md (the adjacent-teeth sub-family), REFUTED by prover
C's 23 -> 29 sweep"; scripts research/anchor235/r46/cp_*.py. Section 0 (lines 18-146) is headed
"Pre-registered (written before any computation of this branch)" and carries the filled scorecard.
Verdict (lines 420-421, 446): "Compatibility is not the chain statement's missing ingredient, and it
is not even correlated with the statement in the right direction."; "2f.i is DEAD."

### a. OBJECTS

- a1. The tooth-counterfactual family (lines 34-36): "machine M = {5..p}, gears q, teeth at +-v_q with
  v_q in 1..(q-1)/2; incoming gear q' with tooth v', letters a = min(2v', q' - 2v'), b = q' - a. The
  real machine is v_q = round(q/6)."
- a2. Separation s_q and its gauge (lines 38-43): "Gear q's two struck classes are +-v_q, so their
  difference is +-2 v_q. Write s_q = 2 v_q (mod q). The sign is a gauge: which of the two teeth is
  called 'first' is the mirror"; "the real machine has 3 s_q = +-1 (mod q) at every gear".
- a3. Admissible rational (lines 45-48): "a pair of integers (r, c) with 1 <= r, c <= B, gcd(r, c) =
  1, and both r and c coprime to every gear of the machine".
- a4. (r,c)-coherent gear (lines 48-50): "Gear q is (r,c)-coherent iff r s_q = c or r s_q = -c (mod
  q)."
- a5. Compatible pair (lines 52-54): "A pair of gears (g, h) is compatible at (r,c) iff both are
  (r,c)-coherent, which is exactly the record's identity at that pair: r (S_g + S_h) = c (mod gh) with
  S_g = CRT(s_g, 0), S_h = CRT(0, s_h), up to the per-gear gauge."
- a6. Core size k and incompatibility count I (lines 56-63): "k(member) = max over admissible (r,c) of
  #{q in G : q is (r,c)-coherent}"; "I(member) = C(n,2) - C(k,2) = the number of gear pairs not
  compatible under the best single rational"; "the incompatible pairs are the pairs with at least one
  gear outside a maximum core. I = 0 iff every gear takes the same rational separation."
- a7. The bound B (lines 63-65): "B = 30 is the branch's default (it covers every coherent family of
  W3, whose rationals are c/r with r <= 13); B = 200 is run as a robustness row."
- a8. Coherent members and the two coherent sub-families (lines 78-80, 162-163): "every coherent family
  member built from an admissible rational"; "the coherent sub-family at 23 -> 29, incoming tooth
  pinned | 71 members"; "the fully coherent sub-family at 23 -> 29 (incoming gear coherent too) | 47
  members".
- a9. The one-off sub-family (lines 72-73, 105-107, 164): "the 'one gear off the rational' sub-family,
  with that gear free"; "'compatible in all but one gear' at 23 -> 29, pinned incoming tooth,
  exhaustive (every admissible rational x every gear x every value of that gear's tooth)"; "2,627
  members".
- a10. The matched control (lines 107-108, 165): "a size-matched random pinned control run in the same
  script so the base rate is measured, not assumed"; "2,627 members, fixed seed 46 (the only sampled
  row)".
- a11. Budget violators and the budget inequality as used here (lines 170-171, 206): "the budget
  inequality being max(F_2, max_J Q*_J) = F(M + q') <= F(M) + q' by the attainment identity"; "Budget
  violators = chain violators (max_J Q*_J > F + q') plus pair violators (F_2 > F + q')."
- a12. The pair diagonal D_gh and delta_gh (lines 114-116): "D_{gh} = CRT(s_g, s_h) (mod gh) (the
  diagonal of the four struck residues {0, S_g, S_h, S_g + S_h}) and delta_{gh} = min(D, gh - D)".
- a13. The two diagonals d+ and d- (lines 332-334): "Two gears strike four residues mod gh, a translate
  of {0, S_g, S_h, S_g + S_h}; that rectangle has TWO diagonals, d+ = CRT(s_g, s_h) and d- = CRT(s_g,
  -s_h), and coherence fixes only d+ = c r^{-1} (mod gh)."
- a14. The diagonal ratio rho (lines 346-347): "rho = min_pairs min(d+, gh - d+)/gh orders the members
  (real machine rho = 0.3273; 8/1 has rho = 0.0324)".
- a15. The resonance count (lines 355-356): "res = #{old gears q : a = +-2 v_q (mod q)}".
- a16. Tooth distance (lines 368-370): "sep_q / q = min(s_q, q - s_q)/q, which the real machine holds
  at 0.2857-0.4783 (minimum 2/7 at gear 7)".
- a17. rmax and rmin (lines 389-392): "rmax = min_pairs max(d+, d-)/gh (the gauge-free form of N-S3;
  real machine 0.3273)"; "rmin = min_pairs min(d+, d-)/gh".
- a18. The 2f refuting member and its moved gears (lines 87-89, 216-219): "teeth (1, 1, 4, 2, 7, 1, 5),
  v' = 5, separations (2, 2, 8, 4, 14, 2, 10) against the real (2, 2, 4, 4, 6, 6, 8)"; "The moved gears
  are exactly 11, 17, 19, 23".

### b. EXACT LAWS (with stated status)

- b1. The record cited on entry (lines 7-9, 22-24): "the real machine's separations are compatible
  under CRT, r (S_g + S_h) = c (mod gh), 32,490 pair-checks with 0 exceptions"; "compatibility does not
  drive F (branch 6) and does not drive K (W3)". Status as cited from W3 of the_wall.md and
  separation_drives_K.md N-S2/N-S3.
- b2. PK1, the gate (lines 139, 179-193, 402-405): "I = 0 on the real machine at every level, with and
  without the incoming gear, always at the same rational (r, c) = (3, 1)"; "CONFIRMED: k = n at all
  twelve rows"; "the CRT form r(S_g+S_h) = c mod gh checked directly at the 36 pairs of m29+31, 0
  failures; 71 / 47 coherent members at m19 / m23, 0 with I > 0". Section 6 status: "This is 6 u_q = q
  -+ 1 restated at the composite modulus - W3's N-S2, kernel-backed; noted, not new."
- b3. N-S3 (lines 116-118, 191-193): cited: "for compatible separations at the rational c/r, delta =
  min(c, r-c)/r * gh up to O(1), so for the machine delta >= gh/3 at every pair, 0 exceptions in
  4,095"; here "min(D, gh - D) >= gh/3 at each" of the 36 pairs of m29 + 31, "0 failures".
- b4. The machine eats its own denominators (lines 195-200, 406-409): "The admissible rationals of
  {5..q} are exactly those whose numerator and denominator are 3-smooth or have all prime factors
  above q; the count at B = 30 is 203, 155, 125, 97, 71, 47 at m11 .. m29+31. 1/3 survives at every
  level only because 3 is in the anchor. Exact, 0 exceptions, and new."
- b5. Distinct rationals, distinct members (lines 200-202, 410-411): "Distinct admissible rationals give
  distinct coherent members up to B = 30: 25/25, 97/97, 71/71, 47/47 at m17, m19, m23. First collisions
  at B = 60 (463 of 469)." Measured.
- b6. PK2, every recorded violator (lines 140, 208-214): budget violators by level, exhaustive on the
  recorded rows: m11 + 13 "180 | 1 (1 / 0) | k = 4 of 4 | 1"; m13 + 17 "1,440 | 1 (1 / 0) | k = 4 of 5
  | 0"; m17 + 19 "12,960 | 36 (36 / 0) | k = 4 x27, 5 x7, 6 x2 | 2"; m19 + 23 "142,560 | 203 (193 / 11,
  one member both) | k = 3 x5, 4 x153, 5 x43, 6 x2 | 0"; m23 + 29 (T)+(L) "22,400 | 4 (3 / 1) | k = 4
  x4 of 8 | 0". Verdict: "REFUTED on the first clause"; "CONFIRMED on the second".
- b7. The three compatible violators (lines 228-236): "Three recorded budget violators have I = 0 ...
  All three re-verified by a direct sieve of the full M + q' period": m11 + 13, rational 29/18, teeth
  (1,1,5), v' = 1, budget 24, direct F(M+q') 25, excess +1; m17 + 19, rational 8/1, teeth (1,3,4,4,4),
  v' = 4, separations 2, 6, 8, 8, 8, budget 38, direct 40, excess +2; m17 + 19, rational 6/1, teeth
  (2,3,3,3,3), v' = 3, separations 4, 6, 6, 6, 6, budget 37, direct 38, excess +1.
- b8. The real m17 control (lines 241-242): "F = 18, max_J Q*_J = 25, budget 37, direct F(M+19) = 25."
- b9. PK3, rate by core size (lines 141, 249-263): exhaustive, B = 30: m17 "572 / 0 / 0.000%", "9,888 /
  27 / 0.273%", "2,403 / 7 / 0.291%", "97 / 2 / 2.062%" at k = 3..6; m19 "4,666 / 5 / 0.107%", "99,381
  / 144 / 0.145%", "35,815 / 42 / 0.117%", "2,627 / 2 / 0.076%", "71 / 0 / 0.000%" at k = 3..7.
  Verdict: "REFUTED, and in the opposite direction at m17".
- b10. Bound robustness (lines 267-280): rationals / coherent members / violators at B = 10, 30, 60,
  120, 240: m17 "25 / 25 / 2 (8.0%)", "97 / 97 / 2 (2.06%)", "469 / 463 / 3 (0.65%)", "2,347 / 2,237 /
  8 (0.36%)", "10,271 / 7,491 / 24 (0.32%)"; m19 "25 / 25 / 0", "71 / 71 / 0", "395 / 395 / 2 (0.51%)",
  "2,049 / 2,045 / 5 (0.24%)", "9,263 / 9,069 / 11 (0.12%)"; family rates 0.278% and 0.135%.
  Exhaustive at each bound.
- b11. PK4, the coherent sub-families at 23 -> 29 (lines 142, 289-295, 412-413): "71 | 0" and "47 | 0";
  "Every coherent member at 23 -> 29 satisfies the budget inequality: 0 of 118 (71 pinned + 47 fully
  coherent). True, and by the measured base rate not evidence of anything." Verdict: "CONFIRMED and
  uninformative as pre-registered".
- b12. PK5, the one-off sub-family (lines 143, 301-309): "coherent in all but one gear, v' pinned |
  2,627 | 1 (chain) | 0.038%"; "random pinned control, seed 46 | 2,627 | 0 | 0.000%". The violator:
  "teeth (2, 2, 1, 2, 8, 7, 5), v' = 5, a = 10 ... the odd gear is 19, moved from v = 3 to v = 7. F =
  34, F_2 = 45, budget 63, Q*_4 = 65 ... k = 6 of 8, I = 13." Verdict: "CONFIRMED".
- b13. The 2f refuting member in the branch's terms (lines 216-221, 414-416): "best rational 1/3 with
  coherent core {5, 7, 13, 29}, k = 4 of 8, I = 22 of 28 pairs ... every incompatible pair contains one
  of them"; "0 exceptions. The same holds at all four m23 (T)+(L) budget violators."
- b14. The 2f member's violating run (lines 319-323): "openings of M at 8,676,260 + offsets (0, 18, 28,
  47, 62), gaps (18, 10, 19, 15), span 62 against budget 61 ... the word is the literal (a, b) = (10,
  19) and the kills alternate teeth exactly as T3 requires. The flanks are 18 and 15."
- b15. PK6, double-strikes in the stretch (lines 144, 325-330): "7 of the 21 pairs realise a
  double-strike at a distance below gh/3 - (5,7) at 2, 5, 7; (5,11) at 3, 8; (5,13) at 13, 17; (5,19)
  at 17; (7,11) at 14; (7,13) at 26, 30; (13,17) at 17"; the real m23 run "(10) + [10] + (23)" has
  "(5,7) double-struck at distances 2, 5, 7, 12, (5,11) at 15, 18, (5,13) at 13, (5,17) at 23 - five
  pairs below gh/3". Verdict: "REFUTED".
- b16. The two diagonals (lines 332-338): "coherence fixes only d+ = c r^{-1} (mod gh). For the machine
  d+ = 3^{-1} = (gh +- 1)/3, never short - that is N-S3 - but d- satisfies 3 d- = CRT(1, -1) and is an
  arbitrary residue: at (5, 7) the real machine's d- is 12 and the folded distances inside its pattern
  are 2, 5, 7, 12." Stated status: "The reason is exact".
- b17. Rate by rho bin (lines 346-350): "at m17, B = 240, the rate by rho bin is 0.279% on [0, 0.05),
  0.562% on [0.05, 0.10), 0.901% on [0.10, 0.15), then 0 over the 31 members above 0.15". Measured.
- b18. Resonance (lines 356-361): m17 "the cell res = 5 (every old gear resonant) has 7 members and 2
  violators, 28.6% against the family's 0.278% - a factor 103"; m19 "res = 5 201 members 0, res = 6 7
  members 0, res = 4 2,289 members 1 (0.044%), while res = 2 carries the highest rate (0.202%)".
  Stated status: "not a law".
- b19. PK7, tooth distance (lines 145, 372-385): m19 chain violators by min_q sep_q/q: "[0.00, 0.05)
  12,960 | 9 | 0.069%", "[0.05, 0.15) 102,720 | 158 | 0.154%", "[0.15, 0.25) 24,720 | 18 | 0.073%",
  "[0.25, 0.30) 1,800 | 8 | 0.444%", "[0.30, 0.45) 360 | 0 | 0.000%"; tail gears q >= 17 "rates 0.13,
  0.17, 0.16, 0.09, 0.20, 0.07, 0.04, 0.12, 0.10% across the nine bins". Verdict: "CONFIRMED".
- b20. rmax and rmin (lines 389-392): rmax "has no violator above 0.2471 at m19 and none above 0.2605 at
  m17 - but only 598 and 302 members sit above 0.25, expected violators 0.8 and 0.8"; rmin "puts the
  real machine at 0.0186, INSIDE the violators' range [0, 0.042]". Measured, exhaustive on m17 and m19.
- b21. The m23 (T)+(L) sweep (lines 158, 214, 223-224): "22,400 rows"; "also carries a PAIR violator
  that prover C's log did not print (F_2 > F + 29 at teeth (1,2,3,3,1,3,9)), so that sub-family has 4
  budget violators, not 2."
- b22. PK8 (lines 146, 400-416): "five, listed in section 6" - b2, b4, b5, b11 and b13 above.

### c. UNEXPLAINED REGULARITIES

- c1. The shape of the compatible violators (lines 244-245, 354-355): "in all three the incoming letter
  a EQUALS the common separation (a = 8 = s_q; a = 6 = s_q; a = 2 = s_5 = s_7 = s_13)". One clause is
  given ("a step of a carries one tooth of every gear onto its other tooth simultaneously"); how that
  produces the violation is not given; "it is recorded as the shape, not as a rule" (line 361).
- c2. The fully coherent cell at m17 against m19 (lines 256-257, 260, 271-272, 425-427): m17 "97 / 2 /
  2.062%", "7.4 times the family rate", at B = 10 "25 / 25 / 2 (8.0%)"; m19 "71 / 0", "25 / 25 / 0";
  "coherence is a liability there, not a protection. At m19 it is neutral". No mechanism for the
  difference between the two levels.
- c3. The zero-violator top bins (lines 257, 349-350, 378, 389-391): k = 7 at m19 "71 / 0"; rho "0 over
  the 31 members above 0.15"; tooth distance "[0.30, 0.45) 360 | 0"; rmax "no violator above 0.2471 at
  m19 and none above 0.2605 at m17". The document's reading (lines 394-397): "the region of the family
  where no violator lives is the region where almost no members live ... an expected violator count
  below one." No mechanism; left undecided.
- c4. The coherent members at 23 -> 29 (lines 289-295, 412-413): "0 of 118 (71 pinned + 47 fully
  coherent). True, and by the measured base rate not evidence of anything."
- c5. Members with (T) in the 23 -> 29 sweeps (lines 289-292, 301-304): the columns "with (T)" = 6, 4,
  280, 394 and "violators with (T)" = 0, 0, 0, 0. Tabulated; not commented on.
- c6. The m23 (T)+(L) budget violators (lines 214, 415-416): all four have "k = 4 x4 of 8", and "Every
  incompatible pair ... contains a moved gear ... The same holds at all four m23 (T)+(L) budget
  violators." No mechanism.
- c7. The tooth-distance bin of the real machine (lines 377, 380): "[0.25, 0.30) 1,800 | 8 | 0.444%";
  "The bin containing the real machine's own value carries the HIGHEST rate". No mechanism.
- c8. rmin (lines 391-392): the violators' range is "[0, 0.042]" and the real machine sits at "0.0186,
  INSIDE" it. No mechanism for the range.
- c9. The rates that rise (lines 349, 359-360): rho bins "0.279% ... 0.562% ... 0.901% ... rising where
  there is support"; at m19 "res = 2 carries the highest rate (0.202%)". No mechanism.

### d. OWNER'S WORDS

No words are attributed to the human in this document. Quoted or reported instructions whose author
is not stated, with what happened:

- d1. Lines 5-6, from dead_branches_reopened.md entry 2f (italic in the source): "what does the
  refuting member have that the real machine lacks?" Followed through: this branch. What happened
  (lines 431-434): "the 2f refutation IS an incompatible member and its incompatibility is exactly the
  gears it moved"; and (line 420) "Compatibility is not the chain statement's missing ingredient".
- d2. Lines 28-29, face C (quoted): "the specific teeth as arithmetic, not as a symmetry". What happened
  (lines 451-453): "Face C's opening ... is narrowed by one more candidate: the arithmetic is not the
  compatibility of the separations."
- d3. Lines 9-10, the unstick file (reported, not quoted): "thin place 4 of the unstick file names the
  untried test: compatibility as the ingredient of the CHAIN statement, not of K". Followed through:
  the test was run (sections 2-5); outcome "2f.i is DEAD" (line 446).
- d4. "The brief" (author not stated; not quoted): "The families for r = 5, 7, 11 named in the brief do
  not exist at this machine" (lines 296-297); "is the brief's alternative property" (line 368); "the
  smallest lemma about compatible pairs that the brief asked for does not exist" (lines 439-440); "The
  alternative the brief named, the tail gears' tooth distance, is refuted with a verified
  counterexample" (lines 442-444).

### e. CLOSINGS

- e1. The parent, node 2f (lines 3-4), cited: "REFUTED by prover C's 23 -> 29 sweep". Class (i) as
  cited: the member "(1, 1, 4, 2, 7, 1, 5), v' = 5" (line 216), "span 62 against budget 61" (line
  320).
- e2. Earlier closings cited on entry (lines 23-24): "compatibility does not drive F (branch 6) and
  does not drive K (W3)". Cited from other documents; no instance is quoted in this one.
- e3. "Compatibility as the ingredient." (lines 140, 228-240, 420-425, 457-459). Class (i): "m17
  (1,3,4,4,4), v' = 4, rational 8/1, F(M+19) = 40 > 38; m17 (2,3,3,3,3), v' = 3, rational 6/1, 38 > 37;
  m11 (1,1,5), v' = 1, rational 29/18, 25 > 24. All I = 0, all direct-sieve verified."
- e4. PK3, the graded form (lines 141, 260). Class (i): "0.000 / 0.273 / 0.291 / 2.062% at k = 3..6 at
  m17"; "Monotone decrease is refuted at both levels."
- e5. "Compatibility in all but one pair-group." (lines 306-313, 460-461). Class (i): "23 -> 29 teeth
  (2,2,1,2,8,7,5), v' = 5, odd gear 19, Q*_4 = 65 > 63". The document adds (lines 310-313): "The
  pre-registered refutation condition for PK5 ... is not met in either direction, but the direction
  observed is the one that kills the hypothesis: compatibility of all but one gear buys nothing
  measurable."
- e6. "The coherent diagonal d+ as the forbidden configuration." / PK6 (lines 144, 328-330, 462-464).
  Class (i): "the real machine's own m23 record run, double-struck at distances 2, 5, 7 at the pair
  (5,7) - the same configuration the violating stretch uses, supplied by d-."
- e7. A lemma about compatible pairs (lines 338-341, 438-440): "So the mechanism the branch was looking
  for does not exist: there is no pair configuration inside a violating stretch that compatible
  separations forbid, and therefore no lemma about compatible pairs that could bound the flanks." Class
  (ii) as stated: from the two-diagonals reason of the same section ("The reason is exact", line 332),
  with the instance of e6.
- e8. "The tail gears' tooth distance." / PK7 (lines 380-383, 442-444, 465-466). Class (i): "m19
  (1,2,2,2,6,3), v' = 6, every sep_q/q >= 0.2941 > 0.2857, F(M+23) = 52 > 48."
- e9. "Resonance (a = +-2 v_q at every gear) as a rule." (lines 358-361, 467-469). Class (i):
  "Describes all three compatible violators and the m17 cell (2 of 7, 28.6%); refuted at m19, where the
  same cells hold 208 members and 0 violators."
- e10. rho as an ordering of the violation rate (lines 346-350). Class (i): "it does not order the
  violation rate: ... 0.279% on [0, 0.05), 0.562% on [0.05, 0.10), 0.901% on [0.10, 0.15), then 0 over
  the 31 members above 0.15 - rising where there is support, and zero only where the expected count is
  0.1."
- e11. rmin (lines 391-392). Class (i): "puts the real machine at 0.0186, INSIDE the violators' range
  [0, 0.042], so it separates in the wrong direction."
- e12. The zero cells (lines 261-263, 294-295, 389-391, 394-398): k = 7 at m19 "has 71 members and an
  expected violator count of 0.10, so its zero is not evidence of anything"; rmax "only 598 and 302
  members sit above 0.25, expected violators 0.8 and 0.8"; "The family experiment cannot decide these
  questions by frequency; only a construction can." None of (i)-(iv): no refuting instance; the reason
  given is the expected violator count below one.
- e13. The coherent families r = 5, 7, 11 as full-machine families (lines 71-73, 296-297): "do NOT exist
  as full-machine families here - their denominator is one of the machine's own gears". Class (ii), by
  the structural note of lines 68-70; they are swept instead inside the one-off sub-family.
- e14. The branch (lines 446, 451-453): "2f.i is DEAD ... Face C's opening - 'the specific teeth as
  arithmetic, not as a symmetry' - is narrowed by one more candidate: the arithmetic is not the
  compatibility of the separations." Rests on e3, e5, e6, e7, e8.

### f. LOOSE ENDS

- f1. Lines 397-398: "The family experiment cannot decide these questions by frequency; only a
  construction can." No construction is attempted in this document.
- f2. The anti-diagonal (lines 337-338): "The short overlaps a violating chain uses live on the
  anti-diagonal, which no compatibility statement constrains." Nothing further is asked of d- except
  the two statistics rmax and rmin of 5.2.
- f3. The resonance shape (lines 356-361): the m17 cell "2 violators, 28.6% ... a factor 103";
  "recorded as the shape, not as a rule." Not followed.
- f4. The surviving fact (lines 446-449): "the anchor is what makes a coherent separation available at
  all - the machine's gears exclude themselves as denominators, so 1/3 is available only because 3 is
  anchor and not gear". Kept ("worth keeping", line 431, is said of the two positive halves); no use is
  made of it here.
- f5. Face C (lines 451-453): narrowed "by one more candidate"; what the arithmetic is, is not said.
- f6. The undecided zero cells (lines 257, 261-263, 349-350, 378, 389-391, 412-413): k = 7 at m19 (71
  members), "(k = 7, (T)) has 6 members and (k = 6, (T)) has 280", rho above 0.15 (31 members), tooth
  distance [0.30, 0.45) (360 members), rmax above 0.25 (598 and 302 members), the 118 coherent members
  at 23 -> 29 - each a zero with expected count below one, none decided either way.
- f7. Coherent violators at the wider bounds (lines 273-275): m19 "395 / 395 / 2", "2,049 / 2,045 / 5",
  "9,263 / 9,069 / 11"; m17 "469 / 463 / 3", "2,347 / 2,237 / 8", "10,271 / 7,491 / 24". Counted; not
  listed or described (section 2.3 describes three members, all found at B = 30).
- f8. The mechanism run (line 166) lists "2f refuting member, both m17 compatible violators, 2 real
  controls"; section 4.1 reports pair-by-pair overlaps for the 2f member and the real m23 run only
  (lines 325-330), and for 8/1 only "d+ = 8 at EVERY pair" (line 343).
- f9. The 1/2 coherent member (lines 345-346): "whose d+ = (gh+1)/2 is LONGER than the machine's, does
  not" violate. One member; level not stated; not followed.
- f10. The m23 (T)+(L) sweep's pair violator "that prover C's log did not print" (lines 223-224): "so
  that sub-family has 4 budget violators, not 2." Recorded here only. (Within this lane,
  chain_from_teeth.md section 2.6, where that sweep was to be filled in, is unfilled - section 4, f1
  above.)
- f11. The robustness bound: pre-registered "B = 200 is run as a robustness row" (lines 64-65); run at
  "B = 10, 30, 60, 120, 240" (lines 161, 269-275). Left as written.
- f12. PK2's scored clause: pre-registered "{5, 7, 13}, so k = 3, I = 18 of 21 pairs" (lines 87-88);
  result "core {5, 7, 13, 29}, k = 4 of 8, I = 22 of 28 pairs" (line 218), scored "CONFIRMED on the
  second" (line 140). Left as written.
- f13. PK5's second clause, "its rate statistically indistinguishable from the control's" (lines
  109-110), is scored "CONFIRMED" (line 143) on 1 against 0 in 2,627 each; lines 310-312 say the
  refutation condition "is not met in either direction".
- f14. Lines 329-330 name four pairs of the real m23 run - (5,7), (5,11), (5,13), (5,17) - and close
  "five pairs below gh/3"; the scorecard has "5 of 21 at m23" (line 144). Left as written.
- f15. "k = n at all twelve rows" (line 139) and "12 rows, 0 exceptions" (line 403); the table of 2.1
  has six rows (lines 184-189). Left as written.
- f16. Line 201 gives four figures "(25/25, 97/97, 71/71, 47/47)" and line 411 assigns them to "m17,
  m19, m23"; line 198 labels the count sequence "at m11, m11+13, m13+17, m17+19, m19+23, m23+29", line
  408 "at m11 .. m29+31", and the table (lines 188-189) has 47 at both m23 + q' and m29 + q'. Left as
  written.

### g. CONSTRUCTION ARGUMENTS

- g1. The separation is one rational (lines 38-43): "Gear q's two struck classes are +-v_q, so their
  difference is +-2 v_q ... the real machine has 3 s_q = +-1 (mod q) at every gear (6 u_q = q -+ 1),
  i.e. s_q is the same rational one third at every gear once the gauge is fixed." Complete as stated.
- g2. The machine eats its own denominators (lines 47-48, 68-74, 195-200): "r must be invertible mod
  gh, as the record's identity requires; c = 0 mod q would put the two teeth on top of each other";
  "r and c must be coprime to every gear, so the rationals available to a machine {5..q} are exactly
  those whose numerator and denominator are 3-smooth or have all prime factors above q: the machine
  eats its own denominators as it grows ... The machine's own rational 1/3 survives every level because
  3 belongs to the ANCHOR, not to the gears - the only reason a coherent separation exists at all."
  Complete as stated ("Exact, 0 exceptions, and new", line 409).
- g3. What compatible separations forbid (lines 116-123): "for compatible separations at the rational
  c/r, delta = min(c, r-c)/r * gh up to O(1), so for the machine delta >= gh/3 at every pair"; hence
  the prediction of "a configuration no compatible member can have at that pair". Stopped at line 328:
  "But the real machine does the same inside its own maximal run".
- g4. The two diagonals (lines 332-341): "Two gears strike four residues mod gh, a translate of {0, S_g,
  S_h, S_g + S_h}; that rectangle has TWO diagonals ... and coherence fixes only d+ ... but d-
  satisfies 3 d- = CRT(1, -1) and is an arbitrary residue". Stopped at lines 338-341: "there is no pair
  configuration inside a violating stretch that compatible separations forbid, and therefore no lemma
  about compatible pairs that could bound the flanks."
- g5. The integer rationals (lines 343-348): "the compatible violator 8/1 has d+ = 8 at EVERY pair (the
  coherent diagonal is the integer c itself when r = 1), the shortest possible - the opposite extreme
  from the machine's 1/3 - and it violates; the 1/2 coherent member, whose d+ = (gh+1)/2 is LONGER than
  the machine's, does not." Stopped at line 348: "but it does not order the violation rate".
- g6. Resonance (lines 354-355): "All three compatible violators have the incoming letter equal to the
  common separation, so a step of a carries one tooth of every gear onto its other tooth
  simultaneously." Stopped at lines 360-361: "So resonance describes the m17 counterexamples and is not
  a law; it is recorded as the shape, not as a rule."
- g7. The violating run (lines 321-323): "The two interior openings that q' kills sit at residues 0 and
  10 mod 29 with the middle opening at 10: the word is the literal (a, b) = (10, 19) and the kills
  alternate teeth exactly as T3 requires." Stated at the one instance; not taken further.
- g8. Why the family and not the counterexample (lines 431-434): "the 2f refutation IS an incompatible
  member and its incompatibility is exactly the gears it moved ... so at that member 'the real higher
  gears' teeth' and 'compatible separations' name the same set - which is why the test had to be run on
  the family and not on the counterexample."

LANE 06 COMPLETE
