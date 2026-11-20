# research/proof/base_and_step.md

## Objects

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
- a15. Chain pairs (lines 308, 492-493): "r, r'' = nextprime(r^2), nextprime(r''^2)" with
  "nextprime(r''^2)^2 <= 10^9".

## Laws, each with its status

- b1. S7, cited (lines 6, 14): "the twins of band k are the twin-gear pairs of machine k + 1";
  status as cited: "the band structure and S7 (stacked_squares.md, exact)".
- b2. P1, link counts (lines 150-153): "P1 CONFIRMED (3,401 bases g with g^2 <= 10^9; 1 empty link,
  the trivial [2, 4); Measured.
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
- b12. Agreement to 0.2 % and 0.4 %."
- b14. Q2 ties and characters (lines 437-443): "none of the 33 values is zero"; "all 33 of G's
  character sums are negative, at every section and every modulus."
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

## Regularities whose mechanism is open

- c1. No empty link / no empty section (lines 150-151, 477-478, 554): "0 empty links from g = 3 on"
  over 3,401 bases; mechanism: open.
- c2. The first rough pair above g^2 lies inside Z_g: "0 in-zone failures ... over 9,589 primes g <=
  10^5" (lines 158-160). T4 (lines 60-63) says no structural quantity of the lower machines bounds
  it; mechanism: open for the zero.
- c3. G's class census (line 425): "G at most 0.46 over all 11 sections" (largest deviation of a
  nonzero class mod 7, 11, 13 from the mean, in standard deviations). mechanism: open for G's
  figure (the mechanism given at lines 428-431 is for B).
- c4. Character sums (lines 441-443): "all 33 of G's character sums are negative, at every section
  and every modulus.
- c5. Stated as new: "it is exact on the STACK's slices ... with no visible contribution from
  the cut being a square" (lines 573-575).
- c6. The five chain pairs (lines 494-498): ratios "13.500, 7.143, 9.500, 12.852, 9.714", "residual
  Spearman correlation ... 0.90"; fits "log(previous record) = -1.040 + 1.923 log r, log(next
  record) = 1.347 + 1.893 log r". mechanism: open; set aside on sample size (see e12).
- c7. First twin above the cut at the 11 full sections: "the maximum is exactly the predicted 160, at
  base 7 section 2 (cut 2809, first twin 2969)" (lines 455-457). mechanism: open.
- c8. Base-chain first-twin distances "0, 0, 10, 0, 0, 1170, 478, 30004, 156214, 143958 for k =
  1..10", each "within 3 ln^2 g" (lines 153-156). mechanism: open.
- c9. Last twin "within 1,000 numbers of the end at every full section: the largest gap is 362"
  (lines 458-460). mechanism: open.

## Construction arguments

- g1. T3 (lines 49-56): "At height x on band k, a gear g of machine k has struck a g_k-rough number
  iff g g_k <= x, and has made a NEW strike (least prime factor g) iff g^2 <= x. So in the square zone
  ... machine k strikes the rough set exactly once, at g_k^2, and the twins of Z_k are exactly the
  pairs the lower machines leave open there".
- g2. T4 (lines 58-63): the first twin above g_k^2 "is the first pair open under machines 1..k-1
  above g_k^2, whenever that pair lies in Z_k; its distance from g_k^2 is a property of the lower
  machines' residue pattern at the square, not of machine k."
- g3. O2 as read (lines 127-130): "at the band's start only machine k's smallest gears have acted, so
  the open slots near g_k^2 are the lower machines' rough pairs thinned only by gears up to x / g_k".
- g4. T5 (lines 214-231): the recursion gives the coprime set, hence (M) and (I); "Every
  forbidden-configuration law of the manifold ... is inherited by every SUBSET of the coprime set, so
  the counter-machines (b) and (c) satisfy all of them".
- g5. T6 (lines 233-251): "on section k + 1 a slot is open under machines 1..k iff it is a twin prime
  pair ... If h_2 of the primes below the cut is shorter than the section, the step at that link is
  PROVED by the covering record alone".
- g6. The (M) excess of B (lines 384-387): "the section's top is p_k^2 and the pair (p_k^2 - 2, p_k^2)
  survives the LOWER gears (the only divisor of p_k^2 is p_k, which is not one of them), so when
  p_k^2 - 2 is prime the member p_k^2 - 2 is flagged as a twin member although its partner lies
  outside the section." Complete as stated (three sections, line 387).
- g7. The reflection ceiling (lines 409-411): "M is a multiple of 30, so the image M - 2 - n is
  coprime to 30 for only 3 of the 8 classes mod 30 (n = 11, 17, 29): the ceiling on ordered hits is
  3/8 of the naive chance."
- g8. The census of B (lines 428-431): "B removes the twin members, and a twin's lower member is
  barred from two residues mod every gear g (class 0 and class -2), so the removed set is class-biased
  and its removal prints that bias onto B."
- g9. The recursion and the record (lines 532-535): "the recursion gives the record no bound. Q2 is
  the evidence - what the recursion supplies is (M) and (I), two set-theoretic properties, and neither
  is an inequality on a run length; nothing in the scan or the properties table produced one."
  Restated and
- g10. The margin and the prime gap (lines 529-532): "the section's slot count is (q'^2 - q^2)/10 and
  is therefore set by the prime gap q' - q, which fluctuates - the margin's minimum sits where the gap
  is 2 (q = 29, section 12 slots) and its maximum where the gap is 72 (q = 31,397 ...)".

## The owner's words

- d2. Heading "The chain, in the owner's words" (line 27) over the link definition of lines 29-33
  (link k, the base machine {2, 3, 5, 7}, the step).

## Open leads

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
- f11. Base 11 and base 13 first links (lines 316-318): "no exact h_2 is on record, the proved bound
  is far above the section, and the measured growth (about 2.5 z ln^2 z: 6,300 and 11,000) sits below
  the section." Not picked up.
