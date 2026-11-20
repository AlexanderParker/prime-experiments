# Lane 11 reader report (review 2026-11-14)

Reader: lane 11, fresh context. Reports what is written; no evaluation, no outside knowledge.

## Files and line ranges read

| # | file | range listed | read |
|---|---|---|---|
| 1 | research/proof/leftover_depth.md | 1-853 (whole file) | lines 1-853, every line (first reader) |
| 2 | research/proof/length_face.md | 1-577 (whole file) | lines 1-577, every line (first reader) |
| 3 | research/proof/lengthen_never_precede.md | 1-595 (whole file) | lines 1-595, every line (first reader) |
| 4 | research/proof/literature_increment.md | 1-367 (whole file) | lines 1-367, every line (first reader) |
| 5 | research/proof/location_rules.md | 1-62 (whole file) | lines 1-62, every line (first reader) |
| 6 | research/proof/locator.md | 1-356 (whole file) | lines 1-356, every line (first reader) |
| 7 | research/proof/loop_algorithms.md | 1-892 only (file has 4043 lines; rest is another lane's) | lines 1-892, every line (resumed reader) |

Coverage statement. Every line in the lane 11 list is covered by this file; nothing in the list was left
unread. The file was written by two readers of the same lane:

- Sections 1 to 6 were written by the first reader, who was cut off by an outage after finishing section 6.
  Each of those sections is headed by the whole listed range of its document and carries all seven
  lettered subsections. The resumed reader read that partial file in full, took its coverage from those
  section headings, and did not re-read or rewrite those six documents.
- Section 7 (loop_algorithms.md, lines 1-892) was read by the resumed reader with the Read tool, in order,
  in the chunks 1-150, 149-298, 298-447, 447-596, 593-742, 742-892, and written from that reading.

Not read, as instructed: loop_algorithms.md lines 893-4043 (another lane's); research/proof/fresh_eyes_2026-11-14.md;
node R5.f.xxxv.c.xl and the 2026-11-14 log line of research/proof/theory_tree.md; anything under
research/stack/r9/; every file outside the list (no other documents, no other lane files, no scripts, no
data). No web search and no outside literature.

Item numbering: each item carries a letter-number id local to its document (a1, b1, ...). "L" followed by a
number is the source line in the document named in the section heading.

---

# 1. research/proof/leftover_depth.md (lines 1-853, whole file)

Header of the document: "The leftover at depth u (branch R4.d.i.c)", "Prover, round 6 of the stack line,
2026-09-10" (L1-3).

## a. OBJECTS

- a1. SLOT: "(n, n + 2) with n = 5 mod 6" (L14).
- a2. STRETCH: "a STRETCH of L' slots is L' consecutive slots" (L14-15).
- a3. Section: "[c, c') with c' the square of the first prime p_k at or above c" (L15-16).
- a4. CORE: "For a stretch length L' the CORE is the primes in [5, t'] with t' = 6L' + 1" (L16).
- a5. CORE-FREE member: "if no core prime divides it (equivalently the member is t'-rough)" (L16-17).
- a6. CORE-OPEN slot and K: "a slot is CORE-OPEN if both its members are core-free; K is the number of
  core-open slots of a stretch" (L17-18).
- a7. DEPTH: "The DEPTH of a number n for the core t' is u = ln n / ln t'" (L18-19); depth of a slot
  "taken at the lower member; bins are 0.1 wide in u" (L112).
- a8. Omega(m): "the number of prime factors of m with multiplicity" (L19-20).
- a9. TWIN-FREE stretch: "if none of its slots is a twin" (L20).
- a10. RUN and START: "A RUN is a maximal block of consecutive twin-free starts, i.e. one twin gap of at
  least L' slots; a START is one position of the sliding stretch (N16: the start count is not the event
  count)" (L20-22).
- a11. The Omega-census of core-free members at depth u (L5, L37, L240): census of core-free members by
  Omega (not by primality) as a function of depth.
- a12. PP share among core-open slots, per depth bin and stretch length (L158; table L162-178).
- a13. Prime share among core-free members (L184; table L186-202).
- a14. The independent-slot model: "Each core-open slot is a twin independently with probability p, every
  other slot never; p is estimated from the data as the PP share among the core-open slots of the slot's
  own depth bin." Predicted twin-free stretches at x = "the product of (1 - p) over the core-open slots of
  the stretch"; predicted RUNS = "that product times the probability that the slot just before the stretch
  is a twin, summed over x"; also simulated, 20 draws, to get "the model's own sd" (L121-129).
- a15. "min K on tf": "the smallest core leftover over the twin-free stretches starting in the bin"
  (L253-254).
- a16. The fuel: the largest prime factor of "the composite core-free members that sit in core-open slots
  inside a twin gap of at least L' slots - the members that actually finish a twin-free stretch" (L711-713).
- a17. The diagnostic grid L' = 18, 20, 25 (t' = 109, 121, 151), run "for the Omega = 4 clause of P2
  alone" (L147-149).
- a18. The fixed-core sweep: "Fixing the core at t' = 2401 and sweeping the stretch length G with that one
  model" and the bands of twin-gap lengths as "differences within one model" (L614-617, L633).
- a19. The model-free 50-slot band histogram of twin-gap lengths with a geometric-tail prediction "from
  the geometric decay of the bands [200, 250) ... [350, 400) alone" (L676-680).
- a20. The two measured sections: base 3 section 4 = [16129, 260,467,321), 43,408,531 slots, record 579
  slots, p_k = 16,139; base 7 section 3 = [2809, 7,946,761), 1,323,991 slots, record 254 slots, first gear
  2,819 (L92-94, L105-108).

## b. EXACT LAWS

- b1. S17 (THE OMEGA THRESHOLDS), status "proved; the two-prime lemma extended to every j" (L467). "Let
  q = nextprime(t'). The smallest t'-rough number with Omega >= j is exactly q^j, and q^j itself is
  t'-rough with Omega = j." Proof L473-474. Kernel names cited for the j = 2 and j = 3 cases:
  CoreLeftover.prime_of_rough_lt_sq / twin_of_rough (L470), primeOrSemiprime_of_rough_lt_cube (L471).
  General j is not stated as in the kernel: "kernel-ready" (L814) and "For the Formalist" (L850-852).
  Verified "exactly, 0 exceptions" (L476): "11 of 11 for Omega = 2, 5 of 5 for Omega = 3, 2 of 2 for
  Omega = 4, and 0 core-free members with Omega >= j anywhere below q^j" (L496-497).
- b2. S20 (THE FUEL IDENTITY IS THE STATEMENT THAT THE DEPTH IS BELOW 3), status "proved, threshold
  verified in both directions" (L737-738). If Omega(m) = 2 then P2 > m / p_k always; if Omega(m) >= 3
  then it "fails for every such m as soon as q^2 >= p_k" (L739-742). Verified: "0 Omega = 2 exceptions
  anywhere, over 4,026,589 members on base 3 and 44,984 on base 7" (L745-746); 0 of 37,908 and 0 of
  260,437 Omega >= 3 members satisfy it where q^2 > p_k; 3,482 of 442,176 and 528 of 405,107 do at
  t' = 109, 121 where q^2 is below p_k (L742-745). Not stated as in the kernel (L852: "S20 is two lines
  given S17").
- b3. S21 (THE TYPE CENSUS AT DEPTH), status "measured, 0 exceptions to the depth-only form beyond the
  classical residual" (L239-240). The Omega-census and the PP share "are functions of u = ln n / ln t'
  alone, to 2.7% relative over t' from 301 to 3475, with a residual that is monotone in t'" (L240-243).
  Range: base 3 section 4, eight L' (50 to 579), bins 2.0 to 2.9; spread per bin 0.75% to 2.74% (L207-218).
- b4. S22 (THE LEFTOVER'S RUN COUNT IS THE INDEPENDENT COUNT IN (L', u)), status "measured, one deviation
  recorded" (L760-761). Range: eight lengths on base 3, nine on base 7; "14 of the 15 non-degenerate
  lengths lie within 1.9 sd"; 62 bins with 2 <= u < 3: 184,398 runs against 184,223.3 (+0.55 sd); 7 bins
  with u >= 3: 409,251 against 409,039.7 (+0.61 sd). Exception count 1: base 3 at L' = 400, "83 runs
  against 54.23, +4.33 sd" (L764-770).
- b5. S15 as used here (issued elsewhere): bins below depth 2.0, "S15 makes every core-open slot there a
  twin exactly (prime share and PP share 1.000000 in every one of them, 0 exceptions on both sections)"
  (L248-250); kernel CoreLeftover.prime_of_rough_lt_sq / twin_of_rough (L470).
- b6. Identity between sections at fixed t': "a depth bin lying wholly inside the two sections' overlap
  [16129, 7,946,761) holds literally the same slots in both tables ... An identity, not evidence"
  (L226-229). Stated, by argument (L224-226).
- b7. Second moment: "The variance of the twin count over stretches of G slots matches the variance the
  independent-slot model itself has ... to between 0.05% and 0.17% at every G from 250 to 550"
  (L658-661). Measured, base 3, core fixed t' = 2401, 11 values of G (table L619-631), ratio 1.0005 to
  1.0017, 0 exceptions stated.
- b8. P7 / S12 crossing: "min K over twin-free stretches is 0 at short L' and positive at long": base 3
  gives 0, 0, 0, 0, 0, 1, 1, 12 at L' = 50 ... 579, "the crossing sits between 200 and 300, matching S12's
  L0 = 278" (L805; L142). Measured, one section.
- b9. Depth reachable: on base 3 the deepest slot is at u = 3.396 (L' = 50), 3.171 (75), 3.028 (100), below
  3 from L' = 150; "Depth 4 is NOT reachable with L' >= 50; it needs t' <= 127" (L145-148). Stated as
  arithmetic.
- b10. Reproduction checks against the record, 9 quantities, all matching (table L133-143).
- b11. Fuel above the cut: "at every L' on base 3 about 85% of these composite members have their largest
  prime factor at or above the cut c = 16,129" (83.3% to 85.4% at L' = 50 to 400, 100% at 579); base 7:
  78.0% at L' = 50 falling to 0% at the record (L750-756; table L717-728). Measured.
- b12. Start count is not the event count (N16, issued elsewhere), re-measured: twin-free starts 2,855
  against 2,282 at L' = 400; 1 against 30.5 at L' = 579 (L553-555).

## c. UNEXPLAINED REGULARITIES

- c1. The base-3 bump. Base 3, L' = 400: 83 runs against 54.23 predicted, +4.33 sd (L551); in bins u = 2.3
  (21 against 10.42, +3.29) and 2.4 (60 against 41.86, +3.20) (L589-591); under one fixed core "one bump,
  confined to twin gaps of 400 to 450 slots: 66 observed against 38.6 predicted" (L650-651); model-free
  ratio 1.84 (L678-679). "it has no candidate mechanism" (L669); "it has no positional and no length
  structure. Recorded as an unexplained fluctuation of one band on one section, not as a claim" (L685-687).
- c2. The compensating deficit just below the bump: "[300, 375) holds 486 against 534.5 - so over the whole
  range [300, 450) the section has 602 twin gaps against 620.6 predicted, i.e. BELOW the independent
  count" (L651-653). No mechanism given.
- c3. The sign reversal on the other section: "Base 7 at L' = 150 and 200 (0.59 and 0.79 of its record)
  sits at -1.56 and -1.82 sd; base 3 at L' = 400 (0.69 of its record) at +4.33" (L664-666). No mechanism
  given.
- c4. The "about 85%" of fuels at or above the cut at every L' on base 3 (83.3% to 85.4%, L717-723,
  L750-752). The 100% at the record is given a reason ("at the top of the section where m / P1 > m / p_k
  > c is forced", L753-754); the near-constant 85% over L' = 50 to 400 is given none beyond "a property of
  where in the section the stretch sits" (L756), and is listed under "Measurement with no structural
  content" (L839).
- c5. The PP share among core-open slots as a function of u: "it has no classical closed form located, and
  the measured profile above is the object" (L235-237).
- c6. The residual drift of the type share with t': "a smooth monotone drift downwards as t' grows,
  several sampling errors wide at the ends" (L221-222). Attributed by name to "the classical second-order
  term of a rough-number density in 1 / ln t'" (L222-223), "Prior art, one line, not derived here" (L231).
- c7. The variance ratio is above 1 at every G and rises monotonically, 1.0005 at G = 250 to 1.0017 at
  G = 550 (table L621-631). The document reads it as "exactly on the model" (L658); no remark on the sign
  or the monotone rise.
- c8. The independent-slot count itself: 14 of 15 lengths within 1.9 sd, and 409,251 runs above depth 3 at
  +0.6 sd (L550-551, L579-581). Recorded as a measured law (S22); the document gives no mechanism for why
  the slots "do not talk to each other" (L580), and files what remains as "the conjecture restated"
  (L787).

## d. OWNER'S WORDS

- d1. "P8 (owner's reading, from the unstick file)": "confirmation of P1-P3 files the step at the core as
  ROOT in the (L, u) coordinate: the count of PP among independent leftovers" (L88). Followed through:
  verdict "**held**; filed ROOT in (L, u), with the one deviation of P3 recorded rather than absorbed"
  (L806; L785-788).
- d2. "docs/novel/README.md (read first, per the standing direction)" (L29-30). Followed: listed as the
  first prior-results check.
- d3. The branch's source line, quoted from dead_branches_reopened_4.md candidate (c) (the document does
  not say who wrote it): "the P-against-P1P2 reading is one link's slice of the Omega-census of core-free
  members at depth u; the record's depth grows along the chain 1.35, 1.69, 2.37, about 4 next; above depth
  3 the Liouville sign no longer separates the types." (L4-6). Followed through as the whole branch:
  census by Omega measured (S17, S21), counts above depth 3 measured (S22); "about 4 next" was not
  reached with the record's own core ("Depth 4 is NOT reachable with L' >= 50", L147), only by the
  diagnostic grid L' = 18, 20, 25.
- d4. The brief's predictions P1-P4 ("brief's numbering", L79; "the brief's P2 > n / p_k", L713). Author of
  the brief not stated in this document ("The brief is the last paragraph of that file", L7). Outcomes:
  P1 "held to 2.7%, refuted as exact" (L81), P2 "held exactly" (L82), P3 "held, one deviation recorded"
  (L83), P4 "refuted" (L84).

(L675 "Fourth and fifth measurements (manager, model-free)" is attributed to the manager, not the owner.)

## e. CLOSINGS

- e1. "The leftover members are P or P1 P2" as a general statement about a section: "Dead." "Refuting
  instance: 28,934,443 = 307^3, a core-free member with Omega = 3 at t' = 301." (L810-815). Class (i);
  also proved by S17 (ii).
- e2. "The fuels of a twin-free stretch are the section's own primes" as an extra structure: "Dead.
  Refuting instance: any Omega = 3 core-free member on a twin-free stretch at L' = 50, of which there are
  35,024; and the statement is a theorem, not an observation, for Omega = 2." (L816-818). Class (i) with
  (ii) (S20).
- e3. "Depth as the parameter that would show the construction. Dead as a lever. The census depends on
  depth alone to 2.7%, and the residual is the classical size and sign; the run counts above depth 3 are
  on the independent prediction ... Crossing the depth where the Liouville sign stops separating the
  types changes nothing that a count can see." (L822-825). Class (iv) (closed on what "a count can see"),
  with (iii) for the residual ("classical").
- e4. "Local overdispersion of the twins as the mechanism behind the long stretches. Dead. The variance of
  the twin count over stretches equals the independent-slot model's own variance to 0.05-0.17%"
  (L826-828). Class (i): the repo's own variance table (L619-631).
- e5. "The by-K reading of a long stretch's twin-free starts. Dead, and it is N16 again: at L' = 400 the
  2,855 twin-free starts spread over K classes wildly (K = 13 holds 189 observed against 94 predicted,
  K = 15 holds 10 against 29)" (L829-832). Class (i).
- e6. The step at the core filed ROOT: "The step at the core is therefore **ROOT in (L, u)**: what remains
  of it after this branch is a bound on the count of PP among independent leftovers, i.e. the conjecture
  restated" (L785-788); "The root question in disguise ... Everything measured in this branch says the
  count has no excess to exploit." (L841-843). Class (iii) ("the conjecture restated") and (iv) (a count).
- e7. The base-3 bump: "Reading: a fluctuation of one band on one section; the question is closed unless a
  mechanism is proposed that singles out the base-3 section." (L706-707). Basis: five further sections
  where "The base-3 bump ... has no counterpart on any of the five" (L705-706). No refuting instance of a
  stated mechanism; closed on the absence of a counterpart, with the label "fluctuation". Class (iii)/(iv).
  Sections 7 and 9 of the same document still carry it as open (L790-793, L844-849).
- e8. P1 as exact: "held to 2.7%, refuted as exact" (L81, L799); spread 0.75% to 2.74% (L207-218). Class
  (i).
- e9. P4: "refuted, with the exception count exactly the Omega >= 3 count: 37,908 of 37,908 Omega = 3
  members on the brief's grid fail it" (L802). Class (i) and (ii) (S20).
- e10. The residual at fixed u across L': "the size and the sign of the classical second-order term of a
  rough-number density in 1 / ln t', not a dependence on the section" (L222-223). Class (iii) for the
  residual (named, "not derived here", L231); the "not a dependence on the section" half rests on the
  identity argument L224-229 (ii).
- e11. "Measurement with no structural content. The 85% 'fuel above the cut' fraction; the drift of the
  type share with 1/ln t'; the mean K as a function of (L', u)." (L839-840). Class (iii)/(v): closed by
  the phrase "no structural content"; no refuting instance and no further reason for the 85% or mean K.
- e12. The calibration of p as the cause of the deviation: "The calibration is not the cause: every local
  calibration gives 55.3 +- 0.2 against 83 observed" (L610-612). Class (i).
- e13. The bump as one length or one region: "the bump is neither one length repeated nor one region of
  the section" (34 distinct lengths, positions at fractions 0.19 to 0.96) (L681-686). Class (i).
- e14. The Omega = 3 crossing as the cause of the deviation: "Neither bin holds an Omega = 3 member ... So
  whatever this is, it is not the leftover crossing depth 3." (L593-594). Class (i)/(ii) (arithmetic:
  the whole section lies below q^3 = 1.4 x 10^10).

## f. LOOSE ENDS

- f1. The bump, two of the three proposed attacks: "on the base-3 section split into two halves, to see
  whether the bump is one region's or the whole section's; and the same decomposition with the core fixed
  at several t', to see whether the bump moves with the core (a property of the model) or stands still (a
  property of the twin gaps)" (L845-849; also L672-673). The third-section attack was run (sixth
  measurement, L690-707); the halves split and the several-t' sweep are not recorded as run. (The fifth
  measurement gives positions of the 66 gaps, L683-685, but not a halves decomposition of the bands.)
- f2. "the question is closed unless a mechanism is proposed that singles out the base-3 section" (L707):
  conditional; no mechanism proposed in the document.
- f3. "For the Formalist. S17 is a few lines on top of CoreLeftover ... S20 is two lines given S17 and
  c' = p_k^2." (L850-853). No record in this document that either was formalised for general j.
- f4. The PP share profile in u: "it has no classical closed form located" (L236-237). Not picked up.
- f5. Base 7 sitting at -1.56 and -1.82 sd at L' = 150, 200 (L664-666): recorded, not measured further.
- f6. "the record's depth grows along the chain 1.35, 1.69, 2.37, about 4 next" (L5-6): the section whose
  own record sits at depth about 4 is not measured here; only the diagnostic grid reaches u > 3.8 (L147-149).
- f7. "The root question in disguise. 'At least one core-open slot of a stretch as long as the section's
  record is a twin', i.e. a lower bound on the count of PP among K independent leftovers." (L841-842).
  Left as the open root.
- f8. Base 7 "reaches no Omega = 3 member at any L' on the grid; it is the control" (L149-151): the
  above-depth-3 test (S22) therefore rests on one section (base 3), L' = 50, 75, 100 only (L565).

## g. CONSTRUCTION ARGUMENTS

- g1. T17 (L49-55): "The core is a sieve by all primes up to t' and nothing else; a core-free member is a
  t'-rough number; the only parameter of a rough number's factorisation profile is u = ln n / ln t'.
  Therefore the Omega-census of core-free members, and the PP share among core-open slots, should be
  functions of u alone". Stopped at: "held to 2.7%, refuted as exact" (L81); "the residual is not noise:
  it is a smooth monotone drift downwards as t' grows" (L221), then named classical (L222-223).
- g2. T18 (L57-61): "A t'-rough number with Omega >= j is at least q^j with q = nextprime(t'). So
  Omega >= 2 begins exactly at q^2 ... and Omega >= 3 exactly at q^3". Did not stop: completed as S17,
  "A t'-rough number with j prime factors counted with multiplicity is a product of j primes each at
  least q, hence at least q^j; and q^j has exactly j. QED." (L473-474).
- g3. T19 (L63-68): "If the step at the core is ROOT in the count, that must persist in the whole (L', u)
  region, including the bins where Omega = 3 members exist". Stopped at: "Fourteen of the fifteen
  non-degenerate lengths ... One does not: base 3 at L' = 400" (L550-551), and at the root: "what remains
  of it after this branch is a bound on the count of PP among independent leftovers, i.e. the conjecture
  restated" (L786-787).
- g4. T20 (L70-75): "holds for Omega = 2 by arithmetic: the smaller factor P1 <= sqrt(n) < sqrt(c') = p_k.
  For Omega = 3 the complement of the largest factor is a product of two primes above t', at least
  q^2 > p_k for every L' on the grid, so the same statement is false for EVERY Omega = 3 member."
  Completed as S20; its edge is the condition "as soon as q^2 >= p_k" (L741-742): below it (t' = 109, 121)
  3,482 and 528 Omega >= 3 members do satisfy the statement (L744-745).
- g5. The two sections cannot differ at fixed t': "'core-free member with Omega = j at depth u' is a
  property of the number and of t' alone and does not know which section the number is in" (L224-226).
  Completed as an identity (L229).
- g6. The step at the core, stated as a cannot: "the products of two survivors of the core cannot meet
  every core-open slot of a stretch as long as the section's record" (L778-779). Stopped at L785-788
  (filed ROOT, "the conjecture restated").
- g7. Why the fuel fraction is 100% at the record: the record "sits at 255.9 M of 260.5 M, i.e. at the top
  of the section where m / P1 > m / p_k > c is forced" (L753-754). Stops at the record stretch; base 7's
  record gives 0% (L754-756).
- g8. Calibration by convexity: "p varies inside it, which by convexity makes a bin-calibrated prediction
  of 'no twin here' too small" (L598-599). Stopped at: "The calibration is not the cause" (L610).
- g9. Overdispersion: "Local overdispersion of the twins relative to the core-open pattern is the one
  mechanism that would manufacture extra long gaps, and at the second moment there is none." (L661-662).
- g10. Start clustering: "a single twin gap contributes one start per position it covers and its K drifts
  along the gap. The run count is the only event count." (L831-832; also L553-555).
- g11. Core-free clause: "a member at most t' is never core-free (it is divisible by itself); that clause
  bites only when t' exceeds sqrt(c'), which on this grid happens only at base 7, L' = 579" (L117-119).
- g12. P7: min K falls to 0 for short L' because "the core alone covers a stretch of L' slots somewhere in
  the section: S12, R(t') >= L'" (L87). Held; crossing between L' = 200 and 300 (L805).

---

# 2. research/proof/length_face.md (lines 1-577, whole file)

Header of the document: "The length face: `F(q) < q^2/6` as a construction, what constrains a run, where
parity bites (measured), and the verdict", "Theorist lane (Fable), 2026-09-11" (L1-3). "Local labels
LF1..LF4 (proved) and the readings are NOT register numbers; the manager assigns those." (L10).

## a. OBJECTS

- a1. The line and the column: "**The line** is the counting numbers. **Column** `k` is the pair
  `(6k - 1, 6k + 1)`; column 0 is `(-1, 1)`." (L18-19).
- a2. Gear, strike, teeth: "**Gear** `g` (a prime `>= 5`) **strikes** column `k` iff `g` divides `6k - 1`
  or `6k + 1`, i.e. iff `k = +-u_g (mod g)` with `u_g = 6^{-1} mod g`. The two residue classes `+-u_g`
  are the gear's **teeth**." (L20-22).
- a3. `k_g`: "the smaller of `u_g`, `g - u_g` is `k_g`, the column that holds `g` itself"; "**each gear's
  tooth is its own column**, and the distance between the teeth is `2 k_g = 3^{-1} (mod g)`" (L22-25).
- a4. Engine: "**Engine** `{5..q}` = the gears that are the primes from 5 to `q`; period `P_q = prod g`;
  the struck/open pattern is periodic with period `P_q` and symmetric under `k -> -k`." (L28-29).
- a5. Open column: "open under the engine if no gear strikes it; column 0 is open under every engine"
  (L30).
- a6. Run and `F(q)`: "A **run** of length `L` at `x`: the columns `x, ..., x + L - 1` all struck.
  **`F(q)`** = the largest distance between consecutive open columns = (longest run) + 1." (L31-32).
- a7. The target (the length face): "`F(q) < q^2/6` for every prime `q`. In numbers: among any
  `ceil(q^2/6)` consecutive columns one is open" (L34-36).
- a8. Phase vector: "of a stretch `[x, x + L)`: `(x mod g)_{5 <= g <= q}`" (L42).
- a9. The fixed-separation family: "the machines with gears `{5..q}`, teeth `t_g +- k_g (mod g)` for
  arbitrary phases `t_g`; its record `F_sep(q)` is the longest run over all phase vectors" (L44-45).
- a10. Smooth and rough parts: "`s(n)` = the product of the prime powers of `n` with prime `<= q` (the
  engine's part), `r(n) = n / s(n)` the rough part. `n` is struck iff `s(n) > 1`." (L46-47).
- a11. Signs: Liouville sign `lambda(n) = (-1)^{Omega(n)}`; "**Column sign** `sigma(k) = lambda(6k - 1)
  lambda(6k + 1)`"; sieve-visible parity `(-1)^{Omega(s(6k-1)) + Omega(s(6k+1))}`; striker parity
  `(-1)^{number of gears striking k}` (L48-50).
- a12. The opening set and its parity twin: "`O(q)` = the open columns; `O^+ = {k in O : sigma = +1}`
  (with column 0), `O^- = {k in O : sigma = -1}`. `b := (q'^2 - 1)/6` is the column whose upper member is
  `q'^2`." (L51-53).
- a13. Sieve data of an interval: `A_d(I)`, `S_d(I)`, plain remainder `r_d = A_d - 2^{omega(d)} |I| / d`
  (L54-56).
- a14. The free-phase adversary: "(Ziller-Morack's `h_2`, OEIS A072753) chooses two arbitrary classes per
  gear" (L167).
- a15. The twist sequence `a_k = (1 - sigma(k))/2` on `I` (L260).
- a16. Controls RAND ("300 stretches of the same length at uniformly random columns of `[1, P/2]`") and
  RUNS ("fully struck runs of length `>= 20, 28, 36, 45` at m23..m37 ...: 200, 200, 136, 11 runs")
  (L303-306).
- a17. Fair half-thinnings of `O`, 20 seeds (L97, table header L364); one-sided twins (`lambda(6k-1) = -1`,
  `lambda(6k+1) = -1`) (L364).
- a18. The missing lemma: "For every prime `q` and every phase vector `(t_g)_{5 <= g <= q}`, the union of
  the residue classes `t_g + k_g` and `t_g - k_g (mod g)` misses some integer in every `floor(q^2/6)`
  consecutive integers." (L454-456).
- a19. The exponent map: the lemma `F(q) < C q^2` sorted by `C` (L441-450).

## b. EXACT LAWS

- b1. LF1 (the length face is the fixed-separation family): "`F(q) = F_sep(q)`"; "*Proof.* The
  definitions. QED" (L171-176). Status: "PROVED (in writing) ... Kernel: none." (L522).
- b2. LF2 (multiplicativity is invisible above height `L/4`): "If `x > L/4 + 1`, no member of the stretch
  `[x, x + L)` is a multiple of another member of it." Proof L179-181. Proved in writing; kernel none
  (L522).
- b3. LF3 (the twin is empty at the origin): "`O^- cap [0, b) = {}` for every `q`, `b = (q'^2 - 1)/6`."
  Proof L252-253. Proved in writing; kernel none.
- b4. LF4 (the twin's sieve data): the twist's remainder "differs from the plain one by `S_d / 2`"
  (L260-262). Status: proved "(given the measured tolerance)" (L522). Measured on the prefix `[1, b)` at
  `q = 23..53`: "never 3 standard deviations, 11 of 1,326 cells above 2" (L279-280); max 2.89 (L277).
- b5. Teeth distance: `2 k_g = 3^{-1} (mod g)`, "which is `(g + 1)/3` for `g = 2 (mod 3)` and `(g - 1)/3`
  for `g = 1 (mod 3)`: one third of the gear" (L24-26). Stated by construction.
- b6. Certified `F = 7, 11, 18, 25, 34, 43, 58, 88, 91, 103, 118, 145` at `q = 11..53` (L32-33).
- b7. `O^+ cap [0, b)` is the set of twin prime pairs below `q'^2`: `29, 30, 41, 48, 50, 61, 74, 87`
  columns at `q = 23 .. 53` "(measured; and every one of them is a twin prime pair, 8 of 8 cuts" (L256-258).
- b8. The first `O^-` column "is the column `(r^2 - 2, r^2)` of a prime `r` with `r^2 - 2` prime, at 12 of
  12 cuts" (L288-289). Status: "An observation with a mechanism ..., not a law." (L296-298).
- b9. P4: first `O^-` element is `b` exactly when `q'^2 - 2` is prime; "CONFIRMED 8 of 8 at 11..37 (and 4
  more at 41..53)" (L532; L291-294).
- b10. P2: invisible signs balanced at the four high records: "CONFIRMED 12 of 12 cells, max `|z| = 1.85`"
  (L530; L343-345). Measured, m23, m29, m31, m37.
- b11. P3: "The visible parity is odd-biased in EVERY fully struck run, record or not: `-0.33` to `-0.46`
  per column pooled over the RUNS controls, against `+0.006` to `+0.045` in random stretches" (L345-347).
  Measured, RUNS 200, 200, 136, 11 runs; mechanism given (near-tiling, L349-353).
- b12. P5: "twist remainders `max |S_d|/sqrt(A_d) <= 3` on the prefix: CONFIRMED 8 of 8 cuts, max 2.89"
  (L533).
- b13. P6: "twins' records inside the fair-thinning range: CONFIRMED 16 of 16 values at 8 engines" (L534;
  L377-381). Measured on `[0, 10^8]`, `q = 11..37`.
- b14. P7: prefix records signed by height: "`sigma = -9/17, -14/24` at the records; RUNS `-0.009, +0.002`"
  (L535; L355-360).
- b15. P1 gates: "CONFIRMED 6 of 6 `F`; both first record starts exact; m31, m37 records verified in
  place" (L529).
- b16. Exact-cover capacity: "gear `g` covers at most `2 ceil(L/g)` offsets"; "BOUNDS only while
  `2 sum 1/g < 1`: ... gives `L <= 45` at `q = 11` ...; `2(1/5 + 1/7 + 1/11 + 1/13) = 1.0214 > 1` at
  `q = 13`, vacuous for every `q >= 13`" (L222).
- b17. Joint counts: "in any `L` consecutive columns `g` and `h` both strike `4L/(gh) +- 4` columns, for
  EVERY choice of teeth (CRT); the same for triples" (L223).
- b18. Budget summed (hypothesis "the conjecture at every step"): "`F(q) <= 34 + sum_{29 <= g <= q} g`,
  which is `124 < 140` at 29, `155 < 160` at 31, `192 < 228`, `233 < 280`, `276 < 308`, `323 < 368`,
  `376 < 468` at 37..53" (L228). Conditional on R1.
- b19. Exponent map: "every `C < 1/6` is the twin prime conjecture and more" (L445-446); by argument
  (L441-445).
- b20. The phase-0 restriction: "there is a twin prime pair in `(q, q^2 + 1]`" (L434-436); by argument.
- b21. `O^-`'s origin gap "exceeds `q^2/6` at all twelve cuts 11..53 (28, 60, 60, 140, 140, 228, 228, 308,
  308, 368, 620, 620 against 20, 28, 48, 60, 88, 140, 160, 228, 280, 308, 368, 468)" (L390-392). Measured;
  follows from LF3.
- b22. `O`'s record against its twins': "2.4 to 11 times SHORTER than its twins' on the same range"
  (L382-384). Measured, `X = 10^8`.
- b23. Share of `O` with `sigma = -1` by dyadic band (m37): "0.239 on `[280, 560)`, 0.294, 0.421, 0.471,
  0.471, 0.496 on the next five bands, 0.500 from `[8,960, ...)` on" (L395-396). Measured.
- b24. Free run (A072753) against real run `F - 1`: free / real 1.34 to 1.82 at `{5..23}` to `{5..53}`
  (table L195-204).
- b25. Tiling numbers: "mean strikers per column 1.394, 1.452, 1.491, 1.552 at the four records"; odd-
  striker columns 26 of 33, 31 of 42, 41 of 57, 65 of 87 (L336-339). Measured.
- b26. "the gears 5 and 7 force an opening within every 35 columns" (L385). Stated.
- b27. Laws on record as cited in section 2, with the document's verdict on each for a run at height:
  W17 "DOES NOT APPLY" (L224), W39 "DOES NOT APPLY" (L225), arc floor "POSITIONAL" (L226), merge / chain /
  saturation "BIND ONLY IN THE FREE REGIME" (L227), record law and fusion lemma "EXACT RECURSION, NO BOUND"
  (L229), origin clump "POSITIONAL" (L230), mirror "NOTHING ON LENGTH" (L231), V14/V17 "INVISIBLE at
  `x > L/4 + 1`" (L232), census `c(d)` "DECIDES" (L233).

## c. UNEXPLAINED REGULARITIES

- c1. Real run / (`q^2/6`) stays between 0.30 and 0.38 over `{5..23}` to `{5..53}` (0.37, 0.30, 0.36, 0.38,
  0.32, 0.33, 0.32, 0.31; table L197-204); "the certified maximum of `6F/q^2`" is 0.42 (L444). No
  mechanism given.
- c2. Free / real stays 1.3 to 1.8: "The separation buys a factor 1.3 to 1.8 in length ... A constant,
  never an exponent" (L207-210). No mechanism given for the size of the constant.
- c3. `S_1` on the prefix is negative at all 8 cuts (-17, -21, -17, -21, -21, -19, -33, -51; L270-277):
  "the Chowla-type negative bias of `S_1` on the prefix (`-17..-51`) is noted, not pursued" (L507).
- c4. "`lambda` of rough parts of struck members" in the controls at m23: RAND mean -0.0674 (z -6.78), RUNS
  -0.0533 (z -3.76) (L316). No remark in the text; the row is given for m23 only.
- c5. Sieve-visible parity in RANDOM stretches is positive at all four engines: +0.0309 (z +3.08), +0.0451
  (+5.06), +0.0292 (+3.82), +0.0408 (+6.60) (L318, L323, L328, L333). The text gives the period mean of
  the striker parity (`prod(1 - 4/g) = +0.019` at m23, L347-348); no mechanism is given for the
  sieve-visible parity's size.
- c6. Above the origin the twin "is a fair coin on `O`" (L381): 16 of 16 record values inside the 20-seed
  range, share 0.500 from column 8,960 on (L395-396). A mechanism is given for the unfairness below
  about `32 b` ("where rough members are still mostly prime", L397-398); none for the fairness above.
- c7. The invisible signs are balanced inside fully struck runs (12 cells `|z| <= 1.85`, L343-345). Stated
  as T3 and confirmed; no mechanism given for the balance (the mechanism paragraph L349-353 explains the
  visible parity).
- c8. Both-struck columns "5 of 33, 7 of 42, 12 of 57, 22 of 87 against 7.7, 10.6, 15.4, 25.0 in random
  stretches" (L337-338), "two thirds of a random stretch's" (L350). Described as near-tiling; the ratio
  is not derived.
- c9. In table 3.3 the one-sided twins' records repeat across adjacent engines: "133, 123" at `q = 23` and
  `29`; "144, 182" at `q = 31` and `37`; the `O^-` record is 132 at both 23 and 29 (L370-373). No remark.
- c10. The first `O^-` column is a square column `(r^2 - 2, r^2)` at 12 of 12 cuts, with `r` = 13, 19, 19,
  29, 29, 37, 37, 43, 43, 47, 61, 61 (L288-291). The document gives a mechanism in one parenthesis
  (L297-298) and files it "not a law".

## d. OWNER'S WORDS

No sentence in this document is quoted from the human. What is attributed:

- d1. The vocabulary rule: "Vocabulary by construction (0.1): column, run, stretch, section. Not used: the
  four forbidden words." (L9). Followed in the document's own text.
- d2. "the brief's measurement" (L300) and "Answer to the brief's question" (L400): "Do the real teeth's
  runs have the parity property that blocks the sieve? **No** ... Does something specific to `+-6^{-1}`
  break the symmetry? **Yes, in one place**: below `q'^2` every open column is a twin prime pair" (L402-
  405). The brief's author is not stated. Followed through: census of the record runs (3.2), the twins
  (3.3), answer 3.4.
- d3. A deferral to the owner: "(ii) The band `C >= 1/6` / exponent in `(2, 4.27)` (the paired-Iwaniec
  question): not a route to step 8, a separate problem; if the owner wants it opened it is a new node, not
  this one." (L564-566). No owner reply in this document.

## e. CLOSINGS

Section 7's table "Dead ends (bricks), each with its refuting instance" (L539-553), row by row:

- e1. "a bound on the run from phase zero (multiples)": dies at "every record run"; instance "`x/L =
  384,679` at m23: no member of the run is a multiple of another (LF2)" (L543). Class (ii) (LF2) with (i).
- e2. "the capacity of the cover": dies at `q = 13`; "`2(1/5 + 1/7 + 1/11 + 1/13) = 1.0214 > 1`" (L544).
  Class (i)/(ii) (arithmetic).
- e3. "any joint count as a real-teeth handle": "`g, h` double-strike `4L/(gh) +- 4` for every choice of
  teeth"; "CRT; the teeth enter only through the `+-4`" (L545). Class (iv) with the label CRT (iii).
- e4. "the parity law W17 or the mex form on the engine": "needs every gear `> 2m + 1`; gear 5"; "the
  opposite regime" (L546). Class (ii) (hypothesis fails; instance gear 5).
- e5. "the merge/chain/saturation laws": dies at `7 -> 11`; "`F(7) = 5 > (11 + 1)/3 = 4`" (L547). Class (i).
- e6. "the budget summed as a length bound": "`124 < 140` at 29, but R1 contains `2 d_0(M) <= F + q'`";
  "ROOT (node 1e)" (L548). Class (iii) ("ROOT", twin-Bertrand).
- e7. "the order law's upper half as a length bound": `43 -> 47`, "`B_3 = 153 > 150`"; "refuted" (L549).
  Class (i).
- e8. "a sieve or LP argument for the target": "`O^-` empty on `[0, b)` with `max |S_d|/sqrt(A_d) <= 2.89`
  (23..53); LP ceilings m13/m29/m151"; "the parity example is a real set at each cut" (L550). Class (i)
  (the set `O^-` on the prefix, table L268-277) carried under the outside name "Selberg's parity example"
  (L284) (iii).
- e9. "a parity signature of the real runs that a sieve cannot see": "`sigma = -3/33, -12/42, -5/57,
  -9/87`"; "balanced; the only signature (odd striker count) is visible" (L551). Class (i).
- e10. "the twins' generic gaps as the barrier's witness for `q >= 29`": "130 < 140, 144 < 160, 153 < 228 on
  `10^8` columns" (L552). Class (i).
- e11. "a weaker exponent as a stepping stone for step 8": any `C >= 1/6`; "step 8 needs exactly the root
  exponent with the root constant" (L553). No refuting instance; class (iii) (closed by "root").

Other closings:

- e12. The verdict: "**The length face is ROOT.**" (L513); "**It is the parity problem itself** ... **ROOT,
  plainly.**" (L464-466). Class (iii).
- e13. T4, written before the scripts ran: "No fact on record bounds `F_sep(q)`; every route is a count
  (dead by the moment ceiling), the budget (ROOT, R1), or the twin decomposition, whose missing piece at
  the origin is the twin primes below `q'^2`. Verdict ROOT." (L74-76). Class (iv) and (iii), pre-registered.
- e14. Attempt A (counting the cover): "Dies where recorded." (L424-428), citing `moment-degree-ceiling`
  and "the Legendre rung". Class (iv), with cited instances m13, m29, m151.
- e15. Attempt B (the budget): "ROOT (R1 contains twin-Bertrand at every step; node 1e)" (L429-431). Class
  (iii).
- e16. Attempt C (the twin decomposition): "That is twin-Bertrand at scale `q^2`, the base of the root."
  (L436-437). Class (iii).
- e17. Attempt D, the band `C >= 1/6` or exponent in `(2, 4.27)`: "not known to imply any parity-sensitive
  statement, not reachable by the dimension-2 sieve ... and NOT what step 8 needs" (L446-449). Class (iii)
  (outside names: dimension-2 sieve, `beta_2`, paired-Iwaniec).
- e18. "Measurement with no structural content. The twins' full-period records at `q <= 31` (thinning law
  expected); the Chowla-type sums on longer prefixes; the first `O^-` column beyond 53." (L559-560). Class
  (iii)/(v): closed by the phrase, no instance.
- e19. "the Chowla-type negative bias of `S_1` on the prefix (`-17..-51`) is noted, not pursued" (L507).
  Class (v) with a label (iii).
- e20. The first `O^-` column regularity: "An observation with a mechanism ..., not a law." (L296-298).
  Class (v)/(iii): filed, not taken further.
- e21. The separation as a lever: "A constant, never an exponent: the free adversary's own record is at
  half the square and falling slowly (0.68 at 23 to 0.49 at 73), and Conjecture 6 (`h_2 < p_n^2 - p_n`)
  is open for it." (L209-211). Class (iv)/(iii) (a measured ratio and an outside open conjecture).
- e22. Section 2's verdict column closes each fact on record for the run at height: W32's first-hit law "is
  a large-`N` law (U5) and a count" (L233), class (iv); the arc floor "at height it is a pairwise count,
  teeth-blind by the row above; measured weak (0.6-11 % of a pair's strikes ...)" (L226), class (iv);
  the record law / fusion lemma "EXACT RECURSION, NO BOUND ... the remainder `R <= F + q'` fails on 8.6 %
  / 18.3 % of budget-holding tooth-family members" (L229), class (i).
- e23. T2: "This is the parity example (Selberg 1949) in these coordinates; it is noted, not re-derived"
  (L69-70). Class (iii).
- e24. What the machine can still decide: "nothing that moves the exponent" (L470). Class (iii)/(v).

## f. LOOSE ENDS

- f1. "(i) `F(61) < 620` as a finite instance: an exact-cover search over 15 gears at length 620 with the
  r34 CRT+SAT instrument (no capacity pruning; feasibility unknown); success closes one more link's
  engine, nothing more." (L562-564). Also "`q = 59` carries the M9 caveat (`F(59)` boxed in `161..178`
  against `580`); `q = 61` is clean and open: `F(61) >= 171`" (L458-460).
- f2. "(ii) The band `C >= 1/6` / exponent in `(2, 4.27)` (the paired-Iwaniec question) ... if the owner
  wants it opened it is a new node, not this one." (L564-566).
- f3. "the twins' full-period records at `q <= 31` (a measurement: whether a fair thinning of `O` ever
  reaches `q^2/6` inside a period, expected of order one at `q = 53`)" (L468-470; L559).
- f4. "the Chowla-type sums on longer prefixes" (L560); the prefix bias "noted, not pursued" (L507).
- f5. "the first `O^-` column beyond 53" (L560).
- f6. `{5..73}`: real run "not certified" (L205).
- f7. Table 3.3: the record of `O` is not reached inside `X = 10^8` at `q = 29, 31, 37` ("38 (43; record
  beyond `X`)", "45 (58)", "63 (88)", L371-373); the twins' records there are on the same truncated range.
- f8. "over the full period a thinning's record is about `2 F`, `0.62 q^2/6` to `0.78 q^2/6` at 29..53,
  still below" (L389-390): stated without a measurement in this document.
- f9. "Kernel: none." (L522): LF1 to LF4 proved in writing only; "the manager assigns" register numbers
  (L10).
- f10. The missing lemma of 4.3 and "its phase-0 instance" (L454-463, L561).
- f11. "the form of the first `O^-` column at the larger cuts" recorded as "Not pre-registered" observation
  (L103-104); given a one-line mechanism (L297-298), no proof.

## g. CONSTRUCTION ARGUMENTS

- g1. Each gear's tooth is its own column (L22-27): "`6 u_g -+ 1` is a multiple of `g` below `6g`, and the
  smaller of `u_g`, `g - u_g` is `k_g`, the column that holds `g` itself ...; so the teeth are `+-k_g`".
  Complete as stated.
- g2. T1 / LF1 (L60-65, L171-176): "The strike pattern on `[x, x + L)` is a function of the phase vector
  alone, and every phase vector is realised, so `F(q) = F_sep(q)`". Complete; where it stops: "any proof
  of `F(q) < q^2/6` proves that **no choice of one phase per gear, with the teeth at the fixed distance
  `2k_g`, covers `q^2/6` consecutive integers.**" (L174-176), i.e. the missing lemma (L454-456).
- g3. LF2 (L178-181): "A member is at least `6x - 1`; its smallest proper multiple coprime to 6 is
  `5(6x - 1) = 30x - 5`; the stretch ends at ... `6x + 6L - 5`; and `30x - 5 > 6x + 6L - 5` iff
  `x > L/4`." Complete; where it stops: "It acts inside the construction's sections, which are LOW
  stretches" (L184-186).
- g4. Why the target gives step 8 (L36-41): the section's "length in columns is `(p_{k+1}^2 - p_k^2)/6 >
  (q'^2 - q')/6 > q^2/6` ...; a run shorter than `q^2/6` cannot cover it, the open column is a twin prime
  pair (skeleton 5), and the sections tile the line (skeleton 9)". Conditional on the target.
- g5. LF3 (L251-256): "A column `k < b` open under `{5..q}` has both members `q`-rough and below `q'^2`,
  hence both prime (skeleton 3), hence `sigma(k) = (-1)(-1) = +1`." Complete; consequence: "the parity
  twin of the opening set violates the target at every `q`" (L255).
- g6. LF4 (L262-265): "If a sieve argument proved `#(O cap I) > 0` ... the same argument applied to `a_k`
  would prove `#(O^- cap I) > 0` at `I = [1, b)`, which is false by LF3, PROVIDED `|S_d|/2` is within the
  tolerance." Stops at the proviso, which is measured (table L268-277), not proved.
- g7. Capacity of the exact cover (L222): "gear `g` covers at most `2 ceil(L/g)` offsets". Stops at
  "`2(1/5 + 1/7 + 1/11 + 1/13) = 1.0214 > 1` at `q = 13`, vacuous for every `q >= 13`".
- g8. Joint counts (L223): "`g` and `h` both strike `4L/(gh) +- 4` columns, for EVERY choice of teeth
  (CRT)". Stops at "the teeth enter only through which residues fall inside `[0, L)` (the `+-4`), i.e.
  through the exact cover, never through a count".
- g9. Merge / chain / saturation (L227): "a gap of `M + q'` is a merge of gaps of `M` whose interior
  openings `q'` strikes, kills at least `(q' -+ 1)/3` apart". Stops at "`F(7) = 5 > 4 = (11 + 1)/3` ...
  never from `7 -> 11` on".
- g10. The budget (L228, L429-431): "`F(M + q') <= F(M) + q'`" summed from `F(23) = 34`. Stops at "ROOT: R1
  contains a twin-Bertrand postulate (node 1e ...)"; "Any per-step bound `F(M+q') <= F(M) + C' q'` is the
  same: with the induction hypothesis it puts a twin below `(C q^2 + C' q')/2` columns."
- g11. Record law / fusion lemma (L229): "`F(M + q')` is an exact function of the `(L+2)`-windows of `M`'s
  gap word". Stops at "EXACT RECURSION, NO BOUND: the order law's upper half `B_{L+1} <= F + q'` is
  refuted at `43 -> 47` (`153 > 150` ...)".
- g12. Origin clump (L230): "the columns `1..` holding the gears themselves are struck (run of `2, 2, 4, 4,
  4, 6, 6, 6, 9` at m11..m41)". Stops at "POSITIONAL, at `x <= q/6`; says nothing at `x > L/4`".
- g13. Near-tiling (L349-353): "a fully struck run is a near-tiling (1.3-1.55 strikers per column;
  both-struck columns two thirds of a random stretch's), so most columns have exactly one striker; the
  striker count is the sieve-VISIBLE part of the column". Stops at "The real teeth break no sign symmetry
  inside a run."
- g14. Why the engine's record is short (L384-386): "The engine's record is short because of the exact
  positions (the gears 5 and 7 force an opening within every 35 columns), and the sign twist erases
  that." Not taken further.
- g15. The prefix bias (L359-360): "The bias is the height's (below `q'^2` rough means prime, and the rough
  parts of struck members are below `q'^2/5`), not the run's."
- g16. First `O^-` column (L294-298): "the first place where a rough member is composite and its partner
  prime ... (the candidates between `q'^2` and the next square are the few products `q' q''` and their
  partners are struck)". Stops at "not a law".
- g17. Attempt C (L432-437): "By LF3 `O^-` misses `[0, b)`, so at the origin the target is ... **there is a
  twin prime pair in `(q, q^2 + 1]`** ... an open one has both members `q`-rough hence prime and above
  `q`." Stops at "That is twin-Bertrand at scale `q^2`, the base of the root."
- g18. Attempt D (L441-446): "If `C < 1/6`: the section at link `k` has length `> (q'^2 - q')/6 > (q^2 -
  q)/6 >= C q^2` for every `q >= 1/(1 - 6C)`, so every link with such `q` holds and twin primes are
  infinite". Stops at "every `C < 1/6` is the twin prime conjecture and more".
- g19. What a proof must do (L417-420): "Bound `F_sep(q)` (LF1) using no count ..., no sieve ..., and no
  multiplicativity inside the run (LF2). What remains is the exact cover with the separation `2 k_g =
  3^{-1} mod g` and the phase vector free." This is the line where the document's construction stops;
  the next statement is the missing lemma (L454-456) and "ROOT, plainly" (L466).
- g20. The barrier's location (L392-394, L404-409): "for `q >= 29` the parity barrier for the length face
  bites at exactly one place: the origin, i.e. the phase vector 0, i.e. the section"; "that is the
  consequence of phase zero (struck = multiple; rough below the square = prime) at the phase vector 0".

---

# 3. research/proof/lengthen_never_precede.md (lines 1-595, whole file)

Header of the document: "Branch: NEW GEARS LENGTHEN, NEVER PRECEDE (R4.c.iii.a)", "Prover, round 69
(2026-09-07)" (L1-3). "Laws are numbered E6 onward." (L17).

## a. OBJECTS

- a1. Column and strike: "Column `k` is the pair `(6k-1, 6k+1)`. Gear `g` strikes `k` iff `k = +-u_g (mod
  g)`, `u_g = 6^{-1} mod g`" (L21-22).
- a2. Engine and period: "The ENGINE at rung `q` is the machine `M = {5..q}` (all primes from 5 to `q`);
  its period is `P(M) = prod_{g in M} g` columns, i.e. `q#/6`" (L22-24).
- a3. Opening: "a column no gear strikes; column 0 is open for every machine" (L24-25).
- a4. Blocked run: "a maximal interval of blocked columns; runs are read as `(x, L)` = (first column,
  number of columns)" (L25-26).
- a5. Record `F(M)`: "the longest gap between consecutive openings (wrap included), so the longest run has
  `F(M) - 1` columns" (L26-28).
- a6. `d_0(M)`, initial run, `d_1(M)`: "`d_0(M)` is the first opening after column 0, so the **initial
  run** is `(1, d_0 - 1)`; `d_1(M)` is the second opening" (L28-29).
- a7. Ladder step: "`M -> M + q'` with `q'` the next prime after `q`, and `q''` the prime after `q'`"
  (L29-30).
- a8. Window top, prefix, section: "`W(q) = (q'^2 - 1)/6` is the top column of the window of `M`; the
  **prefix** of `M` is `[1, W(q)]`; the **section** of `M + q'` is `(W(q), W(q')]`" (L30-31).
- a9. Home column: "`h(q') = (q' -+ 1)/6`, the column whose member is `q'` itself" (L31-32).
- a10. Square column: `W(q)`, "`6W(q) + 1 = q'^2`" (L80).
- a11. Frontier: "`R_min(L)` = the least start of a run of length `>= L`; it is determined by the Pareto
  staircase (the runs longer than every run starting earlier)" (L32-35).
- a12. The merge law (cited): "every gap of `M + q'` is an old gap of `M` or a union of consecutive old
  gaps, the new gear striking the openings between them" (L35-36).
- a13. Theorem (E) and Reduction (R) (cited, L38-41): "for `6k - 1 > q`, column `k` is blocked under
  `{5..q}` iff it is blocked under `{5..floor(sqrt(6k+1))}`"; "the openings of `{5..q}` in `[1, W(q)]` are
  the twin columns (both members prime) with `6k - 1 > q`, plus `W(q)` when `q'^2 - 2` is prime".
- a14. Form A, Form B, Form C of the statement, full-period and prefix versions (L51-70).
- a15. The constant: "`c(M) = min_{L >= d_0(M)} R_min^M(L)/L`" (L62); "`c_pre(q) = min x/L` over the
  non-initial runs of `[1, W(q)]` with `L >= d_0(q)`" (L291-292).
- a16. The straddling run: "the run of `M + q'` containing `W(q)`, whose start is the start of `M`'s top
  prefix run and whose length is set by the first opening of `M + q'` above `W(q)`" (L101-103).
- a17. Section length: "`S(q') := W(q') - W(q) = (q''^2 - q'^2)/6`" (L106).
- a18. Exception classes: "absorbed (start 1), straddle (the run contains `W(q)`), deep (start `> W(q)`),
  other (inside `[2, W(q)]` without containing `W(q)`; E6 says impossible)" (L225-227).
- a19. Merge order: "`J` is the merge order of that run (1 + the openings of `M` inside it)" (L227-228).
- a20. `N_1`, `N_2`: "`N_1 = {d_0(M)}` if `q' = 5 (mod 6)` and `q'' = q' + 2`, else empty; and `N_2 = {W}`
  if `q'^2 - 2` is prime, else empty" (L366-367).
- a21. The three kinds of run at rung `q'`: inherited, straddling, interior section (L419-428).
- a22. `H_c(q)`: "every non-initial maximal run `(x, L)` of `{5..q}` in `[1, W(q)]` (top run truncated at
  `W(q)`) with `L >= d_0(q)` satisfies `x >= cL`" (L453-454).
- a23. The straddling condition (L471-473), in the twin coordinate "`t_1 - t_0 >= q' + 6` implies
  `t_1 - t_0 <= (t_0 + 7)/4.625 + 6`" (L480).
- a24. V8's hidden hypothesis: "`d_0(y_m(Q)) <= klo_m(Q)`" (L166-168).

## b. EXACT LAWS

- b1. E6 (the one-step effective-machine theorem): "On the columns `[1, W]`, the set of columns blocked by
  `M + q'` and not by `M` is `N_1 u N_2` ... In particular the home column `h(q')` is a new strike iff it
  equals `d_0(M)`, and `|N_1 u N_2| <= 2`." (L364-368). Status: proved (proof L370-383); "E6 PROVED (with
  direct-sieve gate, 428 rungs)" (L563); "0 discrepancies in 428 rungs" (L273-274). Not in the kernel:
  "The formaliser's target from this branch is E6" (L594).
- b2. E7 (prefix inheritance): "Every maximal blocked run of `M + q'` contained in `[1, W(q) - 1]` that
  does not contain column 1 is a maximal blocked run of `M`, with the same start and length." (L396-399).
  Status: "E7 PROVED (0 exceptions in 8,152 cells)" (L563-564). Not in the kernel (L595).
- b3. E8 (the induction step): "For `c <= 6.25` and `q' >= 118`: `H_c(q)` implies `H_c(q')` provided the
  straddling run `(x_s, L_s)` of `M + q'` satisfies `x_s >= c L_s` whenever `L_s >= d_0(q')`." (L456-458).
  Status: "E8 PROVED with its proviso" (L564).
- b4. E8-a: "an interior section run never sets a constant below 4.625 at any rung `q' >= 11`, proved, not
  measured" (L446-447); "E8-a PROVED for `q' >= 118` (prior-art prime gap)" (L564), using "Rohrbach-Weis
  1964, prior art: a prime in `(n, 14n/13]` for `n >= 118`" (L443-444); below 118 checked directly.
- b5. The `d_0` ladder law: "`d_0(M + q') = d_1(M)` when `(q', q'')` is a twin pair and `= d_0(M)`
  otherwise: **0 exceptions in 2,260 rungs**" (L279-280). Measured to `q = 19,997`; follows from E6.
- b6. `h(q') <= d_0(M)` "at all 2,260 rungs with equality exactly at the 340 twin rungs. This is an
  identity, not a Bertrand comparison" (L281-284), with the argument given.
- b7. Form A on the prefix: "TRUE: 0 exceptions in 8,152 cells (E7, proved from E6)" (L212). Form B on
  the prefix: "238 of 8,390 cells, all with `R_min^{M+q'} = 1`" (L213). Form C on the prefix: "FALSE
  twice: 17->19 ... and 19->23 ...; never again to 19,997" (L214).
- b8. Full periods m5 to m43: "Form B 305 cells, 148 exceptions (8 absorbed, 6 straddle, 134 deep, **0
  other**); Form A 297 cells, 140 exceptions" (L244-245). Measured (full periods to m31; prefix `2^35`
  for m37, m41, m43, L222-223).
- b9. The floor: "**The floor is 4.625 at every rung `q >= 23`: 0 rungs below it**, attained at exactly
  the 24 rungs `q = 23 .. 131` ... and never again" (L317-319). Measured, rungs 23 to 19,997. Base of the
  induction: "`H_{4.625}(q)` holds at every rung `q = 23 .. 19,997` (0 exceptions ...)" (L464).
- b10. The staircase of constants: eleven twin gaps as minimisers (table L297-311); "`c_pre` decreases
  exactly twice in 2,260 rungs" (L313); "Of the 216 finite minimisers, 211 are inherited runs, 1 is a
  straddling run, 4 are section runs (at `q' = 23, 137, 149, 197`; none after 197)" (L315-317); `c_pre`
  "infinite from `q = 1427` on" (L293). Measured.
- b11. Full-period constant: "`c(M)` = 3.25 (m7, m11, m13, at `(13, 4)`), 6.778 (m17, at `(61, 9)`), then
  4.625 at `(111, 24)` for m19 through m43 (nine machines)" (L264-265). Measured.
- b12. The straddling run: "never the initial run (0 of 2,260 ...)"; start "is the start of the last
  prefix run of `M` at 2,251 of 2,260 rungs and `W(q)` itself at the other 9"; ratio "`>= 4.625` at every
  rung `q' >= 23` (minimum 6.727 at `q' = 31`...)" (L321-326). Measured. "at least as long as the initial
  run of `q'` ... at **24 rungs, the last `q' = 487`**" (L338-340).
- b13. Interior section bound: "`W(q)/S(q') ... < 4.625` exactly at `q' = 7, 11, 13, 17, 19, 23, 31, 37,
  47, 53, 113`"; "the maximum of `q''/q'` over `q' in [127, 20,011]` is 1.0719 at `q' = 139`" (L343-346).
  Measured.
- b14. E6's set over 2,260 rungs: "the twin column `d_0(M)` alone at 281 rungs, the square column `W(q)`
  alone at 392, both at 59, **neither at 1,528**" (L275-276).
- b15. V8's hidden hypothesis: "`d_0(y_m(Q)) <= klo_m(Q)` holds at **399,973 of 399,973 cells**, `Q =
  3..10^5`, `m = 1..4`" (L350). Measured.
- b16. V8's non-vacuity census: non-vacuous at "the cells `(y, m)` = (5; 2, 3, 4), (7; 1, 2, 3, 4), (11;
  4), (23; 3, 4) and **no rung `y >= 29`** for any `m <= 4`" (L353-354). Measured.
- b17. The straddling condition implies "a twin in `(q'^2, 1.216 q'^2 + q']`. Chained from one twin, that
  is infinitely many twins." (L489-493). By argument.
- b18. Implications between the forms: "B implies A; C is independent of both" (L216; argued L57-66).

## c. UNEXPLAINED REGULARITIES

- c1. The floor 4.625 is never undercut and `c_pre` never decreases at any rung `q' >= 23` to 19,997
  (L313-319). The document reduces its persistence to the straddling condition (E8) and gives no
  mechanism for that condition: "No mechanism separates it from the count." (L586).
- c2. The straddling ratio grows through the bands: minimum 4.00, 49.65, 198.2, 1,434, 9,500, 65,802
  (table L328-335). Filed "measurement with no structural content" (L590).
- c3. The straddling run is at least as long as the initial run at 24 rungs, "the last `q' = 487`"
  (L338-340); at the other 2,236 rungs "the twin gap across `q'^2` is shorter than the initial run"
  (L340-341). No mechanism given for why none occurs after 487.
- c4. `c_pre` is infinite from rung 1427 ("the initial run is the longest", L293). Filed "root question in
  disguise ... `F_pre < d_0`, a share statement" (L591-593).
- c5. Deep exceptions on the period are merges of order 2 to 4 only: "`J = 2` at 28, `J = 3` at 12, `J = 4`
  at 2" (L245-246). Filed "measurement with no structural content" (L590-591).
- c6. Section-run minimisers occur at `q' = 23, 137, 149, 197` and "none after 197" (L316-317). No
  mechanism beyond the prime-gap bound for the floor.
- c7. V8's frontier hypothesis is non-vacuous at no rung `y >= 29` (L354): "At every other rung in the
  measured range the turn is certified because no run as long as `c_m(Q)` exists in the prefix" (L356-358),
  the share form, marked ROOT (face A) (L508-510).
- c8. The minimum straddling ratio 6.727 at `q' = 31` "is also the maximum top-run share `tau = 0.0833` of
  valve_existence.md table 2" (L324-326). Stated as a coincidence of two extremes at one rung; no
  remark on why rung 31.

## d. OWNER'S WORDS

"Owner's predictions on the scorecard (from V9 and the brief)" (L172):

- d1. (O1) "new gears lengthen runs already present rather than create earlier ones" (L172-173; the
  parent's V9 sentence, also quoted L5-6: "and they stay the constants of every larger machine because
  new gears lengthen runs already present rather than create earlier ones"). Followed through as the
  whole branch. Result (L192): "**REFUTED on the period** (8 of 11 steps, merges of order 2-4 beyond
  `W(q)`); **a theorem on the prefix** (E7), with the square-column run the one that grows".
- d2. (O2) "below `q'^2/6` the new gear adds exactly its two home columns `+-u_{q'}`" (L174-175). Followed
  through. Result (L193): "**REFUTED**: `q' - u_{q'}` is the column of `5q'`; the set is E6's `N_1 u N_2`
  (twin column, square column)". (One of the two guessed columns, the home column, is in E6 as `N_1` when
  `(q', q'')` is twin; the other is replaced by the square column, L91-93.)
- d3. (O3) "what remains is `d_0 <= W` again" (L176-177). Followed through. Result (L194): "**REFUTED**:
  the initial run is excluded by the hypothesis; the residue is the straddling condition, a twin gap
  across `q'^2`".
- d4. "the brief's mechanism (b)" (the chain of the new gear through openings): "the merge law at work
  beyond the prefix, exactly where the brief's mechanism (b) expects it, and nowhere inside the prefix"
  (L259-260); "the 'chain' of the brief's mechanism (b) has length at most one at each of two places"
  (L431). Brief's author not stated beyond L172.
- d5. The parent's closing line "names this child: whether that sentence can be proved for the prefix's
  runs of length >= d_0, which by V8 would certify turns 1-4 of the valve for every Q" (L6-8). Result:
  "Turns 1-4 for all `Q` are therefore NOT certified by this branch" (L559).

## e. CLOSINGS

- e1. "Form B on the full period (the frontier monotone up the ladder): `R_min(6)` = 151 at m11 against 89
  at m13 (a `J = 2` merge at column 89); `R_min(6..9)` = 89/123 at m13 against 61 at m17; `R_min(6..11)` =
  61/118 at m17 against 59 at m19" (L571-573). Class (i).
- e2. "Form C on the full period and on the prefix: `c(m17) = 6.778 > c(m19) = 4.625`; `c_pre(17) = 10.6 >
  c_pre(19) = 5.364 > c_pre(23) = 4.625`" (L574-575). Class (i).
- e3. "The brief's 'two home columns `+-u_{q'}`': the column `q' - u_{q'}` holds `5q'`; at every one of the
  428 direct-sieve rungs the new set is `N_1 u N_2` of E6 and never contains it." (L576-577). Class (i)
  and (ii) (E6).
- e4. "'What remains is `d_0 <= W` again': the initial run is excluded by the hypothesis `L >= d_0` and E6
  shows the new gear reaches it only at its end; the residue is the straddling run." (L578-579). Class
  (ii).
- e5. "The chain law as the mechanism on the prefix: the new gear strikes at most two old openings in the
  whole prefix (E6), so no chain forms there" (L580-582). Class (ii).
- e6. "A proof of the straddling condition from the machine: by (R) it is a statement about twin gaps at
  prime squares; the frontier at rung `q` (`H_c(q)`) bounds `M`'s top run to `1/(c+1)` of the window but
  says nothing about the section's first run, which is new territory for every machine below `q'`. No
  mechanism separates it from the count." (L583-586). No refuting instance. Class (iii)/(iv).
- e7. The straddling condition: "So it is ROOT in the sense of face E (a local statement that over-asks)"
  (L496); "the straddling condition ROOT" (L565). Reason given: it implies infinitely many twins
  (L489-493). Class (iii).
- e8. "Forms A, B, C on the period DEAD (refuting instances 11->13 at `L = 6`, 13->17 at `L = 6`, 17->19 at
  `L = 6..17`, and 17->19 for C)" (L565-566). Class (i).
- e9. The branch's aim: "Turns 1-4 for all `Q` are therefore NOT certified by this branch, and the exact
  reason is not the initial run but the twin gap at `q'^2`" (L559-560). Class (iii) (rests on e7).
- e10. V8's certification above rung 23: "is the share form `F_pre(y) < c_m(Q)` ..., which
  valve_existence.md V7 already marks ROOT (face A)" (L508-510). Class (iii).
- e11. "measurement with no structural content (the band table of straddling ratios; the merge-order
  distribution of deep exceptions)" (L590-591). Class (iii)/(v).
- e12. "root question in disguise (the straddling condition at every rung; `c_pre` infinite from 1427, i.e.
  the initial run is the longest run of the prefix, which is `F_pre < d_0`, a share statement)"
  (L591-593). Class (iii)/(iv).
- e13. "genuinely open on the part alone: none" (L593). The part is closed with nothing left open; class
  (iii) for what remains (root) as above.
- e14. P3's clause: "19->23 has no exception at all (predicted at least one at every step from 13->17)"
  (L186). Class (i), with mechanism L261-263.
- e15. Pre-registered closing, written before any script ran: "So I expect the branch to end ROOT, with the
  exact reason being the twin gap at the square rather than `d_0 <= W`" (L125-126).
- e16. Node status: "Node R4.c.iii.a: FACT / ROOT, no CANDIDATE." (L566-567).

## f. LOOSE ENDS

- f1. "The formaliser's target from this branch is E6 (a statement about divisibility of `6k -+ 1` by `q'`
  below `q'^2`, kernel-sized) and E7 as its corollary on maximal runs." (L594-595). No record here of the
  formalisation.
- f2. "V8 needs the extra hypothesis `d_0(y_m(Q)) <= klo_m(Q)` ... But the theorem must say it." (L503-506).
  No record here that V8's statement was amended.
- f3. The straddling condition "For every prime `q' > 20,011`" (L471-473): left as ROOT.
- f4. The straddling run where the hypothesis does not reach it: "At the other 2,236 rungs the twin gap
  across `q'^2` is shorter than the initial run and the frontier says nothing about it." (L340-341).
- f5. m37, m41, m43 are scanned on `2^35` columns only ("2.8 %, 0.07 %, 0.0016 % of their periods",
  L223); "The `F - 1` values at m37..m43 are those seen inside `2^35` columns" (L246).
- f6. The square column `N_2` "is the column the 17->19 straddle and the 451 rider rungs run through"
  (L389-390): "rider rungs" is not defined or used elsewhere in this document.
- f7. As written, the count of full-period steps gated for E6 is "the 11 full-period steps" (L184), "11 of
  11 steps exact" (L247-248) and "the ten full-period steps" (L274).
- f8. E8 below 118: "For `q' < 118` the same holds with the interior section runs of the rung added to the
  proviso." (L457-458); those rungs are covered by the direct check of section 3(f), not by E8-a's bound.

## g. CONSTRUCTION ARGUMENTS

- g1. E6 (L74-84, proof L370-383): "a column `k <= W(q)` newly struck by `q'` has `q' | 6k -+ 1 =: n` with
  `n <= q'^2`; if `n = q' m` with `1 < m < q'` then `m` is coprime to 6 and its least prime factor `r`
  satisfies `5 <= r <= m < q'`, so `r <= q` and `M` already strikes `k`. So `m = 1` (the home column
  `h(q')`) or `m = q'` (the square column `W(q)`...)". Complete. Its limit: "None of this reaches beyond
  `W(q)`." (L112).
- g2. Why the guessed second column is not new (L91-93): "the column `q' - u_{q'}` (the other residue in
  `[1, q')`) holds the member `5q'` and is struck by gear 5". Complete.
- g3. The home column is new only at a twin (L377-383): "`q' - 2 > q` is impossible for a prime `q' - 2`
  since `q` is the largest prime below `q'`; so `q' = 5 (mod 6)` and `q' + 2` prime". Complete.
- g4. E7 (L401-410): "by E6 the only column of `[1, W(q) - 1]` blocked under `M + q'` and not under `M` is
  `d_0(M)` (when new), which is adjacent to the initial run `[1, d_0 - 1]`, so a run containing it
  contains column 1; hence every column of `R` is blocked under `M`." Complete; its one exception: "the
  run through the square column, which keeps its start and grows into the section" (L415).
- g5. Beyond the prefix (L112-116): "Beyond it `q'` has genuine fresh strikes (members `q' p` with
  `p >= q'` ...), the merge law acts with real chains, and a merge of several short runs of `M` at a low
  position can produce a run of length `L` before `M`'s first run of that length." Confirmed by the
  period table (L244-246); stops there (Forms A, B, C false on the period).
- g6. No chain on the prefix (L430-433): "E6 says a new gear strikes at most two old openings there, so
  the 'chain' ... has length at most one at each of two places, and neither fuses two runs of length
  `>= d_0`". Complete.
- g7. "the frontier's low staircase is inherited because the prefix is the twin-column set, which a new
  gear cannot touch except at its own twin and its own square" (L436-437). Complete (E6, E7).
- g8. Interior section runs (L105-110, L441-447): "A run of `M + q'` lying entirely in `(W(q), W(q')]` has
  start `x > W(q)` and length `L <= S(q')`, hence `x/L > W(q)/S(q') = (q'^2 - 1)/(q''^2 - q'^2)`."
  Completed by an outside prime-gap bound: "holds for every prime `q' >= 118` (Rohrbach-Weis 1964, prior
  art ...)" (L442-444).
- g9. The `d_0` identity (L282-284): "`6 d_0 - 1` is a prime above `q`, so `q' <= 6 d_0 - 1` and `h(q') =
  (q' -+ 1)/6 <= d_0`, with equality iff `q' = 6 d_0 - 1`". Complete.
- g10. E8 (L460-462): inherited runs by E7 and the `d_0` ladder, interior runs by E8-a, "Straddling: the
  proviso." This is the exact line where the induction stops.
- g11. What remains (L120-127, L469-499): "By (R) that run is the twin gap across `q'^2`, and '`x_s >= c
  L_s` at every rung' says the twin gap across every prime square is at most `1/c` of its position, which
  implies a twin above every prime square, i.e. the root." Stops at "The straddling condition" (L471-473)
  and "So it is ROOT in the sense of face E" (L496).
- g12. Why the machine does not give the straddling condition (L583-586): "the frontier at rung `q` ...
  bounds `M`'s top run to `1/(c+1)` of the window but says nothing about the section's first run, which
  is new territory for every machine below `q'`." Stops at "No mechanism separates it from the count."
- g13. Vacuity of the hypothesis (L483-486): "Since the initial run of `{5..q'}` has about `q'/6` columns
  and the straddling run in the measured range has at most 484 columns (`q' <= 20,011`), the hypothesis
  `L_s >= d_0(q')` fails at every rung above 487 in the measured range".
- g14. Form A's upper limit (L53-55): "for `L > F(M) - 1` the machine `M` has no run of that length and
  `R_min^M(L)` is undefined (the record grows), so no form of the statement can speak there."
- g15. Why C fails where A holds (L216-218): "the run that lowers the constant has a length `M`'s prefix
  never realised, `11 > F_pre(m17) = 5`, so no cell of A or B sees it".
- g16. Why 19 -> 23 has no exception (L261-263): "23 has no new column in `[1, 88]` (`(23, 25)` is not twin
  and `23^2 - 2 = 527 = 17 x 31`), and its deep merges all produce lengths 25..33 that m19 never had".
- g17. Why the constants stay (L516-520): "the runs `(13, 4)` and `(111, 24)` are inherited unchanged (E7)
  until `d_0` excludes them (rung 17 and rung 137 respectively), and nothing arriving later can go below
  4.625 except a straddling run, which is a twin gap at a prime square". Stops at the straddling run.
- g18. V8's hidden hypothesis (L503-506): "used silently where its proof passes from `x <= klo` to `6x - 1
  > y`"; "it is supplied by the induction it certifies (a twin in `(Q/2, Q]` is turn 1 at `Q/2`)".
- g19. The section-run decrease at 19 -> 23 (L313-315): the run `(111, 24)` "is interior to the section
  `(88, 140]` because the prime gap 19 -> 23 is large: `W(19)/S(23) = 88/52 = 1.69`".

---

# 4. research/proof/literature_increment.md (lines 1-367, whole file)

Header of the document: "Literature: is the increment statement in print?", "LITERATURE lane, round 33"
(L1-3). This document reports outside papers; the items below record what the document itself says about
them and how it marks its own verification (`[READ]`, `[ABSTRACT]`, `[SECONDARY]`, `[OEIS]`, L9-13).

## a. OBJECTS

- a1. The statement searched for: "the budget inequality `F(M + q') <= F(M) + q'` (alignment-rules 0,
  3.10, 4.2, 7)" (L3-4).
- a2. The project's `F`: "in *column* units (one column = the pair `6k-1, 6k+1`, i.e. six integers) and is
  the *realised* record of the twin sieve, whose teeth are pinned at `+-6^{-1} mod q`" (L15-17).
- a3. The published two-class object `h_2`: "in *integer* units and is a *maximum over all admissible
  class assignments*. So `F_bc(y) <= A072753(pi(y))` pointwise and `6 F ~ h_2` in scale." (L17-19);
  "`A288815(n) = 6 A072753(n) + 6 = h_2(n)`" (L156); `j_2(n)`, `h_2(n) = j_2(p_n#)` (L139).
- a4. The one-class increment statement: "`j(P_{k+1}) <= j(P_k) + p_{k+1}`" (L24).
- a5. `H(r) = max_{omega(n)=r} j(n)` and `H*(r) = max_{omega(n)=r, 2 not | n} j(n)` (L41).
- a6. `w(n)`: "the maximal length of an `S_n`-killing sieve and `S_n` = the first `n` **odd** primes"
  (L64-65).
- a7. `(S,k)`-killing sieve of length `z`: "a set of classes for `r - k` of the `r` primes of `S` such that
  all of `[1,z]` except a set `I` of `k` distinct integers is covered. **That is exactly the `k`-hole
  object.**" (L97-100).
- a8. The one-hole function (manager's addendum): "the longest stretch containing at most one integer
  coprime to `P_k`" (L92-93).
- a9. Volfson's windowed function: "`d(p_r^2 - 1)` = the maximum gap between consecutive members of the
  reduced residue system mod `p_r#` **restricted to the interval `[p_{r+1}, p_r^2 - 1]`** -- i.e. the
  *windowed* Jacobsthal function" (L238-240).
- a10. Erdos problem #689's object: "one class per prime with multiplicity two, not two classes per prime
  -- a different object" (L181-182).

## b. EXACT LAWS (as the document reports them, with its status marks)

- b1. Hajdu & Saradha 2012, Lemma 2.3: "`H(r) = max(H*(r), 2 H*(r-1))` for `r >= 2`". "`[READ]` Verdict:
  KNOWN theorem (the identity); the extension to all `r` is CONJECTURED" (L40-48).
- b2. Ziller 2019, Conjecture 3.2: "`H(k) < 2 * H(k-1)` for all `k >= 3`". "`[READ]` Verdict: CONJECTURED
  ... Verified for `k <= 43`." (L49-54).
- b3. Hajdu & Saradha 2012, Lemma 2.2: "`j(2m) = 2 j(m)` for odd `m`. `[READ]`" (L62-63).
- b4. Hagedorn 2009, Proposition 2.8: "`h(n+1) = 2 w(n) + 2`"; "`A048670(n) = 2 A072752(n) + 2` and
  `A058989(n) = 2 A072752(n) + 1`"; "Verdict: KNOWN theorem." (L64-70).
- b5. Ziller 2020, Proposition 1.6: "`h(k) >= 2 p_{k-1}` for `k > 1`, by CRT ... Verdict: KNOWN theorem"
  (L72-75).
- b6. One-class increment on the published table: "**`h(k+1) - h(k) <= p_{k+1}` holds at all 63 computable
  steps, `k = 1..63`, with no exception.**" (L82). Measured (arithmetic on OEIS A048670 b-file, 64 terms);
  ratio 0.667 at `k = 1`, 0.615 at `k = 5`, "0.13, 0.039 at the last two steps" (L83-84); "TESTED to
  `k = 64` with a factor 8-25 of room at the top" (L86-87).
- b7. The manager's one-hole identity: "the longest stretch containing at most one integer coprime to
  `P_k` equals `j(P_{k+1})`, and the two-hole stretch equals `j(P_{k+2})`, by parity, valid while `j(P_k)
  < 2 p_{k+1}` (through `k = 18`)" (L92-94). Status per the document: "the MECHANISM is a KNOWN theorem
  (Hagedorn 2009 Prop. 2.5 ...). The IDENTITY as the manager states it ... is NOT in print in that form.
  It is a corollary of Prop. 2.5 plus the parity argument" (L123-127). Validity range: "`h(18) = 132 <
  134 = 2 p_19`; fails at `k = 19`: `152 > 142`" (L115-116).
- b8. Hagedorn 2009, Proposition 2.5 (verbatim L100-102): an `S`-killing sieve of length `z` exists iff an
  `(S,k)`-killing sieve of length `z` exists for some `k`. `[READ]`.
- b9. The budget inequality on the published two-class maximum: "`24 - 10 = 14 > 13`. **The step `{5,7,11}
  -> {5,7,11,13}` violates `F(M+q') <= F(M) + q'` by exactly 1.** Every one of the other 17 computable
  steps (through `p = 73`) satisfies it." (L163-164). Arithmetic on OEIS A072753; exception count 1 of 18.
- b10. Realised against maximum: "`F_bc <= A072753` pointwise (`6, 10, 17, 24, 33, 42, 57, 87` against
  `10, 24, 31, 42, 60, 74, 94, 117` at `y = 11..37`)" (L168-170).
- b11. Ziller & Morack 2017a, Conjecture 6: "`h_2(n) < p_n^2 - p_n`"; Theorem 4.1: the conjectured bound
  "is sufficient for the truth of the Goldbach conjecture and of the infinitude of prime pairs for every
  even difference" (L195-200). "Verdict: the implication is a KNOWN theorem (ZM 2017 Thm 4.1); the bound
  it needs is CONJECTURED ..., verified at 21 values to `p = 73`." (L211-212). In project units: "exactly
  `F(y) < y^2/6` up to the linear term" (L207-208).
- b12. Mercer 2018, Theorem 1, Lemma 2, Corollaries 1 and 2 (L218-226): "Verdict: KNOWN theorem (Mercer
  2018)" (L232); Lemma 2 "is the project's kernel route verbatim" (L220).
- b13. Kanold via Mercer: a bound "`h(n) <= C p_n^{2-eps}` ... would lead to a short proof of Linnik's
  theorem and Dirichlet's theorem" (L233-235). "`[SECONDARY]` -- **unverified**" (L236).
- b14. Volfson 2022, Conjecture 2 "`d(p_r^2-1) <= 2 p_r + 1`" and Assertion 4 (L241-242). "Verdict:
  CONJECTURED by Volfson (2022), single-author unrefereed preprint ...; treat as low-weight." (L243-244).
- b15. The table of explicit constants (L250-259), eight bounds with source and verification mark;
  summary: "the only explicit constant in the whole one-class upper-bound literature that is anywhere
  near `p^2` is Costello-Watts's `0.2775 n^2 log n`, and it is proved only on `50 <= n <= 10^4`"
  (L261-262).
- b16. Ziller & Morack 2016, Remark 1.1: "`j(n_1 n_2) >= j(n_1)` and `j(n_1 n_2) >= j(n_2)` ... Monotone,
  **not** submultiplicative." `[READ]` (L299-301). "`j(n) = j(rad n)`" (L302).
- b17. Ziller 2020 crossover: "`2 p_{k-1} < h(k-1)` for `k > 18`, i.e. `h(k) > 2 p_k` for `k > 17`" "For
  all known values" (L113-114).
- b18. Cited from inside the project: "the counterfactual family (13-22% violate)" the budget inequality
  (alignment-rules 3.10 and section 5) (L172-173).

## c. UNEXPLAINED REGULARITIES

- c1. One-class additive increment: holds at 63 of 63 computable steps, with the ratio falling from 0.667
  to 0.039 (L82-86). "It is not a hard statement at the computed range; it is an unasked question."
  (L87-88). No mechanism given.
- c2. Two-class maximum: 17 of 18 computable steps satisfy the budget inequality; the single violation is
  by exactly 1 at the step adding 13 (L163-164). No mechanism given for the 17 or for the 1.
- c3. The realised record satisfies what the maximum violates: "it must use the actual teeth" (L172). The
  document states the conclusion; no mechanism for why the real teeth satisfy it.
- c4. Mercer's remark: "`(p_{k+1}^2 - 2)/(h(k)+1)` grows without bound" supported by "`11.13, 20.40,
  27.79, 30.44, 39.38, 48.72, 52.65, 59.44, 61.59, 71.15` at `k = 5, 10, ..., 50`" (L227-229).
  Conjectured in the source; no mechanism.
- c5. Hajdu-Saradha: "`H(r) = 2 H*(r-1)`" for all `r` occurring; "very much likely ... valid for all
  `r > 1`" (L42-44). Conjectured in the source.
- c6. `h(k) > 2 p_k` for `k > 17` "For all known values" (L113-114), the same threshold as the one-hole
  identity's validity range (L114-116).

## d. OWNER'S WORDS

None attributed to the owner. The document answers the manager:

- d1. The brief (L3-5): "find whether the statement the project needs ... is known, conjectured or provably
  hard in the published Jacobsthal literature, in either class count." Followed through; answer: "**No.
  In neither class count is the increment statement in print as a theorem, and in neither class count is
  it named as a conjecture.**" (L320-321).
- d2. "The manager's identity" (1e), quoted at L92-94 (see b7). Followed through; result: mechanism in
  print twice, statement in print zero times; "worth attributing that way rather than claiming as new"
  (L94-95, L126-127).

## e. CLOSINGS

- e1. Any proof of the budget inequality through "any two classes per prime": "the budget inequality is
  FALSE for the tooth-free (maximum) version of the object at a small step, so no proof of it can go
  through 'any two classes per prime' -- it must use the actual teeth." (L170-172). Refuting instance
  quoted: "`24 - 10 = 14 > 13`" (L163), from the published table OEIS A072753, with the project's own
  counterfactual family cited beside it (L173). Class (i).
- e2. An additive increment law for an arbitrary added prime: "adding the prime 2 to `m` increases `j` by
  `j(m)`, unboundedly more than `2`. Any additive increment conjecture must therefore be stated for the
  *primorial ladder from below*" (L305-308). Instance: `j(2m) = 2 j(m)`. Class (i)/(ii) (a published
  identity).
- e3. Transfer of Iwaniec's bound to two classes: "Iwaniec's route is the **linear (dimension-one)
  sieve** ..., and two classes per prime is a **dimension-two** sieve ... **The inference 'therefore
  Iwaniec does not transfer' is MINE, from the definition of the linear sieve; I found no author who
  states it.** Flagging it as such: **unverified as an attributed claim.**" (L277-284). Class (iii).
- e4. Costello-Watts as a discharge of Mercer's Corollary 2: "It does not; the range restriction is the
  whole difficulty." (L265-266). Class (iii) (no instance; the published range `50 <= n <= 10^4`).
- e5. The one-hole identity as new: "worth attributing that way rather than claiming as new" (L126-127).
  Class (iii) (outside names: Hagedorn Prop. 2.5, Haugland).
- e6. Ziller's `H(k) < 2 H(k-1)` as the needed law: "*far weaker* than what the project needs ... Nobody
  has conjectured the strong (additive) form." (L56-58). Closed as not the statement.
- e7. Hagedorn's `h(n+1) = 2 w(n) + 2` as an increment bound: "the increment from `h(n)` to `h(n+1)` is
  entirely absorbed into a *change of object* (halving by the prime 2), not bounded" (L70-71).
- e8. Erdos #689: "a different object ... Recorded so it is not mistaken for ours." (L181-183).
- e9. Volfson 2022: "treat as low-weight" (L244); "**I did not verify his values.**" (L246). Class (v):
  set aside without a refuting instance.
- e10. `j(mn) <= j(m) j(n)`: "**NOT FOUND in any source** ... I would treat it as folklore until it is"
  (L293-297).
- e11. Explicitly NOT closed: "*'an explicit constant below `1/6` in the two-class setting'* is not known
  to be out of reach; it is simply **unattempted**." (L285-286); "no author says otherwise" (L347).

## f. LOOSE ENDS

- f1. "Action for the project: this must be cited wherever the route is stated." (ZM 2017 Theorem 4.1)
  (L213).
- f2. Volfson's windowed record: "Worth a look by whoever owns the window measurements; **I did not verify
  his values.**" (L246); "he reports values to `4561#`" (L245).
- f3. The caveat on the conjecture's form: "That caveat is not stated anywhere in the literature and the
  project should state it when it writes the conjecture down." (L308-310).
- f4. "If the project has seen it stated somewhere [`j(mn) <= j(m) j(n)`], that source should be produced"
  (L296).
- f5. Unobtained or partly read sources: Kanold "**unverified**, I did not obtain Kanold's paper" (L236);
  "the OeisWiki Jacobsthal page (HTTP 403, **not obtained**)" (L295); Ziller & Morack 2017b "`[ABSTRACT +
  WebFetch summary]`" (L142); Iwaniec 1978 "`[ABSTRACT]`" (L256).
- f6. The one-class additive increment as a statement: "it has never been written down by anyone ... it is
  an unasked question" (L87-88). Nothing later in this document takes it up.
- f7. The one-hole function "as a *named function with computed values*" is "Not found anywhere"
  (L117-119).
- f8. An explicit constant below `1/6` in the two-class setting: "unattempted" (L286); "There is no
  published upper bound on `h_2(n)` at all." (L275).
- f9. Erdos's weakened covering ("*all except `o(y/log y)`* of the integers in `[1,y]` are covered"),
  "the `h`-hole family of item (1e) in asymptotic dress, and is likewise open with no bound" (L183-186).

## g. CONSTRUCTION ARGUMENTS

- g1. Realised against maximum (L15-19): `F` is the realised record with pinned teeth, `h_2` the maximum
  over all class assignments, "So `F_bc(y) <= A072753(pi(y))` pointwise". Complete as stated.
- g2. The proof must use the teeth (L170-172): "the budget inequality is FALSE for the tooth-free
  (maximum) version of the object at a small step, so no proof of it can go through 'any two classes per
  prime' -- it must use the actual teeth." Stops there; no argument for what the teeth supply.
- g3. Holes for primes (L102-104): "The proof of `(<=)` is one line: the `k` unused primes are assigned
  one hole each. So *`k` holes bought with `k` fewer primes = no holes with all primes*".
- g4. Parity (L110-112): "a maximal run has both endpoints coprime, so `h` is even, so the run halves to
  an odd-prime covering". Validity stops at `k = 18` ("fails at `k = 19`: `152 > 142`", L116).
- g5. Adding the prime 2 (L303-308): `j(2m) = 2 j(m)` "increases `j` by `j(m)`, unboundedly more than `2`.
  Any additive increment conjecture must therefore be stated for the *primorial ladder from below*".
- g6. Units (L207-208): "`h_2 ~ 6F`, so `h_2(n) < p_n^2 - p_n` is `F < (p_n^2 - p_n)/6`, i.e. **exactly
  `F(y) < y^2/6` up to the linear term.**"
- g7. Dimension (L277-284): "two classes per prime is a **dimension-two** sieve, `prod (1 - 2/p) ~
  C/(log x)^2`", against Iwaniec's linear sieve. Stops at the reader's own flag: "unverified as an
  attributed claim".
- g8. Costello-Watts (L263-266): "`0.2775 n^2 log n` with `p_n ~ n log n` is `~ 0.2775 p_n^2 / log p_n`,
  which is `o(p_n^2)` -- so *if* Costello-Watts held for all `n` it would already discharge Mercer's
  Corollary 2". Stops at "It does not; the range restriction is the whole difficulty."

---

# 5. research/proof/location_rules.md (lines 1-62, whole file)

Header of the document: "Location rules for the gap: the candidates and their failures (manager,
2026-09-11)" (L1).

## a. OBJECTS

- a1. Column: "Column k = the slot (6k - 1, 6k + 1)" (L15).
- a2. Finer section: "For consecutive primes p < p' the finer section is the columns k with p^2 <= 6k - 1
  and 6k + 1 < p'^2" (L15-16).
- a3. Candidate: "A candidate names one column of the section from p and p' alone; it succeeds when that
  column is a twin." (L17-18).
- a4. The nine candidates (L18-24): "the first column after the square (sq1)"; "the first column after the
  square at an offset blind to the small gears 5, 7, 11, 13 below p (sqblind ...)"; "the section's middle
  column (mid) and the column of the midpoint of the squares (midsq)"; "the columns holding p p' - 2 and
  p p' + 2 (prod_lo, prod_hi: the mirror axis of the two gears at radius 1)"; "their neighbours
  (mirror_lo, mirror_hi)"; "the previous section's first-twin offset reused (twinoff)".
- a5. Blind offset: "blind at offset i iff -6i and 2 - 6i are both non-squares mod g" (L20-21).
- a6. `L_1(p)`: "The first-twin offset above the square" (L40; L10).
- a7. A location rule for the GAP: "a single column of a section, named from the primes at or below the
  cut, that is a twin in every section" (L7-8).
- a8. The composites' location rule (cited, D3): "every composite n = g . m = g^2 + g (m - g), g its least
  prime factor, m open under the gears below g" (L5-6).

## b. EXACT LAWS

- b1. The composites' location rule: "exact and on record (origin_mechanic.md D3 ...; each gear's new
  strikes begin at its square, kernel OneStepE.new_iff)" (L4-7).
- b2. Candidate results, N = 10^6, 165 sections (table L28-38): successes sq1 1, sqblind 1, mid 4, midsq 4,
  prod_lo 8, prod_hi 5, mirror_lo 9, mirror_hi 10, twinoff 17; first failures (7, 11, 9), (7, 11, none
  blind), (5, 7, 6), (5, 7, 6), (13, 17, 36), (5, 7, 6), (5, 7, 4), (7, 11, 14), (7, 11, 9). Measured;
  "N = 10^5 with 62 sections gives the same first failures" (L26).
- b3. "The first-twin offset above the square, L_1(p), is blind to the small gears in 1 of 165 sections."
  (L40-41). Measured.
- b4. "L_1 at p = 5 .. 53: 1, 2, 3, 2, 4, 10, 7, 3, 10, 10, 3, 4, 5, 27." (L41). Measured.
- b5. Script validation: "the first-twin offsets L_1(p) at p = 11, 13, 17 reproduce
  first_realisation.md's ratios 0.375, 0.100, 0.333 exactly" (L10-11).

## c. UNEXPLAINED REGULARITIES

- c1. The success fractions range over a factor of 17 across candidates (0.006 for sq1 and sqblind, 0.103
  for twinoff; L30-38). The document reads all of them as "the twin density at these scales, i.e. what a
  column chosen with no information about the section would give" (L46-47); no density figure is given
  to compare each candidate against, and no mechanism for why sq1 and sqblind succeed once in 165.
- c2. The `L_1` sequence 1, 2, 3, 2, 4, 10, 7, 3, 10, 10, 3, 4, 5, 27 (L41): listed, no rule given.
- c3. twinoff (the previous section's first-twin offset reused) succeeds at 17 of 165 (L38), the highest;
  read as "a guess informed by one section back" (L47-48). No mechanism.

## d. OWNER'S WORDS

- d1. "Owner's direction: 'we need location rules ... the composites are located offset to their prime /
  square factors.'" (L3-4). Followed through as: nine candidate columns named from p and p' and tested on
  165 sections. What happened: "No candidate is a location rule: every one fails at a section with
  p <= 13" (L45); verdict "FACT, not a route: the composites are located exactly (D3); the gap is not
  located by any rule built from the lower primes' positions that was tested; the fractions are chance."
  (L61-62).

## e. CLOSINGS

- e1. Each of the nine candidates: closed by its first failing section, quoted in the table (L30-38), e.g.
  sq1 "(7, 11, 9)", prod_lo "(13, 17, 36)", twinoff "(7, 11, 9)". Class (i).
- e2. "The containment idea (the first twin sits at a small-gear-blind offset) is refuted at 164 of 165."
  (L48-49). Class (i).
- e3. "the success fractions (0.6% to 10%) are the twin density at these scales" (L45-47); "the fractions
  are chance" (L62). Class (iv).
- e4. "The obstruction, stated once: ... a name that does not depend on those residues cannot avoid them,
  and a name that does is the CRT computation, i.e. the sieve. This is Part IV.4's demand read as
  position: no location rule for the gap exists on the record" (L51-56). Class (iii) (closed by the names
  CRT and "the sieve"; no refuting instance for a residue-dependent name).
- e5. The line as a whole: "FACT, not a route" (L61). Rests on e1 to e4.

## f. LOOSE ENDS

- f1. The verdict is limited to rules "that was tested" (L62): nine candidates; no further candidates are
  listed and no "next" is given.
- f2. "the composites' exact location rule (every dilate explicit) does not yield one for the complement"
  (L56-57): stated; no argument beyond the obstruction paragraph.

## g. CONSTRUCTION ARGUMENTS

- g1. The composites are located (L4-7): "every composite n = g . m = g^2 + g (m - g), g its least prime
  factor, m open under the gears below g; each gear's new strikes begin at its square". Complete (kernel
  cited for the square origin).
- g2. The obstruction (L51-55): "a column named from the primes at or below p is a fixed position in the
  section, and the section's strikers include every gear up to p, each of whose dilates lands at
  positions set by residues of the named column modulo that gear; a name that does not depend on those
  residues cannot avoid them, and a name that does is the CRT computation, i.e. the sieve." The exact
  line where it stops: "a name that does is the CRT computation, i.e. the sieve" (L54-55).
- g3. "a rule for the finer sections is a rule for the construction's sections, which are unions of them"
  (L16-17).

---

# 6. research/proof/locator.md (lines 1-356, whole file)

Header of the document: "The locator: a fixed column after every square (owner, 2026-09-13: 'we just need
one location')" (L1). "Came out of the walk network (walk_network.md): the only columns the anchor
families knew open to every gear were the columns two after a square, (g^2 + 10, g^2 + 12), at g = 13, 97,
379." (L3-5).

## a. OBJECTS

- a1. The offset column: "Column offset i after the square g^2 is the column (g^2 - 2 + 6i, g^2 + 6i)."
  (L9).
- a2. The blind classes: "i = 5, 10, 12, 17 (mod 35), the blind classes" (L13).
- a3. Blind gear for an offset: "a gear for which neither value is a quadratic residue never strikes that
  offset from any square: a blind gear for the offset" (L19-20).
- a4. The located twin and hit gears: "For machine q the located twin is the offset-i column after g^2 for
  a gear g with sqrt(q) < g <= q (so that g^2 lies in the window)." (L36-37); "the hit gears" (L51).
- a5. Steps of the locator: "gears tried from just above sqrt(q) upward until the candidate column after
  the square is a twin" (L79-80).
- a6. The independence prediction: "sum over gears g in the window of the product over gears h < g of
  (1 - roots_h / (h - 1)), roots_h the nonzero square roots of -(6i - 2) and -6i mod h" (L85-88).
- a7. The locator field: "docs/locator_field.html (rows gears h, columns the natural numbers m, row h
  painted where h strikes the candidate after m^2; the purple box (sqrt q, q])" and "the field kind
  `locator:i`" in the explorer (L114-118).
- a8. Twins proved by the rules alone: "the candidate after g^2 is a twin by construction when every gear
  below its square root is excluded by class (5, 7), blind for the offset, or has g outside its teeth,
  and g itself does not divide 6i - 2 or 6i" (L153-155); "self-striking g" (L157).
- a9. The start pair (5, 7) in the walk sense: "the first column of the machine's own line, struck by 5
  and 7 themselves, open to every other gear; the anchor every killed column carries its killer 5 or 7
  onto" (L171-173).
- a10. Rule walk: "stepwise rules that pick the next anchor, no search, no pre-checking of landings,
  certification afterwards" (L179-180); "rules are small functions returning the next axis; the landing
  is certified after the walk" (L181).
- a11. The sub-machine: "the gears up to sqrt q (the sub-machine)" (L195-196).
- a12. THE RULE THAT WORKS: "Take the first gear g above sqrt q whose classes mod the sub-machine's gears
  avoid their teeth for offset 10; flip from (5, 7) onto the column (g^2 + 58, g^2 + 60). One flip."
  (L196-198).
- a13. The direct construction: "g = the first prime above sqrt q (the first square in the window); i =
  the smallest offset the strike law allows against the gears below g ...; land on (g^2 + 6i - 2, g^2 +
  6i). No search over g, no check of the landing" (L223-227).
- a14. The zone: "(g^2, g g')", g' the next prime (L234-235, L241-242).
- a15. Real mirror axis and flip: "Axis k M, flip n -> 2 k M - n - 2 (columns to columns since 6 divides
  M)" (L254); "home (-1, 1), open to every gear" (L257).
- a16. Multi-step walk and `A`: "the alternating sum of the axes (last axis positive)" (L288-290).
- a17. Carrying many gears: "Effective axis A = k P_m, P_m the product of the first m gears" (L319).
- a18. The m-line: "From home the landing family is (12 m - 1, 12 m + 1) ... The m-line field: rows the
  gears, columns m."; "record R(q): longest struck run of m below q^2/12" (L338-343).

## b. EXACT LAWS

- b1. Class rules for 5, 7 and g (L11-15): "open to 5 for every g iff i = 0 or 2 (mod 5), since g^2 is 1
  or 4 mod 5; open to 7 for every g iff i = 3 or 5 (mod 7), since g^2 is 1, 2 or 4 mod 7; both: i = 5,
  10, 12, 17 (mod 35) ...; open to g itself for g > 6i". Stated "By class alone"; no kernel name.
- b2. The strike law: "For any other gear h the column is struck iff g^2 = -(6i - 2) or g^2 = -6i (mod
  h). So each gear strikes the offset-i column of at most four residue classes of g mod h" (L17-19).
  Residue form: "gear h strikes the offset-i candidate after g^2 iff h divides r^2 + 6i - 2 or r^2 + 6i
  (g^2 = r^2 mod h); checked exhaustively, 45,150 cases on g to 2000, 0 violations" (L203-205). "exact"
  (L71).
- b3. The blind-gear law: "gears with neither a residue never strike it" (L73); "The offset construction
  and the blind-gear law are exact and were not on the tree" (L71).
- b4. Blind gears across offsets: "as i runs mod h, gear h is blind for (h - 1)/4 offset classes when h =
  1 mod 8, (h - 3)/4 when h = 3 or 7 mod 8, (h - 5)/4 when h = 5 mod 8 (the count of non-residue pairs at
  distance 2; checked to 2100, e.g. 13: 2, 17: 4, 101: 24, 401: 100, 1009: 252)" (L130-133). Called
  "exact"; status as written: checked to 2100.
- b5. "No gear is blind on a whole class i = c mod 35 (checked for c = 5, 10, 12, 17 to 2100)" (L134-135).
  Measured.
- b6. Located twin per machine, q from 11 to 20000 (table L39-45): offset 2 "2259 of 2259", offset 5 "2258
  (none at q = 7)", offset 10 "2259 of 2259", offset 12 "2258 (none at q = 7)", offset 17 "2259 of 2259".
  "Over the five offsets together no machine from 11 to 20000 lacks a located twin." (L47). Measured.
- b7. Chain under squaring: "the hit gears form a chain under squaring (each next hit is below the square
  of the previous one)" (L51-52); "largest ratio of consecutive hits" 7.46, 3.31, 1.63, 2.68, 1.86 (L41-
  45). Measured to 20000.
- b8. Steps: "offset 2: min 1, median 5, mean 6.9, max 19 (q = 173); offset 10: median 2, max 6; offset
  17: median 2, max 8; any of the five offsets: median 1, max 2" (L80-82). Measured, 2258 machines.
- b9. Independence test (table L90-97): expected / actual ratio 0.76, 1.01, 0.80, 0.69, 0.68, 0.89 (offset
  2) and 0.90, 0.81, 0.89, 0.79, 0.77, 0.81 (offset 10) at q = 101 to 19997; "The ratio holds near 0.8
  with no drift" (L99). Measured.
- b10. For `g > 3i`: "the candidate column after g^2 lies below the next square, so it is a twin iff it is
  open to the gears up to g" (L104-105). By argument.
- b11. Field rows: "Every row is periodic in m with period h and mirror-symmetric about every multiple of
  h (teeth in pairs r, h - r)" (L123-124). Read off the field.
- b12. Teeth per gear (gears to 3000, offset 10): "none 24.3%, two 52.6%, four 22.7%, mean 1.96; the same
  at every offset tried" (L125-126). Measured.
- b13. Twins proved by the rules alone (table L157-163), e.g. offset 10: "(107, 109), (179, 181), (227,
  229), (347, 349), (419, 421) for g = 7, 11, 13, 17, 19"; "the first strike anywhere is 19 on the
  candidate after 23^2" (L167).
- b14. Rule walks, machines succeeded of 426 to 3000 (L184-188): ladder at offset 2 / 10 / 17: 15 / 203 /
  129; top gear's square 71; square axes 8; Tower-of-Hanoi 78; blind hops at offset 5 / 10: 94 / 186;
  ladder avoiding teeth up to B at offset 10: "B = 13: 203, B = 31: 382, B = 101: 426 of 426". Measured.
- b15. THE RULE THAT WORKS: "Succeeds on 2253 of 2258 machines; the 5 failures are q = 11 .. 23, where g =
  5 and 5 divides its own candidate" (L198-199); "there were 2546 gears the rule never consulted, over
  1211 machines; none of them struck the landing" (L200-201). Measured, 11 to 20000.
- b16. The gap law: "For a gear h just below g the residue is the gap d = g - h, so h can strike only if h
  divides d^2 + 58 or d^2 + 60, which needs h <= d^2 + 60" (L206-208); "1208 of the 2546 were small
  enough to be allowed by the bound; 0 divided" (L209-210).
- b17. The direct construction: "Result, machines 11 to 20000: 2258 of 2258, offset at most 27 columns,
  mean 8.3." (L229). Measured.
- b18. The zone lemma: "A number in (g^2, g g'), g' the next prime, with no prime factor below g is prime
  ... So every column in (g^2, g g') that the gears below g miss, and that g itself misses, is a twin:
  checked exhaustively, 8194 such columns for g to 1500, 0 exceptions." (L234-238). By argument, checked.
  "The zone has g (g' - g) / 6 columns, at least g / 3." (L242-243).
- b19. Mirror flip law: "The pattern of the gears in S repeats with period M and is symmetric about 0,
  hence about every multiple of M, so the flip carries the openness of every gear in S." (L254-256);
  "The remaining gears h ... strike that landing iff k = -(2M)^-1 or +(2M)^-1 (mod h)" (L259-260);
  "Exact: if such a k exists the landing is a twin" (L262).
- b20. Mirror walk results, machines 11 to 5000 (table L265-270): S = {2,3}: 665 of 665; {2,3,5}: 665 of
  665; {2,3,5,7}: 661 of 665; {2,3,5,7,11}: 645 of 665; "landings not twins" 0 in all four. Measured.
- b21. The composition law: "exact (3000 random walks of 1 to 5 flips, 0 violations): the walk from n ends
  at 2A - n - 2 after an odd number of flips and at n + 2A after an even number, where A is the
  alternating sum of the axes ... A slide by 2A and a reflection about A both carry exactly the gears
  dividing A." (L288-291).
- b22. "Multi-step walks reach exactly the landings one flip reaches, with A now any multiple of 6"
  (L298-299); two-step rule: "Machines 11 to 5000: 665 of 665 landings are twins" (L303-304).
- b23. Carrying many gears: "Every largest-m landing is a twin (0 failures). The mirrors can carry only
  the gears whose primorial stays below q^2 / 2: m grows like the number of primes up to about 2 ln q"
  (L332-333); table L323-330.
- b24. The m-line: "gear h strikes m iff m = -+12^-1 (mod h): two teeth per gear, symmetric about the
  multiples of h" (L339-340); table L343-350: 12 R / q^2 = 0.40, 0.16, 0.051, 0.0060, 0.0023, 0.0004 at q
  = 11 to 3001. Measured ("Exact on the m-line to q^2 / 12").
- b25. Mean classes removed per gear by offset: 1.89, 2.05, 1.64, 2.00, 1.86 at i = 2, 5, 10, 12, 17
  ("the twin sieve on a column removes 2") (table L26-32).
- b26. The two sieves side by side at offset 10 (table L140-145): locator survivors 12 (0.545), 18
  (0.321), 37 (0.234), 63 (0.152) of the primes in (sqrt q, q]; twin survivors 0.119, 0.073, 0.049, 0.036
  of the columns in (q, q^2].

## c. UNEXPLAINED REGULARITIES

- c1. Every machine from 11 to 20000 has a located twin at offsets 2, 10, 17 (2259 of 2259) and over the
  five offsets together (L41-47). The document: "What is not [closed form]: that some gear between sqrt(q)
  and q has the column open to every remaining gear." (L59-60).
- c2. The hit gears chain under squaring at every offset to 20000 (L51-53). Read as "the same shape as
  step 8"; no mechanism.
- c3. The independence ratio "holds near 0.8 with no drift" (L99; values 0.68 to 1.01). Attributed by
  name: "the usual truncation effect of a product over all gears below g (the Mertens constant), not a
  conspiracy" (L101-102); not derived in the document.
- c4. The unconsulted gears: 2546 gears never consulted, 0 struck the landing; of the 1208 "small enough
  to be allowed by the bound; 0 divided" (L200-201, L209-210). The gap law covers the other 1338; for the
  1208 the document says only "(in range, never)" (L217).
- c5. The direct construction lands inside the zone at 2258 of 2258 machines, "largest ratio to the zone
  0.82, at q = 53; mean 0.20" (L229, L238-239). No mechanism for an allowed offset always existing inside
  the zone; left as the termination statement (L241-242).
- c6. The ladder with a tooth bound: "B = 13: 203, B = 31: 382, B = 101: 426 of 426" (L188), and the
  sub-machine rule 2253 of 2258 (L198). The document gives the gap law for gears just below g; no
  statement of why consulting up to sqrt q suffices beyond the measured range.
- c7. Mirror walks: every machine 11 to 5000 has a landing for S = {2,3} and {2,3,5} (665 of 665), "To
  20000 ... every machine has a landing" (L272); "The landing sits just above q (a fraction of a percent
  into the window on average)" (L273). No mechanism for the existence of k.
- c8. "any of the five offsets: median 1, max 2" steps (L82). No mechanism.
- c9. The m-line record's share of the window "falls from 0.40 at q = 11 to 0.0004 at q = 3001" (L352-353).
  Read as "step 8 in run form"; no mechanism.
- c10. Teeth per gear 24.3% / 52.6% / 22.7% "the same at every offset tried" (L125-126). The blind quarter
  is given by the h mod 8 count (L130-133); the "four" quarter is stated ("a quarter doubled", L127)
  without a formula.
- c11. In the side-by-side table the locator survivor share among its candidates is 4.2 to 4.8 times the
  twin survivor share at each q (0.545 / 0.119, 0.321 / 0.073, 0.234 / 0.049, 0.152 / 0.036; L142-145).
  The ratio is not remarked on.
- c12. "Walks that carry knowledge (square axes, Hanoi) do worse than one flip: 5 and 7 strike their
  landings at full rate." (L192-193): 8 and 78 of 426 against 203 for the offset-10 ladder. Reason given
  in one clause only.

## d. OWNER'S WORDS

- d1. Title, "owner, 2026-09-13: 'we just need one location'" (L1). Followed through: the offset column
  after every square built as the locator; result: at offsets 2, 10, 17 every machine 11 to 20000 has a
  located twin (L41-45); placed as "the location buys structure (a formula for where to look, gears that
  cannot interfere) and not density" (L61-62).
- d2. "Steps, and the independence test (owner, 2026-09-13)" (L77). Followed through: steps measured
  (L79-83); independence test "ratio holds near 0.8 with no drift" (L99).
- d3. "In the fields (owner: look in the fields; go ahead with the work; 2026-09-13)" (L112). Followed
  through: docs/locator_field.html and field kind `locator:i` built (L114-118); read off: row period and
  mirrors, teeth per gear, the exact blind count by h mod 8, "No gear is blind on a whole class i = c mod
  35" (L123-136).
- d4. "The start of the chain (owner: what do we know about the start pair; 2026-09-13)" (L151). Followed
  through: the table of twins proved by the rules alone (L157-163) and the description of (5, 7)
  (L171-175).
- d5. "Owner: a walk proven needs stepwise rules that pick the next anchor, no search, no pre-checking of
  landings, certification afterwards." (L179-180). Followed through: rule_walk.py; eleven rule variants
  measured (L184-188); "THE RULE THAT WORKS" 2253 of 2258 (L195-199); termination reduced to statements
  (i) and (ii) "on the prime line near sqrt q" (L214-218). Those two statements are not proved here.
- d6. "The direct construction: squares and roots, no search (owner's guess, 2026-09-13)"; "Owner: anchor
  decisions tied to squares and roots, plus a start rule, should navigate straight to an open twin."
  (L220-223). Followed through: built; "2258 of 2258, offset at most 27 columns, mean 8.3. The start pair
  does not enter the location" (L229-230); zone lemma given (L233-239); termination left as one line
  (L241-245).
- d7. "The walk on real mirror axes (owner's correction, 2026-09-13)"; "Owner: an axis must be an actual
  mirror of a gear combination, a multiple of M = the product of the chosen gears (2, 3 mirror at 6; 2,
  3, 5 at 30; 2, 3, 11 at 66); no offsets; the mirror is a property of the combined gears, not a word for
  flipping." (L247-251). Followed through: true_mirror_walk.py; 665 of 665 landings for {2,3} and
  {2,3,5}, 0 landings not twins (L265-270); "Termination = the existence of k ... That is the twin sieve
  on the multiples of M, the S gears removed from it by the mirror." (L279-281).
- d8. "Multi-step walks on real mirror axes (owner: do it; 2026-09-13)" (L283). Followed through:
  multi_mirror_walk.py; composition law; "Multi-step walks reach exactly the landings one flip reaches"
  (L298-299); 665 of 665 (L303-304).
- d9. "Carrying many gears, and the termination statement on the m-line (owner: both; 2026-09-13)" (L315).
  Followed through: carry_many.py and mline_records.py; "carrying more gears buys nothing but a landing
  higher in the window and fewer multiples to choose from" (L335-336); m-line table and "This is step 8
  in run form on the m-line" (L354).

## e. CLOSINGS

- e1. "Honest placing" (L55-67): "the location buys structure ... and not density. Prior-art line: twins
  of the form (g^2 + a, g^2 + a + 2) with g prime are primes in quadratic polynomials (Bunyakovsky,
  Hardy-Littlewood conjecture F); no case of a quadratic polynomial taking prime values infinitely often
  is proved. The locator turns 'a twin in the window' into 'a hit gear below q above sqrt(q)', and the hit
  gears' own chain under squaring is the same statement one level down." No refuting instance. Class
  (iii) (outside names) with (iv) ("the same density as the twin sieve on a column").
- e2. The independence test: "nothing in the counts points at a structure beyond the classes. The constant
  below 1 is the usual truncation effect ... (the Mertens constant), not a conspiracy." (L99-102). Class
  (iv) with (iii).
- e3. "'A hit gear in (sqrt q, q]' is the Bertrand-shaped statement for that second sieve." (L109-110).
  Class (iii).
- e4. The residue-blind rules: "Failures of the residue-blind rules are exactly the teeth of named gears,
  in blocks (... all machines between 23^2 and 29^2 fail at offset 10 because 29 divides 58)" (L190-192).
  Class (i).
- e5. Knowledge-carrying walks: "Walks that carry knowledge (square axes, Hanoi) do worse than one flip: 5
  and 7 strike their landings at full rate." (L192-193); counts 8 and 78 of 426 (L185-186). Class (i).
- e6. The mirror walk's termination: "That is the twin sieve on the multiples of M, the S gears removed
  from it by the mirror." (L280-281). Class (iii).
- e7. Multi-step walks: "Multi-step walks reach exactly the landings one flip reaches" (L298-299); "The
  multi-step form changes the route and the carried set, not the landing family." (L312-313). Class (ii)
  (the composition law, checked on 3000 walks with 0 violations).
- e8. Carrying many gears: "The roots do nearly all the work at every size; carrying more gears buys
  nothing but a landing higher in the window and fewer multiples to choose from." (L334-336). Class
  (i)/(ii) (table L323-330; the primorial bound).
- e9. The m-line termination: "This is step 8 in run form on the m-line (R(q) below the window), the twin
  machine with teeth -+12^-1 instead of -+6^-1: the same object, half the columns, the same margin."
  (L354-356). Class (iii) ("the same object").
- e10. The start pair: "The start pair does not enter the location (a one-flip walk from any start lands
  on the same column and differs only in what it carries)." (L229-231). Closed by statement; no instance.
- e11. Stepwise tracking of carried gears: "undercounts it: in 2062 of 3000 walks the end was certified
  for gears no single flip carried" (L293-295). Class (i).

## f. LOOSE ENDS

- f1. Termination of the rule walk: "(i) a prime g above sqrt q avoiding the sub-machine's teeth exists
  within a gap d of sqrt q with d^2 + 60 below the smallest unconsulted gear (in range d <= 20); (ii) no
  unconsulted gear divides d^2 + 58 or d^2 + 60 (in range, never). Both are statements on the prime line
  near sqrt q, not on the window." (L214-218). The next section changes construction; neither statement
  is taken up again in this document.
- f2. Termination of the direct construction: "in the zone (g^2, g g') after the first square above q, the
  wheel of the gears below g leaves a column open." (L241-242). The section ends at "Gears with r_h^2 +
  6i < h for every i in the zone cannot strike at all (the gears just below g)." (L245); the next section
  is the owner's correction to real mirror axes.
- f3. Termination of the mirror walks: "Termination = the existence of k" (L279); "among the multiples of
  6 with 2A in (q, q^2], some A avoids two classes mod every gear up to q not dividing A" (L310-312).
- f4. The m-line: "The walk terminates for q as long as R(q) is below the window length" (L352): tabulated
  to q = 3001 only.
- f5. "A hit gear in (sqrt q, q]" for the second sieve (L109-110) and "the hit gears' own chain under
  squaring is the same statement one level down" (L66-67).
- f6. "To 20000 with S = {2, 3} and {2, 3, 5}: every machine has a landing (see the run line in the log)."
  (L272-273): the numbers are not written into this document.
- f7. The blind-gear count by h mod 8 is called "exact" and "checked to 2100" (L130-133); no proof is
  written. No kernel or proved/measured status line is given anywhere in this document for the strike
  law, the blind-gear law, the zone lemma or the composition law.
- f8. "This is the caustic law (e = s h - r^2) read at a fixed offset." (L206): named, not developed here.
- f9. As written: the machine range is "Primes q from 11 to 20000 (2259 machines)" (L37) while offsets 5
  and 12 read "2258 (none at q = 7)" (L42, L44) and the steps and rule walks use "2258 machines, q = 11
  .. 20000" (L80, L182); "Cutoffs 2 sqrt q and q give the same result (2253, 2256)" (L199).

## g. CONSTRUCTION ARGUMENTS

- g1. 5 and 7 excluded by class (L11-14): "open to 5 for every g iff i = 0 or 2 (mod 5), since g^2 is 1 or
  4 mod 5; open to 7 for every g iff i = 3 or 5 (mod 7), since g^2 is 1, 2 or 4 mod 7". Complete.
- g2. At most four classes per gear, and blind gears (L17-22): "each gear strikes the offset-i column of
  at most four residue classes of g mod h (the square roots of those two values), and a gear for which
  neither value is a quadratic residue never strikes that offset from any square". Stops at: "What is
  not: that some gear between sqrt(q) and q has the column open to every remaining gear. That is a sieve
  on the gear line with about two classes removed per gear" (L59-61).
- g3. The candidate inside machine g's own top layer (L104-110): "for g > 3i the candidate column after
  g^2 lies below the next square, so it is a twin iff it is open to the gears up to g ... The hit gears
  are the survivors of a sieve on the prime line ..., as the primes are the survivors of a sieve on the
  number line". Stops at "'A hit gear in (sqrt q, q]' is the Bertrand-shaped statement for that second
  sieve."
- g4. Twins by the rules alone (L153-155, L165-169): "Offset 10 is the richest start because 7, 11 and 13
  are blind for it: for g up to 19 no gear below the square root can act at all, so the first five
  candidates are twins by the rules". Stops at "from 23 on the surviving g are the survivors of the
  second sieve."
- g5. Why residue-blind rules fail in blocks (L190-192): "every machine sharing its first gear above sqrt
  q shares its fate; all machines between 23^2 and 29^2 fail at offset 10 because 29 divides 58".
- g6. Why the unconsulted gears cannot strike (L203-210): "For a gear h just below g the residue is the
  gap d = g - h, so h can strike only if h divides d^2 + 58 or d^2 + 60, which needs h <= d^2 + 60; the
  gaps in range are at most 20, so the numbers to divide are at most 460". Stops at "(1208 of the 2546
  were small enough to be allowed by the bound; 0 divided)" and the two termination statements (L214-
  218).
- g7. "The locator for machine q is decided by the machine of size sqrt q: its teeth on the prime line
  just above sqrt q pick g, and the gears between sqrt q and g are harmless by the gap law." (L212-214).
- g8. The zone lemma (L233-238): "The gears below g are exactly the gears up to sqrt q (g is the first
  prime above sqrt q) ... A number in (g^2, g g') ... with no prime factor below g is prime (a composite
  there would need two factors at least g, hence be at least g g'). So every column in (g^2, g g') that
  the gears below g miss, and that g itself misses, is a twin". Complete; stops at "Termination for all
  q, in one line: ... the wheel of the gears below g leaves a column open." (L241-242).
- g9. Teeth in the zone (L243-245): "The teeth of gear h in the zone, in offset coordinates, are the two
  classes of i with r_h^2 + 6i = 0 or 2 (mod h), r_h = g mod h: a tooth family fixed by the roots of g.
  Gears with r_h^2 + 6i < h for every i in the zone cannot strike at all (the gears just below g)." The
  section ends on this line.
- g10. The mirror carries the S gears (L254-263): "The pattern of the gears in S repeats with period M and
  is symmetric about 0, hence about every multiple of M, so the flip carries the openness of every gear
  in S ... One flip about k M lands on (2 k M - 1, 2 k M + 1), open to every gear of S for every k ...
  if such a k exists the landing is a twin (both members below q^2, no gear up to q divides them; the S
  gears by the mirror, the rest by the choice of k)". Stops at "Termination = the existence of k"
  (L279).
- g11. The composition law (L288-300): "A slide by 2A and a reflection about A both carry exactly the
  gears dividing A. So the certification of the end of a walk is the set of gears dividing A, whatever
  the intermediate landings were ... From home (-1, 1) every walk therefore ends on the column (2A - 1,
  2A + 1) with A a multiple of 6". Stops at "Termination for all q is one statement" (L310-312).
- g12. The carrying bound (L332-334): "The mirrors can carry only the gears whose primorial stays below
  q^2 / 2: m grows like the number of primes up to about 2 ln q, seven gears by q = 3000, against
  hundreds in the machine."
- g13. The m-line (L338-341, L352-356): "gear h strikes m iff m = -+12^-1 (mod h): two teeth per gear,
  symmetric about the multiples of h ... The walk terminates for q as long as R(q) is below the window
  length". Stops at "This is step 8 in run form on the m-line".
- g14. Field rows (L123-124, L128-129): "Every row is periodic in m with period h and mirror-symmetric
  about every multiple of h (teeth in pairs r, h - r): this machine has a mirror at every gear's
  multiples"; "The white columns are the fold one level up: only m coprime to 6 carries a twin slot
  after its square."
- g15. The failures of THE RULE THAT WORKS (L198-199): "q = 11 .. 23, where g = 5 and 5 divides its own
  candidate (5 divides 60)".

---

# 7. research/proof/loop_algorithms.md (lines 1-892 of 4043; the rest belongs to another lane)

Header of the document: "Loop: algorithms that carry residues by mirrors to an open flip in the window"
(L1). The range read holds the owner's charter (L3-6), the rules of the loop (L8-11), two standing facts
(L13-19), entries 1 to 43 (dated 2026-09-15 and 2026-09-16), an "Interim reading after six algorithms"
(L111) and five "Standing after ..." paragraphs (L229, L436, L583, L627, L699). Entry 32 (L637) is
written before entry 31 (L658). The range ends with the last line of entry 43 (L891; L892 is blank).
Everything below is limited to lines 1-892: "nothing later picks it up" means nothing later inside
that range.

## a. OBJECTS

- a1. The loop: "every algorithm is stated in the machine's terms (origin, mirrors, periods, directions);
  what information it uses is stated; it is run at every machine 11 to 2000 at least; the result is the
  count of machines where it lands on a twin inside the window, with where it fails; no counting
  arguments; one entry per algorithm, kept whether it works or not" (L8-11).
- a2. Walk from home on mirrors, and its landing: "A walk from home on mirrors M_1, M_2, ... lands at -1 +
  2 (integer combination of the M_i)" (L14).
- a3. Phase and teeth: "A gear's phase at a column is the column mod the gear; it strikes the slot when the
  phase is 0 or gear - 2" (L17-18).
- a4. The pick-up walk, greedy (entry 1): "Visit the gears above the base in order; at gear g the mirror is
  {base, g}; choose the first (periods k in 1..K, direction) such that every gear visited so far, g
  itself and the base are off their teeth at the new column, and the column stays in [0, q^2]. Uses the
  walk's own phases, no primality." (L25-28).
- a5. The invariant: "every visited gear off its teeth" (L47, L234-235).
- a6. The pick-up walk with backtracking (entry 2): "Same invariant, depth-first search over (periods 1..3,
  direction), node budget 200000, machines 11 to 600 ... Not a rule: a feasibility check." (L39-40).
- a7. Rule C and Rule D (entry 3): "Rule C: descending; at gear g's step the periods k are chosen so the
  previous gear's phase lands at the centre of its open arc (k = (centre - phase) times the slip inverse
  mod the previous gear). Rule D: the previous two gears centred at once (k from the CRT of the two)."
  (L53-55).
- a8. The landing offset D and the slip (entry 4): "Every walk from home lands at -1 + 2D, open by
  construction exactly to the gears dividing D. Two flips about axes a1 and a2 give D = a2 - a1: the
  owner's slip, the difference of two mirror sizes (times periods) ... A blind walk is therefore a blind
  choice of D at most q^2 / 2." (L69-72).
- a9. The blind rules D1 to D6: "D1 the largest primorial at most q^2/2", "D2 the largest lcm(1..m) at
  most q^2/2", "D3 the largest factorial", "D6 the largest 2^a 3^b (D a multiple of 3)", "D4 the slip of
  the top two spiral steps, P (q - p) with p the prime below q (the difference of the mirrors {base, q}
  and {base, p})", "D5 the primorial spiral" (L74-81).
- a10. The slip families of entry 5: "the slip of consecutive pair j (S(j), j = 1..6)", "the first pair
  whose slip clears the window's start (W)", "the spiral over the top m gears (A(m))", "the slip across a
  gap of two gears (q - g3)" (L88-92).
- a11. Handing forward (entry 6): "Origin for machine q = the previous machine's landing (open to every
  gear up to p when it is a twin); one flip up about {2,3,q}, {2,3,5,q} or {base, q}, the fewest periods
  that put the landing above q." (L100-102).
- a12. The band, or base-open share: "a quarter to a third of the machines where it is in the window, which
  is the share of twins among the columns open to the base low in the window" (L93-95); "the share of
  twins among the base-open columns near its landing (a quarter to a third low in the window, less higher
  up)" (L114-116).
- a13. P_max and t (entry 10): "a pair of flips can carry at most the largest primorial P_max at most q^2 /
  2, and the landing is 2 t P_max - 1 with t free" (L152-154).
- a14. The descent's first-gap table: "one integer per primorial, the first t with 2 t P_max +- 1 both
  prime" (L155-156); the reach: "about 2 P_prev / p (the reach at the smallest machine)" (L161-162).
- a15. P_s and the descent: "B*g = P_s, the first primorial above q/2" (L370); "'descent' (landing 2 t P_s -
  1 with a t rule)" (L453).
- a16. The scoring pick-up walk (entry 13): "the move among periods 1..K and both directions is the one
  that keeps every visited gear off its teeth and maximises the smallest distance of any visited phase
  from its nearer tooth; if none keeps the invariant, the move with the fewest gears on a tooth.
  Deterministic; uses the walk's own phases, never primality." (L192-196).
- a17. The flex walk with two repair flips (entry 14): "the chosen move keeps every visited gear off its
  two teeth and, among those, leaves the next gear's step the most such moves ('flex'), ties by the
  largest distance of any phase from a tooth then the smaller move; after the last gear up to two repair
  flips about {base, s}, s a gear at most sqrt q, by the same rule over all gears" (L209-213); "Base with
  2 and 3 forced in" (L208).
- a18. A flip "on P": "Convention (owner): a flip 'on P' has its axis at P/2 from the origin centre,
  landing O + P; the pair map n -> 2a - n - 2 carries the gears dividing 2a = P." (L247-248).
- a19. The owner's chain (entry 16): "from the origin twin, base = the lowest gears with product at most
  q^2 that do not strike the origin ...; landing O + P; next machine = the larger (or smaller) member of
  the landing" (L248-251); "The family O + kP over the window at each machine" (L256).
- a20. The twin mex (entry 17): "TopMachineWalk.lean defines Res G x as the union over gears of the TWO
  offsets, of the left member and of the right, and mexS G x as the first j outside it"; the free regime
  "(every gear larger than twice the gear count)" (L269-272). The single prime's form: "the mex (the first
  residue missing) over the union of every gear's progression (-y) mod g + j g on the line" (L267-268).
- a21. The settle step (entry 18): "base = the carried gears (product P); the next gear g = the first
  prime not in the base; flip on P (landing O + kP) taking the first k whose landing is off g's two teeth
  ...; g joins the base; the machine grows." (L285-288). Two machine rules: "Machine = the newest gear"
  (L289), "Machine = the twin member found" (L293).
- a22. The family of settle-and-grow walks (entry 19): "72 variants: settle order ... x mirror ... x k rule
  (first k off the new gear's teeth; first k off the teeth of the new gear AND every previously settled
  gear; k = 1) x base rule ... x machine rule (newest gear; twin member). Chain from (-1, 1)." (L304-308);
  the second k rule is the 'keep' rule (L309, L320).
- a23. The gcd wall: "the base 210 exceeds the window (11, 121], the gcd wall" (L291-292); "the window
  allows one flip: the gcd wall" (L315).
- a24. The rule grammars (entries 22, 23): origins, mirrors, "Periods 1 to 3, both directions. 480 one-flip
  and 28800 two-flip fixed rules, each scored by the machines where it lands on a twin in the window"
  (L362-366); "1152 one-flip, 110592 two-flip and 46875 restricted three-flip rules" (L388-389).
- a25. Per-range constant: "a base-only offset, one landing per primorial range, its score a count of
  ranges" (L376-377); later "a lookup table keyed on a slowly varying quantity (the base, or sqrt q)"
  (L587).
- a26. The evolutionary search (entry 24): "Genome = origin rule + steps of (mirror rule, period rule,
  direction rule) from a grammar of machine quantities ...; no residue or primality test of a candidate
  column anywhere. Fitness: the streak of consecutive machines from q = 31 landing on a twin in the
  window, then the streak from 11, then the total, then fewer steps." (L400-405).
- a27. Macro steps (entry 25): "'spiral' over a gear set ..., 'descent' (landing 2 t P_s - 1 with a t
  rule), 'levels' (the recursive spiral), and flips with mirrors 3h, 6h, 30h, B*h for h the a-th gear
  above sqrt q" (L450-454).
- a28. Islands (entry 26): "Five populations, no migration, each with a membership rule enforced in
  fitness: spiral ..., spiral+flip ..., levels, descent, flips" (L474-477).
- a29. Residue-selection rules (entry 27): "hi_free (a gear above sqrt q whose phase is off its two teeth,
  so the flip about {3, h} cannot be struck by h: a provable step), hi_far ..., hi_mod6, hi_adj (2 P_s =
  1 mod h), hi_res ...; and period rules steering one named gear (k_avoid: the smallest k off that gear's
  teeth; k_center: the k centring its phase)"; "purity (1 without residue rules, as a tie-break)"
  (L520-526).
- a30. Settled-set mirrors (entry 28): "at the current column the gears whose phase is off their two teeth
  are settled; a flip may take the mirror B times the first (a+1) settled gears above the base
  (set_free), above sqrt q (set_free_hi), or all settled gears above the base whose product keeps the
  mirror at most q^2/4 (set_free_fit); such a flip carries every settled gear in it"; fitness term "the
  mean number of the machine's gears on a tooth at the landing" (L544-549).
- a31. Modes of entry 29: "Mode 'varying' (a genome whose landings coincide within every base range scores
  zero)" (L565-566); "Mode 'teeth' (mean gears on a tooth first)" (L573).
- a32. The distance fitness (entry 30): "Each landing scored by its distance in slots to the nearest twin
  inside the window (0 at a twin; outside the window, the window's width plus the overshoot); primary
  fitness the mean of log2(1 + distance), averaged per base range and then over the ranges" (L595-598);
  the "distinct-landings requirement (at least 80 percent of the machines must land on different
  columns)" (L611-612).
- a33. Field sets as one mirror (entry 32): "15 field sets (base, sqout, sqin, coltwin, colopen, col5,
  col7, twinL, twinR, solo, 1 and 5 mod 6, divisors of q - 1 and of q + 1, top three gears), the set as
  ONE mirror (the product of all its gears), plus every union and intersection of two sets and each set
  joined with the base" (L639-642).
- a34. Memory w (entry 31): "at each gear's step the period and direction are chosen so that the gear and
  the last w visited gears are off their teeth (w = 0: the flip's own gear only, a provable step; w =
  all: entry 14)" (L660-663); the carrying variant: "the mirror at each step is the base times the
  remembered settled gears that fit (product times sixty at most q^2), so those gears keep their phase
  without being checked" (L692-694).
- a35. Keeping move and keeping path: "taking the first keeping move (no flex scoring) and demanding a
  keeping path of depth d ahead" (L714-715).
- a36. The affordability limit, later the affordability wall: "targeted phase control is affordable only
  between gears whose product is at most q^2 / (2P)" (L63-64); "at the large gears the mirror 2Pg is a
  sizeable fraction of q^2 and one or two candidates fit" (L750-751).
- a37. The settle walk with the smallest base (entry 36): "Mirror {2, 3, g} at every step, 5 and 7 visited
  as gears, full memory" (L759-760).
- a38. The softer target (entry 38): "primorial spiral with the base bounded by q^e / 2, landing in (q,
  q#] and a twin by primality test" (L797-798).
- a39. Prefix and tail (entry 39): "The prefix = the free-regime steps; the tail = the gears below about q
  / 4.5 down to 5; the big gears stay in memory." (L805-807).
- a40. The last flip and its proxy (entry 40): "The last flip is about {2, 3, 5} from a column L open to 2,
  3, 5 (L = 11, 17 or 29 mod 30); candidates L +- 60 k inside the window. Proxy: 200 columns per q drawn
  from the window with the right residue." (L826-828).
- a41. The construction as it stands at the end of the range: "gears q down to 7, mirror {2, 3, g}, K = 40
  periods each way, memory every visited gear, score = keep all visited settled, then maximise the next
  gear's options" (L870-872; restated L884-886).
- a42. The final step's requirement: "among the eighty columns L +- 84k, one is open to every gear from 5
  to q" (L887-888).

## b. EXACT LAWS

Kernel and proved:

- b1. Standing facts, status "(proved)" (L13): the landing "is -1 modulo the gcd of the mirrors: residue
  -1 is carried exactly for the gears dividing every mirror. To land in the window the gcd must be at
  most q^2 / 2." (L15-16); "a step about a mirror holding the gear moves its phase by 0, any other step
  by the mirror size mod the gear, with the step's sign" (L18-19).
- b2. The reach theorem (entry 21), status "Kernel proofs/MirrorWalkReach.lean (round 55, built, 0
  sorries, standard axioms)" (L341). gcdL_dvd_combo, gcdL_is_combo, multiple_reachable: "The reachable
  columns are exactly -1 + 2 G Z" (L342-345); landing_open_of_dvd_combo: "the landing is open to every
  gear dividing D" (L346); struck_reachable: "for a gear g coprime to 2G, some reachable column is struck
  by g: the walk guarantees nothing about g" (L347-348); gcd_le_of_in_window: "a landing inside (q, q^2]
  forces 2G <= q^2 + 1" (L349). "Closed statement: a mirror walk guarantees openness by construction to
  exactly the gears of its gcd, and inside the window that gcd is at most (q^2 + 1)/2, one primorial's
  worth." (L350-351).
- b3. The free-regime keeping move (entry 37), status kernel "proofs/MirrorWalkSettleFree.lean (round 57):
  strikes_iff_offA, resA_card_le, keeping_move_free: with the visited gears all larger than twice their
  number, a keeping move among 2n + 1 consecutive candidates exists, exactly." (L790-792).
- b4. The twin mex (entry 17), status kernel: "open_mexS and mex_form prove that x + mexS is open to every
  gear of G, and is the least such, in the free regime (every gear larger than twice the gear count);
  mexS_le bounds it by 2 |G|" (L271-273); the single prime's mex cited as "(R4.d.ii, kernel mex_form)"
  (L268).
- b5. The settle step: "provable: within three flips, the kernel's settle lemma; measured k = 1 or 2 at
  every step" (L286-287). The kernel file is not named here.
- b6. The landing lemma as used: "Every landing is open to every gear by the walk's own check, hence a twin
  by the landing lemma; each was verified against the sieve." (L217-218).
- b7. The last flip preserves gear 5 (entry 42): "The last flip's mirror {2, 3, 5} has move 60k, and 5
  divides 60, so the flip PRESERVES the phases of 2, 3 and 5: it cannot settle gear 5." (L862-863). By
  argument.
- b8. The affordability limit (entry 3): "Exact limit: a step about {base, g} can place another gear g' at
  a chosen phase only if 2 P g g' fits in the window, i.e. g g' at most q^2 / (2P), which is at least q."
  (L61-62). Stated as exact; by argument.
- b9. Beyond the square: "Beyond q^2 a column open to every gear up to q need not be prime (two factors
  above q), so the machine certifies nothing there" (L799-800). By argument.
- b10. The sub-machine's primorial: "the primorial of the gears up to sqrt q passes q^2 once sqrt q >= 11
  (recorded 2026-09-14)" (L151-152). Cited as recorded.
- b11. Base-only rules: "every rule whose D depends only on the base: its count over machines is a count
  of ranges" (L186-187). By argument.

Measured, with range and exceptions as written:

- b12. Entry 1 (299 machines, 11 to 2000): "Descending from q: K = 1 stuck at all 299; K = 2 twin at 2,
  stuck 297; K = 3 twin 3; K = 5 twin 10, stuck 289"; "Ascending ...: stuck at all 299 for every K, at 7,
  11, 13, 17 or 23" (L29-33).
- b13. Entry 2 (machines 11 to 600): "Descending: a walk exists at 68 of 105 machines"; "Ascending: none at
  any machine" (L41-45).
- b14. Entry 3: "Landing inside the window at 1 of 299 for C up, C alt, D up; 0 for D alt. Twin 0." (L57).
- b15. Entry 4 (665 machines, 11 to 5000): D1 "twin 15 of 665", D2 "95 of 665", D3 "6", D6 "13", D4
  "landing in the window at 426 of 665 ..., twin at 119 of those 426", D5 "73 of 665" (L74-81).
- b16. Entry 5 (665 machines): S(j) "twin 116 to 119 of about 420 in the window"; W "193 of 665"; A(m): "m =
  2: 119 of 426, m = 3: 75 of 665, m = 4: 213 of 622, m = 5: 67, m = 6: 167 of 655"; "107 of 576, 145 of
  618"; "198 of 631"; "168 of 663" (L88-92).
- b17. Entry 6: "twin at 22 of 562 landings in the window with {2,3,q}, none in the window with the larger
  mirrors" (L105-106).
- b18. Entry 7 (665 machines): "125 of 488", "168 of 663", "134 of 626", "215 of 596", "95 of 550", "63 of
  618", "142 of 601", "33 of 432" (L124-127).
- b19. Entry 8: "146 of 641", "64 of 221", "106 of 639", "91 of 664", "104 of 665", "64 of 554", "times 1 or
  2 by q mod 6: 306 of 662" (L132-136).
- b20. Entry 9 (639 machines, 121 to 5000): "{3, q} 55 of 639; {2,3,q} 61; {base, q} 31; {3, p} 54; ... 76;
  ... 76" (L144-146).
- b21. First gaps: "5#: 1, 7#: 1, 11#: 2, 13#: 3, 17#: 4, 19#: 12, 23#: 2, 29#: 8, 31#: 11, 37#: 2" (L157);
  "at every primorial to 37# that t is inside the reach of the smallest machine of the range" (L158);
  "lands on a twin at every machine to about 10^14 with ten stored integers" (L159-160); extended "1, 1,
  2, 3, 4, 12, 2, 8, 11, 2, 37, 12, 72, 14, 7, 130 for 5# to 61#" (L167).
- b22. Entry 11: eleven rules for t at 16 primorials; "No rule gives a twin at more than 3 of 16" (L172-173).
- b23. Entry 12 (665 machines): "10 of 660", "82 of 655", "64 of 663", "g_min squared 0 of 663", "P_max +
  P_prev 4 of 644; P_max - P_prev 116 of 665; P_max + P_prev + P_prev2 148 of 641" (L179-183).
- b24. Entry 13 (299 machines): "In the window at all 299 machines. Landing with no visited gear on a
  tooth, hence a twin: K = 3: 116; K = 5: 175; K = 9: 197; K = 15, 25, 60: 220 of 299."; "The 79 failures:
  the gear left on a tooth is 11 at 50 machines, 7 at 21, 5 at 6, 13 at 1, 3 at 1" (L197-200).
- b25. Entry 14 (299 machines): "Descending, distance score: 220 without repair, 291 with two repair
  flips."; "Descending, flexibility score: 296 without repair (fails 11, 13, 17), 299 of 299 with two.";
  "Small gears first, flexibility, two repairs: 299 of 299. Large-then-small: 299 of 299." (L214-216).
- b26. Entry 15: "561 machines, a twin in the window at all 561, no failure" (L226-227); addendum: "745
  machines, a twin in the window at all 745, no failure" (L241-242); "(860 machines over entries 14 and
  15)" (L233-234).
- b27. Entry 16: chain "(-1, 1) ... lands (5, 7) ... lands (11, 13) ... lands (41, 43) ... lands (251, 253),
  253 = 11 * 23. Three twins, then the chain breaks" (L252-255); family O + kP: "machine 7: 7 landings,
  twins at k = 1, 2, 4, 6; machine 13: 5 landings, twins at 1, 2, 3; machine 43: 8 landings, twins at 2,
  4, 5, 6, 8" (L256-258).
- b28. Entry 17, measured: "the twin mex gives the first twin above q exactly at every machine 11 to 5000
  (the 163 apparent misses are the machines where q itself heads a twin, which the mex, starting at j =
  1, skips); mex at most 28, median 5" (L273-276).
- b29. Entry 18: "Twins at the steps for 5, 7, 11, 17, 19 (by the unsettled gears' chance), struck at 13,
  23, 29." (L296-297).
- b30. Entries 19, 20: "Best: 7 twins, every variant with the 'keep' k rule and the newest-gear machine"
  (L309); "Twin-member machine: 4 twins at best" (L316); "Window of the old machine: 0 twins"; "Window of
  the new gear, base at most q^2/2: 8 twins, with or without the repair flip"; "Base at most q^2: 5
  twins" (L328-334).
- b31. Entry 22 (299 machines): "origin (17,19), flip B*g three periods up: 296 of 299; (41,43) with B*g
  twice up: 286; ... 265; home with B*g twice up: 222. Two flips add nothing above 296." (L367-369); "from
  17# on the landing 17 + 6 P_s is divisible by 17, the origin gear, at every primorial. (41,43) + 4 P_s:
  twins at 7# and 11# only, divisible by 41 from 41#." (L374-375). Addendum, machine-varying mirrors:
  "best 128 of 299 ...; then 105, 103, 96, 87. All in the base-open band." (L382-384).
- b32. Entry 23: "Best 297 of 299"; "twins at the bases 6, 30, 210; not twins at 2310 (106259, 166331), so
  both fail at every machine with q/2 in [2310, 30030), i.e. from q = 4621. Three flips: 286 at best"
  (L391-396).
- b33. Entry 24: first run "stalled at a streak of 6 (to q = 29)" (L408); second run "the streak reached
  420, every machine from 31 to 2999, total 424 of 426" with landing "11 + 2B (g4 + g1): ... 227 (base
  6), 1451 (base 30), 14291 (base 210), all twins, and 166331 at base 2310, not a twin" (L413-419); third
  form "best streak 21 sampled machines from q = 31, to q = 4363, total 24 of 98" (L426-427); fourth run
  "no change" (L433).
- b34. Entry 25: "landing 17 + 6 P_s, streak 229 machines from 31 to q = 4603, total 232 of 288" (L465).
- b35. Entry 26: descent island "streak 282 (every sampled machine 31 to 5981), total 287 of 288 ... 107,
  659, 6299, 78539, 1261259, twins at the five bases 6 to 30030 ..., then 23483459 at 510510 not a twin:
  dies from q = 1021021" (L487-491); spiral "streak 20 (to q = 113), total 84" (L484), long run "streak
  29 (to q = 167), total 73 of 288" (L500); levels "streak 8, total 65" (L486); flips "streak 229 (to q =
  4603), total 233" (L493).
- b36. Entry 27: "the constant 11 + 2B(g_4 + g_1) again (streak 229 to q = 4603, total 233) ...; unchanged
  to generation 199. The residue-selection rules ... appear in no winner" (L533-537).
- b37. Entry 28: "the constant 11 + 2B(g_1 + g_4) at streak 229, mean gears on a tooth 0.59. The multi-gear
  settled mirrors appear in no winner." (L559-561).
- b38. Entry 29: mode 'varying' "best streak 54 (to q = 521), total 55 of 288 ... 269 (machines 31..113),
  419 (127..283), 569 (293..523), three twins; then 713 = 23 * 31" (L566-570); mode 'teeth' "the descent
  at t = 2, landing 4 P_s - 1: mean gears on a tooth 0.635, total 181 of 288 ..., streak 0" (L575-577).
- b39. Entry 30 (88 machines balanced over four base ranges): "best mean log2(1 + distance) 0.4155, twins 55
  of 88, streak 0" (L604-605); distinct-landings run "0.8912, twins 32 of 88, streak 4" (L615); long run
  "from 0.8912 to 0.8896 with the twin count falling from 32 to 27 of 88" (L622-623).
- b40. Entry 32 (1600 rules, 105 machines): "the base as the mirror from the top twin gear pair, entering
  period, up: 28 of 105 ...; base with the divisors of q + 1 from home: 28 of 105; the base from home: 21
  of 105; base with sqout (fits at 37 machines): 21 of 37; base with col7 (fits at 50): 21 of 50"; "5 to
  7 of 105"; "Downward flips and the top-three-gears mirror never land inside the window." (L649-654).
- b41. Entry 31, memory table (210 machines, to 4000; streak / total): "w = 0: streak 0, total 22; 1: 2 /
  25; 2: 1 / 58; 3: 3 / 73; 5: 28 / 67; 8: 4 / 125; 13: 31 / 83; 21: 35 / 73; 34: 47 (to q = 389) / 160;
  55: 53 (to 499) / 185; 89: 88 (to 1223) / 199; 144: 204 (every machine from 31 to 3947) / 209; all: the
  same." (L681-683). Carrying variant: "memory all 203 of 210 (against 209 without carrying), streak 1
  (fails at 37); memory 13: 84; 55: 130; 89: 147" (L694-695).
- b42. Entry 33 (210 machines to 3947): "Machines with a step lacking a d-keeping move: depth 1: 195 of 210
  (landings twins at 149); depth 2: 46 (twins 200); depth 3: 28 (twins 207 ...)" (L715-717).
- b43. Entry 34: "K = 15, flex rule: 27 of 210 (twins 207). K = 30, flex: 27 of 170 (twins 167). K = 60 and
  120 without the flex scoring ...: 152 of 170 (twins 130, 132) ... Previous gear carried in the mirror
  {base, g, g_prev}, K = 15: 148 of 170 (twins 133)" (L727-731); addendum: "with the lookahead enabled, K
  = 60 and K = 120 give exactly the same 27 machines and the same failing steps as K = 15" (L735-736).
- b44. Entry 35 (machines to 3000, K = 15): "Of the 80 steps lacking a keeping move, 77 have at most three
  of the thirty candidates inside the range [0, q^2 - 2] ..., and only 3 have more than three candidates
  all struck" (L745-749).
- b45. Entry 36, K = 15 (170 machines to 3000): "machines with a step lacking a keeping move fall from 27
  to 8 of 170 ... Landings in the window 169 of 170, twins 163." (L760-763). K = 40: "4 of 93, all toy
  machines (11, 13, 17, 23)" (L770). "In all, every machine from 29 to 2000 (294 machines): the settle
  walk with mirror {2, 3, g}, full memory and forty periods each way never lacks a keeping move at any
  step, and its landing is a twin every time." (L782-784). Exceptions: 0 from 29 to 2000.
- b46. Entry 38 (74 machines, 11 to 400): "e = 1: 13 twins, all inside the window; e = 2: 16, none inside
  the window; e = 3: 10; e = 4: 6" (L798-799).
- b47. Entry 39 (machines 401 to 997, 90; 3327 tail steps): "of 79.5 candidates in range: open to the small
  gears visited so far 55.2; open to the big gears 55.1; open to both, the keeping moves, 40.9; open to
  the small gears but struck by a big one 14.3. Tail steps with no keeping move: 0." (L807-809). Machines
  1009 to 1249 (36; 1938 tail steps): "42.7 keeping moves of 80 on average, never zero; but the MINIMUM
  over the tail steps is always at the last step, gear 5 ...: 3 keeping moves of 80 at q = 1019, 1039,
  1061, 1087; 4 at 1171; 5 to 8 elsewhere" (L814-817).
- b48. Entry 40 (proxy, 200 columns per q, K = 40; mean twins among eighty candidates, min, samples with
  none, K needed): "q = 500: mean 8.36, min 3, none 0 of 200; K needed 29"; "1000: 6.42, 1, 0; 31";
  "2000: 5.28, 0, 1; 47"; "5000: 4.29, 0, 1; 43"; "10000: 3.71, 0, 7; 91"; "20000: 3.09, 0, 3; 54";
  "50000: 2.60, 0, 11; 103"; "100000: 2.12, 0, 11; 71"; "300000: 1.98, 0, 33; 155"; "1000000: 1.55, 0,
  40; 133" (L831-834). "about 80 / (ln q)^2 twins among the candidates: 8.4 at q = 500 against the
  measured 8.36, 1.6 at 10^6 against 1.55" (L836-837).
- b49. Entry 41 (machines 907 to 1297, 57): "the first k with L +- 60k a twin has max 12 and mean 3.7; twins
  among the first eighty candidates: min 3, mean 8.56; the column before the last flip sits at 28.6% of
  the window on average" (L849-852).
- b50. Entry 42 (machines 900 to 1300, 57): "that column is open to gear 5 at all 57, and is already a twin
  at all 57" (L864-865); "Measured margin: 3 to 14 such candidates at machines near 1000, mean 8.6; first
  success within 12 periods at every machine 907 to 1297 and within 7 at the sampled machines 2003 to
  4889" (L873-875).
- b51. Entry 43 (machines 300 to 900, 92): "Stop at gear 7, lookahead over 5: twin landings 92 of 92, no
  failure; candidates at the last step open to every gear from 5 up: min 5, mean 9.37. Stop at gear 11,
  lookahead over 7 and 5: twin landings 33 of 92, though the margin is still min 4, mean 7.40" (L879-882).

## c. UNEXPLAINED REGULARITIES

- c1. The flex walk with two repair flips lands on a twin at every machine tested: "299 of 299" (L215),
  "at all 561, no failure" (L227), "at all 745, no failure" (L242). The document: "it is not proved to
  always keep the invariant" (L219-220); "What is not met: a proof that the invariant 'every visited
  gear off its teeth' can always be kept, or that two repair flips always close a defect." (L234-235).
- c2. The settle walk with mirror {2, 3, g}, K = 40: "every machine from 29 to 2000 (294 machines) ...
  never lacks a keeping move at any step, and its landing is a twin every time" (L782-784). The kernel
  covers the free-regime steps only; "the tail with the small gears is uncovered" (L793).
- c3. Tail steps with no keeping move: 0 of 3327 (machines 401 to 997) and "never zero" over 1938 tail
  steps (machines 1009 to 1249) (L807-809, L814-815). "Everything before it has margin" (L819); no
  mechanism given for the margin.
- c4. The gear-7 step's margin: "3 to 14 such candidates at machines near 1000, mean 8.6; first success
  within 12 periods at every machine 907 to 1297 and within 7 at the sampled machines 2003 to 4889"
  (L873-875); "min 5, mean 9.37" at machines 300 to 900 (L880-881); "Measured margin 4 to 14" (L888).
  Filed as "the twin statement on a progression of modulus 84 inside the window" (L890-891).
- c5. The walk's column before the last flip "sits at 28.6% of the window on average" and "tends to sit
  low in the window, where twins are denser" (L851-854). No mechanism given for why the walk's column
  sits low.
- c6. The band: every blind offset rule of entries 4, 5, 7, 8, 12, the machine-varying grammar (L382-384),
  the distance-fitness evolution (L619, L630-631) and the fitting field sets (L655-656) lands on a twin
  "at a quarter to a third of the machines where it is in the window" (L93-94). The document names the
  band "the share of twins among the columns open to the base low in the window" (L94-95); that share is
  not computed or derived in the range read.
- c7. The per-range constants hold for the first three to five primorial ranges: 17 + 6 P_s gives "197,
  1277, 13877 ..., the first three twins" (L371-372); 11 + 2B(g4 + g1) gives "227 (base 6), 1451 (base
  30), 14291 (base 210), all twins" (L418); 2B(g_1 + 4) - 1 gives "107, 659, 6299, 78539, 1261259, twins
  at the five bases 6 to 30030 (t = g_1 + 4 = 9, 11, 15, 17, 21 are gaps of those primorials' stripes)"
  (L489-491). Read as "coincidences" (L378), "Five ranges by chance" (L491), "happens to hit the first
  gap's neighbourhood for five primorials" (L496-497).
- c8. Two different rules land on the same number: "166331 at base 2310, not a twin (the same number as
  entry 23's second rule, since g4 + g1 = g2 + g3 = 36 there)" (L418-420). The arithmetic is given; the
  constant 11 + 2B(g_4 + g_1) is then found again by entries 26 (L493, L509), 27 (L534) and 28 (L555,
  L560).
- c9. The first gap t: "at every primorial to 37# that t is inside the reach of the smallest machine of
  the range" (L158); to 61# "the gap grows slowly; the reach ... grows as the primorial" (L168-169). "no
  rule found" (L163); "No rule gives a twin at more than 3 of 16" (L172-173).
- c10. Entry 13's count stops rising with the periods: "K = 15, 25, 60: 220 of 299" (L198). No remark in
  entry 13. Later, for the flex walk: "K = 60 and K = 120 give exactly the same 27 machines and the same
  failing steps as K = 15" (L735-737), which entry 35 reads as the affordability wall (L749-752).
- c11. Entry 13's failures by gear: "11 at 50 machines, 7 at 21, 5 at 6, 13 at 1, 3 at 1" (L199-200). The
  reason written is "the smallest gears above the base, visited last, where the joint constraint is
  tightest" (L200); nothing is said about the order 11, 7, 5.
- c12. The settle step: "measured k = 1 or 2 at every step" against "provable: within three flips"
  (L286-287).
- c13. The twin mex above q: "mex at most 28, median 5" at every machine 11 to 5000 (L275-276). Filed "a
  FACT and not a route" (L277-278).
- c14. The owner's family O + kP: twins at 4 of 7, 3 of 5 and 5 of 8 landings at machines 7, 13, 43
  (L256-258). No remark beyond "k = 1 is the struck one" (L258).
- c15. Entry 39's two shares are nearly equal: "open to the small gears visited so far 55.2; open to the
  big gears 55.1" of 79.5 candidates (L807-808). No remark on the equality.
- c16. Entry 40: the mean twins among the eighty candidates follows "about 80 / (ln q)^2" (8.4 against
  8.36 at q = 500; 1.6 against 1.55 at 10^6; L835-837), and "any K growing like (ln q)^2 suffices in the
  measurement" (L844). The K needed is 29, 31, 47, 43, 91, 54, 103, 71, 155, 133 over q = 500 to 10^6
  (L831-834), described as "grows slowly" (L837).
- c17. The memory table: the streak "reaches the full run only when the memory holds every gear visited, or
  at least the last 144" (L684-686). The totals in the same table do not rise steadily with w (22, 25,
  58, 73, 67, 125, 83, 73, 160, 185, 199, 209; L681-683); no remark on that.
- c18. The same machines 61 to 89 appear among the failures of two different walks: backtracking finds no
  walk "at 11, 13, 17, 23, 61 to 89, 421, 431, ..." (L42); the flex walk lacks a keeping move at "q =
  11, 13, 17, 23, 61, 67, 73, 79, 83, 89, 127, 431" (L736-737). The document does not connect the two
  lists; entry 35 explains the second as few candidates in range (L745-752).
- c19. "g_min squared 0 of 663 (measured; no reason established ...)" (L180-181); in the same entry: "The
  zero for g_min squared is no phenomenon ... those six happen to be struck" (L184-186).
- c20. Entry 14 at the toy machines: flex without repair "fails 11, 13, 17" (L215); at K = 40 with mirror
  {2, 3, g} the machines lacking a keeping move are "all toy machines (11, 13, 17, 23)" (L770). The same
  small machines fail under both constructions; the one reason written is for the K = 15 run with mirror
  {2, 3, g} ("the toy machines 13 and 23 fail for want of candidates in range", L761-762).

## d. OWNER'S WORDS

- d1. The charter: "Owner, 2026-09-15: the mirror action is the only provable way to bring residues along
  the number line; construct an algorithm that picks up all the required residues along a walk to
  guarantee an open flip in the window; define algorithms around these principles until one finds a twin
  in the window without secret knowledge about the opening." (L3-6). Followed through as the whole loop
  (43 entries in the range read). What happened: "The loop's target is met as a measurement: entry 14's
  walk carries residues by mirrors only, consults no primality and no lookahead at the window, reads
  only its own phases ..., and lands on a twin at every machine tested" (L231-233); "What is not met: a
  proof" (L234); the reach theorem (L339-357); later "it is a locator that reads the landing, not a walk
  that carries the residues" (L689-690); at the end of the range the construction of L884-886 with one
  unproved requirement (L887-891).
- d2. "the owner's slip, the difference of two mirror sizes (times periods)" (L70-71). Followed through as
  rule D4 and entry 5. What happened: D4 "landing in the window at 426 of 665 ..., twin at 119 of those
  426. The best blind rule so far" (L78-79); entry 5's verdict "No offset rule rises above that share"
  (L95).
- d3. Entry 16, "The owner's chain: origin twin, base flip, machine grown by a member" with "Convention
  (owner): a flip 'on P' has its axis at P/2 from the origin centre, landing O + P" (L245-248), and the
  phrase in quotation marks "'One potential kill'" (L260). Followed through. What happened: "Three twins,
  then the chain breaks" at "(251, 253), 253 = 11 * 23" (L254-255); "'One potential kill' holds only when
  exactly one gear lies above the base; from machine 13 on there are three or more" (L260-261); verdict
  "breaks at the fourth machine" (L263).
- d4. Entry 17, "The twins' version of the single-prime closed form (owner's suggestion, 2026-09-15)"
  (L265). Followed through. What happened: "The twins have the same property, and it is already in the
  kernel" (L268-269); measured exact at every machine 11 to 5000 (L273-276); filed "a FACT and not a
  route" (L277-278).
- d5. Entry 18, "Settle the next gear, then grow (owner's rule, 2026-09-15)" (L283). Followed through. What
  happened: newest-gear machine "Stops at the third gear: the base 210 exceeds the window (11, 121], the
  gcd wall" (L291-292); twin-member machine "Twins at the steps for 5, 7, 11, 17, 19 ..., struck at 13,
  23, 29" (L296-297); "Same wall." (L300).
- d6. Entry 19, "(owner: iterate walks of this kind; 2026-09-15)" (L302). Followed through: 72 variants
  (L304), then entry 20's two more. What happened: "Best: 7 twins" (L309), then "8 twins" (L330); "The
  family is exhausted at the gcd wall." (L336-337).
- d7. Entry 22, "(owner: not all combinations tried; 2026-09-15)" (L359). Followed through: "480 one-flip
  and 28800 two-flip fixed rules" (L365), then entry 23's larger grammar. What happened: best 296 and 297
  of 299, both per-range constants; "the grammar's best rules are coincidences over the first four
  primorial ranges, already dead beyond them" (L378-379).
- d8. Entry 24, "Evolutionary search over walk algorithms (owner, 2026-09-15)" (L398). Followed through:
  four runs. What happened: "The evolution rediscovered the per-range constant" (L420); "The grammar is
  exhausted for this fitness." (L434).
- d9. Entry 25, "Evolution seeded with the hand-built walks (owner, 2026-09-15)" (L448). Followed through.
  What happened: "with the hand-built walks as seeds the evolution converges to the same coincidence"
  (L469).
- d10. Entry 26, "Islands: the hand-built families evolved independently (owner, 2026-09-15)" (L472).
  Followed through: short run and long run. What happened: "Nothing machine-varying rises above the
  base-open share." (L512-513); "the descent step, which discards the walk before it, invaded both"
  (L508).
- d11. Entry 27: "Owner's clarification: the bar was on hunting landings by division; residue checks that
  choose a gear are allowed as long as the step does not test which landings are twins; a fitness term
  should favour genomes that reach the same output without residue checks." (L517-519). Followed through:
  evolve_walk5.py with gear-selection mirrors, period rules and a purity term. What happened: "The
  residue-selection rules ... appear in no winner" (L536-537); "the search finds nothing beyond the
  per-range constants and the base-open share" (L540).
- d12. Entry 30, "Eighth form: fitness by distance to the nearest twin (owner, 2026-09-15)" (L593).
  Followed through: three runs. What happened: "A table with two keys, not a mechanism." (L611); with
  distinct landings "32 of 88 is the base-open share" (L619); "a plateau" (L624).
- d13. Entry 32, "Single flips on whole field sets and their combinations (owner, 2026-09-15)" (L637).
  Followed through: 1600 rules over 105 machines. What happened: "whole-set mirrors either overshoot or
  are the base; the ones that fit land at the base-open share" (L655-656).
- d14. Entry 36: "The method that got here (owner): read each failure on its own; the failures were the
  affordability wall, and shrinking the mirror removed them." (L785-786). Followed through in entries 35
  and 36. What happened: missing keeping moves "fall from 27 to 8 of 170" at K = 15 (L760-761) and to
  none on every machine 29 to 2000 at K = 40 (L782-784).
- d15. Entry 38, "The softer target (q, q#] (owner, 2026-09-16)" (L795). Followed through by a "Quick
  measurement, machines 11 to 400 (74)" (L797). What happened: "the softer range gives up the landing
  lemma, and the rates do not rise. Not pursued further." (L800-801).

Not attributed to the owner in the text: the entries marked "(loop, ...)" (20, 28, 29, 31, 33, 34, 35, 36,
39, 40, 41, 42, 43), and the loop's rule "no counting arguments" (L11), repeated as "counting is not
allowed here in any case" (L890).

## e. CLOSINGS

Classes as in the brief: (i) refuting instance in the repo's own data; (ii) proved impossible inside the
repo; (iii) closed by a label; (iv) closed as "a count"; (v) dropped without a reason.

- e1. Entry 1, the greedy pick-up walk: "Verdict: greedy with 2K choices per step cannot hold every visited
  gear off its teeth; the constraint tightens by one gear per step while the choices stay at 2K."
  (L34-35). Instances: "K = 1 stuck at all 299"; "Stuck typically at a gear in the middle (101: at 37;
  499: at 281; 1999: at 281 or 1373)" (L29-31). Class (i).
- e2. Entry 2, a fixed rule keeping the invariant: "at none by a fixed rule so far. The block is the same
  joint condition as the final flip, spread over the steps instead of concentrated in one." (L47-49).
  Instances: no walk found "at 11, 13, 17, 23, 61 to 89, 421, 431, ... within the budget" (L42-43);
  ascending "none at any machine" (L45). Class (i) for the counts; the sentence that names the block is
  an identification with "the final flip" (iii).
- e3. Entry 3, Rules C and D: "Verdict: dead as a full walk; the affordability limit is a fact to build
  with." (L65). Instance: "q = 499: landing 9037979, ten times past the window, though open to every gear
  of the machine; q = 1999: 116353859" (L59-60). Class (i), with the "Exact limit" argument (L61-64) (ii).
- e4. Entry 4, blind D: "Verdict: no blind D reaches every machine" (L82). Instances: the counts L74-81.
  Class (i).
- e5. Entry 5: "No offset rule rises above that share." (L95). Class (iv) (closed against a share).
- e6. Entry 6, handing forward: "Verdict: dead. Handing forward carries the mirror's gears and nothing
  else, as the gcd fact says." (L109). Instance: "from (11, 13) the flip about {2,3,7} lands at 95 = 5 *
  19" (L103-104). Class (i), with the gcd fact (ii).
- e7. Interim reading: "A rule that always lands on a twin would have to choose D so that 2D - 1 and 2D +
  1 avoid every gear up to q at every machine, which is the theorem itself in the machine's terms."
  (L116-117). Class (iii).
- e8. Entry 7: "Verdict: the same quarter-to-a-third band ... Nothing above the base-open share."
  (L127-128). Class (iv).
- e9. Entry 8: "it is the first-gap table of the descent seen through q's class, not a mechanism. Verdict:
  same band, with one coincidental high mark." (L138-139). Instance: "the machines 4620 to 5000 with q =
  1 mod 6 then fail" (L137-138). Class (i) for the high mark, (iv) for the band.
- e10. Entry 9: "Verdict: below the band (9 to 12 percent): these landings carry only 2, 3 (and q or p),
  not even the machine's base" (L146-147). Class (iv), with a reason from the carried gears.
- e11. Entry 10: "the integers are the secret knowledge, one per primorial, and the conjecture in this form
  is: for every primorial P, some t at most about 2 P_prev / p ... has 2 t P - 1 and 2 t P + 1 both
  prime. Verdict: the loop's target reduces to a rule for one integer per primorial; no rule found."
  (L160-163). Class (iii) ("the conjecture in this form"); no refuting instance.
- e12. Entry 11: "Verdict: the one integer per primorial has no rule among the natural residues of the
  primorial; it is the position of the first pair of primes in the progression 2 t P +- 1, i.e. the
  opening itself." (L173-175). Class (i) for the eleven rules tested ("No rule gives a twin at more than
  3 of 16", L172-173); class (iii) for "the opening itself".
- e13. Entry 12: "Verdict: the band again" (L183), class (iv); "The zero for g_min squared is no
  phenomenon: D depends on the base alone ... and those six happen to be struck (299 = 13 * 23; 2941 = 17
  * 173; 50819 = 89 * 571)" (L184-186), class (i) with the count-of-ranges argument.
- e14. Entry 13: "Not a guarantee; the failures are the small gears at the walk's end." (L203). Instances:
  the 79 failures (L199-200). Class (i).
- e15. Standing after fifteen entries: "That proof is the twin prime statement for this walk; the loop
  does not produce it." (L235-236). Class (iii). In the same paragraph: "The blind constructions (closed
  formulas for the landing) all sit at the base-open twin share and cannot reach every machine"
  (L236-238), class (iv).
- e16. Entry 16, the owner's chain: "Verdict: the chain is the descent with t = 1 and a moving origin; it
  carries the base and no more, as the gcd fact says, and breaks at the fourth machine." (L262-263).
  Instance: "lands (251, 253), 253 = 11 * 23" (L254-255). Class (i).
- e17. Entry 17, the twin mex: "its standing is the same as the nth prime's node, a FACT and not a route,
  because the mex's value is the record of the gears' teeth on the stretch, not a formula." (L277-278).
  Class (iii) (closed by the standing of another node). The free regime: "never holds inside a window
  for the full gear set (at q = 2000 the smallest gear above the base is 13 against a count near 300)"
  (L280-281), class (i).
- e18. Entry 18, settle and grow: "Same wall." (L300). Instances: "Settle 11 on 210: the smallest landing
  251 is past 121" (L290-291); "(2771, 2773), off 13's teeth but 2773 = 47 * 59 and 2771 = 17 * 163";
  "(10243001, 10243003) struck by 29" (L295-296). Class (i).
- e19. Entry 19: "No variant of this family carries the unsettled gears; the two walls are the same as
  entry 18." (L321-322). Instance: "the one landing inside, 449, has 451 = 11 * 41, the settled gear 11
  back on its tooth, and the next landing 659 is past the window" (L312-314). Class (i).
- e20. Entry 20: "Verdict: the repair flip adds nothing ...; the base bound trades flips for carried gears
  one for one. The family is exhausted at the gcd wall." (L335-337). Instance: "settling 31 on 210 from
  659 has no landing to 959 keeping 11, 13, 17, 19, 23, 29 off their teeth" (L331-332). Class (i).
- e21. Entry 21, mirror walks as a provable route: "no walk built from mirror actions alone can be proved
  to land on a twin in the window without reading the teeth of the gears outside its gcd; the guarantee
  it can give ends at the base." (L354-356). Class (ii), cited: proofs/MirrorWalkReach.lean, struck_reachable
  and gcd_le_of_in_window (L341-349).
- e22. Entry 22: "Verdict: the grammar's best rules are coincidences over the first four primorial ranges,
  already dead beyond them." (L378-379). Instances: "180197 at 13# is not a twin, and from 17# on the
  landing 17 + 6 P_s is divisible by 17, the origin gear" (L373-374). Class (i). Addendum: "No
  machine-varying fixed rule leaves it." (L384), class (iv).
- e23. Entry 23: "not twins at 2310 (106259, 166331), so both fail at every machine with q/2 in [2310,
  30030), i.e. from q = 4621 ... Verdict: as entry 22." (L394-396). Class (i).
- e24. Entry 24: "The evolution rediscovered the per-range constant" (L420); "No genome in 100 generations
  lands beyond the third base range in a streak; the totals sit at the base-open share (24 of 98)"
  (L429-430); "The grammar is exhausted for this fitness." (L434). Instance: "166331 at base 2310, not a
  twin" (L418-419). Class (i) and (iv).
- e25. Entry 25: "Verdict: with the hand-built walks as seeds the evolution converges to the same
  coincidence; the macro steps add no fixed rule above the base-open share." (L469-470). Instance:
  "180197 (not a twin) from q = 4621" (L467). Class (i) and (iv).
- e26. Entry 26: "one integer per primorial range, chosen by chance across five ranges. Nothing
  machine-varying rises above the base-open share." (L512-513). Instance: "23483459 at 510510 not a twin:
  dies from q = 1021021" (L491). Class (i) and (iv).
- e27. Entry 27: "choosing the flip's gear or one period by a residue settles one gear, and the landing
  meets the rest at the base-open share. Verdict: ... the search finds nothing beyond the per-range
  constants and the base-open share." (L537-540). Class (iv).
- e28. Entry 28: "The multi-gear settled mirrors appear in no winner. Verdict: same as entries 24 to 27."
  (L560-561). Class (iv); no instance quoted for the settled-set flips beyond the seed ranking (L550-552).
- e29. Entry 29: "then 713 = 23 * 31 and the landing falls below q from 541 on. A coincidence class the
  base check does not catch" (L570-571), class (i); "The genuinely varying rules ... stay at the
  base-open share." (L572), class (iv); mode 'teeth': "A per-range constant again" with "23 and 119 at
  the bases 6 and 30 are not twins" (L577-578), class (i).
- e30. Standing after twenty-nine entries: "The evolutionary line is closed: no fitness or grammar over
  mirror rules has produced a walk that lands on a twin beyond chance without reading the landing, and
  none can, since every such walk's landing family is fixed by its gcd." (L589-591). Class (ii) (the
  reach theorem), with (iv) ("beyond chance"). The next heading, entry 30 (owner), opens an eighth form
  (L593).
- e31. Entry 30: "Six twin entries of fifteen ... A table with two keys, not a mechanism." (L609-611),
  instances "65, 425, 4631, 60119, 1021079 not" (L609), class (i); "No machine-varying walk under the
  distance fitness rises above the base-open share." (L624-625), class (iv).
- e32. Standing after thirty entries: "The evolutionary line, under every fitness tried, settles where the
  reach theorem says it must." (L634-635). Class (ii)/(iv).
- e33. Entry 32: "Verdict: whole-set mirrors either overshoot or are the base; the ones that fit land at
  the base-open share (a quarter to a third)" (L655-656). Class (i) for the overshoot (L645-648), (iv)
  for the share.
- e34. Entry 31: "Read plainly: the walk succeeds exactly when the landing is checked against the teeth of
  all the gears that can strike it, which is the sieve on the candidate ... it is a locator that reads
  the landing, not a walk that carries the residues." (L686-690). Class (iii) ("the sieve on the
  candidate"), resting on the memory table (L681-683). The carrying variant: "Worse at every memory"
  (L694), class (i).
- e35. Standing after thirty-two entries: "The evolutionary search has converged, under nine forms and
  seven fitness definitions, on the same two outcomes the reach theorem predicts. Loop stopped."
  (L707-709). Class (ii)/(iv). Entries 33 to 43, dated 2026-09-16, follow it.
- e36. Entry 33: "Lookahead lowers the count and does not remove it; a depth that never fails would be a
  search over the whole remaining walk, the sieve ... Verdict: no d-step local lemma to depth 3."
  (L717-721). Instances: "depth 3: 28 (twins 207; q = 431 with 14 such steps, 461 with 21)" (L716-717).
  Class (i) to depth 3; (iii) for "the sieve".
- e37. Entry 34: "Verdict: the count of missing keeping moves is set by the lookahead, not by the periods;
  a larger mirror is worse (the affordability limit again)." (L732-733). Instances: "152 of 170", "148
  of 170" (L728-730). Class (i).
- e38. Entry 35, residues as the cause of the failing steps: "So the failures are the affordability wall,
  not the residues" (L749-750). Instances: "q = 61 step 7, gear 31, column 2819: one candidate, struck by
  31; q = 79 step 7, gear 47: one, struck by 47" (L746-747). Class (i).
- e39. Entry 38, the softer target: "Beyond q^2 a column open to every gear up to q need not be prime (two
  factors above q), so the machine certifies nothing there: the softer range gives up the landing lemma,
  and the rates do not rise. Not pursued further." (L799-801). Class (ii) by the argument, (iv) for the
  rates; then dropped.
- e40. Entry 39: "The tail is not the machine one level down; it is the prefix plus one final flip whose
  existence is the twin statement on eighty spaced columns." (L820-822). Class (iii); the measured basis
  is that the minimum "is always at the last step, gear 5" (L815-816).
- e41. Entry 40: "it is short of a proof that the progression L + 60k holds a twin below q^2, which is the
  twin statement on a progression mod 30 - the descent's statement of 2026-09-15 with P_s = 30. Verdict:
  the walk's difficulty is a single arithmetic progression statement, not a shortage of candidates."
  (L839-843). Class (iii). A fixed K: "no fixed K works: at K = 40 a sample has no twin from q = 2000 on"
  (L843-844), class (i).
- e42. Entry 42, the last flip: "The last flip is redundant: the walk lands on the twin one step earlier"
  (L860); "So the walk has finished at the step before." (L865). Class (ii) by the argument L862-864,
  with the measurement "at all 57" (L864-865).
- e43. Entry 43, stopping at gear 11: "twin landings 33 of 92 ... the candidates exist, the rule does not
  pick them" (L881-883). Class (i).
- e44. Entry 43, a counting proof of the final step: "A count cannot prove it: the small gears strike
  about 2/h of the candidates each, and the sum over the gears diverges, so no counting bound leaves a
  survivor (and counting is not allowed here in any case). The requirement is the twin statement on a
  progression of modulus 84 inside the window." (L888-891). Class (iv) for the first sentence, (iii) for
  the second. This is the last line of the range.

## f. LOOSE ENDS

Limited to lines 1-892; lines 893-4043 were not read, so "not picked up" means not picked up before L892.

- f1. "a proof that the invariant 'every visited gear off its teeth' can always be kept, or that two
  repair flips always close a defect" (L234-235). Not produced in the range. The repair flips are not
  part of the construction as it stands at L884-886.
- f2. "Any provable walk needs a mechanism other than mirrors to control the residues above the base, or
  a proof of the window statement itself." (L356-357); again "What could: a mechanism other than mirrors
  that constrains the residues of the gears above the base, or a proof of the window statement by other
  means." (L445-446). No such mechanism is proposed in the range.
- f3. The one integer per primorial: "for every primorial P, some t at most about 2 P_prev / p (the reach
  at the smallest machine) has 2 t P - 1 and 2 t P + 1 both prime" (L161-162); "no rule found" (L163).
  After entry 11's eleven rules, nothing takes it up as a statement.
- f4. The tail of the settle walk: "the tail with the small gears is uncovered (recursive_walk.md, piece
  2)" (L793). Entry 39 measures the tail; no proof. Entry 41: "a prefix that settles every gear but 5
  (three quarters of it proved, the rest measured clean and with wide margins)" (L855-857).
- f5. The final step's requirement: "among the eighty columns L +- 84k, one is open to every gear from 5
  to q" (L887-888). Open at the end of the range.
- f6. K against q: "K must grow with q (no fixed K works ...), and any K growing like (ln q)^2 suffices in
  the measurement." (L843-844). The construction restated afterwards still reads "K = 40" (L870, L884);
  a K that grows with q is not built or run in the range.
- f7. Stopping at gear 11 with lookahead over 7 and 5: "the scoring only looks one gear ahead, so it does
  not enforce 7 and 5 together; the candidates exist, the rule does not pick them" (L882-883). A rule
  that enforces two gears ahead is not tried in the range.
- f8. The residue failures of entry 36 at K = 15: "at 1471, 1861, 2819, 2843 one step has more than three
  candidates in range and all are struck (a residue failure)" (L762-763). The K = 40 verification covers
  "every machine from 29 to 2000" (L782-783); 2819 and 2843 lie above it and are not reported at K = 40.
- f9. Machines above 2000 for the final construction: full verification stops at 2000 (L782-784); beyond
  it only "within 7 at the sampled machines 2003 to 4889" (L875), with no table.
- f10. Entry 31's evolution: "The run continues to see whether evolution finds a smaller memory with the
  same streak." (L674-675); then "the evolution itself was killed twice by the system's memory watchdog"
  (L678). The question is answered by the direct measurement (L681-686), not by the evolution.
- f11. The search in entry 2 ran "within the budget" of 200000 nodes and on machines 11 to 600 only
  (L39-43); not re-run with a larger budget.
- f12. Lookahead was measured "to depth 3" only (L716-721).
- f13. "The first defect appears at every stage of the walk, most often in the last fifth." (L201). Not
  taken further for the scoring walk of entry 13.
- f14. "It is the stack locator of 2026-09-15 and the repair walk of 2026-09-13 in closed form: the same
  object" (L276-277). Named; not developed in the range.
- f15. "the kernel's settle lemma" (L287): the kernel file is not named in the range.
- f16. The softer target (q, q#]: "Not pursued further." (L801), after one quick measurement on 74
  machines.
- f17. The toy machines: flex without repair "fails 11, 13, 17" (L215); at K = 40 "4 of 93, all toy
  machines (11, 13, 17, 23)" lack a keeping move and "the misses are among the toy machines" (L770-772).
  The construction's statements start at 29 (L782) or at the machines tested from 300 (L879).
- f18. "the affordability limit is a fact to build with" (L65): picked up (L696-697, L733, L750-754,
  L764). Listed here only to record that it was picked up.
- f19. As written: entry 32 precedes entry 31 (L637, L658); entry 30 says "the landing t + 2 P' takes
  fifteen values" and "Six twin entries of fifteen" while eleven values are written out, six twins and
  five not (L607-610); "the level-1 landing E_1" (L143) is used in entry 9 without a definition in the
  range; "three quarters of it proved" (L856) is stated without a count in the range.
- f20. The runs marked "running", "launched" or "continuing" (L410, L423, L461, L481, L497, L531, L552,
  L573, L602, L620) each have a result paragraph later in the range (L412, L425, L463, L483, L499, L533,
  L554, L575, L604, L622). The "Next" lines of entries 34 and 35 (L733, L739-740, L753-754) and "measured
  next" / "follows" of entries 36 and 39 (L774, L812-813) are each picked up by the next paragraph or
  entry.

## g. CONSTRUCTION ARGUMENTS

- g1. What a mirror walk carries (L14-16): "A walk from home on mirrors M_1, M_2, ... lands at -1 + 2
  (integer combination of the M_i), so the landing is -1 modulo the gcd of the mirrors: residue -1 is
  carried exactly for the gears dividing every mirror. To land in the window the gcd must be at most q^2
  / 2." Completed in the kernel (entry 21). Where it stops: "the guarantee it can give ends at the base"
  (L356).
- g2. How a step moves a phase (L17-19): "a step about a mirror holding the gear moves its phase by 0, any
  other step by the mirror size mod the gear, with the step's sign". Stated as proved.
- g3. Greedy cannot keep the invariant (L32-35): "the small gears leave few open phases and each step
  offers only 2K columns"; "the constraint tightens by one gear per step while the choices stay at 2K".
  Stops at the verdict of entry 1.
- g4. Backtracking (L43-49): "no branch survives the small gears once they are all visited"; "Visiting the
  small gears first leaves too few open phases for the later steps' 2K columns." Stops at "The block is
  the same joint condition as the final flip, spread over the steps instead of concentrated in one."
- g5. Affordability (L58-64): "centring one gear costs k up to that gear, so the move is up to 2 P g g'
  where g' is the previous gear; with both gears large that exceeds q^2"; "the large gears can be held
  (zero slip inside their own mirror) but not steered". Stops at "dead as a full walk" (L65).
- g6. A blind walk is a choice of D (L69-72, L82-83): "Every walk from home lands at -1 + 2D, open by
  construction exactly to the gears dividing D ... Every rule is open to the gears dividing D and blind
  to the rest." Stops at "which is the theorem itself in the machine's terms" (L117).
- g7. Handing forward (L107-108): "the flip keeps only the phases of the gears in its mirror; the origin's
  openness to the other gears is not carried, and the accumulated moves outrun the windows." Stops at
  "Verdict: dead." (L109).
- g8. The sub-machine's primorial cannot fit (L151-154): "Axis differences that are multiples of the
  sub-machine's primorial cannot fit: the primorial of the gears up to sqrt q passes q^2 once sqrt q >=
  11 ..., so a pair of flips can carry at most the largest primorial P_max at most q^2 / 2, and the
  landing is 2 t P_max - 1 with t free." Stops at "the integers are the secret knowledge" (L160) and "no
  rule found" (L163).
- g9. Base-only rules count ranges (L184-187): "D depends on the base alone, so the rule has one landing
  per primorial range ... its count over machines is a count of ranges." Used again at L370-377 and L393.
- g10. The flex walk's landing is a twin (L217-220): "Every landing is open to every gear by the walk's own
  check, hence a twin by the landing lemma". Stops at "it is not a closed formula (it reads its own
  phases) and it is not proved to always keep the invariant."
- g11. The owner's chain (L249-251, L260-261): "a gear striking the origin cannot be carried: from (5, 7)
  the gear 5 carries its own zero"; "'One potential kill' holds only when exactly one gear lies above
  the base; from machine 13 on there are three or more, and the landing at k = 1 is decided by their
  teeth jointly." Stops at "breaks at the fourth machine" (L263).
- g12. The twin mex (L278-281): "the mex's value is the record of the gears' teeth on the stretch, not a
  formula. The free regime, where the mex is provably below the bound, needs every gear above the base
  to exceed twice their count, which never holds inside a window for the full gear set". Stops there.
- g13. Settle and grow (L298-300): "each settle step is provable and cheap; what cannot be done is to keep
  every settled gear settled without holding it in the base, and the base is bounded by the window
  (newest-gear machine) or the unsettled gears outnumber the settled (twin-member machine)." Stops at
  "Same wall."
- g14. The gcd wall in the 'keep' chain (L313-315): "The settled gears outside the base (11 to 23) are not
  carried by the flip on 210 and the window allows one flip: the gcd wall." Entry 20 (L332-337): "the
  two flips available inside the window cannot satisfy six gears' two teeth each"; "the base bound
  trades flips for carried gears one for one".
- g15. The reach theorem's consequence (L350-357): "a mirror walk guarantees openness by construction to
  exactly the gears of its gcd, and inside the window that gcd is at most (q^2 + 1)/2, one primorial's
  worth. Chains of windows change nothing: every landing of every chain lies in -1 + 2 G Z for the gcd
  of all mirrors used". Kernel. The exact line where it stops: "Any provable walk needs a mechanism
  other than mirrors to control the residues above the base, or a proof of the window statement itself."
  (L356-357).
- g16. Why the grammar's best rules die (L370-377): "the landing 17 + 6 P_s is therefore one of four
  numbers ... from 17# on the landing 17 + 6 P_s is divisible by 17, the origin gear, at every primorial
  ... each dies at a fixed primorial by the reach theorem's own arithmetic."
- g17. Residue selection of one gear (L529-530, L537-538): "choosing the flip's own gear free settles that
  gear only, and the other gears take the landing at the usual share".
- g18. Residues as the fitness target (L578-581): "asking for residues rather than twins changes nothing,
  because a landing with few gears on a tooth is a landing that is a twin at most machines of its range,
  and the base-only landings are the only ones that hold a low count across a whole range."
- g19. No search over mirror rules can succeed (L443-445, L589-591): "widening the search over mirror
  rules cannot change that, since every rule lands inside the same family"; "none can, since every such
  walk's landing family is fixed by its gcd."
- g20. Whole field sets (L645-648): "Every set larger than a few gears overshoots the window at one period
  ...: their single flips never land inside. Only the base, the divisor sets of q +- 1, the top three
  gears, and small intersections fit."
- g21. What the full memory is (L671-674, L686-690): "The residue checking that makes the walk succeed is
  the full check of every visited gear, which at the last step is the openness of the landing to every
  gear: the sieve on the candidates."; "a bounded memory succeeds only as far as the unchecked gears
  happen to miss." Stops at "it is a locator that reads the landing, not a walk that carries the
  residues."
- g22. Carrying in the mirror (L696-697): "Carrying enlarges the mirror and leaves fewer periods inside
  the window, which costs more than the checks it saves: the affordability limit (entry 3) seen from the
  memory side." Again L730-731: "the mirror grows by a factor g_prev and few periods stay inside the
  range."
- g23. Lookahead (L717-720): "a depth that never fails would be a search over the whole remaining walk,
  the sieve. The flex rule of entry 14 (scoring by the next step's options) is depth 2 with a
  preference, which is why it lacks a keeping move at 27 machines against 46 here."
- g24. The failing steps (L749-752): "at the large gears the mirror 2Pg is a sizeable fraction of q^2 and
  one or two candidates fit; when those happen to be struck there is no keeping move. Where several
  candidates fit, one keeps at nearly every step." Continued, not stopped: "shrink the mirror at every
  step to {2, 3, g} (P = 6) ... so that q/(12 g) or more candidates fit at every step" (L753-754); "the
  small mirror removes the affordability failures as expected" (L764); "The candidate count per step now
  runs from about q/12 at the top gear to q^2 / 60 at gear 5." (L766-767).
- g25. The free regime (L790-793): "with the visited gears all larger than twice their number, a keeping
  move among 2n + 1 consecutive candidates exists, exactly. Covers the descending walk's early steps".
  Kernel. The exact line where it stops: "the tail with the small gears is uncovered".
- g26. Beyond the square (L799-801): "Beyond q^2 a column open to every gear up to q need not be prime
  (two factors above q), so the machine certifies nothing there". Stops at "Not pursued further."
- g27. Where the difficulty sits (L815-822): "the MINIMUM over the tail steps is always at the last step,
  gear 5, where every gear is visited"; "the last step's margin is a handful and will shrink as q grows
  unless the periods grow with it". Stops at "one final flip whose existence is the twin statement on
  eighty spaced columns."
- g28. Room against proof (L837-841): "The K needed grows slowly ... and stays far below what the window
  affords (K up to q^2 / 120). So the last step is never short of room; it is short of a proof that the
  progression L + 60k holds a twin below q^2".
- g29. The last flip cannot settle gear 5 (L862-869): "The last flip's mirror {2, 3, 5} has move 60k, and
  5 divides 60, so the flip PRESERVES the phases of 2, 3 and 5: it cannot settle gear 5. Gear 5 must
  already be open at the column before it."; "at the gear-7 step the score prefers candidates whose next
  step (gear 5) has keeping moves, and since the gear-5 move preserves 5, a candidate with any such
  option must itself be open to 5; being open to every gear from 7 up as well, it is a twin. The
  lookahead is not a heuristic here, it is the carrier of gear 5's condition." The exact line where it
  stops: "The tight requirement is that step's: one of its eighty candidates L +- 84k must be open to
  every gear from 5 to q." (L872-873).
- g30. Why stopping at gear 11 fails (L882-883): "the scoring only looks one gear ahead, so it does not
  enforce 7 and 5 together; the candidates exist, the rule does not pick them."
- g31. Why a count cannot close the final step (L888-891): "the small gears strike about 2/h of the
  candidates each, and the sum over the gears diverges, so no counting bound leaves a survivor". The
  exact line where the range's construction stops: "The requirement is the twin statement on a
  progression of modulus 84 inside the window." (L890-891).

LANE 11 COMPLETE
