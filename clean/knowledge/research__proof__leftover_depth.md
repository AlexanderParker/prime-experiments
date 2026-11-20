# research/proof/leftover_depth.md

## Objects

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

## Laws, each with its status

- b1. S17 (THE OMEGA THRESHOLDS), status "proved; the two-prime lemma extended to every j" (L467). "Let
  q = nextprime(t'). The smallest t'-rough number with Omega >= j is exactly q^j, and q^j itself is
  t'-rough with Omega = j." Proof L473-474. Kernel names cited for the j = 2 and j = 3 cases:
  CoreLeftover.prime_of_rough_lt_sq / twin_of_rough (L470), primeOrSemiprime_of_rough_lt_cube (L471). General j is not stated as in the kernel: "kernel-ready" (L814) and "For the Formalist" (L850-852). Verified "exactly, 0 exceptions" (L476): "11 of 11 for Omega = 2, 5 of 5 for Omega = 3, 2 of 2 for
  Omega = 4, and 0 core-free members with Omega >= j anywhere below q^j" (L496-497).
- b3. The Omega-census and the PP share "are functions of u = ln n / ln t'
  alone, to 2.7% relative over t' from 301 to 3475, with a residual that is monotone in t'" (L240-243). Range: base 3 section 4, eight L' (50 to 579), bins 2.0 to 2.9; spread per bin 0.75% to 2.74% (L207-218).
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

## Regularities whose mechanism is open

- c1. The base-3 bump. Base 3, L' = 400: 83 runs against 54.23 predicted, +4.33 sd (L551); in bins u = 2.3
  (21 against 10.42, +3.29) and 2.4 (60 against 41.86, +3.20) (L589-591); under one fixed core "one bump,
  confined to twin gaps of 400 to 450 slots: 66 observed against 38.6 predicted" (L650-651); model-free
  ratio 1.84 (L678-679). "it has no candidate mechanism" (L669); "it has no positional and no length
  structure. Recorded as an unexplained fluctuation of one band on one section, not as a claim" (L685-687).
- c2. The compensating deficit just below the bump: "[300, 375) holds 486 against 534.5 - so over the whole
  range [300, 450) the section has 602 twin gaps against 620.6 predicted, i.e. BELOW the independent
  count" (L651-653). mechanism: open.
- c3. The sign reversal on the other section: "Base 7 at L' = 150 and 200 (0.59 and 0.79 of its record)
  sits at -1.56 and -1.82 sd; base 3 at L' = 400 (0.69 of its record) at +4.33" (L664-666). mechanism: open
  given.
- c4. The "about 85%" of fuels at or above the cut at every L' on base 3 (83.3% to 85.4%, L717-723,
  L750-752). The 100% at the record is given a reason ("at the top of the section where m / P1 > m / p_k
  > c is forced", L753-754); the near-constant 85% over L' = 50 to 400 is given none beyond "a property of
  where in the section the stretch sits" (L756), and is listed under "Measurement with no structural
  content" (L839).
- c6. The residual drift of the type share with t': "a smooth monotone drift downwards as t' grows,
  several sampling errors wide at the ends" (L221-222).
- c7. The variance ratio is above 1 at every G and rises monotonically, 1.0005 at G = 250 to 1.0017 at
  G = 550 (table L621-631). The document reads it as "exactly on the model" (L658); no remark on the sign
  or the monotone rise.
- c8. The independent-slot count itself: 14 of 15 lengths within 1.9 sd, and 409,251 runs above depth 3 at
  +0.6 sd (L550-551, L579-581).

## Construction arguments

- g1. Therefore the Omega-census of core-free members, and the PP share among core-open slots, should be
  functions of u alone".
- g2. T18 (L57-61): "A t'-rough number with Omega >= j is at least q^j with q = nextprime(t'). So
  Omega >= 2 begins exactly at q^2 ... and Omega >= 3 exactly at q^3". Did not stop: completed as S17,
  "A t'-rough number with j prime factors counted with multiplicity is a product of j primes each at
  least q, hence at least q^j; and q^j has exactly j. QED." (L473-474).
- g5. The two sections cannot differ at fixed t': "'core-free member with Omega = j at depth u' is a
  property of the number and of t' alone and does not know which section the number is in" (L224-226). Completed as an identity (L229).
- g6. The step at the core, stated as a cannot: "the products of two survivors of the core cannot meet
  every core-open slot of a stretch as long as the section's record" (L778-779).
- g7. Why the fuel fraction is 100% at the record: the record "sits at 255.9 M of 260.5 M, i.e. at the top
  of the section where m / P1 > m / p_k > c is forced" (L753-754).
- g8. Calibration by convexity: "p varies inside it, which by convexity makes a bin-calibrated prediction
  of 'no twin here' too small" (L598-599).
- g9. Overdispersion: "Local overdispersion of the twins relative to the core-open pattern is the one
  mechanism that would manufacture extra long gaps, and at the second moment there is none." (L661-662).
- g10. Start clustering: "a single twin gap contributes one start per position it covers and its K drifts
  along the gap. The run count is the only event count." (L831-832; also L553-555).
- g11. Core-free clause: "a member at most t' is never core-free (it is divisible by itself); that clause
  bites only when t' exceeds sqrt(c'), which on this grid happens only at base 7, L' = 579" (L117-119).
- g12. P7: min K falls to 0 for short L' because "the core alone covers a stretch of L' slots somewhere in
  the section: S12, R(t') >= L'" (L87). Held; crossing between L' = 200 and 300 (L805).
---

## The owner's words

- d4. The brief's predictions P1-P4 ("brief's numbering", L79; "the brief's P2 > n / p_k", L713). Author of
  the brief not stated in this document ("The brief is the last paragraph of that file", L7). (L675 "Fourth and fifth measurements (manager, model-free)" is attributed to the manager, not the owner.)

## Open leads

- f1. The bump, two of the three proposed attacks: "on the base-3 section split into two halves, to see
  whether the bump is one region's or the whole section's; and the same decomposition with the core fixed
  at several t', to see whether the bump moves with the core (a property of the model) or stands still (a
  property of the twin gaps)" (L845-849; also L672-673). The third-section attack was run (sixth
  measurement, L690-707); the halves split and the several-t' sweep are not recorded as run. (The fifth
  measurement gives positions of the 66 gaps, L683-685, but not a halves decomposition of the bands.)
- f2. "the question is closed unless a mechanism is proposed that singles out the base-3 section" (L707):
  conditional; mechanism: open proposed in the document.
- f3. "For the Formalist. S17 is a few lines on top of CoreLeftover ... S20 is two lines given S17 and
  c' = p_k^2." (L850-853). No record in this document that either was formalised for general j.
- f5. Base 7 sitting at -1.56 and -1.82 sd at L' = 150, 200 (L664-666): recorded, not measured further.
- f6. "the record's depth grows along the chain 1.35, 1.69, 2.37, about 4 next" (L5-6): the section whose
  own record sits at depth about 4 is not measured here; only the diagnostic grid reaches u > 3.8 (L147-149).
- f7. 'At least one core-open slot of a stretch as long as the section's
  record is a twin', i.e. a lower bound on the count of PP among K independent leftovers." (L841-842). Left as the open root.
- f8. Base 7 "reaches no Omega = 3 member at any L' on the grid; it is the control" (L149-151): the
  above-depth-3 test (S22) therefore rests on one section (base 3), L' = 50, 75, 100 only (L565).
