# research/proof/step_evidence.md

## Objects

- a1. The stack by squares, in this document's vocabulary (L5-7): "cuts c_1 = base, c_{k+1} = p_k^2 with p_k
  the first prime at or above c_k; section k = [c_k, c_{k+1}); machine k = the primes of section k, machine
  1 taking every prime from 5; a slot is (n, n + 2) with n = 5 mod 6".
- a2. Chain and link (L11-13): "Chain from base 3: cuts 3, 9, 121, 16129, 260,467,321 (first gears 3, 11,
  127, 16139 ...)"; "Twin-gear pairs per link".
- a3. The step (L86): "the step at link k is exactly 'that record is shorter than the section'"; in section
  1's heading (L9): "Every computed link of every chain holds twins".
- a4. The arc (L17-18, L63-64): "the first twin above q^2 lies below the long arc of q"; the interval
  "(q^2, q^2 + 4q]".
- a5. Blind offsets / blind classes (L43-46): "Relative to a prime square, gear g strikes offset i iff -6i or
  2 - 6i is a nonzero square mod g; the blind classes per gear number 1 + (pairs of nonzero squares
  differing by 2)"; "Gears 5 and 7 are jointly blind at i = 5, 10, 12, 17 mod 35."
- a6. Twin gears and their collisions (L31-34): "slots struck only by machine 1's twin gears"; "Collisions of
  a twin pair (slots struck by both members)".
- a7. Control start (L47-49): "The census of ALL twins below the arc against a control start".
- a8. Availability fractions (L50-51): "exact availability fractions (1, 2/3, 1/2, 1/3, 1/6 of the primes q
  per class mod 35)".
- a9. Composite record (L84-86): "the composite record of machines 1..k on the section is the longest
  twin-free run of slots inside it".
- a10. Core leftover and tail strikes (L116-118): "the core's LEFTOVER K(w) on a window w of L slots (slots
  struck by no gear <= 6L + 1) against the tail's strikes T(w) (gears in (6L + 1, cut), at most one slot
  each per window)".
- a11. Leftover types (L150-151): "PP (both prime: a twin), P+C (one prime, one two-prime product), C+C".

## Laws, each with its status

- b1. (L11-16) Every link holds twins: chain from base 3 with twin-gear pairs "1 ..., 8, 276, 1,027,948"; "Chains from bases 5, 7, 11, 13, 17, 19, 23 (cuts to 7,946,761 and 260,467,321): every link holds twins;
  the first twin above a cut is at most 160 numbers above it (5.3 cycles, base 7 at cut 2809)". Status:
  measured.
- b2. (L17-19) First-twin scan: "for every prime q to 200,000 (17,981 primes) the first twin above q^2 lies
  below the long arc of q, 0 exceptions, median 0.09% of the arc, worst 77% at q = 53"; to q = 10^6 (78,495
  primes) "0 exceptions"; to q = 10^7 (664,576 primes) "0 exceptions; ... worst still q = 53 at 77%
  (53^2 = 2809, first twin 2969, 160 numbers above the cut)". Status: measured, exceptions 0.
- b3. (L23-24) Band structure cycle by cycle: "At the start of every section k >= 2, per cycle of 30 for 200
  cycles: twins = slots open under machines 1 .. k-1, cycle by cycle, at every base (base 23, section 2:
  totals 125 = 125)". Status: measured.
- b4. (L24-26) "The newest machine engages only from the NEXT cut (gear g of machine k has its first genuine
  strike at g x p_k >= c_{k+1})". Status: stated as exact.
- b5. (L31-36) Section-2 strike split at base 23: "slots struck only by machine 1's twin gears 23,064, only
  by its other gears 2,782, by both 19,928, open 2,918 (base 23, 48,692 slots)"; collisions "8.6 to 10.8%
  where (5, 7) dominates (bases 5 to 23, section 2), 0.6 to 4.8% on later sections". Status: measured.
- b6. (L36-38) "By arithmetic a twin pair collides on 4 of every p(p + 2) numbers against 4 of every p it
  strikes, a waste near 1/(p + 2); measured on the anchored slots it is 2 to 5 times that for the small
  pairs." Status: arithmetic statement plus measurement.
- b7. (L43-45) Blind-class count per gear: "verified against brute force at 76 primes to 400 with 0
  mismatches". Status: measured, exceptions 0.
- b8. (L46-47) "Among the first twins above prime squares to 50,000, the four most frequent offsets are 10,
  17, 12, 5 (332, 219, 188, 158 of 5,130): the blind classes." Status: measured.
- b9. (L47-51, L70-72) Census: "322,186 twins above squares against 321,052 above controls (ratio 1.0035)"; "The class census matches the availability fractions exactly (17: 51,698 against 7: 33,700 is 1.53,
  availability 1 against 2/3)". Status: measured, q to 20,000.
- b10. (L69-70) Blind-class share of first twins: "30.0% at 2 x 10^5, 28.9% at 10^6, 28.1% at 10^7, against
  26.7% uniform". Status: measured.
- b11. (L84-106) Composite record per section (table L89-101, sieve to 3 x 10^8): record / length from 0.21
  down to 1.3 x 10^-5; "The record inside a section is the largest twin gap inside it"; "Along the base-3
  chain the record grows 4, 46, 579 slots while the section grows 19, 2,668, 43 million". Status: measured.
- b12. (L121-129) Supply against demand over every window of the record length: windows with T >= K
  "100.00%" (base 3 section, L = 579), "99.95%" (base 7, L = 254); "exactly one window per section is
  twin-free". Status: measured, three sections.
- b13. (L148-150) "A leftover slot's members have no prime factor <= 6L + 1, and every member is below the
  section's top c_{k+2} < (6L + 1)^3, so each member is a prime or a product of exactly two primes above
  6L + 1." Status: stated as exact.
- b14. (L153-156) Leftover types: record stretch "0 / 9 / 3" (base 3, L = 579) and "0 / 1 / 0" (base 7,
  L = 254); 300 random stretches mean "13.9 / 5.6 / 0.7" and "9.4 / 1.0 / 0.07"; twin-free among the random
- b15. (L63-66) "The expected number of twins in (q^2, q^2 + 4q] by the twin density near q^2 is about
  1.3 q / ln^2 q: 4 at q = 53, 5 x 10^4 at q = 10^7." Status: stated estimate.

## Regularities whose mechanism is open

- c1. (L17-19, L66-67) The first twin above q^2 lies below the long arc for every prime q to 10^7, 0
  exceptions; "the worst case, q = 53 at 77% of the arc, has not moved since 10^4". Account given: "a count
  with a growing margin" (L63).
- c2. (L13-16, L56-57) "the first twin within a few cycles of the cut" at every computed link (offsets 2,
  16, 10 numbers on the base-3 chain; at most 160 numbers).
- c3. (L37-38) Twin-pair collision waste "measured on the anchored slots it is 2 to 5 times that for the
  small pairs" - mechanism: open for the factor.
- c4. (L129) "exactly one window per section is twin-free" in all three sections measured, while "the tail
  has enough strikes to cover the core's leftover in essentially every window".
- c5. (L129-132) The record run "is a window where the core's leftover is below average (12 against 20; 1
  against 10)"; at base 23 section 2, K = 0. Account given: "a coincidence of K independent placements"
  (L134).
- c6. (L69-70) The blind-class share falls 30.0%, 28.9%, 28.1% toward 26.7%; described as "fades with q",
  mechanism: open.
- c7. (L153-156) The record stretches have 0 PP while all 300 random stretches of the same length have PP
  (twin-free among the random: 0), with mean PP 13.9 and 9.4.

## Construction arguments

- g1. (L24-27) "The newest machine engages only from the NEXT cut (gear g of machine k has its first genuine
  strike at g x p_k >= c_{k+1})".
- g2. (L33, L36-39) "The twin gears dominate because the smallest gears (5, 7, 11, 13, 17, 19) are twins"; "By arithmetic a twin pair collides on 4 of every p(p + 2) numbers against 4 of every p it strikes".
- g3. (L43-46) "gear g strikes offset i iff -6i or 2 - 6i is a nonzero square mod g ... Gears 5 and 7 are
  jointly blind at i = 5, 10, 12, 17 mod 35."
- g4. (L84-86) "Inside section k+1 the slots struck by machines 1..k are all slots but the twins (band
  structure), so the composite record of machines 1..k on the section is the longest twin-free run of slots
  inside it, and the step at link k is exactly 'that record is shorter than the section'."
- g5. (L116-118, L127-138) "The small gears cover their ordinary share of every window (5 covers 2/5, 7
  covers 2/7). Supply never binds"; the tail gears strike "at most one slot each per window".
- g6. (L148-150, L158-162) "every member is below the section's top c_{k+2} < (6L + 1)^3, so each member is
  a prime or a product of exactly two primes above 6L + 1"; "The step at the core is therefore: among the
  core's leftover slots of a stretch, whose members are all P or P1 P2, at least one is PP."
- g7. (L77-79) "the recursion of the construction: a machine's gears are the survivors of the machines
  below."

## The owner's words

none. (No instruction, idea or prediction of the human is quoted or attributed in this document. "What
remains for the lanes", L58, and "That is where the Friday lanes go", L79, are the document's own planning
lines.)

## Open leads

- f1. (L58-59) "What remains for the lanes: a property of a section's survivors, not a count, that the
  squaring preserves."
- f2. (L77-79) "The one input no counter-machine reproduces remains the recursion of the construction: a
  machine's gears are the survivors of the machines below. That is where the Friday lanes go".
- f3. (L108-110) "what the recursion would have to supply is a reason the record of machines 1..k, which are
  the survivors of the sections below, cannot reach the length of the section above them."
- f4. (L136-138) "what would have to be bounded is the core's minimum leftover over positions, which is the
  real-phase record of the core machine, the thing the loaded record rule bounds only with free phases."
- f5. (L140-144) "Net for Friday: ... It would have to be in the core's real-phase leftover: why the machines
  below, whose gears are the survivors of lower sections, cannot leave a window of the section's length
  with zero leftover."
- f6. (L161-162) "The step at the core is therefore: among the core's leftover slots of a stretch, whose
  members are all P or P1 P2, at least one is PP." Nothing after L164 picks it up.
- f7. (L51-52) The blind-count score: "not claimed".
- f8. (L37-38) The 2-to-5-times collision excess for small pairs: not followed.
- f9. (L121-125, L153-156) Supply/demand was run on three sections and leftover types on two (base 3 and
  base 7), with 300 random stretches each.
