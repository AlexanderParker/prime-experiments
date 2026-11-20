# research/proof/stacked_squares.md

## Objects

- a1. Anchor (L141): "the primes 2, 3, 5 as one object, period 30".
- a2. Cycle (L141-144): "Cycle j = the integers 30j .. 30j + 29 with its three twin slots (30j + 11,
  30j + 13), (30j + 17, 30j + 19), (30j + 29, 30j + 31); the six slot numbers are exactly the numbers of the
  cycle coprime to 30 other than 30j + 1".
- a3. Machine 1 (L144-145): "the engine = the primes 7 .. q (g_1 = 7)".
- a4. Machine 2 (L145): "the primes in [q', q'^2], q' the next prime after q (g_2 = q')".
- a5. Machine k + 1 (L145-148): "the primes from the next prime after machine k's largest gear (which is the
  first prime above g_k^2 ...) to the square of that prime (g_{k+1} = nextprime(g_k^2), gears
  [g_{k+1}, g_{k+1}^2])".
- a6. Last machine (L148-149): "the first one whose square exceeds q#; its gears are the primes from g_K to
  q#"; described as "home-and-echo only" (L74-75, L202-203).
- a7. Strike classes (L149-152): "Each machine strikes the multiples of its gears (phase zero); a slot
  (a, a + 2) is struck if a or a + 2 is; a cycle is OPEN for a machine if none of its three slots is struck,
  CLOSED if all three are, MIXED otherwise".
- a8. OWN and NEW strikes (L152-153): "The machine's OWN strikes include its echoes; its NEW strikes are the
  numbers whose smallest prime factor is one of its gears."
- a9. Home strike and echo (L44-46): "a home strike (the number is a gear of k) or an echo (the number is
  p x c with p a gear of k and c < g_k, so c has a prime factor below g_k, in a lower machine or the
  anchor)".
- a10. Square part and band (L155-157): "The square part of machine k is the half-open range [1, g_k^2) and
  its band is [g_k^2, g_{k+1}^2), capped at q# + 1".
- a11. Boundary cycle (L161): "the one cycle that straddles g_k^2 (the boundary cycle)".
- a12. Cycle at q# and top cycle (L162-163): "The cycle at q# is j = q#/30 (numbers q# + 11 .. q# + 31); the
  top cycle inside the period is j = q#/30 - 1 (numbers q# - 19 .. q# + 1)."
- a13. Cumulative cofactor (L169): "A cumulative cofactor R_k (every prime below g_k divided out)".
- a14. Band coordinate (L104): "the coordinate u = ln x / ln g_k (u from 2 to 4 on the band)".
- a15. Independence ratio (L109-110): "The ratio (jointly open slots) / (product of the individual open
  fractions x slots) on a band".
- a16. Double-home slots (L113-114): "the slots of machine k + 1's square part on which machine k + 1 makes
  two home strikes".
- a17. The square map (L688-689): "the map j -> floor((30j + 11)^2 / 30)".
- a18. K_band (L205): "K_band = 1 + floor(log2(theta(q) / ln q'))", "theta(q) = ln q#" (L76).

## Laws, each with its status

- b1. Claim A, the band structure (L44-49; proof L215-223; T2 L228-263): below g_k^2 every strike of machine
  k is a home strike or an echo; on the band a slot open under the anchor and machines 1..k is a twin prime
  pair. Status: proved in the document ("Proof (two lines)"), verified "0 exceptions at all 23 machine
  instances" and "0 mismatches at all 16 bands"; "it is the known cap X6 ... It is not new" (L126, L226).
- b2. Law S1 (L265-273): "For every prime g >= 7, g^2 = 1 or 19 (mod 30) ... g^2 is always the upper member
  of a twin slot ... the first genuine strike of machine k is on a twin slot of the boundary cycle."
  Status: argued; "Verified at all 23 instances".
- b3. P1 home-strike classes (L68-70, L130, L230-232): "Home strikes on the square part are exactly the gears
  of the machine in the classes +-1, +-11, +-13 (mod 30)"; "new strikes below the square = home strikes =
  gears in the slot classes, not-home 0 (T2)". Status: verified at every machine.
- b4. Law S3, the single-gear cycle law (L423-434; P4 L88-96): "a gear >= 11 strikes at most one number per
  cycle, gear 7 at most two, and no gear >= 7 closes a cycle alone. A machine all of whose gears are >= 11
  (every machine k >= 2) closes a cycle only with three distinct gears, one per slot." Status: "known,
  README glossary and anchor_cycles.md item 2"; verified, minimum 3 distinct gears in every sample for
  machines 2 and 3 (T8, "500 cycles sampled where there are more"), engine minimum 2.
- b5. Law S4, the band composition law (L451-459): "On the band of machine k >= 2, a slot number n is open
  under machine k iff n is g_k-smooth, or n = m r with m g_k-smooth and r a prime >= g_{k+1}." Status:
  "exact"; proof given L453-455; "Verified as an assertion of the script at every banded machine k >= 2 and
  every q ... 0 failures". Corollary (L458-459): "on its square part a machine's open numbers are exactly
  the g_k-smooth ones".
- b6. Band-profile model (L464-473): "the prime part (30/8)/ln x matches within 0.01 from u = 2.5 on at
  every band and within 0.05 in the first bins of machine 2"; the smooth-times-prime part "matches within
  0.025" and "switches on at u = 2 + ln 7 / ln g_k where 7 x g_{k+1} enters". Status: measured (T4).
- b7. Law S5, the half law (L559-569): "For a machine with gears exactly the primes of [g, g^2],
  prod (1 - 1/p) = ...
- b8. Law S6, the rough-to-prime law (L597-614): "On band k a slot number is open under machines 1..k-1 iff
  all its prime factors are >= g_k (g_k-rough), and open under machines 1..k iff it is prime ... machine k's
  entire action is to strike the g_k-rough composites, and every one of its strikes there is new"; ratio
  "P(prime | rough) / P(open under k)"; Status: "exact"; measured T4,
  T5.
- b9. Law S7, the cross-machine identity (L647-658): "For k >= 2, the gears of machine k + 1 are exactly the
  primes of band k ... the twin prime pairs of band k are exactly the slots on which machine k + 1 makes
  two home strikes". Status: "exact by construction, verified"; "0 mismatches" at all 16 bands (T6); "The
  engine is the exception".
- b10. Band starts chain (L654-658): "the start of band k + 1 is the square of the first prime above the
  start of band k: 121 -> 127^2, 169 -> 173^2, ... In log scale band k spans [2 ln g_k, 4 ln g_k] up to the
  gap to the next prime, so each band is twice as long in ln x as the one below". Status: by construction.
- b11. Law S8, the cycle at q# (L703-716; T7): "q# + e is struck by a prime p <= q iff p | e. So under the
  engine it is open for q <= 7 and mixed from q = 11"; "Under the machines k >= 2 the cycle at q# is open at
  0 of 16 instances: mixed at 7 ... and closed at 9". Status: argued for the engine; measured for k >= 2.
- b12. S9, the machine count (L201-207): "K_band = 1 + floor(log2(theta(q) / ln q')) (S9): 2, 2, 2, 3, 3, 3
  at q = 7 .. 23, exact at all six"; "A fourth banded machine first appears when theta(q) >= 8 ln q', at
  q = 41". Status: derived, checked at six q; the q = 41 statement is computed from theta, not run.
- b13. Machine table (L127, T1 L175-199): "g_3 = 127, 173, 293, 367, 541, 853 and g_4 = 134699, 292693,
  727613". Status: exact computation.
- b14. Square part of machine 2 (L377-381): "closed at every cycle but zero to two: 3 of 3, 5 of 5, 8 of 9,
  9 of 11, 15 of 17, 25 of 27 closed at q = 7 .. 23 ... Open cycles: none at any q." Status: measured,
  exceptions named (cycle 0 from q = 13, cycle 3 from q = 17).
- b15. Square part of machine 3 (L383-389): open cycles "5, 11, 13, 18, 36, all of them cycles whose six
  numbers are g_3-smooth"; last at "j = 4 (g_3 = 173), 44 (g_3 = 293, 367, 541 ...) and 4986 (g_3 = 853)". Status: measured, with S4 corollary as the reason.
- b16. Engine at CRT on band 3 (L641-643): "0.3564514 measured against 0.3564513". Status: measured.
- b17. Square map at the chance rate (L688-691): "rates 0.50, 0.66, 0.52 against machine 3's closed density
  0.58, 0.59, 0.49". Status: measured (4, 35, 174 mapped cycles).
- b18. Per-slot strike counts (L826-827): "equal across the three slot types to within 3 % on band 2 and
  0.05 % on band 3, as the class-free residue set predicts". Status: measured.
- b19. Jointly open cycles (L415-417): "0, 0, 1, 2, 3, 5 on band 2 at q = 7 .. 23 and 2, 31, 243 on band 3,
  at j = 601, 3261, 5523, 13075, 22119, 33411, ...". Status: measured.
- b20. Longest twin-free runs on band 3 (L417-419): "30 cycles at j = 6264 (q = 17), 50 at j = 95632
  (q = 19) and 100 at j = 4542781 (q = 23; numbers 136,283,430 .. 136,286,460)". Status: measured.

## Regularities whose mechanism is open

- c1. (L833-835) The last open cycle of a machine's square part: "j = 4, 44, 44, 44, 4986 for g = 173, 293,
  367, 541, 853 - finite for every g by Stormer's theorem, with no rule visible in five values".
- c2. (L471-473) The smooth part of S4: "0.00-0.05 on machine 2's band and 0.12 -> 0.03 on machine 3's; no
  model is offered for it".
- c4. (L709-711, L803) Machine 3 is closed on the cycle at q# "at q = 7 .. 23" (every q run); mechanism: open
  given. The only account offered is for openness: "0 of 16 is what chance gives" (L711-712).
- c5. (L713-716) "machine 3's new strikes on the cycle at q# are empty at q = 17, 19, 23 (all its strikes
  there are echoes of the engine and machine 2), and the top cycle is open under the last machine at q = 17
  (510491 .. 510511 are all 134683-smooth) and under no other."
- c6. (L127, L206-207) "the manager's log2(q / ln q) = 1.85, 2.20, 2.34, 2.59, 2.69, 2.87 rounds to the same
  values" as K_band at all six q.
- c7. (L432-433, T8 L440-449) Gear-count histograms of closed band cycles "peaking at 5 gears and reaching
  11"; filed as "Measurement with no structural content" (L824-826).
- c8. (L137, L824-825) Longest closed runs: "4, 5, 8, 8, 9 for machine 2; 15, 30, 25 for machine 3" (not
  monotone in q for machine 3); positions repeat across q ("3573 at q = 17 and 19") "because the numbers
  are the same, which is structure of the trivial kind".

## Construction arguments

- g1. Claim A (L215-223): "Let n < g_k^2 be a slot number struck by machine k, so p | n for a gear p of k,
  p >= g_k. Write n = p c. ... c = n/p < g_k^2 / g_k = g_k, so every prime factor of c is below g_k ... the
  strike is an echo. For the band: a slot number n < g_{k+1}^2 with no prime factor below g_{k+1} is prime".
- g2. S1 (L265-268, L272-273): g^2 = 1 or 19 (mod 30), "Hence g^2 is always the upper member of a twin slot
  ... the inclusive square part [1, g_k^2] would make claim A false at exactly one number per machine."
- g3. P1 (L68-70): "the gears in the class +-7 sit next to a multiple of 5 and never strike a slot at home."
  Stopped there (verified L230-232).
- g4. S3 / P4 (L91-96, L426-430): "A gear closes a cycle alone iff one residue carries all three slots,
  which needs g to divide a difference from each of {4, 6, 8} and {10, 12, 14}: only 2 and 3, both in the
  anchor. So NO gear >= 7 closes a cycle alone; a gear >= 11 strikes at most one slot per cycle".
- g5. S4 (L453-455): "n < g_{k+1}^2; n free of primes in [g_k, g_k^2] factors as m times primes above g_k^2;
  there is no prime in (g_k^2, g_{k+1}) by the definition of g_{k+1}, so those primes are >= g_{k+1}, and
  two of them would exceed n." Continued L461-464: "The open density of machine k on its band is not
  prod(1 - 6/g) and cannot be".
- g6. "The construction therefore makes every
  machine an equal-weight object".
- g7. S6 (L597-606): "machine k's entire action is to strike the g_k-rough composites, and every one of its
  strikes there is new (a rough composite has no factor below g_k, and its smallest prime factor is at most
  sqrt n < g_{k+1}, so it lies in machine k) ... At the start of the band every rough number is prime
  except g_k^2 and g_k g_k' (a rough composite is at least g_k^2)".
- g8. S7 (L647-658): "band k = [g_k^2, g_{k+1}^2), there is no prime in (g_k^2, g_{k+1}), and g_{k+1}^2 is
  composite"; "Consequently the twin prime pairs of band k are exactly the slots on which machine k + 1
  makes two home strikes". Chain reading L660-665.
- g9. S8 / P3 (L79-82, L703-706): "The cycle at q# is the mirror of cycle 0: q# + e is struck by a prime
  p <= q iff p divides e."
- g10. S9 (L203-206): "Since g_{k+1} = nextprime(g_k^2) makes ln g_k double at each step, the last banded
  machine is the largest k with g_k^2 <= q#".
- g11. Square part of machine 2 (L381-383): "below q'^2 machine 2's strikes are its gears and the echoes
  p x c with c <= q, and the gears are so dense there (three quarters of the primes in [q', q'^2] sit on
  slots) that every slot carries one or an echo." Stopped there.
- g12. Band start (L400-407): closed cycles "whose three composite members are semiprimes with one factor in
  the engine and one in machine 2 ... and they stay closed while a factor of each stays inside the machine".
- g13. Closed cycles against CRT (L591-595): "a cycle is closed when each of its three slots has a struck
  member and the struck members at the start of a band are the rough composites and echoes, fewer than CRT
  for machine 2 (primes dense) and more for machine 3." Stopped there.
- g14. The last machine (L165-169, L209-211): "the cofactor is asserted to be 1 or a prime >= g_K, which is
  the content of the cap"; "every gear above q# is idle". Stopped there.

## The owner's words

No sentence of the owner is quoted verbatim in this document.
- d1. (L7-8) The owner's construction, as cited: "the owner's construction of 2026-09-07 (README glossary,
  'Machine k, square part, band'), spawned by the observation that the manifold as one machine is a mess of
  interactions."
- Not the owner (recorded for attribution): claims A-D are "the manager's" (L42); the scorecard column
  headed "owner" (L124) holds "manager" or "builder"; "the manager's expectation" (L54); "The brief's
  inclusive square part [1, g_k^2]" (L157).

## Open leads

- f1. (L833-837) "Genuinely open on the part alone: (i) the last open cycle of a machine's square part ...
  an attack would tabulate it for every prime g to 10^4 and compare with the largest pair of consecutive
  g-smooth numbers".
- f2. (L837-839) "(ii) A model for the smooth part of S4 among numbers coprime to 30 at small g (measured
  0.12 -> 0.03 on band 3), where Dickman's rho does not apply; the attack is the saddle-point density with
  the local factors of 2, 3, 5 removed."
- f3. (L829-831) "'every band holds a twin' ... and any bound on the longest twin-free run of cycles on a
  band."
- f5. (L207-209) "A fourth banded machine first appears ... at q = 41" - stated from theta; no machine above
  q = 23 is built here.
- f6. (L84-85) "For machines k >= 2 the cycle at q# is struck iff a gear of k divides one of the six numbers;
  no closed form".
- f7. (L432) T8 is a sample: "500 cycles sampled where there are more".
- f8. (L713-716) Machine 3's empty new strikes on the cycle at q# at q = 17, 19, 23, and the top cycle open
  under the last machine at q = 17 only: recorded as "One more exact reading of T7", not taken further.
- f9. Numbers that differ inside the document, as written: P3's "never closed" is "9 of 16 closed" at L132
  and L710-711, and "7 of 15 closed" at L814; band-2 twins at q = 17 are 1538 in T5 (L627) and 1539 in T6
  and the S7 text (L679, L653) (T2 gives band slots [4478, 4477, 4477], L253, T5 gives 13431 slots).
- f10. (L9) "Nothing here is committed by the builder."
