# Session 38: line V, the failing vectors by their roots, and their lifts

Parent: line V (session 37, VX, VR). Owner re-enumerated every squared vector at g = 5..29 (L, failing counts 8 at 17
and 1792 at 29, U in the card's family, S_g failing 0 through 23 and 382 at 29, U in S_g, real blind offsets = twins;
the g'^2 - 2 correction right). Foreground only.

Notation as session 37: gears h = primes 5..g, L = (g'^2 - g^2)/6, range [1, L - 1]; a vector is phi = (phi_h); gear h
strikes offset i iff phi_h + 6i = 0 or 2 (mod h). The card's family: phi_h a nonzero square for every h <= g. S_g:
phi_h a nonzero square for h < g, phi_g = 0. P_g = prod of the gears.

## T1 (pre-registered): minimal covers and common classes

For each failing vector (card's family at g = 17: 8; at g = 29: 1792; S_29: 382): the minimal covering subsets of
gears (subsets whose classes cover [1, L - 1], no proper subset covering); the gears present in every minimal cover
of every failing vector; the classes (h, phi_h) shared by all failing vectors of the family; the real vector's phases
(g^2 mod h) against those shared classes.
Predictions: at g = 17 the shared classes are exactly (5, 4) and (17, 8) (session 37's roots r_5 = +-2, r_17 = +-5);
gear 5 is in every minimal cover at g = 17 and at g = 29 in both families; reported otherwise.

## Item 2. The lift (definitions, PROVED facts)

Lift of a squared vector: the least positive integer R with R = +-r_h (mod h) for every gear (sign free per gear),
R = 0 mod g in S_g; R_6 the least such R prime to 6 (then R^2 = 1 mod 6 and the vector is the phase vector of the
actual square origin R^2, its columns the pairs (R^2 + 6i - 2, R^2 + 6i)). Lifts are read mod P_g (R) and mod 6 P_g
(R_6).
Facts (PROVED): (a) in S_g, R = 0 mod g; the real class has R = g, and every other S_g class has R_6 >= 5g (R_6 is
an odd multiple of g prime to 3, other than g). (b) In the card's family a lift is prime to every gear, so R_6 = 1 or
R_6 >= g' (the least integer > 1 prime to 6 P_g is the next prime g'). (c) Mechanism for small lifts: if R <= g,
the columns of R^2 + 6i, i <= L - 1, are numbers below g'^2, a column there is blind iff it is a twin pair above g, and
the vector fails iff those L - 1 columns hold no twin. So a size rule "no failing class has a lift below B" with B <= g
is a statement about twins below g'^2, and for B > g it is a statement about blocked runs of the machine {5..g}
starting at square columns R^2 with R < B.
### T2 (pre-registered)
For each failing class at g = 17 (card's 8) and g = 29 (card's 1792, S_29's 382): R and R_6 by CRT over the sign
choices; independently, the least failing R_6 by scanning R = 1, 2, ... prime to 6 (with R = 0 mod g for S_g), testing
the columns of R^2 directly against the gears: the scan's first failing R_6 equals the CRT minimum (0 differences).
Predictions: no failing class has R_6 <= g'^2 (at g = 17: 361; at g = 29: 961) in either family; the smallest failing
R_6 reported with its size against g, g'^2, sqrt(6 P_g) and 6 P_g, and what it is as a number (its factorisation,
and the twin-free run its square starts).
Refuted by: a failing class with R_6 <= g'^2 (then the size rule B = g'^2 is FALSE AS STATED, and that class's lift
is the instance).

## Item 3 (pre-registered, conditional)
If a size rule holds at g = 17 and 29, the same rule on every g <= 29 (vacuous where no vector fails, g != 17, 29) and
at the next g with failing vectors that the scan can reach (g = 37: L - 1 = 51 < F(37) = 88; g = 31 has L - 1 = 67 >=
F(31) = 58, no failing vector); the first g where it is not carried, with its instance.

## T1 results (`session38.py t1`)

| g, family | failing | minimal covers by size | gears in every minimal cover | classes shared by all failing vectors | real phases there |
|---|---|---|---|---|---|
| 17, card's | 8 | 5 gears: 8 (one cover each) | 5, 7, 11, 13, 17 | (5, 4), (17, 8) | (5, 4), (17, 0) |
| 29, card's | 1792 | 6: 354, 7: 1481, 8: 228 | 5 | none | - |
| 29, S_29 | 382 | 6: 19, 7: 369, 8: 72 | 5 | (29, 0) only (the family's definition) | (29, 0) |

- At g = 29 the failing vectors take every nonzero square phase at every gear below 29 (distinct phases 2, 3, 5, 6, 8, 9,
  11 at h = 5 .. 23, all of them), in both families. So there is no class that every failing vector uses and the real
  roots avoid: "the real roots avoid a class used by every failing vector" is FALSE AS STATED at g = 29 (every class
  of every gear occurs among the 382). At g = 17 the shared class (5, 4) is also the real phase (17^2 = 4 mod 5); the
  other shared class (17, 8) is excluded for the real vector by phi_17 = 0.
- Gear 5 is in every minimal cover in all three families (prediction holds); at g = 17 every failing vector needs all
  five gears.
Scorecard: shared classes at 17 and gear 5 essential: hold.

## T2 results (`session38.py t2`)

| g, family | failing classes | least lift R | least R_6 (prime to 6) | g'^2 | sqrt(6 P_g) | R_6 smallest five | R_6 median |
|---|---|---|---|---|---|---|---|
| 17, card's | 8 | 158 | 1423 (prime) | 361 | 714 | 1423, 4007, 4153, 4483, 4867 | 4867 |
| 29, card's | 1792 | 3272 | 5717 (prime) | 961 | 80,434 | 5717, 11,113, 33,037, 45,433, 48,283 | 8,486,767 |
| 29, S_29 | 382 | 2117 | 2117 = 29 x 73 | 961 | 80,434 | 2117, 42,137, 122,989, 358,817, 377,551 | 16,388,161 |

- The direct scan (R = 1, 2, ... prime to 6, the family's coprimality, columns of R^2 tested against the gears) finds
  the same least R_6 as the CRT over the sign choices at all three: 0 differences.
- As numbers: at g = 17 the least failing class is the square of the prime 1423: 1423^2 = 2,024,929, and the 11
  columns after it (members 2,024,933 .. 2,024,995) are all struck by the gears 5..17. At g = 29 (card's family) the
  prime 5717: 5717^2 = 32,684,089, 19 struck columns after it. In S_29: 2117 = 29 x 73, 2117^2 = 4,481,689, 19 struck
  columns. The least R (sign free, not prime to 6) at g = 17 is 158, the card's root of 6x + 1 = 280,219.
- Size rule B = g'^2: no failing class has R_6 <= g'^2 at g = 17 and 29 in either family (1423 > 361, 5717 > 961,
  2117 > 961): holds, MEASURED. Against sqrt(6 P_g) it is no rule: above it at g = 17 (1423 > 714), far below at g = 29
  (5717 and 2117 < 80,434).
- Mechanism, what is proved and what is not: for R <= g the columns of R^2 are numbers below g'^2 and a failing lift
  there is a twin-free run below g'^2 (fact (c)); in S_g the only such lift is R = g, the real class, so "the real class
  passes" is S2 at g. For g < R <= g'^2 nothing in the construction keeps a lift from failing: the measured gap (the
  least failing R_6 is 3.9, 5.9 and 2.2 times g'^2) is the position of the first square origin before a blocked run of
  the machine {5..g} of length L - 1, not a consequence of a law.
Scorecard: 0 differences; no failing R_6 <= g'^2: holds (MEASURED, two g).

## T3 results (`session38.py t3`)

- g <= 29: the rule is vacuous at every g other than 17 and 29 (no failing vector, session 37), holds at both.
- g = 31: no failing vector (L - 1 = 67 >= F(31) = 58).
- g = 37 (L - 1 = 51 < F(37) = 88): no failing lift R_6 <= 2 x 10^7 in either family (scan); the rule B = g'^2 = 1681
  is carried, and the least failing lift, if one exists, is above 2 x 10^7 (the period 6 P_37 is about 7.4 x 10^12).
- The first g where the rule is not carried: none up to 37 within the scan. MEASURED: the rule "no failing class has a
  lift R_6 <= g'^2" holds at g = 17, 29, 37 (37 to R_6 <= 2 x 10^7) and is vacuous at the other g <= 37.

## Laws (register)

- VL (line V). The lift of a squared vector: R = 0 mod g in S_g puts the real class at R = g and every other class at
  R_6 >= 5g (PROVED); "no failing class has R_6 <= g'^2" MEASURED (g = 17, 29; g = 37 to 2 x 10^7), with no law
  behind it for g < R <= g'^2.
- VC (line V, MEASURED g = 17, 29). Gear 5 is in every minimal cover of every failing vector; at g = 29 no class is
  shared by all failing vectors (every phase of every gear occurs).

## Next

Line V stands at: the real class is the least lift R = g of S_g, and its pass is S2 at g; the failing classes are the
square origins R^2 (R_6 = 1423, 5717, 2117 the first) followed by a blocked run of the machine {5..g} of length
L - 1; no class of any single gear separates the real vector from them at g = 29. OPEN: S2 at g, i.e. the lift R = g
is not among the failing classes, for every g. Next construction: the failing lifts as numbers: the least failing
R_6(g) against the machine's blocked runs: R_6(g)^2 is the first square column before a run of length L - 1; build, for
g = 17, 29, the blocked runs of length >= L - 1 of {5..g} (their starts mod 6 P_g, from the record route's run list) and
read which of their starts are square columns R^2 with R < g'^2, to turn the measured gap into a statement about
where the long runs of the machine start relative to the squares.
