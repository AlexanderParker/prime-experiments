# Session 37: line V, the blind offset

Line M parked (owner): M and P meet at R.9.4 (OPEN); in walk coordinates the joining rows s < p <= y* do not strike
every opening of the home pattern; JR gives each joining row as two forbidden classes mod p moving by -Q' per turn.
The first-strike split against session 28 is not run (it re-measures the row field at the centre). Foreground only.

Line V (owner, 2026-09-12): "which squared vectors leave a blind offset within (g'^2 - g^2)/6 columns". Card:
`proofs/fields_construction.md` parts K3, K4, L, M1, M3, N (`knowledge/research__proof__fields_construction.md`).
Node: "Every earlier arrow exact. OPEN."

## Item 1. Objects (PROVED)

Step g -> g' (consecutive primes, g >= 5). Origin g^2 (a square, = 1 mod 6). Offset i: the column with members
g^2 + 6i - 2 and g^2 + 6i (lower, upper). L = L(g) = (g'^2 - g^2)/6. Gears: the primes 5 <= h <= g (the rows).
- Strike law (card K3, kernel `SquareColumn.offset_strike`): gear h strikes offset i iff g^2 + 6i = 0 or 2 (mod h).
- Phase vector: phi = (phi_h), phi_h = g^2 mod h; h strikes i iff phi_h + 6i = 0 or 2 (mod h), i.e. i is in the two
  classes c_h^0 = -phi_h / 6 and c_h^2 = (2 - phi_h)/6 (mod h).
- Squared vector: a vector with phi_h = r_h^2 (mod h) for some r_h; the real one has r_h = g mod h, never 0 (g prime,
  g > h... for h = g, r_g = 0 and phi_g = 0: the newest gear sits at phase 0). A squared vector with every r_h != 0 is
  a nonzero squared vector.
- Blind offset of a vector: an offset i struck by no gear. A vector leaves a blind offset within the bound when some
  i in the range is blind.
- The bound. Members of offset i lie below g'^2 iff i <= L - 1; the column i = L is (g'^2 - 2, g'^2): no gear <= g
  divides g'^2, so i = L is blind exactly when g'^2 - 2 has no prime factor <= g, i.e. g'^2 - 2 is prime (it is below
  g'^2 and, as g'^2 - 2 < g'^2, a composite has a factor <= g); it is never a twin. So:
  (V-exact) the stretch [g^2, g'^2) holds a twin (S2 at g) iff the real vector leaves a blind offset in [1, L - 1];
  the card's range [1, L] adds the square column, blind iff g'^2 - 2 is prime (smallest instance g = 5: 47).
- Universal blind class (card M1): from a nonzero square origin (phi_h = r^2, r != 0), h can strike i only if -6i or
  2 - 6i is a nonzero square mod h; offsets where neither is are blind to h for every nonzero squared vector.

The dictionary to JR (PROVED). In the local coordinate n = (member) - g^2 the lower member of offset i is n = 6i - 2,
and gear h strikes it iff n = -g^2 or n + 2 = -g^2 (mod h): JR's two forbidden classes of row p at offset o, with
o = g^2. Step g -> g' moves the origin by g'^2 - g^2 = 6L: the classes move by -6L in n, -L in i (mod h). So V's steps
are the walk of TSG/JR with turn origins at the consecutive prime squares, turn length 6L(g) (not constant), and phases
the squares of the gear's residues; V's step is the twin stretch of g (S2At g g' of the kernel), and V's statement for
every g is S2, which gives every window by `TwinStretch.window_of_S2`.

## Item 2. First construction (pre-registered)

Construction. For g = 5, 7, 11, 13, 17, 19, 23, 29: every nonzero squared vector (phi_h in the nonzero squares mod h for
every h <= g, (h - 1)/2 choices per h; phi_g included as a nonzero square for the counting of vectors, and the real
vector's phi_g = 0 checked separately), exact by a union-of-masks recursion over the gears: the number of failing
vectors (all of [1, L - 1] struck), and the same for [1, L].
Rules in the vector's own parameters (the roots r_h):
- (C) Covering (PROVED, the definition unwound): the vector fails iff the 2 per gear classes -r_h^2/6, (2 - r_h^2)/6 mod h
  cover [1, L - 1].
- (R) Record route (PROVED): if L - 1 >= F(g) (any F consecutive columns of the wheel {5..g} hold an opening; F(5..29)
  = 2, 5, 7, 11, 18, 25, 34, 43), no vector fails, squared or not.
- (U) Universal blind (PROVED): if some i in [1, L - 1] is blind to every gear for every nonzero squared vector (-6i and
  2 - 6i outside the nonzero squares mod every h <= g), no nonzero squared vector fails.
Predictions:
- R applies at g = 5, 7, 11, 13, 19, 23 (L - 1 = 3, 11, 7, 19, 27, 51 against F = 2, 5, 7, 11, 25, 34) and not at
  17 (11 < 18) and 29 (19 < 43); failing vectors 0 at the six; at 17 at least 3 on [1, L - 1] (the card's 3 on
  [1, 12] fail on [1, 11] too); at 29 reported.
- U holds at g = 5 (i = 2) and g = 7 (i = 5) and fails at g = 11 (the only offset of [1, 7] blind to 5 and 7 is
  i = 5, and -30 = 3 is a nonzero square mod 11); 13 .. 29 reported.
- The real vector passes at every g (twins in every stretch at these g). For the real vector the square column i = L
  is blind exactly where g'^2 - 2 is prime: 47 (g = 5), 167 (g = 11), 359 (g = 17), 839 (g = 23); struck at g = 7
  (119 = 7 x 17), 13 (287 = 7 x 41), 19 (527 = 17 x 31), 29 (959 = 7 x 137).
Refuted by: a failing count above 0 where R or U applies (a fault); a different U pattern.

## Item 3 (pre-registered)

The first thing the rule does not carry to the next g. Candidates by g: U is carried from 5 to 7 and lost at 11
(instance: i = 5, r_11 = +-5); "every nonzero squared vector passes" is carried from 5 to 13 and lost at 17 (the record
route fails there first). Prediction: the first loss is U at g = 11; the second, the pass of every squared vector, at
g = 17, with its failing vectors listed by their roots.

## T2 results (`session37.py`)

| g | L | nonzero squared vectors | failing on [1, L - 1] | failing on [1, L] | R applies | U offsets in [1, L - 1] | real vector: blind on [1, L - 1] = twins | square column blind |
|---|---|---|---|---|---|---|---|---|
| 5 | 4 | 2 | 0 | 0 | yes | 2 | yes (1, 3) | yes (47) |
| 7 | 12 | 6 | 0 | 0 | yes | 5, 10 | yes (2, 4, 9, 10) | no |
| 11 | 8 | 30 | 0 | 0 | yes | none | yes (3, 5) | yes (167) |
| 13 | 20 | 180 | 0 | 0 | yes | 10 | yes (2, 4, 5, 10, 12, 17, 19) | no |
| 17 | 12 | 1440 | 8 | 3 | no | none | yes (4, 10) | yes (359) |
| 19 | 28 | 12,960 | 0 | 0 | yes | none | yes (10, 12, 17, 27) | no |
| 23 | 52 | 142,560 | 0 | 0 | yes | none | yes (7, 12, 15, 19, 22, 47, 49, 50) | yes (839) |
| 29 | 20 | 1,995,840 | 1792 | 791 | no | none | yes (3, 7) | no |

- V-exact holds at every g: the real vector's blind offsets in [1, L - 1] are exactly the twins of the stretch; the
  square column is blind exactly at g = 5, 11, 17, 23 (g'^2 - 2 prime), never a twin.
- R: 0 failing vectors at the six g where it applies (0 exceptions). At g = 17 the failing set on [1, 11] has 8
  vectors (3 on [1, 12], the card's 3); at g = 29, 1792 on [1, 19] (791 on [1, 20]).
- U holds at g = 5 (i = 2), 7 (i = 5, 10) and 13 (i = 10), fails at 11 and at 17..29. The prediction "U at 5 and 7,
  fails at 11" holds; U returning at 13 was not predicted.
- The 8 failing vectors at g = 17 on [1, 11], by smallest roots (r_5, r_7, r_11, r_13, r_17): (2, 3, 5, 2, 5),
  (2, 3, 4, 2, 5), (2, 3, 3, 3, 5), (2, 2, 2, 3, 5), (2, 2, 5, 6, 5), (2, 2, 4, 6, 5), (2, 2, 5, 5, 5), (2, 2, 4, 5, 5).
  Every one has r_5 = +-2 (phi_5 = 4: gear 5 strikes i = 1, 3 mod 5) and r_17 = +-5 (phi_17 = 8: gear 17 strikes
  i = 10, 16 mod 17); the gears 7, 11, 13 cover the rest {2, 4, 5, 7, 9}.
Scorecard: holds, with U at 13 as the one unpredicted fact.

Observation (stated before T3): the real vector has phi_g = 0 (the newest gear divides its own origin g^2), which is
not a nonzero square; the failing sets above are of vectors with phi_g a nonzero square and never contain the real
vector. The family of the real step is S_g = {phi : phi_h a nonzero square for h < g, phi_g = 0}, the origins r^2
with g | r and r prime to the lower gears.

## T3 (pre-registered): the real-shaped family S_g

Construction: the failing vectors of S_g on [1, L - 1] at g = 5..29 (phi_g = 0: gear g strikes i = 0 and i = 2/6 mod
g). Prediction: 0 at every g where R applies (by R); 0 at g = 17 (gear 17 at phase 0 strikes only i = 6 in [1, 11],
where the nonzero-square failures all used r_17 = +-5); g = 29 reported. Also U_g for S_g (offsets blind to every
h < g for every nonzero square and not struck by gear g at phase 0), reported.
Refuted by: a failing count above 0 at g = 17 or where R applies.

## T3 results (`session37.py`, second part)

| g | S_g vectors | failing on [1, L - 1] | U offsets for S_g |
|---|---|---|---|
| 5 | 1 | 0 | 1, 3 |
| 7 | 2 | 0 | 2, 10 |
| 11 | 6 | 0 | 5 |
| 13 | 30 | 0 | 10, 17 |
| 17 | 180 | 0 | 10 |
| 19 | 1440 | 0 | none |
| 23 | 12,960 | 0 | none |
| 29 | 142,560 | 382 | none |

Scorecard: 0 failing where R applies and 0 at g = 17: holds.

The rule, in the vector's own parameters (PROVED, each step the definition unwound or a one-line bound):
- A vector with roots (r_h) fails on [1, L - 1] iff the classes -r_h^2/6 and (2 - r_h^2)/6 mod h, h <= g, cover
  [1, L - 1] (C).
- Every vector passes when L(g) - 1 >= F(g) (R).
- Every vector of S_g (the shape of the real step: r_h != 0 for h < g, r_g = 0) passes when some i in [1, L - 1] has
  -6i and 2 - 6i outside the nonzero squares mod every h < g and 6i != 0, 2 mod g (U for S_g). This holds at every
  g = 5..17 (i = 1, 2, 5, 10, 10 at g = 5, 7, 11, 13, 17): the real vector's pass at g <= 17 has a structural reason
  independent of its residues, the universal blind class of the lower gears with the newest gear at phase 0.

## Item 3. What the rule does not carry to the next g

- In the nonzero-squared family (the card's setting) the first loss is U at g = 11 (predicted): the only offset of
  [1, 7] blind to 5 and 7 is i = 5, and -6 x 5 = -30 = 3 is a nonzero square mod 11 (r_11 = +-5); U returns at 13
  (i = 10) and is lost from 17 on; the pass of every vector is lost at 17 (8 failing vectors, all with r_5 = +-2,
  r_17 = +-5).
- In the real-shaped family S_g: U is carried from g = 5 to g = 17 and lost at g = 19 (smallest instance: no offset
  of [1, 27] is blind to 5..17 for every nonzero square and missed by 19 at phase 0); R carries the pass of every
  vector through 19 and 23; at g = 29 neither applies and 382 of the 142,560 vectors of S_29 fail (the real vector
  passes, twins at offsets 3 and 7). Stated exactly: "every vector of S_g passes" is carried from 5 to 23 and is
  FALSE AS STATED at g = 29 (382 instances); "U for S_g" is FALSE AS STATED at g = 19.

## Laws (register)

- VX (line V, PROVED). The stretch [g^2, g'^2) holds a twin iff the real vector leaves a blind offset in [1, L - 1];
  the column i = L is blind iff g'^2 - 2 is prime and never a twin. V's steps are JR's walk with turn origins at the
  prime squares, turn length 6L(g), phases the squared residues; V for every g is S2.
- VR (line V, PROVED). C (covering in the roots), R (record route), U (universal blind class); U for the real-shaped
  family S_g holds at g = 5..17, fails at 19 (MEASURED by exact enumeration, s = 5..29).

## Next

Line V stands at: the real step's pass is structural through g = 17 (U for S_g), carried by the record route at 19 and
23, and at 29 the real vector is one of 142,560 real-shaped vectors of which 382 fail. OPEN: a rule in the roots that
separates the real vector from the 382 at g = 29. Next construction: the 382 failing vectors of S_29 by their roots
(r_5 .. r_23), which classes of which gears do the covering (as at g = 17, where r_5 = +-2 and r_17 = +-5 were common to
all), and whether the real roots (29 mod h) avoid a class that every failing vector uses.
