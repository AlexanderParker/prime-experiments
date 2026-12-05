# Session 32: the transpose law, the band against sqrt M, and the kernel file

Parent: R.9.4.6.2 (session 31). Session 31 checked by the owner (upper top strikes 1 / 18 / 190 / 2727, triples
0 / 4 / 25 / 333 on 0 / 4 / 21 / 283 columns, L1, L2, L3 0 exceptions, near side empty 0 / 2 / 2 / 7; L1 and L3 by
hand). Owner's reading of L1: with N = x^2 - y^2 and N - 2 = x'^2 - y'^2 (x' = x - k), L1 is the same pair with y and
x' exchanged: M + 2 = x^2 - x'^2 = k(2x - k), M = y^2 - y'^2 = t s (s = y + y'). Runs in the foreground only.

Notation. P = P_s, W = 3P - 2. Upper top strike: x = 6P + j, y = j + d, a = x - y > 3P - 2, u = Q_j - y^2. Lower member
N - 2 on parabola j' = j - k at y': x' = x - k, a' = x' - y'. M = M(k, j) = k(12P + 2j - k) - 2, t = y - y',
s = y + y'. Admissible k: odd, k = j mod 3, 0 <= j - k <= 1.5P + 2 (L2 adds k = j(y - 1) mod 4 for j odd).
The upper window of parabola j: W_j = the integers y = j + 1 mod 2 with |Q_j - y^2| <= W and x - y > 3P - 2.

## Item 1. The transpose law (PROVED)

(T0) Identities. N - (N - 2) = 2 reads (x^2 - y^2) - (x'^2 - y'^2) = 2, which is (x^2 - x'^2) - (y^2 - y'^2) = 2: the
pair (N, N - 2) with coordinates (x, y), (x', y') and the pair (M + 2, M) with coordinates (x, x'), (y, y') are the
same equation with y and x' exchanged. M + 2 = k(2x - k) always (a product, factor pair (k, 2x - k)); M = t s.
(T1) The law. The lower member is struck by a top row through gap k iff M(k, j) has a factor pair (t, s) with
  t + s = 2y, s >= t (y' = (s - t)/2 >= 0), a' = a + t - k > 3P - 2, j - k >= 0,
(t, s odd as M is odd; for k < 0, M < 0 and the pair is (t, s) with t < 0). Then y' = y - t and a' = a + t - k
(a' = x' - y' = (x - k) - (y - t)).
(T2) The band of (j, k). As y runs over W_j, the t with t(2y - t) = M run over the band
  B(j, k) = {t : t (2X - t) = M for an integer X in W_j, X - t >= 0, a(X) + t - k > 3P - 2},
an interval in t, since t = X - sqrt(X^2 - M) is monotone in X. A divisor t of M lies in B(j, k) iff the pair
(t, M/t) has half-sum X = (t + M/t)/2 in W_j (with the top condition). So the band is read on M alone through the
half-sums of its factor pairs: "M has a divisor in its band" iff some integer X in W_j makes X^2 - M a square with the
top condition.
(T3) Corollary. If for every admissible k the number M(k, j) has no divisor in B(j, k), then every upper top strike
of parabola j has its lower member free of top rows. (Contrapositive of T1: a lower top row through gap k gives the
divisor t = y - y' of M with half-sum y in W_j.) In particular, if every M(k, j) is prime and its trivial pair
(1, M) has half-sum (M + 1)/2 outside W_j, the lower members of parabola j are free of top rows.

### T1 (pre-registered)
`session32.py t1`, on the factor pairs of `s30_pts_<s>.csv`, s = 7, 11, 13, 17:
- per strike, the exact form (a pair (t, s) of M(k, j) with t + s = 2y and the top conditions, over all admissible k):
  equals L1 (session 31): 0 differences (triples 0, 4, 25, 333);
- per parabola j, the band form: for every admissible k (without the L2 class, which depends on y) and every X in W_j,
  X^2 - M(k, j) a square with the top condition; the set of (j, X, k) with X an upper top strike of the factor pairs
  equals the L1 triples: 0 differences;
- the corollary: no strike with every band empty has a lower top row: 0 exceptions; the share of upper top strikes
  whose parabola has every band empty: below 5% at s = 17 (s = 7, 11, 13 reported); the band divisors that are not
  strikes (X in W_j not an upper top strike of a home-open column, or the lower pair not home-open) reported.
Refuted by: a difference (fault in T1/T2 or the code); a corollary exception (impossible by T1); a share at or above
5% at s = 17.

## Item 2. The band against sqrt M, and the transposed pair

(B1) Position (PROVED). For a pair (t, s) of M with half-sum X and half-difference Y: t / sqrt|M| =
sqrt(|t| / s) = sqrt((X - Y)/(X + Y)). In the band X = y, Y = y', with y^2 = Q_j - u and y'^2 = Q_(j') - u + 2, so
t / sqrt M = sqrt((y - y')/(y + y')), and with r = y'/y about sqrt(Q_(j')/Q_j):
  rho(j, k) = sqrt((1 - r)/(1 + r)) for k > 0;  for k < 0 (M < 0) |t| / sqrt|M| = sqrt((y' - y)/(y' + y)).
The band is the near-square part of M (rho near 1) only when the smaller of j, j' is small against the larger
(r near 0); at j' near j it is the small-divisor part of M (rho near 0). The top-row threshold of the original
(factor above half the root) is rho > 1/2, i.e. y' < 0.6 y (k > 0) or y < 0.6 y' (k < 0).
(B2) The other factor of the transposed pair (PROVED). M + 2 = k(2x - k) with |k| <= 1.5P + 2 and 2x - k >= 12P:
|k| / sqrt|M + 2| = sqrt(|k| / (2x - k)) <= sqrt((1.5P + 2)/(12P)), about 0.354. In the transposed pair the upper
number M + 2 is always struck, and by a factor below 0.354 of its root: never a top row of M + 2 in the original's
sense (above 1/2).
(B3) The transpose map (PROVED). T: (x, y; x', y') -> (x, x'; y, y') is an involution. It sends the pair (N, N - 2)
with factors (a, a') and gaps (k, t) = (x - x', y - y') to the pair (M + 2, M) with factors (k, t) and gaps
(x - y, x' - y') = (a, a'): T exchanges factors and gaps. The top part of (N, N - 2) (a, a' > 3P - 2) goes to the part
of (M + 2, M) whose gaps exceed 3P - 2 and whose upper factor k is below 0.354 of its root.
(B4) The recursion as proposed: "the joint miss of the top part is the top-row miss of the smaller pair (M, M + 2)".
Prediction: FALSE AS STATED, refuted by every both-top column (k below half the root of M + 2), and in part by the
both-top columns with |t| <= sqrt|M| / 2 (M struck by a non-top factor). The exact statement is B3.

### T2 (pre-registered)
`session32.py t2`, on the both-top triples at s = 11, 13, 17 (one level of T):
- identities M + 2 = x^2 - x'^2 = k(2x - k), M = y^2 - y'^2 = t s, and T(T(.)) = identity: 0 exceptions;
- B2: max |k| / sqrt|M + 2| at most 0.354 (s = 17), every triple below 1/2;
- B1: every triple's t / sqrt|M| lies in its band B(j, k) / sqrt|M|; the share of triples with |t| > sqrt|M| / 2
  in [0.15, 0.60] at s = 13 and 17; |rho(r) - t / sqrt|M|| <= 0.05 on the triples with min(j, j') >= P/100 at s = 17;
- B4: the proposed recursion FALSE AS STATED at every scale with a both-top column.
Refuted by: an identity exception (a fault); max ratio above 0.354; a share outside [0.15, 0.60]; a rho deviation
above 0.05.

## Item 3 (formalisation)
`C:/dev/primes/proofs/TransposeBundles.lean`: GK (the relation t(y + y') = k(12P + j + j') - 2 and the step bound: two
lower points of one (k, t) in the window coincide), L1 (the transpose identity, M + 2 = k(2x - k), M = t(2y - t),
a' = a + t - k, and y'^2 = y^2 - M(k, j)), L2 (ZMod 8 form and the integer corollary), L3 (empty near side for j = 2
and for j = 1, 5 with y = 0 mod 4), and the corollary T3. Built alone with --threads=1; axioms printed.
### T3 (pre-registered)
Prediction: no errors, no sorry, every theorem with axioms within propext, Classical.choice, Quot.sound.

## T1 results (`session32.py t1`)

| s | upper top strikes | exact per strike (triples) | differences with L1 | band form (triples) | differences | band divisors not strikes | strikes with every band empty | corollary exceptions |
|---|---|---|---|---|---|---|---|---|
| 7 | 1 | 0 | 0 | 0 | 0 | 0 | 1 (100%) | 0 |
| 11 | 18 | 4 | 0 | 4 | 0 | 2 | 13 (72.2%) | 0 |
| 13 | 190 | 25 | 0 | 25 | 0 | 7 | 161 (84.7%) | 0 |
| 17 | 2727 | 333 | 0 | 333 | 0 | 93 | 2351 (86.2%) | 0 |

- The transpose law in both forms (per strike: a pair of M(k, j) with sum 2y; per parabola: a pair of M(k, j) with
  half-sum in W_j) gives exactly the L1 triples: 0 differences.
- Band divisors that are not strikes: 2, 7, 93 pairs (t, M/t) whose half-sum X lies in W_j but X is not an upper top
  strike of a home-open column, or the lower pair falls on a column that is not home-open.
- The corollary holds (0 exceptions) and applies to 86.2% of the upper top strikes at s = 17, not below 5%: "below 5%"
  FALSE AS STATED (s = 17: 2351 of 2727). Mechanism: for j >= J1 the window W_j holds one integer X (the near-square
  law NS), so the band of (j, k) is the strike's own t and "M(k, j) has no divisor in its band for every k" is the
  per-strike L1 statement. The band groups several columns only for j < J1. The corollary is therefore exact
  per strike on the j >= J1 part, and the 86% are the strikes whose lower member is free of top rows.
Scorecard: 0 differences and 0 corollary exceptions hold; the share prediction is FALSE AS STATED.

## T2 results (`session32.py t2`, one level of T)

| s | both-top triples | identity and T(T) exceptions | max abs(k)/sqrt abs(M + 2) (bound) | share abs(t) > sqrt abs(M)/2 | t outside its band | max rho deviation (triples) |
|---|---|---|---|---|---|---|
| 11 | 4 | 0 | 0.303 (0.354) | 2/4 = 0.50 | 0 | 0.0002 (3) |
| 13 | 25 | 0 | 0.300 (0.354) | 13/25 = 0.52 | 0 | 0.0002 (22) |
| 17 | 333 | 0 | 0.329 (0.354) | 208/333 = 0.625 | 0 | 0.0000 (276) |

- B1: t/sqrt|M| runs over the whole range on the both-top triples: s = 17 from 0.027 ((k, t) = (241, 463)) to 1.000
  ((75,095, 286,861)); the formula rho = sqrt((1 - r)/(1 + r)) with r = sqrt(Q_(j')/Q_j) (or its inverse for k < 0)
  holds within 0.0002 on the triples with min(j, j') >= P/100. The bands are single points for j >= J1 (lo = hi
  in units of sqrt|M|), wider below (s = 13, (k, t) = (17, 931): 0.902..0.949).
- So the band is neither the near-square part nor the small-divisor part of M as such: its place against sqrt|M| is
  set by the ratio of the two parabolas, rho = sqrt((y - y')/(y + y')), near-square only when the smaller of j, j' is
  small against the larger.
- B2: every triple has |k| below 0.33 of the root of M + 2: the transposed upper number is struck by a small factor.
- B4: the recursion "the joint miss of the top part is the top-row miss of the smaller pair (M, M + 2)" is FALSE AS
  STATED at s = 11, 13, 17: every both-top column has k < sqrt(M + 2)/2 (max 0.329), and 125 of the 333 triples at
  s = 17 have |t| <= sqrt|M|/2.
Scorecard: identities 0 exceptions, B2 bound, t inside its band, rho within 0.05 hold; the share in [0.15, 0.60] holds at
s = 13 (0.52) and is FALSE AS STATED at s = 17 (0.625).

The exact recursion (B3). T exchanges factors and gaps: (N, N - 2) with factors (a, a') and gaps (k, t) goes to
(M + 2, M) with factors (k, t) and gaps (a, a'), and T(T) is the identity (0 exceptions on 362 triples). The top part
(a, a' > 3P - 2) goes to the part of (M + 2, M) with gaps above 3P - 2 and upper factor k <= 0.354 sqrt(M + 2), the
lower factor t anywhere in (0, sqrt|M|] according to rho(j, j').

## T3 results

`C:/dev/primes/proofs/TransposeBundles.lean` (lakefile target `TransposeBundles`, not default), built alone with
`lake env lean --threads=1 TransposeBundles.lean`: no errors, no warnings, no sorry. Axioms:

| theorem | axioms |
|---|---|
| gk_relation, gk_one, transpose, l1, l2, corollary | propext, Classical.choice, Quot.sound |
| transpose_M2, transpose_M, l2_zmod, l3_two, l3_one, l3_five | propext, Quot.sound |
| factor_shift | propext |

Content: `gk_relation` (t(y + y') = k(12P + j + j') - 2 from u+ - u- = 2); `gk_one` (two lower points of one (k, t),
t > |k|, coprime, in the window with W < 12P and 0 <= y' <= z, coincide; the proof uses only z >= 6P, the class
t | z2 - z1 and t - |k| >= 2); `transpose`, `transpose_M2`, `transpose_M`, `factor_shift`, `l1` (the transpose law,
M + 2 = k(2x - k), M = t(2y - t), a' = a + t - k, y'^2 = y^2 - M(k, j)); `l2_zmod`, `l2` (4 | k - j(y - 1) for P, j, t,
k odd and y even); `l3_two`, `l3_one`, `l3_five` (the empty near side); `corollary` (no divisor of M(k, j) in its band
for any admissible k gives no lower top row).
Scorecard: holds.

## Laws (register)

- TL (PROVED, kernel TransposeBundles.transpose, l1, factor_shift, corollary). The lower member is top-struck through
  gap k iff M(k, j) = t s with t + s = 2y, s >= t, a + t - k > 3P - 2, j - k >= 0; the band of (j, k) is the t whose
  pair has half-sum in W_j (one value for j >= J1).
- BP (PROVED). t/sqrt|M| = sqrt((y - y')/(y + y')); |k|/sqrt|M + 2| <= sqrt((1.5P + 2)/(12P)).
- T (PROVED). The transpose map exchanges factors and gaps and is an involution.

## Next

R.9.4 stays OPEN. In this part, OPEN (as session 31): a condition on (j, d, P) under which no top row strikes the
lower member next to an upper top strike, for every s. The transpose sends the question to M(k, j) = t s with the fixed
sum t + s = 2y, i.e. to the same two-apart pair (M + 2, M) with the factor k of M + 2 below 0.354 of its root. Next
construction: the j < J1 part, where W_j holds several X and one band of (j, k) serves several columns at once: for
each j < J1 and admissible k, the divisors of M(k, j) whose pairs have half-sum in W_j, against the X of W_j that are
upper top strikes, built from M(k, j) alone at s = 11..17.
