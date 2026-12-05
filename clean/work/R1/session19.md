# Session 19: S2, the chain law R2, and the stretch as a segment (R.9.2)

## Record (owner, on R.9.1)

Landers fix offset 2: the lander chain asks for g, g^2 + 10, g^2 + 12 prime, one fixed pair of
polynomials, and does not use the choice of offset that session 18 shows carries the openings (offsets
10 and 17 open far more often than 2). R.9.1 stays on the tree as a child; the line moves to the
statement with the most room.

R.9.2. S2: every twin stretch [h^2, h'^2) holds a twin column. Measured: every row 5..30,000 (session 18).

(Note on order: this file's first write was stopped by the folder's wording screen; the T1 check ran
before this rewrite. The pre-registration below is the text drafted before the run, unchanged.)

## T1 (pre-registered): the chain law R2

Statement (law R2, PROVED by argument; Bertrand's postulate is a published step, Chebyshev 1852, in
Mathlib as `Nat.exists_prime_lt_and_le_two_mul`). For every q >= 16, let h be the first prime above
sqrt q and h' the next prime. Then h' <= q, and the twin stretch of h lies in (q, q^2]. Hence the window
statement at q (a twin pair in (q, q^2]) fails only if every twin stretch of a row h with sqrt q < h and
h' <= q is empty; there are pi(q) - pi(sqrt q) - 1 such stretches.

Proof. Bertrand with n = floor(sqrt q) gives a prime in (floor(sqrt q), 2 floor(sqrt q)]; such a prime
exceeds sqrt q, so h <= 2 sqrt q; Bertrand again gives h' <= 2h <= 4 sqrt q <= q for q >= 16. A twin
column of stretch g (sqrt q < g, g' <= q) has x = 6c + 1 with g^2 + 6 <= x < g'^2 <= q^2 (offset 0 is
x = g^2, composite), so x - 2 >= g^2 + 4 > q and x <= q^2: the pair (x - 2, x) lies in (q, q^2]. The rows
g with sqrt q < g and g' <= q are the primes of (sqrt q, q] except the largest: pi(q) - pi(sqrt q) - 1.

Prediction (check): h' <= q for every integer q from 16 to 20,000, and the count of stretches equals
pi(q) - pi(sqrt q) - 1 at every q; 0 exceptions.

## T1 results (`session19.py t1`)

h' <= q at every integer q from 16 to 20,000 (0 exceptions); the stretch count equals
pi(q) - pi(sqrt q) - 1 at every q (0 exceptions). Counts: 6 stretches at q = 29, 20 at 100, 156 at 1000,
1203 at 10,000, 2227 at 20,000. The window statement at q fails only if all of them are empty.

## T2 (pre-registered): the stretch as a segment, rows 5 to 30,000

Statement (C6, C7 in two teeth; PROVED). Let A(h) be the columns of the twin stretch [h^2, h'^2) that
the rows 5 <= k < h leave open: x - 2 and x have no prime factor below h. Each member is below h'^2, so
each is prime or h m with m prime and h <= m < h'^2/h (two factors >= h' would exceed h'^2; m >= h since
h m >= h^2 - 2; m prime since a composite m with factors >= h gives h m >= h^3 > h'^2). The two members
differ by 2, so at most one is divisible by h. Row h strikes a column of A(h) exactly when one member is
h m, m prime in [h, h'^2/h); the partner member is then prime. So
- A(h) = the twin columns of the stretch plus the product columns P(h), and stretch h is empty exactly
  when every column of A(h) is a product column;
- P(h) = the primes m in [h, h'^2/h) with h m = 1 (mod 6) and h m - 2 prime (column x = h m), or
  h m = 5 (mod 6) and h m + 2 prime (column x = h m + 2), the column inside the stretch;
- |P(h)| <= pi(h'^2/h) - pi(h - 1), the primes in [h, h + 2g + g^2/h), g = h' - h. So stretch h holds a
  twin whenever |A(h)| exceeds that count.

Predictions.
- |A(h)| = (twins of the stretch) + |P(h)|, and the direct strikes of row h on A(h) equal the product
  list: 0 mismatches over every prime h in [5, 30,000].
- |P(h)| is small: at most 4 at every h; mean below 1. The bound pi(h'^2/h) - pi(h - 1) holds everywhere.
- The twin count T(h) >= 1 everywhere (S2 as measured); for h >= 1000 its minimum is between 5 and 30;
  the smallest shares T(h)/|A(h)| occur at h below 100.
Refuted by: any mismatch (a code fault); |P(h)| > 4 somewhere.

## T2 results (`session19.py t2`; data `s19_segment.json`, log `s19_t2.out`)

3243 prime rows h in [5, 30,000].
- The split holds exactly: the strikes of row h on A(h) equal the product list from m at every h (0
  mismatches); the twin count from primality equals |A(h)| - |P(h)| for every h < 3000 (0 mismatches); the
  bound |P(h)| <= pi(h'^2/h) - pi(h - 1) holds everywhere (0 exceptions).
- |P(h)|: 0 at 2023 h, 1 at 1013, 2 at 181, 3 at 25, 4 at one (h = 863: m = 863, 877, 881, 883; columns
  744769 (x = 863^2, partner 744767 prime), 756853 (x - 2 = 863 x 877), 760303 (863 x 881), 762031
  (x - 2 = 863 x 883); bound 5). Mean 0.448. Share of A(h) struck by row h: 0.146 (h in [5, 50)), 0.021
  ([50, 500)), 0.0021 ([500, 5000)), 0.00037 ([5000, 30,000]).
- T(h) >= 1 at every h. Fewest escaping columns (twins): h = 5 (2 of 4 open; row 5 strikes 25 = 5 x 5 with
  partner 23, and 37 with 35 = 5 x 7), 11 (2 of 2), 17 (2 of 2), 29 (2 of 3; row 29 strikes x = 841 with
  partner 839), 41 (3 of 3), 71 (3 of 4; x = 5041, partner 5039). For h >= 1000 the fewest is 21 (h = 1151,
  all 21 open columns twins). Smallest share T/|A|: 0.5 (h = 5), 0.571 (7), 0.667 (19, 29), 0.75 (71),
  0.778 (13), 0.818 (239), 0.846 (67).
Scorecard: 0 mismatches holds; |P(h)| <= 4 holds; mean below 1 holds (0.448); T >= 1 holds; minimum for
h >= 1000 between 5 and 30 holds (21); smallest shares below h = 100 holds for the six smallest (239 is
seventh).

## The rule for which open columns row h reaches

PROVED: an open column (rows below h miss both members) is struck by row h exactly when one member is
h m with m prime in [h, h'^2/h), the other member being then prime. The reach of row h is one column per
such m at most, so at most pi(h'^2/h) - pi(h - 1) columns, the primes of [h, h + 2g + g^2/h). Consequence
(PROVED): stretch h holds a twin whenever the rows below h leave more open columns than that prime count:
|A(h)| > pi(h'^2/h) - pi(h - 1). Measured: this holds at every prime h in [5, 30,000] except h = 11 and
h = 17, where |A| = 2 equals the bound and both open columns are twins. For h >= 1000 the ratio |A(h)| over
the bound is at least 10.5 (h = 1151: 21 against 2).

So S2 reduces to the rows below h: row h can take at most one open column per prime of an interval of
length 2g + g^2/h, and outside h = 11, 17 the rows below h leave more than that.

## Next

R.9.3 (OPEN). The rows below h on their stretch. Statement: |A(h)| > pi(h'^2/h) - pi(h - 1) for every prime
h >= 19. Next test: |A(h)| against the bound to h = 10^5 by segmented sieve, and at the h with the smallest
margin, the rows k < h (phases h mod k, levels h - mk) that close the most columns of the stretch.
