# Session 18: the two-tooth machine and the walk's statement

## Record

- Session 17 stands (owner): OV is C9 in the h coordinate, and the whole machine of h behaves as a
  typical class vector on every statistic tested.
- R.8.1.20 set aside (owner): a second-moment bound is a share over class vectors (it cannot place h)
  and a counting bound.
- The route (owner). GC_q asks for p prime as well as 6p - 1, 6p + 1: three primes in (q, 6q + 1]. The
  target asks for a twin in (q, q#] (RANGE) or (q, q^2] (window statement), with no condition on the
  column index. In x = 6c + 1 the third tooth x = 1 (mod k) is "k divides the index", and rows 2, 3
  strike only through the index. Dropped: each row k >= 5 strikes x = 0, 2 (mod k) only.

## The two-tooth machine, carried over with proofs

Columns c (any integer), x = 6c + 1, so 6c - 1 = x - 2 and 6c + 1 = x. Rows k >= 5. Twin stretch of
row h: the columns with x in [h^2, h'^2), h' the next prime. Offsets j from h^2: x = h^2 + 6j. Stretch
length L(h) = (h'^2 - h^2)/6 columns (C10). A column of stretch h is open when no row 5 <= k <= h
strikes it.

- X2 (law X, two teeth; PROVED). Row k >= 5 strikes column c exactly when x = 0 or 2 (mod k).
  Proof: k | 6c + 1 = x exactly when x = 0; k | 6c - 1 = x - 2 exactly when x = 2 (mod k). Rows 2, 3
  never strike: 6c +- 1 is odd and prime to 3. In stretch coordinates row k strikes offset j exactly
  when h^2 mod k is in {-6j, 2 - 6j}. An open column of stretch h is a twin: x - 2 and x have no prime
  factor <= h and are below h'^2, so both are prime.
- I2 (law I, two teeth; PROVED, reverse direction by Dirichlet 1837). Row k never reaches offset j of
  any stretch (no prime h > k strikes it there) exactly when the window {a, a + 2}, a = -6j mod k, holds
  no nonzero square mod k (each of a, a + 2 is 0 or a non-square). Proof: row k strikes j at h exactly
  when h^2 is in {a, a + 2}; h^2 runs over the nonzero squares as h runs over primes > k (Dirichlet:
  every unit class holds primes), so some h reaches j exactly when the window holds a nonzero square.
- C9-2 (C9, two teeth; PROVED). Row k >= 5 strikes x and x + 6d for some x exactly when k divides
  (6d - 2)(6d)(6d + 2). Proof: x and x + 6d in {0, 2} (mod k) forces 6d in {-2, 0, 2} (mod k); conversely
  for 6d = s in {-2, 0, 2} take x = 0 (s = 0, 2) or x = 2 (s = -2).
- Covering condition, two teeth (PROVED from X2 and the stretch rule). The stretches of rows
  h1 < ... < hm (consecutive primes) are all empty exactly when every offset j of their union that rows
  5, 7 leave open has a row 11 <= k <= r(j) with h^2 mod k in {-6j, 2 - 6j}. The two-tooth frame (rows
  5, 7) leaves x mod 5 in {1, 3, 4} and x mod 7 in {1, 3, 4, 5, 6}: 15 classes of 35.

## T1 (pre-registered): census of the twin stretches, rows 5 to 30,000

For every prime h from 5 to 30,000: the first open offset t(h) (the least j >= 0 with h^2 + 6j - 2 and
h^2 + 6j both prime), whether stretch h is empty (t(h) >= L(h)), and t(h)/L(h).
Statements (PROVED): t(h) >= 2 for every prime h >= 7: offset 0 is struck by row h (x = h^2), offset 1
by row 5 (h^2 = 1 or 4 mod 5 puts x = h^2 + 6 or x - 2 = h^2 + 4 at 0 mod 5). Offset 2 is an island of
row 5 (window {3, 0}).
Predictions.
- No empty twin stretch for any prime row h in [5, 30,000]; longest run of empty twin stretches 0.
- The largest t(h)/L(h) is attained below h = 100 and is below 0.5; for h >= 1000 every ratio is below 0.1.
- t(h) = 2 at 3% to 15% of the h (x = h^2 + 12 and h^2 + 10 both prime).
Refuted by: an empty twin stretch (then the two-tooth machine has empty stretches too); a ratio of 0.5
or more.

## T2 (pre-registered): W_q, the walk's statement, primes q from 11 to 20,000

Machine q: rows 5 <= k <= q. W_q: some prime gear g in (sqrt q, q] has a column open in machine q
within T columns after g^2. T(q) = the least T that works; the gears that land at T(q); the first such
gear above sqrt q.
Statements (PROVED): offsets 0 and 1 are struck for every gear g >= 7 (as above), so T(q) >= 2 once 5
is not a gear of (sqrt q, q], i.e. q >= 29; for q <= 23 gear 5 lands at offset 1 (29, 31). A gear lands
at offset 2 only if g = +-1 (mod 7) (row 7: g^2 must avoid {-12, -10} = {2, 4} mod 7, leaving g^2 = 1),
g != +-1 (mod 11) (window {10, 1}), g != +-1, +-4 (mod 13) (window {1, 3}); offset 2 is an island of
rows 5 and 17.
Predictions.
- T(q) = 1 for q = 11..23 and T(q) = 2 for every prime q from 29 to 20,000 (the record: the reduced walk
  lands at the column two after a square on every machine to 20,000).
- Every landing at offset 2 satisfies the class conditions of rows 7, 11, 13: 0 exceptions.
- Offsets 2, 10, 17 recur because they are islands of the small rows: by I2, 10 is an island of rows 5,
  7, 11, 13 and 17 of rows 5, 7, 11; ranked by the share of classes of h left open by rows 5..23,
  w(t) = prod_k (1 - #{c : c^2 in {-6t, 2 - 6t}} / (k - 1)), they are among the five largest of
  t = 1..30, and the first open offsets t(g) of all gears g <= 20,000 fall on them more often than on
  any other offsets of 1..30.
Refuted by: a q >= 29 with T(q) > 2; a landing at offset 2 outside the classes; 2, 10, 17 outside the
top five by w.

## T1 results (`session18.py t1`; data `s18_first.json`)

3243 prime rows h in [5, 30,000].
- Empty twin stretches: none. Longest run of empty twin stretches: 0.
- Largest t(h)/L(h): 0.375 (h = 11: t = 3, L = 8), 0.357 (19: 10 of 28), 0.333 (17: 4 of 12), 0.261 (137: 24 of
  92), 0.25 (5), 0.241 (53), 0.211 (227), 0.208 (71), 0.203 (347). For h >= 1000 the largest is 0.086 (4637:
  265 of 3092), then 0.073 (6197), 0.070 (1009).
- t(h) >= 2 at every h >= 7 (holds, as proved). t(h) = 2 at 59 h (0.018). Largest t(h): 402 at h = 8699.
- Most common t(h): 10 (238 h), 17 (151), 12 (124), 5 (108), 22 (97), 32 (93), 25 (93), 3 (88), 7 (74), 19
  (65), ..., 2 (59).
Scorecard: no empty twin stretch holds; largest ratio below 0.5 and below h = 100 holds; ratios below 0.1
for h >= 1000 holds; "t = 2 at 3% to 15%" FALSE AS STATED (1.8%).

## T2 results (`session18.py t2`; data `s18_walk.json`)

- T(q) = 1 at q = 11, 13, 17, 19, 23 (gear 5, offset 1: the twin 29, 31) and T(q) = 2 at all 2253 primes q from
  29 to 20,000. Prediction holds.
- The landing at offset 2 does not depend on q: for a gear g <= q, x = g^2 + 12 < q'^2, so the column is open
  in machine q exactly when g^2 + 10 and g^2 + 12 are prime. Call such g a lander. Then (PROVED) W_q holds with
  T = 2 exactly when some lander g satisfies g <= q < g^2.
- Landers up to 20,000 (47): 7, 13, 97, 127, 211, 223, 379, 601, 1427, 1709, 2213, 2281, 3011, 3361, 3863,
  4129, 5011, 5167, 5683, 5783, 5923, 6679, 8707, 8807, 10501, 10949, 11159, 11383, 11887, 11941, 12503,
  13063, 13567, 13999, 14419, 14449, 15581, 15959, 17891, 17921, 18257, 18311, 18341, 18367, 19237, 19853,
  19979. 26 more up to 40,000 (from 20117).
- The first landing gear above sqrt q is one of 7, 13, 97, 127, 211 for every q from 29 to 20,000: gear 7 for
  q < 49, 13 for q < 169, then 97, 127, 211.
- The chain: consecutive landers satisfy log g_(i+1) / log g_i <= 1.784 (the widest step 13 -> 97; then
  7 -> 13 at 1.318, 601 -> 1427 at 1.135). Every step is below 2, so the intervals [g, g^2) of the landers
  cover every q from 29 to 19979^2 (about 3.99 x 10^8): W_q holds with T = 2 there.
- Class rule for offset 2 (PROVED, rows k other than g): row 7 strikes g in classes 2, 3, 4, 5 (g = +-1 mod 7
  left); row 11 in 1, 10; row 13 in 1, 4, 9, 12; row 19 in 3, 8, 11, 16; row 23 in 6, 17; row 31 in 9, 22;
  row 37 in 5, 8, 29, 32; row 41 in 20, 21; row 43 in 17, 26; rows 5, 17, 29 never (islands). Of the 47
  landers, one lies outside the classes of rows 7, 11, 13: g = 7, where row 7 is the gear itself (phase 0).
  The prediction as written ("0 exceptions") is FALSE AS STATED by g = 7; for g > 13 it holds (46 of 46).
- Offsets 2, 10, 17: every machine 11 to 20,000 has a gear landing at one of them (0 misses). By w(t), the share
  of classes of g left open by rows 5..23: 10 ranks first (0.707; island of rows 5, 7, 11, 13), 17 second
  (0.663; island of 5, 7, 11, 19), then 12 (0.467), 25, 22, 5; 2 ranks 21st (0.126; island of 5, 17 only).
  The first open offsets t(g) of the gears 7..20,000 follow the same order: 10 (183 gears), 17 (107), 12 (93),
  5 (89), 22 (71), 3 (68), 25 (63), 7 (53), 19 (50), 2 (47). Prediction "2, 10, 17 in the top five by w" FALSE
  AS STATED for 2.

Why they recur. 10 and 17 recur by law I2: each is an island of four of the five rows 5..13 or 5..19, so the
small rows never strike it, whatever the gear, and the rows left to strike it are fewer. 2 recurs for another
reason: offsets 0 and 1 are struck for every gear >= 7 (rows g and 5), so 2 is the first offset that can open at
all, and the least T of W_q is 2 whenever any gear of (sqrt q, q] lands there; its rate per gear is low (47 of
the 2260 gears up to 20,000), and the interval (sqrt q, q] holds enough gears that one of the 47 is always in it.

## Next

R.9.1 (OPEN), the lander chain. Statement: for every q >= 29 there is a lander g (g^2 + 10 and g^2 + 12 prime)
with g <= q < g^2; equivalently consecutive landers satisfy g_(i+1) < g_i^2. Next test: the landers to 10^6
and the largest log g_(i+1) / log g_i, and, per step, the rows (classes of g mod k) that struck offset 2 at
the gears between.
