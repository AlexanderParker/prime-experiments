# Session 13: the view from the offset (R.8.1.12)

## Record (owner's notes on session 12)

- F_17 and F_19 as built in session 12 included even classes, struck by row 2 at every h. Defined
  after rows 2, 3, 5 (law RF), on the same data (h prime in [41, 2000]): the residual of F_17 is
  nonempty at 62 h (first 503; one member at 40 h, two at 22), fully struck at 56 of them (smallest
  503), with an open member at 6; the residual of F_19 is empty at every h up to 2000.
- The census answers the family question: F_13 is fully struck at 239 of 291 h, 44 of 64 in
  [1500, 2000]. The family by itself is not the object in every window; it is kept as a tool, its
  members being the positions with the fewest possible strikers.
- R.8.1.11 set aside. Check on the data: the possible strikers of a residual F_13 member (rows
  17..r(j) whose law-I island class misses j) average 23.8, 59.8, 94.8, 126.2, 159.2, 189.8,
  220.7, 247.2 over the h bands [0, 250), [250, 500), ..., [1750, 2000): they grow with h.

## R.8.1.12, the view from the offset

Fix j. Row k (5 <= k <= r(j)) strikes j at h exactly when k divides h^2 + 6j - t for some
t in {0, 1, 2} (t = 1: k | p), that is when h = +-r (mod k) with r^2 = t - 6j (mod k). "j open at
h" is a condition on h alone.

## T1 (pre-registered): striker classes and H_j, j = 285, 439, 2287, 4443

Statement (PROVED). For a prime h >= 5 and an offset j < J(h), p = (h^2 - 1)/6 + j:
- Row 2 strikes exactly when j is even (s_h is even, law RF): never for these four odd j.
- Row 3 strikes exactly when h^2 = 1 - 6j (mod 18): h = +-1 (mod 9) for j = 0 (mod 3), h = +-2
  (mod 9) for j = 1, h = +-4 (mod 9) for j = 2. (285 = 0, 439 = 1, 2287 = 1, 4443 = 0 mod 3.)
- Row k >= 5 strikes exactly when h = +-r (mod k) for some r with r^2 = t - 6j (mod k),
  t in {0, 1, 2}; at most 6 classes; none when j is in row k's law-I island class (rows 7, 11, 13
  for all four j: 2287 = 285 and 4443 = 439 mod 1001); the class h = 0 (when k | 6j - t) is met
  only by h = k.
- So j is open at h exactly when h avoids every striker class of every row k <= r(j); and then
  p, 6p - 1, 6p + 1 are prime (each is below (r(j)')^2 and has no prime factor <= r(j)).

Predictions.
- Three computations agree for every prime h <= 20,000 with j < J(h): direct division by the rows
  <= r(j), avoidance of the striker classes, and primality of p, 6p - 1, 6p + 1. 0 mismatches.
- Every h in H_285 has h = +-2 (mod 5) and h != +-1 (mod 9); every h in H_2287 has h = +-1 (mod 5)
  and h != +-2 (mod 9) (the row 5 and row 3 classes).
- |H_j| between 100 and 500 for each of the four j (j = 285 was open at 10 h up to 400).
Refuted by any mismatch.

## T1 results (`session13.py t1`; lists `s13_Hj.txt`)

Striker classes of h (rows 2..113; row 3 as h mod 9; "none" = law-I island; 0 met only by h = k):

- j = 285: 2 none; 3: 1, 8; 5: 0, 1, 4; 7: 0; 11, 13 none; 17: 3, 5, 12, 14; 19: 0, 1, 18; 23: 4, 19;
  29: 1, 28; 31: 11, 20; 37: 17, 20; 41 none; 43: 15, 21, 22, 28; 47 none; 53: 26, 27;
  59: 1, 11, 48, 58; 61: 0, 11, 50; 67: 10, 57; 71, 73, 79 none; 83: 38, 45; 89: 28, 31, 58, 61;
  97: 6, 91; 101: 3, 98; 103: 12, 91; 107: 2, 18, 89, 105; 109: 6, 12, 19, 90, 97, 103;
  113: 10, 18, 41, 72, 95, 103.
- j = 439: 2 none; 3: 2, 7; 5: 1, 4; 7: 0; 11, 13 none; 17: 1, 6, 11, 16; 19: 3, 8, 11, 16;
  23: 6, 9, 14, 17; 29: 6, 8, 11, 18, 21, 23; 31: 1, 8, 23, 30; 37: 17, 20; 41: 14, 19, 20, 21,
  22, 27; 43 none; 47: 0; 53: 4, 21, 32, 49; 59: 9, 27, 32, 50; 61: 28, 33; 67: 28, 39; 71: 8, 63;
  73: 19, 33, 40, 54; 79: 17, 62; 83: 40, 43; 89: 6, 83; 97 none; 101: 14, 87; 103: 47, 56;
  107: 16, 24, 83, 91; 109: 23, 86; 113 none.
- j = 2287: 2 none; 3: 2, 7; 5: 0, 2, 3; 7: 0; 11, 13 none; 17: 4, 7, 10, 13; 19: 4, 6, 13, 15;
  23: 3, 20; 29: 5, 13, 16, 24; 31 none; 37: 9, 28; 41 none; 43: 9, 13, 30, 34; 47: 2, 7, 12, 35,
  40, 45; 53: 18, 22, 31, 35; 59: 5, 12, 26, 33, 47, 54; 61: 2, 8, 26, 35, 53, 59; 67: 9, 22, 45,
  58; 71: 14, 57; 73: 2, 21, 32, 41, 52, 71; 79: 5, 37, 42, 74; 83 none; 89: 42, 47;
  97: 21, 32, 65, 76; 101: 4, 32, 69, 97; 103: 9, 44, 59, 94; 107: 9, 46, 61, 98; 109: 11, 98;
  113: 8, 105.
- j = 4443: 2 none; 3: 1, 8; 5: 2, 3; 7: 0; 11, 13 none; 17: 0, 4, 7, 10, 13; 19: 0, 1, 18;
  23: 0, 1, 22; 29: 9, 13, 14, 15, 16, 20; 31: 2, 8, 23, 29; 37: 13, 24; 41: 19, 22; 43: 2, 41;
  47 none; 53: 1, 52; 59: 22, 37; 61: 0, 1, 11, 50, 60; 67: 3, 12, 55, 64; 71: 18, 31, 40, 53;
  73: 34, 39; 79: 19, 21, 26, 53, 58, 60; 83: 20, 22, 30, 53, 61, 63; 89: 20, 24, 65, 69;
  97: 42, 55; 101: 39, 62; 103: 15, 88; 107: 29, 78; 109: 7, 22, 87, 102; 113: 24, 89.

- The three computations agree at every prime h <= 20,000 with j inside the union: direct division
  by rows <= r(j), class avoidance, primality of p, 6p - 1, 6p + 1; 0 mismatches. (A first run had
  20 mismatches from a code fault: row 3's classes were taken on h mod 9 with even
  representatives; with h mod 18 reduced to h mod 9 the count is 0.)
- H_285: 44 of the 2250 primes h <= 20,000 with 285 inside the union (from h = 41): 43, 47, 67, 83,
  137, 223, 263, 293, 317, 373, 443, 563, 823, 877, 1543, 1553, 1667, 1777, 2027, 2153, 2297, 2333,
  2347, 3037, 3083, 4073, 4507, 5153, 5897, 6203, and 14 more in `s13_Hj.txt`. All have h = +-2
  (mod 5) and h != +-1 (mod 9).
- H_439: 16 of 2241 (from h = 71): 107, 157, 1063, 1277, 1657, 2213, 3023, 5657, 5693, 7723, 8293,
  10273, 11987, 13693, 19387, 19727.
- H_2287: 15 of 2205 (from h = 241): 1171, 1871, 3371, 5849, 8311, 9311, 9319, 11789, 12799, 14741,
  15629, 15881, 16561, 18289, 19381. All h = +-1 (mod 5), h != +-2 (mod 9).
- H_4443: 28 of 2163 (from h = 463): 491, 751, 1091, 1361, 1699, 2029, 2309, 2399, 2749, 3469, 4021,
  5839, 7529, 8329, 8501, 9239, 9551, 10399, 10429, 10651, 11299, 12829, 12911, 14071, 14449,
  15451, 15991, 18461.
Scorecard: agreement 0 mismatches (holds); the row 5 and row 3 class conditions (hold);
"|H_j| between 100 and 500" FALSE AS STATED: 44, 16, 15, 28.

## T2 (pre-registered): j_min(h) and the closest approaches

For every prime h from 17 to 20,000: j_min(h) = the smallest offset of the run-of-four union that is
open (p, 6p - 1, 6p + 1 prime, T1), its stretch (1 to 4), and j_min(h)/J(h).

Predictions.
- j_min(h) exists at every h (R.8.1 MEASURED in this range); the largest ratio is below 0.6.
- The ten largest ratios all occur at h <= 300 (J grows like h G / 3).
- Common feature (the rule to test): in the ten closest approaches the early frame-open offsets
  are closed by the small rows. Over their first ten frame-open offsets (100 offsets), the
  smallest closing row is 11, 13, 17, 19 or 23 for at least 60 of the 100; and each of the ten has
  h^2 mod 11 and h^2 mod 13 in a striker class of at least two of its first ten frame-open offsets.
Refuted by: a ratio of 0.6 or more; a top-ten h above 300; fewer than 60 small-row closures.
Child if refuted: the closures read row by row in the band (rows near h), where the phases are
fixed by the gaps.

## T2 results (`session13.py t2`)

- j_min(h) exists at every prime h in [17, 20,000] (2256 h); the open offset lies in stretch 1 at
  2222 h, stretch 2 at 30, stretch 3 at 3, stretch 4 at 1 (h = 29).
- Largest ratios j_min/J (h, j_min, J, stretch of j_min):

  | ratio | h | j_min (p) | J | stretch | run |
  |---|---|---|---|---|---|
  | 0.851 | 29 | 143 (283) | 168 | 4 | 29, 31, 37, 41, 43 |
  | 0.591 | 31 | 123 (283) | 208 | 3 | 31, 37, 41, 43, 47 |
  | 0.491 | 17 | 55 (103) | 112 | 3 | 17, 19, 23, 29, 31 |
  | 0.444 | 83 | 275 (1423) | 620 | 2 | 83, 89, 97, 101, 103 |
  | 0.439 | 227 | 479 (9067) | 1092 | 3 | 227, 229, 233, 239, 241 |
  | 0.358 | 1481 | 2127 (367687) | 5948 | 2 | 1481, 1483, 1487, 1489, 1493 |
  | 0.293 | 53 | 109 (577) | 372 | 1 | 53, 59, 61, 67, 71 |
  | 0.287 | 101 | 123 (1823) | 428 | 2 | 101, 103, 107, 109, 113 |
  | 0.274 | 827 | 2305 (116293) | 8420 | 2 | 827, 829, 839, 853, 857 |
  | 0.272 | 251 | 473 (10973) | 1740 | 1 | 251, 257, 263, 269, 271 |

  Only 6 h have a ratio above 0.3.
- The first ten frame-open offsets of each, with the closing rows and their striker classes of
  h mod k, are in the t2 output (`s13_t2.out`). Example h = 29 (h mod 11 = 7, 13 = 3, 17 = 12,
  19 = 10, 23 = 6): j = 3: 11 (classes 2, 4, 7, 9) and 13 (3, 6, 7, 10); j = 17: 23 (6, 17); j = 23:
  11 (4, 7); j = 33: 17 (5, 12); j = 47: 11, 17, 19; j = 53: 13, 19; j = 87: 29 (h = 29 itself);
  j = 93: 11; j = 107: 13, 19; j = 117: 23.
- Smallest closing row 11..23 in 79 of the 98 early offsets (h = 17 has 8 frame-open offsets
  before j_min ... in its union); row 11 closes at least two and row 13 at least two of the first
  ten at each of the ten h.
Scorecard: "largest ratio below 0.6" FALSE AS STATED (0.851 at h = 29, 0.591 at 31 just under);
"top ten at h <= 300" FALSE AS STATED (1481, 827); small-row closures >= 60 of 100 holds (79 of 98);
rows 11 and 13 at two or more each holds at all ten.

## T3 (pre-registered): is the small-row closure the common feature?

The T2 count has no baseline. Rows 11..23 strike a frame-open offset with probability near
1 - (8/11)(10/13)(14/17)(16/19)(20/23), about 0.66, at any h. Statement to test: the closest
approaches are the h whose rows 11..23 close the first window, read in h mod k through law W30
(U(c) empty: rows 11..23 strike every frame-open offset among j = 0..29).

Predictions.
- Baseline: over all h in [17, 20,000], the share of first-ten frame-open offsets whose smallest
  closing row is <= 23 is between 0.65 and 0.75; the top ten's 0.81 lies above it.
- Among the 30 largest ratios with h >= 43, U(c) is empty for at least 70% (base rate 0.457 over
  the classes; measured here over all h >= 43 as well).
- The union length: the top 30 have G = h5 - h at or below the median G of their h range in at
  least 20 of 30.
Refuted by: a baseline at or above 0.81; a U-empty share in the top 30 at or below the all-h share.

## T3 results (`session13.py t3`)

- Baseline: over all 2256 h, the smallest closing row of the first ten frame-open offsets is
  <= 23 for 15,015 of 22,150 closed offsets (0.678; prediction 0.65 to 0.75 holds). The top ten
  (0.81) lie above it; the top 30 with h >= 43 do not (204 of 294, 0.694).
- Law W30 window (rows 11..23 strike every frame-open offset among j = 0..29, U(c) empty): the
  seven largest ratios with h >= 43 all have U(c) empty (83, 227, 1481, 53, 101, 827, 251); over
  the 30 largest, 16 of 30 (0.533), against 997 of 2249 over all h >= 43 (0.443). Prediction
  ">= 70% of the top 30" FALSE AS STATED; it holds for the top seven.
- Union length: 29 of the top 30 have G = h5 - h at or below the median G of the h within 10%
  (prediction >= 20 holds). G of the top ten: 14 (29), 16 (31), 14 (17), 20 (83), 14 (227),
  12 (1481), 18 (53), 12 (101), 30 (827), 20 (251).

What the closest approaches share. Two things: a short union (G at or below the local median at
29 of 30; the ratio divides by J, which grows with G), and, for the closest seven with h >= 43,
small-row phases (h^2 mod 11, 13, 17, 19, 23) in a class whose rows close the whole first window of
30 offsets (7 of 7 against a base share of 0.443). Below the seventh the window share falls to the
base rate, and the first offsets are closed by rows of every size (at h = 227: rows 191, 127, 89, 59).

## Next

R.8.1.13 (OPEN). The first window against the band. For T = 30, 60, 120: the h <= 20,000 with
j_min(h) >= T; for each, whether rows 11..23 close every frame-open offset below T and, where they
do not, which rows above 23 closed the rest, with their phases (band rows: h mod k = h - k, fixed
by the gaps).
