# Session 11: the level ladder (R.8.1.8) and robust openings (R.8.1.9)

Parent: R.8.1.7. Survival depends on the position alone (R.8.1.7 T3a), so a covering choice of
free rows describes a machine with shifted small rows, not this machine. The level ladder
measures how many rows must be held at their true phase before an opening is forced.

Coordinates as session 10: run h1 = h < h2 < h3 < h4, h5 next; offsets j from h^2, x = h^2 + 6j,
j in [0, (h5^2 - h^2)/6); r(j) the row of j's stretch; frame (rows 2, 3, 5, 7) actual. Level m:
rows k > h/m (and row h) held at their true phase h mod k; rows 11 <= k <= h/m, k != h, free over
all nonzero phases. U_m(h): frame-open offsets the held rows leave open. A covering choice
closes every offset of U_m(h). A core: a set of U_m(h) offsets no free choice closes together.

## T1 (pre-registered): the ladder, m = 1, 2, 3, 4, primes h from 17 to 400

Monotone (PROVED): the free choices at level m include the true phases of the rows in
(h/(m+1), h/m], so a covering choice at level m + 1 is one at level m; the set of h with no
covering choice grows with m, and H(1) <= H(2) <= H(3) <= H(4).

Predictions.
- m = 1: no covering choice exactly at h = 17, 19 (session 10: 0, 0, 7 at 17, 19, 29); H(1) = 19.
- m = 2: no covering choice at 17, 19, 23, 31, 37 (session 10); H(2) = 37; 29 covered.
- m = 3: H(3) in [53, 113], point prediction 73 (the free rows reach 11..19, the set that first
  sufficed at m = 2, at h >= 57; the union grows, so a little later).
- m = 4: H(4) in [71, 167], point prediction 101.
- Below each H(m) some h are covered (as 29 at m = 2).
Refuted by: H(3) or H(4) outside its range; a failure of monotonicity (a code fault).
Child if refuted: the threshold read from the free-row count rather than from h.

Then: the smallest cores at every h with no covering choice, with the rows each core offset
needs (free rows, closing phases h mod k, actual h mod k); and what H(1)..H(4) share in the
band structure (the gaps around h, h/2, h/3, h/4).

## T1 results (`session11.py t1`, output `s11_t1.out`)

Primes h with no covering choice, h from 17 to 400:

| m | held rows | no covering choice at | H(m) | covered below H(m) |
|---|---|---|---|---|
| 1 | k > h, and h | 17, 19, 23 | 23 | none |
| 2 | k > h/2 | 17, 19, 23, 31, 37 | 37 | 29 |
| 3 | k > h/3 | 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 73, 79 | 79 | 71 |
| 4 | k > h/4 | 17 .. 89 (all 21 primes), 103, 107, 109, 113, 131, 139 | 139 | 97, 101, 127, 137 |

Monotone, as proved: each list contains the one above it. Every h in [17, 400] decided (no search
cut off).

Scorecard: H(1) = 19 FALSE AS STATED (H(1) = 23: no covering choice of rows 11..19 at h = 23);
H(2) = 37 holds; H(3) in [53, 113] holds (79; point 73 missed); H(4) in [71, 167] holds (139;
point 101 missed); covered h below H(m) exist for m = 2, 3, 4, none for m = 1.

Smallest cores (minimum sets of U offsets no free choice closes together), by p:
- m = 1: 17: size 3 ({67, 103, 137}, {103, 137, 143}); 19: size 4 ({67, 107, 137, 163},
  {107, 137, 163, 173}); 23 = H(1): size 7, one core {107, 137, 143, 173, 233, 247, 263}.
- m = 2: as session 10 (17, 19: {103}, {107}, {137}; 23: ten pairs; 31: {313}; 37: three of five).
- m = 3: h <= 31 no free rows (cores single: 103, 107, 137 at 17, 19, 23; 283 at 29; 283, 313,
  347 at 31); 37: size 2 (12 pairs, each 233 or 277 with one of 283, 313, 373, 397, 443, 467);
  41: size 3; 43: {593}; 47: {653}; 53: 5; 59: 7; 61: 5; 67: 7; 73: 9; 79 = H(3): 9, three cores,
  e.g. {1087, 1117, 1123, 1193, 1313, 1453, 1487, 1573, 1663}.
- m = 4: h <= 43 no free rows (all U offsets single cores: up to 8 at 41 and 43); 47: {653};
  53, 59: 3; 61: {773}; 67: {1033}; 71: 4; 73, 79: 5; 83: 6; 89: 7; 103, 107, 109: 10; 113: 9;
  131 and 139 = H(4): no core of 16 offsets or fewer (free rows 11..31, |U| 33 and 37).

Needs of the cores at H(m) (free rows, closing phases h mod k, actual h mod k):
- H(1) = 23, free rows 11, 13, 17, 19 (actual 1, 10, 6, 4):
  107: 11 {3, 8}, 13 {2, 4, 9, 11}, 17 island, 19 {1, 18};
  137: 11 {2, 4, 5, 6, 7, 9}, 13 island, 17 {8, 9}, 19 {7, 12};
  143: 11 {1, 10}, 13 {3, 6, 7, 10}, 17 island, 19 island;
  173: 11 {3, 8}, 13 {5, 6, 7, 8}, 17 {1, 6, 11, 16}, 19 {2, 9, 10, 17};
  233: 11 {1, 10}, 13 {1, 4, 9, 12}, 17 {4, 7, 10, 13}, 19 {2, 5, 9, 10, 14, 17};
  247: 11 {2, 4, 5, 6, 7, 9}, 13 {3, 6, 7, 10}, 17 {4, 7, 10, 13}, 19 {4, 6, 13, 15};
  263: 11 island, 13 {2, 4, 9, 11}, 17 {2, 15}, 19 {4, 15}.
- H(2) = 37: session 10.
- H(3) = 79, free rows 11, 13, 17, 19, 23 (actual 2, 1, 11, 3, 10): the nine offsets of the cores
  and their needs are listed in `s11_t1.out` (1087, 1117, 1123, 1193, 1313, 1433, 1447, 1453,
  1487, 1573, 1663); 1193 is an island of 11, 13 and 19, 1117 of 13, 19 and 23.
- H(4) = 139: no core of 16 or fewer.
- Single cores (robust openings, T2): 313 (h = 31, m = 2: island of 11 and 13); 593 (43, m = 3)
  and 653 (47, m = 3 and 4): islands of 11 and 13; 773 (61, m = 4), 1033 (67, m = 4).

Band structure at the thresholds:

| m | H(m) | run gaps | G = h5 - h | h/m | free rows | next prime above h/m | next h | its free rows |
|---|---|---|---|---|---|---|---|---|
| 1 | 23 | 6, 2, 6, 4 | 18 | 23 | 11..19 | (29) | 29 covered | 11..23 |
| 2 | 37 | 4, 2, 4, 6 | 16 | 18.5 | 11..17 | 19 | 41 covered | 11..19 |
| 3 | 79 | 4, 6, 8, 4 | 22 | 26.3 | 11..23 | 29 | 83 covered | 11..23 |
| 4 | 139 | 10, 2, 6, 6 | 24 | 34.75 | 11..31 | 37 | 149 covered | 11..37 |

What they share. Two things set the threshold: the free-row set, which steps only when h/m
passes a prime, and the union, whose length grows with h and with G = h5 - h. At m = 1, 2, 4,
H(m) is the last h before the free rows gain a row (the next h, 29, 41, 149, adds row 23, 19, 37
and is covered). At m = 3 it is not: 83 has the same free rows 11..23 as 79 and is covered, with
G down from 22 to 20 and |U| from 20 to 17. G at the thresholds is 18, 16, 22, 24. No band
feature beyond these two separates H(m) from its neighbours: a gap of 6 or more sits in the
runs of covered h (29: 2, 6, 4, 2) as well as uncovered ones, and 41 (covered at m = 2) has a
longer union (G 18) than 37 (G 16). The held rows next above h/m carry phase h - mk: 19 at
H(2) = 37 has phase 18 = -1; 29 at H(3) = 79 has phase 21; 37 at H(4) = 139 has phase 28.

## T2 (pre-registered): robust openings, h from 41 to 400, K = 11, 13, 17, 19, 23

Definition (owner). A position p = (h^2 - 1)/6 + j of the union is robust for K when it is open
in the actual machine (no row 2..r(j) strikes it) and is an island of every row 11 <= k <= K:
C_k(j) is empty, no phase of row k closes it.

Statements proved before the test.
- (i) Island classes are fixed. C_k(j) depends on j mod k only, so offset j is an island of row
  k exactly when a = -6j mod k lies in A_k = {a : a, a + 1, a + 2 each 0 or a non-square mod k}.
  The islands of rows 11..K are the j in |A_11| x ... x |A_K| classes mod 11 x ... x K, the same
  for every h. In x: x = h^2 - a (mod k), the window {a, a + 1, a + 2} below h^2 holding no
  nonzero square.
- (ii) Robust = single core. A position is robust for K exactly when it is a core of one offset
  at the level that holds rows k > K at their true phase and frees rows 11..K: it lies in U (the
  held rows miss it) and no free phase closes it; conversely an island of the free rows that the
  held rows miss is missed by every row, the actual phases included.
- (iii) Hence a robust position for K forbids a covering choice of rows 11..K (rows above K held).

Predictions.
- |A_11| = 1 (a = 6: 6, 7, 8 non-squares; j = 10 mod 11), |A_13| = 2 (a = 5, 6; j = 10, 12 mod 13),
  |A_17|, |A_19|, |A_23| about k/8: 2, 2, 3.
- Every robust position found has j in the island classes of (i) (a code check, 0 exceptions);
  robust sets equal the single cores of (ii), 0 mismatches; (iii) 0 exceptions.
- Counts over the 66 primes h in [41, 397]: a robust position for K = 11 at 35 to 55 of them;
  K = 13 at 10 to 30; K = 17 at 1 to 10; K = 19 at 0 to 4; K = 23 at 0 to 2.
- "Must": no K has a robust position at every h of [41, 397]; for K = 11, at least 5 of the 34
  primes in [200, 397] lack one. Refuted by a K = 11 bound beyond which every h holds one; the
  child then is the reason (which rows above 11 cannot cover the island class j = 10 mod 11).

## T2 results (`session11.py t2`, list `s11_robust.txt`)

- (i) Island classes (j mod k), as predicted for 11 and 13; |A_k| = 1, 2, 2, 2, 3:
  - row 11: a = 6 (window 6, 7, 8); j = 10 (mod 11);
  - row 13: a = 5, 6 (windows in the run 5..8 of non-squares); j = 10, 12 (mod 13);
  - row 17: a = 5, 10; j = 2, 4 (mod 17);
  - row 19: a = 12, 13; j = 1, 17 (mod 19);
  - row 23: a = 19, 20, 21; j = 8, 12, 16 (mod 23).
  Robust offsets outside these classes: 0.
- (ii) Robust positions equal the single cores of the level holding rows > K: 0 mismatches over
  66 h x 5 K. (iii) Every h, K with a robust position has no covering choice: 0 exceptions.
- Counts over the 66 primes h in [41, 397]: K = 11: robust positions at 42 h (74 positions);
  K = 13: 17 h (19 positions); K = 17: 1 h; K = 19, 23: none. Predictions (35..55, 10..30, 1..10,
  0..4, 0..2) hold.
- K = 11 lacking at 24 h: 41, 59, 71, 73, 79, 89, 97, 101, 103, 173, 181, 193, 211, 229, 233,
  239, 251, 257, 269, 283, 337, 367, 379, 383 (12 of the 34 in [200, 397]). "No K forced at every
  h" holds.
- Robust for K = 13 (p, x, offset j, island data a = -6j mod k, x mod k, h^2 mod k):
  - h = 43: p 593, x 3559, j 285; 11: a 6, x 6, h^2 1; 13: a 6, x 10, h^2 3.
  - h = 47: p 653, x 3919, j 285; 11: 6, 3, 9; 13: 6, 6, 12.
  - h = 61: p 773, x 4639, j 153; 11: 6, 8, 3; 13: 5, 11, 3.
  - h = 67: p 1033, x 6199, j 285; 11: 6, 6, 1; 13: 6, 11, 4.
  - h = 83: p 1433, x 8599, j 285; 11: 6, 8, 3; 13: 6, 6, 12.
  - h = 107: p 2347, x 14083, j 439; 11: 6, 3, 9; 13: 5, 4, 9.
  - h = 127: p 3413, x 20479, j 725; 11: 6, 8, 3; 13: 5, 4, 9.
  - h = 137: p 3413, x 20479, j 285; 11: 6, 8, 3; 13: 6, 4, 10.
  - h = 151: p 4657, x 27943, j 857; 11: 6, 3, 9; 13: 6, 6, 12.
  - h = 157: p 4547, x 27283, j 439; 11: 6, 3, 9; 13: 5, 9, 1.
  - h = 223: p 8573, x 51439, j 285; 11: 6, 3, 9; 13: 6, 11, 4.
  - h = 263: p 11813, x 70879, j 285; 11: 6, 6, 1; 13: 6, 3, 9.
  - h = 281: p 14303, x 85819, j 1143 (also robust for K = 17: 17: a 10, x 3, h^2 13);
    p 15733, x 94399, j 2573; both 11: 6, 8, 3; 13: 6, 6, 12.
  - h = 293: p 14593, x 87559, j 285; 11: 6, 10, 5; 13: 6, 4, 10.
  - h = 317: p 17033, x 102199, j 285; 11: 6, 9, 4; 13: 6, 6, 12.
  - h = 331: p 18413, x 110479, j 153; 11: 6, 6, 1; 13: 5, 5, 10.
  - h = 373: p 23473, x 140839, j 285; 11: 6, 6, 1; 13: 6, 10, 3.
  (h = 31, outside the range: p 313, j 153.) K = 11 positions, 74, in the file.

The rule (PROVED). A position is robust for K exactly when it is open and x = h^2 - a (mod k) with
a in A_k for every 11 <= k <= K. For a in A_k, h^2 - a is never 0, 1 or 2 mod k (that would put
a nonzero square h^2 in the window), so the island residues are |A_k| of the k - 3 open residues
of x mod k: 1 of 8 at row 11, 2 of 10 at 13, 2 of 14 at 17, 2 of 16 at 19, 3 of 20 at 23. The
union holds a robust position for K exactly when one of its open positions falls in these
residues for every row 11..K. Nothing in the construction forces an open position into them:
K = 11 fails at 24 of 66 h, spread to 383. The share of survivors in the island residues
(session 10: 0.132, 0.208, 0.140, 0.132, 0.145) is the share of open residues they take
(0.125, 0.200, 0.143, 0.125, 0.150).

The clue. The robust positions for K = 13 sit at few offsets from h^2: j = 285 at 10 of the 19
(h = 43, 47, 67, 83, 137, 223, 263, 293, 317, 373), j = 439 twice, j = 153 twice (and at h = 31).
The island classes of rows 11 and 13 together are j = 10 and j = -1 (mod 143); 285 = -1 (mod 143)
and 439 = 10 (mod 143) are the smallest of them with j = 5 (mod 7), the island class of row 7
(window 5, 6, 0 below h^2 holds no nonzero square mod 7). At j = 285, 6j = 1710 = 2 3^2 5 19, so
rows 5 and 19 close it only at h^2 = 1 (h = +-1 mod 5 or mod 19). An offset that is an island of
the frame row 7 and of 11, 13, and closable by 5 and 19 at one phase pair each, recurs as the
opening.

Record (owner, session 12): the island classes above are law I (session 6, kernel `island_exact`,
`island_B13`); 285 and 439 (mod 1001) are law I's combined classes for B = 13. The clue is law I
acting on the open positions, not a new offset.

## Next

R.8.1.10 (OPEN). Fixed deep islands. For offsets j from h^2, the rows 5..K that can close j and
at how many phases; rank the j < 2000 by the rows that can never close them. Statement to test:
the robust positions for K = 13 at h in [41, 2000] sit at the offsets that are islands of rows
7, 11, 13 (j = 285, 439 mod 1001) more often than at the other island offsets, with the rows
that close j = 285 at the other h listed one by one.
