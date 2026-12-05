# Session 17: the whole machine of h, read in the coordinate h mod k (idea C, R.8.1.19)

Parent: the unstick protocol (session 16), shadow refined by the owner: mixtures cover; the whole
machine of one integer does not. Object: for the run of four from h, offset j (x = h^2 + 6j,
p = (h^2 - 1)/6 + j) is open at h exactly when h avoids the striker classes of every row up to r(j)
(R.8.1.12). S_j = the set of h whose rows strike j. R.8.1 at h: h lies outside the intersection of the
S_j over the frame-open j < J(h).

Coordinates. Frame (rows 2, 3, 5, 7) by h^2 mod 1260 (C11); rows 11 <= k < h through c = h mod k, the
striker classes C_k(j) = {c in 1..k-1 : c^2 + 6j mod k in {0, 1, 2}} (PH); row h at phase 0 (strikes j
when 6j mod h is in {0, 1, 2}); rows h < k <= r(j) at phase (k - h)^2 (gaps).

## T1 (pre-registered): first open offset and the first striking rows, primes h in [17, 2000]

For every h: j_min(h) (session 13 values up to 20,000 are the check); for each of the first ten
frame-open offsets, the smallest row whose class holds h (row, h mod k, its striker classes).
Prediction (the product rule over rows, per offset): if the classes h mod k of rows 11..h-1 were
independent and uniform on 1..k-1, the smallest striking row of offset j is k with probability
p_k(j) prod_{11 <= k' < k} (1 - p_k'(j)), p_k(j) = |C_k(j)|/(k - 1), and the deterministic rows (h and
above) strike only when the rows below miss. Summed over all (h, offset) pairs, the predicted number
of offsets first struck by row 11, 13, 17, 19, 23, 29, 31 and the predicted number open lie within three
standard deviations of the measured numbers.
Refuted by: any of these eight counts outside three standard deviations (then the actual classes
h mod k are not independent across rows on these offsets: the machine of one integer correlates them).

## T1 results (`session17.py t1`; per-h list `s17_first.txt`)

2968 (h, offset) pairs: the first ten frame-open offsets of every prime h in [17, 2000] (fewer at the
smallest h). Smallest striking row, measured against the product rule (sd in brackets):

| first striking row | measured | predicted | z |
|---|---|---|---|
| 11 | 864 | 873.2 (23.3) | -0.39 |
| 13 | 499 | 489.2 (19.5) | +0.50 |
| 17 | 257 | 256.1 (15.0) | +0.06 |
| 19 | 216 | 210.9 (13.7) | +0.37 |
| 23 | 148 | 147.2 (11.7) | +0.06 |
| 29 | 108 | 103.5 (9.9) | +0.45 |
| 31 | 73 | 79.0 (8.7) | -0.69 |
| above 31 | 655 | 640.9 (25.1) | +0.56 |
| none (open) | 148 | 168.0 (12.2) | -1.64 |

All within three standard deviations: the prediction holds. On these offsets the classes h mod k of
the actual primes h act as independent uniform classes, row by row. The open count is the lowest of
the nine (148 against 168, z = -1.64).

## T2 (pre-registered): the overlap law

Statement. For a row k >= 5, offsets j and j' = j + d, and the striker classes C_k(j) (in c = h mod k,
c != 0): let 6d = s (mod k). If no s in {-2, -1, 0, 1, 2} satisfies this (k does not divide
(6d - 2)(6d - 1)(6d)(6d + 1)(6d + 2)), then C_k(j) and C_k(j') are disjoint. If 6d = s (mod k) with s in
{-2..2} (s unique for k >= 5), then C_k(j) and C_k(j') share exactly the c with c^2 + 6j mod k in
T_s = {0, 1, 2} and {-s, 1 - s, 2 - s} together, a set of 3 - |s| residues.
Proof. c lies in both exactly when u = c^2 + 6j mod k is in {0, 1, 2} and u + 6d mod k is in {0, 1, 2};
the second is u + s in {0, 1, 2}, i.e. u in {-s, 1 - s, 2 - s}; for 6d not in {-2..2} mod k, u + 6d
falls in {0, 1, 2} for no u in {0, 1, 2} (the difference of two elements of {0, 1, 2} lies in {-2..2}).
This is C9 in the coordinate h mod k.
Prediction: 0 mismatches against direct intersection for every prime row k from 5 to 400, every
d from 1 to 300 and every j mod k.

## T2 results (`session17.py t2`)

Overlap law: 4,164,600 cases (prime rows k from 5 to 400, d from 1 to 300, every j mod k), 0
mismatches. PROVED (argument above) and checked.

## T3 (pre-registered): the share of classes of h left inside the intersection of S_j

For each prime h in [17, 2000], j_1 < j_2 < ... the frame-open offsets of its union. For T = 1, 2, 3, 4,
the share of classes c = (h mod k), k = 11..h-1 (each nonzero, all combinations: the classes of h mod
the product of the rows), for which all of j_1..j_T are struck, with the rows h..r(j) at their true
phases:
P_T(h) = sum over subsets A of {1..T} of (-1)^|A| prod_{11 <= k < h} (1 - |union_{i in A} C_k(j_i)| / (k - 1))
times [no row >= h strikes an offset of A]. Each term is a product over rows; the pair unions are
|C_k(j)| + |C_k(j')| - (3 - |s|) counted by the overlap law (0 when k does not divide
(6d - 2)..(6d + 2)), larger unions counted directly.
Statement (PROVED): P_T(h) is the exact share of class vectors striking the first T frame-open offsets
(inclusion-exclusion over the offsets, rows independent across the product of the moduli).
Prediction: the actual primes h follow it: the number of h whose first T frame-open offsets are all
struck lies within three standard deviations of the sum of P_T(h), for T = 1, 2, 3, 4; and the number of
h whose first open offset is the i-th frame-open offset, i = 1..5, lies within three standard deviations
of the sum of P_{i-1}(h) - P_i(h).
Refuted by any count outside three standard deviations.

## T3 results (`session17.py t3`)

Pair unions on the 297 h, recounted by the overlap law: 0 mismatches.

| T | h with the first T frame-open offsets all struck | predicted (sum of P_T) | sd | z | share measured / predicted |
|---|---|---|---|---|---|
| 1 | 284 of 297 | 284.2 | 3.4 | -0.07 | 0.956 / 0.957 |
| 2 | 271 | 267.8 | 4.9 | +0.64 | 0.912 / 0.902 |
| 3 | 256 | 254.3 | 5.7 | +0.29 | 0.862 / 0.856 |
| 4 | 245 | 241.0 | 6.3 | +0.63 | 0.825 / 0.812 |

First open offset is the i-th frame-open offset: i = 1: 13 (predicted 12.8); 2: 13 (16.4); 3: 15 (13.5);
4: 11 (13.3); 5: 6 (10.7). All within three standard deviations (largest |z| 1.48). Prediction holds.

For T = 2 the share is, per h,
P_2 = 1 - prod_k (1 - p_k(j1)) - prod_k (1 - p_k(j2)) + prod_k (1 - (|C_k(j1)| + |C_k(j2)| - o_k) / (k - 1)),
with o_k = 3 - |s| when 6(j2 - j1) = s (mod k), s in {-2..2}, and o_k = 0 otherwise (overlap law).

## Findings

- Overlap law (OV, PROVED, 4,164,600 cases checked): the striker classes of offsets j and j + d for row
  k share no class unless k divides (6d - 2)(6d - 1)(6d)(6d + 1)(6d + 2); when 6d = s (mod k) they share
  the c with c^2 + 6j in a set of 3 - |s| residues.
- The whole machine of h, read in h mod k, follows the product over rows on every statistic tested: the
  first striking row of the first ten frame-open offsets (2968 pairs, |z| <= 1.64), the shares of h with
  the first T offsets all struck (T = 1..4), and the index of the first opening (i = 1..5). On these
  offsets the actual primes h sit in the class space as independent uniform classes would.
- Where it stops: the product describes the share of class vectors; the share of covering vectors over
  the whole union is positive (C(h) nonempty), and the actual h follows the shares, so the test places h
  as a typical class vector and does not force it outside C(h).

## Next

R.8.1.20 (OPEN). The second moment of the openings. Over class vectors (h mod k, rows 11..h-1, true band
and frame), E|O| = sum_j prod_k (1 - p_k(j)) and E|O|^2 = sum_{j, j'} prod_k (1 - |C_k(j) union C_k(j')|/(k - 1)),
both exact through the overlap law; then the share of covering class vectors is at most
1 - (E|O|)^2 / E|O|^2. Statement to test: that bound for h in [17, 2000], its trend in h, and the actual
|O(h)| against E|O| and its standard deviation.
