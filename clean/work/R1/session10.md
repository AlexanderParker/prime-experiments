# Session 10: the phase law, pinned covering, and the small rows (R.8.1.7)

Parent: R.8.1.4 / R.8.1.5. The owner's correction to session 9 T1: the rows of the run above h
are not free; h^2 = (k - h)^2 (mod k) is fixed by the gaps. Below h the same: h^2 mod k =
(h mod k)^2, and for h/2 < k < h it is (h - k)^2. R.8.1.6 as proposed in session 9 (offsets
against strikes available, 3 per row) is dropped: it is a budget.

Coordinates. Row h1 = h of a run of four consecutive prime rows h1 < h2 < h3 < h4, h5 the next
prime. Offsets j from h^2: x = h^2 + 6j, j in [0, (h5^2 - h^2)/6); r(j) the row of j's stretch
(largest h_i with h_i^2 <= x). Row k strikes offset j when k <= r(j) and x mod k in {0, 1, 2}
(law X). The frame (rows 2, 3, 5, 7) is the actual one of h. The band: rows k with h/2 < k <= h4.
The small rows: 11 <= k <= h/2. The phase of row k is c_k = h mod k; the closing set of offset j
for row k is C_k(j) = {c in 0..k-1 : c^2 + 6j mod k in {0, 1, 2}}.

## T1 (pre-registered): phase law, pinned T1, cores

Statement (phase law). For every prime h and every row k: h^2 = (h - k)^2 (mod k), so row k
strikes offset j exactly when (h - k)^2 + 6j mod k is in {0, 1, 2}. For h/2 < k <= h4 the
number D = h - k is a signed sum of consecutive prime gaps around h with |D| < k; the band
strikes the union exactly at the j with 6j = t - D^2 (mod h - D), t in {0, 1, 2}, one condition per
band row, and these depend on h only through the gaps (the rows h + D present) and the modulus.

Predictions.
- Phase law: 0 mismatches between h^2 mod k and (h - k)^2 mod k over primes h in [11, 400] and
  band rows k (an identity; the check guards the code).
- Rows above h pinned (rows 11..h-1 free over nonzero squares, row h at 0, rows h+1..h4 at
  their actual residue): covering vectors 0 at h = 17, 0 at h = 19, 7 at h = 29; at 29 the only
  one-row change from the actual vector that covers is row 13: 9 -> 1 (owner's numbers).
- Rows above h/2 pinned (rows 11..h/2 free): covering vectors 0 at h = 17, 19, 23, 31, 37
  (owner); at h = 29 (free rows 11, 13) at least one, containing 13: 1.
- Cores (rows above h/2 pinned). U1 = frame-open offsets the band leaves open. At 17 and 19 there
  are no free rows (h/2 < 11), so every offset of U1 is a core of size 1; |U1| = 3 at both
  (session 9: the actual vector covers 5 of 8 and 9 of 12, and every row of 17 and 19 is band).
  At 23, 31, 37: prediction, the smallest core has one offset (an offset no free row can close).
Refuted by: any count different from the owner's; a smallest core of size >= 2 at 23, 31 or 37
refutes the last prediction. Child if refuted: the cores' structure as pairs (two offsets one
free row cannot close with one value).

## T2 (pre-registered): small rows, h from 41 to 400

Statement (rule). Row k strikes offset j exactly when c_k is in C_k(j); C_k(j) depends on j mod k
only, is closed under c -> -c, misses 0 for k not dividing h, and has
|C_k(j)| = 2 #{t in {0, 1, 2} : t - 6j is a nonzero square mod k} in {0, 2, 4, 6}. An offset j
with C_k(j) empty is an island of row k: no phase of row k closes it, for every h.

Predictions.
- Owner's check: with the band pinned and rows 11..h/2 free, a covering choice exists at every
  prime h from 41 to 397 (0 exceptions).
- Rule against the direct test k | p(6p - 1)(6p + 1), p = (h^2 - 1)/6 + j: 0 mismatches over all
  (h, j in U1(h), small k).
- Survivors (offsets of U1(h) the actual small rows leave open) are the open positions of the
  run's union; their number per h equals the count of open frame-open offsets of the union from
  a direct sieve, 0 mismatches.
- For each survivor and each small row: the closing values C_k(j) and the actual c_k, listed.
Refuted by: an h in [41, 397] with no covering choice; any rule mismatch.

## T3 (pre-registered after T1 and T2 ran): what the survivors share in the coordinate h mod k

Setup as T2 (primes h from 41 to 397, small rows 11 <= k <= h/2, survivors = offsets of U1(h)
the actual small rows leave open). Write v = h^2 mod k = c^2 (the phase squared) and
u = x mod k for x = h^2 + 6j. The window of offset j for row k is W_k(j) = {-6j, 1 - 6j, 2 - 6j}
(mod k): row k closes j exactly when v is in W_k(j) (law X; T2 checked it in the c coordinate,
0 mismatches of 155,173).

Statements and predictions.
- (a) Invariance. u = v + 6j, so whether row k closes position p = (h^2 - 1)/6 + j depends on
  x = 6p + 1 alone, not on h: a position is a survivor in every run that contains it or in none.
  Prediction: 0 positions with different survivor status in two runs (h, h') both containing p
  in U1 with the same rows active.
- (b) The margin. For a survivor, u is in {3, ..., k - 1} for every small row. Prediction: for
  k = 11, 13, 17, 19, 23 every value 3..k-1 of u occurs among survivors (no forbidden margin).
- (c) Islands. An island of row k (C_k(j) empty) is open under every phase. Prediction: for each
  small row k = 11..23, the share of survivors that are islands of k exceeds the share of closed
  U1 offsets that are islands of k, by a factor near (k - 1)/(k - 1 - E|C|), about 1.6 at k = 11.
  Refuted if some k has survivor share <= closed share.

## Results

### T1: phase law, pinned T1, cores (`session10.py t1`)

Phase law PROVED: h = (h - k) + k, so h = h - k (mod k) and h^2 = (h - k)^2 (mod k) for every row
k. Row k strikes offset j exactly when (h - k)^2 + 6j mod k is in {0, 1, 2}; with D = h - k this is
6j = t - D^2 (mod h - D), t in {0, 1, 2}. For the band (h/2 < k <= h4), |D| < k and D is a signed sum
of consecutive prime gaps around h: the band's strikes on the union are set by which h + D are
prime, i.e. by the gaps around h (and by h through the modulus h - D). Check: 1546 (h, band row)
pairs, h prime in [11, 400], 0 mismatches.

T1 corrected (rows above h pinned at their actual residue, row h at 0, rows 11..h-1 free over
nonzero squares): covering vectors 0 at h = 17 (free rows 11, 13), 0 at h = 19 (11, 13, 17), 7 at
h = 29 (11, 13, 17, 19, 23). The owner's numbers hold. The seven at 29, by changes from the actual
vector (11: 5, 13: 9, 17: 8, 19: 5, 23: 13):
- one change: 13: 9 -> 1 (the only one);
- two changes: 13: 9 -> 10 with 17: 8 -> 9; 13: 9 -> 12 with 17: 8 -> 9;
- three changes: 13: 9 -> 1, 17: 8 -> 1, 23: 13 -> 9; 13: 9 -> 1, 17: 8 -> 2, 23: 13 -> 9;
- four changes: 11: 5 -> 4, 13: 9 -> 3, 19: 5 -> 16, 23: 13 -> 4; 11: 5 -> 4, 13: 9 -> 4,
  19: 5 -> 16, 23: 13 -> 4.
Session 9's near-miss list at 17 and 19 (three-row changes involving rows 19, 23, 29) and the
row-31, 37, 41 changes at 29 are void: those rows are pinned.

Rows above h/2 pinned (free rows 11 <= k <= h/2): covering vectors 0 at 17, 19, 23, 31, 37 (owner's
check holds); 1 at h = 29 (free rows 11, 13; the vector with 13: 1).

Cores (minimal sets of U1 offsets no choice of the free rows closes together):

| h | free rows | frame-open | U1 | smallest core | cores of that size |
|---|---|---|---|---|---|
| 17 | none | 8 | 3: p 103, 107, 137 | 1 | {103}, {107}, {137} |
| 19 | none | 12 | 3: p 103, 107, 137 | 1 | {103}, {107}, {137} |
| 23 | 11 | 15 | 6: p 103, 107, 137, 163, 233, 277 | 2 | 10 pairs |
| 29 | 11, 13 | 13 | 5: p 143, 163, 233, 277, 283 | none (covered) | - |
| 31 | 11, 13 | 16 | 7: p 163, 233, 277, 283, 313, 317, 347 | 1 | {313} |
| 37 | 11, 13, 17 | 19 | 11: p 233 .. 467 | 5 | 3 sets of five |

- 17 and 19: U1 is the three positions 103, 107, 137 (all in stretch 23), the same at both h; no
  free row exists, so each is a core alone.
- 23: row 11 is the only free row. Its closing phases (h mod 11): p 103 and 107 need {3, 8};
  137 needs {2, 4, 5, 6, 7, 9}; 163 needs {1, 5, 6, 10}; 233 and 277 need {1, 10}. The cores are the
  ten pairs with disjoint needs: {103 or 107} with each of 137, 163, 233, 277; and 137 with 233 or
  277. Actual 23 mod 11 = 1 closes 163, 233, 277; 103, 107, 137 stay open.
- 31: p = 313 (j = 153, row 43) is an island of both free rows 11 and 13 (no phase of either
  closes it): a core of one. The other cores have four offsets.
- 37: smallest cores have five offsets: {233, 277, 283, 373, 397}, {277, 283, 313, 373, 397},
  {277, 283, 373, 397, 443}. Needs (h mod k) of the free rows: 233: 11 in {2, 4, 5, 6, 7, 9},
  13 in {3, 6, 7, 10}, 17 in {2, 15}; 277: 11 in {2, 4, 5, 6, 7, 9}, 13 island, 17 in {8, 9};
  283: 11 in {1, 10}, 13 in {3, 6, 7, 10}, 17 island; 313: 11 in {3, 8}, 13 in {5, 6, 7, 8},
  17 in {1, 6, 11, 16}; 373: 11 in {1, 10}, 13 in {1, 4, 9, 12}, 17 in {4, 7, 10, 13};
  397: 11 in {3, 8}, 13 in {1, 12}, 17 in {5, 12}; 443: 11 in {3, 8}, 13 in {5, 6, 7, 8},
  17 in {2, 6, 11, 15}. Actual: 37 mod 11 = 4, mod 13 = 11, mod 17 = 3.
Full per-row listing (band rows included) in the t1 output.

Scorecard: phase law 0 mismatches (holds); owner's 0, 0, 7 and 13: 9 -> 1 (hold); pinned above
h/2, 0 at 17, 19, 23, 31, 37 (holds); |U1| = 3 at 17 and 19 (holds); "smallest core one offset at
23, 31, 37" FALSE AS STATED: holds at 31 (p = 313), size 2 at 23, size 5 at 37.

### T2: small rows, h from 41 to 397 (`session10.py t2`, listing `s10_small.txt`)

- Covering choice (band pinned, rows 11..h/2 free) exists at all 66 primes h from 41 to 397, 0
  exceptions (owner's check holds).
- Rule: row k strikes offset j exactly when h mod k is in C_k(j) = {c : c^2 + 6j mod k in
  {0, 1, 2}}: 0 mismatches against k | p(6p - 1)(6p + 1) over 155,173 (h, j in U1, small k).
- Survivors equal the direct sieve's open frame-open offsets of the union at every h, 0
  mismatches. Per h (frame-open, U1, survivors): 41: 22, 12, 8; 43: 25, 14, 8; 47: 29, 15, 7;
  ... 389: 309, 201, 18; 397: 249, 170, 15 (full list in the t2 output, `s10_t2.out`). Total 559
  survivors, 4915 U1 offsets closed by the small rows.
- Islands per offset (number of small rows with C_k(j) empty): survivors 0: 52, 1: 71, 2: 106,
  3: 95, 4: 77, 5: 57, 6: 45, 7: 29, 8: 15, 9: 6, 10: 4, 11: 2; closed 0: 287, 1: 643, 2: 870,
  3: 871, 4: 870, 5: 604, 6: 367, 7: 235, 8: 96, 9: 54, 10: 11, 11: 6, 12: 1.

### T3: what the survivors share (`session10.py t3`)

- (a) Invariance, PROVED and checked: u = x mod k = v + 6j with v = (h mod k)^2, so row k closes
  the position x = 6p + 1 exactly when x mod k is in {0, 1, 2}, whatever h is. A position's
  survival is a property of x alone. 1470 positions met in U1 of runs h in [41, 397]; 0 with
  different survivor status across runs.
- (b) Margin: for every survivor and every small row, x mod k is in {3, ..., k - 1}, and every
  such value occurs (k = 11, 13, 17, 19, 23; none missing). Counts at k = 11: 3: 98, 4: 79,
  5: 57, 6: 84, 7: 58, 8: 81, 9: 43, 10: 59.
- (c) Islands: share of survivors that are islands of k against closed U1 offsets: k = 11:
  0.132 against 0.082 (ratio 1.61); 13: 0.208 against 0.150 (1.39); 17: 0.140 against 0.113
  (1.24); 19: 0.132 against 0.103 (1.28); 23: 0.145 against 0.126 (1.15). Prediction (ratio
  above 1 at every k, about 1.6 at 11) holds.

What the survivors share in the coordinate h mod k: for each small row the actual phase c lies
outside C_k(j), i.e. c^2 lies outside the window W_k(j) = {-6j, 1 - 6j, 2 - 6j}; the window
slides by -6 per offset, so in phase coordinates it is the same three-residue window, and its
position is fixed by x. Beyond that the survivors show no forbidden phase and no forbidden
margin; islands are over-represented by the share of phases that leave an offset open, with
the ratio falling as k grows (more phases per row).

Scorecard: (a) holds; (b) holds; (c) holds.

## Next

R.8.1.8 (OPEN). The rows below h/2 are pinned the same way: for h/(m + 1) < k <= h/m,
h mod k = h - mk, so the level-2 rows (h/3 < k <= h/2) are set by the primes near h/2 and
h - 2k. Next test: with levels 1 and 2 pinned (rows k > h/3) and rows 11..h/3 free, the h in
[41, 400] with no covering choice, and the cores there.
