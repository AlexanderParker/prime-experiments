# Session 15: the margin d(h) (R.8.1.16)

Parent: R.8.1.15 (settled by the owner): every phase vector is that of some start, covering vectors
exist, and R.8.1 says the phase vector of h^2, with its own J and band, stays out of the covering
set C(h). The margin measures how far it stays out.

## Definitions

Run h1 = h < h2 < h3 < h4, h5 the next prime; offsets j in [0, J), J = (h5^2 - h^2)/6, x = h^2 + 6j;
r(j) the row of j's stretch. Frame (rows 2, 3, 5, 7) fixed at its actual phases; F = the frame-open
offsets. Rows 11 <= k <= h4; row k acts on j when k <= r(j); its phase v_k = h^2 mod k, and it
strikes j when (v_k + 6j) mod k is in {0, 1, 2} (law X). O(h) = the offsets of F no row strikes
(the openings). A change gives row k a new phase v'_k != v_k. d(h) = the fewest changed rows after
which every offset of F is struck, counted with reopenings (a changed row no longer strikes what
its old phase struck). Two phase ranges:
- d(h): v'_k any residue mod k (the phase vectors of all starts x0; the covering set C(h));
- d_sq(h): v'_k a nonzero square mod k, row h held at 0 (phase vectors of prime squares).
Computed exactly as an integer program (scipy `milp`, HiGHS): variables x_{k,v} for each row and
new phase; per row sum <= 1; per offset j of F:
sum over rows k whose actual phase strikes j of (1 - sum_v x_{k,v}) + sum over new phases v of rows
k <= r(j) that strike j of x_{k,v} >= 1; minimise the number of changes.

## T1 (pre-registered): the shape of d(h), primes h from 17 to 400 (further if the solver reaches)

Predictions.
- d(h) >= 1 at every h (no run of four is empty, R.8.1 measured).
- d(29) = 1 (session 10: 13: 9 -> 1); d(17) <= 3 and d(19) <= 3 (session 9: three square changes).
- d(h) follows the openings: |O(h)|/2 <= d(h) <= |O(h)| at every h >= 41, since one row closes two
  openings only at the C9 distances and reopenings are few; d(h) grows with h, its largest value
  for h <= 200 between 4 and 12.
- d_sq(h) >= d(h), equal at 80% or more of the h.
Refuted by: d(h) = 0 anywhere (an empty run of four, against the measurement); d outside
[|O|/2, |O|] at some h >= 41; d_sq = d at under 80%.
Child if refuted: the reopening cost read row by row (load-bearing closures, law M).

## T1 results (`session15.py t1 400`; data `s15_d_400.json`, log `s15_t1_400.out`)

All 72 primes h in [17, 400] solved to optimality (HiGHS status 0, both ranges).

(h, |O|, d, d_sq): (17, 3, 2, 3), (19, 3, 2, 3), (23, 3, 2, 3), (29, 1, 1, 1), (31, 3, 2, 3), (37, 7, 3, 3),
(41, 8, 3, 3), (43, 8, 3, 3), (47, 7, 3, 4), (53, 5, 2, 2), (59, 4, 2, 2), (61, 5, 2, 3), (67, 5, 2, 3),
(71, 3, 2, 2), (73, 5, 3, 3), (79, 4, 2, 3), (83, 3, 2, 2), (89, 4, 2, 2), (97, 2, 1, 2), (101, 3, 2, 2),
(103, 11, 4, 5), (107, 10, 4, 5), (109, 11, 4, 4), (113, 9, 4, 4), (127, 8, 4, 4), (131, 8, 3, 3),
(137, 8, 3, 4), (139, 10, 4, 4), (149, 6, 3, 3), (151, 7, 3, 3), (157, 8, 4, 4), (163, 8, 3, 4),
(167, 9, 4, 5), (173, 8, 3, 3), (179, 7, 3, 3), (181, 5, 3, 3), (191, 6, 2, 2), (193, 8, 3, 4),
(197, 9, 3, 3), (199, 9, 3, 4), (211, 4, 2, 2), (223, 7, 3, 3), (227, 5, 2, 2), (229, 8, 3, 3),
(233, 9, 3, 3), (239, 5, 2, 2), (241, 10, 4, 4), (251, 8, 4, 4), (257, 8, 4, 4), (263, 7, 3, 3),
(269, 3, 1, 1), (271, 6, 3, 3), (277, 12, 4, 5), (281, 14, 5, 6), (283, 15, 5, 6), (293, 12, 4, 4),
(307, 11, 4, 5), (311, 12, 5, 5), (313, 16, 6, 6), (317, 17, 6, 6), (331, 13, 5, 5), (337, 12, 4, 5),
(347, 8, 3, 3), (349, 7, 3, 3), (353, 9, 3, 4), (359, 8, 3, 4), (367, 9, 3, 4), (373, 13, 5, 5),
(379, 11, 4, 4), (383, 16, 5, 5), (389, 18, 6, 6), (397, 15, 5, 5).

- d(h): 1 at 3 h (29, 97, 269), 2 at 17, 3 at 26, 4 at 16, 5 at 7, 6 at 3 (313, 317, 389). Mean d by h
  band of 50: 2.33, 2.00, 3.50, 3.09, 2.71, 3.67, 4.50, 4.25; mean |O|: 4.8, 4.0, 8.4, 7.6, 6.9, 9.4, 12.0,
  12.4. d(h)/|O(h)| near 0.37 to 0.45; d(h) = ceil(|O|/3) at most h (exceptions include 17, 19, 23, 31
  with |O| = 3 and d = 2, and 383 with |O| = 16 and d = 5).
- The changes at the minimum, e.g.: 17: row 17 0 -> 10, row 23 13 -> 15; 29: row 37 27 -> 31; 97: row 97
  (h itself) 0 -> 23; 37: 17: 9 -> 12, 19: 1 -> 4, 43: 36 -> 18 (all in the log).
- d_sq(h) = d(h) at 48 of 72 h; otherwise d_sq = d + 1.
Scorecard: d >= 1 everywhere holds; d(29) = 1, d(17) = d(19) = 2 hold; largest d for h <= 200 is 4
(range 4..12 holds); "|O|/2 <= d <= |O| at every h >= 41" FALSE AS STATED (d below |O|/2 at 50 of 65 h);
"d_sq = d at 80%" FALSE AS STATED (67%).

## T2 (pre-registered): the mechanism of d(h)

rho(h) = the fewest rows whose new phases close every opening of O(h), reopenings ignored (each
changed row closes the openings whose x mod k fall in one window of 3 consecutive residues; by C9 two
openings at distance d share a row only if k divides (6d - 2)(6d - 1)(6d)(6d + 1)(6d + 2)).
Statements (PROVED): rho(h) <= d(h) (a valid change set closes O); d(h) <= |O(h)| would need a row
per opening with no reopening.
Predictions.
- d(h) = rho(h) at 90% or more of the 72 h; where not, d = rho + 1 (a reopening costs one more row).
- The rows changed at the d-optima are band rows (k > h/2) in 60% or more of the changes: a band row
  meets the union about G times, so its windows hold openings at distances near multiples of k/6.
- Some changed row closes 3 or more openings (the reason d is near |O|/3).
Refuted by: d = rho at under 90%; band rows under 60% of the changes; no row closing 3 openings.

## T2 results (`session15.py t2 400`; windows `s15_windows_400.txt`)

- rho(h) = d(h) at 34 of 72 h; prediction (90%) FALSE AS STATED. rho is 1 to 4 at every h (29, 97,
  269: 1; 2 or 3 at most h; 4 at 389, 397), while d reaches 6: d - rho = 1 at 20 h, 2 at 15 h
  (127, 241, 251, 257, 281, 283, 311, 331, 373, 383, 389, ...), 3 at 2 h (313, 317). Ignoring
  reopenings, two or three rows close every opening; the margin above rho is the reopening cost.
- Changed rows at the d-optima: rows 11..23 74, middle rows 98, band rows 60 (26%); prediction (60%)
  FALSE AS STATED.
- The most openings closed by one changed row: 9 (prediction >= 3 holds).

## T3 (pre-registered): the reopening cost

A change of row k to phase v reopens the load-bearing offsets of k (law M: offsets of F struck by k
alone) that the new phase does not strike. Call (k, v) reopen-free when it reopens none.
rho_free(h) = the fewest reopen-free changes closing every opening of O(h).
Statements (PROVED): rho(h) <= d(h) <= rho_free(h) (a reopen-free cover is a valid change set).
Predictions.
- d(h) = rho_free(h) at 90% or more of the 72 h (the optimum avoids reopenings rather than paying
  them with further rows).
- The rows with no load-bearing offset in the union (every change of them reopen-free) are band rows
  in the majority; small rows 11..23 carry load-bearing offsets at every h >= 41.
Refuted by: d = rho_free at under 90%.

## T3 results (`session15.py t3 400`)

- d(h) = rho_free(h) at 50 of 72 h; prediction (90%) FALSE AS STATED. At 21 h, rho_free = d + 1
  (103, 107, 109, 113, 137, 151, 163, 197, 199, 277, 281, 283, 293, 307, 337, 353, 359, 379, 383, 389,
  397): the optimum pays one reopening with a row that also closes openings. At h = 23 no reopen-free
  cover exists (d = 2).
- Rows with no load-bearing offset in the union, over all 72 h: rows 11..23 36 of 360 (10%), middle
  rows 585 of 1117 (52%), band rows 1212 of 1511 (80%). Every row 11..23 carries a load-bearing offset
  at 44 of the 66 h >= 41 (prediction "at every h >= 41" FALSE AS STATED).

## The rule for d(h) (item 2)

PROVED: rho(h) <= d(h) <= rho_free(h), where rho closes the openings ignoring reopenings and rho_free
closes them with reopen-free changes only. MEASURED (72 h, 17..397): rho is 1 to 4; d = rho_free at
50 h and d = rho_free - 1 at 21 h; at h = 23 rho_free does not exist. So d(h) is the reopen-free cover
of the openings, less at most one row.

Mechanism. A small row (11..23) with a new phase strikes 3/k of all offsets and closes many openings
at once (up to 9 by one row), which is why rho stays at 2 to 4; but 90% of the small rows carry
load-bearing closures (law M) that the new phase reopens. The band rows are free of load-bearing
closures in 80% of cases, but each meets the union about G times and closes few openings. The
margin d(h) is set by how many openings the reopen-free windows can hold: d is near |O|/3 for
h <= 400.

## Next

R.8.1.17 (OPEN). The reopen-free windows. Statement to test: for h in [17, 1000], d(h) from the
sandwich rho <= d <= rho_free; the largest number of openings in one reopen-free window per h; and
whether d(h) >= 2 at every h > 269 (d = 1 last at 269 for h <= 400).
