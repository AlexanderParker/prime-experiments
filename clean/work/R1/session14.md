# Session 14: the first window against the band (R.8.1.13); does the start matter (R.8.1.14)

## Record (owner, measured)

Beyond row 229 no two consecutive stretches are empty (to row 30,000), and no stretch is empty
beyond row 6791. R.8.1 needs four consecutive empty stretches; the machine has shown no two since
229. Session 13's j_min stretch counts (2222 / 30 / 3 / 1) and the ten largest ratios recomputed
independently by direct primality.

## T1 (pre-registered): R.8.1.13, T = 30 and 60

For every prime h in [17, 20,000] (2256 h) with j_min(h) >= T: whether rows 11..23 strike every
frame-open offset j < T; where not, the rows above 23 that strike the rest, each with its phase:
h mod k for 23 < k <= h/2 (middle rows), D = h - k for h/2 < k <= h4 (band rows; h^2 = D^2 mod k).

Statements (PROVED). Every row k >= 5 strikes 3 residues of j mod k for any phase (6j = t - v,
t = 0, 1, 2). Row h strikes j = 0 at every h (x = h^2). By C9 a row k > 6T + 2 strikes at most one
offset of the window (rows > 182 for T = 30, > 362 for T = 60).

Predictions.
- j_min(h) >= 30 at 2150 or more of the 2256 h; j_min(h) >= 60 at 2050 or more.
- Among those h, rows 11..23 strike every frame-open offset below T at a share of 0.40 to 0.50
  (T = 30; the W30 class share is 0.443) and 0.10 to 0.25 (T = 60).
- C9: no row above 6T + 2 strikes two offsets of the window: 0 exceptions.
- Of the strikes by rows above 23 on the window's frame-open offsets, band rows (k > h/2) carry 15%
  or less; middle rows carry the rest.
Refuted by: counts outside these ranges; any C9 exception (a code fault).

## T2 (pre-registered): does the start matter?

Families, for every prime h in [17, 20,000], same length J(h), same rows (row k acts on offset j
when k <= r(j), r(j) the row of j's stretch in the actual run, rows up to h4), the first open offset
j_0 from four starts x0 (positions x = x0 + 6j, p = (x - 1)/6):
- A: x0 = h^2 (actual).
- B: x0 = n^2, n the composite n = 1 or 5 (mod 6) nearest h (ties: the smaller).
- C: x0 = h^2 + 6J(h) = h5^2 (the next union's start), rows still those of h's run.
- D (added): x0 = h^2 + 6 floor(J/2), a start that is not a square.

Mechanism. (a) the square start and the primality of h matter (law I islands, phases (h mod k)^2,
only row h at phase 0); (b) only the segment length matters.

Prediction: (b) holds for the first-open distribution. Reason: every row strikes exactly 3 residues
of j mod k whatever its phase, so the per-row strike rate is the same from any start; the start
moves which offsets are islands (law I), not how many offsets the rows leave open. Numbers:
- mean j_0/J of B, C, D within 10% of A's; the largest ratio of each family below 1 (no empty
  segment) and the count of ratios above 0.3 of the same order as A's 6 (between 2 and 20);
- the 30 closest approaches of each family share short segments: G at or below the local median
  in 25 or more of 30; the sets of h differ (at most 8 h common between A and any other family).
Refuted (mechanism (a)) by: a family whose mean j_0/J differs from A's by more than 10%, or whose
count of ratios above 0.3 differs from A's by a factor of 4 or more, or an empty segment in B, C
or D with none in A.

## T1 results (`session14.py t1`; per-h list `s14_window.txt`)

- j_min(h) >= 30 at 2172 of 2256 h; >= 60 at 2086 (predictions hold).
- Rows 11..23 strike every frame-open offset below T at 1002 of 2172 h (0.461) for T = 30 and at
  312 of 2086 (0.150) for T = 60 (predictions 0.40..0.50 and 0.10..0.25 hold).
- Offsets left by rows 11..23, per h: T = 30: one at 933 h, two at 220, three at 17; T = 60: one
  802, two 696, three 237, four 33, five 6.
- C9: no row above 6T + 2 strikes two offsets of the window (0 exceptions).
- Strikes by rows above 23 on the window's frame-open offsets: T = 30: middle 13,089, band 1275
  (8.9%); on the offsets rows 11..23 leave: middle 3843, band 357 (8.5%). T = 60: middle 25,707,
  band 2439 (8.7%); on the left offsets middle 8458, band 762 (8.3%). Prediction (band 15% or
  less) holds.
- Band phases. A band row k = h - D (|D| < k) strikes offset j >= 1 of the first window exactly when
  D^2 + 6j - t = mk with m >= 1 (D^2 + 6j - t > 0, and h^2 = D^2 mod k), so it needs
  D^2 >= k - 6j + t > k - 6T: the band rows within sqrt(h/2 - 6T) of h never strike the window
  (PROVED). Row h itself strikes j = 0 (x = h^2). Measured: every band strike on a left offset has
  D^2 >= h/2 except row h at j = 0 (T = 30: 1 of 357); T = 60: smallest |D| 10, smallest D^2/h 0.914.

## T2 results (`session14.py t2`)

| family | start | empty segments | mean j0/J | max ratio (h) | ratios > 0.3 | top 30 with short G | top-30 h shared with A |
|---|---|---|---|---|---|---|---|
| A | h^2 | 0 | 0.0181 | 0.851 (29) | 6 | 29 | - |
| B | n^2, n composite | 0 | 0.0166 | 0.407 (191, n = 187) | 6 | 27 | 9 |
| C | h5^2, rows of h | 0 | 0.0177 | 0.688 (67) | 5 | 25 | 8 |
| D | h^2 + 6 floor(J/2) | 0 | 0.0174 | 0.416 (179) | 7 | 22 | 8 |

Family A reproduces session 13's ten largest ratios exactly. Top tens: B: 191 (0.407), 31, 83, 37,
131, 137, 821, 449, 97, 41; C: 67 (0.688), 17, 809, 811, 19, 251, 229, 587, 103, 337; D: 179 (0.416),
89, 29, 347, 53, 107, 181, 821, 73, 101. The same j0 as A at 2 (B), 6 (C), 4 (D) of 2256 h.
Scorecard: means within 10% of A (B -8.3%, C -2.2%, D -3.9%) holds; no empty segment holds; ratios
above 0.3 within a factor 4 holds (6, 5, 7 against 6); "short G in 25 or more of the top 30" holds
for A, B, C and is FALSE AS STATED for D (22); "at most 8 top-30 h shared" holds for C, D and is
FALSE AS STATED for B (9).

## T3 (pre-registered): paired comparison and the band rows near h

Statements. (i) The band rows within sqrt(k - 6T) of h strike no offset j in 1..T-1 from the start
h^2 (T1), while from a start that is not a square every row strikes 3 residues of j mod k in any
window. (ii) Under mechanism (b) the first open offset from A is later than from another start at
about half the h.
Predictions.
- A later than X at a share of 0.45 to 0.55 of the h where they differ, for X = B, C, D; medians of
  j0/J within 10%.
- Band-row strikes on offsets 1..29 over all h: A at most 0.8 times D (the rows near h are silent
  on the first window from h^2).
Refuted by: a share outside 0.45..0.55 (then the start shifts the first opening); a band ratio
above 0.8.

## T3 results (`session14.py t3`)

- Paired: A's first open offset is later than B's at 1167 h, earlier at 1087 (share 0.518); later
  than C's at 1126, earlier at 1124 (0.500); later than D's at 1153, earlier at 1099 (0.512).
  Medians of j0/J: A 0.0073, B 0.0067, C 0.0072, D 0.0070. Predictions hold.
- Band-row strikes on offsets 1..29 over all h: A 16,257, D 16,314 (ratio 0.997). Prediction "A at
  most 0.8 of D" FALSE AS STATED: the silent rows (|D| < sqrt(k - 6T)) are about sqrt(h/2) of the
  h/2 band rows, a few percent of them.

## Law SL (the start does not set the first opening; MEASURED)

For every prime h in [17, 20,000] (2256 h), on a segment of the run's length J(h) with the run's rows
(row k on offset j when k <= r(j)), the first open offset from four starts (h^2; n^2 for the nearest
composite n = 1, 5 mod 6; h5^2; the non-square h^2 + 6 floor(J/2)) has the same distribution:
- no empty segment in any family (0 of 4 x 2256);
- mean j0/J 0.0181, 0.0166, 0.0177, 0.0174 (within 8.3% of A); medians 0.0073, 0.0067, 0.0072,
  0.0070;
- paired, A later than the other start at 0.518, 0.500, 0.512 of the h where they differ;
- ratios above 0.3: 6, 6, 5, 7; the extremes differ by family (A 0.851 at h = 29; B 0.407; C 0.688;
  D 0.416), and the first open offset coincides with A at only 2, 6, 4 h.
Mechanism (PROVED): every row k >= 5 strikes exactly 3 residues of j mod k whatever its phase, so
the start changes which offsets are struck (law I islands, the phases (h mod k)^2, the silent band
rows within sqrt(k - 6T) of h) and not how many. Mechanism (b) holds for the first opening;
mechanism (a) moves the positions only.

Consequence for R.8.1: the openings of the run come from the segment length against the rows, the
same from any start; the square start h^2 and the primality of h place the openings, they do not
supply them.

## Next

R.8.1.15 (OPEN). Length against rows from any start. For a segment of L offsets with rows 2..R and
every start x0 = 1 (mod 6): the largest first-open offset over all starts (the worst start),
computed exactly for small R by CRT over the phases, against J of the run with h4 = R. Next test:
the worst-start first-open offset for R = 23, 29, 31, 37, 41, 43.

## Correction (owner, session 15)

In families C and D (and B where its segment passes h5^2) a position was counted open when the rows
up to h4 miss it, but those segments lie above h4^2, so some such positions have a factor such as h5.
Definition: in any shifted segment, "open" means a true gear column, struck by no row up to its
own row (the largest prime r with r^2 <= x); for these positions that is p, 6p - 1, 6p + 1 all prime.
Recomputed with true gear columns (`session14_fix.py`, means over the nonempty segments):

| family | empty segments | mean first-open / J | largest ratio (h) | ratios > 0.3 |
|---|---|---|---|---|
| A | 0 | 0.0181 | 0.851 (29) | 6 |
| B | 0 | 0.0166 | 0.407 (191) | 6 |
| C | 1: h = 17 (p 160..271, inside the 137 -> 283 gap) | 0.0178 (0.0182 with h = 17 at ratio 1) | 0.688 (67) | 5 |
| D | 0 | 0.0179 | 0.827 (19) | 9 |

The owner's figures: C one empty segment at h = 17, D largest ratio 0.827 at h = 19, means A 0.0181,
C 0.0183, D 0.0179. SL stands as a distribution law.

## R.8.1.15 (owner): no test needed

The rows are distinct primes, so every phase vector is the phase vector of some start x0 (CRT), and
session 9 found covering vectors at h = 17, 19, 29. The worst start therefore strikes the whole
segment: length alone does not carry R.8.1. With SL: R.8.1 says the phase vector of h^2, with its own
J and band, stays out of the covering set C(h).
