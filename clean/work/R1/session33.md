# Session 33: the top-open columns

Parent: R.9.4.6 (TR). Session 32 checked by the owner (TransposeBundles.lean rebuilt alone: 13 theorems, standard
axioms; t/sqrt|M| 0.027..1.000, k/sqrt(M + 2) max 0.329, share 0.625 at s = 17). Owner's correction: the recursion of
session 31 item 2 was the owner's proposal and is false as stated; items 2 of sessions 30-32 worked the struck side (a
column with an upper top strike is closed whatever its lower member does). TR, GK, TL, T and the kernel files are
kept; the j < J1 band item on the struck side is not continued. Back to R.9.4 in parabola coordinates: a column is
open when neither member is on a point of any parabola j in [0, J_top]. Runs in the foreground only.

Exploration before pre-registration (stated so the tests below are read correctly): a pass over the top images at
s = 7..17 gave the top-open counts 11, 101, 1128, 17,436 and a flat top-open share across u (s = 17: 0.77..0.80 in
every bin of width 0.3P); the member families u = v^2, v^2 - 2, 2 - v^2, 4v^2 + 1, -(4v^2 + 1) each had top strikes
at s = 13 or 17 (s = 17: 6 of 92, 7 of 54, 6 of 54, 13 of 112, 16 of 112). These are not used as tests.

## Item 1. The top-open columns (PROVED form)

By TR every odd top row a = 6P - d (a > 3P - 2, d odd in [1, 3P]) strikes the home period at most once, at
u(d) = 12P j_d - 2 j_d d - d^2 with j_d the nearest integer to d^2/(2(6P - d)), when |u(d)| <= W. A home-open column
(6i +- 1 prime to 6P, |i| <= (P - 1)/2) is top-open exactly when neither 6i + 1 nor 6i - 1 is in
  U_top(s) = { u(d) : d odd, 1 <= d <= 3P, |u(d)| <= W, d != 0 and d != -2 j_d mod 3 and mod every home row },
the skip rules (on a home-open column a struck member is prime to 6P, so u(d) = a b with a, b free of 3 and the home
rows, which is d != 0, -2j mod p). Equivalently, with the bundle images u_j(d) = 12Pj - 2jd - d^2: the complement of
the union over j of the admissible bundle images, among the home-open columns.
Twins are top-open (a twin has no point at all).

### T1 (pre-registered)
`session33.py t1`: U_top from TR alone; the top-open columns; against the factor pairs (`s30_pts_<s>.csv`): a column is
top-open from TR iff no member has a factor pair with a > 3P - 2: 0 differences; every twin top-open: 0 exceptions.
Reported: home-open columns (SD included), SD columns (all top-closed, j = 0), top-open count, twins among them.

## Item 2. Candidate families (pre-registered)

The search is for a family named in (u, j, d) that is top-open for every s, as SD is closed for every s. Families
tested here (none looked at before):
- F1, above SD: the column directly above an SD column, members u+ = 7 - d^2, u- = 5 - d^2 (d admissible for SD).
- F2, below SD: the column directly below, u+ = -d^2 - 4, u- = -d^2 - 6.
- F3, the centre: the columns with |6i| <= sqrt(3P) (the members nearest the square (6P)^2).
- F4, the edges: the columns with |i| >= (P - 1)/2 - 2 (the three outermost on each side).
- F5, the bundle gaps of j = 0 and j = 1 together: the columns with both members strictly between two consecutive
  admissible SD images -(d + 2)^2 < u < -d^2 and not in the j = 1 images 12P + 1 - y^2 (y = 0 mod 6): a window that
  the two smallest bundles skip.
For each family and s = 7..17: its home-open columns, the top-struck ones (by U_top), the twins among its top-open
columns (against the rows below the top, a check only).
Prediction: each of F1..F5 has a top-struck column at some s in 7..17 (no family among them is top-open at every
s); a family with 0 top-struck columns at s = 7..17 becomes the lead (MEASURED, s = 7..17) and its proof the next
item. The top-open share of each family within 0.15 of the overall share at s = 17 (0.78).
Refuted by: a family with 0 top-struck columns (then it is the lead); a share outside the band.

## T1 results (`session33.py t1`)

| s | P | home-open columns (SD) | top images U_top (member values) | top-open columns | share | from factor pairs | differences | twins | twins not top-open |
|---|---|---|---|---|---|---|---|---|---|
| 7 | 35 | 15 (1) | 8 | 11 | 0.733 | 11 | 0 | 4 | 0 |
| 11 | 385 | 135 (5) | 70 | 101 | 0.748 | 101 | 0 | 14 | 0 |
| 13 | 5005 | 1485 (17) | 719 | 1128 | 0.760 | 1128 | 0 | 91 | 0 |
| 17 | 85,085 | 22,275 (54) | 10,656 | 17,436 | 0.783 | 17,436 | 0 | 1002 | 0 |

(U_top counts every admissible top image, also those on columns that a home row closes through the partner.)
- The top-open set built from TR alone (complement of the admissible bundle images) equals the set read from the
  factor pairs: 0 differences. Every SD column is top-closed (bundle j = 0). Every twin is top-open.
- Exploration (stated above): at s = 17 the top-open share is 0.77..0.80 in every u-bin of width 0.3P.
Scorecard: holds.

## T2 results (`session33.py t2`)

| family | s = 7 | s = 11 | s = 13 | s = 17 |
|---|---|---|---|---|
| F1 above SD: columns, top-struck, top-open, twins | 0, 0, 0, 0 | 2, 1, 1, 0 | 9, 2, 7, 0 | 27, 5, 22, 0 |
| F2 below SD | 0 home-open | 0 home-open | 0 home-open | 0 home-open |
| F3 centre (abs(6i) <= sqrt 3P) | 1, 1, 0, 0 | 5, 3, 2, 1 | 15, 4, 11, 1 | 45, 6, 39, 4 |
| F4 edges | 2, 0, 2, 1 | 2, 1, 1, 0 | 2, 1, 1, 0 | 2, 0, 2, 0 |
| F5 gaps of the bundles j = 0, 1 | 0 | 52, 14, 38, 7 | 616, 137, 479, 42 | 10,984, 2396, 8588, 531 |

Top-open shares at s = 17: F1 0.815, F3 0.867, F4 1.000 (2 columns), F5 0.782, against 0.783 overall.
Scorecard: "each of F1..F5 has a top-struck column at some s": holds for F1, F3, F4, F5; F2 has no home-open column at
any s (vacuous; see below). "Share within 0.15 of the overall at s = 17": holds for F1, F3, F5; F4 (2 columns, 1.000)
FALSE AS STATED. No family is the lead.

Two exact facts met on the way (PROVED):
- F2 is closed by row 5 at every s: d is prime to 5, so d^2 = 1 or 4 mod 5, and the members of the column below an SD
  column are -d^2 - 4 (= 0 mod 5 when d^2 = 1) and -d^2 - 6 (= 0 mod 5 when d^2 = 4). A second closed family for every
  s, beside SD, placed by the home row 5.
- F1 is never struck by the rows 5 and 7: its members 7 - d^2 and 5 - d^2 are 2 - d^2 in {1, 3} and -d^2 != 0 mod 5,
  and -d^2 != 0 and 5 - d^2 in {4, 3, 1} mod 7. In general the column m above an SD column has members 6m + 1 - d^2,
  6m - 1 - d^2, struck by a home row p exactly when 6m + 1 or 6m - 1 is d^2 mod p, which needs 6m +- 1 to be a
  square mod p.

## What item 2 shows

Inside the top part no window of u is skipped by every bundle: each bundle j < J1 sweeps the window once with images
spaced 4(j + d + 1) apart, each bundle j >= J1 puts at most one image (u_j = Q_j - y_j^2), and the union is spread flat
over u (0.77..0.80 per bin). The families named by their position (next to SD, the centre, the edges, the gaps of the
two smallest bundles) are top-struck in 13% to 22% of their columns at s = 17 (F3 6 of 45, F1 5 of 27, F5 2396 of
10,984; F4 0 of 2), around the rate of the whole period (21.7%). A family
top-open for every s is not obtained from TR, the skip rules and the mod-3 split by position; the exact families the
bundle picture does produce for every s are closed ones (SD by the top rows, F2 by row 5).

## Next

R.9.4 stays OPEN. In parabola coordinates: for every prime s >= 7, some home-open non-SD column has neither member on
a point of any parabola 0 <= j <= J_top; inside the top part, OPEN: a family named in (u, j, d) that is top-open for
every s. Next construction: the SD-offset columns, column m above an SD column (members 6m +- 1 - d^2), for which the
home rows are fixed by quadratic residues of 6m +- 1 (F1: m = 1 avoids 5 and 7 at every s). For each m, the home rows
the family provably avoids, and its top strikes through the gap law with the lower SD point (u = -d^2, parabola 0) as
the reference: the top row a' striking 6m +- 1 - d^2 satisfies a' | (d' - d)(d' + d) + 6m +- 1 with d' = 6P - a'.
