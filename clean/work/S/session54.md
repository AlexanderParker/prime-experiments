# Session 54, line S: aligned windows, the gate, the chain, the step law by the count

Date: 2026-11-28. One tooth only (rows the primes up to q, the row p strikes n exactly when p | n). No unstick
round. Scripts: `work/S/session54.py`, `work/S/session54b.py`.
Words of this session: a shared strike = two openings of the window struck by one phase of a row; a case
(M, r) = a machine M with a row r added; two teeth = the twin machine only.
Owner's check of session 53: 0 differences (the table of section 4 in integers at r = 7..23, cells 94, 208,
282, 458, 558, 792, gate 0 differences, T'_k >= 0 at every cell, the same upper tails, least ratios and UB
values at the same cells; the windows at (7, 20, 4) and (23, 70, 6); the rows 5, 7 with no real root in z > 0
at the five lengths; B3 by direct count in one tooth, 1,742 cells, 0 differences).

Notation. Machine q: the rows 2, 3, 5, .., q; P_q = q#; d_q = the product of (1 - 1/p) over p <= q;
theta(y) = ln P_y. X = X_L = the openings among L consecutive columns; a_k = P(X = k); c_k = P a_k;
G_L(z) = E z^X; N(L) = c_0(L) = the starts from which L consecutive columns are all struck.
Phi(L, y) = the number of n in 1..L with no prime factor <= y. W(q) = (q^2 - 1)//6 - ((q + 1)//6 + 1) + 1.

## A. Owner's runs after session 53 (recorded as the owner's)

A1. Aligned windows. Machine q, a row y <= q. The starts s = 0 (mod P_y) are a share 1/P_y of the period. Over
    them the mean of X on the columns s + 1 .. s + L is Phi(L, y) d_q / d_y (Phi = 1 + pi(L) - pi(y) when
    L < nextprime(y)^2): the rows up to y leave fixed columns, each row above y strikes each of them at a share
    1/p of its phases. z^x is convex in x, so for every z > 0: E z^X >= (1 / P_y) z^(Phi d_q / d_y).
    Exhibits (50-digit arithmetic, prime counts by sieve).
    - q = 49,999, L = W(q) = 416,641,667, y = 20,411: pi(L) = 22,175,590, pi(y) = 2,307, Phi = 22,173,284;
      d_q = 0.0518724261229, d_y = 0.0565360489058, ln P_y = 20,251.4423; L d_q = 21,612,214.09; aligned mean
      20,344,223.88 (ratio 0.94133). At z = 0.94: ln[(1/P_y) z^mean] = -1,279,058.51; -L d (1 - z) =
      -1,296,732.85; L ln(1 - d + d z) = -1,298,754.98. Above the exponential form by 17,674.34 and above the
      binomial form by 19,696.47 in the logarithm.
    - q = 29,989, y = 11,987, L = 144,168,048 (W = 149,885,022): pi(L) = 8,134,376, pi(y) = 1,438; ratio
      0.94439; at z = 0.94 above by 448.67 and 1,219.50. The least q of the owner's grid; at q = 19,997 and
      24,989 this family does not reach (best margins -2,725 and -1,661).
    - q = 199,999, home window (y = q), L = 926,353,108 (W = 6,666,566,667): pi(L) = 47,287,296,
      pi(q) = 17,984; count 47,269,313 against L d_q = 42,602,932.70 (ratio 1.10953). At z = 1.11:
      ln[(1/P) z^count] = 4,733,507.26; L d (z - 1) = 4,686,322.60; L ln(1 - d + d z) = 4,674,508.62. Above by
      47,184.67 and 58,998.65. On the owner's grid the home window first exceeds at q = 139,999
      (L = 483,880,229, ratio 1.1141).
A2. What A1 does to the record. FALSE AS STATED, as laws for every q at every L <= W: GF at z other than 0,
    TS, OS, SB, the exponential form, the convex order (each gives the bound that the exhibits exceed). All of
    them have 0 exceptions on every machine enumerated (rows to 29). Standing: the identities and implications
    of B1 (session 53), the closures of B2, OS at every L <= 58 for every q, B3, C0, C2, C3. The lemma at z = 0
    is not touched: at z = 0 the bound of A1 is empty. For B4 of session 53: a proof that carries OS from each
    machine to the next at the same length uses OS at machine 49,999 at L = 416,641,667, which is false; so UB
    and the three-term statement are not laws for every machine and length. The least-count windows of
    session 53, section 6, stay on the tree as their own open node.
A3. The gate. A bound E z^X <= B(z)^L must satisfy (1 / P_y) z^(Phi d_q / d_y) <= B(z)^L at every y <= q. With
    rho = Phi / (L d_y), the exponential form breaks exactly when L d_q (1 - z - rho ln(1/z)) > ln P_y. Ratios
    on the owner's grid: 0.9385 to 0.9472 for y near the square root of L; 1.107 to 1.142 at home. At a tilt z
    an aligned family breaks the bound only if rho < (1 - z) / ln(1/z): 0.95 at z = 0.9, 0.72 at z = 1/2, 0.39
    at z = 1/10. To compare: the band law of the card research__proof__anchor_window (D07.b.5).
A4. The chain (argument, from C3). Top row q, a length L, z_r = 1 - d_q / d_r for the rows r <= q (z_q = 0).
    Adding the row r+ to the machine of the rows up to r at z = z_(r+) gives w = z_r. So IND at the cells
    (rows up to r, r+; z_(r+), L), r+ = 3, 5, .., q, with GF on the row 2 alone, gives N(L) <= P (1 - d)^L on
    the machine q. The walk needs it at one length: the least L with P (1 - d)^L < 1 (about 933,654 at
    q = 49,999, against W = 416,641,667).
A5. The step law in one tooth. By the merge law of the card docs__proofs__05-adding-a-gear, read in one tooth:
    when no gap of M is a multiple of r, the gaps of M + r are each gap of M r - 2 times and each sum of two
    neighbouring gaps once. Checked: cases (2..7, 11), (2..13, 17), (2..17, 19): 0 differences; the tables of
    2..23 and 2..29 from 2..19 and 2..23 equal the direct ones (tops (38, 2), (40, 12) and (44, 12), (46, 2)).
    Machine 2..31 from the neighbouring gaps of 2..29: period 200,560,490,130, gaps 30,656,102,400, top of the
    table (46, 1,794), (48, 1,296), (50, 504), (52, 20), (54, 84), (56, 12), (58, 2); h(L) >= d at every L;
    N(L+1) / ((1 - d) N(L)) is largest at L = 2: 0.9589, 0.9643, 0.9682, 0.9710, 0.9733 at q = 17, 19, 23, 29,
    31.
A6. The step law graded by the count. D_k(L) = P(X_L <= k, column L+1 open) - d P(X_L <= k); D_0 >= 0 is NC;
    D_L = 0; P(X_L = k, next open) = P(X_L <= k) - P(X_(L+1) <= k). Easy row r (no phase on two open columns
    among the L + 1), theta = 1/r:
    D'_k = (1 - (k+2) theta) D_k + (k+1) theta D_(k+1) + d theta^2 (k+1) a_(k+1).
    Checked in exact fractions at the cases ([2,3,5], 23), ([2,3,5,7], 29), ([2,3], 13), ([2,3,5,7], 11), every
    L with L + 1 <= 2r: 3,244 cells, 0 differences; it fails one length past the range. So NC passes an easy
    row when D_0 >= 0 and D_1 >= 0. "D_k >= 0 at every k" (DK) is FALSE AS STATED: 2..7 at (L, k) = (30, 7),
    (62, 15), (90, 21) (whole period, 22,155 cells); 2..11 at 9 cells to L = 400, first (90, 20); 2..13 at 17
    cells to L = 300, first (84, 12); 2..17 at 13 cells to L = 200, first (84, 10); 2..19 at (82, 8), (83, 8),
    (84, 8), (108, 12), (109, 12) to L = 120. 0 exceptions: 2..3 and 2..5 (whole period), 2..23 at L <= 60
    (1,830 cells). NC at a tilt, G_(L+1)(z) <= (1 - d + d z) G_L(z), is FALSE AS STATED at 2..11, L = 228,
    z = 1/20 and at 2..13, L = 168, z = 1/20 (grid z = j/20, j = 0..40; 0 exceptions on 2..5 to L = 60 and 2..7
    whole period).

Test cases for any argument (owner): q = 49,999 at L = 416,641,667, z = 0.94 (GF, TS, OS, SB fail; the lemma
is open); machine 2..7, L = 30, k = 7 (D_k < 0, NC holds); machine 2..11, L = 228, z = 1/20.

## 1. Pre-registration (written before any run of this session)

Counts in integers; comparisons in integers or exact fractions on the enumerated machines; the exhibits in
60-digit decimal arithmetic with prime counts from a sieve of 1..10^9 made here.

### Checks of A1 to A6

- A1. The three exhibits recomputed. Prediction: 0 differences in pi, Phi, d, ln P_y, the means and the six
  margins. The owner's family (y a prime, L = min(W, nextprime(y)^2 - 1), Phi from prime counts) at q = 19,997
  and 24,989, every prime y: best margins at z = 0.94 near -2,725 and -1,661 (at least as large: every y).
  The one-sided home window, every prime q to 199,999, L on a grid of 4,000 lengths: the least q above the
  exponential form lies in 100,000..139,999.
- A1, two families added here (hand estimates before the run).
  (a) Every y <= q at L = W(q) with Phi(L, y) from a sieve of 1..L. Below the square root of L the count gains
  the products of two primes above y and loses nothing, but L d_y grows faster at first: to first order
  rho(y) / rho(sqrt L) = 1 - 2 e / ln L + 4 e^2 / ln L at y = (1 - e) sqrt L, least near e = 1/4. Hand value at
  q = 49,999: rho about 0.926 near y = 15,300 (0.9413 at y = 20,411), margin over the exponential form about
  45,000 (17,674 at y = 20,411). Prediction: the least q at which an aligned family breaks the exponential
  form at L = W(q) lies between 9,000 and 16,000.
  (b) The centred home window: starts s = -(h + 1) (mod P), L = 2h + 1, count 2 (1 + pi(h) - pi(q)) for
  q <= h < nextprime(q)^2. Hand value at q = 49,999, L near 10^8: rho about 1.157, L d I(rho) about 59,000
  against theta(q) about 49,800, I(rho) = 1 - rho + rho ln rho. Prediction: it breaks the exponential form at
  q = 49,999, and the least such q lies between 28,000 and 38,000.
  Refuted by: a least q outside its bracket; no break at q = 49,999 for (b).
  (c) Written after the runs of (a) and (b) and before its own run: the machine y on its own home window
  1..L at any length (no bound by W). Hand value: at y = 2,000, L = y^2.15 = 1.25 * 10^7, rho about 0.935,
  L d_y I(rho) about 2,030 against theta(y) about 1,950. Prediction: the least machine y on which the
  exponential form fails at some length lies between 1,500 and 2,700, at a length between y^2.05 and y^2.3.
  (d) Written after the run of (c) and before its own run: the centred window on both sides. A centred window
  of length 2h + 1 holds 2 Phi(h, y) fixed columns: the ratio rho of the one-sided window of length h at twice
  the length, so its margin is 2 (m + theta) - theta where m is the one-sided margin. Predictions. Low side:
  the least machine y broken at some length lies between 650 and 950 (hand: 1,321 * 2^(-1/1.31) = 778); the
  least q broken at L = W(q) lies between 8,000 and 9,677. High side near L = 2 y^2.9 (the count above the
  mean; rho(L, 1,009) = 1.00673 at L = 416,641,667 from run (a) gives 2 * 757 against theta = 985 at
  y = 1,009; hand value 710 against 680 at y = 701): the least machine y broken lies between 550 and 900.
  Scan: every length to h = 5 * 10^8.
  (e) Written after the run of (d) and before its own run, for the audit of B4 of session 53: the length
  L = 4q (the end of the first shared range of the top row), every y, both windows, q on the grid
  10^6, 2 * 10^6, 5 * 10^6, 10^7, 2 * 10^7, 5 * 10^7, 10^8. Hand value: one-sided, y near 0.6 sqrt(4q), rho
  about 0.93: L d_q I(rho) = 0.0063 q / ln q against theta(y) = 1.2 sqrt q, equal near q = 1.3 * 10^7.
  Prediction: the exponential form at L = 4q is first broken on this grid at q = 5 * 10^6 or 10^7 or
  2 * 10^7.
- A3. The band factor in one tooth: beta_r(L) = r [Phi(L, r-) - Phi(L, r)] / Phi(L, r-), the strikes of the row r
  on the openings of the rows below it in the home window 1..L over the fair share; with the live denominator
  of the card (columns from r^2 on). L = 4,999^2, bands of t = ln r / ln 4,999 as on the card. Prediction: with
  the live denominator the one-tooth values have the card's shape (1.00 below t = 0.55, a dip below 1 near
  t = 0.62, above 1 from t = 0.72, about 2 at t = 0.97); the numbers differ from the two-teeth ones of the
  card.
- A5. Gap tables and tables of two neighbouring gaps by walking the period of 2..7, 2..11, 2..13, 2..17, 2..19,
  2..23, 2..29; the merge law at the cases (2..7, 11), (2..13, 17), (2..17, 19), (2..19, 23), (2..23, 29) against
  the direct tables; 2..31 from 2..29. Prediction: 0 differences; the owner's tops and the five ratios.
- A6. The easy-row recursion in integers at the four cases (cells k = 0..L-1, every L with L + 1 <= 2r) and
  one length past; DK on the owner's machines and ranges; NC at a tilt on z = j/20, j = 0..40, in integers.
  Prediction: 0 differences in the lists.

### Checks of the build

- B2. The chain identity for the step law, tops q = 5..23, every row r <= q, every L up to the least length
  with P (1 - d)^L < 1, exact fractions: Delta_r(L) = (1 - d_q) g_r(L) - g_r(L + 1) with
  g_r(L) = E z_r^X on the machine r; Delta_r = (d_q / d_r)^2 sum over k of D_k z_r^k. By hand before the run:
  the row-by-row form "Delta_r >= Delta_(r-)" is false at r = 3, L = 7 for every top (it reads
  z_3^2 >= z_2^3, that is 3 <= 8 d_q). Prediction: the identity exact; no cell with Delta_r(L) < 0; no cell
  with g_r(L) > g_(r-)(L).
- B3. DK at each L <= 57 on the machine of the rows 2 and p <= L/2: prediction 0 exceptions. NC on the
  machines 2..2 to 2..23 at every L: prediction 0 exceptions.
- B4. The recursion of D through any row at any range against a direct count: prediction 0 differences.

### The test: the gate on the chain (owner's statement)

Top q = 49,999. Lengths L = W(q) = 416,641,667 and L* = the least L with P (1 - d)^L < 1. Cells (r, y): every
prime r from 3 to q and every prime y <= r; Phi(L, y) from a sieve of 1..L, row by row.
Margin of a cell = ln of the bound (1 - d_q)^L minus ln of the exhibit (1 / P_y) z_r^(Phi(L, y) d_r / d_y);
the cell is broken when the margin is below 0. Gap of a cell = rho(L, y) - (1 - z_r) / ln(1 / z_r).
Owner's prediction: no chain cell is broken; the nearest cell has rho above (1 - z) / ln(1/z) by more than
0.1. Refuted by: one broken cell.
Written here before the run.
- For fixed y the exhibit is largest at r = y (d ln(1 - a/d) rises with d = d_r / d_y at fixed a = d_q / d_y),
  so the least margin of the grid sits on the diagonal r = y and is
  theta(y) + Phi(L, y) ln(1 / z_y) + L ln(1 - d_q).
- Prediction with numbers: no cell is broken. The least margin is about 2,910 in the logarithm, at r = 3 with
  y = 2, at the shorter length L*; at L = W the least margin is about 1.30 million, at r = 3. The least gap is
  0.080 at r = 3 (z_3 = 0.8444, (1 - z)/ln(1/z) = 0.9200, rho = 1); it is 0.1008 at r = 5 and above 0.1 from
  there on. So the owner's first clause holds and the second fails at the row 3 alone.
- For the audit of B1 (same sieve): the chain from the tilt 0.94 at the top (tilts 1 - 0.06 d_q / d_r) at
  L = W: the lowest row r at which the binomial form on the machine r is still broken by an aligned family.
  Prediction: broken at every r from about 12,000 to 49,999 and at no r below 5,000.
- Added after the run of the gate and of (d), before its own run: the same gate with the centred window
  (2 Phi(h, y) fixed columns on L = 2h + 1). Prediction: no chain cell broken; the least margin again at r = 3
  at the shorter length, about 2,910 (rho = 1 at the small rows on either window).
- Added before its own run: the chain at lengths other than L*(q), any top. The cell (r = y, z_y, L) of the
  top q is broken by the home window of the machine y exactly when
  theta(y) + C ln(1 / (1 - d_q / d_y)) + L ln(1 - d_q) < 0, C the count of the window; with a = d_q / d_y and
  rho = C / (L d_y) this reads -rho ln(1 - a) / a < -ln(1 - d_q) / d_q - theta(y) / (L d_q). At the lengths
  L*(q) and W(q) the rows with rho below 1 have a large a and the cell holds; at a length near 2 y^2.1 with
  y far below q (a below about 0.146 at rho = 0.925) it fails. Hand value: tops with ln q from about 58 on
  (q near 2 * 10^25), y between 5,000 and 16,000, L up to 10^9. Run: centred windows, y on a grid from 1,500
  to 65,000, every h to 5 * 10^8, d_q = e^(-gamma) / ln q on a grid of ln q. Prediction: the least ln q with
  a broken chain cell at a length up to 10^9 lies between 45 and 75.
- Added before its own run: the aligned class at z = 0, that is the lemma itself. On the starts aligned with
  P_y the window keeps C fixed columns; all L columns are struck when the rows above y strike all C. The rows
  above m >= 2h strike at most one column of the window each, so they cover a set of v columns with
  probability at least (1 - (d_q / d_m) e^s)^v up to a tail (lemma K, section 3); the rows between y and m
  enter by the mean (convexity). So N(L) / P >= (1 / P_y) [(1 - (d_q / d_m) e^s)^(C d_m / d_y) - tail], and the
  lemma N(L) <= P (1 - d)^L fails where this exceeds (1 - d_q)^L. Hand value: ln q = 232, y = 12,983,
  h = 5 * 10^8, m = 20 h: the margin of the gate there is 120,908; the mean step costs about 73,000 and the
  tail step about 13,000 to 24,000: the bound stays above (1 - d_q)^L by about 24,000 to 35,000 in the
  logarithm. Prediction: the lemma at every L is FALSE AS STATED: the proved lower bound exceeds
  P (1 - d)^L at lengths up to 10^9 for tops with ln q in a range that contains 200..260; the least such
  ln q on the grid lies between 80 and 160. Refuted by: no top on the grid with a positive margin.
Child: if no chain cell is broken, the chain stands as the frame for the lemma and the node is IND at the
chain cells, row by row, with the exact term of C3; if a cell is broken, the chain is FALSE AS STATED at that
cell and the node is the same chain with the lengths cut to L*.

## 2. Results of the checks

- A1, the three exhibits: 0 differences. q = 49,999 (y = 20,411 is a row, the next row is 20,431):
  pi(L) = 22,175,590, pi(y) = 2,307, Phi = 22,173,284, d_q = 0.0518724261229, d_y = 0.0565360489058,
  ln P_y = 20,251.4423, L d_q = 21,612,214.09, mean 20,344,223.88, ratio 0.94133; -1,279,058.51, -1,296,732.85,
  -1,298,754.98; above by 17,674.34 and 19,696.47. q = 29,989: pi(L) = 8,134,376, pi(y) = 1,438, ratio 0.94439,
  above by 448.67 and 1,219.50. q = 199,999 at home: pi(L) = 47,287,296, pi(q) = 17,984, count 47,269,313,
  L d_q = 42,602,932.70, ratio 1.10953; 4,733,507.26, 4,686,322.60, 4,674,508.62; above by 47,184.67 and
  58,998.64 (the owner's 58,998.65: the last digit).
- The owner's family on every prime y near the square root of W: at z = 0.94 the best margins are -2,722.7 at
  q = 19,997 (y = 8,147) and -1,636.2 at q = 24,989 (y = 10,111) (the owner's -2,725 and -1,661 are on his grid);
  839.7 at q = 29,989 (y = 12,227, L = 149,793,120; 448.67 at the owner's y = 11,987); 17,797.8 at q = 49,999
  (y = 20,369).
- The one-sided home window, every prime q to 199,999, 4,000 lengths each: the least q above the exponential
  form is 132,169 (L = 426,064,397, ratio 1.1161); above the binomial form 119,633. At q = 139,999 the margin is
  4,231.4 at L = 479,746,804 (ratio 1.1146); at 199,999 it is 47,221.8 at L = 916,380,952.
- A1, the families added here. Each entry is the least q (or the least machine y) of its family at which the
  form is exceeded, over every prime of the scan (25 to 400 primes below it checked); the thin margins are
  confirmed in 60-digit arithmetic.

| family | the exponential form exp(-L d (1 - z)) exceeded | the binomial form (1 - d + d z)^L exceeded |
|---|---|---|
| owner: one-sided, y above sqrt L, L = W(q) | least q of the owner's grid 29,989 | the same |
| every y, one-sided, L = W(q) | q = 10,289 (y = 2,153, rho = 0.93789, +1.625) | q = 9,677 (y = 2,039, +0.217) |
| every y, centred, L = W(q) | q = 8,017 (y = 1,223, rho = 0.94115, +0.105) | q = 7,559 (y = 1,153, z = 0.937636, +2.282) |
| the machine q on its one-sided home window, count above the mean | q = 132,169 | q = 119,633 |
| the machine q on its centred home window, count above the mean, L <= W | q = 32,261 (L = 67,761,091, rho = 1.1350) | q = 28,513 (L = 56,609,043) |
| a machine y alone, one-sided home window, any length, count below | y = 1,447 (L = 19,591,377 = y^2.31, rho = 0.95735) | y = 1,321 (L = 16,389,185) |
| a machine y alone, centred, count below | y = 809 (L = 11,363,955, +4.340) | y = 739 (L = 8,736,007, z = 0.954702, +1.829) |
| a machine y alone, centred, count above | y = 467 (L = 360,821,559 = 2 y^3.09, rho = 1.005269, +1.868) | y = 457 (L = 343,842,867, count 31,424,618, z = 1.005551, +5.389) |
| the length L = 4q, centred, grid of q | at 9,999,991 (+555.1, y = 2,423), not at 4,999,999 | at 9,999,991 (+658.8) |

  At q = 49,999, L = W: the least rho over every y is 0.92538 at y = 13,751 (0.674 of the square root of L; 0.94133
  at the owner's y = 20,411); the best margin is 48,493.4 over the exponential form (y = 12,983, tilt
  z = rho = 0.925597) and 51,761.9 over the binomial form (y = 13,003), against 17,674 and 19,696 at y = 20,411.
  The centred home window of 49,999 is above the exponential form by 11,673.1 at L = 152,253,051.
  Scorecard of the added predictions. (a) "rho about 0.926 near y = 15,300, margin about 45,000": held (0.92538
  at 13,751; 48,493). "Least q between 9,000 and 16,000": held (10,289). (b) "breaks at q = 49,999; least q
  between 28,000 and 38,000": held (32,261). (c) "least machine between 1,500 and 2,700, at y^2.05 to y^2.3":
  FALSE AS STATED (1,447, at y^2.31). (d) "low side, least machine between 650 and 950": held (809; 739).
  "Least q at L = W between 8,000 and 9,677": held for the exponential form (8,017), FALSE AS STATED for the
  binomial form (7,559). "High side, least machine between 550 and 900": FALSE AS STATED (467; 457). (e) "first
  broken at 5 * 10^6, 10^7 or 2 * 10^7": held (10^7).
- A3. The band factor in one tooth, rows to 4,999, home window 1..5,003^2, bands of t = ln r / ln 5,003.

| t | rows | whole: sum of the strikes / sum of Phi(L, r-)/r | live denominator | the card (two teeth) |
|---|---|---|---|---|
| 0.30, 0.40 | 4, 6 | 1.0000 | 1.0000 | |
| 0.50 | 14 | 1.0006 | 1.0008 | 1.000 |
| 0.57 | 8 | 0.9815 | 0.9822 | |
| 0.62 | 16 | 0.9574 | 0.9589 | 0.957 |
| 0.68 | 23 | 1.0072 | 1.0114 | 1.000 |
| 0.72 | 31 | 1.0934 | 1.1023 | 1.12 |
| 0.77 | 46 | 1.2124 | 1.2363 | 1.25 |
| 0.82 | 67 | 1.3235 | 1.3889 | 1.40 |
| 0.87 | 92 | 1.3779 | 1.5528 | 1.55 |
| 0.92 | 136 | 1.2620 | 1.7172 | 1.72 |
| 0.97 | 200 | 0.7065 | 1.8731 | 1.87 |

  With the live denominator the one-tooth factor equals the card's two-teeth factor within 0.02 in every band
  (the prediction "the numbers differ" is FALSE AS STATED). The answer to the owner's question is in B1: the
  band factor is the step of rho from one row to the next; rho is the product of the steps.
- A5. 0 differences. Tables by walking the period: 2..23 tops (38, 2), (40, 12); 2..29 (period 6,469,693,230,
  1,021,870,080 gaps) tops (44, 12), (46, 2). The merge law at the cases (2..7, 11), (2..13, 17), (2..17, 19),
  (2..19, 23), (2..23, 29): no gap of M is a multiple of r, the merged table equals the direct one, 0 differences.
  2..31 from the neighbouring gaps of 2..29: period 200,560,490,130, gaps 30,656,102,400, top (46, 1,794),
  (48, 1,296), (50, 504), (52, 20), (54, 84), (56, 12), (58, 2). NC at every L on 2..3 to 2..31: 0 exceptions.
  N(L+1) / ((1 - d) N(L)) is largest at L = 2 on every machine: 0.7500, 0.8766, 0.9211, 0.9397, 0.9516, 0.9589,
  0.9643, 0.9682, 0.9710, 0.9733 at q = 3..31.
- A6. The easy-row recursion: 3,244 cells (1,035 + 1,653 + 325 + 231; k = 0..L-1), 0 differences; one length
  past the range 2, 3, 1, 3 cells differ. DK: 2..3 and 2..5 whole period 0; 2..7 whole period (22,155 cells):
  (30, 7), (62, 15), (90, 21); 2..11 to L = 400: 9 cells, (90, 20), (156, 34), (216, 47), (222, 49), (224, 44),
  (228, 44), (312, 62), (313, 62), (400, 80); 2..13 to L = 300: 17 cells, first (84, 12); 2..17 to L = 200: 13
  cells, first (84, 10); 2..19 to L = 120: (82, 8), (83, 8), (84, 8), (108, 12), (109, 12); 2..23 to L = 60: 0 of
  1,830. Added: 2..19 to L = 179: 21 cells; 2..23 to L = 179: 11 cells, (82, 6), (83, 6), (108, 10), (109, 10),
  (156, 17), (156, 32), (157, 17), (164, 18), (164, 19), (165, 18), (166, 18): the exception at L = 82 stays as
  rows are added, at a lower count each time (12, 10, 8, 6 on 2..13, 2..17, 2..19, 2..23 at L = 84 or 82).
  NC at a tilt on z = j/20: 2..5 (L <= 60) and 2..7 (whole period): 0 exceptions; 2..11 to L = 400: (228, 1/20),
  (400, 1/20); 2..13 to L = 300: (168, 1/20), (224, 1/20), (224, 2/20), (225, 1/20).

## 3. The build

### B1. Aligned classes. PROVED for every machine, every y <= q, every L

Theorem A. Machine q, y <= q, delta = d_q / d_y. A class is the set of the starts s = c (mod P_y) of the
period of q, for one c; its share is 1 / P_y. Let O_y(c) be the columns of the window that the rows up to y
leave open at a start of the class (the same columns at every start of the class) and X_y(c) their number.
(i) Over the class each column of O_y(c) is open on the machine q at the share delta of the starts, and no
other column of the window is ever open. The mean of X over the class is delta X_y(c).
(ii) For every z > 0: the mean of z^X over the class is at least z^(delta X_y(c)), and summed over the classes
G_q(z; L) >= G_y(z^delta; L) >= (1 / P_y) z^(delta X_y(c)) for every c.
(iii) The class c = 0 with the window s + 1 .. s + L has X_y = Phi(L, y) (the owner's A1). The class
c = -(h + 1) with L = 2h + 1 (the window -h .. h about a multiple of P_y) has X_y = 2 Phi(h, y).
Proof. The period of q is P_y times the product of the rows above y, and a start of the period is one phase of
each row, every tuple of phases once (the rows are different primes). Fix the phases of the rows up to y: they
strike the same columns of the window at every start of the class. A row p above y strikes the column s + n
at one of its p phases; the rows above y run through all their tuples of phases inside the class, so a column
of O_y(c) is missed by all of them at the share prod(1 - 1/p) = d_q / d_y. Sum over the columns for the mean.
x -> z^x is convex, so the mean of z^X is at least z to the mean of X. Sum over the classes with the weights
1 / P_y. For (iii): at s = 0 (mod P_y) the row p <= y strikes s + n exactly when p | n. QED.
Prior art: the residues of independent moduli (the Chinese remainder theorem); Jensen's inequality.

The gate in closed form. A class of share 1/P_y whose mean count is rho L d_q exceeds a bound at some tilt as
follows (maximise the exhibit over z):
- the exponential form, when L d_q I(rho) > theta(y), I(rho) = 1 - rho + rho ln rho, at the tilt z = rho;
- the binomial form, when L K(rho d_q, d_q) > theta(y), K(a, d) = a ln(a/d) + (1 - a) ln((1 - a)/(1 - d)), at the
  tilt z = a (1 - d) / (d (1 - a)).
K(rho d, d) >= d I(rho): the binomial form goes first. Both sides of rho = 1 count: a class with fewer openings
than the mean exceeds the bound at a tilt below 1, a class with more at a tilt above 1.

The step of rho is the band factor (A3). Phi(L, r) = Phi(L, r-) - Phi(L/r, r-): at its home phase the row r
strikes the fixed columns r m, m <= L/r with no prime factor below r. With
beta_r = r Phi(L/r, r-) / Phi(L, r-) = rho(L/r, r-) / rho(L, r-),
rho(L, r) = rho(L, r-) (1 - beta_r / r) / (1 - 1/r), and rho(L, y) is the product of these steps over the rows
up to y (checked: largest difference 5.6e-16 on the rows to 4,999). beta_r is the band factor of the card
(there with the columns from r^2 on in the denominator, and in two teeth): the strikes of the row r on the
openings of the rows below it in the home window, over the fair share. So the band law is the profile of rho:
rho stays 1 while beta = 1 (t below 0.55), rises to 1.005..1.007 through the dip band of beta (t = 0.57..0.65;
this is the class with the count above the mean, at lengths near y^3.1), falls while beta is above 1
(t = 0.68..0.95) to its least value (0.925 at L = 4 * 10^8, 0.932 at 2.5 * 10^7, 0.945 at 9 * 10^5), and rises
again to the home value (1.026 at y = q for L = W(49,999); 1.11 to 1.14 at the lengths of the home exhibits). Prior art: Buchstab's function, as on the card.

### B1, the aligned class at z = 0: the lemma. PROVED

A row p >= L strikes at most one column of a window of L columns (two columns of a class of p are p apart);
a row p <= L strikes at least one at every phase. For L >= q every row of the machine q is of the second kind.

Lemma K. U a set of rows, V a set of v columns, no row of U with a phase on two columns of V; the rows of U
at independent uniform phases; delta = the product of (1 - 1/p) over U; s > 0 with delta e^s < 1. Then
(1 - delta e^s)^v - P(S > s) <= P(every column of V is struck by U) <= (1 - delta)^v,
where S = the sum of -ln(1 - 1/p) over the rows of U that strike a column of V. If every row of U is above
m, then P(S > s) <= exp(-m s + (e - 1) v).
Proof. The right side is D of session 51. Left side: order the columns c_1 .. c_v; E_i = "c_i is struck";
F_i = which rows strike which of c_1 .. c_i; R_i = the rows that strike one of c_1 .. c_i; S_i = the sum of
-ln(1 - 1/p) over R_i; G_i = "S_i <= s". Given F_(i-1), a row outside R_(i-1) is at a uniform phase among the
p - (i - 1) phases off c_1 .. c_(i-1), one of which strikes c_i; a row of R_(i-1) does not strike c_i. So
P(c_i missed | F_(i-1)) = prod over p outside R_(i-1) of (1 - 1/(p - i + 1)) <= delta e^(S_(i-1)), at most
delta e^s on G_(i-1). With q_i = P(E_1 .. E_i and G_(i-1)): q_i >= (1 - delta e^s)(q_(i-1) - P(G_(i-2) minus
G_(i-1))), q_1 = 1 - delta, and the sets G_(i-2) minus G_(i-1) are disjoint with union inside "S_v > s". So
q_v >= (1 - delta e^s)^v - P(S_v > s). The tail: S_v is a sum of independent terms, -ln(1 - 1/p) at the share
v/p; for p > m, m (-ln(1 - 1/p)) <= m/(p - 1) <= 1 and e^t - 1 <= (e - 1) t on [0, 1], so
E e^(m S) <= exp((e - 1) v m sum over n > m of 1/(n (n - 1))) = exp((e - 1) v). QED.
Checked by full enumeration on three small cases (rows 7, 11, 13 on 3 columns: P = 6/1001 against
(1 - delta)^3 = 0.0221; the left side holds at every s).

Theorem F (the count of all-struck windows below the top rows). Machine q, a length L, a row m with
L - 1 <= m < q, delta_1 = d_q / d_m. Then for every s > 0 with delta_1 e^s < 1:
G_m(1 - delta_1 e^s; L) - exp(-m s + (e - 1) L) <= N_q(L) / P_q <= G_m(1 - delta_1; L).
Proof. Fix the phases of the rows up to m; the window keeps X_m open columns; the rows above m strike at most
one column of the window each; lemma K; take the mean over the rows up to m. The right side is C2 of
session 52 at z = 0. QED.
So below the top rows the lemma on the machine q at the length L is GF on the machine cut at L, at the one
tilt 1 - d_q / d_m, and A1 applies to it.

Theorem Z. Machine q, y < m < q, h with 2h <= m, L = 2h + 1, C = 2 Phi(h, y), delta_2 = d_m / d_y,
delta_1 = d_q / d_m, s > 0 with delta_1 e^s < 1. Then
N_q(L) / P_q >= (1 / P_y) [ (1 - delta_1 e^s)^(C delta_2) - exp(-m s + (e - 1) C) ].
Proof. The class of the starts with the window centred on a multiple of P_y: the C fixed columns must all be
struck by the rows above y. Given the rows from y to m, the set V of the fixed columns they all miss has mean
size C delta_2; the rows above m cover V with probability at least (1 - delta_1 e^s)^|V| - exp(-m s + (e - 1) C)
(lemma K, |V| <= C); x -> a^x is convex. QED.

The instance (60-digit arithmetic; Phi from the sieve). y = 12,983, theta(y) = 12,868.7281,
d_y = 0.059216206231; h = 500,000,000, L = 1,000,000,001, C = 54,862,052 (C / (L d_y) = 0.926470);
m = 64 * 2h = 64,000,000,000, d_m >= 0.0225465273; s = ((e - 1) C + 4,000,000) / m = 0.00153544, so the tail
is below e^(-4,000,000) against a main term near e^(-1,600,000). For a prime q with 339 <= ln q <= 341
(d_q between the two bounds of the product of 1 - 1/p): ln of the right side of Z, minus L ln(1 - d_q), is at
least 48,458. At the two ends ln q = 231 and ln q = 501 it is 34,057 and 41,792, and it is concave in d_q. So:
for every prime q with 231 <= ln q <= 501 (q from 10^100.3 to 10^217.6), N(L) >= e^34,057 P (1 - d)^L at
L = 1,000,000,001.
"N(L) <= P (1 - d)^L at every L, for every q" is FALSE AS STATED, with this instance; the same instance
refutes "h(L) >= d at every L, for every q" (NC at every length up to L gives the lemma at L), at a length
below 10^9 that the instance does not name. On the grid (y to 29,989, h to 5 * 10^8, m = 2^j * 2h) the proved
bound is above (1 - d_q)^L from ln q = 184 to the end of the grid at ln q = 800 (step 4); the largest margin
is 48,460 at ln q = 340.
Prior art for the two bounds of the product of 1 - 1/p at q and m: Rosser and Schoenfeld 1962 (checked here
against the exact product at 10^6, 10^8, 10^9).
Where the instance sits: L is far below q (L < q^0.09), and theorem Z works through the rows above L. At the
length the walk uses, L*(q) or W(q), L is above q, every row strikes a column of every window, and the gate
of section 4 holds.

### B1, the audit: what the aligned classes make false as a law for every q, and what stands

One-tooth entries of sessions 51 to 53, in their order.

FALSE AS STATED as laws for every q (each with its instance; on every machine enumerated, rows to 29 or 31,
each has 0 exceptions on the ranges of sessions 52 and 53).
1. The lemma N(L) <= P (1 - d)^L at every L (session 51, the count form): every prime q with
   231 <= ln q <= 501 at L = 1,000,000,001 (Z).
2. NC, h(L) >= d at every L (session 51; B of session 51 at b = 1; A5 here): the same q, at some L <= 10^9.
3. GF at every z >= 0 at every L <= W(q) (session 52): q = 7,559, L = 9,521,819 (W = 9,521,820), z = 0.937636:
   the class centred on a multiple of P_1153 is above (1 - d + d z)^L by e^2.282. On one machine at every L:
   the machine 457 at L = 343,842,867, z = 1.005551 (e^5.389); the machine 739 at L = 8,736,007, z = 0.954702.
4. The convex order of X below the binomial (session 52), TS and OS (session 53): each gives GF; the
   instances of 3.
5. SB and the exponential form E z^X <= exp(-L d (1 - z)) (session 53): q = 8,017, L = 10,710,711,
   z = 0.941148 (e^0.105; e^1.625 at q = 10,289 and e^464.085 at q = 11,987 with the one-sided window); the
   machine 467 at L = 360,821,559, z = 1.005269.
6. OS, SB, GF in the first shared range of the top row (L <= 4q): q = 9,999,991, L = 39,999,963: the
   exponential form is exceeded by e^555.1 (class of y = 2,423).
7. IND for every case and every tilt (session 52, C3; measured with 0 exceptions on rows to 23): with GF on the
   row 2 it gives GF on every machine. From the machine 739 at z = 0.954702, L = 8,736,007: one of the cases
   (2..r-, r), r = 3..739, at the tilt 1 - 0.045298 d_739 / d_r, fails. From the machine 457 at z = 1.005551,
   L = 343,842,867: one of the cases r <= 457 fails at a tilt above 1. The instance is the chain of cases; which
   case fails is open.
8. The three-term statement of B4, session 53, at every row and range: it carries OS from each machine to the
   next at one length, so one of the cases r <= 739 fails at L = 8,736,007.
9. DK and NC at a tilt (A6): the owner's instances on 2..7 to 2..13; as laws for every q they also give GF.
10. The chain at every length (A4 read at every L <= L*): tops with ln q >= 63, section 4.

Standing, PROVED (statements at one count, identities, closures and bounded lengths).
- Session 51: D; E; the need identity; R1; the first lap by the second moment.
- Session 52: the kernel OnePrimeWalk; C0; M1 in one tooth with its closed form; the pairs a multiple of an
  outside row apart at most 1/r; Var X <= L d (1 - d); the closure C2; the identity C3; PAIR(1); GF at every
  L <= 46 for every q.
- Session 53: the identities (I1), (I2); OS gives SB; TS gives GF; SB gives the exponential form (the
  implications; their premises are false as laws by 4 and 5); OS through an easy row, an independent row and
  one period; OS at every L <= 58 for every q; OS at every L on the machines 2..2 to 2..13; the recursion of T
  through any row (B3).
Standing, MEASURED, with their ranges: OS, SB, GF, the convex order (rows to 23, L <= 180); IND on the grids
of sessions 52 and 53; UB in the first shared range, top rows 7..23 (its use as a step to OS for every q is
gone: OS at L = 4q fails at q = 9,999,991).
OPEN: the lemma at the lengths L >= q, where every row strikes a column of every window; the walk uses it at
L*(q) alone. The least-count windows of session 53 stay their own open node.

### B2. The chain, and the step law by the same cells. PROVED (the frame; the cells are the open part)

Top q, z_r = 1 - d_q / d_r for the rows r <= q (z_q = 0), g_r(L) = E z_r^X on the machine of the rows up to r.
Tilt map: z_r + (1 - z_r)/r = z_(r-), since (1 - z_r)(1 - 1/r) = d_q / d_(r-). So C3 at the case (rows below r, r)
at z = z_r reads g_r(L) = g_(r-)(L) - E IS + E SH, and the cell IND(r, z_r, L) is g_r(L) <= g_(r-)(L).
Base: g_2(L) <= (1 - d_q)^L, because on the row 2 alone X is L/2, or (L - 1)/2 and (L + 1)/2 at half the starts
each, sqrt z <= (1 + z)/2, and 1 - d_2 + d_2 z_2 = 1 - d_q.
Chain: N(L) / P = g_q(L) <= g_(q-)(L) <= .. <= g_2(L) <= (1 - d_q)^L if the cells hold at r = 3, 5, .., q.
The cells with r >= L/2 hold (C2: the row is easy at L). Each prefix of the chain claims
g_r(L) <= (1 - d_q)^L, that is GF on the machine r at the tilt z_r; this is what the gate tests.

The step law. Identity (I3), every machine and length:
(1 - d + d z) G_L(z) - G_(L+1)(z) = (1 - z)^2 sum over k >= 0 of D_k(L) z^k.
Proof: G_(L+1) = E z^(X + Y) = G_L - (1 - z) E[Y z^X], Y the next column open; so the left side is
(1 - z) sum b_k z^k with b_k = P(X = k, Y = 1) - d a_k = D_k - D_(k-1), and D_L = 0. QED.
So DK at (machine, L) gives NC at every tilt z >= 0 there; NC at a tilt at every length up to L gives GF at L
at that tilt.
With Delta_r(L) = (1 - d_q) g_r(L) - g_r(L + 1) (1 - d_r + d_r z_r = 1 - d_q at every row):
Delta_r(L) = (d_q / d_r)^2 sum over k of D_k^(r)(L) z_r^k; Delta_q(L) = [(1 - d) N(L) - N(L + 1)] / P;
Delta_2(L) = d_q^2 z_2^((L - 1)/2) for L odd and 0 for L even;
Delta_r(L) - Delta_(r-)(L) = (1 - d_q) D3_r(L) - D3_r(L + 1), D3_r(L) = g_r(L) - g_(r-)(L) = -E IS + E SH.
So (1 - d) N(L) - N(L + 1) = P [ Delta_2(L) + sum over r = 3..q of ((1 - d_q) D3_r(L) - D3_r(L + 1)) ]: NC on
the machine q at L from the cells of the chain at L and L + 1. The exact statement the row r needs:
Delta_(r-)(L) + (1 - d_q) D3_r(L) - D3_r(L + 1) >= 0, that is NC at the tilt z_r on the machine r: the defect of
the row at L + 1 is at least 1 - d_q times its defect at L, up to the room Delta_(r-)(L) left by the rows
below. An independent row gives equality, sum D'_k z^k = (1 - 1/r)^2 sum D_k w^k.
"Delta_r >= Delta_(r-) at every cell" is FALSE AS STATED: r = 3, L = 7, every top q >= 5
(Delta_3 = d_q^2 z_3^2, Delta_2 = d_q^2 z_2^3, and z_3^2 < z_2^3 exactly when d_q < 3/8).
Checked in exact fractions, tops q = 5..23, every row, every L <= L*(q) (L* = 11, 21, 34, 49, 67, 86, 108):
2,334 cells; the identities: 0 differences; Delta_r(L) < 0 at 0 cells; g_r(L) > g_(r-)(L) at 0 cells (IND
holds at every cell of these chains); Delta_r < Delta_(r-) at 1,635 cells; Delta_r = 0 at 300 cells (among
them the machine 2, 3 at the multiples of 6 and the top row beyond its longest gap); the least Delta_r / ((1 - d_q) g_r) above zero is 0.0158 at
(top 23, r = 7, L = 60).

### B3. The recursion of D. PROVED; NC at every L <= 57 for every q

Setting: M a machine, r a row outside it, theta = 1/r, d' = d (1 - theta); the window of L columns and the
next column; X, Y on M; the phase c of r strikes m_c openings of the window; c* is the phase on the next
column.
Easy row (no phase of r on two open columns among the L + 1). Then m_c is 0 or 1, and the phase c* strikes no
opening of the window when Y = 1. Given the window of M, the count on M + r is X - 1 at X phases and X at the
others, and the next column stays open at the r - 1 phases other than c*; among those, X strike an opening.
So P(X' <= k, Y' = 1) = (1 - theta) P(X <= k, Y = 1) + theta (k + 1) P(X = k + 1, Y = 1) and
P(X' <= k) = P(X <= k) + theta (k + 1) a_(k+1); with P(X = k + 1, Y = 1) = D_(k+1) - D_k + d a_(k+1):
D'_k = (1 - (k + 2) theta) D_k + (k + 1) theta D_(k+1) + d theta^2 (k + 1) a_(k+1).
In generating form: sum D'_k z^k = (1 - 2 theta) F + theta (1 - z) F' + d theta^2 G', F = sum D_k z^k.
DK passes an easy row. For k + 2 <= r every coefficient is at least 0. For k >= r - 1: the open columns
among the L + 1 lie in different classes, so X + Y <= r; then D_(r-1) = d a_r, D_k = 0 from k = r on,
a_(k+1) = a_r [k = r - 1], and the formula gives D'_(r-1) = d a_r (-1/r + 1/r) = 0 and D'_k = 0 beyond.
NC alone passes an easy row when D_0 >= 0 and D_1 >= 0.
Independent strikes in place of the row (each open column struck at the share theta, independently):
sum D'_k z^k = (1 - theta)^2 F(w), w = theta + (1 - theta) z: DK is kept, and NC at the tilt z follows from NC
at the tilt w.
One period further: the count at L + P is the count at L plus A and the next column is the same, so
D_k(L + P) = D_(k-A)(L), and D_k(P) = 0. DK on the lengths of one period gives DK at every length.
NC at every L <= 57 for every q. With the row 2 in the machine the openings are odd, so a row r >= 3 with
L + 1 <= 2r is easy at L. For each L <= 57 the machine B_L of the rows 2 and p <= L/2 (2..2 for L <= 5, 2..3
to L = 9, 2..5 to 13, 2..7 to 21, 2..11 to 25, 2..13 to 33, 2..17 to 37, 2..19 to 45, 2..23 to 57) has DK at L:
1,653 cells in integers, 0 below zero. Every row above L/2 is easy at L, so DK, and with it NC at every tilt
and NC, holds at L on every machine that contains B_L. The machines below B_L are 2..2 to 2..19, where NC
holds at every L by the gap tables (0 exceptions, and to 2..31). So N(L + 1) <= (1 - d) N(L) at every L <= 57
for every q.
The route ends at 57 for two reasons, both exact: the machine B_58 is 2..29 (a period of 6,469,693,230
columns for the counts by length), and DK is false on the machines that B_L would extend at L = 82:
(82, 8) on 2..19, (82, 6) on 2..23.

### B4. The first row that is not easy, for D. PROVED (the recursion); the build stops at its shared term

Any row, any range. For f(x) = [x <= k]: f(x - m) = f(x) + m [x = k + 1] + sum over i = 0..m-2 of
(m - 1 - i)([x - i = k + 2] - [x - i = k + 1]). With
Pi_c(j) = sum over i = 0..m_c - 2 of (m_c - 1 - i)[X - i = j] (the shared strikes of the phase c, placed at
the count X - i), V_j = E_M sum over c of Pi_c(j), VY_j = E_M[Y sum over c other than c* of Pi_c(j)], and
mu_j = E_M[Y m_(c*); X = j] (the openings of the window in the class of the next column, when it is open):
D'_k = (1 - (k + 2) theta) D_k + (k + 1) theta D_(k+1) + d theta^2 (k + 1) a_(k+1)
       + theta { VY_(k+2) - VY_(k+1) - mu_(k+1) - d' (V_(k+2) - V_(k+1)) }.
Proof: P(X' <= k, Y' = 1) = (1/r) E_M[Y sum over c other than c* of [X - m_c <= k]], P(X' <= k) =
(1/r) E_M[sum over c of [X - m_c <= k]], the expansion of f, and the sums of m_c over the phases (X in all,
X - m_(c*) off c*). QED.
Checked by direct count in integers, any range: cases (2..5, 7) to L = 70, (2..5, 11) to 60, (2..3, 5) to 40,
(2..7, 11) to 50, ((3, 5), 7) to 40: 7,230 cells, the shared term not zero at 759, 0 differences.
First shared range (2r <= L, L + 1 <= 4r, the row 2 in M): a phase strikes at most two open columns, 2r apart.
V_j = nu_j = E[N_2; X = j], VY_j = E[Y N_2; X = j], mu_j = P(X = j, the column L + 1 - 2r open, Y = 1), and with
sigma_j = E[(Y - d') N_2; X = j]:
D'_k = (the easy right side) + theta { sigma_(k+2) - sigma_(k+1) - mu_(k+1) }.
At L = 2r exactly the shared term is -theta mu_(k+1) alone: the next column and the first column of the
window, both open, struck by one phase.
For NC (k = 0), at any range: the shared term of D_0 holds only windows whose openings all lie in one class
of r (V_2, VY_2) and windows with one opening in the class of the open next column (mu_1); in both, two
neighbouring openings of M are a multiple of r apart. So when no gap of M is a multiple of r (the condition
of the merge law of A5),
D'_0 = (1 - 2 theta) D_0 + theta D_1 + d theta^2 a_1 at every L:
for the step law the first row that is not easy is the first row r with a gap of M equal to a multiple of r,
and up to there the row needs D_1 >= -(r - 2) D_0 - (d/r) a_1 on the machine below. (The same line from the
merge law: N'(L) = (r - 2) N(L) + M_2(L), and M_2(L) = 2 N(L) + P a_1(L), the windows inside two neighbouring
gaps.) The longest gap of 2..r- is below 2r up to r = 67 and reaches it at r = 71 (152 against 142). In the
first shared range the term that then enters is theta { sigma_2 - mu_1 }, with P mu_1 the number of gaps of
M equal to 2r that follow a gap longer than L - 2r.
Where the build stops. NC on M + r needs D_1 on M, D_1 needs D_2, and so on: the statement carried is DK on
the machine below, which is false (2..7 at (30, 7); 2..23 at (82, 6)). What the recursion needs at a cell is
the sign of the whole right side. The exact terms: mu_(k+1) (the windows with k + 1 openings whose next column
is open and shares a strike with an opening of the window) and sigma_(k+1), sigma_(k+2) (the shared strikes
inside the window, weighted by the next column against its share), against D_k, D_(k+1) and a_(k+1) of M.
The owner's test case in full, case (2..7, 11), L = 30, k = 7 (first shared range): D_7 = -2.449e-3 on 2..7;
(1 - 9/11) D_7 = -4.45e-4; (8/11) D_8 = 0; d theta^2 8 a_8 = +1.727e-3; the shared term is -1.158e-3
(mu_8 = 1/210, VY_8 = 1/42, V_8 = 8/105, the terms at 9 are 0); D'_7 = +1.24e-4 on 2..11. The cell is carried
by the term in a_8 against a negative D_7 and a negative shared term of nearly its size.

## 4. Results of the test: the gate on the chain

Top q = 49,999: d_q = 0.0518724261229, theta(q) = 49,732.0184, L* = 933,651 (the owner's "about 933,654"),
W = 416,641,667. Cells: every prime r from 3 to 49,993 with every prime y <= r: 13,171,277 at each length.

| | L = W = 416,641,667 | L = L* = 933,651 |
|---|---|---|
| broken cells | 0 | 0 |
| least margin (ln bound - ln exhibit) | 1,298,642.69 at (r, y) = (3, 2) | 2,910.87 at (3, 2) (2,910.8722 in 60 digits) |
| columns y whose least margin is off r = y | 0 | 0 |
| least gap rho - (1 - z)/ln(1/z) | 0.08000 at r = 3 | 0.08000 at r = 3 |
| rows with least gap below 0.1 | the row 3 | the row 3 |
| least rho over y | 0.92538 at y = 13,751 | 0.94482 at y = 619 |
| centred windows: broken; least margin | 0; 1,298,642.69 at (3, 2) | 0; 2,910.87 at (3, 2) |

Along the rows (z_r; (1 - z)/ln(1/z); least margin at W; at L*): r = 3: 0.84438; 0.92000; 1,298,643; 2,911.
r = 5: 0.80548; 0.89924; 1,841,067; 4,126. r = 7: 0.77306; 0.88167; 2,319,989; 5,200. r = 101: 0.56456; 0.76165;
6,182,125; 13,856. r = 1,009: 0.35869; 0.62549; 12,343,964; 24,013. r = 10,007: 0.14794; 0.44588; 22,954,623;
53,486. r = 20,411: 0.08249; 0.36773; 32,207,356; 75,297. r = 40,009: 0.02052; 0.25203; 57,175,249; 132,424.
The margin is least at the small rows, where rho = 1 and the tilt is near 1, and grows down the chain; the
rows where rho dips have tilts far below the threshold.

The same gate at other lengths and tops (added runs, each written before its run).
- The chain from a tilt z at the top in place of 0 (the audit of IND), L = W: at z = 0.94 the binomial form on
  the machine r is exceeded by its own home window for the 2,134 machines r = 3,617..23,741 (largest excess
  53,044.8 at r = 12,583) and on every machine above them by the class of y = 12,583 (48,103.5 at the top); at
  z = 0.98 from r = 2,699; at z = 0.9 from r = 5,167; at z = 0.5 and 0.8 on none.
- The chain cell (r = y, z_y, L) at other lengths, the top entering through d_q = e^(-gamma)/ln q alone (centred
  windows, y from 1,499 to 64,997, every length to 10^9): no top with ln q <= 62 has a broken cell (least
  margin +339.8 at ln q = 62); every top of the grid from ln q = 63 to 400 has one: -1,838.6 at ln q = 63
  (y = 8,999, L = 407,305,689, rho = 0.92721, d_q/d_y = 0.1447), -6,483.7 at ln q = 64 (y = 12,983,
  L = 840,088,561), -120,908.3 at ln q = 232 (y = 12,983, L = 1,000,000,001), -75,666.6 at ln q = 400. These
  lengths are far below L*(q) (L < q^0.35).
- The proved lower bound of Z against (1 - d_q)^L (the lemma itself, section 3): above from ln q = 184 on this
  grid, 48,460 at ln q = 340.

Scorecard of the test.
- Owner: "no chain cell is broken": held at both lengths, on both windows. "The nearest cell has rho above
  (1 - z)/ln(1/z) by more than 0.1": FALSE AS STATED at the row 3 (0.0800; z_3 = 0.8444, threshold 0.9200,
  rho = 1); it holds from the row 5 on (0.1008). The gap at the small rows is d_q (1/d_r - 1)/2 to first order
  and goes to 0 with d_q; the margin is the gap times L d_q and grows.
- Written here: "least margin about 2,910 at (3, 2) at L*": held (2,910.87). "About 1.30 million at W": held.
  "The least margin of a column sits at r = y": held (0 off). "Least gap 0.080 at r = 3, 0.1008 at r = 5":
  held. The audit, "broken at every r from about 12,000 to 49,999 and at no r below 5,000": FALSE AS STATED
  (from r = 3,617 at z = 0.94, from 2,699 at z = 0.98).
- Centred gate: held. Other lengths, "least ln q between 45 and 75": held (63). The lemma at z = 0, "a range
  containing 200..260": held (184..800 on the grid; 231..501 in 60 digits); "least ln q between 80 and 160":
  FALSE AS STATED (184 on this grid).

## 5. Where line S stands

PROVED for every q (this session).
- Theorem A: on the starts aligned with P_y the mean count is delta times the count of the machine y;
  G_q(z; L) >= G_y(z^(d_q/d_y); L) >= (1/P_y) z^(X_y d_q/d_y) at every z > 0; the two closed forms of the gate.
- The step of rho is the band factor: rho(L, r) = rho(L, r-)(1 - beta_r/r)/(1 - 1/r).
- Lemma K, theorem F, theorem Z: below the top rows, N_q(L)/P_q lies between G_m(1 - (d_q/d_m) e^s; L) minus a
  tail and G_m(1 - d_q/d_m; L); the lower bound of N(L) from one aligned class.
- B2: the chain with its tilt map and base; the identity (I3); the chain identity of the step law with
  Delta_2 in closed form.
- B3: the recursion of D through an easy row, an independent row and one period; DK passes an easy row;
  NC at every L <= 57 for every q.
- B4: the recursion of D through any row at any range.
FALSE AS STATED (new this session; instances in section 3).
- The lemma N(L) <= P (1 - d)^L at every L, and NC at every L: every prime q with 231 <= ln q <= 501 at
  L = 1,000,000,001.
- GF, the convex order, TS, OS at every L <= W(q): q = 7,559. SB and the exponential form: q = 8,017. On one
  machine at every L: 457, 467, 739, 809. In the first shared range of the top row: q = 9,999,991.
- IND for every case and tilt; the three-term statement of session 53 at every range; the chain at every
  length; "Delta_r >= Delta_(r-)" (r = 3, L = 7).
MEASURED.
- The gate on the chain, top 49,999, L = W and L = L*, 13,171,277 cells each, both windows: 0 broken; least
  margin 2,910.87 at (r, y) = (3, 2) at L*.
- The chain on the tops 5..23, every L <= L*: 2,334 cells; IND holds at every cell; NC at the tilt z_r on the
  machine r holds at every cell.
- NC on 2..2 to 2..31 at every L: 0 exceptions (gap tables; 2..31 by the merge law).
OPEN. Line S stands at the lemma on the lengths L >= q, where every row strikes a column of every window:
FL(q, L): N(L) <= P (1 - d)^L for q <= L <= L*(q); the walk uses L = L*(q) alone. Frame: the chain at that
length, cells IND(r, z_r, L), r = 3..q; each prefix passes the gate at top 49,999. The exact term where the
build stops, for the chain: -E IS + E SH of C3 at the tilt z_r on a row that is not easy (r < L/2); for the
step law: mu_(k+1) and sigma_(k+1), sigma_(k+2) of B4 against D_k, D_(k+1), a_(k+1) of the machine below.
Test cases for any argument, added to the owner's three: an argument for the lemma that does not use
L >= q proves it at (ln q = 340, L = 1,000,000,001), where it is false; an argument for a chain cell that
does not use the length proves it at (ln q = 232, r = 12,983, L = 1,000,000,001), where the cell is broken.

## 6. Next test (not run): the gate on the lengths L >= q

Statement FG. For every top q, every length L with q <= L <= L*(q) and every row y <= q, on both windows:
theta(y) + C(L, y) ln(1 / z_y) + L ln(1 - d_q) >= 0 (no diagonal cell of the chain is broken at a length where
every row strikes).
Objects. Tops q = 101, 1,009, 10,007, 100,003, 1,000,003, 10,000,019 (L*(q) up to about 3 * 10^8, Phi by sieve);
lengths on a geometric grid of 60 values from q / 100 to L*(q); every prime y <= q; both windows. For each
top: the least margin over the lengths L >= q and its cell; the least margin over the lengths below q; the
least of -rho ln(1 - a)/a + theta(y)/(L d_q) + ln(1 - d_q)/d_q over the cells (a = d_q/d_y), which is the margin
per L d_q.
Prediction. No broken cell at any top and length of the grid, above q or below it (the breaks below q need
ln q >= 63). Over L >= q the least margin sits at L = q at the cell (r, y) = (3, 2) and is about
L d_q^2 (1 + 2.67 d_q) + ln 2: about 3, 9, 44, 270, 1,830, 13,300 at the six tops. At the rows where rho is
least (y near 0.65 sqrt L) the margin per L d_q is at least 0.2.
Refuted by: a broken cell at a length L >= q.
Child, if FG holds on the grid: prove FG for every q from a lower bound of Phi (the cell at the dip needs rho
above about 0.76 where a is 0.43 or more, and the dip is 0.89 in the limit); then lift A1 to the twin machine:
the ratio of the aligned class there, its step (the band law of the card), the least q at which the binomial
form fails at L = W(q), and the same gate at L = W(q).
