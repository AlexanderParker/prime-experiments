# Session 55, line S: the cut share

Date: 2026-11-28. One tooth only. No unstick round. Script: `work/S/session55.py`.
Words as in session 54 (shared strike; case (M, r); two teeth only for the twin machine).
Owner's check of session 54: 0 differences in the mathematics (lemma K by full enumeration on four cases; the
instance of Z recomputed with a cruder bound of d_m: above P (1 - d)^L by 30,199, 45,888, 40,068 at
ln q = 231, 340, 501 and at every value 240, 260, .., 480; the exhibits at 739, 457, 7,559, 8,017, 9,677,
10,289; rho = 0.925377 at y = 13,751; L* = 933,651). Convention: at the cell (3, 2) the class of the odd starts
has one odd column fewer; over both classes of the row 2 the least margin is 1,298,642.57 at L = W and
2,910.76 at L*. This session takes the class with fewer fixed columns at the row 2.

Notation as in session 54. A class = the starts s = c (mod P_y) of the machine q; the aligned classes are
the window after a multiple of P_y (X_y = Phi(L, y)) and the window -h..h about one (X_y = 2 Phi(h, y),
L = 2h + 1). rho = X_y / (L d_y). theta(y) = ln P_y. I(t) = 1 - t + t ln t.
K(a, b) = a ln(a/b) + (1 - a) ln((1 - a)/(1 - b)).

Statements with a cut share kappa (owner):
LEM(kappa): N(L) <= P (1 - kappa d)^L at every L. GF(kappa): E z^X <= (1 - kappa d (1 - z))^L for
0 <= z <= 1 at every L. NC(kappa): h(L) >= kappa d at every L. EXP(kappa): E z^X <= exp(-kappa L d (1 - z)).

## A. Owner's runs after session 54 (recorded as the owner's)

A1. The instance of Z against a cut share. At ln q = 340, L = 1,000,000,001: the bound of Z is above
    P (1 - kappa d)^L by 12,806 at kappa = 0.98, and below it by 3,734 at kappa = 0.97, by 36,813 at 0.95, by
    119,507 at 0.9.
A2. Closed form (argument). A class of share 1/P_y with mean count rho L d_q exceeds exp(-kappa L d (1 - z))
    at a tilt z <= 1 only when L d_q (kappa (1 - z) - rho ln(1/z)) > theta(y); ln(1/z) >= 1 - z, so never when
    rho >= kappa. Z exceeds P (1 - kappa d)^L only when rho is below kappa up to its two small terms. Least rho
    so far: 0.92538 (q = 49,999, L = W, y = 13,751) and 0.92647 (centred, y = 12,983, L = 1,000,000,001).
A3. The room at the lengths L >= q on the small machines, from the gap tables of 2..11, 2..13, 2..17, 2..19,
    2..23: ln[P (1 - d)^L / N(L)] is 2.54, 2.52, 2.85, 2.79, 3.43 at L = q and 3.56, 5.14, 7.47, 8.70, 9.77
    near the largest gap (L = 12, 21, 25, 32, 39); the least h/d on L >= q is 2.41, 1.30, 1.39, 1.46, 1.48 (at
    L = 12, 18, 18, 30, 30); the largest gap is 14, 22, 26, 34, 40 against L* = 34, 49, 67, 86, 108.
A4. The slack of the walk. N falls with L, so N(L) < 1 at one L <= W is enough. At q = 49,999, W / L* = 446,
    and a bound P (1 - kappa d)^W is below 1 for every kappa above ln P / (W d) = 0.00230.

Test cases for any argument (owner): ln q = 340 at L = 1,000,000,001 (LEM false, LEM(0.97) not exceeded by the
instance); the machine 739 at L = 8,736,007, z = 0.954702 (GF false); the cell (3, 2) at top 49,999.

## 1. Pre-registration (written before any run of this session)

The prime counts and Phi from one table: the least prime factor of every n <= 10^9 among the primes up to
31,623, counted on a grid of lengths; gated against the values of session 54 (Phi(W, 20,411) = 22,173,284;
2 Phi(5 * 10^8, 12,983) = 54,862,052; rho = 0.925377 at y = 13,751, L = W(49,999)). Large numbers in 60-digit
arithmetic where a margin is thin.

### Checks of A1 to A4

- A1. The bound of Z at the instance (y = 12,983, h = 5 * 10^8, m = 64 * 2h) against P (1 - kappa d)^L at
  kappa = 0.98, 0.97, 0.95, 0.9. The difference between kappa = 1 and kappa is
  L [ln(1 - kappa d_q) - ln(1 - d_q)], the same in any convention. Prediction: the owner's four numbers equal
  45,888 minus that difference (33,082, 49,622, 82,701, 165,395) within 2; with this session's bound of d_m
  (48,458 at kappa = 1): about +15,380, -1,170, -34,240, -117,000; LEM(0.97) not exceeded by the instance.
- A2. Proved in B1 with every hypothesis.
- A3. From the gap tables of session 54 (walk of the period). Prediction: 0 differences.
- A4. Prediction: W / L* = 446.25 and ln P / (W d) = 0.00230.

### The build

- B1. Closed forms. Theorem A against GF(kappa) and EXP(kappa): exceeded at some 0 <= z <= 1 exactly when
  rho < kappa and L K(rho d_q, kappa d_q) > theta(y), resp. L d_q kappa I(rho / kappa) > theta(y); both terms rise
  with d_q, so the machine q = y is the worst. Z against LEM(kappa): exceeded only when
  rho (1 + x/2) < kappa / (1 - kappa d_q) - theta(y) / (L d_q), x = (d_q / d_m) e^s. NC(kappa): the classes give
  lower bounds of N only; NC(kappa) at every length up to L gives LEM(kappa) at L. The next column of a class:
  fixed exactly when L + 1 (resp. h + 1) has no prime factor up to y, and struck at every start of the class
  otherwise.
- B2. Proposition R (from the step of rho; for L < r^2 the row r removes exactly its own column): for every
  prime y and every L with L1(y) <= L <= y^2 (L1(y) = theta(y) / (-ln(1 - d_y)), below which no class exceeds any of
  the statements at any kappa <= 1), rho > 7/8 on both windows. Prediction: provable from the bounds of pi and of
  the product of 1 - 1/p for y >= y0 with y0 between 300 and 3,000, and the primes below y0 by exact count;
  the least value on [L1, y^2] tends to e^gamma / 2 = 0.8905.
  The grid (lengths from 2 to 10^9, 2,500 geometric values; every prime y <= 10^6 and 400 primes from there
  to 10^9; both windows): prediction: the least rho over the classes with L >= L1(y) is about 0.924 at
  L near 10^9 on the one-sided window, y near 0.67 sqrt L (about 21,000). Largest kappa that no class of the
  grid exceeds: GF about 0.946, EXP about 0.947, LEM (through Z, ln q to 800) between 0.95 and 0.975, NC the
  same as LEM.
- B3. The audit list of session 54 with kappa = 7/8. Prediction: entries 1, 2, 3, 5 and the GF/EXP part of 6
  restored as statements no class exceeds; the convex order, OS, SB with a cut share false at every kappa < 1
  (at k = 0 on every machine); IND and the three-term statement unchanged (kappa does not enter); the chain at
  every length with a cut share (tilts 1 - kappa d_q / d_r, bound (1 - kappa d_q)^L) false at every kappa down to
  about 0.01 on the grid; DK(7/8) and NC at a tilt with 7/8 on the enumerated machines: 0 exceptions.
- B4. The row step with a cut share, written out; a bound E SH <= c(r, L, z) (1 - kappa d'(1 - z))^L in the first
  shared range from N_2 <= X/2 and GF(kappa) on M at the tilt z e^eps. Prediction: the product of kappa'/kappa
  over the rows of the first shared range at a fixed length is above 0.98 at z >= 1/2; the same argument for
  every row (m_c <= ceil(L/(2r))) gives kappa' <= 0 before the row 100 at L = W(49,999) at every tilt; at the
  walk's length no row of the machine is in the first shared range. Gate: the bound on E SH against the joint
  counts of session 53 (top rows 7..29): 0 exceptions.

### T1 (session 54, section 6, as written)

The gate on the chain at the lengths from q/100 to L*(q) (60 geometric values and L = q), tops 101, 1,009,
10,007, 100,003, 1,000,003, 10,000,019, every prime y below the top (the cell r = y; r = 3 for y = 2), both
windows. Prediction: no broken cell; over L >= q the least margin at L = q at the cell (3, 2), about 3, 9, 44,
270, 1,830, 13,300; at the rows where rho is least the margin per L d_q is at least 0.2.
Refuted by: a broken cell at a length L >= q.

### T2 (owner)

The classes of the grid of B2 against GF(7/8) on 0 <= z <= 1 (theorem A, machine q = y, the worst) and against
LEM(7/8) through Z (ln q from 20 to 800, m = 2, 8, 32, 128 times the length). Owner's prediction: no broken
cell; the nearest cell has rho above 7/8 by more than 0.04. Refuted by one broken cell.
Prediction here: no broken cell; least relevant rho about 0.924; the chain cells with a cut share 7/8 (a side
run) broken on the grid.

## 2. Results of the checks

The table: the least prime factor of every n <= 10^9 among the 3,401 primes up to 31,623, counted on 2,635
lengths. Gates: Phi(W, 20,411) = 22,173,284; 2 Phi(5 * 10^8, 12,983) = 54,862,052; rho(W(49,999), 13,751) =
0.925377: 0 differences.

- A1. 0 differences. The difference between kappa = 1 and kappa, L [ln(1 - kappa d_q) - ln(1 - d_q)] at
  ln q = 340, L = 1,000,000,001: 33,081.1, 49,621.3, 82,700.7, 165,394.6 at kappa = 0.98, 0.97, 0.95, 0.9 (to 0.7
  across the two bounds of d_q). From the owner's 45,888: +12,807, -3,733, -36,812, -119,506 (the owner's
  12,806, 3,734, 36,813, 119,507: the last digit, from rounding of 45,888). With this session's bound (48,460.1
  at kappa = 1): +15,379.1, -1,161.0, -34,240.3, -116,933.8. In both conventions LEM(0.97) is not exceeded by
  the instance and LEM(0.98) is.
- A2. Proved in B1.
- A3. 0 differences: ln[P (1 - d)^L / N(L)] = 2.544, 2.518, 2.855, 2.790, 3.426 at L = q and 3.564, 5.145,
  7.473, 8.699, 9.771 at L = 12, 21, 25, 32, 39; least h/d on L >= q 2.4062, 1.3034, 1.3848, 1.4618, 1.4761 at
  L = 12, 18, 18, 30, 30 (the owner's 1.39 for 2..17 is 1.3848, which rounds to 1.38); largest gaps 14, 22, 26, 34,
  40; L* = 34, 49, 67, 86, 108.
- A4. W / L* = 446.25; ln P / (W d) = 0.00230.

## 3. The build

### B1. Which classes exceed which statement. PROVED, closed forms

Setting: theorem A (session 54), a class of share 1/P_y of the machine q, X_y fixed columns, mean count
rho L d_q with rho = X_y / (L d_y); both aligned windows; and theorem Z.

(i) GF(kappa) and EXP(kappa), every kappa <= 1. The class gives E z^X >= (1/P_y) z^(rho L d_q). Maximising
over 0 < z <= 1:
- it exceeds EXP(kappa) at some z <= 1 exactly when rho < kappa and L d_q kappa I(rho / kappa) > theta(y)
  (tilt z = rho / kappa);
- it exceeds GF(kappa) at some z <= 1 exactly when rho < kappa and L K(rho d_q, kappa d_q) > theta(y)
  (tilt z = a (1 - b) / (b (1 - a)), a = rho d_q, b = kappa d_q).
When rho >= kappa neither is exceeded at any z <= 1: kappa (1 - z) - rho ln(1/z) <= (kappa - rho)(1 - z) <= 0
(ln(1/z) >= 1 - z), and 1 - b + b z >= z^b (weighted arithmetic and geometric means) gives
L ln(1 - kappa d_q (1 - z)) >= L kappa d_q ln z >= rho L d_q ln z.
Both exceeding terms rise with d_q at fixed rho (K(rho d, kappa d) is the supremum over t of
t rho d - ln(1 - kappa d + kappa d e^t), a supremum of convex functions of d that vanish at d = 0, so K / d does not
fall with d; likewise for d kappa I). rho does not depend on q. So among the machines q >= y the machine q = y is
the one most exceeded: the worst case of GF(kappa) "at every L on every machine" is a machine on its own
aligned windows.
(ii) The classes of theorem A give nothing at z = 0 (the bound (1/P_y) z^(...) is 0 there).
(iii) Z against LEM(kappa). With x = (d_q / d_m) e^s, ln(1 - x) <= -x - x^2/2 and C d_q / d_y = rho L d_q, the log
of the bound of Z is at most -theta(y) - rho L d_q (1 + x/2); and L ln(1 - kappa d_q) >= -L kappa d_q / (1 - kappa d_q).
So Z exceeds LEM(kappa) only when
rho (1 + x/2) < kappa / (1 - kappa d_q) - theta(y) / (L d_q), with x >= d_q.
In particular never when rho >= kappa_+ = kappa / ((1 - kappa d_q)(1 + d_q/2)), and d_q < d_(L-1) (q > m >= L - 1).
(iv) NC(kappa). The classes give lower bounds of N only. NC(kappa) at every length up to L gives
N(L) <= P (1 - kappa d)^L, so a class that exceeds LEM(kappa) at L refutes NC(kappa) at some length up to L, and
nothing at one named length. The next column of a class: on the window after a multiple of P_y it is L + 1,
on the centred window h + 1; it is a fixed column of the class exactly when it has no prime factor up to y, and
otherwise it is struck at every start of the class, so that every run of the class at L is a run at L + 1 and
the hazard on the class is 0. The cells that carry the instances are of the second kind: at the instance of Z
(h = 5 * 10^8) the next column 500,000,001 = 3 * 166,666,667; at the cell where the grid first exceeds GF
(h = 10^9) it is 1,000,000,001 = 7 * 11 * 13 * 19 * 52,579. So on these classes h(L) is 0 and they carry N to L + 1
unchanged; h(L) >= kappa d at that L then rests on the other starts.

### B2. The least rho. PROVED to L = y^2; MEASURED beyond; the limit PROVED

Proposition R (from the step of rho). For L < nextprime(y)^2 the row r strikes, at its home phase, the
columns r m with m <= L/r < r free of the rows below r, that is m = 1: the step removes exactly the column r, and
Phi(L, y) = 1 + pi(L) - pi(y). Let L1(y) = theta(y) / (-ln(1 - d_y)).
(a) No class with L < L1(y) exceeds GF(kappa), EXP(kappa) or LEM(kappa) for any kappa <= 1 and any q: each needs
L (-ln(1 - d_y)) > theta(y) (K(a, b) <= -ln(1 - b); d_q <= d_y; the bound of Z is at most 1 / P_y).
(b) For every prime y and every L with L1(y) <= L <= y^2 on the one-sided window, and every h with
L1(y) <= 2h + 1, h <= y^2 on the centred one, no class exceeds GF(7/8), EXP(7/8) or LEM(7/8) through Z, for every q.
Proof. For y >= 293: with pi(x) > (x / ln x)(1 + 1/(2 ln x)) (x >= 59), pi(y) < (y / ln y)(1 + 3/(2 ln y)), the
two bounds e^(-gamma)(1 -+ 1/(2 ln^2 y)) / ln y of d_y (y >= 285) and theta(y) > y (1 - 1/ln y),
rho >= g(L) = e^gamma [ (ln y / ln L)(1 + 1/(2 ln L)) / (1 + eps) - (y / L)(1 + 3/(2 ln y)) / (1 - eps) ],
eps = 1/(2 ln^2 y), on both windows (the centred one with the factor 2h/(2h + 1)). g rises and then falls in L
(L g'(L) changes sign once), so its least value on the range is at an end: at L = y^2 it is about
e^gamma / 2 (1 + 1/(4 ln y)), at the lower end above 1. Against the requirement of (iii) with
d_q < d_(L1 - 1): the least of g exceeds kappa_+ at every prime from 293 to 10,000 and at every y on a grid
from 10^4 to 10^30 (least excess 0.0161 at 10^30); for y >= 10^30 the two sides are at least 0.8904 and at most
0.8778. Values: y = 293: 0.90732 against 0.90209; 10^4: 0.90913 against 0.89182; 10^9: 0.90023 against 0.88288.
For the primes y < 293: every L of the range by exact count, both windows: 0 cells where a class exceeds
GF(7/8) or where the necessary condition of (iii) for LEM(7/8) holds (largest excess -0.190, at y = 2). QED.
(The classes of the range can have rho below 7/8 at small y, for instance the centred window of 21 columns at
y = 7 with its two columns +-1, rho = 0.4167; they are below L K = theta there.)
(c) The limit. rho(y^2, y) tends to e^gamma / 2 = 0.89054, and for every kappa > e^gamma / 2 the classes exceed
GF(kappa) and LEM(kappa). PROVED with explicit instances: the machine y alone, the window after a multiple of
P_y, L = y^2, with C <= 1 + pi(y^2) bounded by pi(x) < (x / ln x)(1 + 3/(2 ln x)), d_y from below and
theta(y) < 1.01624 y; for LEM, theorem Z with m = L and every prime q with lambda <= ln q <= lambda + 1 (the
margin is concave in d_q; the two ends checked):

| kappa | GF(kappa) exceeded at L = y^2, every prime y with | LEM(kappa) exceeded through Z, first at |
|---|---|---|
| 0.98 | ln y >= 11.01 (y about 10^4.8) | ln y = 17.70 |
| 0.95 | ln y >= 13.56 | ln y = 26.10 |
| 0.93 | ln y >= 18.01 | ln y = 38.90 |
| 0.92 | ln y >= 23.40 | ln y = 52.10 |
| 0.91 | ln y >= 34.99 | ln y = 79.70 |
| 0.90 | ln y >= 71.25 (y about 10^30.9) | ln y = 173.50 |
| 0.895 | ln y >= 150.31 (y about 10^65.3) | ln y = 430.70 (y about 10^187) |

  (GF: positive at every 0.01 of ln y from the threshold to ln y = 4,000.) So LEM(kappa), GF(kappa), EXP(kappa)
  and NC(kappa) are FALSE AS STATED for every q at every kappa >= 0.895, and by (c) at every kappa above
  e^gamma / 2 (the threshold of ln y grows as kappa comes down to e^gamma / 2).
Prior art: Buchstab (1937) and de Bruijn (1950): Phi(x, y) ~ x omega(u) / ln y, u = ln x / ln y; omega has its least
value 1/2 at u = 2 and tends to e^(-gamma); so rho tends to e^gamma omega(u), least e^gamma / 2.
The grid (2,635 lengths to 10^9, the centred window to 2 * 10^9 + 1; every prime y <= 10^6 and 400 primes from
there to 10^9; both windows; GF and EXP on the machine q = y, the worst):
- least rho over the classes with L >= L1(y) and y >= 293: 0.923669 at the centred window of 2,000,000,001
  columns, y = 21,391 (h / y^2 = 2.19, u = ln h / ln y = 2.08);
- the largest kappa that no class of the grid exceeds: GF 0.94157 (first at the centred window,
  y = 19,891, L = 2,000,000,001, rho = 0.92403); EXP 0.94206 (y = 19,867); LEM through Z (ln q 20..800 by 10,
  m = 2, 8, 32, 128 times L - 1) 0.95388 (y = 19,289, rho = 0.92440); NC: the same as LEM, the classes decide
  nothing more.

### B3. The audit of session 54 with the cut share

| entry of session 54 | with kappa = 7/8 |
|---|---|
| 1. the lemma at every L | LEM(7/8): no class exceeds it (PROVED to L = y^2, R; MEASURED on the grid, 0 cells); FALSE AS STATED at every kappa >= 0.895 (B2 (c)) |
| 2. NC at every L | NC(7/8): not exceeded by the classes as for 1 (the classes decide NC only through LEM); FALSE AS STATED at kappa >= 0.895 |
| 3. GF at L <= W | GF(7/8): no class exceeds it (R; grid: 0 cells; largest kappa of the grid 0.94157) |
| 4. convex order, TS, OS | the convex order compares laws with the same mean, so a cut share is not a convex order (false at every kappa < 1 by the means); OS and SB with a cut share are false at k = 0 on every machine (T_0 = L d (kappa - 1 + kappa d) < 0, U_0 = L d (kappa - 1) < 0); TS with a cut share, (1 - kappa d (1 - z)) G' >= L kappa d G on [0, 1], gives GF(kappa) and is not decided by the classes |
| 5. SB, exponential form | EXP(7/8): no class exceeds it (grid largest 0.94206) |
| 6. first shared range, L = 4q | GF(7/8), EXP(7/8): no class exceeds; OS false at k = 0 |
| 7. IND for every case and tilt | unchanged: IND has no share; its refutation (GF(1) false on the machine 739) stands. With a cut share the row step is B4; the classes do not decide it |
| 8. the three-term statement | unchanged (it carries OS) |
| 9. DK, NC at a tilt | with 7/8 FALSE AS STATED on the enumerated machines: DK(7/8), D_k + (1/8) d P(X <= k) >= 0, fails at 2 cells of 2..11 (first (312, 62)), 12 of 2..13 (first (84, 12)), 1 of 2..17 (164, 24), 11 of 2..19, 7 of 2..23 (first (82, 6)); 0 on 2..5, 2..7. Least P(next open given X <= k) / d: 0.5847 (2..19 at (164, 20)), so DK(1/2) holds there. NC at a tilt with 7/8: 2..11, L = 400, z = 1/20 and 2..13, L = 224, z = 1/20; the largest share it holds with on z = j/20: 0.8611 (2..11), 0.8305 (2..13), 0.9766 (2..17, L = 168, z = 1/20: NC at a tilt with share 1 also fails there) |
| 10. the chain at every length | with a cut share (tilts 1 - kappa d_q / d_r, bound (1 - kappa d_q)^L): still broken; the cell depends on x = kappa d_q only, and on the grid a cell is broken from kappa = 0.0016 (centred, y = 7,057, L = 1,860,806,319); for any kappa > 0 the cells break at lengths large enough |

### B4. The row step with a cut share. PROVED where written; the build stops at the rows with 4r < L

The step. M a machine with the row 2, r a row outside it, d' = d (1 - 1/r), w = z + (1 - z)/r, so that
d (1 - w) = d' (1 - z). If GF(kappa) holds on M at the tilt w, C3 gives
E_(M+r) z^X = E_M w^X - E IS + E SH <= (1 - kappa d' (1 - z))^L + (E SH - E IS),
so GF(kappa') holds on M + r at z as soon as
E SH - E IS <= (1 - kappa' d' (1 - z))^L - (1 - kappa d' (1 - z))^L.
With a bound E SH <= E IS + c (1 - kappa d' (1 - z))^L this is
kappa' = [1 - (1 + c)^(1/L) (1 - kappa d' (1 - z))] / (d' (1 - z)).
The bound, first shared range of the top row (2r < L <= 4r; a phase holds at most two openings, 2r apart, and
an opening is in at most one such pair, N_2 <= X/2). For 0 < z < 1 and eps > 0 with z e^eps <= 1:
E SH = (1/r)(1 - z)^2 E[N_2 z^(X-2)] <= (1 - z)^2 / (2r) E[X z^(X-2)] <= (1 - z)^2 / (2 r z^2 e eps) E[(z e^eps)^X]
(x <= e^(eps x) / (e eps)), and GF(kappa) on M at the tilt z e^eps gives
c(r, L, z) = (1 - z)^2 / (2 r z^2 e eps) [ (1 - kappa d (1 - z e^eps)) / (1 - kappa d' (1 - z)) ]^L,
eps = min(1 / (L kappa d z), ln(1/z)). PROVED for every machine with GF(kappa) at the tilts z e^eps and w. The
induction stays inside the tilts [z, 1]. E IS >= 0 is dropped.
The same for every row (m_c <= mu_r = ceil(L / (2r)) with the row 2 in M, the pairs in one class at most
X (mu_r - 1)/2, and z^(X-2-i) <= z^(X-mu_r) for i <= mu_r - 2):
E SH <= (1 - z)^2 (mu_r - 1) z^(-(mu_r - 2)) / (2r) E[X z^(X-2)], PROVED, and c gains the factor
(mu_r - 1) z^(-(mu_r - 2)).
Gate: the chain of inequalities against the joint counts of session 53 (top rows 7..29, first shared range,
z = 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, GF(1) on M): 1,428 cells, 0 exceptions; E SH is at most 0.36 of the bound
(0.21 at r = 29).
The products of kappa'/kappa from kappa = 7/8.
- First shared range at one length, the rows L/4 < r < L/2: L = 1,000 (42 rows): 0.706, 0.950, 0.994, 0.9994 at
  z = 0.1, 0.5, 0.9, 0.99; L = 10^5 (2,371 rows): 0.804, 0.970, 0.996, 0.9997; L = 10^7 (165,441 rows): 0.848,
  0.979, 0.997, 0.9998. The loss per row is about kappa (1 - z)/(2 r z), summed over a band of rows of total
  1/r about ln 2 / ln L.
- Against A4. The first shared range ends at L = 4r; at L = W(49,999) it is the rows 104,160,416..208,320,833,
  none of the machine. A4 needs P (1 - kappa d (1 - z))^L < 1 at one L <= W, that is L kappa (1 - z) d > ln P
  (kappa (1 - z) above 0.00230 at L = W), so at the walk's length every row of the machine has 4r < L.
- The bound for every row, from GF(1) on 2..13 (proved at every L, session 53), the rows 17, 19, .. at
  L = W(49,999): kappa' <= 0 at the row 43 (z = 0.5), 61 (z = 0.9), 67 (z = 0.99, 0.999, 0.9999). With
  mu_r (1 - z) = L (1 - z)/(2r) large at every row of the machine (it is at least 1/(2 kappa d) when
  L kappa (1 - z) d >= ln P), the factor z^(-(mu_r - 2)) costs about ln(1/z) / (2 r d_r (1 - z)) >= 1/(2 r d_r) of the
  share per row, and the sum of 1/(2 r d_r) over the rows from 17 to 49,999 is about 48.
So the build stops at the first statement that is not proved: for a row with 4r < L, a bound
E SH <= E IS + c (1 - kappa d'(1 - z))^L whose loss ln(1 + c) / (L d' (1 - z)) summed over the rows stays below
ln(kappa_0 / 0.0023). The exact term: E_M[ sum over the phases c with m_c >= 3 of sum over i of
(m_c - 1 - i) z^(X - 2 - i) ], the shared strikes with i openings of the same class between them, which the bound
above weights by z^(-(mu_r - 2)); by A7 of session 53 m_c is the count of a window of M of length about L/r, so
the term is a moment of M at the tilt 1/z above 1.

## 4. Results of the tests

### T1: the gate on the chain at every length from q/100 to L*(q)

| top q | d_q | L* | cells | broken | least margin, L >= q (one-sided; centred) | at | least margin, L < q | least margin / (L d_q) at the row of least rho (one; centred) |
|---|---|---|---|---|---|---|---|---|
| 101 | 0.119126 | 697 | 2,600 | 0 | 2.62; 2.62 | (3, 2, 101) | 0.61 at (3, 2, 3) | 0.2047; 0.1993 |
| 1,009 | 0.080885 | 11,420 | 20,496 | 0 | 8.98; 8.98 | (3, 2, 1,009) | 0.68 at (3, 2, 9) | 0.1603; 0.1235 |
| 10,007 | 0.060879 | 157,700 | 149,938 | 0 | 44.79; 44.92 | (3, 2, 10,007) | 1.12 at (3, 2, 113) | 0.1444; 0.1001 |
| 100,003 | 0.048752 | 1,994,700 | 1,170,224 | 0 | 273.40; 273.51 | (3, 2, 100,003) | 3.42 at (3, 2, 1,000) | 0.2836; 0.2322 |
| 1,000,003 | 0.040638 | 24,067,747 | 9,576,756 | 0 | 1,850.79; 1,850.87 | (3, 2, 1,000,003) | 19.19 at (3, 2, 10,000) | 0.2336; 0.1977 |
| 10,000,019 | 0.034834 | 281,912,676 | 81,078,638 | 0 | 13,366.42; 13,366.49 | (3, 2, 10,000,019) | 134.35 at (3, 2, 100,000) | 0.1951; 0.1706 |

(cells: every prime y below the top, the cell r = y and r = 3 for y = 2 with the class of fewer columns, 61 or
62 lengths, both windows). Scorecard: "no broken cell": held. "Least margin on L >= q at L = q at (3, 2), about
3, 9, 44, 270, 1,830, 13,300": held (2.62, 8.98, 44.79, 273.40, 1,850.79, 13,366.42). "Margin per L d_q at the
rows of least rho at least 0.2": FALSE AS STATED (0.1001 at the top 10,007, centred).

### T2: the classes against GF(7/8) and LEM(7/8)

Broken cells at kappa = 7/8 on the grid of B2: GF 0, EXP 0, LEM through Z 0. The nearest cell in the share (the
cell that a statement with the least kappa reaches first): rho = 0.92403 (GF), 0.92440 (LEM), above 7/8 by 0.049.
Owner's prediction "no broken cell; the nearest cell has rho above 7/8 by more than 0.04": held. Below the grid
the margin closes: rho(y^2, y) tends to 0.8905, above 7/8 by 0.0155 in the limit, and Proposition R covers
L <= y^2 for every y. Side run: the chain with the cut share 7/8 is broken on the grid (B3, entry 10).

Scorecard of the rest.
- A1: held (+15,379; -1,161; -34,240; -116,934 against the predicted +15,380; -1,170; -34,240; -117,000; the
  owner's numbers to the last digit). A3, A4: held.
- B2: "y0 between 300 and 3,000": FALSE AS STATED (293). "Least rho about 0.924 on the one-sided window at L
  near 10^9, y near 21,000": the value and y held (0.923669, y = 21,391), the window FALSE AS STATED (the centred
  window with h = 10^9). Largest kappa "GF about 0.946, EXP about 0.947": 0.94157 and 0.94206 (0.004 below);
  "LEM between 0.95 and 0.975": held (0.95388).
- B3: "DK(7/8) and NC at a tilt with 7/8: 0 exceptions on the enumerated machines": FALSE AS STATED (above).
  "The chain with a cut share false down to about 0.01": held (0.0016).
- B4: "product above 0.98 at z >= 1/2": FALSE AS STATED (0.950, 0.970, 0.979 at z = 1/2). "kappa' <= 0 before the
  row 100 at every tilt": held (43 to 67). Gate: held.

## 5. Where line S stands

PROVED for every q (this session).
- B1: the closed forms: a class exceeds GF(kappa) exactly when rho < kappa and L K(rho d_q, kappa d_q) > theta(y),
  EXP(kappa) exactly when rho < kappa and L d_q kappa I(rho/kappa) > theta(y), the machine q = y the worst; Z exceeds
  LEM(kappa) only when rho (1 + x/2) < kappa/(1 - kappa d_q) - theta(y)/(L d_q); the classes decide NC(kappa) only
  through LEM(kappa); on the cells that carry the instances the next column is struck by a fixed row.
- B2, Proposition R: no class with L <= y^2 (centred: h <= y^2) exceeds GF(7/8), EXP(7/8) or LEM(7/8), every y,
  every q.
- B2 (c): for every kappa >= 0.895 (and every kappa above e^gamma / 2 with its own threshold) the classes exceed
  GF(kappa) and LEM(kappa): FALSE AS STATED there, explicit instances.
- B4: the row step with a cut share; the bound of E SH in the first shared range and its form for every row.
MEASURED.
- The grid to 10^9: no class exceeds GF(kappa) below 0.94157, EXP below 0.94206, LEM below 0.95388; least rho
  0.923669.
- T1: no broken chain cell at any length from q/100 to L*(q), tops 101 to 10,000,019.
FALSE AS STATED (new): DK(7/8) and NC at a tilt with 7/8 on 2..11, 2..13 (and DK(7/8) on 2..17 to 2..23); NC at a
tilt with share 1 on 2..17 (L = 168, z = 1/20); the chain with any cut share on the grid from 0.0016.
OPEN. Line S stands at LEM(7/8) (and GF(7/8)) for every q: the classes do not exceed them to L = y^2 (PROVED)
and on the grid (MEASURED), with room 0.0155 in rho in the limit. The build stops at B4: for a row with
4r < L, the exact term E_M[sum over c with m_c >= 3 of sum over i (m_c - 1 - i) z^(X-2-i)], a moment of the
class counts of M at a tilt above 1, which the proved bound weights by z^(-(mu_r - 2)) and which exhausts any
share by the row 67 at L = W(49,999).

## 6. Next test (not run): the multi-strike term at a tilt

Objects. One tooth, M = 2..r-, the row r on top, r = 5..29 (joint class counts by a walk of the period of M,
machines to 2..23), L from 4r + 1 to 6r + 40 and L = 10r, z = j/20, j = 1..19.
S(r, L, z) = E_M[sum over c of sum over i = 0..m_c - 2 of (m_c - 1 - i) z^(X-2-i)] / E_M[X z^(X-2)] (the true
weight of the shared strikes per opening), against the proved factor (mu_r - 1) z^(-(mu_r - 2)) / 2 and
against the class-law form: (1/(2r)) times the mean of m_c (m_c - 1) z^(-(m_c - 2)) over the classes (A7 of
session 53: m_c is a window count of M of length about L/r).
Prediction: S is at most L/(2r) times a factor below 3 at every cell, so it grows at most linearly in L/r while
the proved factor grows like z^(-L/(2r)); the class-law form is above S at every cell.
Refuted by: a cell with S above (mu_r - 1) z^(-1) / 2.
Child, if it holds: the row step with c polynomial in L/r, from GF of M at the tilt 1/z on windows of length
L/r (tilts above 1, the node after this one), and its product over the rows against A4.
