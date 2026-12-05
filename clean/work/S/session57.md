# Session 57, line S: the covering deficit (one tooth); the lift of the classes to the twin machine

Part 1 one tooth: rows the primes up to q, row p strikes n iff p | s + n. Part 2 two teeth: rows the primes
5..q, row p strikes n iff p | 6n - 1 or p | 6n + 1, d = prod (1 - 2/p), W(q) = (q^2 - q) // 6. Words as in
session 54. Script `session57.py`; large data in the scratch directory.

## 0. Owner's check of session 56

0 differences. Theorem A_R, the identity, theorem Z_B, theorem B and the conditional step of B6 read and hold as
written. Covering on 2..13 by the owner's enumeration of every phase tuple: 45 cells with a start left (65 with
the 20 empty ones), largest ratio 0.0869 at the band of the rows 2, 3, L = 13 (5 fixed columns), 0 above 1, first
empty length 13 to 21. Proved thresholds against the owner's leading terms: 33.0 against 32 (7/8 at L*), 90.5
against 85 (1/2 at L*). Not recomputed by the owner: the prime-sum bounds behind the instances of B2 to B4.

## A. Owner's runs (two teeth; recorded as the owner's, checked in section 3)

Class: the starts s = 0 modulo every row up to y; fixed columns of the window s+1..s+L: the n in 1..L with
6n - 1 and 6n + 1 free of the primes 5..y, C of them; the window -h..h about such a start has 2 C(h) + 1 (the
column 0 is never struck by the rows in phase); mean count C d_q / d_y, rho = C / (L d_y); the class is above
(1 - d + d z)^L at a tilt below 1 when rho < 1 and L K(rho d_q, d_q) > ln of the product of the rows up to y.

| machine | W | window | y | C | rho | tilt | L K - cost |
|---|---|---|---|---|---|---|---|
| 5..10,007 (d = 0.02936063, ln P = 9,903.41) | 16,688,340 | centred, 16,688,339 | 3,559 | 544,485 | 0.87740 | 0.87416 | +464.41 |
| 5..10,007 | | one-sided | | | | | not reached |
| 5..10,007 | | one-sided, L = W, every row in phase | q | 440,616 | 0.8993 | | |
| 5..15,013 | 37,562,526 | one-sided | 7,853 | 1,009,078 | 0.86727 | | +1,852.84 |
| 5..15,013 | | centred, 37,562,525 | 6,053 | 1,069,701 | 0.86712 | | +3,661.14 |
| 5..20,011 | 66,736,685 | one-sided | 10,883 | 1,660,702 | 0.86279 | | +6,414.49 |
| 5..20,011 | | centred | 8,171 | 1,770,541 | 0.86380 | | +8,875.59 |

Least rho of these runs: 0.85829 (y = 13,267). 5..7,001 and below: this family does not reach.

## 1. Pre-registration

Part 1 (section 6 of session 56 as written, with the owner's addition):
- DEF. Every band class (y1, y2] with a free row on 2..13, 2..17, 2..19, 2..23; L from q to the first L with no
  start of the class left. The covering of the fixed columns c_1 < c_2 < .. in order:
  P(all struck) = prod (1 - mu_i), mu_i = P(c_i missed | c_1 .. c_(i-1) struck). The deficit
  D = sum over i of ln((1 - mu_i)/(1 - delta)), against the need
  need = C ln(1 - delta) - L ln(1 - d) - cost (the class obeys the lemma at L iff D <= -need). D is split
  exactly by a chain of four conditional misses from delta to the true one: the raised shares (a row with no
  strike so far and the class of c_i new strikes c_i at 1/(p - k_p) in place of 1/p); the rows used up (a row
  that struck an earlier column in another class misses c_i); the same-class misses (a row with an earlier
  column in the class of c_i that did not strike it misses c_i: a part the three-part split of session 56 left
  out); the forced strikes (a row that struck an earlier column of the class of c_i strikes c_i).
- RUNS. On each machine, every run of struck columns longer than q; per gap size: the most aligned column of the
  run (the column with the largest product of rows dividing it), the rows in phase there, the fixed columns
  (the columns of the run no row in phase strikes), and whether the free rows strike them one each.

Part 2 (the build L1 to L5 as set by the owner).
- Lemma K2 (two teeth, stated before computing). U a set of rows, every row above m, V a set of v columns,
  no phase of a row of U on two columns of V (true when m >= 3L for a window of L columns: two columns of one
  phase of p are 0 or +-3^-1 mod p apart, at least (p - 1)/3); delta = prod over U of (1 - 2/p). Then
  (1 - delta e^s)^v - exp(-(m - 1) s / 2 + 2 (e - 1) v) <= P(every column of V struck).
- Theorem Z2: N_q(L) / P_q >= (1 / P_y) [(1 - delta_1 e^s)^(C delta_2) - exp(-(m - 1) s / 2 + 2 (e - 1) C)],
  delta_2 = d_m / d_y, delta_1 = d_q / d_m, 3L <= m < q.

Pre-registered test: L2 (theorem Z2 against the twin lemma N(L) <= P (1 - d)^L at lengths below q, C exact by
sieve to L = 10^9, the products by bounds above 10^9).
- Owner's prediction: exceeded through Z at a length below q for machines with ln q of a few hundred; at L = W(q)
  and z = 0 the classes decide nothing. Refuted by: a class above P (1 - d)^W at z = 0, or a bound showing Z
  cannot exceed below q.
- My prediction: with exact counts to 10^9 the instance exists, at ln q between 70 and 250 (the ratio
  delta_1 = d_q / d_m is (ln m / ln q)^2 in two teeth, so the tail penalty x falls faster than in one tooth), with
  rho near 0.86 at y near 3 * 10^4; the margin is small (below e^12).
Part 1 predictions:
- DEF: the deficit exceeds the need (D <= -need) at every cell with a start left; the rows used up carry most
  of the deficit (more than half of its size at every cell with L >= q + 4); the forced strikes move it up
  (positive part) and are largest at the bands with the most fixed columns in one class of a free row.
- RUNS: the longest runs on each machine are centred on a column with every row up to some y in phase and 2
  fixed columns struck one each (as the owner found on 2..13, 2..17; prediction for 2..19 and 2..23: the same at
  the gaps 34 and 40); at the gap sizes q + 2 .. q + 6 the share of runs with a free row on two or more fixed
  columns is above 1/2.
Part 2, the other steps: L1 reproduces the owner's counts with 0 differences; L3 (band classes in two teeth) gives
rho below the one-tooth value at the same band (both 6n - 1 and 6n + 1 must avoid the band): my prediction
rho at most 0.5 at the band (251, 1,000,003].

Children: if L2 gives an instance, the twin lemma at every L, the step law and NC are false as laws for every
q, and the node is the twin lemma at L = W(q) alone; if not, the node is the length below q where Z2 is
closest, with the exact term.

Test cases (owner): 5..10,007 centred at y = 3,559; the rows 5, 7 of session 53; one tooth, ln q = 340 at
L = 1,000,000,001.

Not this session: tilts above 1; tables by walking a period above the row 31.

## 2. Part 1, one tooth

### DEF. The covering deficit (section 6 of session 56)

For each band class, the fixed columns in order c_1 < c_2 < ..; mu_i = P(c_i missed | c_1 .. c_(i-1) struck), by
enumeration of every phase tuple of the free rows (in chunks; 2..23 up to 111,546,435 tuples a band). The
chain from the independent miss delta to the true mu_i, one history at a time:
- R, the raised shares: a row with no strike so far and the class of c_i new strikes c_i at 1/(p - k_p) in place
  of 1/p;
- U, the rows used up: a row that struck an earlier column (in another class) misses c_i;
- SF, the rows with an earlier column in the class of c_i: they strike c_i for certain if they struck that
  column (forced) and miss it for certain if not. The three-part split of session 56 named the forced strikes
  alone; the certain misses of the same rows are the other half of this part, and the two are taken together
  (taken one after the other the intermediate miss reaches 1 at some cells).
Each part is sum over i of ln((1 - mu_i^(j))/(1 - mu_i^(j-1))); D = R + U + SF = sum ln((1 - mu_i)/(1 - delta)).
The product of the (1 - mu_i) equals the exact covering at every cell (checked), and the mean of the last
conditional miss equals the counted misses at every column (checked).

| machine | cells with a start left | least slack (-need - D) | largest need | R | U | SF | cells (L >= q + 4) with U at least half |
|---|---|---|---|---|---|---|---|
| 2..13 | 45 | 3.745 | -1.099 | +17.07 | -57.22 | -114.51 | 0 of 16 |
| 2..17 | 72 | 4.046 | -1.141 | +30.54 | -99.29 | -216.89 | 4 of 28 |
| 2..19 | 158 | 3.684 | -1.128 | +75.04 | -201.26 | -652.96 | 6 of 83 |
| 2..23 | 252 | 4.724 | -1.161 | +129.37 | -365.77 | -1,239.37 | 12 of 151 |

(the part columns are sums over the cells). The owner's 45 cells on 2..13 reproduced. Findings:
- Every band class obeys the lemma at every length from q to its first empty length, on every machine: the
  least slack is 3.68 (2..19, band (1, 2]).
- The need is negative at every cell (largest -1.161, band (1, 2] on 2..23): on these machines the independent
  covering of the fixed columns already obeys the lemma, and the deficit D is extra room (D / need from 3.3 to
  6.1 at most on the four machines).
- R is positive at every cell (the raised shares strike more), U and SF negative at every cell but 12 of 252
  (2..23) where SF is positive (bands with few fixed columns: (1, 5], (1, 7]). The shared-class part SF carries
  most of the deficit: 3.4 times U over 2..23; U carries at least half only at bands with few fixed columns
  ((1, 5], (1, 7] at 2..23).
- Band by band at the last length with a start left (2..23): (1, 2] at L = 38: D = -8.52 (R +0.79, U -2.55,
  SF -6.75); (3, 5] at L = 38: D = -8.73 (R +0.57, U -1.17, SF -8.13); (1, 7] at L = 28: D = -3.15 (R +0.23,
  U -4.17, SF +0.79).

### RUNS. The runs longer than q

Per gap size g (a run of g - 1 struck columns between two openings), over the period: the most aligned
column of the run (largest product of the rows dividing it, ties to the centre), the rows in phase there, the
fixed columns (the columns of the run no row in phase strikes), and whether every free row strikes at most one
of them.

| machine | gap | runs | rows in phase at the most aligned column (commonest) | fixed columns (runs) | free rows one each |
|---|---|---|---|---|---|
| 2..13 | 22 | 2 | up to 7 (2), at the centre | 2 (2) | 2 |
| 2..13 | 18 | 8 | 2,3,7 (4); 2,3,7,13 (2); 2,3,13 (2) | 3 (2), 4 (6) | 0 |
| 2..13 | 16 | 12 | 3,5 (4); 2,11 (4); 2,3,7 (4) | 3, 6, 8 | 4 |
| 2..17 | 26 | 2 | up to 11 (2), at the centre | 2 (2) | 2 |
| 2..17 | 24 | 20 | up to 7 (6); 2,3,5,11 (4) | 3 to 6 | 6 |
| 2..17 | 22 | 78 | up to 7 (56) | 2 (60), 4 to 20 (18) | 60 |
| 2..17 | 20 | 24 | 2,5,11 (6); 2,3,13 (4) | 3 to 6 | 4 |
| 2..17 | 18 (= q + 1) | 376 | 2,3,7 (54); 2,3,7,13 (44) | 1 to 16 | 96 (280 with a free row on two or more) |
| 2..19 | 34 | 2 | up to 13 (2), at the centre | 2 (2) | 2 |
| 2..19 | 30 | 20 | up to 11 (8) | 3 to 7 | 8 |
| 2..19 | 28 | 72 | up to 7 (22) | 3 to 12 | 30 |
| 2..19 | 26 | 142 | up to 11 (78) | 2 (82) | 100 |
| 2..19 | 24 | 1,136 | up to 7 (258) | 3 to 22 | 310 |
| 2..19 | 22 | 2,622 | up to 7 (1,140) | 2 (1,348) | 1,488 |
| 2..23 | 40 | 12 | 2,3,7,13 (6); 2,5,11,17 (4); 2,3,17,23 (2) | 8, 10, 12 | 0 |
| 2..23 | 38 | 2 | up to 17 (2), at the centre | 2 (2) | 2 |
| 2..23 | 36 | 56 | up to 13 (8) | 3 to 15 | 8 |
| 2..23 | 34 | 198 | up to 13 (98) | 2 (102) | 150 |
| 2..23 | 32 | 72 | up to 11 (24) | 3 to 8 | 32 |
| 2..23 | 30 | 2,164 | up to 11 (468) | 3 to 28 | 724 |
| 2..23 | 28 | 5,664 | up to 7 (768) | 3 to 26 | 1,370 |
| 2..23 | 26 | 7,682 | up to 11 (2,428) | 2 (2,688) | 3,878 |

The owner's count on 2..17 reproduced: 280 of the 376 runs of gap 18 have a free row on two or more fixed
columns.
Mechanism of the aligned runs. A column c with every row up to y in phase (P_y | c), p' the least prime above y:
the columns c - p' + 1 .. c + p' - 1 other than c +- 1 all have a factor up to y (a number below p' in size with
no factor up to y is 1), so the fixed columns are c - 1 and c + 1; two free rows strike them one each, and the
run is the gap 2 p' with the openings at c +- p' (when no free row strikes them). These are the runs of gap
2 p' with 2 fixed columns: 22 = 2 * 11 (rows up to 7), 26 = 2 * 13 (up to 11), 34 = 2 * 17 (up to 13),
38 = 2 * 19 (up to 17). On 2..13, 2..17, 2..19 the longest runs are of this kind; on 2..23 the longest gap, 40
(12 runs), is not: its most aligned column has the rows 2, 3, 7, 13 or 2, 5, 11, 17 or 2, 3, 17, 23 in phase,
8 to 12 fixed columns, and a free row on two or more of them in all 12. The aligned run of 2..23 is the next
size down, 38.

## 3. Part 2, two teeth

### L1. Theorem A_R in two teeth. PROVED

Theorem A2_R. Machine q (rows 5..q), a set R of rows, the class s = 0 modulo every row of R (share 1/prod R).
Over the class a row p of R strikes the column n iff p | 6n - 1 or p | 6n + 1, for every start of the class; the
fixed columns are the n of the window with 6n - 1 and 6n + 1 free of the rows of R, C_R of them; the other rows
take independent uniform phases over the class and strike a fixed column with share 2/p each. So
E[X | class] = C_R delta_R, delta_R = prod over the rows outside R of (1 - 2/p), and
E z^X >= (1/prod R) z^(C_R delta_R). The gate: with rho = C_R delta_R / (L d_q) the class is above
(1 - kappa d + kappa d z)^L at some tilt in [0, 1] exactly when rho < kappa and L K(rho d_q, kappa d_q) > ln prod R
(at the tilt z = rho (1 - kappa d)/(kappa (1 - rho d))); above exp(-kappa L d (1 - z)) exactly when rho < kappa and
L d_q kappa I(rho/kappa) > ln prod R. The window -h..h: the column 0 is fixed for every R (6 * 0 +- 1 = +-1), and
C = 2 C(h) + 1. Proof as theorem A_R of session 56 with two classes per row.
Check (sieve of the least row of (6n - 1)(6n + 1) over the rows 5..10^5 for every n <= 10^9; d and ln P exact):
every number of the owner's table, 0 differences: 5..10,007: d = 0.02936063, ln P = 9,903.41; centred
16,688,339, y = 3,559: C = 544,485, rho = 0.87740, tilt 0.87416, +464.41 (250 rows y with a positive margin);
one-sided not reached (largest -3.56 at y = 7); every row in phase, L = W: 440,616, rho 0.8993. 5..15,013:
one-sided y = 7,853: 1,009,078, 0.86727, +1,852.84; centred y = 6,053: 1,069,701, 0.86712, +3,661.14.
5..20,011: one-sided y = 10,883: 1,660,702, 0.86279, +6,414.49; centred y = 8,171: 1,770,541, 0.86380,
+8,875.59; least rho 0.85829 at y = 13,267 (one-sided). 5..7,001: largest -1.61 (not reached). On a scan of
every 25th prime from 3,001 and the owner's machines, the first machine with a class above GF at L = W is
5..8,867 (+30.36). Test case, the rows 5, 7: every class (R = {5}, {7}, {5, 7}) at every L <= 105 has
L K - cost <= -1.55, consistent with GF PROVED at every L there.
So GF at every L and z (session 52, two teeth) is FALSE AS STATED for every q, with the exact instance
5..10,007, L = 16,688,339, z = 0.87416: the class centred on a multiple of the product of the rows up to 3,559
is above (1 - d + d z)^L by e^464.41.

### L2. Lemma K2 and theorem Z2; the pre-registered test. PROVED; proved instances

Lemma K2. U a set of rows, every row above m; V a set of v columns with no phase of a row of U on two of them;
delta = prod over U of (1 - 2/p); s > 0 with delta e^s < 1. Then
(1 - delta e^s)^v - exp(-(m - 1) s / 2 + 2 (e - 1) v) <= P(every column of V struck by U).
Proof. A phase of p strikes the two classes n = +-6^-1 mod p; two columns n, n' are struck by one phase iff
n = n' or n - n' = +-3^-1 mod p, and the least such distance is at least (p - 1)/3; so a window of L columns has no
phase on two columns at every row p >= 3L + 1. Order V; given which rows strike which of c_1 .. c_(i-1), a row
outside R is at a uniform phase among the p - 2(i - 1) phases that strike none of them (the 2(i - 1) phases that
do are distinct), two of which strike c_i; a row of R strikes no other column of V. So
P(c_i missed | F_(i-1)) = prod over U minus R of (1 - 2/(p - 2i + 2)) <= delta e^(S_(i-1)), S the sum of
-ln(1 - 2/p) over R. The step of lemma K gives (1 - delta e^s)^v - P(S_v > s). The tail: row p enters S_v with
share 2v/p (its phases on V are disjoint), t_p = -ln(1 - 2/p) <= 2/(p - 2); at lambda = (m - 1)/2,
lambda t_p <= 1 for p > m, e^x - 1 <= (e - 1) x on [0, 1], and the sum over n > m of 1/(n (n - 2)) is at most
1/(m - 1); so E e^(lambda S) <= exp(2 (e - 1) v). QED.
Check by enumeration: rows 31, 37, 41, 43 (all >= 3L + 1 at L = 10), V = {1, 4, 7, 10}, 2,022,161 phase tuples:
no phase on two columns of V; the conditional formula at every (column, history) cell: 32 cells, 0
differences; 0 cells above delta e^S.

Theorem Z2. Machine q, the class of the rows up to y (one-sided window, or centred: C = 2 C(h) + 1),
3L <= m < q, delta_2 = d_m / d_y, delta_1 = d_q / d_m (two-teeth products). Then
N_q(L) / P_q >= (1 / P_y) [(1 - delta_1 e^s)^(C delta_2) - exp(-(m - 1) s / 2 + 2 (e - 1) C)].
Proof: as theorem Z, with lemma K2 for the rows above m. QED. The same with one class per row gives theorem Z
(tail exp(-m s + (e - 1) C)); the code reproduces the instance of session 54 at ln q = 339, 340, 341 (48,467.5,
48,466.9, 48,465.2 against 48,458 to 48,460).
The products above 10^9: prod over 5 <= p <= x of (1 - 2/p) = 9 [prod over p <= x of (1 - 1/p)]^2 T(x),
T(x) = prod over 5 <= p <= x of (1 - 1/(p - 1)^2), non-increasing, between T(10^9)(1 - 10^-9) and T(10^9) above
10^9; the product of (1 - 1/p) by Rosser and Schoenfeld (gate of session 56). In the bound, the main term
A r ln(1 - B/r) (A = C / d_y, r = d_m, B = d_q e^s) rises with r: the lower bound of d_m is used.

The test (C exact by the sieve, every grid length >= 5 * 10^7 to 10^9, both windows, y every second row from
3,000 to 10^5, m = 2^j 3L, j = 1..6, 8; each cell every machine with ln q in [x, x + 0.5]):

| ln q | largest margin (ln) | window, L | y | rho | m |
|---|---|---|---|---|---|
| 40 | -12,045 | | | | |
| 50 | -6,613 | | | | |
| 59 | +522 | centred, 10^9 + 1 | 31,033 | 0.85443 | 2^3 3L |
| 70 | +6,152.5 | centred, 10^9 + 1 | 28,109 | 0.85866 | 2^3 3L |
| 80 | +4,627 | centred, 10^9 + 1 | 25,679 | | 2^4 3L |
| 90 | +1,998 | centred, 10^9 + 1 | 23,039 | | 2^4 3L |
| 97 | +211.7 | centred, 10^9 + 1 | 21,191 | 0.87725 | 2^4 3L |
| 100 | -495 | | | | |

Proved: for every machine with ln q in [x, x + 0.5], x = 59, 60, .., 97 (39 cells), N(L) > P (1 - d)^L at
L = 1,000,000,001. With the one class of y = 28,109 (C = 20,410,209, rho = 0.85866, cost 27,919.41) and
m = 2^j 3L, j = 2..5, every interval [x, x + 0.5] from x = 59.5 to 93 by 0.5 is proved (least margin 68.4): so
for every machine with 59.5 <= ln q <= 93.5 (q from 10^25.8 to 10^40.6). The twin lemma N(L) <= P (1 - d)^L at
every L is FALSE AS STATED for every q, with this instance, at a length far below q (L < q^0.36).
Mechanism: the rows up to y in phase leave C fixed columns, rho = 0.859 (the pairs 6n +- 1 both free of the rows up to y
number 0.859 of the product of the shares); the rows from y to m
leave about C d_m / d_y of them open; the rows above m strike at most one each, and in two teeth they miss the
set with the ratio d_q / d_m = (ln m / ln q)^2, the square of the one-tooth ratio: the tail x is 0.12 at
ln q = 70 where one tooth needs ln q near 340 for x = 0.07.

### L3. Band classes in two teeth

The identity. For 6L + 1 < nextprime(y2)^2 a column n is fixed for the band (y1, y2] iff each of 6n - 1, 6n + 1
is a y1-smooth number (prime to 6) times 1 or one prime above y2; so
C = N(s, s) + N(s, t) + N(t, s) + N(t, t), counted by the four cases. PROVED (two primes above y2 have a
product above 6L + 1).
Exact counts (machine q = y2; band sieve, and the identity by a cofactor sieve of 6n -+ 1 over the rows up to y1
with the primes to 10^9; 0 differences):

| q | band | L (6L + 1) | C | s,s / s,t / t,s / t,t | C/L | fair | rho | rho one tooth, same numbers | cost | L K at 1, 7/8 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1,000,003 | (251, q] | 5,270,462 (31,622,773) | 476,048 | 4,700 / 38,177 / 38,324 / 394,847 | 0.09032 | 0.16389 | 0.55113 | 0.73882 (squared 0.54585) | 998,266 | 8,402; 4,813 |
| 9,999,991 | (631, q] | 166,666,666 (999,999,997) | 16,582,947 | 97,579 / 1,098,067 / 1,098,631 / 14,288,670 | 0.09950 | 0.16207 | 0.61391 | 0.78130 (squared 0.61043) | 9,994,578 | 139,834; 70,277 |

The twin rho is the square of the one-tooth rho of the same numbers to within 1 per cent (1.0097, 1.0057): the
two teeth avoid the band nearly independently. L K / cost at 7/8: 0.0048 and 0.0070 (none exceeds at these
sizes; through Z_B the margin is the cost, -998,313 and -10,001,841).
Theorem B in two teeth (every kappa > 0, GF(kappa) and EXP(kappa) exceeded on every large machine at a free
length; LEM(kappa) exceeded through Z_B at lengths below q). PROVED by the argument of session 56 with one
step added: a fixed column n gives 6n - 1 with no band factor, so C is at most the one-tooth count of
m <= 6L with no band factor; rho = C d_y1 / (L d_q) <= 6 (C_1(6L)/(6L)) prod over the band of (1 - 2/p)^-1, and
the product is ((ln q / ln y1)^2)(1 + o(1)). With y1 = exp(ln q / (4 ln ln q)) and 6L / q = M,
ln M = kappa ln q / (400 (ln ln q)^2): rho <= 96 (ln ln q)^2 ln M / ln q + o(1) <= kappa/4 + o(1), and
kappa L d_q I(1/2) > theta(q) once M exceeds a constant times ln^2 q / kappa. So the cut-share forms fall in two
teeth as in one, for every kappa > 0.

### L4. Audit of the two-teeth entries of line S (sessions 50 to 53)

| entry | verdict now | instance or reason |
|---|---|---|
| the lemma N(L) <= P (1 - d)^L at every L | FALSE AS STATED for every q | L2: every machine with 59.5 <= ln q <= 93.5, L = 10^9 + 1 |
| the step law h(L) >= d at every L (NC, NC(q)) | FALSE AS STATED for every q | the same machines: h >= d at every length up to L gives the lemma at L, so some length <= 10^9 + 1 has h < d |
| B: N(a + b) P <= N(a) N(b) | FALSE AS STATED (q = 7, (2, 2), session 51) and for every q | B at b = 1 for every a gives the lemma (N(1) = P (1 - d)) |
| G(q): N(a + q) <= rho N(a) | not decided by the classes | lengths a + q >= q at z = 0: no class bound applies (every row within 3L) |
| BF(kappa) | not decided | it needs a class above (1 - prod (1 - 2(1 + kappa)/p))^L, a share of d that tends to 0 with q |
| LAM(q) | not decided | a statement about the strike rows of the chain on the enumerated machines; no class enters |
| GF of session 52 (every L, z >= 0) | FALSE AS STATED for every q | L1: 5..10,007, L = 16,688,339, z = 0.87416 (+464.41); and at z = 0 by L2. PROVED parts stand: every q at L <= 10, every L on the rows 5, 7 |
| M1 on L <= q | not decided | a statement about pair shares R_j; no class enters (at every L already FALSE AS STATED, rows 5, 7, 11, L = 77) |
| OS at L <= 10 | stands, PROVED for every q | session 53; OS at every L FALSE AS STATED for every q (OS gives TS gives GF; L1) |
| EL'(q) | not decided | a statement about the longest stretches; no class enters |
| BRICK* | not decided | the same |
| C0 | stands, PROVED for every q >= 5 | P (1 - d)^W < 1 |

### L5. Where the twin line stands

The statement left at the walk's length: N(W(q)) <= P (1 - d)^W(q) for every q >= 5, which by C0 is
N(W(q)) = 0, the walk's termination FW(q). OPEN.
The exact term: at L = W every row of the machine is within 3W, so every free row has phases on many fixed
columns and lemma K2 applies to no row; the covering of a class's fixed columns is prod (1 - mu_i) with the
shared-phase step (two classes per phase), and nothing at z = 0 bounds it from below. For the classes of L1 the
independent covering already lies below the lemma at L = W: need = C ln(1 - delta) - W ln(1 - d) - cost is
-354,816 (5..10,007, centred, y = 3,559), -819,761 (5..15,013, y = 6,053), -1,405,813 and -1,837,313
(5..20,011, y = 8,171 centred and y = 10,883 one-sided), because delta = d_q / d_y is not small (C ln(1 - delta)
far below -C delta). So these classes exceed the lemma at L = W only if their true covering is above the
independent one by e^354,816 or more; on every machine enumerated (one tooth, 2..13 to 2..23) the true covering
is below the independent one.

## 4. Tests and scorecard

Pre-registered test L2: an instance, proved (section 3).
- Owner: "exceeded through Z at a length below q for machines with ln q of a few hundred": the instance held;
  its size is ln q = 59 to 97.5, below a few hundred (the square ratio (ln m / ln q)^2). "At L = W(q) and z = 0
  the classes decide nothing": held (no class bound at z = 0 at L = W; the classes of L1 sit e^354,816 and more
  below the lemma under the independent covering).
- Mine: instance between ln q = 70 and 250: the first proved cell is 59, refuted at the lower end; rho near 0.86
  at y near 3 * 10^4: held (0.859 at 28,109); margin below e^12: held (largest 6,152.5, e^8.7).
Part 1:
- DEF: the deficit exceeds the need at every cell: held (least slack 3.68; the need is negative at every cell).
  The rows used up carry most of it: refuted (the shared-class part carries most; U at least half at 0 of 16,
  4 of 28, 6 of 83, 12 of 151 cells). The forced strikes move it up: as a part taken alone this is not defined
  (see DEF); the shared-class part is negative at 240 of 252 cells on 2..23.
- RUNS: the longest runs aligned, 2 fixed columns struck one each: held on 2..13, 2..17, 2..19 (gap 34, rows up
  to 13); refuted on 2..23 (gap 40, 12 runs, mixed; the aligned run is at 38). More than half of the runs at the
  gaps q + 2 .. q + 6 with a free row on two or more fixed columns: refuted at 2..17, gap 22 (18 of 78).
L1: 0 differences, held. L3: rho at most 0.5 at (251, 1,000,003]: refuted (0.55113).

## 5. Where line S stands

One tooth: PROVED for every q as in session 56; the band classes obey the lemma at every length from q to the
first empty length on 2..13 to 2..23 (MEASURED, 527 cells, 0 exceptions), the need negative at every cell.
Two teeth: PROVED for every q: theorem A2_R and its gate, lemma K2, theorem Z2, the identity of a band, theorem B
in two teeth. FALSE AS STATED for every q: the twin lemma at every L (every machine with 59.5 <= ln q <= 93.5 at
L = 10^9 + 1), the step law, B, GF of session 52, OS at every L. Standing: C0, OS and GF at L <= 10, GF on the
rows 5, 7; not decided by the classes: G(q), BF(kappa), LAM(q), M1 on L <= q, EL'(q), BRICK*.
The twin line stands at N(W(q)) <= P (1 - d)^W(q) (FW(q) by C0), OPEN; the build stops at the covering of the
fixed columns at L = W with shared phases (two classes a phase).

## 6. Next test

The twin covering at L = W on the enumerated twin machines: for the classes of the rows up to y on 5..19,
5..23, 5..29 (the period enumerated by the free rows), the exact covering prod (1 - mu_i) of the fixed columns at
every L from q to W, against the independent covering (1 - delta)^C and against (1 - d)^L e^cost, split as in
DEF (raised shares, rows used up, shared classes, with a phase striking two classes). Prediction: the exact
covering is below the independent at every cell and the shared-class part carries most of the gap, as in one
tooth. Refuted by: a cell with the exact covering above the independent one. Child: a proved bound of the
shared-class part for the rows within 3L (the first statement the lemma at L = W needs).
