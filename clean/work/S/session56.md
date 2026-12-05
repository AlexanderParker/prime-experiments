# Session 56, line S: band classes, the identity of their fixed columns, proved instances with explicit bounds

One tooth only. Machine q: rows the primes up to q; the row p strikes the column n of the start s iff
p | s + n; P = q#, d = d_q = the product of (1 - 1/p) over p <= q; X = the openings among the columns
1..L; N(L) = the number of starts (mod P) with every column of 1..L struck; L*(q) = the least L with
P (1 - d)^L < 1. Words as in session 54. Scripts: `session56.py` (parts named in its header); large data in
the scratch directory, out of git.

## 0. Owner's check of session 55

0 differences. B1, Proposition R, the limit (c) and the step of B4 read and hold as written. Proposition R by
the owner's exact counts at y = 293, 1,009, 4,999, 10,007, both windows, lengths L1 to y^2 on a 1 per cent
grid: no class with rho below 7/8. The grid: C = 103,972,882 and rho = 0.923669 at the centred window of
2,000,000,001 columns, y = 21,391; rho = 0.924030 at y = 19,891, where L K - theta is -157.5 at kappa = 0.9415
and +969.5 at 0.942. T1 at the cell (3, 2), L = q, tops 101 to 10,000,019: 2.62, 8.98, 44.79, 273.40,
1,850.79, 13,366.42 (the class of the odd starts).

## A. Owner's runs after session 55 (recorded as the owner's; checked in section 2)

A1. Band classes. Machine q, rows y1 < y2 <= q. The class: the starts s = 0 modulo every row p with
y1 < p <= y2; share 1 over the product of those rows; the rows up to y1 and above y2 free. Over the class
the fixed columns are the n in 1..L with no prime factor in (y1, y2], C of them, each open at the share
d_y1 d_q / d_y2; the mean count is C d_y1 d_q / d_y2, rho = C d_y1 / (L d_y2), and E z^X >= share * z^mean.
The closed forms of B1 (session 55) hold with theta(y) replaced by cost = theta(y2) - theta(y1).

A2. Exact counts (sieve; machine q = y2):

| q | band | L | C | C / L | fair share | rho | cost | L K at 1 | L K at 7/8 |
|---|---|---|---|---|---|---|---|---|---|
| 1,000,003 | (251, q] | 31,622,776 | 7,903,810 | 0.24994 | 0.40495 | 0.61721 | 998,266 | 113,144 | 56,247 |
| 1,000,003 | (997, q] | 100,000,000 | 37,641,692 | 0.37642 | 0.50192 | 0.74995 | 997,542 | 144,557 | 39,513 |
| 9,999,991 | (631, q] | 1,000,000,000 | 269,508,225 | 0.26951 | 0.40263 | 0.66938 | 9,994,578 | 2,225,692 | 942,963 |
| 9,999,991 | (3,163, q] | 1,000,000,000 | 359,356,306 | 0.35936 | 0.50063 | 0.71780 | 9,992,110 | 1,589,615 | 539,730 |
| 99,991 | (47, q] | 1,000,000,000 | 403,902,119 | | | 1.14912 | | | |

None exceeds at these sizes; L K / cost rises from 0.06 to 0.09 at kappa = 7/8 between the two machines.

A3. Leading terms (argument). For L < y2^2 a fixed column is s or s t, s with all factors up to y1, t a prime
above y2. With y1 = q^a, y2 = q^b, L = y2^(1 + eta), 0 < eta <= a/b: C / L is about
D(b (1 + eta) / a) + ln(1 + eta), D the Dickman function, against the fair share a/b. Against A2: 0.2635,
0.385, 0.286, 0.3685 for the exact 0.24994, 0.37642, 0.26951, 0.35936. With d = e^-gamma / ln, theta(y) = y:
at L*(q) the band classes exceed EXP(kappa) from about ln q = 23 at kappa = 1, 32 at 7/8 (band
q^0.39..q^0.84, rho 0.76), 85 at 1/2 (q^0.30..q^0.94, rho 0.42), 235 at 1/4; the chain cells at L*(q) (row
q^c, tilt 1 - c, band from r^0.3 to r) break from about ln q = 200 at the row q^0.95.

A4. If A1 to A3 are proved: GF(kappa) and EXP(kappa) false as laws for every kappa above a bound that falls to
0 as the machines grow, at the walk's own length too; "kappa = 7/8 survives every class" holds for the classes
of theorems A and Z only. At z = 0 they give nothing by themselves.

## 1. Pre-registration

The build (each step PROVED for every q, or stop and exhibit the exact term):

- B1. Theorem A for any set of rows in phase; the identity for the fixed columns of a band at
  L < nextprime(y2)^2: C = Psi(L, y1) + sum over the s <= L / y2 with all factors up to y1 of
  (pi(L/s) - pi(y2)). Checked against the five counts of A2 by an independent sieve (Psi by a cofactor sieve,
  C by a band sieve).
- B2. Band classes against GF(kappa) and EXP(kappa) at kappa = 1, 7/8, 1/2 with explicit bounds: a proved
  instance (least ln q) or the estimate refuted; whether every kappa > 0 is exceeded.
- B3. Theorem Z with a band against LEM(kappa), lengths below q, kappa = 7/8 and 1/2.
- B4. At L >= q: band classes against GF(kappa) at L*(q), and against the chain cells at L*(q).
- B5. The list "where it ends" of session 55 against B2 to B4.
- B6. z = 0 at L >= q: the conditional step with shared phases; the two-sided bound for the fixed columns of a
  band class (a) when the free rows that matter are above L, (b) when L >= q; stop at the first statement
  that is not proved.

The instrument for B2 to B4 (built here, stated before computing). The fixed columns of a band are the n <= L
with no prime of the band (y1, y2] as a factor. Inclusion and exclusion over the band primes, cut after the
pairs (Bonferroni), gives for every L:
C <= L - S1 + S2 + (pi(y2) - pi(y1)), S1 = L * (sum of 1/p over the band), S2 = L * (sum of 1/(p p') over band
pairs p < p' with p p' <= L),
an equality up to the floors when no three band primes have a product <= L (y1'^3 > L, y1' the least band
prime). The sums of 1/p run exactly over the primes to 10^9 where they fall in that range, and through the
bounds of Rosser and Schoenfeld above it, by partial summation (Abel) with a step majorant, so the error of
the prime bounds enters at the ends of each sum and not once per block. The products d and theta: exact to
10^9, bounds of Rosser and Schoenfeld above (each bound checked against the exact values at every prime to
10^9 first).

Pre-registered tests: B2, B3 and B4 themselves.

Owner's prediction: proved instances exist at kappa = 7/8 for GF and EXP at some length with ln q below 60, and
at L*(q) with ln q below 80; through Z with a band for LEM(7/8) at a length below q. Refuted by: an explicit
upper bound of the exceeding term that stays below the cost on that range.

My predictions:
- B1: the identity and both sieves give the owner's five counts, 0 differences.
- A3 checks: the leading terms within 0.02 of the exact C / L; the owner's thresholds reproduced within 3 in
  ln q under the owner's model.
- B2 at L*(q) with the two-term bound (y1'^3 > L): EXP(7/8) proved from ln q between 30 and 45; EXP(1) from
  ln q between 22 and 32; EXP(1/2) from ln q between 60 and 130. GF is exceeded wherever EXP is (its bound is
  the smaller one) and from a ln q at most 2 lower. Every kappa > 0 is exceeded on some machine: PROVED by an
  argument with the band (y1, q], L = q y1^t (Rankin's bound for the y1-smooth part).
- B3: LEM(7/8) exceeded through Z with a band at a length below q, ln q between 60 and 250.
- B4: the chain cells at L*(q) with the two-term bound broken only from ln q of several hundred (my estimate
  about 1,000 at the row q^0.97); the owner's 200 needs the bands with u = ln L / ln y1 near 3.6, beyond the
  two-term bound.
- B6: the conditional step holds as written (exact enumeration on a small band class: 0 differences); case (a)
  gives the two bounds of lemma K; case (b) gives no lower bound above 0 by itself, and the first statement
  not proved is the comparison of the covering of the fixed columns with the independent covering.

- B6 check (added before its run): on 2..13, 2..17, 2..19, every band class (y1, y2] with y2 <= q and every
  L from q to the least all-open-free length, the exact covering P(all fixed columns struck) against the
  independent covering (1 - delta)^C, delta = d_y1 d_q / d_y2. Prediction: below it at every cell with L >= q,
  the ratio falling to 0 at the first L with N(L) = 0. Refuted by a cell with the exact covering above.

What refutes: for B2 to B4, an explicit upper bound of L K (or of the chain cell's exceeding term) below the
cost on the stated range; for B1 a count that differs.

Children: if B2 proves an instance at L*(q), the node is the lemma at z = 0 at L >= q (B6) alone; if not, the
node is the sharper bound of the fixed columns (three-term inclusion and exclusion) at the range where the
two-term bound stops.

Test cases for any argument (owner): the five counts of A2; the cell (3, 2); the instance of session 54 at
ln q = 340.

Not this session: two teeth; the multi-strike term on the machines to 29 (section 6 of session 55 stays an open
node); tilts above 1; tables by walking a period above the row 31.

## 2. Results of the checks

- The bounds used above 10^9 (Rosser and Schoenfeld 1962), each against the exact value at every prime to
  10^9 on its range: sum of 1/p within ln ln x + B +- 1/(2 ln^2 x) (x >= 286 for the upper side), least slack
  0.00112 and 0.00117; theta(x) < x (1 + 1/(2 ln x)), least slack 2.57; theta(x) > x (1 - 1/(2 ln x)) for
  x >= 563, least slack 0.62; the product of (1 - 1/p) within e^-gamma / ln x (1 +- 1/(2 ln^2 x)) for x >= 285,
  least slack 0.00116 in ln (the lower side fails at 28 primes below 285, the largest 283: it is used only
  above 10^9); pi(x) < x / ln x (1 + 3/(2 ln x)), least slack 1.49; pi(x) > x / ln x (1 + 1/(2 ln x)) for
  x >= 59, least slack 0.17. 0 exceptions.
- A2, the five counts: the band sieve and the identity of B1 give the owner's C in every case, 0 differences.
  The columns from the exact counts: rho 0.61721, 0.74995, 0.66938, 0.71780, 1.14912; cost 998,266, 997,542,
  9,994,578, 9,992,110; L K at kappa = 1: 113,144, 144,557, 2,225,692, 1,589,615; at 7/8: 56,247, 39,513,
  942,963, 539,730. 0 differences. L K / cost at 7/8: 0.0563, 0.0396 (machine 1,000,003), 0.0943, 0.0540
  (machine 9,999,991).
- A3, the leading terms: my Dickman function (the integral equation on a step of 10^-4) gives 0.2604, 0.3828,
  0.2821, 0.3656 against the owner's 0.2635, 0.385, 0.286, 0.3685 and the exact 0.24994, 0.37642, 0.26951,
  0.35936. The owner's values sit 0.002 to 0.004 above mine (the value of D near u = 3: mine D(3.125) =
  0.0373); both are within 0.016 of the exact count. The fifth count has eta = 0.8 > a/b = 0.334, where the
  closed form does not apply; the integral form D(u) + integral over 0..eta of D(v b/a) dv / (1 + eta - v)
  gives 0.3884 against the exact 0.40390.
- A3, the thresholds under the owner's model (d = e^-gamma / ln, theta(y) = y, C / L by the leading terms, L*(q)
  = q / (-ln(1 - d)), bands on a grid of 0.01): EXP(1) from ln q = 23.0 (band q^0.44..q^0.78, rho 0.883); EXP(7/8)
  from 31.5 (q^0.38..q^0.85, rho 0.749); EXP(1/2) from 84.5 (q^0.30..q^0.94, rho 0.422); EXP(1/4) from 235.0
  (q^0.26..q^0.97, rho 0.229). Owner: 23, 32 (q^0.39..q^0.84, rho 0.76), 85, 235. The chain cells under the same
  model: at the row q^0.95 from ln q = 180 (band r^0.30..r, rho 0.317; owner about 200); at the row q^0.97 from
  142; the first broken cell over all rows from ln q = 140 at the row q^0.975 (band r^0.28..r).
- Test cases: the cell (3, 2) at L = q through the band (1, 2] on the machine 3 (the class of the odd starts, the
  even columns fixed): 2.62, 8.98, 44.79, 273.40, 1,850.79, 13,366.42 at the tops 101 to 10,000,019, the owner's
  values, 0 differences (the odd columns give 2.92, 9.16, 44.92, 273.51, 1,850.87, 13,366.49). The instance of
  session 54 through the band form of Z with y1 = 1: 48,456.8, 48,456.2, 48,454.6 at ln q = 339, 340, 341
  against 48,458 there (my bound of d_m / d_y2 from below is cruder by 2).

## 3. The build

### B1. Theorem A for any set of rows in phase; the identity of the fixed columns. PROVED

Theorem A_R. Machine q, a set R of rows, the class of the starts s = 0 modulo every row of R (share 1 over
the product of R), a window of L columns 1..L. The fixed columns are the n with no row of R as a factor,
C_R of them. Then E[z^X] >= (1/prod R) z^(C_R delta_R) for 0 <= z <= 1, delta_R = the product of (1 - 1/p) over
the rows outside R.
Proof. Over the class a row p of R strikes n iff p | n, for every start of the class; the rows outside R take
their phases independently and uniformly over the class (the class is a full set of residues modulo the
product of the other rows). A fixed column is open iff no row outside R strikes it: share delta_R. So
E[X | class] = C_R delta_R, and z^x is convex: E[z^X | class] >= z^(C_R delta_R). QED.
For R = the band (y1, y2]: delta_R = d_y1 d_q / d_y2, rho = C d_y1 / (L d_y2), and the closed forms of B1 of
session 55 hold with theta(y) replaced by cost = theta(y2) - theta(y1) (the share is e^-cost).

The identity. For L < nextprime(y2)^2:
C = Psi(L, y1) + sum over the s <= L / y2 with every prime factor <= y1 of (pi(L/s) - pi(y2)).
Proof. Write a fixed column n = s t, s the part of n with prime factors <= y1, t the part with prime factors
> y2 (n has none in the band). Two primes above y2 have a product at least nextprime(y2)^2 > L, so t = 1 or t
is one prime in (y2, L/s]. QED.
Check: the five counts of A2 by the identity (Psi by a cofactor sieve to 10^9, pi from the primes to 10^9): 0
differences against the band sieve and against the owner. The parts: Psi = 1,643,157 (y1 = 251,
L = 31,622,776), 11,298,170 (997, 10^8), 39,557,759 (631, 10^9), 129,405,840 (3,163, 10^9), 735,425 (47, 10^9);
the sums 6,260,653, 26,343,522, 229,950,466, 229,950,466, 403,166,694.

The instrument. For every L, inclusion and exclusion over the band primes cut after the pairs (Bonferroni)
gives
C <= L (1 - sum 1/p + sum 1/(p p')) + (pi(y2) - pi(y1)), the sums over the band primes p <= L and the band
pairs p < p' with p p' <= L,
with equality up to the floors when 3 ln y1 >= ln L (no three band primes have a product <= L). The pair sum
is sum over p of (1/p) G(p), G(p) = S(min(y2, L/p)) - S(p), S(x) = the sum of 1/p up to x. G is
non-increasing; on blocks (t_k, t_(k+1)] of ln p, G(p) <= g_k = S+(min(y2, L/t_k)) - S-(t_k) (S+ and S- the
exact sums to 10^9 and the bounds above it), made non-increasing from the right. Partial summation:
sum of g(p)/p over a < p <= b = g_last (S(b) - S(a)) + sum over k of (S(t_k) - S(a)) (g_(k-1) - g_k)
<= g_last (S+(b) - S-(a)) + sum over k of (S+(t_k) - S-(a)) (g_(k-1) - g_k),
so the error of the prime bounds enters once at each point and is not summed over the blocks. Against the
exact counts: 1.02669 C and 1.02187 C on the two cases with 3 ln y1 >= ln L (the excess is the floors of the
pair terms); 1.07241 C, 1.05826 C, 1.21677 C on the other three (the triples).

### B2. Band classes against GF(kappa) and EXP(kappa) at a free length. PROVED instances

Machine q = y2 (band (y1, q]), length L = q M, grid y1 = q^a (a = 0.20..0.80 by 0.05), ln M by 0.5, ln q by 0.5
to 40 and by 2 above. Margins from the instrument, the exact sums to 10^9 and the bounds above.

| statement | first proved at ln q | y1 | L | rho at most | L K / cost - 1 |
|---|---|---|---|---|---|
| GF(1), EXP(1) | 16.0 | q^0.75 | q^1.719 | 0.9735 | 0.298, 0.253 |
| GF(7/8), EXP(7/8) | 26.0 | q^0.50 | q^1.385 | 0.8094 | 0.199, 0.177 |
| GF(1/2), EXP(1/2) | 82.0 | q^0.35 | q^1.134 | 0.4489 | 0.106, 0.103 |

So GF(kappa) and EXP(kappa) at every L are FALSE AS STATED for every q at kappa = 1, 7/8, 1/2, with these
instances (each a machine of the stated size; the length is above q).

Theorem B (every kappa). For every kappa in (0, 1] there is Q(kappa) such that every machine q >= Q(kappa) has a
band class above EXP(kappa), hence above GF(kappa), at the length L = q M, M = floor(y1^(kappa/4)),
y1 = exp(ln q / (4 ln ln q)). PROVED.
Proof. (i) M <= y1 < q, so L < nextprime(q)^2 and every s <= M is y1-smooth; the identity gives
C = Psi(L, y1) + sum over s <= M of (pi(L/s) - pi(q)). (ii) With pi(x) < x/ln x (1 + 3/(2 ln x)),
pi(q) > q/ln q (1 + 1/(2 ln q)) and x/ln x <= x/ln q for x >= q: pi(L/s) - pi(q) <= (L/s - q)/ln q +
(3/2)(L/s)/ln^2 q, and summing over s <= M (L = q M, H_M <= 1 + ln M): the sum is at most
L (ln M / ln q + (3/2)(1 + ln M)/ln^2 q). (iii) Rankin: Psi(L, y) <= L^sigma prod over p <= y of
(1 - p^-sigma)^-1 for 0 < sigma < 1; at sigma = 1 - 1/ln y (>= 3/4 for ln y >= 4) p^-sigma <= e/p for p <= y and
the terms k >= 2 of -ln(1 - p^-sigma) sum to at most 0.623 (their sum at sigma = 3/4); so
Psi(L, y1)/L <= e^-u exp(0.623 + e (ln ln y1 + B + 1/(2 ln^2 y1))), u = ln L / ln y1 >= 4 ln ln q, which is at
most a constant times (ln q)^(e-4). (iv) d_y1 / d_q <= (ln q / ln y1)(1 + 1/(2 ln^2 y1))/(1 - 1/(2 ln^2 q)), so
rho = C d_y1 / (L d_q) <= (1 + o(1)) (ln M / ln y1 + 4 ln ln q * const (ln q)^(e-4)) <= kappa/4 + o(1) <= kappa/2
for q large. (v) EXP(kappa) is exceeded when kappa L d_q I(rho/kappa) > cost; cost <= theta(q) <= q (1 + 1/(2 ln q)),
I(rho/kappa) >= I(1/2) = 0.1534, L d_q >= q M e^-gamma (1 - 1/(2 ln^2 q))/ln q; this holds once
M > 1.1 e^gamma ln q / (0.1534 kappa), and M = exp(kappa ln q / (16 ln ln q)) grows faster than every power of
ln q. QED.
Mechanism: the band rows in phase leave as fixed columns the y1-smooth numbers (share e^-u, small when u is
large) and the products s t of an s <= M with one prime t in (q, L/s]; their number is about
L ln M / ln q against the fair L ln y1 / ln q of a class with no rows in phase. Prior art: Rankin 1938 for the
bound of Psi; Dickman 1930 for D.

### B3. Theorem Z with a band against LEM(kappa) at lengths below q. PROVED instances

Theorem Z_B. Machine q, a band (y1, y2], m with L - 1 <= m < q and y2 <= m, delta_1 = d_q / d_m,
s > 0 with delta_1 e^s < 1. Then
N_q(L) / P_q >= (1 / prod of the band) [(1 - delta_1 e^s)^(C d_y1 d_m / d_y2) - exp(-m s + (e - 1) C)].
Proof. The class of the band; given the rows up to m outside the band, the set V of fixed columns they all
miss has mean size C d_y1 d_m / d_y2; the rows above m strike at most one column of the window each; lemma K
(|V| <= C); a^x is convex. QED.
In the bound, write E|V| delta_1 = C d_y1 d_q e^s / d_y2: the main term is A r ln(1 - B / r) with A = C d_y1,
r = d_m / d_y2, B = e^s d_q / d_y2; it rises with r, so the lower bound of r (and the upper bounds of A, B)
give a lower bound; s is set so that the tail is below e^-50 of the main term.

| statement | every machine with | band | L | m | margin (ln) | x = delta_1 e^s |
|---|---|---|---|---|---|---|
| LEM(7/8) | 120 <= ln q <= 121 | (e^15.35, e^38.37] | e^46.04 | 2^6 L | e^36.17 | 0.4214 |
| LEM(1/2) | 350 <= ln q <= 351 | (e^45.98, e^124.26] | e^134.47 | 2^6 L | e^122.43 | 0.3976 |

(grid: ln q from 40 by 10; ln y2 on 25 points to 0.4 ln q; y1 = y2^a, a in {0.34, 0.37, 0.40, 0.45, 0.50,
0.55}; m = 2^j L, j in {6, 10, 14}). So LEM(7/8) and LEM(1/2) at every L are FALSE AS STATED for every q, with
these instances; NC(7/8) and NC(1/2) with them (NC at every length up to L gives the lemma at L).
Every kappa: the argument of theorem B with y2 in place of q (rho of the band at L = y2 M depends on y1, y2, L
alone) and a machine q with ln q = K ln m (so x <= 2/K): the margin is at least
L d_q (kappa - rho e^s / (1 - x)) - cost, positive once rho <= kappa/4, e^s <= 1.1, x <= 1/2 and
L d_q > 2.3 cost / kappa. So LEM(kappa) and NC(kappa) are FALSE AS STATED for every q at every kappa > 0,
at lengths below q. PROVED (argument; explicit instances at 7/8 and 1/2).

### B4. At L >= q: band classes at L*(q); the chain cells at L*(q). PROVED instances

The band classes at L*(q), every machine with ln q in an interval of 0.25 (L*(q) between
theta-(q)/(-ln(1 - d+)) and theta+(q)/(-ln(1 - d-)) + 1; C / L bounded over the whole range of L; the rows above
y2 free through the bound of d_q / d_y2):

| statement | first interval | band | rho at most | L K / cost - 1 | proved on every interval up to |
|---|---|---|---|---|---|
| GF(1), EXP(1) | [24.50, 24.75] | q^0.44..q^0.77 | 0.9086 | 0.183, 0.157 | ln q = 200 (least 0.181) |
| GF(7/8) | [33.00, 33.25] | q^0.38..q^0.85 | 0.7628 | 0.025 | 200 (least 0.022) |
| EXP(7/8) | [33.50, 33.75] | q^0.38..q^0.85 | 0.7606 | 0.134 | 200 (least 0.131) |
| GF(1/2), EXP(1/2) | [90.50, 90.75] | q^0.32..q^0.94 | 0.4320 | 0.090, 0.086 | 300 (least 0.079, 0.075) |
| GF(1/4), EXP(1/4) | [300.00, 300.25] | q^0.28..q^0.970 | 0.2383 | 1.256 | (one interval) |
| GF(1/8), EXP(1/8) | [1150.00, 1150.25] | q^0.28..q^0.990 | 0.1199 | 9.30 | (one interval) |

(grid: a by 0.02, b by 0.01, ln q by 0.5; for 1/4 and 1/8, ln q by 25 from 150.) So GF(kappa) and EXP(kappa) at
the walk's own length L*(q) are FALSE AS STATED for every machine with 33 <= ln q <= 200 at kappa = 7/8, and
with the other instances at 1, 1/2, 1/4, 1/8. Every kappa > 0 at L*(q): the argument of theorem B with the band
(y1, y2], y2 = L*/M, M = ceil(ln^2 q), y1 = exp(ln q / (4 ln ln q)): rho <= (ln M + o(1))/ln y1 -> 0 and
cost <= 1.02 L*/M, about 1.78 q / ln q, against kappa I(rho/kappa) theta(q). PROVED (argument).

The chain cells. The cell (machine r, tilt z_r = 1 - d_q / d_r, L = L*(q)) claims
E_r[z_r^X] <= (1 - d_r (1 - z_r))^L = (1 - d_q)^L. A band (y1, y2] with y2 <= r breaks it iff
cost + mean_r ln(1/z_r) + L ln(1 - d_q) < 0, mean_r = C d_y1 d_r / d_y2. At L*(q), L ln(1 - d_q) < -theta(q)
and L <= theta(q)/(-ln(1 - d_q)) + 1, so the margin is below
theta(q) [a ln(1/z_r) / (-ln(1 - d_q)) - 1] + cost + a ln(1/z_r), a = mean_r / L.
Grid: row q^c (c = 0.80..0.995 by 0.005), y2 = r, y1 = r^a' with 3 ln y1 >= ln L* (the two-term bound exact up to
the floors), ln q by 10 to 400 and by 25 above. First proved: every machine with 425 <= ln q <= 425.4, the row
r = q^0.97, the band (r^0.35, r]: margin / theta(q) <= -0.00607 (mean_r / L <= 0.00037, ln(1/z_r) <= 3.507). The
same cell is broken on every interval [x, 1.001 x] for x = 425 to 3,000 by 25 (0 exceptions). Least margin /
theta(q) below: 0.137 at ln q = 200 (row q^0.96), 0.047 at 300, 0.0044 at 400. So the chain at L*(q) (IND at the
chain cells, session 54) is FALSE AS STATED at these cells.

### B5. The list "where it ends" of session 55, against B2 to B4

- B1 closed forms (session 55): stand, with theta(y) replaced by the cost of the rows in phase (B1 here).
- Proposition R: stands as written; it speaks of the classes of theorem A (rows up to y in phase), and the band
  classes are not in it.
- Cut-share statements false for kappa >= 0.895: stand, and now for every kappa > 0: GF(kappa), EXP(kappa) at a free
  length and at L*(q) (theorem B), LEM(kappa) and NC(kappa) at lengths below q (B3).
- "Line S stands at LEM(7/8) for every q": FALSE AS STATED (B3, every machine with 120 <= ln q <= 121 at
  L = e^46.04). "kappa = 7/8 survives every class" holds for the classes of theorems A and Z only.
- The row step with a cut share and the bound of E SH: stand as implications; GF(kappa) at every L, the
  statement they would carry from row to row, is false for every kappa, so the step serves only at restricted
  lengths and tilts.
- The chain (session 54, A4) at L*(q) at every cell: FALSE AS STATED from ln q = 425 (B4).
- The multi-strike term (section 6 of session 55): stays an open node, as the owner set.
What is left at z = 0 is the lemma at L >= q: N(L) <= P (1 - kappa d)^L for q <= L, some kappa > 0 (at kappa = 1 and
L = L*(q) it is the walk's termination).

### B6. z = 0 at L >= q: the conditional step with shared phases

The step. Free rows U at independent uniform phases; fixed columns c_1, .., c_v in a window; F_(i-1) = which rows
strike which of c_1 .. c_(i-1); R = the rows that strike one of them; k_p = the number of classes of p among
c_1 .. c_(i-1). Given F_(i-1):
- a row of R strikes exactly the columns of its one class; it strikes c_i for certain if c_i is in that class
  and misses it for certain otherwise;
- a row p outside R is at a uniform phase among the p - k_p classes holding none of c_1 .. c_(i-1); it strikes
  c_i with share 1/(p - k_p) if the class of c_i is not among those k_p classes, and misses it for certain if it
  is;
- the rows are independent given F_(i-1) (F_(i-1) is a product of events, one per row).
So P(c_i missed | F_(i-1)) = 0 if a row of R has c_i in its class, and otherwise the product, over the rows
outside R with the class of c_i not among the classes of c_1 .. c_(i-1), of (1 - 1/(p - k_p)). The owner's
statement holds as written. PROVED. Check by enumeration of every phase tuple: machine 2..13, band (3, 5],
L = 20 (16 fixed columns, 6,006 tuples): 46,767 (column, history) cells; 2..17, band (5, 11], L = 24: 56,799
cells; 2..19, band (2, 7], L = 26: 78,057 cells; 0 differences in exact fractions.

(a) The free rows that matter above L (each class of a row p >= L holds at most one column of the window): no
row of R strikes c_i, every k_p = i - 1, so P(c_i missed | F_(i-1)) is the product over U minus R of
(1 - 1/(p - i + 1)), at most delta e^(S_(i-1)), S_(i-1) the sum of -ln(1 - 1/p) over R. With D of session 51 for
the right side these are the two sides of lemma K:
(1 - delta e^s)^v - P(S > s) <= P(every fixed column struck) <= (1 - delta)^v. PROVED (session 54, lemma K).

(b) L >= q: every free row strikes a column of every window, and the class of a row holds many fixed columns.
The step gives 0 <= P(c_i missed | F_(i-1)) <= the product over the rows outside R with the class of c_i new of
(1 - 1/(p - k_p)). The lower side is reached (0) whenever a row of R holds c_i in its class; the upper side
rises to 1 when every row with the class of c_i new is in R. Neither side is a bound away from 0 and 1 for
P(every fixed column struck) without control of the forced strikes (rows of R holding c_i) and of the rows
removed by R. The step gives the exact product
P(every fixed column struck) = prod over i of (1 - mu_i), mu_i = E[1(no row of R holds c_i) prod over the rows
outside R with the class of c_i new of (1 - 1/(p - k_p)) | c_1 .. c_(i-1) struck],
against the independent covering prod over i of (1 - delta), delta = d_y1 d_q / d_y2.
Under the independent covering a band class at L*(q) gives N(L*)/P >= e^-cost (1 - delta)^C, above
(1 - d)^L* by about (1 - rho) L* d - cost in ln (a share of theta(q) at the instances of B4). So the lemma at L >= q
needs, at every band class, sum over i of ln((1 - mu_i)/(1 - delta)) <= -((1 - rho) L d - cost) (up to the
terms of second order).
First statement not proved: this covering deficit, mu_i above delta by enough on average, for the band classes
at L >= q. OPEN. The exact term: mu_i - delta, split into the forced strikes (which lower mu_i) and the rows
removed by R together with the raised shares 1/(p - k_p) (which move it both ways).
MEASURED (the check pre-registered in section 1): machines 2..13, 2..17, 2..19, every band class (y1, y2] with a
free row, every L from q to the first L with no start of the class left: 65, 99, 193 cells; the exact covering
over the independent one from 0 to 0.0869, 0.0608, 0.0931; 0 cells above 1. The first L with no start left:
13 to 21, 17 to 25, 19 to 33.

## 4. Tests and scorecard

Pre-registered tests B2, B3, B4: results in section 3. Explicit upper bounds of the exceeding terms stayed
below the cost on no range where an instance was claimed; every instance above is a proved lower bound.

Owner's prediction: proved instances at kappa = 7/8 for GF and EXP at some length with ln q below 60 (held: ln q
= 26, free length L = q^1.385), at L*(q) with ln q below 80 (held: GF from 33.0, EXP from 33.5, every machine to
ln q = 200), through Z with a band for LEM(7/8) at a length below q (held: every machine with 120 <= ln q <= 121,
L = e^46.04).

My predictions:
- B1: 0 differences on the five counts. Held.
- A3: leading terms within 0.02 of the exact counts (held, largest 0.016); owner's thresholds within 3 in ln q
  under the model (held: 23.0, 31.5, 84.5, 235.0).
- B2 at L*(q) with the two-term bound: EXP(7/8) from ln q between 30 and 45 (held: 33.5); EXP(1) between 22 and
  32 (held: 24.5); EXP(1/2) between 60 and 130 (held: 90.5); GF at most 2 lower (held: 0, 0.5, 0). Every kappa
  > 0 exceeded (held, theorem B).
- B3: LEM(7/8) through Z with a band from ln q between 60 and 250. Held (120).
- B4: the chain cells broken only from ln q of several hundred, about 1,000 at the row q^0.97. The first part
  held; "about 1,000" refuted: 425 at the row q^0.97.
- B6: the step holds as written (held, 0 differences); (b) no bound away from 0 by itself (held); the first
  unproved statement is the comparison with the independent covering (held). The check: exact covering below
  the independent at every cell with L >= q (held, at most 0.0931).

## 5. Where line S stands

PROVED for every q: theorem A for any set of rows in phase; the identity of the fixed columns of a band; the
two-term bound; theorem Z with a band; theorem B (every kappa > 0: GF(kappa), EXP(kappa) exceeded at a free length
and at L*(q) on all large machines); LEM(kappa) and NC(kappa) exceeded for every kappa > 0 at lengths below q; the
conditional step with shared phases. FALSE AS STATED (explicit instances): GF and EXP at kappa = 1, 7/8, 1/2,
1/4, 1/8 at L*(q); LEM(7/8), LEM(1/2) at lengths below q; the chain cells at L*(q) from ln q = 425.
Line S stands at the lemma at z = 0 on the lengths L >= q: N(L) <= P (1 - kappa d)^L for every L >= q, some kappa > 0
(at kappa = 1, L = L*(q): the walk's termination). OPEN. The band classes give nothing at z = 0 by themselves;
under independent strikes they would exceed it at L*(q); the build stops at the covering deficit of B6 (b),
the exact term mu_i - delta.

## 6. Next test

The covering deficit on the enumerated machines: for every band class of 2..13 to 2..23 and every L from q
to the first L with no start left, the exact sum over i of ln((1 - mu_i)/(1 - delta)), split into the forced
strikes, the rows removed by R and the raised shares 1/(p - k_p), against the needed (1 - rho) L d - cost.
Prediction: the deficit exceeds the needed amount at every cell, and the rows removed by R carry most of it.
Refuted by: a cell where the exact deficit falls short of (1 - rho) L d - cost while N(L) <= P (1 - d)^L holds
(the classes then do not carry the lemma), or a cell with N(L) > P (1 - d)^L at L >= q. Child: the deficit as a
proved bound for the rows removed by R (the rows of R strike one class each), then the lift of theorems A and
Z to the twin machine.
