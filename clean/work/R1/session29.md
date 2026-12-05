# Session 29: the parabola family mod m, and the near-square law

Parent: R.9.4.4 (session 28, law PB). Session 28 checked by the owner (the middle/band split at s = 7, 11, 13
recomputed exactly). The s = 19 run is not restarted (its twins are known from session 22); if ever run, in the
foreground, in segments of the period, streaming factor lists. The proposed construction of session 28 ("which j can
reach a column at all") is the circle: u + y^2 = j(12P + j) has a solution for some admissible j exactly when
36P^2 + u is composite. Two non-circular items instead.

Notation. P = P_s, x = 6P + j, Q_j = j(12P + j) = x^2 - 36P^2. A member value is u = 6i +- 1 with |i| <= (P - 1)/2,
so u is odd, 3 does not divide u, |u| <= 3P - 2; the member is N = 36P^2 + u. A point of parabola j is an integer
y >= 0 with u = Q_j - y^2 a member value of a home-open column. With a = x - y, b = x + y: N = a b.

## Item 1. PB mod m (PROVED)

(1a) The classes of u that parabola j hits mod m are c_j - Sq_m, with c_j = Q_j mod m and Sq_m the squares mod m
(0 included): a translate of Sq_m, so their number is |Sq_m| for every j. For m = p a home row (5 <= p <= s, p | P):
c_j = j^2 mod p, and c_j - q = 0 for exactly the one square q = j^2, so parabola j hits exactly (p - 1)/2 of the
p - 1 home-open classes mod p: for j = 0 mod p the classes -QR_p, for j != 0 the classes j^2 - q, q a square other
than j^2. Over all home rows (CRT), parabola j hits prod (p - 1)/2 of the prod (p - 1) home-open classes mod P_s,
the share 2^(-r) with r the number of home rows.
Counts of squares (prior art: Stangl's formula): odd p, |Sq_(p^e)| = (p^(e+1) + p + 2)/(2(p + 1)) for e even,
(p^(e+1) + 2p + 1)/(2(p + 1)) for e odd; |Sq_(2^e)| = (2^e + 8)/6 for e even, (2^e + 10)/6 for e odd.

(1b) For a fixed member N, the classes of j mod m that can reach it: j with (6P + j)^2 - N in Sq_m. As j -> x is a
shift, count the x. For an odd prime p not dividing N: the solutions (x, y) of x^2 - y^2 = N mod p number p - 1
(x - y = t any unit, x + y = N/t); the x with x^2 = N are 1 + L (L the Legendre symbol (N/p)), each with one y; every
other reachable x has two y. So 2A + (1 + L) = p - 1, A = (p - 2 - L)/2, and the reachable classes number
r_p(N) = A + 1 + L = (p + L)/2. For p | N every x is reachable (y = x): r_p = p. For p^e, p odd, p not dividing N:
a unit x^2 - N is a square mod p^e iff mod p (Hensel), and on the lifts of a root of x^2 = N the values x^2 - N run
once over pZ/p^eZ, so r_(p^e)(N) = p^(e-1) (p - 2 - L)/2 + (1 + L)(|Sq_(p^e)| - p^(e-1)(p - 1)/2).
For a home row p, N = u mod p, so r_p depends on the column's u alone, and never takes the value p (home-open).
The sieve on j for a column: the j mod m reachable by at least one member, R_m(N+) union R_m(N-); over pairwise
coprime moduli the reachable share is rho = f+ + f- - f(both), f = prod over m of the class shares.

### T1 (pre-registered): the counts, and the construction check against the twins

Computation (`session29.py t1`).
- (1a) for P = P_13 and P_17, every j mod m, m in {3, 4, 5, 7, 8, 9, 11, 13, 16, 17, 19, 23, 25, 27, 32, 49, 121,
  125, 169}: |c_j - Sq_m| = |Sq_m|; for home rows p, the home-open classes hit = (p - 1)/2; |Sq_m| against the
  formulas.
- (1b) for every residue n mod m (primes 3..61 and 9, 25, 27, 49, 121, 125, 169): r_m(n) by brute force against the
  formula. Powers of 2 (4, 8, 16, 32): reported, no formula registered.
- (1c) the table: for s = 11, 13, 17, every non-SD home-open column, rho_H over the home moduli {16, 9, 25, 49, 121,
  169, 289} cut to the home rows of s (16 and 9 always), and rho_U over the primes s < p <= 61 on the columns with no
  member divisible by any of those primes (so only L = +-1 enters; the value r_p = p is the strike itself, the
  circle). Columns ranked by rho ascending; twin share per decile (s = 17) or quintile (s = 11, 13).
Predictions.
- (1a), (1b): 0 exceptions.
- (1c): flat. The sieve on j by the home moduli depends only on u mod those moduli, and the twins of the period sit
  in the home-open residue classes as the struck columns do: at s = 17 each decile's twin share within
  [0.75, 1.33] times the overall share (rho_H and rho_U); at s = 13 each quintile within [0.6, 1.67].
Refuted by: any exception in (1a), (1b) (a fault in the proof or the code); a decile outside its band. If (1c) is
refuted: child R.9.4.5.1, the residue bias of the twins at the centre, opened next.

## Item 2. The near-square law (PROVED)

Residue rules (for every point, every j). Q_j = j^2 mod 2 and mod 3 (6P = 0), and u is odd with 3 not dividing u:
- y = j + 1 mod 2. Mod 4: Q_j = j^2, so j odd iff u = 1 mod 4. Mod 8: 12P = 4 mod 8, Q_j = 4j + j^2; j even: y odd,
  u = Q_j - 1, so u = 7 mod 8 iff j = 0 mod 4 and u = 3 mod 8 iff j = 2 mod 4.
- Mod 3: y^2 != j^2. j = 0 mod 3: 3 does not divide y and u = -y^2 = 2 mod 3, the lower member 6i - 1;
  j != 0 mod 3: 3 | y and u = j^2 = 1 mod 3, the upper member 6i + 1. The lower members are struck only by parabolas
  j = 0 mod 3, the upper members only by j != 0 mod 3. (SD, j = 0, strikes the lower member.)
- Home row p: u = j^2 - y^2 mod p; j = 0 mod p forces -u to be a quadratic residue mod p.

The law. Two points y < y' of parabola j differ by at least 2 (parity), so y'^2 - y^2 >= 4y + 4; both within
[Q_j - 3P + 2, Q_j + 3P - 2] forces 4y + 4 <= 6P - 4, y <= 1.5P - 2, and Q_j <= (1.5P - 2)^2 + 3P - 2 =: B1. So for
every j with Q_j > B1 (j >= J1, J1 about 3P/16) parabola j has at most one point. For j != 0 mod 3 the points lie in
one class mod 6, y' >= y + 6, and the same argument gives at most one point once Q_j > ((6P - 40)/12)^2 + 3P - 2
=: B1' (j >= J1', J1' about P/48).

The point, when there is one, in the coordinate a = x - y. u = Q_j - (x - a)^2 = 2a x - a^2 - 36P^2 = a b - 36P^2 with
b = 12P + 2j - a. For fixed odd a this is linear in j with slope 2a, and lies in the member window exactly for j in
I_a = [((6P - a)^2 - (3P - 2))/(2a), ((6P - a)^2 + 3P - 2)/(2a)],
centred at j_a = (6P - a)^2/(2a), of length (3P - 2)/a. Hence (for every j, not only large):
parabola j strikes the period at u exactly when j lies in I_a for an odd a with a and b = 12P + 2j - a free of the
rows <= s and of 3, and the partner member of the column of u home-open.
For j >= J1 at most one I_a holds j: the landing j form runs, one run per admissible a, the run of a lying in I_a with
u stepping by 2a per step of j (the row a's strikes of the period, read along j); a run is cut where b meets a home
row or 3.
Fractional-part form: with alpha_j = x - sqrt(Q_j) = 36P^2/(x + sqrt(Q_j)), u = (a - alpha_j)(sqrt(Q_j) + y), so j
lands with the factor a iff |a - alpha_j| <= (3P - 2)/(sqrt(Q_j) + y): a is the odd integer nearest alpha_j, and
frac(sqrt Q_j) = frac(-alpha_j) sits within that width of the integer of parity j + 1.
Range. The family on 0 <= j <= J_top, J_top the top of I_(s'), s' the next prime above s, holds every factor pair of
the period's members (a >= s'); a = 1 sits at j about 18 P^2, beyond J_top.

### T2 (pre-registered): the near-square law, s = 7, 11, 13, 17

Computation (`session29.py t2`). For each s: (A) the factor pairs (a <= b, a >= 2) of the members of home-open
columns, from the rows s < k <= 6P + 1 (as session 28); (B) a direct enumeration of every j in [0, J_top]: for
j <= P every y with |Q_j - y^2| <= 3P - 2 (exact integers); for j > P the odd a within 3 of alpha_j (float alpha,
exact integer u = 2a x - a^2 - 36P^2), each candidate kept when u is a member value of a home-open column and a, b are
free of the rows <= s; (C) the runs built from I_a for every admissible odd a.
Predictions.
- (A) = (B) = (C) as sets of (j, u): 0 differences; sizes 17, 329, 4594, 86,675 (session 28's pair counts).
- At most one point for j >= J1, and for j != 0 mod 3 with j >= J1': 0 exceptions. The largest j with two points lies
  in [J1/10, J1].
- Residue rules (parity and u mod 4, j mod 4 and u mod 8, j mod 3 and the member, j = 0 mod p and -u a residue):
  0 exceptions.
- Shares of j over the points with j >= J1, from the (a, b) classes: j mod 3: 0.50, 0.25, 0.25 (0, 1, 2); j mod p for
  a home row p: 1/(p - 1) at 0 and (p - 2)/(p - 1)^2 at each other class (p = 5: 0.25 and 0.1875; p = 7: 0.1667 and
  0.1389); j mod 2: within 0.02 of 0.5; j mod s' and mod the next prime: 1/p each. Tolerance 0.01 at s = 17, 0.03 at
  s = 13 (s = 7, 11 reported).
- Fractional-part form: for every point with j >= J1, |a - alpha_j| (sqrt(Q_j) + y) equals |u| within 1e-6 relative.
Refuted by: a difference between (A), (B), (C); a two-point j above J1; a residue exception; a share outside its
tolerance. If the shares are refuted: child R.9.4.5.2, the (a, b) class weights along the runs.

## T1 results (`session29.py t1`)

- (1a) |c_j - Sq_m| = |Sq_m| for every j mod m, m in {3, 4, 5, 7, 8, 9, 11, 13, 16, 17, 19, 23, 25, 27, 32, 49, 121,
  125, 169}, at P_13 and P_17: 0 exceptions. Home rows hit (p - 1)/2 home-open classes: 0 exceptions. |Sq_m| against
  the formulas: 0 exceptions.
- (1b) r_m(n) against (p + L)/2, p, and the prime-power formula: 951 residues (primes 3..61; 9, 25, 27, 49, 121,
  125, 169), 0 exceptions. Powers of 2 (odd n): mod 4: 2, 2; mod 8: 4 for n = 1 mod 4, 2 for n = 3 mod 4; mod 16: 4 for
  every odd n; mod 32: 4 for n = 5 mod 8, 8 otherwise.
- (1c) Twin share by rank of rho (share / overall share):

| s | sieve | columns | twins | groups, lowest rho first |
|---|---|---|---|---|
| 11 | rho_H | 130 | 14 | 1.07, 0.36, 1.43, 0.71, 1.43 |
| 11 | rho_U | 53 | 14 | 0.76, 1.72, 1.14, 1.03, 0.34 |
| 13 | rho_H | 1468 | 91 | 1.10, 0.88, 1.10, 0.88, 1.04 |
| 13 | rho_U | 699 | 91 | 0.66, 1.32, 1.21, 0.55, 1.26 |
| 17 | rho_H | 22,221 | 1002 | 1.13, 1.08, 0.87, 0.98, 1.00, 1.03, 1.04, 0.99, 0.94, 0.96 |
| 17 | rho_U | 11,689 | 1002 | 0.97, 1.18, 0.88, 1.12, 0.96, 1.08, 0.89, 0.83, 1.07, 1.04 |

  (rho_U on the columns with no member divisible by a prime in (s, 61]; at s = 11 only 14 twins, reported.) At the
  smallest rho_H: s = 17, 18 columns, 1 twin; s = 13, 6 columns, 1 twin.
Scorecard: (1a), (1b) 0 exceptions, hold. (1c) at s = 17 every decile within [0.75, 1.33] (rho_H 0.87..1.13, rho_U
0.83..1.18): holds. At s = 13 rho_H quintiles 0.88..1.10 hold; the rho_U quintile 4 (140 columns, 10 twins against
18.2 at the overall share) is 0.55, outside [0.6, 1.67]: "each quintile within [0.6, 1.67] at s = 13" FALSE AS STATED
at that quintile. Child R.9.4.5.1 opened on the tree with that instance; at s = 17 the same sieve is flat.

## T2 results, s = 7, 11, 13 (`session29.py t2 7,11,13`)

| s | P | J_top | (A) pairs | (B) enumeration | (C) runs | differences | J1 | J1' | two-point j (largest) |
|---|---|---|---|---|---|---|---|---|---|
| 7 | 35 | 1805 | 17 | 17 | 17 | 0 | 7 (0.200 P) | 1 | none |
| 11 | 385 | 202,976 | 329 | 329 | 329 | 0 | 71 (0.184 P) | 8 | 1 (j = 0) |
| 13 | 5005 | 26,493,976 | 4594 | 4594 | 4594 | 0 | 924 (0.185 P) | 105 | 8 (j = 426) |

- Near-square law: no two-point j at or above J1, none with j != 0 mod 3 at or above J1' (s = 13: the largest
  two-point j with j != 0 mod 3 is j = 1): 0 exceptions.
- Residue rules (parity and u mod 4; j mod 4 and u mod 8; j mod 3 and the member; j = 0 mod p and -u a residue):
  0 exceptions at every scale.
- Fractional-part form: | |a - alpha_j|(sqrt Q_j + y) - |u| | at most 2.0e-7; |a - alpha_j| at most 0.88.
- Runs: in every run the u steps are multiples of 2a (s = 13: a = 17, I_a of 883 j at j_a = 26,493,534.4, 176
  landing; a = 19, 790 j, 157 landing; ...). Inside the I_a of admissible a, the j that do not land are cut by 3 | b
  (7747 at s = 13), a home row dividing b (6527), the partner member home-struck (4393), b < a (1).
- Shares over the points with j >= J1 (s = 13, 4451 points): j mod 2 0.508, 0.492; mod 3 0.492, 0.243, 0.264;
  mod 5 0.333, 0.165, 0.165, 0.168, 0.169; mod 7 0.162, 0.167, 0.140, 0.118, 0.123, 0.123, 0.168; mod 17 within
  0.055..0.064 (1/17 = 0.059); mod 19 within 0.045..0.058 (0.053).
Scorecard: (A) = (B) = (C), 0 differences: holds. Near-square law, 0 exceptions: holds. "Largest two-point j in
[J1/10, J1]": holds at s = 13 (426 against 92.4..924), FALSE AS STATED at s = 7 (none) and s = 11 (only j = 0).
Residue rules: hold. Fractional form: holds. Shares: mod 2, mod 3, mod 17, mod 19 hold; mod 5 and mod 7 FALSE AS
STATED (s = 13, j = 0 mod 5: 0.333 against 0.25; mod 7 class 3: 0.118 against 0.139).

The mechanism of the miss (child R.9.4.5.2, the class weights). A point strikes a home-open column only when the
partner member is home-open too: u -+ 2 != 0 mod p (upper member u = 6i + 1 has partner u - 2, lower u = 6i - 1 has
partner u + 2). With u = j^2 - y^2 mod p, the weight of the class j mod p is the number of y mod p with u != 0 and the
partner != 0: upper w(0) = p - 2 - L(-2), w(j) = p - 3 - L(j^2 - 2); lower w(0) = p - 2 - L(2), w(j) =
p - 3 - L(j^2 + 2) (L(0) = 0), each summing to (p - 1)(p - 2). With upper and lower in equal parts the shares are:
p = 5: 0.333 at 0, 0.167 elsewhere; p = 7: 0.167, 0.167, 0.133, 0.117, 0.117, 0.133, 0.167 (s = 13 measured above).

## T3 (pre-registered): the partner-corrected class weights

Prediction: the shares of j mod p over the points with j >= J1 equal (w_up + w_lo)/(2 (p - 1)(p - 2)):
- s = 13, the fresh moduli p = 11, 13: max deviation at most 0.02;
- s = 17, p = 5, 7, 11, 13, 17: max deviation at most 0.01;
together with the T2 predictions at s = 17 (A = B = C with 86,675 points; the law; the residue rules; mod 3 within
0.01 of 0.50, 0.25, 0.25; mod 2 within 0.02 of 0.5; mod 19 and mod 23 within 0.01 of 1/p).
Weights: p = 11: 0.100, 0.089, 0.100, 0.094, 0.089, 0.078, 0.078, 0.089, 0.094, 0.100, 0.089; p = 13: 0.091, 0.068,
0.083, 0.083, 0.076, 0.068, 0.076, 0.076, 0.068, 0.076, 0.083, 0.083, 0.068; p = 17: between 0.056 and 0.063.
Refuted by: a deviation above its bound.

## T3 results

- s = 13, fresh moduli: max deviation from the partner-corrected weights 0.0063 (p = 11) and 0.0054 (p = 13), within
  0.02: holds. (At the moduli the correction was read from: p = 5, 0.0020; p = 7, 0.0106.)
- s = 17: the run (`session29.py t2 17`, background) was stopped by the system for low memory before it printed its
  first line; not restarted. The T2 and T3 predictions at s = 17 are untested. If run, in the foreground, the j range
  (P, J_top] (J_top about 6.9e9) in segments, each segment's points streamed to disk.

## Laws (register)

- PBm (PROVED). Parabola j hits mod m the translate c_j - Sq_m (|Sq_m| classes for every j); mod a home row p exactly
  (p - 1)/2 of the p - 1 home-open classes. A member N is reachable by (p + (N/p))/2 classes of j mod an odd prime p
  not dividing N, by all p when p | N; prime powers by the Hensel formula. Checked: 0 exceptions (951 residues).
- NS (PROVED). For Q_j > (1.5P - 2)^2 + 3P - 2 (j >= J1, J1 = 0.184..0.200 P at s = 7..13) parabola j has at most one
  point; for j != 0 mod 3 already when Q_j > ((6P - 40)/12)^2 + 3P - 2. Every point is u = a b - 36P^2 with a = x - y
  odd and j in I_a, centred at (6P - a)^2/(2a), length (3P - 2)/a; for j >= J1 the landing j are the runs of the
  admissible a, u stepping by 2a. Fractional form: |a - alpha_j| (sqrt Q_j + y) = |u|.
- RR (PROVED). j odd iff u = 1 mod 4; u = 7 mod 8 iff j = 0 mod 4, u = 3 mod 8 iff j = 2 mod 4; lower members only
  on j = 0 mod 3, upper members only on j != 0 mod 3; j = 0 mod p (home row) forces -u a residue mod p.
- CW (PROVED by count; MEASURED at s = 13, deviation at most 0.011). The share of j = r mod a home row p among the
  points is (w_up(r) + w_lo(r))/(2(p - 1)(p - 2)), the weights set by the member and its partner both home-open.

## What the two items show

Item 1. Mod m the family is uniform: every parabola hits half the home-open classes of each home row, and a column
sees (p + L)/2 classes of j. Ranked by that sieve, the twins sit at the overall share (s = 17: every decile 0.83..1.18
of it). The sieve on j by small moduli carries no mark of the twins; what selects them sits in the window
|Q_j - y^2| <= 3P - 2, the real-number part of the family.
Item 2. Above J1 (about 0.185P) the family is the row field read along j: one point per j, and the points come in
runs, one run per admissible a, at j_a = (6P - a)^2/(2a), the run of a being the strikes of a on the period with u
stepping by 2a. The parabola coordinate at large j is a re-indexing of the small rows. New structure lives below J1,
where one parabola carries several points: u = Q_j - y^2 for consecutive admissible y, a quadratic sequence of struck
columns (the band rows above about 4.6P, bundled).

## Next

R.9.4 stays OPEN. In run form: for every prime s >= 7, some non-SD home-open column has neither member on any point
of the family 0 <= j <= J_top. Next construction: the small-j bundles. For j < J1 the struck columns of parabola j are
u = Q_j - y^2 over the admissible y of its window, consecutive differences at least 4y + 4 (12y + 36 for j != 0 mod
3); for s = 7..17, the columns no parabola j < J1 reaches, built as the complement of these quadratic sequences, and
the exact rule for which columns one parabola skips between two consecutive points.
