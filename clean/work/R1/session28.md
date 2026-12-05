# Session 28: Y2, the band parabolas at the centres (6 P_s)^2

Parent: R.9.4.3 (protocol round 2). Y4 not run (owner: it repeats the ladder of sessions 10-11). The record's
construction (`proofs/fields_construction.md`, parts Q, R, S, T): in the range (g^2, g'^2) a gear h above sqrt(g),
g = q h + r, first strikes above the square at e = s h - r^2, a downward parabola in h within the band of quotient q;
the structures applied in order (small wheel 5..13, middle gears 17..sqrt(g), bands, the newest gear g) remove, pooled
over g in [200, 2000], 70.3%, then 37.7% of the rest, then 78.4% of the rest; "the band parabolas remove 78%, and what
they leave is a twin 997 times in 1000" (at g = 101; pooled 99.7%, the rest struck by g itself).

## Parabola form (PROVED)

Centre X0 = 36 P^2 (P = P_s), member N = X0 + u, u = 6i +- 1, |u| <= 3P. For a factor pair N = a b, 2 <= a <= b (a, b odd):
N = ((a + b)/2)^2 - ((b - a)/2)^2 = (6P + j)^2 - y^2 with j = (a + b)/2 - 6P and y = (b - a)/2, so
u = j (12P + j) - y^2.
- j >= 0: (a + b)/2 >= sqrt(N) > 6P - 1 (N >= X0 - 3P > (6P - 1)^2), and (a + b)/2 is an integer.
- j = 0 exactly when y^2 = -u: the SD columns (u = -a^2 with the factor 6P - y).
- j as a function of a: j(a) = (a + N/a)/2 - 6P = (6P - a)^2/(2a) + u/(2a), decreasing in a on [2, sqrt(N)]; so the
  factor pair with the smallest j is the one with the largest a <= sqrt(N) (the pair nearest 6P). A row near 6P
  (a = 6P - D) gives j about D^2/(12P), small; the rows just above s give j about 18 P^2/a, the largest.
- Band edges: a = 6P/q gives j = 3P (q - 1)^2/q (+ u q/(12P)): band q = 1 (a > 3P) is j < 1.5P, q = 2 is up to 4P,
  q = 3 up to 6.75P, ...

## T1 (pre-registered): the parabola form and the band shares, s = 7, 11, 13, 17, 19

For every member of the home-open columns of the period (SD included for the j = 0 check): its factorisation from
the rows s < k <= 6P + 1 (strided marking, exponents by trial, the cofactor prime), its factor pair with the largest
a <= sqrt(N), and j_min = j(a). A column's j_min is the smaller over its two members (infinite for a twin).
Predictions.
- The identity u = j(12P + j) - y^2 for every factor pair: 0 mismatches; j_min = 0 exactly at the SD columns.
- The record's structures at the centre (home rows = the small wheel, removed by taking home-open columns): the middle
  rows s < k <= sqrt(6P) leave a share L of the non-SD home-open columns; the band rows sqrt(6P) < k <= 6P + 1 then
  remove 65% to 85% of what is left at s = 13, 17, 19 (record: 78.4%); what both leave is a twin at every column
  (the rows reach the root; here no newest gear stands outside).
- As J grows over the band edges 0, 1.5P, 4P, 6.75P, ..., the columns whose j_min exceeds J shrink and the twin share
  among them rises monotonically to 1 at the largest j_min of the period.
Refuted by: a mismatch; a band share outside [0.65, 0.85]; a non-monotone twin share.

## T2 (pre-registered): condition X in parabola form, s = 11, 13, 17

Statement (PROVED). For a composite member N the smallest j over its factor pairs is j_min(N) = (a* + N/a*)/2 - 6P,
with a* the largest divisor of N at most sqrt(N) (j(a) decreasing on [2, sqrt(N)]). The band of the member is the q
with 6P/(q + 1) < a* <= 6P/q. A column is reached only by parabolas with j > J exactly when each of its composite
members has a* below the root a(J) of j(a) = J.
Rule to test (which columns only large j can reach): a column with j_min beyond the first band (q >= 2, a* <= 3P) has
composite members whose divisors avoid (3P, sqrt N]; for a member with two prime factors k <= p this is k <= 3P, and a
member with three or more prime factors has a divisor in (3P, sqrt N] unless its smallest prime factor is small.
Predictions.
- j_min from a* equals the minimum of j over all factor pairs: 0 mismatches (every composite member, s = 11, 13, 17).
- Among the struck columns with band q >= 4 (a* <= 1.5P), at least 85% have every composite member a product k p of
  two primes; among those of band q = 1, under 60%.
- For each twin, the nearest parabola point over j < 1.5P (the (j, y) with j(12P + j) - y^2 closest to u or u + 2,
  6P + j - y >= 2) lies at distance >= 1 (a twin member is on no parabola), and the distances of twins' members are
  distributed as those of the prime members of struck columns (median within a factor 1.5).
Refuted by: a mismatch; a share outside its bound.

## T1 results (`session28.py t1 7,11,13,17`)

The run at s = 19 was stopped by the system for low memory (background, about 757,000 members with their factor
lists); not restarted. Results for s = 7, 11, 13, 17:

| s | factor pairs checked | identity mismatches | SD columns with j_min = 0 | non-SD home-open | middle rows leave | band rows remove of that | left by both | twins |
|---|---|---|---|---|---|---|---|---|
| 7 | 17 | 0 | 1 | 14 | 10 (0.714) | 6 (0.600) | 4 | 4 |
| 11 | 329 | 0 | 5 | 130 | 62 (0.477) | 48 (0.774) | 14 | 14 |
| 13 | 4594 | 0 | 17 | 1468 | 471 (0.321) | 380 (0.807) | 91 | 91 |
| 17 | 86,675 | 0 | 54 | 22,221 | 4869 (0.219) | 3867 (0.794) | 1002 | 1002 |

- j_min = 0 at exactly the SD columns among the home-open ones (0 mismatches). (The script's printed SD count
  (1, 7, 25, 92) includes SD values of a whose column is not home-open; among home-open columns they are 1, 5, 17, 54.)
- The band rows (sqrt(6P) < k <= 6P + 1) remove 0.774, 0.807, 0.794 of what the middle rows leave at s = 11, 13, 17
  (record: 0.784 at the ranges (g^2, g'^2)); what middle and band rows leave is a twin at every column (the rows
  reach the root).
- The j curve (columns with j_min > J; twin share among them), J at the band edges in units of P:
  s = 17: J = 0: 22,221, 0.045; 1.5P: 17,436, 0.058; 4P: 15,155, 0.066; 6.75P: 13,693, 0.073; 9.6P: 12,610, 0.080;
  12.5P: 11,860, 0.085; ... 30.25P: 9748, 0.103; at the largest j_min (80,600.9 P): 1002, 1.000.
  s = 13: from 1468, 0.062 to 600, 0.152 at 30.25P, 1.000 at 5293.5P. Monotone at every scale.
- Struck columns by the band q of their nearest factor pair (s = 17): q = 1: 4785, 2: 2281, 3: 1462, 4: 1083, 5: 750,
  6: 531, 7: 405, 8: 388, 9: 303, 10: 261, 11: 224, 12: 180, the rest beyond.
Scorecard: identity and j = 0 at SD hold; band share in [0.65, 0.85] holds at 13 and 17 (s = 19 not reached); twin
share monotone holds.

Against the record. The record's 78% is reproduced at the centres: 77-81%. The record's "a twin 997 times in 1000" is
the share left after every gear below g, the rest struck by g itself; at the centre every row up to the root acts,
and what the middle and band rows leave is a twin at every column (1000 in 1000). The band rows (large a, small j)
are the parabolas near the centre; the rows just above s are the large j.

## T2 results (`session28.py t2`)

- j_min by a* (the largest divisor at most sqrt N) equals the minimum of j over all factor pairs: 0 mismatches at
  s = 11, 13, 17.
- Share of struck columns whose composite members are all semiprimes k p, by band q of the nearest pair:
  s = 11: q = 1: 0.276 (29), q = 2: 0.438, q = 3: 0.273, q >= 4: 0.817 (60);
  s = 13: 0.241 (340), 0.232, 0.193, 0.644 (772);
  s = 17: 0.127 (4785), 0.164, 0.148, 0.529 (12,691).
- Twins' members, nearest parabola point over j < 1.5P among member values (u' = +-1 mod 6; a first run counted even
  values, distance 1 trivially; corrected before the reading below): s = 11: min 4, median 6 (28 members) against
  prime members of struck columns min 2, median 12 (10 members); s = 13: min 4, median 6 (182) against min 2, median 6
  (112). Not run at s = 17 (the j loop over 1.5P = 127,628 values per member).
Scorecard: 0 mismatches holds; band q = 1 under 60% holds (0.276, 0.241, 0.127); "q >= 4 at least 85% semiprimes"
FALSE AS STATED (0.817, 0.644, 0.529); twins' distance medians within a factor 1.5: holds at s = 13 (6 against 6),
FALSE AS STATED at s = 11 (6 against 12, on 10 control members).

## Condition X in parabola form (item 3)

R.9.4 fails at s exactly when every non-SD home-open column has a member with a factor pair (a, b), 2 <= a, a, b
free of the rows <= s: a point (j, y) of the family u = j(12P + j) - y^2 at u = 6i +- 1. The nearest pair to 6P gives
j_min; the band rows give the small j, the rows just above s the large j. Which columns only large j reach (PROVED):
those whose composite members have every divisor below sqrt N under the root a(J) of j(a) = J, i.e. no divisor near
6P. Measured: these are semiprimes k p with a small k in 82%, 64%, 53% of band q >= 4 at s = 11, 13, 17, the share
falling with s; the rest have three or more prime factors and still no divisor near the root. A twin is the column
whose two members meet no point of the family; its nearest points (member values, j < 1.5P) sit at distance 4 to 6,
the adjacent columns' members.

## Next

R.9.4 stays OPEN. In parabola form: for every prime s >= 7, some non-SD home-open column of the period has neither
member on the family u = j(12P + j) - y^2 with 6P + j - y >= 2 and both factors free of the rows <= s. Next construction:
the family's points per j as a set of u: for each j the y range with |u| <= 3P is an interval of length about
3P/sqrt(12Pj); which j can reach a given column at all (the u values with u + y^2 = j(12P + j) solvable), proved from
the squares mod small numbers.
