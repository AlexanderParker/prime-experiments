# Session 30: the top rows as their own part (bundles below J1)

Parent: R.9.4.5 (session 29). Session 29 checked by the owner: s = 7, 11, 13 recounted from the factor pairs, and
s = 17 run from the factor pairs alone (86,675 points, J1 = 15,712, 114 two-point j with the largest 8790, none at or
above J1, residue rules 0 exceptions, CW deviations 0.0042, 0.0037, 0.0035, 0.0024 at p = 5, 7, 11, 13). The s = 17
items of T2/T3 are done and not rerun. Runs in the foreground only. R.9.4.5.1 stays open, not next (s = 17 flat).

Notation as session 29: P = P_s, W = 3P - 2, a member value u (odd, 3 not dividing u, |u| <= W) of a home-open column,
N = 36P^2 + u = a b with 2 <= a <= b, x = (a + b)/2 = 6P + j, y = (b - a)/2, Q_j = j(12P + j) = x^2 - 36P^2,
u = Q_j - y^2. J1 = the least j with 4 Q_j > (3P - 4)^2 + 12P - 8. Points: the factor pairs (A) of session 29,
written to `s30_pts_<s>.csv` by `session30.py pts` (one foreground run per s).

## Item 1. The dictionary threshold (PROVED)

With X1 = 6P + J1: j >= J1 iff a + N/a >= 2 X1 iff a^2 - 2 X1 a + N >= 0. As a <= sqrt N < X1, the larger root is
never reached, so j >= J1 iff a <= X1 - sqrt(X1^2 - N), and X1^2 - N = Q_(J1) - u. Hence

  a point has j < J1 exactly when a > a1(u) = 6P + J1 - sqrt(Q_(J1) - u).

a1(u) increases with u, over the band [a1(-W), a1(W)] of width about W / sqrt(Q_(J1)), about 2 (Q_(J1) is about
2.25 P^2), centred near 6P + 3P/16 - 1.5P, about 4.69P. The rows in the band are top rows (a > 3P - 2), each with at
most one point (TR below), so a u-free threshold a1 exists unless an odd row in the band carries its point on the
wrong side of a neighbour's.

### T1 (pre-registered)
- (1a) j < J1 iff a > a1(u), over every point of (A): 0 exceptions, s = 7, 11, 13, 17.
- (1b) a u-free a1 exists at each s (the largest a with j >= J1 is below the smallest a with j < J1), a1/P in
  [4.6, 4.8]; the band width a1(W) - a1(-W) in [1.5, 2.5].
Refuted by: an exception in (1a) (a code fault); a crossing in (1b) (then the threshold is u-dependent at that s,
and the dictionary is stated with a1(u) only).

## Item 2. The top-row law TR (PROVED)

(i) At most one strike. Let a be odd with 2a > 6P - 4 = 2W. Two members N, N' of the period divisible by a are odd,
so a | N - N' and 2 | N - N', hence 2a | N - N'; |N - N'| <= 2W < 2a, so N = N'.
(ii) The strike. With d = 6P - a (d odd, as a is odd and 6P even), a point of row a has b = 2x - a = 6P + 2j + d and
u = a b - 36P^2 = (6P - d)(6P + d + 2j) - 36P^2 = 2ja - d^2 = 12Pj - 2jd - d^2, with y = j + d. As j -> j + 1 moves u
by 2a > 2W, at most one j has |2ja - d^2| <= W: the nearest integer to d^2/(2a), if it lands.
(iii) The bundle of j. For fixed j, u(d) = 12Pj - 2jd - d^2 over the odd d; u(d) - u(d + 1) = 2(j + d) + 1, and over the
odd d u(d) - u(d + 2) = 4(j + d + 1). It is parabola j's point set restricted to the top rows, y = j + d.
(iv) Skip rule. For p a home row or p = 3: p | 6P, so a = -d and b = 2j + d mod p. The point (j, d) is a strike on the
home period iff
  d is odd, 1 <= d <= 3P + 1 (a > 3P - 2; d >= 1 as a <= sqrt N < 6P + 1), |12Pj - 2jd - d^2| <= W,
  d != 0 and d != -2j mod 3 and mod every home row p,
  and the partner member u - 2 (u = 1 mod 3, upper) or u + 2 (u = 2 mod 3, lower) is home-open.
The first two lines make u a member value prime to P (u = a b mod p), the third makes the column home-open.
(v) SD and the mod-3 split in the bundle picture. j = 0: the bundle is u = -d^2, the SD columns, the d free of the
home rows and of 3 (-2j = 0 coincides with 0, one condition per p), always the lower member. Mod 3, u = -d(2j + d):
for j = 0 mod 3 both d = 1, 2 survive and u = 2 mod 3 (lower members); for j != 0 mod 3 only d = -j survives (d = j is
-2j mod 3), u = j^2 = 1 mod 3 (upper members), and the surviving d step by 6, u by 12(j + d + 3).

### T2 (pre-registered)
Build the top points from (iv) alone (no factoring): for each odd d in [1, 3P + 1], j = round(d^2/(2(6P - d))),
keep the point when every condition of (iv) holds. Compare with the points of (A) with a > 3P - 2.
Predictions, s = 7, 11, 13, 17:
- the two sets are equal: 0 differences;
- in (A) every a > 3P - 2 carries at most one point: 0 exceptions;
- the bundle j = 0 is exactly the SD columns with their SD factor (a = 6P - d);
- bundles j = 0 mod 3 carry only lower members, j != 0 mod 3 only upper members with d = -j mod 3: 0 exceptions.
Also reported: the cuts by reason (d = 0 mod p, d = -2j mod p, partner home-struck) and the number of top points.
Refuted by: any difference or exception (a fault in TR or the code).

## Item 3. Two parabolas at one column (PROVED)

A column whose two members are both struck has its upper member u+ on a parabola j and its lower member u- = u+ - 2
on a parabola j'. By RR: j != 0 = j' mod 3, and u+ = 1 mod 4 iff j odd while u- = u+ - 2 has the other class mod 4, so
j and j' have opposite parity: j - j' = 1 or 5 mod 6. No parabola strikes both members of a column.

Adjacent parabolas (AB). Let parabolas j and j + 1 strike the two members of one column at y and y'. Then j != 1 mod 3
(else both strike upper members), and
- j = 0 mod 3: parabola j holds the lower member, y'^2 - y^2 = Q_(j+1) - Q_j - 2 = 12P + 2j - 1;
- j = 2 mod 3: parabola j holds the upper member, y'^2 - y^2 = 12P + 2j + 3.
So t = y' - y is odd and t (2y + t) = 12P + 2j + c, c = -1 or 3. t = 1 gives y' = 6P + j + (c + 1)/2, a' = x' - y' =
(1 - c)/2 in {1, -1}: excluded (a >= 2). So t >= 3, and y = ((12P + 2j + c)/t - t)/2 fixes j mod t. At most one j per
(t, c): on the class of j mod t, j -> j + t moves u = Q_j - y^2 by (12P + 2j)(t - 1/t) + t^2 + t - 1 - c/t, at least
32P/3 > 2W for t >= 3. As y >= 0 needs t^2 <= 12P + 2j + c, the columns struck in both members by two adjacent
parabolas number at most 2 per odd t in [3, about sqrt(12P)], and the list is built from (t, c) alone: for each odd t
and c, the j in the class mod t and the class mod 3 with |Q_j - y^2| <= W, then the home conditions.
This is a statement about the image of the family that a product over rows does not carry: two adjacent parabolas
meet at one column only through a factorisation t (2y + t) of the third number 12P + 2j + c, at most once per t.

### T3 (pre-registered)
From (A): the columns with both members struck, and for each such column the set of pairs (j, j') (upper on j, lower
on j'). Predictions, s = 7, 11, 13, 17:
- j - j' = 1 or 5 mod 6 for every pair: 0 exceptions;
- the adjacent pairs |j - j'| = 1 never have the smaller index = 1 mod 3; their t is odd, >= 3, with the relation
  above: 0 exceptions; at most one column per (t, c): 0 exceptions;
- the list built from (t, c) alone equals the adjacent-pair list from (A): 0 differences;
- the adjacent pairs are rare: at most 2 sqrt(12P) columns, and fewer than 1% of the doubly struck columns at s = 13
  and s = 17.
Also reported: the same restricted to top points (both members on top rows), and the distribution of |j - j'| there.
Refuted by: any exception or difference; a share at or above 1%.

## Item 4 (formalisation)
`C:/dev/primes/proofs/ParabolaBundles.lean`: the dictionary identity, the at-most-one-point law above B1, the residue
rules mod 4, 8, 3, and TR (at most one strike; the bundle formula; the skip rule mod p). Built alone from the proofs
directory with --threads=1; axioms printed.

## T1 results (`session30.py t1`)

| s | P | J1 | points | (1a) exceptions | largest a with j >= J1 | smallest a with j < J1 | band a1(-W)..a1(W) | width |
|---|---|---|---|---|---|---|---|---|
| 7 | 35 | 7 | 17 | 0 | 163 (4.657 P) | 209 (5.971 P) | 161.39..163.28 (4.611..4.665 P) | 1.884 |
| 11 | 385 | 71 | 329 | 0 | 1783 (4.631 P) | 1807 (4.694 P) | 1802.89..1804.89 (4.683..4.688 P) | 1.998 |
| 13 | 5005 | 924 | 4594 | 0 | 23,407 (4.677 P) | 23,503 (4.696 P) | 23,446.39..23,448.39 (4.6846..4.6850 P) | 2.000 |
| 17 | 85,085 | 15,712 | 86,675 | 0 | 398,561 (4.6843 P) | 398,653 (4.6853 P) | 398,592.11..398,594.11 (4.6846..4.6847 P) | 2.000 |

- (1a) j < J1 iff a > 6P + J1 - sqrt(Q_(J1) - u): 0 exceptions at every scale.
- (1b) a u-free a1 exists at every scale: any a1 between the two columns above; the band holds one point at s = 7
  (a = 163, j = 7, on the j >= J1 side) and none at s = 11, 13, 17.
- The limit. Q_(J1) is about 2.25 P^2, so 6P + J1 is about sqrt(38.25) P: J1/P tends to (sqrt 153 - 12)/2 = 0.18466
  and a1/P to (sqrt 153 - 3)/2 = 4.68466 (s = 17: 0.18466 and 4.6846).
Scorecard: (1a) holds; (1b) holds (a1/P 4.61..4.69, in [4.6, 4.8]; widths 1.88..2.00, in [1.5, 2.5]).

## T2 results (`session30.py t2`)

| s | top candidates (window lands) | cut: d = 0 mod p | cut: d = -2j mod p | cut: partner | built | (A) top points | differences | top rows with 2+ points |
|---|---|---|---|---|---|---|---|---|
| 7 | 34 | 18 | 8 | 4 | 4 | 4 | 0 | 0 |
| 11 | 402 | 194 | 136 | 33 | 39 | 39 | 0 | 0 |
| 13 | 5158 | 2546 | 1846 | 365 | 401 | 401 | 0 | 0 |
| 17 | 88,641 | 44,792 | 32,294 | 5980 | 5575 | 5575 | 0 | 0 |

(p runs over 3 and the home rows; a candidate is counted at its first failing condition.)
- The bundle j = 0 is exactly the SD columns: 1, 5, 17, 54 points, all u = -d^2, the same as the (A) points at j = 0.
- Mod-3 split: bundles j = 0 mod 3 carry only lower members, j != 0 mod 3 only upper members with d = -j mod 3:
  0 exceptions.
- Top bundles holding a point: 4, 35, 378, 5359; the largest top j is 27, 540, 7460, 127,580 (0.77, 1.40, 1.49,
  1.499 P; the top rows end at j = 1.5P).
Scorecard: every prediction holds, 0 exceptions.

## T3 results (`session30.py t3`; gates `session30_gate.py`, `session30_gate2.py`)

| s | doubly struck columns | pairs with j - j' not 1, 5 mod 6 | adjacent pairs from (A) | built from (t, c) | differences | both members on top rows |
|---|---|---|---|---|---|---|
| 7 | 2 | 0 | 0 | 0 | 0 | 0 |
| 11 | 70 | 0 | 0 | 0 | 0 | 4 |
| 13 | 833 | 0 | 0 | 0 | 0 | 21 |
| 17 | 13,731 | 0 | 0 | 0 | 0 | 283 |

- j - j' = 1 or 5 mod 6 on every pair of every doubly struck column: 0 exceptions.
- No column of the period at s = 7..17 has its two members on adjacent parabolas j, j + 1.
- Gate 1 (home conditions dropped, every member value of the window, members factored by trial): brute 0, built 0
  at s = 7, 11, 13. Gate 2: for each (t, c) the integral candidate nearest the root has max(|u|, |u'|)/W at least
  1.117 (s = 7, t = 7), 1.833 (s = 11), 2.493 (s = 13), 2.464 (s = 17, t = 5, j = 10,526); 12, 44, 164, 672 pairs
  (t, c). On the class of j mod 3t the candidate steps move u by about 12Pt, so each (t, c) offers one candidate whose
  distance is spread over about 6t window widths: the empty list is what the law AB gives at these sizes.
- Columns with both members on top rows: the smallest |j - j'| among their top pairs is 25 (s = 11), 17 (s = 13),
  125 (s = 17); listed: s = 13: 17, 41, 103, 163, 167, 365, ...; s = 17: 125, 241, 323, 449, 509, 529, ...
Scorecard: mod 6 rule holds; AB relation, t >= 3, one column per (t, c): hold (vacuously on (A), and the
construction equals (A)); fewer than 1% adjacent: holds (0%).

## T4 (pre-registered): the Lean file

`ParabolaBundles.lean` with: the dictionary identity (6P + j - y)(6P + j + y) - 36P^2 = j(12P + j) - y^2 and its
factor-pair form; parity step (same parity, y1 < y2 gives y1 + 2 <= y2); the at-most-one-point law
(4Q <= (3P - 4)^2 + 12P - 8 when two points of one parity sit in the window); residue rules mod 4, 8, 3 in ZMod
form and their integer corollaries (j odd iff u = 1 mod 4; u = 7 mod 8 gives j = 0 mod 4; u = 3 mod 8 gives j = 2 mod
4; u = 2 mod 3 gives j = 0 mod 3; u = 1 mod 3 gives j != 0 mod 3); TR (an odd a with W < a divides at most one odd
member of [C - W, C + W]; the strike j is unique; the bundle formula; the step 4(j + d + 1); the skip rule
p | 6P gives p | a iff p | d and p | b iff p | 2j + d).
Prediction: builds with --threads=1, every theorem with axioms among propext, Classical.choice, Quot.sound; no sorry.

## T4 results

`C:/dev/primes/proofs/ParabolaBundles.lean` (lakefile target `ParabolaBundles`, not default), built alone from the
proofs directory with `lake env lean --threads=1 ParabolaBundles.lean`: no errors, no sorry. Axioms:

| theorem | axioms |
|---|---|
| dictionary, step_two, tr_bundle, tr_skip | propext, Quot.sound |
| tr_step | propext |
| dictionary_pair, at_most_one, rr4, rr8, rr3, parity_of_u1, parity_of_u3, j_of_u7, j_of_u3, lower_member, upper_member, tr_one, tr_unique_j | propext, Classical.choice, Quot.sound |

Kernel names: `ParabolaBundles.dictionary`, `dictionary_pair` (the dictionary); `step_two`, `at_most_one` (NS);
`rr4`, `rr8`, `rr3` and `parity_of_u1`, `parity_of_u3`, `j_of_u7`, `j_of_u3`, `lower_member`, `upper_member` (RR);
`tr_one`, `tr_unique_j`, `tr_bundle`, `tr_step`, `tr_skip` (TR). The hypotheses the proofs use: `at_most_one` needs
only y1 >= 0 and y1 + 2 <= y2 (no primality, no size of P); `tr_one` needs a odd and W < a (no primality of a: a
composite top factor is covered); `rr8` needs P odd; `rr4` and `rr3` need nothing of P (12P = 0 mod 4 and mod 3).
Scorecard: holds.

## Laws (register)

- DT (PROVED; checked 0 exceptions, s = 7..17). A point has j < J1 iff a > 6P + J1 - sqrt(Q_(J1) - u); the band of
  a1(u) has width about 2, at a1/P -> (sqrt 153 - 3)/2 = 4.68466; a u-free threshold exists at s = 7..17.
- TR (PROVED, kernel `ParabolaBundles.tr_*`; checked against the factor pairs, 0 differences, s = 7..17). An odd row
  a > 3P - 2 strikes at most one member of the period, at u = 2ja - d^2 (d = 6P - a) for the unique j; the bundle of j
  is u(d) = 12Pj - 2jd - d^2, step 4(j + d + 1) over odd d; the point survives iff d != 0, -2j mod 3 and every home row
  and the partner member is home-open. Bundle j = 0 is SD; j != 0 mod 3 keeps the single class d = -j mod 3.
- M6 (PROVED from RR). If parabola j strikes the upper member of a column and j' the lower: j - j' = 1 or 5 mod 6.
  No parabola strikes both members of a column.
- AB (PROVED). Parabolas j, j + 1 strike the two members of one column only if j != 1 mod 3 and
  t (2y + t) = 12P + 2j + c (c = -1 for j = 0 mod 3, c = 3 for j = 2 mod 3), t = y' - y odd >= 3; at most one column
  per (t, c). At s = 7..17 no such column exists (factor pairs and the (t, c) construction agree, also with the home
  conditions dropped).

## Where the part stands

Below J1 (a > a1, about 4.685P) the points are the top rows, each striking at most once, at u = 2ja - d^2, laid out as
the bundles u(d) = 12Pj - 2jd - d^2. The skip rule of a bundle is d mod 3 and mod the home rows, plus the partner.
Two parabolas share a column only across j - j' = 1, 5 mod 6, and adjacent parabolas share one only through a
factorisation of 12P + 2j + c, at most once per t, and at s <= 17 never. Columns with both members on top rows: 0, 4,
21, 283, with the two parabolas at least 25, 17, 125 apart (s = 11, 13, 17).

## Next

R.9.4 stays OPEN (as session 29). In this part, OPEN: an exact pattern of columns that the top bundles never strike in
both members. Next construction: the law AB for every gap k = j - j' (k = 1, 5 mod 6 up to sign): both members on
parabolas j and j' = j - k iff t (y + y') = k (12P + j + j') - 2 with t = y - y'; prove the step bound per (k, t)
(at most one column per (k, t) when |t^2 - k^2| is large against t) and build the doubly struck top columns of
s = 7..17 from (k, t) alone (283 at s = 17), then read which (k, t) never occur.

## Note (session 31): attribution order of the T2 cuts

The T2 table counts a candidate at its first failing condition in this order: for p = 3, 5, 7, ..., s in turn,
first d = 0 mod p, then d = -2j mod p; the partner condition last. A candidate with d = -2j mod 3 and d = 0 mod 5 is
counted under "d = -2j". The owner's order (d = 0 mod any of 3 and the home rows first, then d = -2j mod any, then
the partner) gives 19 / 7, 231 / 99, 3204 / 1188, 56,678 / 20,408 at s = 7, 11, 13, 17 (recounted here, equal);
the sums and the partner counts are the same in both orders.
