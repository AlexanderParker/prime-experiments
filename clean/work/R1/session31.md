# Session 31: the gap-k law, and the lower member next to a struck upper member

Parent: R.9.4.6 (session 30). Session 30 checked by the owner (candidates, kept points, j = 0 points, doubly struck
columns, M6, no adjacent-parabola column, both-top columns 0 / 4 / 21 / 283 with nearest gaps 25 / 17 / 125; the Lean
file rebuilt alone, 18 theorems, standard axioms). The cut split d = 0 / d = -2j was attributed prime by prime; the
order is now stated in session30.md (the owner's order reproduced exactly). Runs in the foreground only.

Notation. P = P_s, W = 3P - 2. A column's upper member u+ = 6i + 1 lies on parabola j at y, its lower member
u- = u+ - 2 on parabola j' at y'; x = 6P + j, z = 6P + j' (x' in session 30), a = x - y, a' = z - y'. Top row: a > 3P - 2.
k = j - j', t = y - y'.

## Item 1. The gap-k law (PROVED)

(G0) Relation. u+ - u- = 2 gives Q_j - Q_(j') - (y^2 - y'^2) = 2, Q_j - Q_(j') = k(12P + j + j'), so
  t (y + y') = k (12P + j + j') - 2.
By M6, k = 1 or 5 mod 6. The right side is odd (k odd), so t and y + y' are odd; t and k have one sign (the right side
has the sign of k since 12P + j + j' > 2); gcd(t, k) = 1 (a common odd g divides k and t, and g | (k^2 - t^2)/2, so
k z = 1 mod g below, impossible unless g = 1); t = k would make a' = 1 (|k| = 1) or be non-integral, t = -k would make
b = b'; and |t| > |k| (below).
(G1) The lower point in z. y + y' = (k (2z + k) - 2)/t, so y' = (2 k z + m)/(2 t) with m = k^2 - t^2 - 2 (even), and
u- = z^2 - 36P^2 - y'^2 = F(z)/(4 t^2), F(z) = 4 (t^2 - k^2) z^2 - 4 k m z - m^2 - 144 t^2 P^2.
Integrality: y' is an integer iff k z = -m/2 mod t: one class C(k, t) of z mod |t|.
(G2) Step bound. On C(k, t), z -> z + |t| moves u- by Delta = [(t^2 - k^2)(2z + |t|) - k m]/|t|. For k, t > 0:
-k m = k (t^2 - k^2 + 2) > 0 and Delta > 2z (t^2 - k^2)/t; for k, t < 0: Delta = [(t^2 - k^2)(2z + |t| - |k|) - 2|k|]/|t|.
As t, k are odd, coprime, of one sign and |t| != |k|, t^2 - k^2 = (|t| - |k|)(|t| + |k|) >= 2(|t| + |k|) > 2|t|, so
Delta > 4z >= 24P > 2W in both cases, and F is increasing for z >= 6P. Hence at most one column per (k, t).
(F needs t^2 > k^2 to have a root z >= 6P: with t^2 < k^2 the leading coefficient is negative and y' > z.)
(G3) Landing rule, closed form. The positive root of F is
  z* = (k m + |t| sqrt(m^2 + 144 (t^2 - k^2) P^2)) / (2 (t^2 - k^2)),
so the lower parabola sits at j' = z* - 6P, about 6P (|t|/sqrt(t^2 - k^2) - 1), about 3P k^2/t^2 for |t| >> |k|
(AB: k = 1, j' about 3P/t^2), and the lower factor at a' about 6P sqrt((|t| - |k|)/(|t| + |k|)). The unique candidate
of (k, t) is the z0 in C(k, t) nearest z*; it lands iff |F(z0)| <= 4 t^2 W, to first order
  |z0 - z*| <= W t^2 / (2 (t^2 - k^2) z*), about |t| / (4 sqrt(t^2 - k^2)),
together with u- = 5 mod 6 and the home conditions of both members.
Both members on top rows forces j, j' <= 1.5P + 1, so z* in [6P, 7.5P + 1], |t| >= about 1.67 |k|, and y >= 0 gives
t^2 <= 2|k| z + k^2.

### T1 (pre-registered)
Build from (k, t) alone (`session31.py t1`, compiled loop): every odd k = +-1 mod 6 with |k| <= 1.5P + 2, every odd t
of the sign of k with |k| < |t| <= sqrt(2|k|(7.5P + 2) + k^2 + 2) + 2, z in {floor z*, floor z* + 1}; keep the point
when y' is integral, j, j', y, y' >= 0, |u-|, |u+| <= W, u+ = 1 mod 6, both members prime to P, a > 3P - 2 and
a' > 3P - 2. Compare the triples (u+, j, j') with those of the factor pairs (`s30_pts_<s>.csv`) on top rows.
Predictions, s = 7, 11, 13, 17: 0 differences; columns 0, 4, 21, 283; for every built point
|z0 - z*| 4 sqrt(t^2 - k^2)/|t| <= 1.05 and |t| >= 1.6 |k|; no (k, t) carries two points.
Refuted by: a difference (fault in G0..G3 or the code).

## Item 2. The lower member next to an upper top strike

(L1) Exact form (PROVED). Fix an upper top strike: row a = 6P - d on parabola j, y = j + d, u+ = 2ja - d^2. The lower
member u- = u+ - 2 lies on parabola j - k at y' iff
  y'^2 = y^2 - M(k, j),  M(k, j) = k (12P + 2j - k) - 2,
(from y'^2 = Q_(j-k) - u+ + 2). So with t = y - y': t (2y - t) = M(k, j). The top rows that can strike u- are exactly
  a' = a + t - k, for the admissible gaps k (odd, k = j mod 3, 0 <= j - k <= 1.5P + 1) at which y^2 - M(k, j) is a
  perfect square (y - t)^2, with 3P - 2 < a' and j - k >= 0.
M(k, j) depends on (P, j, k) only: every column of parabola j meets the same numbers, and per (j, k) the columns with
the lower member on parabola j - k are at most one per divisor pair of M(k, j) (y = (t + M/t)/2).
(L2) The class of k (PROVED). The upper strike has y = 0 mod 3 (d = -j mod 3). For j odd, y is even and
t (2y - t) = 2y - 1 mod 8 (t odd), while M(k, j) = 1 + 2jk mod 8 (12P = 4 mod 8): so k = j (y - 1) mod 4. For j even
no condition mod 4. So k runs over one class mod 12 (j odd) or mod 6 (j even).
(L3) The near side (PROVED). A top row a' > a on the lower member has k > 0 (j' < j, the lower factor nearer 6P), so
k in K+(j, y) = {1 <= k <= j in the class of L2}. K+ is empty exactly for j = 2, and for j = 1 or 5 with y = 0 mod 4:
then no top row above a strikes the lower member. For j = 1 (y = 2 mod 4) the near side is the single gap k = 1, the
lower member on parabola 0 (an SD value), with t (2y - t) = 12P - 1: a divisor of the fixed number 12P - 1. For j = 5
(y = 2 mod 4) it is k = 5 with M = 60P + 23.
(L4) The far side (k < 0, a' < a, j' > j) has about (1.5P - j)/12 admissible gaps, each a test of y^2 - M(k, j) for a
square.

### T2 (pre-registered)
For every upper top strike of the factor pairs at s = 7, 11, 13, 17 (`session31.py t2`):
- the top rows on the lower member found by L1 (all admissible k, square test, a' top) equal those of the factor
  pairs: 0 differences; both-top columns 0, 4, 21, 283;
- L2: every both-top pair with j odd has k = j (y - 1) mod 4: 0 exceptions;
- L3: strikes with K+ empty have no lower top row above a: 0 exceptions (count of such strikes reported);
- the residue sieve: for each strike, the admissible k with y^2 - M(k, j) a square mod 16, 9 and p^2 for every home
  row p; prediction: at s = 13 and 17 every strike keeps at least one k (no residue condition on (j, d, P) alone
  forces the miss of the lower member there); s = 7, 11 reported.
Refuted by: a difference or exception; at s = 13 or 17 a strike with no surviving k (then that residue condition is
an exact miss condition, opened next as its own node).

## T1 results (`session31.py t1`, numba loop over all (k, t))

| s | P | (k, t) pairs scanned (one sign) | built triples (u+, j, j') | columns | factor-pair triples | differences | (k, t) with two points | max of z-offset ratio | min abs(t/k) |
|---|---|---|---|---|---|---|---|---|---|
| 7 | 35 | 810 | 0 | 0 | 0 | 0 | 0 | - | - |
| 11 | 385 | 93,299 | 4 | 4 | 4 | 0 | 0 | 0.727 | 1.943 |
| 13 | 5005 | 15,696,783 | 25 | 21 | 25 | 0 | 0 | 0.952 | 1.839 |
| 17 | 85,085 | 4,534,743,118 | 333 | 283 | 333 | 0 | 0 | 0.997 | 1.692 |

(z-offset ratio = |z0 - z*| 4 sqrt(t^2 - k^2)/|t|, the first-order landing width being 1.)
- The both-top columns 0, 4, 21, 283 are built from (k, t) alone, with every pair (j, j') on them: 0 differences.
- Every built point has j' = z* - 6P within 0.3 (s = 17: (k, t) = (-119,587, -306,767), j' = 124,479, z* - 6P =
  124,479.3). The short form 6P(|t|/sqrt(t^2 - k^2) - 1) drops m^2 against 144 (t^2 - k^2) P^2 and is off when |t| is
  of the order of P (43,858 against 124,479 there); the closed form z* is the landing rule.
Scorecard: 0 differences, ratio at most 1.05 (0.997), |t| >= 1.6 |k| (1.692), one point per (k, t): hold.

## T2 results (`session31.py t2`)

| s | upper top strikes (u+, j) | lower top rows found by L1 | factor pairs | differences | L2 exceptions | strikes with K+ empty | L3 exceptions | residue survivors per strike: min, 10%, median | strikes with 0 survivors |
|---|---|---|---|---|---|---|---|---|---|
| 7 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0, 0, 0 | 1 |
| 11 | 18 | 4 | 4 | 0 | 0 | 2 | 0 | 1, 1, 2 | 0 |
| 13 | 190 | 25 | 25 | 0 | 0 | 2 | 0 | 5, 9, 13 | 0 |
| 17 | 2727 | 333 | 333 | 0 | 0 | 7 | 0 | 48, 70, 95 | 0 |

(A member with two top factor pairs counts once per pair: 2727 strikes on the upper members at s = 17.)
- L1: the top rows on the lower member, found from the square tests y^2 - M(k, j) over the admissible gaps alone,
  are exactly those of the factor pairs: 0 differences.
- L2: k = j (y - 1) mod 4 on every both-top pair with j odd: 0 exceptions.
- L3: the strikes with an empty near side (j = 2, or j = 1, 5 with y = 0 mod 4) are 0, 2, 2, 7; none has a lower top
  row above a: 0 exceptions.
- Residue sieve (k = j (y - 1) mod 4 and y^2 - M(k, j) a square mod 16, 9 and p^2 for the home rows): at s = 7 the
  single upper top strike keeps no gap, so there residues alone force its lower member free of top rows; at s = 11,
  13, 17 every strike keeps at least 1, 5, 48 gaps.
Scorecard: 0 differences, L2 and L3 0 exceptions: hold. "At s = 13 and 17 every strike keeps a gap": holds.

## Where the part stands

The lower member next to an upper top strike (j, d), y = j + d, is free of top rows exactly when no admissible gap k
(odd, k = j mod 3, k = j (y - 1) mod 4 for j odd, 0 <= j - k <= 1.5P + 1) makes y^2 - M(k, j) a perfect square with
the factor a + t - k above 3P - 2, M(k, j) = k(12P + 2j - k) - 2 (PROVED; 0 differences at s = 7..17). The numbers
M(k, j) belong to the parabola, not to the column: all columns of parabola j meet the same list, and a gap k reaches a
column of parabola j only at y = (t + M(k, j)/t)/2 for a divisor t of M(k, j). Conditions on (j, d, P) that force the
miss: the near side is empty for j = 2 and for j = 1, 5 with y = 0 mod 4 (PROVED, 0 exceptions); the residues of the
square tests empty the whole list only at s = 7 (one strike), and leave at least 48 gaps per strike at s = 17.

## Next

R.9.4 stays OPEN. In this part, OPEN: a condition on (j, d, P) under which no top row strikes the lower member next to
an upper top strike, for every s. Next construction: per parabola j, the set S_j = union over the admissible k of
{(t + M(k, j)/t)/2 : t | M(k, j), t odd, t < sqrt M(k, j)} (with t < 0 on the far side), built from the divisors of the
numbers M(k, j) = x^2 - 2 - (x - k)^2 alone (x = 6P + j), against the bundle's y-set Y_j = {j + d : d admissible}; the
joint miss of the part is Y_j minus S_j. Build both at s = 7..17 and compare with the factor pairs; then the rule for
t | M(k, j) in k: (x - k)^2 = x^2 - 2 mod t, a quadratic condition on k mod t, solvable iff x^2 - 2 is a square mod t.
