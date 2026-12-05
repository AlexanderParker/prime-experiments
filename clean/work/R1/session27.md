# Session 27: the proof skeleton; unstick protocol, second round, on R.9.4

## Record

Session 26 checks out (owner): P_17 = 3 (mod 19), c_19 = 1, 18 and 3 non-squares mod 19; at s = 19, c_23 = 18 with
16 a square. The proposed test (the actual phase of every row at once) is not run: sessions 14, 17, 21, 23, 24, 25,
26 show one picture, the machine following the product over rows in every coordinate tried once each row's actual
phase is in place.

Item 1, the proof skeleton: `work/R1/skeleton.md` (kernel chains theorem by theorem, the open statement of each
chain, the wall map).

## Item 2: unstick protocol, second round, on R.9.4

Rule: no test compares counts against the product over rows. Every idea is a construction that forces an opening
at the centre (6 P_s)^2 for every s, or a mechanism no set of rows can defeat.

### Condition X (what R.9.4's failure at s requires)

Write X0 = (6 P_s)^2 and c_k = X0 mod k. R.9.4 fails at s exactly when every column i of the home period
(|i| <= (P_s - 1)/2, 6i +- 1 prime to P_s, i not an SD column) is struck at t = 1 by a row above s:

X(s): for every such i there are a prime k with s < k <= 6 P_s + 1 and e in {+1, -1} with
6i + e = -c_k (mod k) (and X0 + 6i + e != k).

In words: the residues of the single square X0 modulo the primes s < k <= 6 P_s + 1, each placed at the two
columns 6i = -c_k -+ 1 (mod k), together cover every home-open column of the period. (The SD columns are covered
by algebra; the home rows k <= s never strike a home-open column.)

### Candidates for Y (why X cannot hold)

- Y1, the universal island. A column i is an island of row k when -(6i + 1) and -(6i - 1) are each 0 or a
  non-square mod k (law I2 at a square centre): no square centre prime to k is struck there by k, whatever its
  phase. A home-open column that is an island of every row s < k <= 6 P_s + 1 is a twin at t = 1, by construction,
  and no set of phases can defeat it. Y1: such a column exists at every s.
  - Test 1a: for s = 7..19, the longest island run K(s): the largest K such that some home-open non-SD column of
    the period is an island of every row s < k <= K; against 6 P_s + 1.
  - Test 1b: for the column with the longest run, the row that ends it, and the residue class of that row mod
    4 |6i + e| that makes -(6i + e) a square (quadratic reciprocity), i.e. which class of primes defeats it.
- Y2, the square factorisation. Every composite member near X0 is a difference of squares (6 P_s + j)^2 - y^2 with
  j >= 0; j = 0 is SD. Y2: some home-open column has no member with a representation whose factors 6 P_s + j - y and
  6 P_s + j + y are both prime to P_s with j below a bound J(s) that the window forces.
  - Test 2a: for each composite member of the period, its j (from its smallest prime factor k: j = (k + N/k)/2 - 6 P_s),
    and the largest j over the window.
  - Test 2b: whether the columns with every member of large j are the twins' neighbours or spread.
- Y3, the scale orbit. By PX the phases of one row follow c_k(s') = s'^2 c_k(s) over the scales. Y3: no row's orbit
  of struck columns can keep pace with the home-open columns at every scale.
  - Test 3a: per row k, the orbit c_k(s) for s from 7 up to k and the struck columns' orbit u -> s'^2 u.
  - Test 3b: the fixed points of the orbit maps (u with s'^2 u = u mod k): columns a row strikes at two scales.

Strongest: Y1. It is the only candidate that names an object no phase can strike (an island is struck by no centre
of any square form), so its truth at every s would force the opening by construction, and its failure point is a
single row with an explicit residue class. Y2 restates primality of the members; Y3 compares coverings across scales.

## T1 (pre-registered): the universal island, s = 7, 11, 13, 17, 19

Statement (PROVED). A home-open non-SD column i of period s that is an island of every row s < k <= 6 P_s + 1 is a twin
at t = 1: each member X0 + 6i + e is below (6 P_s + 1)^2 and no row up to its root divides it (an island row k never
divides X0 + 6i + e, as that needs X0 = -(6i + e) mod k with X0 a nonzero square).
Test 1a and 1b as above.
Predictions.
- K(s) ends far below 6 P_s + 1 at every scale: K(s) is at most the 12th prime above s, against 6 P_s + 1 = 211,
  2311, 30,031, 510,511, 9,699,691.
- The row that ends the longest run lies in a class mod 4|6i + e| where -(6i + e) is a square, as quadratic
  reciprocity gives: 0 exceptions.
Refuted by: some column an island of every row s < k <= 6 P_s + 1 (then Y1 holds at that s, a twin by construction);
a breaking row outside the reciprocity classes (a code fault).

## T1 results (`session27.py`; log `s27_t1.out`)

| s | rows s < k <= 6 P_s + 1 | longest island run | ended by row | surviving column(s) at the end of the run | Legendre symbols of -(6i + 1), -(6i - 1) at the breaking row |
|---|---|---|---|---|---|
| 7 | 11 .. 211 | 11, 13 (2 rows) | 17 | i = -2 (constants 11, 13) | -1, +1 |
| 11 | 13 .. 2311 | 13 .. 19 (3 rows) | 23 | i = 80, 103 | +1, +1 (both) |
| 13 | 17 .. 30,031 | 17 .. 41 (7 rows) | 43 | i = 2075 | -1, +1 |
| 17 | 19 .. 510,511 | 19 .. 43 (7 rows) | 47 | i = -8927 | +1, -1 |
| 19 | 23 .. 9,699,691 | 23 .. 61 (10 rows) | 67 | i = -716,177 | +1, -1 |

- Every home-open non-SD column of every period is reached by some row at most 67: no universal island at s = 7..19.
  Y1 is FALSE AS STATED at each of these scales (instances: the breaking rows 17, 23, 43, 47, 67 above).
- The breaking rows agree with quadratic reciprocity (the Legendre symbol computed through the Jacobi symbol of
  the row modulo the odd part of the constant): 0 mismatches. As each row is far below 4|6i +- 1| (the constants
  are about 3 P_s), each breaking row is its own class mod 4|6i +- 1|, and reciprocity reads the breaking condition as
  the row's residue modulo the constant.
Scorecard: K(s) at most the 12th prime above s holds (2, 3, 7, 7, 10 rows); reciprocity 0 mismatches holds.

What the run shows. An island needs -(6i + 1) and -(6i - 1) to be non-squares modulo every row from s up to the
root 6 P_s + 1, about 2 |6i +- 1|; the islands of a period end within 2 to 10 rows. Prior art in one line: the least
prime k for which a given -A is a square mod k is far below |A| for large |A| (Linnik and Vinogradov), so the run
ends near the start at every large scale. Y1 cannot carry R.9.4: no column of the period is out of reach of the rows;
every column is reachable, and the opening has to come from the actual phases c_k = (6 P_s)^2 mod k.

## Where the shadow points

The phases themselves are structured: for a row k in (6 P_s/(m + 1), 6 P_s/m], 6 P_s mod k = 6 P_s - m k, so
c_k = (6 P_s - m k)^2 (the level law of R.8.1.8 at the centre M = 6 P_s). For the band m = 1 (k > 3 P_s) write
D = 6 P_s - k: row k strikes the window only at 6i = -D^2 -+ 1 + jk for small j; j = 0 with the lower member is
6i - 1 = -D^2, the SD column a = D (the factor M - a is the row itself). The band near the centre acts first through
SD. Condition X at the level of the band: which home-open columns the rows of each level m can reach at all
(|6i| <= 3 P_s against the multiples of k), and which only the low levels (small rows) can reach.

## Next

R.9.4 stays OPEN. Y2 and Y3 written, not run. Next construction: Y4, the levels of the centre. For each level m, the
columns of the period that a row of level m can strike at t = 1 (6i = -(6 P_s - m k)^2 -+ 1 + j k with |6i| <= 3 P_s),
proved from the phase (6 P_s - m k)^2; then the columns that only rows of the lowest levels can reach, and whether
that set can be emptied by the rows k <= sqrt(6 P_s) alone.
