# Session 21: the twin chain in the kernel; the mirror view of a twin row

## Item 0: kernel, the twin chain

`C:/dev/primes/proofs/TwinChain.lean`, `TwinChain.twins_unbounded`: if every twin pair (h, h + 2) has a
twin pair (y, y + 2) with h * h <= y + 2 < (h + 2) * (h + 2), then for every N there is a twin pair with
N < y. Proof: induction on N from (3, 5); from a twin y > N (y >= 3) the stretch of y gives y' with
y' + 2 >= y * y >= 3y, so y' > N + 1. Compiled alone (`lake env lean --threads=1` on a copy with
`#print axioms`; 2207 MB free), 12 s, exit 0, no errors or warnings: `twins_unbounded` depends on
[propext, Classical.choice, Quot.sound]. Lakefile target `TwinChain` added, not a default target.

## The mirror view (item 1)

A twin row h = 6n - 1 (h + 2 = 6n + 1 prime). Its stretch is x in [(6n - 1)^2, (6n + 1)^2): the columns
c = 6n^2 + i, -2n <= i < 2n, with members 36n^2 + 6i - 1 and 36n^2 + 6i + 1, symmetric about the column
c = 6n^2 of (6n)^2.

Statements (PROVED).
- M1 (home rows). A row k >= 5 with k | n has 36n^2 = 0 (mod k), so it strikes column i exactly when
  6i = +-1 (mod k): i = +-6^(-1) (mod k), the home pattern (the pattern of the column 0, where every gear
  sits at residue 0). The pattern is symmetric: i struck exactly when -i struck.
- M2 (row h). 36n^2 - 1 = (6n - 1)(6n + 1) = h(h + 2), so 36n^2 = 1 (mod h) and row h strikes i exactly when
  6i = 0 or -2 (mod h); in the stretch these are i = 0 (36n^2 - 1 = h(h + 2)) and i = -2n (x = h^2).
- M3 (other rows). A row k >= 5 with k not dividing n strikes i exactly when 36n^2 + 6i = +-1 (mod k). Its
  strikes at -i are its strikes at i - 12n^2 (mod k): -i is struck when 6i = 36n^2 -+ 1, which is
  6(i - 12n^2) = -36n^2 -+ 1. The mirror i -> -i acts on row k as the shift by 12n^2 (mod k); the shift is 0
  exactly for the home rows.

## T2 (pre-registered): the twin rows h = 6n - 1 <= 30,000

For every twin row: the open columns (no row 5..h strikes them; they are twins) as values of i; the first
open i > 0 and i < 0; the strikes of home rows (k | n), of row h, and of the other rows on the stretch's
columns, and the columns closed only by home rows; the mirror pairs (i, -i), 1 <= i < 2n, with both open.
Predictions.
- M1, M2, M3 hold exactly against direct division at every twin row: 0 mismatches.
- First open i on each side: median |i| between 5 and 40 over the twin rows.
- Columns closed only by home rows (rows k | n, k >= 5): under 10% of the closed columns at every twin row
  where neither 5 nor 7 divides n.
- Mirror pairs: summed over the twin rows, the open mirror pairs exceed the count expected if the open
  columns were placed at random, sum of (2n - 1)|O|(|O| - 1)/((4n - 1)(4n - 2)), and match within three
  standard deviations the home-row model, that expectation times prod over primes k >= 5 dividing n of
  k/(k - 2) (a home row leaves i and -i open together; every other row acts on -i as on a shifted i).
Refuted by: any mismatch; a mirror count at or below the random-placement expectation, or outside three
standard deviations of the home-row model.

## T2 results (`session21.py`; data `s21_mirror.json`)

466 twin rows h = 6n - 1 <= 30,000.
- M1, M2, M3 hold exactly against direct division (every row, every column, h < 3000; row h at every twin row):
  0 mismatches. Every open column is a twin (0 exceptions).
- First open column: i > 0 median 28 (largest 273); i < 0 median -22 (largest -213); one twin row has no open
  i > 0, none lacks an open i < 0. Examples: h = 5 (n = 1): open i = -1, 1; 11 (n = 2): -1, 1; 17 (3): -2, 4;
  29 (5): -7, -3; 41 (7): -11, -7, 4; 59 (10): -12, -10, -7, -3, 12.
- Columns closed only by home rows (k | n, k >= 5), at the 250 rows where neither 5 nor 7 divides n: largest
  share 0.040, mean 0.0028.
- Mirror pairs (i, -i both open): 1107 observed; random placement 916.6 (z +6.29 against it); the home-row
  model 1297.8 (sd 36.0, z -5.30). By class: 5 | n: 480 observed, 295.2 random, 569.6 model; 7 | n: 298, 178.4,
  320.0; neither: 432, 492.2, 531.2.
Scorecard: exact rules hold; medians within 5..40 hold; home-only share under 10% holds; mirror pairs above
random placement holds; "the home-row model within three standard deviations" FALSE AS STATED (z = -5.30):
the model counted the home rows and treated every other row as neutral, and the rows where neither 5 nor 7
divides n fall below random placement (432 against 492).

## T3 (pre-registered): the exact mirror factor of each row

Statement (PROVED). Row k >= 5 (k < h) strikes the two classes i = (-36n^2 - 1)/6 and (-36n^2 + 1)/6 (mod k),
which differ by 1/3 (mod k); by M3 it strikes -i where it strikes i - 12n^2. Of the k classes of i, the number
with i and -i both missed by row k is k - u, u = |S union (S + 12n^2)|:
- u = 2 when k | n (home row);
- u = 3 when 12n^2 = +-1/3 (mod k), i.e. k | 36n^2 + 1 (possible only for k = 1 mod 4);
- u = 4 otherwise.
With the rows independent across classes (the product over rows of session 17), the pair (i, -i) is open
with probability prod_k (k - u_k)/k against prod_k ((k - 2)/k)^2 for two unrelated columns: the mirror
factor of row k is r_k = k(k - u_k)/(k - 2)^2: k/(k - 2) for a home row, k(k - 3)/(k - 2)^2 for k | 36n^2 + 1,
1 - 4/(k - 2)^2 otherwise (row 5 not dividing n: 5/9).
Prediction: summed over the 466 twin rows, the mirror pairs match the random-placement count times
prod_{5 <= k < h} r_k(n) within three standard deviations, and also within each class (5 | n, 7 | n, neither).
Refuted by any of the four counts outside three standard deviations.

## T3 results

| class | twin rows | mirror pairs observed | exact-factor model | sd | z |
|---|---|---|---|---|---|
| all | 466 | 1107 | 1087.7 | 33.0 | +0.58 |
| 5 \| n | 152 | 480 | 445.0 | 21.1 | +1.66 |
| 7 \| n | 88 | 298 | 307.0 | 17.5 | -0.51 |
| neither | 250 | 432 | 445.1 | 21.1 | -0.62 |

Rows by type over all (twin row, k): home (u = 2) 754, k | 36n^2 + 1 (u = 3) 900, others (u = 4) 692,493.
Prediction holds at all four counts.

## The rule in n mod k (law MR, mirror of a twin row)

At a twin row h = 6n - 1 the stretch is the columns 6n^2 + i, -2n <= i < 2n. Row h strikes i = 0 and i = -2n
only. Every other row k strikes the classes 6i = -36n^2 -+ 1 (mod k), and the mirror i -> -i acts on row k as
the shift by 12n^2 (mod k). So the mirror is read in n mod k:
- k | n: the row sits at residue 0 (the home pattern i = +-1/6), symmetric; it keeps i and -i open together
  (factor k/(k - 2));
- k | 36n^2 + 1 (k = 1 mod 4): the shift is +-1/3, the two struck classes of i and -i overlap in one; factor
  k(k - 3)/(k - 2)^2;
- every other k: the shifted classes are disjoint; factor 1 - 4/(k - 2)^2, below 1 (5/9 for row 5, 21/25 for 7).
Openings sit at mirror pairs more often than random placement (1107 against 916.6) because of the home rows
and the rows dividing 36n^2 + 1; where 5 and 7 are not home rows the mirror pairs fall below random placement
(432 against 492.2), since row 5 then lowers them by 5/9. The product of the factors over the rows matches the
counts in every class.

## Next

R.9.3 stays OPEN (|A(h)| > pi(h'^2/h) - pi(h - 1) for every prime h >= 19; at twin rows, |A(h)| >= 3). The
mirror view: at a twin row the open columns are the i with 6i outside {-36n^2 +- 1} (mod k) for every
5 <= k < h, and outside {0, -2n} for row h. Next test: the home pattern itself, the stretch of the twin row
read from the column 0 of the machine of the home rows (rows k | n), against the twin rows where n has the
most home rows (n divisible by 5 * 7, 5 * 7 * 11, ...).
