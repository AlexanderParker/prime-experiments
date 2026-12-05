# Session 26: the stripe count of a column and its weight

## Record (owner's correction to session 25)

The classification "f(t) = 36 P^2 t^2 + c is composite at every t only through a fixed prime divisor or a
factorisation" is not proved by the argument of session 25: it shows only that no single prime outside P divides
f(t) for every t (each prime p >= 5 hits at most 2 classes of t), not that the classes of different primes leave
some t uncovered; that is the statement that f takes a prime value, and for a twin column both members at once.
Marked OPEN on the tree (R.9.4.1, child of R.9.4); SD and the home pattern stand as the two t-independent strikes,
PROVED; session25.md corrected.

## The stripe count (PROVED)

At scale s, P = P_s, column i (6i +- 1 prime to P, i not SD) and a row k > s. Row k strikes column i at the centre
(6 P t)^2 exactly when k | 36 P^2 t^2 + 6i + e for e = +1 or -1, i.e. t^2 = -(6i + e)(36 P^2)^(-1) (mod k). Since
36 P^2 is a nonzero square mod k, the number of solutions t mod k is 1 + L(-(6i + e)), with L the Legendre symbol
(L(0) = 0: one solution t = 0). The two members never share a root (their constants differ by 2, not 0 mod k). So
the stripe count of column i under row k is
nu_k(i) = 2 + L(-(6i + 1)) + L(-(6i - 1)), in {0, 1, 2, 3, 4},
0 exactly when -(6i + 1) and -(6i - 1) are both non-squares (law I2's island at a square centre). The weight
w(i) = prod_{s < k <= 97} (1 - nu_k(i)/k) is the share of centres t (mod the product of these rows) at which no row
s < k <= 97 strikes column i.

## T1 (pre-registered): twins against weight, s = 13, 17, 19

Columns: the home-open columns of the period without SD (1468, 22,221, 378,459). Twins: the columns no row s < k <= R
strikes at t = 1 (91, 1002, 12,338; sessions 22-25). The weight model: the expected number of twins in a set of
columns is proportional to the sum of their weights (scaled so the total equals the observed twins).
Predictions.
- nu_k(i) by the formula equals the direct count of t mod k: 0 mismatches (every column, every row s < k <= 97, s = 13).
- Twins fall among the columns of higher weight as the model says: for the ten weight deciles of each scale, the
  observed twins match the model within three standard deviations in every decile (30 deciles), and pooled over
  the three scales the top decile holds 1.2 to 2.0 times the twins of the bottom decile.
- The columns with nu_k(i) = 4 for the smallest row above s hold no more twins than their weight gives.
Refuted by: a mismatch; a decile outside three standard deviations; a top/bottom ratio outside [1.2, 2.0].
For the twins of lowest weight: their stripes under every row s < k <= 97 listed.

## T1 results (`session26.py`; log `s26_t1.out`; lowest-weight twins `s26_lowtwins.txt`)

- nu_k(i) by the formula against the direct count of t mod k: 0 mismatches (s = 13, every column, rows 17..97).
- Weights: s = 13: 0.239 to 0.658 (mean 0.389); s = 17: 0.241 to 0.765 (0.439); s = 19: 0.269 to 0.851 (0.491).
- Twins by weight decile, low to high, observed / model:
  - s = 13: 5/6.7, 6/7.5, 8/8.0, 8/8.4, 12/8.8, 8/9.2, 13/9.6, 10/10.1, 8/10.7, 13/12.2;
  - s = 17: 84/75.7, 89/84.1, 86/89.1, 88/93.3, 85/97.2, 104/101.0, 107/105.2, 104/110.0, 124/116.5, 131/129.9;
  - s = 19: 939/966.8, 1020/1061.4, 1072/1115.6, 1067/1160.8, 1207/1202.6, 1273/1244.6, 1318/1289.2, 1424/1341.1,
    1451/1408.8, 1567/1547.0.
  Largest |z| 2.80 (s = 19, fourth decile). Pooled top decile 1711 (model 1689.1), bottom 1028 (1049.2): ratio 1.664
  (model 1.610).
- Columns with nu = 4 under the smallest row above s: s = 13 (row 17): 251 columns, 9 twins (model 13.6); s = 17
  (row 19): 4655 columns, 264 twins (model 185.5); s = 19 (row 23): 82,228 columns, 2381 twins (model 2425.6).
- Lowest-weight twins, s = 19: i = 501,595 (w = 0.300: rows 23, 29, 31, 37 each nu = 4, classes of t 23: 6, 8, 15,
  17; 29: 7, 11, 18, 22; ...); s = 17: i = 42,413 (w = 0.275), -25,442, -9153 (nu = 4 at 19, 23, 29, 31, 37, 41);
  s = 13: i = 567 (w = 0.281), -907, 2448. Full stripes in `s26_lowtwins.txt`. Every one has 1 outside its stripes
  at each row (it is open at t = 1).
Scorecard: formula holds; all 30 deciles within three standard deviations holds; top/bottom ratio in [1.2, 2.0]
holds (1.664); "nu = 4 columns hold no more twins than their weight" FALSE AS STATED at s = 17 (264 against 185.5).

Why s = 17 departs: the weight averages over the centres t; the twins are read at the actual centre t = 1, where
row k strikes column i exactly when -(6i + e) = c_k = 36 P_s^2 (mod k). At s = 17, P_17 = 85,085 = 3 (mod 19), so
c_19 = 36 x 9 = 1 (mod 19). A column with nu_19 = 4 has -(6i + 1) and -(6i - 1) both nonzero squares; to be struck
at t = 1 one of them must equal 1, and the other is then 1 + 2 = 3 or 1 - 2 = 18 (mod 19), both non-squares: no
nu = 4 column is struck by row 19 at t = 1. The weight model counted them as struck at 4/19.

## T2 (pre-registered): the actual phase of the smallest row

Statement (PROVED). Row k strikes column i at the actual centre t = 1 exactly when -(6i + e) = c_k (mod k) for
e = +1 or -1, c_k = 36 P_s^2 mod k, a nonzero square. Among the columns with nu_k(i) = 4 (both -(6i +- 1) nonzero
squares), row k can strike at t = 1 only if c_k + 2 or c_k - 2 is a nonzero square (the partner member's value).
Model: replace, for the smallest row k1 above s, the factor (1 - nu_k1(i)/k1) in w(i) by the actual indicator
(1 if k1 misses column i at t = 1, else 0).
Predictions.
- s = 17, k1 = 19: c_19 = 1, and 3, 18 are non-squares mod 19: 0 of the 4655 nu = 4 columns are struck by row 19
  at t = 1.
- With the actual phase of k1, the twins in each stratum nu_k1 = 0..4 match the model within three standard
  deviations at s = 13, 17, 19 (15 strata).
Refuted by: a nu = 4 column struck by row 19 at t = 1 (s = 17); a stratum outside three standard deviations.

## T2 results (`session26.py`, part T2)

| s | k1 | c = 36 P_s^2 mod k1 | c - 2 | c + 2 | nu = 4 columns | struck by k1 at t = 1 | twins / model (z) |
|---|---|---|---|---|---|---|---|
| 13 | 17 | 13 | 11 non-square | 15 square | 251 | 82 | 9 / 12.0 (-0.89) |
| 17 | 19 | 1 | 18 non-square | 3 non-square | 4655 | 0 | 264 / 234.9 (+1.95) |
| 19 | 23 | 18 | 16 square | 20 non-square | 82,228 | 16,447 | 2381 / 2349.2 (+0.67) |

All 13 strata (nu = 0..4 at each scale; nu = 1 absent at s = 13) within three standard deviations with the actual phase
of k1: s = 13: z -0.52, +0.67, +0.38, -0.89; s = 17: -1.44, +1.05, -0.33, -1.19, +1.95; s = 19: +0.51, +0.18, -0.90,
+0.19, +0.67. The columns with nu = 0, 1, 3 are never struck by k1 at t = 1 at these scales (nu odd: one member's
constant is 0 mod k1, so a strike at t = 1 would need c = +-2). Predictions hold (0 of 4655 at s = 17).

## Findings

- nu_k(i) = 2 + L(-(6i + 1)) + L(-(6i - 1)) (PROVED; 0 mismatches): the stripe count of a column is read from the
  quadratic characters of its two members' constants, the same at every centre of the scale.
- The weight w(i) = prod (1 - nu_k/k) orders the twins as the model says: deciles within three standard deviations,
  top/bottom 1.664 against 1.610.
- At the actual centre t = 1 each row acts through its phase c_k = 36 P_s^2 mod k, not through its average nu/k: a
  column with both members' constants squares can be struck by row k at t = 1 only if c_k - 2 or c_k + 2 is a square.
  At s = 17, c_19 = 1 and both 18 and 3 are non-squares, so row 19 strikes none of its 4655 nu = 4 columns at t = 1;
  with the actual phase the strata match (|z| <= 1.95).

## Next

R.9.4 stays OPEN. Next test: the actual-phase factor for every row s < k <= 97 at once (each row's indicator at t = 1
in place of its average), the resulting exact share of columns that rows s < k <= 97 leave open at t = 1, and the
twins of the period against the rows above 97 alone.
