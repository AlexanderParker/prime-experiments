# Session 23: the flip in the kernel; the period's strikers; the phase across scales

## Item 0: kernel

`C:/dev/primes/proofs/PrimorialFlip.lean` (namespace `PrimorialFlip`): `Ps` (product of the primes 5..n, by
recursion), `Ps_pos`, `dvd_Ps`, `Ps_eq_of_no_prime`, `Ps_seven` (Ps 7 = 35); `F1` (over the integers: a
divisor k of P divides (6 P t)^2 + 6i + e exactly when it divides 6i + e, every t); `HomeTwin P` (a twin pair
(y, y + 2) with 36 P^2 - 3P + 3 <= y + 1 <= 36 P^2 + 3P - 3, the home period |i| <= (P - 1)/2); `FL` (such a
pair lies in (q, q^2] when 6P + 1 <= q and q + 3P <= 36 P^2 + 1); `exists_next_prime` (Bertrand from Mathlib);
`window_of_home_twins` (if every prime s >= 7 has HomeTwin (Ps s), every window (q, q * q] with q >= 211 holds
a twin pair: s is the largest prime with 6 Ps s + 1 <= q, the next prime s' <= 2s, Ps s' = s' Ps s).
Compiled alone, `lake env lean --threads=1` on a copy with `#print axioms` (1989 MB free): three compiles; the
first two stopped at `lt_of_not_le` (an unknown name) and at an implicit predicate of
`Nat.findGreatest_is_greatest`; the third 19 s, exit 0, no errors, no warnings. `F1`, `FL`,
`window_of_home_twins`, `Ps_seven` depend on [propext, Classical.choice, Quot.sound]. Lakefile target
`PrimorialFlip` added, not a default target.

## T1 (pre-registered): the rows above s on the home period, s = 7, 11, 13, 17, 19

Period of scale s: columns 6 P_s^2 + i, |i| <= (P_s - 1)/2; home-open columns: 6i +- 1 prime to P_s
(15, 135, 1485, 22,275, 378,675). Row k > s (k <= 6 P_s + 1, the root of the period) strikes the classes
6i = -36 P_s^2 - 1 and 6i = -36 P_s^2 + 1 (mod k). For each home-open column: its first striker and its
number of strikers; for each twin column, the strikers of its nearest home-open neighbours on each side.
Predictions.
- The columns with no striker are exactly the twin columns of session 22 (4, 14, 91, 1002, 12,338): 0
  mismatches.
- First striker: row k is the first striker of a home-open column with share 2/k prod_{s < k' < k}(1 - 2/k');
  the counts for the five smallest rows above s, summed over the scales, lie within three standard deviations.
- Number of strikers per home-open column: mean between 0.7 and 1.3 times 2 sum_{s < k <= 6 P_s} 1/k.
- The nearest home-open neighbours of twins have the same first-striker distribution as all home-open columns
  (the five smallest rows above s, within three standard deviations).
Refuted by a mismatch in the zero-striker count, or any count outside three standard deviations.

## T1 results (`session23.py t1`; log `s23_t1.out`)

| s | home-open | no striker | mean strikers | 2 sum 1/k (s < k <= 6 P_s) | rows above s |
|---|---|---|---|---|---|
| 7 | 15 | 4 | 1.067 | 1.546 | 42 |
| 11 | 135 | 14 | 2.163 | 2.088 | 338 |
| 13 | 1485 | 91 | 2.495 | 2.502 | 3242 |
| 17 | 22,275 | 1002 | 2.858 | 2.869 | 42,324 |
| 19 | 378,675 | 12,338 | 3.166 | 3.168 | 646,021 |

- The columns with no striker are exactly the twins of session 22 at every scale (0 mismatches).
- Strikers per column, s = 19: 0: 12,338; 1: 54,248; 2: 86,306; 3: 76,633; 4: 64,635; 5: 45,806; 6: 23,031; 7: 10,384;
  8: 4077; 9: 1059.
- First striker against the product rule, summed over the scales, the five smallest rows above s: 35,476 against
  35,471.2 (z +0.03), 25,738 / 25,730.9 (+0.05), 22,105 / 22,136.6 (-0.22), 17,457 / 17,453.2 (+0.03), 14,834 /
  14,822.9 (+0.09). At s = 19: row 23 first at 32,932 columns (predicted 32,928.3), 29 at 23,847 (23,844.6), 31 at
  20,743, 37 at 16,277, 41 at 13,913.
- Neighbours of twins (nearest home-open columns, struck): first striker by rank, measured against the share
  among struck columns: 2579 / 2388.5 (z +4.09), 1790 / 1733.7 (+1.40), 1540 / 1484.4 (+1.49), 1258 / 1172.4
  (+2.56), 1038 / 993.8 (+1.43).
Scorecard: zero-striker count holds; first-striker counts hold (all |z| <= 0.22); mean strikers within 0.7..1.3 of
2 sum 1/k holds at s = 11..19 and is FALSE AS STATED at s = 7 (1.067 against 1.546, ratio 0.69, 15 columns);
"neighbours of twins have the same first-striker distribution" FALSE AS STATED (rank 1: z = +4.09).

The rule for the neighbours (PROVED by counting the classes). A row k that misses the twin column i has its
two struck classes among the other k - 1 classes of i mod k; a neighbour at distance d (d not 0 mod k, and k not
dividing (6d - 2)(6d)(6d + 2), so that no single class covers both) is struck by k for 2 of those k - 1
classes: probability 2/(k - 1) against 2/k for a column with no condition. The neighbours of twins are struck by
each small row more often by the factor k/(k - 1) (23/22 = 1.045, 29/28 = 1.036); measured excess 1.080, 1.032,
1.037, 1.073, 1.044 by rank.

## T2 (pre-registered): the phase across scales

Statement (PROVED). P_s' = s' P_s, so c_k(s') = 36 P_s'^2 = s'^2 (36 P_s^2) = s'^2 c_k(s) (mod k). Row k divides the
member X_s + 6i + e exactly when 6i + e = -c_k(s) (mod k); at scale s' exactly when 6i + e = -s'^2 c_k(s). In the
member coordinate u = 6i + e the struck value moves by multiplication by s'^2. Row k (> s') strikes the same
column i with the same member at both scales only if k | (s'^2 - 1) c_k(s), which no row k > s' does (c_k(s) is prime to k, and the prime factors of s'^2 - 1 = (s' - 1)(s' + 1) are at most (s' + 1)/2 <= s
by Bertrand); with the two members crossed, exactly when (s'^2 - 1) c_k(s) = +-2 (mod k), and then the two scales
share one class of i.
Predictions.
- The phase law c_k(s') = s'^2 c_k(s) (mod k): 0 mismatches (rows 29..5000, s = 7..17).
- Rows k > s' sharing a struck class between the scales: a few per scale (about sum 2/(k - 1)), and the common
  home-open columns struck at both scales by one same row: under 5% of them.
- No memory across scales: the twins of scale s' in the common range |i| <= (P_s - 1)/2 are struck at scale s at
  the same share as all common home-open columns, within three standard deviations.
Refuted by a mismatch, or a struck share of the s'-twins outside three standard deviations.

## T2 results (`session23.py t2`; log `s23_t2.out`)

- Phase law c_k(s') = s'^2 c_k(s) (mod k): 0 mismatches (rows 29..5000, s = 7, 11, 13, 17).

| s -> s' | common home-open columns | struck at s | struck at s' | struck at both by one same row | rows k > s' sharing a class | twins of s' in the range | of them struck at s | expected (share at s) | z |
|---|---|---|---|---|---|---|---|---|---|
| 7 -> 11 | 13 | 10 | 10 | 0 | 1 of 41 | 3 | 3 | 2.3 (0.769) | +0.94 |
| 11 -> 13 | 113 | 102 | 106 | 6 | 3 of 337 | 7 | 7 | 6.3 (0.903) | +0.87 |
| 13 -> 17 | 1317 | 1239 | 1255 | 23 | 4 of 3241 | 62 | 60 | 58.3 (0.941) | +0.91 |
| 17 -> 19 | 19,929 | 19,044 | 19,281 | 0 | 0 of 42,323 | 648 | 618 | 619.5 (0.956) | -0.29 |

Scorecard: phase law holds; rows sharing a class are few (0 to 4) holds; "struck at both by one same row under 5%"
holds at 7 -> 11 (0), 13 -> 17 (1.7%), 17 -> 19 (0) and is FALSE AS STATED at 11 -> 13 (6 of 113, 5.3%); no memory
across scales holds (all |z| <= 0.94).

## The phase across scales (item 2)

The object is the same at every scale in the owner's sense: one centre (6 P_s)^2, one home pattern (the rows of
P_s strike where they divide 6i +- 1), and for each row above s two struck classes, which move from scale to scale
by the multiplication u -> s'^2 u in the member coordinate u = 6i + e. The move carries no strike across: a row
above s' strikes the same column at both scales only through a crossed member, at the rows with
(s'^2 - 1) c_k(s) = +-2 (mod k), 0 to 4 rows per scale; and the twins of the next scale sit at columns the
previous scale struck at the base share (618 of 648 against 619.5 at 17 -> 19). The map between scales is exact
and multiplicative; the strikes it carries are independent from one scale to the next.

## Next

R.9.4 stays OPEN: for every prime s >= 7 the home period around (6 P_s)^2 holds a twin column (kernel: with
`window_of_home_twins` it gives a twin in every window (q, q^2], q >= 211). Next test: the conditional law of
T1 as an object: for each twin of scale s, the rows above s on its two nearest home-open neighbours, against the
C9 distances (k | (6d - 2)(6d)(6d + 2)), and whether a twin's neighbours are ever both struck by rows that cannot
strike the twin at all (law I2 islands of those rows).
