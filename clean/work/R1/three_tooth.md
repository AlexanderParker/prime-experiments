# The three-tooth machine of the gear columns (R.1.2 to R.1.4, 2026-11-21)

Script: `three_tooth.py` (uses the twin's new field `gearcol`). Kernel: `GearColumnThree.lean`.

## R.1.2 The three-tooth law. PROVED, kernel.

- Law C2 (`GearColumnThree.three_teeth`, `three_teeth_distinct`): for a prime h >= 5 and every
  integer p, h divides p(6p - 1)(6p + 1) exactly when p = 0, +6^-1 or -6^-1 (mod h), and the
  three residues are distinct.
- `one_tooth`: for h = 2, 3, h divides p(6p - 1)(6p + 1) exactly when p = 0 (mod h).
- In the gear's own parameter (`tooth_c_five`, `tooth_c_one`): the teeth are 0 and +-c_h,
  c_h = (h + 1)/6 for h = 5 (mod 6), c_h = (h - 1)/6 for h = 1 (mod 6). c_h is the column
  that has h as a member (6 c_h = h -+ 1). Gear h's teeth on the gear-column line sit at its own
  column and its mirror, and at 0.
- Law C3, window law (`GearColumnThree.window_law`): for p >= 7, p, 6p - 1 and 6p + 1 are all
  prime exactly when no prime h with h^2 <= 6p + 1 strikes p (divides p(6p - 1)(6p + 1)).
- Numeric check: statement A over every gear h <= 2000 and every residue, 0 mismatches;
  statement B for 7 <= p <= 10^6, 0 mismatches.
- Axioms: propext, Classical.choice, Quot.sound only. No sorry.

## R.1.3 The machine as its own part. PROVED by argument; checked Q = 5..17.

Coordinate: the number p. Rows: the gears h <= Q. Row 2 and row 3 are painted at p = 0; row
h >= 5 at p = 0, c_h, -c_h (mod h). (Twin: `Twin(...).field('gearcol')`; gate: rows 2, 3, 5,
7 strike residues {0}, {0}, {0, 1, 4}, {0, 1, 6}.)

1. Period Q#. Each row has least period h: a set of 1 or 3 residues mod a prime h >= 2,
   other than all or none, is moved by every shift s != 0 (mod h). The rows' periods are
   distinct primes, so the least period of the machine is their product. Checked: least
   period 30, 210, 2310, 30030, 510510 at Q = 5, 7, 11, 13, 17.
2. Openings per period 2 * prod_{5 <= h <= Q} (h - 3). Row 2 leaves 1 residue, row 3 leaves
   2, row h >= 5 leaves h - 3; the rows are independent across one period (CRT). Checked: 4,
   16, 128, 1280, 17920 at Q = 5, 7, 11, 13, 17, equal to the prediction.
3. Mirror p -> -p. Every row's teeth {0, +c_h, -c_h} are symmetric under negation, so the
   open set is symmetric about 0, and, with period Q#, about Q#/2. Checked at every Q above.
4. No home. p = 0 is struck by every row. Its neighbours p = +-1 are struck exactly by rows
   5 and 7 (c_5 = 1, c_7 = 1): the members of column 1 are 5 and 7. Every p != 0 is struck
   once the machine holds a prime factor >= 5 of 6p + 1 (|6p + 1| >= 5 and coprime to 6), so
   no position is open at every machine size.
   Against the two-tooth machine of columns: there column 0 (the pair (-1, 1)) is open at every
   size; in the three-tooth machine the same origin is struck by every row.
5. First openings: Q = 5: 7, 13, 17, 23; Q = 7: 17, 23, 37, 47, 53, 67, 73, 103; Q = 13: 17,
   23, 47, 73, 103, 107, 137, 157; Q = 17: 23, 47, 73, 103, 107, 137, 157, 227.

## R.1.4 GC_q as a window statement

Rows taking part: h <= H(q) = isqrt(6q + 1) (law C3 at p <= q). The window is the numbers p
with (q + 1)/6 < p <= q.

| q | H(q) | rows | period H# | window | length | openings per period | open gear columns in window (law C3) | open under fixed rows h <= H |
|---|---|---|---|---|---|---|---|---|
| 7 | 6 | 2, 3, 5 | 30 | 2..7 | 6 | 4 | 2, 3, 5, 7 | 7 |
| 11 | 8 | 2, 3, 5, 7 | 210 | 3..11 | 9 | 16 | 3, 5, 7 | none |
| 13 | 8 | 2, 3, 5, 7 | 210 | 3..13 | 11 | 16 | 3, 5, 7 | none |
| 101 | 24 | 2..23 (9 rows) | 223,092,870 | 18..101 | 84 | 5,734,400 | 23, 47 | 47 |

- Where the window sits: it starts at (q + 1)/6 and ends at q, a stretch of about 5q/6 starting
  about q/6 from the struck origin. The period H# grows much faster: at q = 101 the window is 84
  positions of a period of 223,092,870, and sits within the first 101 of them.
- The window meets the rows themselves for q <= 199 (43 primes q from 7 to 199): a window gear
  p <= H(q) is a row and its own row strikes it at 0. There the fixed-row statement is not the
  same as GC_q (q = 11, 13: GC_q holds through 3, 5, 7, the fixed-row machine leaves the window
  empty). The exact form uses acting: row h acts on p when h^2 <= 6p + 1 (law C3). For every
  prime q >= 211 the window lies above every row ((q + 1)/6 >= H(q) + 1, checked for every
  prime q <= 10^6 and holding from 211 on since (q + 1)/6 grows faster than isqrt(6q + 1)), and
  GC_q is exactly: the three-tooth machine with rows h <= isqrt(6q + 1) has an opening in
  ((q + 1)/6, q].

## C1 in the three-tooth machine

A window gear p strikes a row's column h only if p divides 6h +- 1, so p <= 6h + 1 <= 6H(q) + 1.
The window starts above 6H(q) + 1 for every prime q >= 7753 (back-strikes possible by size only
for q <= 7741, 979 primes). So from there on the strikes run one way by size: rows strike window
gear columns, window gears never strike row columns. Below that, C1 says the back-strike
happens only in the five pairs (5, 29), (5, 31), (7, 41), (7, 43), (11, 13). The order on the
gears makes the three-tooth machine in the window a one-way system: rows are fixed by the
gears below sqrt(6q + 1) and nothing in the window acts back on them.

## Correction (2026-11-21, session 3)

The thresholds above compared the window against H(q) itself; the rows are the primes up to
H(q). Recomputed in `thresholds.py` for every integer q <= 10^6: the rows meet the window for the
last time at q = 184 (clear from q = 185, first prime 191); a window gear can strike a row's
column by size for the last time at q = 7552 (clear from 7553; kernel `GearColumnRun.one_way`);
the last actual back-strike is at q = 7156 (row 199, window gear 1193 = 6*199 - 1). The values
211 and 7753 above are withdrawn.
