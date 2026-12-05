# Session 20: kernel of R2 and C7-2; R.9.3 at its smallest margins

The reduction chain (owner): twins in every window (q, q^2] <- S2 at one h per q (R2) <- R.9.3.

## Item 0: kernel file

`C:/dev/primes/proofs/TwinStretchR2.lean` (namespace `TwinStretch`; imports Mathlib's Bertrand and
linarith): `IsNextPrime`, `S2At`, `exists_next_prime` (Bertrand, `Nat.exists_prime_lt_and_le_two_mul`),
`window_of_S2` (law R2: S2 at every h gives a twin pair in every (q, q * q], q >= 16), `member_product`,
`member_prime`, `stretch_strike` (law C7-2). Compiled alone with `--threads=1`; status and axioms below.

## T1 (pre-registered): the ten smallest margins of R.9.3, h <= 30,000

Margin: |A(h)| / B(h), A(h) the columns of the twin stretch that the rows below h leave open,
B(h) = pi(h'^2/h) - pi(h - 1) (session 19 data). For each of the ten smallest: the open columns with their
members' factorisations; for every row k < h its strikes in the stretch and its load-bearing closures
(columns struck by k and by no other row below h), grouped by level m (h/(m + 1) < k <= h/m, phase
h mod k = h - mk) and by phase.

Statement (PROVED). If h' = h + 2 (a twin row), then B(h) = 2: (h + 2)^2/h = h + 4 + 4/h, the primes of
[h, h + 4 + 4/h) are h and h + 2 (one of h, h + 2, h + 4 is divisible by 3). For g = h' - h >= 4 the interval
[h, h + 2g + g^2/h) holds h, h' and possibly more, so B(h) >= 2 always.

Predictions (what the smallest margins share).
- All ten have g = 2 (twin rows h, h + 2): the stretch is then shortest, L = (4h + 4)/6 columns, and B = 2.
- The ten are all below h = 300 (|A(h)| grows like the stretch length against the rows below h).
- Load-bearing closures: the level carrying the most of them is level 1 (h/2 < k < h, phase h - k), with
  20% to 40% of the stretch's load-bearing closures; the small rows k < sqrt h strike the most columns.
Refuted by: an h among the ten with g >= 4; an h above 300; a level other than 1 carrying the most
load-bearing closures at most of the ten.

## Item 0 result: kernel-checked

`TwinStretchR2.lean` compiled alone (`lake env lean --threads=1` on a copy with `#print axioms` appended;
2117 MB free at start), 167 s, exit 0, no errors and no warnings, first compile. Each of `exists_next_prime`,
`window_of_S2`, `member_product`, `member_prime`, `stretch_strike` depends on [propext, Classical.choice,
Quot.sound]. Lakefile target `TwinStretchR2` added, not a default target. Bertrand enters through Mathlib's
`Nat.exists_prime_lt_and_le_two_mul`.

Kernel statements:
- `window_of_S2`: (for all h h', IsNextPrime h h' -> S2At h h') -> for all q >= 16 there is y with y, y + 2
  prime, q < y and y + 2 <= q * q. S2At h h' is: some twin pair (y, y + 2) with h * h <= y + 2 < h' * h'.
- `stretch_strike`: for h' the next prime after h, 5 <= h, h' <= 2h, h * h <= y + 2 < h' * h', and y, y + 2
  without prime factors below h: (h | y or h | y + 2) iff there is a prime m >= h with h * m < h' * h' and
  either y = h m with y + 2 prime, or y + 2 = h m with y prime.

## T1 results (`session20.py`)

The ten smallest margins |A(h)| / B(h), h <= 30,000:

| h | h' | g | open columns | B | margin |
|---|---|---|---|---|---|
| 11 | 13 | 2 | 2 | 2 | 1.0 |
| 17 | 19 | 2 | 2 | 2 | 1.0 |
| 29 | 31 | 2 | 3 | 2 | 1.5 |
| 41 | 43 | 2 | 3 | 2 | 1.5 |
| 7 | 11 | 4 | 7 | 4 | 1.75 |
| 5 | 7 | 2 | 4 | 2 | 2.0 |
| 71 | 73 | 2 | 4 | 2 | 2.0 |
| 59 | 61 | 2 | 5 | 2 | 2.5 |
| 23 | 29 | 6 | 8 | 3 | 2.67 |
| 37 | 41 | 4 | 8 | 3 | 2.67 |

- B(h) = 2 at every twin row (0 exceptions), as proved.
- Open columns and members (all others are twins): 29: 839 / 841 = 29^2 (the product column m = h); 71: 5039 /
  5041 = 71^2; 37: 1367 / 1369 = 37^2; 7: 47 / 49 = 7^2, 77 = 7 x 11 / 79, 89 / 91 = 7 x 13; 5: 23 / 25 = 5^2,
  35 = 5 x 7 / 37. At 11, 17, 41, 59, 23 every open column is a twin (11: 137/139, 149/151; 17: 311/313,
  347/349; 41: 1697/1699, 1721/1723, 1787/1789; 59: 3527/3529, 3539/3541, 3557/3559, 3581/3583, 3671/3673).
- Load-bearing closures (columns struck by one row below h only): 11: rows 5 and 7, 3 each; 17: row 5 4, 7 2,
  11 1; 29: 5 3, 23 2, 7 2, 11, 13, 17 one each; 41: 5 5, 7 2, 13..37 one each; 71: 5 6, 7 3, 19 3, 31 2, and
  13, 17, 29, 41, 47 one each; 59: 5 4, 7 3, 13 3, 11 2, 19, 23, 43 one each; 23: 5 10, 7 5, 13 4, 17 4, 11 3,
  19 2; 37: 5 5, 11 5, 7 4, 17 2, 19 2, 13, 23, 31 one each; 7: 5 5; 5: none. Row 5 carries the most
  load-bearing closures at all nine h that have them (tied with 7 at 11, with 11 at 37).
- By level m = floor(h/k), the level with the most load-bearing closures: m = 1 at 4 h (7, 11, 23 with row 5 in
  level 1 at h = 7 and tied levels at 11, 23), m = 3 at 2, m = 8, 11, 14 at one each (the level of row 5).

Scorecard: B = 2 at twin rows holds; all ten below 300 holds (all <= 71); "all ten have g = 2" FALSE AS STATED
(7: g = 4; 23: g = 6; 37: g = 4); "level 1 carries the most load-bearing closures at most of the ten" FALSE AS
STATED (4 of 10; the leader is row 5, whatever its level).

## What the smallest margins share

They are the smallest rows (h <= 71) with short gaps (g = 2 at seven, 4 at two, 6 at one): B is 2 or 3 and the
stretch is 4 to 52 columns, so few open columns are needed and few are there. The closing is done by the
smallest rows, row 5 first (load-bearing at every one), not by a level near h; the open columns are twins
except the column x = h^2 (with h^2 - 2 prime) at 29, 37, 71 and the products of 5 and 7 at h = 5, 7. Row h
itself strikes at most the column x = h^2 there. The margin grows with h: it is 10.5 or more for h >= 1000
(session 19). Rule: the margin is set by the stretch length against the rows below h, smallest where h is
smallest and the gap is shortest.

## Next

R.9.3 stays OPEN: |A(h)| > pi(h'^2/h) - pi(h - 1) for every prime h >= 19. At twin rows the bound is 2 and the
statement is |A(h)| >= 3. Next test: for the twin rows h (B = 2), the open columns of the stretch against the
frame (rows 5, 7: 15 classes of 35) and the rows 11..h-1, read as a covering of a segment of (4h + 4)/6
columns: the fewest rows whose phase change would leave at most 2 open columns, at the twin rows to 30,000.
