# Session 136, line S: the floor walk

Parent: S135.1, the twin sink (`session135.md`). Session 135 proved that every column reaches a twin column and that
every leg tree holds one, and named the height of that twin column as the stop. This session takes the walks from the
leg column of level k that never drop below the floor F_k, puts their two possible ends in the kernel, and asks: does
the construction keep some walk above the floor until it ends at a twin column, at unboundedly many levels?

Term: the brief's second kind of end (a column above the floor, not twin, whose prime steps all drop below the floor)
is called here a **floor stop** (kernel `floorStop`).

## 0. Record points from the check of session 135

Applied to `session135.md` (section 0.1 there, and labels in place): the depth numbers are the depth on prime steps
(by strike steps: 1,423 / 17,391 / 1,186); the depth and the bounds for H are on prime steps, the kernel theorems on
the full relation; L96.7 stays WRITTEN with depth 3 found at 219,363 (prime steps) and 125,533 (strike steps); the W3
constant-column step stands; L96.3 is elementary and I made no literature search; SH is F3 here.

## 1. Definitions

- Column x, members 1 - 6x and 1 + 6x, step, reach (`creach`), twin column (`sinkCol`) and leg column m_k
  (T^k(6n) = 6 m_k) as in session 135.
- A prime step from x goes to the column z of a prime factor p of a composite member of x: |1 - 6z| = |p| (through the
  mirror when the member is 1 - 6x). Kernel: `pstep x z`.
- The floor of level k is F_k = 6 * 3^k - 1. A column x is above the floor of level k when |x| >= 3^k (kernel
  `aboveFloor k x`); then both members are at least F_k. The column of a prime q >= 5 is above the floor iff q >= F_k.
- A floor walk of level k: prime steps and mirrors, every column above the floor (kernel `freach k`, the reflexive
  transitive closure of `fstep k`). It is maximal at its last column y when no prime step from y goes above the floor.
- A floor stop of level k (`floorStop k x`): above the floor, not a twin column, and every prime step goes below the
  floor: every prime factor of each composite member is below F_k.
- floorSink n k: a floor walk from m_k ends at a twin column above the floor (`floorSink`).
- highSink n: for every N, a level k and a twin column y with |y| > N reached from m_k (`highSink`, full relation).
- The twin statement: twin columns of unbounded size (`twinUnb`).
- N_k = 2 * 3^(k+1) = F_k + 1. A row of level k is = +-1 mod N_k; its signed value r* is 1 mod N_k and its mirror
  slot s = 2 - r* is 1 mod N_k (`mirror_slot_class`, K75).

## 2. Pre-registration

### 2.1 Theory

A prime step lowers the column (`step_col_bound`: 5|z| <= |x| + 1), so every floor walk is finite and ends where no
prime step stays above the floor: at a twin column (no prime step at all) or at a floor stop. At the first step the
floor is free: every prime of a leg of level k is at least F_k (`prime_floor`), so every row's column is above the
floor. At the second step the floor is not carried: the slot of a row is 1 mod N_k, and a composite slot below F_k^2
has no prime factor = +-1 mod N_k (a factor = +-1 forces its cofactor = +-1, and two such factors each exceed
F_k - 1). So below F_k^2 the primes of a composite slot carry no depth, and whether they are above F_k is not fixed by
the class. A floor stop at a row is a slot made of gears below F_k whose classes multiply to 1 mod N_k.

### 2.2 Statements, with what K50 to K96 already decide

| # | statement | K50-K96 |
|---|---|---|
| F1 (a) | slotRow n k gives floorSink n k | pieces: `col_size` (a row column of level k has \|y\| >= 3^k), `leg_rows_reach`, `prime_floor`; the floor walk is new |
| F1 (b) | levelFree n gives highSink n | pieces: `col_size`, `leg_rows_reach`, `nat_lt_three_pow`; new |
| F1 (c) | highSink n gives the twin statement | new, immediate |
| F1 (d) | the twin statement iff for every N some column x != 0 reaches no twin column below N | `twin_sink` and `sink_closed` give the two directions; the statement is new |
| F1 (e) | highSink n gives levelFree n; highSink n gives baseFree; the twin statement gives highSink n | not decided |
| F2 | from a column above the floor some maximal floor walk ends at a twin column or a floor stop; every maximal one does; floorSink n k fails iff every maximal floor walk from m_k ends at a floor stop | not decided; `step_col_bound` gives the descent |
| F3 (a) | the slot s of a row is 1 mod N_k; if a prime factor is +-1 mod N_k so is its cofactor; a composite slot below F_k^2 has no prime factor +-1 mod N_k | `mirror_slot_class` gives the class; the split laws are new |
| F3 (b) | which gears below F_k divide s | K82 (`opposite_slot`: only for divisors of the opposite leg, which are >= F_k) and K84 (`slot_return`: d \| s iff r* = 2 mod d) say nothing that restricts them; `slot_free` leaves the base free mod each d |
| F3 (c) | a floor-stop row: s composite, every prime factor below F_k | WRITTEN this session from F3 (a) |
| F4 (a)-(c) | the floor stop by size; the largest-prime walk; whether K50-K96 forbid floor stops at one level or at all levels | not decided |

### 2.3 Predictions

The check (section 4) covers the 20 leg trees of session 135 (n = 1..10, k = 1, 2) and level 3 for n = 1, 2, 3.
The legs of the 20 trees and the peer's lower bounds for H were in view when these were written; the level-3
predictions are blind.
- K1. F1 (a)-(d), F2 and F3 (a) hold and are proved in the kernel (file LineSK97Floor, importing LineSK96Sink).
- P1 (level 3, blind). floorSink holds at n = 1, 2, 3 (3 of 3). A twin column one step from the leg column at exactly 1
  of the 3.
- P2. Over the 20 trees, rows whose own column is a floor stop: between 15 and 22. Floor stops in all (every node of
  the floor-walk trees): between 15 and 40.
- P3. The least number of gears in the slot of a floor stop found: 2.
- P4. floorSink holds at all 20 trees.
- L1 (law checks). Every row slot is 1 mod N_k: 0 exceptions. Every composite row slot below F_k^2 has no prime factor
  +-1 mod N_k: 0 exceptions. Every floor walk ends at a twin column or a floor stop: 0 exceptions.

### 2.4 Refutation

- F2 is refuted by a maximal floor walk ending at a column that is neither a twin column nor a floor stop; F3 (a) by a
  composite slot below F_k^2 with a prime factor +-1 mod N_k.
- P1 is refuted if floorSink fails at some n <= 3 at level 3, or if the number of level-3 trees with a twin column one
  step from the leg is 0, 2 or 3. P2 if a count falls outside its range. P3 if the least is 3 or more. P4 by a tree
  without floorSink.
- If F2 failed, the child to open next would be the third kind of end.

### 2.5 Scorecard (filled in section 4)

| item | prediction | result |
|---|---|---|
| K1 | F1 (a)-(d), F2, F3 (a) PROVED | held: all in `LineSK97Floor` (30 theorems, 9 definitions, 0 errors, no `sorryAx`) |
| P1 | floorSink 3 of 3 at level 3; one-step twin column at exactly 1 of 3 | held: 3 of 3; one step at n = 1 only |
| P2 | floor-stop rows 15-22; floor stops in all 15-40 | held: 17 rows; 29 floor stops (not blind: the legs were in view) |
| P3 | least number of gears in a floor-stop slot: 2 | held: 2 |
| P4 | floorSink at 20 of 20 | held: 20 of 20 |
| L1 | 0 exceptions in each | held: every row slot 1 mod N_k (0 exceptions); 22 composite row slots below F_k^2, 0 with a factor +-1 mod N_k; every leaf of every tree a twin column or a floor stop (0 capped) |

## 3. Kernel: `proofs/LineSK97Floor.lean`

Imports `LineSK96Sink`, inside `namespace LineS`; 391 lines, 9 definitions, 30 theorems. Built with
`lake env lean --threads=1 -o .lake/build/lib/lean/LineSK97Floor.olean LineSK97Floor.lean`: exit 0, no warnings.
Audit `session136_axioms.txt` (through K97): 1303 blocks, 0 errors, `sorryAx` 0; the new file: 22 theorems on
`propext, Quot.sound, Classical.choice`, 4 on `propext, Quot.sound` (`abs_dvd_of`, `split_one`, `split_neg`,
`deep_slot`), 4 on `propext` only (`sink_no_pstep`, `freach_above`, `floor_dichotomy`, `high_twin`).

| name | statement |
|---|---|
| `aboveFloor`, `pstep`, `fstep`, `freach`, `floorStop`, `floorSink`, `highSink`, `twinUnb`, `floorFree` | the definitions of section 1; `floorFree n`: floorSink n k at unboundedly many k |
| `above_ne` | a column above the floor is not 0 |
| `floor_keep` | if x reaches y (full relation) and y is above the floor of level k, so is x |
| `abs_dvd_of` | \|1 - 6z\| = \|p\| and p \| M give (1 - 6z) \| M |
| `pstep_creach` | a prime step is a step of the reach graph |
| `pstep_lt` | a prime step lowers the column: \|z\| < \|x\| |
| `sink_no_pstep` | a twin column has no prime step |
| `freach_above`, `freach_creach` | a floor walk from a column above the floor stays above it; it is a walk of the reach graph |
| `floor_end` | from every column above the floor, some floor walk ends at a twin column or a floor stop |
| `maximal_end` | every maximal floor walk from a column above the floor ends at a twin column or a floor stop |
| `floor_dichotomy` | no floor walk from x reaches a twin column iff every maximal floor walk from x ends at a floor stop |
| `tc_iter_ge` | for X >= 6: T^k(X) >= 6 and T^k(X) >= 3^k X |
| `leg_above` | the leg column of level k of a base n >= 1 is above the floor of level k |
| `leg_dichotomy` | floorSink n k fails iff every maximal floor walk from the leg column ends at a floor stop |
| `slot_floor` | F1 (a): slotRow n k gives floorSink n k |
| `level_high` | F1 (b): levelFree n gives highSink n |
| `high_twin` | F1 (c): highSink n gives the twin statement |
| `twin_iff_reach` | F1 (d): the twin statement iff for every N some column x != 0 reaches no twin column y with \|y\| < N |
| `level_floor`, `floor_high` | levelFree n gives floorFree n; floorFree n gives highSink n |
| `split_one`, `split_neg` | N \| ab - 1 and a = 1 (resp. -1) mod N give b = 1 (resp. -1) mod N |
| `class_floor` | a = +-1 mod N and a != +-1 give \|a\| >= N - 1 |
| `slot_no_deep` | s = 1 mod N, s = p c, p = +-1 mod N, p, c != +-1 give \|s\| >= (N - 1)^2 |
| `deep_slot` | for 6 \| N: a column whose member 1 - 6z is +-1 mod N has 1 + 6z = 1 mod N |
| `col_of_prime` | a prime q >= 5 with q >= 6P - 1 has a column z, \|1 - 6z\| = q, with \|z\| >= P |
| `leg_step` | the leg column of level k is a twin column or has a prime step above the floor |
| `leg_not_stop` | the leg column is never a floor stop |

## 4. The check (`session136b.py`, `session136b_out.txt`; `session136c.py`, `session136c_out.txt`)

Every leg of the 23 trees factors completely (sympy; 0 numbers capped; the largest, level 3 n = 3, Y + 1 =
59779 * 120074026624398979403194983601). The rows with their slots, and the floor-walk trees down to every end, are
printed in full in `session136b_out.txt`. Summary (prime steps; largest twin column with its members):

| k | n | floorSink | twin one step | largest twin column (members) | nodes | twin | floor stops | floor-stop rows |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | yes | yes | 33 (197, 199) | 1 | 1 | 0 | 0 |
| 1 | 2 | yes | yes | -3 (19, 17) | 3 | 1 | 1 | 1 |
| 1 | 3 | yes | yes | -18 (109, 107) | 3 | 1 | 1 | 1 |
| 1 | 4 | yes | yes | 135 (809, 811) | 3 | 2 | 0 | 0 |
| 1 | 5 | yes | yes | 12 (71, 73) | 7 | 3 | 0 | 0 |
| 1 | 6 | yes | yes | -87 (523, 521) | 3 | 1 | 1 | 1 |
| 1 | 7 | yes | yes | -333 (1999, 1997) | 3 | 1 | 1 | 1 |
| 1 | 8 | yes | yes | -12 (73, 71) | 9 | 3 | 2 | 1 |
| 1 | 9 | yes | yes | -3 (19, 17) | 5 | 2 | 0 | 0 |
| 1 | 10 | yes | yes | 18 (107, 109) | 8 | 4 | 1 | 1 |
| 2 | 1 | yes | no | -10 (61, 59) | 5 | 1 | 1 | 1 |
| 2 | 2 | yes | no | 1613 (9677, 9679) | 11 | 4 | 2 | 2 |
| 2 | 3 | yes | yes | -378 (2269, 2267) | 14 | 3 | 3 | 1 |
| 2 | 4 | yes | yes | 25483 (152897, 152899) | 7 | 3 | 1 | 0 |
| 2 | 5 | yes | yes | 4728708 (28372247, 28372249) | 15 | 6 | 2 | 1 |
| 2 | 6 | yes | yes | 98413875 (590483249, 590483251) | 14 | 6 | 2 | 2 |
| 2 | 7 | yes | no | 707 (4241, 4243) | 8 | 1 | 2 | 0 |
| 2 | 8 | yes | no | 29725 (178349, 178351) | 7 | 2 | 3 | 2 |
| 2 | 9 | yes | no | -12 (73, 71) | 10 | 2 | 2 | 0 |
| 2 | 10 | yes | yes | -5472 (32833, 32831) | 16 | 6 | 4 | 2 |
| 3 | 1 | yes | yes | 29336496705 (176018980229, 176018980231) | 12 | 3 | 4 | 2 |
| 3 | 2 | yes | no | 3407 (20441, 20443) | 15 | 5 | 2 | 0 |
| 3 | 3 | yes | no | 3667608 (22005647, 22005649) | 25 | 4 | 5 | 1 |

- The largest twin columns at level 1 and level 2 agree with the peer's lower bounds for H (all 20).
- Twin columns in the tower of level k (3^k \| y): every one-step twin column (a row column is in the tower); beyond
  the rows, one: level 3, n = 2, column 270 (1619, 1621), reached at depth 4 through column 2968 (17807), which is not
  in the tower.
- The 40 floor stops (distinct per tree), each with its composite member factored completely (`session136c_out.txt`):

| k | n | column x | tower | prime member | composite member | gears | largest gear / F_k | class mod N_k |
|---|---|---|---|---|---|---|---|---|
| 1 | 2 | 15 | yes | -89 | 91 = 7 * 13 | 2 | 13 / 17 | 1 |
| 1 | 3 | 9 | yes | -53 | 55 = 5 * 11 | 2 | 11 / 17 | 1 |
| 1 | 6 | 15 | yes | -89 | 91 = 7 * 13 | 2 | 13 / 17 | 1 |
| 1 | 7 | -6 | yes | 37 | -35 = 5 * 7 | 2 | 7 / 17 | 1 |
| 1 | 8 | 8 | no | -47 | 49 = 7^2 | 2 | 7 / 17 | 13 |
| 1 | 8 | 15 | yes | -89 | 91 = 7 * 13 | 2 | 13 / 17 | 1 |
| 1 | 10 | -6 | yes | 37 | -35 = 5 * 7 | 2 | 7 / 17 | 1 |
| 2 | 1 | 9 | yes | -53 | 55 = 5 * 11 | 2 | 11 / 53 | 1 |
| 2 | 2 | -27 | yes | 163 | -161 = 7 * 23 | 2 | 23 / 53 | 1 |
| 2 | 2 | 9 | yes | -53 | 55 = 5 * 11 | 2 | 11 / 53 | 1 |
| 2 | 3 | -101 | no | 607 | -605 = 5 * 11^2 | 3 | 11 / 53 | 43 |
| 2 | 3 | -13 | no | 79 | -77 = 7 * 11 | 2 | 11 / 53 | 31 |
| 2 | 3 | 729 | yes | -4373 | 4375 = 5^4 * 7 | 5 | 7 / 53 | 1 |
| 2 | 4 | 19 | no | -113 | 115 = 5 * 23 | 2 | 23 / 53 | 7 |
| 2 | 5 | -37 | no | 223 | -221 = 13 * 17 | 2 | 17 / 53 | 49 |
| 2 | 5 | 9 | yes | -53 | 55 = 5 * 11 | 2 | 11 / 53 | 1 |
| 2 | 6 | -27 | yes | 163 | -161 = 7 * 23 | 2 | 23 / 53 | 1 |
| 2 | 6 | 9 | yes | -53 | 55 = 5 * 11 | 2 | 11 / 53 | 1 |
| 2 | 7 | 29 | no | -173 | 175 = 5^2 * 7 | 3 | 7 / 53 | 13 |
| 2 | 7 | -16 | no | 97 | -95 = 5 * 19 | 2 | 19 / 53 | 13 |
| 2 | 8 | -11 | no | 67 | -65 = 5 * 13 | 2 | 13 / 53 | 43 |
| 2 | 8 | -396 | yes | 2377 | -2375 = 5^3 * 19 | 4 | 19 / 53 | 1 |
| 2 | 8 | 9 | yes | -53 | 55 = 5 * 11 | 2 | 11 / 53 | 1 |
| 2 | 9 | 400 | no | -2399 | 2401 = 7^4 | 4 | 7 / 53 | 25 |
| 2 | 9 | -13 | no | 79 | -77 = 7 * 11 | 2 | 11 / 53 | 31 |
| 2 | 10 | -16 | no | 97 | -95 = 5 * 19 | 2 | 19 / 53 | 13 |
| 2 | 10 | 53 | no | -317 | 319 = 11 * 29 | 2 | 29 / 53 | 49 |
| 2 | 10 | -27 | yes | 163 | -161 = 7 * 23 | 2 | 23 / 53 | 1 |
| 2 | 10 | 9 | yes | -53 | 55 = 5 * 11 | 2 | 11 / 53 | 1 |
| 3 | 1 | 40797 | yes | -244781 | 244783 = 7 * 11^2 * 17^2 | 5 | 17 / 161 | 1 |
| 3 | 1 | 44 | no | -263 | 265 = 5 * 53 | 2 | 53 / 161 | 103 |
| 3 | 1 | 28 | no | -167 | 169 = 13^2 | 2 | 13 / 161 | 7 |
| 3 | 1 | -81 | yes | 487 | -485 = 5 * 97 | 2 | 97 / 161 | 1 |
| 3 | 2 | -66 | no | 397 | -395 = 5 * 79 | 2 | 79 / 161 | 91 |
| 3 | 2 | -37 | no | 223 | -221 = 13 * 17 | 2 | 17 / 161 | 103 |
| 3 | 3 | 273 | no | -1637 | 1639 = 11 * 149 | 2 | 149 / 161 | 19 |
| 3 | 3 | -1088 | no | 6529 | -6527 = 61 * 107 | 2 | 107 / 161 | 115 |
| 3 | 3 | 235 | no | -1409 | 1411 = 17 * 83 | 2 | 83 / 161 | 115 |
| 3 | 3 | -153 | no | 919 | -917 = 7 * 131 | 2 | 131 / 161 | 55 |
| 3 | 3 | -9963 | yes | 59779 | -59777 = 23^2 * 113 | 3 | 113 / 161 | 1 |

- Every floor stop has exactly one prime member (40 of 40). 20 floor stops lie in the tower, and all 20 are rows; the
  other 20 are out of the tower, and their composite members are in classes other than 1 mod N_k.
- Recurring floor stops: column 9 (53; slot 55 = 5 * 11) at level 1 for n = 3 and at level 2 for n = 1, 2, 5, 6, 8, 10;
  column -27 (163; slot 161 = 7 * 23) at level 2 for n = 2, 6, 10; column 15 (89; 91 = 7 * 13) at level 1 for
  n = 2, 6, 8; column -6 (37; 35) at level 1 for n = 7, 10.

## 5. The statements

### F1, the links

- (a) PROVED (`slot_floor`). What the pieces give: `col_size` puts a row column y of level k above the floor
  (\|y\| >= 3^k); `leg_rows_reach` makes it reachable; `prime_floor` and `member_floor` say every prime of a leg and
  both members of a tower column are at least F_k. The floor walk: if the leg member that 1 - 6y divides is composite,
  one prime step from m_k lands on y; if it is prime, `prime_dvd_cases` gives y = +-m_k and the walk is empty or the
  mirror.
- (b) PROVED (`level_high`), and in two links: `level_floor` (levelFree n gives floorFree n) and `floor_high`
  (floorFree n gives highSink n). The chain: levelFree n => floorFree n => highSink n => twinUnb.
- (c) PROVED (`high_twin`).
- (d) PROVED (`twin_iff_reach`): one direction from `sink_closed` (a twin column y0 with \|y0\| >= N reaches only
  +-y0 and 0), the other from `twin_sink`.
- (e) The converses. OPEN, each:
  - highSink n => levelFree n. highSink lets the twin column sit at any depth of the leg tree; levelFree asks for it at
    depth one. In the check, 7 of 23 trees reach their twin columns only at depth 2 or more (level 2: n = 1, 2, 7, 8, 9;
    level 3: n = 2, 3). The step from depth to depth one is the box itself. Next test: none on this converse alone.
  - highSink n => baseFree: baseFree is the depth-one statement over all bases; the same gap.
  - twinUnb => highSink n: the twin columns a leg tree holds are fixed by the factor tree of its legs; a large twin
    column elsewhere is reached from m_k only if one of its members divides a member on the walk. No law in K50 to K97
    connects them.

### F2, the two ends

PROVED (`floor_end`, `maximal_end`, `floor_dichotomy`, `leg_dichotomy`). The descent is `pstep_lt`: a prime step
lowers \|x\| (from `step_col_bound`, 5\|z\| <= \|x\| + 1, and the case k = 0 of the step, where the target is the mirror
and the member is the prime itself, excluded by "composite").

The floor stop exactly: a column x with \|x\| >= 3^k, not a twin column, each composite member a product of gears below
F_k. On a floor walk from m_k every floor stop has one prime member (WRITTEN, L97.8): every column after the first is
the target of a prime step or the mirror of one, so one of its members is +-p with p prime; m_k itself is never a floor
stop (`leg_not_stop`). Measured: 40 of 40.

With composite-divisor steps (the full relation): a composite member M also steps to the column of every proper
divisor d (d is prime to 6, so d = +-(1 - 6z)), and that column is above the floor iff \|d\| >= F_k. The descent holds
(`step_col_bound`), so the dichotomy holds with the full stop: each composite member has every proper divisor below
F_k. The largest proper divisor of M is M / g, g its least gear, so a full stop has \|M\| < g F_k < F_k^2 for every
composite member (WRITTEN, L97.9). Six of the 40 prime-step floor stops are not full stops: 605 (55 >= 53), 4375,
2375, 2401, 244783, 59777. The floor stops by prime steps with composite member above F_k^2 continue under the full
relation; the full stops lie in the band F_k - 2 <= \|M\| < F_k^2.

### F3, the first step below a row (SH)

- (a) PROVED. The slot s = 2 - r* is 1 mod N_k (`mirror_slot_class`). A prime factor p of s that is +-1 mod N_k forces
  its cofactor into the same class (`split_one`, `split_neg`); both are then at least F_k (`class_floor`), so a
  composite slot with such a factor has \|s\| >= F_k^2 (`slot_no_deep`). A prime factor of a composite slot can be
  deep at k (= +-1 mod N_k) only when \|s\| >= F_k^2, and then the cofactor (prime or not) is in the same class and at
  least F_k. Measured: 22 composite slots below F_k^2 in the 23 trees, 0 with such a factor; slots with deep factors
  above F_k^2: for example 1691 = 19 * 89 at level 1 (s = -1691 = (-19)(89), both -1 mod 18).
- (b) A gear g with 5 <= g < F_k is never +-1 mod N_k (`class_floor`: such a class forces \|g\| >= F_k), so its class
  is g itself. K82 `opposite_slot` restricts only the divisors of the opposite leg (all >= F_k); K84 `slot_return`:
  g \| s iff r* = 2 mod g, and `slot_free` leaves the base free mod g. No law in K50 to K97 keeps any gear below F_k out
  of a slot. Measured: 5, 7, 11, 13, 17, 19, 23, 97, 113 divide floor-stop row slots.
- (c) A floor-stop row (WRITTEN from (a), (b)): s = +-(product of gears g_1 ... g_j, each 5 <= g_i <= F_k - 2), with
  - the classes: g_1 ... g_j = +-1 mod N_k with the sign of s (a relation among units of the residues mod N_k, none of
    them +-1);
  - the size: \|s\| >= F_k - 2, and j >= log\|s\| / log(F_k - 2), so j >= 2 always and j >= 3 above (F_k - 2)^2;
  - measured: 20 floor-stop rows, j = 2 (91, 55, 35, 161, 485), 3 (59777), 4 (2375), 5 (4375, 244783).

### F4, the floor stop as an object

- (a) By size alone every size is allowed: products of gears below F_k exist at every size (5^j). The check holds
  floor stops above F_k^2: 4375 = 5^4 * 7 at level 2 (F_2^2 = 2809), 244783 = 7 * 11^2 * 17^2 and 59777 = 23^2 * 113
  at level 3 (F_3^2 = 25921). Below F_k^2 the composite member of a floor stop has at least 2 gears; above F_k^2 (more
  exactly above (F_k - 2)^2) at least 3.
- (b) The walk through the largest prime of each slot ends at a twin column or at a column whose composite member has
  its largest gear below F_k: a floor stop. What the construction says about the largest prime P(s) of a row slot: if s
  has a factor +-1 mod N_k then P(s) >= F_k (from (a)); otherwise no law in K50 to K97 bounds P(s) below.
- (c) At one level: nothing in K50 to K97 forbids it. The leg column is never a floor stop (`leg_not_stop`), so the
  failure of floorSink n k needs every row column to be a non-twin column and every floor walk below the rows to end at
  a floor stop. At all levels from some level on (= not floorFree n): nothing in K50 to K97 forbids it; floorFree n is
  implied by levelFree n and implies highSink n (`level_floor`, `floor_high`). OPEN.

## 6. The mechanism

- First step, the rows. The floor is carried by class. Every prime of a leg of level k is +-1 mod N_k (`prime_floor`),
  so every row column is in the tower (3^k \| z) and above the floor; the leg column is a twin column or has a prime step
  above the floor (`leg_step`), so it is never a floor stop.
- Second step, the slot of a row. The slot is 1 mod N_k. The class carries the floor only through factors +-1 mod N_k;
  these come in same-class pairs (`split_one`, `split_neg`) and only when \|s\| >= F_k^2 (`slot_no_deep`). A gear below
  F_k has no class of its own mod N_k beyond itself (`class_floor`), so a gear below the floor can enter any slot.
- After. A factor +-1 mod N_k of a slot is a tower prime, and its own slot is again 1 mod N_k (`deep_slot`): the row
  law repeats exactly in the tower. A factor out of the tower is above the floor by size only, and its slot carries no
  class mod N_k; the floor is then carried by size alone.
- What a floor stop is made of: one prime member p >= F_k (the step's target) and one member that is a product of at
  least 2 gears below F_k. In the tower the gears multiply to +-1 mod N_k with the sign of the slot; out of the tower
  there is no class condition (the 20 out-of-tower stops of the check have classes 7, 13, 19, 25, 31, 43, 49, 55, 91,
  103, 115).
- The floor stops at the edge of the tower recur across bases: the smallest rows (53, 89, 163, 37) divide the legs of
  many bases, and their slots (55, 91, 161, 35) are products of two gears below F_k. A row p divides the leg of level k
  of base n for n in fixed classes mod p (the leg of level k is a polynomial in n), so a small floor-stop row recurs
  with period p in the base. The column 3^k itself (members F_k, F_k + 2) is the lowest tower column: a twin column at
  k = 1 (17, 19), a floor stop at k = 2 (53, 55 = 5 * 11), and at k = 3 F_3 = 161 = 7 * 23 is no row.

## 7. The converging question

Is there a law under which, at unboundedly many levels, some floor walk from the leg column does not end at a floor
stop? No law found. The candidates:

- (i) Depth one: `slot_floor` (slotRow n k gives floorSink n k); with level_floor it is levelFree n => floorFree n. The
  box restated.
- (ii) A row whose slot is deep at k (every prime factor +-1 mod N_k): every prime of the slot is a tower prime >= F_k,
  each with a slot again 1 mod N_k, and the walk can stay in the tower. The construction offers: such a slot is at least
  F_k^2 with its factors in same-class pairs (`slot_no_deep`), and the tower repeats (`deep_slot`). Nothing forces a
  row to have one. The one tower twin column of the check found below the rows (270 at level 3, n = 2) was reached
  through a column out of the tower.
- (iii) The walk through the largest prime: what stops it is a prime p >= F_k whose partner p +- 2 is a product of
  gears below F_k. That is the floor stop itself.
- (iv) The floor stops of level k as a set: S_k = the columns above the floor whose composite members are products of
  gears below F_k. It is fixed by the gears below F_k. The construction places the leg column outside S_k at every
  level (`leg_not_stop`); it says nothing on whether a row column lies outside S_k beyond the class of its slot.

The stop object: **the smooth slot of a tower prime**, a prime r = +-1 mod N_k (a row or a deep factor of a slot) whose
slot 2 - r* is a product of gears below F_k; a relation g_1 ... g_j = 1 mod N_k (with sign) realised at the size of r.
floorSink n k fails exactly when every row of the leg has a smooth slot or a subtree whose every end is a floor stop.

What remains for highSink n: floorFree n (floorSink at unboundedly many levels) gives highSink n. For the box: levelFree
n, the depth-one case.

**Next test: LW, the largest-row walk.** From the largest prime of the legs of level k (the largest row), step each time
to the column of the largest prime factor of the composite member. Statement: for every n >= 1 and every k >= 1, LW
ends at a twin column above the floor. A floor stop on LW needs a product of gears below F_k as large as the largest
row's slot; the test reads whether the largest row's walk ever meets a smooth slot.

## 8. Counterpoints and adjudications

1. Counterpoint: floorSink at 23 of 23 trees shows a law. Adjudication: it is a check. 16 of the 23 are one step
   (slotRow); the other 7 hold the twin column deeper. floorFree n stays OPEN.
2. Counterpoint: a floor stop can have both members composite. Adjudication: only a column that is the start of a
   walk; every later column has a prime member (the step's target), and the start m_k is never a floor stop
   (`leg_not_stop`). L97.8 is WRITTEN; 40 of 40 in the check.
3. Counterpoint: the tower twin columns are the rows. Adjudication: one tower twin column lies below the rows (270 at
   level 3, n = 2), reached through a column out of the tower; the tower is not carried along that walk.
4. Counterpoint: P2 was predicted with the legs in view. Adjudication: P2 records only the counts; the level-3
   predictions (P1) were blind and held.
5. Counterpoint: prime steps understate the reach graph. Adjudication: under the full relation the stops shrink to
   composite members below g F_k < F_k^2 (L97.9); 6 of the 40 floor stops continue. The dichotomy and the kernel links
   hold for both; the twin sink (K96) is on the full relation.
6. Counterpoint: `slot_no_deep` might make every slot above F_k^2 carry the floor. Adjudication: FALSE AS STATED by
   the instance 244783 = 7 * 11^2 * 17^2 (level 3, n = 1), a slot above F_3^2 = 25921 with every factor below 161.
   `slot_no_deep` says only that a deep factor needs \|s\| >= F_k^2, not the converse.

## 9. Laws

- **L97.1 (floor end).** From every column above the floor of level k, every maximal floor walk ends at a twin column
  or a floor stop, and some floor walk ends. PROVED (`floor_end`, `maximal_end`, `pstep_lt`).
- **L97.2 (floor dichotomy).** floorSink n k fails iff every maximal floor walk from the leg column ends at a floor
  stop. PROVED (`floor_dichotomy`, `leg_dichotomy`, `leg_above`).
- **L97.3 (the leg column is never a floor stop).** PROVED (`leg_step`, `leg_not_stop`, `col_of_prime`).
- **L97.4 (the links).** levelFree n => floorFree n => highSink n => twinUnb; slotRow n k => floorSink n k; twinUnb
  iff for every N some column reaches no twin column below N. PROVED (`slot_floor`, `level_floor`, `floor_high`,
  `level_high`, `high_twin`, `twin_iff_reach`).
- **L97.5 (slot split).** A slot 1 mod N_k with a prime factor +-1 mod N_k has its cofactor in the same class and is
  at least F_k^2. PROVED (`split_one`, `split_neg`, `class_floor`, `slot_no_deep`).
- **L97.6 (the tower repeats).** A column whose member is +-1 mod N_k (6 \| N_k) has its other member 1 mod N_k: a
  deep factor of a slot is a row-like object of the same level. PROVED (`deep_slot`).
- **L97.7 (gears below the floor are classless).** A gear 5 <= g < F_k is never +-1 mod N_k. PROVED (`class_floor`).
- **L97.8 (a floor stop on a walk has a prime member).** WRITTEN.
- **L97.9 (full stops).** Under composite-divisor steps, a stop has every composite member below g F_k < F_k^2, g its
  least gear. WRITTEN.

## 10. Open items

- floorFree n for every n >= 1. OPEN; next test LW (section 7).
- F1 (e): highSink n => levelFree n; highSink n => baseFree; twinUnb => highSink n. OPEN.
- L97.8, L97.9 in the kernel.
- The period of a small floor-stop row in the base (a row p recurs with period p): WRITTEN in section 6, a statement
  to prove from the leg polynomial.
- From session 135: L96.7 in the kernel; whether the depth is unbounded.

## 11. Files

- `work/S/session136.md` (this record); `work/S/session136b.py`, `session136b_out.txt` (the 23 trees in full);
  `work/S/session136c.py`, `session136c_out.txt` (the 40 floor stops); `work/S/session136_axioms.txt`.
- `C:/dev/primes/proofs/LineSK97Floor.lean` (and its object file).
- `work/S/session135.md`: record points of section 0.1 applied.

## 12. Record points from the check of session 136 (applied in session 137)

- The node label. The node and twin counts of the table in section 4 are by signed column (x and -x counted apart).
  By unsigned column two rows differ: k = 1, n = 8 has 8 nodes and 2 twin columns (signed: 9 and 3); k = 1, n = 9 has
  4 nodes and 1 twin column (signed: 5 and 2; the pair 17 / 19 is the columns 3 and -3).
- LW, as posed in section 7, is FALSE AS STATED. The walk from the largest row, stepping each time to the largest
  prime factor of the composite member, ends at a twin column above the floor at 17 of the 23 trees and at a floor
  stop at six: (k, n) = (1, 2) column 15 (89; 91 = 7 * 13), (1, 8) column 8 (47; 49 = 7^2), (2, 3) column 101 (607;
  605 = 5 * 11^2), (2, 5) column 37 (223; 221 = 13 * 17), (2, 7) column 29 (173; 175 = 5^2 * 7), (2, 9) column 400
  (2399; 2401 = 7^4). My reading of LW is the same; the six instances are reproduced in `session137c_out.txt`.
- floorSink n k is not universal. It fails at level 1 for n = 34 and n = 2600 (n <= 3000) and at level 2 for n = 11
  (n <= 30). The three trees are reproduced in full in `session137c_out.txt` and recorded in `session137.md`
  section 4.3. The statement that can hold at every base is floorFree n (unboundedly many levels).
- F3 (b): the sentence "No law in K50 to K97 keeps any gear below F_k out of a slot" is FALSE AS STATED. Instance:
  base 3, gear 5, side +. side_clear (K93) fixes the character of X^2 - 4 = 320 = 5 * 8^2 at every row by its side;
  gear 5 in the slot fixes r mod 5, and reciprocity turns that into the character of 5 at r. Session 137 puts the law
  in the kernel (`side_cell`, LineSK98Slot).
- `deep_slot`: with 6 | N the second case of its hypothesis (N | (1 - 6z) + 1) never occurs; the statement is its
  first case.
- Recurring stop primes: beside 53, 163, 89 and 37, the primes 223, 97 and 79 each end walks in 2 of the 23 trees;
  they are not in the tower.