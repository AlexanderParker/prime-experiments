# Session 114, line S: the equivalence chain, and what the construction fixes about the mirror slot of a row

Parent: session 113 (the level legs, K74). Spawned by its open statement (an empty fiber of the level map) and by
primes-ce's point that the forms of S101-S113 meet in one object: a row q of some level of n whose mirror slot
|2 - q*| is prime, above R. Routing: the brief came from primes-ce; primes-e8 is not listed, so the report goes to the
sender.

Reconciliation of S113. The count "gear 53 is the smallest gear of 18 of 110 level-2 legs (13 minus, 5 plus)" was
wrong: the row (n = 3, level 1, minus, 53) was counted as level 2. The count is 17 (12 minus: n = 1, 2, 5, 12, 47, 58,
100, 107, 213, 217, 220, 270; 5 plus: n = 10, 45, 52, 147, 238), as primes-ce found. session113.md is corrected in
place with a note.

## 1. Pre-registration (written before any computation)

Coordinates. Base n, Y = T^k(6n) = 6m (K74 `six_tower`), R = 6n + 2, L = 6n - 2. A row of level k is a prime q >= 5
dividing a leg Y -+ 1. Its signed value q* = +-q with q* = 1 mod 6, written q* = 1 - 6y (column y). Its mirror slot is
p* = 2 - q* = 1 + 6y: the column y holds the pair {|1 - 6y|, |1 + 6y|} = {6|y| - 1, 6|y| + 1}. The signed leg is
L* = Y + 1 (plus leg) or 1 - Y (minus leg), L* = 1 mod 6; L* = q* c* with signed cofactor c* = 1 - 6t.

Theory.
(1) The chain. For every integer n, with no further hypothesis:
  (a) some row of some level k >= 1 of n is a twin member with the row above R (q > 6n + 2);
  (b) n has a successor edge (K68 `succEdge`);
  (c) the one tree of the level-k column m (K66 `level_one_tree`) holds a twin column y, |y| > n, one step from a leg
      column (m or -m);
  (d) some signed row q* = 1 - 6y of some level k >= 1 has prime mirror slot 1 + 6y, with |y| > n.
  These are the same statement in four coordinates. (a) <-> (b) is the bound 6n + 2 < 6n' -+ 1 <-> n < n'.
  (b) <-> (d) puts y = n' or -n' by the sign of the row. (c) <-> (d) is K67 `leg_step_iff`: a one-step walk from +-m to y
  is a divisibility of the leg by 1 - 6y. The twin column condition twinBase |y| is Prime (1 - 6y) and Prime (1 + 6y).
(2) The column of a row. The row of level k has q = +-1 mod 3^(k+1) (K59 `gate_depth`) and q* = 1 mod 3. Since
  3^(k+1) cannot divide q* + 1 (that would put 3 | 2), q* = 1 mod 3^(k+1). So 3^(k+1) | 6y, i.e. 3^k | y. Both slots of
  the column are = 1 mod 2 * 3^(k+1) (signed). The mirror slot is again an admissible gear of level k. For an edge
  n -> n' through a row of level k: 3^k | n'.
(3) Pins. A divisor d of Y - delta (delta = -2 for d | R and d | earlier minus legs, delta = +2 for d | L and earlier
  plus legs; K62 `tc_iter_plus_two`, `tc_iter_minus_two`, K65 `gate_later`) with d coprime to c* has:
  - minus-leg row: d | p* iff d | 12t - (delta + 1);
  - plus-leg row: d | p* iff d | (delta - 1) + 12t.
  One residue of the cofactor column t mod d is forbidden; the rest of t mod d is free.
(4) Cofactor. p* c* = 2c* - L*: the mirror slot times the cofactor is the other signed leg 2 - L* shifted by
  2(c* - 1) = -12t (K62 `mirror_offset`). For c* = 1 (the row is the whole leg) the mirror slot is the other leg.
(5) The free part. The construction fixes the signed row q* mod 2 * 3^(k+1) (it is 1) and fixes the product q* c*
  mod every pin divisor. It fixes nothing about q* mod a prime l >= 5 beyond that. The mirror slot is prime iff the
  column y avoids -1/6 mod every prime l <= sqrt(|1 + 6y|); the free part is y mod l for l >= 5, equivalently the
  split of the leg into row times cofactor.

What the kernel already decides (read first).
- (1): K68 `succEdge`, K67 `leg_step_iff`, `leg_step_iff'`, K66 `level_one_tree` hold every part; the chain itself is not
  stated.
- (2): K59 `gate_depth` and K68 `edge_level` decide it in substance; the column statement 3^k | y is not stated.
- (3): K67 `neighbor_tooth_R`, `neighbor_tooth_L` plus the pins (K62, K65); the pinned form is not stated.
- (4): K62 `mirror_offset`, `mirror_offset'` decide it.
- (5): not decided.

Predictions.
- P1 kernel: `rowTwinAbove`, `mirrorPrime`, `treeTwin` with `chain_ab`, `chain_bd`, `chain_cd`, `twin_column`;
  `row_column`, `row_column_y`, `mirror_slot_class`, `edge_three`; `mirror_pin_L`, `mirror_pin_R`.
- P2 data, the rows of levels 1 and 2 of the 55 twin bases n <= 300 (level 1 fully factored; level 2 by trial division
  below 10^6, plus the cofactor when it is prime):
  - 3^k | y for every row, and p* = 1 mod 2 * 3^(k+1): 0 exceptions;
  - Y = delta mod every pin prime d >= 5 with the sign rule of (3): 0 exceptions;
  - the pin law (3) on every row and every pin prime: 0 exceptions;
  - the edges among these rows (twin member, above R) have 3^k | n': 0 exceptions.
- P3 the smallest prime of a composite mirror slot is a pin prime for fewer than 30% of rows: the free part carries
  most of the mirror slot's factors.

Refutation. P2: one exception refutes the law or the script. P3: 50% or more would make the pins the main structure of
the mirror slot; then the next child is the pin structure itself.

Next child, fixed in advance. If P3 holds: the free part is the column y of the row mod primes l >= 5. Open the
column y as an object in its own coordinate: y = 3^k w, and the walk of w under the level map (which w the rows of
the next level take, given those of this level), looking for a mirror walk that carries the avoidance of -1/6 from
one level's rows to the next.

Scorecard.

| Item | Prediction | Result | Verdict |
|---|---|---|---|
| P1 | kernel laws | 3 definitions, 11 theorems (K75) | holds |
| P2 | 0 exceptions on four checks | 0 / 0 / 0 of 2989 / 0 of 56 edges | holds |
| P3 | pin primes < 30% of smallest mirror primes | 35.47% (105 of 296) | FALSE AS STATED; below the 50% switch |

## 2. Setup

Kernel file `proofs/LineSK75Chain.lean` (imports LineSK74Legs). Script `session114.py` with its output
`session114_out.txt`.
- Bases: the 55 twin bases n <= 300, levels 1 and 2.
- Rows: level 1 fully factored; level 2 by trial division by the admissible gears below 10^6, plus the remaining
  cofactor when it is prime. 433 rows in all.
- Pins:
  - delta = -2: the prime factors >= 5 of A = 3n + 1, the leg 6n - 1, and the level-1 minus-leg rows (for level 2);
  - delta = +2: those of B = 3n - 1, the leg 6n + 1, and the level-1 plus-leg rows.
- The mirror slot's smallest prime is found by trial division below 10^6, then a BPSW test.

## 3. Results

The chain (PROVED, `chain_ab`, `chain_bd`, `chain_cd`, `twin_column`). For every integer n, with no hypothesis on n:
rowTwinAbove n <-> (exists n', succEdge n n') <-> mirrorPrime n <-> treeTwin n. Each step is a change of coordinate:
- (a) <-> (b): 6n + 2 < 6n' -+ 1 iff n < n'.
- (b) <-> (d): y = n' for the row 6n' - 1 (signed row -(6n' - 1) = 1 - 6n'), y = -n' for the row 6n' + 1.
- (c) <-> (d): K67 `leg_step_iff`, `leg_step_iff'`.
- twinBase |y| iff Prime (1 - 6y) and Prime (1 + 6y).

The twin-base hypothesis on n is not needed; the level k >= 1 is part of every form. Rows of a level k with
6n + 4 <= 3^(k+1) are above R automatically (K67 `twin_row_above`).

The column of a row (PROVED, `row_column`, `row_column_y`, `mirror_slot_class`, `edge_three`).
- The signed row of level k is 1 mod 3^(k+1): gate_depth gives +-1, and -1 would put 3 | 2 since q* = 1 mod 3.
- So 3^k divides the column y, and both slots 1 -+ 6y are 1 mod 2 * 3^(k+1) (signed). The mirror slot is again an
  admissible gear of level k.
- An edge n -> n' through a row of level k has 3^k | n'. In particular every successor is a multiple of 3.
- Check: 433 rows, 0 exceptions on 3^k | y and on p* = 1 mod 2 * 3^(k+1). 56 edges at levels 1, 2, all with 3^k | n'.

The pins (PROVED, `mirror_pin_L`, `mirror_pin_R`).
- Hypotheses: d | Y - delta, and d coprime to the cofactor 1 - 6t.
- On a minus-leg row, d | p* iff d | 12t - (delta + 1).
- On a plus-leg row, d | p* iff d | (delta - 1) + 12t.
- For d prime >= 5 this forbids exactly one residue of the cofactor column t mod d.
- Check: pin values Y = delta mod d, 0 exceptions; the pin law, 0 exceptions on 2989 checks.

The cofactor (K62 `mirror_offset`, `mirror_offset'`, decided). p* c* = 2c* - L*: the mirror slot times the cofactor
is the other signed leg 2 - L*, shifted by 2(c* - 1) = -12t.

The mirror slots (MEASURED, 433 rows):
- 136 are prime (of these, 56 rows are above R: the edges);
- 105 are composite with smallest prime a pin prime;
- 191 are composite with smallest prime a free prime;
- 1 is composite with no prime below 10^6.

The pin share of the smallest primes is 105 / 296 = 0.3547.

The 56 edges at levels 1, 2, listed in full as (n, level, leg, row, n'):
(1, 1, -, 197, 33), (1, 1, +, 199, 33), (2, 1, -, 19, 3), (3, 1, -, 109, 18), (3, 2, -, 2269, 378),
(5, 1, -, 71, 12), (5, 2, -, 28372247, 4728708), (7, 1, +, 1999, 333), (10, 1, -, 107, 18), (10, 2, -, 32833, 5472),
(12, 2, -, 27541, 4590), (17, 2, -, 109, 18), (23, 2, +, 1621, 270), (25, 2, +, 809, 135),
(32, 1, -, 7077311, 1179552), (32, 1, +, 7077313, 1179552), (33, 2, -, 176018980229, 29336496705),
(33, 2, +, 610924681, 101820780), (40, 2, +, 271, 45), (40, 2, +, 1999, 333), (45, 1, -, 4049, 675),
(47, 1, +, 606079, 101013), (47, 2, -, 811, 135), (52, 2, +, 811, 135), (58, 1, -, 4159, 693), (58, 2, -, 1997, 333),
(72, 1, +, 23831, 3972), (77, 1, +, 62929, 10488), (95, 2, +, 910711, 151785), (100, 1, -, 215998199, 35999700),
(100, 1, +, 215998201, 35999700), (107, 1, +, 2089, 348), (107, 2, -, 42281, 7047), (135, 1, -, 1151, 192),
(135, 1, -, 1279, 213), (135, 2, -, 100547, 16758), (135, 2, +, 10531, 1755),
(135, 2, +, 23504663704008583, 3917443950668097), (147, 1, +, 20717, 3453), (175, 1, -, 31287077, 5214513),
(175, 1, +, 6661, 1110), (177, 1, -, 18541, 3090), (205, 1, -, 4051, 675), (215, 2, +, 2591, 432),
(220, 1, -, 57223, 9537), (220, 2, +, 2593, 432), (242, 1, +, 4866857, 811143), (248, 1, -, 4481, 747),
(248, 2, -, 170101, 28350), (278, 1, -, 4640744627, 773457438), (278, 1, +, 4640744629, 773457438),
(278, 2, +, 10529, 1755), (278, 2, +, 117883, 19647), (287, 2, +, 4967, 828), (298, 1, -, 6344207, 1057368),
(298, 2, +, 17387, 2898).

34 of the 55 bases have an edge at level 1 or 2 in this reading.

The full row table: (n, level, leg, row q, y / 3^k, mirror slot p, smallest prime of p, pin flag, above R). Its 433 rows
are printed in `session114_out.txt`.

## 4. Mechanism

A row is a divisor of a leg; the construction fixes the leg, not its divisors. What it fixes about the row's own value:
- mod 2 * 3^(k+1): the signed row is 1. The 3-part comes from the order law: the row's group has order divisible by
  3^(k+1), and the row is 1 mod 3 as a slot 6y +- 1 with the sign chosen. So the mirror slot 2 - q* is 1 mod
  2 * 3^(k+1): never divisible by 2 or 3, and its column is a multiple of 3^k.
- mod a pin d (a prime of A, of B, or of an earlier leg): the leg is fixed at L* = 2 delta +- 1 mod d. So the product
  q* c* is fixed and the mirror slot is fixed as a function of the cofactor: one residue of t is excluded.
- mod any other prime l >= 5: nothing. The row's residue mod l is free.

So the free part is exactly the column y of the row modulo primes l >= 5, l not a pin. Equivalently: how the leg
splits into row times cofactor. The mirror slot 1 + 6y is prime iff y avoids -1/6 mod every l <= sqrt(|1 + 6y|).

The converging question: no law in K50-K75 constrains y mod a free prime. The pins exclude one residue of the cofactor
per pin prime, which is the same one residue in 1/l that a free prime excludes. Measured: pin and free primes both
appear as smallest primes of mirror slots, 105 and 191 rows.

Prior art: the factorization L* = q* c* and the mirror identity are elementary. Mirror slots prime at a rate are a
twin-prime count; no prior art line is needed beyond that.

## 5. Laws

Kernel file `proofs/LineSK75Chain.lean` (imports LineSK74Legs): 3 definitions and 11 theorems. It was built alone on
one thread; the second build was clean after one name fix (`le_or_gt`). Audit `session114_axioms.txt`: 983 theorems
in 78 files, 0 sorryAx. 8 new theorems rest on propext, Classical.choice and Quot.sound; `prime_neg_iff'`,
`twin_column` and `chain_ab` rest on propext and Quot.sound.

- L75.1 `rowTwinAbove`, `mirrorPrime`, `treeTwin`; `chain_ab`, `chain_bd`, `chain_cd`. PROVED for every integer n: the
  four forms are equivalent.
- L75.2 `twin_column`, `prime_neg_iff'`. PROVED: twinBase |y| iff Prime (1 - 6y) and Prime (1 + 6y).
- L75.3 `row_column`, `row_column_y`. PROVED: a prime q >= 5 with q = |1 - 6y| dividing T^k(X) -+ 1 has 3^(k+1) | 6y
  and 3^k | y (any integer X).
- L75.4 `mirror_slot_class`. PROVED: under L75.3, 2 * 3^(k+1) divides (1 + 6y) - 1 and (1 - 6y) - 1.
- L75.5 `edge_three`. PROVED: a prime q = 6n' + eps >= 5 dividing a leg of level k has 3^k | n'.
- L75.6 `mirror_pin_L`, `mirror_pin_R`. PROVED, the pin law as stated in section 3.
- L75.7 Free part: no law in K50-K75 constrains the column y of a row mod a prime l >= 5 that is not a pin. This is a
  statement about the kernel. MEASURED: 191 of 296 composite mirror slots have a free smallest prime.

## 6. Counterpoints and adjudications

- P3 FALSE AS STATED. "Pin primes are the smallest prime of fewer than 30% of composite mirror slots": measured 35.47%
  (105 of 296).
  - Counterpoint: the pins hold the small primes of A and B. Primes 5, 7, 11, 13 are pins at a base when they divide
    3n -+ 1, and small primes are the most frequent smallest primes. So the share reflects how many small primes are
    pins, not a stronger action of a pin. The pin law excludes one residue of t mod d, the same weight 1/d as a free
    prime.
  - Adjudication: below the registered 50% switch, so the next child stands as registered. The 30% threshold was set
    without the pin content of small primes; it is withdrawn as a number.
- The chain is a change of coordinates.
  - Counterpoint: it adds no new content.
  - Adjudication: it fixes that the four forms are one open statement. The work on any of them is the work on all, so
    the line now has one object, the mirror slot of a row.
- `edge_three`: every successor is a multiple of 3, and of 3^k for a level-k edge. This is a strong structural fact
  about where successors can land.
  - Counterpoint: it is the shape statement of K68 `edge_level` in another coordinate.
  - Adjudication: kept as stated. It is the column form, and it gives the mirror slot its fixed class.

## 7. Where the line stands

One object: a signed row q* = 1 - 6y of some level k >= 1 of n with prime mirror slot 1 + 6y, |y| > n. It is
equivalent to a successor edge and to a twin column of a level tree (K75).
- The construction fixes y = 0 mod 3^k, both slots = 1 mod 2 * 3^(k+1), and the mirror slot mod every pin as a
  function of the cofactor.
- The column y mod every other prime l >= 5 is free.
- In range: 34 of 55 bases have an edge at level 1 or 2, 56 edges in all.

Open items.
- OPEN: every twin base n has a level k >= 1 and a row 1 - 6y of level k with 1 + 6y prime and |y| > n.
  Next test (fixed at registration): the column y = 3^k w as an object in its own coordinate. Read the walk of w
  under the level map, i.e. which w the rows of level k + 1 take given those of level k (K60 `level_transfer`,
  K65 `cross_level`). Look for a mirror walk that carries the avoidance of -1/6 from one level's rows to the next.
- OPEN: the 21 bases with no edge at levels 1, 2 in this reading. Next test: their rows at level 3 (factor below
  10^6, cofactor primality), read against the column law.