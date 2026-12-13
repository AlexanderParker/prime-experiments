# Session 142, line S: how a kept walk reaches a twin column when no row of the leg has a prime slot

Child of session 141 (the keep tree). Target: the mechanism of the keep tree. Sections 0 to 2 were written before
`session142b.py` was written or run; the results follow from section 3.

## 0. Definitions used here

- Base n >= 1, X = 6n, T(x) = x^3 - 3x, legs T^k(X) -+ 1, N_k = 2 * 3^(k+1), F_k = N_k - 1.
- A row of level k is a prime r >= 5 dividing a leg of level k (a prime leg is its own row). r* = r if r = 1 mod 6,
  else -r. The slot is s = 2 - r*. The column of r is x with r* = 1 - 6x; the slot is then 1 + 6x.
- Depth d(a) = the largest j with a = +-1 mod N_j (`atDepth`, K101).
- A kept step goes from a prime p of depth >= k to a prime gear g of the slot of p with d(g) >= k. The keep tree
  K_k(n) is the set of primes reached from the rows by kept steps; a walk ends at a prime with a prime slot.
- keepSink n k: some prime of K_k(n) has a prime slot. rowTwin n k: some row has a prime slot, or both legs are prime.
- A deep twin column of level j: a column z with 3^j | z and both members |1 - 6z|, |1 + 6z| prime. Write
  q- = |1 - 6z| and q+ = |1 + 6z|.
- The deep part D of a slot s at level k: the product of the prime powers of s whose primes have depth >= k. The
  shallow part E: the rest, signed so that s = D * E.

## 1. The theory before computing

A kept step from p lands on the deep twin column z exactly when q- or q+ divides the slot 1 + 6x_p. Because
q- divides 1 - 6z and q+ divides 1 + 6z, and both are prime to 6,

    q- | 1 + 6x  <=>  q- | x + z,        q+ | 1 + 6x  <=>  q+ | x - z.

So the column z draws the columns x = z mod q+ and x = -z mod q- toward it: two teeth, at the offsets +z and -z
from the origin, repeated with the periods of the two members. This is one half of `tooth_column` (K64), read at
the slot member of the row's column instead of at a leg. The base fixes the leg modulo q- and q+, and through it
only the product of its rows' residues. Which teeth the rows sit on is fixed by how the leg splits into rows. The
theory: the reach is carried by the row, and no object of the base fixes it.

The depth condition is the same kind of object. A slot at depth k splits as D * E with both parts at depth k. A
kept step exists exactly when D != 1. Nothing in the tower ties the slot's prime factors to the classes +-1 mod N_k;
the product law only forces E's shallow factors to cancel each other to depth k.

## 2. Pre-registration

### KW1, the shallow part of a slot

What the kernel already gives:
- (a) `pm_prod` (K101) puts D at depth k. `pm_cancel` (K101), or `keep_both` (K102) applied factor by factor, then
  puts E at depth k. (a) is decided: PROVED by K101/K102, no new theorem.
- (b) as stated ("E is 1 or has at least two distinct prime factors, because no power of a single shallow prime is
  +-1 mod N_k") is decided before any computation: FALSE AS STATED. Instance: 7 = 7 mod 18 has depth 0, and
  7^3 = 343 = 19 * 18 + 1 has depth 1. So E = 343 is a single shallow prime power at depth 1.
- What K101 does give: `least_twice`. Among the prime factors of E counted with multiplicity, the least depth occurs
  at least twice. So E is 1 or has at least two prime factors counted with multiplicity.
- The corrected (b), to be proved in the kernel: if q has depth exactly d and 3 does not divide e, then q^e has depth
  exactly d. Hence a shallow part that is a single prime power q^e needs 3 | e. (The full form, 3^(k - d(q)) | e,
  is the 3-adic lifting of the exponent; it is written, not formalised.)
- What (b) forbids for the slot of a row: the slot cannot be D * q^e with one shallow prime q and 3 not dividing e.
  In particular, one shallow prime to the first power never completes a slot.
- What it forces on a slot whose deep part is a single prime g: s = +-g (the slot is prime, and the walk ends), or
  s = g * E with |E| >= F_k (`keep_gear`) and E with at least two shallow prime factors counted with multiplicity.

Test KW1 (can fail only if the corrected law is wrong): over the slots of every prime of every keep tree at level 1,
n = 1..3000, and of the 26 trees of session 141:
- E is at depth k: 0 exceptions predicted.
- E != +-1 has its least depth at least twice, counted with multiplicity: 0 exceptions predicted.
- E a single prime power has 3 | e: 0 exceptions predicted. Predicted count of such E: 0 to 3 (q^3 >= 125).

### KW2, the cases

Kernel: nothing decides it. Statement KW2: each of the 230 bases (level 1, n <= 3000, keepSink without rowTwin) has a
kept walk of length 1, that is, a row whose slot has a member of a deep twin column of level >= 1 as a gear.
- Prediction: FALSE. A step shrinks a prime by a factor >= 17 (`keep_step`), and level-1 rows reach 5.8 * 10^12, so
  walks of length 2 fit; base 12 already has one (21943 -> 593 -> 17). Predicted number of bases whose shortest walk
  has length >= 2: 1 to 30. Longest shortest walk: <= 3.
- Refutation: all 230 have a walk of length 1.
- Child if it fails: the intermediate prime, read by the teeth of KW3 at its own column.
- Gate: the script must reproduce primes-ce's split at level 1, n = 1..3000: 2,601 rowTwin, 230 keep-only, 169 none,
  and the first fifteen of the 230 with the twin members reached.

### KW3, the reach of a fixed twin column

Kernel: K64 `tooth_column` holds both teeth of a leg pair together; its single half at the slot is not in the kernel.
The new theorem `slot_tooth` gives the two teeth. K99 `slot_pow` gives a consequence (if q | slot(r) then r* is a
d-th power mod q exactly when 2 is), not a cause.
- S3a (identity check): for every row r of level 1, n = 1..3000, and z in {3, 12} (members 17, 19 and 71, 73),
  "q- or q+ divides the slot" equals "q- | x + z or q+ | x - z". 0 exceptions predicted.
- S3b (what fixes the reach): the base fixes n mod q, hence every leg mod q at every level and the tower period of q.
  Statement: the reach of q from the level-1 rows is not fixed by n mod q. Prediction: for each q in {17, 19, 71, 73},
  every class n mod q contains a base whose rows reach q and a base whose rows do not. Refutation: one class (each
  has at least 41 bases) in which all bases reach q, or none do.
- Predicted fraction of bases reaching q: 10% to 35% for 17 and 19; 2% to 12% for 71 and 73.
- The object that carries the reach is then the row's column x modulo q (equivalently, the split of the leg into
  rows modulo q).

### KW4, the level

Kernel: `gear_level` (K101) and the definition of a kept step decide that a kept walk at level k ends at a twin
column of level >= k (law M1 below). Nothing decides which columns are reached.
- On the 12 level-2 trees (n = 1..12): list the deep twin columns of level >= 2 reached. Prediction: the six
  recorded in session 141 at n = 3, 4, 5, 6, 10, 12 and no others.
- P4: at each of the five trees with floorSink and not keepSink (n = 1, 2, 7, 8, 9 at k = 2), the keep tree is the
  rows alone: every row's slot has D = 1. That is decided by KW1: the slot is all shallow, its shallow part cancels
  to depth 2. Refutation: a kept step at any of the five. A tree with a kept step is then decided by KW3: its deep
  gears are off the teeth of every deep twin column, and the walk stops at a prime with D = 1.

### The mechanism and the mirror

- M1 (law): if keepSink n k holds, the twin column reached has level >= k and members >= F_k. PROVED by
  `gear_level` (K101) and `keep_gear` (K102). Not a test.
- M2 (the mirror test): kept walks from the + leg rows and from the - leg rows of one level meet when they reach a
  common twin column. Kernel: `legs_one_tree` and `meet_iff_reach` (K66) say the two legs are one column tree, so
  the column walk meets itself at the leg column. They do not force the two legs' prime walks to share a twin
  column. Prediction: among the 230, at most 10% have a twin column reached from both legs. Refutation: more than
  50%.
- The converging question, theory before computing: no law forces it. The reach is two teeth per deep twin column
  at the row's column, and the depth condition is a class of index 3^k at the slot's gears. Both are carried by
  how a leg splits into rows; the tower fixes the leg, not its split.

### Scorecard

| id | prediction | refuted by |
|---|---|---|
| KW1(a) | PROVED by K101/K102 | - |
| KW1(b) as stated | FALSE AS STATED (7^3 = 1 mod 18) | - |
| KW1 check | 0 exceptions on three counts | one exception |
| KW2 gate | 2,601 / 230 / 169 | any other split |
| KW2 | FALSE: 1 to 30 bases need length >= 2; longest shortest walk <= 3 | all 230 of length 1 |
| S3a | 0 exceptions | one exception |
| S3b | every class mod q has both outcomes, q = 17, 19, 71, 73 | one uniform class |
| reach rate | 10-35% (17, 19); 2-12% (71, 73) | outside |
| KW4 columns | the six of session 141 | another |
| P4 | the five trees have no kept step | a kept step at one |
| M2 | <= 10% of the 230 meet | > 50% |

## 3. Results (`session142b.py` with `session142b_out.txt` and `session142c_out.txt`; `session142d.py` with `session142d_out.txt`)

A defect in the first run, recorded: `depth(E)` looped forever when E = +-1 (E * E - 1 = 0). The script now skips
E = +-1 and asserts that `depth` is never called on +-1. The first run was stopped; nothing was read from it.

### 3.1 Gate

Level 1, n = 1..3000: rowTwin 2,601, keepSink without rowTwin 230, neither 169. The first fifteen keep-only bases
and the twin members reached agree with primes-ce's list entry by entry: (35, 17), (44, 17 and 19), (75, 17),
(82, 73), (83, 17 and 181), (102, 109), (129, 17), (130, 19 and 107), (134, 19 and 73), (151, 19 and 271),
(156, 4967), (172, 17, 19 and 71), (186, 17), (187, 17), (193, 17). Gate passed.

### 3.2 KW1

7,634 slots read (distinct (prime, level) over every keep tree at level 1, n <= 3000, and the twelve level-2 trees);
2,945 have D = 1.

| check | exceptions |
|---|---|
| E at depth k | 0 |
| E != +-1 has its least depth at least twice, counted with multiplicity | 0 |
| E a single prime power q^e has 3 \| e | 0 (42 such E) |

The 42 single-prime-power shallow parts: 5^3 (30 times), 7^3 (8 times), 13^3, 31^3, 67^3 (once each), 7^6 (once, at
p = 10470763). Every one is a cube or a sixth power, as `pow_keep` requires; the predicted count (0 to 3) was wrong,
the law holds. Every slot in session142c_out.txt and in section 3.6 below is printed with its complete
factorization (sympy `factorint`, no cap).

### 3.3 KW2: the cases

Every kept walk of every one of the 230 bases is printed in `session142c_out.txt` (130 KB): the legs with their
factorizations, then per walk the row and its leg, each slot with its factorization, D and E, each kept gear's depth,
the twin column (z, members, level) and the length.

| shortest kept walk | bases |
|---|---|
| 1 | 209 |
| 2 | 20 |
| 3 | 1 |

All walks: 317 of length 1, 163 of length 2, 24 of length 3. A walk that starts at a prime leg takes its first step
to a row of the other leg (section 4.3), so these counts include such walks; the shortest-walk table does not depend
on them, because the other leg's rows are rows too.

The 21 bases with no walk of length 1, with their shortest walk:

| n | row (leg) | slot = factorization | gear (depth) | its slot | end (twin column, level) |
|---|---|---|---|---|---|
| 156 | 15472133 (+) | 15472135 = 5 * 7 * 442061 | 442061 (1) | 442063 = 89 * 4967 | 4967 (z = 828: 4967, 4969; level 2) |
| 375 | 20449943 (+) | 20449945 = 5 * 61 * 67049 | 67049 (1) | 67051 = 19 * 3529 | 19 (z = 3; level 1) |
| 440 | 915911 (-) | 915913 = 541 * 1693 | 1693 (1) | -1691 = -19 * 89 | 19 (z = 3; level 1) |
| 474 | 434023001 (+) | 434023003 = 613 * 708031 | 708031 (1), then 2467 (1) | -708029 = -7 * 41 * 2467; -2465 = -5 * 17 * 29 | 17 (z = 3; level 1), length 3 |
| 1124 | 2415176839 (+) | -2415176837 = -449 * 1747 * 3079 | 3079 (3) | -3077 = -17 * 181 | 17 (z = 3; level 1) |
| 1175 | 18468487 (+) | -18468485 = -5 * 7 * 527671 | 527671 (1) | -527669 = -47 * 103 * 109 | 109 (z = 18; level 2) |
| 1349 | 980149483 (+) | -980149481 = -163 * 6013187 | 6013187 (1) | 6013189 = 7 * 13^3 * 17 * 23 | 17 (z = 3; level 1) |
| 1411 | 221797 (+) | -221795 = -5 * 7 * 6337 | 6337 (1) | -6335 = -5 * 7 * 181 | 181 (z = 30; level 1) |
| 1428 | 11867588693 (+) | 11867588695 = 5 * 137 * 17324947 | 17324947 (1) | -17324945 = -5 * 11 * 269 * 1171 | 269 (z = 45; level 2) |
| 1481 | 13238629883 (+) | 13238629885 = 5 * 13 * 149 * 1366921 | 1366921 (1) | -1366919 = -17 * 80407 | 17 (z = 3; level 1) |
| 1630 | 798839729 (-) | 798839731 = 37 * 21590263 | 21590263 (1) | -21590261 = -7 * 11 * 23 * 73 * 167 | 73 (z = 12; level 1) |
| 1887 | 115341407 (-) | 115341409 = 53 * 2176253 | 2176253 (2) | 2176255 = 5 * 17 * 25603 | 17 (z = 3; level 1) |
| 1944 | 809216873 (+) | 809216875 = 5^4 * 701 * 1847 | 701 (2) | 703 = 19 * 37 | 19 (z = 3; level 1) |
| 2033 | 1038898151 (-) | 1038898153 = 10259 * 101267 | 101267 (1) | 101269 = 7 * 17 * 23 * 37 | 17 (z = 3; level 1) |
| 2089 | 124022539 (+) | -124022537 = -31 * 1307 * 3061 | 3061 (1) | -3059 = -7 * 19 * 23 | 19 (z = 3; level 1) |
| 2243 | 197383013 (-) | 197383015 = 5 * 593 * 66571 | 593 (2) | 595 = 5 * 7 * 17 | 17 (z = 3; level 1) |
| 2374 | 169530533 (-) | 169530535 = 5 * 1321 * 25667 | 25667 (1) | 25669 = 7 * 19 * 193 | 19 (z = 3; level 1) |
| 2407 | 46902007 (-) | -46902005 = -5 * 47 * 199583 | 199583 (3) | 199585 = 5 * 179 * 223 | 179 (z = 30; level 1) |
| 2569 | 721338139 (+) | -721338137 = -13^2 * 139 * 30707 | 30707 (1) | 30709 = 7 * 41 * 107 | 107 (z = 18; level 2) |
| 2617 | 73044756251 (+) | 73044756253 = 7 * 42611 * 244889 | 244889 (2) | 244891 = 19 * 12889 | 19 (z = 3; level 1) |
| 2806 | 90041117633 (+) | 90041117635 = 5 * 7 * 2572603361 | 2572603361 (2) | 2572603363 = 11 * 19 * 211 * 58337 | 19 (z = 3; level 1) |

Fourteen of the 21 end at the column z = 3 (17, 19), whose members are the two smallest primes of depth >= 1
(F_1 = 17).

### 3.4 KW3: the reach of (17, 19) and (71, 73)

- S3a: every level-1 row of n = 1..3000, read at z = 3 and z = 12: "q- or q+ divides the slot" equals "x = -z mod q-
  or x = z mod q+". 0 exceptions.
- Reach, every class n mod q in full in `session142b_out.txt`:

| q | partner | bases reaching q from a row | with the partner as a row | by another row | classes n mod q with one outcome only |
|---|---|---|---|---|---|
| 17 | 19 | 1,466 | 948 | 699 | none |
| 19 | 17 | 1,491 | 1,059 | 624 | none |
| 71 | 73 | 364 | 246 | 127 | 41 (0 of 42 bases) |
| 73 | 71 | 386 | 254 | 139 | none |

- The class 41 mod 71 is reached above 3000. 73 is a row of level 1 for n in the 6 classes 8, 22, 30, 43, 51, 65 mod
  73; the least n = 41 mod 71 among them is n = 3023 (rows 19, 73, 5237, 43237, 1779983, 3352373; 73 reaches 71).
  The least non-partner prime of depth >= 1 whose slot holds 71 is 3761 (slot 3763 = 53 * 71); it is a row for the
  6 classes 162, 1752, 1847, 1914, 2009, 3599 mod 3761, and the least n = 41 mod 71 among them is n = 18643.
- The classes where q itself divides a leg (leg mod q = 0 in the tables) reach q more often (for 17: 102 to 114 of
  176 or 177, against 70 to 80 elsewhere). q never divides its own slot, so the reach there runs through other rows.
  The mechanism of the excess is not read in this session (OPEN, section 6).

### 3.5 The mirror

- Among the 230, a twin column is reached from both legs at 124 bases. 107 of the 230 have a prime leg.
- With the walks that start at a prime leg left out, 17 of 230 meet: 44, 172, 585, 870, 1163, 1192, 1329, 1564,
  1565, 1749, 1843, 1869, 1952, 2450, 2755 at z = 3; 358 at z = 30; 2740 at z = 18.
- Record point of session 143 (split checked by primes-ce): 15 of the 17 are walks of length 1 on both legs to the
  same twin column, instances of C6 (`row_align_same`, `row_align_cross`, K76; `same_target`, K77). Two need a walk
  of length 2 on one leg: n = 1163 and n = 2755, both at z = 3. These two are the open cases.

### 3.6 KW4: the twelve level-2 trees

Every keep-tree prime with its slot, factorization, gear depths, D and E is in `session142b_out.txt`. The twin
columns reached:

| n | twin columns reached (level) |
|---|---|
| 3 | z = 378 (2267, 2269) (3) |
| 4 | z = 18 (107, 109) (2) |
| 5 | z = 18 (107, 109) (2); z = 4728708 (28372247, 28372249) (2) |
| 6 | z = 18 (107, 109) (2); z = 98413875 (590483249, 590483251) (2) |
| 10 | z = 5472 (32831, 32833) (2) |
| 12 | z = 4590 (27539, 27541) (3) |
| 1, 2, 7, 8, 9, 11 | none |

The five trees with floorSink and not keepSink:

| n | kept steps | the primes at which every walk stops (slot = factorization, gear depths) |
|---|---|---|
| 1 | prime leg 7761799 -> 53, 146449 | 53: 55 = 5 * 11 (0, 0); 146449: -146447 = -7 * 20921 (0, 0) |
| 2 | 29717551 -> 757 | 53: 55; 163: -161 = -7 * 23; 757: -755 = -5 * 151; 1889: 1891 = 31 * 61; 48383: 48385 = 5 * 9677 (all depth 0) |
| 7 | prime leg 404600056291243 -> 487, 830800936943 | 487: -485 = -5 * 97 (0, 0); 830800936943: 830800936945 = 5 * 7 * 23737169627 (0, 0, 1) |
| 8 | prime leg 1347328721904049 -> 53, 2377, 10694697787 | 53: 55; 2377: -2375 = -5^3 * 19 (0, 1); 10694697787: -10694697785 = -5 * 67 * 179 * 178349 (0, 0, 1, 0) |
| 9 | prime leg 3892267978155703 -> 1440883, 2701307447 | 1440883: -1440881 = -13 * 23 * 61 * 79 (all 0); 2701307447: 2701307449 = 4451 * 606899 (0, 0) |

At all five, every prime at which the walks stop has D = 1 (MEASURED; KW1 does not decide it: KW1 says only that a
kept step exists iff D != 1). The one kept step that is not from a prime leg is at n = 2: the row 29717551, slot
-29717549 = -37 * 757 * 1061 with depths 1, 2, 1, so D = 757 and E = -39257 = -37 * 1061, two primes of depth 1 whose
product is at depth 2 (`least_twice`, `two_depth`); the walk stops at 757, whose slot -755 = -(5 * 151) has D = 1.
(Record point of session 143: the earlier sentence "every prime other than a prime leg has D = 1" was false at n = 2,
row 29717551.)

### 3.7 Kept steps on the 26 trees, by definition (the session 141 record point)

| definition | count |
|---|---|
| kept edges (p, g) from primes without a prime slot, prime legs counted as rows, per tree, summed | 43 |
| the same with cofactor != +-1 (every such edge has one, since an edge with cofactor +-1 starts at a prime slot) | 43 |
| kept steps from every keep-tree prime, the ends included, per tree, summed | 70 |
| kept edges with prime legs not counted as rows, per tree summed, and distinct over the 26 trees | 10 |

primes-ce's 43 is the first line. Session 141's 10 is the last: its script took rows from the composite legs only.
The 33 further edges are the steps from a prime leg to the rows of the other leg.
### 3.8 The excess reach where q divides a leg (`session142d_out.txt` section 4)

In the classes n mod q where q divides a leg L, the rows of the other leg L' reach q through their cofactor column:
with r* (1 - 6t) = L'*, K82 `slot_shift` gives slot(r) = L* - 6 t r*, so q | slot(r) exactly when q | t
(`opposite_slot`). A prime other leg has t = 0 and always reaches q.

| q | bases with q dividing a leg | reached by a row of the other leg | of these by a prime other leg (t = 0) | by a row with q \| t, t != 0 | reached otherwise | exceptions to K82 |
|---|---|---|---|---|---|---|
| 17 | 1,059 | 457 | 216 | 251 | 172 | 0 |
| 19 | 948 | 412 | 180 | 247 | 146 | 0 |
| 71 | 254 | 59 | 47 | 12 | 13 | 0 |
| 73 | 246 | 60 | 46 | 14 | 12 | 0 |

(The 216 and 251 count reaching rows, the 457 bases; a base can have both.) This is the excess of section 3.4: it
is K82's cross-leg step, not a new law.

## 4. Kernel: `proofs/LineSK103Shallow.lean` (imports `LineSK102Keep`, namespace `LineS`, 6 theorems, 103 lines)

| name | statement |
|---|---|
| `pow_lift` | 3^(2d+2) divides (1 + 3^(d+1) a)^e - 1 - e 3^(d+1) a |
| `pow_keep_one` | for 3 not dividing b and e: (1 + 3^(d+1) * 2b)^e is not at depth d + 1 |
| `pow_keep` | q at depth d and not d + 1, 3 not dividing e: q^e is not at depth d + 1 |
| `shallow_single` | q of exact depth d < k with q^e at depth k gives 3 \| e |
| `slot_single` | s = D * q^e at depth k, D at depth k, q of exact depth d < k gives 3 \| e |
| `slot_tooth` | (1 - 6z) \| 1 + 6x iff (1 - 6z) \| x + z; (1 + 6z) \| 1 + 6x iff (1 + 6z) \| x - z |

Build: `lake env lean --threads=1 LineSK103Shallow.lean`, exit 0, empty log; olean written by hand
(`lean -o`). No sorry, admit, native_decide or axiom in the file. Audit (`session142_axioms.txt`): 1,402 theorems
through K103, 0 errors, sorryAx 0. Five of the six new theorems use propext, Classical.choice and Quot.sound;
`slot_tooth` uses propext and Quot.sound. The build logs are kept outside `work/S`.

## 5. The mechanism

1. The two teeth (`slot_tooth`). A kept step from a prime p at column x lands on the deep twin column z exactly when
   x = -z modulo q- or x = z modulo q+. The column z draws the columns at offsets -z and +z from the origin, repeated
   with the periods of its two members. Prior art: the single half of K64 `tooth_column`, read at the slot.
2. What fixes the reach. The row's column modulo q (S3a, 0 exceptions; PROVED). The base fixes n mod q, hence the
   legs mod q and the tower period of q; it does not fix which primes divide the leg. A prime p of depth >= k is a
   row of level k for 2 * 3^k classes of n mod p (K91 `window_order`); for p != q these classes are independent of
   n mod q (CRT). So every class n mod q holds bases at which any given reaching prime is a row. WRITTEN (CRT and
   `window_order`), with the instances n = 3023 (row 73) and n = 18643 (row 3761) in the class 41 mod 71.
3. The deep part. A kept step exists exactly when D != 1. Both parts of a slot are at depth k (`pm_prod`,
   `pm_cancel`). The shallow part E has its least depth at least twice (`least_twice`), and a single prime power
   in it has its exponent divisible by 3 (`pow_keep`, `shallow_single`, `slot_single`). The cheapest shallow
   parts are the cubes 5^3 = 125 = -1 mod 18 and 7^3 = 343 = 1 mod 18, and products of two shallow primes such
   as 35 = -1 mod 18. At the five level-2 trees every prime at which a walk stops has D = 1 (MEASURED); the row
   29717551 at n = 2 has D = 757 and steps to 757 (record point of session 143).
4. The cross-leg step (K82). For a row r of one leg with cofactor column t (r* (1 - 6t) = that leg's member), the
   slot is the other leg moved by 6 t r*: slot(r) = L'* - 6 t r* (`slot_shift`). A row d of the other leg divides
   slot(r) exactly when d | t (`opposite_slot`); a prime leg has t = 0 and its slot is the other leg
   (`slot_prime_leg`). This is the mirror inside the keep tree, and the one place where the two legs' walks are tied
   by construction. Re-derivation: K82; section 3.8 checks it with 0 exceptions.
5. From level k to level k + 1. A kept step at level k + 1 is a kept step at level k (`depth_mono`). The rows of
   level k + 1 of base n are the rows of level k of the base n' with 6n' = T(6n) (iteration of T). So
   keepSink n (k + 1) gives keepSink n' k with the twin column at level >= k + 1. What is cut is every gear of depth
   exactly k. The twin columns in reach at level k have members >= F_k (`keep_gear`). At level 1 the most frequent
   end is z = 3, the floor cell (F_1, F_1 + 2) = (17, 19) (`floor_col`): 14 of the 21 bases with no length-1 walk
   end there. At level 2 the floor cell is (53, 55), not a twin column.
6. The level of the end (law M1). If keepSink n k holds, the twin column reached has level >= k and members >= F_k
   (`gear_level`, `keep_gear`). PROVED. The level grows with k exactly along the k at which keepSink n k holds; the
   construction gives no more than that.
7. The owner's mirror point, on the keep tree. The kept walks of the + leg and the - leg meet by construction when
   one leg is prime (t = 0: its walk enters every row of the other leg), and otherwise exactly when the cross-leg
   condition d | t of point 4 holds somewhere along the walks. Among the 230: 124 meet, 107 of them with a prime leg;
   without the prime leg's walks 17 meet, all at the small columns z = 3, 18, 30. Of the 17, 15 are length-1 walks on
   both legs to one twin column (C6: K76 `row_align_same`, `row_align_cross`; K77 `same_target`); n = 1163 and
   n = 2755 (z = 3) need a length-2 walk on one leg and are the open cases (record point of session 143). The alignment that is forced is the
   one at t = 0; nothing in the construction forces t = 0 or d | t at unboundedly many k.

## 6. Decisions, counterpoints and adjudications

### 6.1 Scorecard

| id | prediction | result | verdict |
|---|---|---|---|
| KW1(a) | PROVED by K101/K102 | - | PROVED (`pm_prod`, `pm_cancel`, `keep_both`) |
| KW1(b) as stated | FALSE AS STATED | 7^3 = 343 = 1 mod 18, 7 of depth 0 | FALSE AS STATED |
| KW1(b) corrected | 0 exceptions | 0, 0, 0 over 7,634 slots | PROVED (`pow_keep`, `shallow_single`, `slot_single`) |
| count of single-prime-power E | 0 to 3 | 42 | FALSE AS STATED |
| KW2 gate | 2,601 / 230 / 169 | as predicted, first fifteen agree | gate passed |
| KW2 | FALSE: 1 to 30 bases need length >= 2; longest <= 3 | 21 bases; longest 3 (n = 474) | as predicted (KW2 FALSE AS STATED) |
| S3a | 0 exceptions | 0 | as predicted; PROVED (`slot_tooth`) |
| S3b | every class n mod q has both outcomes | class 41 mod 71: 0 of 42 bases reach 71 | FALSE AS STATED (n <= 3000) |
| reach rate | 10-35% (17, 19), 2-12% (71, 73) | 48.9%, 49.7%, 12.1%, 12.9% | FALSE AS STATED |
| KW4 columns | the six trees of session 141 | as predicted | as predicted |
| P4 | no kept step at the five | kept steps at all five | FALSE AS STATED |
| M2 | <= 10% of the 230 meet | 124 (53.9%) | FALSE AS STATED |

### 6.2 Counterpoints and adjudications

- KW1(b) as stated. Counterpoint: "two distinct prime factors" is what `least_twice` gives when the least depth is
  carried by distinct primes. Adjudication: `least_twice` counts with multiplicity; a cube of one shallow prime
  completes depth 1 (343, 125). FALSE AS STATED; the corrected form is in the kernel.
- Count of single-prime-power E. Counterpoint: 125 = -1 mod 18 is the smallest shallow part of all, so any slot
  125 * D with D deep qualifies. Adjudication: the count was a guess at a frequency; the law holds with 0 exceptions.
- KW2. Counterpoint: walks that start at a prime leg inflate the walk counts. Adjudication: the shortest-walk table
  is taken over all rows, the other leg's rows included, so it does not depend on them. 209 of 230 bases have a
  walk of length 1; 21 need 2 or 3. KW2 FALSE AS STATED, as predicted.
- S3b. Counterpoint: CRT puts a base reaching 71 in every class mod 71 (n = 3023 via 73, n = 18643 via 3761).
  Adjudication: the statement as registered, inside n <= 3000, is refuted at the class 41 mod 71. The structural
  form "no class of n mod q forbids the reach" is WRITTEN (section 5, point 2). The reverse form, "no class forces
  it", holds at every class in the range (every class has a non-reaching base) and is MEASURED, not proved.
- Reach rate. Counterpoint: the prediction counted rows other than the partner; the partner q +- 2 is itself a row
  for 2 * 3 = 6 classes of n mod q +- 2 (`window_order`), about 32% of bases for 19 and 35% for 17. Adjudication:
  FALSE AS STATED. Read by other rows, the rates are 23.3%, 20.8%, 4.2%, 4.6%, inside the predicted ranges.
- P4. Counterpoint: four of the five trees take their kept steps from a prime leg, whose slot is the other leg
  (K82), so those steps land on rows and add no prime. Adjudication: FALSE AS STATED. At all five every prime at which a walk
  stops has D = 1 (MEASURED, not decided by KW1); the one step that is not from a prime leg (n = 2:
  29717551 -> 757, the row 29717551 has D = 757) stops at 757, whose slot -755 = -5 * 151 has D = 1. KW3 decides none of the five.
- M2. Counterpoint: 107 of the 230 have a prime leg, whose walk enters the other leg's rows by construction (K82,
  t = 0). Adjudication: FALSE AS STATED. Without the prime leg's walks, 17 of 230 meet (7.4%), inside the
  prediction. The forced meeting is the prime leg.

## 7. The converging question

No law in hand forces, at unboundedly many k, a row of level k whose slot has a deep part carrying a member of a deep
twin column of level >= k, or a kept walk that continues to one. The exact objects that stop it:

- The split of the leg into rows, read at two residues: the row's column modulo q+- (two teeth per deep twin
  column, `slot_tooth`) and the depth class of the slot's gears modulo N_k (D != 1). The tower fixes the leg
  T^k(6n) +- 1 and with it the leg modulo any q; it does not fix which primes divide the leg. Every class of n
  modulo q holds bases with any given reaching prime as a row (WRITTEN, CRT and `window_order`).
- The one forced alignment is K82's cross-leg step at t = 0: a prime leg's kept walk enters every row of the other
  leg. It needs a prime leg, and the construction does not force a prime leg at unboundedly many k.

What remains for keepFree n: at unboundedly many k, a row of level k on a tooth of a deep twin column of level >= k,
directly or through kept steps. This asks for the split of T^k(6n) +- 1, the same object as levelFree n, with two
further residue conditions. For the keep tree as a route the verdict is ROOT: its remaining gap is the root
question restated. For the box: levelFree n stands as the box; keepFree n sits between levelFree n and highSink n
(session 141) and adds no lever. (Session 143 gives this verdict its counterpoint and adjudication: `session143.md`
section 6.3, `unstick_S.md` section 13.)

Next test on that object (DROPPED in session 143: r* = 2 mod d for a row d of the other leg is `opposite_slot`, C12,
K82, sessions 121 and 122, a re-derivation; the next test is the one of `session143.md`). The cross-leg step is the one place where the construction ties a row of one leg to the
other leg. The two leg members satisfy L* + L'* = 2 (they are the two members of the leg column), so modulo a row d
of L' the leg L is 2: L* = r* c = 2 mod d for every row r of L with cofactor c. The kept step r -> d happens exactly
when r* = 2 mod d, that is when c = 1 mod d (`opposite_slot`: d | t with c = 1 - 6t). The residue 2 of one leg
modulo a row of the other leg is either carried by one row (a cross step) or spread over several. Statement for the
next session, refuted by one base: at every level k at which neither leg is prime, some row d of one leg has some
row r of the other leg with r* = 2 mod d. Pre-register its prediction before computing, with the level-1 bases of
this session as the gate (17 of the 230 meet without a prime leg; the cross steps are listed in session142c_out.txt).
## 8. Open items

- CLOSED here: KW1 (a) and the corrected (b), in the kernel; KW2, decided (209 of 230 by length 1, 21 by length 2
  or 3); KW3, the reach is the row's column on two teeth, not a class of the base; KW4, the five stops (D = 1 at
  every prime where a walk stops: MEASURED, not decided by KW1; record point of session 143); the excess reach where
  q divides a leg (section 3.8, K82).
- Measurement with no structural content: the rates of section 3.4. The 17 meetings without a prime leg: 15 are C6
  instances (K76, K77); n = 1163 and n = 2755 (z = 3, a length-2 walk on one leg) are OPEN cases.
- ROOT (root question in disguise): keepFree n, read through the split of the leg (section 7).
- OPEN on the part alone: "no class of n mod q forces the reach of q" (MEASURED at every class mod 17, 19, 71, 73
  for n <= 3000; no proof). The next test of section 7 (the residue 2 of a leg modulo the rows of the other leg) is
  dropped as a re-derivation of C12 (K82); see `session143.md`.
- WRITTEN, kernel-ready: the CRT statement of section 5, point 2 (for every class c mod q and every prime p != q of
  depth >= k there is n = c mod q with p a row of level k), from K91 `window_order` and Mathlib's CRT.
- WRITTEN: the full lifting law, q of exact depth d gives q^e of exact depth d + v_3(e); the kernel has the case
  3 not dividing e.

## 9. Files

- `work/S/session142.md` (this file); `session142b.py` with `session142b_out.txt` and `session142c_out.txt`
  (the 230 cases in full); `session142d.py` with `session142d_out.txt`; `session142_axioms.txt`.
- `C:/dev/primes/proofs/LineSK103Shallow.lean` (imports `LineSK102Keep`); olean written by hand.
- `session141.md` record points applied (section 5, section 6).