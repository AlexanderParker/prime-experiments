# Session 113, line S: the level legs T^k(6n) -+ 1 through the teeth of their gears

Parent: session 112 (the self-class progression, K73). Spawned by its open statement: some tower point T^k(6n)/6 of
every twin base is a twin base, i.e. some level pair T^k(6n) -+ 1 is a twin pair. Routing: the brief came from
primes-ce; primes-e8 is not listed, so the report goes to the sender.

## 1. Pre-registration (written before any computation)

Coordinates. Base n, X = 6n, u + 1/u = X over the closure of F_q, legs of level k: L_k^- = T^k(X) - 1 and
L_k^+ = T^k(X) + 1 (level 0: 6n -+ 1 themselves). A gear is a prime q >= 5. The level-k teeth of q on the minus side are
the residues y mod q with q | T^k(y) - 1, on the plus side those with q | T^k(y) + 1.

Theory.
(a) Two-sided tooth law. q | L_k^- iff ord(u) = 2 * 3^(k+1); q | L_k^+ iff ord(u) = 3^(k+1). The teeth of q at level k
exist only for q = +-1 mod 3^(k+1). They are the values y = w + 1/w with w of order 2 * 3^(k+1) (minus side) or
3^(k+1) (plus side) in the cyclic group F_q^* (q = 1 mod 3^(k+1)) or the norm-one torus of F_(q^2) (q = -1). Each
side has phi(2 * 3^(k+1)) / 2 = phi(3^(k+1)) / 2 = 3^k teeth, 2 * 3^k in all (the S106 count). The tooth is a residue
class: q divides the leg iff 6n mod q is a tooth (K67 `tooth_period`).
(b) Nesting. The level-k teeth are the T-preimages of the level-(k-1) teeth, three over each (w -> w^3 is 3-to-1 on
elements of order 3^(k+1) e onto order 3^k e). A gear q with 3^(K+1) exactly dividing q -+ 1 has teeth at levels
0..K only, 3^(K+1) - 1 in all. Once q catches 6n at level j, T^(j+1)(6n) = -+2 mod q forever (K65 `gate_later`), and
-+2 is never -+1 mod q. So each gear divides at most one leg of the whole tower of a base: the legs of all levels and
both sides are pairwise coprime.
(c) Side law. For a gear q of level k with q = eps mod 3^(k+1): (AB | q) = eps (the half). The side is read by
(6n + 2 | q) when 4 does not divide q - eps: minus side iff (6n + 2 | q) = 1. When 4 divides q - eps,
(6n + 2 | q) = 1 on both sides.
(d) Lucas images. V_(3^k a)(6n) with a > 1 coprime to 6 has legs divisible by the level-k legs (K60
`level_transfer`) and strictly larger: no leg of such an image is prime. Among the odd-index images on the self-class
progression (K73 `dickson_self`), only the tower points can be twin bases.
(e) No finite covering. A gear of level k has q >= 2 * 3^(k+1) - 1 (K67 `row_size`, q odd). So a finite set of gears
cannot divide legs at every level. The class n = 1/3 mod q (q | B) pins 6n at 2 and q divides no leg at any level.
A factor at every level needs one new gear per level, the gears all distinct (by (b)).

Converging question, the exact object. The level map of the base: lambda_n(q) = k when 6n lies on a level-k tooth
of q (side +-), undefined otherwise. Level k is a twin pair iff on each side the only gear with lambda_n(q) = k
(counted with multiplicity) is the leg itself. A factor at every level is a sequence of distinct gears
q_k <= sqrt(T^k(6n) + 1), one per level, with lambda_n(q_k) = k.

What the kernel already decides (read first).
- (a): K58 `order_law_N`, `order_law_N'` (q | leg iff order), K59 `gate_depth`, K67 `row_size` (q = +-1 mod 3^(k+1)),
  K67 `tooth_period` (residue class), K69 `tooth_half` (the half). The count 3^k per side is not in the kernel.
- (b): K65 `gate_later_N`, `gate_later_N'` (pinned at -+2 after the level); the pairwise coprimality of all legs is
  not stated.
- (c): not stated at depth k (K69 `even_gear` holds the level-free version).
- (d): K60 `level_transfer` holds the divisibility; the conclusion "never prime" is not stated.
- (e): K67 `row_size`; the pin at 2 is K62 `tc_iter_minus_two`.

Predictions.
- P1 kernel: `six_tower`; `leg_common_three` (a common divisor of legs of different levels divides 3);
  `legs_disjoint` (any common divisor of two different legs of a base is a unit); `gear_one_leg` (a natural q >= 2
  divides at most one leg); `lucV_lt` (V_j(x) strictly increasing for x >= 3); `image_not_twin`.
- P2 data, the 55 twin bases n <= 300, levels 1..3 (prime factors from full factoring at level 1, trial division by
  the admissible gears below 10^6 at levels 2, 3):
  - every prime factor q of L_k^-+ has q = +-1 mod 3^(k+1): 0 exceptions;
  - (AB | q) = eps for q = eps mod 3^(k+1): 0 exceptions;
  - side law (c): 0 exceptions;
  - all legs of levels 0..3 pairwise coprime: 0 exceptions;
  - tooth counts for gears q < 3000, levels 0..4: 3^k per side when q = +-1 mod 3^(k+1), else 0; T maps the level-k
    teeth 3-to-1 onto the level-(k-1) teeth: 0 exceptions;
  - Lucas images V_j(6n), odd j <= 243 not a power of 3: both legs divisible by the tower legs, none prime:
    0 exceptions.
- P3 twin levels among levels 1..5 of the 55 bases: level 1 at exactly n = 1, 32, 100, 278; levels 2..5 together at
  most 2 bases.
- P4 for each failing leg at levels 1, 2: the smallest gear, its residue class and tooth, printed in full.

Refutation. P2: one exception refutes the law or the script. P3: 3 or more twin levels at levels 2..5 refutes the
reading that the slices grow with the level.

Next child, fixed in advance. If P3 holds: the slices lambda_n^(-1)(k) grow with k, and the tower alone carries few
bases. Open the alignment the owner described: the mirror walks of the two legs of level 0 against the gears of the
level map, i.e. which gears pin 6n at -+2 (q | AB and q | the lower legs, K62) and whether the mirror of a pinned gear
is forced onto a tooth at a later level.

Scorecard.

| Item | Prediction | Result | Verdict |
|---|---|---|---|
| P1 | six kernel laws | `six_tower`, `leg_common_three`, `leg_unit`, `legs_disjoint`, `gear_one_leg`, `lucV_step`, `lucV_grow`, `lucV_lt`, `image_not_twin` (K74) | holds |
| P2 | 0 exceptions on six checks | 0 on five; side law 269 of 479 as registered, 0 with the legs read from the order law | five hold; side law FALSE AS STATED, corrected law MEASURED |
| P3 | level 1: 4 bases; levels 2-5: at most 2 | level 1: 1, 32, 100, 278; levels 2-5: none | holds |
| P4 | smallest gears printed | 163 rows, section 3 | done |

## 2. Setup

The kernel file is `proofs/LineSK74Legs.lean` (imports LineSK73Tower).

Script `session113.py` with output `session113_out.txt`:
- the 55 twin bases n <= 300 and their legs at levels 0..5;
- prime factors at level 1 by full factoring, at levels 2 and 3 by trial division by every prime below 10^6;
- tooth counts and nesting for the 428 gears 5 <= q < 3000 at levels 0..4;
- the 6380 Lucas images V_j(6n), odd j <= 243 not a power of 3;
- twin levels 1..5: trial division by admissible gears below 10^5, then a BPSW test;
- the smallest gear of every composite leg at levels 1 and 2.

Script `session113b.py` with output `session113b_out.txt` checks the side law, as registered and corrected.

## 3. Results

Admissibility and the half (MEASURED, decided by K59 `gate_depth`, K67 `row_size`, K69 `tooth_half`). Every prime
factor found at levels 1..3, 479 factor rows, has q = eps mod 3^(k+1) with eps = +-1 and (AB | q) = eps.
0 exceptions on both.

Tooth counts and nesting (MEASURED, written proof in section 4). Gears 5 <= q < 3000 (428 gears), levels 0..4:
- each side has exactly 3^k teeth when q = +-1 mod 3^(k+1), and none otherwise;
- T maps the level-k teeth of each side 3-to-1 onto the level-(k-1) teeth of the same side.

0 exceptions.

The legs of one base are pairwise coprime (PROVED, `legs_disjoint`, `gear_one_leg`).
- A common divisor of a leg of level j and a leg of level k > j divides 3 (`leg_common_three`). After its level the
  gear sits at -+2 (K65 `gate_later`), and (T -+ 2) - (T +- 1) is 1 or 3.
- Every leg is 6w +- 1 (`six_tower`), so the divisor is a unit. Two legs of one level differ by 2 and are odd.
- Hence a gear q >= 2 divides at most one of all the numbers T^k(6n) -+ 1, k >= 0.
- Check: 3630 pairs of legs of levels 0..5, 0 exceptions.

Lucas images (PROVED, `image_not_twin`). For a > 1 with a = +-1 mod 6, the leg V_(3^k a)(6n) +- 1 is divided by
T^k(6n) +- 1 (K60 `level_transfer`). It is strictly larger (`lucV_lt`), so it is not prime.
- Of the odd-index images on the self-class progression (K73 `dickson_self`), only the tower points V_(3^k)(6n)/6 can
  be twin bases.
- Check: 6380 images, 0 exceptions.

The side law.
- FALSE AS STATED: the registered law (c), "minus side iff (6n + 2 | q) = 1 when 4 does not divide q - eps".
  - Refuting instances: 269 of 479 factor rows, exactly the 269 rows with 4 not dividing q - eps; the first is n = 1,
    level 1, the minus leg 197 itself, where (8 | 197) = -1. Another is n = 2, level 1, q = 19 on the minus leg,
    where (14 | 19) = -1.
  - Counterpoint: the registration swapped the legs.
  - Adjudication: K58 puts ord(u) = 3^(k+1) (odd) on the plus leg T^k + 1 and ord(u) = 2 * 3^(k+1) on the minus leg.
    The corrected law follows from the order law.
- Corrected law, MEASURED with a written proof (section 4):
  - on the plus leg, (6n + 2 | q) = 1;
  - on the minus leg, (6n + 2 | q) = -1 exactly when 4 does not divide q - eps.
  - Check: 0 exceptions on 479 rows (session113b).

| leg | 2-part of q - eps | (6n + 2 / q) | rows |
|---|---|---|---|
| + | 2 | 1 | 136 |
| + | >= 4 | 1 | 99 |
| - | 2 | -1 | 133 |
| - | >= 4 | 1 | 111 |

Twin levels (MEASURED, levels 1..5, 55 bases): level 1 at n = 1, 32, 100, 278; levels 2, 3, 4, 5 at none.

Prime factors found per leg:

| level | factoring | mean distinct factors per leg | max | legs with none found (of 110) |
|---|---|---|---|---|
| 1 | full | 2.055 | 4 | 0 |
| 2 | primes below 10^6 | 1.291 | 5 | 29 |
| 3 | primes below 10^6 | 1.009 | 5 | 44 |

The smallest gear of every composite leg at levels 1, 2 with a factor below 10^6. Each row gives: base n, level,
leg side, gear q, q mod 3^(k+1), and the tooth 6n mod q. Rows are listed in full in `session113_out.txt`, 163 rows.
- At level 1 the smallest gears are 17, 19, 37, 53, 71, 73, 89, 107, 109, 127, ... (the primes = +-1 mod 9).
- At level 2 the gear 53 (= -1 mod 27, the smallest level-2 gear) is the smallest gear of 17 of the 110 legs: 12 minus
  legs and 5 plus legs. (First written as 18 / 13; the row (3, level 1, minus, 53) was miscounted as level 2.
  Corrected in session 114 after primes-ce's count.) Its minus-side level-2 teeth are {3, 6, 12, 17, 18, 19, 30, 46, 48}, which is 9 = 3^2 teeth.
  Its plus-side teeth are their negatives: T is odd (K68 `tc_iter_neg`).
- Two examples: n = 1 at level 2, minus leg 7761797 = 53 * 146449, tooth 6; n = 100 at level 2, minus leg, tooth
  600 mod 53 = 17.

## 4. Mechanism

One gear q >= 5 and one base n: u + 1/u = 6n in the closure of F_q, and u lies in the cyclic group G of order
q - eps, where eps = (AB | q) (F_q^* or the norm-one torus).
- The orbit of 6n under T mod q is the orbit of u under w -> w^3.
- The gear divides the level-k leg exactly when w = u^(3^k) reaches order 3 (plus leg, T^k = -1) or order 6 (minus leg,
  T^k = 1). That happens for at most one k: at the next level the order is 1 or 2 and T sits at +-2 for good.
- So the 3-part of ord(u) fixes the level, the 2-part fixes the leg, and an order with any other prime factor (or with
  4 dividing it) means the gear never divides a leg of this base.

Teeth.
- The level-k teeth of q on the plus leg are y = w + 1/w with ord(w) = 3^(k+1); on the minus leg, ord(w) = 2 * 3^(k+1).
- A cyclic G of order divisible by 2 * 3^(k+1) has phi(3^(k+1)) = phi(2 * 3^(k+1)) = 2 * 3^k such w on each leg.
  They come in pairs w, 1/w, which gives 3^k teeth per leg.
- w -> w^3 maps the elements of order 3^(k+1) e three-to-one onto those of order 3^k e, so T maps level-k teeth three-to-one
  onto level-(k-1) teeth.
- A gear with 3^(K+1) exactly dividing q - eps has 2(1 + 3 + ... + 3^K) = 3^(K+1) - 1 teeth over all its levels. Its
  remaining residues are +-2 and the residues whose u has an order outside 3^j * {1, 2}.

Side.
- 6n + 2 = u + 2 + 1/u = (s + 1/s)^2 when u = s^2 in G. When u is not a square in G, it is -1 times a square mod q, in
  both groups.
- The plus leg has odd order, so u is a square and (6n + 2 | q) = 1.
- The minus leg has order 2 * 3^(k+1), which is a square in G iff 4 divides q - eps.

The twin condition, by teeth.
- n is a twin base iff 6n avoids the level-0 teeth (+-1) of every gear up to sqrt(6n + 1).
- The tower point m_k is a twin base iff 6n avoids the level-k teeth of every gear up to sqrt(T^k(6n) + 1). Only gears
  q = +-1 mod 3^(k+1), with q >= 2 * 3^(k+1) - 1, have such teeth, 3^k per leg.
- The levels draw on disjoint sets of gears of the base (`gear_one_leg`).

The converging question.
- No finite set of gears blocks every level. A gear of level k has q >= 2 * 3^(k+1) - 1 (K67 `row_size`, q odd).
  Moreover the class 3n = 1 mod q pins 6n at 2 (K62 `tc_iter_minus_two`): the gear divides no leg at any level.
- There is no algebraic factorization either. T^k(x) -+ 1 are the minimal polynomials of 2cos(2 pi / (2 * 3^(k+1))) and
  2cos(2 pi / 3^(k+1)), which are irreducible over Q.
- The object that would force a factor at every level is the level map of the base. It is lambda_n(q) = k when 6n sits
  on a level-k tooth of q. A factor at every level is a sequence of distinct gears q_k <= sqrt(T^k(6n) + 1) with
  lambda_n(q_k) = k, one new gear per level.
- A twin level is a level whose fiber lambda_n^(-1)(k) is, on each leg, the leg itself.
- In range, the fibers below the root are nonempty at every level 2..5 for all 55 bases.
- No law in K50-K74 forces an empty fiber.

Prior art:
- Lucas sequences and primitive divisors (Carmichael 1913; Bilu-Hanrot-Voutier 2001): every prime factor of a leg is a
  primitive divisor of the Lucas sequence of u at index 3^(k+1) or 2 * 3^(k+1).
- Gauss's count of elements of given order in a cyclic group.

## 5. Laws

Kernel file `proofs/LineSK74Legs.lean`, importing LineSK73Tower: 9 theorems.
- It was built alone on one thread. The second build had one linter warning, which was removed; the third build was
  clean.
- The audit is in `session113_axioms.txt`: 972 theorems in 77 files, 0 sorryAx.
  - Four of the new theorems rest on propext and Quot.sound, four on propext, Classical.choice and Quot.sound.
  - `lucV_step` rests on no axiom.

The laws:
- L74.1 `six_tower` PROVED. 6 divides T^k(6m).
- L74.2 `leg_common_three` PROVED. For j < k and s, s' in {1, -1}: r | T^j(X) + s and r | T^k(X) + s' give r | 3.
- L74.3 `legs_disjoint`, `leg_unit` PROVED. A common divisor of T^j(6m) + s and T^k(6m) + s' is a unit, unless
  (j, s) = (k, s').
- L74.4 `gear_one_leg` PROVED. A natural q >= 2 divides at most one of the legs T^k(6m) +- 1, k >= 0.
- L74.5 `lucV_step`, `lucV_grow`, `lucV_lt` PROVED. V_j(x) is strictly increasing in j for x >= 3.
- L74.6 `image_not_twin` PROVED. For m >= 1, a > 1 with a = +-1 mod 6, and s = +-1, V_(3^k a)(6m) + s is not prime.
- L74.7 Tooth count and nesting: 3^k teeth per leg at level k for q = +-1 mod 3^(k+1); T maps them three-to-one onto
  level k - 1. Written proof (section 4); MEASURED on 428 gears at levels 0..4 with 0 exceptions. Not in the kernel.
- L74.8 Side law: plus leg (6n + 2 | q) = 1; minus leg (6n + 2 | q) = -1 iff 4 does not divide q - eps. Written proof;
  MEASURED on 479 rows with 0 exceptions. The registered version with the legs swapped is FALSE AS STATED (269 rows).

## 6. Counterpoints and adjudications

- Side law (c): registered with the legs swapped, refuted on 269 of 479 rows, which are exactly the 2-part-2 rows.
  Corrected from the order law and measured with 0 exceptions (section 3).
- P3 held: no twin level at levels 2..5.
  - Counterpoint: five levels of 55 bases decide nothing about every base, and the open statement quantifies over all
    levels.
  - Adjudication: the statement stays OPEN. What the structure fixes is that each level is a fresh problem over fresh
    gears; nothing carries avoidance from one level to the next. Level k is a twin pair only if 6n misses
    3^k teeth per leg at every admissible gear up to (6n)^(3^k / 2).
- "No finite covering" can be read as support for the open statement.
  - Counterpoint: it removes only the finite obstruction. A factor at every level comes from an infinite sequence of
    gears, which no law here excludes.
  - Adjudication: OPEN.

## 7. Where the line stands

The legs T^k(6n) -+ 1 of one base are pairwise coprime over all levels and both legs. Each gear serves at most one leg
of the tower, at the level fixed by the 3-part of ord(u) and the leg fixed by its 2-part. The level-k gears are the
primes q = +-1 mod 3^(k+1) on the half (AB | q) = eps, with 3^k teeth per leg nested three-to-one under T.
The Lucas images off the tower are never twin.

The open statement "some tower point of every base is a twin base" reads, in teeth: there is a level whose fiber
of the level map is empty below the root on both legs.
- Measured: 4 of 55 bases at level 1, none at levels 2..5.
- No law forces it, and no finite covering blocks it.

Open items.
- OPEN: for every twin base n, some level k has no gear q <= sqrt(T^k(6n) + 1) with lambda_n(q) = k on either leg.
  Next test, fixed at registration: the owner's alignment.
  - The gears pinned at -+2 for the base are q | AB and the gears of the lower legs (K62 `tc_iter_plus_two`,
    `tc_iter_minus_two`).
  - Read whether the mirror walk of a leg of level 0 (K56 `mirror_walk`, K64 `mirror_align`) carries a pinned gear onto
    a tooth of the next level, or off all teeth. This is the alignment of left and right walks as a law on the level
    map rather than a count.
- OPEN: the successor of a base whose tower holds no twin level comes from another class (K72 `forward_classes`).
  Next test: on the 103 non-self edges of S111, read the level map of the base at the successor's gears.