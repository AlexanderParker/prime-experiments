# Session 118, line S: the private mirror-slot primes across the forest of all bases

Parent: session 117 (the private targets against the base's own tower, K78), itself a child of session 116 (the split,
K77). The brief from primes-ce called this round "session 117" and asked for K78 importing K77. Those two slots were
taken by session 117, which ran on the owner's direct "Go" after the S116 report. This round is therefore session 118,
with kernel file K79 importing K78. Routing: primes-e8 is not listed, so the report goes to the sender of the brief.

What session 117 already settled, and this round uses:
- S116's private set is 544 pairs, not 648 (104 were rows of the same level).
- Of the 544, the base's own tower reaches 1 and never reaches 543. Their ord(u) carries a prime >= 5 or the factor 4.
- K78 `target_leg_L/R`, `target_gate_L/R`.

## 1. Pre-registration (written before any computation)

Coordinates. A gear d (prime >= 5). A base m has tower root u_m with u_m + 1/u_m = 6m mod d. ord_d(u_m) is its order
in the group G_d: F_d* when (36m^2 - 4 | d) = 1, the norm-one torus of F_{d^2} when it is -1. |G_d| = d - 1 or d + 1.
s = v3(d^2 - 1), the 3-depth of d. tau(m) = 36m^3 - 3m is the tower map, T(6m) = 6 tau(m).

Theory.
(1) Where d is a row: the set S_d. d is a row of base m at level j iff d | T^j(6m) -+ 1. This depends only on m mod d
    (`row_class`). By the order law (K58), it holds iff ord(u_m) = 3^(j+1) (plus leg) or 2 * 3^(j+1) (minus leg).
    S_d is the backward tree of the residues {m : 6m = 1 or -1 mod d} under tau:
    - level j has 3^j residues on each leg for 0 <= j <= s - 1, and none for j >= s (K59 gate);
    - tau maps level j onto level j - 1, three to one.
    |S_d| = 3^s - 1 residues out of d.
(2) The ties.
    - Tower map. The tower points m_i = tau^i(n) have T^j(6 m_i) = T^(i+j)(6n) (`tower_point_row`). A prime the tower
      of n never reaches is a row of no tower point of n (`private_tower`). The tie fails, by construction.
    - Transfer C_a. T^j(lucV(6n, a)) = lucV(6n, 3^j a) (`transfer_level`). For odd a, lucV(6n, a) = 6 C_a(n) is a base
      (`six_odd`), and d is a row of every base m = C_a(n) mod d at level j iff ord(u_n^a) is 3^(j+1) or 2 * 3^(j+1)
      (`transfer_row`). Let ord(u_n) = 2^e 3^b r with r prime to 6. Then d is a row of some transfer of n iff b >= 1
      (a = r * 2^max(e-1,0)), and of an odd, integer transfer iff b >= 1 and e <= 1. The tie holds there, at level b - 1.
    - Successor edge n -> n'. K68 `edge_sync` synchronizes the towers of n and n' modulo the edge row q = 6n' +- 1 only.
      The edge fixes n' mod q and says nothing about n' mod d. The tie fails; the measured rate equals the baseline
      |S_d| / d.
    - Self class n' = n mod 2AB (K72). It fixes n' mod 2AB; d does not divide AB (private excludes the pins). The tie
      fails in the same way.
(3) The converging question. Whether d is a private target of a row of n is not a function of n mod d. Fix n mod d;
    then every leg of n is fixed mod d. Its signed value L* = prod q_i* mod d is fixed, but whether some factor has
    q_i* = 2 mod d is a property of how L* splits into row primes. Every forest map acts on base residues (mod d, mod
    q, mod 2AB) and so sees L* mod d, never its split. The object that keeps d private across the whole forest is the
    split of a fixed residue into the residues of the row primes: the multiset {q_i* mod d}.

What the kernel already decides (read first).
- Periodicity mod d and the tower shift follow from K62 `tc_iter_dvd_sub` and `Function.iterate_add`. They are not
  stated as forest laws.
- The order law and its gate: K58 `order_law_N`, `level_row_classify`; K59 `gate_depth`. These give the depth bound
  j <= s - 1.
- Transfers: K60 `lucV_comp`, `level_transfer` (leg divisibility across transfers, a = +-1 mod 6), `tree_orbit`.
- The successor sync: K68 `edge_sync`, `orbit_sync`. The self class: K72 `self_class`.
- Not stated: `row_class`, `tower_point_row`, `private_tower`, `transfer_level`, `transfer_row`, `six_odd`.

Predictions.
- P1 kernel: the six theorems above.
- P2 S_d (every distinct private d < 1500, brute force over m mod d):
  - level j has 3^j residues per leg for j <= s - 1 and 0 beyond;
  - tau maps level j onto level j - 1, three to one;
  - 0 exceptions.
- P3 ties on the 543 never-reached private pairs:
  - tower points tau^i(n), i = 1..3: 0 rows (theorem);
  - successors (every edge of n at levels 1..3 in range, plus 30 -> 367335) and self-class twin bases m <= 200000:
    the observed count of d-rows is within a factor 2 of the baseline sum of |S_d| / d;
  - transfer: b = v3(ord) >= 1 in 25% to 50% of pairs.
- P4 residue test (twin bases n <= 3000, level 1, all primes 5 <= d <= 97): "d divides the mirror slot of some
  level-1 row of n" takes both values inside one class n mod d, for every such d.
- P5 measurement: level 4 of the 10 bases without an edge (FLINT factor_smooth(64), caps printed). At least 2 of the
  10 gain an edge.

Refutation.
- P2: one exception refutes the tree reading.
- P3: a successor or self-class rate more than twice the baseline would be a tie; that tie becomes the next child.
- P4: a d whose flag is constant on every class would make the private target a residue property for that d; that
  becomes the next child.

Next child, fixed in advance. If P4 holds: the split of a fixed residue as an object. For a leg L with L* fixed mod d,
which row primes carry the factor 2 mod d? Read it through the cplus product (K77): 2 = (1 - 6x)(1 - 6t) / (1 - 6t)
mod d. The condition is a cofactor condition t = t_0 mod d, with t_0 fixed by L* mod d. The object is the set of
cofactor columns of n's legs mod d.

Scorecard.

| Item | Prediction | Result | Verdict |
|---|---|---|---|
| P1 | six kernel laws | 6 theorems (K79) | holds |
| P2 | S_d tree, 0 exceptions | 107 gears, 0 exceptions | holds |
| P3 | tower 0; successor and self class within factor 2 of baseline; transfer 25%-50% | tower 0 of 1629; successor 13 vs 44.75, self class 78 vs 317.64; transfer 31.12% | tower and transfer hold; baseline part FALSE AS STATED (section 6) |
| P4 | mixed class for every d in 5..97 | mixed class for all 23 gears | holds |
| P5 | at least 2 of 10 bases gain a level-4 edge | 4 bases: 70, 87, 110, 138 | holds |

## 2. Setup

- Kernel file `proofs/LineSK79Forest.lean` (imports LineSK78Private).
- `session118.py` (output `session118_out.txt`):
  - the private set is rebuilt as S116's set minus the same-level rows: 544 pairs; 1 is reached by n's own tower and
    543 never are;
  - P2: S_d by brute force over every residue m mod d, for the 107 distinct private gears d < 1500, walking 30 levels
    of the T-orbit;
  - P3: ord(u) by complete factorization of d -+ 1. Inputs:
    - 75 successor edges at 45 bases (levels 1, 2 complete in range, the 10 level-3 edges, 30 -> 367335);
    - twin bases m <= 200000 for the self class;
  - P4: 314 twin bases n <= 3000 at level 1, legs factored completely.
- `session118b.py` (output `session118b_out.txt`): level 4 of the 10 bases, FLINT factor_smooth(64), caps printed.

## 3. Results

S_d (P2). For each of the 107 gears, level j holds 3^j residues on each leg for 0 <= j <= s - 1 and none beyond, so
|S_d| = 3^s - 1. tau maps level j onto level j - 1 three to one. 0 exceptions. The full table is in
`session118_out.txt`. Excerpt:

| d | s | residues per level (plus / minus) | |S_d| |
|---|---|---|---|
| 5, 7, 11, 13, ... (s = 1) | 1 | 1/1 | 2 |
| 17, 19, 37, 71, 73, ... | 2 | 1/1 3/3 | 8 |
| 53, 107, 109, 269, ... | 3 | 1/1 3/3 9/9 | 26 |
| 487 | 5 | 1/1 3/3 9/9 27/27 81/81 | 242 |

Ties (P3), on the 543 never-reached private pairs:

| map | checks | d a row | registered baseline | twin baseline |
|---|---|---|---|---|
| tower points tau^i(n), i = 1..3 | 1629 | 0 | (theorem: 0) | |
| successors n' | 716 | 13 | 44.75 | 14.91 |
| self class m = n mod 2AB, m <= 200000 | 4405 | 78 | 317.64 | 82.50 |

- Registered baseline: sum of |S_d| / d.
- Twin baseline: sum of (3^s - 3) / (d - 2). A twin base m never has 6m = +-1 mod d for a gear d < 6m - 1, so it
  avoids the two level-0 classes.

The 13 successor hits, as (base n, row level k, row prime, d, successor n', edge level):

(18, 1, 1297, 37, 12042, 3), (18, 2, 10361304184247, 19, 675, 3), (23, 2, 102682635161851, 487, 270, 2),
(33, 2, 244781, 17, 29336496705, 2), (58, 2, 115684890354534055067, 37, 693, 1),
(77, 2, 33067883507854119913, 53, 10488, 1), (95, 2, 84131, 17, 151785, 2), (107, 2, 7522847, 107, 7047, 2),
(248, 2, 26046907331689, 17, 8253207, 2), (248, 2, 701, 19, 28350, 2), (248, 2, 701, 37, 747, 1),
(278, 2, 321295864627, 53, 1755, 2), (287, 1, 1367, 37, 909342, 2).

Each hit has d in {17, 19, 37, 53, 107, 487}, the gears of largest |S_d| / d.

Transfers:
- v3(ord u_n) >= 1 in 169 of 543 pairs (31.12%). Then d is a row of the transfer residue C_a(n) mod d.
- v3 >= 2 (a row at level >= 1) in 29 pairs.
- An odd, integer transfer is available (4 does not divide ord) in 99 pairs.
- `transfer_row` and `six_odd` checked: 0 exceptions.

Residue test (P4). For every prime 5 <= d <= 97, some class n mod d holds twin bases with d a target of a level-1 row
and twin bases without. Full table:

| d | classes occupied | mixed | always | never |
|---|---|---|---|---|
| 5 | 4 | 3 | 0 | 1 |
| 7 | 6 | 5 | 0 | 1 |
| 11 | 10 | 9 | 0 | 1 |
| 13 | 12 | 11 | 1 | 0 |
| 17 | 16 | 15 | 0 | 1 |
| 19 | 18 | 17 | 0 | 1 |
| 23 | 21 | 20 | 0 | 1 |
| 29 | 28 | 17 | 1 | 10 |
| 31 | 30 | 18 | 0 | 12 |
| 37 | 35 | 20 | 0 | 15 |
| 41 | 40 | 20 | 0 | 20 |
| 43 | 42 | 18 | 0 | 24 |
| 47 | 45 | 19 | 0 | 26 |
| 53 | 51 | 10 | 0 | 41 |
| 59 | 58 | 16 | 0 | 42 |
| 61 | 60 | 12 | 1 | 47 |
| 67 | 65 | 21 | 0 | 44 |
| 71 | 70 | 23 | 0 | 47 |
| 73 | 72 | 30 | 1 | 41 |
| 79 | 77 | 11 | 0 | 66 |
| 83 | 81 | 9 | 0 | 72 |
| 89 | 86 | 8 | 1 | 77 |
| 97 | 93 | 9 | 0 | 84 |

The "never" column grows with d because each class holds 314 / d bases. The mixed classes are the finding: for all
23 gears the target property is not a function of n mod d.

Level 4 of the 10 bases (P5). Full table; "mirror prime" marks a row whose mirror slot is prime:

| base | leg | digits | rows found | cap |
|---|---|---|---|---|
| 38 | + | 191 | 7414903, 844082623207 | 173-digit composite |
| 38 | - | 191 | 58321, 1730913344487884017 | 168-digit composite |
| 70 | + | 213 | 137537, 33474507135229, 94090542430789 | 180-digit composite |
| 70 | - | 213 | 487, 251261 (mirror prime) | 205-digit composite |
| 87 | + | 221 | none | 221-digit composite |
| 87 | - | 221 | 971, 9721 (mirror prime), 88817471 | 206-digit composite |
| 110 | + | 229 | 17011, 2345921 (mirror prime) | 218-digit composite |
| 110 | - | 229 | 22212629, 112387178269, a 21-digit prime | 190-digit composite |
| 137 | + | 237 | 1948861, a 230-digit prime | complete |
| 137 | - | 237 | 466073 | 231-digit composite |
| 138 | + | 237 | 7830917 (mirror prime), 69268537630208827 | 213-digit composite |
| 138 | - | 237 | 522449, 15201113833, 63187803088183, a 207-digit prime | complete |
| 170 | + | 244 | 741835106487502217 | 226-digit composite |
| 170 | - | 244 | 487, 1459, 4373, 5918509, 350743899761, 83357541016108068043, a 196-digit prime | complete |
| 172 | + | 245 | 309583, a 239-digit prime | complete |
| 172 | - | 245 | 2917, 181277, 4693303, 1019970354830689 | 214-digit composite |
| 213 | + | 252 | 1459 | 249-digit composite |
| 213 | - | 252 | none | 252-digit composite |
| 247 | + | 257 | the leg is a 257-digit prime | complete |
| 247 | - | 257 | 971, 13078403857, a 244-digit prime | complete |

The four new edges, each with 81 | n' as `edge_three` requires:

| edge | row | mirror slot | n' / 81 |
|---|---|---|---|
| 70 -> 41877 | 251261 | 251263 | 517 |
| 87 -> 1620 | 9721 | 9719 | 20 |
| 110 -> 390987 | 2345921 | 2345923 | 4827 |
| 138 -> 1305153 | 7830917 | 7830919 | 16113 |

- No edge has been found through level 4 for 38, 137, 170, 172, 213, 247.
- 247's level 4 is complete; 137's, 170's and 172's level 4 each have one leg complete.
- The remaining legs are capped as in the table.

## 4. Mechanism

Where a gear is a row. Whether d is a row of base m is a property of the residue m mod d (`row_class`). On the tower
root, level j of m reaches -1 or 1 exactly when u_m^(3^j) is a primitive cube or sixth root of unity. So S_d is the
set of residues whose root has order 3^(j+1) or 2 * 3^(j+1). Read as a tree, it is the backward tree of the two
level-0 classes (6m = +-1) under tau(m) = 36m^3 - 3m: three preimages per node, down to depth s - 1, where
3^s || d^2 - 1. Below that depth there are no preimages (K59 gate). |S_d| = 3^s - 1.

The ties.
- Tower map. tau^i(n) carries the residue n into its own tower: T^j(6 tau^i(n)) = T^(i+j)(6n)
  (`tower_point_row`). A gear outside n's reach is outside the reach of every tower point (`private_tower`). This tie
  fails by construction, and the theorem names the mechanism: the tower map preserves ord(u) up to the power of 3.
- Transfer C_a. It replaces u_n by u_n^a (`transfer_level`). Dividing a out of ord(u_n) removes the prime factors
  >= 5, so d lands in S_d at level v3(ord) - 1. This happens iff v3(ord u_n) >= 1, which holds in 31.12% of the
  private pairs. For odd a, the transfer is an integer base (`six_odd`); otherwise only its residue class mod d
  carries the row (`transfer_row`). This is the one forest map that moves n's residue into S_d. It does so by
  changing the base, so it says nothing about n's own legs.
- Successor edge. K68 `edge_sync` ties the tower of n' to that of n modulo the edge row q. Modulo d it ties
  nothing. Measured: 13 hits against a twin baseline of 14.91.
- Self class. n' = n mod 2AB ties n' to n modulo 2AB, which is prime to d. Measured: 78 hits against a twin
  baseline of 82.50.

The converging question. Every forest map acts on a base residue (mod d, mod q, mod 2AB). Fix n mod d. Then every leg
of n is fixed mod d, and so is its signed value L* = prod q_i* mod d. But d is a target of a row exactly when one
factor has q_i* = 2 mod d. That is a property of how the fixed residue L* splits into the residues of the row primes.
P4 shows it is not a function of n mod d, for every gear 5..97.

Through the cplus product (K77): q* = 2 mod d iff the cofactor satisfies 1 - 6t = L*/2 mod d. That is a condition
t = t_0 on one cofactor column, with t_0 fixed by n mod d.

So the object that keeps a private gear private across the whole forest is the split of a fixed residue: the
multiset {q_i* mod d} of the row primes of a leg. Equivalently, the set {t mod d} of its cofactor columns. No forest
map reaches it, because every forest map is a map on bases, and a base fixes only the product.

Prior art: the rank of apparition of a Lucas sequence (the S_d structure). The independence of the prime factors of
a number from its residue is the multiplicative structure of the integers; no further line.

## 5. Laws

Kernel file `proofs/LineSK79Forest.lean`, importing LineSK78Private: 6 theorems.
- It was built alone on one thread; the first build was clean. Olean written.
- Audit `session118_axioms.txt`: 1009 printed lines, 1004 blocks, 0 errors, 0 sorryAx.
- Axioms of the new theorems:
  - `row_class`, `tower_point_row`, `private_tower`, `six_odd`: propext only, or propext and Quot.sound;
  - `transfer_level`, `transfer_row`: propext, Classical.choice and Quot.sound.

The laws:
- L79.1 `row_class` PROVED. d | m - m' gives d | T^j(6m) - s iff d | T^j(6m') - s.
- L79.2 `tower_point_row`, `private_tower` PROVED. T^j(T^k X) = T^(k+j) X for divisibility, and a gear never
  reached by the tower of X is reached by no tower point.
- L79.3 `transfer_level`, `transfer_row`, `six_odd` PROVED. T^j(lucV x a) = lucV x (3^j a). A base congruent to
  lucV x a mod d has its rows at lucV x (3^j a). lucV (6n) (2i + 1) is a multiple of 6.
- L79.4 S_d structure. Level j of S_d has 3^j residues per leg for 0 <= j <= s - 1 and none beyond, so
  |S_d| = 3^s - 1, and tau is three-to-one between levels. This is the K58 order law with the K59 gate (prior art:
  rank of apparition). MEASURED: 107 gears, 0 exceptions.
- L79.5 Successor and self-class ties are blind modulo d. MEASURED at the twin baseline: 13 vs 14.91, 78 vs 82.50.
- L79.6 The target property is not a function of n mod d. MEASURED: a mixed class exists for all 23 gears 5..97.

## 6. Counterpoints and adjudications

- P3, baseline part, FALSE AS STATED ("within a factor 2 of the baseline sum of |S_d| / d"): successors 13 vs 44.75
  (0.29), self class 78 vs 317.64 (0.25).
  - Counterpoint: the registered baseline counts the two level-0 classes 6m = +-1 mod d. A twin base m never falls
    in them for a gear d below 6m - 1, because 6m -+ 1 are prime.
  - Adjudication: the prediction is refuted as stated. The twin baseline (3^s - 3)/(d - 2) gives 14.91 and 82.50,
    against 13 and 78 observed. So there is no tie: the theory holds, and the registered baseline was the wrong
    object.
- The brief's question "is a private prime of n a row of n's tower points?" The answer is no, by `private_tower`,
  for all 543 never-reached pairs.
  - Counterpoint: the one later-reached pair (base 220, d = 53) is a row of n's tower at level 2, and so of the tower
    point tau(n) at level 1.
  - Adjudication: consistent. That pair has ord(u) = 2 * 3^3, so it is not private on the tower (S117 L78.5).
- The transfer tie holds for 31.12%.
  - Counterpoint: it is a forest tie that reaches private gears.
  - Adjudication: it reaches them by moving to another base. n's own legs are unchanged, so it neither excludes nor
    forces a target of n's rows.

## 7. Where the line stands

- OPEN: every twin base has a row of some level k >= 1, above R, whose mirror slot is prime.
- In range, through level 4: 49 of 55 bases have an edge. No edge has been found for 38, 137, 170, 172, 213, 247,
  with the level-4 caps listed in section 3.
- Across the forest, every map in K50-K79 acts on base residues. A private gear is fixed by the split of a fixed
  residue, {q_i* mod d}, or equivalently by the cofactor columns {t mod d}. No base map sees that split.

Next test (fixed at registration): the cofactor columns of n's legs mod d as an object.
- For a leg with L* fixed mod d, d is a target of some row iff some cofactor column satisfies t = t_0 mod d, with
  1 - 6 t_0 = L*/2.
- Read the cofactor columns through the tree walks: K66 `leg_step_iff` (every divisor of a leg is a one-step target
  of the leg column), and the K77 exchange law.
- The question: does the tree structure of a leg's divisors fix which residues mod d its cofactor columns can take,
  beyond the product? The baseline is that it does not.

Second: the 6 bases without an edge through level 4, at the capped legs.