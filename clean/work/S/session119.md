# Session 119, line S: the split of a leg mod d through the divisor tree

Parent: session 118 (the private gears across the forest, K79). Spawned by its blocking object: the split of a fixed
residue, {q_i* mod d}, of one leg. The brief came from primes-ce; primes-e8 is not listed, so the report goes to the
sender.

## 1. Pre-registration (written before any computation)

Coordinates.
- A leg with column c (minus leg c = m, plus leg c = -m, Y = 6m) and signed value L* = 1 - 6c.
- Its rows are columns x with signed values q* = 1 - 6x, prime, and cofactor columns t: cplus x t = c.
- d is a gear prime to 6.

Theory.
(1) What the tree fixes. The one-step targets of the leg column are exactly the columns of its divisors
    (K67 `leg_step_iff`). The tree from the leg column is its divisor lattice (K66 `div_step`, `creach`). As an
    integer object it fixes the factorization completely. The relations the construction states among the rows are:
    - one leg: the cplus product, prod q_i* = L* (K55 `cplus_spec`, K77 `row_exchange`, `cofactor_unique`);
    - two legs of a level: L*(minus) + L*(plus) = 2 (K77 `cross_sum`);
    - levels: the next legs are polynomials in a leg (K76 `next_leg_L/R`);
    - per row: q* = 1 mod 2 * 3^(k+1) (K75 `row_column_y`, `mirror_slot_class`), and the quadratic character of
      X^2 - 4 = 4AB at q fixed by q mod 3 (K61 `gate_character`).
    Each relation is either a relation among the products L* or a congruence on one row at a modulus built from 2, 3 and
    the base (2 * 3^(k+1), and the characters at 4AB).
(2) Where the information is lost. Reduced mod d, the step relation becomes total: every column x steps to every column
    z with 1 - 6z prime to d (`mod_step_total`). So every leg column has every unit column as a "row mod d"
    (`split_mod_free`). In particular, for every leg there is a split mod d with a factor 2, i.e. a row column whose
    mirror slot is divisible by d (`target_split_mod`). The exact relation (K66 `step_iff_dvd`: (1 - 6z) | 1 + 6x) is
    divisibility in the integers. Its reduction mod d is the congruence cplus k z = -x mod d, which is solvable for
    every unit z. That reduction is the step at which the split is lost.
    The per-row congruences sit at moduli prime to d, and by CRT they leave q* mod d free (`crt_free`).
(3) The converging question. A relation that forces every factor of some row's mirror slot to avoid d, for all d below
    its square root, would have to exclude residue 2 from a split of a leg mod d. By `target_split_mod` no relation
    that factors through the residues of the leg values can do that. Such a relation has to use the integer
    divisibility itself, the exact step `step_iff_dvd`, at sizes beyond any one modulus. The blocking object is the
    integer factorization of the leg as distinct from its residues: the exact divisor lattice, which no congruence
    determines.

What the kernel already decides (read first).
- The exact tree: K66 `step_iff_dvd`, `div_step`, `creach`; K67 `leg_step_iff`.
- The relations among products: K55, K76, K77, as listed.
- The per-row congruences: K75 `row_column_y`, K61 `gate_character`.
- The target as a cofactor condition: K62 `hand_value`, K76 `hand_pin`.
- Not stated: the mod-d step (`mod_step_total`), the free split (`split_mod_free`, `target_split_mod`), and CRT
  freedom (`crt_free`).

Predictions.
- P1 kernel: `mod_step_total`, `split_mod_free`, `target_split_mod`, `crt_free`.
- P2 data (rows of levels 1, 2 of the 55 twin bases n <= 300, complete factoring):
  - q* = 1 mod 2 * 3^(k+1) for every row, 0 exceptions;
  - for every prime 5 <= d <= 97, the residues of q* mod d among rows with d not dividing q cover all d - 1 units,
    with at most 2 gears missing a residue.
- P3 data: for d = 5, 7, 11, 13 and legs with at least 3 rows prime to d, the rate of q* = 2 mod d among rows, split
  by the class of L* mod d, is within a factor 2 of 1/(d - 1) in every class with at least 30 rows.
- P4 measurement: the 7 capped level-4 legs of 38, 137, 170, 172, 213, 247, run through FLINT's ECM at increasing
  factor sizes (factor_smooth 80, 96, 112, 128 bits). Prediction: at least one new factor; caps printed.

Refutation.
- P2: an exception in the class law refutes the script. More than 2 gears missing a residue would show a constraint
  on q* mod d beyond the class law; it becomes the next child.
- P3: a class of L* mod d far from the rate would be a dependence of the split on the product beyond the product
  itself; it becomes the next child.

Addendum to the registration (written after P2 and P3 were computed, before P3b and P5 were computed). The P3 rates were
high for d = 5 and d = 11. The rows that carry the excess are small rows that recur across bases: 53 (q* = -53, mirror
slot 55 = 5 * 11) and 37 (mirror slot -35 = -5 * 7). This points to a law. A row q of n is fixed by n mod q (K79
`row_class`), so the split mod d is fixed by the residues of n modulo the row primes themselves, not modulo d. For an
edge (a row with a prime mirror slot), this means an edge n -> n' is a residue condition on n mod q, where q is the
twin member (`edge_of_residue`), carried by the whole class (`edge_class`).
- P3b: the P3 table restricted to rows q > 1000. Prediction: every class with at least 30 rows is within a factor 2
  of 1/(d - 1). The 12 most frequent rows are printed with their mirror slots.
- P5: edges read by residue. For every twin base n' <= 10^7 with 3 | n', every q in {6n' - 1, 6n' + 1} and every
  level 1 <= k <= v3(n'), test 6n mod q under T. This finds every edge n -> n' with n' <= 10^7, at every level, for
  the 55 bases n <= 300.
  - Prediction: on levels 1 and 2 it reproduces exactly the edges found by complete factoring with n' <= 10^7
    (0 exceptions).
  - Prediction: at least 3 of the 6 bases without an edge through level 4 (38, 137, 170, 172, 213, 247) gain an edge
    with n' <= 10^7, at some level >= 5.
  - Refutation: one mismatch on levels 1, 2 refutes the script or the law.
Next child, fixed in advance. If P2 and P3 hold: the exact divisor lattice of the legs as the object. The only
relation of the construction that is not a congruence is `step_iff_dvd`, exact divisibility. The next test asks
whether the tower supplies exact divisibilities between legs of different levels (gcd structure, K74
`legs_disjoint`: distinct legs of one base share no gear), and whether the disjointness of the legs is the one
integer-level law that acts on factorizations.

Scorecard.

| Item | Prediction | Result | Verdict |
|---|---|---|---|
| P1 | four kernel laws | 4 registered, plus edge_of_residue, edge_class (addendum) and power_level_field, power_level (section 4): 8 theorems (K80) | holds |
| P2 | class law 0 exceptions; unit residues covered (at most 2 gears short) | class law 0 of 522; 3 gears short (71, 83, 97) | class law holds; coverage FALSE AS STATED (section 6) |
| P3 | target rate within factor 2 of 1/(d-1) per L* class | d = 11, L* = 10: 2.13x; d = 13, L* = 6: 0.31x | FALSE AS STATED (section 6) |
| P3b | rows q > 1000: within factor 2 per class | every class with >= 30 rows within factor 2 | holds |
| P4 | at least one new factor at level 4 | 3 new primes at the 80-bit stage, two of them edges (170, 172) | holds |
| P5 | residue edges = factoring edges on levels 1, 2; at least 3 of the 6 bases gain an edge with n' <= 10^7 | 53 = 53, 0 mismatches; 4 of 6 (38, 137, 213, 247) | holds |

## 2. Setup

- Kernel file `proofs/LineSK80Split.lean` (imports LineSK79Forest): 8 theorems.
- `session119.py` (output `session119_out.txt`): P2, P3 on the 522 rows of levels 1, 2 of the 55 twin bases n <= 300,
  complete factoring.
- `session119c.py` (output `session119c_out.txt`):
  - P3b: the P3 table restricted to rows q > 1000, plus the 12 most frequent rows;
  - P5: edges read by residue for every twin base n' <= 10^7 with 3 | n' (93304 of them).
- `session119d.py` (output `session119d_out.txt`): the power law, Lucas test against the T-iteration on 10,262,510
  (base, member) pairs; edges by the 3-free part c of n'.
- `session119b.py` (output `session119b_out.txt`): the 7 capped level-4 legs, FLINT factor_smooth at 64, 80, 96,
  112, 128 bits by stages. Stopped about 8 minutes into the 96-bit stage, once all 6 bases had an edge; the caps are those after the 80-bit stage.
- `session119e.py` (output `session119e_out.txt`): independent check of the six closing edges.

## 3. Results

The class law and the residues (P2).
- q* = 1 mod 2 * 3^(k+1): 0 exceptions on 522 rows.
- Unit residues of q* mod d: covered for every prime d <= 97 except 71 (missing 12), 83 (missing 57) and 97 (missing
  10, 24). None of the missing residues is 2.
- The 522 rows are 373 distinct primes.

Target rate by L* class (P3). Full tables in `session119_out.txt` (all rows) and `session119c_out.txt` (rows
q > 1000). With all rows:
- d = 11, L* = 10 has rate 0.2128 (2.13 times 1/10);
- d = 13, L* = 6 has rate 0.0256 (0.31 times 1/12).
With rows q > 1000 (P3b), every class with at least 30 rows is within a factor 2:
- d = 5: 0.2381, 0.3134, 0.2542;
- d = 7: 0.1400, 0.2143, 0.3000, 0.1220;
- d = 11: 0.1724;
- d = 13: 0.0909.

The most frequent rows and their mirror slots:

| q* | legs | mirror slot 2 - q* |
|---|---|---|
| -53 | 27 | 55 = 5 * 11 |
| -17 | 19 | 19 |
| 19 | 18 | -17 |
| 109 | 11 | -107 |
| 37 | 11 | -35 = -5 * 7 |
| -107 | 10 | 109 |
| 163 | 9 | -161 = -7 * 23 |
| -71 | 6 | 73 |
| 541 | 6 | -539 = -7^2 * 11 |
| -89 | 5 | 91 = 7 * 13 |
| 73 | 5 | -71 |
| 271 | 5 | -269 |

Edges read by residue (P5).
- On levels 1 and 2, with n' <= 10^7: 53 edges by complete factoring, 53 by residue, 0 mismatches.
- Every residue edge has 3^k | n' (`edge_three`).
- Per base (count of edges with n' <= 10^7, by level, and the first edge): full table in `session119c_out.txt`.
  - Deep levels occur: level 14 for 18 bases, through n' = 9565938 = 2 * 3^14.
  - Bases 103, 170, 172 have no edge with n' <= 10^7; 103's level-3 edge has n' = 134606502.

The power law, checked: 10,262,510 (base, member) pairs; the Lucas test (u^(2 * 3^(j+1)) = 1 and u^6 != 1) agrees with
the T-iteration in every pair, 0 exceptions. Edges by the 3-free part c of n' (n' <= 10^7):

| c | edges |
|---|---|
| 1 | 1 |
| 2 | 26 |
| 4 | 10 |
| 5 | 5 |
| 10 | 3 |
| 11 | 2 |
| 14 | 7 |
| 16 | 5 |
| 20 | 3 |
| 22 | 2 |
| 25 | 4 |
| 29 | 3 |
| 31 | 2 |
| 32 | 5 |
| 35 | 2 |
| 37 | 3 |
| > 40 | 88 |

The twin bases n' carrying the most edges:

| n' | c | v3 | bases below n' covered |
|---|---|---|---|
| 9565938 | 2 | 14 | 21 / 55 |
| 78732 | 4 | 9 | 8 / 55 |
| 432 | 16 | 3 | 5 / 55 |
| 23328 | 32 | 6 | 5 / 55 |
| 135 | 5 | 3 | 4 / 29 |
| 675 | 25 | 3 | 4 / 55 |
| 30618 | 14 | 7 | 4 / 55 |
| 18 | 2 | 2 | 3 / 8 |
| 270 | 10 | 3 | 3 / 50 |
| 333 | 37 | 2 | 3 / 55 |
| 378 | 14 | 3 | 3 / 55 |
| 1620 | 20 | 4 | 3 / 55 |

Level 4, the capped legs (P4), stages finished:

| base | leg | 64 bits | 80 bits | cap after 80 bits |
|---|---|---|---|---|
| 38 | + | 7414903, 844082623207 | no new factor | 173-digit composite |
| 38 | - | 58321, 1730913344487884017 | no new factor | 168-digit composite |
| 137 | - | 466073 | no new factor | 231-digit composite |
| 170 | + | 741835106487502217 | 1880922890151089117 (mirror prime, edge) | 208-digit composite |
| 172 | - | 2917, 181277, 4693303, 1019970354830689 | 231647140164379651791219928061 (mirror prime, edge) | 185-digit composite |
| 213 | + | 1459 | a 28-digit prime | 221-digit composite |
| 213 | - | none | no new factor | 252-digit composite |

The six closing edges, checked independently (`session119e_out.txt`):

| base | edge | level | row | how found |
|---|---|---|---|---|
| 38 | 78732 = 4 * 3^9 | 9 | 472393 | residue |
| 137 | 9565938 = 2 * 3^14 | 14 | 57395629 | residue |
| 213 | 78732 = 4 * 3^9 | 9 | 472391 | residue |
| 247 | 177390 = 730 * 3^5 | 5 | 1064339 | residue |
| 170 | 313487148358514853 | 4 | 1880922890151089117 | factoring |
| 172 | 38607856694063275298536654677 | 4 | 231647140164379651791219928061 | factoring |

- For 170, the twin pair is 1880922890151089117, 1880922890151089119.
- For 172, it is 231647140164379651791219928061, 231647140164379651791219928063.
- Each n' has 81 | n'.
- MEASURED: all 55 twin bases n <= 300 have an edge, 0 exceptions.

## 4. Mechanism

What the tree fixes, and where the split is lost mod d.
- The one-step targets of a leg column are exactly the columns of its divisors (K67 `leg_step_iff`). The tree fixes
  the factorization as an integer object.
- The relations the construction states among the rows are all relations among products or per-row congruences:
  - the cplus product of one leg (K55, K77);
  - the sum 2 of the two legs (K77 `cross_sum`);
  - the next legs as polynomials (K76 `next_leg`);
  - per row, q* = 1 mod 2 * 3^(k+1) (K75) and the character of 4AB at q (K61 `gate_character`).
- Reduced mod d the step relation is total (`mod_step_total`). Every leg column has, mod d, a split whose row has its
  mirror slot divisible by d (`target_split_mod`). The per-row congruences sit at moduli prime to d (`crt_free`).
- So no relation that factors through residues of the leg values, or through the per-row congruences, excludes a
  target. The split is lost exactly at the reduction of `step_iff_dvd` mod d.

Where the split is held. A row q of n is fixed by n mod q (K79 `row_class`). So the split of a leg mod d is
{q* mod d : q prime, n mod q in S_q at that level}. The information sits modulo the row primes themselves, not
modulo d. The P3 excess is this law seen in data:
- the row -53 recurs because 53 has s = 3, and n mod 53 falls in S_53 for 26 of 53 residues;
- its mirror slot is the fixed integer 55 = 5 * 11.

The first law acting on the factorization: the power law. Take a twin base n' = c * 3^j (3 does not divide c,
j >= 1) and a member q = 6n' -+ 1.
- The group G_q that holds the tower root u of X = 6n is F_q* for q = 6n' + 1, or the norm-one torus for q = 6n' - 1.
  Its order is 6n' = c * 2 * 3^(j+1), and it is cyclic.
- q is a row of n at a level 1..j iff u^(2 * 3^(j+1)) = 1 and u^6 != 1.
- That is: u is a c-th power in G_q (the index-c subgroup), other than a root of order dividing 6.
- An edge n -> n' is therefore a c-th power residue condition on u_n at q (`power_level`, `power_level_field` in the
  kernel for the F_q* member; checked for both members, 0 exceptions in 10,262,510 pairs).
- The index c is the 3-free part of n'. The tree S_q holds 3^(j+1) - 1 of the q residues: a fraction of about
  1/(2c).
  - n' = 2 * 3^14 (c = 2) carries edges from 21 of the 55 bases.
  - n' = 4 * 3^9 (c = 4) carries 8, including 38 and 213.

The small indices read as characters.
- c = 1: every u in G_q qualifies. The edge is the character condition (AB | q) = +1 for q = 6n' + 1, or -1 for
  q = 6n' - 1.
- c = 2, F_q* member: u is a square iff X + 2 = 2A and X - 2 = 2B are both squares mod q (u + 2 + 1/u = (s + 1/s)^2).
  These are the K72 half classes (`half_ls`, `class_read`, `self_class`). By reciprocity they are congruence classes
  of q modulo 8AB.
- c >= 3: c-th power residue conditions.

An edge propagates along residue classes (`edge_class`): n -> n' implies m -> n' for every m < n' with
m = n mod 36n'^2 - 1.

Prior art: rank of apparition and power residues in cyclic groups of order q -+ 1; the c = 2 case is quadratic
reciprocity.

## 5. Laws

Kernel file `proofs/LineSK80Split.lean`, importing LineSK79Forest: 8 theorems.
- It was built alone on one thread; clean. Olean written.
- Audit `session119_axioms.txt`: 1017 printed lines, 1012 blocks, 0 errors, 0 sorryAx. `edge_of_residue` and
  `edge_class` rest on propext and Quot.sound; the other 6 on the three.

The laws:
- L80.1 `mod_step_total` PROVED. If d and 1 - 6z are coprime, then there is k with d | cplus k z + x.
- L80.2 `split_mod_free` PROVED. If d and 1 - 6x are coprime, then there is t with d | cplus x t - c.
- L80.3 `target_split_mod` PROVED. If d is coprime to 6, then for every c there are x, t with d | 1 + 6x and
  d | cplus x t - c.
- L80.4 `crt_free` PROVED. If d and M are coprime, then every pair of residues is realized.
- L80.5 `edge_of_residue`, `edge_class` PROVED. An edge is a residue condition on n mod q, carried by the class mod
  36n'^2 - 1 below n'.
- L80.6 `power_level_field`, `power_level` PROVED. If u^(2 * 3^(j+1)) = 1, then T^j X is +-1 or +-2. At q prime with
  q - 1 = c * 2 * 3^(j+1): if the root is a c-th power in ZMod q, then q | (T^j X^2 - 4)(T^j X^2 - 1).
- L80.7 The power law, both directions and both members: q = 6n' -+ 1 is a row of n at a level 1..j iff
  u_n^(2 * 3^(j+1)) = 1 and u_n^6 != 1. MEASURED: 10,262,510 pairs, 0 exceptions. Written proof: G_q is cyclic of order
  c * 2 * 3^(j+1); the elements of order 3^a or 2 * 3^a are those of the index-c subgroup with order not dividing 6;
  K58 order law.
- L80.8 MEASURED: every twin base n <= 300 has an edge (55 of 55).

## 6. Counterpoints and adjudications

- P2 coverage FALSE AS STATED ("at most 2 gears missing a residue"): 3 gears (71, 83, 97), 4 residues.
  - Counterpoint: the 522 rows are 373 distinct primes. For 373 uniform draws, the expected number of missing unit
    residues summed over the gears 5..97 is about 6 (sum of (d - 1)(1 - 1/(d - 1))^373). None of the missing residues
    is 2.
  - Adjudication: refuted as registered; the registered bound ignored repeated rows. The data are consistent with q*
    mod d free under the class law.
- P3 FALSE AS STATED: d = 11, L* = 10 at 2.13x and d = 13, L* = 6 at 0.31x.
  - Counterpoint: the excess comes from recurring small rows (-53 with mirror 55; 37 with mirror -35). With rows
    q > 1000, every class with at least 30 rows is within a factor 2 (P3b).
  - Adjudication: refuted as registered. The dependence it shows is a law, not noise: a row is fixed by n mod q
    (`row_class`). That law led to `edge_of_residue` and the power law.
- The registration was extended after P2 and P3 were computed (P3b, P5); the power law (P6 in effect) was found after
  P5. Both are recorded as such; their checks ran after the statements were written.
- The brief's alternative "the tree fixes nothing beyond the product": this holds mod d (L80.1-L80.4). It fails
  modulo the row primes, where the tree is fixed by n's residues (L80.5-L80.7).

## 7. Where the line stands

- OPEN: every twin base has a row of some level k >= 1, above R, whose mirror slot is prime.
- Restated by L80.5-L80.7: every twin base n has a larger twin base n' = c * 3^j (j >= 1) at whose member q the
  tower root u_n is a c-th power in G_q, other than a root of order dividing 6. The c = 1, 2 cases are quadratic
  characters (K61, K72). c >= 3 are higher power residues.
- MEASURED: 55 of 55 bases n <= 300 have an edge, 4 of them found only by the residue reading (38, 137, 213, 247 at
  levels 9, 14, 9, 5).
- Blocking object: the supply of twin bases n' = c * 3^j above n together with the c-th power character of u_n at
  their members. The power law turns a row of n into a character of n at a twin prime. The existence of a twin prime
  with the right character, above n, is the statement.

Next test (fixed now). The characters of u_n at the twin members of small index c, as an object.
- For c = 2: the condition is two quadratic characters, (2A | q) and (2B | q), at q = 4 * 3^(j+1) + 1 (and the torus
  analogue at q - 2). By reciprocity these are classes of q mod 8AB.
- Ask whether the K72 forward classes force, for every n, a class of n' mod 8AB in which the c = 2 condition holds.
  Then the c = 2 edges reduce to the existence of twin pairs 4 * 3^(j+1) -+ 1 in a fixed class.
- Read the same for c = 4 (quartic characters) through the K69 `basin_pow` / K70 `power_image` laws.

Second: the level-4 caps listed in section 3, at the 96-bit stage and beyond.