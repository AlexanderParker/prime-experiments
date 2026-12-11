# Session 105, line S: walks through composite rows, one tree for the two legs

Parent: session 104 (the bridge across levels, K65). Spawned by its open statement and next test: every meet above R at
levels 1 and 2 went through a prime leg (K64 `leg_bridge_N(')`); the bridge of a whole leg is arithmetic and holds
whether the leg is prime or not, and the walk laws K55 to K65 are identities that need no primality. The brief asks to
allow composite intermediate rows, to say which laws need prime rows, to prove that the two legs' trees are one tree,
and to find the mechanism that forces a twin member above R into that tree at some level, or the exact object that
stops it.

Routing note: the brief came from the session primes-ce; primes-e8 is not listed among the live sessions, so the
report goes to the sender, as the peer instructed.

Open statement (from session 104). For every twin base n there is a level k at which the walk trees of N_k and N'_k
reach the same twin pair above R (R = 6n + 2).

## 1. Pre-registration (written before any computation)

Coordinates. Level value Y_k = T^k(6n) = 6 m_k, T(x) = x^3 - 3x. A row is a signed number 1 - 6x (x its column); the
left leg as a row is -N_k = 1 - 6 m_k (column m_k), the right leg is N'_k = 1 + 6 m_k (column -m_k). A step is
`cwalk [k] x z`: cplus k z = -x, that is (1 - 6k)(1 - 6z) = 1 + 6x = 2 - (1 - 6x). The mirror slot of a row ps is
2 - ps. A twin column is a column y with |1 - 6y| and |1 + 6y| both prime; the twin pair (6|y| - 1, 6|y| + 1) lies
above R iff |y| > n. The composite tree of a column x is the set of columns y with `cwalk w x y` for some word w (no
primality anywhere).

Theory (one tree). The left leg and the right leg are mirrors of each other: -N_k + N'_k = 2. With composite rows
allowed, the mirror slot of every row is itself a row (the step with k = 0: (1 - 0)(1 + 6x) = 1 + 6x), so every row
steps to its mirror, and the mirror steps back. The tree of a column is then closed under negation, and a step is
"mirror, then take a signed divisor": z is a step of x iff 1 - 6z divides 1 + 6x = 1 - 6(-x). So the composite tree
of x is the smallest set of columns containing x, closed under y -> -y and under passing to a signed divisor
(1 - 6y' | 1 - 6y). The two legs are one mirror pair; their trees are one tree at every level; meet and reach are the
same statement. A proper step (k not 0) divides by |1 - 6k| >= 5, so a step either mirrors (z = -x) or shrinks the
row by a factor of at least 5; the column size |x| never grows along a walk. The tree of a leg lives in the columns
|y| <= m_k, and the landings above R are its twin columns in n < |y| <= m_k.

What the kernel already decides (read first).
- K65 `step_of_dvd`: a signed divisor of the mirror slot gives a step (one direction of Y1). The converse is the
  definition of `cplus`, not stated.
- K64 `cwalk_swap`: a walk followed by the mirror step (word w ++ [0]); the mirror step as a step of its own, and the
  closure, are not stated.
- K64 `leg_arrow_N(')`, `leg_bridge_N(')`: each leg's steps are the signed divisors of the other leg; with k = 0 the
  other leg itself. The one-tree statement and meet = reach are not stated.
- K50 `arrow_down_five`: the factor-5 descent for arrows in the natural-number setting; the proof does not use the
  primality of the arrow. Not stated for `cwalk`.
- K65 `gate_later_N(')`, `fix_arrow_*`: hold for any r = 1 - 6 kr, prime or not, so an earlier whole leg is a
  (composite) gate and the cross-level arrow holds for it unchanged.

Y1 (step = mirror, then divide). (exists k, cwalk [k] x z) iff (1 - 6z) | (1 + 6x). The mirror is a step: cwalk [0] x
(-x); the mirror twice returns: cwalk [0, 0] x x. A signed divisor of the row itself is reached in two steps:
(1 - 6z) | (1 - 6x) gives cwalk [0, k] x z. Prediction: PROVED.

Y2 (the tree is the negation-divisor closure). For every set S of columns with x in S, closed under y -> -y and
under signed divisors, every column of the composite tree of x lies in S; the tree itself has both closures.
Prediction: PROVED.

Y3 (one tree, meet = reach). For Y = 6m: the composite trees of the columns m (left leg) and -m (right leg) are equal;
every signed divisor of either leg is in both; for every property P of columns (a twin column above R),
(some y with P y in both trees) iff (some y with P y in one tree). Prediction: PROVED.

Y4 (ceiling and descent). A step from x to z has z = -x (k = 0) or 5 |1 - 6z| <= |1 + 6x| (k not 0); in both cases
|z| <= |x|, and along any walk |y| <= |x|. Prediction: PROVED.

Y5 (which laws need prime rows). Theory: the identities K55 to K57, K63 to K65 and K50 `arrow_down_five` hold for
composite rows unchanged; K50 `walk_ends` (a walk ends at a twin member) holds for prime walks only, because a
composite walk can cycle on a mirror pair; K53 `stuck` is a property of a prime row whose arrows all drop to L or
below, and for composite rows no row above L + 2 has that property (its mirror is above L), so "stuck" is read on the
whole tree above L; K54 `partner_tooth_N(')` uses primality only to cancel 12 and holds for every row coprime to 6;
K58 to K62 (orders, gates, hands) are field statements modulo a prime q and carry over to a composite modulus only
through its prime factors. Prediction: WRITTEN classification; `walk_ends` FALSE AS STATED for composite walks
(instance: the walk 23, 25, 23, 25, ...).

Y6 (the converging question). Theory: in the one tree, the construction fixes the top mirror pair (the two legs), the
residues of the rows of the level modulo powers of 3 (K58: signed rows of level k are 1 modulo 2 * 3^(k+1)), and the
residues of the legs modulo the earlier rows (K65). The legs are values of irreducible polynomials of degree 3^k in n,
so the construction gives no divisor of a leg. Below the top pair every row is a signed divisor of a specific number
(a mirror 2 - d of an earlier divisor d), and its factorization is fixed by nothing in the construction beyond its
residue and its coprimality to d. Prediction: no forcing identity; the stop object is the factorization of the mirror
of a row below the top. Status expected: WRITTEN (stop object) with the forcing OPEN. What would refute: an identity
in the construction that places a twin column above n in the tree of some level; the child to open then is that
identity at every level.

Y7 (levels nest?). Theory: the tree of level k + 1 contains the column m_k of level k iff some row of the tree is in
the class 2 modulo the whole leg N_k or N'_k (a composite gate, K65 applies unchanged); no identity forces it.
Prediction: OPEN, checked at level 1 (the base column n in the level-1 tree).

Measurement predictions (checks only). Twin bases n <= 300 (55 bases), levels 1 and 2. Composite tree searched from
the left leg column m_k (by Y3 the same tree as from -m_k). Above R: a twin column y with |y| > n.
- D1 (level 1). The composite tree reaches a twin column above R at >= 50 of 55 bases (the prime trees of the two
  legs together: 39); of the 16 bases stopped at level 1, >= 12 reach.
- D2 (level 2). Reach (= meet) at >= 53 of 55 bases, forced by Y3 and the level-2 prime-tree reach of session 104;
  bases 87 and 217 both reach with composite rows.
- D3 (how many composite rows). For each base-level newly reached (reached by the composite tree, not by the prime
  trees of the legs), the least number of composite rows other than the two legs on a path to an above-R landing:
  exactly 1 at >= 80% of them.
- D4 (base column). The full level-1 tree contains the base column n (the base pair as rows) at between 5 and 30 of
  55 bases (prime trees: 3).
- D5 (tree size). Full level-1 composite tree size (number of columns, up to the sign) reported per base; no
  prediction on the size beyond: finite, under 10^5 at every base (it is a set of columns |y| <= m_1).

What would refute: D1 below 50 or D2 below 53 refutes those counts only; a base whose level-2 composite tree does not
reach above R is the instance to read through Y6. A D3 share below 80% says longer composite chains carry the reach,
and the child to open is the chain itself.

Addendum, registered after D1 to D5 and before D6, D7 were computed. D1 to D5 showed the full level-1 trees are
small (at most 155 columns) and that six bases (23, 25, 33, 52, 70, 238) have a complete level-1 tree with no twin
column above n.
- D6 (levels nest? level 2). Full level-2 one tree (factorizations by sympy with a search bound of 10^7; a part left
  unfactored is kept as one composite row and the tree is flagged partial). Prediction: it contains the column m_1
  (the level-1 legs) at <= 3 of 55 bases and the base column n at <= 5 of 55; its median size exceeds the level-1
  median (30 columns). What would refute: m_1 in the level-2 tree at more than 3 bases opens the child "the identity
  that carries a level into the next".
- D7 (the six complete level-1 trees without reach). Listed row by row with factorizations of the mirror slots, as
  the instances of the stop object of Y6. No prediction.

Addendum 2, registered after D6 and before D8, D9 were computed. D6 found the base column n in the level-2 tree at
55 of 55 bases (prediction <= 5), with level-2 trees of thousands of columns (10 of 55 complete, 45 stopped at the
cap of 20000 rows), against 3 of 55 at level 1. Two readings are possible: a mechanism that carries the tree to the
base column, or a tree large enough to hold nearly every low column.
- D8 (low columns). Share of the columns 1 <= y <= L held by the tree, L = 50, 300, 1000, at levels 1 and 2.
  Prediction: at level 2 the median share for L = 300 is >= 90% (the tree holds nearly every low column); at level 1
  it is <= 20%. What would refute: a level-2 share far below 90% with n still always present says the base column is
  reached by a mechanism, and the child to open is that mechanism.
- D9 (the path to the base column). For the first 12 bases, the path from a leg to the column n in the level-2 tree,
  and the row from which the base pair is a step (its mirror slot divisible by 6n - 1 or 6n + 1). Prediction: that
  row is below 10^6 at >= 9 of 12 (the base column is reached from low rows, as every low column is).

Scorecard (filled after the run).

| Item | Kernel decides already? | Prediction | Result |
|---|---|---|---|
| Y1 step = mirror then divide | one direction (K65 `step_of_dvd`) | PROVED | PROVED (`dvd_of_step`, `step_iff_dvd`, `mirror_step`, `mirror_cycle`, `div_step`) |
| Y2 tree = negation-divisor closure | no | PROVED | PROVED (`creach`, `walk_closed`, `creach_least`, `creach_neg_closed`, `creach_div_closed`) |
| Y3 one tree, meet = reach | no (K64 gives single steps) | PROVED | PROVED (`legs_one_tree`, `leg_rows_reach`, `meet_iff_reach`, `level_one_tree`) |
| Y4 ceiling and descent | prime arrows only (K50) | PROVED | PROVED (`step_shrink`, `step_mirror_or_shrink`, `step_col_bound`: 5 \|z\| <= \|x\| + 1, `step_col_le`, `walk_col_le`, `creach_col_le`) |
| Y5 which laws need prime rows | no | WRITTEN; `walk_ends` FALSE AS STATED for composite walks | WRITTEN (section 3); `walk_ends` FALSE AS STATED for composite walks (25, -23, 25, ...) |
| Y6 forcing of a twin column above R | no | WRITTEN stop object; forcing OPEN | WRITTEN (stop object: a complete tree under the top pair with every twin column at or below n); forcing OPEN |
| Y7 levels nest | K65 (composite gate) | OPEN | OPEN; level-1 tree holds n at 3 of 55, level-2 tree holds m_1 at 1 of 55 |
| D1 level 1 reach | | >= 50 of 55; stopped >= 12 of 16 | 49 (FALSE AS STATED); 10 of 16 (FALSE AS STATED) |
| D2 level 2 reach | | >= 53; 87 and 217 reach | 55 of 55; 87 and 217 reach with one composite row |
| D3 one composite row | | >= 80% of new | 12 of 12 (10 at level 1, 2 at level 2) |
| D4 base column in level-1 tree | | 5 to 30 of 55 | 3 (FALSE AS STATED): bases 2, 5, 10 |
| D5 level-1 tree size | | under 10^5 | 1 to 155 columns, median 30 |
| D6 level-2 tree: m_1; n; size | | m_1 <= 3; n <= 5; median > 30 | m_1: 1 (base 3); n: 55 (FALSE AS STATED); size thousands (45 of 55 at the cap) |
| D7 the six complete level-1 trees | | none | listed (section 3) |
| D8 low columns held | | level 2 median >= 90% (L = 300); level 1 <= 20% | level 2: 100%; level 1: 7% |
| D9 base row reached from a row below 10^6 | | >= 9 of 12 | 9 of 12 |

## 2. Setup

- Kernel: `C:/dev/primes/proofs/LineSK66One.lean`, importing `LineSK65Cross`; one definition (`creach`) and 25
  theorems, built alone on one thread (`lake env lean --threads=1 -o`), exit 0, empty log, first build. Name check
  before writing: none of the new names occurs in the kernel. Audit `session105_axioms.txt`: 896 theorems in 69 files,
  0 sorryAx; of the 25 new theorems, 15 rest on propext, Classical.choice and Quot.sound, 1 on propext and Quot.sound,
  7 on propext, 2 on no axiom (`creach_refl`, `creach_trans`).
- Scripts `session105.py` (D1 to D7; output `session105_out.txt`) and `session105b.py` (D8, D9; output
  `session105b_out.txt`). Twin bases n <= 300 (55 bases), levels 1 and 2. A row is a signed number 1 mod 6; its steps
  are every signed divisor other than 1 of its mirror slot. Reach search from the two leg rows, ordered by cost (the
  number of composite rows other than the legs on the path); rows with column |y| <= n are dropped, which loses no
  landing above R by `walk_col_le`. Cost 0 is the prime trees of the two legs and reproduces the recorded reach (39 at
  level 1, 53 at level 2). Full trees: level 1 with complete factorizations; level 2 with sympy's search bound 10^7
  (no part was left unfactored at any base) and a cap of 20000 rows or 120 seconds (45 of 55 trees stopped at the
  cap; a capped tree is a part of the tree, so its counts are lower bounds).

## 3. Results

### A step is "mirror, then divide" (kernel, K66)

`step_iff_dvd`: z is a step of x iff 1 - 6z divides the mirror slot 1 + 6x. No primality enters. `mirror_step`: the
mirror slot itself is a step (k = 0, column -x); `mirror_cycle`: two mirror steps return. `div_step`: a signed divisor
of the row itself is reached in two steps (mirror, then the divisor of the mirror's mirror slot, which is the row).

### The tree is the negation-divisor closure (kernel, K66)

`creach x y` (some word walks x to y) is the composite tree of x. `walk_closed`, `creach_least`: every set of columns
that holds x and is closed under y -> -y and under signed divisors holds the whole tree; `creach_neg_closed`,
`creach_div_closed`: the tree has both closures. So the tree of x is the smallest such set.

### The two legs are one tree; meet is reach (kernel, K66)

The left leg as a row is -N = 1 - 6m, the right leg N' = 1 + 6m (Y = 6m); they are one mirror pair: -N + N' = 2.
`legs_one_tree`: the tree of m and the tree of -m are equal. `leg_rows_reach`: every signed divisor of either leg is in
both. `meet_iff_reach`: for every property P of columns, a column with P in both trees exists iff one exists in one
tree. `level_one_tree`: the same at every level of T from a base X with 6 | X. The two-leg statement and the one-tree
statement are the same statement at every level.

### Ceiling and descent (kernel, K66)

`step_mirror_or_shrink`: a step mirrors (k = 0, z = -x) or divides the row by |1 - 6k| >= 5:
5 |1 - 6z| <= |1 + 6x| (`step_shrink`). `step_col_bound`: a proper step has 5 |z| <= |x| + 1. `step_col_le`,
`walk_col_le`, `creach_col_le`: the column size never grows along a walk, so the tree of a leg of level k lives in the
columns |y| <= m_k, and every row on a path to a landing above R has column above n.

### Which laws need prime rows (WRITTEN)

| Law | Needs prime rows? | Reading for composite rows |
|---|---|---|
| K55 `cplus`, `sole_step_dvd`, `landing_mirror`; K56 `cwalk_affine`, `cwalk_append`, `mirror_walk`; K57 `wE_eq`, `align_word_N(')`; K63 `word_value(')`, `wE_append`; K64 `mirror_align`, `tooth_law`, `cwalk_swap`, `leg_bridge_N(')`; K65 `gate_later_N(')`, `fix_arrow_*`, `common_arrow` | no | hold unchanged (identities of signed numbers; K65's r = 1 - 6kr may be composite, so an earlier whole leg is a gate) |
| K58 `cross_arrow_N(')` | no (r = 1 - 6kr, coprime to 12) | holds unchanged |
| K50 `arrow_down_five` | the arrow's definition asks r' prime; the proof uses only r' >= 5 and r' dividing r + 2 | holds; K66 `step_shrink` is the composite form |
| K54 `partner_tooth_N(')` | uses primality only to cancel 12 (`dvd_twelve_mul`) | holds for every row coprime to 6 (K58 `cross_arrow_N(')` is that form) |
| K50 `walk_ends` | yes | FALSE AS STATED for composite walks (below) |
| K50 `minimal_is_twin`, `twin_pair_closed` | yes | for composite rows the least closed sets are the mirror pairs {d, 2 - d}; the twin pairs are the least closed sets of prime rows |
| K53 `stuck`, `high_or_stuck` | yes | no composite row above L + 2 is stuck (its mirror is above L); "stuck" is read on the whole tree: a tree whose columns above L hold no twin column |
| K58 to K61 order laws, gates, `gate_character`; K62 `low_levels`, `hand_low(')`, `hand_gate`; K63 `word_gate(')` | yes (a field, or a prime dividing a product) | carry over to a composite modulus through its prime factors only |

`walk_ends` for composite walks. FALSE AS STATED. Instance: the walk 25, -23, 25, -23, ... (mirror slot of 25 is -23,
of -23 is 25; `mirror_cycle`) visits no twin column. Counterpoint: the tree of 25 holds the twin columns 1 (rows -5,
7): -23 steps to 5, which divides 25, and the prime walk from -23 ends at a twin member by K50. Adjudication:
`walk_ends` is a law of prime walks. For composite rows it reads: every tree that holds a prime row >= 5 holds a twin
column (PROVED from K50 `walk_ends`, since an arrow r -> r' of K50 is a step of the signed rows, `step_iff_dvd`). The
twin column may lie below R.

### Level 1 (D1, D3, D4, D5, D7)

| | Count |
|---|---|
| prime trees of the two legs reach above R (cost 0; recorded 39) | 39 of 55 |
| the one tree reaches above R (meet, by `meet_iff_reach`) | 49 of 55 |
| of the 16 bases stopped at level 1 | 10 reach (87, 95, 103, 137, 138, 172, 182, 213, 217, 268) |
| not reached | 23, 25, 33, 52, 70, 238 |
| newly reached: least number of composite rows other than the legs | 1 at all 10 |
| full tree holds the base column n | 3 of 55 (2, 5, 10) |
| full tree size (columns up to sign) | 1 to 155, median 30 |

The composite row on each new path: a proper divisor of a leg at 8 of 10 (for example base 87: the leg
-142235081 steps to 7486057, a composite divisor of the other leg; its mirror slot -7486055 = -5 * 1497211; the prime
walk 1497211, -213887, 16453 lands on (16451, 16453)); a composite divisor of a lower mirror slot at 2 (182: 90775;
213: 2994739). Size 1 means both legs prime: the tree is the top pair alone (bases 1, 32, 100, 278; the top pair is a
twin pair above R).

The six complete level-1 trees with no twin column above n (D7). In each, one leg is prime and the other has two or
three prime factors:

| n | legs | tree (columns) | twin columns held |
|---|---|---|---|
| 23 | 2627657 prime; 2627659 = 1459 * 1801 | 8: 437943, 300, 243, 43, 8, 6, 5, 1 | 5, 1 |
| 25 | 3374549 prime; 3374551 = 17 * 198503 | 19 | 7, 5, 3, 2, 1 |
| 33 | 7761797 = 53 * 146449; 7761799 prime | 16 | largest 17 |
| 52 | 30370391 prime; 30370393 = 179 * 169667 | 11 | largest 30 |
| 70 | 74086739 = 53 * 181 * 7723; 74086741 prime | 33 | largest 52 |
| 238 | 2911950467 prime; 2911950469 = 19 * 153260551 | 47 | largest 38 |

Base 23 row by row: the prime leg's mirror slot is the semiprime leg; 1801 -> mirror -1799 = -7 * 257; 1459 -> -1457 =
-31 * 47; 257 -> 259 = 7 * 37; 47 -> 49 = 7^2; 37 -> -35 = -5 * 7; 31 -> -29 (twin column 5); 7 -> -5 (twin column 1).
Every proper step divides by at least 5 (`step_shrink`), and every mirror slot below the top has two prime factors or
fewer, so the tree falls from column 437943 to column 300 in one step and holds four columns above n = 23 (437943,
300, 243, 43), none of them a twin column.

### Level 2 (D2, D6, D8, D9)

| | Count |
|---|---|
| prime trees of the two legs reach above R (cost 0; recorded 53) | 53 of 55 |
| the one tree reaches above R | 55 of 55 |
| base 87 | one composite row: the leg -2877532135606369088266121 steps to -626723, then 25069 = 11 * 43 * 53, then -3581; pair (3581, 3583) |
| base 217 | one composite row besides the leg: path through 82825069; pair (58451, 58453) |
| the tree holds m_1 (the level-1 legs) | 1 of 55 (base 3) |
| the tree holds the base column n | 55 of 55 |
| tree size (columns) | 16 (base 1) to several thousand; 45 of 55 at the cap of 20000 rows |
| twin columns above n held (capped counts) | 5 (base 1) to 639 |
| share of the columns 1..300 held, median | level 2: 100% (1..1000: 98%); level 1: 7% |
| the base row is a step of a row below 10^6 | 9 of the first 12 |

Meets above R with composite rows: 49 at level 1, 55 at level 2; every twin base n <= 300 has a meet above R at level 1
or 2 (prime trees: 27 of 55).

Pre-registered: "level-1 reach >= 50 of 55; of the 16 stopped bases >= 12 reach". FALSE AS STATED: 49 of 55 and 10 of
16. Instance: the bases 23, 25, 33, 52, 70, 238, whose complete level-1 trees hold no twin column above n.
Counterpoint: all six reach at level 2 with prime rows alone (cost 0).
Adjudication: the level-1 counts stand as measured; reach at level 1 or 2 is 55 of 55.

Pre-registered: "the level-1 tree holds the base column at 5 to 30 bases". FALSE AS STATED: 3 (2, 5, 10), the same
three bases as the prime trees of session 104. Counterpoint: at level 2 the tree holds the base column at 55 of 55.
Adjudication: composite rows add no return to the base column at level 1; at level 2 the base column is held with
nearly every low column (D8).

Pre-registered: "the level-2 tree holds the base column at <= 5 bases". FALSE AS STATED: 55 of 55. Counterpoint: the
level-2 tree holds every column 1..300 at the median base (D8), and m_1, a high column, at 1 of 55; the path to the
base row ends in low rows (9 of 12 from a row below 10^6). Adjudication: no step identity carries the level-2 tree to
the base column; the base column is held because the level-2 tree holds nearly all low columns.

## 4. Mechanism in one paragraph

With composite rows the mirror slot of every row is itself a row, so a step is "mirror, then divide" and the tree of
a column is the smallest set closed under negation and under signed divisors. The two legs of a level are one mirror
pair (-N + N' = 2), so their trees are one tree and a meet is a reach, at every level, by construction. Below the top
pair a proper step divides the row by at least 5 and the column never grows, so the tree is a finite set hanging from
the legs. What it holds is set by the factorizations: of the legs, of the mirrors of their divisors, and so on down.
The construction fixes the top pair, the residues of the leg rows (signed, 1 modulo 2 * 3^(k+1), K58), and the legs'
residues modulo the earlier rows (K65); the legs are values of irreducible polynomials of degree 3^k in n, so the
construction supplies no divisor of a leg and no factorization below the top. At level 1 six trees are small and
complete (one prime leg, the other with two or three factors) and hold no twin column above n. At level 2 the trees
grow to thousands of columns and hold nearly every low column, and all 55 reach above R.

## 5. The statement left. OPEN

Statement (one tree; equal to the two-leg statement by K66 `meet_iff_reach`). For every twin base n there is a level k
at which the tree of the column m_k (Y_k = 6 m_k), the smallest set of columns containing m_k and closed under
y -> -y and under signed divisors, holds a twin column y with |y| > n.

Measured: level 1 at 49 of 55, level 2 at 55 of 55, n <= 300.

Stop object (WRITTEN): a complete tree under the top pair whose twin columns all lie at or below n. Instances: level 1,
bases 23, 25, 33, 52, 70, 238 (8 to 47 columns). The construction fixes the top pair and the residues above and none
of the factorizations that set the tree below the top.

Regularity with no mechanism written (MEASURED): the level-2 tree holds nearly every low column (median 100% of the
columns up to 300, 98% up to 1000), against 7% at level 1.

Next test (proposal). The layer law. For each twin column above n in the level-2 tree, record the row it is a step of
and that row's depth in proper steps below the top pair, and the construction residues it carries (modulo
2 * 3^(k+1), modulo the gates). A twin column above n whose step row is fixed by the construction is the identity Y6
asks for; the child to open is then that identity at every level.

Prior art: the closure of a number under divisors and the map d -> 2 - d; the legs Y_k - 1 and Y_k + 1 are values of
the 2 * 3^(k+1)-th and 3^(k+1)-th cyclotomic polynomials read in x + 1/x, irreducible.

## 6. Ledger

| Statement | Status |
|---|---|
| a step is a signed divisor of the mirror slot; the mirror is a step; mirror twice returns | PROVED (`step_iff_dvd`, `mirror_step`, `mirror_cycle`, `div_step`) |
| the tree is the negation-divisor closure | PROVED (`walk_closed`, `creach_least`, `creach_neg_closed`, `creach_div_closed`) |
| the two legs' trees are one tree; meet = reach; at every level | PROVED (`legs_one_tree`, `leg_rows_reach`, `meet_iff_reach`, `level_one_tree`) |
| a step mirrors or divides the row by >= 5; the column never grows | PROVED (`step_mirror_or_shrink`, `step_shrink`, `step_col_bound`, `walk_col_le`, `creach_col_le`) |
| every tree holding a prime row >= 5 holds a twin column | PROVED (K50 `walk_ends` with K66 `step_iff_dvd`) |
| which laws need prime rows | WRITTEN (section 3) |
| `walk_ends` for composite walks | FALSE AS STATED (25, -23, 25, ...) |
| stop object: a complete tree under the top pair with every twin column at or below n | WRITTEN |
| one-tree reach above R, level 1 | MEASURED: 49 of 55 |
| one-tree reach above R, level 2 | MEASURED: 55 of 55 |
| newly reached base-levels use one composite row | MEASURED: 12 of 12 |
| level-1 reach >= 50; stopped >= 12 of 16 | FALSE AS STATED (49; 10) |
| level-1 tree holds the base column, 5 to 30 | FALSE AS STATED (3) |
| level-2 tree holds the base column <= 5 | FALSE AS STATED (55) |
| level-2 tree holds m_1 | MEASURED: 1 of 55 |
| level-2 tree holds nearly every low column | MEASURED: median 100% of 1..300 |
| levels nest (the tree of level k + 1 holds m_k) | OPEN (next test: the layer law) |
| for every twin base n, some level's one tree holds a twin column above n | OPEN (next test: the layer law) |
