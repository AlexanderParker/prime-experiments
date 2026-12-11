# Session 122, line S: the base set free, and the size coordinate of one leg

Parent: session 121 (the slot is the opposite leg at offset 6tq*, K82; the missing object narrowed to a relation
between the cofactor column t of a row and the primality of L_opp - 6tq*, over the rows of one leg). The brief came
from primes-ce; primes-e8 is not listed, so the report goes to the sender.

## 1. Pre-registration (written before any computation)

### 1.1 Objects

- Base n (any integer n >= 1), X = 6n, level k >= 1, Y = Y_k = T^k(6n).
- The two legs of level k: L- = 1 - Y and L+ = Y + 1 (both = 1 mod 6, L- + L+ = 2).
- A row: a prime q >= 5 dividing a leg; its signed value q* = +-q = 1 mod 6, column y with q* = 1 - 6y.
- Its cofactor: the leg L = q* (1 - 6t); t is the cofactor column; the offset is 6tq* = q* - L.
- Its slot: 2 - q* = 1 + 6y = L_opp - 6tq* (K82 `slot_shift`).
- slotRow n k: some row of level k of n has a prime slot.

### 1.2 Part 1: the three forms, and what the kernel already decides

- F1: mirrorPrime n for every integer n >= 1.
- F2(n0): for every bound K there is a level k >= K with slotRow n0 k.
- F3: for every bound N there are a base n >= 1, a level k >= 1 and a row of level k of n with prime slot and
  |column| > N.

What K50-K82 decide already.
- Only `succ_unbounded` (K68) carries the hypothesis "n is a twin base"; `mirrorPrime`, `succEdge`, `chain_ab`,
  `chain_bd`, `chain_cd` and every law from K64 to K82 are stated for every integer n. (Checked by grep: `twinBase`
  occurs as a hypothesis on the base only in `succ_unbounded`; `edge_of_residue` takes it on the target n'.)
- `twin_column` turns a prime slot into a twin base |y|; `row_column_y` gives 3^k | y; `row_size` gives
  3^(k+1) <= q + 1. With these, F1 => unbounded twin bases and F2 => unbounded twin bases are each a few lines; they
  are not yet stated.
- F3 <= (twin bases n' with 3 | n' unbounded) needs a base with the given member as a row. The kernel has the
  equivalence `power_duality` (K81) but no existence statement; it needs an element of order 18 in the group of order
  q -+ 1. Not decided yet.
- The orbit relation (a row of level i of the base m_j, T^j(6n) = 6 m_j, is a row of level j + i of n) is
  `tower_point_row` (K79).

Theory, part 1.
- T1.1: F1 <=> (F2(n) for every n >= 1). Forward: the base m_K of the orbit of n is >= 1 (`tc_grow`), F1 at m_K
  gives a row of level i >= 1 of m_K, which is a row of level K + i of n. Backward: a row of level k has
  |q*| >= 2 * 3^(k+1) - 1, so at a level with 3^(k+1) >= 6n + 4 it is above n.
- T1.2: F2(n0) => F3 => (twin bases with 3 | n' unbounded) => (twin bases unbounded). None of these steps uses
  `succ_unbounded` or a seed twin base.
- T1.3: (twin bases with 3 | n' unbounded) => F3. Every prime q >= 5, q = 6n' + e with 3 | n', is a level-1 row of
  bases n above every bound. So in F3 the tower contributes the condition 3 | n' and nothing else: F3 is the twin
  statement restricted to the class 3 | n'.
- T1.4: F2(n0) <=> for every j there is a level i >= 1 such that slotRow m_j i (the orbit form; no "above" clause).
- T1.5: the old box (mirrorPrime at twin bases) is implied by F1. No kernel route from the box to F2 is known: an
  edge n -> n' moves to another base, it does not stay in one tower.

Predictions, part 1: T1.1, T1.2, T1.3, T1.4 all PROVED in K83. Refutation: a step that needs a hypothesis not in
the statement (then the statement is corrected and the extra hypothesis is a finding).

Box choice, fixed in advance: carry F2, the base fixed and the level free, stated for every base n >= 1. Reason to
be checked by the proofs: it is the weakest form that keeps the tower and still gives unbounded twin bases with no
seed; F1 is F2 at every base; F3 keeps nothing of the tower.

### 1.3 Part 2: twin bases against the other bases

Kernel status: no law in K50-K82 uses twinBase n, so the kernel predicts the same laws on both sets. The only
difference the construction makes: a twin base has 6n -+ 1 prime, so for each prime p >= 5 the residues
6n = +-1 mod p are excluded. At those residues T^k(6n) = -+2 mod p, so p never divides a leg there. Excluding them
raises the chance that a given p divides a leg by the factor p/(p - 2). The smallest level-1 rows are 17, 19, 37,
53, ..., so the effect on the row count is a few percent.

Predictions (n = 1..300, levels 1 and 2, complete factoring; twin bases 55, other bases 245):
- P1: mean number of rows per leg, twin against other: |z| < 3.
- P2: fraction of prime legs: |z| < 3.
- P3: fraction of rows with prime slot: |z| < 3.
- P4: fraction of bases with a prime-slot row above n at level 1 or 2 (a witness of mirrorPrime at levels <= 2):
  |z| < 3.
Refutation: any |z| >= 3. The child then: name the residue mechanism and prove it.

### 1.4 Part 3: the size coordinate

Size facts derived before computing (to be proved in K83).
- S1 (tower depth): 3^(k+1) | T^k(6n), so both legs are 1 mod 2 * 3^(k+1).
- S2 (cofactor depth): every row q* and its cofactor 1 - 6t of a leg of level k satisfy 3^(k+1) | 6t, i.e.
  3^k | t.
- S3 (floor): |q*| >= 2 * 3^(k+1) - 1 for every row; if t != 0 then |1 - 6t| >= 2 * 3^(k+1) - 1 and
  |L| >= (2 * 3^(k+1) - 1) |q*|. A leg is either prime (t = 0) or all its rows lie in
  [2 * 3^(k+1) - 1, |L| / (2 * 3^(k+1) - 1)].
- S4 (opposite alignment size): if the slot 2 - q* divides the opposite leg and t != 0, then |2 - q*| <= |t| and
  |q*| (6 |2 - q*| - 1) <= |L|. So the slot of a row can be a divisor of the opposite leg only when
  |q*| is below about sqrt(|L| / 6).
- S5 (same-leg alignment size): if the slot divides the row's own leg, then |q*| |2 - q*| <= |L|.
- S6 (no size forcing at a fixed row): each prime q >= 5 with q = 6n' + e, 3 | n' is a level-1 row of bases n
  above every bound, with legs above every bound (`tc_grow`). So a size condition that, at a fixed row, holds for all
  large legs cannot separate prime slots from composite ones; it reduces to a condition on q* alone.
- S7 (size forcing): the slot is 1 mod 6 and has no factor 2, 3; it is forced prime by size alone exactly when
  |2 - q*| < 25. With q* = 1 mod 18 this leaves q* = -17 (slot 19) and q* = 19 (slot -17): the pair (17, 19), level 1.

Pre-registered size law (SL). For a row q* of level k with cofactor column t != 0: if the slot 2 - q* is prime and
is a row of n of level k (on either leg), then q*^2 - 2|q*| <= |L|. Equivalently, the rows above sqrt(|L|) + 1 have a
prime slot only if the slot is private (not a level-k row of n).

Predictions, part 3 (same table):
- P5: S1, S2, S3 on every row: 0 exceptions.
- P6: SL on every prime slot with t != 0 that is a level-k row of n: 0 exceptions.
- P7: among prime slots with t != 0, the aligned ones (slot a level-k row of n, either leg) are fewer than 10%.
  Refutation: >= 10%.
- P8: 17 is a level-1 row of n for exactly 6 residues of n mod 17, and 19 for exactly 6 residues of n mod 19. The
  residues are the traces of the elements of order 9 and 18 (the four pins +-1, +-2 removed). Expected bases
  n <= 300: 102 to 108 for 17, 90 to 96 for 19.

### 1.5 Part 4: the converging question, predicted answer

Predicted: no size condition on (q*, t), uniform in the base and the level, forces a prime slot beyond t = 0 except
the single size case S7, which lies below every base n >= 3. The reason, by S6: the slot is a function of q* alone,
and a fixed q* is a row of bases at every size. The object that stops it is the private part of the slot: the
factors of 2 - q* that are not level-k rows of n. The tower decides the factors 2, 3 (never), the level-k rows of the
opposite leg (exactly those dividing t), the level-k rows of the same leg (exactly those dividing 1 - 6t), and leaves
every other factor.

### 1.6 Scorecard

| # | Statement | Prediction | Result |
|---|---|---|---|
| T1.1 | F1 <=> F2 at every base | PROVED | PROVED, `mirror_iff_level` |
| T1.2 | F2 => F3 => twin bases with 3 dividing n' unbounded => twin bases unbounded | PROVED | PROVED, `level_base`, `base_three`, `level_unbounded`, `mirror_unbounded` |
| T1.3 | twin bases with 3 dividing n' unbounded => F3 | PROVED | PROVED, `three_base` via `row_exists` |
| T1.4 | orbit form of F2 | PROVED | PROVED, `level_orbit` |
| P1 | rows per leg, twin vs other | abs z < 3 | holds: z -1.30 (level 1), -0.90 (level 2) |
| P2 | prime legs, twin vs other | abs z < 3 | holds: z +0.82, -0.09 |
| P3 | prime-slot rows, twin vs other | abs z < 3 | holds: z -0.45, -1.21 |
| P4 | mirrorPrime witness at levels <= 2, twin vs other | abs z < 3 | holds: 37/55 against 171/245, z -0.37 |
| P5 | S1-S3 | 0 exceptions | holds: 0 exceptions on 2954 rows (PROVED in K83) |
| P6 | SL | 0 exceptions | holds: 0 exceptions on 94 aligned prime slots (PROVED in K83) |
| P7 | aligned share of prime slots with t != 0 | < 10% | FALSE AS STATED: 94/848 = 11.1% (section 2.4) |
| P8 | 17 and 19 rows by residue | 6 residues each; 102-108 and 90-96 bases | holds: 6 and 6 residues; 106 and 95 bases |

## 2. Results

### 2.1 Part 1: the base set free (all PROVED, LineSK83Free)

Definitions in the kernel: `slotRow n k` (some row of level k of n has a prime slot), `levelFree n` (F2),
`baseFree` (F3).

| Law | Statement | Kernel |
|---|---|---|
| L83.1 | F1 gives unbounded twin bases, with no seed and no `succ_unbounded` | `mirror_unbounded` |
| L83.2 | F1 <=> F2 at every base n >= 1 | `mirror_iff_level` |
| L83.3 | F2 at n <=> at every point m_j of the orbit of n (T^j(6n) = 6 m_j) some level i >= 1 has a prime-slot row; no "above" clause | `level_orbit` |
| L83.4 | F2 at one base n0 >= 1 => F3 | `level_base` |
| L83.5 | F3 => twin bases n' with 3 dividing n' are unbounded | `base_three` |
| L83.6 | twin bases n' with 3 dividing n' unbounded => F3 | `three_base` |
| L83.7 | every prime q >= 5, q = 6n' + e with 3 dividing n', is a level-1 row of bases n above every bound B, with T(6n) > B | `row_exists` |
| L83.8 | F2 at one base => twin bases with 3 dividing n' unbounded | `level_unbounded` |

Mechanism of each step.
- Above the base by size. A row of level k has column y with 3^k | y (`int_row_column`, from K75 `row_column`), so
  |y| >= 3^k (`col_size`). At a level with 3^k > n every row is above n. So F2 needs no "above" clause, and F2 at
  base n gives mirrorPrime n.
- The orbit. A row of level i of the base m_j is a row of level j + i of n (`tower_split`, the iterate law). The
  orbit bases are >= 1 (`tc_grow`). So F1 on the orbit of n gives F2 at n, and F2 at n is exactly a prime-slot row at
  every orbit point (L83.3).
- The free base. Given a prime q = 6n' + e with 3 | n', take a primitive 18th root of unity z in the algebraic
  closure of F_q. Its order 18 divides q - e = 18c, so z + 1/z is an integer y mod q (K70 `torus_trace_int`); z^18 = 1
  and z^6 != 1, so q divides T(y) -+ 1 (K81 `power_duality` at j = 1). CRT with 6 (`crt_free`) gives a base n with
  6n = y mod q, and every n + q*m is another one (`tc_iter_dvd_sub`). So every such q is a level-1 row of bases at
  every size.
- What the tower contributes. In F3 the only condition the tower puts on the twin pair is 3 | n' (L83.5, from
  3^k | y with k >= 1). With the base free, every pair with 3 | n' is reached (L83.7). F3 is the twin statement on the
  class 3 | n' and carries nothing else from the tower. In F1 and F2 the base is held, and the tower's condition is a
  residue condition on the pair at that base (K81).
- The old box. mirrorPrime at twin bases is implied by F1. Only `succ_unbounded` used the twin-base hypothesis, and
  only to start the chain (checked: `twinBase` occurs as a hypothesis on the base in that theorem only). No kernel
  route goes from the old box to F2: an edge n -> n' moves to another base.

The box the line carries (decided). F2, the base fixed and the level free, stated for every base n >= 1:
- it is the weakest form that keeps the tower and gives unbounded twin bases with no seed (L83.8);
- F1 is F2 at every base (L83.2), so the old box and its readings 1-5 are instances;
- F3, the quantifier the twin statement needs, keeps nothing of the tower (L83.5-L83.7);
- by size, F2 has no window and no "above" clause: every row of a high level lies above the base.
line_S_construction.md section 13 is restated with this box.

### 2.2 Part 2: the table on every base

session122.py, session122_out.txt: n = 1..300 (55 twin bases, 245 other bases), levels 1 and 2, both legs.
- 1200 legs, 2954 rows, 2843 distinct integers factored, every factorization complete (python-flint), no cap.
- Columns: n, twin flag, level, leg, |L|, rank among the rows of the leg, q*, column y, t, cofactor 1 - 6t,
  offset 6tq*, slot, slot factorization, slot prime, above n, alignment (opposite leg / same leg / none), class, digits
  of L_opp, offset and slot, number of level-k rows of n up to sqrt|slot|, sqrt|slot|.
- Exceptions to the proved laws (S1 tower depth, S2 3^k | y and 3^k | t, S3 floors, S4, S5, SL): none.

Twin bases against the other bases (P1-P4):

| Quantity | Twin bases | Other bases | z |
|---|---|---|---|
| rows per leg, level 1 | 2.055 (110 legs) | 2.165 (490 legs) | -1.30 |
| rows per leg, level 2 | 2.691 | 2.798 | -0.90 |
| prime legs, level 1 | 28/110 | 107/490 | +0.82 |
| prime legs, level 2 | 16/110 | 73/490 | -0.09 |
| prime-slot rows, level 1 | 86/226 | 421/1061 | -0.45 |
| prime-slot rows, level 2 | 58/296 | 313/1371 | -1.21 |
| bases with a prime-slot row above n, levels <= 2 | 37/55 | 171/245 | -0.37 |
| slotRow n 1 (any size) | 51/55 | 208/245 | +1.53 |
| slotRow n 2 (any size) | 37/55 | 185/245 | -1.26 |

- MEASURED: the twin bases and the other bases show the same tower, within 1.6 sd on every quantity. This is the
  kernel's prediction (no law uses twinBase n).
- 193 bases have slotRow at both levels; 12 at neither (18, 101, 102, 134, 151, 172, 187, 202, 232, 265, 282, 286).
- 92 bases have no prime-slot row above n at levels 1, 2; 18 of them are twin bases (18, 30, 38, 70, 87, 103, 110,
  137, 138, 143, 170, 172, 182, 192, 213, 217, 238, 247). Their edges lie at higher levels (S119: 55 of 55 twin bases
  have an edge).

### 2.3 Part 3: the size coordinate

Size laws (PROVED, LineSK83Free), for a row q* of a leg L of level k >= 1 of any base n, L = q* (1 - 6t):

| Law | Statement | Kernel |
|---|---|---|
| L83.9 | 3^(k+1) divides T^k(6n): both legs are 1 mod 2 * 3^(k+1) | `tower_three` |
| L83.10 | 3^k divides y and t | `cofactor_depth` (via `cofactor_three`) |
| L83.11 | the floor: |q*| >= 2 * 3^(k+1) - 1; if t != 0 then |1 - 6t| >= 2 * 3^(k+1) - 1 and |L| >= (2 * 3^(k+1) - 1) |q*| | `col_floor`, `leg_floor` |
| L83.12 | opposite alignment: if 2 - q* divides L_opp and t != 0, then |2 - q*| <= |t| and |q*| (6 |2 - q*| - 1) <= |L| | `align_opp_size` |
| L83.13 | same-leg alignment: if 2 - q* divides L, then |q*| |2 - q*| <= |L| | `align_same_size` |

L83.12 and L83.13 together are the pre-registered size law SL: a row whose slot is a level-k row of n (an aligned
slot) has q*^2 - 2|q*| <= |L|; the rows above sqrt(|L|) + 1 have only private prime slots or t = 0.

The parts of the size question in turn.
- The least row of level k. By L83.11 the least possible |q*| is 2 * 3^(k+1) - 1 (17 at level 1, 53 at level 2,
  161 = 7 * 23 at level 3, so 163 there). Which bases have it: q = 6 * 3^j -+ 1 with c = 1, so by K81 `twin_duality`
  with c = 1 (inImage q e 1 X is "X is in the group of order q - e") q is a row of n at some level 1..j exactly when
  6n lies in its group and is not a pin (WRITTEN from `twin_duality`). Residues of n per level k: 2 * 3^k.
  MEASURED (P8 and its extension):

| q* | level | residues of n | bases n <= 300 (residue = table) | slot |
|---|---|---|---|---|
| -17 | 1 | 6: 4, 5, 8, 9, 12, 13 | 106 | 19 prime |
| 19 | 1 | 6: 2, 8, 9, 10, 11, 17 | 95 | -17 prime |
| 37 | 1 | 6 | 48 | -35 = 5 * 7 |
| -53 | 1 | 6 | 34 | 55 = 5 * 11 |
| -71 | 1 | 6 | 26 | 73 prime |
| 73 | 1 | 6 | 25 | -71 prime |
| -89 | 1 | 6 | 21 | 91 = 7 * 13 |
| -107 | 1 | 6 | 16 | 109 prime |
| 109 | 1 | 6 | 15 | -107 prime |
| -53 | 2 | 18 | 100 | 55 = 5 * 11 |
| -107 | 2 | 18 | 52 | 109 prime |
| 109 | 2 | 18 | 49 | -107 prime |
| 163 | 2 | 18 | 33 | -161 = 7 * 23 |
| -269 | 2 | 18 | 21 | 271 prime |
| 271 | 2 | 18 | 18 | -269 prime |
| 379 | 2 | 18 | 14 | -377 = 13 * 29 |
| -431 | 2 | 18 | 13 | 433 prime |
| 433 | 2 | 18 | 14 | -431 prime |

- The largest row of a leg. t = 0 when the leg is prime (135 legs at level 1, 89 at level 2). Otherwise the largest
  row has the smallest |cofactor|, at least the floor: the floor is reached by 35 legs at level 1 (leg = 17 * prime)
  and 17 at level 2 (leg = 53 * prime). Smallest |cofactor| bins of the composite legs: level 1 {= floor 35, < 10
  floor 96, < 10^3 floor 202, >= 10^3 floor 132}; level 2 {= floor 17, < 10 floor 30, < 10^3 floor 59, >= 10^3 floor
  405}.
- The slot as L_opp - 6tq*. Both terms have the size of Y; the difference is 2 - q*, so the two terms agree in all
  but the last digits(q*) + 1 digits. Cancelled digits (digits(L_opp) - digits(slot)), rows with t != 0: level 1
  {1: 62, 2: 104, 3: 107, 4: 131, 5: 181, 6: 208, 7: 200, 8: 159}; level 2 from 1 to 28 digits (table in the output).
- Which candidate divisors of the slot the tower decides, by size. Candidates: the primes d <= sqrt|slot|.
  - Decided: d = 2, 3 (never, slot = 1 mod 6); d a level-k row of n on the opposite leg (divides the slot iff d | t,
    K82 `opposite_slot`); d a level-k row on the same leg (divides the slot iff d divides 1 - 6t, since
    gcd(2 - q*, q*) = 1).
  - As whole numbers: gcd(slot, L_opp) = gcd(t, L_opp) and gcd(slot, L) = gcd(slot, 1 - 6t) (WRITTEN from
    `opposite_slot` and the coprimality of the two legs; MEASURED on 2954 rows, 0 exceptions, session122b).
  - Left open: every other prime d <= sqrt|slot|. The number of decided candidates (level-k rows of n up to
    sqrt|slot|) per row with t != 0: level 1 {0: 641, 1: 235, 2: 173, 3: 74, 4: 20, 5: 8, 6: 1} with sqrt|slot| up to
    18244; level 2 {0: 657, 1: 296, 2: 240, 3: 186, 4: 105, 5: 53, 6: 28, 7: 10, 8: 3} with sqrt|slot| up to 5.4e13.
  - The slot splits into a part shared with the two legs and a private part: level 1 private part 1 for 209 rows,
    private part = |slot| for 1041, both for 37; level 2: 111, 1539, 17.
- Check against C1-C12. L83.9-L83.13 are inequalities and divisibilities on the integers (q*, t, L); none is a
  congruence at a fixed modulus (C1, C2); they use the offset (C12) and the product L = q*(1 - 6t) only as a size
  relation (C5); the coprimality of the legs is C7.

### 2.4 Refutation of P7, counterpoint, adjudication

- Statement P7: among prime slots with t != 0, the aligned ones are fewer than 10%.
- Refuting instance: 94 of 848 (11.1%). Level 1: 36 opposite-leg, 38 same-leg; level 2: 8 and 12.
- Counterpoint: 66 of the 94 are the pair (17, 19) at level 1, the one pair forced prime by size (S7). Without it the
  share is 28/782 = 3.6%.
- Adjudication, with the mechanism. An aligned prime slot is a twin pair (p, p + 2) whose two members are both
  level-k rows of n. Each member is a row by its own residue of n (C3); the two residues are independent (CRT).
  The expected number of bases with both is (#n with p a row)(#n with p + 2 a row)/300 (session122b):

| pair | level | bases with p a row | with p + 2 a row | both | expected |
|---|---|---|---|---|---|
| (17, 19) | 1 | 106 | 95 | 33 | 33.57 |
| (71, 73) | 1 | 26 | 25 | 2 | 2.17 |
| (107, 109) | 1 | 16 | 15 | 1 | 0.80 |
| (179, 181) | 1 | 10 | 11 | 0 | 0.37 |
| (197, 199) | 1 | 9 | 9 | 1 (plus n = 1, where both legs are prime) | 0.27 |
| (269, 271) | 1 | 6 | 6 | 0 | 0.12 |
| (107, 109) | 2 | 52 | 49 | 9 | 8.49 |
| (269, 271) | 2 | 21 | 18 | 0 | 1.26 |
| (431, 433) | 2 | 13 | 14 | 1 | 0.61 |

  Aligned pairs with t != 0: 47 observed, about 48 expected from the product. The other 15 "both" pairs in
  session122b_out.txt are prime-leg pairs (t = 0, `leg_succ`). The pre-registered 10% did not include the pair
  (17, 19), whose members are rows of a third of all bases each. P7 is FALSE AS STATED; the aligned slots follow the
  CRT product of the two members' residue sets (MEASURED, 9 pairs, all within the Poisson range).

### 2.5 Part 4: the converging question

Statement C: there is a size condition on (q*, t) (whole-number inequalities on |L|, |q*|, |t|), uniform in the
base and the level, under which the slot is forced prime beyond t = 0.

- Answer: FALSE AS STATED, apart from the size case S7.
  - S7: a slot is 1 mod 6, so it is prime by size when |slot| < 25; with q* = 1 mod 18 this is q* = -17 or 19 (the
    pair 17, 19, level 1). It gives mirrorPrime only at n <= 2.
  - Refuting instances: every size bin holds composite slots except the bin of the pair (17, 19) (session122b):
    by cofactor size, level 1, from |c| = floor (5 prime / 30 composite) to 10^6..10^7 floor (127 / 54), and the
    bin 10^7..10^8 floor holds 39 prime / 0 composite: all 39 are q* = -17 or 19. By digits of |q*|, every bin from
    2 to 9 digits (level 1) and 2 to 28 digits (level 2) holds composite slots.
  - Counterpoint: the measured bins are bounded in size; a condition could act beyond them.
  - Adjudication, by L83.7 (`row_exists`). The slot 2 - q* is a function of q* alone. A fixed q* with composite
    slot (for example 37, slot -35) is a level-1 row of bases at every size, with legs above every bound, and its
    cofactor column t = (1 - L/q*)/6 grows with L. So a size condition that, at a fixed row, holds for all large legs
    admits composite slots unless it excludes that q* outright, i.e. unless it is a condition on q* alone; a
    condition on q* alone that forces a prime slot is the twin statement itself. The kernel holds the realization
    step; the reduction is WRITTEN.
- The object that stops it: the private part of the slot, P(q*) = |2 - q*| / (gcd(2 - q*, L_opp) gcd(2 - q*, L)), the
  factors of the slot that are not level-k rows of n. A prime slot with t != 0 is either aligned (P = 1: the twin
  partner is itself a level-k row of n, then |q*| <= about sqrt|L| by L83.12-L83.13, and the alignment occurs at the
  CRT product rate of section 2.4) or private (P = |slot|). Of the 848 prime slots with t != 0, 754 are private
  (level 1: 407 of 481; level 2: 347 of 367).
- What remains for F2. At one base n0 and unboundedly many levels, a row with trivial private part and prime slot
  (aligned twin) or a row whose private part is a single prime. The tower decides the shared part (L83.12-L83.13,
  K82) and nothing about the private part's factors beyond their class.
- Next test on the object: the level map on the private part. For each prime factor d of the private part of a slot
  of level k, its level in the tower of n (read by n mod d, all levels; C7 puts it at one level at most), against the
  exact null of session 121 conditioned on d, split by level below k, above k, or no level. This is also the split of
  the session-121 row deficit (28 against 44.0) by level.

## 3. Laws (register)

- L83.1-L83.13 as in sections 2.1 and 2.3, all PROVED in LineSK83Free (20 theorems, 3 definitions).
- WRITTEN: the least rows q = 6 * 3^j -+ 1 are rows at a level <= j for every non-pin point of their group (from K81
  `twin_duality` with c = 1); gcd(slot, L_opp) = gcd(t, L_opp) and gcd(slot, L) = gcd(slot, 1 - 6t); the reduction
  of section 2.5.
- MEASURED: twin and other bases alike (P1-P4); aligned twin pairs at the CRT product (section 2.4); size bins
  (section 2.5).

## 4. Counterpoints and adjudications on the box choice

- Counterpoint: F2 asks more than the twin statement needs; F3 is the minimal quantifier.
- Adjudication: F3 keeps nothing of the tower (L83.5-L83.7), so the line's laws cannot act on it; every law in
  K50-K83 acts inside one tower, which is the setting of F2. F2 at one base gives the twin statement on the class
  3 | n' (L83.8). The line carries F2.
- Counterpoint: F2 at one fixed base could fail while F1 fails only at some bases.
- Adjudication: F1 is F2 at every base (L83.2), so any proof uniform in the base proves both; the conjecture needs one
  base.

## 5. Open items

- OPEN (the box): levelFree n for every base n >= 1 (one base suffices for the twin statement). Next test: the level
  map on the private part of the slots (section 2.5).
- OPEN: the row deficit of session 121 (28 against 44.0), split by level and leg of d; it is the same test.
- Closed here: the quantifier question (section 2.1); size forcing (section 2.5, FALSE AS STATED apart from S7).

## 6. Files

- Kernel: C:/dev/primes/proofs/LineSK83Free.lean (imports LineSK82Slot; 20 theorems, defs slotRow, levelFree,
  baseFree); audit session122_axioms.txt (1047 blocks, 0 sorryAx, 0 errors; K83: 17 on propext / Classical.choice /
  Quot.sound, 3 on fewer: tower_split, level_orbit, tower_three).
- Scripts: session122.py with session122_out.txt (the full table and P1-P8); session122b.py with
  session122b_out.txt (gcd identity, size bins, aligned pairs against the CRT product).