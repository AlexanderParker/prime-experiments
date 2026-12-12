# Session 139, line S: the floor stop as its own part

Child of S138 (the reach of the tower). The floor stop comes from S136 (the floor walk). Sessions 135 to 138 each
ended at a stop object (the sink height, the floor stop, the open gear, the odd part of a fixed square); all four sit
in the slot of a row. This session takes the slot in the window of a level with the base left out, builds the floor
stop there from the kernel, decides whether the four are one object, then puts the base back.

## 0. Record points applied

Applied to `session138.md` (sections 4.3, 7 (i), 9 L99.5, 10): base 2, - leg, J = {37} added to the level-1
single-gear list; L99.5 on the - leg at general j put in the kernel here (`pow_level_minus`); SL recorded as decided
(reproduced here, section 4, J).

## 1. Definitions

- Level k >= 1; N_k = 2 * 3^(k+1); F_k = N_k - 1 = 6 * 3^k - 1.
- A tower prime of level k: a prime r >= 5 with r = +-1 mod N_k. r* = r if r = 1 mod 6, -r if r = 5 mod 6; then
  r* = 1 mod N_k. Slot s = 2 - r*; s = 1 mod N_k (`mirror_slot_class`), s = 1 mod 6, so every prime factor of s is a
  gear (>= 5). s < 0 on side + (r = 1 mod N_k), s > 0 on side - (r = -1 mod N_k).
- The column of r: x with r* = 1 - 6x; its other member is 1 + 6x = s. The prime steps from the column go to the
  columns of the gears of s (the member r* is prime).
- The window of level k, base left out: the tower primes of level k below F_k^2.
- Kinds: twin (|s| prime); floor stop (s not prime, every gear of s below F_k); third kind (s not prime, some gear of s
  at or above F_k).
- The floor split of the slot: s = sigma A B, sigma = +-1, A the product (with multiplicity) of the gears of s below
  F_k, B the product of the gears at or above F_k. G_k(r) = the set of gears of A.

## 2. Pre-registration (written before the check script was run)

### 2.1 What K50-K99 decide

| statement | decided by K50-K99? |
|---|---|
| H1 (a) one kind each | by the definition; "one gear at or above F_k, not a tower prime" below F_k^2: from `slot_no_deep` (K97) and a size step not in the kernel |
| H1 (b) floor-stop slot: two or more gears, none +-1 mod N_k, classes multiply to sigma | `class_floor` (none +-1), `mirror_slot_class` (s = 1 mod N_k); the count of gears by the definition |
| H1 (c) inverse pairs | not in the kernel: the uniqueness of the inverse residue; `strike_p1` to `strike_p4` (K87) give the moves of a strike p m = N w - s (complement of the divisor, of the cofactor, reduction, exchange), not the pairing of two gears |
| H1 (d) level to level | by the definitions; the divisibility N_k \| N_(k+1) is a one-line step |
| H1 (e) the teeth | `strike_step` (K86: the tooth at level j + 1 is the tooth at level j at 3w), `tooth_return`, `strike_class` (K95, the period); the slot reading (one residue class m = +-g^(-1) mod N_k) and its lift not in the kernel |
| H2 | no; `floorStop` (K97) is on columns; its reading through the slot is not in the kernel |
| H3 (a) | yes: `side_cell`, `side_cell_eight`, `plus_cell`, `minus_cell`, `minus_leg_three` hold at every k |
| H3 (b) | yes as characters: K98 joint classes, `shadow_ls_plus`, `shadow_ls_minus` (K99) |
| H3 (c) | no |
| H4 | no |

### 2.2 Theory

- H1 (a). |s| <= r + 2. If s has two gears at or above F_k (with multiplicity) then |s| >= F_k^2; below F_k^2 this
  leaves only s = F_k^2 (r = F_k^2 - 2 prime and F_k prime), the one boundary case. A gear g >= F_k of a third-kind
  slot with g = +-1 mod N_k would make the cofactor +-1 mod N_k and not +-1, so |s| >= F_k^2 (`slot_no_deep`).
- H1 (b), (c). Every gear below F_k is prime to N_k and not +-1 mod N_k (`class_floor`). The gears of A B multiply to
  sigma mod N_k. For a gear g below F_k the numbers h in (0, N_k) with g h = 1 and g h = -1 mod N_k are unique, h+ and
  N_k - h+. A two-gear floor stop is s = sigma g h with h = h+ (sigma = +1) or h = N_k - h+ (sigma = -1).
- H1 (e). A gear g in the slot of a tower prime of level k: s = sigma g m with m = sigma g^(-1) mod N_k: in slot
  terms the two teeth of g are its two inverse classes, the same pairing as (c), one per side. From k to k + 1 the
  class of m modulo N_k splits into three classes modulo N_(k+1), and exactly one is the tooth of level k + 1 (g
  prime to 3).
- H2. One object, the floor split s = sigma A B of the slot. Twin: A = 1 and B prime. Floor stop: B = 1 and |s| not
  prime. Third kind: B != 1, s not prime (below F_k^2: B one gear, not a tower prime). The sink height: the steps
  above the floor from the row are the gears of B (a twin column among them is a sink one step up). The open gear: a
  gear that the laws of the base let into A. The odd part of a fixed square: a set J that the laws keep from lying in
  A all at once on a residue class. The floor stop of K97 read through the slot: floorStop k x iff the column is above
  the floor, s is not prime and every gear of s is below F_k.
- H3 (c). A twin slot is one prime >= F_k (`class_floor`), so no gear below F_k is in it: no closed cell of a base
  gear below F_k removes a twin slot. The shadow's single gears are not below F_k: base 6, + leg, level 1, J = {107};
  the tower prime 109 (side +, slot -107, the twin pair 107, 109) has (107 | 109) = (2 | 107) = -1, while the shadow
  needs (36 * 107 | r) = 1: the shadow removes the twin slot -107 from the + leg rows of level 1 at base 6. Predicted:
  the separating statement is FALSE AS STATED for K99, PROVED for the closed cells of K98. (Base 6 has the base
  gears 17, 19, not below F_1 = 17, so it is outside the hypothesis at level 1.) Inside the hypothesis: base 1 has
  no base gear (X^2 - 4 = 32), and its - leg shadow at level 1 is 6 * 19; the tower prime 17 (side -, slot 19, the
  twin pair 17, 19) has (114 | 17) = (2 | 17)(3 | 17)(19 | 17) = 1 * (-1) * 1 = -1: the shadow removes the twin slot 19
  from the - leg rows of level 1 at base 1. This is the refuting instance predicted inside the hypothesis.
- The window column. A tower prime of level k sits in a column x with 3^k | x (r* = 1 - 6x, r* = 1 mod N_k); its slot
  1 + 6x is the other member of the same column. So the slot is the partner member at the window column of K86 and
  K87, and the three kinds are the three states of the partner: prime (twin column), every gear below F_k (floor
  stop), a gear at or above F_k (third kind).
- The floor-cell stop. K87 `floor_cell` at level k - 1: (2 * 3^k - 1)(2 * 3^k + 1) = 4 * 9^k - 1. If r = 4 * 9^k + 1
  is prime, it is a tower prime of level k with slot -(2 * 3^k - 1)(2 * 3^k + 1), both factors below F_k: a floor stop
  at every level where 4 * 9^k + 1 is prime (k = 1: 37, slot -35; k = 3: 2917, slot -2915 = -5 * 11 * 53).
- H4 (ii). The shadow's set J at level k >= 2 has a gear at or above F_k at every base 1..12 (the F_k-rough part of
  y (3y -+ 1) is not a square), levels 2..6.

Added predictions (written before the run):

| id | statement | prediction | refuted if |
|---|---|---|---|
| C' | base 1, - leg, level 1, tower prime 17: removed by the shadow, slot 19 a twin slot, base 1 inside the hypothesis | removed | (114 \| 17) = 1 |
| FC | 4 * 9^k + 1 prime gives a floor stop of level k | k = 1, 3 in the windows; every such k a floor stop | one such k not a floor stop |
| J | the F_k-rough part of y (3y -+ 1) is not a square, bases 1..12, levels 2..6, both legs | 0 exceptions (no J inside the gears below F_k) | one base, level, leg with J below F_k |

### 2.3 Predictions

| id | statement | prediction | refuted if |
|---|---|---|---|
| K | `LineSK100Part` builds; the steps of H1 (a), (c), (d), (e), H2 (the floor read through the slot), H3 (c) (a prime slot has no gear below F_k) PROVED | 0 errors, no `sorryAx` | a statement here needs a changed hypothesis |
| W | the window counts twin / floor stop / third kind | k = 1: 12 / 4 / 3; k = 2: 16 / 12 / 15; k = 3: 28 / 32 / 47, 12 of the 32 with two gears | a count differs |
| A | third kind in the window: one gear >= F_k, exponent 1, not a tower prime; the boundary s = F_k^2 absent at k = 1, 2, 3 | 0 exceptions | one exception |
| P | every two-gear floor stop is sigma g h with h = h+ or N_k - h+ by the sign | 0 exceptions | one exception |
| D | transitions k to k + 1 for the tower primes of level k + 1 below F_k^2: twin stays twin, floor stop stays floor stop, third kind becomes floor stop iff its gears are below F_(k+1) | 0 breaks | one break |
| E | the slot tooth: for each gear g < F_k in a slot of the window, the cofactor m is sigma g^(-1) mod N_k, and at level k + 1 it is the one lift of the three | 0 exceptions | one exception |
| R | the rows in hand: every row is a tower prime of its level; kinds counted; a closed cell or class of K98, K99 holds no row | 0 rows in a closed cell or class | one row |
| C | H3 (c): K98 closed cells remove no twin slot; the shadow removes the twin slot -107 (r = 109) at base 6, + leg, level 1 | as stated | (107 \| 109) = 1 |
| X | H3 (d): of the level-1 floor stops 37, 53, 89, 127, base 3 removes 37 and 127 (gear 5, side +) on both legs and 53 on the + leg (gear 5, + leg); base 7 removes 53 on the - leg (gear 11); no other base removes a level-1 floor stop by a cell; at level 2 base 11 removes the side - floor stops holding 17 | as stated | a removal differs, or a removed slot is the slot of an actual row |

If W, A, P or D fail, the child is the piece that fails. If C fails (107 a square mod 109), the separating statement
is re-decided on the rows.

### 2.4 Added after the first check, before the second script (`session139c.py`) was run

The check of section 4 showed every floor-stop slot as a product of gears whose classes modulo N_k multiply to the sign.
Read in the group (Z/N_k)*/{+-1}, cyclic of order 3^k, a gear g below F_k has a depth d(g): the largest j with
g = +-1 mod N_j (so g is a tower prime of level d(g) and not of level d(g) + 1; d(g) <= k - 1 by `class_floor`).
The depth is the 3-adic valuation of the class of g in Z/3^k. A sum in Z/3^k whose least valuation is attained once
has that valuation, below k, and is not 0.

| id | statement | prediction | refuted if |
|---|---|---|---|
| DP | in every floor-stop slot of level k the least depth of its gears is attained by at least two gears counted with multiplicity | 0 exceptions, windows k = 1..4 | one slot with its least depth attained once |
| DT | the floor stops of least depth k - 1 are exactly the floor-cell stops (both gears among 2*3^k +- 1, 4*3^k +- 1 up to the factorization of those numbers) | as stated | a floor stop of least depth k - 1 outside the four families, or a floor-cell stop of smaller least depth |

### 2.5 Scorecard

| id | result |
|---|---|
| K | holds: `LineSK100Part`, 19 theorems, exit 0, empty log; audit K1..K100 1,377 theorems, 0 errors, 0 sorryAx |
| W | holds: 12 / 4 / 3, 16 / 12 / 15, 28 / 32 / 47; 12 of the 32 with two gears; every slot 1 mod N_k |
| A | one big gear of exponent 1, not a tower prime: 0 exceptions (3, 15, 47 slots). "Boundary absent at k = 1, 2, 3": FALSE AS STATED: k = 3, r = 25,919, slot 25,921 = F_3^2 = 7^2 * 23^2 (F_3 = 161 = 7 * 23 is no gear); it is a floor stop. H1 (a) stands |
| B, P | hold: 0 exceptions at k = 1, 2, 3 |
| FC | holds: every prime of the four families is a floor stop, k = 1..12, 0 exceptions |
| D | holds: 0 breaks, k = 1 to 2 and 2 to 3 |
| E | holds: 186 tests, 0 exceptions |
| R | holds: 177 rows, every row a tower prime of its level; twin 33 / floor stop 93 / third kind 51; no decided law fails at a row |
| C | holds: K98 laws remove no twin slot at a level where the base gears lie below F_k; the shadow removes twin slots (9 removals, all at level 1) |
| C' | holds: base 1, - leg, level 1: 17 removed by the shadow (J = {19}), slot 19 a twin slot |
| X | FALSE AS STATED in its last clause. The named removals hold (base 3: 37 and 127 on both legs, 53 on the + leg; base 7: 53 on the - leg; base 11, level 2: 593 on both legs). Not predicted: base 9 removes 89 on the - leg (X - 2 = 4 * 13, `minus_cell`: (2 \| 13) = -1 forces r = 3 mod 4, 89 = 1 mod 4) and base 5 removes 89 on the - leg (X - 2 = 4 * 7, a class through r mod 4) |
| J | FALSE AS STATED at level 2: base 1, - leg, J = {5, 7, 11, 17}; base 2, + leg, J = {7, 29, 47}, inside the gears below F_2 = 53. Levels 3..6: no base 1..12 has J inside the gears below F_k |
| DP | holds: 4, 12, 32, 66 floor stops (k = 1..4), 0 exceptions; third-kind slots (A times B): 0 exceptions |
| DT | FALSE AS STATED: k = 1, r = 127 (slot -5^3, three gears of depth 0 = k - 1) is outside the two-factor families; the floor cells 593, 1297 (k = 2), 2917 (k = 3), 52,973 (k = 4) have a composite floor number and least depth below k - 1 |

## 3. Kernel: `proofs/LineSK100Part.lean` (imports LineSK99Reach; 19 theorems)

| theorem | statement |
|---|---|
| `slot_member` | 2 - (1 - 6x) = 1 + 6x: the slot of a column is its other member |
| `above_iff` | aboveFloor k z iff F_k <= \|1 - 6z\| |
| `gear_col` | every p prime to 6 is \|1 - 6z\| for some z |
| `member_coprime_six` | the members 1 +- 6x are prime to 2 and 3 |
| `stop_iff` | floorStop k x iff above the floor, not a twin column, and every prime dividing a composite member is below F_k in absolute value |
| `prod_stop` | one member prime, the other a * b with 1 < \|a\|, \|b\| < F_k: a floor stop |
| `cell_stop` | 1 + 12 * 3^(2j+1) = 4 * 9^(j+1) + 1 prime: its column is a floor stop of level j + 1 |
| `two_big` | F <= \|a\|, F <= \|b\| give F^2 <= \|ab\| |
| `inv_unique`, `inv_eq`, `inv_flip`, `pair_sign` | the inverse class of a gear mod N is unique, equal inside (0, N), the other sign is N - h; a slot sigma g h = 1 mod N is a pair g h = sigma mod N |
| `level_down`, `floor_up`, `stop_up` | a tower prime of level k + 1 is one of level k; F_k < F_(k+1); a floor stop above the floor of level k + 1 is a floor stop there |
| `stop_neg` | floorStop k x gives floorStop k (-x) |
| `slot_step` | g \| 1 + N_(k+1) w iff g \| 1 + N_k (3w) |
| `twin_slot_gear` | a prime slot s = 1 mod N (N >= 3, s != 1) holds no prime below N - 1 |
| `pow_level_minus` | L99.5 on the - leg at every j |

Axioms: 10 on propext / Classical.choice / Quot.sound, 6 on propext / Quot.sound, 3 on propext only. Built with
`lake env lean --threads=1` from the kernel folder (111 s); object file written with `-o`.

## 4. The check (`session139b.py`, `session139b_out.txt`; `session139c.py`, `session139c_out.txt`)

### 4.1 The window of level 1 (full tables of levels 2 and 3 in the output)

| r | side | slot | kind |
|---|---|---|---|
| 17, 19, 71, 73, 107, 109, 179, 181, 197, 199, 269, 271 | -, +, -, +, -, +, -, +, -, +, -, + | 19, -17, 73, -71, 109, -107, 181, -179, 199, -197, 271, -269 | twin (12) |
| 37, 53, 89, 127 | +, -, -, + | -5 * 7, 5 * 11, 7 * 13, -5^3 | floor stop (4) |
| 163, 233, 251 | +, -, - | -7 * 23, 5 * 47, 11 * 23 | third kind (3) |

Counts: level 2: 16 / 12 / 15; level 3: 28 / 32 / 47 (12 floor stops with two gears). The record point's counts are
reproduced independently.

Two-gear floor stops as inverse pairs (g, h, sign): level 1: (5, 7, -), (5, 11, +), (7, 13, +) (the pair (5, 7, -),
r = 37, added on the record point of the session 140 brief); level 2: (5, 11, +), (7, 23, -),
(13, 29, -), (19, 37, +), (29, 41, +), (31, 47, -); level 3: (7, 23, -), (5, 97, -), (11, 59, +), (7, 139, +),
(31, 47, -), (13, 137, -), (43, 113, -), (53, 107, +), (71, 89, +), (97, 157, +), (103, 151, +), (137, 149, +). In
each, h = g^(-1) mod N_k for sign + and N_k - g^(-1) for sign -.

### 4.2 The floor-cell stops (FC)

The numbers +-1 mod N_(k-1) below F_k are four: 2 * 3^k -+ 1 and 4 * 3^k -+ 1 (the floor of level k - 1 and its
double). Their four products that are +-1 mod N_k are the identities of K87 `floor_cell`. Each prime among
4 * 9^k + 1, 16 * 9^k + 1, (2 * 3^k - 1)(4 * 3^k - 1) - 2, (2 * 3^k + 1)(4 * 3^k + 1) - 2 is a floor stop of level k:
k = 1: 37, 53, 89; k = 2: 593, 701, 1,297; k = 3: 2,917, 5,669; k = 4: 52,973; k = 5: 470,933; k = 6: 8,503,057;
k = 7: 19,131,877; k = 12: two. 0 exceptions. In the windows they are 3 of 4, 3 of 12, 2 of 32 floor stops.

### 4.3 Transitions (D) and the tooth (E)

From level 1 to 2 and 2 to 3, every tower prime of level k + 1 below F_k^2 keeps its kind or passes from the third kind
to the floor stop exactly when its big gear is below F_(k+1): 0 breaks. The cofactor of a slot gear is its inverse mod
N_k and its one lift mod N_(k+1): 186 tests, 0 exceptions. The teeth of gears 5 to 59 at levels 1..6 move by 3^(-1)
mod g at each level, returning after the least P with 3^P = +-1 mod g (the sign - swaps the two teeth, which are the
two sides).

### 4.4 H3 on the windows (X, C) and on the rows (R)

Table X of the output lists, for every base 1..12, level 1 and 2, and leg, the floor stops removed with the law, J and
cell or class, those left, and the removals by laws with J empty (a class of r alone, no slot gear). At every base,
level 2 and leg, floor stops are left (6 to 12 of the 12). Cells at level 1: base 3 (gear 5) removes 37, 127 on both
legs and 53 on the + leg; base 7 (gear 11) 53 on the - leg; base 9 (gear 13, `minus_cell`) 89 on the - leg; base 5
(gear 7, X - 2 = 4 * 7) 89 on the - leg as a class through r mod 4. Level 2: base 3 removes 53, 593, 1,297, 2,377,
2,647, 2,753 on the + leg; base 11 removes 593 on both legs; base 7 removes 53 (- leg) and 541 (both) by gear 11;
the rest are classes.

Table C: the twin slots removed by a law with J not empty: base 1, level 1 (19 by (X + 2) sh and (X + 2)(X - 2) sh on
the + leg, 17 by sh and (X - 2) sh on the - leg), base 6, level 1 (19, 109, 17, 107), base 11, level 1 (19): 9, all at
level 1. The + leg removals at base 1 come with the class law (X + 2 \| r) = (8 \| r) = 1 failing at 19. Inside the
hypothesis (base gears below F_k), no law without the shadow removes a twin slot.

Rows in hand: 177, all tower primes of their level; 33 twin, 93 floor stop, 51 third kind. The floor-stop rows with a
law decided by their slot and J not empty: base 3, row 53 (level 1, - leg; slot 5 * 11; every law), base 7, row 37
(level 1, + leg; slot -5 * 7; X - 2, sh, (X - 2) sh). No decided law fails at any row.

### 4.5 The shadow level by level (J) and SL

SL reproduced: the odd part outside the base gears is one gear below F_k only at level 1: base 3, - leg, gear 11
(J = {5, 11}) and base 7, + leg, gear 7 (J = {5, 7}); with (X +- 2) times the shadow also base 3 (X + 2) sh, J = {11},
and base 7 (X - 2) sh, J = {7}. None at levels 2..6. A gear of X of odd exponent is in J of the shadow at every level
1..6, every base (0 exceptions). J inside the gears below F_k: level 1 at bases 2, 3, 5, 7, 8; level 2 at bases 1
(- leg, {5, 7, 11, 17}) and 2 (+ leg, {7, 29, 47}); none at levels 3..6.

### 4.6 The depth of the slot gears (`session139c_out.txt`)

Least depth of the gears of a floor-stop slot, by level: k = 1: {0: 4}; k = 2: {0: 11, 1: 1}; k = 3: {0: 29, 1: 2,
2: 1}; k = 4: {0: 57, 1: 8, 2: 1}. The least depth is attained at least twice in all 114 floor stops and in all 192
third-kind slots. Least depth k - 1: 701 (19 * 37) at k = 2, 5,669 (53 * 107) at k = 3, both floor cells; 127 at
k = 1 (5^3); none at k = 4.

## 5. The statements

### H1, the level's table

(a) PROVED. Every tower prime of level k has exactly one kind (definition). Below F_k^2 a third-kind slot has one
gear at or above F_k, of exponent 1: two such gears give |s| >= F_k^2 (`two_big`), and |s| <= r + 2 leaves only
|s| = F_k^2 with F_k a prime gear; that gear is no tower prime of level k (`slot_no_deep`, K97: a gear +-1 mod N_k
with a cofactor other than +-1 needs |s| >= F_k^2). Check A: 0 exceptions; the one slot equal to F_k^2 in the windows
(k = 3) has F_3 = 7 * 23 and is a floor stop.
Record point (session 140 brief): the clause "one gear at or above F_k, of exponent 1, no tower prime of level k" holds
under the hypothesis |s| < F_k^2; the tower prime r < F_k^2 does not give it. Instance: k = 6, F_6 = 4,373 prime,
r = 4,373^2 - 2 = 19,123,127 prime, r = -1 mod N_6, r < F_6^2, slot 19,123,129 = 4,373^2: the gear F_6 = -1 mod N_6 is a
tower prime of level 6, of exponent 2. (For k = 1..400, F_k and F_k^2 - 2 are both prime only at k = 6, peer's check.)
H1 (a) is PROVED with the hypothesis |s| < F_k^2.

(b) PROVED. A floor-stop slot is not prime and not +-1, so it has two or more gears with multiplicity; none is +-1
mod N_k (`class_floor`, K97); their classes multiply to s = 1 mod N_k (`mirror_slot_class`, K75), that is to the sign
sigma of s when the gears are taken positive (`pair_sign` for two gears). Check B: 0 exceptions.

(c) PROVED (`inv_unique`, `inv_eq`, `inv_flip`, `pair_sign`, K100). For a gear g below F_k there is one h+ in
(0, N_k) with g h+ = 1 and one with g h = -1, namely N_k - h+; a two-gear floor stop is s = sigma g h with h = h+
(sigma = +1) or N_k - h+ (sigma = -1). What K87 gives: the maps P1 to P4 (`strike_p1` to `strike_p4`) carry a strike
p m = N w - s inside the cell {p, N - p} x {m, N - m}; with p, m below N this cell is exactly the two inverse pairs of
g = p, one per sign (C18's "one whole Klein cell per pair"). The uniqueness of the pair is the step K100 adds.

(d) PROVED. `level_down`: a tower prime of level k + 1 is one of level k; its slot 2 - r* is the same number. A twin
stays a twin (the slot is the same prime). A floor stop stays a floor stop (`stop_up`, with `floor_up`). A third-kind
slot becomes a floor stop exactly when its gears lie below F_(k+1) (definition with `floor_up`). Check D: 0 breaks.

(e) PROVED from K86 with `slot_step`. In the lattice of level k (columns x = 3^k w, members 1 -+ N_k w) a gear g lies
in the slot of the tower prime at member 1 - N_k w iff g | 1 + N_k w, that is w = -N_k^(-1) mod g, and in the slot of
the one at 1 + N_k w iff w = N_k^(-1) mod g: two teeth, one per side. The column w of level k + 1 is the column 3w of
level k (`strike_step`, `slot_step`), so each tooth is multiplied by 3^(-1) mod g per level and comes back after the
least P with 3^P = +-1 mod g, swapping the two sides when 3^P = -1 (`tooth_return`, K86; this P is the period of
K95, the order of 9 mod g). In the slot: the cofactor of g is g^(-1) mod N_k, and at level k + 1 the one lift of the three.

### H2, one object

The four stop objects are one object: the floor split of the slot. For a tower prime r of level k with slot s,
s = sigma A B with A the product of the gears below F_k and B the product of the gears at or above F_k; G_k(r) is the
set of gears of A. Hypotheses: r >= 5 prime, r = +-1 mod N_k; no size condition, except that "B is one gear" needs
|s| < F_k^2.
- The twin: A = 1, B prime. A prime slot holds no gear below F_k (`twin_slot_gear`, K100).
- The floor stop: B = 1 and s not prime. PROVED as `stop_iff` (K100): a column is a floor stop iff it is above the
  floor, not a twin column, and every prime of a composite member is below F_k; at the column of a tower prime the
  composite member is the slot.
- The third kind: B != 1, s not prime.
- The sink height (S135): the steps above the floor from the row's column go to the gears of B (`above_iff`: a column
  is above the floor iff its member is at least F_k). The sink height one step from the row is the largest twin column
  among the gears of B; it exists only when B != 1.
- The open gear (S137): a gear that no closed cell of the base keeps out of G_k(r), on a side or a leg.
- The odd part of a fixed square (S138): a set J; a law reaches the slot only when J lies among the gears of s, and
  reaches the floor stop only when J lies in G_k(r).
So the floor stop is the side B = 1 of the split, the sink height is B, and the open gear and the odd part of a fixed
square are what the base can say about A. WRITTEN as the assembly; the general steps are PROVED (`stop_iff`,
`above_iff`, `twin_slot_gear`, `class_floor`). Prior art in one line: St(M) of session 135 (L96.5) is the set of all
gears up to sqrt(M + 1) at a center; G_k(r) is its part below F_k on the slot member alone.

Found: the depth law (DP). For a gear g below F_k let d(g) be the largest j with g = +-1 mod N_j; d(g) <= k - 1. In
(Z/N_k)*/{+-1}, cyclic of order 3^k, d(g) is the 3-adic valuation of the class of g; a product that is 1 needs its
least valuation attained at least twice. So the gears of a floor-stop slot of level k are tower primes of levels below
k, and the shallowest level among them occurs at least twice (with multiplicity). WRITTEN (the ultrametric argument),
MEASURED (114 floor stops, 192 third-kind slots, k = 1..4, 0 exceptions). The floor-cell stops are the products of two
gears of depth k - 1 when the floor numbers are prime (701, 5,669); DT as stated is FALSE (127; composite floor
numbers).

### H3, the base put back

(a) PROVED in K98, at every level k (k is a free variable of `side_cell`, `side_cell_eight`, `side_cell_three`,
`plus_cell`, `minus_cell`, `minus_leg_three`): a closed cell (n, g, side) or (n, g, leg) removes every slot holding g
on that side or leg, or on that class of r mod 4 (`minus_cell`, `side_cell_three`).

(b) PROVED as characters (K98 `leg_plus`, `leg_minus`, `slot_ls`, `slot_one_four`, `slot_three_four`; K99
`shadow_ls_plus`, `shadow_ls_minus`): when the set J of a fixed square F lies among the gears of the slot, (F | r) is
fixed by the slot and r mod 24, and a mismatch with the law's value removes every slot holding all of J on the rows of
that class. Table X.

(c) The separating statement. First clause PROVED (`twin_slot_gear`): at a level where every base gear is below F_k, a
closed cell of K98 holds a base gear, which no prime slot of a tower prime of level k holds. Second clause FALSE AS
STATED: base 1 (X^2 - 4 = 32, no base gear), level 1, - leg: the shadow 6 * 19 removes the tower prime 17, whose slot
19 is a twin slot ((114 | 17) = -1). Restated and decided: a law removes a twin slot only when its J is one gear; for
K98 that gear is a base gear (below F_k under the hypothesis, so never); for the shadow it is a single gear of
y (3y -+ 1), which occurs at level 1 only among bases 1..12 (J has two or more gears at levels 2..6). MEASURED: 9 twin
removals, all at level 1. Reading (record point, session 140 brief): the restated statement holds in the slot-held
reading (a law removes a tower prime because all of J lies in the slot). In the direct reading (each law's character
(F | r) against its value, which reads the slot modulo every gear of J through (g | r) = ((2 - s) | g), with r mod 24)
the laws remove twin tower primes at every base: see (d).

(d) Table X has two readings (record point, session 140 brief).
- Slot-held reading (section 4.4 and the output): a law removes a tower prime when every gear of J divides the slot.
  At level 1 the cells reach the four floor stops at bases 3, 7, 9 (and 5 by a class); at level 2 every base leaves
  6 to 12 of the 12 floor stops on each leg.
- Direct reading (peer's check, reproduced in `session140b_out.txt`, section X2): for each tower prime of the window
  and each of the seven fixed squares, the character (F | r) against the law's value. Each base 1..12 and leg leaves
  0 to 6 of the 12 floor stops and 0 to 4 of the 16 twin tower primes at level 2, and 0 to 3 of the 4 floor stops and
  0 to 5 of the 12 twin tower primes at level 1. On the true rows of levels 1..6 among the 177: 1,029 tests, 0 failures.
  A gear g of J outside the slot still has its character read from the slot, (g | r) = (r* | g) = ((2 - s) | g); each
  law is a condition on the slot modulo the gears of J with r mod 24, and "the slot holds all of J" is the case
  s = 0 modulo each gear of J.

## 6. The mechanism

- The lattice. A tower prime of level k sits in a column x with 3^k | x, the lattice of level k; its slot is the
  other member of that column (`slot_member`). Both members are 1 mod N_k as signed numbers, both at least F_k in size
  (`member_floor`, K86). The three kinds are the three states of the partner member: prime, F_k-smooth, or holding one
  gear above the floor.
- Why the first step carries the floor and the second does not. The leg column is on the lattice of level k, and so
  is every row's column: the first step lands on a lattice column, whose members are at least F_k by class
  (`class_floor`). The second step goes to the column of a slot gear p. That column is on the lattice only when
  p = +-1 mod N_k (`deep_slot`, K97), and such a gear needs |s| >= F_k^2 (`slot_no_deep`). Every other gear's column is
  off the lattice: nothing keeps its members above the floor except the size of p itself (`above_iff`), and a gear
  below F_k lands below the floor.
- What K98 and K99 add at the second step: characters of r at the gears of fixed squares, read through the slot by
  reciprocity. They remove slots that hold all of a set J. They say nothing about the column of the second step.
- What a level does to the floor-stop slots. Going up one level keeps one tower prime in three (`level_down`), keeps
  every slot and every kind except the third kind that falls below the new floor (`stop_up`, `floor_up`), and moves
  each tooth by 3^(-1) mod g. The floor numbers of level k - 1 (2 * 3^k -+ 1, 4 * 3^k -+ 1) become gears below F_k,
  and their products that are +-1 mod N_k are floor stops whenever the partner is prime (`cell_stop`, FC). Every
  floor-stop slot is a product of tower primes of lower levels with the shallowest level at least twice (DP).
- The legs and the slot. The gears of the leg values are rows, at least F_k (`prime_floor`, K85). So no gear of
  either leg lies in a floor-stop slot, and none in a window third-kind slot (its big gear is no tower prime). Only
  a twin slot can be a row of a leg: that is alignment (K88 `aligned_iff`).

## 7. The converging question (H4)

No converging family. The candidates:
- (i) The closed cells. A base has at most three closed gears (C29). Each gear g has exactly two inverse partners mod
  N_k (H1 (c)), so a closed gear is in at most two two-gear floor-stop slots per level, plus the slots of three or more
  gears that hold it. MEASURED at levels 1, 2: every base and leg leaves floor stops (table X). The floor stops whose
  gears avoid the closed gears are untouched at every level.
- (ii) The shadow level by level. J at level k holds the gears of X of odd exponent at every level (v_g(T(x)) = v_g(x)
  for g | x, since x^2 - 3 = -3 mod g; 3y -+ 1 = -+1 mod g), plus the gears of T^(k-1)(X) / X and of 3y -+ 1. It lies
  inside the gears below F_k at levels 1 and 2 only (bases 1..12, levels 1..6): from level 3 the shadow reaches no
  floor-stop slot at these bases. J test FALSE AS STATED at level 2 (bases 1, 2), with no recurrence at 3..6.
- (iii) Depth carried to the second step. `deep_slot` puts the second step back on the lattice when the slot gear is
  +-1 mod N_k; `slot_no_deep` needs |s| >= F_k^2 for it. The kernel gives it at no row; in the windows k = 1..4 no slot
  gear is deep (check A). Record point (session 140 brief): at k = 6, r = 19,123,127 (r < F_6^2, slot F_6^2 = 4,373^2)
  the second step returns to the lattice of level 6, at the column 729 of the gear 4,373, whose other member is
  4,375 = 5^4 * 7.
- (iv) The mirror. The twin kind is closed under the mirror (`sink_neg`, K96: both members prime, each the other's
  slot). The floor stop as a column is mirror-symmetric too (`stop_neg`); the floor-stop tower prime's slot is
  composite, so the mirror of the tower prime is no tower prime. For the two legs of one level, `opposite_slot` (K82)
  puts a gear d of the opposite leg value in the slot of a row iff d divides the cofactor's column t; every such d is
  a row, at least F_k, so it never lies in a floor-stop slot. The two legs meet the slot only at twin slots.

The exact object that stops it: **the depth profile of the floor-stop slot**, G_k(r) read by depth. Its gears are tower
primes of levels below k, the shallowest level at least twice (DP); the laws of K98 and K99 reach it only through a
complete J; the fixed J's are the base gears (at most three, each in two inverse pairs per level) and the shadow's
J (inside the floor at levels 1 and 2 only). What remains for floorFree n: unchanged; at unboundedly many levels a
row whose slot is not a floor stop and whose walk reaches a twin column above the floor. What remains for the box:
unchanged.

**Next test: DL, the depth law in the kernel and on the rows.** Statement: for a tower prime r of level k, the gears
g_i of its slot (with multiplicity), d_i their depths: the least d_i is attained at least twice; and a row of a base n
at level k with a floor-stop slot has a slot gear of depth d for each depth d that occurs, paired by the tower of that
lower level (each gear of depth d is a tower prime of level d, a row of 2 * 3^d base classes modulo itself). Pre-register:
the kernel statement in (Z/N_k)* through the 3-adic valuation (prediction: PROVED); on the rows in hand, the depth
profile of the 93 floor-stop rows and whether a row's slot gear of depth d is a row of the same base at level d
(prediction: no fixed relation; refuted by a fixed relation at every floor-stop row, which would make the floor stop
recursive in the base's own tower). The child, if refuted: the recursion of the floor stop through the base's lower
levels.

## 8. Counterpoints and adjudications

1. Counterpoint: H1 is a restatement of the record (sessions 125, 126, 134, 135, 136). Adjudication: yes for (a), (b),
   (d), (e) as facts; the brief asked for them in one place. New in the kernel: `stop_iff` (the floor stop read through
   the slot), the uniqueness of the inverse pair, `stop_up`, `twin_slot_gear`, `cell_stop`.
2. Counterpoint: the separating statement fails only through the shadow at level 1, so it holds "in substance".
   Adjudication: as stated it is FALSE (base 1, - leg, r = 17); the restated form (a law removes a twin slot only
   through a one-gear J) is what holds, MEASURED at levels 1..3.
3. Counterpoint: X failed on a clause about which bases remove level-1 floor stops by a cell; this is bookkeeping.
   Adjudication: the failure is informative: `minus_cell` and the g = 3 mod 4 cells remove a class of r mod 4 and
   reach floor stops the side cells miss (base 9 at 89, base 5 at 89). Recorded as FALSE AS STATED.
4. Counterpoint: J inside the floor at level 2 (bases 1, 2) opens the shadow's reach to floor stops above level 1.
   Adjudication: the J's there ({5, 7, 11, 17}, product 6,545; {7, 29, 47}, product 9,541) exceed F_2^2 = 2,809, so they
   reach no window slot; they reach floor-stop rows above the window. No such J at levels 3..6.
5. Counterpoint: DP is a counting fact about valuations. Adjudication: it is a construction fact: the slot's gears are
   tower primes of lower levels, and the group of classes is the cyclic group of the tower; the pairing is forced by
   the tower's filtration, as the pairing of H1 (c) is forced by the inverse.

## 9. Laws

- **L100.1 (the slot is the partner).** The slot of a tower prime of level k is the other member of its lattice
  column; the three kinds are the three states of that member. PROVED (`slot_member`, `member_floor`, `class_floor`).
- **L100.2 (the floor stop read through the slot).** floorStop k x iff above the floor, not twin, and every prime of a
  composite member below F_k. PROVED (`stop_iff`, `above_iff`, `gear_col`).
- **L100.3 (the inverse pair).** A two-gear floor-stop slot is sigma g h with h the inverse of g mod N_k for sigma = +,
  N_k minus it for sigma = -; unique. PROVED (`inv_unique`, `inv_eq`, `inv_flip`, `pair_sign`).
- **L100.4 (level to level).** One tower prime in three goes up; slots and kinds are kept; a floor stop stays a floor
  stop; a third-kind slot becomes one when its gears fall below F_(k+1); teeth move by 3^(-1). PROVED (`level_down`,
  `floor_up`, `stop_up`, `slot_step`; K86 `strike_step`, `tooth_return`).
- **L100.5 (the floor-cell stop).** 4 * 9^k + 1 prime gives a floor stop of level k with slot -(2 * 3^k - 1)(2 * 3^k + 1).
  PROVED (`cell_stop`, `prod_stop`); the other three families MEASURED (k = 1..12, 0 exceptions).
- **L100.6 (twin slots and cells).** A prime slot of level k holds no gear below F_k. PROVED (`twin_slot_gear`). The
  separating statement FALSE AS STATED (base 1, - leg, level 1, r = 17).
- **L100.7 (one object).** The four stop objects of sessions 135 to 138 are the floor split s = sigma A B of the slot.
  WRITTEN, with L100.1, L100.2, L100.6 PROVED.
- **L100.8 (the depth law, DP).** The least depth among the gears of a slot is attained at least twice. WRITTEN,
  MEASURED (k = 1..4, 306 slots, 0 exceptions).
- **L100.9 (the legs miss the floor).** No gear of a leg value of level k lies in a floor-stop slot of level k. PROVED
  from `prime_floor` (K85) and the definition (WRITTEN as the one-line assembly).
- **L99.5, - leg.** PROVED (`pow_level_minus`). Record point (session 140 brief): in `pow_level` and
  `pow_level_minus` the terms y^(3^j) cancel and the conclusion is the hypothesis rearranged; they define the
  polynomial z^(3^j) - T^j(z) -+ 1. The content of L99.5 (that this polynomial is a 3^j-th power class at the row) is
  `pow_class` (K99).
- **DL, second half (session 140 brief, decided by primes-ce; reproduced in `session140b_out.txt`).** On the 93
  floor-stop rows, a slot gear g of depth d that is a row of the same base at level d (g | T^d(6n) -+ 1; at d = 0,
  g | 6n -+ 1): 45 gears (depth 0: 34, 1: 8, 2: 3); not: 163 (141, 20, 2). Per row: all gears 2, some 36, none 55. No
  fixed relation, as predicted. DECIDED.

## 10. Open items

- floorFree n for every n >= 1. OPEN; next test DL (section 7).
- L100.7 and L100.8 in the kernel (L100.8 through the valuation in (Z/N_k)*/{+-1}). OPEN.
- From session 138: L99.3 for every a, L99.6 on side -, L99.8 (the converse), L99.10. WRITTEN.
- The shadow's J inside the floor at level 2 (bases 1, 2): the floor-stop rows above the window that hold all of J.
  OPEN, measurement.

## 11. Files

- `work/S/session139.md` (this record); `work/S/session139b.py`, `session139b_out.txt` (W, A, B, P, FC, D, E, X, C, J,
  R); `work/S/session139c.py`, `session139c_out.txt` (DP, DT); `work/S/session139_axioms.txt`.
- `C:/dev/primes/proofs/LineSK100Part.lean` and its object file.
