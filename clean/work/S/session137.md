# Session 137, line S: the slot law

Parent: S136, the floor walk (`session136.md`). Session 136 named the stop object of the floor walk: the smooth slot
of a tower prime, a row whose slot is a product of gears below F_k. This session takes the slot of a tower row one gear
at a time and asks which gears the construction keeps out of it, on which side, at every base.

## 0. Record points from the check of session 136

Applied to `session136.md` (section 12): node counts by signed column; LW FALSE AS STATED with six instances; floorSink
n k fails at (k, n) = (1, 34), (1, 2600), (2, 11) (trees in section 4.3 below); the F3 (b) sentence on gears below the
floor FALSE AS STATED (base 3, gear 5, side +); `deep_slot` holds by its first case; the stop primes 223, 97, 79.

## 1. Definitions

- Base n >= 1, X = 6n. A row of level k is a prime r >= 5 dividing a leg T^k(X) - 1 or T^k(X) + 1. Its leg is + for
  T^k(X) + 1 and - for T^k(X) - 1 (one leg and one level per row, `row_once`, K90).
- Side: + when r = 1 mod 6, - when r = 5 mod 6; e = +1 or -1 accordingly. Signed value r* = e r = 1 - 6z, z the column.
  Slot s = 2 - r*.
- A gear g (a prime >= 5) sits in the slot of r when g | s, that is when r* = 2 mod g.
- A cell (n, g, side) is closed when no row of base n on that side, at any level, has g in its slot. A leg cell
  (n, g, leg) is the same with the leg in place of the side.
- A base gear of n is a prime g >= 5 dividing X^2 - 4 = (X + 2)(X - 2) = 4 (3n + 1)(3n - 1).
- (a | r) is the quadratic character (Legendre symbol) of a at the prime r; chi4(m) = (-1)^((m - 1)/2) for odd m.

## 2. Pre-registration

### 2.1 Theory

The tower keeps X + 2 and X - 2 up to squares. From T(x) + 2 = (x + 2)(x - 1)^2 and T(x) - 2 = (x - 2)(x + 1)^2 (K37):
T^k(X) + 2 = (X + 2) W^2 and T^k(X) - 2 = (X - 2) V^2. A row reads the leg value: on the + leg, T^k(X) = -1 mod r,
so T^k(X) + 2 = 1 and T^k(X) - 2 = -3; on the - leg, T^k(X) = 1, so they are 3 and -1. Hence **the leg law**:

| leg | (X + 2 \| r) | (X - 2 \| r) |
|---|---|---|
| + | 1 | (-3 \| r) |
| - | (3 \| r) | (-1 \| r) |

Its product is the side law (X^2 - 4 \| r) = (-3 \| r) (K61 `gate_character`, K93 `side_clear`); the leg law is finer.
With (-3 \| r) = e and (3 \| r) = chi4(r*), the four values are fixed by the leg, the side and r* mod 4.

A gear g in the slot fixes r* = 2 mod g, so (r* \| g) = (2 \| g), and reciprocity gives **the slot law**:
(g \| r) = (2 \| g) when g = 1 mod 4, and (g \| r) = (2 \| g) chi4(r*) when g = 3 mod 4.

Where a base number (X^2 - 4, X + 2 or X - 2) is one gear g times a square, the two laws meet on (g \| r) and close
cells. Several gears to odd powers: the laws fix only the product of their characters, so they close joint classes
(several gears in the slot at once, with r mod 4 or mod 8 when 2 enters), not single cells. A gear to an even power is
a square and closes nothing. A gear that does not divide X^2 - 4 enters no character the tower fixes.

### 2.2 Statements, with what K50 to K97 already decide

| # | statement | K50-K97 |
|---|---|---|
| G1 | the leg law; the slot law; the closed cells where a base number is one gear times a square | the side law only: `gate_character` (K61), `side_clear` (K93): (X^2 - 4 \| r) = 1 iff r = 1 mod 3. `split_iff_square` (K61): the same as the Frobenius test. `row_three` (K95): r \| (X^2 - 4) tdr^2 + 3 * 9^k, the same law as a divisibility. `half_ls`, `two_gear_ls` (K71, K72): the separate characters of 3n + 1 and 3n - 1 at gears q = 6 * 2 * 3^a +- 1 only. `slot_return` (K84): a gear in the slot sees the tower return to 12t - 1. `slot_free` (K82): the base is free modulo any gear coprime to a second modulus. None carries the side law into the slot; the leg law is new |
| G2 | no law in K50-K97 closes a cell (n, g, side) with g not dividing X^2 - 4 | `slot_free`, `crt_free` (K80) free the base, not the rows of one base; `class_free` (K95) speaks of rays; `tower_return`, `hand_return`, `slot_return` (K84) give periodic returns of the tower mod g, no condition on r mod g. Not decided |
| G3 | the floor-stop row under the slot law | F3 (c) of session 136 (WRITTEN); the closed cells are new |
| G4 | the second step: what binds a prime p >= F_k of a slot | `opposite_slot` (K82): p \| the opposite leg iff p \| t (t the cofactor's column); `slot_return` (K84): T^(k + jP)(X) = 12t - 1 mod p; nothing on 2 - p* |

### 2.3 Predictions

Written after the kernel file `LineSK98Slot` was built (the laws of G1 are proved there); the check below tests them
on rows and tests what the laws leave open.

- C1. Bases n = 1..12, rows below 3,000,000 at levels 1..14 (iterating T modulo r): between 5 and 30 rows per base.
- C2 (leg law and slot law on every row). 0 exceptions to the four characters; for every gear g = 5..23 in the slot of
  a row, (g \| r) as the slot law says: 0 exceptions.
- C3 (closed cells, predicted from the bases):

| n | X - 2 | X + 2 | X^2 - 4 square class | predicted closed |
|---|---|---|---|---|
| 1 | 4 = 2^2 | 8 = 2 * 2^2 | 2 | whole base: every + leg row on side +, every - leg row = 1 mod 4 |
| 2 | 10 | 14 | 35 | none single |
| 3 | 16 = 4^2 | 20 = 5 * 2^2 | 5 | side cell (3, 5, +); leg cell (3, 5, + leg); whole base as n = 1 |
| 4 | 22 | 26 | 143 | none single |
| 5 | 28 = 7 * 2^2 | 32 = 2 * 4^2 | 14 | gear 7: - leg rows with 7 in the slot on side +; + leg rows with 7 in the slot = 1 mod 4 |
| 6 | 34 | 38 | 323 | none single |
| 7 | 40 | 44 = 11 * 2^2 | 110 | leg cell (7, 11, - leg); + leg rows with 11 in the slot have r* = 3 mod 4 |
| 8 | 46 | 50 = 2 * 5^2 | 23 | gear 23: rows with 23 in the slot = 1 mod 4 |
| 9 | 52 = 13 * 2^2 | 56 | 182 | gear 13: + leg rows with 13 in the slot on side -; - leg rows with 13 in the slot = 3 mod 4 |
| 10 | 58 | 62 | 899 | none single |
| 11 | 64 = 8^2 | 68 = 17 * 2^2 | 17 | side cell (11, 17, -); whole base as n = 1 |
| 12 | 70 | 74 | 1295 | none single |

  The test fails if a predicted closed cell or class holds a row.
- C4. No floor-stop row of session 136, and none of the three trees of the record (n = 34, 2600 at level 1; n = 11 at
  level 2), has a gear of a closed cell of its base in its slot.
- C5 (G2). Every closed cell is a base-gear cell given by G1. A check cannot show a cell closed: a cell with no row in
  it, not predicted closed, shows nothing at this size (about 5 to 30 rows per base split over two sides and 7 gears,
  each gear taking about 1/(g - 1) of the rows of a side), and only a law can close it. What would refute C5: a law
  closing a cell of a gear that does not divide X^2 - 4. The check looks for one candidate: the characters
  (T^j(X) + 1 \| r) and (T^j(X) - 1 \| r) for rows of level k > j (a lower leg read at a higher row). Prediction: each
  takes both values within each class (leg, side, r mod 4) that has 8 rows or more. Refuted (and a new law opened) if
  one is constant on such a class.

### 2.4 Refutation and the next child

- C2 fails by one row against a character. C3 fails by one row in a predicted closed cell or class. C4 fails by one
  floor-stop row with a closed-cell gear in its slot. C5 fails by a constant lower-leg character on a class of 8 rows
  or more; then the child is that character as a law.

### 2.5 Scorecard (filled in section 4)

| item | prediction | result |
|---|---|---|
| K | the leg law, the slot law and the cells PROVED in `LineSK98Slot` | held: 21 theorems, 0 errors, no `sorryAx` |
| C1 | 5 to 30 rows per base | held: 11 to 20 (177 rows) |
| C2 | 0 exceptions | held: leg law 0 of 177 rows; slot law 0 of 352 (row, gear) pairs, every prime factor >= 5 of every slot |
| C3 | the predicted cells and classes empty | held: closed cells found exactly as predicted, (3, 5, +), (11, 17, -), leg cells (3, 5, +), (7, 11, -); 0 rows with a gear 5..23 outside its allowed classes |
| C4 | 0 floor-stop rows with a closed-cell gear | held: 22 floor-stop rows (26 trees), 0 |
| C5 | lower-leg characters not constant on classes of 8 or more rows | held: 0 constant classes |

## 3. Kernel: `proofs/LineSK98Slot.lean`

Imports `LineSK97Floor` and `Mathlib.NumberTheory.LegendreSymbol.JacobiSymbol`; inside `namespace LineS`; 335 lines,
21 theorems. Built with `lake env lean --threads=1 -o .lake/build/lib/lean/LineSK98Slot.olean LineSK98Slot.lean`:
exit 0, no output. Audit `session137_axioms.txt` (through K98): 1327 blocks, 0 errors, `sorryAx` 0; the new file: 19
theorems on `propext, Quot.sound, Classical.choice`, 2 on `propext, Quot.sound` (`tower_add_two`, `tower_sub_two`).
Mathlib names used, found by search: `legendreSym.quadratic_reciprocity_one_mod_four`,
`legendreSym.quadratic_reciprocity_three_mod_four`, `legendreSym.at_two`, `legendreSym.at_neg_one`,
`legendreSym.at_one`, `legendreSym.at_zero`, `legendreSym.mul`, `legendreSym.sq_one`, `legendreSym.sq_one'`,
`legendreSym.eq_one_iff`, `legendreSym.eq_one_or_neg_one`, `ZMod.χ₄_nat_one_mod_four`, `ZMod.χ₄_nat_three_mod_four`,
`ZMod.χ₈_nat_eq_if_mod_eight`, `ZMod.intCast_eq_intCast_iff_dvd_sub`, `ZMod.intCast_zmod_eq_zero_iff_dvd`.

| name | statement |
|---|---|
| `tower_add_two`, `tower_sub_two` | T^k(X) + 2 = (X + 2) W^2 and T^k(X) - 2 = (X - 2) V^2 for integers W, V |
| `ls_congr` | p \| a - b gives (a \| p) = (b \| p) |
| `ls_square` | p not dividing W gives (a W^2 \| p) = (a \| p) |
| `leg_plus` | a prime p >= 5 dividing T^k(X) + 1 has (X + 2 \| p) = 1 and (X - 2 \| p) = (-3 \| p) |
| `leg_minus` | a prime p >= 5 dividing T^k(X) - 1 has (X + 2 \| p) = (3 \| p) and (X - 2 \| p) = (-1 \| p) |
| `side_law` | every row: (X^2 - 4 \| p) = (-3 \| p) |
| `slot_ls` | g \| 2 - e p (e = +-1) gives (p \| g) = (2 \| g)(e \| g) |
| `slot_one_four` | g = 1 mod 4, g \| 2 - e r: (g \| r) = (2 \| g) |
| `slot_three_four` | g = 3 mod 4, g \| 2 - e r: (g \| r) = e (2 \| g)(-1 \| r) |
| `three_char` | r >= 5 prime, e its side sign: (3 \| r) = e (-1 \| r) |
| `neg_one_sq` | (-1 \| r)^2 = 1 |
| `two_eight` | g = 1 mod 4: (2 \| g) = 1 if g = 1 mod 8, -1 if g = 5 mod 8 |
| `side_cell` | X = 6n, X^2 - 4 = g c^2, g = 1 mod 4, r a row with g \| 2 - e r: r = 1 mod 3 iff (2 \| g) = 1 |
| `side_cell_eight` | the same: g = 5 mod 8 gives side - (r = 2 mod 3), g = 1 mod 8 gives side + |
| `side_cell_three` | X^2 - 4 = g c^2, g = 3 mod 4, e the side sign: (2 \| g)(-1 \| r) = 1 for every row with g in its slot |
| `plus_cell` | X + 2 = g c^2, g = 1 mod 4, r a row of the leg T^k(X) + 1 with g in its slot: (2 \| g) = 1 |
| `minus_cell` | X - 2 = g c^2, g = 1 mod 4, r a row of the leg T^k(X) - 1 with g in its slot: (2 \| g) = (-1 \| r) |
| `minus_leg_three` | X + 2 = g c^2, g = 3 mod 8: no row of the leg T^k(X) - 1 has g in its slot |
| `base_three_cell` | base 3 (X^2 - 4 = 5 * 8^2): every row with 5 in its slot is on side - |
| `base_eleven_cell` | base 11 (X^2 - 4 = 17 * 16^2): every row with 17 in its slot is on side + |

## 4. The check

### 4.1 Rows of bases 1..12 (`session137b.py`, `session137b_out.txt`)

Every row below 3,000,000 at levels 1..14 is printed in `session137b_out.txt` with its level, leg, side, r mod 8, slot
factored completely, and the two characters. Rows per base: 12, 16, 14, 16, 15, 18, 13, 20, 12, 17, 11, 13 (177).
Rows with gear g in the slot, side + / side - (the leg split and the allowed classes per gear are in the output):

| n | 5 | 7 | 11 | 13 | 17 | 19 | 23 |
|---|---|---|---|---|---|---|---|
| 1 | 3/3 | 2/2 | 0/2 | 0/1 | 0/1 | 1/0 | 0/0 |
| 2 | 2/3 | 1/2 | 1/2 | 0/2 | 1/0 | 2/0 | 1/0 |
| 3 | **0**/3 | 1/1 | 0/1 | 0/0 | 1/0 | 0/0 | 1/0 |
| 4 | 2/1 | 2/0 | 1/1 | 0/1 | 0/1 | 0/1 | 1/0 |
| 5 | 2/2 | 2/0 | 1/2 | 1/1 | 0/0 | 0/1 | 1/1 |
| 6 | 3/3 | 1/2 | 1/2 | 0/2 | 0/0 | 0/1 | 1/0 |
| 7 | 4/1 | 1/1 | 0/1 | 0/0 | 1/1 | 0/0 | 0/0 |
| 8 | 2/5 | 2/2 | 0/4 | 0/1 | 1/0 | 3/2 | 0/0 |
| 9 | 3/1 | 0/1 | 1/1 | 1/1 | 2/0 | 1/1 | 1/0 |
| 10 | 8/3 | 3/1 | 1/1 | 1/0 | 2/0 | 0/0 | 1/0 |
| 11 | 2/0 | 0/0 | 1/1 | 2/0 | 1/**0** | 0/2 | 1/0 |
| 12 | 0/2 | 0/1 | 1/1 | 0/1 | 0/0 | 0/1 | 0/0 |

- Closed cells, predicted and found empty (bold): (3, 5, +), (11, 17, -); leg cells (3, 5, + leg) (all 3 rows with 5
  in the slot are on the - leg) and (7, 11, - leg) (the one row with 11 in the slot, 1456541, is on the + leg with r* = 3 mod 4, as predicted).
- The other empty cells (for example (12, 5, +), (7, 13, both)) are not predicted closed and show nothing at this
  size; no law closes them.
- Base 3 in full: the rows with 5 in the slot are 53, 4373, 2716253, all on the - leg, side -, r = 5 mod 8 (= 1 mod 4).
  Every + leg row of base 3 is on side + (8 of 8); every - leg row is 1 mod 4 (6 of 6): the whole-base law of
  X - 2 = 16 = 4^2.

### 4.2 Lower-leg characters

For the rows of level k >= 2 and j = 0..k-1, (T^j(X) + 1 \| r) and (T^j(X) - 1 \| r) by class (leg, side, r mod 4,
k - j, sign): every class with 8 or more rows takes both values (0 constant classes; the counts are in the output).
The tower fixes the characters of X + 2 and X - 2 at its rows and no character of a lower leg.

### 4.3 The three trees of the record, LW, and the floor-stop rows (`session137c.py`, `session137c_out.txt`)

All legs factored completely (0 capped). The three trees where floorSink fails:

- k = 1, n = 34 (F_1 = 17). Legs 8489051 = 397 * 21383 and 8489053 prime. Leg column 1414842; to column 3564 (21383
  prime; 21385 = 5 * 7 * 13 * 47), then column 8 (47; 49 = 7^2): floor stop; to column -66 (397; 395 = 5 * 79), then
  column -13 (79; 77 = 7 * 11): floor stop. No twin column.
- k = 1, n = 2600. Legs 3796415953199 = 53 * 6841 * 10470763 and 3796415953201 = 37 * 102605836573. Ends: columns 4
  (23; 25 = 5^2), -6 (37; 35 = 5 * 7), 9 (53; 55 = 5 * 11), 15 (89; 91 = 7 * 13), -21 (127; 125 = 5^3); all floor
  stops, reached through columns -17100972762, 19236190, -1038, 80, -441, -1745127, -1140, 163 (tree in the output).
- k = 2, n = 11 (F_2 = 53). Legs 23713617371845697 = 3814561 * 6216604577 and 23713617371845699 prime. Ends: column 22
  (131; 133 = 7 * 19) through 1036100763, -10681451, -49681, -9936, -1987; column -16 (97; 95 = 5 * 19) through
  1036100763; column 90823 (544937; 544939 = 19 * 23 * 29 * 43) through -635760. No twin column.

LW ends at a floor stop at the six trees of the record, (1, 2), (1, 8), (2, 3), (2, 5), (2, 7), (2, 9), and at the
three new trees: 9 of 26. The 22 floor-stop rows of the 26 trees: 0 with a gear of its slot outside the classes the
laws allow (C4).

## 5. The statements

### G1, the side law in the slot

What K50-K97 give: the side law (X^2 - 4 \| r) = 1 iff r = 1 mod 3, at every row (`gate_character`, `side_clear`,
`split_iff_square`; `row_three` as a divisibility). The base numbers 3n + 1 and 3n - 1 read apart only at the gears
q = 6 * 2 * 3^a +- 1 (`two_gear_ls`, `half_ls`). The slot condition r* = 2 mod g (`slot_return`). Nothing carried the
side into the slot.

PROVED (K98):
- The leg law (`leg_plus`, `leg_minus`): every row reads X + 2 and X - 2 by its leg, as in the table of section 2.1.
  The side law is its product (`side_law`).
- The slot law (`slot_one_four`, `slot_three_four`): a gear g in the slot of r has (g \| r) = (2 \| g), times
  chi4(r*) when g = 3 mod 4.
- The cells. Write X + 2 = A a^2 and X - 2 = B b^2 with A, B square-free (A B is the square-free part of X^2 - 4, up to
  the factor 2 they share).
  - One gear to an odd power in X^2 - 4, the rest a square (X^2 - 4 = g c^2; the Pell equation 9n^2 - g d^2 = 1): for
    g = 1 mod 4 a single side cell closes, side + when g = 5 mod 8 and side - when g = 1 mod 8 (`side_cell`,
    `side_cell_eight`); base 3 (g = 5) and base 11 (g = 17) are the two cases of the record (`base_three_cell`,
    `base_eleven_cell`). For g = 3 mod 4 the cell is closed jointly with r mod 4: (2 \| g)(-1 \| r) = 1
    (`side_cell_three`; base 8, g = 23: every row with 23 in the slot is 1 mod 4).
  - One gear in X + 2 or in X - 2 (A or B is g or 2g): leg cells and leg classes. X + 2 = g c^2: g = 5 mod 8 closes the
    + leg (`plus_cell`; base 3), g = 3 mod 8 closes the - leg (`minus_leg_three`; base 7, g = 11). X - 2 = g c^2,
    g = 1 mod 4: the - leg rows with g in the slot have (-1 \| r) = (2 \| g) (`minus_cell`; base 9, g = 13: r = 3 mod
    4), and the + leg rows have side (2 \| g) (WRITTEN from `leg_plus` and `slot_one_four`; base 9: side -).
  - A or B = 1 (X - 2 or X + 2 a square, or twice a square): a whole-base law with no gear. X - 2 a square (n = 1, 3,
    11): every + leg row is on side +, every - leg row is 1 mod 4.
  - Several gears to odd powers in A (or B): the laws fix the product of their characters; a single gear in the slot
    fixes its own character only, so the cell stays open; the class "all of them in the slot" (with r mod 8 when 2
    divides A) is fixed. Joint classes only.
  - A gear to an even power: a square; nothing.
- In the general form: a row r with gear g in its slot lies in the classes (leg, side, r mod 8) where the slot value
  (g \| r) agrees with the leg law on X + 2 and X - 2, for those of the two numbers whose odd square-free part is 1 or g;
  the script's `allowed` is this rule; 0 exceptions on 352 pairs.

### G2, the gears that are not base gears

No law in K50-K98 closes a cell of a gear g not dividing X^2 - 4. `slot_free` and `crt_free` move the base, not the
rows of one base; `tower_return`, `hand_return`, `slot_return` give returns of the tower modulo g, which put no
condition on r mod g; `class_free` is a ray law. The tower fixes the characters of X + 2, X - 2 (and with them of -1,
2, 3 through the side and r mod 8) at its rows, and the check finds no fixed character of a lower leg (4.2). The
statement "every closed cell is a base-gear cell given by G1" stands as WRITTEN for the laws in hand; a check cannot
prove a cell closed, and no empty cell outside G1 is read as closed.

### G3, the floor-stop row under the slot law

F3 (c) restated: a floor-stop row has s = +-(g_1 ... g_j), each g_i < F_k, the product in the class of the sign modulo
N_k, and now each g_i with (g_i \| r) as the slot law says, every g_i outside the closed cells and classes of the base.
For each side, at every base and level, the laws leave floor-stop rows possible (WRITTEN): a base closes single cells
for at most two gears (one from X + 2, one from X - 2) and a side cell for at most one, while every level k >= 1 has at
least four gears below F_k (5, 7, 11, 13); a power of one open gear, s = g^a with a a multiple of the order of g modulo
N_k and the sign chosen, meets the class condition and any condition on r mod 4 or mod 8 (r* = 2 - s). Whether such
an s is the slot of an actual row of the leg is not fixed by these laws.

A row in neither a twin column nor a floor stop gives one prime step above the floor (to a prime p >= F_k of its
slot) and, by `floor_end`, a floor walk from there that ends at a twin column or a floor stop. It does not give
floorSink: base 34, level 1, row 21383 (slot 5 * 7 * 13 * 47) steps to 47 and ends at the floor stop 47 / 49.

### G4, the second step

A prime p >= F_k dividing the slot s of a row r is bound to the base through r only:
- r* = 2 mod p, and (p \| r) by the slot law (K98);
- the tower returns modulo p: T^(k + jP)(X) = 12t - 1 mod p for every j (`slot_return`, K84; 1 - 6t the cofactor of r
  in its leg, P the tower period of p, the row's level at least the pre-period);
- p divides the opposite leg iff p \| t (`opposite_slot`, K82); then p is a row of the same level, so a tower prime.
What carries to the slot of p (2 - p*): the floor, the class 1 mod N_k and the leg law, exactly when p is itself a row
of base n at some level j (then `mirror_slot_class` and K98 apply at level j). For any other p, no law in K50-K98
fixes its class modulo N_k, its side, or anything of 2 - p* (WRITTEN).

## 6. The mechanism

- What ties the side of a row to the base. The step T(x) = x^3 - 3x keeps x + 2 and x - 2 up to a square factor at
  every level (T(x) + 2 = (x + 2)(x - 1)^2, T(x) - 2 = (x - 2)(x + 1)^2). A row is where a leg value is +-1 modulo r,
  so at a row the tower's x + 2 and x - 2 are the fixed numbers 1, -3 (leg +) or 3, -1 (leg -). The base's X + 2 and
  X - 2 therefore have their characters at r fixed by the leg and by r modulo 12. The character of -3 is the side.
- What ties a gear in the slot to the row. The slot is 2 - r*; a gear g in it fixes r* = 2 modulo g, and the character
  of g at r is the character of r* at g read back by reciprocity: (2 \| g), with the sign of r* modulo 4 when
  g = 3 mod 4.
- Where they meet. Only at the gears of X + 2 and X - 2. A gear that is all the odd part of one of them (up to a square)
  has its character fixed twice, by the leg and by the slot; when the two values differ the cell is closed. The base 3
  instance: X + 2 = 20 = 5 * 2^2, X - 2 = 16; the + leg needs (5 \| r) = 1, a slot with 5 gives (5 \| r) = (2 \| 5) = -1.
- Where it stops. The tower fixes the characters of two numbers per base, X + 2 and X - 2, at every level alike; it
  fixes no character of the lower legs (4.2). So the closed cells are the same at every level, and they reach only the
  gears of X^2 - 4. A gear outside X^2 - 4 enters no fixed character and can sit in a slot of either side and leg.

## 7. The converging question

Is there a law that closes cells so that at unboundedly many levels some row of the leg tree cannot be a floor stop
and some floor walk through it cannot end at one? No law found. The candidates:

- (i) The base gears alone. At a fixed base the closed cells do not depend on the level (the leg law holds at every
  k); they number at most three single cells (two leg cells, one side cell). The gears below F_k grow with k. A fixed
  base closes a vanishing part of the gears.
- (ii) The choice of the base. A single cell closes only when X + 2, X - 2 or X^2 - 4 is one gear times a square (or
  twice a square): Pell-type bases (6n + 2 = g c^2, 6n - 2 = g c^2, 9n^2 - g d^2 = 1). One base reaches at most two
  gears; the gears below F_k are at least 4 at k = 1 and 13 at k = 2. No base closes a cell for every gear below F_k at
  any level. Bases with several gears in X +- 2 close only joint classes.
- (iii) The two sides. `side_swap` (n to -n) exchanges the legs and turns X + 2 into -(X - 2); the laws of -n are the
  laws of n read with the legs exchanged. One gear never has both side cells closed (the slot fixes (g \| r)
  independently of the side when g = 1 mod 4, and leaves r mod 4 free when g = 3 mod 4), and never both leg cells
  (the + leg closes only for X + 2 = g c^2 with g = 5 mod 8, the - leg only for g = 3 mod 8). At every base every gear
  sits in some open cell (WRITTEN).
- (iv) The second step. G4 binds the slot prime p only through r; nothing reaches 2 - p* unless p is a row.

The stop object: **the open gear**, a gear g < F_k that does not divide X^2 - 4 (or divides it with other gears to odd
powers). The tower fixes the characters of X + 2 and X - 2 at its rows and nothing that involves g, so g can sit in a
slot on either side and either leg, at every level. What remains for floorFree n and for the box: unchanged; the slot
law removes at most three cells per base.

**Next test: CL, the 3-power characters of the tower.** A row of level k is +-1 modulo 2 * 3^(k+1), so its residue
symbols of order 3, 9, ..., 3^(k+1) are defined (on side +; on side - in the torus), and their number grows with the
level, unlike the quadratic ones. Statement to test: the cubic character of X + 2, of X - 2, or of a lower leg
T^j(X) +- 1 at the rows of level k is fixed by (leg, r mod 3^(k+2)). If one is, cubic reciprocity carries it into the
slot (r* = 2 mod g fixes the cubic character of r* at g for g = 1 mod 3), and a lower leg would supply gears that grow
with k. Refuted if each such character takes all three values on a class of 9 or more rows.

## 8. Counterpoints and adjudications

1. Counterpoint: the slot law is a restatement of quadratic reciprocity. Adjudication: reciprocity is the one-line
   prior art (Gauss); what the machine adds is the leg law (the tower keeps X +- 2 up to squares, so a row reads them
   by its leg), and the meeting of the two at the gears of X +- 2, which closes cells at Pell-type bases.
2. Counterpoint: the side law was already in the kernel (K61, K93), so the leg law adds nothing. Adjudication: the side
   law fixes the product of the two characters; the leg law fixes each. Base 7, gear 11 (X + 2 = 11 * 2^2,
   X^2 - 4 = 110 * 4^2) has a closed leg cell and no closed side cell; the side law alone closes nothing there.
3. Counterpoint: the empty cells of the table not predicted closed (for example (12, 5, +), (3, 13, both)) are closed.
   Adjudication: at 11 to 20 rows per base an empty cell is expected for most gears; no law closes them, and the
   lower-leg test (4.2), the one candidate, found no fixed character.
4. Counterpoint: C4 is automatic once the laws are proved. Adjudication: it is; it checks the script and the
   predictor against the actual rows, nothing more.
5. Counterpoint: the record's statement "no law keeps any gear below F_k out of a slot" (session 136, F3 (b)) might be
   kept for non-base gears. Adjudication: for the gears outside X^2 - 4 it stands as WRITTEN in G2; for base gears it
   is FALSE AS STATED (base 3, gear 5, side +).

## 9. Laws

- **L98.1 (tower squares).** T^k(X) + 2 = (X + 2) W^2, T^k(X) - 2 = (X - 2) V^2. PROVED (`tower_add_two`,
  `tower_sub_two`).
- **L98.2 (the leg law).** A row of the + leg has (X + 2 \| r) = 1, (X - 2 \| r) = (-3 \| r); of the - leg,
  (X + 2 \| r) = (3 \| r), (X - 2 \| r) = (-1 \| r). PROVED (`leg_plus`, `leg_minus`, `side_law`, `three_char`).
- **L98.3 (the slot law).** g \| 2 - e r gives (g \| r) = (2 \| g) for g = 1 mod 4 and e (2 \| g)(-1 \| r) for
  g = 3 mod 4. PROVED (`slot_ls`, `slot_one_four`, `slot_three_four`).
- **L98.4 (the closed cells).** X^2 - 4 = g c^2, g = 1 mod 4: side - for g = 5 mod 8, side + for g = 1 mod 8; g = 3 mod
  4: (2 \| g)(-1 \| r) = 1. X + 2 = g c^2: + leg closed for g = 5 mod 8 (g = 1 mod 4), - leg closed for g = 3 mod 8.
  X - 2 = g c^2, g = 1 mod 4: (-1 \| r) = (2 \| g) on the - leg. PROVED (`side_cell`, `side_cell_eight`,
  `side_cell_three`, `plus_cell`, `minus_leg_three`, `minus_cell`, `base_three_cell`, `base_eleven_cell`).
- **L98.5 (joint classes).** Several gears to odd powers in X + 2 or X - 2 close only joint classes. WRITTEN.
- **L98.6 (every gear has an open cell).** At every base, no gear has both side cells or both leg cells closed by
  L98.2 to L98.4. WRITTEN.
- **L98.7 (the second step).** A prime of a slot carries the floor, the class 1 mod N_k and the leg law to its own
  slot exactly when it is a row of the base. WRITTEN.

## 10. Open items

- floorFree n for every n >= 1. OPEN; next test CL (section 7).
- G2: whether any law closes a cell of a gear outside X^2 - 4. OPEN; next test CL.
- L98.5, L98.6, L98.7 and the + leg side law of X - 2 = g c^2 in the kernel.
- F1 (e) of session 136 (the converses of the links). OPEN.

## 11. Files

- `work/S/session137.md` (this record); `work/S/session137b.py`, `session137b_out.txt` (the rows of bases 1..12,
  cells, lower-leg characters); `work/S/session137c.py`, `session137c_out.txt` (the 26 trees, LW, floor-stop rows);
  `work/S/session137_axioms.txt`.
- `C:/dev/primes/proofs/LineSK98Slot.lean` (and its object file).
- `work/S/session136.md`: record points of section 12.

## 12. Record points from the check of session 137 (applied in session 138)

- The closed cells stand on the kernel, not on the table. In the check they are met by 3 rows (3, 5, +), 1 row
  (11, 17, -), 1 row (7, 11, - leg), and three predicted classes have no row at this size: base 5, gear 7, + leg;
  base 8, gear 23; base 9, gear 13, + leg.
- Base 11, gear 17, - leg: by `leg_minus`, `three_char` and `slot_one_four`, the - leg rows with 17 in the slot have
  r* = 1 mod 4 ((X + 2 | r) = (3 | r) = chi4(r*) and (17 | r) = (2 | 17) = 1). Added to the C3 class list; 0 rows at
  this size.
- `side_cell` holds for either sign e: its hypothesis g | 2 - e r does not tie e to the side of r. The statement as it
  is: for a row r and a gear g = 1 mod 4 with X^2 - 4 = g c^2, if g divides 2 - r or 2 + r, then r = 1 mod 3 iff
  (2 | g) = 1.
- `tower_add_two`, `tower_sub_two` state that W and V exist; in the proofs they are the products of the lower legs:
  T^k(X) + 2 = (X + 2) (prod over j < k of (T^j(X) - 1))^2 and T^k(X) - 2 = (X - 2) (prod over j < k of
  (T^j(X) + 1))^2. Session 138 puts the explicit form in the kernel (`tower_add_prod`, `tower_sub_prod`, LineSK99).