# Session 138, line S: the reach of the tower

Child of S137 (the slot law), from its stop object, the open gear: the tower fixed the quadratic characters of
X + 2 and X - 2 at its rows and nothing else in K98. This session asks the general question: which characters, of
which order, of which numbers built from the base, the tower fixes at its rows, by what mechanism, and which of them
reach the slot. Test CL of session 137 is decided inside it (R3 (a)).

## 0. Record points applied

Applied to `session137.md` section 12 before this session's work: the closed cells stand on the kernel (3, 3, 1, 1
rows; three predicted classes with no row at this size); base 11, gear 17, - leg rows have r* = 1 mod 4; `side_cell`
holds for either sign e; W and V are the products of the lower legs (put in the kernel here as `tower_add_prod`,
`tower_sub_prod`).

## 1. Definitions

- Base n >= 1, X = 6n, T(x) = x^3 - 3x. Leg polynomials of level k: P+(x) = T^k(x) + 1, P-(x) = T^k(x) - 1, degree
  3^k. A row of level k: a prime r >= 5 dividing P(X); leg, side e (r = 1 mod 3: +, r = 2 mod 3: -), r* = e r,
  slot s = 2 - r*.
- y = T^(k-1)(X), the value one level down; z = T^(k-j)(X) for the order-3^j laws.
- W = prod over j < k of (T^j(X) - 1), V = prod over j < k of (T^j(X) + 1).
- A character of order d at r is defined when d | r - 1. F has a fixed character of order d at a leg of level k when
  m F = c G^d + P H for integers m, c and integer polynomials G, H (the multiplier m excludes the primes of m). Then at
  every row r of that leg and level, at every base, r not dividing m G(X), the character of F(X) at r is that of c/m.
- The roots of P modulo a prime r. X = 6n runs over every residue modulo r, so the rows of level k at the prime r,
  over all bases, are the roots rho of P modulo r (one base class n = rho / 6 mod r for each). A fixed character takes
  one value at all roots of P modulo every r. Two roots of P modulo one r with different values of the character of F
  are two rows of one class (the same prime) at two bases with different values: F is not fixed.
- The root of the tower. At a row of level k, X = u + 1/u with u in the field of r or its quadratic extension; on the
  + leg u^(3^k) is a primitive cube root of 1, so u has order 3^(k+1); on the - leg u^(3^k) is a primitive 6th root
  of 1 and u has order 2 * 3^(k+1). Write s = u^((3^(k+1) + 1)/2) on the + leg (s^2 = u).

## 2. Pre-registration (written before the check scripts were run)

### 2.1 What K50-K98 decide

| statement | decided by K50-K98? |
|---|---|
| R1 general step (N = c y^d mod r gives N a d-th power iff c is) | no; `ls_square` is its d = 2 Legendre form |
| R1 instance d = 2 (leg law) | yes as characters (`leg_plus`, `leg_minus`); the explicit squares (x + 2 = ((x + 2) W)^2 mod P+, ...) no |
| R1 instance d = 3 (3y - 1 = y^3 at + leg rows) | no; `tc_expand` gives T(y) = y^3 - 3y, `tdr_sq` and `row_three` are of other numbers |
| R2 list | x + 2, x - 2 only (K98); the rest no |
| R3 (a) CL | no |
| R3 (b), (c) | no |
| R3 (d) the 3^j character of u | no; `gear_torus`, `half_torus`, `power_image` place u, nothing on its powers' characters |
| R4 d = 2 | yes (K98) for x + 2, x - 2; no for other fixed squares |
| R4 d = 3 | no |

### 2.2 Theory

- The mechanism (R1). If N = c y^d modulo r and r does not divide y, then N is a d-th power modulo r iff c is: y^d is
  a d-th power and y is invertible. Every fixed character comes from one identity m F = c G^d + P H.
- Order 2 (R2). The tower identities give x + 2 = ((x + 2) W)^2 mod P+, -3 (x - 2) = ((x - 2) V)^2 mod P+,
  3 (x + 2) = ((x + 2) W)^2 mod P-, -(x - 2) = ((x - 2) V)^2 mod P-: the leg law with c in {1, -3, 3, -1}. The same
  for T^j(x) +- 2 (same square class as x +- 2). The cube identity gives one more square at each level:
  y (3y - 1) = y^4 mod P+ and y (3y + 1) = y^4 mod P-: fixed character 1, a number whose gears change with the level
  (the quadratic shadow of the cube law). In the field of the leg (the real field of the 3^(k+1)-th roots of unity,
  P irreducible of odd degree 3^k) the fixed square classes are exactly the elements that are a rational times a
  square; a constant times a square has one sign at all real roots of P and one quadratic character at all roots of P
  modulo r.
- Order 3 (R3). T(y) = y^3 - 3y, so at a row of level k: y^3 = 3y - 1 (+ leg), y^3 = 3y + 1 (- leg). The Dickson
  polynomials D_a commute with T, so D_a(y)^3 = 3 D_a(y) + D_a(T(y)) = 3 D_a(y) + D_a(-+1): 3 D_a(y) + D_a(-+1) is a
  cube at every row. a = 2: D_2(y) = y^2 - 2, D_2(+-1) = -1, so 3y^2 - 7 is a cube at every row of level k, both legs.
- Order 3^j (R3 (c)). T^j(z) = z^(3^j) - E_j(z) with deg E_j < 3^j; at a row of level k with z = T^(k-j)(X):
  z^(3^j) = E_j(z) -+ 1, so E_j(z) -+ 1 is a 3^j-th power, for every j <= k. Orders grow with the level: the largest
  is 3^k at level k (z = X).
- The root (R3 (d)). u has order 3^(k+1) (+ leg) or 2 * 3^(k+1) (- leg) in a cyclic group of order r - 1 (side +) or
  r + 1 (side -); u is a 3^j-th power iff 3^(k+1+j) divides r - 1 (side +), r + 1 (side -).
- The slot (R4). d = 2: K98 for x +- 2; the shadow y (3y -+ 1) reaches the slot in joint classes of its odd-power
  gears. d = 3: the slot fixes r modulo g, the norm of the Eisenstein prime pi above r (r = pi pi-bar); "g is a cube
  modulo r" is, by cubic reciprocity, a condition on the ratio pi / pi-bar modulo g; the two are independent at every
  gear g >= 5, so no cubic law closes a cell or class.

### 2.3 Predictions

| id | statement | prediction | refuted if |
|---|---|---|---|
| K | `LineSK99Reach` builds; R1, the explicit tower squares, the four square identities, the cube laws, the 3^j laws, the root law, the shadow law PROVED | 0 errors, no `sorryAx` | a statement in this table needs a changed hypothesis |
| Q1 | fixed squares: T^j(x) + 2 (value 1 on +, (3\|r) on -), T^j(x) - 2 ((-3\|r) on +, (-1\|r) on -) for 0 <= j < k; y(3y - 1) on + and y(3y + 1) on - (value 1) | one value at all roots, every prime tested, k = 1, 2, 3 | one exception |
| Q2 | not fixed: x, x +- 1, x +- 3, x^2 - 1, x^2 - 2, x^2 - 3, x^2 - x - 1, T^j(x) +- 1 (1 <= j < k), T^j(x) +- 3, 3 T^j(x) +- 1 (all j < k), W, V | two values at the roots of P modulo some r, at k = 1, 2, 3, both legs | one candidate constant at the roots for every prime tested |
| Q3 | sign at the real roots of P | Q1 one sign each; Q2: both signs except x + 3, x - 3 (and any other the script finds), which the root test decides | a Q1 number with both signs |
| C1 | fixed cubes: 3y - 1 (+), 3y + 1 (-), 3y^2 - 7 (both), 3 D_a(y) + D_a(-+1) for a = 4, 5, 7 | one cubic value at all roots modulo every r = 1 mod 3 | one exception |
| C2 | CL: not fixed in cubic character: X + 2, X - 2, T^j(X) +- 1, T^j(X) +- 2, X, X +- 1, X +- 3, 3y +- 1 of the other leg, W, V, 2, 3 | two values at the roots modulo some r; in the rows in hand, two values in some class (leg, r mod 3^(k+2)) of 9 or more rows | constant at the roots for every prime |
| C3 | 9th powers: E_2(z) -+ 1 (z = T^(k-2)(X)) fixed at k = 2, 3; X + 2, X - 2, 3y -+ 1 not fixed in 9th-power character | as stated | as for C1, C2 |
| U | u is a 3^j-th power (j = 1, 2) iff 3^(k+1+j) divides r - 1 (side +) | 0 exceptions | one exception |
| S | R4 d = 3: for g = 5, 7, 11, 13, 17, 19, 23 and primes r = 1 mod 2 * 3^(k+1) (rows at some base) with g in the slot, the cubic character of g at r takes both values in some class (r mod 3^(k+2), r* mod g) | both values for every g | some g constant on every class of 2 or more primes |
| T | the trial of the record (side + rows of bases 1..12): 98 rows, 55 + and 43 -, class sizes 24, 17, 14, 11, 15, 17; 3T^(k-1)(X) - 1 cube at every + row, 3T^(k-1)(X) + 1 at every - row; the other counts as the record | reproduced | a count differs |

If C2 is refuted for a number (a cubic character fixed by the class), the child is its reciprocity: carry it to the
slot. If S is refuted for a gear, the child is the closed class of that gear.

### 2.4 Scorecard

| id | result |
|---|---|
| K | held: `LineSK99Reach`, 26 theorems, exit 0, no output; audit through K99 1358 theorems, 0 errors, `sorryAx` 0 |
| Q1 | held: T^j(x) +- 2 (0 <= j < k) and the shadow y (3y -+ 1) take one value at all roots modulo every prime tested, 0 exceptions to the predicted value (k = 1: 259 primes, k = 2: 357, k = 3: 290, each leg) |
| Q2 | held: every candidate predicted not fixed takes two values at the roots modulo some prime, at every level and leg; first instances in `session138c_out.txt` (for example k = 1, leg +, r = 17: x + 3 is a non-square at base class n = 4 and a square at n = 5) |
| Q3 | held: Q1 one sign at every real root; the Q2 numbers with one sign are x +- 3 and T^j(x) +- 3 (and y (3y + 1) on leg +, y (3y - 1) on leg -), all decided by the root test as not fixed |
| C1 | held: 3y -+ 1, 3y^2 - 7, 3 D_a(y) + D_a(-+1) (a = 4, 5, 7): 0 exceptions at all roots (k = 1: 127 primes r = 1 mod 3, k = 2: 182, k = 3: 150) |
| C2 | held: X +- 2, T^j(X) +- 1, T^j(X) +- 2, X, X +- 1, X +- 3, 3y +- 1 of the other leg, W, V take two cubic values at the roots modulo some prime, every level and leg. Found and not predicted: x^2 - x - 1 at level 1, leg +, has one cubic value at all roots (127 primes); its general form y^2 -+ y - 1 has the cubic character of 3 (section 5, R3 (b)) |
| C3 | held: E_2(z) -+ 1 a 9th power at all roots (k = 2, 3, 0 exceptions); X +- 2, 3y -+ 1 two 9th-power values |
| U | held: 24,276 tests (k = 1, 2, 3, both legs, j = 1, 2), 0 exceptions; the order of u is 3^(k+1) (+) and 2 * 3^(k+1) (-) at every root |
| S | held: for each g = 5, 7, 11, 13, 17, 19, 23, at k = 1 (primes r = 1 mod 18 below 400,000) and k = 2 (r = 1 mod 54), the cubic character of g takes both values in every class r mod 3^(k+2) with 2 or more primes (3 of 3 classes for every g, both levels) |
| T | held: 98 side + rows, 55 + and 43 -, classes 24, 17, 14, 11, 15, 17; every count of the record reproduced; 3T^(k-1)(X) - 1 a cube at all 55 + rows, 3T^(k-1)(X) + 1 at all 43 - rows; X, X +- 1 two values in every class |

## 3. Kernel: `proofs/LineSK99Reach.lean`

Imports `LineSK98Slot`; inside `namespace LineS`; 26 theorems, no definitions. Built with
`lake env lean --threads=1 -o .lake/build/lib/lean/LineSK99Reach.olean LineSK99Reach.lean`: exit 0, no output. Audit
`session138_axioms.txt` (all line S files through K99): 1358 theorems, 0 errors, `sorryAx` 0; the new file: 16 on
`propext, Quot.sound, Classical.choice`, 10 on `propext, Quot.sound` (`cube_plus`, `cube_minus`, `cube_conj`,
`quot_plus`, `quot_minus`, `shadow_plus`, `shadow_minus`, `pow_level`, `nine_plus`, `nine_minus`). Mathlib names used,
found by search: `orderOf_eq_card_of_forall_mem_zpowers`, `orderOf_dvd_iff_zpow_eq_one`, `orderOf_dvd_iff_pow_eq_one`,
`pow_card_eq_one'`, `IsCyclic.exists_generator`, `Subgroup.mem_zpowers_iff`, `ZMod.card_units`,
`Nat.card_eq_fintype_card`, `Nat.dvd_div_iff_mul_dvd`, `Int.dvd_of_mul_dvd_mul_right`, `Int.Prime.dvd_pow'`; the
instance `IsCyclic Rˣ` for a finite domain (`Mathlib/RingTheory/IntegralDomain.lean`); K98's `ls_congr`.

| name | statement |
|---|---|
| `tower_add_prod`, `tower_sub_prod` | T^k(X) + 2 = (X + 2) (prod_{j<k} (T^j(X) - 1))^2, T^k(X) - 2 = (X - 2) (prod_{j<k} (T^j(X) + 1))^2 |
| `pow_class` | in a field, N = c y^d with y != 0: N is a d-th power iff c is |
| `pow_class_int` | r prime, r \| N - c y^d, r not dividing y: N is a d-th power modulo r iff c is |
| `sq_plus_add`, `sq_plus_sub` | r \| T^k(X) + 1 gives r \| (X + 2) - ((X + 2) W)^2 and r \| -3 (X - 2) - ((X - 2) V)^2 |
| `sq_minus_add`, `sq_minus_sub` | r \| T^k(X) - 1 gives r \| 3 (X + 2) - ((X + 2) W)^2 and r \| -(X - 2) - ((X - 2) V)^2 |
| `leg_square` | r >= 5 prime, r \| T^k(X) + 1: X + 2 is a square modulo r (the leg law as the instance d = 2 of `pow_class_int`) |
| `cube_plus`, `cube_minus` | r \| T^(k+1)(X) + 1 gives r \| (3y - 1) - y^3; r \| T^(k+1)(X) - 1 gives r \| (3y + 1) - y^3; y = T^k(X) |
| `cube_conj` | r dividing either leg of level k + 1: r \| (3y^2 - 7) - (y^2 - 2)^3 |
| `quot_plus`, `quot_minus` | r \| T^(k+1)(X) + 1 gives r \| 9 (y^2 - y - 1) - ((y - 2)(y + 1))^3; r \| T^(k+1)(X) - 1 gives r \| 9 (y^2 + y - 1) - ((y + 2)(y - 1))^3 |
| `shadow_plus`, `shadow_minus` | r \| T^(k+1)(X) -+ ... : r \| y (3y -+ 1) - (y^2)^2 |
| `not_dvd_lower` | a prime dividing a leg of level k + 1 does not divide T^k(X) |
| `shadow_ls_plus`, `shadow_ls_minus` | (y (3y - 1) \| r) = 1 at every row of the + leg of level k + 1; (y (3y + 1) \| r) = 1 at every row of the - leg |
| `pow_level` | r \| T^(j+k)(X) + 1 gives r \| (z^(3^j) - T^j(z) - 1) - z^(3^j), z = T^k(X) |
| `nine_plus`, `nine_minus` | r \| T^(k+2)(X) -+ 1 ... gives r \| (9z^7 - 27z^5 + 30z^3 - 9z -+ 1) - z^9, z = T^k(X) |
| `cyc_pow` | G finite cyclic, d \| \|G\|: a is a d-th power iff a^(\|G\|/d) = 1 |
| `root_depth` | the same with a of order N: a is a d-th power iff d N \| \|G\| |
| `root_three` | u in (ZMod r)^x of order 3^(k+1), 3^j \| r - 1: u is a 3^j-th power iff 3^(k+1+j) \| r - 1 |
| `slot_pow` | g prime, g \| 2 - e r: e r is a d-th power modulo g iff 2 is, for every d |

## 4. The check

`session138c.py`, `session138c_out.txt` (the structural check: all roots of P modulo each prime r = +-1 mod
2 * 3^(k+1), k = 1, 2, 3; signs at the real roots; test S; the identities reduced modulo P with sympy, 36 of 36
remainders 0). `session138b.py`, `session138b_out.txt` (the rows in hand: the trial T per base and pooled, every
candidate by class, the cubic law QC, the shadow SH). All tables are printed in full in the output files; the
factorizations of the shadow values (level 1 and 2) are complete, none capped.

### 4.1 The trial of the record (pooled; per base in the output)

Side + rows: 98 (55 on the + leg, 43 on the - leg); cube / not cube in the classes (+,0), (+,1), (+,2), (-,0), (-,1),
(-,2) of sizes 24, 17, 14, 11, 15, 17:

| number | (+,0) | (+,1) | (+,2) | (-,0) | (-,1) | (-,2) |
|---|---|---|---|---|---|---|
| X + 2 | 7/17 | 3/14 | 6/8 | 5/6 | 6/9 | 11/6 |
| X - 2 | 10/14 | 6/11 | 8/6 | 5/6 | 5/10 | 8/9 |
| T^(k-1)(X) + 1 | 8/16 | 2/15 | 4/10 | 6/5 | 7/8 | 6/11 |
| T^(k-1)(X) - 1 | 5/19 | 5/12 | 4/10 | 6/5 | 8/7 | 7/10 |
| X | 9/15 | 4/13 | 3/11 | 2/9 | 3/12 | 4/13 |
| X + 1 | 9/15 | 5/12 | 9/5 | 3/8 | 3/12 | 10/7 |
| X - 1 | 7/17 | 3/14 | 4/10 | 4/7 | 6/9 | 3/14 |
| 3 T^(k-1)(X) - 1 | 24/0 | 17/0 | 14/0 | 4/7 | 5/10 | 5/12 |
| 3 T^(k-1)(X) + 1 | 10/14 | 6/11 | 7/7 | 11/0 | 15/0 | 17/0 |

### 4.2 The structural check (summary; full tables in `session138c_out.txt`)

| level k | primes (both sides) | side + primes | fixed squares, exceptions | fixed cubes, exceptions | 9th powers, exceptions | not-fixed candidates constant at the roots for every prime |
|---|---|---|---|---|---|---|
| 1 | 259 | 127 | 0 | 0 | - | 0 |
| 2 | 357 | 182 | 0 | 0 | 0 | 0 |
| 3 | 290 | 150 | 0 | 0 | 0 | 0 |

The cubic law found: y^2 - y - 1 (+ leg) and y^2 + y - 1 (- leg) have the cubic character of 3: 98 side + rows in hand,
and all roots modulo the primes r = 1 mod 2 * 3^(k+1) (k = 1: 372 primes below 20,000, 2,232 tests; k = 2: 232
primes below 40,000, 4,176 tests; k = 3: 150 primes below 80,000, 8,100 tests): 0 exceptions.

### 4.3 The shadow at levels 1 and 2 (`session138b_out.txt`, section SH)

N = y (3y -+ 1), its gears of odd exponent >= 5 (J), and the rows in hand of that base, leg and level with one or all
gears of J in the slot. (N \| r) = 1 at every row (48 of 48 lines). J is a single gear at level 1 for bases 1 (17 on
+, 19 on -), 2 (37 on -; record point of the session 139 brief), 3 (53 on +), 4 (71, 73), 6 (107, 109), 9 (163 on -):
the bases where 6n is a square up to the factors 2 and 3, and 18n -+ 1 is prime. Rows with all of J in the slot: 3 (base 3, level 1, + leg: row 5779, slot -5777 =
-53 * 109; base 3, level 1, - leg: row 53, slot 55 = 5 * 11; base 7, level 1, + leg). At level 2, J has 2 to 6 gears
at every base, and no row in hand has all of J in its slot.

Base 3, level 1, - leg is a floor-stop row reached by the shadow: row 53 (side -, r* = -53, slot 55 = 5 * 11, both
gears below F_1 = 17). The shadow gives (990 \| 53) = (2 \| 53)(5 \| 53)(11 \| 53) = 1; with the slot law (5 \| 53) =
(2 \| 5) = -1 and (11 \| 53) = (2 \| 11) chi4(r*) = 1, and the leg law ((X + 2 \| r) = (3 \| r) on the - leg, X + 2 =
20) giving chi4(r*) = -1: the rows of this leg with 5 * 11 in the slot have (2 \| r) = -1, r = 3 or 5 mod 8. 53 = 5 mod 8.

## 5. The statements

### R1, the mechanism

What K50-K98 gave: `ls_square` (a square prime to p does not change the Legendre symbol), `ls_congr`, `leg_plus`,
`leg_minus` (the leg law as characters); `tc_expand` (the expansion of T), `tdr_sq` and `row_three` (other
numbers). PROVED (K99): `pow_class`, `pow_class_int`: N = c y^d modulo r with r not dividing y makes N a d-th power
modulo r iff c is. Every fixed character of this session is one identity m F = c G^d + P H read at a row.
- d = 2: `sq_plus_add`, `sq_plus_sub`, `sq_minus_add`, `sq_minus_sub` with the explicit roots (X + 2) W and (X - 2) V
  (`tower_add_prod`, `tower_sub_prod`), c in {1, -3, 3, -1}; `leg_square` is the instance written through
  `pow_class_int`.
- d = 3: `cube_plus`, `cube_minus`: T(y) = y^3 - 3y, so at a row of level k + 1 the number 3y -+ 1 is y^3.

### R2, the squares

PROVED fixed (K98, K99): T^j(x) + 2 and T^j(x) - 2 for every j < k (same square class as x +- 2: `tower_add_two`,
`tower_sub_two` applied to T^j), with the values 1, (-3 | r) on the + leg and (3 | r), (-1 | r) on the - leg; the
shadow y (3y - 1) on the + leg and y (3y + 1) on the - leg, value 1 (`shadow_ls_plus`, `shadow_ls_minus`). The
identities: section 2.2 and the kernel table.

Not fixed (MEASURED, k = 1, 2, 3, both legs, two values at the roots of P modulo one prime, that is one row prime at two
bases): x, x +- 1, x +- 3, x^2 - 1, x^2 - 2, x^2 - 3, x^2 - x - 1, T^j(x) +- 1, T^j(x) +- 3, 3 T^j(x) +- 1, W, V,
(x + 2) W, and the shadow of the other leg. The reason in the construction's terms: a constant times a square has one
sign at all real roots of P (the points 2 cos(2 pi a / 3^(k+1)) where the leg polynomial vanishes) and one quadratic
character at all roots of P modulo a prime. x, x +- 1, x^2 - 1, x^2 - 2, x^2 - 3, x^2 - x - 1, T^j(x) +- 1, 3 T^j(x) +- 1,
W, V change sign at the real roots (counts in the output, for example x at k = 3: 14 positive, 13 negative). x +- 3 and
T^j(x) +- 3 have one sign (the roots lie in (-2, 2)) and change character at the roots modulo a prime: k = 1, + leg,
r = 17: x + 3 is a non-square at the base class n = 4 and a square at n = 5. In the field of the leg, W = -1/(s + 1/s)
and V = sqrt(-3)/(s - 1/s) up to sign (the products telescope, s^2 = u), and s + 1/s runs over the roots of P, which
change sign.

The general statement "the numbers built from the base with a fixed quadratic character are those of the form
c (x + 2)^a (x - 2)^b G(x)^2 modulo the leg polynomial". As stated it holds with G allowed a denominator (the
multiplier m^2), and the factors (x + 2)^a (x - 2)^b are already of the form c G^2 (`sq_plus_add`, ...): the fixed
quadratic classes are exactly the elements of the field of the leg that are a rational times a square. The
direction "of this form gives fixed" is PROVED (`pow_class_int` with the K99 identities). The direction "fixed gives
this form" is the definition when "fixed" means an identity; when "fixed" means "a function of (leg, class of r)
pooled over bases", it is WRITTEN: the field of the leg has odd degree 3^k, so a quadratic extension of it inside a
cyclotomic field is the field times a quadratic field Q(sqrt d), and a character that is a function of the class of
r is that of a rational d (prior art: Chebotarev density). The set is larger than x +- 2: it contains the shadow
y (3y -+ 1) = y^4 and, in general, every level-1 square law read at the base T^(k-1)(X) (the rows of level k are the
rows of level 1 of the integer T^(k-1)(X), since T^k = T o T^(k-1)).

### R3, cubes and higher 3-powers

(a) CL. FALSE AS STATED: the cubic character of X + 2, of X - 2, and of every lower leg T^j(X) +- 1 is not fixed by
(leg, r mod 3^(k+2)). Instances, one row prime at two bases (so one class): k = 1, + leg, r = 19: X + 2 is a cube at
the base class n = 11 and not a cube at n = 10; X - 2 a cube at n = 10, not at n = 17; k = 2, + leg, r = 109: T(X) + 1
a cube at n = 92, not at n = 26. In the rows in hand, two values in every class of the trial (4.1). The trial of the
record is reproduced in every count.

(b) Fixed cubic characters (PROVED in the kernel, checked at all roots): 3y - 1 (+ leg) and 3y + 1 (- leg), value 1
(`cube_plus`, `cube_minus`); 3y^2 - 7 = (y^2 - 2)^3 at both legs (`cube_conj`); 3 D_a(y) + D_a(-+1) = D_a(y)^3 for
every a (D_a the Dickson polynomial, D_a o T = T o D_a; checked for a = 4, 5, 7; WRITTEN in general); and, found in
the check and not predicted: y^2 - y - 1 (+ leg) and y^2 + y - 1 (- leg) have the cubic character of 3
(`quot_plus`: 9 (y^2 - y - 1) = ((y - 2)(y + 1))^3; `quot_minus`). Its mechanism: at the top step the tower identity
T(y) - 2 = (y - 2)(y + 1)^2 reads -3 on the + leg, so (y - 2)/(y + 1) = -3 / (y + 1)^3, and (y^2 - y - 1)(y + 1) =
y - 2 at the row. The same with T(y) + 2 = (y + 2)(y - 1)^2 on the - leg (value 3). Among the R2 candidates none other
has a fixed cubic character (all two values at the roots).

(c) Order 9 and higher: PROVED. At a row of level j + k, z = T^k(X): z^(3^j) - T^j(z) -+ 1 is a 3^j-th power
(`pow_level`), and z^(3^j) - T^j(z) is a polynomial of degree below 3^j (T^j(z) = z^(3^j) + lower terms); the instance
j = 2 written out (`nine_plus`, `nine_minus`: 9z^7 - 27z^5 + 30z^3 - 9z -+ 1 is a 9th power at every row of level
k + 2). The orders grow with the level: at level k the numbers built from X carry fixed characters of every order 3^j,
j <= k (the 3^j-th power character is defined at the side + rows, 3^(k+1) | r - 1). X + 2, X - 2 and 3y -+ 1 take
two 9th-power values at the roots (k = 2, 3).

(d) The root of the tower: PROVED (`cyc_pow`, `root_depth`, `root_three`): a unit u of order 3^(k+1) modulo r is a
3^j-th power iff 3^(k+1+j) | r - 1. Checked: the u with u + 1/u = X at every root of P has order 3^(k+1) (+) or
2 * 3^(k+1) (-), and is a 3^j-th power exactly when 3^(k+1+j) | r - 1 (24,276 tests, 0 exceptions; the - leg by the
same lemma with order 2 * 3^(k+1); the side - rows by the same lemma in the cyclic group of norm one of order r + 1,
WRITTEN). What it adds to the row class: nothing new; the 3^j-th power character of u is the 3-adic depth of r - 1
(of r + 1 on side -) beyond 3^(k+1), the class of r modulo 3^(k+1+j) read as a property of the root. Through
X + 2 = (u + 1)^2 / u and X - 2 = (u - 1)^2 / u it splits the cubic character of X +- 2 into a part fixed by the class
(that of u) and the cubic character of u +- 1, which is the part that varies.

### R4, the slot

What the slot carries (PROVED, `slot_pow`): g | 2 - e r fixes e r modulo g, so every character of order d of r* modulo
g is that of 2.
- d = 2. Reciprocity turns the character of g modulo r into the character of r modulo g (K98). Every fixed square
  reaches the slot this way: if F(X) = c g^a m^2 with a odd and the other gears of the odd part with known characters,
  then (g | r) is fixed at every row of the leg, and the slot law gives (g | r) = (2 | g) (times chi4(r*) for
  g = 3 mod 4); a mismatch closes the class. For x +- 2 this is K98. For the shadow it gives joint classes over the
  odd gears J of y (3y -+ 1), and single-gear classes when J is one gear: at level 1, the bases where 6n is a square up
  to the factors 2, 3 and 18n -+ 1 is prime (base 1: gear 17 on the + leg; base 3: gear 53 on the + leg; base 6: gear
  107 on the + leg, where (107 | r) = 1 and the slot law (107 | r) = (2 | 107) chi4(r*) = -chi4(r*) close the class
  r* = 1 mod 4). These gears are of the size 3y, far above the floor F_k; the reach of the shadow to the floor is the
  joint class at base 3 (row 53, section 4.3).
- d = 3. "g is a cube modulo r" (r = 1 mod 3, r = pi pi-bar in the Eisenstein integers, pi primary) is, by cubic
  reciprocity, a condition on pi modulo g: for g = 2 mod 3 (g inert), the cubic character of pi in the field of g^2
  elements, which the norm r = pi^(g+1) modulo g leaves free (the cubic character is non-trivial on the kernel of the
  norm, of order g + 1, divisible by 3); for g = 1 mod 3 (g = gamma gamma-bar), chi_gamma(pi) / chi_gamma(pi-bar),
  while r modulo g fixes chi_gamma(pi) chi_gamma(pi-bar). The slot fixes the norm; the cubic law fixes the ratio; the
  two are independent at every gear g >= 5 (WRITTEN; prior art: cubic reciprocity, Eisenstein). So no cubic law closes
  a cell or a class through the slot. MEASURED (S): for g = 5, 7, 11, 13, 17, 19, 23 and every class r mod 3^(k+2)
  (k = 1, 2) among the primes r = 1 mod 2 * 3^(k+1) with g in the slot (each a row of both legs at 3^k base classes),
  both cubic values occur.
- The numbers 3T^(k-1)(X) -+ 1: their gears change with the level. Their cubic law reaches no cell (above). Their
  quadratic shadow (3y -+ 1 = y^3, so (3y -+ 1 | r) = (y | r)) gives the joint classes of the shadow over the gears of
  y and 3y -+ 1 together; a single gear only when y (3y -+ 1) is one gear times a square up to 2 and 3.

## 6. The mechanism

- What the tower keeps from level to level. The step T(x) = x^3 - 3x has the two fixed points 2 and -2, and at each
  of them a double factor: T(x) - 2 = (x - 2)(x + 1)^2, T(x) + 2 = (x + 2)(x - 1)^2. So x - 2 and x + 2 pass from level
  to level times a square, and at the top of a row they are read against the leg value (T^k(X) - 2 = -3 or -1,
  T^k(X) + 2 = 1 or 3). That is the whole of order 2 that does not depend on the level: the square classes of X + 2
  and X - 2, at every level alike (the root s with s^2 = u makes them s + 1/s squared and s - 1/s squared).
- What each level adds. The last step reads the cube of the value one level down: T(y) = y^3 - 3y, so at a row
  y^3 = 3y -+ 1. This identity is new at each level (it involves y = T^(k-1)(X), not X), and it does not stack: one
  level lower the same identity is an equality of integers, T^(j+1)(X) = T^j(X)^3 - 3 T^j(X), with no leg value in
  it. From it come the fixed cubes 3y -+ 1, their Dickson conjugates (D_a commutes with T), the cubic class of 3 for
  y^2 -+ y - 1 (the same step read through the fixed points), and its square shadow y (3y -+ 1) = y^4. The whole tower
  read at the top gives z^(3^j) = (lower terms) -+ 1 for z = T^(k-j)(X): the fixed orders are the powers of 3 up to
  3^k at level k.
- Why order 2 does not grow and order 3^j does. The quadratic laws come from the two fixed points of T, which are the
  same at every level; the 3-power laws come from the degree of T, which composes: T^j has degree 3^j. The rows know
  the root u of order 3^(k+1), and the characters of u are the class of r; X +- 2 = (u +- 1)^2 / u carry, beyond u,
  the characters of u +- 1, which no identity fixes.
- Why the cubic laws stop at the slot. The slot is a congruence on r modulo g. A cubic character of g at r is a
  congruence on the Eisenstein prime above r modulo g, whose norm is r; the slot reads the norm, the cube reads the
  ratio of the two conjugate primes. The quadratic laws pass because in Z the prime is r itself.

## 7. The converging question

Is there a fixed character, of any order, of a number whose gears grow with the level, that reaches the slot, so
that at unboundedly many levels some row of the leg tree cannot be a floor stop? No law found. The candidates:

- (i) The numbers 3T^(k-1)(X) -+ 1. Their cubic law does not reach the slot (R4, d = 3). Their quadratic shadow
  y (3y -+ 1) reaches it in joint classes over its odd gears J and in single classes when J is one gear. J is fixed
  by the integer y (3y -+ 1) at each base and level; its gears are of the size of 3y, far above the floor F_k (the
  level-1 single gears 17, 19, 37, 53, 71, 73, 107, 109, 163 at bases 1, 2, 3, 4, 6, 9), except for small gears that divide
  y or 3y -+ 1 to an odd power, which come with the large ones (at level 2 J has 2 to 6 gears at every base 1..12). A
  floor-stop row is reached only when all of J lies in its slot (base 3, row 53, the one instance among the rows in
  hand). No identity makes J a set of small gears at unboundedly many levels.
- (ii) Characters of order 3^j, j growing with k. They exist at every level (`pow_level`), but they are characters
  of g modulo r of order 3^j; the slot fixes r modulo g only, and for d = 3^j the passage from one to the other goes
  through the prime of Z[zeta_(3^j)] above r, whose norm is all the slot reads (as for d = 3). No reach.
- (iii) Products over the rows of a leg. The leg value L = T^k(X) +- 1 modulo a gear g is fixed by the base (the tower
  period of g, `tower_return`, K84), so every character of every order of L modulo g is fixed, and L = +- prod r_i
  (the legs are prime to 6). The product of the residues of the rows modulo g is fixed; the rows with g in the slot
  contribute r_i = 2 e_i modulo g each (`slot_pow`); the product of the rest is then fixed modulo g. This is the
  cofactor law of K82 and K84 (`opposite_slot`, `slot_return`): it fixes the cofactor of a row modulo its slot gears,
  and closes no cell, since the cofactor is free to take the fixed residue.
- (iv) The tower squares. W and V are the products of the lower legs; at a row of level k their squares are
  1/(X + 2) or 3/(X + 2), and -3/(X - 2) or -1/(X - 2). They fix that the row divides no lower leg (`not_dvd_lower`,
  `row_once`) and the squares of the lower legs' product modulo the row; W and V themselves have no fixed character
  (they change sign at the real roots), so they fix no character of a lower row at a higher one and do not reach a
  slot.

The stop object: **the odd part of a fixed square**. At order 2 the tower fixes, at every base and level, the square
class of every number F(X) with F a rational times a square in the field of the leg; these numbers reach the slot
through reciprocity exactly as X +- 2 do, but only jointly over the gears of odd exponent in F(X). The level-free
ones (X +- 2) have the base gears; the level-dependent ones (the shadow and the level-1 laws read at T^(k-1)(X)) have
odd parts of the size of T^(k-1)(X). The floor-stop slot lives below F_k. At orders 3^j the tower fixes more at
every level, and the slot reads none of it. What remains for floorFree n and for the box: unchanged; K99 adds the
shadow's joint classes and single classes at the bases where y (3y -+ 1) is one gear times a square up to 2 and 3.

**Next test: SL, the small shadow.** Statement: for some base n, there are unboundedly many levels k at which a
level-k fixed square (x +- 2, the shadow y (3y -+ 1), or a product of them with the level-1 laws read at
T^(k-1)(X)) has its odd part, outside the gears whose characters at the row are fixed (2, 3, the base gears), equal
to a single gear below F_k. Pre-registration for the test: compute the odd parts of y (3y -+ 1), (X +- 2) y (3y -+ 1)
for bases 1..12 and levels 1..3 (factorizations complete), list those with odd part one gear below F_k. Prediction:
none (the shadow gears grow with y). Refuted by one base with two levels of single small gears; then the child is the
periodicity of that gear in the tower (tower period of g, K84), which would make it recur at unboundedly many levels.

## 8. Counterpoints and adjudications

1. Counterpoint: the cube laws are trivial, 3y - 1 - y^3 is minus the leg value. Adjudication: they are; every fixed
   character is an identity m F = c G^d + P H, and K99 lists the ones of low degree that the tower supplies at each
   level. What is not trivial is which of them have gears that reach the slot, and that is decided (R4).
2. Counterpoint: CL might hold per base where the pooled trial mixes bases. Adjudication: the structural check
   compares two bases at one row prime, the finest possible class; X + 2, X - 2 and the lower legs take two cubic
   values there at every level and leg (k = 1, r = 19; k = 2, r = 109; k = 3, r = 163).
3. Counterpoint: x^2 - x - 1 at level 1 has a fixed cubic character, which refutes C2. Adjudication: x^2 - x - 1 was
   not in the C2 list; it is a found law (y^2 -+ y - 1 has the cubic character of 3, `quot_plus`, `quot_minus`), with
   0 exceptions in 14,606 tests. Its value is the cubic character of 3, which is not a function of the class of r, so
   it does not reach the slot either.
4. Counterpoint: the shadow closes classes of non-base gears, which contradicts G2 of session 137 ("no law in K50-K98
   closes a cell of a gear not dividing X^2 - 4"). Adjudication: G2 was stated for K50-K98 and stands for them; K99's
   `shadow_ls_plus`, `shadow_ls_minus` are a new law that closes classes of gears of y (3y -+ 1); single cells (side
   or leg) close when y (3y -+ 1) is one gear times a square up to 2, 3 and base gears.
5. Counterpoint: the independence of norm and ratio (R4, d = 3) is about all primes, while rows are special. Adjudication:
   every prime r = 1 mod 2 * 3^(k+1) is a row of both legs at 3^k base classes (X = 6n runs over every residue), so
   pooled over bases the rows of level k are all such primes, and test S measures exactly them; per base, the
   cubic law of a fixed number is a condition on pi modulo g whose norm part the slot fixes, and nothing in K50-K99
   ties the ratio part to the base.

## 9. Laws

- **L99.1 (the transfer step).** N = c y^d modulo r, r not dividing y: N is a d-th power iff c is. PROVED
  (`pow_class`, `pow_class_int`).
- **L99.2 (the tower squares written out).** T^k(X) +- 2 = (X +- 2) (prod_{j<k} (T^j(X) -+ 1))^2; at a row,
  X + 2, -3 (X - 2) (leg +), 3 (X + 2), -(X - 2) (leg -) are squares of (X + 2) W, (X - 2) V. PROVED
  (`tower_add_prod`, `tower_sub_prod`, `sq_plus_add`, `sq_plus_sub`, `sq_minus_add`, `sq_minus_sub`, `leg_square`).
- **L99.3 (the cube of the value one level down).** At a row of level k + 1, y = T^k(X): 3y - 1 = y^3 (+), 3y + 1 = y^3
  (-), 3y^2 - 7 = (y^2 - 2)^3 (both), 9 (y^2 -+ y - 1) = ((y -+ 2)(y +- 1))^3. PROVED (`cube_plus`, `cube_minus`,
  `cube_conj`, `quot_plus`, `quot_minus`). 3 D_a(y) + D_a(-+1) = D_a(y)^3 for every a: WRITTEN (Dickson polynomials
  commute with T), MEASURED for a = 4, 5, 7.
- **L99.4 (the shadow).** (y (3y - 1) | r) = 1 on the + leg, (y (3y + 1) | r) = 1 on the - leg, at every row of level
  k + 1. PROVED (`shadow_ls_plus`, `shadow_ls_minus`).
- **L99.5 (the 3-power orders).** z^(3^j) - T^j(z) -+ 1 is a 3^j-th power at every row of level j + k, z = T^k(X).
  PROVED (`pow_level` on the + leg, `pow_level_minus` (K100, session 139) on the - leg, both for every j;
  `nine_plus`, `nine_minus` the instance j = 2).
- **L99.6 (the root).** A root u of order 3^(k+1) is a 3^j-th power modulo r iff 3^(k+1+j) | r - 1. PROVED
  (`cyc_pow`, `root_depth`, `root_three`); the - leg and side - forms WRITTEN by the same lemma.
- **L99.7 (what the slot carries).** g | 2 - e r: every character of r* modulo g is that of 2. PROVED (`slot_pow`).
- **L99.8 (the fixed square classes).** The numbers built from the base with a fixed quadratic character at a leg of
  level k are those with F a rational times a square in the field of the leg. Of this form gives fixed: PROVED
  (L99.1); fixed by the class gives this form: WRITTEN (odd degree 3^k, Chebotarev).
- **L99.9 (CL).** The cubic characters of X + 2, X - 2 and of the lower legs are not fixed by (leg, r mod 3^(k+2)):
  FALSE AS STATED as a law, instances k = 1, r = 19; k = 2, r = 109; k = 3, r = 163.
- **L99.10 (norm and ratio).** The slot fixes the norm of the Eisenstein prime above r modulo g; a cubic law fixes
  its ratio; independent at every gear g >= 5, so no cubic law closes a cell through the slot. WRITTEN (prior art:
  cubic reciprocity), MEASURED (test S: 7 gears, 2 levels, both values in every class).

## 10. Open items

- floorFree n for every n >= 1. OPEN. SL decided in session 139 (checked by primes-ce, reproduced in
  `session139b_out.txt`, section J): the odd part outside the base gears is one gear below F_k only at level 1 (base 3,
  - leg, gear 11, J = {5, 11}; base 7, + leg, gear 7, J = {5, 7}), none at levels 2 and 3; no base has it at two
  levels. The prediction holds; the child (tower period of that gear) is not opened.
- L99.3 for every a, L99.6 on side -, L99.8 (the converse), L99.10: WRITTEN, not in the kernel.
- The shadow's single-gear bases at level 1 (6n a square up to 2 and 3, 18n -+ 1 prime): the closed classes per gear,
  in the kernel as instances.
- From session 137: L98.5, L98.6, L98.7 in the kernel; F1 (e) of session 136. OPEN.

## 11. Files

- `work/S/session138.md` (this record); `work/S/session138b.py`, `session138b_out.txt` (the rows in hand);
  `work/S/session138c.py`, `session138c_out.txt` (the structural check); `work/S/session138_axioms.txt`.
- `C:/dev/primes/proofs/LineSK99Reach.lean` (and its object file).
- `work/S/session137.md`: record points of section 12.