# Session 140, line S: the walk read by depth

Child of S139 (the floor stop as its own part). S139 found the depth law and named the depth profile of the
floor-stop slot as the stop object. Here the depth law goes into the kernel, and the walk of K96 and K97 is read by
depth with the base left out.

## 0. Record points applied

Applied to `session139.md` before this session's work:
- H1 (a): the hypothesis |s| < F_k^2 and the instance k = 6, r = 19,123,127.
- H4 (iii): at k = 6 the second step returns to the lattice of level 6 (column 729, gear 4,373, other member
  4,375 = 5^4 * 7).
- Table X in two readings; the restated separating statement holds in the slot-held reading.
- (5, 7, -) added to the level-1 inverse pairs.
- `pow_level`, `pow_level_minus` recorded as the definition of the polynomial; the content of L99.5 is `pow_class`.
- DL, second half, recorded as decided (reproduced here, section 4).
The build logs `s139_lean_log.txt`, `s139_olean_log.txt` are removed from `work/S`.

## 1. Definitions

- Level k >= 0; N_k = 2 * 3^(k+1); F_k = N_k - 1 = 6 * 3^k - 1. N_0 = 6, F_0 = 5.
- `atDepth j a`: a = 1 or -1 modulo N_j. The depth d(a) of a (a prime to 6, a != +-1) is the largest j with
  `atDepth j a`. A gear of depth exactly d is a tower prime of level d and of no higher level, at least F_d.
- The lattice of level d: the columns x with 3^d | x. The level of a column x != 0 is v_3(x). The column of a gear g
  is the z with |1 - 6z| = g; its slot is the other member, 2 - g*.
- The walk: from a column, a step to the column of a prime dividing a composite member (pstep, K97). From a tower prime
  (or gear) r, a step goes to a gear of its slot. The walk ends at a twin column.
- The chain of levels of a walk r_0, g_1, ..., g_m: d_0 = d(r_0), d_i = d(g_i), and e = the level of the end column.

## 2. Pre-registration (written before the scripts were run and the kernel file was built)

### 2.1 What K50-K100 decide

| statement | decided by K50-K100? |
|---|---|
| D1 | in part. K89 `deep`, K94 `deep_mul`: the gears of a product are all deep at j iff those of each factor are, and `deep_mod` reads a deep number as +-1 mod 3^(j+1): the closure (a product of depth >= j factors has depth >= j). The cancel step for one factor is `split_one`, `split_neg` (K97), used inside `slot_no_deep`; the depth law itself is not in the kernel |
| D2 | no (follows from the cancel step) |
| D3 | in part: K87 `double_member` is the product of the two members of a window column; the depth of each member is not stated |
| D4 | in part: `slot_no_deep` (K97) is the size step; the level of the gear's column (`gear_col`, K100, gives the column, not its level) and the strict descent are not stated |
| D5 | no |
| H5 (i) | `cell_stop` (K100) gives the floor stop; the walk from it is not in the kernel |

### 2.2 Theory

- D1. In (Z/N_k)*/{+-1}, cyclic of order 3^k, the depth is the 3-adic valuation. If the least depth d < k were attained
  once, the other factors are +-1 mod N_(d+1), the product is +-1 mod N_(d+1) (since d + 1 <= k), and cancelling gives
  the one factor +-1 mod N_(d+1): depth > d. Kernel route: `pmOne` (a = +-1 mod N), closure under products, the cancel
  step, and a list form.
- D2. s = sigma g h of depth >= k > d(g) = d: cancel at N_d gives d(h) >= d; at N_(d+1), d(h) >= d + 1 would give
  d(g) >= d + 1. So d(h) = d.
- D3. 1 -+ 6x = 1 mod N_j iff 2 * 3^(j+1) | 6x iff 3^j | x; = -1 mod N_j never (3 does not divide 2 -+ 6x). So both
  members have depth v_3(x), the level of the column. With x = 3^k w: (1 - 6x)(1 + 6x) = 1 - N_k^2 w^2, so r* s = 1
  mod N_k^2: the slot is the inverse of r* modulo N_k^2, and the product of the slot gears' classes modulo N_k^2 is
  fixed by r.
- D4. The column of a gear g has level d(g) (D3 read at the gear's column). A step lands above the floor of its own
  level (|z| >= 3^(d(g))). A gear of depth >= D = d(r) in a composite slot needs |s| >= F_D^2 (`slot_no_deep`), so
  below that every step goes strictly lower. At k = 6, r = 19,123,127, the step to 4,373 keeps level 6.
- D5. (a) Lower when |s_i| < F_(d_i)^2; stays or rises only when |s_i| >= F_(d_i)^2. Least "stays": r = 23 (level 0,
  slot 25 = 5^2, gear 5 of depth 0). Least "rises": r = 83 (level 0, slot 85 = 5 * 17, gear 17 of depth 1).
  (b) The end is a twin column of level e: both members have depth e and are at least F_e.
  (c) The slot of a gear of depth D has depth exactly D. With D1 and D2: the least depth among the slot gears is at
  most D; if it is below D it is attained twice; at a two-gear slot the two depths are equal (both d <= D), or one is
  D and the other above D. So a step that rises from a two-gear slot has a partner step that stays.
- H5 (i). The column 3^(k-1) of the lattice of level k - 1 has members -(2 * 3^k - 1) and 2 * 3^k + 1; the column
  2 * 3^(k-1) has members -(4 * 3^k - 1) and 4 * 3^k + 1. The floor numbers are the members of these two columns,
  and the slot of each floor number is its partner. The floor-cell stop 4 * 9^k + 1 steps to the column 3^(k-1); its
  walk ends at once at a twin column of level k - 1 exactly when 2 * 3^k -+ 1 are both prime (k = 1: 37 to the column
  1 = (5, 7)).
- H5 (ii). A shape: a tuple of (w_i, e_i) with 3 not dividing w_i, w_i < 3^c, read as the members e_i (2 * 3^(k-c+1)
  w_i) + 1 of the columns w_i * 3^(k-c) of the lattice of level k - c. The product is 1 + 2 * 3^(k-c+1) sum(e_i w_i)
  + (terms divisible by 9^(k-c+1)) times 4. For k >= 2c + 1 it is +-1 mod N_k iff 3^c divides sum(e_i w_i) (up to
  sign). Such a shape gives, at every such level, a slot shape with gears of depth k - c. Its walk ends at the column
  w_i * 3^(k-c) when that column is twin: the end level is fixed at k - c by the shape, conditional on a twin column on
  the ray w_i * 3^j.
- H5 (iii). B = |s| / g with g < F_k; B in the window of level d iff B < F_d^2.

### 2.3 Predictions

| id | statement | prediction | refuted if |
|---|---|---|---|
| K | `LineSK101Depth` builds; D1 (`depth_pair`, `least_twice`), D2 (`two_depth`), D3 (`member_level`, `member_level'`, `member_prod`), D4 (`gear_level`, `lattice_above`, `step_down`), H5 (i) (`floor_col`, `cell_walk`) PROVED | 0 errors, no sorryAx | a statement needs another hypothesis |
| D1 | windows k = 1..4 (306 composite slots), rows in hand (144 composite slots) | 0 exceptions | one slot with its least depth attained once |
| D2 | every two-gear slot of the windows and rows: equal depths, or one equal to the slot's depth and the other above | 0 exceptions | one two-gear slot otherwise |
| D3 | every tower prime of the windows and rows: d(slot) = d(r) = level of the column | 0 exceptions | one exception |
| D4 | every step of every walk from the windows k = 1..3 and the rows: if |s| < F_d^2 (d the depth of the current prime) the level drops strictly | 0 exceptions; k = 6, r = 19,123,127: the step to 4,373 stays at level 6 | an in-window step that stays or rises |
| D5a | least stays r = 23, least rises r = 83 | as stated | another least instance |
| D5c | at a two-gear slot, a rising step has a partner step that stays | 0 exceptions | one exception |
| E | levels of the ends: below the starting level for every walk from the windows k = 1..3, except walks that rise | as stated | a walk ending at its starting level or above without a rise or stay on the way |
| G | peer's observations: no gear of a composite window slot has depth k or more; two-gear third kind: B has the depth of the small gear (3, 15, 34, 92); greatest depth {0: 7}; {0: 19, 1: 8}; {0: 51, 1: 22, 2: 6}; {0: 121, 1: 57, 2: 14, 3: 1} | reproduced | a count differs |
| DL | 45 / 163 gears, 2 / 36 / 55 rows | reproduced | a count differs |
| X2 | direct reading of table X: level 2 leaves 0..6 of 12 floor stops and 0..4 of 16 twins per base and leg; level 1 0..3 of 4 and 0..5 of 12 | reproduced | a range differs |
| C1 | H5 (i): A1 stops with both floor numbers prime end in one step at level k - 1 | k = 1 (37) in the windows | an A1 stop with twin floor pair whose walk does not end at once |

### 2.4 Second check, pre-registered after `session140b` ran and before `session140c` was written

Shapes (H5 (ii)). A shape of order c is a list of members 1 + e_i N_m w_i of the columns w_i 3^m (m = k - c,
3 not dividing w_i, 1 <= w_i < 3^c, e_i = +-1). Theory: the product is 1 + N_m sum(e_i w_i) + N_m^2 (...); for
k >= 2c - 1 (so that N_k divides N_m^2) it is 1 mod N_k iff 3^c divides sum(e_i w_i). (Correction of 2.2: the
hypothesis k >= 2c + 1 written there is more than needed; k >= 2c - 1 suffices.)

| id | statement | prediction | refuted if |
|---|---|---|---|
| SH1 | the two-member shapes of order 1 are exactly the four floor-cell families A1..A4 (s = -(a-1)(a+1), -(2a-1)(2a+1), (a-1)(2a-1), (a+1)(2a+1), a = 2 * 3^k) | identity at k = 1..14 | one shape outside the four, or one family missing |
| SH2 | every two-member shape of order c = 1, 2, 3 at k = 2c - 1 .. 14 gives s = 1 mod N_k | 0 exceptions | one exception |
| SH3 | the walk from a shape slot with r = |2 - s| prime: the first step lands on a column w_i 3^m of level m = k - c when the member is prime, and the walk ends at level m exactly when that column is a twin column | 0 exceptions | a walk ending at level m through another column |
| LT | the least twin column on the lattice of level e (x = 3^e w, 3 not dividing w, 1 -+ 6x both prime), e = 0..30 | exists at every e <= 30, least w below 200 | a level e <= 30 with no twin column for w < 10^5 |

### 2.5 Scorecard

| id | prediction | result | verdict |
|---|---|---|---|
| K | `LineSK101Depth` builds, 16 theorems, no sorryAx | builds, 0 errors; audit 1,393 theorems, sorryAx 0 | as predicted |
| D1 | 0 exceptions | 2,964 slot tests, 0 exceptions (counts D1..D4 count a prime once per walk through it; distinct counts, primes-ce: 458 distinct primes with a composite slot on the window and row walks, 0 exceptions; 296 two-gear slots, 54 with a gear above the slot's level; 1,049 distinct steps, 214 stay, 64 rise, none below F_D^2; every prime below 200,000 with a composite slot at its own level: 13,664, 0 exceptions) | as predicted |
| D2 | 0 exceptions | 2,070 two-gear slots, 0 exceptions; 319 of them hold one gear above the slot's depth | as predicted |
| D3 | 0 exceptions | 2,964 tests, 0 exceptions | as predicted |
| D4 | 0 exceptions; k = 6 instance stays | 2,514 steps, 0 exceptions (605 stay, 192 rise, all at |s| >= F_d^2); 19,123,127 (6) -> 4,373 (6) -> 5 or 7 (0) | as predicted |
| D5a | least stays 23, least rises 83 | 23 (slot 5^2), 83 (slot 5 * 17, depths 0, 1) | as predicted |
| D5c | a rising step at a two-gear slot has a partner that stays | 319 two-gear slots with a gear above, 0 exceptions | as predicted |
| E | window walks end below the start unless a stay or rise occurs | 1,009 window walks (k = 1..4), 0 exceptions; stronger: every one ends below its starting level | as predicted |
| G | peer's counts | 0 gears of depth >= k; B depth 3/3, 15/15, 34/34, 92/92; {0: 7}, {0: 19, 1: 8}, {0: 51, 1: 22, 2: 6}, {0: 121, 1: 57, 2: 14, 3: 1} | reproduced |
| DL | 45 / 163, 2 / 36 / 55 | 45 {0: 34, 1: 8, 2: 3}; 163 {0: 141, 1: 20, 2: 2}; all 2, some 36, none 55 | reproduced |
| X2 | 0..6 / 12, 0..4 / 16, 0..3 / 4, 0..5 / 12 | the same | reproduced |
| C1 | A1 stops with twin floor pair end in one step | k = 1, 37: both walks end at once at level 0 | as predicted |
| SH1 | order-1 shapes = A1..A4 | k = 1..14, 0 exceptions | as predicted |
| SH2 | 0 exceptions | 560 shapes (orders 1, 2, 3, k = 2c - 1..14), 0 exceptions | as predicted |
| SH3 | ends at level m only at a member column | 19 walks end at level m, all 19 at a member column | as predicted |
| LT | a twin column on every lattice e <= 30, least w below 200 | exists at every e <= 30; least w = 208 at e = 20 (also 337, 544, 208, 346, 470, 865 at e = 22, 23, 26, 27, 28, 30) | first clause as predicted; second clause FALSE AS STATED at e = 20 |

## 3. Kernel: `proofs/LineSK101Depth.lean` (imports `LineSK100Part`, namespace `LineS`, 16 theorems)

| name | statement |
|---|---|
| `pmOne N a` (def) | N divides a - 1 or a + 1 |
| `atDepth j a` (def) | `pmOne (2 * 3^(j+1)) a`: depth at least j |
| `pm_mul` | +-1 classes are closed under products |
| `pm_cancel` | a product and one factor +-1 mod N give the other factor +-1 mod N (any N) |
| `pm_neg` | `pmOne N (-a) <-> pmOne N a` |
| `pm_prod` | a list of factors +-1 mod N has product +-1 mod N |
| `depth_mono` | depth at least j gives depth at least i for i <= j |
| `depth_pair` | D1: in a product of depth >= k, if every factor but g has depth >= d + 1 (d < k), so does g |
| `least_twice` | D1, list form: a factor of depth <= d < k in a product of depth >= k has a second factor of depth <= d |
| `two_depth` | D2: g * h of depth >= k and g of depth exactly d < k give h of depth exactly d |
| `member_level` | D3: `atDepth j (1 - 6x) <-> 3^j divides x` |
| `member_level'` | D3: `atDepth j (1 + 6x) <-> 3^j divides x` |
| `member_prod` | D3: (1 - 6 * 3^k w)(1 + 6 * 3^k w) = 1 - N_k^2 w^2 |
| `gear_level` | D4: if |1 - 6z| = |g|, `atDepth j g <-> 3^j divides z`: the column of a gear has the gear's depth as level |
| `lattice_above` | D4: z != 0 on the lattice of level d is above the floor of level d |
| `step_down` | D4: s of depth >= k, s = p * c with p, c not +-1, |s| < F_k^2: p has depth < k |
| `floor_col` | H5 (i): the members of the columns 3^j and 2 * 3^j are -+(2 * 3^(j+1) -+ 1), -+(4 * 3^(j+1) -+ 1) |
| `cell_walk` | H5 (i): the floor-cell column -(2 * 3^(2j+1)) (`cell_stop`) steps to the column 3^j; if 2 * 3^(j+1) -+ 1 are prime that column is a twin column above the floor of level j |

Build: `lake env lean --threads=1 LineSK101Depth.lean`, 0 errors; olean written by hand. Audit
(`session140_axioms.txt`): 1,393 theorems, 0 errors, sorryAx 0; the new theorems use at most propext, Quot.sound,
Classical.choice.

## 4. Check (`session140b.py`, `session140c.py`)

### 4.1 Windows k = 1..4: composite slots, gears with depths (full tables in `session140b_out.txt`, section S)

Composite slots 7, 27, 79, 193. By greatest gear depth: k = 1 {0: 7}; k = 2 {0: 19, 1: 8}; k = 3 {0: 51, 1: 22,
2: 6}; k = 4 {0: 121, 1: 57, 2: 14, 3: 1}. No gear of depth k or more.

### 4.2 Walks (k = 1..3 in full in the output; k = 4 as chains)

Level 1, the seven sources and their walks:
- 37 (1) -> 5 (0), 7 (0); 53 (2) -> 5, 11 (0); 89 (1) -> 7, 13 (0); 127 (1) -> 5 (0);
- 163 (3) -> 7 (0), 23 (0) -> 5 (0); 233 (1) -> 5 (0), 47 (0) -> 7 (0); 251 (1) -> 11 (0), 23 (0) -> 5 (0).
Every window walk at k = 1..4 (1,009 walks) ends below its starting level. End levels by (k, start, end): k = 1:
all end at 0; k = 2: ends at 0 (58) and 1 (9); k = 3: 0 (201), 1 (31), 2 (5); k = 4: 0 (583), 1 (95), 2 (14). The
greatest end level is 0, 1, 2, 2 for k = 1, 2, 3, 4: the first step loses at least one level in the window
(`step_down`), and no window walk climbs back to its start.
Chains at k = 4 (start = d(r), which can exceed k): 68 distinct chains; the commonest (4, 0) 162, (4, 0, 0) 101,
(5, 0) 55, (4, 0, 0, 0) 33, (4, 1, 0) 33, (5, 0, 0) 35, (4, 1) 29.

### 4.3 The instance k = 6

r = 19,123,127 prime, r = -1 mod N_6, depth 6, slot 19,123,129 = 4,373^2. Walks: 19,123,127 (6) -> 4,373 (6) -> 5 (0)
and -> 7 (0). The gear 4,373 sits at column 729 (level 6), its slot 4,375 = 5^4 * 7. One stay, then a drop of six.

### 4.4 Rows in hand: 144 composite slots

Every walk from the 144 rows (bases 1..12, r < 3,000,000, levels 1..14), chains in the output. Rows lie outside the
window of their level, and there the walk can rise and end above its start: base 4, level 1, r = 13,751 (depth 1),
slot 13,753 = 17 * 809: 17 has depth 1 (stays; (17, 19) twin, end level 1), 809 has depth 3 (rises by two; (809, 811)
twin at column 135, end level 3). Base 9, r = 157,303 (depth 3): slot 17 * 19 * 487, 487 of depth 4.
End levels of row walks: the greatest is 3 (one walk), then 2 (9 walks).

### 4.5 Shapes and lattice twins (`session140c_out.txt`)

SH1: the order-1 two-member shapes are the four floor-cell families at every k = 1..14. SH2: 560 shapes, s = 1 mod
N_k at every one. SH3: of 95 shape slots with r prime (some repeat across orders), 19 walks end at level m = k - c, all at a member column.
Instances of a walk ending at level m: k = 2, 701 -> 19 ((17, 19), level 1); k = 3, 5,669 -> 107 ((107, 109),
level 2); k = 4 and k = 5, 72,901 = 36 * 45^2 + 1 -> 271, 269 ((269, 271), level 2, both walks); k = 6, 4,780,781 ->
2,269 ((2,267, 2,269), level 3); k = 7, 33,054,317 -> 9,719 ((9,719, 9,721), level 4).
LT: the least twin column on the lattice of level e, e = 0..30: w = 1, 1, 2, 5, 20, 29, 32, 14, 22, 4, 140, 35, 58,
11, 2, 44, 13, 14, 10, 119, 208, 5, 337, 544, 35, 41, 208, 346, 470, 34, 865 (table in the output).

## 5. The statements

D1. PROVED (`depth_pair`, `least_twice`, from `pm_cancel`, `pm_prod`). K89 `deep` and K94 `deep_mul` give the
closure (a product of gears all of depth >= j is deep at j) and nothing about a single shallow factor; the law is new
in K101. General form: `pm_cancel`, `pm_mul`, `pm_prod` hold at any modulus N and any list; `depth_pair`,
`least_twice`, `two_depth` are stated for the moduli N_j = 2 * 3^(j+1) (record point, session 141 brief). Mechanism: at N_(d+1), the factors of depth > d are all +-1, so their
product is +-1; the product of everything is +-1 (depth >= k > d); cancelling leaves the last factor +-1 at N_(d+1).
A factor of least depth d < k cannot stand alone.

D2. PROVED (`two_depth`). Check: 2,070 two-gear slots, 0 exceptions.

D3. PROVED (`member_level`, `member_level'`): the members 1 -+ 6x are 1 mod N_j exactly when 3^j | x, and never -1
mod N_j (both are 1 mod 3). So both members of a column of level D have depth D, and the slot of a gear has the
gear's depth. Beyond D1: on the lattice of level k, x = 3^k w, the product of the two members is 1 - N_k^2 w^2
(`member_prod`): the slot is the inverse of r* modulo N_k^2, and the gears of the slot carry classes modulo N_k^2 whose
product is fixed by r* (the inverse of r* mod N_k^2), not only by its class mod N_k. And 1 + 36x^2 is a tower prime of
depth 2D + 1 whenever it is prime, with slot the product of the two members of the column x.

D4. PROVED.
- A step lands on the lattice of level d(g): `gear_level`.
- It lands above the floor of its own level: `lattice_above` (z != 0 since g != +-1).
- Strict descent: `step_down`: a composite slot of depth >= k below F_k^2 has no gear of depth k. The size alone
  decides; the slot of a tower prime r of depth k satisfies |s| <= r + 2, so for r < F_k^2 - 2 every first step goes
  strictly down. |s| = F_k^2 needs F_k prime and F_k^2 - 2 prime: k = 6 is the instance (F_k^2 - 2 prime and F_k
  prime only at k = 6 for k <= 400, peer's check).
- Floor stop: a step from a tower prime of level k to a gear g < F_k: g has depth < k (`class_floor`), its column is
  on the lattice of level d(g) and above that level's floor. A floor stop is a tower prime whose every step goes to a
  level below k; in the lattice reading every step is "above its own floor", and the floor stop is the statement
  that it lands below the floor of level k.

D5 (record point, session 141 brief: (a), (b), (c) are WRITTEN; the kernel holds the pieces `step_down`,
`member_level`, `member_level'`, `class_floor`, `two_depth`, `pm_prod`, and the assemblies below are written).
(a) WRITTEN from `step_down`: drop when |s| < F_D^2; stay or rise needs |s| >= F_D^2. Least stay 23 (slot 25,
gear 5); least rise 83 (slot 85 = 5 * 17, gear 17 of depth 1). The rise is decided by the slot holding a gear
+-1 mod N_(D+1); at a two-gear slot, by D2, the partner then has depth exactly D (83: 5 has depth 0 = D).
(b) WRITTEN from `member_level`, `class_floor`: the end is a twin column x of level e = v_3(x); both members have depth e (`member_level`) and are at least
F_e (`class_floor`, or 6 * 3^e - 1 <= |1 -+ 6x| directly from 3^e <= |x|).
(c) WRITTEN from `least_twice`, `two_depth`, `pm_prod`, `member_level'`: at a slot of depth exactly D the least gear depth is at most D
(all above D would give the slot depth > D); if it is below D it occurs at least twice. Forbidden: a slot with one
gear of depth < D and all others of depth > D; a two-gear slot with depths (d, d') with d != d' unless the smaller
is D; a slot with all gears above D. So a rise from a two-gear slot always has a partner step that stays (D5c), and a
walk that rises from a two-gear slot has a sibling walk of equal level at the same step.

## 6. Mechanism

- Why the least depth pairs: (Z/N_k)*/{+-1} is cyclic of order 3^k and the depth is the 3-adic order of the class.
  The classes of depth > d form a subgroup; a product landing in the subgroup of depth >= k from factors outside
  the subgroup of depth > d needs at least two such factors, because one factor outside a subgroup times elements
  inside stays outside.
- What a step does to the level: the gear g of the slot has a column z (|1 - 6z| = g), and 3^j | z exactly for
  j <= d(g). The level of the next column is the depth of the gear. A gear of depth >= D is at least F_D, so two such
  factors, or one with a cofactor, cost F_D^2 in size: below F_D^2 the step drops.
- Where the end's level comes from: the end is a twin column; its level is the 3-adic valuation of the column. The
  walk reaches level e only through a gear of depth e, and every gear of a composite slot of depth D below F_D^2 has
  depth < D. Upward moves need a slot of size >= F_D^2, that is a tower prime above the window of its own level.
- The shapes. A product of members of columns w_i 3^m is 1 + N_m sum(e_i w_i) mod N_m^2; for k >= 2c - 1 it is a slot
  of depth >= k iff 3^c | sum(e_i w_i). The four floor-cell families of K98/K100 are exactly the order-1 two-member
  shapes. The pair (w, +)(w, -) gives 1 - N_m^2 w^2, depth 2m + 1, the tower prime 36x^2 + 1 at x = 3^m w.

Prior art: the depth is the 3-adic valuation of a - +-1 in the cyclic group (Z/2 * 3^(k+1))*/{+-1}; D1 is the
ultrametric inequality for a product.

## 7. H5, the converging question

(i) DECIDED. The walk from a floor-cell stop (order-1 shape) lands on the floor columns 3^(k-1), 2 * 3^(k-1) of level
k - 1 (`floor_col`, `cell_walk`) when the member is prime, and ends there at level k - 1 exactly when that column is
twin (SH3). Instances: k = 1 (37, 53, 89), k = 2 (593 -> 17, 701 -> 19), k = 3 (5,669 -> 107). In every other
floor-cell walk among k = 1..14 the member column is not twin and the walk drops to level 0 or 1.
(ii) DECIDED as a structural family: the shapes of order c give, at every level k >= 2c - 1, slots of depth >= k
whose gears (when the members are prime) have depth k - c. 560 shapes, 0 exceptions (SH2). The walk from such a
tower prime ends at level k - c exactly at a twin member column (SH3, 19 of 19). The family is fixed by (c, w_i, e_i)
alone, not by the base.
(iii) DECIDED in the windows. Two-gear third kind: B has the depth d of the small gear (D2); over k = 1..4,
d = 0 at 119, d = 1 at 23, d = 2 at 2 of the 144. B < F_d^2 in 2 of 3 (k = 1), 3 of 15 (k = 2), 3 of 34 (k = 3),
0 of 92 (k = 4); the pairs (k, d) with B < F_d^2: (1, 0) (B = 23 twice), (2, 1) (89, 127, 73), (3, 1) (181, 233),
(3, 2) (379). At d = 0, B < 25 leaves only B = 23; at d >= 1, B < F_d^2 needs the small gear of depth d >= 1 too, so
|s| < F_k^2 forces d well below k. The kinds of B at its own level:
in-window B: third 2 (k = 1), floor 2 and twin 1 (k = 2), floor 1, third 1, twin 1 (k = 3); out-of-window B: third
1, 5, 19, 64 and twin 0, 7, 12, 27 and floor 0, 0, 0, 1 for k = 1..4.
(iv) DECIDED: a rise from depth D needs |s| >= F_D^2 and a slot gear +-1 mod N_(D+1). The walk is steered by the
choice of gear at each step; a rise is available exactly at the slots that hold a gear of depth > D, and at a
two-gear slot the other gear then stays at D (D2).

Which theorem each reaches:
- D1..D4 and the shapes are base-free laws (no base appears); they reach `baseFree` (K83) in form, as statements
  about every tower prime of every level. They reach neither `windowFree` (K87) nor `twinUnb` (K97): inside the
  window the walk only goes down (`step_down`), so the window walk ends below its starting level.
- The converging statement in the depth reading: "for every e there is a walk that ends at level >= e" implies
  `twinUnb`: a twin column of level e has members >= F_e (D5b). It is reached by a walk from a shape of order c at
  level e + c exactly when a member column is twin (SH3), and from 36x^2 + 1 when that is prime. Stop object: the
  twin columns of the lattice of level e (LT: present at every e <= 30, least w up to 865). Next test: on the lattice
  of level e, the twin columns x = 3^e w against the shapes.
  Record point (session 141 brief): every twin column is the end of the walk from itself, so "for every e some walk
  ends at level >= e" is "twin columns exist at levels >= e for every e", which is `twinUnb` itself; the walk adds no
  condition. Content lies in a walk from a given object (a row of one base, a shape, a tower prime of level k) whose
  end level grows. The statement is recorded with that reading. Next test as written before: for which w the column is a member of a shape of order
  c whose r is prime, so that the twin column is an end; and the reverse step, from a twin column of level e to
  the tower primes of level > e whose slot holds a member of that column, by `member_prod` and D2.

## 8. Counterpoints and adjudications

- LT, second clause (least w < 200), FALSE AS STATED at e = 20 (w = 208). Counterpoint: the clause was a size guess
  with no construction behind it. Adjudication: the first clause (a twin column on every lattice e <= 30) stands as
  MEASURED; the size of the least w carries no structure and is dropped.
- The pre-registered hypothesis of the shapes, k >= 2c + 1, was stronger than needed; k >= 2c - 1 holds (SH2 ran from
  k = 2c - 1). Counterpoint: at k = 2c - 1 the square term N_m^2 is at the edge of divisibility by N_k.
  Adjudication: N_k | N_m^2 iff k + 1 <= 2m + 2, that is k >= 2c - 1; SH2 at k = 2c - 1 (c = 2: k = 3; c = 3: k = 5)
  0 exceptions.
- E (window walks end below the start): it holds at all 1,009 window walks; outside the window r = 13,751 (level 1)
  ends at level 3. Counterpoint: "below the start" could be a window-size effect. Adjudication: the first step is
  PROVED strictly down in the window (`step_down`); the later steps leave the window of their own level only when the
  current prime is >= F_d^2 for its own depth d; the full statement for every window walk is OPEN (section 10).

## 9. Laws

- **L101.1 (depth law).** PROVED (`depth_pair`, `least_twice`).
- **L101.2 (two gears).** PROVED (`two_depth`).
- **L101.3 (the column's level is the members' depth).** PROVED (`member_level`, `member_level'`, `gear_level`).
- **L101.4 (the square slot).** PROVED (`member_prod`): r = 36x^2 + 1 prime is a tower prime of depth 2 v_3(x) + 1
  whose slot is the product of the members of the column x.
- **L101.5 (descent in the window).** PROVED (`step_down`).
- **L101.6 (floor-cell step).** PROVED (`floor_col`, `cell_walk`).
- **L101.7 (shapes).** PROVED in writing (section 6; algebra of 1 + N_m u); MEASURED 560 shapes, 0 exceptions. The
  four floor-cell families are the order-1 two-member shapes.
- **L101.8 (end at a member column).** MEASURED: 19 of 19 shape walks that end at level k - c end at a member column.
- **L101.9 (window walks end low).** MEASURED: 1,009 window walks (k = 1..4), 0 end at or above the starting level.

## 10. Open items

- OPEN: every walk from a tower prime of level k below F_k^2 ends below level k. MEASURED by primes-ce at k = 5..9:
  527, 1,357, 3,725, 10,122, 28,017 sources with a composite slot, 0 with a walk ending at level k or above; greatest
  end level 3, 4, 5, 6, 7 (k - 2 from k = 4 on). Rows ending above their start: base 4, 13,751 (level 1) to 809
  (level 3); base 7, 73,961 (level 1) to 1,999 (level 2). Next test: write the bound on the
  later steps (each prime is at most (previous slot)/5) against F_d^2 for the current depth, and decide whether a
  later step can rise back to k.
- OPEN: L101.7 into the kernel (the shape product mod N_k). Next test: `shape_two` for two members, then a list form.
- OPEN: the stop object, twin columns of the lattice of level e, read from the walk: next test as in section 7.

## 11. Files

- `work/S/session140.md` (this file), `session140b.py` + `session140b_out.txt` (69 KB), `session140c.py` +
  `session140c_out.txt`, `session140_axioms.txt`.
- `C:/dev/primes/proofs/LineSK101Depth.lean` (imports `LineSK100Part`), olean written by hand.
