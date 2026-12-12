# Session 134, line S: the ray, and what it carries from position to position

Parent: session 133 (`session133.md`). Session 133 proved that alignment is the depth of the support (the primes of
M^2 - 1) and that no integer polynomial step carries twin status. It left the ray step M -> 3M as the one step that
keeps the floor square and raises the cap, and named RS (ray supports) as the next test. This session puts the strike
rule of a ray in the kernel and asks one question: does anything a ray carries from position to position decide a
twin position?

## 0. Record points from the check of session 133

Applied to `session133.md` (section 0.1 there, and labels in place):
- the M + 1 side of the inherit case (c(-1)^2 = 1) is WRITTEN; `inherit_twin` is the M - 1 side (L94.3);
- "M's twin property reaches c(M) only through M mod K_c" is labelled a reading of `fresh_twin` (L94.3);
- the level formula and the base counts (3^omega at level 1, 9^omega at level 2) are labelled WRITTEN and computed
  (L94.2);
- "no step both raises the level and keeps the size under the floor square" is labelled WRITTEN over the listed steps
  (section 4);
- prior art for the ray in one line: covering sets for k * b^n -+ 1 (Sierpinski and Riesel for base 2; Brunner,
  Caldwell, Krywaruczenko and Lownsdale 2009 for every base; Brier for both signs at once). `ray_cover` (K88) is an
  instance for the pair of members. It is not re-derived here.

## 0.2 Record points from the check of this session (applied in session 135)

- Section 3.1, audit names: on propext alone `nine_pow`, `pos_sq`, `ray_shift`; on propext and Quot.sound
  `dist_square`, `dist_law`, `meets_neg`, `meets_mod`, `member_strikes`. The counts 40 / 5 / 3 stand.
- L95.3: "every gear q <= 2j + 2 is recurring at j" is WRITTEN (one line from `period_le_half` and `first_iff`).
- L95.2: the passage from the roots of x^(2P) = 1 (`orbit_roots`) to the 2 P_q classes of w is one WRITTEN step;
  computed below 100, 0 exceptions.
- L95.7: "the carried condition is read from gcd(M_j^2 - 1, C_j)" is WRITTEN; the check found 0 mismatching rows of
  104. L95.7 and the Part 4 decision are WRITTEN.
- C1 at w = 35 failed at j = 11 (37200869, 37200871, periods 18600434 and 1240029); the adjudication stands.
- Prior art for the positions of a ray free of the gears of small period: the covering-set work (Sierpinski, Riesel,
  Brier; every base in Brunner, Caldwell, Krywaruczenko and Lownsdale 2009).
## 1. Definitions

- The ray of w (w >= 1): positions M_j = 6 * 3^j * w, j >= 0 (`rayOf`, K92).
- A gear is a prime q >= 5. Gear q strikes position j when q | M_j^2 - 1. Gear q meets the ray when it strikes some
  position of it (kernel: `meets q w`).
- The period P_q is the least P >= 1 with q | 9^P - 1 (kernel: `isPeriod q P`).
- The depth d(q) = v_3(q^2 - 1) - 1. Side + when 3 | q - 1, side - when 3 | q + 1.
- At position j, a gear of the support is recurring when it strikes an earlier position of the same ray, and a first
  appearance otherwise.
- The window at position j: M_j + 1 < F_j^2, F_j = 6 * 3^j - 1; it reads w < 6 * 3^j - 2 (`window_eq`) and passes to
  every later position (`ray_window`). Under it, position j is a twin center iff it is aligned at level j
  (`aligned_twin`, `twin_level`, `aligned_iff_deep`).

## 2. Pre-registration (written before any computation)

### 2.1 Theory

- **R1.** (3^d M)^2 - 1 = 9^d (M^2 - 1) + (9^d - 1). So a common prime of M^2 - 1 and (3^d M)^2 - 1 divides 9^d - 1,
  and a prime of M^2 - 1 and 9^d - 1 divides (3^d M)^2 - 1. With q prime to 3 the second also runs backward. With the
  period, q | 9^d - 1 iff P_q | d. So once q strikes position i, it strikes j iff P_q | j - i: the strikes are none or
  one class modulo P_q.
  - K92 already has `ray_period`: q | 3^L - 1 carries a strike from j to j + L, member by member. It gives the
    forward direction for multiples of a known L. It does not give that two strikes are P_q apart (the converse), nor
    the period as a least exponent. `ray_square` and `ray_coprime` (K94) are the case d = 1 (9 - 1 = 8, no gear).
- **R2.** Gear q strikes position j iff M_j = +-1 mod q, that is 6w * 3^j = +-1. So it meets the ray of w iff 6w lies
  in the set +-<3> mod q. That set is the orbit of 1 under x -> 3x and the mirror x -> -x; it has 2 P_q elements
  (ord(3) = 2 P_q when -1 is a power of 3, and ord(3) = P_q odd otherwise). In the field Z/q the elements with
  x^(2P) = 1 are at most 2P (roots of X^(2P) - 1), and the 2P elements +-3^j (j < P) are among them, so they are all
  of them: q meets the ray of w iff q | (6w)^(2 P_q) - 1.
  - The classes of w met: w = +-6^(-1) 3^j mod q, 2 P_q nonzero classes; closed under w -> 3w and w -> -w.
  - A gear meets every ray whose w it does not divide iff 2 P_q = q - 1 (then +-<3> is every nonzero class).
  - K92 has `ray_class` (dependence on w mod q) and `ray_zero_free` (q | w: never struck). Neither gives the orbit or
    the count.
- **R3.** A first-appearance gear at j has P_q > j: if P_q <= j it would strike j - P_q first. The recurring strikes
  at j are exactly the primes q of the supports at i < j with P_q | j - i (R1): fixed by the earlier supports and
  their periods. The exponent of q at j is not fixed by them. K50-K94 do not decide either half.
- **R4.**
  - P_q | (q - 1)/2 (9^((q-1)/2) = 3^(q-1) = 1). So every power of 3 dividing P_q divides q - 1.
  - (a) On the - side 3 does not divide q - 1, so 3 does not divide P_q.
  - (b) On the + side v_3(P_q) <= v_3(q - 1), with equality iff P_q does not divide (q - 1)/3, iff
    q does not divide 3^((q-1)/3) - 1 (a cube root of 1 whose square is 1 is 1), iff 3 is not a cube mod q. The last
    step: "3 a cube gives 3^((q-1)/3) = 1" is one line; the converse is Euler's criterion for cubes (cyclic group),
    prior art.
  - (c) 3^(k+1) | P_q gives 3^(k+1) | q - 1, so q is deep at k.
  - (d) At a row q of a tower at level k (q | T^k(X) - M, q | M^2 - 1), with X = u + 1/u and v = u^(3^k):
    v + 1/v = T^k(X) = +-1, so (v - 1/v)^2 = (v + 1/v)^2 - 4 = -3 at every row. In integers:
    9^k (T^k(X)^2 - 4) = (X^2 - 4) tdr(k, X)^2 (tdr = the derivative product of K94), so
    (X^2 - 4) tdr(k, X)^2 = -3 * 9^k mod q at every row. The tower coordinate fixes the order of u (3^(k+1) or
    2 * 3^(k+1), `edge_order`, K69), and v is a primitive cube or sixth root of 1 at every level: -3 = (v - 1/v)^2 is
    the same identity at every k. P_q is the order of 9 = (-3)^2, a property of q alone. Prediction: the tower
    coordinate fixes the depth and leaves the 3-part of P_q free in [0, v_3(q - 1)].
  - What K69-K73 already say about 3 at a row: `gear_three` (K69) reads the depth from q = 6n' +- 1;
    `gate_character` (K61) says X^2 - 4 is a square mod q at a row iff q = 1 mod 3; `three_reads` and `three_block`
    (K71) read Legendre symbols of 3m + 1 by reciprocity. None of them states the period of 9.
- **R5.** w = product of (9^P - 1) over P <= B is a multiple of every gear of period <= B, so no such gear meets its
  ray (`ray_zero_free` in another form). On a ray met by no gear of period <= B, two positions at distance d <= B share
  only gears of period dividing d, none of which meets: B + 1 consecutive positions have pairwise coprime M_j^2 - 1.
  The condition on w is a class condition modulo each gear: w not in +-6^(-1)<3>. For the gears with 2 P_q = q - 1
  only w = 0 mod q qualifies.
- **Twin positions.** A prime member p of position i is a first appearance there (it exceeds every member of an
  earlier position), so P_p > i, and p strikes i + t P_p for every t, where it divides a larger member: those
  positions are not twin centers. At position i + 1 the supports are coprime (`ray_coprime`). Inside the window, a gear
  deep at level j dividing a member at position j is the member itself (a cofactor r = +-1 mod 2 * 3^(j+1), r > 1,
  would be at least F_j).

### 2.2 Statements, what K50-K94 decide first, prediction

| id | statement | K50-K94 | prediction |
|---|---|---|---|
| R1 | distance law for every d and M; one class of positions mod P_q | forward for multiples of L: `ray_period`, `ray_period_mul`; d = 1: `ray_square`, `ray_coprime`. Converse and the period: not decided | PROVED |
| R2 | meets iff q \| (6w)^(2P) - 1, iff 6w = +-3^j; 2P classes; closed under 3 and mirror; every ray iff 2P = q - 1 | `ray_class`, `ray_zero_free` only | PROVED, including the count 2P and the "every ray" criterion |
| R3 | first appearance at j has P > j; recurring strikes at j fixed by earlier supports and periods | not decided | PROVED (both halves) |
| R4 (a)-(c) | - side: 3 does not divide P; + side: v_3(P) <= v_3(q - 1), equality iff q does not divide 3^((q-1)/3) - 1; 3^(k+1) \| P gives deep at k | not decided (K69 reads depth, not period) | PROVED; "3 a cube gives strict inequality" PROVED; the converse WRITTEN (Euler's criterion for cubes, prior art) |
| R4 (d) | (X^2 - 4) tdr^2 = -3 * 9^k mod q at every row; tower coordinate leaves v_3(P) free | `gate_character` gives the square class of X^2 - 4 | identity PROVED; "free" by two primes of the same depth with different v_3(P) in the kernel; computed distribution |
| R5 | for every B a ray met by no gear of period <= B; B + 1 consecutive positions pairwise coprime | `ray_zero_free` gives no strike for w = 0 mod each listed gear | PROVED |
| T | a prime member of position i: P > i; positions i + t P not twin centers; window deep gear = the member | `ray_coprime` for i + 1 | PROVED |

### 2.3 Computed predictions (Part 2), each able to fail

- **C1, twin positions, j = 0..12.** w = 1: {0, 1}. w = 5: {0, 2, 3}. w = 7: {0}. w = 11: {1}. w = 35: none.
  w = 385: {0}. w = 401: none (`ray_cover`: every position struck by 5, 7, 13 or 73). w = w_6: none.
- **C2, the least w of R5 for B = 6.** The gears of period <= 6 are 5 (2), 7 (3), 13 (3), 41 (4), 11 (5), 61 (5),
  73 (6). 5, 7 and 11 have 2P = q - 1, so 385 | w. Allowed classes: w mod 13 in {0, 1, 3, 4, 9, 10, 12}; w mod 41 not
  in {7, 16, 19, 20, 21, 22, 25, 34}; w mod 61 not in {10, 17, 26, 29, 30, 31, 32, 35, 44, 51}; w mod 73 not in
  {4, 12, 23, 32, 35, 36, 37, 38, 41, 50, 61, 69}. Prediction: w_6 = 770 (385 fails mod 13: 385 = 8).
- **C3, strikes R1/R3 do not give.** Every recurring strike in Table A is predicted from the earlier rows by R1
  (q in an earlier support at i, P_q | j - i), and every such prediction is a strike: 0 exceptions either way. Every
  first appearance at j has P_q > j: 0 exceptions. The strikes R1 and R3 do not give from earlier rows are exactly the
  first appearances, and every position j >= 1 of every ray has at least one: 0 positions without one.
- **C4, deep first appearances in the window.** Among the first-appearance primes at window positions, the ones deep
  at level j are exactly the prime members at window positions: 0 exceptions.
- **C5, Table B.** For 5 <= q < 100, 2 P_q = q - 1 exactly for q in {5, 7, 11, 17, 19, 23, 29, 31, 43, 47, 53, 59,
  71, 79, 83, 89} and not for {13, 37, 41, 61, 67, 73, 97}. The number of nonzero classes of w met is 2 P_q: 0
  exceptions. The rule "meets iff q \| (6w)^(2P) - 1" agrees with a direct scan of positions for every ray of Table A:
  0 exceptions.
- **C6, period against depth (primes 5 <= q < 20000).** 3 does not divide P_q on the - side: 0 exceptions.
  v_3(P_q) <= v_3(q - 1): 0 exceptions. Equality iff q does not divide 3^((q-1)/3) - 1 iff 3 is not a cube (checked
  by a direct search for a cube root, q < 5000): 0 exceptions. On the + side at depth d = 1 the values
  v_3(P) = 0, 1, 2 all occur; at d = 2 the values 0, 1, 2, 3 all occur.
- **C7, cleared ray.** On the ray of w_6 every pair of positions at distance <= 6 among j = 0..12 has coprime
  M_j^2 - 1: 0 exceptions. Every gear of period <= 6 is absent from its Table A rows.
- **C8, twin positions block.** For every twin position i in Table A, each member prime p has P_p > i, and the
  positions i + t P_p <= 12 are not twin centers: 0 exceptions.

### 2.4 Scorecard

| id | prediction | result |
|---|---|---|
| R1 | PROVED | PROVED: `dist_square`, `dist_law`, `dist_back`, `period_dvd`, `strike_class` |
| R2 | PROVED with count and every-ray criterion | PROVED: `meets_pm`, `meets_neg`, `meets_mod`, `meets_three`, `orbit_roots`, `meets_iff_orbit`, `meets_iff_pow`, `meets_every_iff` |
| R3 | PROVED | PROVED, and stronger: freshness is a property of (q, j) alone (`first_iff`), and the recurring strikes are read off one fixed integer per position (`recur_iff`) |
| R4 (a)-(c) | PROVED; cube converse WRITTEN | as predicted: `period_three`, `period_minus`, `period_deep`, `cube_test`, `three_part`, `period_cube`, `cube_root_one`; the converse of `cube_root_one` WRITTEN (Euler's criterion for cubes), computed q < 5000 |
| R4 (d) | identity PROVED; v_3(P) free | as predicted: `tdr_sq`, `row_three`, `period_free` |
| R5 | PROVED | PROVED: `class_free`, `cleared_coprime`, `cleared_window`, `cleared_exists` |
| T | PROVED | PROVED: `member_first`, `member_period`, `twin_blocks`, `window_member` |
| C1 | twin positions as listed | 7 of 8 rays held. **w = 35 refuted**: a twin center at j = 11 (37200869, 37200871), predicted none (section 6.1) |
| C2 | w_6 = 770 with the listed classes | held exactly |
| C3 | 0 / 0 / 0 | held: 405 strikes, 83 recurring, 322 first appearances; 0 exceptions to R1 either way; 0 first appearances with P <= j; 0 positions j >= 1 without a first appearance |
| C4 | deep first appearances in the window = prime members | held: 52 = 52, 0 exceptions |
| C5 | the 16 gears with 2P = q - 1; 2P classes; rule = scan | held exactly; 0 and 0 exceptions |
| C6 | 0 / 0 / 0 / 0; all values at d = 1, 2 | held: 2260 primes, 0 exceptions in each check; d = 1: v_3(P) in {0, 1, 2}, d = 2: in {0, 1, 2, 3} |
| C7 | 0 pairs; no gear of period <= 6 | held |
| C8 | 0 exceptions | held: 18 member primes |

## 3. Results

### 3.1 Kernel: LineSK95Period

The file imports LineSK94Carry and has 803 lines, 2 definitions (`isPeriod`, `meets`) and 48 theorems.
- Build history: the first build failed at line 1 (the file had been re-saved with a byte-order mark); then four
  errors (an `IsDomain (ZMod q)` instance needed in a statement, so `orbit_roots` takes `[Fact q.Prime]`; a
  `DecidableEq` instance mismatch inside `nthRootsFinset`, closed by `Subsingleton.elim`; a cast rewrite; a `simp`
  with no progress). The three laws `first_iff`, `recur_iff`, `period_le_half` were added after the check (section
  6.4), with one rewrite error on the way. Final build: exit 0, empty log.
- Audit through K95: 1270 lines, 0 errors, 0 sorryAx. New theorems: 40 on propext, Classical.choice and Quot.sound;
  5 on propext and Quot.sound (`dist_square`, `dist_law`, `meets_neg`, `meets_mod`, `member_strikes`); 3 on propext only
  (`nine_pow`, `pos_sq`, `ray_shift`).

| part | theorems |
|---|---|
| R1 | `dist_square`: (3^d M)^2 - 1 = 9^d (M^2 - 1) + (9^d - 1). `dist_law`: if q \| M^2 - 1, then q \| (3^d M)^2 - 1 iff q \| 9^d - 1 (any integer q). `dist_back`: if q is prime to 3 and q \| 9^d - 1, then q \| (3^d M)^2 - 1 iff q \| M^2 - 1. `period_dvd`: q \| 9^d - 1 iff P \| d. `strike_class`: if q strikes position i, it strikes j iff P \| j - i (both directions, j above or below i). Helpers `nine_pow`, `pos_sq`, `ray_shift`, `cop_three` |
| the period | `isPeriod q P` (least P >= 1 with q \| 9^P - 1). `fermat_half`: q \| 9^((q-1)/2) - 1. `period_of_prime`: every gear has a period. `period_half`: P \| (q - 1)/2. `period_sub_one`, `period_le_half` |
| R2 | `meets q w`. `meets_pm`: q strikes j iff q \| M_j - 1 or q \| M_j + 1. `meets_neg` (mirror w -> -w), `meets_mod` (only w mod q matters), `meets_three` (w -> 3w). `orbit_roots`: in Z/q, X^(2P) = 1 has exactly 2P roots, the elements +-3^j with j < P. `meets_iff_orbit`: q meets the ray of w iff 6w = +-3^j mod q for some j < P. `meets_iff_pow`: iff q \| (6w)^(2P) - 1. `meets_every_iff`: q meets every ray whose w it does not divide iff 2P = q - 1. Helpers `meets_pow`, `zmod_nine`, `zmod_ne`, `gear_not_six` |
| R3 | `first_lt_period`, `first_iff`: a gear striking j strikes no earlier position iff j < P. `recur_iff`: it strikes an earlier position iff q \| 9^d - 1 for some 1 <= d <= j |
| R4 | `period_three`: 3^a \| P gives 3^a \| q - 1. `period_minus`: q = 2 mod 3 gives 3 not dividing P. `period_deep`: 3^(k+1) \| P gives q deep at k. `cube_test`: (for 3 \| q - 1) P \| (q-1)/3 iff q \| 3^((q-1)/3) - 1. `three_part`: with 3^a exactly dividing q - 1, a >= 1: 3^a \| P iff P does not divide (q-1)/3. `period_cube`: 3^a \| P iff q does not divide 3^((q-1)/3) - 1. `cube_root_one`: q \| x^3 - 3 gives q \| 3^((q-1)/3) - 1. `period_free`: 19 and 73 are both of depth exactly 1 on the + side, with periods 9 and 6. `tdr_sq`: 9^k (T^k(X)^2 - 4) = (X^2 - 4) tdr(k, X)^2. `row_three`: q \| T^k(X) - M and q \| M^2 - 1 give q \| (X^2 - 4) tdr(k, X)^2 + 3 * 9^k |
| R5 | `class_free`: if no gear dividing 9^L - 1 strikes position r, none strikes r + L t. `cleared_coprime`: if no gear dividing 9^d - 1 meets the ray, positions i and i + d have coprime M^2 - 1. `cleared_window`: if no gear of period <= B meets the ray, any two positions at distance <= B have coprime M^2 - 1. `cleared_exists`: for every B such a w >= 1 exists (the product of 9^P - 1, P <= B) |
| twin positions | `member_strikes`. `member_first`: a prime member of position i divides no M_i'^2 - 1 with i' < i. `member_period`: its period exceeds i. `twin_blocks`: it strikes position i + t P (t >= 1), and that position is not a twin center. `window_member`: inside the window, a prime q dividing a member of position j with 3^(j+1) \| q -+ 1 is the member itself |

### 3.2 The decisions

- **R1. PROVED.**
  - Before this session: `ray_period` (K92) carries a strike forward by a multiple of a known L with q \| 3^L - 1, one
    member at a time; `ray_square`, `ray_coprime` (K94) are d = 1.
  - New: the converse. Two strikes of one gear on one ray are a multiple of P_q apart (`strike_class`), and
    `dist_back` runs the distance law backward for q prime to 3. The positions a gear strikes are none, or exactly one
    class j0 mod P_q, with 0 <= j0 < P_q (`first_lt_period`).
- **R2. PROVED.**
  - The mechanism: q strikes position j iff M_j = +-1 mod q, that is 6w * 3^j = +-1. The pair of members reads M_j
    only up to sign, so the step j -> j + 1 multiplies by 3 and the sign is free: the period is the order of 9 = 3^2,
    not of 3.
  - The classes of w met are the orbit of 6^(-1) under the map w -> 3w together with the mirror w -> -w
    (`meets_three`, `meets_neg`, `meets_iff_orbit`): w = +-6^(-1) 3^(-j) mod q. There are 2 P_q of them
    (`orbit_roots`: the 2P elements +-3^j are distinct and are all the roots of X^(2P) = 1).
  - **Which gears meet every ray whose w they do not divide: exactly those with 2 P_q = q - 1**, that is, those for
    which 3 and -1 generate every nonzero class (`meets_every_iff`). Below 100: 5, 7, 11, 17, 19, 23, 29, 31, 43, 47,
    53, 59, 71, 79, 83, 89. The others (13, 37, 41, 61, 67, 73, 97 below 100) miss q - 1 - 2 P_q nonzero classes.
  - `ray_zero_free` is the class w = 0, which no gear meets.
  - Prior art, one line: the roots of X^n - 1 in a field number at most n (Lagrange); the subgroup generated by -1
    and 3 in (Z/q)*.
- **R3. PROVED, and stronger than stated.**
  - A gear striking position j is a first appearance iff j < P_q (`first_iff`). Whether a gear is fresh at j is a
    property of q and j alone; w decides only whether it strikes.
  - It is recurring iff q \| 9^d - 1 for some d <= j (`recur_iff`). So the recurring part of M_j^2 - 1 is
    gcd(M_j^2 - 1, C_j) up to powers of 2, with C_j = (9 - 1)(9^2 - 1)...(9^j - 1), one fixed integer per position.
    The whole history of the ray up to j condenses into C_j.
  - Every gear q <= 2j + 2 is recurring at j (`period_le_half`: P_q <= (q - 1)/2).
  - The exponent of a recurring gear at j is not fixed by the earlier rows (23^2 at w = 35, j = 10 is a first
    appearance with exponent 2; exponents are a separate datum).
- **R4.**
  - (a), (b) inequality, (c): PROVED (`period_minus`, `period_three`, `period_deep`).
  - (b) equality: PROVED in the form "3^a \| P iff q does not divide 3^((q-1)/3) - 1" (`period_cube`). "3 is a cube
    mod q gives q \| 3^((q-1)/3) - 1" is PROVED (`cube_root_one`). The converse, "q \| 3^((q-1)/3) - 1 gives 3 a
    cube", is WRITTEN (Euler's criterion for cubes in the cyclic group (Z/q)*), and computed for q < 5000: 0
    exceptions.
  - (d): the identity holds at every row: (X^2 - 4) tdr(k, X)^2 = -3 * 9^k mod q (`row_three`). With X = u + 1/u it
    reads (v - 1/v)^2 = -3, v = u^(3^k): v is a primitive cube or sixth root of 1 at every level, and -3 is the square
    of v - 1/v. Since tdr(k, X) is prime to q at a row (`tdr_coprime`), X^2 - 4 and -3 lie in the same square class
    mod q; this is `gate_character` (K61) read as an identity.
  - (d), the 3-part of the period: **the tower coordinate leaves it free.** The tower fixes the order of u (depth);
    P_q is the order of 9 = (-3)^2, a property of q alone. Kernel instance `period_free`: 19 and 73 both have depth
    exactly 1 on the + side; P_19 = 9 (v_3 = 2), P_73 = 6 (v_3 = 1). Computed (C6): at depth 1 on the + side,
    v_3(P) = 0, 1, 2 occur 22, 54, 167 times; at depth 2, v_3(P) = 0, 1, 2, 3 occur 3, 5, 21, 56 times.
- **R5. PROVED** (`cleared_exists`, `cleared_window`). The condition on w is a class condition modulo each gear of
  period <= B (`meets_iff_orbit`, `meets_mod`): w avoids the 2 P_q classes +-6^(-1) 3^j. For the gears with
  2 P_q = q - 1 only w = 0 mod q is left. For B = 6: 385 \| w, and w_6 = 770 is the least.
- **Twin positions. PROVED.** A prime member of position i strikes no earlier position (`member_first`), so its
  period exceeds i (`member_period`); it strikes i + t P for every t >= 1, and there it divides a larger member, so
  those positions are not twin centers (`twin_blocks`). Inside the window, a gear deep at level j dividing a member is
  the member (`window_member`): the cofactor would be = +-1 mod 2 * 3^(j+1) and larger than 1, so at least F_j.

### 3.3 Part 2 (session134b_out.txt, every table in full there)

- **Table A** gives the rays w = 1, 5, 7, 11, 35, 385, 401, 770 at j = 0..12: M_j, window, level, cap, twin, both
  members factored completely, and for each prime its exponent, member, period, depth, side and first appearance or
  the earliest earlier position.
- **Table B** gives the gears 5 <= q < 100: period, depth, side, 2P, whether 2P = q - 1, the number of classes of w
  met (by direct count), and for each ray the class j0 of positions struck (or none).
- **C1. Twin positions:**

| w | twin positions j <= 12 | predicted | window from j = |
|---|---|---|---|
| 1 | 0, 1 | 0, 1 | 0 |
| 5 | 0, 2, 3 | 0, 2, 3 | 1 |
| 7 | 0 | 0 | 1 |
| 11 | 1 | 1 | 1 |
| 35 | **11** | none | 2 |
| 385 | 0 | 0 | 4 |
| 401 | none | none | 4 |
| 770 | none | none | 5 |

- **C2.** w_6 = 770, and the classes met by 13, 41, 61, 73 are exactly the pre-registered lists.
- **C3.** 405 strikes: 83 recurring, 322 first appearances. Every recurring strike is the R1 prediction from the
  earlier rows and every prediction is a strike: 0 exceptions. 0 first appearances with P <= j. 0 positions j >= 1
  without a first appearance.
- **C4.** 52 deep first appearances at window positions; they are exactly the 52 prime members at window positions.
  Every first appearance not deep at j has P > j and v_3(P) <= j: 0 exceptions.
- **The blockers of the window positions.** 80 window positions are not twin centers. 51 of them are struck by a
  recurring gear (period <= j); 29 only by fresh gears (period > j, not deep at j). On the cleared ray 770, positions
  5 to 11 are struck by fresh gears only.
- **C5, C6, C7, C8** as in the scorecard: 0 exceptions throughout.
- **The two cases from a twin position (ray w = 5).**
  - 30 (j = 0, twin) -> 90 (j = 1): 89 * 91 with 91 = 7 * 13. Gears 7 and 13 have period 3 and strike the ray of 5
    in the class j = 1 mod 3; at j = 1 they are fresh (P = 3 > 1).
  - 270 (j = 2, twin) -> 810 (j = 3, twin): 809 and 811 are fresh (periods 404 and 405). The members of 270 strike
    again at 2 + 134 (269) and 2 + 15 = 17 (271).
  - In both, position i + 1 has a support coprime to position i (`ray_coprime`), and its twin status is decided by
    fresh gears.
- **The twin center at w = 35, j = 11.** 37200869 and 37200871 are prime, inside the window (35 < 6 * 3^11 - 2), at
  level 11 = the cap. Gears 5 and 7 divide w; 13 and 41 do not meet the ray (35 = 9 mod 13 and 35 mod 41 are
  outside their orbits); so the ray is cleared of every gear of period <= 4. Among the gears below 100, those of
  period <= 11 that meet it strike the classes 11: 0 mod 5, 61: 2 mod 5, 73: 4 mod 6, 17: 1 mod 8, 19: 0 mod 9,
  37: 1 mod 9, 23: 10 mod 11, 67: 9 mod 11; position 11 lies in none of them (and the complete factorization shows
  no gear at all besides the two members). The two members are fresh (periods 18600434 and 1240029).
- **Factorization cap.** None: every factorization is complete.

## 4. Mechanism (Part 3)

**What fixes the class of positions.** Gear q strikes position j iff 6w * 3^j = +-1 mod q. Read along the ray, one
step multiplies by 3; the pair of members forgets the sign; so the gear returns after P_q steps, the order of 9. The
class j0 is the place of +-(6w)^(-1) in the orbit of 3: the gear's first strike, which lies below P_q.

**What fixes which rays a gear meets.** The orbit of 6^(-1) under w -> 3w and the mirror w -> -w: 2 P_q classes of w
mod q. A gear for which 3 and -1 generate everything (2 P_q = q - 1) meets every ray it does not divide.

**What ties a gear's period to its depth.** The period is an order in (Z/q)*, a group of order q - 1, and
P_q \| (q - 1)/2. The depth is the 3-part of q - 1 (side +) or of q + 1 (side -): the order of the tower coordinate
u, which lives in (Z/q)* on the + side and in the norm-one torus of order q + 1 on the - side.
- Side -: period and depth live in different groups; 3 never divides P_q.
- Side +: same group, different elements (9 against u). They share only the 3-part bound v_3(P_q) <= d(q) + 1,
  reached iff 3 is not a cube mod q.
- At every row the tower fixes v = u^(3^k) as a primitive cube or sixth root of 1, and -3 = (v - 1/v)^2. The element
  -3 is the same at every level; its order is a property of q.

**The line against the ray.**

| | the line at scale j (w varies) | the ray of w (j varies) |
|---|---|---|
| a gear's tooth | 2 classes of w mod q | 1 class of j mod P_q |
| periods of distinct gears | the primes q themselves, pairwise coprime | P_q \| (q - 1)/2, shared or with common factors (7 and 13: 3; 11 and 61: 5; 5: 2, 41: 4, 73: 6) |
| finite blocking | impossible (`line_unblocked`: CRT with coprime periods) | possible (`ray_cover`, `ray_blocked_iff`): 5, 7, 13, 73 cover every position of the rays w = 401 mod 33215 |
| history | none: each gear is read afresh | condensed into one integer: the recurring part of M_j^2 - 1 is its gcd with C_j (`recur_iff`) |
| fresh gears | every gear | exactly the gears with P_q > j (`first_iff`); never a gear q <= 2j + 2 |

- What the sharing allows that the line does not: a finite set of gears whose periods divide one L can cover all
  classes mod L and block a whole ray (the covering sets of the prior-art line; `ray_cover`), and the history of a
  ray is a fixed integer per position.
- What it rules out: a gear cannot be fresh at a position at or beyond its period; so the gears that can strike a
  position for the first time are those of period > j, and every small gear (q <= 2j + 2) is carried. The ray never
  produces a new constraint from an old one: an old gear returns only on its class (`strike_class`), a new one
  appears only above its period.

## 5. The converging question (Part 4)

| candidate | exact hypothesis | what the construction gives | decision |
|---|---|---|---|
| (i) shared periods | no gear q \| 9^L - 1 strikes position r (a condition on w mod those gears) | no such gear strikes r + L t, for every t (`class_free`) | removes a fixed finite set of gears from a class of positions. The class is then struck by gears with P_q not dividing L, among them the fresh gears of every later position: not a twin law |
| (ii) the cleared ray | no gear of period <= B meets the ray (w avoids 2 P_q classes mod each, 385 \| w for B >= 5) | B + 1 consecutive positions pairwise coprime (`cleared_window`); exists for every B (`cleared_exists`) | removes the gears of period <= B, a fixed finite set (for B = 6: 5, 7, 11, 13, 41, 61, 73), against a floor F_j that grows with j. At the first window position of 770 (j = 5, F_5 = 1457) the gears of period > 6 below F_5 remain, and positions 5 to 11 are all struck by them. Beyond j = B the gears of period in (B, j] are carried again |
| (iii) from a twin position | M_i a twin center in the window | position i + 1: support coprime to M_i's (`ray_coprime`); positions i + t P_p: struck by the member p, not twin (`twin_blocks`) | a twin position carries blocks, not twin centers. 30 -> 90 is blocked by 7 and 13 (fresh at j = 1); 270 -> 810 is twin by its own fresh gears 809, 811 |
| (iv) period and depth | a gear not deep at j strikes position j | if it is fresh there: P_q > j and v_3(P_q) <= j (`first_iff`, `period_deep`) | bounds the 3-part of its period, not its existence: no limit on which non-deep gears strike |

**Decision: no property of w stated as a law of the construction makes some window position a twin center for
unboundedly many (w, j).** WRITTEN as a decision over the four candidates; each candidate's content is PROVED.

**The exact object that stops it: the fresh gears of a window position.**
- At a window position j, twin iff no gear q < F_j strikes it (`window_member`, `deep_floor`, `aligned_twin`):
  every gear deep at j is at least F_j, and a deep gear dividing a member there is the member.
- The ray splits the gears below F_j in two (WRITTEN, from `first_iff` and `recur_iff`):
  - **carried**: P_q <= j. Their strikes at j are read from one fixed integer, gcd(M_j^2 - 1, C_j), a fixed-modulus
    condition on w; all gears q <= 2j + 2 are here.
  - **fresh**: P_q > j. Whether such a gear strikes (w, j) is w = +-6^(-1) 3^(-j) mod q: two classes of w, the line's
    own tooth at scale j. The ray carries nothing to them: by `first_iff` they have struck no earlier position.
- So the ray adds the split, not a new constraint: on the fresh gears the ray is the line at scale j (`lineAt`, K92),
  the object of the box.

**What remains for the box.** Unchanged: levelFree n for every base n >= 1. In ray terms: for unboundedly many j, a
w < 6 * 3^j - 2 that avoids the carried classes (a fixed-modulus condition) and the two classes of every fresh gear
below F_j.

**Next test, RC (the carried covering of a ray).**
- For fixed w the carried gears strike the classes j0_q mod P_q. The positions free of every carried gear are the
  positions where gcd(M_j^2 - 1, C_j) is a power of 2.
- `ray_cover` gives rays with no free position beyond a point; R5 gives rays with a free range of length B + 1.
- Decide, as a law of the construction (classes and periods, no counts): which w have infinitely many carried-free
  positions; and whether the carried-free positions of a ray can be placed at the window positions of that ray.
  On a carried-free window position the twin question is the fresh sieve alone.
- Prediction: a ray has infinitely many carried-free positions iff no finite set of its carried gears covers every
  class mod the lcm of their periods (the covering condition of the prior art), and the cover is decided by w modulo
  a finite product. Refutation: a ray with no finite cover and only finitely many carried-free positions.

## 6. Counterpoints and adjudications

1. **C1 at w = 35: predicted no twin position, found j = 11.**
   - Counterpoint: the ray of 35 is cleared of every gear of period <= 4 (5, 7 divide w; 13, 41 miss it), and a twin
     center appears inside the window at level 11: clearing seems to make twin positions.
   - Adjudication: the twin members are fresh at j = 11 (periods 18600434 and 1240029, `member_period`). Clearing
     removed carried gears only. The same ray has positions 2, 3, 4, 6 and 8 inside the window struck by fresh gears
     only. Position 11 escaped the carried classes (those below 100 are listed in 3.3) and was not struck by a
     fresh gear below F_11. The prediction "none" is FALSE AS STATED at (35, 11); the laws stand, and
     the instance is the decomposition of section 5 at work: carried-free, then fresh-free.
2. **R2 as the cyclic-group fact.**
   - Counterpoint: `orbit_roots` is Lagrange's bound on roots, prior art.
   - Adjudication: the bound is the prior-art line. The machine content is the identification of the met classes as
     the orbit of 6^(-1) under w -> 3w and the mirror, the count 2 P_q, and the criterion 2 P_q = q - 1 for meeting
     every ray, none of which was in the kernel.
3. **R4 (b) and cubes.**
   - Counterpoint: "equality iff 3 is not a cube" is stated with Euler's criterion, which is not in the kernel.
   - Adjudication: the kernel form is `period_cube` (with q \| 3^((q-1)/3) - 1) and one direction of the cube
     reading (`cube_root_one`). The other direction is WRITTEN, with prior art, and computed for q < 5000 with 0
     exceptions.
4. **Freshness is fixed by (q, j), so the ray decides the fresh gears too.**
   - Counterpoint: `first_iff` says which gears are fresh at j from q and j alone, so nothing at j is new.
   - Adjudication: `first_iff` fixes which gears can be fresh at j, not whether they strike. The strike of a fresh
     gear is w = +-6^(-1) 3^(-j) mod q, a condition on w that no earlier position of the ray has read (the gear never
     struck before). This is why these three laws were added after the check: the check's blocker table showed that
     the window positions split into carried and fresh blockers, and the split needed its own kernel statement.
5. **Grow B with j.**
   - Counterpoint: take B = j at each window position; then every carried gear is cleared and only fresh gears are
     left.
   - Adjudication: a twin at j needs only that the carried gears miss position j (two classes of w each), weaker
     than clearing the ray. Either way the condition is on w modulo the carried gears below F_j, and the window
     bounds w by 6 * 3^j - 2. Whether the window holds such a w for unboundedly many j is RC with the window, not
     decided here.

## 7. Laws (session 134)

- **L95.1 (R1, distance law).** Two positions of a ray at distance d share only primes of 9^d - 1; a gear's strikes
  on a ray are none or one class mod its period P_q. PROVED: `dist_law`, `dist_back`, `period_dvd`, `strike_class`.
- **L95.2 (R2, meeting).** Gear q meets the ray of w iff 6w = +-3^j mod q, iff q \| (6w)^(2 P_q) - 1; the classes
  met are the orbit of 6^(-1) under w -> 3w and w -> -w, 2 P_q of them (WRITTEN from `orbit_roots`, which counts the roots of x^(2P) = 1; computed below 100: 0 exceptions); q meets every ray it does not divide iff
  2 P_q = q - 1. PROVED: `meets_iff_orbit`, `meets_iff_pow`, `orbit_roots`, `meets_three`, `meets_neg`,
  `meets_mod`, `meets_every_iff`.
- **L95.3 (R3, history).** A gear striking position j is fresh iff P_q > j and recurring iff q \| 9^d - 1 for some
  d <= j. PROVED: `first_iff`, `recur_iff`, `period_le_half`. Every gear q <= 2j + 2 is recurring at j: WRITTEN, one line from `period_le_half` and `first_iff`.
- **L95.4 (R4, period and depth).** P_q \| (q - 1)/2; on the - side 3 does not divide P_q; on the + side
  v_3(P_q) <= v_3(q - 1), with equality iff q does not divide 3^((q-1)/3) - 1; 3^(k+1) \| P_q makes q deep at k; at
  every row of a tower (X^2 - 4) tdr(k, X)^2 = -3 * 9^k mod q; the tower coordinate leaves the 3-part of the period
  free. PROVED: `period_half`, `period_minus`, `period_three`, `period_cube`, `cube_root_one`, `period_deep`,
  `row_three`, `tdr_sq`, `period_free`. The cube converse: WRITTEN.
- **L95.5 (R5, the cleared ray).** For every B a ray met by no gear of period <= B; on it B + 1 consecutive positions
  have pairwise coprime M^2 - 1; a class of positions free of the gears of 9^L - 1 at one position is free at every
  position of the class. PROVED: `cleared_exists`, `cleared_window`, `cleared_coprime`, `class_free`.
- **L95.6 (twin positions).** A prime member of position i is fresh there, its period exceeds i, and it blocks the
  positions i + t P; inside the window a deep gear at a member is the member. PROVED: `member_first`,
  `member_period`, `twin_blocks`, `window_member`.
- **L95.7 (the split, WRITTEN from L95.3 and L95.6).** Inside the window, position j is a twin center iff no carried
  gear strikes it and no fresh gear below F_j strikes it; the carried condition is read from gcd(M_j^2 - 1, C_j) (WRITTEN; checked by the session 135 brief: 0 mismatching rows of 104).

## 8. Open items

- OPEN: the box, levelFree n for every base n >= 1.
- OPEN: RC (section 5), the carried covering of a ray, with the window.
- OPEN: L95.7 as one kernel theorem (its pieces are in the kernel).
- OPEN: the cube converse of R4 (b) in the kernel (Euler's criterion for cubes).
- OPEN, carried: whether "every twin base has an edge" gives levelFree n for some base (session 133, J4 (c)); A4
  infinitude and the A3 (b) list in the kernel (session 132).

## 9. Files

- `C:/dev/primes/proofs/LineSK95Period.lean`: 803 lines, 2 definitions, 48 theorems.
- `session134_axioms.txt`: 1270 lines, 0 errors, 0 sorryAx.
- `session134b.py` and `session134b_out.txt`: Tables A and B and checks C1-C8. Every factorization is complete.
