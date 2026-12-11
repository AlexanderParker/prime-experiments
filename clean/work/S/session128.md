# Session 128, line S: the fixed point filled by the tower

Parent: session 127 (`session127.md`), the second group of its round (`unstick_S.md` Part 2, section 6). That group is
the fixed point filled by the tower: at every scale j the legs of every base form a column whose members have only
deep prime factors. Session 127 moved the target away from the ray: a covering can only block, so the ray supplies no
step that makes anything exist. The legs are what the construction supplies at every scale.

Notation: N_j = 6 * 3^j, F_j = N_j - 1, T(x) = x^3 - 3x.
- An integer is **deep of scale j** when every prime factor p of it has p >= 5 and 3^(j+1) | p - 1 or p + 1.
- M is a **deep twin of scale j** when M - 1 and M + 1 are both deep of scale j.

## 0. Record points from the check of session 127

- The peer rebuilt LineSK88Ray (exit 0, 119 lines, 2 theorems, three standard axioms) and the audit through K88
  (1110 lines, 0 errors).
  - S1 rechecked on all 66 columns of W_1 and W_2: 0 exceptions.
  - R1 rechecked: 192 classes.
  - R2/R3 rechecked: 391 gears below 10^6 have ord(3 mod p) <= 360; best coverage 198/240 and 226/240.
- The dichotomy of rays is not run. It is a table over growing sizes, and its object is the Sierpinski and Riesel
  question in base 3. The ray stays on record as C19.
- What the box needs from rays: at unboundedly many scales some column of the window is open, possibly a different
  ray at each scale. No single ray has to be open at unboundedly many scales.

## 1. Pre-registration

### 1.1 Theory

Take x = u + 1/u with u in F_p* (when p | x^2 - 4 is a square class) or in the norm-one torus of F_(p^2).
- Then T^j(x) = u^(3^j) + u^(-3^j).
- T^j(x) = 1 forces u^(3^j) to be a primitive 6th root of unity; T^j(x) = -1 forces a primitive cube root.
- So u has order exactly 2 * 3^(j+1) or 3^(j+1). In a cyclic group of order p - 1 or p + 1 this forces
  3^(j+1) | p -+ 1. This is `gate_depth` (K59). It holds for **every** integer x, not only 6n.
- The only prime factors a leg can have outside this rule are 2 and 3. They are excluded exactly when 6 | T^j(x).
  For j >= 1 that happens exactly when 3 | x, because T(x) is always even and T(x) = x mod 3.

Cyclotomic reading: with x = v + 1/v,
- T^j(x) - 1 = Phi_(2*3^(j+1))(v) / v^(3^j);
- T^j(x) + 1 = Phi_(3^(j+1))(v) / v^(3^j).

The legs are values of the two cyclotomic polynomials of the tower. Prior art: prime divisors of cyclotomic values
and of Lucas sequences (Lucas, Bang, Zsigmondy).

### 1.2 Statements, with what K50-K88 decide first

| id | statement | K50-K88 | prediction |
|---|---|---|---|
| G1 | every leg of level j of every base is deep of scale j; T^j(6n) is a deep twin; colOpen F_j (T^j(6n)/6) | decided in substance by `prime_five`, `gate_depth` (K59), `prime_floor` (K85); not as a named statement | PROVED (`leg_deep`, `leg_open`); extension: T^j(X) is a deep twin of scale j for every X in 3Z, j >= 1 (`tower_deep`) |
| G2 | deep m, 1 < \|m\| < F_j^2 gives m prime; windowFree iff at unboundedly many scales a deep twin 6y (3^j \| y, y != 0) has both members below F_j^2 | the leg-divisor form is `regime_prime` (K85); the deep form is not in the kernel | PROVED (`deep_prime`, `window_deep`) |
| G3a | m is deep of scale j iff m divides a level-j leg of some base | "divides a leg gives deep": `gate_depth`; "deep prime divides a leg": `deep_row`, `deep_member` (K85); prime powers and products: not in the kernel | holds; the prime-power half needs a lifting step (Hensel: the derivative of T^j at a root is 3^j * prod (x_i^2 - 1), a unit mod p because no x_i = +-1 for i < j) and `crt_free` with one sign for all factors (each deep prime power reaches both legs) |
| G3b | M is a deep twin of scale j iff some X has (M^2 - 1) \| T^j(X) - M, with no size hypothesis | not decided | FALSE AS STATED: M = 2, X = 2 (T(2) = 2, so 3 \| T^j(2) - 2 for every j, and 3 is not deep). With 6 \| M: "congruence gives deep twin" PROVED (`congr_deep`); "deep twin with prime members gives the congruence" PROVED (`twin_congr`); composite members need the lifting step of G3a |
| G4 | for n >= 1, j >= 1: T^j(6n) + 1 < F_j^2 iff (n, j) = (1, 1) | not decided (`tc_grow` gives only x + k <= T^k x) | PROVED (`leg_window`); extension: for X in 3Z, X >= 3, j >= 1, T^j(X) + 1 < F_j^2 iff j = 1 and X in {3, 6} (`window_tower`) |

### 1.3 Computed predictions (Part 2), each able to fail

- **P1.** The least positive deep twin of scale j, for j = 1..5, lies in the window (M + 1 < F_j^2). Predicted values:
  18 (j = 1), 108 (j = 2), 810 (j = 3); j = 4 and 5 predicted inside the window. Refutation: a scale whose least deep
  twin is at or above F_j^2.
- **P2.** A deep twin of scale 1 with a composite member exists below F_1^4 = 83521; the least is M = 630
  (629 = 17 * 37, 631 prime). Refutation: none exists, or the least is not 630.
- **P3.** The exact tower values among the deep twins below F_j^4:
  - scale 1: T(3t) for t = 1..14 (14 values; 27t^3 - 9t < 83521 holds exactly for t <= 14);
  - scale 2: T^2(3) = 5778 and T^2(6) = 7761798. 5778 has the composite member 5777 = 53 * 109.
  - No other integer X gives an exact tower value that is a deep twin.
  - Refutation: a deep twin below F_j^4 equal to T^j(X) for some other X, or one of these not a deep twin.
- **P4.** The bridge parts outside the window: below F_1^4 some column M = 18w is open below the floor (no gear
  5 <= p < 17 divides M -+ 1) but is not a deep twin. The least predicted is M = 900:
  - 899 = 29 * 31, two non-deep primes whose classes 11 and 13 mod 18 multiply to -1;
  - 901 = 17 * 53, deep.
  - Refutation: none exists, or the least is not 900.

### 1.4 Scorecard

| id | prediction | result |
|---|---|---|
| G1 | PROVED, with the 3Z extension | PROVED: `six_deep`, `leg_deep`, `tower_deep`, `leg_open` |
| G2 | PROVED | PROVED: `deep_floor`, `deep_prime`, `deep_open`, `open_deep`, `window_deep` |
| G3a | holds; lifting step needed for prime powers | held: 0 exceptions (974 deep m < 20000 at scale 1, 227 composite; 260 at scale 2, 11 composite), each on both legs; prime case kernel, lifting written |
| G3b | FALSE AS STATED (M = 2); holds with 6 \| M | FALSE AS STATED, `two_fixed`; with 6 \| M: `congr_deep`, `twin_congr` PROVED, 0 exceptions on M <= 1199 |
| G4 | PROVED, with the 3Z extension | PROVED: `window_tower`, `leg_window` |
| P1 | least deep twin in the window for j = 1..5 | held: 18, 108, 810, 9720, 42282, all in the window |
| P2 | least composite-member deep twin of scale 1 is 630 | FALSE AS STATED on the value: least is 360 (361 = 19^2); existence held; 630 is the least with two distinct primes in a member |
| P3 | 14 tower values at scale 1, 2 at scale 2 | held: 14 and 2, all deep twins |
| P4 | least open-but-not-deep center of scale 1 is 900 | held: 900 |

## 2. Results

### 2.1 Kernel: LineSK89Deep

The file imports LineSK88Ray. It has 303 lines, 2 definitions and 20 theorems. The audit through K89 has 1130 lines,
0 errors and 0 sorryAx. `deep_five` uses propext and Quot.sound; the other 19 use the three standard axioms.

| statement | theorems |
|---|---|
| G1 | `deep_five` (2 and 3 cannot divide 6a -+ 1); `tower_six` (6 \| T^j(X) for 3 \| X, j >= 1); `six_deep` (6 \| T^j(X) makes T^j(X) a deep twin of scale j); `leg_deep` (every base n, every j); `tower_deep` (every X in 3Z, j >= 1); `leg_open` (T^j(6n) = 6y with colOpen F_j y) |
| G2 | `deep_floor` (a prime factor of a deep number is >= F_j); `deep_prime` (deep and 1 < \|m\| < F_j^2 gives prime); `deep_open` (a deep twin is open below the floor, at every size); `member_deep`, `open_deep` (in the window an open column with 3^j \| y is a deep twin); `window_deep` (windowFree iff at unboundedly many scales a deep twin 6y, 3^j \| y, y != 0, has both members below F_j^2) |
| G3 | `congr_deep` (6 \| M and (M^2 - 1) \| T^j(X) - M give a deep twin; no size hypothesis, no base); `two_fixed` (3 \| T^j(2) - 2 for every j, and 2 is not a deep twin); `twin_congr` (twin primes around 6 * 3^j * w satisfy the congruence; no size hypothesis) |
| G4 | `cube_ge`, `tc_nine`, `tower_big` (T^(i+2)(X) >= 2916 * 9^i for X >= 3); `window_tower` (X in 3Z, X >= 3, j >= 1: T^j(X) + 1 < F_j^2 iff j = 1 and X in {3, 6}); `leg_window` (bases n >= 1: iff (n, j) = (1, 1)) |

### 2.2 The decisions

- **G1. PROVED.** The legs are deep at every level, and so is T^j(X) for every X in 3Z, j >= 1. The extension adds the
  odd multiples of 3 as bases, which the legs (X = 6n) do not have. Smallest: T^j(3) = L_(2*3^j), the Lucas numbers
  18, 5778, ...
- **G2. PROVED.** A deep number below F_j^2 is prime. windowFree is equivalent to deep twins below F_j^2 at
  unboundedly many scales (`window_deep`).
- **G3a. Holds; half in the kernel.**
  - "Divides a leg gives deep" is in the kernel (`gate_depth`).
  - "Deep prime divides a leg" is in the kernel (`deep_row`, `deep_member`).
  - Prime powers and products need a lifting step. At a root x of T^j(x) = +-1 mod p, the derivative of T^j is
    3^j * prod_(i<j) 3 (x_i^2 - 1). It is a unit mod p, because x_i = +-1 for some i < j would give u^(3^i) of
    order 6 or 3, which is impossible when u^(3^j) has that order. So the root lifts to every p^e, and `crt_free`
    joins the prime powers.
  - One sign serves all factors: u of order 2 * 3^(j+1) gives T^j = 1, and u of order 3^(j+1) gives T^j = -1. Both
    orders occur in the cyclic group of order p -+ 1, because 2 | p -+ 1.
  - Check: all 974 deep m < 20000 at scale 1 (227 composite) and all 260 at scale 2 (11 composite) divide a left leg
    and a right leg (of different bases). 0 exceptions.
- **G3b. FALSE AS STATED.** Instance M = 2: T(2) = 2, so (2^2 - 1) | T^j(2) - 2 for every j, and M + 1 = 3 is not
  deep (`two_fixed`).
  - The correct domain is 6 | M; every deep twin has N_j | M (see 3.2).
  - With 6 | M, "congruence gives deep twin" is PROVED for every size (`congr_deep`), and its converse with prime
    members is PROVED (`twin_congr`).
  - The converse with composite members needs the lifting step of G3a. Check: M = 2..1199 at scales 1 and 2. The
    centers where "congruence solvable" and "deep twin" differ are 14 and 4, all with 6 not dividing M:
    - scale 1: 2, 52, 110, 268, 322, 380, 488, 542, 592, 700, 808, 812, 920, 970;
    - scale 2: 2, 488, 808, 812.
    - With 6 | M: 0 differences.
- **G4. PROVED, holds as stated.** For n >= 1, j >= 1, T^j(6n) + 1 < F_j^2 exactly at (n, j) = (1, 1).
  - The pair 197, 199 is the only leg pair of a positive base that lies in the window at any level >= 1. It is
    T(6) -+ 1, prime by `regime_prime`.
  - With the 3Z bases the tower has exactly two window centers: 18 (17, 19; X = 3) and 198 (197, 199; X = 6), both at
    scale 1.
  - From scale 2 on, no exact tower value lies in the window (`window_tower`). Negative bases are the mirror image
    (`tc_iter_neg`).

### 2.3 The deep twins of scales 1 and 2 below F_j^4 (session128b_out.txt, printed in full with factorizations)

Bound convention (session 129 record): the counts use M + 1 < F_j^4. Under M < F_j^4 the one extra center M = F_j^4 - 1 gives 6743 deep twins (1426 with a composite member) at scale 2 (7890479 prime, 7890481 = 53^4), and 710 open-but-not-deep centers at scale 1 (83519 = 47 * 1777, 83521 = 17^4).

| scale | F_j^4 | deep twins | in the window | composite member | exact tower values T^j(X) |
|---|---|---|---|---|---|
| 1 | 83521 | 668 | 6: 18, 72, 108, 180, 198, 270 | 320 | 14: T(3t), t = 1..14 |
| 2 | 7890481 | 6742 | 8: 108, 270, 432, 810, 1620, 1998, 2268, 2592 | 1425 | 2: T^2(3) = 5778, T^2(6) = 7761798 |

- Every window deep twin is a twin prime pair (G2). Every composite deep member lies above F_j^2.
- The tower values at scale 1:
  - in the window: 18 and 198;
  - with both members prime: 3330 (3329, 3331) and 35838 (35837, 35839);
  - with a composite member: 702, 1692, 5778, 9198, 13752, 19602, 26910, 46548, 59202, 73962.
- At scale 2:
  - 5778 = T^2(3): 5777 = 53 * 109, 5779 prime;
  - 7761798 = T^2(6): 7761797 = 53 * 146449, 7761799 prime.
- **P1.** Least positive deep twin of each scale:

| j | M | members | F_j^2 | place |
|---|---|---|---|---|
| 1 | 18 = 18 * 1 | 17, 19 | 289 | window |
| 2 | 108 = 54 * 2 | 107, 109 | 2809 | window |
| 3 | 810 = 162 * 5 | 809, 811 | 25921 | window |
| 4 | 9720 = 486 * 20 | 9719, 9721 | 235225 | window |
| 5 | 42282 = 1458 * 29 | 42281, 42283 | 2122849 | window |

- **P2.** The least composite-member deep twin of scale 1 is 360 (359 prime, 361 = 19^2). The prediction overlooked
  prime powers. The least with two distinct primes in one member is 630 (629 = 17 * 37). At scale 2 the least is
  5670 (5669 prime, 5671 = 53 * 107).
- **P4.** Open below the floor but not deep twins, below F_j^4: 709 centers at scale 1 and 15617 at scale 2. The scale-2
  list is in session128b_out2.txt. The least is 900: 899 = 29 * 31, 901 = 17 * 53. None lies in the window.

## 3. Mechanism (Part 3)

### 3.1 Which step makes every leg deep

The step is the order of the point u in a cyclic group, an existence step of type E3 (roots of unity).
- At a prime q dividing T^j(x) -+ 1, write x = u + 1/u, with u in F_q* or in the norm-one torus.
- The value T^j(x) = +-1 forces u^(3^j) to be a primitive 6th or cube root of unity. So u has order exactly
  2 * 3^(j+1) or 3^(j+1).
- Lagrange in the cyclic group of order q - 1 or q + 1 then gives q >= 2 * 3^(j+1) - 1 = F_j.
- So every gear below the floor is excluded from every leg. The reason is that its group is too small to hold a point
  of that order. No base and no size enters this step.

Beside `ray_cover`, the same Lagrange step works in the opposite direction:
- `ray_cover`: a gear blocks a ray because 3 has small order in its group, so its two teeth return with a short
  period.
- The legs: a gear is excluded from a leg because the leg's point has large order, which its group cannot hold.
- So E3 blocks rays through small orders and opens legs through large orders.

Cyclotomic reading (with x = v + 1/v):
- T^j(x) - 1 = Phi_(2*3^(j+1))(v) / v^(3^j) and T^j(x) + 1 = Phi_(3^(j+1))(v) / v^(3^j).
- The two legs are the two cyclotomic values of the tower at one point.
- Prior art: prime divisors of cyclotomic and Lucas values (Lucas, Bang, Zsigmondy).

### 3.2 A deep twin away from the window: gear side and witness side

- **Gear side.** A deep twin is open below the floor at every size (`deep_open`).
- **Witness side.** A deep number divides a leg (G3a). A deep twin with 6 | M is exactly a center whose congruence
  (M^2 - 1) | T^j(X) - M is solvable (`congr_deep`, with `twin_congr` and the lifting step).
- **Class.** Every deep twin has N_j | M. A deep number is +-1 mod N_j (it is a product of factors that are +-1).
  - M - 1 = +-1 gives M = 0 or 2 mod N_j; M + 1 = +-1 gives M = 0 or -2 mod N_j.
  - These agree only at 0, because N_j does not divide 4.
  - This is written (`unit_class` K85 is the tool); it is not a kernel statement here.
- **In the window the sides coincide.** Open, deep twin, twin prime pair and witnessed are one condition (`open_deep`,
  `deep_open`, `deep_prime`; the bridge of K86).
- **Outside the window they separate.** Twin primes are contained in the deep twins, which are contained in the
  columns open below the floor.
  - The first containment is strict at composite deep members: the least is 360 at scale 1 and 5670 at scale 2.
  - The second is strict at products of two or more primes >= F_j, none of them deep, whose classes multiply to
    +-1 mod N_j. The least is 900 at scale 1: classes 11 * 13 = -1 mod 18.
  - Once the size hypothesis is dropped, the bridge parts exactly here. The gear side sees only "no prime below the
    floor"; the witness side sees "every prime in the classes +-1 mod N_j". In the window the member is its own
    prime factor, and the column fixes that factor's class.

## 4. The converging question (Part 4)

**What supplies deep twins.**
- The construction supplies a deep twin at every scale: T^j(X) for every X in 3Z (`tower_deep`). The odd multiples of
  3 are a second set of bases besides the legs (X = 6n), and T^j(3) is the smallest.
- It reaches the window only at scale 1, with the two centers 18 and 198 (`window_tower`).
- From scale 2 on, every window deep twin is a tower value only modulo M^2 - 1, never exactly. There are 8 at scale 2
  and 0 exact.

**The maps that keep depth, and what each does to size.**
- Negation keeps size.
- Divisors and products of deep numbers stay deep, but they do not keep the shift by 2. Depth is multiplicative;
  "twin" is additive.
- T sends the tower deep twins of scale j to scale j + 1 and cubes the size.
- The maps D_k (Dickson polynomials with k = +-1 mod 6) fix the congruence: D_k(M) = M mod M^2 - 1, because
  D_k(1) = 1 and D_k(-1) = -1. They raise the size.
- Moving X within its class mod M^2 - 1 keeps M.

None of these lowers the size. There is no map in the construction that lowers the size and keeps the depth. (Session 129 record: this is a statement about these five maps.)

**The exact object that stops it: the fibre of a window center.** For a deep twin M of scale j with prime members:
- The fibre is Phi(M) = {X mod M^2 - 1 : T^j(X) = M}.
- It is the product of the 3^j roots of T^j = 1 mod M - 1 and the 3^j roots of T^j = -1 mod M + 1, so it has 9^j
  points (written; the roots are distinct by the derivative argument of G3a).
- The maps D_k with k in G_j = (Z/N_j)*/+-1 act on both factors with the same k. So Phi(M) splits into diagonal orbits,
  and the invariant of an orbit is the relative phase between the left member's point and the right member's point.
- This is the alignment the owner described: a base whose left leg holds M - 1 and whose right leg holds M + 1 is a
  point of Phi(M) of the form 6n.
- The tower makes every fibre's two factors nonempty at every deep prime; that is the depth.
- What windowFree needs is a center M below F_j^2 whose two deep factors are joined at one center: the additive
  coupling M - 1 + 2 = M + 1 between two multiplicatively deep numbers. The tower supplies that coupling only through
  an exact value, T^j(x) -+ 1 from one x, and exact values leave the window after scale 1.

**What remains.**
- For windowFree: deep twins below F_j^2 at unboundedly many scales (`window_deep`). These are congruence-only centers.
- For the box at one base, levelFree n: the same, read at the base n.

**Next test: the diagonal action on the fibre.**
- Statement F1: for a deep twin M of scale j with prime members, D_k (k in G_j) acts freely on Phi(M). Phi(M) is then
  3^j orbits of 3^j points, and the relative phase is a well-defined element of G_j = Z/3^j.
- Statement F2: name the phase of the exact tower centers. 18 and 198 at scale 1 and 5778 at scale 2 are the
  calibration.
- Refutation: a stabiliser, that is, D_k(X) = X mod M^2 - 1 for some k != +-1 on a fibre point.
- If F1 holds, the next object is the phase class of the window centers: whether one phase class at each scale
  contains a window center by construction.

## 5. Counterpoints and adjudications

1. **G3b.**
   - Counterpoint: the brief means centers M = 0 mod N_j, and M = 2 is outside that set.
   - Adjudication: the statement as written quantifies over all M and fails at M = 2, so it is FALSE AS STATED. The
     corrected statement (6 | M) is recorded with its kernel status: one half PROVED, the other PROVED for prime
     members and needing the lifting step for composite members.
2. **P2.**
   - Counterpoint: 630 is the least deep twin whose composite member has two distinct prime factors; the prediction
     meant that.
   - Adjudication: the pre-registration said "the least is 630", and the least is 360 (19^2). P2 is FALSE AS STATED on
     its value; its existence part held.
3. **G4 and the box.**
   - Counterpoint: G4 shows the tower never fills the window after scale 1, which looks like evidence against the
     route.
   - Adjudication: G4 shows that the exact values do not, and so moves the target to the congruence-only centers.
     `window_deep` shows the box is exactly about those, and `aligned_iff` shows each of them is a single base whose
     two legs hold the two members. The tower is the source of depth at every prime; the coupling is the open part.
4. **The second source.**
   - Counterpoint: the odd multiples of 3 add a source of deep twins.
   - Adjudication: they add bases, not a size-lowering map. T^j(3) is still about phi^(2*3^j) and leaves the window
     at scale 2.

## 6. Laws (session 128)

- L89.1 (G1): every T^j(X) with 6 | T^j(X) is a deep twin of scale j; this covers every leg and every X in 3Z,
  j >= 1. Its column is open below the floor. PROVED: `six_deep`, `leg_deep`, `tower_deep`, `leg_open`.
- L89.2 (G2): a deep number below F_j^2 is prime. windowFree holds iff deep twins lie below F_j^2 at unboundedly many
  scales. PROVED: `deep_prime`, `window_deep`.
- L89.3 (G3): for 6 | M, (M^2 - 1) | T^j(X) - M gives a deep twin, at every size: PROVED, `congr_deep`. The converse
  with prime members: PROVED, `twin_congr`. The converse with composite members: written (lifting) and MEASURED
  (0 exceptions, M <= 1199). Without 6 | M: FALSE AS STATED, `two_fixed`.
- L89.4 (G4): the exact tower values lie in the window only at scale 1, at the centers 18 and 198. PROVED:
  `window_tower`, `leg_window`.
- L89.5: outside the window, twin primes are contained in the deep twins, which are contained in the columns open
  below the floor. Both containments are strict; the least strict instances at scale 1 are 360 and 900. MEASURED below
  F_j^4 at scales 1 and 2. The first containment is the reading of `deep_open` and `deep_prime`.

## 7. Open items

- OPEN: windowFree; levelFree n for every base n >= 1.
- OPEN, for the kernel: the lifting step (G3a, prime powers) and "deep twin gives N_j | M".
- OPEN: F1 and F2, the diagonal action on the fibre (next test).

## 8. Files

- `C:/dev/primes/proofs/LineSK89Deep.lean`.
- `session128_axioms.txt` (1130 lines, 0 errors).
- `session128b.py` with `session128b_out.txt` (G4 check, the deep twins of scales 1 and 2 below F_j^4 in full, P1,
  P4 scale 1, G3a, G3b) and `session128b_out2.txt` (P4 scale 2 in full). Factorizations are complete, from a
  smallest-prime-factor sieve to 7890492.
