# Session 132, line S: the laws that act on every gear at once

Parent: session 131 (`session131.md`). Session 131 found that a law on finitely many gears cannot forbid blocking. The
check of session 131 found the one-sided set B too weak for the general sentence (now recorded in session131.md
section 10). This session:
- fixes that boundary in the kernel on the symmetric set D;
- lists the kernel's all-gears laws by the gears they clear and the size they cost;
- asks whether laws that cost no size can sit on both members of a line center and be stacked.

## 0. Record points from the check of session 131

Applied to `session131.md`:
- C20 idea 2 now reads w < 6 * 3^j - 2 (`window_eq`).
- L92.5 is relabelled WRITTEN.
- The sentence on finite-gear laws is FALSE AS STATED for B, with an instance, a counterpoint and an adjudication.
- The depth sentence has its scope (`gate_character` also acts on every gear).
- The C22 negation is marked as not a blocked statement.

The peer rebuilt LineSK92Block (287 lines, 16 theorems, 6 definitions) and the audit through K92 (1163 lines,
0 errors). It reproduced every Part 2 value and found 192 classes of w mod 33215 blocked by {5, 7, 13, 73}, the least
being 401.

## 1. Definitions

- Center, members, gear, strikes, blocker, blocked: as in K92.
- The **least gear** of M is the least gear dividing M - 1 or M + 1, with no size condition.
- A **law on gears**, for a set C of centers, gives at each M in C a set of gears dividing neither member: the gears
  it **clears** at M.
- Its **range** at M is the largest R with every gear below R cleared.
- Its **size cost** is the least center of C at which the range is at least R, as a function of R.
- A **finite-gear law** reads each center only through its classes modulo one fixed finite list of gears. An
  **all-gears law** clears, across its centers, gears outside every fixed finite list.
- **D** is the set of centers with at least one composite member, that is, the line without its twin centers.

## 2. Pre-registration

### 2.1 Theory

- **Reading modulus.** Every law in K50-K92 reads a center, or a gear, through classes modulo some modulus.
  - If the modulus is fixed, D holds exactly the classes the line holds, with either member prime (A1). A fixed-modulus
    law therefore cannot separate the line from D.
  - The laws that clear a full growing range read through a modulus that grows:
    - depth reads factors mod 3^(k+1);
    - gear-product multiples read the center mod the product of the gears.
  - Both cost size. Depth's cost is exponential in its range: R = F_k at centers >= T^k(6) = (3 + 2 sqrt 2)^(3^k) +
    (3 - 2 sqrt 2)^(3^k). Gear-product multiples meet their range at only four centers: 6, 12, 18 and 30.
- **The side law** (`gate_character`) reads gears through a quadratic character of the base. It costs no size.
  - From the tower of X = 6n it clears the gears q with q | 9n^2 - 1, and those with legendre(-3(9n^2 - 1), q) = -1.
  - This set does not depend on the level, so its range is a constant of the base and does not grow.
- **Stacking side laws on a member m.** The side laws of the bases whose legs m divides clear every gear below
  sqrt(m) iff m is prime.
  - The witness bases can be taken at level 0, X = 1 mod m and X = 2 mod q.
  - So the stack is the primality of m restated through the classes of m. It is a certificate, read from m's own
    factorization, and it puts no constraint on which centers it applies to.
- **The stop object.** Every all-gears law either:
  - costs size, because it reads a growing modulus that the center must already match (depth, multiples); or
  - is fed by the incidence m | leg(X), which is a congruence on X modulo the prime powers of m, so it reads the
    factorization it would have to produce (side, stacks, characters read through the incidence).

### 2.2 Statements, with what K50-K92 decide first

| id | statement | K50-K92 | prediction |
|---|---|---|---|
| A1 | D is blocked from 0 on. For 6 \| Q and 6 \| a, D has a center in class a mod Q above every N; one with M - 1 prime if a - 1 is prime to Q; one with M + 1 prime if a + 1 is prime to Q. The line above N >= Q has exactly these classes in each family | not decided; `line_escape` gives the zero class only | PROVED in the kernel (`d_blocked`, `d_classes`, `d_prime`, `line_class_need`) |
| A2 | M >= 6 has both members prime iff its least gear q has q^2 > M + 1 | not stated | PROVED (`twin_iff_gears`, stated for every gear dividing a member, which is equivalent to the statement for the least) |
| A3 | (a) depth: range F_k at the level-k tower centers, size cost >= T^k(6), reaching sqrt(M + 1) only at level 1; (b) the centers divisible by every gear q with q^2 <= M + 1 are exactly 6, 12, 18, 30 | (a) `prime_floor`, `window_tower`; (b) not decided | (a) written with the closed form T^k(6) = (3+2 sqrt 2)^(3^k) + (3-2 sqrt 2)^(3^k); (b) such centers are twin centers (PROVED, `multiple_twin`); the list is written (Bertrand) and checked |
| A4 | from the tower of 6n, the side law clears {q \| 9n^2 - 1} union {q : legendre(-3(9n^2 - 1), q) = -1}; an infinite set; range constant along the tower | the character is `gate_character` (K61), in Legendre form `half_ls` (K72) | PROVED: `side_clear`, `basin_clear`. Infinite: written (a negative number is a non-residue mod infinitely many primes). Range constant: written (the set does not depend on the level) |
| A5 | (i) m coprime to 6 divides a level-k leg of some base iff m is deep at k; (ii) chosen after m, the side laws clear nothing from m beyond what depth clears; with a base fixed before m, they clear the half of the deep gears with character -1 | (i) => is `leg_deep` / `gate_depth` | (i) written (CRT and Hensel); (ii) written. Kernel: `stack_prime` and `stack_witness` (the stack is primality) |

### 2.3 Computed predictions (Part 2), each able to fail

- **Q1.** Bases 1..6, levels 1 and 2. Every prime factor q of both legs:
  - is +-1 mod 3^(k+1);
  - satisfies (36n^2 - 4 square mod q) iff (q = 1 mod 3), and does not divide 9n^2 - 1.

  0 exceptions.
- **Q2.** For each base 1..6, the number of the 44 gears below 200 that the side law clears lies in [14, 30], with the
  value near 22. This can fail.
- **Q3.** Among M = 18w, w = 1..15, the least-gear test passes exactly at w = 1, 4, 6, 10, 11, 15. These are the
  centers 18, 72, 108, 180, 198 and 270, the twin centers among them. This can fail only through A2.
- **Q4.** The only centers M <= 10^6 divisible by every gear q with q^2 <= M + 1 are 6, 12, 18 and 30.

### 2.4 Scorecard

| id | prediction | result |
|---|---|---|
| A1 | PROVED | PROVED: `d_blocked`, `d_classes`, `d_prime`, `line_class_need` |
| A2 | PROVED | PROVED: `twin_iff_gears` |
| A3 | (a) written; (b) multiple_twin PROVED, list written and checked | as predicted; Q4 check: exactly 6, 12, 18, 30 up to 10^6 |
| A4 | side_clear, basin_clear PROVED; infinite and constant written | as predicted |
| A5 | (i), (ii) written; stack_prime, stack_witness PROVED | as predicted, plus `stack_iff` |
| Q1 | 0 exceptions | held: 0 exceptions over every prime factor of 24 legs |
| Q2 | each count in [14, 30] | held: 21, 17, 24, 20, 20, 20 |
| Q3 | w = 1, 4, 6, 10, 11, 15 | held |
| Q4 | 6, 12, 18, 30 | held |

## 3. Results

### 3.1 Kernel: LineSK93Gears

The file imports LineSK92Block and has 294 lines, 2 definitions (`dSet`, `stackCover`) and 20 theorems.
- The first build failed on one bound (a missing `abs_nonneg N`). The second build was clean.
- The audit through K93 has 1183 lines, 0 errors and 0 sorryAx. 19 of the new theorems use the three standard axioms,
  and `pos_six` uses only propext and Quot.sound.

| statement | theorems |
|---|---|
| A1 | `d_blocked`: D is blocked from 0 on. `d_classes`: D meets every class a mod Q (6 \| Q, 6 \| a) above every N. `d_prime`: with M + c prime (c = +-1) whenever a + c is prime to Q (Dirichlet). `line_class_need`: a center with M + c prime above Q forces a + c prime to Q |
| A2 | `twin_iff_gears`: both members of 6w prime iff every gear dividing a member has q^2 > 6w + 1 |
| A3 | `multiple_twin`: a center divisible by every gear q with q^2 <= M + 1 is a twin center |
| A4 | `side_clear`: a gear q not dividing X^2 - 4, with (X^2 - 4 square mod q) not equivalent to (q = 1 mod 3), divides no leg of the tower of X at any level. `basin_clear`: a gear dividing X^2 - 4 divides no leg at any level |
| Part 4 | `stack_prime`, `stack_witness`, `stack_iff`: for m >= 2 prime to 6, m is prime iff every gear q with q^2 <= m is cleared from m by the side law (or the basin) of some integer X whose leg m divides. The witness sits at level 0, with X = 1 mod m and X = 2 mod q. Form note (session 133): the kernel form takes X as any integer. The form with bases X = 6n (6 \| X) holds by one more remainder step, since m and q are prime to 6 and CRT adds X = 0 mod 6; that step is WRITTEN, not kernel |
| tools | `member_six`, `minFac_ge_five`, `composite_strike`, `crt_pair`, `sq_dvd_not_prime`, `gear_above`, `coprime_sq_gear`, `pos_six`, `prime_eq_gear` |

### 3.2 The decisions

- **A1. PROVED.**
  - Mechanism: pick a gear r outside Q. The progression M = -1 mod r^2 puts r^2 on M + 1, so M + 1 is composite. CRT
    joins it with any class a mod Q.
  - For M - 1 prime, the progression is M - 1 = a - 1 mod Q and M - 1 = -2 mod r^2. Its residue is a unit exactly when
    a - 1 is prime to Q, and Dirichlet gives the prime. The case M + 1 prime is the same with c = -1.
  - The line has exactly these classes: above N >= Q, a prime member M + c in class a forces a + c prime to Q
    (`line_class_need`).
  - So the line and the line without its twin centers hold the same classes modulo every Q, with either member prime.
  - Every law that reads a center only through its class modulo one fixed modulus, together with the primality of
    either member, holds on D exactly when it holds on the line. D is blocked from 0 on.
- **A2. PROVED** (`twin_iff_gears`).
  - A prime member is struck only by itself, and (M - 1)^2 > M + 1 for M >= 6.
  - A composite member has its least factor q with q^2 <= M + 1 (`composite_strike`).
- **A3.**
  - **(a) Depth.**
    - The level-k centers T^k(6n) have every gear below F_k cleared (`prime_floor`), so the range is at least F_k.
    - The center is at least T^k(6) = (3 + 2 sqrt 2)^(3^k) + (3 - 2 sqrt 2)^(3^k), since T^k(2 cosh t) = 2 cosh(3^k t)
      and 6 = 2 cosh t with e^t = 3 + 2 sqrt 2.
    - So the size cost of the range R = F_k is (3 + 2 sqrt 2)^((R + 1)/6), up to the smaller term: exponential in R.
    - The range reaches sqrt(M + 1) only at level 1, with n = 1 (`window_tower`: T(X) + 1 < F_1^2 only for X = 3, 6).
  - **(b) Gear-product multiples.**
    - A center divisible by every gear q with q^2 <= M + 1 is a twin center (`multiple_twin`, PROVED).
    - The centers are exactly 6, 12, 18 and 30. Written proof: with x = floor(sqrt(M + 1)), every prime up to x
      divides M (2 and 3 since 6 | M). Bertrand gives primes in (x/2, x], (x/4, x/2] and (x/8, x/4], whose product
      exceeds (x/2)(x/4)(x/8) = x^3/64 (corrected in session 133; the first record wrote x^3/512, a weaker bound
      that is also valid). M < (x + 1)^2 = x^2 + 2x + 1, and x^3/512 > x^2 + 2x + 1 once x >= 520, so no center has
      x >= 520; with x^3/64 the threshold is lower. Below that (M < 520^2 + 2 * 520, under 10^6) the check Q4 covers
      every center. Check: exactly 6, 12, 18, 30 up to 10^6. The peer's check: the product of the gears up to x
      exceeds (x + 1)^2 from x = 11 on (checked to x = 2000).
    - Range sqrt(M + 1) at size M, but only at those four centers.
- **A4.**
  - From the tower of X = 6n, the side law clears, at every level at once:
    - the gears q | 9n^2 - 1 (`basin_clear`; the point of 6n is +-1, so the legs are +-2 -+ 1 mod q);
    - the gears with legendre(-3(9n^2 - 1), q) = -1 (`side_clear`; X^2 - 4 = 4(9n^2 - 1), and q = 1 mod 3 iff
      legendre(-3, q) = 1).
  - The second set is infinite for every base n >= 1. -3(9n^2 - 1) is negative, so it is not a square, and a non-square
    is a non-residue modulo infinitely many primes. (Prior art: quadratic reciprocity with Dirichlet. Written.)
  - The set does not depend on the level, so the range of the side law is a constant of the base: the least gear not
    cleared. For bases 1..6 below 200 this is 5, 11, 17, 5, 13, 5. It does not grow along the tower.
- **A5.**
  - **(i)** m prime to 6 divides a level-k leg of some base iff m is deep at k: every prime factor is +-1 mod
    3^(k+1).
    - The forward direction is `leg_deep` / `gate_depth`.
    - Backward (written): each prime p | m has a base class with the point of order 2 * 3^(k+1) (the group of order
      p -+ 1 contains it), and all p can use the same leg sign. The roots of T^k(X) - 1 mod p are simple (distinct
      values u + 1/u), so Hensel lifts them to p^e, and CRT joins the primes.
  - **(ii), base chosen after m.** The bases X whose legs m divides are the row classes of X modulo the prime powers
    of m. Outside the primes of m, X is free mod q. So the side laws of those bases clear q from m for some X iff
    q does not divide m.
    - Beyond what depth clears, they clear exactly the gears that do not divide m: no constraint, only m's
      factorization read back.
    - `stack_iff` is the kernel form: the stack clears every gear below sqrt(m) iff m is prime.
  - **(ii), one base X fixed before m.** Every prime factor of m must obey depth k + 1 and the side law of X. So the
    side law clears from m the deep gears with legendre(-3(X^2 - 4), q) = -1 or q | X^2 - 4: about half the deep
    gears.
    - The cost: m is then a divisor of a leg of that fixed base, and there are finitely many at each level.

### 3.3 Part 2 (session132b_out.txt; the legs table is there in full, 24 legs with every factor)

- **Q1.** Every prime factor of the legs of bases 1..6 at levels 1 and 2 is +-1 mod 3^(k+1). Every one satisfies the
  side law: 36n^2 - 4 is a square mod q iff q = 1 mod 3. None divides 9n^2 - 1. 0 exceptions.
- **Q2.** Gears 5 <= q < 200 (44 gears) cleared by the side law from the tower of 6n. The Legendre form agrees in
  every case.

| n | count | gears cleared | least gear not cleared |
|---|---|---|---|
| 1 | 21 | 13, 17, 19, 23, 37, 41, 43, 47, 61, 67, 71, 89, 109, 113, 137, 139, 157, 163, 167, 181, 191 | 5 |
| 2 | 17 | 5, 7, 17, 23, 29, 37, 59, 61, 79, 103, 107, 131, 149, 151, 173, 181, 193 | 11 |
| 3 | 24 | 5, 7, 11, 13, 29, 37, 41, 43, 59, 67, 71, 73, 89, 97, 101, 103, 127, 131, 149, 157, 163, 179, 191, 193 | 17 |
| 4 | 20 | 7, 11, 13, 19, 37, 41, 47, 53, 59, 61, 71, 97, 103, 107, 113, 131, 149, 151, 197, 199 | 5 |
| 5 | 20 | 5, 7, 11, 19, 37, 47, 73, 79, 97, 101, 107, 109, 113, 127, 137, 139, 151, 167, 173, 179 | 13 |
| 6 | 20 | 11, 13, 17, 19, 23, 29, 31, 41, 43, 59, 61, 73, 79, 101, 113, 131, 137, 149, 173, 179 | 5 |

- **Q3.** Centers 18w:

| w | M | M - 1 | M + 1 | least gear | q^2 > M + 1 | twin |
|---|---|---|---|---|---|---|
| 1 | 18 | 17 | 19 | 17 | yes | yes |
| 2 | 36 | 5 * 7 | 37 | 5 | no | no |
| 3 | 54 | 53 | 5 * 11 | 5 | no | no |
| 4 | 72 | 71 | 73 | 71 | yes | yes |
| 5 | 90 | 89 | 7 * 13 | 7 | no | no |
| 6 | 108 | 107 | 109 | 107 | yes | yes |
| 7 | 126 | 5^3 | 127 | 5 | no | no |
| 8 | 144 | 11 * 13 | 5 * 29 | 5 | no | no |
| 9 | 162 | 7 * 23 | 163 | 7 | no | no |
| 10 | 180 | 179 | 181 | 179 | yes | yes |
| 11 | 198 | 197 | 199 | 197 | yes | yes |
| 12 | 216 | 5 * 43 | 7 * 31 | 5 | no | no |
| 13 | 234 | 233 | 5 * 47 | 5 | no | no |
| 14 | 252 | 251 | 11 * 23 | 11 | no | no |
| 15 | 270 | 269 | 271 | 269 | yes | yes |

- **Q4.** The centers M <= 10^6 divisible by every gear with q^2 <= M + 1 are 6, 12, 18 and 30.

## 4. Mechanism (Part 3): the all-gears laws in the kernel

| law | kind | what makes it hold at every gear | gears cleared, from which centers | cost |
|---|---|---|---|---|
| depth (`gate_depth`, `prime_floor`, `leg_deep`) | all-gears, full range | the point of 6n at any prime q has order 3^(k+1) or 2 * 3^(k+1) at a row, so 3^(k+1) \| q -+ 1 (K58) | every gear below F_k, and every gear not +-1 mod 3^(k+1), from the level-k legs | size: center >= T^k(6), exponential in the range |
| side (`gate_character`, `half_ls`, `side_clear`, `basin_clear`) | all-gears, no full range | the point lies in F_q* or in the torus by the square class of X^2 - 4, and only one of q -+ 1 carries the factor 3 (K61) | half the gears (character -1), plus the divisors of 9n^2 - 1, from every level of one tower | none in size; the range is a constant of the base |
| once (`row_once`, `legs_disjoint`) | all-gears | the point has one order, so one level and one sign (K90, K74) | each gear from all but one level of a tower | none; one level per gear |
| K69 `dickson_teeth`, `tooth_half`, `half_torus` | all-gears | the order of the point divides 2 * 3^(a+1) times the prime-to-3 part of q -+ 1 | gears whose half test fails, from one tower | none; the same information as the side law with the 2-part |
| K69 `even_gear`, `two_gear`, `square_block` | all-gears on infinite gear classes (r even, r = 2, X + 2 = 2w^2) | the 2-part of q -+ 1 and the square class of 2 | the gears of those classes, from the towers of the stated bases | none |
| K70 `power_image`, `image_split`, `basin_split`, `four_two_square` | all-gears | a power map on a cyclic group of order q -+ 1 | gears where 6n is not an image, from one tower | none |
| K71 `three_reads`, `five_pair`, `three_block`, `five_block`, `two_gear_ls` | read the gear through q mod 4\|A\|, a fixed modulus per base; infinitely many gears | quadratic reciprocity read at a fixed modulus | the gears in the stated classes mod 4\|3m +- 1\|, from the tower of 6m | none; a finite-modulus law in the gear coordinate |
| K72 `self_class`, `mirror_class`, `forward_classes` | read the gear q = 6n' + eps through n' mod 2(9m^2 - 1), a fixed modulus per base | `half_ls` and reciprocity | mirror class n' = -m: those gears are cleared from the tower of 6m | none; a finite-modulus law in the gear coordinate |
| K73 `tower_self`, `tower_class`, `self_odd_block`, `self_even_step` | the tower's own values read mod 36m^2 - 4 | X^2 - 4 \| T^k(X) - X | the gears of the self class at the stated parities, from the tower | none |

**What is common.** Each all-gears law clears gears from the legs of a tower through the order of the point of X at
the gear. The order is a function of X mod q, so the law is the image of X mod q under a character or a power map.
- The legs carry the condition, and a member of a line center inherits it only by dividing a leg.
- Which legs a member divides is fixed by the classes of X modulo the prime powers of the member: A5 (i), CRT and
  Hensel.

## 5. The converging question (Part 4)

| candidate | exact hypothesis | what it clears | both members, no size cost? | on D? |
|---|---|---|---|---|
| side laws of several bases on one member (A5) | m divides a leg of each base X_i | gears with character -1 for some X_i, or dividing X_i^2 - 4 | yes, any number of bases | the stack clears every gear below sqrt(m) iff m is prime (`stack_iff`). On a composite member of D no base clears its least factor |
| mirror (K62, K64, K72 `mirror_class`) | the center 6m' with m' = -m mod 2(9m^2 - 1) | both members, if prime and not dividing 9m^2 - 1, are cleared from the tower of 6m | both members, no size cost | it clears the members from a tower, not gears from the members. It reads m' mod a fixed modulus, so by A1 it holds on D exactly as on the line |
| characters (K69-K73) | as in section 4 | gears from the legs of one tower | through divisibility of a leg only | fixed-modulus reads in the center coordinate hold on D (A1). In the leg coordinate they reduce to the incidence of (ii) |

**There is no law of the construction that clears a growing range of gears from both members of a line center at no
size cost.** WRITTEN, with this scope: it is a survey of the laws listed from K50-K93 (section 4 and the table
above). It is not a kernel statement about every possible law. Each candidate does one of three things:
- costs size: depth (exponential) or gear-product multiples (four centers);
- reads the center through a fixed modulus: shared with D by A1;
- is fed by the incidence m | leg(X): restates m's factorization (`stack_iff`).

**The exact object that stops it: the incidence m | leg(X).**
- It is the only channel through which an all-gears law reaches a member. It is a congruence on X modulo the prime
  powers of m (A5 (i)), so the bases it offers are determined by the factorization the law would have to produce.
- Stacking over the bases chosen after m is `stack_iff`, primality restated.
- Fixing the bases before m confines m to the divisors of fixed legs.
- The construction offers one incidence not read from m: the aligned center of C19, where M - 1 and M + 1 divide the two
  legs of one base at one level. That is solvability of T^k(X) = M mod (M^2 - 1), and by A5 (i) and CRT it holds iff
  both members are deep at k.

**Next test, DC (deep centers).**
- (a) Prove in the kernel: both members of M are deep at k iff T^k(X) = M mod (M^2 - 1) for some X. This is the
  general form of `aligned_iff` (K88), which has the window bound; it needs Hensel for the prime powers.
- (b) Decide whether that solvability has a construction proof from M alone: a walk (K56 `cwalk`, K64 `mirror_walk`)
  that produces X from M without the factors of M - 1 and M + 1.
- Prediction: no. The solvability is equivalent to the factor condition. The refutation would be a family of centers
  whose X is built by a walk from M alone. This is the owner's mirror-walk alignment, posed as a test that can fail.

Record notes from the check of session 132 (applied in session 133):
- DC (a): `congr_deep` (K89) is already its forward half with no window bound (6 | M and (M^2 - 1) | T^j(X) - M give
  deepTwin j M). `twin_congr` gives the converse for prime members. The missing piece is the converse for composite
  deep members; session 133 takes it as J1.
- DC (b), "a walk that produces X from M alone", has prior art: Lucas-Lehmer type tests for A * 3^n -+ 1 with a seed
  computed from the number (Williams 1972 for 2A * 3^n - 1; Berrizbeitia and Berry 1999 for A * 3^n -+ 1 by cubic
  reciprocity). That is a test for a given center, not a step that makes centers. DC (b) is replaced in session 133
  by the carry question.

## 6. Counterpoints and adjudications

1. **A1 relies on Dirichlet.**
   - Counterpoint: Dirichlet is outside line S.
   - Adjudication: the mechanism, r^2 on the other member and CRT with the class, is the construction's own. Dirichlet
     supplies the prime member, as in K92. Without one member prime the class statement (`d_classes`) uses no
     Dirichlet.
2. **A3 (b) list.**
   - Counterpoint: the list 6, 12, 18, 30 is shown by a check up to 10^6.
   - Adjudication: the general statement (no center above 30) is the written Bertrand argument for x >= 520. The check
     covers the rest, a fixed finite range, not a growing size. `multiple_twin` is in the kernel.
3. **The side stack is a real law.**
   - Counterpoint: `stack_iff` clears every gear below sqrt(m) at no size cost, which is what Part 4 asked for.
   - Adjudication: it holds exactly at prime m, and its witnesses are built from the classes of m at level 0. It is a
     certificate of primality, not a mechanism that places primes. Recorded as PROVED with that reading.
4. **K71 and K72 laws as finite-gear laws.**
   - Counterpoint: they clear infinitely many gears.
   - Adjudication: they do, in the gear coordinate, through a fixed modulus per base. In the center coordinate, the
     mirror class reads m' mod 2(9m^2 - 1), a fixed modulus, so A1 applies. Both readings are stated.

## 7. Laws (session 132)

- L93.1 (A1): D is blocked from 0 on and holds the same classes as the line modulo every Q, with either member prime.
  PROVED: `d_blocked`, `d_classes`, `d_prime`, `line_class_need`.
- L93.2 (A2): twin iff every gear on a member has q^2 > M + 1. PROVED: `twin_iff_gears`.
- L93.3 (A3): depth's range F_k costs size T^k(6) = (3 + 2 sqrt 2)^(3^k) + (3 - 2 sqrt 2)^(3^k), written. A center
  divisible by every gear up to sqrt(M + 1) is a twin center, PROVED (`multiple_twin`); there are exactly four,
  written and checked.
- L93.4 (A4): the side law clears {q \| 9n^2 - 1} union {legendre(-3(9n^2 - 1), q) = -1} from every level of the tower
  of 6n. PROVED: `side_clear`, `basin_clear`. Infinite, with constant range: written.
- L93.5 (A5, Part 4): m prime to 6 is prime iff the side laws of bases whose legs it divides clear every gear below
  sqrt(m). PROVED: `stack_iff`, with X any integer; the form with X = 6n is WRITTEN (one more CRT step, X = 0 mod 6).
  A5 (i) and (ii) are written.

## 8. Open items

- OPEN: the box, levelFree n for every base n >= 1.
- OPEN: DC (section 5), the next test.
- OPEN: A5 (i) backward direction in the kernel (Hensel for prime powers).
- OPEN: A4 infinitude and the A3 (b) list, in the kernel.

## 9. Files

- `C:/dev/primes/proofs/LineSK93Gears.lean`.
- `session132_axioms.txt`: 1183 lines, 0 errors.
- `session132b.py` and `session132b_out.txt` (6 KB): Q1 to Q4. Factorizations are complete.
