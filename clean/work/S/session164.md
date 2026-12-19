# Session 164, line S: idea 38-i, the level-1 closed form read in the genus-1 fibres

Child of S163. The target:
- read the level-1 producer (CE1, CR1) as a map into the fibres C_delta of FG1;
- test the chord relation between level-1 points of one pair;
- prove or break the chord law CHL at level 2;
- test on the 584 rows never read any level-2 statement that follows.

Section 5 (the pre-registration) was written to this file before any chord was computed at level 1 and before any
computation touched the 584 rows. The other sections were written after.

Scripts:
- `session164a.py` (level 1: the gate, the completed fibre, the rulings, the chords), output `session164a_out.txt`;
- `session164b.py` (level 2: CHL on the reading pairs and the test on the 584 rows), output `session164b_out.txt`.

No kernel file.

## 0. Where it stands

**What the level-1 producer is, in the fibre.**
- Over a member offset delta, w = u/z^3 is a function of degree 3 on E_delta with N(w) = 1.
- Its fibres are the rulings: the lines {d Z_beta} of the cone A_1, each meeting C_delta in the three roots of
  A d^3 - 3N d + delta = 0 (RUL, PROVED).
- CE1 is (d, beta, eps) -> (delta = 3Nd - A d^3, the point with w = eps-bar^3 (beta-bar / beta)^3 omega and z = dN):
  - beta picks the member of the pencil of w, which is the same on every fibre;
  - d picks the fibre, and the point of the ruling on it;
  - eps -> eps omega is the Galois translation on C (CEF, PROVED).

**The chord law.**
- CHL+ is PROVED for every level, by Weil reciprocity: the third point of any parabola chord through two points of
  A_v over one image lifts to K_v with the same relative norms.
- CHL is PROVED: when z_3 is integral, the lift is a point of A_v with the members of the pair.
- Checks, all certified exactly:
  - level 1, delta = +-18: 60 of 60 third points lift. All 20 integral ones are in the completed fibre, and no ruling
    chord returns its third point.
  - level 2, reading pairs: 1268 of 1268 lift. 28 are integral, 16 of them new points of A_2, including the manager's
    four.
  - level 2, the pre-registered test on the 584 rows: 504 of 504 lift. None is integral there.

**The five points of (17, 19) over delta = 18.**
- Take the origin at infinity_+ and write x = P(-21) and R_0 = (6, 0).
- The points are x, -2x, x + R_0, x + 2R_0 and x + 3R_0, where 2R_0 = infinity_-.
- Every chord among them is consistent with these relations.

**Item 8.** No level-2 statement names points over images from free parameters.
- What is missing is the ruling.
- At level 2 the norm-one function on the fibre is u^2/n^3, of degree 6 (PN6, PROVED).
- It is the square of a degree-3 function only when n = z^2 - kappa is a square on the fibre, that is at kappa = 0,
  the relative cone.
- The lines that carry one ruling across all fibres exist only on the cone.

**Next test.** Idea 39-i.

## 1. Record points applied

- session163.md section 9 "Record (S164)" holds:
  - the manager's independent check of the gate, the fibre curve, the form counts and the chords;
  - what was not checked (the FG1 twist and finiteness, the content of T3, the text of STATE.md, TREE.md and
    line_S_construction.md);
  - the manager's four lifts in full, with the members;
  - the commit b2c9693.

## 2. Gate

**Level 1** (session164a.py section 1). There are 51 rows, all of twin pairs. Every check holds on all 51:

| check | rows failing |
|---|---|
| sigma = 1 | 0 |
| z_0 = d N(beta), g = d eps beta^2, -delta = A d^3 - 3N(beta) d, A = (a + b)^2 or 3(a - b)^2 | 0 |
| z_0 is a root of A z^3 - 3N^3 z + N^3 delta | 0 |
| n = z_0^2, q = delta + 2z_0^3 - 3z_0 | 0 |
| 3m^2 = F(z_0) = 12z^4 - 4 delta z^3 - 9z^2 + 6 delta z - delta^2 | 0 |

- Convention: beta is primitive with 3 not dividing N(beta). That fixes d up to sign, and the manager's (d, N, A) are
  reproduced.
- At level 1, m is the omega-coordinate of u = gbar^3 omega, an integer.
- Over delta = 18 the file has z_0 = -21, -3, -2, 7, 14, with m = -999, 27, -8, 37, 296 and
  (d, N(beta), A) = (-3, 7, 3), (-3, 1, 1), (-2, 1, 3), (1, 7, 3), (2, 7, 3). Over delta = -18 it has the mirrors.
- Each of the other five pairs has one z_0 per delta. Every fact is reproduced.

**Level 2** (session164b.py).
- The manager's four lifts are reproduced, each with its three relative conjugates and its members.
- The sixteen-point orbit at infinity is not used here and was not gated.

## 3. The level-1 fibre over delta = 18 and -18 (session164a.py section 2)

**The completion.**
- The fibre was completed through the closed form with bound N(beta) <= 100000 (beta primitive, 3 not dividing
  N(beta), all six eps, every d | delta).
- It gives exactly the 15 points on file: 5 points of E (z_0, m), each with its 3 Galois conjugates. No new point
  exists within the bound.
- delta = 18, members (-17, 19):

| z_0 | m | d | N(beta) | A | w = u / z_0^3 |
|---|---|---|---|---|---|
| -21 | -999 | -3 | 7 | 3 | (9720 + 999 omega)/9261 |
| -3 | 27 | -3 | 1 | 1 | -omega |
| -2 | -8 | -2 | 1 | 3 | omega |
| 7 | 37 | 1 | 7 | 3 | (360 + 37 omega)/343 |
| 14 | 296 | 2 | 7 | 3 | (2880 + 296 omega)/2744 = (360 + 37 omega)/343 |

- Over delta = 18, z_0 = -21, 7 and 14 carry the same w, because they lie on one ruling.
- The table in session164a_out.txt lists every Z with its (d, beta, eps, A) and gamma = gbar / z_0.
- delta = -18 is the mirror: z_0 -> -z_0, m -> -m.

## 4. The rulings (session164a.py, rulings tables)

**The coordinate.**
- The cone A_1 is the union of the lines {d Z_beta}, with Z_beta = (N(beta), eps beta^2).
- On a line, gamma = gbar / z = eps-bar beta-bar / beta is constant, and so is w = gamma^3 omega.
- delta(d Z_beta) = 3N d - A d^3 (CR1). So the line meets the fibre over delta in the three roots of
  A d^3 - 3N d + delta = 0. Their sum is 0 (no d^2 term).

| N(beta) | A | roots d over delta = 18 | integral | points (z_0, m) |
|---|---|---|---|---|
| 1 | 1 | -3, 1.5 +- 1.936492 i | -3 | (-3, 27) |
| 1 | 3 | -2, 1 +- 1.414214 i | -2 | (-2, -8) |
| 7 | 3 | -3, 1, 2 | all three | (-21, -999), (7, 37), (14, 296) |

- Each line appears three times in the output, once per Galois conjugate.
- Over delta = -18 the roots are negated.
- One gamma and one w on the integral points of each line: 6 of 6 lines.

**What the three points are to each other.**
- They are the fibre of the function w on E_delta over w_beta = eps-bar^3 (beta-bar / beta)^3 omega.
- All fibres of w are linearly equivalent. The fibre over w = 1 is R_0 + infinity_+ + infinity_-, where
  R_0 = (delta/3, 0): w = 1 forces m = 0 and q = 2z^3, so z = delta/3, and F(delta/3) = 0.
- With origin infinity_+: P_1 + P_2 + P_3 = R_0 + infinity_-, and 2R_0 = infinity_-, because R_0 is fixed by the
  involution m -> -m, which is P -> infinity_- - P.
- For (7, 3) over delta = 18: x + (-2x) + (x + 3R_0) = 3R_0 = R_0 + infinity_-. This holds.

## 5. Pre-registration (written before any chord is computed)

Notation. Over an image (sigma, delta) of level v:
- E is the curve 3m^2 = F(z), with n = z^2 - kappa, q = delta + 2z^3 - (sigma + 2)z and u = (q + m sqrt(-3))/2.
- E has two points at infinity, written infinity_+ and infinity_-, where m/z^2 tends to +2 and to -2.
- C is the cover gbar^3 zeta_(3^v) = u of E.
- The parabolas are m = e z^2 + b z + c with e = +-2. Through P_1 = (z_1, m_1) and P_2 = (z_2, m_2) (tangent at P_1
  when P_1 = P_2), such a parabola meets E in a third finite point P_3 = (z_3, m_3).
- At level 1, sigma = 1, kappa = 0 and K_0 = Q.

The kernel laws K50-K109 decide none of these statements: they are statements in K_v and O_v, outside the kernel's
tools.

**CH1 (level 1, the chord law), with CHL+ at v = 1.**
- Hypothesis:
  - F_delta is squarefree;
  - P_1 and P_2 are points of A_1 over delta;
  - z_1 != z_2, or P_1 = P_2;
  - the parabola's third point P_3 is finite and has n(z_3) != 0.
- Prediction:
  - (a) P_3 lifts to C_delta(Q): g_(z_3)(Y) = Y^3 - 3 z_3 Y^2 + 3 z_3 - delta has a root in K_1.
  - (b) If z_3 is in Z, the lift lies in O_1. It is then a point of A_1 over delta with the members of the pair, of
    the closed form d (N(beta), eps beta^2) with d | delta.
  - (c) If P_1 and P_2 lie on one ruling, the third point of the parabola is not the third point of that ruling.
- Breaking instance:
  - a third point whose cubic has no root in K_1;
  - an integral z_3 whose root is not in O_1, or that is missing from the fibre completed through the closed form
    (within the stated bound);
  - a ruling chord that returns the third point of its ruling.

**RUL (level 1, the rulings).**
- Hypothesis: a point d (N(beta), eps beta^2) of A_1 over delta, with N = N(beta), beta^3 = a + b omega and
  A = (a + b)^2 or 3(a - b)^2 (fixed by eps^3).
- Prediction:
  - The three roots d_i of A d^3 - 3N d + delta = 0 give three points of C_delta (over Q-bar). They have
    d_1 + d_2 + d_3 = 0 and one common value of gamma = gbar / z = eps-bar beta-bar / beta.
  - On E they form the fibre of the degree-3 function w = u/z^3 over w_beta = eps-bar^3 (beta-bar / beta)^3 omega.
  - Every ruling is linearly equivalent to the fibre over w = 1, which is R_0 + infinity_+ + infinity_-, where
    R_0 = (delta/3, 0).
  - With origin infinity_+ the three points therefore sum to R_0 + infinity_-.
- Breaking instance: two integral points of one line {d Z_beta} over one delta with different w, or roots whose sum
  is not 0.

**CHL and CHL+ (level 2, every level).**
- Hypothesis: as for CH1, at level v with K_(v-1) in place of Q, P_1 and P_2 points of A_v over one image.
- Prediction:
  - CHL+: P_3 lifts to C_(sigma,delta)(K_(v-1)). There is Y_3 in K_v with relative characteristic polynomial
    g_(z_3), and so with N_rel(1 - Y_3) = a and N_rel(1 + Y_3) = b.
  - CHL: if z_3 is in O_(v-1), then Y_3 is in O_v and is a point of A_v over the same image (the members of the pair).
- Breaking instance:
  - a third point whose cubic g_(z_3) has no root in K_v;
  - an integral z_3 whose root is not integral.
- The test on the 584 rows, pre-registered here:
  - for every point on file of the six test pairs, the two tangent third points (e = +2 and e = -2);
  - for every image with two or more z, every chord.
  - Each third point is checked for a lift, and the integral ones for an integral lift with N_2(1 -+ Y_3) equal to
    the row's members.
- Scorecard:
  - CHL+ holds if no third point fails to lift;
  - CHL holds if no integral z_3 fails to give an integral point;
  - any failure breaks the law as stated.

**Why the predictions are expected (the argument, written before the test).**
- Two functions on E (over L = Q(zeta_(3^v)), with a constant c != z_i):
  - f = u zeta^-1 / (z - c)^3, with zeta = zeta_(3^v). Its divisor is 3(A_+ + A_- - C - C'), where:
    - A_+ and A_- are the zeros of u: one of the two points over each root of n;
    - C and C' are the two points over z = c.
    f tends to zeta^-1 at both points at infinity.
  - h = m - e z^2 - b z - c'. Its divisor is P_1 + P_2 + P_3 - infinity_e - 2 infinity_(-e).
- Weil reciprocity gives f(div h) = h(div f), and the right side is a cube in L. So
  f(P_1) f(P_2) f(P_3) = zeta^(-3) * (cube in L), and zeta^(-3) = (zeta^-1)^3 is itself a cube.
- If P_1 and P_2 lift, then f(P_i) = (gbar_i / (z_i - c))^3. Hence f(P_3), and so u_3 zeta^-1, is a cube gbar_3^3 in L.
- Building the point:
  - Y_3 = z_3 + gbar_3 zeta_(3^(v+1)) + g_3 zeta_(3^(v+1))^-1 is real, so it lies in K_v.
  - Its relative characteristic polynomial is g_(z_3), because N(gbar_3) = n_3 (the real cube root) and
    u_3 + ubar_3 = q_3.
- Integrality: if z_3 is integral, u_3 is a root of the monic polynomial X^2 - q_3 X + n_3^3 over O_(v-1). Then
  gbar_3^3 is integral, so gbar_3 is integral, so Y_3 is in O_v.
- The hypothesis n(z_3) != 0 keeps P_3 off A_+ and A_-.
- At level 1 the ruling statement (c) follows from the inequality of the two classes. The ruling class is
  R_0 + infinity_+ + infinity_-; the parabola classes are infinity_e + 2 infinity_(-e). Their difference is
  R_0 - infinity_(-e), which is not 0 on a curve of genus 1.

## 6. Results

### 6.1 CH1 at level 1 (session164a.py, chords tables)

- Each of delta = 18 and -18 has 30 third points: the 15 pairs of the 5 points of E (tangents included), with
  e = +-2.
  - Each fibre: 10 integral, 20 rational, 0 with no lift.
  - All 10 integral ones are points of the completed fibre, with the members of the pair.
  - 6 chords run through two points of one ruling. None returns the ruling's third point; prediction (c) holds.
- Every chord is printed with its third point and its lifted Y in session164a_out.txt. Examples over delta = 18:
  - (-21, -999) and (-3, 27), e = -2: third point z_3 = 7, integral, lifted to Y = (7, -3, -8).
  - (-21, -999) and (7, 37), e = -2: z_3 = -3.
  - (7, 37) and (14, 296), e = +2: z_3 = -2 (a ruling chord; its third point is off the ruling).
  - (-21, -999) doubled, e = +2: z_3 = -2438143/246383, rational, lifted to
    Y = (-2438143, -2728755, -1964347)/246383.
- **The group structure on file** (origin infinity_+, x = P(-21), R_0 = (6, 0), 2R_0 = infinity_-). The parabolas
  have sums 2 infinity_- = 4R_0 (e = +2) and infinity_- = 2R_0 (e = -2). Every one of the 30 chords is consistent
  with:

  P(-21) = x, P(7) = -2x, P(-2) = x + R_0, P(-3) = x + 2R_0, P(14) = x + 3R_0.

  - For example, (-2, 7), e = +2: 4R_0 - (x + R_0) - (-2x) = x + 3R_0 = P(14).
  - The non-integral third points are R_0 - 2x (z = 186/19), -R_0 - 2x (z = -114/17), and so on.
  - So the five integral points are x, its translates by R_0, 2R_0 and 3R_0, and -2x. This is MEASURED on one fibre.

### 6.2 CHL / CHL+ at level 2

**Reading pairs** (session164b.py part A):

| pair | points | tangent third points | chord third points | integral lifts | rational lifts | no lift | integral, members of the pair | integral, new |
|---|---|---|---|---|---|---|---|---|
| (107, 109) | 378 | 756 | 204 | 26 | 934 | 0 | 26 | 14 |
| (269, 271) | 140 | 280 | 28 | 2 | 306 | 0 | 2 | 2 |

- The 16 new integral points are printed in full in session164b_out.txt, each with its relative conjugates and
  members. Among them:
  - the manager's four;
  - tangent points over the images sigma = (1, -9, -9), (1, 0, 9), (1, 9, 0), for example z_3 = (-13, -14, -8) with
    Y = (-13, 3, 8, -14, 12, -1, -8, 15, -10), N_2(1 - Y) = 109, N_2(1 + Y) = -107;
  - tangent points over the N_1(sigma) = -53 images, for example z_3 = (8, -4, -3) with
    Y = (8, -1, 6, -4, -4, 1, -3, 9, 1).
- They are points of A_2 outside the box of the file.

**The test on the 584 rows** (session164b.py part B, pre-registered in section 5):

| pair | points | tangent third points | chord third points | integral lifts | rational lifts | no lift |
|---|---|---|---|---|---|---|
| (431, 433) | 108 | 216 | 0 | 0 | 216 | 0 |
| (809, 811) | 46 | 92 | 0 | 0 | 92 | 0 |
| (1619, 1621) | 36 | 72 | 8 | 0 | 80 | 0 |
| (1997, 1999) | 18 | 36 | 0 | 0 | 36 | 0 |
| (2267, 2269) | 28 | 56 | 0 | 0 | 56 | 0 |
| (2591, 2593) | 12 | 24 | 0 | 0 | 24 | 0 |

- Scorecard:
  - CHL+ holds: 504 of 504 third points lift, each certified by gbar_3^3 = u_3 zeta_9^-1 in exact arithmetic.
  - CHL holds vacuously there: no third point on these pairs has integral z_3.
- No row of the six pairs is "given" by CHL. It is a law on chords through given points, not a producer, so the
  rows-given table of item 8 does not apply.

## 7. CHL at every level: the proof

The argument is written in section 5 before the test. It holds for every v >= 1, under these hypotheses:
- F is squarefree;
- the parabola is non-vertical (z_1 != z_2, or a tangent with m_1 != 0);
- z_3 is finite with n(z_3) != 0.

The steps:
- f = u zeta_(3^v)^-1 / (z - c)^3 has divisor 3(A_+ + A_- - C - C') and the value zeta^-1 at both points at
  infinity.
- Weil reciprocity f(div h) = h(div f) gives f(P_1) f(P_2) f(P_3) = (zeta^-1)^3 * (cube in L).
- So the Kummer class of P_3 is the inverse of the product of those of P_1 and P_2. Points of C have trivial class,
  so P_3 lifts.
- Integrality follows from the monic polynomial X^2 - q_3 X + n_3^3.

The hypothesis n(z_3) != 0 holds automatically over a twin image. If n(z_3) = 0, the lift would be Y_3 = z_3 in
K_(v-1), with a = (1 - z_3)^3, and N(a) a cube is never +-p.

Prior art: Weil reciprocity; the Kummer (descent) map of a cyclic isogeny is a homomorphism.

**Counterpoint.** CHL produces points only from points: every new point lies over an image already on file, with the
same pair. It is a law of the fibre, not a producer.

**Adjudication.** CHL stands, PROVED. For the chain it gives no new pair. Its use is structural: the integral points
over one image form a set closed under the chords that stay integral. The level-1 fibre shows this as the coset
x + <R_0> together with -2x.

## 8. Item 8: the level-2 statement

None. No statement from items 4 to 6 names points of A_2 over images from free parameters.

**What is missing, in the fibre's own terms.**
- At level 1 the producer is the cone. Its lines {d Z_beta} are trisections of A_1 -> (delta-line), and on each fibre
  they are the fibres of the degree-3 function w = u/z^3. Its norm is 1 because n = z^2.
- At level 2 the norm-one function on E_(sigma,delta) is u^2/n^3:
  - N_rel(u^2) = (u ubar)^2 = n^6;
  - divisor 3(A_+ + A_-) - 3(A_+' + A_-'), where A_+' and A_-' are the zeros of ubar;
  - so it has degree 6 (PN6, PROVED).
  - It is the square of a degree-3 function exactly when n is a square on the fibre. That is kappa = 0, the relative
    cone (RCR1), where it is (u/z^3)^2.
- Off kappa = 0 the pencil of u^2/n^3 has degree 6 and is not carried by lines. The family that crosses the fibres
  (the analog of d) is what is missing: a curve family in A_2 meeting every fibre in a fibre of u^2/n^3.

The 584 rows were read only for the pre-registered CHL test.

## 9. Laws, chain, constraints, filter, mechanism, shadow, next test

**Laws.** K50-K109 decide none of them.

- **RUL** (level 1, PROVED). The line {d Z_beta} of A_1 meets C_delta in the three roots of A d^3 - 3N d + delta = 0.
  - These form the fibre of w = u/z^3 over w_beta = eps-bar^3 (beta-bar / beta)^3 omega.
  - All rulings are linearly equivalent to R_0 + infinity_+ + infinity_-, with R_0 = (delta/3, 0).
  - With origin infinity_+ they sum to R_0 + infinity_-.
  - Checks: 6 of 6 lines with one w over delta = +-18; roots sum to 0.
- **CEF** (level 1, PROVED). CE1 is (d, beta, eps) -> (delta = 3Nd - A d^3, the point of C_delta with w = w_beta and
  z = dN).
  - beta picks the member w_beta of the pencil of w, the same on every fibre.
  - d picks the fibre, and the point of the ruling on it.
  - eps -> eps omega is the Galois translation of order 3 on C, trivial on E.
  - eps -> -eps is w -> -w, which takes A to 4N^3 - A.
- **CH1** (level 1). This is CHL+ and CHL at v = 1, plus (c).
  - (c): a parabola chord through two points of one ruling never returns the ruling's third point. The classes differ
    by R_0 - infinity_(-e), which is not 0.
  - 60 of 60 third points lift; 20 integral in the fibre; 0 of 12 ruling chords return the third point.
- **CHL / CHL+** (every level, PROVED). 1268 of 1268 on the reading pairs, and the pre-registered test 504 of 504 on
  the test pairs. 28 integral lifts, all points of A_2 with the members; 16 new.
- **PN6** (every level, PROVED). On E_(sigma,delta), u^2/n^3 has norm 1 and degree 6. It is a square of a degree-3
  function iff kappa = 0.
- **The (17, 19) fibre** (MEASURED). Over delta = 18 the five points are x, -2x and x + k R_0 (k = 1, 2, 3).

**For the chain.** Nothing new. CHL keeps the pair, so it feeds neither windowFree nor the converging statement. What
it changes is the description of the fibre: the integral points over one image are linked by chords, not isolated.

**Constraints respected.** SNF, SNF', RCW, MAP, LXP, UCN-3, LPP, CPR, CW2; FG1; the split of S163 (the 584 rows were
read only after CHL was pre-registered).

**Filter (section 12).** CHL is a law on given points of one pair: P2 (it takes the pair as input). As a producer it
fails the filter, and as a fibre law it stands.

**Mechanism.**
- One genus-1 fibre carries two structures.
  - The Kummer map of C -> E is a homomorphism. Parabola chords preserve "lifts", and a cube root of
    u_3 zeta^-1 always exists.
  - At level 1 alone, the degree-3 norm-one function w = u/z^3 makes the cone's lines into rulings.
- A producer crosses fibres along the rulings; the chords stay in one fibre.
- At level 2, u/z^3 has norm (n/z^2)^3. Its norm-one replacement u^2/n^3 has degree 6 and comes from no line family.

**The shadow.** It is written into unstick_S.md section 39. In one line: the trisection family of level 1 (the cone's
lines) has, at level 2, the shadow of a degree-6 pencil u^2/n^3 that no known family of curves in A_2 carries across
the fibres.

**Next test: idea 39-i.**
- At level 2, on the reading images, compute the fibre of u^2/n^3 through each point on file: the degree-6
  polynomial q^2 - 2n^3(1 + Re w_0) in z.
- Pre-register: through each point on file, the fibre of u^2/n^3 carries no second integral point except the
  mirror-and-Galois images.
- Breaking instance: a point on file whose u^2/n^3 fibre holds another integral point of the same image.
- If it breaks, the degree-6 pencil carries points across z within a fibre, the first trace of a ruling at level 2.
- K50-K109 do not decide it.

## 10. Record (S165)

**The manager's independent check of S164.**
- S164 is committed and pushed as 389564f. There is no kernel file, so there was no build and no axiom audit.
- The manager's own script works in exact arithmetic, with fractions in K_1 and Q(zeta_9), and confirms each lift by an
  exact cube root gbar_3^3 zeta_9 = u_3.
- Level 2: it reproduces both tables of session164b_out.txt on all eight pairs.
  - 1772 third points, all lifting.
  - 28 integral, all with the members of the pair: 12 on file and 16 new, the same 16 points.
  - None integral on the six test pairs.
- Level 1: 60 of 60 third points lift, 20 are integral and on file, and 0 of 12 ruling chords return the ruling's third
  point. The group labels over delta = 18 give 17 labels with one point each and no clash.
- The argument for CHL was read step by step (the divisor of f, its value at infinity, reciprocity against h,
  integrality), and no gap was found.

**Not checked by the manager.**
- The completion bound N(beta) <= 100000.
- The proofs of RUL and CEF beyond their numbers.
- The text changes in STATE.md, TREE.md and line_S_construction.md.
- unstick_S.md section 39 was read.

**What the manager's check adds.** These were computed at level 2 on the reading pairs only; nothing of this was
computed on the six test pairs.
- Idea 39-i(i) on the reading pairs: through each of the 518 points (image, z_0), the polynomial
  n_0^3 q(z)^2 - q_0^2 n(z)^3 has no root in O_1 other than z_0. Only roots in O_1 were tested.
- Level 1, (17, 19) over delta = 18: the rational roots of the same polynomial are -21, 7 and 14 through each of
  z_0 = -21, 7 and 14, and -3 and -2 through each of z_0 = -3 and -2.
