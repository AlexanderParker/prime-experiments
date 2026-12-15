# Session 155, line S: the lift set L at beta = 1

Child of S154 (`session154.md`; `unstick_S.md` section 27, idea 27-i). Date: 2026-12-15.

Record point: `session154.md` section 11 now records the manager's independent check of the member identity on all
2698 rows, the slice values of N_1(sigma), the 68 unit-sigma lifts and LIFT18, and what the manager did not check.

Notation. K_1 = Q(theta), theta = theta_1 = 2cos(2 pi/9), minimal polynomial t^3 - 3t + 1; zeta = zeta_9,
c_k = zeta^k + zeta^-k, c-basis (1, c_1, c_2) with c_1 = theta, c_2 = theta^2 - 2, c_4 = -c_1 - c_2. A_1: e_2(Y) = 0,
in the c-basis y_0^2 = y_1^2 - y_1 y_2 + y_2^2 (CE1); members N_1(1 - Y), N_1(1 + Y). lambda = 2 - theta =
N(1 - zeta). The lift map F(d) = 3d - lambda d^3 on O_1; L = {d in O_1 : F(d) in A_1}. By RCN and RCR1 (S154) the
level-2 point z = d, g = d eps (beta = 1, S-type) lies in A_2 exactly when d is in L, with members N_1(1 -+ F(d)).
A twin pair (6y - 1, 6y + 1) has level v_3(y).

## 1. Theory (written before computing)

**1.1 L in its own coordinate.** With F(d)_i = 3d_i - lambda_i d_i^3 at the three embeddings, the condition is the one
sextic equation

  e_2(F(d)) = 9 e_2(d) - 3 sum_(i != j) lambda_j d_i d_j^3 + sum_(i < j) lambda_i lambda_j d_i^3 d_j^3 = 0,

that is, CE1 for the image: y_0^2 = N(y_1 + y_2 omega) with y = F(d) in the c-basis. L' and L'' (the conjugates of
lambda) are sigma(L) and sigma^2(L) for the Galois generator sigma of K_1, since F^sigma(sigma d) = sigma(F(d)) and
A_1 is Galois-stable; they carry the same members (norms are Galois-invariant). They are the same object, moved.

**1.2 The Dickson coordinate (LDK, PROVED, written, every v).** lambda = 2 - theta = -zeta^-1 (1 - zeta)^2 = -mu^2
with mu = zeta^4 - zeta^-4 (check: mu^2 = c_8 - 2 = theta - 2). For d in K_1 put e = mu d. Then
F(d) = 3d + mu^2 d^3 = (e^3 + 3e)/mu, and with e = x - x^-1,

  F(d) = (x^3 - x^-3)/mu:  **F is the cube map x -> x^3 read through G(x) = (x - x^-1)/mu**, F(G(x)) = G(x^3).

Level-free: lambda_v = N_(Q(zeta_(3^v))/K_(v-1))(1 - zeta_(3^v)) = 2 - theta_(v-1) = -mu_v^2 with
mu_v = zeta^k - zeta^-k, zeta = zeta_(3^v), k = (3^v - 1)/2 (2k = -1 mod 3^v). At v = 1, mu_1 = sqrt(-3) and
F_1(d) = 3d - 3d^3 = -S(d), S(m) = 3m^3 - 3m, the level-1 S-ruling.

Consequences at v = 2:
- **Sine ratios.** s_a = (zeta^a - zeta^-a)/mu is in K_1 and F(s_a) = s_(3a). Since zeta^3 has order 3,
  s_(3a) is 0 or +-s_3, with s_3 = sqrt(-3)/mu = 1 + theta. s_4 = 1, s_1 = 2cos(pi/9) = -c_4 = c_1 + c_2,
  s_2 = 1 - c_4. So **+-1, +-s_1, +-s_2 lie in L with image +-(1 + theta)**, members 1, 1 (the trivial pair).
- **The tower (LTW, PROVED).** mu s_3 = sqrt(-3), so lambda s_3^2 = 3 and F(m s_3) = (3m - 3m^3) s_3 = F_1(m) s_3:
  multiplication by s_3 intertwines the level-1 lift map with the level-2 one. s_3 = 1 + theta has e_2 = 0, A_1 is a
  cone, so Q s_3 lies in A_1 and the line Q s_3 lies in L. On k s_3 the members are N_1(1 -+ k s_3) = 1 -+ (3k - 3k^3)
  (the S-ruling of A_1), and k = F_1(m) = -S(m): members S(S(m)) -+ 1 up to sign, the S^2 tower. **The level-1 lift
  set (all of Q, the empty condition) maps onto the tower line by d -> d s_3.**
- **The window point u.** u = theta - 1 = 1 - lambda = (zeta^4 - zeta^-4)/(zeta - zeta^-1) = 1/s_1, a cyclotomic unit.
  u is in A_1 (e_2(theta - 1) = e_2(theta) + 3 = 0), with members N(lambda) = 3, N(theta) = -1. Its conjugate
  sigma_4(u) = c_4 - 1 = -s_2 is a sine ratio, in L. So u lies in L and in sigma_4^-1(L): u is a point where L meets a
  conjugate of itself, at a conjugate of a sine ratio. F(u) = (28, -20, 12), the column-18 point.

**1.3 The T-type (LTT, PROVED, written).** RCR1 at beta = 1, T-type: A_T = 2 + theta = c_4^2 (c_4 = zeta^5 + zeta^-5,
so c_4^2 = 2 + c_10 = 2 + theta), a square of a unit. With e = c_4 d = x + x^-1: F_T(d) = 3d - c_4^2 d^3 =
-(x^3 + x^-3)/c_4, the cube map read through cosines. Cosine ratios t_a = c_a/c_4 go to -c_(3a)/c_4 in {1/c_4, -2/c_4},
and 1/c_4 has e_2 = e_1(theta-conjugate)/N = 0, so all t_a lie in L_T. Tower: with t = -1/c_4 (in A_1), F_T(m t) =
-(m^3 - 3m) t, members T(T(m)) -+ 1 with T(m) = m^3 - 3m: the T^2 tower. At v = 1, A_T = 1 and F_T,1 = -T, the T-ruling.

## 2. Pre-registration

| id | statement (exact hypothesis) | decided by K50-K109? | breaking instance |
|---|---|---|---|
| LDK | F(d) = (x^3 - x^-3)/mu with mu d = x - x^-1; +-1, +-s_1 = +-(0, 1, 1), +-s_2 = +-(1, 1, 1) lie in L with F = +-(1, 1, 0) | no (written identity) | F(s_1) or F(s_2) not in A_1 |
| LTW | Z s_3 = Z (1, 1, 0) lies in L, members S(S(m)) -+ 1 | no | a tower point off A_1, or other members |
| LTT | Z t (t = -1/c_4) and the cosine ratios lie in L_T, members T(T(m)) -+ 1 on the tower | no | a tower point of L_T off A_1 |
| **LCU (the law)** | for every v, L_v = (Z s^(v)) ∪ U_v, where s^(v) = sqrt(-3)/mu_v (the tower line; s^(1) = 1) and U_v is a finite set of units of O_(v-1); the same for L_T,v with t^(v). At v = 1 it reads L_1 = Z (the S-ruling, every d). At v = 2: every point of L off the tower line has N_1(d) = +-1 | no | a point d of L (or L_T) with N_1(d) != +-1 off the tower line |
| LCU-b | the units in L are cyclotomic units +-r_(a,b) = +-(zeta^a - zeta^-a)/(zeta^b - zeta^-b), a, b in {1, 2, 4} | no | a unit of L outside these 14 |
| LCUR | no line u + m e and no conic u + m e + m^2 f inside L through u (e, f nonzero) | no | such a curve |

Predictions: LDK, LTW and LTT hold (identities); LCU and LCU-b hold on the box; LCUR holds (LCU implies it: a curve of units
has N(u + m e) = +-1 for every m, a nonconstant cubic). Consequences to read: the window points of L are u (column 18,
level 2) and its conjugates; 45 and 135 are not reached at beta = 1 (they lift with sigma != 1 in S154); the tower
carries the pairs S(S(m)) -+ 1, columns S(S(m))/6, divisible by 9.

Child if LCU holds: the law's proof at every v (which units can lie in L_v, from the Dickson coordinate) and the tower as
the converging object (LCU puts every window point of L_v either on the tower or at a unit). Child if LCU fails: the
non-unit points of L as a new object (their norms, their x-coordinate).

**Boxes.** L, L', L'', L_T (and its conjugates): d in [-8, 8]^3 in the c-basis (4913 points each). Lines through u:
e in [-4, 4]^3; conics: e, f in [-2, 2]^3.

**Scorecard:** section 4.

## 3. Results

Script `session155a.py` (exact integer arithmetic in Z[theta]); outputs `session155a_box3.txt`, `session155a_box8.txt`,
`session155a_curves.txt`. Gate: theta^3 - 3theta + 1 = 0, N(theta) = -1, N(lambda) = 3, N(2 + theta) = 1,
c_4^2 = 2 + theta, mu^2 = -lambda; u in A_1 with members 3, -1, F(u) = (28, -20, 12); F(u) in A_1 at sigma lambda
and not at sigma^2 lambda (as the manager found); e_2 against the embeddings at 5 points, 0 failures.

**3.1 The box [-3, 3]^3.** L has 14 nonzero points: the manager's ten (m(1 + theta), m = +-1, +-2, +-3; +-1;
+-(theta - 1)) **and the four sine ratios +-s_1 = +-(0, 1, 1), +-s_2 = +-(1, 1, 1)**, with F(s_1) = (1, 1, 0) and
F(s_2) = (-1, -1, 0), members 1, 1. LDK predicted these four; the manager's list of ten omits them.

**3.2 The box [-8, 8]^3 (4913 points per set).**

| set | A | tower line | points | off the tower | off the tower and not a unit | units outside the 14 +-r(a, b) |
|---|---|---|---|---|---|---|
| L | 2 - theta | Z (1, 1, 0) = Z s_3 | 25 | 8 | 0 | 0 |
| L' | 2 - c_2 | Z (1, 0, 1) | 25 | 8 | 0 | 0 |
| L'' | 2 - c_4 | Z (1, -1, -1) | 25 | 8 | 0 | 0 |
| L_T | 2 + theta = c_4^2 | Z (-1, 1, 0) = Z u | 25 | 8 | 2 | 4 |
| L_T' | 2 + c_2 | Z (-1, 0, 1) | 25 | 8 | 2 | 4 |
| L_T'' | 2 + c_4 | Z (-1, -1, -1) | 25 | 8 | 2 | 4 |

The points of L off the tower (all units, all cyclotomic; L' and L'' are their Galois images):

| d | name | N(d) | F(d) | members | pair |
|---|---|---|---|---|---|
| +-(1, 0, 0) | r(1,1) = s_4 = 1 | +-1 | +-(1, 1, 0) | 1, 1 | trivial |
| +-(0, 1, 1) | r(1,4) = s_1 | +-1 | +-(1, 1, 0) | 1, 1 | trivial |
| +-(1, 1, 1) | r(2,4) = s_2 | -+1 | -+(1, 1, 0) | 1, 1 | trivial |
| +-(-1, 1, 0) | r(4,1) = u = 1/s_1 | +-1 | +-(28, -20, 12) | 109, -107 | twin, y = 18, level 2 |

The tower of L, m = -8..8 (17 points): F(m s_3) = (3m - 3m^3) s_3, members S(S(m)) -+ 1 up to sign. In the box:
m = +-2 gives 17441 = 107 * 163, 17443; m = +-3 gives 1119527, 1119529, a twin, y = 186588, level 2; the other m give
no twin (tables in `session155a_box8.txt`, factorizations complete).

The T-type: the tower is Z u, u = -1/c_4 = theta - 1 (the window point of L is the tower generator of L_T), with
F_T(m u) = -(m^3 - 3m) u, members T(T(m)) -+ 1 (m = 3: 5777 = 53 * 109, 5779). Off the tower:
- +-(1, 0, 0) (F_T = +-(1, -1, 0), members 3, -1), and the units +-(-1, 1, -1), +-(-2, 1, -1), not among the 14
  +-r(a, b), with F_T in +-(1, -1, 0), members 3, -1;
- **+-(-4, -2, -3), N(d) = 37**, F_T(d) = +-(619, 704, 459), members -487, 489 = 3 * 163 (not a twin).

**3.3 Curves through u (curves).** Lines u + m e, e in [-4, 4]^3 (728 directions), inside L: 0. Conics
u + m e + m^2 f, e in [-2, 2]^3, f in [-2, 2]^3 nonzero (15500 pairs): 42 pass m = +-1, 0 pass m = -3..19. No rational
line or conic through u lies in L in these boxes.

**3.4 Read across.**
- Columns. L, L', L'' carry column 18 (at +-u and its conjugates), the trivial pair, and the tower pairs S(S(m)) -+ 1,
  whose columns S(S(m))/6 are divisible by 9 (S(m) = 3m(m^2 - 1) is divisible by 18). The beta = 1 S-type lift does
  not reach 45 or 135 in the box; those columns lift only with sigma != 1 (S154). L_T carries the trivial pair
  (3, -1), the T^2 tower and the pair (487, 489) at N(d) = 37.
- The level-1 object. The tower line is the image of the level-1 lift set (all of Z: the S-ruling) under d -> d s_3,
  and F_2(m s_3) = F_1(m) s_3 (LTW). The off-tower units are G(x) at x a root of unity (the sine ratios) and u = 1/s_1.
  u lies in L' as a sine ratio of L' (u = -sigma_2(s_2), F' value (1, 0, 1), members 1, 1) and in L as the window
  point: **the window point of L is where L meets the sine-ratio set of its conjugate L'.**
- One iterate: F(F(u)) = (-765612, 568260, -302364) is not in A_1. The chain from u runs across levels, not by
  iterating F at one level.
- Observation across levels (not pre-registered): d = 1 - lambda_v lies in L_v with a twin of level v at both levels:
  v = 1, d = -2, F_1(-2) = 18, members -17, 19 (y = 3, level 1); v = 2, d = theta_1 - 1, members -107, 109 (y = 18,
  level 2).

## 4. Scorecard

| id | prediction | result | status |
|---|---|---|---|
| LDK | +-1, +-s_1, +-s_2 in L with F = +-(1, 1, 0) | holds; the four s_1, s_2 points are missing from the brief's list of ten | PROVED (1.2), checked |
| LTW | Z s_3 in L, members S(S(m)) -+ 1 | holds, m = -8..8 | PROVED (1.2), checked |
| LTT | Z t and the cosine ratios in L_T, members T(T(m)) -+ 1 | holds; t = u | PROVED (1.3), checked |
| LCU on L, L', L'' | off the tower only units | 0 exceptions in [-8, 8]^3 | MEASURED, [-8, 8]^3, 0 exceptions |
| LCU on L_T | off the tower only units | fails | FALSE AS STATED; instance d = (-4, -2, -3), N = 37, members -487, 489 |
| LCU-b on L | units are the 14 +-r(a, b) | holds (+-1, +-s_1, +-s_2, +-u) | MEASURED, [-8, 8]^3, 0 exceptions |
| LCU-b on L_T | the same | fails | FALSE AS STATED; instance d = (-1, 1, -1), a unit outside the 14 |
| LCUR | no line, no conic through u in L | 0 lines, 0 conics | MEASURED in the boxes of 3.3 |

## 5. Mechanism

F is the cube map in the coordinate x with mu d = x - x^-1 (LDK). The points of L found are of three kinds, each named by
what x is:
- **the tower**, x in Q(omega)-direction (mu d in Q sqrt(-3)): F acts as the level-1 S-map F_1 times s_3, and A_1 is a
  cone, so the whole line lies in L. Members S(S(m)) -+ 1;
- **the sine ratios**, x a root of unity: F(G(x)) = G(x^3), and x^3 has order dividing 3, so the image is 0 or +-s_3:
  the trivial pair;
- **the window point u = 1/s_1**, a sine ratio of the conjugate set L', where x is not a root of unity
  (4 - lambda u^2 = (-7, 8, -4), norm -359, not a square): F(u) = (28, -20, 12).
At v = 1 the tower is everything (s^(1) = 1), so the three kinds merge into the S-ruling. The T-type is the same with
cosines (A_T = c_4^2 a square, F_T = -(x^3 + x^-3)/c_4), and it carries more: a non-unit point at N = 37.
Why the S-type L has only units off the tower (MEASURED in the box) has no written argument yet.

## 6. Counterpoints and adjudications

- LCU on L_T. Counterpoint: the T-type is the one with A a square of a unit; its extra point (N = 37) carries a
  non-twin pair (487, 489, with 489 = 3 * 163, lo + 1 = 488 not divisible by 6), and the window point lies on the S-type.
  Adjudication: LCU is FALSE AS STATED for the T-type; LCU stands for the S-type as LCU_S (MEASURED, [-8, 8]^3).
- LCU-b on L_T. Counterpoint: the extra units +-(-1, 1, -1), +-(-2, 1, -1) are products of cyclotomic units (the units
  of O_1 are +-products of the r(a, b), class number 1), and they map to the trivial point. Adjudication: FALSE AS
  STATED; the list of 14 is too narrow for the T-type; for the S-type it holds in the box.
- The brief's list of ten. Counterpoint: the ten are all in L. Adjudication: L in [-3, 3]^3 has 14 nonzero points;
  the four sine ratios +-s_1, +-s_2 are the LDK points with the trivial pair.

## 7. What it gives

- **Structure of A_2 along the beta = 1 S-ruling (PROVED for the tower, MEASURED for the rest):** A_2 contains the
  rational curve m -> m s_3 (1 + relative part) with members S(S(m)) -+ 1, columns divisible by 9. Level-free: if
  Q s^(v) lies in A_(v-1) (true at v = 1, 2: a cone at level 1), then A_v contains the curve with members
  S^(v)(m) -+ 1 (v-fold composite), F_v(m s^(v)) = F_1(m) s^(v). At v >= 3 the condition is that s^(v) has all even
  elementary symmetric functions zero in K_(v-1) (A_(v-1) is no longer a cone). OPEN.
- **twinUnb.** The tower points are points of A_v, but beyond the window (the first tower twin at v = 2 is at
  c = 1119528, beyond the band 148877), so K109 does not make them twins; their primality is the prime question for
  S(S(m)) -+ 1 (two-polynomial prime values; prior art: Schinzel's hypothesis H). The window point u is one point.
  Through UCN and K109, a level-free cross-point law (d = 1 - lambda_v in L_v with a window pair) would give a window
  point of A_v at every v, which is the converging statement; it holds at v = 1, 2 (3.4) and is not tested above.
- K50-K109 decide none of the statements of this session (they are statements on norms in K_1).
- **Filter:** at beta = 1 the S-type lift set is thin: the tower, the sine ratios and one window point (with its
  conjugates). Verdict: OPEN; the structure that reaches a window point is the cross-point u = 1 - lambda.

## 8. Laws

- LDK (Dickson coordinate of the lift map), every v: PROVED, written (1.2).
- LTW (the tower intertwines F_1 and F_2), v = 2: PROVED, written; every v under "Q s^(v) in A_(v-1)": OPEN.
- LTT (T-type tower and cosine ratios), v = 2: PROVED, written.
- LCU_S (off the tower, the S-type lift set is the sine ratios and +-u): MEASURED, [-8, 8]^3, 0 exceptions.
- LCU for L_T, LCU-b for L_T: FALSE AS STATED (instances in section 4).
- LCUR (no line or conic through u in L): MEASURED in the boxes of 3.3.

## 9. Open items

- **Next test (the cross-point law LXP).** Statement: for every v >= 1, d = 1 - lambda_v = theta_(v-1) - 1 lies in L_v,
  and F_v(d) is a point of A_(v-1) whose pair is a twin of level v. Holds at v = 1 (17, 19) and v = 2 (107, 109). Its
  proof would go through the Dickson coordinate: u_v = mu_v/(zeta - zeta^-1) = 1/s_1^(v), a sine ratio of the
  conjugate set. The first new instance is v = 3 (an element of O_2, the image in A_2), outside this session's
  level rule.
- Why only units lie off the tower of L (LCU_S): an argument from e_2(F(d)) = 0 in the Dickson coordinate. OPEN.
- LTW at every v: whether s^(v) = sqrt(-3)/mu_v has all even elementary symmetric functions zero in K_(v-1). OPEN.
- The T-type point at N = 37 and the extra units: their x-coordinate. OPEN.

## 10. Files

`session155a.py` (modes box [B], curves); `session155a_box3.txt`, `session155a_box8.txt`, `session155a_curves.txt`.
No kernel file.
## 11. Record (S156)

The manager checked parts of this session independently with an exact script (Z[theta_1], reduced polynomials):
- s_1 = (0, 1, 1) and s_2 = (1, 1, 1) lie in L with the trivial pair; u = (-1, 1, 0) gives (28, -20, 12), members 109,
  -107.
- lambda (1 + theta)^2 = 3; 2 + theta = (2cos(8 pi/9))^2; (theta - 1)^2 (2 + theta) = 1.
- The T-type instance d = (-4, -2, -3): N(d) = 37, image (619, 704, 459), members -487, 489.
- d = 1 - lambda_v: d = -2 at v = 1 (members 17, 19) and d = theta_1 - 1 at v = 2.
- The box [-3, 3]^3 holds 14 nonzero points of L. The brief's list of ten was the manager's error: its script took
  resultants of unreduced polynomials, whose sign flips with the degree, and lost the four trivial-pair points +-s_1,
  +-s_2. The count 14 stands.
Not checked by the manager: the 4913-point boxes, the line and conic searches of LCUR, the v >= 3 tower statement, and
the text changes in STATE.md, TREE.md, unstick_S.md section 28 and line_S_construction.md.

LXP at v = 3, computed by the manager (exact integer determinants in O_2): u = theta_2 - 1, lambda_3 = 2 - theta_2,
delta = 3u - lambda_3 u^3 gives N_2(1 - delta) = 2015443 (prime), N_2(1 + delta) = 6814207 = 809 * 8423,
D = 8829650, so delta is not in A_2. At v = 4 (u = theta_3 - 1 in K_3) D = -2646548504595444094. The sine-ratio units
s_a/s_b of Q(zeta_27) (a, b in 1..13, prime to 3) give no non-trivial point of A_2 under F_3; at v = 2 the same scan
gives only s_4/s_1 = u (107, 109). LXP as stated is FALSE at v = 3 by this computation; its counterpoint and
adjudication are in `session156.md`.