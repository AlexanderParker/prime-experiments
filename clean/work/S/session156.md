# Session 156, line S: the lift one level up, on the level-3 window columns 135, 270, 378, 432

Child of S155 (`session155.md`; `unstick_S.md` section 28). Date: 2026-12-15.

Record point: `session155.md` section 11 now records the manager's independent check of the points of S155, that the
brief's list of ten was the manager's error (14 is right), and the manager's level-3 computation of LXP.

Notation. K_v = Q(theta_v), theta_v = 2cos(2 pi/3^(v+1)); the base of the lift to level 3 is K_2 = Q(theta_2), its
CM field Q(zeta_27) = K_2(sqrt(-3)), eta = zeta_27, xi = zeta_81 (xi^3 = eta, xi + 1/xi = theta_3). c-bases as in
S151-S155. A_v: D = N(1 - Z) + N(1 + Z) = 2. The window at v = 3: members below 25921 = 161^2.

## 1. The lift equation in its own coordinate (written before computing)

**1.1 The equation.** Z = z + gamma in K_3, z in K_2 (in the K_3 c-basis, z is the part on c_0, c_3, ..., c_24, so z is in
O_2 when Z is in O_3), gamma = g xi + conj with g in Q(zeta_27). RN (S154): N_(3/2)(1 +- Z) = sigma +- delta with
sigma = 1 + 3(z^2 - n), delta = z^3 + 3z - 3nz + q, n = N(g), q = Tr(eta g^3). A lift of an A_2 point w with a
unit sigma of norm 1 is (z, g) with delta = sigma w (UCN: then Z is in A_3 with the members of w). Given sigma, w and
any z in O_2, the equation fixes the two relative invariants of gamma:

  n3 := 3n = 3z^2 - sigma + 1,   q = sigma w - z^3 - 3z + n3 z   (both in O_2),

and the lift exists at (sigma, z) iff the relative characteristic polynomial t^3 - n3 t - q of gamma has its roots in
K_3, that is, iff g exists with N(g) = n3/3 and Tr(eta g^3) = q. Since eta g^3 and its conjugate are the two roots of
X^2 - qX + n^3:
- **(reality)** T := 4 n3^3 - 27 q^2 = 81 Y^2 for some Y in K_2: T is totally nonnegative (the three relative
  conjugates of gamma are real) and a square in O_2 (the relative discriminant 27(4n^3 - q^2) of a cyclic cubic is a
  square);
- **(Kummer)** rho = (q + Y sqrt(-3))/2 (one of the two signs of Y) satisfies rho/eta in (Q(zeta_27)^*)^3: then
  g = (rho/eta)^(1/3), and N(g)^3 = N(rho/eta) = n^3 forces N(g) = n;
- **(integrality)** gamma = g xi + conj in O_3.
So the lift is a cube condition in Q(zeta_27), fibred over the free choice of z in O_2 and of the unit sigma.

**1.2 How sigma, beta, eps and A enter.** At sigma = 1, n = z^2 and RCR1 (S154) writes every solution as z = d N(beta),
g = d eps beta^2 with beta in Z[zeta_27]; this converse needs unique factorization in Z[zeta_27], which holds:
Q(zeta_27) has class number 1 (Masley and Montgomery, "Cyclotomic fields with unique factorization", J. reine angew.
Math. 286/287 (1976); 27 is in their list). In those terms the lift equation is A d^3 - 3N(beta) d + w = 0 with
A/N(beta)^3 = 2 -+ Tr(eta-bar kappa), kappa = (beta-bar/beta)^3, a relative norm-one element; beta = 1 gives
A = 2 -+ theta_2 and its conjugates (the S- and T-types of LDK and LTT: lambda_3 = 2 - theta_2 and 2 + theta_2), and
beta of larger norm the rest. The z-search of 1.1 covers every beta, eps and A at once, because z is free and RCR1 is
a reparametrization of the same solutions. A unit sigma != 1 is the twisted lift (the 50 level-2 lifts of 45 and 135
in S154 had sigma != 1).

**1.3 The two-level gate.** The same equation at v = 2 (base K_1, Q(zeta_9)) must reproduce the S154 lifts: the A_1
point w = (-28, 20, -12) of 18 at sigma = 1, z = (1, -1, 0); the A_1 point w = (-35, 25, -15) of 45 at
sigma = (-53, -60, -39), z = (0, 0, -1).

## 2. Pre-registration

| id | statement (exact hypothesis) | decided by K50-K109? | breaking instance |
|---|---|---|---|
| LEQ | the lift equation of 1.1: (sigma, z) lifts w iff T = 4 n3^3 - 27 q^2 is 81 Y^2 with Y in K_2 and (q +- Y sqrt(-3))/(2 eta) is a cube in Q(zeta_27), with gamma integral | no (written) | the v = 2 gate fails to reproduce the S154 lifts |
| **LUP_3 (the law)** | every window twin of level >= 3 with points in A_2 (here 135, 270, 378, 432, rows of `session152a_pts2.txt`) has an A_2 point w that lifts along UCN_3 to A_3: some unit sigma of norm 1 of O_2 and z in O_2 with the conditions of 1.1, the members of w kept | no | a column with no lift (in every sigma and z) together with a point of A_3 for its pair not of this form, or a column with no point of A_3 at all |
| LXP at v = 3 | F_3(theta_2 - 1) = 3u - lambda_3 u^3 lies in A_2 | no | D(F_3(u)) != 2 (the manager: D = 8829650) |

Predictions:
- LEQ: the gate at v = 2 finds both S154 lifts.
- The manager's pre-check: for the rows tested, lambda_3 X^3 - 3X + w has no root in K_2 (resultant irreducible of
  degree 27).
- LXP at v = 3: D != 2, the manager's numbers reproduced.
- LUP_3: I predict a lift exists for each of the four columns. The test is bounded: sigma = 1 and z in [-2, 2]^9 on one
  row per column; sigma = 1 and z in [-1, 1]^9 on every row; sigma in the unit box below and z in [-1, 1]^9 on every
  row. A column with no lift in these boxes does not refute LUP_3 (the boxes are finite); it moves item 4 (a direct
  search of A_3 for 135) into play, and the law stands or falls by what that search finds.

**Boxes.** sigma: 1, and +-u_a^(+-1) and +-u_a^(+-1) u_b^(+-1) (a < b) over the eight cyclotomic units
u_a = sin(2 pi a/27)/sin(2 pi/27), a in {2, 4, 5, 7, 8, 10, 11, 13}, the sign chosen so that N(sigma) = 1 (129 units).
z in O_2 in the c-basis. Filters (each necessary): T >= 0 at the nine real embeddings; T a square mod the nine primes
of K_2 above p for p = 109, 163, 271; then exact: Y from the embeddings (512 sign patterns), the cube test at the 18
primes of Q(zeta_27) above p for p = 109, 163, 271, 379, 433, and the exact construction of g, gamma and Z with its
members by the exact norm of degree 27.

**2b. Item 4, registered before its computation.** The direct route for 135 (and the other columns) runs the lift
forwards: by RCR1 at beta a root of unity (z = d, g = d eps beta^2, d in O_2), Z is in A_3 iff
w = 3d - A d^3 is in A_2, with A = 2 -+ c_j, j prime to 3 (the 18 conjugates of lambda_3 and of 2 + theta_2). Galois
moves each A to a conjugate with the same members, so two maps suffice: F_S(d) = 3d - (2 - theta_2) d^3 and
F_T(d) = 3d - (2 + theta_2) d^3.

| id | statement (exact hypothesis) | decided by K50-K109? | breaking instance |
|---|---|---|---|
| LFW | A_3 has points with sigma = 1, beta a root of unity and d in O_2 whose pair is a window twin of level >= 3 | no | none in the box (a box result, not a refutation) |
| LTW_3 | the tower of LTW one level up: Z s^(3), s^(3) = sqrt(-3)/mu_3 = (zeta^9 - zeta^-9)/(zeta^13 - zeta^-13) in K_2 (zeta = zeta_27), lies in L_3: s^(3) has every even elementary symmetric function 0 | no | D(m s^(3)) != 2 at m = 1 |

Box: d in [-2, 2]^9 for both maps (1953125 each). Filter: |N_2(1 -+ w)| < 10^7 from the embeddings and D = 2 to
10^-6, then exact. Prediction: LTW_3 fails (S155: the condition is that A_2 contain the line Q s^(3), which A_2, not a
cone, need not do); LFW: points of A_3 exist in the box with window twin pairs.
**Scorecard:** section 4.

## 3. Results

Scripts `session156a.py` (modes gate, lift [s1big | units]) and `session156b.py` (the forward route); outputs
`session156a_gate.txt`, `session156a_lift_s1big.txt`, `session156a_lift_units.txt`, `session156b_fwd1.txt`,
`session156b_fwd2.txt`.

**3.1 Gates (gate).**
- The manager's pre-check, one row per column: the resultant of lambda_3 X^3 - 3X + w with the minimal polynomial of
  theta_2 is irreducible of degree 27 for 135 (811, -809), 270 (1621, -1619), 378 (2269, -2267), 432 (-2591, 2593).
- LXP at v = 3 reproduced: delta = 3u - lambda_3 u^3 = (23, -19, 13, -5, 1, 0, 0, 0, 0), N_2(1 - delta) = 2015443
  (prime), N_2(1 + delta) = 6814207 = 809 * 8423, D = 8829650. The 162 units +-s_a/s_b at v = 3 give no non-trivial
  point of A_2 under F_3; at v = 2 the 18 units give only +-s_4/s_1 = +-u (107, 109). s_13/s_1 at v = 3 is
  (1, -1, 1, -1, 1, 0, 0, 0, 0), not in L_3.
- The lift equation at v = 2 (LEQ) reproduces S154: w = (-28, 20, -12) (18) at sigma = 1 lifts at z = (1, -1, 0) to
  three points of A_2 (members -107, 109), among them (1, 1, -1, -1, -1, 0, 0, 0, 0); w = (-35, 25, -15) (45) at
  sigma = (-53, -60, -39) lifts at z = (-1, 1, 0) and z = (0, 0, -1) to six points (members -269, 271), among them
  (0, -3, -2, 0, -2, -2, -1, 1, -3), an S154 row. Filter counts at 18: 125 z, 20 real, 3 square mod 109, 1 after
  163 and 271, 1 exact square, 1 cube (both signs of Y: 2).

**3.2 sigma = 1, z in [-2, 2]^9, first row of each column (lift s1big).**

| column | row (A, B) | z tested | real | square mod 109 | mod 163 | mod 271 | exact square | cube | lifts |
|---|---|---|---|---|---|---|---|---|---|
| 135 | 811, -809 | 1953125 | 264217 | 676 | 0 | 0 | 0 | 0 | 0 |
| 270 | 1621, -1619 | 1953125 | 223047 | 555 | 2 | 0 | 0 | 0 | 0 |
| 378 | 2269, -2267 | 1953125 | 276843 | 607 | 1 | 0 | 0 | 0 | 0 |
| 432 | -2591, 2593 | 1953125 | 205494 | 421 | 1 | 0 | 0 | 0 | 0 |

No z survives the square condition: in this box the relative discriminant T is never a square in O_2.

**3.3 The forward route (session156b, d in [-1, 1]^9 and [-2, 2]^9).**
- LTW_3: s^(3) = (zeta^9 - zeta^-9)/(zeta^13 - zeta^-13) = (1, 1, 1, 1, 1, 0, 0, 0, 0), N = 81, lambda_3 s^2 = 3;
  characteristic polynomial t^9 - 9t^8 + 90t^6 - 243t^4 + 243t^2 - 81 (all even e_(2j) = 0; it is the polynomial of the
  pure tower W' of S153), and N_2(1 + k s^(3)) = 81k^9 - 243k^7 + 243k^5 - 90k^3 + 9k + 1 = 1 + S(S(k)) exactly.
  **The line Q s^(3) lies in A_2.**
- F_S on [-2, 2]^9: 27 points of A_3 with members below 10^7, all with the trivial pair (1, 1). F_T: 35 points:
  1 at (1, 1), 28 at (1, 3), 4 at (487, 489 = 3 * 163), 2 at (3889, 3891 = 3 * 1297). No window twin; no point of 135,
  270, 378 or 432.
- The pair (487, 489) is the pair of the S155 T-type point at N = 37 (level 2) and of 220 level-2 window rows (S154): it
  recurs at levels 1, 2, 3, with the factor 3 in one member.
**3.4 LTW at every v (PROVED, written; found by the LTW_3 check).** Let a_v = zeta_(3^v)^(k_v), k_v = (3^v - 1)/2, so
mu_v = a_v - a_v^-1 and s^(v) = sqrt(-3)/mu_v (S155). With zeta' = zeta_(3^(v+1)) and a = a_(v+1): a^2 = zeta'^-1 and
3k_v = k_(v+1) - 1, so mu_v = a^3 - a^-3 and

  mu_v / mu_(v+1) = (a^3 - a^-3)/(a - a^-1) = a^2 + 1 + a^-2 = 1 + theta_v,   hence   s^(v+1) = s^(v) (1 + theta_v),

  s^(v) = (1 + theta_1)(1 + theta_2) ... (1 + theta_(v-1))   (s^(1) = 1, s^(2) = 1 + theta_1, s^(3) = (1 + c_3)(1 + c_1)).

The point d(1 + theta_v), d in K_(v-1), is the beta = 1, eps = 1 relative ruling (z = d, g = d), and
N_(v/v-1)(1 + d(1 + theta_v)) = (1 + d)^3 - 3(1 + d)d^2 + theta_(v-1) d^3 = 1 + 3d - lambda_v d^3 (from the relative
minimal polynomial t^3 - 3t - theta_(v-1)); with -d the other member. Since lambda_v s^(v)^2 = -mu_v^2 s^(v)^2 = 3,
F_v(k s^(v)) = (3k - 3k^3) s^(v) = -S(k) s^(v). So, with P_v defined by N_(v-1)(1 + k s^(v)) = 1 + P_v(k):

  N_v(1 +- k s^(v+1)) = N_(v-1)(1 -+ S(k) s^(v)) = 1 +- P_v(-S(k)),   P_1(k) = k,   P_(v+1)(k) = P_v(-S(k)).

By induction P_v is odd, so D(k s^(v+1)) = 2 for every rational k: **the line Q s^(v+1) lies in A_v for every v**, and
its members are 1 +- P_(v+1)(k) with P_(v+1) = +-S^(v) (the v-fold composite of S(m) = 3m^3 - 3m; P_2 = -S,
P_3 = S o S, as computed). Columns: 9 | S(m) for every m, and v_3(S(x)) = 1 + v_3(x) when 9 | x, so
v_3(S^(v)(m)) >= v + 1 and the column S^(v)(m)/6 has v_3 >= v: every twin on the line has level >= v, by
construction. At v = 2 this line is the S155 tower; at v = 3 its generator s^(3) is (a conjugate of) the S153 tower
axis W'.
**3.5 sigma in the unit box, z in [-1, 1]^9, every row (lift units).**

| column | rows | (sigma, row) pairs | z tested | real | square mod 109 | mod 163 | mod 271 | exact square | cube | lifts |
|---|---|---|---|---|---|---|---|---|---|---|
| 135 | 82 | 10578 | 208206774 | 8932438 | 19016 | 24 | 0 | 0 | 0 | 0 |
| 270 | 84 | 10836 | 213284988 | 7012108 | 14536 | 46 | 0 | 0 | 0 | 0 |
| 378 | 64 | 8256 | 162502848 | 5292420 | 11330 | 22 | 0 | 0 | 0 | 0 |
| 432 | 24 | 3096 | 60938568 | 1296174 | 2844 | 14 | 0 | 0 | 0 | 0 |

No (sigma, z) in the boxes passes the square condition on T. No lift of any of the 254 rows is found; no point of A_3
of 135, 270, 378 or 432 is found by the forward route either.

## 4. Scorecard

| id | prediction | result | status |
|---|---|---|---|
| LEQ | the v = 2 gate reproduces the S154 lifts | both reproduced (18 at sigma = 1, 45 at sigma = (-53, -60, -39)) | PROVED (1.1), checked |
| pre-check | lambda_3 X^3 - 3X + w has no root in K_2 | resultant irreducible of degree 27, one row per column | confirmed |
| LXP at v = 3 | D != 2 | D = 8829650 | FALSE AS STATED at v = 3 (instance u = theta_2 - 1) |
| LUP_3 | a lift for each column in the boxes | no lift in any box (3.2, 3.5) and no A_3 point of the four columns by the forward route (3.3) | OPEN: neither a lift nor an A_3 point not of lift form exists in hand; the boxes do not decide it |
| LTW_3 | fails | **holds**: Q s^(3) lies in A_2, members 1 +- S(S(k)) | PROVED at every v (3.4); my prediction refuted in favour of more structure |
| LFW | window twins of level >= 3 on A_3 at beta a root of unity, d in [-2, 2]^9 | none; only the trivial pairs and (487, 489), (3889, 3891) | box result; OPEN |

## 5. Mechanism

The lift is a Kummer condition in Q(zeta_27) fibred over z and sigma (1.1). For a random z the relative discriminant T
of size H is a square in O_2 with chance about H^(-9/2) (a square of size H is one of about H^(9/2) elements among
H^9), so the solutions are not found by sampling z: they lie on the parametrized families of RCR1 (z = d N(beta),
g = d eps beta^2), where T is a square identically and the condition becomes a cubic A d^3 - 3N(beta) d + w = 0 with a
root d in K_2. At v = 2 the square condition costs 3 conditions on 3 coordinates and the box [-2, 2]^3 met the families
(18 and 45 lifted); at v = 3 it costs 9 on 9, and the boxes met only the trivial families. The forward route (LFW) runs
the families directly at beta a root of unity: their only non-trivial pairs are the 3-divisible pairs (487, 489) and
(3889, 3891) of the T-type, and the S-type family carries the tower.

The structure that does pass every level is the tower (3.4): s^(v+1) = s^(v)(1 + theta_v) is the beta = 1 relative
ruling at d = s^(v), and the relative norm sends the line of level v + 1 to the line of level v with k -> -S(k). The
mechanism is the identity mu_v/mu_(v+1) = 1 + theta_v of the Dickson coordinates of two consecutive levels.

## 6. Counterpoints and adjudications

- **LXP at v = 3 (the manager's refutation).** Counterpoint: LXP rested on 1 - lambda_v, which coincides with the
  cross-point 1/s_1 only at v = 2 (u = theta_1 - 1 = 1/s_1); the level-free reading of the S155 mechanism is
  "the sine ratio of the conjugate set", and its v = 3 candidates (all 162 units +-s_a/s_b, s_13/s_1 among them) also
  fail. Adjudication: LXP is FALSE AS STATED at v = 3 (D = 8829650 at u = theta_2 - 1), and its cross-point reading is
  FALSE AS STATED at v = 3 over the sine-ratio units (0 of 162). The window point u of S155 is a level-2 object, not a
  level-free one. What survives: LDK and the tower, which is now PROVED at every v (3.4).
- **LUP_3.** Counterpoint: the boxes are finite (z in [-2, 2]^9 or [-1, 1]^9, sigma a product of at most two cyclotomic
  units), and the square condition makes box searches blind to the families (section 5). Adjudication: OPEN; no instance decides it. The refutation condition of 2 (an A_3 point of the pair not
  of lift form, or no A_3 point at all) is not met by anything computed.
- **LTW_3 (my refuted prediction).** Counterpoint: I expected A_2, not a cone, to cut the line. Adjudication: the line
  lies in A_2 because its members are odd polynomials in k (P_3 = S o S), by the recursion of 3.4. PROVED.
- **LFW.** Counterpoint: the T-type family does reach non-trivial pairs (487, 489) and (3889, 3891), each with a
  member divisible by 3, at levels 1, 2, 3. Adjudication: no window twin in the box; OPEN.

## 7. What it gives

- **The tower at every level (PROVED, written):** A_v contains the line Q s^(v+1), s^(v+1) = (1 + theta_1) ... (1 + theta_v),
  with members S^(v)(k) -+ 1 up to sign, and every twin on it has level >= v by construction (v_3(S^(v)(k)) >= v + 1).
  This is a level-free structural law: one rational curve in A_v at every v, built from the curve of level v - 1 by the
  relative ruling, the map on members being k -> S(k).
- **twinUnb.** The tower pairs are S^(v)(k) -+ 1; for k >= 2 they lie beyond the window at every v (already S(S(2)) =
  17442 > 2809 at v = 2), so K109 does not make them twins; their primality is the two-value prime question for the
  composite S^(v) (prior art: Schinzel's hypothesis H), the root question in disguise along one curve. The converging
  statement needs window points of A_v at unboundedly many v; at v = 3 none is in hand (EW => at v = 3 untested by an
  instance), and the lift from A_2 is blind in boxes.
- K50-K109 decide none of these statements.
- **Filter:** structural law gained (the tower at every v); LXP dead at v = 3; the lift to the level-3 columns OPEN.
  Verdict: OPEN.

## 8. Laws

- LEQ (the lift equation: reality, square and cube conditions), every v: PROVED, written (1.1); checked at v = 2.
- LTW (the tower, s^(v+1) = s^(v)(1 + theta_v), Q s^(v+1) in A_v, members S^(v)(k) -+ 1, level >= v): PROVED,
  written, every v (3.4); checked at v = 2 (S155) and v = 3 (exact characteristic polynomial).
- LXP: FALSE AS STATED at v = 3; its sine-ratio reading FALSE AS STATED at v = 3 (0 of 162).
- LUP_3, LFW: OPEN (box results of 3.2, 3.3, 3.5).

## 9. Open items

- **Next test (LUP_3 through the families).** Statement: some A_2 point of 135 lies in the image of the RCR1 family,
  w = 3N(beta) d - A_beta d^3 with d in K_2, beta in Z[zeta_27]. Run it forwards: for beta of small relative norm (the
  primes of Q(zeta_27) above 19, 37, 73 and the units), d in a box of O_2, test w in A_2 with the members of 135; and the
  twisted families (sigma a unit, z = d N(beta) twisted) in the same way.
- EW => at v = 3: an A_3 window point of any level-3 twin column, by any route. OPEN.
- The 3-divisible pairs (487, 489), (3889, 3891) on the T-type families at levels 1, 2, 3: whether a pair with a
  member divisible by 3 recurs at every level. OPEN.
- A kernel form of LTW: the polynomial part (P_(v+1)(k) = P_v(-S(k)), oddness, v_3(S^(v)(m)) >= v + 1) is elementary;
  the field part (mu_v/mu_(v+1) = 1 + theta_v, the relative norm of d(1 + theta_v)) needs the cyclotomic tower in the
  kernel. OPEN.

## 10. Files

`session156a.py` (modes gate, lift s1big, lift units), `session156b.py` (the forward route, argument R);
`session156a_gate.txt`, `session156a_lift_s1big.txt`, `session156a_lift_units.txt`, `session156b_fwd1.txt`,
`session156b_fwd2.txt`. No kernel file.
## 11. Record (S157)

The manager checked LTW independently at three levels with an own exact script (power basis of K_w with minimal
polynomial T^w(x) + 1, norms by integer determinant): s^(w+1) = (1 + theta_1) ... (1 + theta_w) in K_w has norm -3, 81,
-3^13 at w = 1, 2, 3, and lambda s^2 = 3 at each; D(k s^(w+1)) = 2 for k = 1, 2, 3 with members 1 +- S^w(k): at w = 1,
17/19 and 71/73; at w = 2, 17441/17443 and 1119527/1119529; at w = 3, 15918791692337/15918791692339 and
4209457554143899271/4209457554143899273. The line law holds through K_3.
Not checked by the manager: the 6.4 * 10^8 lift search, the forward route on [-2, 2]^9, the LEQ argument in full, the
Masley-Montgomery citation, and the text changes in STATE.md, TREE.md, unstick_S.md section 29 and
line_S_construction.md.