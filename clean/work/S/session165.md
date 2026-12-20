# Session 165, line S: the planes of w = u/ubar, idea 39-i, and the unit plane

Child of S164 (`session164.md`).

The object is the norm-one function w = u/ubar = u^2/n^3 of PN6. This session takes it in both directions:
- its level sets across the images (the plane law PLN);
- its fibres inside one image (idea 39-i(i));
- A_2 read on its simplest level set, the unit plane.

Sections 3 and 4 were written to this file before any computation. That covers the gate, the six test pairs and the
unit-plane enumeration. The other sections were written after.

Scripts and their outputs:
- `session165a.py`: the gate, the classes and idea 39-i(i) on the reading pairs and at level 1. Output
  `session165a_out.txt`.
- `session165b.py`: idea 39-i(i) on the six test pairs. Output `session165b_out.txt`.
- `session165c.py`: the unit plane, the points on file in the nine planes, and the one enumeration. Output
  `session165c_out.txt`.

No kernel file. PLN and PRL are identities in K_v and O_v, not steps of the twin argument.

## 0. Where it stands

**PLN (PROVED, every level).** The level sets of w are planes.
- Two points have the same w exactly when g_1 = t g_2 omega^j with t in K_(v-1).
- So the level set through g = beta is the plane P_beta = {z + t Y_beta}.
- On it, the two members are the norms of one binary cubic form at two arguments:
  a = Phi(1 - z, t), b = Phi(1 + z, -t), with Phi(X, T) = X^3 - 3B X T^2 - Q T^3.
- kappa = z^2 - B t^2.
- The plane maps to the images with degree 6. Its fibre over an image is the fibre of w on E (PN6).
- The family that S164 named as missing exists: P_beta meets every fibre in a fibre of w. It is a plane, not a curve.
- At level 1 the plane section is the ruling together with its mirror ruling (A' = 4N^3 - A). The degree is 6 = 3 + 3,
  and it reproduces the record: {-21, 7, 14} and {-3, -2}.

**PRL (PROVED, every level).** Take a root in K_(v-1) of the 39-i polynomial through a point.
- It is a point of K_v on the same plane over the same image, with t_1 = B q(z_1)/(Q n(z_1)).
- If the root is integral, so is the point: it is a point of A_v with the same members.

**Idea 39-i(i) (pre-registered, held).**
- Test pairs: on 248 of 248 points of the six test pairs, P has no root in K_1 other than z_0 (none in O_1, none
  outside it), and z_0 is a simple root.
- Reading pairs: 518 of 518 reproduced.
- So through every point on file, the plane of w holds exactly one K_1-point of its image's fibre.
- MEASURED, 766 points, 0 exceptions. At level 1 it is false (the ruling (7, 3) holds three).

**The classes.**
- The class of a row is its plane P_beta, that is g up to K_1^x and omega, up to the Galois group of Q(zeta_9).
- The 17 classes with more than one point are tabulated with beta, B and N_1(B) (section 6).
- Nothing on the record forces a class to hold two pairs. The candidate "only a plane with a cone line, B a square"
  (TPB) is FALSE AS STATED. The class with N_1(B) = 127 holds (107, 109) and (269, 271) at the same g.
- No statement about the test pairs follows.

**The unit plane.**
- A_2 on it is one equation in (z, t): N_1(Phi(1 - z, t)) + N_1(Phi(1 + z, -t)) = 2, Phi(X, T) = X^3 - 3XT^2 - theta_1 T^3.
- In x = z - t, y = z + t the level sets of sigma are the hyperbolas x y = kappa. The line pair x y = 0 is the cone
  slice.
  - x = 0 carries the S-tower (LTW).
  - y = 0 carries the T-tower, which is where the columns' conjugate sits (LTT, S155).
- UHY (pre-registered, held): off the cone each hyperbola carries at most one twin point up to the mirror.
  - On file: 9 planes, 0 breaks.
  - In the box [-5, 5]^6: 26 twin points, 11 hyperbolas, 0 breaks.
- The hyperbolas are not producers. The line pair has no successor off the cone.

**Next test.** Idea 40-i: the horizontal lines of a plane (g fixed, z free), on the two points that share g in the
class N_1(B) = 127.

## 1. Record points applied

- `session164.md` section 10, "Record (S165)", holds:
  - the manager's independent check of S164 (both level-2 tables, the 16 new points, the level-1 chords and labels,
    the CHL argument);
  - what was not checked (the completion bound, the proofs of RUL and CEF beyond their numbers, the text of STATE.md,
    TREE.md and line_S_construction.md);
  - what the check adds: 39-i(i) on the 518 reading points, and the level-1 roots;
  - the commit 389564f.

## 2. Gate (session165a.py sections 1 to 5; session165c.py section 1)

Every fact the brief lists is reproduced on the 1334 reading rows.

| fact | result |
|---|---|
| exact values of w on the reading rows | 165 |
| against the first row with the same w: g = t beta omega^j with t in K_1 | 0 failures |
| a = Phi(1 - z, t) | 0 failures |
| b = Phi(1 + z, -t) | 0 failures |
| kappa = z^2 - B t^2 | 0 failures |
| classes up to Gal(Q(zeta_9)/Q) | 63 |
| points (pair, image, z) up to Galois and the mirror, per class | 1, 2, 3, 4, 5, 9 points on 46, 9, 4, 2, 1, 1 classes |
| classes with more than one point / holding both pairs | 17 / 9 |
| the nine planes g = t zeta_9^k: rows by k = 0..8 | 16, 16, 18, 16, 16, 18, 16, 16, 18 |
| w on plane k | zeta_9^2, zeta_9^5, zeta_9^8, repeating with period 3 |
| points (image, z) in the nine planes | 38 of (107, 109), 12 of (269, 271); up to Galois and the mirror 9 points over 9 images |
| unit plane rows (k = 0) | 16; sigma, delta and the members recomputed from (z, t) on 16 of 16 |
| the two unit-plane examples of the brief | both on file, with the stated z, t, sigma, delta |
| (-1, 0, 1, 0, -1, 0, 1, 0, -1) times theta_2 | 1 |
| X / theta_2 at X = 3, 5, 7 | t = X / theta_1 = X(1, 0, -1), z = -t, g = t zeta_9, sigma = 1, w = zeta_9^5, members 5779, -5777; 1330671, -1330669; 33385283, -33385281 (T(T(X)) +- 1) |
| 39-i(i) on the reading pairs | 378 + 140 points, no second root in O_1 (nor in K_1), z_0 simple at all 518 |
| level 1, delta = 18 | rational roots {-21, 7, 14} through -21, 7, 14 and {-3, -2} through -3, -2 |

The unit-plane rows are printed in full in session165a_out.txt section 2.

## 3. PLN: the level sets of w (proof, every level)

**Notation, level v >= 1.**
- Fields and rings:
  - L_v = Q(zeta_(3^v)), and K_(v-1) = L_v^+ its real subfield.
  - zeta' = zeta_(3^(v+1)), and omega = zeta_3 is in L_v.
  - O_(v-1) is the ring of integers of K_(v-1).
- A point of K_v is Z = z + gbar zeta' + g zeta'^-1, with z in K_(v-1) and g in L_v (KCI).
- Quantities of a point:
  - n = g gbar, u = gbar^3 zeta_(3^v), q = u + ubar;
  - kappa = z^2 - n, sigma = 1 + 3 kappa, delta = z^3 + 3z - 3nz + q;
  - a = sigma - delta = N_rel(1 - Z), b = sigma + delta = N_rel(1 + Z).
- w = u/ubar = u^2/n^3 = (gbar/g)^3 zeta_(3^v)^2, a function of g alone. It has norm 1.

**PLN (PROVED, every v).** Let g_1 and g_2 be nonzero elements of L_v.
- Then w(g_1) = w(g_2) exactly when g_1 = t g_2 omega^j with t in K_(v-1) and j in {0, 1, 2}.
- The relative conjugation zeta' -> zeta' omega fixes z and sends g to g omega-bar. So up to the relative conjugates,
  the level set of w through a point with g = beta is the plane

  P_beta = {z + t Y_beta : z, t in K_(v-1)},  Y_beta = betabar zeta' + beta zeta'^-1.

Proof.
- w(g_1) = w(g_2) iff (gbar_1/g_1)^3 = (gbar_2/g_2)^3, iff gbar_1/g_1 = omega^k gbar_2/g_2 for some k.
- Put r = g_1/g_2. That condition reads rbar = omega^k r.
- If it holds, put t = r omega^-k. Then tbar = rbar omega^k = r omega^(2k) = r omega^-k = t, so t is real, and
  g_1 = t g_2 omega^k.
- Conversely, g_1 = t g_2 omega^j with t real gives rbar = omega^(-j) t = omega^(2j) r, so the cubes agree.
- The relative conjugate of z + gbar zeta' + g zeta'^-1 under zeta' -> zeta' omega is z + (g omega-bar)bar zeta' +
  (g omega-bar) zeta'^-1.

**On P_beta.** Put B = beta betabar and Q = betabar^3 zeta_(3^v) + beta^3 zeta_(3^v)^-1, both in K_(v-1).
- The relative conjugates of Y_beta have sum 0, pairwise sum -3B and product Q. So Y_beta^3 - 3B Y_beta - Q = 0, and
  N_rel(X - T Y_beta) = Phi(X, T) = X^3 - 3B X T^2 - Q T^3.
- The two members are the norms of one binary cubic form at two arguments:
  a = N_rel(1 - Z) = Phi(1 - z, t), and b = N_rel(1 + Z) = -Phi(-1 - z, t) = Phi(1 + z, -t).
- n = B t^2, kappa = z^2 - B t^2, q = Q t^3, and so
  sigma = 1 + 3(z^2 - B t^2), delta = z^3 + 3z - 3B t^2 z + Q t^3.
- The relative cone kappa = 0 meets the plane in z^2 = B t^2. This is a line pair z = +-sqrt(B) t when B is a square in
  K_(v-1), and it has only the origin as a K_(v-1)-point otherwise.

**The degree of the plane map (PROVED, every v).** The map P_beta -> (sigma, delta) has degree 6.
- Its fibre over (sigma, delta) is the intersection of the conic z^2 - B t^2 = kappa with the cubic
  z^3 - 3B t^2 z + Q t^3 + 3z = delta.
- On the conic, the cubic reads Q t^3 = q(z), where q(z) = delta + 2z^3 - 3(1 + kappa) z.
- Eliminating t gives B^3 q(z)^2 - Q^2 n(z)^3 = 0, with n(z) = z^2 - kappa.
- Its leading coefficient is 4B^3 - Q^2 = -(u_beta - ubar_beta)^2. This vanishes only if w(beta) = 1.
- w = 1 would make gbar/g a cube root of zeta_(3^v)^-2, a primitive 3^(v+1)-th root of unity in L_v. That is
  impossible.
- So the conic and the cubic have no common point at infinity, and the fibre has exactly 6 points with multiplicity.
  Each one has t = B q(z) / (Q n(z)) when Q n(z) != 0. When Q = 0 (w = -1) the fibre is t -> -t symmetric.
- The fibre of the plane over an image is the fibre of w on E_(sigma,delta). The degree 6 is the degree of PN6.

**PRL, the plane root lemma (PROVED, every v).** Let Z_0 = z_0 + t_0 Y_beta be a point of K_v over (sigma, delta),
with Q != 0. Put P(z) = n_0^3 q(z)^2 - q_0^2 n(z)^3 = t_0^6 (B^3 q(z)^2 - Q^2 n(z)^3).
- (a) Every root z_1 in K_(v-1) of P with n(z_1) != 0 is the z of the point Z_1 = z_1 + t_1 Y_beta of K_v, where
  t_1 = B q(z_1) / (Q n(z_1)).
  - Z_1 lies over the same image, so it has the same a and b and the same members.
  - It has w(Z_1) = w(Z_0).
- (b) If sigma, delta and z_1 are integral, then Z_1 is in O_v. So it is a point of A_v with the members of Z_0.

Proof.
- (a) Put n_1 = n(z_1) and q_1 = q(z_1). P(z_1) = 0 gives B^3 q_1^2 = Q^2 n_1^3.
  - Then t_1^2 = B^2 q_1^2/(Q^2 n_1^2) = n_1/B, and t_1^3 = q_1/Q.
  - So the point has n = n_1, q = q_1, sigma = 1 + 3(z_1^2 - n_1) = sigma, and delta = z_1^3 + 3z_1 - 3n_1 z_1 + q_1 =
    delta, by the definition of q(z).
- (b) u_1 = t_1^3 betabar^3 zeta_(3^v) is a root of X^2 - q_1 X + n_1^3, which has coefficients in O_(v-1). So u_1 is
  integral, hence (t_1 betabar)^3 = u_1 zeta^-1 is integral, and so is t_1 betabar. So g_1 = t_1 beta is in
  Z[zeta_(3^v)], and Z_1 is in O_v by KCI.
  - kappa = (sigma - 1)/3 is integral because sigma = 1 mod 3 (LHN).

So idea 39-i(i) at one point is the question: does the plane through the point hold a second point of A_v over the
same image?

**Level 1.**
- At level 1, A_1 lies on sigma = 1 (CE1). The plane through d (N, eps beta^2) has B = N^2 and Q = 2N^3 - A, so
  kappa = 0 is the line pair z = +-N t.
  - On z = N t, the fibre over delta is A d^3 - 3N d + delta = 0 (d = t). This is the ruling (beta, eps).
  - On z = -N t, it is A' d^3 - 3N d + delta = 0 with A' = 4N^3 - A (d = -t, g = -d eps beta^2). This is the ruling
    (beta, -eps), the mirror ruling of CEF.
- So at level 1, P(z) is the product of the ruling's cubic and the mirror ruling's cubic (z = Nd). The degree 6 is
  3 + 3.
- Check on (17, 19), delta = 18:
  - Through z_0 = -21, 7, 14 (N = 7, A = 3), the ruling's roots are d = -3, 1, 2. The mirror ruling
    1369 d^3 - 21 d + 18 has no rational root.
  - session165a.py section 4 checks this: through each of -21, 7 and 14,
    P = (z - 14)(z - 7)(z + 21)(1369 z^3 - 1029 z + 6174), and the last factor is 343 times the mirror cubic at z = 7d.
  - Through -3 and through -2, P = (z + 2)(z + 3)(z^2 - 3z + 6)(z^2 - 2z + 3), with
    d^3 - 3d + 18 = (d + 3)(d^2 - 3d + 6) and 3d^3 - 3d + 18 = 3(d + 2)(d^2 - 2d + 3).
  - Through z_0 = -3 (N = 1, A = 1), the mirror ruling is 3d^3 - 3d + 18, with root d = -2, so z = -2.
  - Through z_0 = -2 (N = 1, A = 3), the mirror is d^3 - 3d + 18, with root d = -3, so z = -3.
  - This is the manager's record: {-21, 7, 14} and {-3, -2}.

## 4. Pre-registration (written before any computation of this session)

K50-K109 decide none of the statements below. They are statements in K_2 and O_2, and the kernel has no level-2 field
arithmetic.

**4.1 Idea 39-i(i) on the six test pairs.**

Hypothesis.
- The six test pairs are (431, 433), (809, 811), (1619, 1621), (1997, 1999), (2267, 2269) and (2591, 2593).
- For each point (image (sigma, delta), z_0) on file of a test pair, with g_0, n_0 = n(z_0) and q_0 = q(z_0):

  P(z) = n_0^3 q(z)^2 - q_0^2 n(z)^3, a polynomial of degree 6 over K_1.

Statement 39-i(i): P has no root in O_1 other than z_0.

Breaking instance.
- A point on file and z_1 in O_1, z_1 != z_0, with P(z_1) = 0.
- By PRL, such a z_1 is a second point of A_2 over the same image on the same plane of w: the plane holds two integral
  points of one fibre, as the level-1 ruling (7, 3) holds three.

What is printed, per pair:
- the points tested;
- the points with a second root in O_1;
- every such root in full, with whether it is a point of E (3m^2 = F(z) with m in K_1), whether it lifts (by PRL), and
  its members;
- the multiplicity of z_0 and the roots in K_1 \ O_1, if any (rational lifts by PRL(a)).

The reading pairs are reproduced in the same run (the manager's record: no second root in O_1 at 518 points).

Child if it breaks: the second point as a chord partner. Is it a CHL third point of z_0 and a point on file, or a new
mechanism?

**4.2 The unit plane (item 6). The section, before the enumeration.**

- The unit plane is P_1 (beta = 1, B = 1, Q = theta_1 = zeta_9 + zeta_9^-1), with Y_1 = theta_2 and Z = z + t theta_2.
- Put x = z - t and y = z + t. Then kappa = x y and sigma = 1 + 3xy.
- The level sets of sigma in the plane are the hyperbolas H_kappa: x y = kappa. The line pair x y = 0 is H_0, the
  cone slice.
- On each H_kappa, A_2 is the one condition N_1(sigma)(1 + e_2(delta/sigma)) = 1 on delta (A2E).

**UHY (pre-registered).**
- Hypothesis: kappa in O_1 with kappa != 0, so off the cone.
- Statement: the hyperbola H_kappa of the unit plane carries at most one twin point of A_2 up to the mirror
  (z, t) -> (-z, -t).
  - A twin point is a point of A_2 whose members are -+p, +-(p + 2) with p and p + 2 prime.
  - The mirror keeps sigma and the plane.
- Equivalently: two twin points of the unit plane with the same sigma != 1 are mirrors of each other.
- Breaking instance: two twin points (z, t) and (z', t') of the unit plane with the same sigma != 1 and
  (z', t') != +-(z, t).
- Test:
  - on the points on file in the nine planes g = t zeta_9^k (B = 1 in each, t in K_1, sigma = 1 + 3(z^2 - t^2)),
    plane by plane;
  - on the one enumeration, written down now: z and t in O_1 with every coordinate in the basis 1, c_1, c_2 in
    [-5, 5]. That is 11^6 = 1771561 pairs (z, t), one box, no other.
  - Every twin point found is printed in full: z, t, Z, sigma, delta and the members.
- Mechanism behind the prediction:
  - On H_kappa the integral points are (x, kappa/x), with x running over the divisors of kappa times the units of O_1
    (rank 2), and x = y mod 2.
  - delta moves along H_kappa, and A_2 asks it to lie on one quadric.
  - The prediction is that a hyperbola off the cone is not a producer: it meets A_2 at isolated points. The line pair
    H_0 is different: it carries the towers (LTW, LTT) and the lift sets L and L_T of S155.
- Child if it breaks: the two points on one hyperbola, and the map along H_kappa that carries one to the other (a unit
  of O_1 acting by (x, y) -> (x e, y/e), or a different divisor). That map would be the first producer candidate off
  the cone.
- K50-K109 do not decide it.

## 5. Idea 39-i(i): results (session165b.py; reading pairs in session165a.py section 5)

| pair | points tested | points with a second root in O_1 | points with a root in K_1 outside O_1 | z_0 a simple root |
|---|---|---|---|---|
| (431, 433) | 108 | 0 | 0 | 108 of 108 |
| (809, 811) | 46 | 0 | 0 | 46 of 46 |
| (1619, 1621) | 36 | 0 | 0 | 36 of 36 |
| (1997, 1999) | 18 | 0 | 0 | 18 of 18 |
| (2267, 2269) | 28 | 0 | 0 | 28 of 28 |
| (2591, 2593) | 12 | 0 | 0 | 12 of 12 |
| (107, 109), reading | 378 | 0 | 0 | 378 of 378 |
| (269, 271), reading | 140 | 0 | 0 | 140 of 140 |

**Method.**
- The roots in K_1 were found from the norm polynomial: the product of the three conjugates of P, of degree 18 over Q,
  factored with FLINT.
- Every factor of degree 1 or 3 with three real roots was tested: its K_1-roots were recovered and checked exactly
  in P.
- This finds every root in K_1, not only those in O_1.

**Scorecard.**
- 39-i(i) holds on all six test pairs. It is MEASURED: 248 test points and 518 reading points, 0 exceptions.
- The stronger form also holds on all 766: no second root in K_1 at all. The other five points of the plane's fibre
  are never K_1-rational.
- So the six-point fibre of the plane over an image holds exactly one point of K_2 (up to the relative conjugates):
  the point on file.

**Counterpoint.** At level 1 the statement is false: the ruling (7, 3) over delta = 18 holds three integral points,
and the mirror rulings hold more.

**Adjudication.**
- The level-1 points come from B being a square. Then the conic z^2 = B t^2 splits into two lines, and P splits into
  two cubics with rational coefficients. Each cubic can have rational roots besides z_0 (sum of the roots 0).
- At level 2 the conic z^2 - B t^2 = kappa is irreducible (kappa != 0 on every point on file but the cone points). P
  has no forced factor beyond (z - z_0), and none was found.
- 39-i(i) stands as a level-2 statement, MEASURED. Its mechanism (no factorization of P off the cone) is OPEN.

## 6. The classes on file (item 5; session165a.py sections 1 and 6)

**What a class is.**
- The class of a row is its plane: by PLN, rows with the same w are the rows with g in one line K_1^x beta, up to
  omega.
- The 165 values of w are 165 planes, and the 63 classes are their orbits under the Galois group.
- beta is the primitive generator of K_1 g intersected with Z[zeta_9]. It was computed by removing every prime of O_1
  that divides g (O_1 has class number 1), then shortened by units of O_1, by omega and by sign.

| class | points (up to Galois, mirror) | pairs | beta (power basis of zeta = zeta_9) | B = beta betabar (basis 1, c_1, c_2) | N_1(B) |
|---|---|---|---|---|---|
| 1 | 9 | both | z^2 + z^5 | (1, 0, 0) | 1 |
| 2 | 5 | (107, 109) | 1 + z + z^4 | (2, 0, -1) | 3 |
| 3 | 4 | both | 1 + z - z^2 + z^3 | (3, -1, 0) | 19 |
| 4 | 4 | (107, 109) | 1 + z + 2z^2 + z^5 | (5, 1, 0) | 109 |
| 5 | 3 | both | 1 - z^2 + z^3 - z^4 - z^5 | (3, 1, 1) | 19 |
| 6 | 3 | both | 2z - z^2 + z^4 - z^5 | (4, -1, 1) | 37 |
| 7 | 3 | both | 1 + z^3 - 2z^5 | (5, 2, 0) | 57 |
| 8 | 3 | (107, 109) | 2z + z^2 + z^5 | (5, 0, -2) | 73 |
| 9 | 2 | (107, 109) | 1 + z^4 - z^5 | (3, -1, 0) | 19 |
| 10 | 2 | (107, 109) | 1 + z + z^2 + z^5 | (3, 0, -1) | 19 |
| 11 | 2 | both | 2z + z^2 + z^4 | (4, 2, 1) | 37 |
| 12 | 2 | both | 1 + 2z^2 + z^3 + 2z^5 | (5, 0, 2) | 57 |
| 13 | 2 | (107, 109) | 1 - z - z^2 + z^5 | (5, 0, -1) | 111 |
| 14 | 2 | both | 2 - z^2 + z^4 - z^5 | (6, -1, -3) | 127 |
| 15 | 2 | (107, 109) | 2 + 2z + 2z^3 + z^4 | (7, 4, 2) | 163 |
| 16 | 2 | (107, 109) | 2 + 2z + z^3 + z^4 + z^5 | (7, 0, -3) | 181 |
| 17 | 2 | both | 2 - 2z^2 + 2z^3 - z^4 - z^5 | (8, -1, 0) | 489 |

- Class 1 is the unit class. beta = z^2 + z^5 = zeta_9^2 (1 + zeta_9^3) = -zeta_9^2 omega^2 is a root of unity, so
  the class is the nine planes g = t zeta_9^k, with w a primitive 9th root of unity.
- Every other class has N_1(B) = N(beta) a norm from Q(zeta_9): 3, a prime p = 1 mod 9 (19, 37, 73, 109, 127, 163,
  181), or 3 times one (57 = 3 * 19, 111 = 3 * 37, 489 = 3 * 163).
- Each point is printed in plane coordinates (z, t, j) in session165a_out.txt section 6, with sigma, delta, N_1(sigma)
  and the members.

**What would force one class to hold two pairs.**
- The pair is a function of the image (LCD). A class is a plane, and the plane meets many images: the map to the images
  has degree 6, and the plane is two-dimensional over K_1.
- The laws on the record that relate points of A_2 to one another are of two kinds.
  - PRL and CHL keep the image, hence the pair.
  - The producer lines LTW and LTT change the image along a line. They lie on the cone slice z^2 = B t^2 of a plane,
    which has K_1-points only when B is a square.
- The candidate law:

  **TPB.** A class holds points of two pairs only if its plane carries a cone line (B a square in K_1).

  **FALSE AS STATED.** Class 14 (beta = 2 - zeta^2 + zeta^4 - zeta^5, B = (6, -1, -3), N_1(B) = 127, so B is not a
  square) holds both reading pairs:
  - (107, 109) at z = (1, -1, -3), t = -1: sigma = (28, -12, -33), delta = (44, -16, -48), members -107, 109;
  - (269, 271) at z = (2, -2, -1), t = -1: sigma = (13, -12, 6), delta = (17, -10, 3), members 271, -269.

  The two points have the same g = -beta omega^j and differ only in z, by s = (1, -1, 2). Classes 3, 5, 6, 7, 11,
  12 and 17 also hold both pairs with B not a square.

**Counterpoint.** Two points of one plane need no map between them. A plane is six-dimensional over Z, and A_2 is one
equation in it, so a plane can meet A_2 at points of any pairs, with no law joining them.

**Adjudication.**
- TPB is FALSE AS STATED, and no law replaces it. Nothing on the record forces or forbids two pairs in one class.
- What is missing is a map inside a plane that carries a point of A_2 to a point of A_2 over another image, off the
  cone.
- Class 14 points at one candidate: the horizontal line of the plane (g fixed, z moving). It holds points of both pairs
  there. That is idea 40-i (section 8).
- No statement about the six test pairs follows, so none was pre-registered and the test pairs were read only for
  39-i(i).

## 7. The unit plane (item 6; session165c.py)

**The equation.**
- The unit plane is P_1: Z = z + t theta_2 with z and t in O_1, B = 1 and Q = theta_1. In KCI coordinates,
  Z = (z_0, t_0, t_1, z_1, t_1, t_2, z_2, t_2, 0).
- A_2 on it is the one equation in (z, t) in O_1^2 (six integer unknowns, degree 9):

  N_1(Phi(1 - z, t)) + N_1(Phi(1 + z, -t)) = 2,  Phi(X, T) = X^3 - 3 X T^2 - theta_1 T^3.

- Equivalently, by A2E: N_1(sigma) + Tr_1(sigma delta^#) = 1 (delta^# is the product of the two other conjugates).
  - sigma = 1 + 3xy.
  - 8 delta = 6xy(x + y) - 2x^3 - 2y^3 + 12(x + y) + theta_1 (y - x)^3.
  - x = z - t, y = z + t.
  - Checked at z = (2, -1, -3), t = (3, -1, -2): delta = (-135, 54, 150).
- The equation reproduces sigma, delta and the members on all 16 unit-plane rows on file.

**The section.**
- Cone slice. kappa = xy, so the cone meets the plane in the line pair H_0: x = 0 and y = 0.
  - On x = 0 (z = t): delta = 3t - (2 - theta_1) t^3, the S-type lift set L of S155. It carries the S-tower: members
    S(S(m)) -+ 1 (LTW). The box finds the tower point z = t = (3, 3, 0), members -1119527, 1119529, with
    S(S(3)) = S(72) = 1119528.
  - It also carries the units of L. The box finds z = t = (1, -1, 0) = -(theta_1 - 1), the column-18 point of S154 and
    S155 (LIFT18), with members -107, 109.
  - On y = 0 (z = -t): delta = (2 + theta_1) t^3 - 3t, the T-type lift set L_T of S155. It carries the T-tower Z t,
    t = -1/c_4, with members T(T(m)) -+ 1 (LTT).
- The columns. X / theta_2 lies in plane k = 1 on z = -t with t = X / theta_1 = X(1, 0, -1).
  - Its nine Galois conjugates lie one in each plane, each on its own line z = -t (session165c.py section 2).
  - The conjugate in the unit plane is zeta_27 -> zeta_27^13, with z = -t and t = (1, -1, 0) = 1 - c_1 = 1/c_4. That
    is the T-tower of the unit plane.
  - So the columns and the T-tower are one family, seen in different planes.
- Off the cone: the hyperbolas H_kappa: xy = kappa.
  - sigma is constant on each one.
  - Its integral points are (x, kappa/x), with x a divisor of kappa times a unit of O_1, and x = y mod 2.
  - A_2 asks delta to satisfy one quadric condition along it.
  - H_kappa is what replaces the line pair: the line pair is its degenerate member.

**UHY results.**
- On file, plane by plane:

  | k | points (distinct Z) | sigma != 1 | sigma with two or more points | not a mirror pair |
  |---|---|---|---|---|
  | 0, 1, 3, 4, 6, 7 | 16 each | 7 each | 7 each | 0 |
  | 2, 5, 8 | 18 each | 8 each | 8 each | 0 |

  Every sigma != 1 on file carries exactly one point and its mirror.
- The enumeration (z, t in [-5, 5]^6, 1771561 pairs, exact; the bound written in section 4.2 before the run):
  - 93 points of A_2, of which 26 are twin points. Every one is printed below and gated by session163a.
  - The other 67 have a member of absolute value 1 or 3 (45 of them), or a composite member.

| z | t | x | y | on the cone | sigma | delta | members |
|---|---|---|---|---|---|---|---|
| +-(-3, 2, -1) | +-(4, -3, -1) | +-(-7, 5, 0) | +-(1, -1, -2) | no | (-20, 6, 27) | +-(35, -19, -21) | -107, 109 (mirror swaps) |
| +-(-1, 3, 0) | +-(4, 0, 2) | +-(-5, 3, -2) | +-(3, 3, 2) | no | (-14, -6, -9) | +-(-1, -13, -3) | 109, -107 |
| +-(-1, 1, 0) | +-(-1, 1, 0) | 0 | +-(-2, 2, 0) | x = 0 | (1, 0, 0) | +-(28, -20, 12) | 109, -107 |
| +-(0, -1, 1) | +-(-1, 0, -1) | +-(1, -1, 2) | +-(-1, -1, 0) | no | (10, -6, -3) | +-(0, -3, 6) | 109, -107 |
| +-(-2, 1, 3) | +-(-3, 1, 2) | +-(1, 0, 1) | +-(-5, 2, 5) | no | (10, -3, -15) | +-(135, -54, -150) | 109, -107 |
| +-(-2, -2, -1) | +-(0, 1, 1) | +-(-2, -3, -2) | +-(-2, -1, 0) | no | (25, 30, 21) | +-(-35, -41, -27) | -107, 109 |
| +-(-1, 3, 4) | +-(3, 2, 0) | +-(-4, 1, 4) | +-(2, 5, 4) | no | (31, -30, -57) | +-(-62, -11, 27) | 109, -107 |
| +-(-4, 2, 1) | +-(2, -1, 1) | +-(-6, 3, 0) | +-(-2, 1, 2) | no | (37, -18, -27) | +-(-55, 23, 57) | 109, -107 |
| +-(-4, -3, -1) | +-(-2, -3, -2) | +-(-2, 0, 1) | +-(-6, -6, -3) | no | (37, 27, 9) | +-(18, 39, 36) | -107, 109 |
| +-(0, 0, -1) | +-(1, -1, 1) | +-(-1, 1, -2) | +-(1, -1, 0) | no | (-14, 12, -9) | +-(-26, 19, -12) | 271, -269 |
| +-(-3, 1, 2) | +-(-1, 1, 1) | +-(-2, 0, 1) | +-(-4, 2, 3) | no | (37, -15, -39) | +-(-54, 21, 63) | 271, -269 |
| +-(-3, 1, 1) | +-(2, -2, 0) | +-(-5, 3, 1) | +-(-1, -1, 1) | no | (-2, 9, -30) | +-(-53, 28, 21) | 5023, -5021 |
| +-(-3, -3, 0) | +-(-3, -3, 0) | 0 | +-(-6, -6, 0) | x = 0 | (1, 0, 0) | +-(72, 72, 0) | 1119529, -1119527 |

  - Each line is a point and its mirror. The members are those of the first sign; the mirror swaps them.
  - The full rows, with Z in the basis 1, c_1, ..., c_8, are in session165c_out.txt section 4.
  - New points of A_2 here:
    - (107, 109) on the hyperbolas sigma = (-20, 6, 27), (-14, -6, -9) and (31, -30, -57);
    - the pair (5021, 5023) on sigma = (-2, 9, -30);
    - the tower point of (1119527, 1119529).
- Scorecard: on the 11 hyperbolas off the cone that carry twin points, every one carries exactly one point and its
  mirror. UHY holds: MEASURED, 9 planes on file plus the box, 0 exceptions.

**Counterpoint.** UHY is a statement about a box. A hyperbola has infinitely many integral points (the unit group of O_1
acts on it), and the box sees only those with small coordinates.

**Adjudication.**
- UHY stands as MEASURED.
- What it says about the structure is that off the cone the level sets of sigma meet the twin set at isolated points.
- On the cone, the line pair carries the towers and the lift sets L and L_T at every scale.
- The successor of the line pair off the cone is a pencil of hyperbolas, and on the evidence it is not a producer. Its
  proof (why the quadric condition and the unit orbit meet only once) is OPEN.

## 8. Laws, chain, constraints, filter, mechanism, shadow, next test

**Laws.** K50-K109 decide none of them.

| name | statement | status |
|---|---|---|
| PLN | w(g_1) = w(g_2) iff g_1 = t g_2 omega^j, t in K_(v-1). The level set of w is the plane P_beta. On it a = Phi(1 - z, t), b = Phi(1 + z, -t) and kappa = z^2 - B t^2. The plane maps to the images with degree 6, and its fibre is the fibre of w on E. At level 1 the section is the ruling with its mirror ruling (A' = 4N^3 - A). | PROVED, every v (section 3); 1334 rows, 0 failures |
| PRL | a root z_1 in K_(v-1) of n_0^3 q^2 - q_0^2 n^3 with n(z_1) != 0, Q != 0 is a point of K_v on the plane over the same image (t_1 = B q_1/(Q n_1)); in O_v when z_1 is integral | PROVED, every v (section 3) |
| 39-i(i) | through every point on file, P has no root in O_1, nor in K_1, besides z_0, and z_0 is simple | MEASURED: 248 test points (pre-registered) + 518 reading points, 0 exceptions; FALSE at level 1 (the ruling (7, 3)) |
| UHY | on the unit plane, a hyperbola xy = kappa != 0 carries at most one twin point up to the mirror | MEASURED: the nine planes on file and [-5, 5]^6, 0 exceptions (pre-registered) |
| TPB | a class holds two pairs only if B is a square | FALSE AS STATED: class 14, N_1(B) = 127 |

**For the chain.** Nothing new reaches windowFree or the converging statement.
- PLN says where a cross-image family must live: inside a plane P_beta. PRL and 39-i(i) say that inside one image the
  plane holds one point.
- The cross-image producers on record are lines on the cone slice of a plane with B a square: the towers and the
  columns.
- Off the cone, the hyperbolas of the unit plane carry isolated points (UHY).

**Constraints respected.**
- SNF, SNF', RCW, MAP, LXP, UCN-3, LPP, CPR, CW2, FG1.
- CHL: chords keep the image. PN6.
- LCD: the image keeps the pair. LCU_S and LCU (S155): the cone slices are L and L_T.
- The split: the 584 test rows were read only for 39-i(i), after its pre-registration.

**Filter (section 12).** PLN and PRL are polynomial identities in K_v (Sh4). 39-i(i) and UHY are uniqueness statements
inside one image or one sigma. None names an input outside Sh1 to Sh6 in the step that produces the pair, so none
passes as a producer. They stand as structure.

**Mechanism.** One function, w = u/ubar, read in both directions.
- Across the images, its level sets are planes of K_v over K_(v-1), with the members given by one binary cubic form
  Phi.
- Inside an image, its fibre is six points. When B is a square these split 3 + 3 into two lines (level 1, the rulings),
  and otherwise they do not split (level 2, 39-i(i)).
- The cone slice is the only place in a plane where the level sets of sigma are lines through the origin. Lines through
  the origin are where the producers live: at level 1 every ruling, at level 2 the towers.

**The shadow** (written in unstick_S.md section 40). A curve inside a plane P_beta, off the cone, along which A_2 holds
identically: the level-2 analog of a ruling, for B not a square. Class 14's two points with one g are its first trace.
They lie on the horizontal line {z + Y_g}, and they belong to two different pairs.

**Next test: idea 40-i.** The horizontal line of class 14.
- Through the two points with the same g = -beta (beta = 2 - zeta^2 + zeta^4 - zeta^5), z = (1, -1, -3) and
  z = (2, -2, -1), take the rational line z(lambda) = (1, -1, -3) + lambda (1, -1, 2), with g fixed.
- Pre-register: N_1(a(lambda)) + N_1(b(lambda)) - 2 is not the zero polynomial in lambda (no producer line).
- Breaking instance: it vanishes identically. Then the line is a producer line off the cone, with members varying in
  lambda.
- Then the same question on file for every pair of rows that share g up to omega. K50-K109 do not decide it.

## 9. Record (S166)

**The manager's check of this session** (from the S166 brief):
- Session 165 is committed and pushed (e4cbc81). There was no kernel file, so there was no build and no axiom audit.
- The fibre test, reproduced by an independent script (exact arithmetic with fractions, a different method):
  - all eight pairs: 766 points (reading pairs 378 and 140; test pairs 108, 46, 36, 18, 28, 12);
  - no second root in O_1, and none in K_1 outside O_1;
  - z_0 simple at every point.
- The classes:
  - 63 classes, of which 17 hold more than one point and 9 hold both reading pairs;
  - the manager's class invariant (the squarefree part of N_1(n)) agrees with the table of section 6 on all 17;
  - the class with N_1(n) = 127 holds (107, 109) and (269, 271) at the same g up to omega, on six rows, so TPB is
    FALSE AS STATED as written.
- The nine planes on file:
  - rows 16, 16, 18, 16, 16, 18, 16, 16, 18 for k = 0..8;
  - every sigma != 1 on them holds exactly a point and its mirror.
- The box [-5, 5]^6, enumerated by the manager (all 1771561 pairs (z, t)):
  - 93 points of A_2;
  - 26 twin points, 4 of them on the cone;
  - 11 hyperbolas off the cone carry twin points, each with exactly a point and its mirror;
  - 67 non-twin points, 45 of them with a member of absolute value 1 or 3;
  - the 13 twin rows match section 7, including (5021, 5023) and (1119527, 1119529).
- The manager read the proofs of PLN and PRL. They read the degree-6 argument but did not check it further.
- Not checked by the manager:
  - the beta of each class;
  - the text changes in STATE.md, TREE.md and line_S_construction.md.
- The manager read unstick_S.md section 40.

**Idea 40-i, answered on the reading pairs by the manager's check** (recorded here, not rerun):
- The reading rows carry 506 values of g up to omega.
- 12 pairs of rows have one g and two z; 6 of the 12 join the two reading pairs.
- On each of the 12 lines (g fixed), D(lambda) = N_1(a) + N_1(b) - 2 is nonzero at lambda = 2, -1, 3 and 1/2.
  - So D is not the zero polynomial on any of them, and none is a producer line.
- On the class-14 line from z = (2, -2, -1) with step (-1, 1, -2), D = 144828, -601128, -12291480 and -4185/16 at
  lambda = 2, -1, 3 and 1/2.
- So 40-i(i) and 40-i(ii) hold as pre-registered: MEASURED, 12 lines, 0 exceptions.
- The six test pairs were not read for it.
