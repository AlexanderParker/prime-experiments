# Session 153, line S: conics inside A_2 through the window points

Child of S152 (`session152.md`; `unstick_S.md` section 25, idea 25-i). Date: 2026-12-14.

Record point: `session152.md` section 11 now records that the manager checked the 7-line, its level rule and LMAP
independently (m = 1..300, 0 exceptions; 10 random X, 0 failures), and what the manager did not check.

Notation as in S151-S152: K_v = Q(theta_v), n = 3^v, Z = X / theta_v, D(Z) = N(1 - Z) + N(1 + Z) = 2 + 2E(Z),
E = e_2 + e_4 + ... + e_(n-1), A_v: D = 2 (D = -2 does not occur). Basis of Z: 1, c_1, ..., c_(n-1). A line through 0
inside A_v has a direction U with e_2(U) = e_4(U) = ... = e_(n-1)(U) = 0 ("pure" direction: the characteristic
polynomial of U is t^n plus an even polynomial in t); the towers 1/theta_v
(T^v) and W_v (S^v) are pure.

A conic through Z_0 inside A_v: Z(m) = Z_0 + mV + m^2 U (monomial form) or Z_0 + mV + binom(m, 2) U (binomial form,
integral values for integral V, U), V and U independent over Q, with D(Z(m)) = 2 for every m. Over Q the two forms are
the same family (V' = V - U/2, U' = U/2). The members on a conic are c(m) -+ 1 with c(m) = N(1 - Z(m)) - 1, a polynomial
of degree 2n in m; N(1 + Z(m)) = 1 - c(m).

## 1. The conics in their own coordinate (written before computing)

**1.1 The conic criterion (CQR, the conic form of LCR).** Let U be invertible and put p = V/U,
q_+ = (1 + Z_0)/U, q_- = -(1 - Z_0)/U, so q_+ - q_- = 2/U. Then
- 1 + Z(m) = U (m^2 + p m + q_+) and 1 - Z(m) = -U (m^2 + p m + q_-);
- N(1 + Z(m)) = N(U) F_(q_+)(m) and N(1 - Z(m)) = -N(U) F_(q_-)(m) (n odd), with
  F_q(m) = prod_sigma (m^2 + sigma(p) m + sigma(q)), monic of degree 2n in m;
- F_q is the characteristic polynomial over Q of a root rho of m^2 + p m + q (an element of a quadratic extension of
  K_v), so the two members are N(U) chi_(rho_+)(m) and -N(U) chi_(rho_-)(m).
So **Z_0 + mV + m^2 U lies in A_v iff the characteristic polynomials of rho_+ and rho_- (degree 2n) agree in every
coefficient except the constant**, where rho_+- are roots of m^2 + (V/U) m + q_+- and q_+ - q_- = 2/U. This is LCR one
degree up: a line is a pair r, s = r - 2/V in K_v, a conic is a pair rho_+, rho_- in quadratic extensions of K_v with
the same linear coefficient p = V/U and constant terms 2/U apart.

**1.2 The two ends of the 2n - 2 conditions.** D(Z(m)) - 2 = 2E(Z(m)) has degree 2(n - 1) in m (E has degree n - 1).
- Bottom: with h = grad E(Z_0) (an integral vector), the m^1 condition is h.V = 0; the m^2 condition is
  h.U + E_2(V) = 0 (E_2 the second Taylor term at Z_0), linear in U once V is fixed; the m^3 condition
  2E_2(V, U) + E_3(V) = 0 is linear in U as well.
- Top (CAX): the coefficient of m^(2n-2) is 2e_(n-1)(U) = 2 N(U) Tr(1/U). So **the axis U of every conic inside A_v
  satisfies Tr(1/U) = 0** (U invertible). In CQR terms: the m^(2n-2) coefficient of F_(q_+) - F_(q_-) is
  Tr(q_+ - q_-) = Tr(2/U). For lines, LCR's top coefficient is the same: Tr(1/V) = 0. PROVED (written), every v.
- Count at v = 2: 16 conditions (m^1..m^16) on (V, U) in Q^18; the scaling m -> lambda m leaves a curve of conics through
  each point over C; none is forced rational.

**1.3 Level 1 (CE1, PROVED, written).** From S151's Gram matrix, in the c-basis Z = z_0 + z_1 c_1 + z_2 c_2:

  e_2(Z) = 3 (z_0^2 - z_1^2 + z_1 z_2 - z_2^2),

so **A_1 is the cone z_0^2 = N_(Q(omega))(z_1 + z_2 omega)**, omega = e^(2 pi i / 3): the scalar part of Z squared equals
the Eisenstein norm of its trace-free part. The identification is the Galois action: sigma(c_1) = c_2,
sigma(c_2) = -c_1 - c_2, so sigma acts on the trace-free part z_1 c_1 + z_2 c_2 as multiplication by omega on
z_1 + z_2 omega. A primitive Eisenstein integer alpha with square norm is a unit times a square (Z[omega] is a UFD;
primitive excludes p and its conjugate together and an odd power of 1 - omega), so every point of A_1 is

  Z = d (N(beta), eps beta^2),  d in Z, eps in {+-1, +-omega, +-omega^2}, beta in Z[omega].

Rulings are the beta (lines through 0, LA1). The towers: T is (1, -omega^k), S is (1, omega^k) (beta = 1): **T and S
are the two signs of the trace-free part**, Z_0 + Z' and Z_0 - Z'. The 7-line (7, -5, 3) is beta = 3 + omega (N = 7),
eps = omega. On a ruling W the members are c(m) = -(3 w_0 m + N(W) m^3) (S152).

**1.4 Conics at level 1 (CP1, PROVED, written).** A conic in the cone avoids 0 (a plane through 0 meets the cone in two
rulings), so its plane meets the cone in exactly that conic, and the projection from 0 identifies it with the conic of
rulings, parametrized by beta. Hence **every conic inside A_1 is Z(m) = d (N(beta_0 + m beta_1), eps (beta_0 + m beta_1)^2)**
with d in Q, beta_0, beta_1 in Q(omega), beta_1 not a rational multiple of beta_0, and conversely every such curve is a
conic inside A_1. Equivalently: with alpha(m) = alpha_0 + m alpha_1 + m^2 alpha_2 the trace-free part, Z(m) lies in A_1
iff alpha_1^2 = 4 alpha_0 alpha_2 in Q(omega) (alpha(m) is eps d times a square) and z_0(m) = +-d N(beta(m)).
- Through every point d phi(beta_0) of A_1 there is an integral conic for every beta_1 in Z[omega] off the line Q beta_0;
  its axis U = d phi(beta_1) is a ruling. Members: c(m) = -(3 z_0(m) + N(Z(m))), degree 6 in m.
- So conics are free at level 1, as lines are.

**1.5 The level-free conic rule (CPR) and the axis rule (CAR).**
- CPR: for every v, every Z_0 in A_v and every pure direction U (a line through 0 inside A_v) with Z_0 not on QU, there
  are rational k != 0 and V with Z_0 + mV + m^2 kU in A_v for every m. At v = 1 it holds: d phi(beta_0 + t beta_1) with
  phi(beta_1) parallel to U. It is stated without the level, as T and S are for lines, and through a window point it
  gives a conic through that point.
- CAR: the axis U of every conic inside A_v is pure. At v = 1 it holds (every U with e_2(U) = 0 is a ruling). At v = 2
  the top condition only gives e_8(U) = 0.
- Count for CPR at v = 2: unknowns V (9) and k (1), less the scaling (V, k) -> (lambda V, lambda^2 k): 9; conditions
  m^1..m^15 (m^16 holds since e_8(U) = 0): 15. At v = 1: 3 unknowns, 3 conditions. So CPR is exact at v = 1 and
  overdetermined at v = 2.

**1.6 Exact test of CPR at v = 2 by reduction mod p.** Rational (V, k) can be scaled to integral (lambda = the lcm of
the denominators). Take an integral solution and divide (V, k) by (p, p^2) while p | V and p^2 | k. Three cases remain:
(a) V != 0 mod p: (V mod p, k mod p) solves the 15 coefficient conditions mod p with V != 0; (b) V = 0, k != 0 mod p:
(0, k mod p) solves them; (c) V = pV', k = pk', p not dividing k': E(Z_0 + pW) = p h.W + p^2(...) with integral Taylor
coefficients, so h.(mV' + m^2 k'U) = 0 mod p as a polynomial in m, so p | h.U. Hence **if p does not divide h.U and the
conditions mod p have no solution (V, k) != (0, 0), CPR fails at (Z_0, U) over Q**. The conditions mod p are read from
the exact integer polynomial E(Z_0 + mV + m^2 kU) in m for the lifts V, k in [0, p) (17 values m = -8..8, exact
interpolation; the coefficients are integer polynomials in V and k, so the lift does not matter).

## 2. Pre-registration

| id | statement (exact hypothesis) | decided by K50-K109? | breaking instance |
|---|---|---|---|
| CQR | Z_0 + mV + m^2 U (U invertible) lies in A_v iff chi(rho_+) and chi(rho_-) agree except the constant | no (written identity) | an exact conic violating it |
| CAX | the axis U of every conic inside A_v has Tr(1/U) = 0 | no (written) | a conic found with Tr(1/U) != 0 |
| CE1 | A_1 = {z_0^2 = z_1^2 - z_1 z_2 + z_2^2}; points d(N(beta), eps beta^2) | no (written) | a point of A_1 off the form; T, S, 7-line not of it |
| CP1 | every conic inside A_1 is d phi_eps(beta_0 + m beta_1); through every point of A_1 one for every beta_1 off Q beta_0 | no (written) | a conic of the level-1 search with alpha_1^2 != 4 alpha_0 alpha_2 |
| CPR | for every v, Z_0 in A_v, pure U, Z_0 not on QU: rational k != 0, V with Z_0 + mV + m^2 kU in A_v | no | at v = 2: a window point Z_0 and U in {1/theta_2, W'} with a mod-p certificate (1.6) |
| CAR | the axis U of every conic inside A_v is pure | no | a conic inside A_2 with e_2, e_4 or e_6 of U nonzero |
| CW2 | every level-2 window column has a point on a non-degenerate integral conic inside A_2 | no | at v = 2: a column with no conic in the search box below |

**Predictions** (structural; each can fail):
- CQR and CAX hold on every conic found, at both levels.
- CE1 holds: T, S, the 7-line and the 289-line are d phi_eps(beta) with beta = 1, 1, 3 + omega and a beta of norm 17.
- CP1 holds: every conic found by the level-1 pair search satisfies alpha_1^2 = 4 alpha_0 alpha_2 (monomial form).
- **CPR: holds at v = 1; FALSE AS STATED at v = 2**, with a mod-2 or mod-3 certificate at the first window point of every
  column, for both U = 1/theta_2 and U = W'. It can fail: a residue class (V, k) != (0, 0) surviving mod 2 and mod 3 at
  some (Z_0, U), or a parabola found.
- CAR: holds at v = 1; at v = 2 it is tested on whatever conics the searches find (gate points included).
- CW2: I predict **no non-degenerate integral conic through any searched window point** in the box below (FALSE AS STATED
  in the box for every column). It fails as a prediction if a conic is found through a point of some column.
- Gate: through the tower points 2W' and -W' the pair search returns the tower line in degenerate form (V, U parallel
  to W'); anything else it returns is listed.
- Child if CW2 fails (no conic): the shadow in the unstick form. Child if conics are found: their reading across
  columns and levels (section 4 of the brief).

**Search (v = 2, pair search).** Through a point Z_0, a binomial conic is fixed by its values at m = 1 and m = -1:
P_1 = Z_0 + V, P_-1 = Z_0 - V + U, so V = P_1 - Z_0 and U = P_1 + P_-1 - 2Z_0; then Z(2) = 3P_1 + P_-1 - 3Z_0 and
Z(-2) = P_1 + 3P_-1 - 3Z_0. The search lists every point of A_2 in the box Z_0 + [-R, R]^9 (floats, then exact), takes
every ordered pair (P_1, P_-1), keeps it when Z(+-2), Z(+-3) are in A_2 (floats), and verifies E(Z(m)) = 0 exactly at
m = -8..8 (degree 16). Pairs with V, U dependent are degenerate (lines) and are discarded after being listed as such.
R = 2 at up to 12 points per column (the smallest max |z_i|), R = 3 at one point per column. A failure means: no conic
whose values at m = +-1 lie in Z_0 + [-R, R]^9; conics with larger V, U are not excluded.

**Search (v = 1).** All window points of A_1 in [-30, 30]^3 and the 45 point (-35, 25, -15); the pair search with
R = 6 at the first point of each column (as the gate of CP1); the CP1 parabolas with beta_1 in {1, omega, 1 + omega,
1 - omega} at each column, with their members c(m), factored, and the twins for |m| <= 6.

**Scorecard:** section 4.

## 3. Results (`session153a.py` -> `_v1.txt`, `_cr1.txt`, `_gate1p.txt`, `_gate2.txt`, `_conics2.txt`, `_conics2_r3.txt`,
`_pr2.txt`, `_pr2b.txt`, `_pr2b_18.txt`)

### 3.1 Level 1: the cone (`session153a_v1.txt`, `_cr1.txt`)

- CE1 form: e_2(Z) = 3(z_0^2 - z_1^2 + z_1 z_2 - z_2^2) and the exact E agree at 20 random Z, 0 failures; sigma acts on
  the trace-free part as omega, 20 random Z, 0 failures.
- Every window point of A_1 in [-30, 30]^3 (68 points, twins and non-twins) and the 45 point is d phi_eps(beta),
  0 exceptions. The rulings: T = phi_(-1)(omega^2), S = phi_omega(omega^2) (beta a unit: T and S are the two sign
  classes of eps); the 7-line = phi_omega(-3 - omega); the 289-line = phi_(-1)(-3 - 2 omega). The 7-line and the 289-line
  have the two Eisenstein primes above 7 (-3 - 2 omega = omega^2 (2 - omega), and 2 - omega is the conjugate of 3 + omega).

**CR1 (found here, PROVED, written; checked 1440 cases, 0 failures).** Write beta^3 = a + b omega. On the ruling
d -> d phi_eps(beta):

  c(d) = A d^3 - 3 N(beta) d,  A = (a + b)^2 if eps is in -{1, omega, omega^2} (T-type),
                               A = 3(a - b)^2 if eps is in {1, omega, omega^2} (S-type),
  and (a + b)^2 + 3(a - b)^2 = 4 N(beta)^3.

Proof. On the cone z_0 = d N(beta) and N(Z) = z_0^3 + z_0 e_2(Z') + N(Z') with Z' the trace-free part, e_2(Z') =
-3 N(alpha) = -3 z_0^2; N(Z') = prod_k L(omega^k alpha) for a real-linear L, which is a fixed real multiple of
Re(kappa alpha^3) with alpha^3 = eps^3 beta^6 = +-beta^6; c = -(3 z_0 + N(Z)) on A_1; the constants are fixed by T and S
(A = 1, 3 at beta = 1). The four rulings read: T: A = 1 (beta^3 = 1); S: A = 3; 7-line: beta^3 = -19 - 18 omega,
A = 3(-1)^2 = 3; 289-line: beta^3 = 1 - 18 omega, A = (-17)^2 = 289. So **the cubic coefficient of every ruling is a
square or three times a square, the two read from beta^3, and the pair (T-type, S-type) of one beta sums to 4 N(beta)^3**
(1 + 3 = 4; 1369 + 3 = 4 * 343; 289 + 1083 = 4 * 343). This is S152's open item on the 7-line family, closed: the
level-1 window is exactly the set of values |A d^3 - 3 N(beta) d| / 6 over beta in Z[omega], d in Z and the two sign
classes. Prior art: the Eisenstein norm form and its cubes (the identity X^2 + 3Y^2 = 4N^3).

### 3.2 Level 1: the conics (`session153a_v1.txt`, `_gate1p.txt`)

- 20 conics d phi_eps(beta_0 + m beta_1) (one point per column 3, 12, 18, 30, 33, 45; beta_1 in {1, omega, 1 + omega,
  1 - omega} off Q beta_0): every one has E(Z(m)) = 0 identically, the CQR test true, e_2(U) = 0. Their members are
  c(m) = d^3 A(m) - 3d N(m), A(m) the square (or three times the square) of a cubic in m, from (beta_0 + m beta_1)^3
  (CR1 with beta moving on a line), e.g. at 18: c(m) = -12(16m^6 - 192m^5 + 864m^4 - 1760m^3 + 1487m^2 - 283m + 9).
- The conics link the window columns:

| column (point) | beta_1 | window twins at m != 0 |
|---|---|---|
| 3 (21, -9, -24) | 1 | 12 (m = 2, 3) |
| 12 (3, -3, -3) | 1 | 3 (m = -2), 12 (m = 1) |
| 12 (3, -3, -3) | omega | 12 (m = 1), 3 (m = 3) |
| 18 (-28, 20, -12) | 1 | 30 (m = 2, 3) |
| 30 (4, -4, -4) | 1 | **18, level 2 (m = -2)**, 30 (m = 1) |
| 30 (4, -4, -4) | omega | 30 (m = 1), **18, level 2 (m = 3)** |
| 33 (-6, -6, -6) | 1, omega | 33 (m = 1) |
| 45 (-35, 25, -15) | 1, 1 + omega | 555 in the band (m = 1, 4; m = 2) |

- CP1 gate (pair search, values at m = +-1 in Z_0 + [-6, 6]^3): 10, 4, 2 non-degenerate conics at the points of 12,
  30, 33 (0 at the points of 3, 18, 45, whose boxes hold 3 or 4 points of A_1); every one has alpha_1^2 =
  4 alpha_0 alpha_2 (0 exceptions). The level-2 pair-search code run at level 1 (`_gate1p.txt`) finds the same 10, 4, 2.

### 3.3 Level 2: the gate on the towers (`session153a_gate2.txt`)

- Exact E equals e_2 + e_4 + e_6 + e_8 at 6 random Z, 0 failures; T^2 and S^2 lie in A_2 identically.
- Through 2W', -W' and 3/theta_2 (box [-2, 2]^9; 279, 917, 186 points of A_2): 24 conics each, all degenerate, all
  along the tower line through the point (W' or 1/theta_2). No non-degenerate conic.
- The sign flip of the trace-free part (which exchanges T and S at level 1) leaves A_2 at level 2: the images of
  1/theta_2 and W' have e_4 = -1656, -936 and E = -9804, 4332.

### 3.4 Level 2: conics through the window points (`session153a_conics2.txt`, `_conics2_r3.txt`)

- R = 2, 96 points (12 per column; 45 to 1111 points of A_2 per box): 0 conics, degenerate or not.
- R = 3, 8 points (one per column; 1210 to 3194 points of A_2 per box): 0 conics.
So **no conic inside A_2 has its values at m = +-1 within these boxes around any searched window point**.

### 3.5 CPR at level 2: certificates (`session153a_pr2.txt`, `_pr2b.txt`, `_pr2b_18.txt`)

- First form (`_pr2.txt`, all 15 coefficients mod p): no certificate. p = 3 divides h.U at every point tried and p = 2
  at most; where h.U is odd the mod-2 survivors all have k = 0 (lines mod 2 through Z_0).
- Reduced form: for k != 0 the coefficient c_j (j > 8) is divisible by k^(j - 8) as a polynomial (it collects the
  monomials V^a (kU)^b with a + b <= 8, so b >= j - 8); R_j = c_j / k^(j - 8) vanishes on every solution with k != 0.
  At k = 0 the R_j are the mixed polarizations of e_8 in V and U. The argument of 1.6 holds with R_j in place of c_j.
- Gate at level 1 (CPR true there): at all 5 pairs with h.U odd the reduced system keeps survivors (V, k) = (1, 0, 0; 1).
- Level 2, a certified window point in every column (h.U odd, 511 candidates, no survivor):

| y | Z_0 (c-basis) | U | h.U | position in the column's list |
|---|---|---|---|---|
| 18 | (0, -1, 0, 0, -1, 0, 1, -1, -1) | W' | -351 | 8th |
| 45 | (0, -1, 1, 0, 1, -1, 1, -1, 0) | W' | -135 | 1st |
| 72 | (2, -2, 0, -1, 0, -1, 1, 0, -1) | 1/theta_2 | 8595 | 2nd |
| 135 | (-1, 1, -1, 0, -1, -1, 0, -1, -1) | 1/theta_2 | 4725 | 5th |
| 270 | (-1, 0, -1, -1, 0, 0, 0, 0, -2) | W' | 10017 | 1st |
| 333 | (-1, 0, 1, 0, -2, 1, 1, -2, 0) | W' | -4239 | 1st |
| 378 | (2, 1, 1, 1, 0, -2, -1, 0, -1) | W' | -10557 | 1st |
| 432 | (1, -2, 1, 1, 3, 0, 1, -3, 0) | 1/theta_2 | 73935 | 1st |

  At these eight (Z_0, U) no parabola Z_0 + mV + m^2 kU with rational V and k != 0 lies in A_2. Where h.U was odd and
  survivors remained (two points of 18 with 1/theta_2, one with W'), every survivor has k = 0.

## 4. Scorecard

| id | prediction | result | verdict |
|---|---|---|---|
| CQR | holds on every conic found | 20 of 20 level-1 conics; no level-2 conic to test | as predicted |
| CAX | holds on every conic found | e_2(U) = 0 on every level-1 conic | as predicted |
| CE1 | the window points and the four rulings are d phi_eps(beta); the 289-line has a beta of norm 17 | every point 0 exceptions; the 289-line has N(beta) = 7 (the conjugate prime of the 7-line's), and 17 is in its cubic coefficient 289 = 17^2 (CR1) | holds; the norm-17 detail mispredicted |
| CP1 | every conic of the level-1 search has alpha_1^2 = 4 alpha_0 alpha_2 | 16 conics, 0 exceptions | as predicted |
| CPR | holds at v = 1; FALSE AS STATED at v = 2 with a certificate at the first point of every column, mod 2 or 3 | v = 1 holds (gate survivors); v = 2 certified in every column, mod 2 with the reduced system, at the 1st point for 5 columns, 2nd, 5th, 8th for 72, 135, 18; mod 3 never applies (3 divides h.U) | FALSE AS STATED at v = 2 as predicted; the certificate form needed the reduced system |
| CAR | holds at v = 1; tested at v = 2 on the conics found | v = 1 holds; no level-2 conic found | OPEN at v = 2 |
| CW2 | no conic through any searched window point | none (96 points R = 2, 8 points R = 3) | FALSE AS STATED in the boxes, as predicted |
| gate | towers return only their line | only the tower line, 24 degenerate pairs each | as predicted |

## 5. Mechanism

- A conic through Z_0 is a pair of roots rho_+, rho_- of m^2 + (V/U) m + q_+- (q_+ - q_- = 2/U) in quadratic extensions
  of K_v with equal characteristic polynomials except the constant (CQR). Its axis has Tr(1/U) = 0 at every level (CAX).
- Level 1: A_1 is the Eisenstein cone z_0^2 = N(z_1 + z_2 omega); its points are d phi_eps(beta), the square map of
  Z[omega] scaled by d. Lines are d moving (rulings), conics are beta moving on a line; the members are
  c = A d^3 - 3 N(beta) d with A a square or three times a square read from beta^3 (CR1). Every point carries a ruling
  and a conic for each direction beta_1, and the parabolas join window columns (30 to 18 of level 2, 3 to 12, 18 to 30).
- Level 2: through a point the conditions on (V, U) are 16 on 18 coordinates; the count leaves a one-parameter family
  over C after the scaling m -> lambda m, with no rational member forced, and the boxes hold none. With the axis fixed
  along a tower line the count is 15 on 9 and the reduced system mod 2 has no solution at eight window points: the
  parabola rule is a property of the cone, exact at level 1 (3 on 3) and overdetermined above it.
- The level-1 mirror (trace-free sign flip, T <-> S) is a symmetry of the cone only; at level 2 it moves the towers out
  of A_2.
Prior art: Eisenstein triples and the norm form X^2 + 3Y^2 (CE1, CR1); plane sections of a quadric cone (CP1).

## 6. Counterpoints and adjudications

**CPR, FALSE AS STATED at v = 2.**
- Counterpoint 1: only the two tower directions 1/theta_2 and W' were tested; their Galois conjugates and other pure
  directions are untested.
- Counterpoint 2: at level 1 the rule holds for every pure direction and every point; its form (a parabola along a line
  through 0) is the true form of conics at v = 1.
- Adjudication: CPR is stated for every pure U, so one certified (Z_0, U) breaks it; eight are given, one per column,
  each by exact integer arithmetic and the reduction argument of 1.6. FALSE AS STATED at v = 2. The rule survives as the
  level-1 law CP1.

**CW2, FALSE AS STATED in the boxes.**
- Counterpoint 1: the boxes are bounded; complex conics through each point are expected by the count, and a rational one
  with larger V, U is not excluded.
- Counterpoint 2: level-1 conics do reach the level-2 window: the parabolas through the point (4, -4, -4) of 30 carry 18
  at m = -2 (beta_1 = 1) and m = 3 (beta_1 = omega).
- Adjudication: in the stated boxes no conic inside A_2 passes through any of the 104 searched window points, all eight
  columns. Unlike lines (finitely many complex directions), complex conics are expected here, so the question left is
  rationality, not existence; the boxes measured that question and found no rational member. The level-1 conics reach
  18 from 30 inside A_1, which is a statement about A_1.

## 7. What it gives, and the filter

- Level 1 is now closed form: the window is the value set of c(d, beta) = A d^3 - 3 N(beta) d (CR1), a polynomial in
  three integers (d, b_0, b_1) and a sign class; lines and conics are its coordinate lines.
- Level 2: no polynomial family of degree 1 or 2 through the window points in the boxes; the parabola rule is certified
  false at a point of every column. No step toward twinUnb through K109: the converging statement (window points of A_v
  at unboundedly many v) is not supplied by curves of degree <= 2.
- Filter: curves of degree <= 2 inside A_v through window points are free at v = 1 and absent at v = 2 (boxes; CPR
  certified). Rejected as a route at v >= 2. Kept: CR1, the template for what a level-2 description must look like (a
  norm-form parametrization, not a curve through a point).

## 8. Laws

| law | statement | status |
|---|---|---|
| CQR | Z_0 + mV + m^2 U (U invertible) lies in A_v iff the roots rho_+- of m^2 + (V/U) m + q_+- have equal characteristic polynomials except the constant, q_+ = (1 + Z_0)/U, q_- = q_+ - 2/U | PROVED (written, 1.1); checked on 20 level-1 conics |
| CAX | the axis of every conic inside A_v has Tr(1/U) = 0 | PROVED (written, 1.2), every v |
| CE1 | A_1 = {z_0^2 = N(z_1 + z_2 omega)}; its points are d (N(beta), eps beta^2) | PROVED (written, 1.3); every window point of the box, 0 exceptions |
| CR1 | on the ruling of (beta, eps): c(d) = A d^3 - 3 N(beta) d, A = (a + b)^2 (T-type) or 3(a - b)^2 (S-type), beta^3 = a + b omega | PROVED (written, 3.1); 1440 cases, 0 failures |
| CP1 | every conic inside A_1 is d phi_eps(beta_0 + m beta_1); through every point one for every beta_1 off Q beta_0 | PROVED (written, 1.4); 20 conics and the search gate, 0 exceptions |
| CPR | for every v, Z_0 in A_v, pure U, Z_0 not on QU: a rational parabola Z_0 + mV + m^2 kU inside A_v | holds at v = 1 (CP1); FALSE AS STATED at v = 2: the eight (Z_0, U) of 3.5 |
| CAR | the axis of every conic inside A_v is pure | PROVED at v = 1; OPEN at v = 2 (no conic found to test) |
| CW2 | every level-2 window column has a point on a non-degenerate integral conic inside A_2 | FALSE AS STATED in the boxes of 3.4 (all eight columns) |

None is decided by K50-K109: they are statements about norms in K_v, which the kernel does not hold.

## 9. Open items

- **Next test (shadow, unstick section 26): the level-2 analog of CE1.** Write E in the Galois-isotypic coordinates of
  K_2 = Q + Q(omega) + Q(zeta_9) (scalar z_0, alpha in the K_1 trace-free part, gamma in the relative-trace-zero part)
  and test whether A_2 is a norm-form variety the way A_1 is (z_0^2 = N(alpha)): exact statement, "E(z_0, alpha, gamma)
  is a polynomial in z_0, N(alpha), Tr-forms of alpha^3, N_(Q(zeta_9)/Q(omega))(gamma) and their mixed traces"; breaking
  instance: a monomial of E outside that algebra.
- CAR at v = 2 (needs a conic). CPR along the Galois conjugates of the towers.
- EW (=>) at v = 3 (S151), EMU (S150), the r-factor band (S148), OWL k = 2 (S147): OPEN.

## 10. Files

- `session153a.py` (modes v1, cr1, gate1p, gate2, conics2 [r3], pr2, pr2b [column, points]) with `session153a_v1.txt`,
  `_cr1.txt`, `_gate1p.txt`, `_gate2.txt`, `_conics2.txt`, `_conics2_r3.txt`, `_pr2.txt`, `_pr2b.txt`, `_pr2b_18.txt`.
- No kernel file: no general step of the twin argument was proved; CR1 and CP1 are level-1 statements about K_1.
## 11. Record (S154)

The manager checked parts of this session independently, with a script recomputing from the definitions (own field
set-up, exact norms by integer determinant):
- CE1: e_2(Z) = 3(z_0^2 - z_1^2 + z_1 z_2 - z_2^2) at 200 random Z, 0 failures.
- The four rulings T (1, 0, -1), S (1, -1, -1), the 7-line (7, -5, 3) and the 289-line (7, -5, -8) lie in A_1 for
  d = -6..6, and |c(d)| = |A d^3 - 3 N(beta) d| with (A, N) = (1, 1), (3, 1), (3, 7), (289, 7) for d = 1..12;
  phi_omega(3 + omega) and phi_-1(-3 - 2 omega) give the 7-line and the 289-line directions.
- CE1 points d phi_eps(beta) lie in A_1 and CR1 holds at 300 random (beta, eps, d), 0 failures; the identity
  (a + b)^2 + 3(a - b)^2 = 4 N(beta)^3, 0 failures.
- The CP1 parabolas through the point (4, -4, -4) of 30 reach column 18 (d = 4 with a unit beta_0, and d = 1 with
  beta_0 = 2).
- The CPR certificate at column 45, Z_0 = (0, -1, 1, 0, 1, -1, 1, -1, 0), U = W': W' pure (characteristic polynomial
  t^9 - 9t^8 + 90t^6 - 243t^4 + 243t^2 - 81), h.U = -135, 511 candidates, 0 survivors of the reduced system; the case
  argument of 1.6 and the reduction of 3.5 read.
Not checked by the manager: the level-2 conic searches of 3.4, the seven other certificates, the 1440 CR1 cases, the
gate counts, and the text changes in STATE.md, TREE.md, unstick_S.md section 26 and line_S_construction.md.