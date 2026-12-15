# Session 154, line S: the slice of A_2 with no K_1 part, as a norm form

Child of S153 (`session153.md`; `unstick_S.md` section 26, idea 26-i). Date: 2026-12-15.

Record point: `session153.md` section 11 now records that the manager checked CE1, CR1, the four rulings, the
30-to-18 parabolas and the column-45 certificate independently, and what the manager did not check.

Notation as in S151-S153: K_v = Q(theta_v), n = 3^v, Z = X / theta_v, D(Z) = N(1 - Z) + N(1 + Z), A_v: D = 2.
In the c-basis of K_2, Z = z + gamma with z = z_0 + z_3 c_3 + z_6 c_6 in K_1 (c_3 = theta_1, c_6 = theta_1^2 - 2, so
(z_0, z_3, z_6) is the level-1 c-basis) and gamma = sum of z_k c_k, 3 not dividing k (relative trace 0 to K_1). The
slice Sigma_2: points of A_2 with z_3 = z_6 = 0, so z = z_0 is rational. At every v: Sigma_v = points z_0 + gamma of A_v
with z_0 rational and Tr_(K_v/K_(v-1)) gamma = 0; Sigma_1 = A_1.

## 1. The slice in its own coordinate (written before computing)

**1.1 The relative norm identity (RN, PROVED, written, every v).** theta_v is a root of t^3 - 3t - s over K_(v-1),
s = theta_(v-1) (theta_0 = -1). Write s = eta + 1/eta with eta a primitive 3^v-th root of unity, and
theta_v = xi + 1/xi with xi^3 = eta. The relative Galois generator tau sends xi to omega xi. So the relative conjugates
are theta_k = xi omega^k + xi^-1 omega^-k.
- A relative-trace-zero gamma is g_0 theta + g_1 tau(theta) with g_0, g_1 in K_(v-1). Put g = g_0 + g_1 omega, an element
  of K_(v-1)(omega) = Q(zeta_(3^v)), and g-bar = g_0 + g_1 omega^2 (complex conjugation). Then
  gamma_k = x_k + y_k with x_k = g xi omega^k and y_k = g-bar xi^-1 omega^-k, and x_k y_k = n := g g-bar.
- Since sum_k omega^k = 0, the mixed terms cancel and the relative characteristic polynomial of gamma is
  t^3 + p t - q with **p = -3n and q = eta g^3 + eta-bar g-bar^3**.
- Hence, for Z = z + gamma with any z in K_(v-1):

  N_(K_v/K_(v-1))(1 +- Z) = (1 +- z)^3 - 3n (1 +- z) +- q =: sigma +- delta,
  sigma = 1 + 3(z^2 - n),  delta = z^3 + 3z - 3nz + q,

  and the members of Z are N_(v-1)(sigma + delta) and N_(v-1)(sigma - delta). (These are the manager's formulas, with
  p, q written through g.)

**1.2 One level down: it is CE1.** At v = 1, K_0 = Q, eta = omega, s = -1, and the members are sigma +- delta
themselves. So D = 2 sigma, and Z is in A_1 iff sigma = 1, that is z_0^2 = n = N_(Q(omega))(g). With
alpha = z_1 c_1 + z_2 c_2 and g = z_1 + z_2 omega, this is CE1 exactly. On A_1, delta = 3z_0 - 2z_0^3 + q and the
member is 1 + delta, so c = -delta. This is CR1: with z_0 = d N(beta) and g = d eps beta^2, q = +-d^3 Tr(omega beta^6).

**1.3 The relative cone (RCN, PROVED, written, every v).** Call RCN_v the set of Z = z + gamma with n = z^2 in K_(v-1)
(sigma = 1). On RCN_v:
- N_v(1 +- Z) = N_(v-1)(1 +- delta), with delta = 3z - 2z^3 + q;
- so **Z is in A_v iff delta is in A_(v-1), with the same two members**.
At v = 1 (A_0 = Q) this is CE1. At v = 2 it maps the part of A_2 on RCN_2 onto A_1, keeping the twin pair.

**1.4 The relative CR1 (RCR1, PROVED, written, every v).** On RCN_v, put z = d N(beta) and g = d eps beta^2, with beta in
Q(zeta_(3^v)), d in K_(v-1) and eps = +-omega^k. Then q = +-d^3 (eta beta^6 + eta-bar beta-bar^6), and

  -delta = A d^3 - 3 N(beta) d,  A = 2 N(beta)^3 -+ Tr(eta beta^6) = |beta^3 -+ eta-bar beta-bar^3|^2,

where N and Tr are relative to K_(v-1). With mu^2 = eta-bar (mu in Q(zeta_(3^v)), since eta has odd order):
- A = X^2 (T-type), with X = mu beta^3 + mu-bar beta-bar^3 in K_(v-1);
- A = 3Y^2 (S-type), with Y = (mu beta^3 - mu-bar beta-bar^3)/sqrt(-3) in K_(v-1);
- X^2 + 3Y^2 = 4 N(beta)^3.
At v = 1 these are CR1's (a + b)^2 and 3(a - b)^2. At v = 2 the same polynomial A d^3 - 3N d gives delta in K_1; the
level-2 members are N_1(1 +- delta), and A_2 asks delta in A_1, which is CE1 one level down.

**1.5 The slice and the lattice.** On Sigma_2, z = z_0 is rational, and Z is in A_2 iff
N_1(sigma + delta) + N_1(sigma - delta) = 2 (one equation on the seven coordinates z_0, gamma). The relative cone
needs three more (n = z_0^2 in K_1). Integral gamma gives p, q in O_1. Whether g_0, g_1 are integral depends on the
index of O_1 theta + O_1 tau(theta) in the relative-trace-zero lattice of O_2; it is computed below.

## 2. Pre-registration

| id | statement (exact hypothesis) | decided by K50-K109? | breaking instance |
|---|---|---|---|
| RN | for every v and Z = z + gamma (z in K_(v-1)): N_(v/v-1)(1 +- Z) = sigma +- delta with sigma, delta of 1.1 | no (written identity) | a slice row or a random Z where the members differ |
| RCN | on RCN_v (n = z^2): Z in A_v iff delta = 3z - 2z^3 + q in A_(v-1), members kept | no (written) | a point of RCN_2 with N_2(1 +- Z) != N_1(1 +- delta) |
| RCR1 | on RCN_v with z = d N(beta), g = d eps beta^2: -delta = A d^3 - 3 N(beta) d, A = X^2 or 3Y^2, X^2 + 3Y^2 = 4 N(beta)^3 | no (written) | a random (d, beta, eps) at v = 2 where it fails |
| SNF | **the law**: for every v, Sigma_v lies on the relative cone: every point z_0 + gamma of Sigma_v has n = z_0^2 (sigma = 1), so delta is a point of A_(v-1) with the same members; at v = 1 this is CE1 | no | a slice window row of A_2 with sigma != 1 |
| SNF' | the weak form: on every point of Sigma_v, sigma is a unit of norm 1 of O_(v-1), and delta/sigma is a point of A_(v-1) with the same members | no | a slice window row with sigma not a unit of norm 1 |

**Predictions** (structural; each can fail):
- RN holds on all 108 slice rows and at random Z. RCN and RCR1 hold at random relative-cone points of level 2.
- **SNF holds on every slice window row** (sigma = 1). Then delta is an A_1 point of the same twin pair: for 18, 45 and
  135 a point of A_1 of that column (in the Galois and sign orbit of the S152 and S153 points), and for (811, 813) and
  (1297, 1299) a point of A_1 with those members.
- SNF holds at v = 1 (it is CE1, by 1.2).
- If SNF fails on some row, SNF' is the next statement on that row. Child if SNF holds: the lift problem (which A_1
  points delta have a preimage on RCN_2 with z rational, and the same one level up). Child if SNF and SNF' fail: the
  shadow in the unstick form.

**Gate.** The 108 rows of `session152a_pts2.txt` with z_3 = z_6 = 0. For each row: z_0, p, q (exact, in the level-1
c-basis), sigma and delta, the two K_1 elements sigma +- delta, and the members from them compared with the row. Also
(g_0, g_1), n = g g-bar, and whether g is integral. Random checks: RN at 10 random Z in [-3, 3]^9 (z in K_1 general);
RCN and RCR1 at random (d, beta, eps) with beta in Z[zeta_9], coefficients in [-2, 2].

**2b. Registered after the gate (SNF and SNF' failed on every row, 3.1) and before the next computation.**

| id | statement (exact hypothesis) | decided by K50-K109? | breaking instance |
|---|---|---|---|
| SQ2 | for v >= 2 and Z = z + gamma with sigma != 0: Z in A_v iff w = delta/sigma satisfies D_(v-1)(w) = 2/N_(v-1)(sigma); at v = 2, e_2(w) = 3(w_0^2 - N(w_1 + w_2 omega)) = (1 - N_1(sigma))/N_1(sigma), a shifted Eisenstein cone | no (written: N(sigma +- delta) = N(sigma) N(1 +- w)) | a slice row where it fails |
| RCW | no level-2 window point of the S151 box (2698 points, z in K_1 general) lies on RCN_2 (sigma = 1) | no | a window point with sigma = 1 |
| MAP | for every slice row of 18, 45, 135, the two K_1 elements sigma +- delta are unit multiples of one Galois image g(1 +- Y) of an A_1 point Y of the same column (the same g for both members) | no | a row where no single g works (or no g at all) |

Predictions: SQ2 holds on every row (it is an identity). RCW holds (no window point on RCN_2; the relative cone is three
conditions in K_1). MAP: each member element is a unit times a Galois image of the A_1 member element (every prime of a
member is +-1 mod 9 and splits in K_1); I predict **one g serves both members** on every row (can fail: different g).

**Scorecard:** section 4.

## 3. Results

Box: the 2698 level-2 window points of `session152a_pts2.txt` (the S151 box), of which 108 lie on the slice. Script
`session154a.py`, modes gate, unit, map, rcw, rand; outputs `session154a_gate.txt`, `_unit.txt`, `_map.txt`, `_rcw.txt`,
`_rand.txt`.

**3.1 Gate on the 108 slice rows (gate, unit).** RN: 0 failures in 108 (the members N_1(sigma -+ delta) equal the row
exactly). p = -3n and q = eta g^3 + conj: 0 failures. **sigma = 1 on 0 of 108 rows; N_1(sigma) = +-1 on 0 of 108 rows.**
The three example rows of the brief:

| row | members | z_0 | p | q | sigma | delta | g_0 | g_1 |
|---|---|---|---|---|---|---|---|---|
| (-1,-1,1,0,-1,-1,0,0,-2) | -107, 109 | -1 | (-15, 3, 12) | (-21, 11, 27) | (-11, 3, 12) | (-10, 8, 15) | (1, 0, -1) | (2, 0, -1) |
| (1,-2,1,0,-1,2,0,1,-3) | -269, 271 | 1 | (-45, 21, 36) | (69, -33, -53) | (-41, 21, 36) | (28, -12, -17) | (1, -2/3, 2/3) | (3, -4/3, -5/3) |
| (1,-1,0,0,-1,0,0,-1,-2) | -809, 811 | 1 | (-15, 6, 9) | (-15, 4, 21) | (-11, 6, 9) | (-26, 10, 30) | (1, -1, -1) | (2, -1, -1) |

(Coordinates in the level-1 c-basis 1, c_3, c_6.) The 108 rows give 36 distinct (sigma, delta), 3 rows each (the three
rows of one (sigma, delta) differ by the relative Galois action, which fixes sigma and delta). By column:

| column | members | N_1(sigma) | delta / sigma |
|---|---|---|---|
| 18 | 107, 109 | 127 (18 rows), -53 (18 rows) | denominators 127, 53 |
| 45 | 269, 271 | 9433 | denominator 9433 |
| 135 | 809, 811 | 289 = 17^2 | denominator 289 |
| - | 811, 813 | 13789 | denominator 13789 |
| - | 1297, 1299 | -2969 | denominator 2969 |

All N_1(sigma) are primes (or a prime square) that are +-1 mod 9: norms from K_1. On every slice row delta is not a
point of A_1 (e_2(delta) != 0); SQ2 holds: e_2(delta/sigma) = (1 - N_1(sigma))/N_1(sigma) on all 108, 0 failures.

**3.2 The relative cone carries window points off the slice (rcw, map).** Over all 2698 window points:

| members | column | points | sigma = 1 | sigma a unit of norm 1 |
|---|---|---|---|---|
| 107, 109 | 18 | 978 | 18 | 36 |
| 269, 271 | 45 | 356 | 0 | 24 |
| 809, 811 | 135 | 82 | 0 | 6 |
| 1297, 1299 | - | 76 | 0 | 2 |
| the 12 other pairs | | 1206 | 0 | 0 |

On every one of the 68 unit points, w = delta/sigma is a point of A_1 with the same two members, and w is:
- column 18: the S153 point (-28, 20, -12) = -4 phi_omega(-3 - omega) and its Galois and sign images (N(beta) = 7);
- column 45: (-35, 25, -15) = -5 phi_omega(-3 - omega) (N(beta) = 7);
- column 135: (-19, -21, -16) = -phi_1(-5 - 2 omega) (N(beta) = 19);
- 1297, 1299: (11, 11, 11) = 11 phi_-omega(-1 - omega), the T-ruling of A_1 at d = 11 (11^3 - 3.11 = 1298).

So the recorded A_1 point of each of 18, 45 and 135 has a lift to A_2 through the relative norm, with the same twin pair.

**3.3 RCR1 on the 18 points with sigma = 1 (rcw).** All 18 are relative CE1 points z = d N(beta), g = d eps beta^2 with
beta = -zeta_9^k (relative norm 1) and d = z a unit of O_1 (d in the orbit of theta_1 - 1, 1 - c_2 = 3 - theta_1^2,
theta_1^2 + theta_1 - 1, all of norm +-1). The search (beta in Z[zeta_9], coefficients in [-2, 2]) finds 536 or 548
solutions per point, 96 with d integral; the smallest is the root of unity. With N(beta) = 1 the relative CR1 value is
delta = 3d - A d^3 with A = 2 -+ Tr(eta-bar beta-bar^6). Exact check at d = theta_1 - 1:

| A | delta = 3d - A d^3 | in A_1 |
|---|---|---|
| 2 - theta_1 = N_(Q(zeta_9)/K_1)(1 - zeta_9) | (28, -20, 12) | yes: the point of column 18 |
| 4, 3, 1, 0, 2 + theta_1, 2 -+ c_2, 2 -+ c_4 | (29,-21,12), (21,-15,9), (5,-3,3), (-3,3,0), (-2,2,0), (1,0,1), (25,-18,11), (10,-7,5), (16,-11,7) | not tested here (only the first is a window point) |

So **the A_1 point of column 18 is the relative S-ruling value 3u - lambda u^3 at the unit u = theta_1 - 1, with
lambda = 2 - theta_1 the prime of K_1 above 3.** At level 1 the S-ruling with beta = 1 is c(d) = 3d^3 - 3d, and its
A = 3 = N_(Q(omega)/Q)(1 - omega) is the prime of Q above 3: the same object one level down.

**3.4 MAP (map).** On every slice row of 18, 45, 135, each member element sigma +- delta is a unit times a Galois image
of the A_1 member element 1 +- Y (existence, all 72 rows). One Galois image serving both members: 0 of 72 rows (0 of 36,
18 and 18 on columns 18, 45, 135); the two members always take different Galois images. MAP as registered is FALSE AS STATED. Instance: the 135 row
(1, -1, 1, 0, -1, -2, 0, 1, 0), members -809, 811: sigma + delta matches g^1(1 + Y), sigma - delta matches g^2(1 - Y),
Y = (-19, -21, -16). The existence part is unique factorization of a prime member in O_1 (class number 1; prior art,
one line), and carries no map.

**3.5 Random checks (rand).** RN at 10 random Z in [-3, 3]^9 with z in K_1 general, exact norms: 0 failures. RCN
(N_2(1 +- Z) = N_1(1 +- delta)) at 40 random relative-cone points (beta in Z[zeta_9], coefficients in [-2, 2]): 0
failures. RCR1 (-delta = A d^3 - 3N d; A = 3Y^2 for eps in {1, omega, omega^2} and X^2 for eps in -{1, omega, omega^2},
mu^2 = eta; X^2 + 3Y^2 = 4N^3) in all three K_1 classes: 0 failures. (A first run used mu^2 = eta-bar and failed 38 of
40; the identity needs mu^2 = eta, as 1.4 is now written.)

**3.6 Lattice.** O_1 theta + O_1 tau(theta) has index 3 in the relative-trace-zero part of O_2; g_0, g_1 have
denominators 3 on many rows (3.1). The integral gamma are the g in (1/3)-lattice containing Z[zeta_9] with index 3.

## 4. Scorecard

| id | prediction | result | status |
|---|---|---|---|
| RN | holds on 108 rows and at random Z | 0 failures (108 + 10) | PROVED (1.1), checked |
| RCN | holds at random cone points | 0 failures (40) | PROVED (1.3), checked |
| RCR1 | holds at random (d, beta, eps) | 0 failures after the mu^2 = eta correction | PROVED (1.4), checked |
| SNF | sigma = 1 on every slice row | sigma = 1 on 0 of 108 | FALSE AS STATED; instance (-1,-1,1,0,-1,-1,0,0,-2), sigma = (-11, 3, 12), N_1 = 127 |
| SNF' | sigma a unit of norm 1 on every slice row | 0 of 108 | FALSE AS STATED; same instance |
| SQ2 | identity on 108 rows | 0 failures | PROVED (written) |
| RCW | no window point on RCN_2 | 18 points of column 18 on RCN_2 | FALSE AS STATED; instance (-1,0,-1,1,0,1,0,-1,-1) |
| MAP | one Galois image serves both members on every row | fails | FALSE AS STATED; instance in 3.4 |

Two pre-registered predictions of mine failed in the direction of more structure (RCW: the relative cone carries window
points; the unit cone carries 68). SNF failed against the theory.

## 5. Mechanism

The relative norm K_2 -> K_1 turns a level-2 point into a pair (sigma, delta) of K_1 elements whose norms N_1(sigma +-
delta) are the members (1.1). The level-2 condition is N_1(sigma) + Tr_1(sigma delta^#) = 1, with delta^# the adjugate
(delta' delta''): the even part of N_1(sigma + delta) + N_1(sigma - delta). Two loci reduce it one level:
- **Unit cone UCN_v: sigma a unit of norm 1.** Then N_(v-1)(sigma +- delta) = N_(v-1)(1 +- w), w = delta/sigma, and Z is
  in A_v iff w is in A_(v-1), same members (PROVED, written, every v). The relative cone RCN_v (sigma = 1) is its core.
- At v = 1 sigma is rational, the unit of norm 1 is 1, and UCN_1 = RC_1 = A_1: CE1.
The slice alpha = 0 fixes z rational; then sigma = 1 + 3(z_0^2 - n) with n = N(g) in K_1, and sigma = 1 needs
n = z_0^2 rational, three conditions the slice rows do not meet (N_1(sigma) = 127, -53, 9433, 289, 13789, -2969). The
slice is the wrong coordinate for the norm form: the norm-form coordinate is the relative-norm coordinate sigma.
On RCN_2 the relative CR1 holds: z = d N(beta), g = d eps beta^2, delta = -(A d^3 - 3N(beta) d), A = X^2 or 3Y^2 in K_1,
and A_2 asks delta in A_1. The window points of RCN_2 are all at beta a root of unity, d a unit of O_1, S-type, A = lambda.

## 6. Counterpoints and adjudications

- SNF. Counterpoint: the relative cone is the level-free CE1 (1.2, 1.3), and it carries window points of A_2 (3.2,
  3.3), with the A_1 points of 18, 45, 135 lifted to A_2 through it. Adjudication: SNF stands FALSE AS STATED for the
  slice Sigma_2 (alpha = 0); the law survives as UCN_v and RCN_v, on the locus sigma a unit, which is not the slice.
- SNF'. Counterpoint: 68 window points do have sigma a unit of norm 1. Adjudication: the same; on the slice N_1(sigma)
  is a prime norm, never a unit, in the box.
- RCW. Counterpoint: the 18 cone points are one Galois-and-sign orbit of a single relative point (d = theta_1 - 1,
  beta = 1). Adjudication: one orbit refutes RCW; the object is real (exact, members 107, 109).
- MAP. Counterpoint: the existence part holds on every row. Adjudication: existence is unique factorization of prime
  members (prior art); the map statement (one Galois image) is FALSE AS STATED.

## 7. What it gives

- **Level-free norm form (PROVED, written, every v):** on UCN_v, Z in A_v iff w = delta/sigma in A_(v-1), same members;
  at v = 1 it is CE1. On RCN_v, the relative CR1 gives delta = 3d - A d^3 from (d, beta, eps), A = X^2 or 3Y^2,
  X^2 + 3Y^2 = 4N(beta)^3 (needs unique factorization in Z[zeta_(3^v)] for the converse, true at v = 1, 2).
- **Lifts (MEASURED, the S151 box):** the A_1 points of 18, 45, 135 and of 1297, 1299 lift to A_2 on UCN_2; the column-18
  point is the relative S-ruling value 3u - lambda u^3, u = theta_1 - 1, lambda = 2 - theta_1.
- **twinUnb:** a lift along UCN_v keeps the pair and raises the level by one; K109 then places the pair at level >= v.
  A fixed pair has bounded level, so the chain UCN_2 -> UCN_1 closes a pair at a finite level; convergence needs pairs
  that lift at every v, which is the lift question: which points of A_(v-1) are delta/sigma of a point of UCN_v. K50-K109
  decide none of the statements here (they are norm statements in K_1).
- **Filter:** the line now has a level-free reduction map A_v Ã¢Ë†Â© UCN_v -> A_(v-1) that keeps members (structural, every
  v). The slice Sigma_v is not its domain. Verdict: STRONG on UCN_v as an object; SNF FALSE AS STATED.

## 8. Laws

- RN (relative norm identity), every v: PROVED, written (1.1).
- RCN / UCN (relative cone, unit cone), every v: PROVED, written (1.3, 5).
- RCR1 (relative CR1), every v: PROVED, written (1.4); converse parametrization at v = 1, 2 by unique factorization.
- SQ2 (slice quadric), v = 2: PROVED, written.
- SNF, SNF', RCW, MAP: FALSE AS STATED with the instances of section 4.
- LIFT18 (MEASURED, S151 box, 0 exceptions on 18 points): the window points of A_2 on RCN_2 are one orbit, d = unit,
  beta = 1, A = lambda, delta = the column-18 point of A_1.

## 9. Open items

- **Next test (the lift question, on UCN_v).** Statement: for d running over the units of O_1 and beta = 1, the relative
  ruling value delta(d) = 3d - lambda d^3 is a point of A_1 at d = theta_1 - 1; which other units d (and which A among
  2 -+ c_k) put delta(d) on A_1? Then the same with beta of small relative norm. Pre-register the unit set before
  computing. This is the level-2 analog of the level-1 rulings (CR1), where every d works because A_0 = Q.
- The 50 unit points with sigma != 1: whether each is a relative-cone point of a twisted decomposition (sigma = u, u a
  square of a unit times 1, or a unit shift of z). OPEN.
- The slice Sigma_2: its own norm-form, if one exists, lies in N_1(sigma) + Tr(sigma delta^#) = 1 with N_1(sigma) a
  prime norm; OPEN, next test: whether N_1(sigma) is always a norm from Q(zeta_9) on the slice rows.
- The converse of RCR1 at v >= 3 needs a replacement for unique factorization in Z[zeta_(3^v)]. OPEN.

## 10. Files

`session154a.py` (modes gate, unit, map, rcw, rand); `session154a_gate.txt`, `session154a_unit.txt`,
`session154a_map.txt`, `session154a_rcw.txt`, `session154a_rand.txt`. No kernel file (no general step needs the kernel:
the proved steps are written identities).
## 11. Record (S155)

The manager checked parts of this session independently with an own script (40 digits; relative norms over K_1 by the
three classes of embeddings {1, 8, 10}, {2, 7, 11}, {4, 5, 13}) on all 2698 rows of `session152a_pts2.txt`:
- N_1(sigma -+ delta) gives the members on every row, 0 failures; sigma and delta are integral on every row.
- The slice values of N_1(sigma): -53 and 127 (18), 9433 (45), 289 (135), 13789 (811, 813), -2969 (1297, 1299), 18 rows
  each.
- 68 rows have N_1(sigma) = 1 with w = delta/sigma integral (36 at 18, 24 at 45, 6 at 135, 2 at 1297, 1299), all
  keeping the members, the w the Galois conjugates and signs of (-28, 20, -12), (-35, 25, -15), (-19, -21, -16),
  (11, 11, 11); sigma = 1 only at 18 (18 rows).
- LIFT18: 3u - lambda u^3 = (28, -20, 12) at u = theta_1 - 1, by script and by hand.
Not checked by the manager: RN in its (g, eta) form, the 40 random RCR1 points, the 72 MAP rows, the
unique-factorization converse, and the text changes in STATE.md, TREE.md, unstick_S.md section 27 and
line_S_construction.md.