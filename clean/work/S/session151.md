# Session 151, line S: the aligned cone at level 2, and the window cone law

Child of S150 (`session150.md`, sections 11 and 13). Date: 2026-12-14.

Notation:
- K_v = Q(theta_v), theta_v = 2 cos(2 pi / 3^(v+1)), a root of T^v(x) + 1; degree n = 3^v; O_v = Z[theta_v] (the ring
  of integers of Q(zeta_(3^(v+1)))^+). Over K_v: T^v(X) + 1 = N(X - theta_v), T^v(X) - 1 = N(X + theta_v).
- N(theta_v) = -1 (the constant term of T^v(x) + 1 is 1 and n is odd), so theta_v is a unit.
- A_v: the X in O_v with N(X - theta_v) - N(X + theta_v) = +-2.
- Basis of O_2 used for searches: 1, c_1, ..., c_8 with c_k = zeta^k + zeta^(-k) (zeta = e^(2 pi i / 27)); every real
  embedding of c_k lies in [-2, 2], and c_k is a monic integer polynomial of degree k in theta_2, so the basis spans
  O_2.
- F_v = 2 * 3^(v+1) - 1: F_1^2 = 289, F_2^2 = 2809, F_2^3 = 148877.

## 1. A_2: the mechanism, then the formula (item 1, written before computing)

**Mechanism.** Divide by the unit theta: put Z = X / theta (Z runs over O_v as X does). Then
- N(X - theta) = N(theta) N(Z - 1) = N(1 - Z),
- N(X + theta) = N(theta) N(Z + 1) = -N(1 + Z),
using N(theta) = -1 and N(-w) = -N(w) in odd degree. So the two legs of the algebraic base X are the norms of
1 - Z and 1 + Z, two elements that sum to 2. The alignment reads

  D(X) = N(X - theta) - N(X + theta) = N(1 - Z) + N(1 + Z) = 2 * (sum over even k of e_k(Z)),

with e_k(Z) the elementary symmetric functions of the n real embeddings of Z (the coefficients of Z's
characteristic polynomial). So D = 2 + 2 e_2(Z) + 2 e_4(Z) + ... + 2 e_(n-1)(Z): only even degrees appear.
- At v = 1 (n = 3): D = 2 + 2 e_2(Z); A_1 is e_2(Z) = 0, the cone Q = 0 of S150 (Q = -e_2(X/theta)).
- At v = 2 (n = 9): D = 2 + 2 (e_2 + e_4 + e_6 + e_8)(Z). The lowest-degree part is the quadratic form
  2 e_2(Z) = Tr(Z)^2 - Tr(Z^2), the same shape as at level 1; then forms of degrees 4, 6, 8.
- A_2 (with D = 2) is the hypersurface e_2 + e_4 + e_6 + e_8 = 0 of degree 8 in the nine coordinates of Z; with
  D = -2 it is e_2 + e_4 + e_6 + e_8 = -2.

**Linear families.** X = m D for every integer m lies on A_v iff Z = m W (W = D / theta) has
sum over even k >= 2 of m^k e_k(W) = 0 for every m, that is iff e_2(W) = e_4(W) = ... = e_(n-1)(W) = 0: the
characteristic polynomial of W is t^n minus odd-indexed terms only,
  chi_W(t) = t^n - e_1 t^(n-1) - e_3 t^(n-3) - ... - e_n.
On such a line N(mD - theta) = 1 + c(m) and N(mD + theta) = c(m) - 1 with
  c(m) = -(e_1(W) m + e_3(W) m^3 + ... + e_n(W) m^n), an odd polynomial of degree n.
- The integer line is W = 1 / theta: chi is the reversed polynomial of T^v(x) + 1, and c(m) = T^v(m).
- Galois conjugates of 1/theta (and their negatives) give the same values: trivial copies.
- At level 1 there is one equation (e_2 = 0) and a conic of directions (S150). At level 2 there are four
  (degrees 2, 4, 6, 8) on the directions in P^8.

The integer polynomials themselves (D_2 as a 9 x 9 Gram matrix in the basis 1, c_1, ..., c_8; the sizes of D_4, D_6,
D_8) are printed in `session151a_form.txt`.

## 2. The window cone law EW (item 2)

**EW (<=).** Let v >= 1, X in A_v, P = |N(X - theta_v)|, P' = |N(X + theta_v)|, both > 1. Suppose every prime factor of
P and of P' is +-1 mod 3^(v+1), and P, P' < F_v^2. Then P and P' are primes, |P - P'| = 2, and the pair is 6y -+ 1
with 3^v | y: a twin column of level >= v.

Proof.
- Every prime q of P and P' is odd (2 is not +-1 mod 3^(v+1) for v >= 1) and +-1 mod 3^(v+1), so q = +-1 mod
  N_v = 2 * 3^(v+1). Every such prime is at least N_v - 1 = F_v.
- If P were composite, its least prime factor q would satisfy q^2 <= P < F_v^2, against q >= F_v. So P is prime;
  likewise P'. This is the size step of `regime_prime` (K85), with "all primes +-1 mod N_v" in place of "divides a
  leg".
- |P - P'| = |D(X)| = 2. Both are +-1 mod N_v. If the smaller were 1 mod N_v, the larger would be 3 mod N_v, which
  is neither 1 nor -1 (N_v >= 18). So the smaller is -1 mod N_v: P_small + 1 = N_v k = 6 (3^v k). So y = 3^v k.
- The kernel holds the integer form (section 3).

**Which primes the hypothesis excludes, and where the norm form needs it.**
- A norm from K_v is built from the norms of prime ideals: q for a prime q splitting completely (q = +-1 mod
  3^(v+1)); q^f for a prime of residue degree f > 1; 3 for the ramified prime.
- The prime 2 never enters a point of A_v: 2 is inert or of residue degree 3^v (2 is not +-1 mod 9), so an even norm
  is divisible by 8; P and P' differ by 2, so if one were even both would be, and both divisible by 8 is impossible.
- v = 1: the non-split primes (f = 3) with q^3 < 289 are 2 (8) and 5 (125). After 2 is gone, the only extra values are
  125 and the multiples of 3. Exact hypothesis at v = 1: P, P' prime to 15.
- v = 2: residue degree 3 occurs for q = +-1 mod 9 but not mod 27 (17, 19, 37, ...), and 17^3 = 4913 > 2809; residue
  degree 9 for the other primes: 2^9 = 512 (excluded by parity), 5^9 too large. Exact hypothesis at v = 2: P, P'
  prime to 3.
- v >= 3: a prime of residue degree 3 is +-1 mod 3^v, so at least 2 * 3^v - 1 = F_(v-1), and F_(v-1)^3 > F_v^2;
  residue degree 9 or more gives q^9 >= 2^27 > F_3^2 at v = 3 and larger after. Exact hypothesis for every v >= 2:
  P, P' prime to 3.
- Written statement EW (<=): X in A_v, P, P' > 1 below F_v^2, prime to 3 (and to 5 at v = 1): then every prime of P P'
  splits completely in K_v, so it is +-1 mod 3^(v+1), odd, so +-1 mod N_v; K109 `deep_window_twin` finishes.
  Splitting (q = +-1 mod 3^(v+1) iff q splits completely in Q(zeta_(3^(v+1)))^+) is prior art.

**EW (=>), the test.** Every twin column y of level exactly v with both members below F_v^2 lies on A_v: there is
X in O_v with {|N(X - theta_v)|, |N(X + theta_v)|} = {6y - 1, 6y + 1} and N(X - theta_v) - N(X + theta_v) = +-2.
- Why "exactly v": a twin of level >= v + 1 has members +-1 mod 3^(v+2), split in K_(v+1); its natural cone is
  A_(v+1). The manager's box at level 1 finds no point for 18 and 45 (level 2), while 3, 12, 30, 33 (level 1) have
  28, 6, 6, 6 points in the same box. The statement is taken at level exactly v; the columns of higher level are read
  on A_v as well, as a reading.
- Equivalent form in Z = X / theta: an element alpha = 1 - Z of O_v with N(alpha) + N(2 - alpha) = +-2 and
  {|N(alpha)|, |N(2 - alpha)|} = {6y - 1, 6y + 1}.

## 3. Kernel (written before computing): K109 `deep_window_twin` (`proofs/LineSK109Window.lean`)

```
theorem deep_window_twin {P v : ℕ} (h1 : 1 < P)
    (hd : ∀ q, q.Prime → q ∣ P * (P + 2) →
      q % (2 * 3 ^ (v + 1)) = 1 ∨ q % (2 * 3 ^ (v + 1)) = 2 * 3 ^ (v + 1) - 1)
    (hs : P + 2 < (2 * 3 ^ (v + 1) - 1) ^ 2) :
    P.Prime ∧ (P + 2).Prime ∧ ∃ y : ℕ, P + 1 = 6 * y ∧ 3 ^ v ∣ y
```

This is EW (<=) after the norm form has supplied "every prime is +-1 mod 3^(v+1)" (and oddness). The splitting of
primes in K_v and class number 1 are prior art and stay outside the kernel.

## 4. Pre-registration (before computing)

| id | statement (exact hypothesis) | decided by K50-K108? | breaking instance |
|---|---|---|---|
| FORM | D(X) = N(1 - Z) + N(1 + Z), Z = X/theta, = 2 + 2 sum e_(2j)(Z); quadratic part Tr(Z)^2 - Tr(Z^2) | an identity (section 1); checked on the integer line and at random X | a mismatch |
| LIN | the box W in [-2, 2]^9 (basis 1, c_1..c_8) holds a direction with e_2 = e_4 = e_6 = e_8 = 0 that is not a Galois conjugate of +-1/theta | no | no such direction in the box |
| EW1 | EW (=>) at v = 1: 3, 12, 30, 33 | on record, S150 (holds) | none |
| EW2 | EW (=>) at v = 2: the twin columns of level exactly 2 with both members below 2809: 18, 45, 72, 333 | no | a column among them with no X |
| R | (reading) the columns of level >= 3 below 2809 (135, 270, 378, 432) on A_2; the level-2 columns 18, 45 on A_1 | no | none (a reading) |

**Search.**
- (a) Box: every Z = z_0 + z_1 c_1 + ... + z_8 c_8 with z_i in [-3, 3] (7^9 = 40,353,607 points, in chunks of
  250,000). Kept when both norms N(1 -+ Z) are below 3000 in absolute value and N(1 - Z) + N(1 + Z) = +-2 (floats,
  rounded), then verified exactly (resultant with T^2(x) + 1). This lists every window point of A_2 in the box.
- (b) Unit twists: for each member p and each alpha in the box of (a) with |N(alpha)| = p, every alpha u with u a
  product of the eight cyclotomic units u_a = sin(pi a / 27) / sin(pi / 27) (a = 2, 4, 5, 7, 8, 10, 11, 13) with
  exponents in [-2, 2] (390,625 units); kept when N(2 - alpha u) is the partner with the right sign.
- What a failure means: no X with Z in box (a) or among the twists (b). It does not refute EW2: the full set of
  elements of norm p is infinite (unit rank 8). A column not found stays OPEN, with its search stated.

**Predictions** (structural; no rates):
- FORM holds. LIN: a direction beyond the trivial ones exists in the box (can fail: none found).
- EW2: every one of 18, 45, 72, 333 is found (can fail: one not found in (a) or (b)). 18 at least, the manager's point.
- What refutes the predictions: LIN finding only the trivial directions; a level-2 window twin not found.
- Child if EW2 holds at all four: the points as families; the statement "A_v has a point with both norms below
  F_v^2 at unboundedly many v" as a size question in K_v.
- Child if a column is not found: the shadow (unstick form), with the unit equation N(alpha) + N(2 - alpha) = +-2.

**Scorecard:** section 7.

## 5. Results (`session151a.py` -> `_form.txt`, `_lin.txt`, `_v1.txt`, `_box2.txt`, `_lines.txt`)

### 5.1 FORM (`session151a_form.txt`)

- 0 failures at 12 random Z at each level for N(X - theta) = N(1 - Z), N(X + theta) = -N(1 + Z),
  D = 2 sum_j e_(2j)(Z). N(theta) = -1, N(2 - theta) = 3 at both levels; the cyclotomic units have norm +-1.
- 1/theta in the c-basis: level 1 (1, 0, -1); level 2 (-1, 0, 1, 0, -1, 0, 1, 0, -1).
- Level 1: the quadratic part in the power coordinates of X is 12ab - 6ac + 6b^2 - 6c^2 = -2Q, S150's form.
- Level 2: the quadratic part 2 e_2(Z) = Tr(Z)^2 - Tr(Z^2) in the c-basis of Z is
  72 z_0^2 - 18 (z_1^2 + ... + z_8^2) + 18 (z_1 z_8 + z_2 z_7 + z_3 z_6 + z_4 z_5):
  the coordinate z_0 alone against the pairs (k, 9 - k). Signature (1, 8), determinant 251048476872 = 2^3 * 3^22.
  The 9 x 9 Gram matrix in the power coordinates of X is printed in full in the file.
- The manager's point X = (-1, 1, 0, -2, 1, 1, 0, 0, 0): N(X - theta) = 109, N(X + theta) = 107, and
  Z = X/theta = (4, 3, 1, 1, 2, 0, -1, 0, 1). Its z_0 = 4 lies outside the pre-registered box, so the box was widened
  in z_0 to [-6, 6] (it contains the pre-registered box).

### 5.2 LIN (`session151a_lin.txt`)

The box [-2, 2]^9 holds 72 directions with e_2 = e_4 = e_6 = e_8 = 0. Up to sign and scaling by 2 they are of two
kinds:
- the conjugates of +-1/theta (characteristic polynomial t^9 + 9t^8 - 30t^6 + 27t^4 - 9t^2 + 1): the integer line,
  c(m) = T^2(m);
- the conjugates of +-W', W' = (1, -1, -1, 0, 0, 1, 1, -1, -1), characteristic polynomial
  t^9 - 9t^8 + 90t^6 - 243t^4 + 243t^2 - 81: c(m) = 81m^9 - 243m^7 + 243m^5 - 90m^3 + 9m = S(S(m)) with
  S(x) = 3x^3 - 3x.
The second is new at level 2. It is the level-2 copy of S150's line D = 1 - theta^2 (6y = 3m^3 - 3m = S(m)).

### 5.3 Level 1 in the coordinate Z (`session151a_v1.txt`)

- Box z in [-30, 30]^3 (c-basis of Z): every twin column of level >= 1 with both members below 289 is on A_1:
  3 (30 points), 12, 18 (2 points: X = (12, -40, 20) = 4 (3 - 10 theta + 5 theta^2)), 30, 33, and 45 through the unit
  twist (exponents of u_2, u_4 in [-60, 60]: one solution, Z = (-35, 25, -15)). The manager's box (X in [-30, 30]^3)
  did not contain X = (12, -40, 20).
- Every window point of A_1 in the box that is not a twin has a member divisible by 3: (51, 53), (109, 111),
  (267, 269). The excluded value 125 does not occur in the box.
- Beyond the window the box holds twins 135 (level 3), 138, 177, 555 and the deep non-twins of S150's line.

### 5.4 EW (=>) at level 2 (`session151a_box2.txt`)

Box: z_0 in [-6, 6], z_1..z_8 in [-3, 3] (74,942,413 points); 3564 points of A_2 with both norms in (1, 148877),
all verified exactly. Window part (both members below 2809), in full:

| members | y | level | on A_2 | points in the box | first point X = theta Z (power basis) |
|---|---|---|---|---|---|
| 107, 109 | 18 | 2 | yes | 978 | (3, 25, 29, -63, -52, 30, 23, -4, -3) |
| 269, 271 | 45 | 2 | yes | 356 | (3, 28, 19, -57, -38, 32, 20, -5, -3) |
| 431, 433 | 72 | 2 | yes | 288 | (3, 31, 23, -71, -50, 35, 23, -5, -3) |
| 1997, 1999 | 333 | 2 | yes | 42 | (3, 32, 41, -48, -55, 22, 23, -3, -3) |
| 809, 811 | 135 | 3 | yes | 82 | (3, 23, 26, -40, -36, 20, 15, -3, -2) |
| 1619, 1621 | 270 | 3 | yes | 84 | (3, 25, 23, -46, -40, 25, 20, -4, -3) |
| 2267, 2269 | 378 | 3 | yes | 64 | (3, 10, 0, -24, -12, 13, 7, -2, -1) |
| 2591, 2593 | 432 | 3 | yes | 24 | (3, 10, -2, -22, -8, 12, 6, -2, -1) |
| 487, 489 = 3 * 163 | - | - | non-twin | 220 | |
| 807 = 3 * 269, 809 | - | - | non-twin | 160 | |
| 811, 813 = 3 * 271 | - | - | non-twin | 124 | |
| 1297, 1299 = 3 * 433 | - | - | non-twin | 76 | |
| 1459, 1461 = 3 * 487 | - | - | non-twin | 62 | |
| 1621, 1623 = 3 * 541 | - | - | non-twin | 54 | |
| 2269, 2271 = 3 * 757 | - | - | non-twin | 42 | |
| 2589 = 3 * 863, 2591 | - | - | non-twin | 42 | |

- All eight twin columns of level >= 2 below 2809 are on A_2, inside the pre-registered z-range except for z_0. The
  unit twists (search (b)) were not needed and were not run.
- Every non-twin window point has the ramified prime 3 in one member, as EW (<=) requires.
- Band part (2809 to 148877): the box holds twins of level 2, 3, 4 (495, 612, 693, ..., 18630) and deep non-twins
  whose members are products of two split primes (5671 = 53 * 107, 17441 = 107 * 163, 72899 = 269 * 271,
  ...), the cube band of K107. Every y found has level >= 2.
- No window twin point lies on a line through 0 (its even e_k are not all zero); e.g. the first point of 18 has
  D(mW) = 5210786 at m = +-2.

### 5.5 The two lines at level 2 (`session151a_lines.txt`)

| line | m | y | level | members | twin |
|---|---|---|---|---|---|
| integer, T^2(m) | 3 | 963 | 2 | 53 * 109, 5779 | no |
| integer | 6, 9, 12 | 1293633, 57657717, 807326802 | 2, 3, 2 | all-deep, composite | no |
| twisted, S^2(m) | 2 | 2907 | 2 | 107 * 163, 17443 | no |
| twisted | 3 | 186588 | 2 | 1119527, 1119529 | yes |
| twisted | 4..12 | as printed | 2 or 3 | all-deep, one or both composite | no |

On both lines every member for every m is all-deep at level 2 (every prime +-1 mod 54), as the norm form forces.
The twisted line carries the twin 186588 at m = 3, beyond the band.

## 6. The twisted tower at every level (written, general v)

**Law S3T.** Let S(x) = 3x^3 - 3x. For every v >= 1 and every integer m, S^v(m) + 1 and S^v(m) - 1 are norms from
K_v of linear elements: S^v(m) -+ 1 = N(X -+ theta_v) with X = m theta_v W_v, W_v in O_v. So the column
y = S^v(m)/6 has 3^v | y and both members all-deep at level v. The line X = m theta_v W_v lies on A_v.

Proof.
- S(x) = T(sqrt3 x)/sqrt3, so S^v(x) = T^v(sqrt3 x)/sqrt3, an odd integer polynomial with leading coefficient
  3^((3^v - 1)/2), constant term 0 and x-coefficient (-3)^v.
- Roots of S^v(x) + 1: sqrt3 x = 2cos(phi) with 3^v phi = +-5 pi/6 mod 2 pi, so phi = pi (5 + 12k)/(6 * 3^v). Then
  x = 2cos(phi)/sqrt3 = (i e^(i phi) + i e^(-i phi))/sqrt(-3). Here i e^(+-i phi) = e^(i(pi/2 +- phi)) and
  pi/2 +- phi = 2 pi j/(6 * 3^v) for an integer j (3^(v+1) and 5 + 12k are odd), a root of unity of order dividing
  2 * 3^(v+1); sqrt(-3) = zeta_3 - zeta_3^2. So every root r lies in Q(zeta_(3^(v+1))) and is real: r in K_v.
- The reversed polynomial x^(3^v) (S^v(1/x) + 1) is monic (the constant term of S^v + 1 is 1) with integer
  coefficients, so W = 1/r is an algebraic integer of K_v: W in O_v.
- With n = 3^v odd, prod r_k = -1/lc, so N(1 - mW) = prod (1 - m/r_k) = S^v(m) + 1, and
  N(1 + mW) = S^v(-m) + 1 = 1 - S^v(m). With Z = mW, X = theta Z: N(X - theta) = N(1 - Z) = S^v(m) + 1 and
  N(X + theta) = -N(1 + Z) = S^v(m) - 1. D = 2.
- One orbit: S^v(x) + 1 is irreducible. Its 3-adic Newton polygon is one segment from (0, 0) to (3^v, (3^v - 1)/2): with 6 | m^3 - m, so 18 | S(m); if 2 * 3^(j+1) | a then S(a) = 3a(a^2 - 1) is divisible
  by 2 * 3^(j+2). So 2 * 3^(v+1) | S^v(m) and y = S^v(m)/6 has 3^v | y.
Checked: v = 1, W = (1 - theta^2)/theta (S150's line 1 - theta^2); v = 2, W' above. Prior art: the Chebyshev map T is
conjugate to S by x -> sqrt3 x; the splitting of cyclotomic values is standard.

So at every level A_v holds two lines through 0: the integer tower T^v and the twisted tower S^v. The twisted tower
grows faster (S^v(2) = S^(v-1)(18)): at level 1 it carries the window twins 3, 12, 30 (m = 2, 3, 4); at level 2 its
first value 17442 is already past the window 2809, and m = 3 gives the twin 186588.

## 7. Scorecard

| id | prediction | result | verdict |
|---|---|---|---|
| FORM | holds | 0 failures; quadratic part found | as predicted |
| LIN | a non-trivial direction in [-2, 2]^9 | W' with c(m) = S^2(m); the only one up to Galois, sign, scaling | as predicted; the direction is the twisted tower |
| EW1 | holds at 3, 12, 30, 33 | holds; also at 18 and 45 (level 2) | as predicted |
| EW2 | holds at 18, 45, 72, 333 | holds at all four, in the box | as predicted |
| R | reading | 135, 270, 378, 432 on A_2; 18, 45 on A_1 | every window twin of level >= v is on A_v at v = 1, 2 |
| level hypothesis | "exactly v" chosen | "level >= v" holds at both levels | the pre-registered choice was narrower than needed |

## 8. Mechanism

- The two members of a column are the norms of 1 - Z and 1 + Z (Z = X/theta), two elements with sum 2. A_v is the set
  where these two norms differ by 2. All-deep at level v is "norm from K_v" (up to 3 and the small inert powers), so a
  point of A_v supplies both depths at once; the window then supplies primality (K109).
- At level 1, A_1 is a quadric cone, so every point lies on a line through 0, and each line is a cubic tower.
  At level 2, A_2 has degree 8 and only two lines through 0 in the box (T^2 and S^2); the window twins sit on A_2
  off those lines.
- Inside the window, at both levels, every twin of level >= v has a point. Outside the window, EM failed at level 1
  for 192, 798, ... (S150): the alignment of the two member elements holds where both norms are small against the
  degree, and fails beyond.

## 9. Counterpoints and adjudications

**EW (=>) at v = 1, 2 holds in the box.**
- Counterpoint 1: it holds only in the window; S150 found ten level-1 twins outside the window with no point. So EW
  (=>) is a window statement, and the window is where the twin statement is hardest to supply at growing v.
- Counterpoint 2: below the window, both members of a twin of level >= v are products of split primes of small norm;
  the existence of a point could follow from the count of small elements rather than from a mechanism.
- Adjudication: EW (=>) is MEASURED at v = 1 and 2 (every window twin of level >= v, 0 exceptions, 6 and 8 columns).
  Its mechanism is OPEN; the next test is v = 3 (F_3^2 = 25921) at the next session.

**The manager's level-1 box (no point for 18, 45).**
- Counterpoint: the box was in X coordinates [-30, 30]^3; the point of 18 is X = (12, -40, 20).
- Adjudication: 18 and 45 are on A_1 (`session151a_v1.txt`); the level hypothesis is "level >= v".

**The pre-registered box.** The manager's point has z_0 = 4, outside [-3, 3]; the box was widened in z_0 only. The
eight columns all have points with z_0 in [-6, 6]; their first points have |z_0| <= 5. Which columns also have a
point with |z_0| <= 3 was not separated in this run.

## 10. What it gives, and the filter

- K109 (`deep_window_twin`, PROVED): two numbers whose primes are all +-1 mod N_v, below F_v^2, are a twin column of
  level >= v. With the norm form (prior art) this is EW (<=).
- S3T (written): the twisted tower S^v supplies both depths at every level, a second tower beside T^v.
- EW (=>) MEASURED at v = 1, 2: window twins of level >= v are exactly the window points of A_v with members prime to 3
  (and 5 at v = 1).
- The converging statement: "for every v (or unboundedly many v), A_v has a point with both norms below F_v^2 and prime
  to 3". By EW (<=) it gives a twin column of level >= v at each such v, members at least F_v, which grows; twinUnb follows
  (members of level-v twins are at least F_v). In the construction's terms it is a size question in K_v: an element
  alpha = 1 - Z of O_v with N(alpha) + N(2 - alpha) = +-2 and |N(alpha)|, |N(2 - alpha)| < F_v^2. The degree is 3^v,
  so the geometric mean over the embeddings of |alpha| and of |2 - alpha| is below (F_v^2)^(1/3^v) -> 1: both alpha and
  2 - alpha are close to units in every embedding at once.
- Filter: P2 (the input is an element of the ring and its embedding sizes, not a residue) with P1 (window). Its
  remaining gap at growing v is a size statement about pairs (alpha, 2 - alpha) near the unit lattice. Note: with
  EW (=>), the statement is equivalent to "a window twin of level >= v exists for every v", the target restated; the
  cone gives it a new coordinate (units of K_v), not a new consequence.

## 11. Laws

| law | statement | status |
|---|---|---|
| FORM | D(X) = N(1 - Z) + N(1 + Z) = 2 + 2 sum_(j >= 1) e_(2j)(Z), Z = X/theta_v; lowest part Tr(Z)^2 - Tr(Z^2) | PROVED (written, section 1) |
| LIN | X = m theta W lies on A_v for every m iff e_(2j)(W) = 0 for all j >= 1; then N(X -+ theta) = c(m) +- 1, c odd of degree 3^v | PROVED (written, section 1) |
| S3T | for every v, m: S^v(m) -+ 1 = N(m theta W_v -+ theta), W_v = 1/r, r a root of S^v(x) + 1; 3^v divides S^v(m)/6 | PROVED (written, section 6) |
| K109 | deep_window_twin, cone_window_pair, cone_window_prime | PROVED, kernel `LineSK109Window` (built and audited here, `session151_axioms.txt`) |
| EW (<=) | X in A_v, both norms in (1, F_v^2), prime to 3 (and 5 at v = 1): a twin column of level >= v | PROVED (K109 + splitting, prior art) |
| EW (=>) | every twin column of level >= v with both members below F_v^2 lies on A_v | MEASURED: v = 1 (3, 12, 18, 30, 33, 45) and v = 2 (18, 45, 72, 135, 270, 333, 378, 432), 0 exceptions, boxes as stated |

## 12. Open items

- **Next test: EW (=>) at v = 3**, the window F_3^2 = 25921 in K_3 (degree 27): every twin column of level >= 3 below
  it on A_3. Breaking instance: a window twin of level >= 3 with no point in the stated box or unit-twist set. (Above
  level 2: not run this session, by the brief.)
- The mechanism of EW (=>): why two split members below the window have generators 2 apart. Candidate: the unit
  lattice reaches every pair of small-norm ideals when both norms are below F_v^2 (a covering statement in log space).
- The twisted towers at level v: the families c(m) for other lines on A_v (only two at v = 2 in the box).
- The r-factor band (S148), OWL at k = 2 (S147), EMU (S150): OPEN.

## 13. Files

- `session151a.py` (modes form, lin, v1, box2, twist2, lines) with `session151a_form.txt`, `_lin.txt`, `_v1.txt`,
  `_box2.txt`, `_gens2.txt` (generators of norm p in the box, for the twist mode), `_lines.txt`.
- `proofs/LineSK109Window.lean` (K109), `session151_axioms.txt`.
- Record (S152): the manager rebuilt `LineSK109Window.lean` (exit 0, no messages), added `import LineSK109Window` and
  the three `#print axioms` lines to `LineSAxioms.lean`, and rebuilt it: exit 0, 1413 axiom lines, 0 sorryAx.