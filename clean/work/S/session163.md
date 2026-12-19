# Session 163, line S: idea 26-i, the level-2 analog of the level-1 closed form

Child of S162. The target: the three steps of the level-1 closed form (CE1, CR1) carried to level 2 on the 1918
level-2 twin rows on file. Step 1 is the equation of A_2 in the relative-norm coordinates; step 2 turns it into free
parameters; step 3 writes the members in them. Step 2 off the two recorded loci (sigma = 1, RCR1; sigma a unit, UCN)
is this session's object.

Scripts: `session163a.py` (gate and read, `session163a_out.txt`), `session163b.py` (the fibre over an image,
`session163b_out.txt`), `session163c.py` (the producer forms tried, `session163c_out.txt`). No kernel file.

## 0. Where it stands

- No producer law could be pre-registered. Four forms were tried on the 1334 reading rows, and each one is blocked by
  a named row (section 5). The test on the 584 rows was not run, and nothing of this session was computed on them
  beyond the gate counts.
- What step 2 is at level 2 (section 4, PROVED for every level):
  - The points of A_v over one image (sigma, delta) are the integral points of one curve of genus 1 over K_(v-1)
    (law FG1).
  - At level 1 the same fibres are also genus 1. The closed form there comes from the whole surface A_1 being the
    cone kappa = 0, which unique factorization in Z[omega] parametrizes. It does not come from a fibre.
  - At level 2, kappa is free and the condition of A_2 couples sigma and delta.
- The two-z and three-z cases are two or three integral points on one such curve. Six of the two-point fibres are
  tangent pairs; no three-point fibre lies on one parabola of the pencil through the points at infinity (section 4.4).
- The shadow is a rational multisection of the genus-1 fibration A_2 -> V (section 8). The next test is 38-i, which
  reads the level-1 fibration as the model.

## 1. Record points applied

- session162.md section 12 "Record (S163)" holds:
  - the manager's independent check of LINK and LDF:
    - the level-1 example reproduced;
    - level 2: all 1918 rows, with the four norms on 96 of them;
    - level 3: 41 points, with the norms on 6 of them;
  - what the manager did not check;
  - the commit 5124afb;
  - UQS left OPEN and unrun. UQS reads a given pair, which the table files as Sh5.

## 2. Gate (session163a.py section 1, all 1918 rows, exact in Z[zeta_27])

**Coordinates.** Write zeta = zeta_27. The basis elements c_k with 3 not dividing k have relative trace 0, because
c_k = zeta^k + zeta^-k and the sum of zeta^(k + 9j) over j vanishes. So every Z in O_2 splits as

  Z = z + gbar zeta + g zeta^-1, with z = Z_0 + Z_3 c_3 + Z_6 c_6 in O_1,
  g = Z_1 + Z_2 zeta_9 + Z_4 zeta_9^-1 + Z_5 zeta_9^2 + Z_7 zeta_9^-2 + Z_8 zeta_9^3 in Z[zeta_9]

(law KCI below). From these:

- n = g gbar;
- u = gbar^3 zeta_9 and q = u + ubar;
- m = (u - ubar)/sqrt(-3), with sqrt(-3) = 1 + 2 zeta_9^3.

The relative characteristic polynomial of gamma = Z - z is t^3 - 3n t - q, because gamma^3 = u + ubar + 3 g gbar gamma.

| check | rows failing |
|---|---|
| Z = z + gbar zeta + g zeta^-1 with z in O_1 and g in Z[zeta_9] | 0 |
| RN: sigma = 1 + 3(z^2 - n) and delta = z^3 + 3z - 3nz + q, against (b +- a)/2 from the relative norms | 0 |
| 4n^3 - q^2 = 3m^2 with m in K_1 | 0 |
| A_2: N_1(sigma) + Tr_1(sigma delta#) = 1 | 0 |
| members N_2(1 -+ Z) = 1 -+ (Tr_1(sigma# delta) + N_1(delta)) | 0 |

- **Integrality.**
  - z, g, sigma and delta are integral on every row, and sigma = 1 mod 3 on every row (it is 1 + 3 kappa).
  - m has denominator 3 in the basis 1, c_1, c_2 on 1344 rows. The element sqrt(-3) m = u - ubar is integral.
- **Loci.** sigma = 1 on 18 rows, sigma a unit on 66, z rational on 72.

| pair | rows | distinct (sigma, delta) | with 1 / 2 / 3 distinct z | sigma = 1 | sigma unit | z rational |
|---|---|---|---|---|---|---|
| (107, 109) | 978 | 286 | 204 / 72 / 10 | 18 | 36 | 36 |
| (269, 271) | 356 | 126 | 112 / 14 / 0 | 0 | 24 | 18 |
| (431, 433) | 288 | 108 | 108 / 0 / 0 | 0 | 0 | 0 |
| (809, 811) | 82 | 46 | 46 / 0 / 0 | 0 | 6 | 18 |
| (1619, 1621) | 84 | 32 | 28 / 4 / 0 | 0 | 0 | 0 |
| (1997, 1999) | 42 | 18 | 18 / 0 / 0 | 0 | 0 | 0 |
| (2267, 2269) | 64 | 28 | 28 / 0 / 0 | 0 | 0 | 0 |
| (2591, 2593) | 24 | 12 | 12 / 0 / 0 | 0 | 0 | 0 |

- **Totals.** 656 distinct (sigma, delta): 556 carry one z, 90 carry two and 10 carry three.
- **Instances reproduced.**
  - sigma = (-17, 6, 21), delta = (-8, 3, 7): N_1(sigma) = 109, with z = (0, 0, -1) and (0, 0, 2).
  - sigma = (-17, -24, -12), delta = (-19, -14, -11): N_1(sigma) = 1567, with z = (-4, -2, -1), (-2, -2, 1) and
    (0, 1, 0).
- **The level-1 check.** Z = (21, -9, -24) gives z_0 = 21, sigma = 1 and delta = -18, reproduced in the read at level 1
  through CE1: d = 3, N(beta) = 7, A = 3, and 81 - 63 = 18.

Every fact the brief lists is reproduced.

## 3. The read (session163a_out.txt section 2, in full)

The table covers the 412 distinct (sigma, delta) of the two reading pairs. Each one shows:

- sigma and delta;
- N_1(sigma) and N_1(delta), factored completely;
- kappa = (sigma - 1)/3;
- the number of rows;
- per distinct z: z, n, q, g and m.

In this coordinate g has integer coefficients on every row (no denominators). The table is printed in full in the
output file. What the read shows:

- **The mirror.** Z -> -Z sends (sigma, delta, z, g) to (sigma, -delta, -z, -g), and the image rows come in such
  pairs.
- **The K_1 Galois orbit.** The orbit of 3 permutes the coordinates of sigma, delta and z together.
- **N_1(sigma).** It runs through numbers = 1 mod 3: 1, -17, 19, 37, -53, -71, 73, 109, ... up to -29933.
- **N_1(delta).** It is divisible by 3 on every row, as the S161 law says (3 | N(delta) iff both members are prime
  to 3).
- **Sample rows of (107, 109).**
  - sigma = (-5, -3, -3), delta = (-12, -7, -8): N_1(sigma) = -17 and N_1(delta) = 3^2 * 19; one z = (2, 1, 1), with
    n = (8, 6, 5) and q = (42, 47, 31).
  - sigma = (13, -9, 3), delta = (-6, 4, -4): N_1(sigma) = 37 and N_1(delta) = 2^3 * 3^2; two z, (-2, 1, 0) and
    (3, -2, -1).
  - sigma = (10, -6, -3), delta = (0, -3, 6): N_1(sigma) = -53 and N_1(delta) = 3^3 * 17; two z, (0, -1, 1) and
    (3, 0, 0).
- **No closed shape.** No (sigma, delta) is a function of z alone, and none of g alone.
  - The same sigma carries different z with different n: one example is sigma = (13, -9, 3), with n = (2, -1, 0) and
    (11, -6, -4).
  - The same n occurs over different sigma.

## 4. Step 2 at level 2

### 4.1 The equation of A_2 in (z, g)

- **The members.** The norm from L(zeta_27) to L = Q(zeta_9) of A + B zeta + C zeta^-1 is
  A^3 + B^3 zeta_9 + C^3 zeta_9^-1 - 3ABC. Write C_n(x) = x^3 - 3n x. Then the two relative norms are
  - a = N_rel(1 - Z) = C_n(1 - z) - q,
  - b = N_rel(1 + Z) = C_n(1 + z) + q.

  This is RN in these coordinates and is not re-derived further.
- **A_2.** It reads N_1(a) + N_1(b) = 2, which is N_1(sigma) + Tr_1(sigma delta#) = 1.
- **The form in delta/sigma.** With e_2 the second symmetric function, Tr_1(sigma delta#) = N_1(sigma) e_2(delta/sigma),
  because (delta/sigma)# = delta# sigma / N_1(sigma). So A_2 is

  **N_1(sigma) (1 + e_2(delta/sigma)) = 1.**

  On a unit of norm 1 this is e_2(delta/sigma) = 0: delta/sigma is on the cone of A_1, which is UCN.
- **The two levels compared.**
  - At level 1 the same computation over Q gives sigma = 1 alone, which is kappa = 0, which is z_0^2 = N(g). The
    condition is linear in sigma, and delta is free.
  - At level 2 the condition binds sigma and delta together. It is cubic over Q in the six coordinates of
    (sigma, delta) and of degree 8 in (z, g).

### 4.2 What replaces z_0^2 = N(g), and what replaces unique factorization

- **The norm equation.** Off sigma = 1, the first Kummer equation is
  - z^2 - N_rel(g) = kappa, with N_rel the norm from L = Q(zeta_9) to K_1.
  - For given (z, kappa) it is a norm equation in L/K_1. L/K_1 is a CM extension of relative unit rank 0, and Z[zeta_9]
    is a PID. So g is fixed by the factorization of z^2 - kappa in O_1, up to:
    - the roots of unity +-zeta_9^j;
    - for each prime of K_1 that splits in L and divides z^2 - kappa, the choice of which of its two primes above
      goes into g.
  - Primes of K_1 that stay inert in L must divide z^2 - kappa to even exponent. This is what replaces unique
    factorization.
- **The two levels compared.**
  - At kappa = 0 every admissible choice has the square shape d eps beta^2. That is the level-1 step and RCR1.
  - At kappa != 0, z^2 - kappa has no square shape. g = lambda beta^2 holds exactly when n is a square in O_1, which
    happens on 176 of the 1334 reading rows (T4 in section 5).
- **The second equation.** The level-2 condition then needs the second Kummer equation as well:

  Tr_rel(zeta_9 gbar^3) = q(z) := delta + 2z^3 - (sigma + 2) z,

  with (sigma, delta) on V = {N_1(sigma) + Tr_1(sigma delta#) = 1}. At level 1 this equation only defines delta. At
  level 2, with the image fixed, both equations bind, and together they cut a curve.

### 4.3 The fibre over an image is a curve of genus 1 (FG1, PROVED for every level)

- **The pencil, written as a map.** Fix (sigma, delta) with a = sigma - delta and b = sigma + delta both nonzero. The
  points over it are the Y in O_2 \ O_1 whose relative characteristic polynomial is

  g_z(Y) = h(Y) - 3z(Y^2 - 1), with h(Y) = Y^3 + (sigma - 1)Y - delta and z in O_1.

  Equivalently, phi(Y) = h(Y) / (3(Y^2 - 1)) lies in K_1. The values g_z(1) = a and g_z(-1) = -b do not depend on z.
  This is RN with the image fixed. What the pencil adds to RN is the map phi, of degree 3 from the Y-line to the
  z-line.
- **Ramification of phi.**
  - Its poles are Y = 1, -1 and infinity, all simple, because h(+-1) is a or -b and neither is 0. So phi is
    unramified over z = infinity.
  - Its critical points are the roots of Y^4 - (sigma + 2)Y^2 + 2 delta Y - (sigma - 1), four of them (2 * 3 - 2).
  - The branch values are the roots of the discriminant of g_z in Y, which is 27 F(z), where

    F(z) = 4n^3 - q^2 = 12 z^4 - 4 delta z^3 + (3 kappa^2 - 18 kappa - 9) z^2 + 6 (1 + kappa) delta z - (4 kappa^3 + delta^2),

    with n = z^2 - kappa and q = q(z). Its leading terms in z^6 cancel.
- **The genus.**
  - When F is squarefree, the four branch points are distinct and each has transposition monodromy. The Galois closure
    of phi (group S_3, degree 6) then has genus 1 by Riemann-Hurwitz: 2g - 2 = 6(-2) + 4 * 3.
  - Its quotient by A_3 is E: 3m^2 = F(z), a quartic of genus 1. E has two K_1-points at infinity, m/z^2 = +-2.
  - The cover C -> E of degree 3 is unramified, because every inertia group is generated by a transposition, which
    lies outside A_3.
- **The fibre.** The points of A_2 over (sigma, delta) are the integral K_1-points of the twist C_(sigma,delta) of this
  closure by K_2/K_1. Here Y sits in K_2 and z = phi(Y) in K_1, and m and g come from Y through the Kummer equations
  above. So the fibre is the set of integral points of a genus-1 curve over K_1, and it is finite (Siegel).
- **On file.** F(z) = 3m^2 holds on 1334 of 1334 reading rows, and F is squarefree on all 412 reading images
  (session163b.py).
- **Level-free.** Replace K_1, L = Q(zeta_9) and zeta_27 by K_(v-1), Q(zeta_(3^v)) and zeta_(3^(v+1)). Every step
  holds as written. At v = 1 (over Q, with sigma = 1) the fibres over delta are genus 1 as well, so the level-1 surface
  A_1 is the cone kappa = 0 fibred in genus-1 curves over the delta-line.

### 4.4 The two-z and three-z cases

- **What they are.** They are two or three integral points on one curve C_(sigma,delta), and so on E.
- **The test on E (session163b.py).** Take the parabolas m = e z^2 + b z + c with e = +-2. These pass through both
  points at infinity in the limit. Each one meets E in three finite points that sum, in the group with the point at
  infinity as origin, to a fixed divisor class. For every two points of a multi-point fibre, the third point of each
  parabola through them was computed: 232 chords, 86 two-point fibres and 10 three-point fibres.
  - Integral third points: 10 of 232. Six of these are the point itself (a tangent). Four are new values not on file.
  - **The tangent pairs.** These are the six images with N_1(sigma) = -53, the K_1 orbit of sigma = (10, -6, -3) with
    its mirrors.
    - Their two points are z = +-(3, 0, 0) and z_1 (the first being (0, -1, 1)).
    - The parabola through both is tangent at z_1. So 2P_1 + P_2 is the divisor at infinity of that parabola.
  - **The four new values.** z_3 = (6, -1, -5) and its mirror over (107, 109), sigma = (4, 3, 0); and z_3 =
    (1, 3, -13) and its mirror over (269, 271), sigma = (19, -15, 6). Whether they lift to O_2 was not tested, by the
    rule of no new points.
  - **The three-point fibres.** In no three-point fibre does the third point of a chord through two of them equal the
    third z. So the three points never lie on one parabola of the pencil.

  This part is MEASURED on the reading rows.

## 5. The producer forms tried, and the row that blocks each (session163c.py)

| form | rows it can give (of 1334) | rows it cannot give | first row it cannot give (Z in basis 1, c_1 .. c_8) |
|---|---|---|---|
| T1: the relative CE1 template (z, g) = d (N_rel beta, eps beta^2), so sigma = 1 (RCR1) | 18 | 1316 | (-4, -2, 0, 0, 3, 2, -1, -3, -3) |
| T2: the unit template, sigma a unit, delta/sigma on the cone of A_1 (UCN) | 60 | 1274 | (-4, -2, 0, 0, 3, 2, -1, -3, -3) |
| T3: the image from a point of A_1 with Galois and unit twists, and the lift as a function of the image | 804 (images with one z on file) | 530 | (-4, -2, 2, 2, -1, 1, 2, -2, -3) |
| T4: the level-1 shape with an offset, g = lambda beta^2 (n a square in O_1) | 176 | 1158 | (-4, -2, 0, 0, 3, 2, -1, -3, -3) |

**The blocking rows in full.**

- T1, T2 and T4 are blocked by the same row. It is the first row of the file:
  - pair (107, 109), N(1 - Z) = -107, N(1 + Z) = 109, Z = (-4, -2, 0, 0, 3, 2, -1, -3, -3);
  - z = (-4, 0, -1), g = -2 + 3 zeta_9 - zeta_9^2 - 3 zeta_9^3 + 3 zeta_9^4 - 3 zeta_9^5;
  - sigma = (-14, 42, -3), delta = (-48, 5, -26), N_1(sigma) = -29933.

  sigma is not 1 and not a unit, and n is not a square in O_1.
- T3 is first blocked by a row over a two-z image:
  - pair (107, 109), Z = (-4, -2, 2, 2, -1, 1, 2, -2, -3);
  - z = (-4, 2, 2), g = -2 + 4 zeta_9 + 2 zeta_9^2 - 3 zeta_9^3 + 2 zeta_9^4 + zeta_9^5;
  - sigma = (7, -12, -9), delta = (-17, 1, 3), N_1(sigma) = -4517.

  The image carrying three z is sigma = (-17, -24, -12), delta = (-19, -14, -11). Its five rows are printed in full in
  session163c_out.txt.

**Why each form fails.**

- **T1 and T2.** They are the recorded loci and give exactly the rows on them.
- **T3.** As a map to images it is complete on the reading pairs, and that completeness is a tautology. K_1 has class
  number 1 and the primes above p are Galois conjugates, so every pair of generators (a, b) is (eps tau(1 - x),
  eps' tau'(1 + x)) for the A_1 point x of the pair; both reading pairs have one on file. But it stops at the lift.
  - The fibre over the image is a genus-1 curve (FG1), so its points are not a function of the image.
  - For the lift to be a rational map from free parameters, it would have to factor through a rational multisection,
    and no form for one is in hand.
- **T4.** It does not land on A_2 by itself: it is the shape, not a producer. It shows how far the level-1 square shape
  reaches, which is 176 rows.

**Forms ruled out by the brief.** Lines, conics, towers and the cones are on the record.

**Conclusion.** The read gives no law of the producer form (free parameters, a map onto A_2, the members as a form)
that could be pre-registered. By the brief, the test is not replaced by another one.

## 6. The test on the 584 rows

Not run: no law was pre-registered. Nothing of this session was computed on the six test pairs beyond the gate
counts of section 2. session163b.py and session163c.py read only the 1334 reading rows.

## 7. Laws

Kernel status: K50-K109 decide none of these. They are statements in O_v and K_v, outside the kernel's tools, and no
step of the twin argument.

- **KCI.** At every level v >= 1, every Z in O_v is z + gbar zeta + g zeta^-1, where z is in O_(v-1), g is in
  Z[zeta_(3^v)] and zeta = zeta_(3^(v+1)).
  - The coefficients of g are the coordinates of Z on the c_k with 3 not dividing k, so there are no denominators.
  - PROVED: the c_k with 3 not dividing k have relative trace 0 and pair off as written.
  - Gate: 1918 of 1918.
- **A2E.** A_v is N_(v-1)(sigma) (1 + e_2(delta/sigma)) = 1, where (sigma, delta) is the image and e_2 is taken in
  K_(v-1).
  - PROVED: Tr(sigma delta#) = N(sigma) e_2(delta/sigma).
  - At norm 1 it is UCN.
- **FG1.** Over an image (sigma, delta) with F squarefree, the points of A_v are the integral K_(v-1)-points of a
  genus-1 curve C_(sigma,delta).
  - C is the twist by K_v/K_(v-1) of the Galois closure of phi(Y) = (Y^3 + (sigma - 1)Y - delta) / (3(Y^2 - 1)).
  - It is an unramified cyclic cubic cover of E: 3m^2 = F(z), and E has two K_(v-1)-points at infinity.
  - PROVED for every v (section 4.3). On file: F squarefree on 412 of 412 reading images; F(z) = 3m^2 on 1334 of 1334
    reading rows.
  - Prior art: Riemann-Hurwitz for the Galois closure of a degree-3 map; Siegel for the finiteness of integral points.
- **The two-z and three-z cases.** MEASURED on the 1334 reading rows: 96 multi-point images (86 with two points and
  10 with three) and 232 chords.
  - Six two-point images are tangent pairs: 2P_1 + P_2 is the divisor at infinity of a parabola with e = +-2.
  - No three-point image has its points on one parabola.

**Respected.** SNF, SNF', RCW, MAP (S154); LXP (S156); UCN-3 (S157); LPP (S161); CPR and CW2 (S153).
- T3 uses Galois twists precisely because of LPP: the image class differs from the lower class.
- Nothing here claims that the image is a unit multiple of a lower point in the same class.

## 8. Mechanism, shadow, next test

**Mechanism.**

- **Level 1.** The condition of A_1 is one linear condition, sigma = 1, which is kappa = 0. Its solution set is a cone,
  and unique factorization in Z[omega] parametrizes the cone. Each fibre over a member offset delta is a genus-1 curve,
  but the parameters (d, beta) run over the whole cone at once. That is why the member is a polynomial in them (CR1).
- **Level 2.** The condition is N_1(sigma)(1 + e_2(delta/sigma)) = 1. It is not on kappa alone, so the cone is gone.
  - The fibre over each image is again a genus-1 curve: 1 to 3 integral points on file, finitely many in all.
  - The total space is the degree-8 hypersurface over the cubic V.
- **What failed.** The step that failed is the rational covering of the total space. A free-parameter producer is a
  rational variety mapping onto A_2. Through V it must pick fibre points by a rational multisection of the genus-1
  fibration, and none is in hand.

**The shadow (unstick form).** It is written into unstick_S.md section 38.

- **The object.** The genus-1 fibration A_v -> V_v, with fibres C_(sigma,delta).
- **The blocker.** The blocker is the outline of a rational multisection: a rational family W with maps W -> V and
  W -> A_2 that are compatible and whose image meets the fibres carrying twin rows. At level 1, W is the CE1 plane of
  (d, beta).

**Next test: 38-i, the model read at level 1.**

- Take the level-1 fibres C_delta, with delta the member offset, and the A_1 points on file that share a pair (for
  example the points of (17, 19) in the level-1 table).
- Pre-register: two A_1 points of one pair are related on C_delta by the parabola relation (a chord or a tangent with
  e = +-2).
- Breaking instance: two points of one pair whose chord's third point is neither of them nor integral.
- Whether K50-K109 decide it: they do not.
- This statement is structural, about the group law on the fibre. It can fail, and it says whether the CE1 multisection
  is the group law on the fibre. If it is, the level-2 multisection is sought in the same form on the reading
  images, through the tangent family of N_1(sigma) = -53.

## 9. Record (S164)

- The manager checked session 163 independently, with 80-digit complex arithmetic on all 1918 twin rows.
  - Zero failures for: KCI; a = C_n(1 - z) - q and b = C_n(1 + z) + q; 4n^3 - q^2 = 3m^2; F(z) = 3m^2.
  - Confirmed symbolically: the identity 4n^3 - q^2 = F(z) and the critical-point quartic
    Y^4 - (sigma + 2)Y^2 + 2 delta Y - (sigma - 1).
  - m is integral on 574 rows and has denominator 3 on 1344.
  - F is squarefree on all 656 images (session 163 checked the 412 reading images).
  - Reading rows:
    - sigma = 1 on 18, sigma a unit on 60, n a square in O_1 on 176;
    - 804 rows lie over a one-z image and 530 over a multi-z image;
    - the first row and the three sample images of section 3 reproduced.
  - Chords on the reading pairs: 86 two-point and 10 three-point images, 232 chords, 10 integral third points. Of these,
    6 are tangencies (the six images with N_1(sigma) = -53) and 4 are new.
- Not checked by the manager:
  - the written proof of FG1 beyond the genus count and the identity (the twist statement and the finiteness);
  - the content of T3 beyond its row counts;
  - the text changes in STATE.md, TREE.md and line_S_construction.md.
  - The manager read unstick_S.md section 38.
- What the manager's check adds: the four new third points lift. Each z_3 gives three integral Z (the relative
  conjugates) carrying the members of its pair. They are points of A_2 outside the box of the file.
  - Over sigma = (4, 3, 0), delta = (-3, 2, 4), z = (6, -1, -5), with N_2(1 - Z) = -107 and N_2(1 + Z) = 109:
    - Z = (6, -6, 4, -1, -1, 4, -5, 6, -4);
    - Z = (6, 2, -6, -1, 5, 1, -5, -2, 6);
    - Z = (6, 4, 2, -1, -4, -5, -5, -4, -2).
  - Over sigma = (19, -15, 6), delta = (-8, 4, -3), z = (-1, -3, 13), with N_2(1 - Z) = 271 and N_2(1 + Z) = -269:
    - Z = (-1, -6, -10, -3, 12, 19, 13, 2, -4);
    - Z = (-1, 2, -2, -3, 7, -12, 13, -12, 6);
    - Z = (-1, 4, 12, -3, -19, -7, 13, 10, -2).
  - The mirrors -Z lie over the mirror images.
- Session 163 is committed and pushed (b2c9693). No kernel file, so no build and no axiom audit.
