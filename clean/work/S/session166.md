# Session 166, line S: the goal test, the window points of A_v against the lattice O_v

Child of S165 (`session165.md`).

The converging statement asks for a window point of A_v at unboundedly many v. Sessions 152 to 165 were aimed at it.
This session tests the goal itself: how many points of A_v the window can hold, level by level, if O_v were a generic
lattice of its covolume. The test is a check on the goal. The steps of the argument stay as they are.

Section 3 (the pre-registration) was written to this file before any computation. The other sections were written
after.

Scripts and their outputs:
- `session166a.py`: the gate and the complete level-1 count. Output `session166a_out.txt`.
- `session166b.py`: the estimate at v = 1..5 (volume bound, saddle point, local factors). Output `session166b_out.txt`.

No kernel file. No general step of the twin argument was proved. WCV and DSC below are statements about volumes and
discriminants of O_v.

## 0. Where it stands

**The goal test, as pre-registered: AGAINST the converging statement as a generic expectation, from v = 5 on.**
- WCV (PROVED inequality, constant COMPUTED). The window region W_v has volume at most
  X_v^(2s) m(s, s)^(3^v) for every admissible s, with m(s, s) >= 12.296 (its minimum, at s = 0.7058). The covolume of
  O_v is 3^((3^v (2v + 1) - 1)/4).
  - So Vol(W_v)/covol(O_v) <= e^(-103.5) at v = 5.
  - The sum of Vol(W_v)/covol(O_v) over all v >= 5 is below 1.1 * 10^(-45).
  - The per-embedding size of the region tends to 12.30. The per-embedding spacing of the lattice is 3^((2v+1)/4), which
    grows without bound. The two cross at v* = 4.07.
- Through the lattice-point step (HEURISTIC), a generic lattice of O_v's covolume holds no point of W_v at any level
  v >= 5, with or without the condition a + b = 2. The expected number of twin window points per window twin is
  2 * 10^(-53) at v = 5, against 61 window twins there.
- Level-1 gate: passed within the pre-registered factor 10.
  - The complete count (19 window points up to Galois and mirror, the same at N(beta) <= 10^4 and 10^6) against
    E_1 = 21.9.
  - The twin mean (1.67 per twin) against e_1 = 13.9, a factor of 8.4.
- No contradiction with the record at v = 1, 2, 3 (e_v = 14, 1.3 * 10^4, 1.6 * 10^7 per twin). At v = 4 the estimate
  is about one window point in all (E_4 = 1.2): undecided, near the crossover.
- What a volume does not see: points with members of absolute value 1 or 3 exist in the window at every level. Examples
  are Z = 0 and the tower point k = 1 (LTW), both with members (1, 1). So O_v is not generic there. A twin window point
  at v >= 5 must come from such structure. On the record every structure either leaves the window (towers, LTW, C20)
  or stops by v = 4 (short forms LSF6, unit steering LST, descent LDS4).
- Consequence:
  - EW (=>) for every level is expected to fail at v = 5 unless a structure supplies the 61 points. It stays OPEN, with
    the goal test against it.
  - The converging statement stays OPEN, with the goal test against it.
  - windowFree (K87) and every rung of the chain are untouched. The window twin counts 6, 8, 14, 26, 61 grow.
- Next statement (section 6): bandOpen, the band analog of windowFree read through the deep teeth: at every level an
  aligned column of the band (F_v^2, F_v^3) lies off every deep tooth. It needs no point of A_v. It is the owner's
  third direction: the two legs align beyond the window (K108), and the certificate there is the band's (K107 with TT).

## 1. Record points applied

- `session165.md` section 9, "Record (S166)", holds:
  - the manager's independent check of S165: the fibre test on all eight pairs, the classes, the nine planes, the box
    [-5, 5]^6;
  - what was not checked;
  - idea 40-i, answered by the manager on the reading pairs (12 lines, D nonzero at four values each, no producer line).
    It is not rerun here.
- The one D value of the gate is in section 2.

## 2. Gate (`session166a.py` sections 1 to 4)

| fact | brief | computed | verdict |
|---|---|---|---|
| F_v^2, v = 1..5 | 289, 2809, 25921, 235225, 2122849 | same (F_v = 6 * 3^v - 1 = 17, 53, 161, 485, 1457) | holds |
| disc O_v | 3^4, 3^22, 3^94 at v = 1, 2, 3 | disc(T^v(x) + 1) = 3^4, 3^22, 3^94, each polynomial irreducible | holds |
| window twins of level >= v | 6, 8, 14, 26 at v = 1..4 | 6, 8, 14, 26; and 61 at v = 5 (listed in section 4) | holds |
| D on the class-14 line, z = (2, -2, -1) + lambda (-1, 1, -2), lambda = 2 | 144828 | z = (0, 0, -5): N_1(a) = 629911, N_1(b) = -485081, D = 144828 | holds |

The gate on the class-14 line uses the plane coordinates of S165 (beta = 2 - zeta^2 + zeta^4 - zeta^5, t = -1). The
two points on file are reproduced first: members (-107, 109) at z = (1, -1, -3) and (271, -269) at z = (2, -2, -1).

**DSC (PROVED, every v).** disc O_v = 3^((n(2v + 1) - 1)/2), n = 3^v, so covol O_v = 3^((n(2v + 1) - 1)/4).
- O_v = Z[theta_v] is the ring of integers of K_v = Q(zeta_(3^(v+1)))^+. Prior art: Washington, Prop. 2.16.
- The conductor-discriminant formula: disc K_v is the product of the conductors of the even Dirichlet characters
  mod 3^(v+1).
  - (Z/3^(v+1))*/{+-1} is cyclic of order 3^v, so the even characters are the characters of order dividing 3^v.
  - A character of order 3^j (j >= 1) is trivial on 1 + 3^(j+1)Z, because the subgroup of index 3^j contains the
    subgroup of order 3^(v-j). It is not trivial mod 3^j, because (Z/3^j)* has order 2 * 3^(j-1). So its conductor
    is 3^(j+1).
  - There are phi(3^j) = 2 * 3^(j-1) such characters.
- So the exponent is E(v) = Sum_(j=1..v) 2 * 3^(j-1) (j + 1).
- E(0) = 0 = (1 - 1)/2, and E(v) - E(v - 1) = 2 * 3^(v-1)(v + 1) = (3^v (2v + 1) - 3^(v-1)(2v - 1))/2. So
  E(v) = (3^v (2v + 1) - 1)/2 for every v.
- Checked: the sum matches the formula at v = 1..5 (4, 22, 94, 364, 1336), and the discriminant of T^v(x) + 1 matches
  at v = 1, 2, 3.
- Prior art: the conductor-discriminant formula (Washington, Thm. 3.11).

## 3. Pre-registration (written before any computation)

**Words.** n = 3^v. O_v = Z[theta_v], theta_v = 2 cos(2 pi / 3^(v+1)), the ring of integers of K_v = Q(zeta_(3^(v+1)))^+.
For Z in O_v the members are a = N(1 - Z), b = N(1 + Z). A_v is a + b = 2. X_v = F_v^2, F_v = 6 * 3^v - 1.
- A window point of A_v: Z in O_v with a + b = 2 and |a|, |b| <= X_v.
- A twin window point: a window point whose members are -p, p + 2 (or p + 2, -p) for a window twin (p, p + 2) of
  level >= v, that is 2 * 3^(v+1) | p + 1, p + 2 <= X_v, both prime. By EW (<=) (K109 `deep_window_twin`) these are
  exactly the window points with both |members| in (1, X_v) and prime to 3. The converging statement asks for these.
- Counts are given up to the Galois group (order n) and the mirror Z -> -Z: a generic orbit has 2n elements.

**Do K50-K109 decide it?** No. The kernel holds EW (<=) (K109) and windowFree (K87); it says nothing about how many
points of O_v lie in a region of R^n.

### 3.1 (i) The region and the measure

- Under the n real embeddings O_v is a lattice in R^n with covolume sqrt(disc O_v).
- The window region: W_v = {x in R^n : |prod (1 - x_i)| <= X_v, |prod (1 + x_i)| <= X_v}. It is not a box: it has
  spikes toward x_i = +-1 that carry the towers.
- Its volume V_v = Vol(W_v).
- The hypersurface H = {f(x) = 0}, f(x) = prod (1 - x_i) + prod (1 + x_i) - 2.
- The measure of the window part of H: J_v = Integral over W_v of delta(f(x)) dx. Writing rho(a, b) for the density
  of the image of Lebesgue measure under x -> (a, b) = (prod (1 - x_i), prod (1 + x_i)), J_v = Integral rho(a, 2 - a) da
  over |a|, |2 - a| <= X_v, and j_v(a) = rho(a, 2 - a) is the density of H's measure along the members.

### 3.2 (ii) From the measure to a number of lattice points

- Exact (to be PROVED in section 4):
  - covol O_v = 3^((n(2v + 1) - 1)/4) (the discriminant formula of the gate);
  - the Mellin identity: Integral over R^n of |a|^(-s) |b|^(-t) dx = m(s, t)^n, where
    m(s, t) = 2^(1 - s - t) [B(1 - s, 1 - t) + B(1 - s, s + t - 1) + B(1 - t, s + t - 1)], for s, t < 1 < s + t;
  - the volume bound (Rankin): V_v <= X_v^(s + t) m(s, t)^n for every admissible (s, t);
  - window points of A_v are lattice points of W_v (an inclusion).
- COMPUTED (numerical, stated with its method):
  - j_v(a) by the saddle point of the two-variable inverse Laplace transform of m^n (local central limit theorem for
    the tilted measure; error O(1/n)); at v = 1 also exactly, as a two-dimensional integral over the cone;
  - the local factors at 2 and 3: c_q = q^(2K) P((a, b) = (a_0, b_0) mod q^K) for Z uniform mod q^K, by full
    enumeration (v = 1, 2) or sampling (v = 3, 4, 5), K stated in the output.
- HEURISTIC (this is the lattice-point step, and it is not proved):
  - the number of Z in O_v with (a, b) = (a_0, b_0) is S(a_0, b_0) rho(a_0, b_0) / covol, with S the product of
    local factors (Hardy-Littlewood form for two equations);
  - the local factor at a gear 5 <= l < F_v not dividing a_0 b_0, with residue degree f in K_v, is
    (l/(l - 1))^2 (1 - 2 l^(-f))^(n/f); at p and p + 2 (degree 1) it is n each; the product is cut at F_v (a
    window member coprime to the gears below F_v is prime, which is the machine's own window rule);
  - for the count of all window points the factor at l >= 5 is the average over the line, 1 - 1/(l - 1)^2.
- The estimates:
  - E_v (all window points, up to Galois and mirror) = S_v J_v / (2n covol), S_v = c_2 c_3 prod_(l >= 5)
    (1 - 1/(l - 1)^2) with the single-equation factors c_q = q^K P(a + b = 2 mod q^K);
  - e_v(p) (twin window points of the pair (p, p + 2), up to Galois and mirror)
    = 2 S_tw(p) j_v(-p) / (2n covol), S_tw = c_2 c_3 n^2 prod_(5 <= l < F_v, l != p, p + 2) c_l, the factor 2 for the
    two orientations (a, b) = (-p, p + 2), (p + 2, -p);
  - e_v = the mean of e_v(p) over the window twins of level >= v;
  - U_v = the upper estimate: the Rankin bound on V_v / covol, which bounds the generic number of lattice points in
    the whole window region, with no condition a + b = 2.

### 3.3 (iii) The level-1 gate

- The complete count at level 1 is read from CE1 / CR1 (S153): every point of A_1 is d (N(beta), eps beta^2), and on
  its ruling c(d) = A d^3 - 3 N(beta) d with a = 1 + c, b = 1 - c. The window is |c| <= 288.
- Completeness: |c| >= |d| when c != 0 bounds d by 288. N(beta) is not bounded by an elementary argument: for fixed
  (d, c) the condition is an integral point on a curve of genus >= 1 (A = F(beta)^2 or 3 G(beta)^2 with
  F^2 + 3 G^2 = 4 N^3). So completeness is not known, and the count is given at two box sizes, N(beta) <= 10^4 and
  N(beta) <= 10^6. If the two counts differ, that is reported as it stands.
- The gate compares, at level 1:
  - the count of all window points (up to Galois and mirror) with E_1;
  - the count per window twin (the six twins of level >= 1) with e_1(p), twin by twin and on the mean.
- **The method is rejected at level 1 if either ratio (estimate / count, on the total and on the twin mean) lies
  outside [1/10, 10].** If it is rejected at level 1, the levels 2 to 5 are reported but carry no verdict.

### 3.4 (iv) What counts for and against the converging statement

- The record at v = 1, 2, 3: every window twin of level >= v is a point of A_v (EW (=>), exact at v = 3 for all 14).
  **The method contradicts the record at level v in {1, 2, 3} if e_v < 0.1**, and is then rejected at that level.
- v = 4: no point was found in sessions 158 to 160, but the searches were not complete. No value of e_4 contradicts
  the record.
- **Against the converging statement** (as a generic expectation): U_5 < 10^(-6) and e_5 < 10^(-6), and the formula in
  v gives log U_v -> -infinity, so that the expected number of twin window points at all levels v >= 5 together is
  below 10^(-6). Then a twin window point at unboundedly many v can only come from structure that a volume does not
  see (section 5).
- **For the converging statement**: e_4 >= 1 and e_5 >= 1, with e_v not decreasing in v.
- Anything else: undecided at that level, reported as it stands.
- The prediction I write before computing: the per-embedding scale of O_v, covol^(1/n) ~ 3^((2v + 1)/4), grows without
  bound, while the per-embedding size of W_v, (X_v^(s+t) m^n)^(1/n), tends to a constant. So I predict the outcome
  "against" from v = 5 on, e_v >= 0.1 at v = 1, 2, 3 (no contradiction with the record), and v = 4 near the crossover.
  This can fail: e_3 < 0.1 (the method contradicts the record), or e_5 >= 10^(-6).

### 3.5 Apart from the goal test

- Structural predictions only, each with its breaking instance, are in section 6 (the next statement).
- The frame facts of the gate (F_v^2, disc O_v, the window twin counts, one D value on the class-14 line) are checks
  of the brief's numbers.

## 4. The goal test: results (`session166a.py` section 5, `session166b.py`)

### 4.1 The complete level-1 count

- Method: CE1 / CR1. For every primitive beta in Z[omega] with N(beta) <= B, a prefilter keeps the beta with
  min(F^2, 3G^2) <= 3N + 288 (beta^3 = a + b omega, F = a + b, G = a - b). For each of the six eps, A is read from the
  exact members at d = 1 and checked to be F^2 or 3G^2 (CR1, 0 failures). Every d with |A d^3 - 3N d| <= 288 is kept,
  and the members of every kept point are recomputed exactly (a + b = 2, a = 1 + c, 0 failures).
- Completeness: |c| >= |d| bounds d. N(beta) is unbounded a priori (section 3.3), so completeness is OPEN. The count
  is the same at the two box sizes:
  - N(beta) <= 10^4: 66 beta pass the prefilter, giving 19 window points up to Galois and mirror (the origin
    included);
  - N(beta) <= 10^6: 72 beta pass, giving the same 19 points.
- Every window point of A_1, up to Galois and mirror (a = N(1 - Z), b = N(1 + Z), Z in the basis 1, c_1, c_2):

| Z | a | b | beta | N(beta) | d | type | A | twin |
|---|---|---|---|---|---|---|---|---|
| (0, 0, 0) | 1 | 1 | - | 0 | 0 | - | 0 | |
| (-1, -1, 0) | 1 | 1 | (-1, -1) | 1 | 1 | S | 3 | |
| (-2, -2, -2) | -1 | 3 | (-1, -1) | 1 | 2 | T | 1 | |
| (-1, -1, -1) | 3 | -1 | (-1, -1) | 1 | 1 | T | 1 | |
| (-21, -24, -15) | -17 | 19 | (-5, -4) | 21 | 1 | T | 81 | (17, 19) |
| (-14, -16, -10) | 19 | -17 | (-3, -1) | 7 | 2 | S | 3 | (17, 19) |
| (-7, -8, -5) | 19 | -17 | (-3, -1) | 7 | 1 | S | 3 | (17, 19) |
| (-3, -3, -3) | -17 | 19 | (-2, -1) | 3 | 1 | S | 27 | (17, 19) |
| (-2, -2, 0) | -17 | 19 | (-1, -1) | 1 | 2 | S | 3 | (17, 19) |
| (-103, -117, -77) | -51 | 53 | (-11, -9) | 103 | 1 | T | 361 | |
| (-4, -4, -4) | -51 | 53 | (-1, -1) | 1 | 4 | T | 1 | |
| (-3, -3, 0) | -71 | 73 | (-2, -1) | 3 | 1 | T | 81 | (71, 73) |
| (-28, -32, -20) | -107 | 109 | (-3, -1) | 7 | 4 | S | 3 | (107, 109) |
| (-5, -5, -5) | -109 | 111 | (-1, -1) | 1 | 5 | T | 1 | |
| (-4, -4, 0) | -179 | 181 | (-1, -1) | 1 | 4 | S | 3 | (179, 181) |
| (-6, -6, -6) | -197 | 199 | (-2, -1) | 3 | 2 | S | 27 | (197, 199) |
| (-31, -35, -24) | -267 | 269 | (-6, -5) | 31 | 1 | T | 361 | |
| (-7, -8, -3) | -267 | 269 | (-3, -2) | 7 | 1 | T | 289 | |
| (-35, -40, -25) | -269 | 271 | (-3, -1) | 7 | 5 | S | 3 | (269, 271) |

- By twin: (17, 19) 5 points; (71, 73), (107, 109), (179, 181), (197, 199), (269, 271) 1 point each. 10 twin points,
  mean 1.67 per window twin.
- 4 of the 19 have a member of absolute value 1 or 3: the origin, the S-ruling point with members (1, 1), and the
  T-ruling points with members (-1, 3) and (3, -1). The other 5 non-twin points have a composite member
  (51 = 3 * 17, 111 = 3 * 37, 267 = 3 * 89).

### 4.2 The exact parts

- **Mellin identity (PROVED).** By Tonelli, Integral over R^n of |a|^(-s)|b|^(-t) dx = (Integral over R of
  |1 - x|^(-s)|1 + x|^(-t) dx)^n = m(s, t)^n. On (-1, 1), x = 2y - 1 gives 2^(1-s-t) B(1 - t, 1 - s). On (1, inf),
  x = 1 + 2r gives 2^(1-s-t) B(1 - s, s + t - 1). On (-inf, -1) the same with s and t exchanged. The integral is finite
  exactly when s, t < 1 < s + t.
- **WCV (PROVED inequality).** 1[|a| <= X] 1[|b| <= X] <= (X/|a|)^s (X/|b|)^t, so V_v <= X_v^(s+t) m(s, t)^n for every
  admissible (s, t). With DSC:
  - ln(V_v / covol_v) <= 3^v (ln m(s, s) - (2v + 1) ln 3 / 4) + 2s ln X_v + (ln 3)/4.
  - At s = s_0 = 0.70584 (the minimum of m(s, s), COMPUTED at 30 digits: m = 12.2963, ln m = 2.50930) the bracket is
    negative for every v >= 5, since (2v + 1) ln 3 / 4 >= 3.0212 there. It falls by 0.549 per level, while
    2 s_0 ln X_v grows by 3.10 per level.
  - So ln(V_v / covol_v) <= -103.5 at v = 5, -749.7 at v = 6, -3495 at v = 7, and it tends to -infinity.
  - The sum over v >= 5 is below 1.1 * 10^(-45).
  - The crossover of the per-embedding sizes is v* = (4 ln m_min / ln 3 - 1)/2 = 4.068.
- The inclusion "window points of A_v are lattice points of W_v" is exact. So the generic number of window points of
  A_v at all levels v >= 5 together is below 1.1 * 10^(-45), with no local factor and no saddle point in the bound.
  The step from volume to lattice points is the HEURISTIC step.

### 4.3 The table (v = 1..5)

| v | n | F_v^2 | window twins of level >= v | ln(V bound / covol) | ln J_v | ln covol | E_v: window points / (Gal x mirror) | e_v: per window twin (mean; min, max) |
|---|---|---|---|---|---|---|---|---|
| 1 | 3 | 289 | 6 | 12.79 | 4.645 (exact) | 2.197 | 21.9 | 13.9 (5.88, 37.5) |
| 2 | 9 | 2809 | 8 | 21.30 | 19.25 | 12.08 | 1870 | 1.31 * 10^4 (4.52 * 10^3, 3.76 * 10^4) |
| 3 | 27 | 25921 | 14 | 30.23 | 64.35 | 51.63 | 4.65 * 10^5 | 1.60 * 10^7 (6.16 * 10^6, 4.70 * 10^7) |
| 4 | 81 | 235225 | 26 | 20.65 | 199.7 | 199.9 | 1.22 | 124 (61.0, 414) |
| 5 | 243 | 2122849 | 61 | -103.6 | 606.1 | 733.9 | 4.1 * 10^(-56) | 2.1 * 10^(-53) (9.8 * 10^(-54), 9.9 * 10^(-53)) |

- The 61 window twins of level >= 5 (p, p + 2):
  (42281, 42283), (64151, 64153), (81647, 81649), (102059, 102061), (139967, 139969), (176417, 176419),
  (183707, 183709), (212867, 212869), (231821, 231823), (348461, 348463), (358667, 358669), (386369, 386371),
  (399491, 399493), (472391, 472393), (530711, 530713), (552581, 552583), (570077, 570079), (605069, 605071),
  (641519, 641521), (664847, 664849), (715877, 715879), (723167, 723169), (807731, 807733), (838349, 838351),
  (866051, 866053), (867509, 867511), (887921, 887923), (968111, 968113), (971027, 971029), (1064339, 1064341),
  (1092041, 1092043), (1143071, 1143073), (1160567, 1160569), (1182437, 1182439), (1186811, 1186813),
  (1211597, 1211599), (1246589, 1246591), (1274291, 1274293), (1275749, 1275751), (1277207, 1277209),
  (1288871, 1288873), (1339901, 1339903), (1370519, 1370521), (1385099, 1385101), (1405511, 1405513),
  (1420091, 1420093), (1595051, 1595053), (1603799, 1603801), (1660661, 1660663), (1662119, 1662121),
  (1685447, 1685449), (1705859, 1705861), (1845827, 1845829), (1908521, 1908523), (1915811, 1915813),
  (1940597, 1940599), (1966841, 1966843), (1982879, 1982881), (2010581, 2010583), (2041199, 2041201),
  (2064527, 2064529).
- Inputs (COMPUTED; `session166b_out.txt` sections 4 to 6).
  - The local factors at 3, chosen at the largest K with at least 30 sample hits:
    - single equation c_3: 5.05, 15.0, 44.6, 138, 411 at v = 1..5;
    - twin class c_3tw: 26.6, 244, 2165, 2.0 * 10^4, 1.75 * 10^5. These are close to 3^(2v+1), because a = b = 1 mod
      3^(v+1) holds exactly when Z = 0 mod the prime above 3, with probability 1/3.
  - At 2: c_2 between 1.76 and 2.56, and c_2tw = 3.5 to 4.
  - The gear factor G_v = prod over 5 <= l < F_v: 2.95, 5.76, 9.32, 13.7, 18.8.
  - The line factor prod_(l >= 5) (1 - 1/(l - 1)^2) = 0.880.
  - Samples: 20000, 20000, 5000, 2000 and 500 at v = 1..5, with exact norms mod 16 * 3^(v+2).
- The saddle point against the exact cone at level 1: J_1 = 70.8 against 104.1, and j_1 at the six twins 0.79 to 0.84
  of the exact values. So the saddle point is low by a factor of up to 1.5 at n = 3, with an error of order 1/n.

### 4.4 The gate, the record and the scorecard

| pre-registered | result | verdict |
|---|---|---|
| level-1 gate: estimate/count in [1/10, 10] on the total | 21.9 / 19 = 1.15 (1.22 without the origin) | passed |
| level-1 gate: the same on the twin mean | 13.9 / 1.67 = 8.4 (twin by twin 5.9 to 14.4) | passed, near the limit |
| no contradiction with the record at v = 1, 2, 3 (e_v >= 0.1) | e_v = 13.9, 1.3 * 10^4, 1.6 * 10^7 | held |
| against: U_5 < 10^(-6), e_5 < 10^(-6), ln U_v -> -infinity | U_5 = 10^(-45.0), e_5 = 2 * 10^(-53), WCV | **against** |
| for: e_4 >= 1 and e_5 >= 1 | e_5 = 2 * 10^(-53) | not met |
| v = 4 | E_4 = 1.2, e_4 = 124, U_4 = e^20.6 | undecided |
| my prediction: against from v = 5, no contradiction at v <= 3, v = 4 at the crossover | v* = 4.07 | held |

**A defect in the per-twin estimate, recorded as found.**
- The per-twin estimates add up to more than the total: 6 * 13.9 = 84 against E_1 = 21.9 at level 1, and
  26 * 124 = 3200 against E_4 = 1.2 at v = 4.
- The two-equation local factors treat three conditions as independent: the split of p (factor n), the split of p + 2
  (factor n), and the 3-adic class (1, 1) (factor c_3tw). At a twin of level >= v they are one congruence,
  p = -1 mod 2 * 3^(v+1). So the per-twin numbers carry an excess of about n times the 3-adic part: about 8 at
  level 1, and about 10^3 at v = 4.
- This does not touch the verdict at v = 5. There U_5 bounds every lattice point of W_5, with no local factor, at
  10^(-45).
- At v = 4 it makes the per-twin number unreliable, which is why v = 4 is recorded as undecided. The total
  E_4 = 1.2 is the better number there.

## 5. Counterpoint and adjudication

**Counterpoint.** The estimate speaks of a generic lattice, and O_v is not one. W_v always holds a point of O_v: Z = 0 is in
it at every level with members (1, 1). So the heuristic is already false for O_v at v >= 5 in the plain sense. The
points a volume does not see:

| structure | window points it gives | can it put a twin in the window at unboundedly many v? | record |
|---|---|---|---|
| the unit group and the cyclotomic points (conjugates spread like 2 cos of angles, the arcsine measure on [-2, 2], whose log-potential vanishes at +-1) | Z = 0; the tower point k = 1 on Q s^(v+1) (S^v(1) = 0, members (1, 1)); points with members (-1, 3), (3, -1) (level 1: rows 3, 4 of 4.1) | no as they stand: their members are +-1 or +-3, and EW (<=) needs members in (1, F_v^2) prime to 3. Missing: a law that moves a cyclotomic point to prime members while it keeps the mean log of |1 -+ Z_J| below 2 ln F_v / 3^v | level-1 table; S165 box (45 of 93 with a member of absolute value 1 or 3) |
| points with a member of absolute value 1 or 3 in general | 4 of 19 at level 1; 45 of 93 in the S165 box at level 2 | no: not twins; they mark where the lattice is structured, not where twins are | S165 |
| short forms (signed sums of at most six cosines, S157, S158) | window twins at v = 1, 2, 3 (7 of 14 at v = 3) | no on the record: none at v = 4 on any of the 26 twins (LSF6 FALSE AS STATED at v = 4). The mean-log cap 2 ln F_v / 3^v (0.376, 0.153, 0.060 at v = 3, 4, 5) leaves a sparse form a fixed spread of embeddings. Missing: a sparse family whose embeddings tighten with the level | LSF6, the mean-log cap (S158) |
| unit steering and descent (S159, S160) | every level-3 twin | no on the record: at v = 4 the floor f = 23.65 > ln 9721; the Babai error per embedding is 3.11 against the cap 0.153 | LST, LDS4 |
| lines and towers (S151 to S156) | the tower (17, 19) at v = 1; lines through 0 at level 1 (LA1) | no: the tower values S^v(k) -+ 1 and T^v(6b) -+ 1 leave the window for |k| >= 2 from v = 2 on (S(18) = 17442 > 2809; C20: exact tower values reach the window only at scale 1); no line through a level-2 window point (LR FALSE AS STATED, L20) | LTW, C20, LR |
| the cone and the planes (S153, S165) | the level-1 cone holds every A_1 point; planes P_beta at every level | not as producers: at level >= 2 the planes carry one point per image (39-i(i)) and one twin point per hyperbola (UHY); the cross-image lines are the towers | PLN, PRL, UHY |

**Adjudication.**
- What the count decides:
  - A generic lattice of O_v's covolume holds no point of the window region at any level v >= 5. The bound is
    10^(-45) for all levels together, by WCV with the lattice-point step.
  - So twin window points of A_v at unboundedly many v, and EW (=>) at every level, can hold only through a structure
    of O_v that puts lattice points where the volume is 10^(-45) of a cell.
  - That structure would have to carry members that are primes of size F_v^2, and keep the mean log of |1 -+ Z_J|
    below 2 ln F_v / 3^v at every embedding.
  - The only lattice points known to sit in the window at every level are the cyclotomic ones, and their members
    are +-1 and +-3.
- What it leaves open:
  - whether such a structure exists;
  - v = 4, where the generic expectation is about one window point in all;
  - windowFree itself, which is a statement about columns and is untouched. The window twins of level >= v number
    6, 8, 14, 26, 61 at v = 1..5 and grow.
- The test is a check. The converging statement is not refuted by it: it stays OPEN, with the goal test against it as
  a generic expectation from v = 5 on.
- Work aimed at it by size (searches, steering, descent, short forms at growing v) is aimed at an event of generic
  expectation 10^(-45) per level from v = 5 on.

## 6. The next statement

**bandOpen.** For a level v >= 1, bandOpen v says: there is a column y with
- 3^v | y;
- F_v^2 < 6y - 1 and 6y + 1 < F_v^3 (the band);
- both members all-deep at v (aligned at v: one tower point on y's double tooth, K108);
- w = y / 3^v on no deep tooth of either member (TT: p+ at abN + e(a + b), p- at abN + (b - a)).

The statement aimed at is bandOpen v at unboundedly many v.

- Why it gives twins:
  - K107 `regime_two`: a divisor of a level-v leg below F_v^3 is prime or a product of two leg primes.
  - TT (WRITTEN, S148, 0 exceptions on 1270 all-deep members): in the band an all-deep member is composite exactly
    when w lies on a tooth.
  - So a column as in bandOpen v is a twin column with both members above F_v^2.
- What it would prove. twinUnb directly, the end of the chain (high_twin's conclusion). It is the band analog of
  windowFree: the same certificate, extended from F_v^2 to F_v^3 by K107, with the composite case located by the
  teeth. It does not prove windowFree, and it is not a rung of the levelFree chain.
- It needs no point of A_v at any level. It is the owner's third direction in the machine's coordinates:
  - the left and right legs align at every deep column of every level, with no size limit (K108 `tooth_glue_iff`;
    MEASURED in S149 at columns with a composite member, 60, 105, 282);
  - beyond the window the alignment is certified up to F_v^3 by K107, and what blocks it there is the teeth, which are
    located strikes with an origin abN.
- Kernel laws that bear on it:
  - K107 `regime_two`;
  - K108 `tooth_glue`, `tooth_glue_iff`;
  - K85 `prime_floor`, `regime_prime`, `leg_class`;
  - K64 `tooth_law`, `tooth_column`;
  - K94 `aligned_iff_deep`, `aligned_three` (C25: alignment at v forces 3^(v+1) | 6y);
  - K86 `strike_step` (C17: joining gears close exactly the members that are products of two primes >= F_j);
  - K89 `tower_deep`.
- Filter verdict (section 12): **P1, pass in statement.** The pair is certified by depth read with both members below
  F_v^3: the window certificate, extended by K107, with TT deciding the two-prime case. This is the verdict section 35
  records for 22b. The depth here has its ceiling F_v^3, so it is not the Sh2 of depth without a ceiling.
- Its own goal test (to run first in the next session):
  - The statement: the band holds twin columns of level >= v at every v = 1..5, and their number grows.
  - The count: the twin columns of level >= v with F_v^2 < 6y - 1 and 6y + 1 < F_v^3.
  - What it decides: if the count is 0 at some v <= 5, or falls with v, bandOpen is aimed at nothing.
  - My estimate (HEURISTIC, Hardy-Littlewood with the class 3^(v+1) | p + 1): about 2 C_2 F_v^3 / (3^v (ln F_v^3)^2)
    twin columns, that is about 30 at v = 1 and 3.5 * 10^4 at v = 5. This grows like 9^v / v^2.
- The structural test that could fail:
  - **DT2.** No aligned column of level v in the band has both members on a tooth. Equivalently: if both members are
    all-deep at v and lie below F_v^3, at least one of them is prime.
  - Breaking instance: a column y with 3^v | y, F_v^2 < 6y - 1, 6y + 1 < F_v^3 and 6y - 1 = q_1 q_2, 6y + 1 = q_3 q_4,
    with all four q_i = +-1 mod 2 * 3^(v+1).
  - K50-K109 do not decide it. K107 bounds each member to two leg primes. The two members' teeth from one (a, b) sit
    2a apart (TT), but nothing on the record keeps teeth of two different pairs off one column.
  - If DT2 holds, an aligned band column always carries a prime member, and the tooth of the other member is the only
    obstruction. If it breaks, the double strike is the object to read.

## 7. Consequence

| statement | status before | status now | what the count does to it |
|---|---|---|---|
| EW (<=) | PROVED (K109 `deep_window_twin`) | PROVED | untouched |
| EW (=>) at v = 1, 2 / 3 | MEASURED / PROVED by instances (all 14) | same | consistent with the estimate (e_v >= 14) |
| EW (=>) at v = 4 | OPEN | OPEN | generic expectation about one window point in all (E_4 = 1.2) |
| EW (=>) at every v | OPEN | OPEN, goal test against | at v = 5 it needs a point for each of the 61 window twins, each of generic expectation 2 * 10^(-53), and more at every later level |
| the converging statement | OPEN | OPEN, goal test against (generic expectation finite: no window point of W_v at v >= 5 beyond 10^(-45)) | it now needs a named structure of O_v |
| windowFree (K87) | OPEN | OPEN | untouched; window twin counts 6, 8, 14, 26, 61 |
| levelFree n => keepFree n => deepFree n => highSink n => twinUnb | as in the box | as in the box | untouched; no rung uses A_v |
| K109 window step, K107 band, K108 double tooth | PROVED | PROVED | untouched; K107 and K108 carry the next statement |

## 8. Laws, mechanism, constraints, shadow

**Laws.** K50-K109 decide none of them.

| name | statement | status |
|---|---|---|
| DSC | disc O_v = 3^((3^v (2v + 1) - 1)/2), covol O_v = 3^((3^v (2v + 1) - 1)/4) | PROVED, every v (section 2; prior art: conductor-discriminant) |
| WCV | Vol(W_v) <= X_v^(2s) m(s, s)^(3^v) for every s in (1/2, 1); Vol(W_v)/covol(O_v) <= e^(-103.5) at v = 5, tending to 0; the sum over v >= 5 is below 1.1 * 10^(-45) | PROVED inequality; the constant m(s_0, s_0) = 12.2963 COMPUTED at 30 digits |
| A_1 window count | 19 window points of A_1 up to Galois and mirror (10 twin points) with N(beta) <= 10^6, the same at 10^4 | MEASURED, two box sizes; completeness OPEN (integral points on curves of genus >= 1) |
| WGT | the generic estimate: E_v = 21.9, 1870, 4.65 * 10^5, 1.22, 4 * 10^(-56) at v = 1..5 | lattice-point step HEURISTIC; passed the level-1 gate within the factor 10 |
| DT2 | no aligned band column of level v has both members on a tooth | OPEN; next session |

**Mechanism.**
- A window point needs both 1 - Z and 1 + Z small in norm. Spread over the 3^v embeddings, that is the mean-log cap:
  mean log |1 -+ Z_J| <= 2 ln F_v / 3^v, which tends to 0.
- In volume, the configurations that satisfy it have per-embedding size at most m_min = 12.30. That is the measure of
  conjugates pressed against +-1, which is where the towers' spikes run.
- The lattice O_v has per-embedding spacing 3^((2v+1)/4) = covol^(1/n). The discriminant grows like 3^(n(2v+1)/2)
  because the prime above 3 is wildly ramified, with a different exponent that grows with the level.
- The two cross at v* = 4.07. Below, the window holds many generic points (v = 1, 2, 3, where every window twin is on
  A_v). Above, it holds none, except where the lattice is not generic: the cyclotomic points, whose conjugates have the
  arcsine distribution, with log-potential exactly 0 at +-1, and members +-1, +-3.
- So from v = 5 on, a twin window point is a cyclotomic configuration deformed to prime members of size about F_v^2,
  at a log-cost per embedding of 2 ln F_v / 3^v.
- Prior art: the arcsine measure is the equilibrium measure of [-2, 2], of capacity 1, so its log-potential is 0 on
  [-2, 2]; Rankin's trick for the volume bound.

**Constraints the next statement must respect.**
- WCV: no step may need a twin window point of A_v at v >= 5 found by size. Such a point needs a named structure.
- The A_v line on the record: FG1, CHL, PN6, PLN, PRL, 39-i(i), UHY, TPB; LTW and C20 (towers leave the window);
  LSF6, LST, LDS4 (sparse forms, steering, descent stop by v = 4).
- C16, C17 (the window certificate and its joining gears), C23 to C25 (no fixed gear list blocks; alignment is a
  property of the support, and alignment at v forces 3^(v+1) | M).
- K107 to K109.
- The section 12 filter: an input outside Sh1 to Sh6 at the step that produces the pair.

**The shadow** (unstick_S.md section 41). What the volume does not see: the structured points of O_v in the window, the
cyclotomic configurations. A twin window point at a level v >= 5 is a deformation of one of them. Read beside it, the
third direction: the alignment of the two legs is free of the window (K108), and the band certificate (K107 with TT)
carries it to F_v^3 with located teeth.

**Next test.** bandOpen's goal test (the band twin counts at v = 1..5), then DT2 at v = 1..5 with its breaking instance
pre-registered.

## 9. Record (S167)

**The manager's independent check of this session** (own script, recorded in the S167 brief).
- Reproduced:
  - DSC: the exponent sum against the formula at v = 1..8 (4, 22, 94, 364, 1336, 4738, 16402, 55768). The proof was
    read and not checked further.
  - The Mellin identity against numerical quadrature at (s, t) = (0.7, 0.7) and (0.6, 0.8), to 4 * 10^(-11) and
    7 * 10^(-8). At (0.9, 0.55) the two agree to 3 * 10^(-4); the manager's quadrature was not converged there.
  - s_0 = 0.70584, m(s_0, s_0) = 12.2963, v* = 4.068. The bounds ln(Vol/covol) <= 12.79, 21.30, 30.23, 20.65, -103.60,
    -749.69, -3495.1, -14140.3 at v = 1..8. The sum over v = 5..8 is 1.013 * 10^(-45).
  - Level 1 by a different method: a box in the coordinates Z = (z0, z1, z2) with the exact norm form, at
    |z_i| <= 150 and at |z_i| <= 300. Both boxes give 109 lattice points in 19 orbits under Galois and the mirror, the
    same 19 as section 4.1: 10 twin points (5 at (17, 19), 1 at each of the other five), 4 points with a member 1 or 3.
  - J_1 = 104.0668 by direct integration on the cone (section 4: 104.0672); j_1 at 18 is 0.407811.
  - The 61 window twins of level >= 5: the same list.
  - E_4 and E_5 from the inputs of section 4.3.
- Not checked: the saddle-point values J_2 to J_5, every local factor above level 1, the twin-class factors, and the
  statement that c_3tw is close to 3^(2v+1).

**The level-1 local factors of section 4.3 are not converged.**
- At level 1, a + b - 2 = 6 (z0^2 - z1^2 + z1 z2 - z2^2) in the basis 1, c_1, c_2.
- The manager enumerated Z mod q^K completely, with c_q(K) = q^K times the share of Z with a + b = 2 mod q^K:
  - c_3(K) = 3, 5, 5, 17/3, 17/3, 53/9 at K = 1..6;
  - c_2(K) = 2, 2, 5/2, 5/2, 11/4, 11/4, 23/8, 23/8, 47/16 at K = 1..9.
- On that range c(K) = c(K - 2)/q + 4 for q = 3 and c(K) = c(K - 2)/q + 3/2 for q = 2. The limits of that recursion
  are 6 and 3. Section 4.3 used the sampled values 5.05 (K = 3) and 2.56 (K = 4).
- With 6 and 3, E_1 = 30.5 and the gate ratio on the total is 1.6 (section 4.4: 21.9 and 1.15). The gate still passes
  within the factor 10. The bound at v = 5 (WCV) uses no local factor and stands as written.

**bandOpen's goal test and DT2 are answered by the manager's check.** They are recorded in `session167.md` section 1
and are not rerun.
