# Session 152, line S: lines inside A_2 through the window points

Child of S151 (`session151.md`; `unstick_S.md` section 24, idea 24-ii). Date: 2026-12-14.

Record point: `session151.md` section 13 now records that the manager rebuilt K109, added it to `LineSAxioms.lean`
and rebuilt that file (exit 0, 1413 axiom lines, 0 sorryAx).

Notation as in S151: K_v = Q(theta_v), n = 3^v, O_v = Z[theta_v], Z = X / theta_v, the two elements 1 - Z and 1 + Z
(sum 2), D(Z) = N(1 - Z) + N(1 + Z) = 2 + 2 E(Z), E = e_2 + e_4 + ... + e_(n-1). A_v: D = +-2. Basis of Z: 1, c_1,
..., c_(n-1).

## 1. The lines in their own coordinate (written before computing)

**Mechanism.** On a line Z = Z_0 + mV (V = D/theta, D the direction of X), the two members are
- N(1 - Z_0 - mV) = prod_j (a_j - m v_j), with a_j, v_j the embeddings of 1 - Z_0 and V;
- N(1 + Z_0 + mV) = prod_j (b_j + m v_j), b_j the embeddings of 1 + Z_0.
Put r = (1 - Z_0)/V and s = -(1 + Z_0)/V, two elements of K_v. Then
- N(1 - Z_0 - mV) = -N(V) chi_r(m) and N(1 + Z_0 + mV) = N(V) chi_s(m) (n odd), with chi the characteristic
  polynomial; so the members are the values at m of N(V) chi_r and N(V) chi_s, up to sign;
- r - s = 2/V.
The line lies in A_v iff D(Z_0 + mV) is constant in m iff N(V)(chi_s(m) - chi_r(m)) is constant iff
**chi_r and chi_s have the same coefficients except the constant term**, that is

  e_k(r) = e_k(s) for k = 1, ..., n - 1, with s = r - 2/V

(equivalently the power sums Tr(r^k) = Tr(s^k) for k = 1, ..., n - 1). The members on the line are then
c(m) -+ 1 with c(m) = -N(V) chi_r(m) - 1, a polynomial of degree n in m, both values norms for every m.
- In the coordinates of V: the coefficient of m^k in E(Z_0 + mV) - E(Z_0) must vanish for k = 1, ..., n - 1 (the
  coefficient of m^n is e_n(V)(1 + (-1)^n)/2 = 0 in odd degree for D, and E has degree n - 1). So n - 1 conditions,
  the k-th homogeneous of degree k in V: a linear condition (V orthogonal to the gradient of E at Z_0), ..., up to
  e_(n-1)(V) + (lower) = 0 at the top.
- Through 0 (Z_0 = 0, r = 1/V, s = -1/V): the conditions are e_(2j)(V) = 0, the towers of S151.
- Dimension count: n - 1 conditions on the direction V in P^(n-1). At v = 1 two conditions in P^2; at v = 2 eight in
  P^8: finitely many directions through a given point (over C), none forced rational.

**Level 1 (PROVED here, written).** A_1 (D = 2) is the cone e_2(Z) = 0 of a non-degenerate ternary quadratic form
(S150, Gram determinant -81/4; D = -2 would need 2 e_2 = -4, impossible since 2 e_2 is in 6Z). A line Z_0 + mV in
it needs e_2(Z_0) = 0, B(Z_0, V) = 0 and e_2(V) = 0: Z_0 and V span a subspace on which the form vanishes. A
non-degenerate ternary form has no isotropic plane (Witt index 1, prior art), so V is parallel to Z_0: **the only
lines in A_1 are the rulings through 0**, X = mD with D on the conic of S150. Every point of A_1 lies on exactly one
line, and its c(m) is S150's cubic A(s, t) m^3 + B(s, t) m.

**Towers are the only conjugates of T (written).** An affine conjugate P(x) = (T(lambda x + mu) - mu)/lambda gives
P^v(m) -+ 1 = (T^v(lambda m + mu) - mu -+ lambda)/lambda, whose roots lie in K_v only if mu -+ lambda are values
2cos(2 pi t) with t in (1/3) Z after the 3^v-fold division (that is +-1, +-2), or the sqrt3-scaled values +-sqrt3
of S. The values +-2 give repeated roots (squares). So the level-independent cubic rules are T and S, and their
shifts move along the same two lines. A line through a level-2 window point off 0 is not of this kind.

## 2. Pre-registration

| id | statement (exact hypothesis) | decided by K50-K109? | breaking instance |
|---|---|---|---|
| LCR | a line Z_0 + mV lies in A_v iff e_k(r) = e_k(r - 2/V), k = 1..n-1, r = (1 - Z_0)/V | no (written identity); checked on the towers | an exact line violating it, or the converse |
| LA1 | at v = 1 every line in A_1 passes through 0 | no (written above) | a line found off 0 at v = 1 |
| L20 | no level-2 window point (every point of the S151 box, both members below 2809) lies on a line through 0 | no | a window point with e_2 = e_4 = e_6 = e_8 = 0 of its primitive direction |
| LR | for every v, every twin column of level >= v below F_v^2 has a point X_0 of A_v lying on a line inside A_v | no | at v = 2: a column of {18, 45, 72, 135, 270, 333, 378, 432} with no line through any of its searched points |

**Predictions** (structural, each can fail):
- LCR holds on T^2 and S^2 and on every line found.
- LA1 holds (no line off 0 at v = 1 in any search).
- L20 holds: no level-2 window point on a line through 0.
- LR holds at v = 1 (by LA1 every window point is on its ruling). At v = 2 I predict **LR FALSE AS STATED** inside the
  search below: no line through any searched point of at least one column (can fail: a line found through a point of
  every column).
- Child if LR fails at v = 2: the shadow in the unstick form (the pairs r, s with equal characteristic polynomials up
  to the constant). Child if it holds: the line rule read across columns and levels.

**Search (v = 2).** All window points of the S151 box (z_0 in [-6, 6], z_1..z_8 in [-3, 3]) are listed again in full.
For each of the eight columns, up to 12 points (the smallest max |z_i|) and every V in [-2, 2]^9 (1,953,125, V and -V
counted once): kept when D(Z_0 + V) = D(Z_0 - V) = 2 (floats, relative tolerance), then D(Z_0 + mV) = 2 for
m = +-2, +-3, +-4, then the line verified exactly (resultant in m). One point per column also with V in [-3, 3]^9
(40,353,607). A failure means: no line through the searched points with V in the box; lines with larger V or through
other points of the column are not excluded.

**Scorecard:** section 4.

## 3. Results (`session152a.py` -> `_lc.txt`, `_v1.txt`, `_pts.txt`, `_gate.txt`, `_lines.txt`, `_lines_r3.txt`;
`session152b.py` -> `_out.txt`; `session152c.py` -> `_out.txt`)

### 3.1 LCR on the towers (`session152a_lc.txt`)

On T and S at v = 1 and v = 2, through Z_0 = 0 and Z_0 = 2W: D(Z_0 + mW) = 2 identically, and the characteristic
polynomials of r = (1 - Z_0)/W and s = r - 2/W agree in every coefficient except the constant (constants 1, -1 and 3, 1
for T; 1, -1 and 3, 1 at v = 1 for S; -1/81, 1/81 and 17441/81, 17443/81 at v = 2 for S, where N(W') = 81).

### 3.2 Level 1: the lines through the window points (`session152a_v1.txt`)

Every window point of A_1 in the box Z in [-30, 30]^3 (and the 45 point of S151) lies on its ruling through 0, and on
no other line: the search V in [-8, 8]^3 finds only V parallel to Z_0 at every point (LA1). The window is covered by
three lines:

| line (W, c-basis of Z) | c(m) = 6y up to sign | window twins | further twins on the line, m <= 12 |
|---|---|---|---|
| T: (1, 0, -1), (1, 1, 1), ... | m^3 - 3m | 3 (m = 3), 33 (m = 6) | none to m = 12 |
| S: (1, -1, -1), (1, 0, 1), ... | 3m^3 - 3m = 3(m - 1)m(m + 1) | 3, 12, 30 (m = 2, 3, 4) | 495 (m = 10, level 2) |
| the 7-line: (7, -5, 3), (7, 8, 5), (7, -3, -8) | 3m^3 - 21m = 3m(m^2 - 7) | 3 (m = 1, 2, 3), 18 (m = 4), 45 (m = 5) | 87, 147 (m = 6, 7), 333 (m = 9, level 2), 465 (m = 10) |

(The non-twin window points (267, 269) lie on a fourth line, c = 289m^3 - 21m; (51, 53), (109, 111) on T.) The level-2
columns 18, 45, 333 all sit on the 7-line, at m = 4, 5, 9: on c = 3m(m^2 - 7) the column has level >= 2 exactly when
9 | m(m^2 - 7), that is m = 0, +-4 mod 9.

### 3.3 Level 2: lines through 0 (`session152a_pts.txt`)

All 2698 window points of the S151 box (978 + 356 + 288 + 82 + 84 + 42 + 64 + 24 on the eight twin columns, the rest on
non-twin pairs with a factor 3): none lies on a line through 0 (L20 holds, now for every point, not only the first point
per column as S151 read it).

### 3.4 Level 2: lines through the window points (`session152a_gate.txt`, `_lines.txt`, `_lines_r3.txt`)

- Gate: through the tower points 2W', 3/theta, -W' the search finds exactly the tower direction (W' or 1/theta, and its
  double), nothing else.
- 96 points (12 per column), V in [-2, 2]^9: 0 float candidates, 0 lines.
- 8 points (one per column), V in [-3, 3]^9: 0 float candidates, 0 lines.
So in these boxes **no line inside A_2 passes through any level-2 window point**: LR FALSE AS STATED at v = 2 for every
one of the eight columns.

### 3.5 Level-2 window twins read on A_1 (`session152b_out.txt`)

Unit twists at level 1 (u_2, u_4 exponents in [-80, 80]): 18, 45, 135, 333 are on A_1 (one point each up to Galois:
135 at Z = (-19, -21, -16), its own primitive line), 72, 270, 378, 432 have no point in the exponent box.

### 3.6 The level map (`session152c_out.txt`)

**LMAP (PROVED, written).** theta_1 = T(theta_2), and the relative minimal polynomial of theta_2 over K_1 is
t^3 - 3t - theta_1. So for X in O_1 (inside O_2): N_(K2/K1)(X - theta_2) = T(X) - theta_1 and
N_(K2/K1)(X + theta_2) = T(X) + theta_1, hence

  N_2(X -+ theta_2) = N_1(T(X) -+ theta_1),  D_2(X) = D_1(T(X)).

So T maps A_2 inside O_1 onto the points of A_1 that are T-images of O_1, members kept. (Checked: 0 failures at 10
random X; it is the step of the integer tower T^2(m) = T(T(m)).) Read on the data: none of the 2698 level-2 window points
lies in O_1, and none of the nine level-1 points of 3, 12, 30, 33, 18, 45, 135, 333 is T(X) for X in O_1. The level map
carries the towers, not the window.

## 4. Scorecard

| id | prediction | result | verdict |
|---|---|---|---|
| LCR | holds on the towers and on every line found | holds on T, S at v = 1, 2 | as predicted |
| LA1 | no line off 0 at v = 1 | none, every point, V in [-8, 8]^3 | as predicted |
| L20 | no level-2 window point on a line through 0 | 0 of 2698 | as predicted |
| LR | holds at v = 1; FALSE AS STATED at v = 2 for at least one column | holds at v = 1; at v = 2 no line for any of the eight columns | as predicted (stronger: all eight) |

## 5. Mechanism

- A line through Z_0 is a pair of elements r, s = r - 2/V of K_v whose characteristic polynomials differ only in the
  constant term (LCR). Through 0 this is a symmetry (s = -r: the odd towers); off 0 it is n - 1 equations on V.
- At level 1 there are only two equations and A_1 is a quadric cone, so every point has its ruling: lines are free.
  The level-1 window is the union of three rulings, T, S and the 7-line 3m(m^2 - 7).
- At level 2 there are eight equations on the eight-dimensional space of directions: through a given point only
  finitely many complex directions, none forced rational. The towers T^2, S^2 are the exceptions through 0, made by the
  odd symmetry. The window points are not on them (L20) and have no line through them in the boxes (LR).
- The level map LMAP (T on O_1) moves points of A_2 in the subfield to A_1 with the same members; it builds the towers
  level by level and misses the window.
Prior art: Witt index of a non-degenerate ternary form (LA1); relative norms in the cyclotomic tower (LMAP).

## 6. Counterpoints and adjudications

**LR, FALSE AS STATED at v = 2.**
- Counterpoint 1: the boxes are bounded (V in [-2, 2]^9 for 96 points, [-3, 3]^9 for 8 points); a line with a larger
  direction, or through another of the 2698 points, is not excluded.
- Counterpoint 2: the 7-line of level 1 carries three level-2 window twins (18, 45, 333) at m = 4, 5, 9: a line does
  reach the level-2 window, from level 1.
- Adjudication: LR as stated (a line inside A_v through a window point at every v) is FALSE AS STATED at v = 2 inside the
  boxes, for all eight columns; the dimension count says this is the generic case and not a box artefact. The 7-line
  is a level-1 line: its level-2 columns get their depth at level 2 from 9 | m(m^2 - 7), not from the norm form of K_2,
  and it misses 72, 270, 378, 432 (none on A_1 in the twist box). It survives as a reading, not as a rule at level 2.

## 7. What it gives, and the filter

- Lines are free at level 1 and absent at level 2 through the window. A line rule independent of the level reaches the
  window at v = 1 (three rulings) and not at v = 2. The level-2 window points of A_2 are isolated points of a degree-8
  hypersurface (in the boxes), not members of polynomial families.
- No new step toward twinUnb: the convergence statement of S151 (window points of A_v at unboundedly many v) is not
  supplied by lines.
- Filter: lines through 0 (towers) are P2 with growing size and no window; lines through window points at v = 2 do not
  exist in the boxes. Rejected as a route at v >= 2; kept as the level-1 picture.

## 8. Laws

| law | statement | status |
|---|---|---|
| LCR | Z_0 + mV lies in A_v for every m iff r = (1 - Z_0)/V and s = r - 2/V have equal characteristic polynomials except the constant term; members -N(V) chi_r(m), -N(V) chi_s(m) | PROVED (written, section 1); checked on T, S at v = 1, 2 |
| LA1 | every line in A_1 passes through 0; every point of A_1 lies on exactly one line | PROVED (written, section 1; Witt index prior art); checked V in [-8, 8]^3 |
| LMAP | for X in O_1: N_2(X -+ theta_2) = N_1(T(X) -+ theta_1); X in A_2 iff T(X) in A_1 | PROVED (written, 3.6) |
| L20 | no level-2 window point of the S151 box lies on a line through 0 | MEASURED: 0 of 2698 |
| LR | for every v, every window twin of level >= v has a point on a line inside A_v | FALSE AS STATED at v = 2: 18, 45, 72, 135, 270, 333, 378, 432, no line in the boxes of 3.4 |
| 7-line | c(m) = 3m(m^2 - 7) is a ruling of A_1 (W = (7, -5, 3)); twins at m = 1..7, 9, 10, 12; level >= 2 at m = 0, +-4 mod 9 | PROVED as a ruling (LA1); twins MEASURED for m <= 12 |

## 9. Open items

- **Next test (shadow, unstick section 25): curves of degree 2 inside A_2 through a window point**, Z_0 + mV + m^2 U
  with D constant in m (16 conditions on (V, U) in 18 coordinates: a positive-dimensional family expected over C).
  Statement: every level-2 window twin has a point on a conic inside A_2. Breaking instance: a column with none in a
  stated box.
- The 7-line family at level 1: the rulings whose cubic has B = -3 * (Eisenstein norm) and A = 3; which rulings carry
  level >= 2 columns, and whether 72, 270, 378, 432 lie on A_1 outside the exponent box.
- EW (=>) at v = 3 (S151), EMU (S150), the r-factor band (S148), OWL k = 2 (S147): OPEN.

## 10. Files

- `session152a.py` (modes lc, v1, pts, gate, lines [r3]) with `session152a_lc.txt`, `_v1.txt`, `_pts.txt`, `_pts2.txt`
  (every level-2 window point: members and Z), `_gate.txt`, `_lines.txt`, `_lines_r3.txt`.
- `session152b.py` with `session152b_out.txt`; `session152c.py` with `session152c_out.txt`.
- No kernel file: LCR, LA1 and LMAP are statements in K_v whose content rests on norms, which the kernel does not hold.

## 11. Record (S153)

The manager checked parts of this session independently, with a script recomputing from the definitions:
- the 7-line 6y = 3m(m^2 - 7): every prime of both members is +-1 mod 9 for m = 1..300, 0 exceptions; the level rule
  (level >= 2 exactly when m = 0, 4, 5 mod 9) holds for m = 1..300, 0 exceptions; its twins for m <= 12 match 3.2;
- LMAP: N_2(X -+ theta_2) = N_1(T(X) -+ theta_1) by exact resultants at 10 random X in O_1, 0 failures.
The manager read the LCR and LA1 arguments of section 1 and the counterpoints of section 6. Not checked by the
manager: the 2698-point census (3.3), the line searches of 3.4, the unit twists of 3.5, and the text changes in
STATE.md, TREE.md, unstick_S.md section 25 and line_S_construction.md.