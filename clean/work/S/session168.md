# Session 168: the producer tested against the band

Child of S167 (`session167.md`). Target: for every construction on the record that yields a column with both members
all-deep by construction, its size against the floor of the level where the depth is supplied, as a formula, and
whether any of them stays below a fixed power of the floor at unboundedly many levels.

The measure. For a column y that a construction yields with both members all-deep at the level d by construction:
rho = ln(6y) / ln(F_d), F_d = 6 * 3^d - 1. The window certificate (K109) covers rho < 2, the band certificate (K110)
covers rho < 3.

## 0. Where it stands

- **Outcome B** (pre-registered): no construction on the record yields, at unboundedly many levels, a column with both
  members all-deep at the level of the depth and rho below a fixed bound.
- **K111 `LineSK111TowerBand`** (8 theorems, built clean, audit 1449 lines, 0 sorryAx): `band_tower` and `band_twist`,
  the band analog of `window_tower`. The T-tower column lies below F_j^3 only at j = 1 (X <= 15) and j = 2 (X = 3); the
  S-tower only at j = 1 (m <= 11) and j = 2 (m = 2). From level 3 on both are at least (6 * 3^j)^3.
- **Closed forms** (written): T^d(X) = lambda^(3^d) + lambda^(-3^d), S^d(m) = (mu^(3^d) + mu^(-3^d))/sqrt3, so
  rho_d -> infinity (least columns at X = 3, m = 2: rho = 32.1 and 38.2 at d = 5).
- **Own-level law** (written): the column T^d(X)/6 has own level v_3(X) + d - 1. At d = 1 the columns T(3^L u),
  u in {1, 2, 4, 5}, sit below F_L^3 at every L, with depth supplied at level 1 only. Each level-1 ruling gives a
  bounded number of own-level band columns per level; their depth at the own level arises at the rate of chance
  (7, 2, 2, 0 at L = 2..5 against 2.35, 1.08, 0.72, 0.46).
- **Rows 8 to 12** take the pair; **LMAP** gives no point outside the integer tower (its size law is MISSING).
- **WCV covers F_v^3 as written**; the bound is e^-93.4 at v = 5.
- **Next statement: OLE.** An own-level band column of A_1 that is all-deep at its own level L is a point of A_L.
  Goal test passed (testable at L = 2..4; 5 of the 7 settled cases at L = 2 agree). Test pre-registered on six
  columns.
- **Record (S169, section 12).** The manager's check reproduced the session. OLE stays OPEN with the test of 8.5 not
  run: as written it cannot return FALSE AS STATED. Its child (one base for both members) is decided by the kernel.
  Own-level depth is primality of the members or a two-prime tooth. The cone count does not follow the sqrt3^L
  estimate of 8.4.

## 1. Record points (applied before the session's work)

- `session167.md` section 9 records the manager's independent check of S167 and what was not checked.
- ZAL's pre-registered test is answered by the manager's check and is recorded there, not rerun: 0 empty segments at
  v = 1..5 (on 2, 6, 20, 60, 182 segments); ZAL held at v = 3, 4, 5 and stays OPEN for every v.
- DSO (ii) corrected: a right triangle gives two double positions at every level, w = oN + h and its mirror
  w = oN - h. Corrected in `session167.md` (sections 0, 6, 8), `unstick_S.md` section 42, `STATE.md`, `TREE.md` and
  `line_S_construction.md`.

## 2. Pre-registration (written before any computation of this session)

### 2.1 (i) The constructions, with (ii) the prediction for rho as the level grows

Each row: the construction; where it is proved; the level d at which it supplies both depths; whether it takes the
pair, a member, or a lower point of the same pair as input; the prediction.

| # | construction | proved | depth supplied at | input | prediction for rho_d |
|---|---|---|---|---|---|
| 1 | T-tower from X in 3Z, X >= 3: 6y = T^d(X) | K89 `tower_deep`, `tower_six` | d, every d | none | unbounded: rho_d >= 3^d ln(lambda_X) / ln F_d, lambda_X + 1/lambda_X = X |
| 2 | the tower's own columns read at a higher level (22a) | K89 (depth at d); 22a(i) FALSE AS STATED at b = 6 (S149) | d only; not at the column's own level L = v_3(X) + d - 1 | none | at d: as row 1. At the own level L: rho_L < 3 at every L for d = 1 (X = 3^L u, u small), but the depth at L is not supplied |
| 3 | S-tower (S3T, LTW): 6y = S^d(m), m >= 2 | S3T (S151, written), LTW (S156, written) | d, every d | none | unbounded: S^d(m) = T^d(sqrt3 m)/sqrt3 |
| 4 | twisted towers of A_1 (AC, CE1/CR1 rulings): 6y = A m^3 + B m | S150, S153 (written) | 1 only | none | level fixed at 1: no column at d >= 2 by construction |
| 5 | lines: LCR (criterion), LA1 (level-1 rulings = row 4), the 7-line 3m(m^2 - 7) | S152 (written) | LCR: a criterion, no line given at d >= 2 except the towers (L20, LR FALSE AS STATED at v = 2); 7-line: 1 | none | as rows 1, 3 at d >= 2; level 1 only otherwise |
| 6 | conics: CQR (criterion), CP1 (level-1 conics) | S153 (written) | CQR: no conic given at d >= 2 (CW2 FALSE AS STATED); CP1: 1 | none | level 1 only |
| 7 | level map LMAP: X in O_1 lies in A_v iff T^(v-1)(X) in A_1 | S152 (written) | v | none | X in 3Z: row 1. X in O_1 not in Z: no size law on the record (predicted: none can be written this session) |
| 8 | unit-cone lift and lift equation (UCN, RCR1, LEQ) | S154, S156 (written) | v | a lower point of the same pair (UCN, RCR1: same members); the image pair (LEQ) | no size: pair in |
| 9 | chord law (CHL / CHL+) | S164 (written) | v | two points over one image (same pair) | no size: pair in |
| 10 | planes and hyperbolas (PLN, PRL, UHY) | S165 (written) | v | a point or image on the plane (same pair) | no size: pair in |
| 11 | short forms (LSF6) | S158 (MEASURED; FALSE AS STATED at v = 4) | v | the pair (coset condition per pair) | no size: pair in |
| 12 | the glue of K108 (`tooth_glue_iff`) | K108 | v | the column y | no size: pair in; its own tower point (t = 0) is row 2 |

Whether K50-K110 already decide each:
- Row 1 at the window: K89 `window_tower` (C20). At the band: not decided; the band analog is the size law of this
  session (section 5).
- Rows 2 to 12: K50-K110 do not decide them; rows 3 to 11 are statements in K_v that the kernel does not hold.

### 2.2 (iii) What the test decides, written first

- Outcome A (names a family): some construction yields, at unboundedly many levels d, a column with both members
  all-deep at d by construction and rho_d < 3. Then that family goes against `band_cert` (K110) at its level, and the
  next kernel step is its size law with `band_open_iff`. If rho_d stays below a fixed k > 3 instead, the family goes
  against a certificate at F_d^k, which the record does not have.
- Outcome B (no construction meets it): every construction either takes the pair (or a lower point of the same pair)
  as input, or supplies depth at boundedly many levels only, or has rho_d -> infinity. Then the next statement is the
  inequality a producer must supply, between size and depth, and the object on the record closest to supplying it.

Prediction: outcome B. The two towers have rho_d -> infinity (doubly exponential size against a floor that grows
geometrically); the A_1 constructions supply depth at level 1 only; rows 8 to 12 take the pair. The one reading with
rho < 3 at every level is row 2 read at the column's own level, where the depth is not supplied.

What refutes the prediction: a construction on the record with depth at d by construction and rho_d below a fixed
bound at unboundedly many d (for example LMAP at an irrational X with members of bounded size at every level).

### 2.3 The gate (the manager's frame, to be reproduced exactly)

- T-tower from X = 3: rho = 1.02, 2.18, 5.11, 12.61, 32.11 at d = 1..5; from X = 6: 1.87, 4.00, 9.37, 23.09, 58.81.
- Level 1, columns below F_1^3 = 4913: X = 3, 6, 9, 12, 15 give 18, 198, 702 (703 = 19 * 37), 1692 (1691 = 19 * 89),
  3330; three twin columns.
- Level 2: T^2(3) = 5778 only (5777 = 53 * 109, 5779 prime); 7761797 = 53 * 146449, 7761799 prime.
- S-tower from m = 2: rho = 1.02, 2.46, 5.98, 14.92, 38.16; 17441 = 107 * 163 and 17443 prime, on a p- tooth.
- WCV with F_v^3 in place of F_v^2, minimised over s: ln(bound / covol) = 16.24, 26.45, 37.12, 29.23, -93.39,
  -737.89, -3481.75, -14125.41 at v = 1..8.

## 3. Gate (`session168a.py`, section 1 of `session168a_out.txt`)

Every number of the frame is reproduced exactly [COMPUTED]:
- T-tower: rho = 1.02, 2.18, 5.11, 12.61, 32.11 from X = 3 and 1.87, 4.00, 9.37, 23.09, 58.81 from X = 6.
- Level 1: 18 (17, 19), 198 (197, 199), 702 (701, 703 = 19 * 37), 1692 (1691 = 19 * 89, 1693), 3330 (3329, 3331);
  three twin columns; T(18) + 1 = 5779 >= 4913.
- Level 2: 5778 (5777 = 53 * 109, 5779); 7761797 = 53 * 146449 and 7761799 prime, above the band.
- S-tower: rho = 1.02, 2.46, 5.98, 14.92, 38.16. 17442: 17441 = 107 * 163, 17443 prime; w = 323 is on the p- tooth
  a = 3, b = 2 (323 = 6 * 54 + (2 - 3)) and on no p+ tooth.
- WCV with X_v = F_v^3, minimised over s: 16.24, 26.45, 37.12, 29.23, -93.39, -737.89, -3481.75, -14125.41
  (s = 0.599 at v = 1 rising to 0.7055 at v = 8).

**Does the proof of WCV cover F_v^3 as written? Yes.** The proof (`session166.md` section 4.2) uses the size only in the
Rankin step 1[|a| <= X] 1[|b| <= X] <= (X/|a|)^s (X/|b|)^t, which holds for every X > 0. The Mellin identity and DSC do
not involve X. So the same lines with X_v = F_v^3 give Vol(B_v) <= F_v^(6s) m(s, s)^(3^v) for the band region
B_v = {|N(1 - x)|, |N(1 + x)| <= F_v^3}, and the numbers above. Read like the window: a generic lattice of O_v's
covolume holds no point of B_v from v = 5 on (e^-93.4 at v = 5); at v <= 4 the bound allows points.

## 4. The table of constructions

Columns: (a) where proved and the law that supplies both depths, with the level d; (b) input; (c) size of the columns;
(d) rho_d of the least column at d = 1..5 and its behaviour; (e) the columns with rho_d < 3 at d = 1..5 (listed in full
in 4.1).

| # | construction | (a) proved; depth law; level d | (b) input | (c) size | (d) least column: rho_d at d = 1..5; as d grows | (e) rho_d < 3 |
|---|---|---|---|---|---|---|
| 1 | T-tower, X in 3Z, X >= 3 | K89 `tower_deep`, `tower_six`; depth at d | none | T^d(X) = lambda^(3^d) + lambda^(-3^d), lambda + 1/lambda = X [PROVED, written, 5.2] | X = 3: 1.020, 2.182, 5.114, 12.606, 32.107 [COMPUTED]; rho_d >= 3^d ln(phi^2) / ln F_d -> infinity [PROVED] | d = 1: X = 3..15 (5 columns); d = 2: X = 3; none from d = 3 [KERNEL `band_tower`] |
| 2 | the tower's own columns read at the own level L (22a) | K89; depth at d only; L = v_3(X) + d - 1 [PROVED, 5.3] | none | d = 1: T(3^L u) = 27^L u^3 - 3^(L+1) u | read at d: row 1. Read at L: rho_L < 3 for u in {1, 2, 4, 5} at every L [PROVED, 5.3]; depth at L not supplied | at L: 4 columns per level (4.2) |
| 3 | S-tower (S3T, LTW), m >= 2 | S151 S3T, S156 LTW (written); depth at d | none | S^d(m) = (mu^(3^d) + mu^(-3^d))/sqrt3, mu + 1/mu = sqrt3 m [PROVED, written, 5.2] | m = 2: 1.020, 2.460, 5.982, 14.924, 38.163 [COMPUTED]; rho_d >= (3^d ln(sqrt3 + sqrt2) - ln sqrt3) / ln F_d -> infinity [PROVED] | d = 1: m = 2..11 (10 columns); d = 2: m = 2; none from d = 3 [KERNEL `band_twist`] |
| 4 | twisted towers of A_1 (AC; CE1/CR1 rulings) 6y = A m^3 + B m | S150, S153 (written); depth at 1 | none | A m^3 + B m, A = (a + b)^2 or 3(a - b)^2, beta^3 = a + b omega | level fixed at 1; no column at d >= 2 by construction | d = 1 only; the cone's points below F_1^3 are a search of the cone (completeness OPEN at level 1, S166), left out; the three named rulings are listed (4.1, 4.2) |
| 5 | lines: LCR, LA1, the 7-line 3m(m^2 - 7) | S152 (written); LCR is a criterion; 7-line depth at 1 | none | 7-line: 3m^3 - 21m | at d >= 2 the only lines on the record are rows 1 and 3 (L20; LR FALSE AS STATED at v = 2); 7-line: level 1 only | 7-line, d = 1: m = 1..11 (10 signed values, -18 at m = 1, 2 and 18 at m = 3, 8 of them twin columns; or 9 sizes, 7 of them twin columns; corrected in S169) |
| 6 | conics: CQR, CP1 | S153 (written); CQR a criterion; CP1 depth at 1 | none | d phi(beta_0 + m beta_1) | no conic at d >= 2 (CW2, CPR FALSE AS STATED); level 1 only | d = 1 only (part of row 4's search) |
| 7 | level map LMAP | S152 (written); depth at v from N_v(X -+ theta_v) = N_1(T^(v-1)(X) -+ theta_1) | none | X in Z: row 1. X in O_1 not in Z: no point is given by a law on the record | X in 3Z: row 1. Otherwise no size law: MISSING (5.4) | as row 1 |
| 8 | UCN, RCR1, LEQ | S154, S156 (written) | a lower point of the same pair (UCN, RCR1 keep the members); LEQ lifts a given image | - | - | - |
| 9 | CHL / CHL+ | S164 (written) | two points over one image (same pair) | - | - | - |
| 10 | PLN, PRL, UHY | S165 (written) | a point or image on the plane (same pair) | - | - | - |
| 11 | short forms (LSF6) | S158 (MEASURED) | the pair (coset condition per pair) | - | - | - |
| 12 | glue of K108 | K108 `tooth_glue_iff` | the column y | - | - | its own tower point (t = 0) is row 2 |

### 4.1 Every column with rho_d < 3 at d = 1..5, depth supplied at d (section 3 of the output)

| row | d | parameter | 6y | members | twin |
|---|---|---|---|---|---|
| 1 | 1 | X = 3 | 18 | 17, 19 | yes |
| 1 | 1 | X = 6 | 198 | 197, 199 | yes |
| 1 | 1 | X = 9 | 702 | 701, 19 * 37 | no |
| 1 | 1 | X = 12 | 1692 | 19 * 89, 1693 | no |
| 1 | 1 | X = 15 | 3330 | 3329, 3331 | yes |
| 1 | 2 | X = 3 | 5778 | 53 * 109, 5779 | no |
| 3 | 1 | m = 2 | 18 | 17, 19 | yes |
| 3 | 1 | m = 3 | 72 | 71, 73 | yes |
| 3 | 1 | m = 4 | 180 | 179, 181 | yes |
| 3 | 1 | m = 5 | 360 | 359, 19^2 | no |
| 3 | 1 | m = 6 | 630 | 17 * 37, 631 | no |
| 3 | 1 | m = 7 | 1008 | 19 * 53, 1009 | no |
| 3 | 1 | m = 8 | 1512 | 1511, 17 * 89 | no |
| 3 | 1 | m = 9 | 2160 | 17 * 127, 2161 | no |
| 3 | 1 | m = 10 | 2970 | 2969, 2971 | yes |
| 3 | 1 | m = 11 | 3960 | 37 * 107, 17 * 233 | no |
| 3 | 2 | m = 2 | 17442 | 107 * 163, 17443 | no |
| 5 | 1 | m = 1, 2, 3 | 18 | 17, 19 | yes |
| 5 | 1 | m = 4 | 108 | 107, 109 | yes |
| 5 | 1 | m = 5 | 270 | 269, 271 | yes |
| 5 | 1 | m = 6 | 522 | 521, 523 | yes |
| 5 | 1 | m = 7 | 882 | 881, 883 | yes |
| 5 | 1 | m = 8 | 1368 | 1367, 37^2 | no |
| 5 | 1 | m = 9 | 1998 | 1997, 1999 | yes |
| 5 | 1 | m = 10 | 2790 | 2789, 2791 | yes |
| 5 | 1 | m = 11 | 3762 | 3761, 53 * 71 | no |

Every member listed is all-deep at its d (checked from the factors, 0 exceptions), as the construction forces. At
d = 3, 4, 5 the list is empty for rows 1 and 3 [KERNEL `band_tower`, `band_twist`]; rows 4 to 6 have no column at
d >= 2. Rows 8 to 12 give no size: they take the pair.

### 4.2 Row 2 and the named rulings read at the own level (section 4 of the output)

The counts of columns of own level exactly L below F_L^3, at L = 1..5 [COMPUTED, complete for each ruling]:
- T (row 2): 4, 4, 4, 4, 4 (X = 3^L u, u = 1, 2, 4, 5);
- S (row 3 at d = 1): 7, 8, 9, 9, 9 (m = 3^L k or 3^L k -+ 1, k = 1, 2, 4);
- 7-line: 6, 9, 8, 8, 8.

The columns all-deep at their own level L >= 2 (depth supplied at 1 only; the factors decide):

| L | ruling, parameter | 6y | members | twin |
|---|---|---|---|---|
| 2 | T, X = 18 | 5778 | 53 * 109, 5779 | no (the tower T^2(3)) |
| 2 | S, m = 10 | 2970 | 2969, 2971 | yes |
| 2 | S, m = 18 | 17442 | 107 * 163, 17443 | no (the tower S^2(2)) |
| 2 | S, m = 35 | 128520 | 128519, 128521 | yes |
| 2 | 7-line, m = 4 | 108 | 107, 109 | yes |
| 2 | 7-line, m = 5 | 270 | 269, 271 | yes |
| 2 | 7-line, m = 9 | 1998 | 1997, 1999 | yes |
| 3 | T, X = 108 | 1259388 | 971 * 1297, 1259389 | no (p- = (8N + 1)(6N - 1), N = 162: the tooth a = 8, b = 6, w = 7774) |
| 3 | 7-line, m = 108 | 3776868 | 3776867, 3776869 | yes |
| 4 | S, m = 163 | 12991752 | 12991751, 12991753 | yes |
| 4 | 7-line, m = 81 | 1592622 | 1592621, 1592623 | yes |

At L = 5: none of the 21 columns is all-deep at 5. The other own-level columns, with their factors, are in the output
in full (T at L = 2 includes 46547 = 89 * 523, the refutation of 22a(i) at b = 6).

## 5. The size laws

### 5.1 The band analog of window_tower (K111 `LineSK111TowerBand`, PROVED in the kernel)

- `band_tower`: for X in 3Z, X >= 3, j >= 1: T^j(X) + 1 < F_j^3 iff (j = 1 and X <= 15) or (j = 2 and X = 3).
- `band_twist`: for m >= 2, j >= 1, with Sc(x) = 3x^3 - 3x: Sc^j(m) + 1 < F_j^3 iff (j = 1 and m <= 11) or
  (j = 2 and m = 2).
- The proof, in the machine's terms. One step of either tower multiplies a value of at least 6 (T) or 4 (S) by at least
  27 (`tc_27`, `sc_27`: T(y) - 27y = y(y^2 - 30), S(y) - 27y = 3y(y^2 - 10)). Three steps from the least start already
  pass 216 * 27^3 (T: 3 -> 18 -> 5778 -> 1.9 * 10^11; S: 2 -> 18 -> 17442 -> 1.6 * 10^13), so
  T^j(X), S^j(m) >= 216 * 27^j = (6 * 3^j)^3 > F_j^3 for every j >= 3 (`tower_cube`, `twist_cube`, `cube_floor_lt`).
  The floor's cube grows by a factor 27 per level, the tower by a factor of at least 27 per step and in fact by its
  own cube. At j = 1, 2 the iff is the finite check against 4913 and 148877 (`cube_ge`, `sc_ge`).
- File: 8 theorems and 1 definition (`Sc`); built clean on the first build, one thread, log outside work/S;
  audit section 5.5.

### 5.2 The closed forms of the two towers (PROVED, written)

- T(lambda + 1/lambda) = lambda^3 + lambda^-3, so T^d(X) = lambda^(3^d) + lambda^(-3^d) with lambda the larger root of
  t^2 - X t + 1. At X = 3, lambda = phi^2 and T^d(3) = L_(2 * 3^d), the Lucas number [checked d = 1..5].
- S(x) = T(sqrt3 x)/sqrt3 (S151), so S^d(m) = (mu^(3^d) + mu^(-3^d))/sqrt3 with mu + 1/mu = sqrt3 m; at m = 2,
  mu = sqrt3 + sqrt2.
- So ln(6y) = 3^d ln lambda + O(lambda^(-2 * 3^d)) against ln F_d = d ln 3 + ln 6 + o(1):
  rho_d = 3^d ln lambda / (d ln 3 + ln 6) (1 + o(1)) -> infinity, doubly exponential in d against a floor that grows
  geometrically. The least column is at X = 3 (ln lambda = 0.9624) and at m = 2 (ln mu = 1.1462): both towers are
  increasing in the start. For every fixed k the tower column passes F_d^k from d = d_k on, with
  3^(d_k) ln lambda > k (d_k ln 3 + ln 6).
- In size-level terms: the band level of T^d(3), the least L with T^d(3) + 1 < F_L^3, is about
  (3^d ln phi^2 - ln 216) / ln 27 = 0.29 * 3^d - 1.6, while the depth is supplied at d.

### 5.3 The own-level law (PROVED, written; this is the reading of 22a)

- For 3 | x: T(x) = x(x^2 - 3) with v_3(x^2 - 3) = 1, so v_3(T(x)) = v_3(x) + 1, and v_3(T^d(X)) = v_3(X) + d. The column
  y = T^d(X)/6 has own level L = v_3(X) + d - 1, while `tower_deep` supplies the depth at d only.
- d = 1, X = 3^L u, 3 not dividing u: T(X) + 1 < F_L^3 iff u in {1, 2, 4, 5}, at every L >= 1. With t = 3^L:
  F_L^3 - T(X) - 1 = (216 - u^3) t^3 - 108 t^2 + (18 + 3u) t - 2. For u <= 5 it is positive, since
  (216 - u^3) t^3 >= 91 t^3 > 108 t^2 (t >= 3). For u >= 7, T(X) + 1 - F_L^3 = (u^3 - 216) t^3 + 108 t^2 - (18 + 3u) t + 2
  is positive, since u^3 - 216 >= (127/343) u^3 >= 18.1 u >= 18 + 3u and t^3 >= t. Checked on X <= 300 (4.2).
- d >= 2: T^d(X) + 1 < F_L^3 at the own level only at (d, X) = (2, 3). For v_3(X) = 1 this is `band_tower` (L = d). For
  v_3(X) = e >= 2: T(x) >= x^3/2 for x >= 3 gives ln T^d(X) >= 3^d (e ln 3 - ln 2 / 2) + ln 2 / 2, against
  ln F_L^3 < 3((e + d) ln 3 + ln 2); at d = 2 the difference is 6.59 e - 11.8 > 0 for e >= 2, and it grows with d
  [checked: T^2(X), X <= 300, only X = 3; S^2(m), m <= 300, only m = 2].
- The same reading for S at d = 1: v_3(S(m)/6) = v_3(m(m^2 - 1)/2) = v_3 of the one of m - 1, m, m + 1 divisible by 3,
  so own level L means m = 3^L k or 3^L k -+ 1 with 3 not dividing k, and S(m) + 1 < F_L^3 holds exactly for
  k = 1, 2, 4 once L >= 3 (k = 4 with + 1 needs 24 t^3 > 252 t^2 + 6t + 2, t = 3^L >= 27; k = 5 gives 375 t^3 > 216 t^3).
  So 9 columns per level from L = 3 on [PROVED, written; counts 7, 8, 9, 9, 9 COMPUTED].
- For any level-1 ruling 6y = A m^3 + B m (A > 0): the own level L forces m into at most three classes mod 3^L (m = 0 and
  the 3-adic roots of A m^2 + B), and c + 1 < F_L^3 forces m < (216/A)^(1/3) 3^L (1 + o(1)) once 3^L is large against
  |B|/A. So each ruling gives a bounded number of own-level band columns per level, and none once A > 216 at large L
  [PROVED, written].
- Depth: the depth these columns carry is at level 1 (or at d), by construction. Depth at the own level L is not
  supplied by any law on the record (22a(i) FALSE AS STATED at b = 6: 46547 = 89 * 523).

### 5.4 LMAP: what is missing

- LMAP (S152): for X in O_1, N_v(X -+ theta_v) = N_1(T^(v-1)(X) -+ theta_1); X lies in A_v iff W = T^(v-1)(X) lies in
  A_1, with the members of W. For X in Z this is row 1. The record gives no point with X in O_1 outside Z: LMAP is a
  criterion there.
- Size for such an X, if one were given: write the three embeddings x_j. If every |x_j| <= 2, X is a sum of roots of
  unity (Kronecker), W stays in [-2, 2] at every embedding and the members stay in {+-1, +-3}: no column. If some
  |x_j| = 2cosh(t_j) > 2, that embedding of W is 2cosh(3^(v-1) t_j), and the member is that factor times
  |2cos(3^(v-1) alpha_i) -+ theta_i| at the other embeddings. A lower bound for these last factors (how close
  3^(v-1) alpha_i can come to the angles of theta_i) is what is missing for a size law; prior art for such bounds:
  linear forms in logarithms (Baker). Status: no size law, MISSING; no point given.

### 5.5 Audit

`session168_axioms.txt`: 1449 lines (the 1441 of S167 plus 8), 0 sorryAx. Every K111 theorem uses propext,
Classical.choice and Quot.sound at most.

## 6. Counterpoint and adjudication

**The result.** Outcome B, as pre-registered. No construction on the record yields, at unboundedly many levels, a column
with both members all-deep at the level of the depth and rho below a fixed bound:
- the two towers have rho_d -> infinity, and no column below F_d^3 from d = 3 on [KERNEL `band_tower`, `band_twist`];
- the A_1 constructions (rows 4 to 6, the 7-line) supply depth at level 1 only;
- LMAP gives no point outside the integer tower;
- rows 8 to 12 take the pair, a lower point of the same pair, or the column as input.

**Counterpoint.** The test reads the constructions on the record, and a construction may yield columns it does not
list. For each row with unbounded rho:

| row | what could still bring a column below F_d^3 at a high level | does the record decide it |
|---|---|---|
| 1, T-tower | a small parameter | yes: X = 3 is the least start and `band_tower` covers every X in 3Z |
| 1 | a divisor of a member | yes, as a route through the pair: every all-deep number divides a level-d leg at some base (K108 `tooth_glue_iff`), so a small divisor column is a column y given as input (row 12); the record has no law choosing the base for a given small y (DTO FALSE AS STATED, S149) |
| 1 | a change of the level at which the depth is read | partly: at the own level L the columns T(3^L u), u in {1, 2, 4, 5}, sit below F_L^3 at every L [PROVED, 5.3], but the depth at L is not supplied: 22a(i) FALSE AS STATED at b = 6 (S149); computed here: 1 column of 4 all-deep at its own level at L = 2 (the tower T^2(3)), 1 at L = 3 (1259388, not twin), 0 at L = 4, 5 |
| 3, S-tower | a small parameter | yes: m = 2 is the least start and `band_twist` covers every m >= 2 |
| 3 | a divisor of a member | as row 1 (K108) |
| 3 | a change of level | partly: 9 own-level band columns per level from L = 3 [PROVED, 5.3]; all-deep at their own level: 3 at L = 2 (two twins and the tower S^2(2)), 0 at L = 3, 1 at L = 4 (12991752, twin), 0 at L = 5; no law supplies it |
| 4-6, A_1 | a change of level | partly: each ruling gives a bounded number of own-level band columns per level [PROVED, 5.3]; the 7-line: 3, 1, 1, 0 all-deep at L = 2..5; the cone as a whole is not enumerated (completeness OPEN, S166) |
| 7, LMAP | an irrational X in O_1 with T^(v-1)(X) in A_1 | no: no such point is given, and its size needs a lower bound on 2cos(3^(v-1) alpha) -+ theta (MISSING, 5.4) |
| 5-11 at d >= 2 | an A_v point below F_v^3 found by structure | WCV at F_v^3 (section 3): a generic lattice of O_v's covolume holds no point of the band region from v = 5 on (e^-93.4); LSF6: a sparse form cannot hold the mean log size 3 ln F_v / 3^v (0.20 at v = 5) |

The own-level columns all-deep at their own level appear at about the rate a column of that size and class has both
members prime: 7, 2, 2, 0 at L = 2..5 against the estimate 2.35, 1.08, 0.72, 0.46 (HEURISTIC, 12 C_2 / (ln c)^2 per
column; the excess at L = 2 is the three level-2 window twins 18, 45, 333 on the 7-line and the two towers).

**Adjudication.**
- What the test decides: on the record, the size and the depth of a construction never meet in the band at a growing
  level. The depth comes from a norm form of degree 3^d (towers, LTW, LMAP), and its size is a 3^d-th power, against a
  floor whose cube grows by 27 per level. Where the size fits (the own-level reading of the A_1 rulings), the depth is
  supplied at level 1 and is reached at the own level L only at the rate of chance, and on each ruling the number of
  candidates per level is bounded, so the expectation over all levels converges (2.4 to 2.5 beyond L = 5 on the three
  named rulings, HEURISTIC; corrected in S169: the manager's coarser sum gives 2.52 against 2.43, and the 7-line count
  is 8, 9, 9 at L = 6, 7, 8).
- What it leaves open:
  - LMAP at an irrational X (no point given, no size law);
  - the A_1 cone beyond the named rulings read at the own level (counted in S169 section 2.3: 17, 27, 31, 39, 36
    own-level band columns at L = 1..5, all-deep at the own level 8, 5, 5, 1 at L = 2..5; the sqrt3^L estimate of 8.4
    is replaced by these counts);
  - any construction not on the record.
- Prediction scorecard: outcome B held; the predicted readings for rows 1 to 12 held as written; the prediction for
  LMAP ("no size law can be written this session") held.

## 7. Consequence

| statement | touched? | status after S168 |
|---|---|---|
| bandOpen at unboundedly many v | its producer side: no construction on the record meets it; the towers are excluded from v = 3 by K111 | OPEN, MEASURED at v = 1..5 (unchanged) |
| ZAL | not touched | OPEN; held at v = 1..5 (manager's check) |
| windowFree | not touched (the window analog is K89 `window_tower`, C20) | OPEN |
| the converging statement (A_v has a window point at unboundedly many v) | not touched; WCV at F^3 gives the band analog the same generic verdict from v = 5 | OPEN |
| levelFree n and each rung of the chain (keepFree, deepFree, highSink, twinUnb) | not touched | OPEN, as in section 13 |

No status word changes. New: K111 (`band_tower`, `band_twist`), the closed forms (5.2) and the own-level law (5.3), and
the constraint C36 (section 9).

## 8. The next statement

### 8.1 What a producer must supply (one inequality between size and depth)

**PIQ.** A construction, from parameters with no pair as input, gives at unboundedly many levels d a column y with
3^d | y, both members all-deep at d, and

  6|y| + 1 < F_d^3,  that is,  d >= beta(y), where beta(y) is the least L with 6|y| + 1 < F_L^3.

With w = y/3^d off the teeth (for instance in a zone segment, `zone_twin`) such a column is a twin column, and PIQ at
unboundedly many d gives bandOpen there and twinUnb (`band_open_iff`, `band_twin_unb`). Measured gaps beta(y) - d on
the record: the towers about 0.29 * 3^d (5.2); the own-level reading of the A_1 rulings L - 1 (5.3).

### 8.2 The object closest to supplying it

The A_1 cone read at the column's own level: its columns meet the size side of PIQ at every level (rows 2, 4, 5;
5.3), and the depth is supplied at level 1. Read with sections 35 to 42 and section 12:
- [P] (section 35): the pair of generators is the weak point; on A_1 the pair is (1 - Z, 1 + Z), two apart.
- The link and LDF (sections 36, 37): a point of A_L gives one tower base whose left leg and right leg carry the two
  members, with cofactors N(1 - (1 + Z) mu) and N(1 + (1 - Z) mu), mirrors of each other under (Z, mu) -> (-Z, -mu).
  This is the owner's third direction in the record's terms: a left-leg walk and a right-leg walk aligned at one base,
  by a mirror, at any size.
- So the question the closest object asks is how the depth of an A_1 column climbs from level 1 to its own level L,
  and the record has one candidate mechanism: the column is a point of A_L (then the depth at L is the norm form of
  K_L, and the alignment at L is the mirror pair of LDF).

### 8.3 The statement: OLE (own-level EW on the cone)

**OLE.** For L >= 2: if a point of A_1 has a column y of own level L (3^L exactly divides y) with 6|y| + 1 < F_L^3 and
both members all-deep at L, then A_L has a point with the same members.

- Chain rung: OLE proves no rung. It decides which route the closest object can serve. If OLE holds, the own-level
  depth of an A_1 column is a band point of A_L, which WCV at F^3 makes generically absent from L = 5, so the A_1 route
  to PIQ needs a named structure of O_L (the wall of the converging statement, now in the band). If OLE fails, the
  depth at L arises outside A_L, and the alignment at L is not carried by the cone of its own level.
- Kernel: K109 `deep_window_twin` (the window form of EW <=), K110 `deep_two`, `band_cert`, `band_open_iff`; K111
  (the towers leave the band). K50-K111 do not decide OLE: it is a statement in K_L, which the kernel does not hold.
- Filter (section 12): the generator pair of A_L is an input that is not a residue (P2, as for the window base orbit,
  section 36), and the certificate step is the band form of P1 (K110). Pass in statement; as a converging use it still
  needs the producer.

### 8.4 Goal test of OLE (run now, levels 1 to 5)

What it decides, written first: whether OLE can be tested at all (columns of the kind it speaks of exist at L >= 2) and
at which levels a band point of A_L is possible by size; and whether the record already contradicts it.

Result [COMPUTED, section 4 of the output; WCV numbers from section 3]:
- Instances: 7, 2, 2, 0 own-level columns all-deep at L = 2, 3, 4, 5 on the named rulings (4.2).
- Already settled at L = 2, 5 of the 7 are points of A_2 on the record:
  - 963 (T^2(3)) on the integer tower;
  - 2907 (S^2(2)) on the twisted tower (LTW);
  - 18, 45, 333, window points of A_2 (EW => at v = 2, S151-S152).
  Open at L = 2: 495 (2970) and 21420 (128520).
- Size: the band region holds lattice points of O_L by the WCV bound at L = 2, 3, 4 (ln bound 26.45, 37.12, 29.23) and
  generically none at L = 5 (-93.39), where there is no instance.
- The count side of PIQ on the cone (HEURISTIC, written): the d = 1 points of A_1 have c = A - 3N(beta). |c| < C needs
  beta^3 = a + b omega within an angle of order sqrt(3N + C)/N^(3/2) of the axes where a + b = 0 (T-type) or a = b
  (S-type). So the number of points with |c| < C grows like sqrt C, and those of own level L in the band like
  sqrt(F_L^3)/3^L, about sqrt3^L. The named rulings give a bounded count; the rest of the cone, if the estimate
  holds, gives a growing one.
  - Corrected in S169 (manager's point 7, gated in `session169.md` 2.3): the counts do not follow this estimate.
    Columns of the cone below 10^3..10^7: 13, 43, 113, 292, 720 (local exponent 0.52, 0.42, 0.41, 0.39); own level
    L below F_L^3: 17, 27, 31, 39, 36 at L = 1..5 (lower bounds at L = 4, 5); all-deep at the own level: 8, 5, 5, 1
    at L = 2..5. MEASURED; the counts replace the estimate.
- Decision: OLE is testable at L = 2, 3, 4, and the record agrees with it on the 5 settled cases. It is aimed at.

### 8.5 The test that could fail (pre-registered; not run this session)

- Statement tested: OLE on the six open columns:
  - L = 2: 2970, 128520;
  - L = 3: 1259388, 3776868;
  - L = 4: 12991752, 1592622.
- Method: the coset enumeration of S157 (Z in O_L with 1 - Z in a prime above |1 - 6y| and Z = 1 + (unit) at the
  other), complete up to T2(1 - Z) <= B_L. The bound is fixed before the run: B_2 the S152 box, B_3 = 300 as in S157,
  B_4 written into the next session's pre-registration before the run.
- Prediction:
  - L = 2: a point of A_2 for both columns.
  - L = 3, 4: no point within B_L for at least one of the four. The generic number of band points per column is below 1
    there, by the S166 lattice step at F^3 (HEURISTIC).
  - So OLE is predicted FALSE AS STATED at L = 3 or 4.
- Breaking instance of the prediction:
  - a point of A_L for all four columns at L = 3, 4. Then the own-level depth is carried by A_L through L = 4, and WCV
    at F^3 caps it from L = 5.
  - or no point for a column at L = 2.
- Record (S169, manager's point 5): this test cannot return both verdicts. "None within B_L" is not FALSE AS STATED
  (S157 found none for 2267, 2269 and 2591, 2593, then S158 found points; LSF6, LST, LDS4 at v = 4). OLE stays OPEN
  with this test not run; a test that can fail needs a complete solution of the two-unit equation (`session169.md`
  7.4, 7.5).
- Record (S169, manager's point 4): the child below is decided by the kernel (K94 `aligned_iff_deep`, K108
  `tooth_glue_iff`, `iter_modEq`): the base exists for every all-deep column. Struck as a child.
- Child to open if OLE fails at a column (struck in S169): read that column's two members against the tower legs of level L (K108).
  Take the bases n_L, n_R with 6y - 1 | T^L(6 n_L) - 1 and 6y + 1 | T^L(6 n_R) + 1, and ask whether a single base
  carries both with mirror cofactors (the integer form of LDF):
  T^L(6n) - 1 = (6y - 1)(1 + (6y + 1) j) and T^L(6n) + 1 = (6y + 1)(1 + (6y - 1) j).

## 9. Mechanism, constraints, shadow

**Mechanism.**
- The depth the record can supply is a norm: a member is N_d(X - theta_d) or N_d(1 - Z), a product over 3^d
  embeddings.
- A linear element with a rational coefficient has every embedding at the scale of the coefficient. Its norm is
  therefore a 3^d-th power of that scale: the towers, T^d(X) = lambda^(3^d) + lambda^(-3^d).
- The floor's cube is F_d^3, of order 27^d. For a norm to sit below it, the element must be within a factor
  (216 * 27^d)^(1/3^d) -> 1 of a unit at almost every embedding. That is the window point geometry of S158 and S166,
  now in the band.
- The constructions on the record either keep every embedding large (towers: depth at d, size doubly exponential) or
  keep the level at 1 (the A_1 cone: size polynomial in 3^L, depth at 1). The own level of an A_1 column climbs with
  its 3-adic valuation; its depth does not.

**Constraints the next statement must respect:**
- C36 (new): the towers leave the band from level 3 on (`band_tower`, `band_twist`), so no step may take a tower column
  of level d >= 3 as a band column of its level.
- C35 (K110): the certificate is not the producer.
- C20 (`window_tower`).
- WCV, now at F^3 as well: no step may need a band point of A_v at v >= 5 found by size.
- LSF6, LST, LDS4 (sparse and steered forms fail from v = 4).
- 22a(i) FALSE AS STATED at b = 6: the 3-adic size of a parameter does not lift depth.
- DSO: double strikes at every level.
- The section 12 filter.

**The shadow.** The depth lift from level 1 to the own level: for a column of A_1 whose 3-adic valuation is L, the
object that would make both members prime, or two-prime teeth -+1 mod N_L (corrected in S169, manager's point 6: a
prime member of such a column is deep at L by `prime_deep`, and the splitting in K_L is automatic for it).
- Candidates:
  - a point of A_L with the same members (OLE);
  - a single tower base of level L carrying both members with mirror cofactors (LDF in integers, K108); struck in
    S169: it exists for every all-deep column (K94, K108, `iter_modEq`);
  - a relative norm chain A_L -> A_(L-1) -> ... -> A_1 ending at the column's A_1 point (LHN, UCN).
- The test of 8.5 cannot separate them (S169 record point 5).

## 10. Laws and scorecard

| name | statement | status |
|---|---|---|
| BT | T^j(X) + 1 < F_j^3 iff (j = 1, X <= 15) or (j = 2, X = 3), for X in 3Z, X >= 3, j >= 1 | PROVED, K111 `band_tower` |
| BS | Sc^j(m) + 1 < F_j^3 iff (j = 1, m <= 11) or (j = 2, m = 2), for m >= 2, j >= 1 | PROVED, K111 `band_twist` |
| CHB | T^d(X) = lambda^(3^d) + lambda^(-3^d); S^d(m) = (mu^(3^d) + mu^(-3^d))/sqrt3; rho_d -> infinity for both towers | PROVED (written, 5.2); T^d(3) = L_(2 * 3^d) checked d = 1..5 |
| OWN | own level of T^d(X)/6 is v_3(X) + d - 1; at d = 1 the band columns of own level L are T(3^L u), u in {1, 2, 4, 5}, at every L; at d >= 2 only (2, 3); for S, 9 per level from L = 3; every level-1 ruling gives a bounded number per level | PROVED (written, 5.3); counts COMPUTED at L = 1..5 |
| WCV3 | Vol(B_v)/covol(O_v) <= F_v^(6s) m(s, s)^(3^v)/covol; e^-93.4 at v = 5, tending to 0 | PROVED inequality (the proof of WCV as written, with X_v = F_v^3); numbers COMPUTED |
| PIQ | a producer gives, at unboundedly many d, depth at d with 6|y| + 1 < F_d^3 | OPEN; no construction on the record meets it |
| OLE | an own-level band column of A_1 all-deep at its own level L >= 2 is a point of A_L | OPEN; 5 of 7 settled cases at L = 2 agree; the test of 8.5 not run and cannot fail as written (S169); next: OLE2 (`session169.md` 7.5) |

| pre-registered | outcome |
|---|---|
| outcome B | held |
| rows 1, 3: rho unbounded | held, PROVED (K111, CHB) |
| row 2: rho_L < 3 at every L, depth at L not supplied | held, PROVED (OWN); own-level depth at the rate of chance |
| rows 4-6: level 1 only | held |
| row 7 LMAP: no size law this session | held (MISSING: a Diophantine lower bound, 5.4) |
| rows 8-12: pair in | held |
| gate | all numbers reproduced |

## 11. Files

- `session168.md` (this file), `session168a.py` with `session168a_out.txt`, `session168_axioms.txt`.
- `C:/dev/primes/proofs/LineSK111TowerBand.lean` (8 theorems, 1 definition; imports LineSK110Tooth), its olean, and the
  import and print lines added to `LineSAxioms.lean`.
- Record points applied in `session167.md` (sections 0, 6, 8, 9), `unstick_S.md` section 42, `STATE.md`, `TREE.md`,
  `line_S_construction.md`.

## 12. Record (S169): the manager's check of S168

**What the manager checked independently.**
- S168 is committed and pushed (66a2808).
- K111 rebuilt alone on one thread: exit 0, empty log; the olean written from the manager's own build.
- Own audit of the 8 names: at most propext, Classical.choice, Quot.sound. LineSAxioms rebuilt: 1449 lines, 0 sorryAx,
  identical to `session168_axioms.txt`.
- Every statement of the file read; `band_tower` and `band_twist` are as reported.
- The manager's own script reproduces:
  - `band_tower` and `band_twist` against direct evaluation at j = 1..6 (X = 3..300 in 3Z, m = 2..300): 0 mismatches;
  - T^d(3) = L_(2 * 3^d) and the closed form of S^d(2), d = 1..5; v_3(T^d(X)) = v_3(X) + d;
  - own-level counts: T 4 per level; S 7, 8, 9, 9, 9; 7-line 6, 9, 8, 8, 8;
  - the 11 columns all-deep at their own level and the estimates 2.35, 1.08, 0.72, 0.46;
  - all 27 rows of table 4.1, the two teeth (w = 7774 and w = 323), and d = 2 at the own level (only X = 3 and m = 2).

**What the manager did not check.** The script line by line; the proofs of CHB and OWN beyond reading (OWN's two
inequalities for T checked by hand); section 5.4; "5 of the 7 settled cases at L = 2".

**Corrections (applied in place above).**
1. Table 4 row 5(e): the 7-line at d = 1, m = 1..11, gives 10 signed values (-18 at m = 1, 2; 18 at m = 3), 8 of them
   twin columns; or 9 sizes, 7 of them twin columns.
2. Section 6: the estimate beyond L = 5 is 2.4 to 2.5, HEURISTIC (coarser sum 2.52 against 2.43; the 7-line count is 8,
   9, 9 at L = 6, 7, 8, not constant).
3. Section 8.5: the child (one base carrying both members with one j) is decided by the kernel. Both factorizations
   hold with one j exactly when 36y^2 - 1 | T^L(6n) - 6y, the left side of `tooth_glue_iff` (K108); `aligned_iff_deep`
   (K94) gives a base X, and X + t(36y^2 - 1) lies in 6Z for some t (`iter_modEq`). Instances: y = 18, L = 2: n = 168;
   y = 495, L = 2: n = 97165; y = 747, L = 2: n = 362947; y = 135, L = 3: n = 934 (reproduced in S169, with three
   more). Struck as a child and as shadow candidate (b).
4. Section 8.5: the test cannot return both verdicts as written. "None within B_L" is not FALSE AS STATED (S157 found
   none for 2267, 2269 and 2591, 2593, then S158 found points; LSF6, LST and LDS4 at v = 4). OLE is OPEN with its test
   not run. A test that can fail: `session169.md` 7.4.
5. Section 9: in the band, "all-deep at its own level" means each member is prime (`prime_deep`) or a two-prime tooth
   product (`deep_two`). Of the 11 columns, 8 are twin columns and 3 are tooth columns (5778, 17442, 1259388). The
   splitting in K_L is automatic for a prime member; the shadow is reworded.
6. Section 8.4 and idea 43-ii: the cone count does not follow sqrt C or sqrt3^L. The manager's coordinates:
   O_1 = Z[theta], theta^3 = 3 theta + 1; Z = z0 + z1 theta + z2 theta^2; cone (z0 + z2)(z0 + 3 z2) = z1(z1 + z2);
   c = Tr Z + N Z, counted when 18 | c and both members are all-deep at 1; box |z0 + z2|, |z1| <= R. Columns below
   10^3..10^7 at R = 12000: 13, 43, 113, 292, 720 (box growth at 10^6: 279, 286, 290, 292; at 10^7: 667, 691, 710,
   720). Own level exactly L, below F_L^3, at L = 1..5: 17, 27, 31, 39, 36 (L = 4: 35, 37, 38, 39 and L = 5: 23, 28,
   33, 36 across the boxes; lower bounds). All-deep at the own level: 8, 5, 5, 1 at L = 2..5 (twin columns 6, 4, 5, 1).
   Extra columns beyond the 11: 4482; 810, 103842, 3531600; 32562, 19030788, 107353512; 386370. Gated in my own
   coordinates in `session169.md` 2.3.
