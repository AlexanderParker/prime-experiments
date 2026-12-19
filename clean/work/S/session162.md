# Session 162: read the shadows of sessions 148 to 161 together, select, and test the window base orbit

Child of S161. Line S. Target: read the shadows of sections 21 to 34 of `unstick_S.md` together (as section 8 did for
C19-C32), filter the open items (section 12 form), select one object, and run its first test at levels up to 3.

Record: the manager's check of S161 is written in `session161.md` section 11.

## 1. Gate: the manager's candidate (the link)

**Statement, for every v >= 1.**
- Let Z be a point of A_v whose members m1 = |N(1 - Z)| and m2 = |N(1 + Z)| are primes. Then (1 - Z) = P and
  (1 + Z) = Q are primes of degree one (S161).
- Let r1 be the root of T^v(x) + 1 mod m1 with P = ker(theta -> r1), and r2 the root mod m2 with Q = ker(theta -> r2).
- An integer X with X = r1 mod m1 and X = -r2 mod m2 then has m1 | T^v(X) + 1 and m2 | T^v(X) - 1, and
  X/theta = Z modulo P and modulo Q.

**Proof.**
- T^v(X) + 1 = T^v(r1) + 1 = 0 mod m1.
- T is odd, so T^v(X) - 1 = T^v(-r2) - 1 = -(T^v(r2) + 1) = 0 mod m2.
- theta is a unit (N(theta) = -1). Mod P, theta = r1 = X, so X/theta = 1 = Z. Mod Q, theta = r2 = -X, so
  X/theta = -1 = Z.
- With X = 6n, the column's centre 6y has 6y -+ 1 = the members. Then T^v(6n) = -6y mod m1 m2 = 36y^2 - 1: the tower
  point of n lies on y's double tooth (K64 `tooth_law`, K108).
- The 3^v x 3^v pairs (r1, r2) give the 9^v double-tooth base residues mod m1 m2 (law BS).
- Galois moves both roots by the same c_t, so the class d of S161 is one orbit of 3^v residues. The link holds as
  stated, for every v.

**The instance (reproduced, `session162a_out.txt` section 1).** Z = c_0 + c_1 - c_5 - c_6 = (2, 1, 0, 0, 0, -1, -1, 0, 0),
N(1 - Z) = -107, N(1 + Z) = 109.
- 1 - Z vanishes at r = 99 mod 107 and 1 + Z at s = 95 mod 109. The base residue is X = 10478 mod 11663 = 6 * 5634,
  so n = 5634 and X = 33804 as stated.
- The nine bases of its class are 442, 2293, 2306, 5634, 6405, 8915, 10410, 10623, 11287. Each has 107 | T^2(6n) + 1
  and 109 | T^2(6n) - 1.
- 81 bases mod 11663 have both divisibilities.

**A fact about the record, confirmed.** Sessions 151 to 161 do not use the double tooth or `tooth_glue`. Sections 17, 21
and 22 ended on it. The link joins the two halves: the S147-S149 objects (bases, teeth) and the S150-S161 objects (the
elements of O_v).

## 2. The read: sections 21 to 34

Each line gives the object, and whether its construction takes the twin pair (or its two primes) as input or
produces a pair.

| section (session) | object | pair in or out |
|---|---|---|
| 21 (148) | the level-v tower point on the second member's tooth; y's double tooth | in: y given, the tooth is read for it |
| 22 (149) | the aligned columns of level v in the band against the deep teeth (K108) | in for the tooth; 22a(i) (the tower's own aligned columns) produces columns, FALSE AS STATED |
| 23 (150) | the pair of elements (xi, eta) carrying the two members; the unit relating them (EMU) | in: the landings |
| 24 (151) | a pair (alpha, 2 - alpha) of O_v with both norms below F_v^2 (EW) | in for 24-i; 24-ii (mixed towers) produces deep members beyond the window |
| 25 (152) | the lowest-degree curve in A_2 through a window point | in: through a given point; a curve would produce pairs (deep, not twin) |
| 26 (153) | a parametrization of A_2 by the isotypic parts (the level-2 CE1) | out: a parametrization produces every point; never run (26-i) |
| 27 (154) | the lift set: points of A_(v-1) that are delta/sigma of a point of UCN_v | out: the lift produces an A_v point from an A_(v-1) point, same pair |
| 28 (155) | the cross point at every level; lift sets for beta != 1 | out at beta = 1 (tower, column 18); LXP FALSE AS STATED at v = 3 |
| 29 (156) | the RCR1 families inside A_2 at the level-3 columns | out in form (families); in for the test (the 254 rows) |
| 30 (157) | the coset {pi in P : pi = 2 mod Q} | in: the pair of primes |
| 31 (158) | short-cosine window points | out as a family; LSF6 FALSE AS STATED at v = 4 |
| 32 (159) | x = eps pi, steered by the unit lattice | in: a generator of P |
| 33 (160) | descent paths on f; the two-sided descent | in: generators of P (and of Q) |
| 34 (161) | the class set C_v(p) and the lift over a class | in for C_v(p); out for the lift over a class (34-ii) |

**The families** (counted by the sections that carry at least one idea of the family):

- **[P] The prime pair and its two generators, two apart.** The pair (P, Q) above (p, p + 2) and an element x in P with
  2 - x generating Q. Ideas 21 (double tooth), 22b, 23-i, 24-i, 30-i, 31-i, 32-i, 32-ii, 33-i, 34-i, and the link of
  section 1. **11 of 14 sections**: 21, 22, 23, 24, 27 (pair kept), 29, 30, 31, 32, 33, 34.
- **[F] Families inside A_v (curves, towers, parametrizations).** 24-ii, 25-i, 25-ii, 26-i, 26-ii, 28-i, 29-ii, 31-ii.
  **7 sections**: 24, 25, 26, 28, 29, 31, and 22a. They produce members deep at v for every parameter; the window is
  reached only at points.
- **[U] Across levels (relative norm, lift, class).** 26-ii, 27-i, 27-ii, 28-ii, 29-i, 30-i, 32-i(ii), 34-ii.
  **7 sections**: 26, 27, 28, 29, 30, 32, 34.
- **[E] Units and the log lattice.** 23-i, 24-i, 31-i, 32, 33. **5 sections**.
- **[T] Teeth and size in the band.** 21 (TT), 22b, 16b. **2 sections**.

**Ideas of sections 21 to 34 never run:**
- 21a (the lift of a level-0 certificate);
- 22b(i), (ii) (the deep teeth as a field; aligned columns off every tooth);
- 23-ii(ii);
- 24-i(ii) (window points as one orbit of a transformation);
- 24-ii(ii) (mixed towers T^a S^b);
- 25-ii (rulings of A_1 read at level 2);
- 26-i (the level-2 analog of CE1), 26-ii(ii);
- 27-i(ii), 27-ii;
- 28-ii;
- 29-i, 29-ii;
- 30-i(i) (LEQ on the H_2 fibre);
- 31-ii (3-power sine products);
- 32-i(ii), 32-ii;
- 33-i, 33-ii;
- 34-i, 34-ii.

## 3. Filter table (form of section 16): the open items of sessions 148 to 161

| item | converging use, one line | inputs | reaches the step? | verdict |
|---|---|---|---|---|
| K107 band and side law TT (S148) | a certified band past F_v^2: a leg divisor below F_v^3 is prime or two leg primes; TT places the composites on teeth | P1 (band), Sh1 (side law on w) | in the band, only with the side law | pass in core (K107); the side law is Sh1 |
| 21a lift of a level-0 certificate (S148) | the base x' with T^v(6x') = 6x mod d | Sh1 | no | reject (Sh1) |
| least double-tooth base, DTO (S149) | an offset of the double-tooth base from a walk object | Sh1, Sh6 | no | reject; DTO FALSE AS STATED |
| 22b aligned columns off the deep teeth (S149) | an aligned column (K108) off every deep tooth in the band is twin | P1 (band, K107), teeth as positions | yes in the band | pass in statement; never run |
| EM / EMU (S150) | the two member elements 2 apart (up to a unit) | P1 at the window (via EW); P2 (units) | yes in the window (= EW) | pass in the window; EM FALSE AS STATED outside |
| EW and A_v window points (S151) | a window point of A_v is a twin of level >= v (K109) | P1 | yes | pass (the line's object) |
| 24-i covering of the fundamental domain (S151) | a measure that the two translates meet | Sh6 (a density) | no | reject (counting) |
| towers T^v, S^v, T^a S^b, LTW (S151, S156) | deep members at every v | Sh2 (no ceiling) | no: beyond the window | reject (Sh2) |
| lines, conics (S152, S153) | deep members for every parameter | Sh2, Sh4 | no | reject; LR, CW2, CPR FALSE AS STATED |
| 26-i the level-2 analog of CE1 (S153) | a parametrization of A_2 whose window points are twins | P1 | yes, if it reaches the window at every level | pass in statement; never run |
| UCN lift, lift set, LEQ (S154-S156) | an A_v point from an A_(v-1) point, same pair | P1 at v (K109) | yes for pairs of level >= v | pass in statement; UCN-3, LXP FALSE AS STATED; no lift in the boxes |
| coset enumeration, steering, descent (S157, S159, S160) | a window point of a given pair | P1, Sh5 (the pair is given) | no: the pair is an input | reject as a converging use; a check of EW => |
| short forms (S158) | a polynomial family of window points | P1 | yes in statement | pass in statement; LSF6 FALSE AS STATED at v = 4 |
| LCD, the lift over a class (S161) | over a class with an A_(v-1) point, a class above it with an A_v point | P1 | yes in statement | pass in statement; LPP FALSE AS STATED on file |

## 4. The weak point

**[P], the prime pair and its two generators two apart.** Eleven of the fourteen sections point at it.
- The link of section 1 shows that the double tooth of sections 17, 21 and 22 is the same object in the base
  coordinate.
- Every construction since S157 takes the pair as its input. The producers ([F], [U]) either land beyond the window
  (towers, curves) or need a lower point of the same pair (lifts).

**What a new idea must respect:**
- C1-C34, and the false-as-stated laws of sessions 148 to 161:
  - CW, FW (S148);
  - DTO and 22a(i) (S149, S150);
  - EM (S150);
  - LR (S152);
  - CW2, CPR (S153);
  - SNF, SNF', RCW, MAP (S154);
  - LCU for L_T, LCU-b (S155);
  - LXP (S156);
  - UCN-3 (S157);
  - LSF6 (S158);
  - LST, LST3 (S159);
  - LDS4 (S160);
  - LPP (S161).
- The proved laws in force: K107, K108, K109, LHN, LTW, S3T, CE1, CR1, RN, RCN, LEQ, LCD.

## 5. The selection: the window base orbit, with the double-tooth factorization

**Object, in its own coordinate.** For a window point Z of A_v with members m1, m2: the base residues
X mod m1 m2 with X = r1 mod m1 and X = -r2 mod m2 (section 1), one Galois orbit of 3^v residues on y's double tooth.

**The law it rests on.**
- K64 `tooth_law` and K108 `tooth_glue_iff` (the double tooth exists iff both members are deep at v).
- The link (section 1).
- LCD in base form: one tower step n -> 36n^3 - 3n carries the orbit to the orbit of the image class. This holds
  because theta_(v-1) = T(theta_v), T(X) = T(r1) mod m1, and (a) = P restricted.
- The new law, LDF (section 6): **the two legs of a double-tooth base factor through Z with one shared element mu.**

**What it would give for the chain.** The tower supplies, at every level and every deep column, the prime pair
(P, Q) = ((m1, 6n - theta), (m2, 6n + theta)). A window point is a pair of generators of P and Q with sum 2. LDF writes
the tower's two leg elements as theta(1 - Z)(1 - (1 + Z)mu) and theta(1 + Z)(1 + (1 - Z)mu).
- So the converging statement, read in this coordinate, is: at unboundedly many v, the tower's prime pair on some
  window column carries a generator pair 2 apart.
- It gives windowFree through K109.
- The step it names is a unit equation in the tower's prime pair.

**Constraints it must respect:**
- C23 and the filter: the step is P1 through K109; the existence of the generator pair is P2 (the unit group).
- LPP: the class does not descend into the lower level's points on file.
- LDS4: at v = 4 the descent finds no generator pair for 1620.
- K108: the tooth exists iff both members are deep.

**Filter verdict.** Pass in statement (P1 at the step). The existence step is open.

**Why it is not a re-reading.** K108 says a tower point on y's double tooth exists. LDF says more: the two leg
elements of that point factor through one window point Z and one element mu, with the right cofactor the mirror of the
left one. No kernel law states a factorization in O_v.

## 6. The first test (pre-registered; the law and its proof were written in the header of `session162a.py` before the
run)

| id | statement (exact hypothesis) | decided by K50-K109? | breaking instance |
|---|---|---|---|
| LINK | for every point Z of A_v with prime members, the base X of section 1 has m1 \| T^v(X) + 1, m2 \| T^v(X) - 1; the 3^v conjugates give 3^v distinct bases on the tooth | no (roots of the tower polynomial mod the members) | a point whose base misses a divisibility, or a class with repeated bases |
| LDF | same hypothesis: mu = (X/theta - Z)/(1 - Z^2) is in O_v, and T^v(X) + 1 = N(1 - Z) N(1 - (1 + Z)mu), T^v(X) - 1 = -N(1 + Z) N(1 + (1 - Z)mu) | no (the kernel holds no element of O_v) | a window point on file with mu not integral or an identity off by any integer |
| TSB | for v >= 2, T(X) is the base of the image class at level v - 1: T(X) = T(r1) mod m1, -T(X) = T(r2) mod m2 | no (it is LCD in base form) | a point whose image vanishes at another root |

**Proof of LDF (written before the run).**
- X/theta - Z lies in P and in Q (the link), so in PQ = (1 - Z^2). Hence mu is in O_v.
- Then X/theta - 1 = (1 - Z)((1 + Z)mu - 1) and X/theta + 1 = (1 + Z)(1 + (1 - Z)mu).
- With N(X - theta) = T^v(X) + 1, N(X + theta) = T^v(X) - 1 and N(theta) = -1 (n = 3^v odd), both identities follow.
- The mirror (Z, mu) -> (-Z, -mu) carries the left cofactor 1 - (1 + Z)mu to the right one 1 + (1 - Z)mu.

**Prediction.** All three hold on every point on file, exactly.

**Scorecard:** section 7.

## 7. Results (`session162a.py`, `session162a_out.txt`; exact integers, compared after rounding at 320 digits)

| level | points on file | LINK | mu integral (largest rounding error) | left identity | right identity | class gives 3^v distinct bases on the tooth | TSB |
|---|---|---|---|---|---|---|---|
| 1 | 51 (the CE1 table of `session153a_v1.txt`, window rows) | 51 | 51 (7.9e-316) | 51 | 51 | 51 | - |
| 2 | 1918 (the twin rows of `session152a_pts2.txt`) | 1918 | 1918 (9.5e-309) | 1918 | 1918 | 1918 | 1918 |
| 3 | 39 (the distinct level-3 elements on file: 34 S160, 7 S158, 2 S157, with 4 coincidences) | 39 | 39 (1.1e-305) | 39 | 39 | 39 | 39 |

Examples:
- **Level 1, y = 3:** Z = (21, -9, -24), X = 275, mu = (-70, -378, -107). T(275) + 1 = 19 * 1094529 and
  T(275) - 1 = 17 * 1223297.
- **Level 2, (107, 109):** Z = (-4, -2, 0, 0, 3, 2, -1, -3, -3), X = 3243, mu = (-54974, -22714, ...).
  T^2(X) + 1 = -107 * (-370798858686602551448046148217).

| id | prediction | result | status |
|---|---|---|---|
| LINK | holds | 2008 of 2008 | **PROVED** (written, section 1); check 0 exceptions |
| LDF | holds | 2008 of 2008 | **PROVED** (written, section 6); check 0 exceptions |
| TSB | holds | 1957 of 1957 | **PROVED** (LCD in base form); check 0 exceptions |

## 8. Mechanism

- **The alignment of the two legs is one element.**
  - The double-tooth base X carries m1 on its left leg and m2 on its right leg (K108).
  - In O_v both leg elements X -+ theta factor through the window point Z, with cofactors 1 - (1 + Z)mu and
    1 + (1 - Z)mu built from one mu.
  - The right cofactor is the mirror of the left (Z -> -Z, mu -> -mu).
  - This is the owner's "mirror walk of the left leg aligned with a mirror walk of the right leg", in the ring: one
    element mu walks both legs.
- **The tower step keeps the alignment.**
  - N_rel(X - theta_v) = T(X) - theta_(v-1) (LMAP), and N_rel(theta_v) = theta_(v-1).
  - So the lower base T(X) factors through the image (a, b) with the cofactor N_rel(1 - (1 + Z)mu).
  - The class descends (TSB = LCD), and so does the cofactor.
- **What is left.**
  - The tower gives the prime pair at every level for free.
  - A window point is a generator pair of that prime pair with sum 2. Equivalently, it is a base X whose shared mu
    makes both cofactors' norms equal to the leg divided by the member.
  - This is a two-unit equation u pi + u' rho = 2 in the tower's prime pair. Prior art: unit equations in two
    S-units (finitely many solutions per pair, Siegel-Mahler); existence across pairs is not a finiteness statement.

## 9. Counterpoint and adjudication

**Counterpoint.** LINK and LDF are elementary (CRT and coprimality of P and Q). The check cannot fail unless the
proof is wrong, so the test is weak as a test.

**Adjudication.**
- The test confirms the identities on all 2008 points.
- The finding is the shape: one shared element and the mirror, joining the base line (S147-S149) and the field line
  (S150-S161).
- It does not produce pairs. The converging step stays where section 4 put it: a generator pair 2 apart in the tower's
  prime pair.
- The next test must be able to fail on its own terms.

## 10. Laws

- LINK: the class of a window point is an orbit of 3^v double-tooth base residues mod m1 m2. PROVED (written); 2008 of
  2008.
- LDF: X/theta = Z + (1 - Z^2) mu with
  - T^v(X) + 1 = N(1 - Z) N(1 - (1 + Z) mu),
  - T^v(X) - 1 = -N(1 + Z) N(1 + (1 - Z) mu),
  - the mirror (Z, mu) -> (-Z, -mu) exchanging the two cofactors.

  PROVED (written); 2008 of 2008.
- TSB: the tower step n -> 36n^3 - 3n carries the base orbit of Z to that of its image class. PROVED (LCD); 1957 of
  1957.
- K50-K109 decide none of these. No kernel file: these are statements in O_v, outside the kernel's tools, and no step
  of the twin argument.

## 11. Open items and the next test

- **Next test (the congruence part of the unit equation, in the tower's prime pair).**
  - For a window twin of level >= v (v = 1, 2, 3) and a class (P, Q), a generator pi of P needs a unit u with
    u pi = 2 mod Q.
  - That is: 2/pi mod Q must lie in the image of the global units in (O/Q)* = F_(p+2)*.
  - Pre-registered next law (UQS): the cyclotomic units map onto F_(p+2)* for every window member p + 2 of level >= v
    at v = 1, 2, 3. The congruence is then never the obstruction, and the window point is decided by the cofactor
    alone.
  - Breaking instance: a member whose unit image has index > 1. Then the classes split by a residue character, the
    structural rule 34-i(ii) asked for.
- 22b (aligned columns off every deep tooth in the band) and 26-i (the level-2 analog of CE1): the two producers that
  pass the filter in statement and were never run.

Files: `session162a.py`, `session162a_out.txt`. No kernel file.
## 12. Record (S163)

- The manager checked LINK and LDF independently, in Z[x]/(T^v(x) + 1) with exact polynomials. For each point the
  script finds the roots r1 and r2, builds X from the two congruences, and checks m1 | T^v(X) + 1 and m2 | T^v(X) - 1,
  that mu = (X/theta - Z)/(1 - Z^2) has integer coefficients, and the two ring identities
  X/theta - 1 = -(1 - Z)(1 - (1 + Z) mu) and X/theta + 1 = (1 + Z)(1 + (1 - Z) mu).
  - Level 1: the example reproduced. Z = (21, -9, -24), X = 275, mu = (-70, -378, -107),
    T(275) + 1 = 20796051 = 19 * 1094529, T(275) - 1 = 20796049 = 17 * 1223297.
  - Level 2: all 1918 twin rows pass; the four norms computed (resultants) on 96 of them, every 20th row.
  - Level 3: 41 points pass (the 7 forms of session 158 and the 34 vectors of session 160, coincidences not removed);
    the four norms on 6 of them.
- Not checked by the manager: the 51 level-1 table points; TSB on its own (it is LCD in base form, which the session
  161 check covered); the family counts and the rows of the filter table beyond reading them; the text changes in
  STATE.md, TREE.md, unstick_S.md sections 35 to 37 and line_S_construction.md.
- Session 162 is committed and pushed (5124afb). No kernel file, so no build and no axiom audit.
- UQS stays OPEN on the record and was not run in session 163. It reads a given pair; the table of section 2 files
  that input as Sh5 (the row of coset enumeration, steering and descent). Session 163 took 26-i, one of the two
  producers that pass the filter in statement and were never run.
