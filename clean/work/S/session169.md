# Session 169: the coupling of the two members, read across the record's devices

Child of S168 (`session168.md`). Brief of 2026-12-22: read the record's coupling devices (`unstick_S.md` sections 35
to 43) with the manager's check of S168; select one new coupling object other than "one element with two norms",
each candidate first tested by a count or a size; the OLE enumeration is not run. Labels: PROVED (kernel or written
proof), WRITTEN (argument written here or on the record, outside the kernel), COMPUTED, MEASURED, HEURISTIC.

Scripts: `session169a.py` (gate; output `session169a_out.txt`), `session169b.py` (goal tests of the ideas and the
unit index at levels 1 and 2; `session169b_out.txt`), `session169c.py` (unit index at the six open OLE columns;
`session169c_out.txt`). No kernel file this session (section 7.6).

## 0. Findings first

- No new coupling object passes. Three ideas were built and given their goal test before selection:
  - FBD (two divisibilities at one fixed base): the expected count over all levels converges, about 0.59/k^2 per base
    at level k, 0.079 per base summed over k >= 6 [HEURISTIC model; COMPUTED 15, 3, 1, 0, 0 hits over 200 bases at
    k = 1..5 against 12.47, 3.50, 0.71, 0.05, 0.03 expected].
  - PRD (the two members as the one number M^2 - 1; products): every polynomial producer of depth at level v has each
    irreducible factor of degree divisible by 3^v (DGB, WRITTEN, Bauer); products of deep numbers give teeth, no twin.
  - MIR (the mirror: the right-deep set is the left-deep set reflected, w -> -w): diverges, and its count is bandOpen
    itself; its only producer is the sieve.
- What they have in common: on the record, a coupling of the two members that is produced (by a polynomial, a norm,
  a base) has degree 3^v and leaves the band; a coupling whose count diverges (the slot, edges, the mirror set) is the
  open statement in another coordinate. DGB makes the first half a law: any polynomial producer of depth is of
  norm-form degree, and the towers are the least-degree case.
- Gate (manager's points 4, 6, 7): reproduced. The double tooth at one base exists for every all-deep column
  (K94 + K108 + `iter_modEq`; point 4, agreed). Depth at the own level is primality of the members, or a two-prime
  tooth (point 6, agreed). The cone count grows more slowly than sqrt C and sqrt3^L (point 7, agreed; section 2.3).
- OLE stays OPEN with its test not run. The congruence part of its two-unit equation cannot obstruct at the six open
  columns: the cyclotomic units map onto F_m* at all eleven prime members (index 1, COMPUTED; corrected from "ten" in
  S170). A test of OLE that can fail
  needs the size part: an explicit bound for the two-unit equation u pi + u' rho = 2 (Baker-Gyory, reduced by LLL),
  under which the S157 enumeration is complete. Next statement: OLE at L = 2 by that complete solution (section 7).

## 1. Record points (the manager's check of S168, applied)

1. Manager's check, recorded in `session168.md` section 12: S168 committed and pushed (66a2808); K111 rebuilt alone on
   one thread, exit 0, empty log; own audit of the 8 names (propext, Classical.choice, Quot.sound at most);
   LineSAxioms 1449 lines, 0 sorryAx, identical to `session168_axioms.txt`; every statement read; band_tower and
   band_twist against direct evaluation (j = 1..6, X = 3..300 in 3Z, m = 2..300): 0 mismatches; T^d(3) = L_(2 * 3^d),
   S^d(2), d = 1..5, v_3(T^d(X)) = v_3(X) + d; own-level counts; the 11 columns and the estimates; table 4.1, the two
   teeth, d = 2 at the own level. Not checked: the script line by line, the proofs of CHB and OWN beyond reading (OWN's
   two inequalities for T by hand), section 5.4, and "5 of the 7 settled cases at L = 2".
2. The 7-line at d = 1: m = 1..11 gives 10 signed values (-18 at m = 1, 2; 18 at m = 3), 8 of them twin columns; or 9
   sizes, 7 of them twin columns. Corrected in `session168.md` table 4 row 5(e).
3. The estimate beyond L = 5: 2.4 to 2.5, HEURISTIC (the manager's coarser sum 2.52 against 2.43; the 7-line count is
   8, 9, 9 at L = 6, 7, 8, not constant). Corrected in `session168.md` section 6.
4. The child of OLE (section 8.5, idea 43-i(ii)) is decided by the kernel. Agreed; struck as a child and as shadow
   candidate (b). Gate in 2.1.
5. The test of OLE in 8.5 cannot return both verdicts: "none within B_L" is not FALSE AS STATED (precedent: S157 found
   none for 2267, 2269 and 2591, 2593, then S158 found points; LSF6, LST, LDS4 at v = 4). OLE is recorded OPEN with its
   test not run. What a test that can fail needs: section 7.4.
6. All-deep at the own level means each member prime (`prime_deep`) or a two-prime tooth product (`deep_two`); of the
   11 columns 8 are twin columns and 3 tooth columns (5778, 17442, 1259388). The splitting of S168 section 9 is
   automatic for a prime member. Agreed; wording corrected (2.2).
7. The cone count does not bear out S168 section 8.4 (sqrt C, sqrt3^L) or idea 43-ii. Agreed after the gate in my own
   coordinates (2.3); 8.4 and 43-ii corrected.

## 2. Gate (`session169a.py`, `session169a_out.txt`)

### 2.1 Point 4: the double tooth at one base

- Identity [PROVED, written]: with p = 6y - 1, q = 6y + 1, the two factorizations T^L(6n) - 1 = p(1 + q j) and
  T^L(6n) + 1 = q(1 + p j) differ by q(1 + p j) - p(1 + q j) = q - p = 2, so they hold together, with one j, exactly when
  T^L(6n) - 6y = p q j, that is pq | T^L(6n) - 6y: the left side of `tooth_glue_iff` (K108) [sympy check: the two right
  sides differ by 2].
- Existence [PROVED from kernel names]: for an all-deep column (`deepTwin L (6y)`), `aligned_iff_deep` (K94) gives X
  with 36y^2 - 1 | T^L(X) - 6y. Since gcd(36y^2 - 1, 6) = 1, some X + t(36y^2 - 1) lies in 6Z, and `iter_modEq` keeps
  the divisibility. So every all-deep column of level L has a base n with both factorizations.
- Instances [COMPUTED, least n by CRT over the 3^L x 3^L roots, both factorizations checked exactly]:

| y | L | least n | source |
|---|---|---|---|
| 18 | 2 | 168 | manager |
| 495 | 2 | 97165 | manager |
| 747 | 2 | 362947 | manager |
| 135 | 3 | 934 | manager |
| 3 | 1 | 29 | own |
| 21420 | 2 | 85438609 | own |
| 2165292 | 4 | 8063391322 | own |

### 2.2 Point 6: what "all-deep at the own level" is

- For v_3(y) = L the members are 6y -+ 1 = -+1 mod 6 * 3^L with 3^(L+1) exactly dividing 6y, so a prime member is deep
  at L by `prime_deep` (K110) [PROVED]. Below F_L^3 a composite all-deep member is a two-prime tooth (`deep_two`,
  K110) [PROVED].
- So the own-level depth of an A_1 column in the band is: both members prime, or a member is a product of two primes
  -+1 mod N_L [PROVED]. "Split completely in K_L" (S168 section 9) is automatic for a prime member: a prime q splits
  completely in K_L = Q(zeta_(3^(L+1)))^+ exactly when q = +-1 mod 3^(L+1).
- The 19 columns (my 11 and the manager's 8 extra) [COMPUTED, factored completely]: 16 twin columns, 3 tooth columns:
  5778 = (53 * 109; 5779), 53 * 109 = (1N - 1)(2N + 1), N = 54; 17442 = (107 * 163; 17443), (2N - 1)(3N + 1);
  1259388 = (971 * 1297; 1259389), (6N - 1)(8N + 1), N = 162. Every member lies below F_L^3.

### 2.3 Point 7: the cone count in my coordinates (S150: X = a + b theta + c theta^2, theta^3 = 3 theta - 1)

Column c(X) = (N(X - theta) + N(X + theta))/2; cone a(2b - c) = c^2 - b^2 (members two apart), plus the line b = c = 0
(X = a, c = T(a)); counted when 18 | c and both members are all-deep at 1; box |b|, |c| <= R. [COMPUTED]

| columns below | R = 1500 | 3000 | 6000 | 12000 | manager (R = 12000) |
|---|---|---|---|---|---|
| 10^3 | 13 | 13 | 13 | 13 | 13 |
| 10^4 | 43 | 43 | 43 | 43 | 43 |
| 10^5 | 112 | 113 | 113 | 114 | 113 |
| 10^6 | 286 | 289 | 292 | 293 | 292 |
| 10^7 | 691 | 708 | 719 | 726 | 720 |

| L | F_L^3 | own level L, below F_L^3 (R = 1500 / 3000 / 6000 / 12000) | manager | all-deep at L | twin columns among them |
|---|---|---|---|---|---|
| 1 | 4913 | 17, 17, 17, 17 | 17 | 17 | - |
| 2 | 148877 | 27, 27, 27, 27 | 27 | 8 | 6 (+ 2 teeth: 5778, 17442) |
| 3 | 4173281 | 28, 30, 31, 31 | 31 | 5 | 4 (+ 1 tooth: 1259388) |
| 4 | 114084125 | 37, 38, 38, 40 | 39 | 5 | 5 |
| 5 | 3092990993 | 28, 33, 36, 36 | 36 | 1 | 1 |

- Agreement: exact at 10^3, 10^4 and at L = 1, 2, 3, 5; mine is 1 above at 10^5 (114), L = 4 (40), and 1 to 6 above at
  10^6, 10^7. Both are lower bounds beyond 10^4 (the counts still grow with R); the box shapes differ (my box is on
  (b, c), the manager's on (z0 + z2, z1)). The 19 columns all-deep at their own level L >= 2 are identical to the
  manager's (19 = 8 + 5 + 5 + 1, corrected from "18" in S170; twin columns 6 + 4 + 5 + 1), including the manager's 8 beyond my 11: 4482; 810, 103842,
  3531600; 32562, 19030788, 107353512; 386370. Gate passed.
- Growth [MEASURED]: per decade 3.31, 2.63, 2.58, 2.47 (local exponent 0.52, 0.42, 0.41, 0.39 against 0.5 for
  sqrt C); own-level counts per level 1.59, 1.15, 1.26, 0.92 (against 1.73 for sqrt3^L). The counts replace the
  estimate of S168 8.4. All-deep at the own level: 8, 5, 5, 1 at L = 2..5, falling.

## 3. The coupling devices of the record

What each couples; where proved; what it costs; the law or measurement that says so.

| # | device | what it couples | where proved | what it costs | the law or measurement |
|---|---|---|---|---|---|
| 1 | one element, two norms (towers, A_v points, LMAP, lines, conics, planes) | p = N(1 - Z), q = N(1 + Z) of one Z in O_v | K89 `tower_deep`; S150-S165 written | size: a norm of degree 3^v; the band holds it only at bounded parameters | K111 `band_tower`, `band_twist`; CHB; WCV e^-93.4 at v = 5 [PROVED] |
| 2 | one base, both legs (K64 `tooth_law`, K94 `aligned_iff_deep`, K108 `tooth_glue_iff`) | p on the left leg and q on the right leg of one base n | kernel | nothing beyond depth: it exists for every all-deep column (2.1); at a fixed base the count converges | 2.1 [PROVED]; FBD 0.59/k^2 per base (5.1) [HEURISTIC, COMPUTED k = 1..5] |
| 3 | the slot (K82 `slot_shift`, `opposite_slot`; the null of S121) | p on a leg, q = the opposite slot's value | kernel | q's primality: this is levelFree | count per base about 3.2/k per level, diverging like log K (5.1) [HEURISTIC] |
| 4 | edges and duality (K68 `succEdge`, K81 `twin_duality`, S120) | a twin base n with a larger twin base n' whose member is a row of n | kernel; S120 count written | n' must be a twin base (pair in); 3^(j+1) - 3 edge residues per member | `succ_unbounded`; S119 55 of 55 [MEASURED]; the harmonic law of row 3 |
| 5 | the mirror (-y; oN - h of DSO) | the left member of y with the right member of -y: deep(6y + 1) = deep(6(-y) - 1) | `deep_natAbs` (K94), one line; DSO written | nothing: an identity; the aligned set is L and its reflection | bandOpen counts (ZAL zone columns 5, 21, 148, 860, 5135) [MEASURED] |
| 6 | across levels (LHN, LCD; lifts UCN, LEQ) | a point of A_v with a point of A_(v-1) of the same pair | S154, S156, S161 written | a lower point of the same pair (pair in); LCD fixes the class | LPP FALSE AS STATED; UCN-3 FALSE AS STATED |
| 7 | the link and LDF (S162) | a window point with its double-tooth base orbit; one mu for both cofactors | S162 written, 2008 of 2008 | the generator pair: the two-unit equation u pi + u' rho = 2 | LINK, LDF [PROVED, written] |
| 8 | the product (`deep_mul`, K94) | p and q as the one number M^2 - 1 | kernel | a product of deep numbers is deep and composite: teeth, Pell, DSO | `deep_mul`; DSO; DGB (5.2) |

## 4. Read together

**Families** (by device, with the sections of 21 to 43 whose ideas use it):
- [N] norms of one element (rows 1, 6, 7): sections 23 to 34, 36 to 41, 43.
- [B] one base, two divisibilities (row 2): sections 21, 22, 37, 42, 43.
- [S] one divisibility and a primality (rows 3, 4): sections 9 to 20 and the chain (C33, C34).
- [M] reflection (row 5): DSO (42), the LDF mirror (36), 33-i.
- [X] products (row 8): teeth (42), Pell (S149), DSO.

**The weak point.** Every coupling that is produced by a construction (rows 1, 2, 6, 7, 8) is either of norm degree
3^v (rows 1, 6, 7: the size leaves the band), automatic given depth (row 2), or composite (row 8). Every coupling whose
count diverges (rows 3, 4, 5) is primality of the second member, which is the open statement (levelFree, bandOpen,
windowFree) in another coordinate. DGB (5.2) makes this split a law for polynomial producers.

**Never run** (the list of section 35, updated):
- Struck, run since section 35: 22b (S167, as 41-ii), 26-i (S163); and from sections 36 to 43: 36 (S162 section 37),
  38-i (S164), 39-i (S165), 40-i (manager's check of S165), 41-ii (S167), 42-i (ZAL, manager's check of S167),
  43-ii(ii) (the cone count: manager's point 7 and 2.3 here), 43-i(ii) (decided by the kernel, 2.1).
- Run in part here: 34-i(ii) = 37-i(i), the unit index, at levels 1 and 2 and at the six OLE columns (7.3).
- Still never run, with whether it bears on the coupling:

| item | object | bears on the coupling |
|---|---|---|
| 21a | the shadow of S148 | no (the link replaced it) |
| 23-ii(ii) | the partner's depth at the landing's level | row 2: decided by 2.1 for all-deep columns |
| 24-i(ii), 24-ii(ii) | the level-2 aligned set | no (counts) |
| 25-ii, 26-ii(ii), 27-i(ii), 27-ii, 28-ii, 29-i, 29-ii | lines, conics, slices, lifts | rows 1 and 6 only: norm degree (DGB) |
| 30-i(i), 31-ii | pair-of-primes enumeration, short forms | row 1: an enumeration (not run, brief) |
| 32-i(ii), 32-ii | unit steering | row 7: the two-unit equation |
| 33-i, 33-ii | two-sided descent (the left leg and its mirror) | row 5: the mirror; its count is bandOpen |
| 34-i(i), 34-ii | the class set, the lift over a class | row 6 |
| 37-i(ii) | the unit image in F_p* x F_q* jointly | row 7: the congruence part of OLE, jointly |
| 37-ii | the size part through the shared mu | row 7: the size part of OLE |
| 38-ii, 38-iii, 39-ii, 40-ii | fibres, pencils, planes at level 2 | row 1 only |
| 41-i | cyclotomic window points | run since (COMPUTED by the manager, S170 record): struck; see section 11 |
| 42-ii | the least double-tooth base of a zone column | run since (COMPUTED by the manager, S170 record): struck; see section 11 |
| 43-i(i) | the OLE enumeration | not run (brief); cannot fail as written (record point 5) |

## 5. New ideas, each with its goal test first

### 5.1 Idea 44-i. FBD: two divisibilities at one fixed base

Object: for a fixed base n, the levels k at which some twin column y of level >= k (6y + 1 < F_k^3) has both members
on n's legs with one j: (36y^2 - 1) | T^k(6n) - 6sy, s = +-1. The coupling is two divisibilities at one base, not two
norms of one element.
- (i) The fixed base: count the levels k at which it happens.
- (ii) The base bounded by the level (n <= B_k): count the levels at which some n <= B_k carries it.

Goal test, written first: if the expected number of levels at which one fixed base carries a double tooth converges,
FBD is recorded with its count and not selected; (ii) is read against the filter (it takes the pair as input if the
column must be given).

Result [`session169b.py` part 1]:

| k | twin columns of level >= k below F_k^3 | expected per base, two divisibilities | hits over n <= 200 | expected | expected per base, one divisibility | leg events | expected events | (columns with an event; with two) |
|---|---|---|---|---|---|---|---|---|
| 1 | 38 | 0.06234 | 15 | 12.47 | 1.3411 | 270 | 268.2 | (242; 28) |
| 2 | 188 | 0.01749 | 3 | 3.50 | 0.8689 | 183 | 173.8 | (175; 8) |
| 3 | 1043 | 0.00353 | 1 | 0.71 | 0.5827 | 112 | 116.5 | (110; 2) |
| 4 | 5960 | 0.00024 | 0 | 0.05 | 0.2769 | 58 | 55.4 | (58; 0) |
| 5 | 39028 | 0.00015 | 0 | 0.03 | 0.2603 | 46 | 52.1 | (46; 0) |

Corrected in S170 (record point 3 of the manager's check): the table first compared columns with at least one leg
event (242, 175, 110, 58, 46; `session169b.py` line 93) against the expected number of events. The events are 270, 183,
112, 58, 46 [COMPUTED, the manager's count, reproduced in `session170a.py` part 0]; the 28, 8, 2 columns with two events
make the difference. The reading does not change: the events track the expectation at every k.

[COMPUTED: Miller-Rabin bases 2, 3, 5, 7, exact below 3.2 * 10^9; the expectation is 2 * 9^k/(pq) per column for two
divisibilities (3^k roots of T^k(x) = -+1 on each side) and 2 * 3^k/p + 2 * 3^k/q for one.] The hits at k = 1 are 13 at
y = 3, 1 at y = 12, 1 at y = 33; k = 2: y = 18, 18, 72; k = 3: y = 1620 (n = 44). All in the window.

Model over all levels [HEURISTIC, twin probability 7.92/ln(6y)^2 per column]: E2(k) = sum_w 7.92/(ln(6 * 3^k w))^2 /
(18 w^2) = 0.0694, 0.0379, 0.0240, 0.0166, 0.0121 at k = 1..5, and k^2 E2(k) tends to about 0.59 (0.411, 0.491, 0.552,
0.575 at k = 10, 20, 50, 100). The sum over k >= 6 is 0.079 per base. Converges. One divisibility: E1(k) about 3.2/k,
partial sums 4.71, 8.58, 13.57, 17.98 to K = 5, 20, 100, 400: diverges like log K.

- (i) converges: recorded, not selected.
- (ii) with B_k growing (3^k, say) the count diverges, but the hits are window columns of small w given as twin columns;
  the coupling then rests on the twin column existing (Sh5, pair in). The base itself is automatic (2.1). Not
  selected.

Mechanism: one divisibility costs 1/w per column (3^k roots out of 6 * 3^k w residues), two cost 1/w^2. The second
divisibility at a fixed base is what makes the sum over levels converge; the first, with primality of the other
member, is the harmonic sum of the slot.

### 5.2 Idea 44-ii. PRD: the two members as one number

Object: deepTwin j M iff deep j (M^2 - 1) (`deep_mul`, K94, since M^2 - 1 = (M - 1)(M + 1)) [PROVED from a kernel
name]. Coupling: one number, M^2 - 1, deep.
- (i) Producers of a deep value: a polynomial g(t) whose values are deep at v for every integer t.
- (ii) Products: deep numbers multiply (Pell M^2 - 1 = D k^2, teeth, DSO).

Goal test, written first: does either supply twin columns at unboundedly many levels below F_v^3?

DGB (the degree law) [WRITTEN; prior art: Bauer's theorem on sets of split primes]:
- Let g in Z[t] be irreducible of degree D with every prime divisor of every value g(t), outside a finite set, deep at
  v, that is = +-1 mod 3^(v+1), that is split completely in K_v = Q(zeta_(3^(v+1)))^+.
- The primes dividing some value g(t) are, outside a finite set, the primes with a degree-1 prime in F = Q(alpha),
  g(alpha) = 0 (Dedekind).
- So the degree-1 primes of F lie (outside a finite set) among the split primes of the Galois field K_v. By Bauer,
  K_v is contained in F, and 3^v = [K_v : Q] divides D.
- For a pair: if 6y(t) - 1 and 6y(t) + 1 are deep at v for every t, every irreducible factor of each has degree
  divisible by 3^v, so deg y >= 3^v.
- The towers are the least case: T^v(6n) -+ 1 has degree 3^v, its roots 2cos(2 pi k / 3^(v+1)) generate K_v.
- Consequence: every one-parameter polynomial producer of depth at level v has degree at least 3^v. Restricting a
  several-parameter polynomial to a line gives the same bound on each line. Its value at |t| beyond its real roots is
  at least of order t^(3^v); against F_v^3 = (6 * 3^v - 1)^3 this leaves a bounded set of t near the real roots.

Products [PROVED, one line]: a product of two numbers > 1 is composite; a deep product (tooth, Pell) is an aligned
column with a composite member. Twin columns produced: 0 beyond the input.

Result: (i) the size of a polynomial producer grows with its degree 3^v, as the towers do (K111, CHB); (ii) gives no
twin column. PRD is not selected. DGB is kept as a constraint (C37).

### 5.3 Idea 44-iii. MIR: the left-deep set and its mirror

Object: at level v, L_v = {w : 6 * 3^v w - 1 all-deep at v}. Since deep(m) = deep(-m) (`deep_natAbs`, K94),
6 * 3^v w + 1 is deep iff -w is in L_v. So the right-deep set is -L_v and the aligned set is L_v cap (-L_v) [PROVED].
Each non-deep gear g strikes L_v at the single class w = N^(-1) mod g and the mirror class w = -N^(-1) mod g; the two
strikes are offsets +-N^(-1) from the origin 0. This is the owner's mirror walk in the column coordinate: the right
leg's set is the left leg's set reflected.
- (i) Read the aligned set as pairs {w, -w} of L_v: for each non-deep gear, two classes struck symmetrically.
- (ii) Read the mirror walk of the legs: T is odd, so T^k(-6n) = -T^k(6n), and base -n's left leg is base n's right leg
  reflected. A left walk at n and a right walk at n' meet at one base by CRT (K108): automatic given depth (2.1).

Goal test, written first: does the count of L_v cap (-L_v) in the band diverge, and does anything other than the
residues of the non-deep gears produce it?

Result: the count diverges (the zone columns of ZAL, 5, 21, 148, 860, 5135 at v = 1..5, all twin columns [MEASURED,
S167]); its producer is the sieve of the non-deep gears, two classes per gear, which is residues only (Sh1 of the
section 12 filter). The count is bandOpen itself: MIR is the open statement in the mirror coordinate. Not selected.

### 5.4 Selection

None passes.

| idea | goal test | count over all levels | verdict |
|---|---|---|---|
| 44-i FBD | expected levels per fixed base | converges: about 0.59/k^2, 0.079 per base beyond k = 5 | recorded, not selected |
| 44-ii PRD | degree and size of a polynomial producer; twins from products | degree >= 3^v (DGB); products: 0 twins | not selected; DGB kept (C37) |
| 44-iii MIR | band count of L cap (-L) | diverges (5, 21, 148, 860, 5135) | bandOpen in the mirror coordinate; producer = sieve; not selected |

What the ideas have in common: each couples the members through residues of the gears (one base, one number, one
reflection). A residue coupling that is produced is a polynomial of degree >= 3^v (DGB) and leaves the band; one that is
not produced is the sieve, whose count is the open statement. The only object on the record that couples primality of
both members in one equation, with no residue in it, is the two-unit equation of a point of A_v (row 7). That is where
the next statement goes.

## 6. Counterpoint and adjudication

**Counterpoint 1.** MIR is structural (a mirror, offsets +-N^(-1) from the origin), diverges, and is the owner's third
direction; leaving it unselected drops the strongest lead.
**Adjudication.** MIR's divergence is measured, not produced. The mirror is an identity (deep(-m) = deep(m)), so it
adds no condition: the aligned set is exactly the set the open statement asks about. What the owner's direction asks is
a mechanism that forces L_v cap (-L_v) to meet the band. The mirror gives the coordinate (pairs {w, -w}, two struck
classes per gear) and DGB says no polynomial in w of degree below 3^v can force it. Kept as the coordinate for a
producer.

**Counterpoint 2.** FBD's convergence is a model sum; a fixed base could carry double teeth at infinitely many levels
by structure.
**Adjudication.** The per-column count 2 * 9^k/(pq) is exact for the residues (3^k roots per member, `deep_root`); the
model enters only in the twin probability. The observed hits (15, 3, 1, 0, 0) track the expectation. A structural
recurrence at one base would need the base on a family of double-tooth columns, which by DGB has degree 3^k. Recorded
with its count.

**Counterpoint 3.** DGB uses Bauer's theorem, outside the kernel.
**Adjudication.** WRITTEN; it is a constraint (what a producer cannot be), and no step of the chain uses it.

**Counterpoint 4.** The unit index (7.3) is 1 at all members tested, so the congruence part is empty and the next
statement may be decided by size alone, which WCV makes generic.
**Adjudication.** At L = 2 WCV leaves room (ln bound 26.45, S168), so the size part is a real question there, and its
complete solution returns either verdict.

## 7. The next statement

### 7.1 Statement: OLE2, OLE at level 2 by the two-unit equation

**OLE2.** For the two open own-level columns of level 2, 6y = 2970 (members 2969, 2971) and 6y = 128520 (128519,
128521): A_2 has a point with these members. Equivalently, in K_2 = Q(zeta_27)^+ with prime elements pi above p and
rho above q, the two-unit equation u pi + u' rho = 2 has a solution in units u, u' for some pair (pi, rho) [the
equivalence: 1 - Z = u pi, 1 + Z = u' rho, as in S162 section 36, WRITTEN].

- Chain rung: none directly. It decides whether the own-level depth of an A_1 column at L = 2 is carried by A_2 (S168
  section 8.3); K50-K111 do not decide it (a statement in K_2, which the kernel does not hold).
- Filter (section 12): the unit group is an input that is not a residue (P2). Pass in statement.

### 7.2 Kernel laws it rests on

K110 `deep_two`, `prime_deep` (the members are deep at 2); K108 and K94 (the base is automatic, 2.1); K111 (the towers
are not the source at L >= 3). None decides it.

### 7.3 Goal test (run): the congruence part

What it decides, written first: whether a local obstruction can refute OLE at the six open columns. With 1 - Z = u pi,
the equation forces u = 2/pi mod (rho); it is solvable at that prime exactly when 2/pi mod rho lies in the image of the
units in F_q*. If the cyclotomic units already map onto F_q* (index 1), no prime pair is obstructed there.

Result [`session169c.py`; COMPUTED]: index 1 at all eleven prime members of the six columns (2969, 2971, 128519, 128521;
1259389, 3776867, 3776869; 12991751, 12991753, 1592621, 1592623; "ten" corrected in S170); 1259387 = 971 * 1297 is a
tooth, and the row of `session169c_out.txt` that gives it an index is struck (the order test assumes a prime). The congruence part
cannot obstruct OLE at any of the six. At levels 1 and 2 overall [`session169b.py` part 2]:
- L = 1, the 38 twin columns of level >= 1 below 4913: index 1 at 65 of 76 members; index 2 at 197, 521, 2789, 3257,
  3529, 4157, 4337, 4789; 3 at 2341, 4483; 6 at 2269.
- L = 2, 188 columns: index 1 at 375 of 376 members; index 2 at 106541.

So a test of OLE that can fail must use the size part.

### 7.4 What a test of OLE that can fail needs (record point 5)

A complete list of the solutions of u pi + u' rho = 2 for each of the 3^L prime pairs up to Galois: an explicit upper
bound on the heights of u, u' (Baker-Gyory for the unit equation), reduced by LLL (de Weger) to a box small enough for
complete enumeration. Under that bound the S157 coset enumeration is complete, and "no point" becomes FALSE AS STATED.
At the members tested the local part is empty (7.3), so the size part decides. Rank of the units: 8 at L = 2, 26 at
L = 3, 80 at L = 4; the reduction is within reach at L = 2.

### 7.5 The test, pre-registered (not run)

- Statement tested: OLE2 at 2970 and 128520.
- Method: for each column and each of the 9 prime pairs (pi, sigma(rho)) up to simultaneous Galois action, solve
  u pi + u' rho = 2 completely in the unit group of Z[zeta_27 + zeta_27^-1] (rank 8): Baker-Gyory bound, LLL reduction,
  complete enumeration below the reduced bound. Records: every solution, as Z = 1 - u pi.
- Prediction: a solution for both columns (S168 kept): WCV at L = 2 leaves room (ln 26.45) and the congruence part is
  empty.
- Breaking instance: a column with no solution for any of its 9 pairs. Then OLE is FALSE AS STATED at that column: the
  own-level depth is reached outside A_2.
- Child if it breaks: the band form of EW at L = 2, read on the 188 twin columns of level >= 2 below F_2^3: which are
  points of A_2, with the local index of 7.3 as the first separator (106542 is the only column with a member of index
  > 1).
- Child if it holds: the same solution at L = 3 (rank 26) on 3776868, where WCV still leaves room (ln 37.12).

### 7.6 Kernel

No general step was proved in the kernel this session. DGB is outside it (Bauer). The one-line law deepTwin j M iff
deep j (M^2 - 1) is `deep_mul` (K94) applied to (M - 1)(M + 1); no file was written for it.

## 8. Mechanism, constraints, shadow

**Mechanism.**
- Depth at the own level of a column is primality of its members (2.2): the congruence -+1 mod 6 * 3^L is given by
  the valuation, and a prime member is deep by `prime_deep`.
- Alignment of the two members at one base is automatic once both are deep (2.1): one base, both legs, one j.
- So the coupling of the two members is primality of both. A construction that forces it by a polynomial has degree
  3^v (DGB), its values are norms of size t^(3^v), and they leave the band (K111 for the towers). A coupling by residues
  (slot, edges, mirror) is the sieve, which is the open statement.
- The two-unit equation of A_v is the one coupling with no residue in it: u pi + u' rho = 2. Its congruence part is
  empty at almost every member (7.3); its size part is the open part.

**Constraints the next statement must respect:**
- C37 (new, DGB, WRITTEN): every polynomial producer of depth at level v has each irreducible factor of degree divisible
  by 3^v; no step may take a polynomial family of lower degree as a producer of depth at v.
- C38 (new, PROVED from K94, K108, `iter_modEq`): every all-deep column has a base carrying both members with one j; no
  step may count the existence of that base as a coupling beyond depth.
- C36, C35, C20; WCV at F^2 and F^3; LSF6, LST, LDS4; 22a(i) FALSE AS STATED at b = 6; DSO; the section 12 filter.

**The shadow** (replacing S168's (a), (b), (c)): the coupling is the primality of both members, read at one of three
objects.
- (a) A point of A_L with the same members: a solution of the two-unit equation (OLE, OLE2).
- (b) Struck: automatic (2.1).
- (c) A relative-norm chain from A_L down to the column's A_1 point (LHN, UCN).
- (d) The cyclotomic window points (41-i): the structured lattice points that WCV does not see, deformed to prime
  members.

## 9. Laws and scorecard

| name | statement | status |
|---|---|---|
| DTA | for an all-deep column y of level L there is n with T^L(6n) - 1 = (6y - 1)(1 + (6y + 1) j) and T^L(6n) + 1 = (6y + 1)(1 + (6y - 1) j) | PROVED from K94 `aligned_iff_deep`, K108 `tooth_glue_iff`, `iter_modEq`; 7 instances COMPUTED |
| OLD | for v_3(y) = L, all-deep at L below F_L^3 iff each member is prime or a two-prime tooth -+1 mod N_L | PROVED from K110 `prime_deep`, `deep_two` |
| MIR | the right-deep set at v is the reflection of the left-deep set; aligned = L_v cap (-L_v) | PROVED from `deep_natAbs` |
| DGB | a polynomial all of whose value prime divisors are deep at v has every irreducible factor of degree divisible by 3^v | WRITTEN (Bauer) |
| FBD | at one fixed base the expected number of double-tooth levels converges (about 0.59/k^2) | HEURISTIC; COMPUTED k = 1..5 over n <= 200 |
| UQ6 | the cyclotomic units map onto F_m* at the eleven prime members of the six OLE columns | COMPUTED |
| cone | columns of A_1 below 10^3..10^7: 13, 43, 113-114, 292-293, 720-726; own level 17, 27, 31, 39-40, 36 | MEASURED (lower bounds beyond 10^4) |
| OLE | as in S168 | OPEN; the test of S168 8.5 not run (it cannot fail as written); a test that can fail: 7.4 |
| OLE2 | OLE at 2970 and 128520 by the complete two-unit solution | OPEN; test pre-registered (7.5) |

| asked in the brief | outcome |
|---|---|
| gate of points 4, 6, 7 | reproduced (2.1-2.3) |
| at least two new ideas with goal tests before selection | three (5.1-5.3) |
| select one, or say none passes with the counts | none passes (5.4) |

## 10. Files

- `session169.md` (this file); `session169a.py`, `session169a_out.txt`; `session169b.py`, `session169b_out.txt`;
  `session169c.py`, `session169c_out.txt`.
- Record points applied in `session168.md` (row 5(e), sections 6, 8.4, 8.5, 9, 10, new section 12), `unstick_S.md`
  section 43 and new section 44, `line_S_construction.md`, `STATE.md`, `TREE.md`.

## 11. Record (S170): the manager's check of S169

**Checked independently by the manager** (own script):
- S169 committed and pushed (19cdbca). No kernel file was written; `proofs/` unchanged, so no rebuild and no audit.
- DTA, OLD and MIR read as consequences of the kernel names cited; DGB read as written (Bauer).
- The least bases 29 (y = 3, L = 1), 168 (y = 18, L = 2), 97165 (y = 495), 85438609 (y = 21420) and 8063391322
  (y = 2165292, L = 4), with both factorizations exact, and root counts 3, 9, 9, 9, 81.
- FBD: twin columns 38, 188, 1043, 5960, 39028 at k = 1..5; two-divisibility hits 15, 3, 1, 0, 0 against 12.47, 3.50,
  0.71, 0.05, 0.03.
- The unit index: index 1 at every prime member of the six OLE columns; at L = 1, 76 members, index 1 at 65 and the
  other 11 exactly the list of 7.3; at L = 2, 376 members, index 1 at 375, and 106541 has index 2.

**Not checked by the manager:** the cone counts in my coordinates (the same 19 own-level columns as the manager's); the
model sums beyond the two limits; the scripts line by line; DGB beyond reading.

**Corrections applied here:**
1. The prime members of the six OLE columns are eleven, not ten (sections 0, 7.3 and 9 corrected). The row of
   `session169c_out.txt` giving the composite 1259387 = 971 * 1297 an index is struck (marked in the file).
2. Section 5.1: the one-divisibility column compared columns with an event against expected events; corrected to events
   (270, 183, 112, 58, 46); the difference is the 28, 8, 2 columns with two events; the reading does not change.
3. Section 2.3: "18 columns" corrected to 19 (8 + 5 + 5 + 1).
4. Two items of the never-run list were run by the manager (COMPUTED by the manager) and are struck:
   - 42-ii (the least K108 base of a twin column, read against (o, f)). For every twin column of level >= v below
     F_v^3, r = n * 9^v / (36y^2 - 1); a random residue gives Exp(1) (mean 1, median 0.693). v = 2: 188 columns, mean
     0.957, median 0.663; v = 3: 1043, mean 1.015, median 0.708; v = 4: 5960, mean 1.016, median 0.711. Kolmogorov
     distance from Exp(1): 0.067, 0.021, 0.011, against 5% lines 0.099, 0.042, 0.018. The least base sits where a
     random residue would; no form in the size was found.
   - 41-i (fixed cyclotomic shapes). Z = c0 + sum_{k=1..3} c_k 2cos(k phi), c0 in -3..3, c1, c2, c3 in -2..2 (875
     shapes), levels 1..5. 26 shapes have both norms a power of 3 at every level (no prime member). The other 834 grow
     at the rate of the larger Mahler measure of 1 -+ G (median difference 0.0034); the slowest rate is 0.340 per
     conjugate, against the band's allowance 3 ln F_v / 3^v of 0.229 at v = 4 and 0.090 at v = 5. Shapes with both
     norms below F_v^3: 32 at v = 3, 0 at v = 4, 0 at v = 5. Points of A_v among them: 24 at v = 1 (column 18), 2 at
     v = 2 (the tooth column 5778), 0 at v = 3, 4, 5. The box is small: higher degree or larger coefficients are not
     covered.
5. OLE2 is not the target of S170. It stays OPEN with its test not run; in S170 it enters only as one object of the
   table (its equation in prime generators).
