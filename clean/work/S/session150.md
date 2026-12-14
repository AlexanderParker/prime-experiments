# Session 150, line S: the partner's depth at the landing's own level (a selection round)

Child of S149 (`session149.md`). Date: 2026-12-14. Written in the form of `unstick_S.md` Parts 1 to 4; the same text
in short is `unstick_S.md` section 23 (Part 6).

Notation:
- A landing y = 3^v w of level v; N = N_v = 2 * 3^(v+1); F_v = N - 1; members p+ = 6y + 1 = N w + 1,
  p- = 6y - 1 = N w - 1. The walk enters y through the member d; the other member is the partner p'.
- A number m is all-deep at v when every prime of m is +-1 mod N_v. S(m) = S+(m) u S-(m), the bases r mod m with
  T^v(6r) = +-1 mod m.

## 0. Record point

- K108 (`LineSK108Glue.lean`): built and audited by the manager after the session's own build was stopped for low
  memory. `iter_modEq`, `tooth_glue`, `tooth_glue_iff` depend on axioms [propext, Classical.choice, Quot.sound].
  `LineSAxioms.lean`: 1410 axiom lines, 0 sorryAx. Written to `session149_axioms.txt` as the manager's audit;
  `session149.md` sections 3, 9 and 11, `line_S_construction.md`, `STATE.md` and `TREE.md` say so.

## 1. Idea 22a(i) of section 22, adjudicated (item 1)

Statement (unstick_S.md section 22): for v = 1 and b = 3^e or 2 * 3^e, the tower point y_b = T(6b)/6 has level
L = 1 + e and its legs lie in the band F_L^3; 22a(i) counts if the legs are all-deep at level L, forced by b's 3-adic
size.

Instance (the manager's table, recomputed in `session150a.py t22`, section 7.1):
- b = 6 (L = 2): 46547 = 89 * 523, with 89 = 35 and 523 = 37 mod 54. Not all-deep at L.
- b = 9, 27, 54, 81, 162, 243, 486, 1458, 2187, 4374, 6561, 13122: at least one leg not all-deep at L.
- Deep at L: b = 3 (5777 = 53 * 109; 5779), b = 18 (971 * 1297; 1259389), b = 729 (both legs prime: a twin of
  level 7).

Counterpoint: depth at level 1 is forced for every b (`gate_depth`: every prime of a level-1 leg is +-1 mod 18), the
band at level L holds the legs for every e, and three of the sixteen bases are deep at L, one of them a twin of
level 7. The family does reach high levels with both members aligned (t = 0).

Adjudication: 22a(i) as stated is FALSE AS STATED at b = 6. Mechanism: a prime q of a level-1 leg carries u with
u + 1/u = 6b and u^3 of order 6 or 3, so u has order 18 or 9 and q = +-1 mod 18. Depth at L asks u to be a
3^(L-1)-th power in its torus. The 3-adic size of b fixes 6b modulo powers of 3, which is a statement about the
integer 6b, and says nothing about u's place in the group of order q -+ 1. So depth at L is not forced. The statement
concerns the tower points b = 3^e, 2 * 3^e, not landings; the 140 wide pairs do not contain it, and its own wide set
is the manager's sixteen bases, recomputed in full. Stands.

## 2. The object in its own coordinate (item 2)

**Definition.** At a landing y of level v reached through the member d, the partner's depth is: p' all-deep at v,
that is S(p') non-empty (BS; CRT over the primes of p' for a composite p').

**What K50 to K108 prove about it.**
- The landed member's side: d divides 6 x_r -+ 1 (the walk's step); d's own depth at level v is not supplied by the
  step (W2: the step supplies order 6 or 3 only, at d only; S148).
- For a prime member q: q = 6y +- 1 = +-1 mod N_v, so q is all-deep at v and S(q) has 3^v classes on each side
  (`leg_class`, `deep_row`, K85; BS written). So at a twin landing the partner's depth holds; what is missing is a
  supply of it that does not pass through the partner's primality.
- For a composite member: all-deep iff its prime classes in G_v = (Z/N_v)^* / {+-1} are all 0; the classes of all its
  primes sum to 0 always (the member is +-1 mod N_v), so a non-deep member is a zero-sum sequence of non-zero classes
  (ST, S146).
- K108 `tooth_glue_iff`: the double tooth of y exists iff both members are under level-v legs; K64 `walk_tooth`: a
  walk pair lands on y from both legs iff the level column is on that tooth.
- In a window or band, all-deep members are certified: below F_v^2 prime (`regime_prime`), below F_v^3 prime iff off
  the teeth (K107, TT).

**Why the walk's relations do not reach it.** Every step of R_k(n) is a divisibility d | 6x -+ 1. It fixes x modulo d
and nothing modulo the partner. The partner's depth is a statement about the partner's primes modulo N_v; the walk
relates the partner to nothing, since the only object containing both members is the centre 6y, and the walk reaches
6y only through d.

## 3. The vectors already used on this object (item 3)

| session | vector | what it measured | filter verdict |
|---|---|---|---|
| S146 | residues of the partner and the partner chain through class-0 divisors | the return through a class-0 divisor is forced at >= 3^k factors; the landing is not produced by it | Sh2 (no ceiling) |
| S146 | ST: a stop's members as minimal zero-sum class sequences | the non-deep member is a zero-sum sequence (Davenport) | Sh2, Sh4 |
| S147 | the window landing: base sets S(p) and the tree's own objects | no member carried by the tree's base or a walk column (LNC); OWL FALSE | P1 in statement, unused |
| S148 | the shared centre 6y; F(y) from the walk; witnesses | W2 gives 6 at d only; CW, FW FALSE; K107 band and TT teeth | P1 extended; W1c hits Sh1 |
| S149 | the double tooth (K64), CRT, the real angle of n'' | the double tooth is the two depths glued (K108); DTO FALSE; real angle = t | Sh1 + Sh6 |
| S149 | the tower's own aligned columns (t = 0), 22a(i) | depth at level 1 + e not forced (b = 6) | Sh2 |
| S147-S149 | W1c, W1d, A0: walk columns read as bases | residue coincidences at small y | Sh1 |

## 4. New ideas, from coordinates not yet used on this object (item 4)

Idea names here carry the session number, since 22a, 23a etc. already name ideas of section 7 of `unstick_S.md`.

**150a. The norm form of the tower's field.** (Coordinate: algebraic number theory; the base line Z replaced by the
ring of the tower.)
- The level-v legs factor over the field K_v = Q(zeta_(3^(v+1)))^+ of degree 3^v: with theta = 2 cos(2 pi /
  3^(v+1)), T^v(X) + 1 = N(X - theta) and T^v(X) - 1 = N(X + theta) (norm from K_v). At v = 1, theta^3 = 3 theta - 1.
- A prime is +-1 mod 3^(v+1) iff it splits completely in K_v; K_1 and K_2 have class number 1, so a split prime is
  the norm of an element. A member is all-deep iff it is a norm (up to the cubes of inert primes).
- So the depth of a member is the existence of an element of that norm: a global object, not a residue.
- The integer tower is the line X in Z: there both members are norms of X -+ theta, elements 2 theta apart. Over the
  ring, the same alignment is X in Z[theta] with N(X - theta) - N(X + theta) = +-2.
- (i) The aligned set A_v = {X in O_(K_v) : N(X - theta) - N(X + theta) = 2}. Expanding the norm, the difference is
  2 - 2 Tr(theta X^#), X^# = N(X)/X the adjugate. At v = 1: A_1 is the cone Tr(theta X^#) = 0, a ternary quadratic
  form = 0, with the rational line X in Z on it. Test whether every level-1 twin lies on A_1 (law EM below).
- (ii) The partner's element from the landed member's element: d = N(pi); read whether p' = N(pi + 2 theta') for a
  unit multiple of pi and a conjugate theta'. (This is (i) read from the landed side.)
- Input: an element of Z[theta] and its size in the real embeddings (Minkowski); depth of both members comes from the
  norm form by construction. Verdict: the norm identity alone is Sh4; with the archimedean size of X below the window
  it is P1, and both depths are supplied by the construction. Passes, with P1 as its step.

**150b. Linear algebra of the gear action on the two members.**
- The centre matrix C_y = [[6y, -1], [1, 0]] in SL2(Z). Modulo p+ it has order 3, modulo p- order 6. A member q is
  under a level-v leg iff C_y has a 3^v-th root of trace 6n in the torus of each prime of q; at a tower point y the
  root is global (M(6b)^(3^v) has trace 6y).
- (i) The 3-Sylow subgroups of the tori at the partner's primes, read as one module over Z/3^(v+1).
- (ii) The global root: integer matrices B with B^(3^v) conjugate to C_y over Z (not only modulo q).
- Input: classes of q -+ 1 modulo 3-powers. Verdict: Sh2 (depth classes) for (i); (ii) is the tower point itself
  (t = 0, S149), Sh2 with no ceiling. Rejected.

**150c. The word of the walk.**
- K64 `mirror_center`: a walk with word w landing on y starts at x = c_w + s S y; the mirror walk with the same word
  lands on -y from x' = c_w - s S y. With signed numbers 1 - 6x, the start values satisfy (1 - 6x) + (1 - 6x') =
  2 wE(w). The partner divides 1 - 6x' by construction.
- (i) Is the mirror start x' a level-v tower point (then the partner is deep)? (ii) Is x' a column of the tree?
- Input: the affine position x' (a size label, Sh6); "x' is a tower point" is a residue event mod p' (Sh1). And it is
  family [A] (the mirror). Rejected.

**150d. The tooth field of section 22 as a generating function.**
- The teeth of p+ in w: sum over a, b of z^(abN + a + b) = sum over a of z^a / (1 - z^(aN + 1)), a Lambert series;
  likewise for p-.
- (i) The coefficient of z^w in both series vanishes: the band twin. (ii) The non-deep teeth (class pairs r, r' with
  r r' = +-1 mod N) beside the deep ones.
- Input: the factorizations of the members as series: Sh4; a twin as a vanishing coefficient is Sh5. It is the
  products field of the fields construction re-indexed. Rejected (re-derivation of factorization).

## 5. Selection (item 5)

**Selected: 150a, the norm form of the tower's field.**
- Input outside Sh1 to Sh6: the archimedean size of an element X of the tower's ring Z[theta] (its real embeddings),
  used in the certificate step. With X small, N(X -+ theta) lies below F_v^2; both members are norms, so both are
  all-deep with no residue condition (barring inert cubes), and the window certificate (P1) makes them prime.
- What the norm form adds: the partner's depth is supplied for every X, as the integer tower supplies it for every
  base, while the ring has 3^v dimensions instead of 1. The integer tower points are too sparse to reach the window
  at large v; the ring's elements of small norm are not.
- If EM held at every level (every twin of level v lies on A_v), the twins of level v would be exactly the certified
  points of A_v: a polynomial family (at v = 1, a cone parametrized by a conic). twinUnb would follow from points of
  A_v with both norms below F_v^2 at unboundedly many v. deepFree n and levelFree n are about one base's tree and are
  untouched by it.
- Constraints:
  - C16, C17, K85, K107: the certificate is read at level v, in the window or band.
  - C23 and the filter: the norm identity alone is Sh4; the step must use the size.
  - C8 (Lucas images are not twin): EM puts twins on norm values of X -+ theta, with X ranging over the ring, not on
    Lucas values of integers.
  - K108: on A_v the double tooth is automatic (both members are norms of elements dividing level-v legs of
    algebraic bases).

## 6. Pre-registration (before computing)

| id | statement (exact hypothesis) | decided by K50-K108? | breaking instance |
|---|---|---|---|
| 22A | the manager's table for the sixteen bases b = 3^e, 2 * 3^e | a check | any entry different |
| NF | Z[theta] (theta^3 = 3 theta - 1) has unit group +-<theta, theta - 1> (regulator 0.8492...); N(X - theta) = X^3 - 3X + 1 and N(X + theta) = X^3 - 3X - 1 for X in Z | the norm form is not in the kernel; these are setup checks | a regulator differing from 0.8492, or a norm identity failing |
| EM | for every landing y of level exactly 1 among the seven out-of-window landings, the 19 control pairs and the 140 wide pairs, there is X in Z[theta] with {N(X - theta), N(X + theta)} = {6y - 1, 6y + 1} and N(X - theta) - N(X + theta) = +-2 (that is, X on A_1 or -X on A_1) | no: K50-K108 have the tower over Z only | a level-1 landing with no such X |

The search for X is complete: every element of norm +-p (p = 6y +- 1, split in K_1) is a unit times a generator of
one of the three primes above p; the generators are found by search in the ideal lattice; the unit exponents are
bounded because both N(xi) and N(xi + 2 theta) are fixed (each real embedding of xi must be at least about 0.05 in
size, and their product is p), and the bound is printed.

**Predictions** (structural; no rates):
- 22A reproduced. NF holds.
- EM holds at y = 3 (X = 3: N(3 - theta) = 19, N(3 + theta) = 17) and at y = 33 (X = 6). The non-twin check y = 282
  (X = 12) lies on A_1 as well.
- EM: FALSE AS STATED. Expected break: at one of the six level-1 landings among the seven (192, 798, 1668, 1860,
  688902, 1871130). Mechanism predicted: A_1 is a cone of dimension 2 in the 3-dimensional ring; the members of a
  twin fix xi up to units (rank 2), and the shift by exactly 2 theta is one more equation on that orbit.
- What refutes the predictions: EM holding at every level-1 landing of the three sets.
- Child if EM is FALSE AS STATED: A_1 as its own object. Parametrize the conic, read the pairs N(X(s, t) -+ theta) as
  two binary forms, and find where its certified points (window, band off the teeth) sit; then A_2.
- Child if EM holds: the conic parametrization of every level-1 twin, then A_2 at v = 2.
- Left out, with their count: landings of level >= 2 (degree-9 field K_2 for v = 2; the norm-equation search there is
  not built in this session).

**Wide (before any adjudication):** EM at every level-1 landing of the 140 (base, landing) pairs.

**Scorecard:** section 8.

## 7. Results (`session150a.py` -> `session150a_t22.txt`, `_nf.txt`, `_em.txt`, `_emx.txt`, `_conic.txt`)

### 7.1 22A: the sixteen tower points (`session150a_t22.txt`, in full)

The manager's table is reproduced entry for entry (every leg factored completely). All-deep at L for both legs:
b = 3, 18, 729. b = 729 (L = 7) is the one twin: 83682812501, 83682812503.

### 7.2 NF: setup checks (`session150a_nf.txt`)

- N(theta) = -1, N(theta - 1) = 1; the regulator of <theta, theta - 1> is 0.8492874506, the regulator of K_1. The
  pair theta, theta + 2 has twice that, so it spans a subgroup of index 2. The search uses theta, theta - 1.
- N(X - theta) = T(X) + 1 and N(X + theta) = T(X) - 1 for X in -200..200: 0 failures.
- For X = a + b theta + c theta^2: D(X) = N(X - theta) - N(X + theta) = 2 + 12ab - 6ac + 6b^2 - 6c^2, so
  Q(X) = Tr(theta X^#) = -6ab + 3ac - 3b^2 + 3c^2 (checked numerically at 50 random X). Gram determinant -81/4: a
  non-degenerate conic, with the rational point X = 1 on it.

### 7.3 EM (`session150a_em.txt`, `session150a_emx.txt`)

| set | pairs | level-1 landings | left out (landing level >= 2) | EM holds | EM FALSE |
|---|---|---|---|---|---|
| the seven | 7 | 6 | 1 (612) | 0 | 6: 192, 1668, 1871130, 798, 1860, 688902 |
| control | 19 | 11 | 8 (18, 45, 72) | 11 (y = 3, 12) | 0 |
| wide | 140 | 113 | 27 | 102 | 11 |

Per landing y (level 1), with the solutions X:

| y | members | X on A_1 (one of each pair +-X) | EM |
|---|---|---|---|
| 3 | 17, 19 | 3 (the integer tower, base 1/2); 2 - 2 theta^2; 8 - theta - 3 theta^2; ... (15 pairs +-X in the widened box) | holds |
| 12 | 71, 73 | 3 - 3 theta^2 | holds |
| 30 | 179, 181 | 4 - 4 theta^2 | holds |
| 33 | 197, 199 | 6 (the integer tower, base 1) | holds |
| 147 | 881, 883 | 7 (8 - theta - 3 theta^2) | holds |
| 27717 | 166301, 166303 | 6 (8175 - 986 theta - 2839 theta^2) | holds |
| 192, 798, 1668, 1860, 7140, 12873, 38577, 122682, 688902, 1871130 | | none | FALSE |
| 282 (non-twin check) | 1691 = 19 * 89, 1693 | 12 (the integer tower, base 2) | on A_1 |

Every X found has Q(X) = 0, as it must (`session150a_conic.txt`).

**Completeness of the search, corrected.** The pre-registered bound (every real embedding of xi = X - theta at least
0.05) is not proved: a configuration with one embedding of xi tiny and one embedding of xi + 2 theta tiny keeps both
norms fixed. The search was rerun with every embedding of xi between 10^-12 and p * 10^24 and unit exponents in
-300..300 (`session150a_emx.txt`). It finds the same solutions at every y, plus one more pair at y = 3, and still none
at the ten FALSE landings. Beyond that box the condition is a unit equation u pi - v rho = -2 theta in the units of
K_1, which has finitely many solutions (Evertse); those are not excluded by this search. So the refutation is of EM
for X - theta with every real embedding in [10^-12, p * 10^24].

### 7.4 The aligned cone A_1 (`session150a_conic.txt`)

- Q(X) = 0 is a cone over a conic. Through the rational point X = 1, the lines give the parametrization
  D(s, t) = (s^2 - t^2) + s(t - 2s) theta + t(t - 2s) theta^2, and every point of A_1 is a rational multiple m D.
- On the line X = m D: N(mD -+ theta) = A(s, t) m^3 + B(s, t) m +- 1, with
  - A(s, t) = N(D) = -3s^6 + 18s^4 t^2 - 6s^3 t^3 - 27s^2 t^4 + 18s t^5 - 3t^6 (a binary sextic),
  - B(s, t) = 3(s^2 - st + t^2) (three times the Eisenstein norm form),
  - and no m^2 term: each line carries an odd cubic, a twisted tower.
- So the aligned cone is a two-parameter family of cubics c_(s,t)(m) = A m^3 + B m, and for every (s, t) and m the
  two numbers c -+ 1 are norms from K_1: every prime of them is +-1 mod 18 or an inert prime to a power divisible by
  3. The partner's depth at level 1 is supplied by construction, for both members, along every line.
- The integer tower is the line D = 1 (A = 1, B = -3): T(m) = m^3 - 3m.
- The line D = 1 - theta^2 (A = 3, B = -3): 6y = 3m^3 - 3m, y = (m^3 - m)/2. For m = 2..12 both members are deep at
  level 1: twins at m = 2, 3, 4, 10 (y = 3, 12, 30, 495), and the deep non-twin columns 60, 105, 168, 252, 360, 660,
  858. Four of the ten deep non-twin columns of level 1 in `session149b_out.txt` (60, 105, 168, 660) sit on this one line.
- The landings 147 and 27717 sit on the lines of D = 8 - theta - 3 theta^2 (A = 3) and
  D = 8175 - 986 theta - 2839 theta^2 (A = 1369 = 37^2), at m = 7 and m = 6.

## 8. Scorecard

| id | prediction | result | verdict |
|---|---|---|---|
| 22A | the manager's table | reproduced entry for entry | as predicted |
| NF | units, norms on Z | regulator 0.8492874506; 0 failures | as predicted (theta + 2 spans index 2, so theta - 1 was used) |
| EM | holds at 3, 33 (and 282); FALSE AS STATED at a landing among the seven | holds at 3, 12, 30, 33, 147, 27717 (and 282); FALSE at all six level-1 landings among the seven, and at 7140, 12873, 38577, 122682 wide | as predicted |
| completeness | the 0.05 bound | not proved; replaced by the widened box, same verdicts | prediction's argument wrong |

## 9. Mechanism

- A member of a level-1 column is all-deep (up to inert cubes) iff it is a norm from K_1 (splitting of +-1 mod 9
  primes, class number 1). So the partner's depth is the existence of an element of norm p'. This is a global object:
  an element of Z[theta], not a class modulo a number.
- The landed member and the partner are norms of elements xi and eta, each fixed up to a unit (unit rank 2) and the
  choice of one of three primes. The alignment over the ring asks eta - xi = 2 theta exactly. That is one equation on
  the unit lattice (a unit equation), which has finitely many solutions and in general none: the twins 192, 798, ...
  have none in the searched box.
- Where it holds, the twin is a value of a twisted tower: 6y = A m^3 + B m on a line of the cone. The integer tower is
  one line; the cone is a conic's worth of lines. Along every line both members are deep by construction, so the
  cone supplies aligned pairs (both depths) at every size, as K108 predicts for deep columns, and adds a polynomial
  construction of them.
- What the cone does not supply is primality: on the line D = 1 - theta^2 the deep pairs are twin at m = 2, 3, 4, 10
  and not at m = 5..9, 11, 12. The certificate is again the window (F_1^2 = 289 at level 1) or the band (4913).

Prior art: primes +-1 mod 9 split completely in Q(zeta_9)^+ (cyclotomic reciprocity); finiteness of the unit equation
(Evertse 1984).

## 10. Counterpoints and adjudications

**EM, FALSE AS STATED (192 and nine more level-1 landings).**
- Counterpoint 1: the cone holds the twins 3, 12, 30, 33, 147, 27717, two of them far from the integer tower (147 and
  27717 on algebraic lines). The norm form does supply both depths, by construction, on a two-parameter family.
- Counterpoint 2: the search is complete only in a box; outside it the unit equation could have a solution at 192.
- Adjudication: the wide set confirms the refutation at ten distinct landings (192, 798, 1668, 1860, 7140, 12873,
  38577, 122682, 688902, 1871130), each with no X in a box that also holds every solution at the six landings where
  EM holds; the widened box changed only y = 3. EM as stated (every level-1 twin on A_1) stands FALSE AS STATED for X
  in that box. What survives is the cone itself: the twisted towers c_(s,t)(m), with both depths supplied.
- The alignment the twins lack is the exact shift 2 theta. The natural weaker form shifts by 2 times a unit (EMU,
  section 13).

**22a(i), FALSE AS STATED at b = 6** (section 1). Stands.

## 11. What it gives, and the constraints

- The partner's depth is now supplied by construction on the aligned cone A_1: a conic's worth of twisted towers,
  each giving both members deep at level 1 for every integer m. Before this session the only construction that did
  this was the integer tower (one line).
- EM fails, so the cone does not hold every twin. If a cone-type law held at every level v (twins of level v on the
  cone A_v of K_v), twinUnb would reduce to certified points of A_v at unboundedly many v. deepFree n and levelFree n
  are about one base's tree; the cone does not reach them.
- Filter: the cone's depth supply is a polynomial identity (Sh4) with depth at the fixed level 1 (Sh2); used with the
  window or band at level 1 it is P1 at a bounded size only. The step that converges needs the cone at growing v.

Constraints: C8 (Lucas values): the cone is a family of norm values of linear elements in the ring; C16, C17, K85,
K107 (the certificate at its level); C23 (the size step is needed); K108 (on the cone the double tooth is automatic).

## 12. Laws

| law | statement | status |
|---|---|---|
| 22A | 22a(i): the legs of b = 3^e, 2 * 3^e at level 1 are all-deep at L = 1 + e | FALSE AS STATED at b = 6 (46547 = 89 * 523) |
| NF | at level 1, T(X) + 1 = N(X - theta), T(X) - 1 = N(X + theta); a member is all-deep (up to inert cubes) iff it is a norm from Q(theta) | PROVED (norm of a linear element; splitting of +-1 mod 9 primes and class number 1 are prior art) |
| AC | D(X) = N(X - theta) - N(X + theta) = 2 - 2 Q(X), Q(X) = -6ab + 3ac - 3b^2 + 3c^2; on Q = 0, for every integral X = m D(s, t), the members of the column 6y = A m^3 + B m are the norms N(X -+ theta) | PROVED (polynomial identities, `session150a_conic.txt`) |
| EM | every level-1 twin landing has X in Z[theta] with N(X -+ theta) its members (X - theta with every real embedding in [10^-12, p * 10^24]) | FALSE AS STATED: 192 (first), 798, 1668, 1860, 688902, 1871130, 7140, 12873, 38577, 122682 |

## 13. Open items

- **Next test: EMU, the alignment up to a unit.** Statement: for every level-1 twin landing y there are xi, eta in
  Z[theta] with N(xi) = 6y + 1, N(eta) = 6y - 1 (up to sign) and xi - eta = 2 epsilon for a unit epsilon. The cone
  A_1 is the case epsilon = theta (after a shift). Each unit gives its own cone; EMU asks whether their union holds
  every twin. Not decided by K50 to K108. Breaking instance: a level-1 twin landing with no such pair. Run first at
  192, the first landing that breaks EM.
- The cone at level 2 (K_2, degree 9): the norm-equation search is not built.
- The r-factor band (S148), OWL at k = 2 (S147): OPEN.

## 14. Files

- `session150a.py` (modes t22, nf, em, emx, conic) with `session150a_t22.txt`, `session150a_nf.txt`,
  `session150a_em.txt`, `session150a_emx.txt`, `session150a_conic.txt`.
- `session149_axioms.txt` (the manager's audit of K108).
- No kernel file: the general steps here (NF, AC) are polynomial identities whose depth meaning rests on the
  splitting of primes in K_1, which the kernel does not hold.
