# Session 83. Line S: the size of (K_q, g); the 9th-power and 5 layers

Date: 2026-12-05. Two parts, both approved by the owner.

## The owner's check of session 82

0 differences on the headline. LineSK43LocalSlack was rebuilt alone: 4 theorems, all on the three axioms.
- Tally 13 / 18 / 4.
- The two maps take the open sets onto each other exactly.
- 0 covers at the 4 phasings.
- Pair (11, 13): least slack 2, reached at (2, 10), (5, 3), (9, 5), (9, 11). sigma(11, 13) > delta at all 22
  phasings.

The two differences are corrected in Part 1, step 4.

# Part 1. The size argument on (K_q, g)

## 1.1 Pre-registration

- (a) is the averaging identity of session 73 (written there). It is decided by counting the classes of one row, and
  it goes to the kernel now (`avg_hits`).
- (b) is decided by CRT: each column is open to row p with chance (p - 2)/p, independently over the rows up to z.
- (c) is decided by the cap of session 82 (`pair_cap4`) and Bonferroni. The sum step goes to the kernel
  (`group_cap`).
- (d) is decided by Mertens' theorems and the prime number theorem (prior art). The exact rows are the owner's data.
- (e) follows from (a)-(d) for every fixed g.
- The counterpoint, a cut other than floor(sqrt N), is not decided by the laws in hand.

## 1.2 (a), (b), (c), (d): PROVED

**(a)** (`avg_hits`, kernel). Row p strikes the classes v and v + h_p, with h_p != 0 mod p. Each column of U lies
in exactly two of the struck class pairs as v runs over the p phases. So sum_v hits(p, v, U) = 2|U| and
max_v hits(p, v, U) >= 2|U|/p. Summed over the rows above z: S >= s_big |U|, so delta >= (s_big - 1)|U| at every
phasing.

**(b).** Over the phasings of the rows 5..z (row 5 by its class, row p by its phase), column x is open to row p for
p - 2 of the p choices, and the rows are independent by CRT. So mean|U| = N . prod_{5 <= p <= z} (1 - 2/p), and some
phasing has |U| >= mean|U|.

**(c)** (`pair_cap4`, `group_cap`, kernel; Bonferroni). At the all-maxima choice the deficit is 0, so a group's
forced slack is at most its overlap there. That overlap is at most the sum over its pairs of shared columns, so at
most 4 C(g, 2) = 2g(g - 1). Groups of sizes g_i <= g carry sum 2 g_i (g_i - 1) <= 2(g - 1) r. So at the phasing of
(b), (K_q, g) needs 2(g - 1) r > delta >= (s_big - 1) mean|U|, that is

    g > 1 + (s_big - 1) mean|U| / (2r).

**(d), the exact asymptotic statement.** As q -> infinity:
- ln P = theta(q) - ln 6 ~ q.
- d = prod_{5 <= p <= q} (1 - 2/p) ~ c / ln^2 q, with c = 12 e^(-2 gamma) C_2 = 2.4973. Here
  prod_{p > 2}(1 - 2/p)/(1 - 1/p)^2 = C_2, (1 - 1/2)^2 = 1/4, and the factor 1/3 is row 3.
- N = L2(q) ~ (ln P)/d ~ q ln^2 q / c.
- ln z / ln q -> 1/2.
- s_big = sum_{z < p <= q} 2/p = 2 ln(ln q / ln z) + o(1) -> 2 ln 2 = 1.3863.
- mean|U| = N d(z) ~ q (ln q / ln z)^2 -> 4q.
- r = pi(q) - pi(z) ~ q / ln q.

Hence (s_big - 1) mean|U| / (2r) ~ 2(2 ln 2 - 1) ln q = 0.7726 ln q.

The owner's exact rows (s_big from 0.78 at q = 31 down to 0.55 at q = 41, then up to 0.88 at 10^7) are consistent
with this slow approach. Prior art: Mertens' theorems, the prime number theorem, the Hardy-Littlewood constant C_2.

## 1.3 (e) and the counterpoint

**(e), PROVED.** For every fixed g there is q0(g) such that (K_q, g), with the cut z = floor(sqrt N), fails at every
q >= q0(g): the bound in (c) tends to infinity like 0.77 ln q. Also, once s_big > 1, (a) gives S > |U| at every
phasing, so the count decides no phasing and every phasing needs forced overlap of at least (s_big - 1)|U|.

For g = 2 the owner's formulas place the crossing between 10^12 and 10^15. The exact q0(2) is OPEN; its next test is
explicit Mertens bounds (Rosser-Schoenfeld) in (d).

**Counterpoint: the strongest defence of a bounded group size.**
1. *Is the cap attained?* No. A pair of rows above z shares a column only where the CRT point of two of its classes
   lies in [1, N] and in U. For p, p' near q, p p' ~ q^2 is much larger than N ~ q ln^2 q, and the 4 points mostly
   fall outside [1, N]. The cap overstates what groups carry, so the true least g is larger than (c) says. This
   strengthens (e).
2. *A reading of forced slack that gives a group more than 4 C(g, 2).*
   - Counting the exclusions by unreachable columns (session 82's second kind) as carried by the group: those
     depend on the phases of every row outside the group, so they do not add over disjoint groups. That is not a
     grouping statement.
   - Overlapping groups: the forced slacks double count, and their sum no longer bounds the slack of the union.
   Neither reading survives.
3. *Move the cut.*
   - T3 at a phasing can be decided with any cut z' >= floor(sqrt N): U' is the set open to the rows up to z', and
     the rows above z' still have p p' > N, so the cap holds.
   - With z' = q^theta and theta > e^(-1/2) = 0.607, s_big(z') = 2 ln(1/theta) + o(1) < 1. Then (a) gives no
     positive lower bound on delta', and the size argument gives no bound on g.
   - The variant (K_q, g; z') is not reached by (e).

**Adjudication.**
- (e) stands as stated, for the cut floor(sqrt N): PROVED. q0(2) is OPEN.
- Defences 1 and 2 fail.
- Defence 3 is a different statement, with the cut as a free parameter. It survives the size argument and is OPEN.
  The count there no longer forces delta positive: at q = 31, already with z = 10 and s_big = 0.78, 22 of the 35
  phasings have S >= |U|, through the excess of the maxima over the average.

## 1.4 The every-q statement with g as a function of q

Let delta_max(q) = max over phasings of delta, and let g(q) = the least g with 2(g - 1) r > delta_max(q).
- By (c), g(q) >= 1 + (s_big - 1) mean|U| / (2r), which is about 0.77 ln q for large q.

> (K_q, g(q)). For every prime q >= 31 and every phasing of machine q with delta >= 0, the rows above
> z = floor(sqrt N) contain disjoint groups of size at most g(q) whose forced slacks add up to more than delta.

- **Exact hypothesis:** delta < 2(g(q) - 1) r at every phasing. This holds by the definition of g(q).
- **What it asks of a group.** By minimality, 2(g(q) - 2) r <= delta_max < 2(g(q) - 1) r. So at the phasing with
  delta_max, the groups must reach on average more than (g(q) - 2)/(g(q) - 1) of their caps. That fraction tends to
  1 as g(q) grows: nearly every pair in every group must share 4 columns at its maxima.
- **Strictly stronger than T3** whenever g(q) < r. The lower bound 0.77 ln q is far below r ~ q / ln q, so the
  statement is still strictly stronger than T3 as far as (c) decides.
- The mean-overlap count (a pair at its maxima shares about 4|U|/(p p') columns) points further. Groups whose sums
  s_i = sum 2/p satisfy sum s_i^2 / 2 > s_big - 1 need some s_i >= 2(s_big - 1)/s_big, which tends to 0.557: a
  group spanning the primes in (q^0.757, q], a share of the rows that does not shrink with q.
- "g(q) >= c r for some c > 0" is OPEN. Its next test is to turn this count into a construction: a lower bound on
  the overlap of the maxima of two rows, from their dense classes.
- (K_q, r) is (J'), which is T3 restated.

## 1.5 Corrections to the record of session 82 (re-checked, `work/S/session83.py`, seconds)

1. The test session82.py runs gives the rows outside R only the budget left, delta minus the slack R used. As run,
   the minimal sets at (0, 3) are:
   - 6 pairs: (11, 13), (11, 17), (11, 23), (11, 31), (13, 31), (23, 31);
   - 5 triples: (13, 17, 23), (13, 17, 29), (13, 19, 23), (17, 19, 23), (17, 23, 29);
   - one 4-set: (17, 19, 29, 31).

   Under the test as session82.md section 1 wrote it (rows outside R at any phase with deficit <= delta), the
   minimal sets are:
   - 1 pair: (11, 13);
   - 3 triples: (11, 17, 23), (11, 17, 31), (11, 23, 31);
   - 11 sets of 4 rows.

   Both are valid exclusions, because a cover has total slack exactly delta. Session 82's list belongs to the test
   as run. (11, 13) is minimal under both, by slack alone.
2. The pair (11, 31) at (0, 3) has 7 choices with slack 1. Under the test as run:
   - (5, 12) leaves 67;
   - (9, 5) and (9, 15) leave 60;
   - (9, 10), (9, 12), (9, 17), (9, 27) leave 60 and 67.

   Every other choice uses slack >= 2. The pair decides all the same.

Both corrections match the owner's numbers exactly.

# Part 2. The odd part: the 9th-power layer and the 5 layer

Notation: u = u_p in its cyclic group G of order m. A right strike is u of order 9 and a left strike is u of order 18.
For a prime l, write u_l for the l-part of u. K = Q(sqrt D) and eta = (x + sqrt D)/2.

## 2.1 Pre-registration

- A and C are decided by the kernel law `power_layer` (session 79).
- B and C' are decided by the argument of H2 once the Dickson identities are in the kernel (`D9_unit`, `D5_unit`).
- The fields and groups follow from Kummer theory over K(zeta_n), as in sessions 79 and 81.
- The binary reading is decided by the commutator argument of session 81.
- The exception at x = T(y0) is decided by session 78's cube law at the column y0.
- The shares follow from Chebotarev, in session 79's model.
- The construction question is not decided.

## 2.2 The 9th-power layer (PROVED)

**A, for every live row with 27 | m** (`power_layer`).
- Right strike: u has order 9, so u = (m/9) k with k prime to 9. By `power_layer` (d = 9, n = m/9, e = 9), u is a 9th
  power iff 9 | m/9, iff 81 | m.
- Left strike: u has order 18, with d = 18 and n = m/18. u is a 9th power iff 9 | m/18, iff 81 | m, since m is even.
- More generally, at a strike u is a 3^b-th power iff 3^(b+2) | m: cube iff 27 | m, 9th power iff 81 | m.

**B, for every live row (9 | m)** (`D9_unit`).
- T(T(v + 1/v)) = v^9 + v^(-9). A root w of T(T(w)) = x is w = v + 1/v with v in F_p^* or in the norm-one group of
  F_(p^2), and v^9 = u or u^(-1). If v lies outside G, then u lies in G ∩ H = {+-1}, which does not happen off the
  band. So v is in G.
- If u is a 9th power, then gcd(9, m) = 9 ninth roots give 9 distinct w: v + 1/v = v' + 1/v' forces v' = v or 1/v,
  and (1/v)^9 = u^(-1) != u.
- Otherwise there is no root.

**The field, the base field, the group (PROVED, written).**
- M_9 is the splitting field of T(T(w)) - x. It lies in N_9(eta^(1/9)), with N_9 = K(zeta_9).
- The base field is F_9 = N_9^rho = Q(zeta_9)^+ (sqrt(-3D)): a sextic CM field with real subfield Q(zeta_9)^+ and
  unique quadratic subfield Q(sqrt(-3D)).
- M_9 F_9 / F_9 is cyclic of order 9 under (H9): eta is not a cube in N_9. Because K(eta^(1/3))/K is not Galois when
  eta is not a cube in K, (H9) is equivalent to x != T(y) for every integer y.
- Over Q the group is C9 ⋊ (Z/9)^*, acting by multiplication. It is dihedral over Q(zeta_9)^+, and over
  Q(sqrt(-3D)) it is C9 ⋊ {1, 4, 7}. Its quotient C3 ⋊ (Z/3)^* is the cube layer (session 78).
- For live rows passing E2, 27 | m iff p splits completely in F_27. More generally, n | m iff p splits completely in
  F_n: the Frobenius of p in Gal(F_n/Q) = (Z/n)^* is (D/p) p, and m = p - (D/p).
- The kind: u is a 9th power iff chi_9(P) = 1 for P | p in F_9, with chi_9^3 = chi_3 ∘ N.

**No quadratic field reads it (PROVED).**
- k = Q(sqrt(-3D)), on rows with 27 | m and u a cube. Suppose the kind were a function of the class in Gal(A/k),
  with A/k abelian. Then, by Chebotarev and Bauer as in session 81, M_9 F_9 ⊂ A W M_3 F_9.
  - Gal(M_3 F_9 / k) = C3 ⋊ {1, 4, 7} is abelian, because 4 = 7 = 1 mod 3. So the commutator subgroup of
    Gal(A W M_3 F_9 / k), which embeds in C3, is trivial.
  - Gal(M_9 F_9 / k) has commutator subgroup (4 - 1) C9 = C3 != 1. Contradiction.
- k quadratic and meeting M_9 F_9 only in Q, for example Q(sqrt(-D)). Hol(C9) has commutator subgroup C9, of order
  9, against at most 3. Contradiction.
- Hol(C9) has abelianization (Z/9)^* = C6, so Q(sqrt(-3D)) is the only quadratic subfield of M_9 F_9. These two cases
  cover every quadratic field.

This is the owner's E at t = 3, 4, 5, 7, 8.

**The object that reads it.** chi_9 is an order-9 ring class character of the sextic CM field
F_9 = Q(zeta_9)^+(sqrt(-3(9t^2 - 4))), relative to Z[zeta_9 + zeta_9^(-1)]. It is unramified outside 3; at l | D the
ramification is already in F_9.

The column fixes:
- F_9;
- the character, as the Artin character of the splitting field of T(T(w)) = 3t;
- 9 divides that ring class number.

**The exception (PROVED).** Let x = T(y0), with 3 | y0 (forced by 3 | x), y0 = 3t'. Then eta = epsilon^3, where
epsilon = epsilon_(y0) is the unit of trace y0.
- At rows with 27 | m, u = e^3 with e = epsilon mod p, and u is a 9th power iff e is in G^3 . G[3]. G[3] lies in G^3
  when 9 | m, so u is a 9th power iff epsilon_(y0) mod p is a cube.
- That is the cube layer of the column t', read (session 78) by forms of discriminant -27(9t'^2 - 4).
- At t = 6: x = 18 = T(3), t' = 1. The discriminant is -135 = -15 . 9: conductor 3 in Q(sqrt(-15)) =
  Q(sqrt(-3D)), with D = 320 = 64 . 5. Every row is a cube, because the cube layer of x is trivial. This is exactly the
  owner's exception: 28 classes, 0 holding both kinds; at conductor 3, 8,298 pairs with 0 disagreements.
- In general: at x = T(y), the 3^(b+1)-th power layer of x is the 3^b-th power layer of y.

## 2.3 The 5 layer (PROVED)

**C, for every live row with 5 | m** (`power_layer`). At a strike u has order 9 or 18, which is prime to 5. So
u = (m/9) k or (m/18) k with 5^b | m/9 and m/18 whenever 5^b | m, and u is a 5^b-th power for every b with 5^b | m:
a 5th power at 5 | m, a 25th power at 25 | m. For every prime l >= 5, a struck u is an l^b-th power for every b.

**C', for every live row with 5 | m** (`D5_unit`). D_5(v + 1/v) = v^5 + v^(-5). As in B, there are 5 roots when u is
a 5th power (gcd(5, m) = 5) and none otherwise.

**The field, the base field, the group (PROVED, written).**
- The base field is F_5 = N_5^rho with N_5 = K(zeta_5): a cyclic quartic CM field with real subfield Q(sqrt 5),
  its unique quadratic subfield. Gal(F_5/Q) = (Z/5)^* = C4.
- M_5 F_5 / F_5 is cyclic of order 5 under (H5): x != D_5(y) for every integer y.
- Over Q the group is C5 ⋊ (Z/5)^*, the Frobenius group of order 20. Over Q(sqrt 5) it is dihedral D5.
- For live rows passing E2, 5 | m iff p splits completely in F_5.

**No quadratic field reads it (PROVED).**
- Over Q(sqrt 5), Gal(M_5 F_5 / Q(sqrt 5)) = D5 is not abelian.
- Over a quadratic k meeting M_5 F_5 only in Q (Q(sqrt(-D)), Q(sqrt(-3D)), Q(sqrt(-5D)), Q(sqrt(-15D))), the group is
  the Frobenius group, also not abelian.
- So an abelian A/k reading the kind would put M_5 F_5 inside the abelian A W F_5 k. Contradiction.

This is the owner's E at all six columns.

**The object that reads it.** chi_5 is an order-5 ring class character of the quartic CM field F_5, relative to
Z[(1 + sqrt 5)/2], unramified outside 5. The column fixes F_5 and the character, as the Artin character of the
splitting field of y^5 - 5y^3 + 5y = 3t.

**Every prime l >= 5 at once (PROVED, written).**
- F_l is the cyclic CM field of degree l - 1 inside K(zeta_l), with real subfield Q(zeta_l)^+.
- Its quadratic subfield is Q(sqrt l) if l = 1 mod 4, and Q(sqrt(-l D)) if l = 3 mod 4.
- The group over Q is Hol(C_l), whose commutator subgroup is C_l.
- So no quadratic field reads the l-layer under (H_l): x != D_l(y).
- l = 3 is the one odd prime with phi(l) = 2: its layer, the cube, is the one read by binary forms.

## 2.4 The joint rule for every odd prime l, and the shares

**The rule (PROVED; `power_layer`).** At a row, the l-tower is all the l^b-th power layers with l^b | m. It leaves
the row iff u_l equals the l-part of a strike:
- for l = 3, u_3 has order exactly 9. At a strike, the 3^b-th power layer passes iff 3^(b+2) | m. So, with
  k = v_3(m), the row needs u a 3^b-th power for b <= k - 2 and not a 3^(k-1)-th power;
- for l >= 5, u_l = 1. A strike passes every l^b-th power layer.

The odd towers act on both legs together, and they never name a leg. The legs are named by the 2-part alone
(session 81).

**All towers together.** u strikes a leg iff u_2 = +-1 (the sign names the leg), u_3 has order 9, and u_l = 1 for
every l >= 5: that is, ord u is 9 or 18. So the rows left by every tower are exactly the striking rows.

**Shares** (session 79's model; v_3(m) = k with chance 2 . 3^(1-k) for k >= 2; v_l(m) >= 1 with chance 1/(l - 1),
geometric beyond; u_l uniform). The factor of the 2-part with the squares is 1/3.

| layers | factor | share | owner |
|---|---|---|---|
| squares, cube, all powers of 2 | 1/3 . 5/9 | 5/27 = 0.1852 | 0.1850 |
| + 9th power | 1/3 . 41/81 | 41/243 = 0.1687 | 0.1688 |
| all powers of 3 | 1/3 . 1/2 | 1/6 = 0.1667 | 0.1668 |
| + 5th power | 1/6 . 4/5 | 2/15 = 0.1333 | 0.1326 |
| all powers of 5 | 1/6 . 19/24 | 19/144 = 0.1319 | 0.1314 |

The factors:
- 3-tower: sum_{k >= 2} 2 . 3^(1-k) . 6/3^k = 1/2.
- 9th power: 2/3 . 2/3 + 2/9 . 6/27 + 1/9 . 1/9 = 41/81.
- l-tower (l >= 5): (l - 2)/(l - 1) + 1/(l^2 - 1) = (l^2 - l - 1)/(l^2 - 1). That is 19/24 at l = 5; a single 5th-power
  layer gives 4/5.

The product over l diverges to 0 like prod (1 - 1/l): with every tower in, only the striking rows are left, about
12/m of the rows.

## 2.5 What this adds to the construction question

- **Every row is classified.** Each non-striking row has a least prime l whose tower decides it. Its deciding layer
  is read by the ring class group of the CM field F_(l^b) of the column, of degree phi(l^b). Binary forms over Z read
  exactly the layers with phi(n) <= 2: the squares, the cube and the 4th power.
- **The question restated.** The construction question of session 81 becomes: a column construction under which
  every row up to the root with u_2 = +-1 that passes the squares and the cube has a deciding prime: u_3 not of order
  9 (9th power and higher layers), or u_l != 1 for some l >= 5. With every tower in, the rows left are exactly the
  striking rows. So the question in full is the twin column statement: no row up to the root has ord u_p in {9, 18}.
- **What is known of the decision.** It is distributed over the fields F_n, n | m, one CM field per prime power, all
  fixed by the column.
- **The exceptional columns.** x = T(y) shifts the 3-tower of x to that of y, and x = D_l(y) does the same for l.
  These are the only columns where a layer collapses to a lower one.
- Status: OPEN. No construction is found.

## 3. The kernel: `LineSK44OddLayers`

`C:/dev/primes/proofs/LineSK44OddLayers.lean` (imports `LineSK43LocalSlack`) has 6 theorems:
- `avg_hits`: (a) of Part 1;
- `group_cap`: (c) of Part 1;
- `D9_unit`: B;
- `D5_unit`: C';
- `l_tower`: the l-tower share identity;
- `three_shares`: 5/9, 41/81, 2/15, 19/144.

Built alone with one thread: exit 0, empty log, first build.

Audit (`LineSAxioms.lean` regenerated): 554 theorems in 47 files, 0 sorryAx, 0 errors. All 6 new theorems use the three
axioms. Output: `work/S/session83_axioms.txt`.

## 4. The ledger of line S, sessions 50 to 83

Kinds: K = kernel; KH = kernel with hypotheses (each named); W = written only; N = computed.

| session | PROVED entry | kind | where; the hypotheses |
|---|---|---|---|
| 50 | size form of M; the class machine; the columns at the mirror centre | W | |
| 50 | EL'(q) at 5..13; S2(q) at 5..29 | N | enumerations |
| 51 | D | K | `LineSK3LemmaK.D_product` |
| 51 | D1 | K | `LineSK9Pairs.D1_tooth`, `D1_twin` |
| 51 | PH0; the need identity; R1 | K | `PH0`, `PH0_phase`, `need_identity`, `R1` |
| 51 | E | KH | `E_bound`; hypothesis NoShare(up; S, {y}) |
| 51 | E, run form (up = the rows above 3L + 1) | K | `LineSK17RunE.E_run_twin`, `E_run_tooth`; NoShare derived from `twin_one_each_sharp` (exact: `sharp_example`) |
| 51 | the forms of the hazard | W | |
| 51 | N(L) even (L >= 1) | K | `LineSK22Even.Nwin_twin_even`, `Nwin_le_one` (rows p >= 5; primality and coprimality not used) |
| 51 | the first lap, N(q) <= rho P for q > 10^7 | N | C_q < 1.4174 and the two estimates of Rosser and Schoenfeld |
| 52 | OnePrimeWalk | K | `OnePrimeWalk.lean` |
| 52 | C0 | KH + N | `C0_conditional` (the two Rosser–Schoenfeld bounds) for q >= 101; q <= 97 by the table |
| 52 | M1 one tooth with its exact sum; L d^2 | K | `M1_exact`, `M1_le`, with `pair_tooth` |
| 52 | the closed form of the shortfall (g / phi(g)^2) | W | |
| 52 | the pairs a multiple of r apart at most 1/r | K | `M1_multiples` |
| 52 | E C(X, 2) = sum (L - j) P(0, j open) | K | `LineSK18PairSum.choose_two_tooth` (rows p > 0); `choose_two_mean` for any shift-invariant pair law |
| 52 | Var X <= L d (1 - d) | KH | `ranges_sum` with `M1_le`; hypothesis: the variance identity (its pair part is now `choose_two_tooth`; E X^2 = E X + 2 E C(X, 2) and E X = L d not assembled) |
| 52 | C1 two teeth | W | |
| 52 | C2 | K | `C2_le`, `C2_ge` |
| 52 | GF at L <= 46 and L <= 10, every q | KH + N | C2 (K) on the machines of the rows below L/2 (one tooth) or up to 3L - 2 (two teeth), whose GF is the integer certificate (N) |
| 52 | C3; PAIR(1) | K; KH | `C3_window`, `C3_mean`; `PAIR_one` with the hypothesis E N_2 = (L - 2r) P(0, 2r) (E C(X, 2) now K) |
| 53 | (I1), (I2) | K | `I1`, `I2`, `I1_gen` |
| 53 | OS gives SB, TS; TS gives GF; SB gives the exponential form | K | `OS_gives_SB`, `OS_gives_TS`, `TS_gives_GF` (mean, mass, d < 1), `SB_gives_exp` |
| 53 | B2: OS through an easy row | K | `OS_easy` (d >= 0, |V| <= L) |
| 53 | B2: an independent row; one period (TS and OS) | K | `indep_T`, `indep_TS`, `period_T`, `period_TS`; coefficients `LineSK16Coeff.period_Tk`, `period_OS` (A = d P, A <= P, the law moved up by A), `indep_OS` (the thinning G_b(z) = G_a(theta + (1 - theta) z)) |
| 53 | OS at L <= 58 (one tooth), L <= 10 (two teeth), every q | KH + N | the easy-row step K; OS on 2..5 and 2..7 K on the machine (`os_2_3_5_machine`, `os_2_7_machine` through `osAt_link`); 2..11 to 2..23 and 5..5 to 5..23 N |
| 53 | B3: the recursion of T through any row | K | `T_any_row` |
| 54 | theorem A; G_q(z) >= (1/P_y) z^(delta X_y) | K | `theorem_A_exact`, `theorem_A_bound`, `theorem_A_starts` |
| 54 | the gate in closed form | K | `gate_binomial`, `gate_binomial_at`, `gate_exp`, `gate_exp_at`, `K_ge_dI` |
| 54 | the step of rho (band factor) | K | `LineSK23DeltaRho.Phi_step` (r prime, the rows below primes other than r), `rho_step` (L > 0, Phi(L) != 0) |
| 54 | lemma K; theorems F, Z | K | `K_left`, `K_right`, `theorem_F_tooth`, `theorem_Z_tooth` |
| 54 | the instance of Z | KH + N | `exceeds_of_Z_tooth`; the count C and the product bounds |
| 54 | B2: the chain frame, tilt map, base | K | `tilt_map`, `tilt_one`, `row_two_base`, `chain_le` |
| 54 | (I3); the chain identity of the step law; the closed form of Delta_2 | K | `I3`; `delta_chain`, `delta_step`; `LineSK23DeltaRho.delta_two` (every z), `delta_two_tilt` |
| 54 | B3: D through an easy row; DK passes an easy row | K | `D_recursion`; `DK_easy` (P(Y = 1) = d on M) |
| 54 | DK: independent row; one period | K (period); KH (independent) | `period_Dk`, `period_DK`; `indep_NC`, `indep_D`, `indep_DK` (hypotheses: the share of the next column of both laws, the thinning of both) |
| 54 | NC at L <= 57 | N | DK cells on B_L and the gap tables |
| 54 | B4: D through any row | K | `D_any_row` |
| 55 | B1: which classes exceed which statement | K | `exceed_GF_iff`, `exceed_EXP_iff` (theta >= 0), `Z_LEM_necessary` |
| 55 | B2: Proposition R | K (a); KH + N (b) | `PropR_a`; `rho_lower` (the bounds of pi and of d_y), `PropR_b_LEM`, `PropR_b_GF_EXP`; the range of g and the grid N |
| 55 | B2 (c): kappa >= 0.895 exceeded | N | sieve counts and product bounds |
| 55 | B4: the row step with a cut share; the bound of E SH | W | |
| 56 | theorem A_R; the identity of a band; Z_B; B6 | K | K2, K6, K4, K5 theorems |
| 56 | the two-term bound | K | `bonferroni_count`, `two_term`, `abel_blocks`, `abel_bound`, `block_majorant`; its instances N |
| 56 | theorem B; the instances of B2 to B4 | W + N | Rankin, the bounds of pi, theta and the product |
| 57 | A2_R; the gate with twin products | K | K2 theorems with `twinRow` |
| 57 | lemma K2; theorem Z2 | K | `tail_twin`, `twin_one_each`, `theorem_Z_twin` |
| 57 | the instance of Z2 | KH + N | `exceeds_of_Z_twin`; C = 20,410,209 and the product bounds |
| 57 | the band identity in two teeth; the four-case count | K | `band_twin`; `four_case` (y1 <= y2, 6L + 1 below the squares) |
| 57 | theorem B in two teeth | W + N | as theorem B |
| 59 | the twin covering of the aligned classes below independent | N | 51 cells |
| 60 | F3: the class average and the reduction | K | `LineSK15Classes.class_average`, `exactC_eq_c`, `F3_reduction`, `F3_period`, `F3_twin`, `exists_class_above` |
| 60 | GF of the row 5 alone, every L, every z >= 0 | K | `row_five_base` |
| 60 | GF of the rows 5, 7 at L <= 200 at the tilts | N | exact rationals |
| 60 | D_f <= 0 at every class of y = 5, 7, every L <= W | N | 5..19 to 5..29, the chain gated against the runs count |
| 60 | R_i + U_i <= 0 at every column (mu^U_i >= delta) | K | `LineSK20Chain.muU_twin` (rows p >= 2; any class, any column, any marking of the old rows), from `harris`, `monP_cover`, `Elev_chain_ge`, `chain_ge`, `muU_ge` |
| 61 | the twin lemma at L from D_f <= 0 at the five classes of the row 5 | K | `LineSK19Compose.twin_from_row5` (rows prime, distinct); `Nwin_row5` |
| 61 | below one start: lemma at L = N(L) = 0 = every class empty = D_f <= 0 at every class | KH | `FW_iff_empty`, `classes_empty_iff`, `FW_iff_classes`; hypothesis P (1 - d)^L < 1 |
| 61 | a class with a start left has D_f > 0 | KH | `class_left_above` (`c_ge_inv`, `class_pow_le`); hypothesis P (1 - d)^L < 1 |
| 61 | the per-class form of FW at W | KH | `FW_classes_C0`; hypotheses: the two bounds of Rosser and Schoenfeld, q >= 101 (as `C0_conditional`) |
| 61 | the rows above 3L + 1 cover at most independently (the rest of the split >= 0) | K | `LineSK21Split.rest_nonneg` (big rows prime, p >= 5, p >= 3L + 2) |
| 61 | the prefix slack s_f(i) >= 0 along every class of y = 5, 7 | N | 5..19 to 5..29, gated against the runs count |
| 61 | every drop of s_f at y = 5 covered by the gains of the earlier columns sharing a class or a phase with it (T1h) | N | 57 spending columns on 5..19 to 5..29, 0 exceptions |
| 62 | a drop needs a link: no phase on c and an earlier column gives mu >= delta | K | `LineSK24Link.no_link_no_drop` (any rows, any phases; no primality) |
| 62 | T3h (each gain paid once, forward, by a linked row) gives s_f >= 0 at every prefix | K | `t3h_prefix` |
| 62 | T3h on the five classes of the row 5 | N | 5..19, 5..23, 5..29, 57 drops, 0 exceptions (maximum flow and oldest-first) |
| 62 | N(L) <= P (1 - d)^L < 2 gives N(L) = 0; N does not increase with the window; FW from the lemma at one L <= W | K | `FW_of_lt_two`, `Nwin_anti`, `FW_two` (rows p >= 5, L >= 1) |
| 62 | the C0 form with the factor 2 | K | `lt_two_of_rate` |
| 62 | the lemma at L is D_f <= 0 at the five classes, below two starts | KH | `FW_iff_classes_two`; hypothesis P (1 - d)^L < 2 |
| 62 | the least L with P (1 - d)^L < 2 | N | 51, 70, 91 against W = 57, 84, 135 (q = 19, 23, 29); table q = 5..131 |
| 63 | the class covering does not depend on the order of the chain (H1) | K | `LineSK25Order.chainProd_eq`, `chainProd_order` (every row with a phase, every prefix with a start left), `c_empty`, `telescope` |
| 63 | negative windows of a row-5 class need the row 7 (link distance 2) | N | 587 sets F of primes 7..53, prod F <= 2e5: 225 of 225 sets with the row 7, 0 of 362 without |
| 63 | an order with every prefix >= 0 exists iff the window is >= 0 | N | the test family, 176 of 176 windows, exact subset search |
| 63 | the greedy order keeps every prefix >= 0, and T3h holds in it | N | the test family, 176 of 176 (recorded as computed) |
| 63 | every negative window has a free row p > L (H2) | N | 677 of 677; 3 of 14,900 windows with every free row p <= L |
| 64 | at L >= p every phase of the row p strikes two columns of the window | K | `LineSK26Real.twin_two_strikes` (p prime, p >= 5), with `six_ne_zero`, `two_ne_zero_zmod` |
| 64 | at L >= q no row reaches 3L + 2 (the rest of the split is empty) | K | `no_rows_above` |
| 64 | the comb sum of C1 split by the part of g on the rows above L | K | `comb_split` |
| 64 | both groups of the split <= 0 (H_1: the rows <= L alone; H_rest) | N | every L <= 250, every prime q in [L, 3L + 1], 10,812 cells, 0 exceptions |
| 64 | at L >= q the link losses of a class stay below its R + U gains (Lambda <= G, losses / G <= 0.784) | N | 5..19, 5..23, 5..29, every alive L >= q, 136 cells, 0 exceptions |
| 64 | every class of the row 5 empty below the factor-2 L | N | from L = 25, 34, 43 against 51, 70, 91 (q = 19, 23, 29); 24 and 33 gated by the direct sieve |
| 65 | the longest struck run of 5..19, 5..23, 5..29 is 24, 33, 42 | N | the open columns built by the Chinese remainder theorem over the whole period |
| 65 | U1: 1 - mu_k <= (1 - mu^U_k) + beta_k, the loss at a linked column at most the share on a linking phase | K | `LineSK27Death.union_core`, `union_bound` (any rows under `RowOK`, `FreshInv`), `union_twin` (rows prime >= 5; old rows with their phases on c striking E), with `rowOK_chain`, `allOK_twin`, `freshInv_cover` |
| 65 | the death move: at a column every alive tuple leaves open, every one-row move onto it opens a pin of that row | K | `death_move` (valid tuples), `strike_has_row`, `valid_set`, `opn_set_hit`, `opn_set_pin` |
| 65 | two teeth: a phase is fixed by one column in each of its classes; the other phases on one class are the neighbours f -+ 3^-1 | K | `twin_rigid`, `twin_neighbour_minus`, `twin_neighbour_plus` (p prime >= 5) |
| 65 | the law of the death (X(c) iff the class survives c; the class dies where Y(c)) | K + W | the parts above; the assembly over tuples written |
| 65 | rigidity is kept as the window grows; a rigid tuple dies at its own first open fixed column | W | |
| 65 | at the death every row has a pin at a non-link distance; every alive tuple rigid on 5..23, 5..29 | N | 1,275, 66, 35 pairs; 11 of 11, 5 of 5 tuples (1 of 255 on 5..19) |
| 66 | U1 in two teeth with K20's old marking: no hypothesis beyond the rows prime >= 5 | K | `LineSK28Rigid.oldOK_of_old`, `union_twin_old` (with `twin_hit_shift`) |
| 66 | a one-row move keeps E struck iff the new phase strikes every pin of the row | K | `move_keeps_iff` (with `opnOff`, `opn_set_eq`) |
| 66 | the death law over tuples: the class dies at c iff no valid alive tuple has a one-row move onto c keeping E struck; iff every such move misses a pin | K | `death_iff`, `death_iff_pins` (any rows) |
| 66 | alive and pins persist as the window grows; a rigid row has no move at any larger window | K | `alive_mono`, `pin_persist`, `rigid_persist` |
| 66 | two teeth: the row strikes c iff c is congruent to one of its two pins; the phase is the only one on both pins; a rigid tuple has no alive one-row neighbour | K | `twin_hit_pins`, `rigid_phase_unique`, `rigid_no_move`, `rigid_isolated` (p prime >= 5) |
| 66 | a rigid tuple ends its run at the first fixed column congruent to no pin modulo its row | K | `rigid_run` (with `opn_iff_rows`); check 17 of 17 |
| 66 | the placement in first-pin order holds at every step where g_k is a pin | W | section 2.3 |
| 66 | at the death the rigid point lies 2 to 7 columns before c*; the pins are 83 to 92 per cent of E | N | 17 rigid tuples on 5..19, 5..23, 5..29 |
| 67 | the mirror walk on the leg e, one proof for both legs, no factor step: home open; the mirror image 6P + e of the other leg's home on the leg e and open; the first stop at a column at most P; an open number below (q + 1)^2 a prime above q | K | `MirrorLegs.leg_walk` (`home_open`, `mirror_home`, `first_stop`, `window_prime`) |
| 67 | the landing of a leg below (q + 1)^2 iff a prime of that leg in (q, (q + 1)^2); one leg lands by Bertrand; both legs land for 5 <= q < 788537 | K | `lands_iff_first`, `lands_iff_prime`, `one_leg_lands`, `both_legs_land_upto` |
| 67 | the pair shift: row p strikes the right cell at n iff the left cell at n + h_p; the version n - h_p false | K | `shift_law`, `shift_minus_false` |
| 67 | a row leaves both cells of a column open iff the columns since its last left strike are neither 0 nor p - h_p | K | `twin_cell_iff` (p prime >= 5); check 0 of 412 columns |
| 67 | row 5 strikes a cell next to every twin column, by the class mod 5; two neighbouring twin columns start at n = 2 mod 5 | K | `twin_neighbour_five`, `quad_class_five`; check 0 of 112 twins |
| 67 | the columns h_p back from a right strike and h_p on from a left strike are free of the row on both legs | K | `back_column_free`, `fore_column_free` |
| 67 | the gap words of the twins on 5..5 to 5..29: equal stops 0.471, alternation 0.226, one-row blocks 0.596 to 1.0 | N | 104 gaps, 112 twins |
| 68 | (e) of the mirror walk for every q >= 5: the first stop of each leg in the window and a prime above q | KH | `MirrorLegs.leg_walk_lands` (hypothesis `LegsLand`; prior art Breusch 1932) |
| 68 | (e) for 5 <= q < 788537 | K | `MirrorLegs.both_legs_land_upto` |
| 68 | the one-class move: a row pinned in one class keeps every pin at the neighbour phase f - h or f + h; the tuple has an alive one-row neighbour | K | `LineSK29Move.one_class_move`, `one_class_neighbour` (with `twin_hit_minus_move`, `twin_hit_plus_move`, `not_dvd_h`) |
| 68 | the placement law at the pin steps | K | `placement_pin_step` (any rows, any linear order) |
| 68 | a rigid tuple of m twin rows has 2m distinct pins: 2m <= \|E\| | K | `pins_card` (with `opnOff_other`) |
| 68 | every run ends at the class death or before | K | `dies_ends` |
| 68 | a tuple rigid at r: e - r <= c*(a) - f_2m(a) | W | section 4, steps 1 to 4 (from `rigid_run`, `dies_ends`, `pins_card`) |
| 68 | a tuple rigid at r ends its run before r + q; at most three struck fixed columns after r | N | every tuple of every class on 5..19, 5..23, 5..29: 91 tuples with a rigid point, e - r0 at most 2, 5, 7, 0 exceptions |
| 69 | the window of a rigid tuple: a column is open iff it is congruent to no pin; the run ends at the class death c or before; 2m <= \|E\|; r is at least the 2m-th fixed column | K | `LineSK30Window.rigid_window` (valid tuple, a pin in each class over E = {x in Fx \| x <= r}, the class dying at c; no alive hypothesis) |
| 69 | at a class death every row of every valid alive tuple has a pin, and each phase of the row on c misses one | K | `death_row_pinned` (with `twin_phase_on`) |
| 69 | every column has a phase of the twin row on it (p prime, p >= 5) | K | `twin_phase_on` |
| 69 | a non-rigid tuple's one-class neighbour ends its run at or after the tuple's own end | K | `one_class_neighbour` with E = the fixed columns below e; 0 exceptions in 1781 + 47 moves |
| 69 | the neighbour passes e iff e is congruent to the moved row's new residue (u - h after an A-move, u + 2h after a B-move); passing e it ends at c* | N | every tuple with e >= c* - 2 on 5..19, 5..23, 5..29 (120 neighbours pass e, all to c*) |
| 69 | a tuple with a rigid point strikes at most R2 fixed columns after r0 (T2) | N | 91 tuples on 5..19, 5..23, 5..29, 0 exceptions; no map (section 2.3) |
| 70 | N1: a tuple with a row pinned in one class over the fixed columns below e has a valid one-row neighbour u' != f striking all of them, open only at e or later | K | `LineSK31Peak.neighbour_end_ge` (no hypothesis that the tuple strikes those columns) |
| 70 | the peak law: every row of a peak has a pin below e, and every phase of that row on e misses one of its pins | K | `peak_row_pinned` (`IsPeak`, `EndsAt`) |
| 70 | a peak of m rows has m distinct pins: m <= \|E\|, e at least the (m+1)-th fixed column | K | `peak_card` |
| 70 | every run end is at most the end of some peak; the walk along moves that pass e terminates | KH | `exists_peak_above` (hypothesis: every valid tuple leaves some column of the finite set Fx open), with `exists_end` |
| 70 | in a class dying at c, every tuple ending at c is a peak and every run end is at most c: c* is the largest peak end | K | `death_peak` |
| 70 | a tuple ending at e is a peak iff every row is pinned and every row pinned in one class only has its new residue (u - h, u + 2h) off e | W | section 1, from `move_keeps_iff` (gates (c), (d): 8080 covers and the peaks at c* - 1, c* - 2 checked by the definition) |
| 70 | the least peak end is the (m+1)-th fixed column, and every least peak is an exact partition (one pin per row, k = m) | N | all 15 classes of 5..19, 5..23, 5..29 |
| 70 | the peaks: 5529, 41,730, 400,634; rigid share 0.054, 0.067, 0.015 per cent; mode of k is m - 1 | N | every peak of 5..19, 5..23, 5..29 by the cover search from the pins |
| 70 | on 5..29, c* - 1 (classes 0, 1) is struck by row 13 alone in class A for the one tuple alive there | N | session 65 tuples; `work/S/session70a.py` |
| 71 | the peak test: a valid tuple ending at e is a peak iff every row has a pin below e and every row with all pins in one class has its new residue off e | K | `LineSK32PeakIff.peak_iff` (h_p with p \| 3h - 1), with `one_class_onto`, `hit_zmod`, `exists_shift` |
| 71 | a row pinned in both classes has no phase on e whose move keeps E struck | K | `both_pinned_passes` |
| 71 | in a class dying at c, every run end lies below the end of a pinned tuple ending at c or before, and every tuple ending at c is pinned: c is the largest end of a pinned tuple | KH | `cstar_pinned` (hypothesis: every valid tuple leaves some column of Fx open) |
| 71 | a peak is a local maximum of the run end under one-row moves | K | `peak_local_max` |
| 71 | a one-row neighbour that ends below the tuple's end is never a peak; two peaks with different ends are never one-row neighbours | K | `no_descent` (with `opnOff_of_opn`) |
| 71 | at a peak, D (the columns struck twice or more) <= the fixed columns in [f_{m+1}, e) < e - f_{m+1} for e >= f_{m+1} + 2 | W | section 4, from `peak_card` |
| 71 | the peaks at c* on 5..23 and 5..29 (and at c* - 2) have D = 2 to 4, and every such column is the residue repeat of a pin | N | 11 + 26 and 5 + 3 peaks; on 5..19, 205 of 255 and 189 of 246 |
| 72 | F1: five consecutive terms of a progression of difference p coprime to 5 hold exactly three fixed columns; of k terms at most 3 floor(k/5) + min(3, k mod 5) | K | `LineSK33Budget.block_three`, `fixed_ap_blocks`, `fixed_ap_le` |
| 72 | the strike identity: when E is struck, the strikes summed equal \|E\| + the sum over E of (mult - 1) | K | `strike_identity` |
| 72 | the bare count: if s(q) < 1 then e - 1 <= (4 + 6m)/(1 - s(q)); 218 and 582 at q = 19, 23, above L2 = 51, 70 | W | section 1, steps 1 and 2 |
| 72 | O >= (pair coincidences) - (triple coincidences) in E; a pair forces at least 3 floor(floor(N/(p p'))/5) fixed coincidences per class, none when p p' > N | W | section 1, 3b (from `fixed_ap_blocks` with difference p p', and mult - 1 >= C(mult, 2) - C(mult, 3)) |
| 73 | A2: the turn n -> P - n exchanges the legs; the aligned columns are symmetric about P/2 | K | `LineSK34Legs.leg_swap`, `leg_swap'`, `aligned_swap` |
| 73 | equal steps at the mirror; k_L(P) = k_L(n - 1) + k_R(P - n) + 1 and its mirror; D(P - n) = D(n - 1); the steps at P - a for aligned a | K | `window_swap`, `steps_mirror`, `steps_palindrome_left`, `steps_palindrome_right`, `step_diff_palindrome`, `mirror_steps_aligned` (1 <= n <= P) |
| 73 | an aligned column strictly inside (0, P), t P/5 = 2 mod 5; the first aligned column n* exists, n* < P; k_L(n*) + k_R(n*) <= n* + 1 | K | `aligned_inside`, `first_aligned` (q >= 5), `steps_first_aligned` |
| 73 | n* is the run end of line S's real tuple (class a = 0, real phases), so FW(q) implies n* <= L2(q); the real tuple is the only tuple symmetric under the turn | W | section 2.5 |
| 73 | the averaging identity: sum over v of hits(p, v, U) = 2 \|U\| for every row p > z, so the sum of the row maxima is at least s_big \|U\| | W | section 3.2 |
| 73 | T3 at q = 29 by count: at all 35 phasings of the rows up to z the row maxima above z sum below \|U\| (instance) | N | section 3.2 |
| 74 | in the window zone (6n + 1 < (q + 1)^2) column n >= 1 is aligned iff 6n - 1, 6n + 1 are primes above q; a column aligned for a machine z with its numbers above q and below (z + 1)^2 is aligned for q | K | `LineSK35Descent.open_of_prime_gt`, `descent_open`, `descent_aligned`, `aligned_iff_twin`, `first_aligned_le` |
| 74 | C(q): floor((q + 1)/6) + L2(z') <= L2(q) and z' < q, z' = floor sqrt(6 L2(q) + 1), every prime q >= 7 | W | section 2.6: Rosser–Schoenfeld bounds for q >= 400; exact check 7 <= q < 400, smallest margin 3 |
| 74 | the descent: if the real machine z (6(t0 + L2(z)) + 1 < (z + 1)^2, t0 = floor((q + 1)/6)) has an aligned column in (t0, t0 + L2(z)], then n*(q) <= t0 + L2(z) <= L2(q); FW at z_min(q) (about 1.5 sqrt q) at one tuple implies the mirror line at q | W | section 2.6 (K35 and C(q)) |
| 74 | every tuple is the real tuple seen from an origin t (CRT); e(t - 1) = e(t) + 1 at a non-aligned t, so the overall c* is attained only at aligned origins; the turn adds nothing on n* beyond ±n and M1 | W | sections 2.7, 2.8 |
| 74 | the height lemma: at height h, row p hits U_z beyond its own column only if 6(h + N) + 1 >= p z+ | W | section 2.7 |
| 74 | T3 at q = 31, N = 115, every class: (ii') at 13 phasings, exact near-maximal search with 0 covers at the other 22; FW(31) (instance) | N | section 3 |
| 75 | B1: a column aligned for q and struck for q' is struck by a prime in (q, q'] dividing 6n - 1 or 6n + 1; B5: such a prime is the number itself or the number is at least p (q + 1); B6: every column n >= 1 is struck at the machine 6n + 1 | K | `LineSK36Life.blockers`, `blocker_own_or_large`, `struck_eventually` |
| 75 | a column aligned for z with 6n + 1 < (z + 1)^2 stays aligned for every machine below 6n - 1; at the root machine (z^2 <= 6n + 1 < (z + 1)^2) aligned iff 6n - 1, 6n + 1 prime | K | `unblockable`, `root_iff_twin` |
| 75 | the shift by P keeps the aligned set; the aligned set shrinks as rows are added | K | `aligned_add_P`, `rows_mono`, `aligned_mono` |
| 75 | the symmetries of the aligned set of machine q are n -> +-n + jP (translation by t iff P \| t; reflection about c iff c = 0 mod P) | W | section 1.3 (CRT) |
| 75 | the B2 carry never reaches its own root: (q', sqrt(6 P(q'))] holds a prime for every q' >= 7 | W | section 1.2 (Bertrand) |
| 75 | column n is aligned iff the left leg is open at n and at -n (and at P - n); the product carry controls one leg only | W | section 1.3 |
| 76 | the step T(x) = x^3 - 3x: T(X) -+ 2 = (X -+ 2)(X +- 1)^2, T(X) -+ 1 forms (D5); every level T^k(3t) is 0 mod 6 | K | `LineSK37Curve.T_sub_two`, `T_add_two`, `T_sub_one`, `T_add_one`, `six_dvd_T`, `six_dvd_T_three` |
| 76 | a prime p >= 5 dividing X^2 - 1 divides neither T(X) - 1 nor T(X) + 1; along one orbit a row p >= 5 strikes at most one level | K | `step_coprime`, `orbit_coprime` (with `T_modEq`, `orbit_two`, `orbit_neg_two`) |
| 76 | a linear family a m + b is struck by every prime not dividing a: affine constructions decide only the rows of their modulus | K | `linear_live` |
| 76 | row rules D1 (by p mod 24), D2 (by p mod 5) for every row | W | section 2a (reciprocity) |
| 76 | level k: X = T^k(3t) is struck by row p >= 5 iff p = +-1 mod 3^(k+1), with 3^k classes of t per leg; every prime factor of X -+ 1 is = +-1 mod 3^(k+1) | W | section 2a (u + 1/u, cyclic groups of order p -+ 1); re-check k = 3 over rows 5..3000, 0 exceptions |
| 76 | the mean struck classes per row of a family is the number of irreducible factors of its legs (2 when both are irreducible); the share silent on both legs is at most 1 - 1/d, attained iff both legs split completely in one field of degree d | W | section 2b (prior art Chebotarev, Burnside) |
| 76 | on the orbit of t, row p strikes exactly level v_3(r) - 1 when the u-order r of 3t mod p is 3^e or 2 . 3^e (e >= 1), else no level; over all levels 3^a - 1 classes of t | W | section 2d |
| 76 | the Fermat family 2 m^k decides only the rows with (p - 1) \| k, all <= k + 1, below a root above 2^(k/2) | W | section 1d (Bertrand) |
| 76 | the T carry never reaches its root at the level of the family: for k >= 0, t >= 3 a prime factor of T^(k+1)(3) - 1 is a live row below the root of the level-(k+1) column at t | W | section 2d |
| 77 | E1: the turn swaps the legs; T(y^2 - 2) = T(y)^2 - 2; S(S(S(y))) - y = (y - 2)(y + 1)(y^3 + y^2 - 2y - 1)(y^3 - 3y + 1) | K | `LineSK38Cubic.Tc_neg`, `Tc_S`, `S_cycle` |
| 77 | E3: at a struck class x + 2, 3(2 - x) (right) and 2 - x, 3(x + 2) (left) are squares mod p (p != 3); E2: -3(x^2 - 4) is a square | K | `right_squares`, `left_squares`, `right_type`, `left_type` |
| 77 | E4: no row p >= 5 strikes at x = -2..2 mod p | K | `band` |
| 77 | in u: E2 is "u_p lies in the group holding order 9", the first square of E3 is "u_p is a square in its group"; two independent controls | W | section 2 |
| 77 | at a live row the quadratic layer passes (p - 3 - (3/p) - (-3/p))/4 classes per leg | W | section 3 (character sums); re-check over 142 live rows, 0 exceptions |
| 77 | the u-coordinate is global: u_p = eta mod p, eta = (x + sqrt(x^2 - 4))/2; X + 1 = eta^-3 Phi_9(eta), X - 1 = eta^-3 Phi_18(eta); the quadratic layer is abelian (residue classes of p mod 12(9t^2 - 4)), the cube and odd layers are non-abelian | W | section 3 |
| 77 | the unit family x_n = D_n(x): X_n + 1 is composite unless n is a power of 3 (the T-orbit) | W | section 3 (cyclotomic factors) |
| 77 | a column with no row left (every live row up to the root in the band or failing the quadratic layer on both legs) is a twin pair; t <= 60: exactly 1, 2, 5 | W, N | section 4 |
| 78 | G1: T(v + 1/v) = v^3 + v^-3; for x passing E2, u_p is a cube in G iff y^3 - 3y - x has a root mod p, then 3 roots | K, W | `LineSK39CubeLayer.T_unit`; section 2 |
| 78 | G2: in Z/(dn), nk (k prime to 3, 3 \| d) is three times an element iff 3 \| n; a struck u_p is a cube iff 27 \| m | K | `cube_layer` |
| 78 | the discriminant of y^3 - 3y - x is -27(x^2 - 4); a represented row with 4p^2 <= \|D\| is a reduced first coefficient | K | `disc_cubic`, `reduced_first` |
| 78 | G3: the cube layer of a row passing E2 is chi_t(class of p) for a cubic character chi_t of C(-27(9t^2 - 4)); the cube classes are ker chi_t, index 3, containing all classes of order <= 2; chi_t trivial iff x = T(y0) iff eta a cube | W | section 3 (Hasse, ring class fields) |
| 78 | the n-th power layer is abelian over F_n = K(zeta_n)^rho of degree phi(n); binary forms read exactly the layers n = 3 and n = 4; the 9th-power layer is non-abelian over k_t | W | section 4 |
| 78 | rows left after the cube layer: a share 5/9 of L(t) (eta not a cube), 5/24 of the live rows to the root | W | section 5 (Chebotarev) |
| 79 | H1: at a right strike the 2-part of u_p is 1 (a 2^b-th power for every b); at a left strike it is -1 (a 2^b-th power iff 2^(b+1) \| m) | K | `LineSK40FourthLayer.power_layer` |
| 79 | H2: D_4(v + 1/v) = v^4 + v^-4; z^4 - 4z^2 + 2 - x has 4 roots or none (4 \| m), 2 or none (2 exactly dividing m), by u_p a 4th power (a square) | K, W | `D4_unit`, `quartic_split`; section 2 |
| 79 | the 4th-power field M_4 = Q(s, sqrt(2 - x), sqrt(2 + s)) is cyclic over F = Q(sqrt(4 - x^2)), unramified at odd primes, inside the ring class field of conductor 16 | K, W | `norm_two`; section 3 |
| 79 | for live rows passing E2: 4 \| m iff (3/p) = 1 iff p splits in F; the kinds are chi_4 = 1, -1, +-i (h/4, h/4, h/2 classes) | W | section 3 |
| 79 | joint rule: at rows with 4 exactly dividing m passing the squares, the 4th-power layer names one leg and never decides the row; shares 55/288 (some leg) and 5/24 (per leg) | W | section 4 (Chebotarev) |
| 80 | Pocklington row lemma: a^M = 1, a^(M/q) != 1 in F_p, q^e \| M give q^e \| p - 1; d \| M, d not dividing M/q give q^e \| d | K | `LineSK41Crossing.pock_row`, `pock_order` |
| 80 | every prime factor of N above F and N < (F + 1)^2 give N prime; x^3 - 3x - 1 < (x + 1)^4; x^3 - 3x + 1 < ((x - 1)^2 - 1)^2 (x >= 4) | K | `prime_of_large_factors`, `size_left`, `size_right` |
| 80 | J2 for every t: the left number is prime iff a witness a exists for the primes of x + 1 (every striking row = 1 mod (x + 1)^2, above the root); J3 likewise with Lucas sequences for x - 1 | K, W | section 2 (Pocklington; Lehmer, Morrison) |
| 80 | x - 2 = Psi_1^2, x + 2 = Psi_2^2, x + 1 = Psi_3, x - 1 = Psi_6 (cyclotomic values of eta); eta has order 18 or 9 mod every prime factor and cannot serve | W | section 3 |
| 80 | a = 3 serves the 2-part at every odd t ((3/N) = -1); on x + 1 = 4^i: N prime iff 3^((N-1)/2) = -1 mod N; on x - 1 = 2^j (j odd >= 3): N' prime iff ((1 + sqrt-2)/(1 - sqrt-2))^((N'+1)/2) = -1 mod N' | W, N | section 3 (Pepin, Lucas-Lehmer); re-check i <= 11, j <= 23, 0 disagreements |
| 80 | over a twin pair at level k: left_(k+1) prime iff a witness for the single prime R_k; right_(k+1) likewise with L_k; left_(k+1) = 1 mod R_k^2, right_(k+1) = -1 mod L_k^2 | K, W | section 4 |
| 81 | the least f of the 4th-power layer is a function of x mod 2^(v+5), v = max(v_2(x - 2), v_2(x + 2)); exact table: odd x by x mod 8 (4, 2, 4, 1 at 1, 3, 5, 7); x = 0 mod 4: 16; x = 2 mod 4 by side, v and c mod 4 | W, N, K | section 2 (local class field theory; reciprocity certificates per class; `norm_one_two_even`, `norm_one_two_odd`, `norm_one_four` for v >= 7) |
| 81 | B: at 8 \| m, right strike an 8th power, left strike an 8th power iff 16 \| m; C: D_8(z) = x has 8 roots or none | K, W | `power_layer`, `D8_unit`, `D8_comp`; section 3 |
| 81 | the 8th-power layer: cyclic octic over F_8 = Q(sqrt 2, sqrt(-D)) (H8), group C8 ⋊ (Z/8)^* over Q; 8 \| m iff p splits completely in F_8 | W | section 3 |
| 81 | no abelian extension of Q(sqrt 2), F, Q(sqrt(-2D)) or any quadratic field disjoint from M_8 F_8 reads the 8th-power layer; it is read by the ring class group of F_8 over Z[sqrt 2], conductor dividing 32 | K, W | `comm_eight`, `comm_four`; section 4 |
| 81 | 2-part rule at every level: the 2-power layers decide a row iff u_2 != +-1; shares 215/1152 (some leg), 55/288 (per leg) after the 8th power; 5/27 after all 2-power layers | W | section 5 |
| 82 | slack of disjoint row groups is superadditive: disjoint groups with total forced slack > delta exclude every cover of U | K | `LineSK43LocalSlack.slack_superadd`; section 3 |
| 82 | for coprime p, p' with N < p p', a column of [1, N] is fixed by its classes; two rows above z share at most 4 columns; a group of g rows has forced slack <= 4 C(g, 2); groups of size <= g need delta < 2(g - 1) r | K, W | `crt_once`, `pair_cap`, `pair_cap4`; section 3 |
| 82 | (K) at q = 31: the least sets are 6 pairs, the same at the 4 phasings, which are one configuration under x -> x - 1 and x -> 116 - x; (11, 13) by slack alone (forced slack 2 > delta = 1); sigma(11, 13) > delta at all 22 phasings with delta >= 0 | N | section 2 (`work/S/session82.py`) |
| 83 | averaging identity: sum over the p phases of hits(p, v, U) = 2 \|U\|; delta >= (s_big - 1)\|U\| at every phasing; groups of size <= g carry <= 2(g - 1) r | K | `LineSK44OddLayers.avg_hits`, `group_cap`; Part 1 |
| 83 | size of (K_q, g): (s_big - 1) mean\|U\| / (2r) ~ 2(2 ln 2 - 1) ln q; for each fixed g, (K_q, g) with cut floor(sqrt N) fails for all q >= q0(g); the cut-moved variant survives the size argument | W | Part 1, 1.2-1.3 (Mertens, PNT) |
| 83 | A, B: at a strike u is a 3^b-th power iff 3^(b+2) \| m; T(T(w)) = x has 9 roots or none | K, W | `power_layer`, `D9_unit`; 2.2 |
| 83 | 9th-power layer: cyclic of order 9 over the sextic CM field F_9 = Q(zeta_9)^+(sqrt(-3D)) (x != T(y)); no quadratic field reads it; at x = T(3t') it is the cube layer of t' | W | 2.2 |
| 83 | C, C': a struck u is an l^b-th power for every l >= 5; D_5(y) = x has 5 roots or none; 5-layer cyclic over the quartic CM field F_5 (x != D_5(y)); no quadratic field reads any l-layer, l >= 5 | K, W | `power_layer`, `D5_unit`; 2.3 |
| 83 | n \| m iff p splits completely in F_n; the odd towers never name a leg; all towers together leave exactly the striking rows; shares 41/243, 1/6, 2/15, 19/144; l-tower factor (l^2 - l - 1)/(l^2 - 1) | K, W | `l_tower`, `three_shares`; 2.4 |

FALSE AS STATED this session: none. The failure of (K_q, g) for a fixed g at every q >= q0(g), with the cut
floor(sqrt N), is PROVED (ledger row above). q0(2) is OPEN; the owner's formulas place it between 10^12 and 10^15.

## 5. Where line S stands

PROVED in the kernel this session: `LineSK44OddLayers` (6 theorems). The kernel holds 554 theorems in 47 files.

Step 3, T3: the localization (K_q, g) needs a group size g(q) of at least about 0.77 ln q for the cut floor(sqrt N),
and each group must then reach almost all of its cap. Open now:
- the cut-moved form (K_q, g; z'), with z' = q^theta and theta > 0.607, OPEN;
- "g(q) >= c r", suggested by the mean-overlap count, OPEN.

The layers: every n-th power layer is classified.
- It is read by the ring class group of the CM field F_n of degree phi(n), relative to Q(zeta_n)^+.
- Binary forms read only phi(n) <= 2.
- All towers together leave exactly the striking rows.

The construction question in full is the twin column statement, now distributed over the fields F_n of the column.
OPEN. The main line: FW(q), OPEN.

## 6. Next test

On the layers, argument first: the joint distribution of the deciding prime. At a row up to the root with
u_2 = +-1 that passes the squares and the cube, the least l whose tower decides it. Is it bounded in terms of the
column, through the F_n with n | m whose ring class characters are fixed by t?

On step 3, argument first: the cut-moved form (K_q, g; z'). What the averaging gives at s_big(z') < 1, and whether a
bounded g is consistent with the excess of the maxima over the average.

## 7. Prior art

- Mertens' theorems, the prime number theorem, the Hardy-Littlewood constant.
- Bonferroni inequalities.
- Dickson polynomials.
- Kummer theory.
- The holomorph C_n ⋊ (Z/n)^*.
- Ring class fields of CM fields.
- Bauer's theorem and Chebotarev.

