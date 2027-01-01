# Line S as one construction

This document builds line S object by object. Each object is made from the ones before it. Each claim is followed by
the reason the construction makes it so, and by one label:

- [KERNEL `name`, File]: proved in the Lean kernel, theorem `name` in `C:/dev/primes/proofs/File.lean`.
- [WRITTEN]: proved in writing in the session record named, not in the kernel.
- [MEASURED]: checked by computation over the stated range, with the exception count.

The single open statement is in the box in section 13. Section 14 lists the constraints any law on it must respect.

## 1. The base

A base is an integer n >= 1. It is a twin base when 6n - 1 and 6n + 1 are both prime
[KERNEL `twinBase`, LineSK68Succ]. Four numbers are read off the base:
- X = 6n, the base value;
- A = 3n + 1 and B = 3n - 1, so that X^2 - 4 = 4AB;
- R = 6n + 2, the bound above which rows count.

Every prime p >= 5 is 6m - 1 or 6m + 1 for one m. So the twin bases index the pairs of primes that differ by 2 and
sit around a multiple of 6.

## 2. The map T

T(x) = x^3 - 3x [KERNEL `Tc`, LineSK37Curve].
- Why it is the right map: if x = u + 1/u, then T(x) = u^3 + 1/u^3. So T triples the exponent of u.
- In closed form, T^k(x) = V_(3^k)(x), the Lucas value [KERNEL `level_lucas`, LineSK58Order].
- T moves the fixed points 2 and -2 only into themselves: T(x) - 2 = (x - 2)(x + 1)^2 and
  T(x) + 2 = (x + 2)(x - 1)^2 [KERNEL `T_sub_two`, `T_add_two`, LineSK37Curve].

## 3. The levels

The level-k value is Y_k = T^k(X), with Y_0 = X.
- Every level is a multiple of 6: Y_k = 6 m_k [KERNEL `six_tower`, LineSK74Legs]. This is because T(6m) = 6(36m^3 - 3m).
- m_k is the column of the level. The levels grow without bound [KERNEL `tc_grow`, LineSK68Succ].

## 4. The legs

The two legs of level k are Y_k - 1 (the minus leg) and Y_k + 1 (the plus leg).
- No prime divides two different legs of one base's tower [KERNEL `legs_disjoint`, `gear_one_leg`, LineSK74Legs].
  The reason: modulo such a prime, the T-orbit of X would meet two of 1, -1 at different levels. But T(+-1) = -+2, and
  +-2 are fixed, so the orbit meets at most one.
- The legs of the next level are polynomials in a leg of this level [KERNEL `next_leg_L`, `next_leg_R`, LineSK76Carry].

## 5. Rows and the order law

A row of level k is a prime q >= 5 dividing a leg of level k.
- Let u be a root of u^2 - Xu + 1 = 0 modulo q (in the algebraic closure of ZMod q) [KERNEL `root_exists`,
  LineSK58Order]. Then Y_k = u^(3^k) + u^(-3^k) mod q.
- q divides the minus leg iff ord u = 2 * 3^(k+1), and the plus leg iff ord u = 3^(k+1)
  [KERNEL `order_law_N`, `order_law_N'`, LineSK58Order].
- The reason: u^(3^k) + u^(-3^k) = 1 iff u^(3^k) is a primitive sixth root of unity, and = -1 iff a primitive cube
  root.
- Consequences:
  - 3^(k+1) divides q - 1 or q + 1 [KERNEL `gate_depth`, LineSK59Pair];
  - 3^(k+1) <= q + 1 [KERNEL `row_size`, LineSK67Layer].
- Whether q is a row of the base depends only on n mod q [KERNEL `row_class`, LineSK79Forest].

## 6. Signed rows and columns

Every row q has a sign making q* = +-q = 1 mod 6. Write q* = 1 - 6y; y is the column of the row.
- 3^k divides the column [KERNEL `row_column_y`, LineSK75Chain].
- q* and its mirror 2 - q* = 1 + 6y are both 1 mod 2 * 3^(k+1) [KERNEL `mirror_slot_class`, LineSK75Chain].
- The column y holds the pair 6|y| -+ 1. It is a twin base iff both 1 - 6y and 1 + 6y are prime
  [KERNEL `twin_column`, LineSK75Chain].

## 7. Composition of columns

cplus a b = a + b - 6ab, so that (1 - 6a)(1 - 6b) = 1 - 6 cplus a b [KERNEL `cplus_spec`, LineSK55Mirror].
Multiplication of numbers 1 mod 6 is cplus of their columns.
- The signed minus leg 1 - Y is the column m, and the plus leg Y + 1 is the column -m (Y = 6m)
  [KERNEL `leg_cplus`, `leg_cplus'`, LineSK64Meet].
- A row x of a leg with column c has a cofactor column t with cplus x t = c. The cofactor is fixed by the row
  [KERNEL `cofactor_unique`, LineSK77Split]. Two rows of one leg exchange their cofactors through one common column
  [KERNEL `row_exchange`, LineSK77Split].
- A minus row and a plus row of one level satisfy (1 - 6x)(1 - 6t) + (1 - 6x')(1 - 6t') = 2
  [KERNEL `cross_sum`, LineSK77Split]. This is the two legs differing by 2.

## 8. The tree

A step from column x to column z with label k is cplus k z = -x [KERNEL `cwalk`, LineSK56Align]. A walk is a
sequence of steps, and z is reached from x when some walk joins them [KERNEL `creach`, LineSK66One].
- x steps to z iff 1 - 6z divides 1 + 6x [KERNEL `step_iff_dvd`, LineSK66One]. The step targets of a column are the
  divisors of its mirror value.
- The one-step targets of a leg column are exactly the divisors of the leg [KERNEL `leg_step_iff`, `leg_step_iff'`,
  LineSK67Layer]. The rows of a leg are its first layer.
- Every column steps to its mirror -x [KERNEL `mirror_step`, LineSK66One]. The two legs of a level lie in one tree
  [KERNEL `legs_one_tree`, `level_one_tree`, LineSK66One].
- A leg column whose value and mirror are both prime reaches only itself, its mirror and 0
  [KERNEL `top_tree`, LineSK67Layer].

## 9. Mirror slots

The mirror slot of a row column x is 1 + 6x = 2 - q*, the other member of the pair at the column.
- Its divisors are the step targets of x (section 8). So the second layer of the leg tree is the set of divisors of the
  mirror slots of the rows.
- For x != 0, the mirror slot is prime iff the only step targets of x are 0 and -x
  [KERNEL `mirror_prime_steps`, LineSK77Split].
- The slot is the opposite leg shifted by the row: if 1 - Y = q*(1 - 6t) then 2 - q* = (Y + 1) - 6tq*, and the same
  with the legs exchanged [KERNEL `slot_shift`, `slot_shift'`, LineSK82Slot]. The reason: the two signed legs sum
  to 2.
- A divisor d of the opposite leg, coprime to 6q*, divides the slot iff d divides the cofactor column t
  [KERNEL `opposite_slot`, `opposite_slot'`, LineSK82Slot]. MEASURED (S121): 1,264 pairs, 0 exceptions.
- When t = 0 the slot is the opposite leg [KERNEL `slot_prime_leg`, LineSK82Slot]. This is the prime-leg edge
  `leg_succ`.
- At a fixed row q, every residue of the base mod a d coprime to q occurs with q still a row at the same level. The
  tower and the order of u mod d are those of the residue [KERNEL `slot_free`, LineSK82Slot].
  - MEASURED (S121): the 991 slot factors outside t = 0 follow the exact null "n mod d uniform among twin-compatible
    residues" in group, depth, 3-deficit and index (all bins within 2.3 sd).
  - The rows of n among them number 28 against 44.0 (z -2.92), with no mechanism named.

## 10. Pins and the carry

A gear d dividing the mirror slot of a row x with cofactor t pins the level value.
- Y = 12t - 1 mod d on the minus leg and Y = 1 - 12t on the plus leg [KERNEL `hand_pin_L`, `hand_pin_R`,
  LineSK76Carry], from the identity Y - (12t - 1) = -((q* - 2)(1 - 6t)) [KERNEL `hand_value`, LineSK62Hand].
- For d dividing A, B or an earlier leg, d | mirror iff a cofactor congruence holds [KERNEL `mirror_pin_L`,
  `mirror_pin_R`, LineSK75Chain].
- Later levels are pinned at T^j of the pinned value [KERNEL `carry_LL`, `carry_LR`, `carry_RL`, `carry_RR`,
  LineSK76Carry] and [KERNEL `target_leg_L`, `target_leg_R`, LineSK78Private].
- Two rows share a target d iff d | 12(t' - t) (same leg) or d | 12(t + t') - 2 (cross)
  [KERNEL `row_align_same`, `row_align_cross`, LineSK76Carry] and [KERNEL `same_target`, `cross_target`,
  LineSK77Split].
- A target that the tower reaches at a later step j has 3^(k+j+1) | d -+ 1 [KERNEL `target_gate_L`,
  `target_gate_R`, LineSK78Private].

## 11. Residues and the forest of bases

- Rows depend on the base mod the row [KERNEL `row_class`, LineSK79Forest].
- Tower points carry no new rows [KERNEL `tower_point_row`, `private_tower`, LineSK79Forest].
- Transfers replace u by u^a [KERNEL `transfer_level`, `transfer_row`, `six_odd`, LineSK79Forest; `lucV_comp`,
  LineSK60Transfer].
- Modulo a fixed gear d the step relation is total, so every leg has, mod d, a split with a target
  [KERNEL `mod_step_total`, `split_mod_free`, `target_split_mod`, `crt_free`, LineSK80Split].
- The residues of the rows mod d range over all units. MEASURED (S119): every prime d <= 97, with 3 gears short of
  one or two residues, consistent with 373 distinct rows.
- A gear d's row set among the bases is a backward ternary tree of depth s - 1, where 3^s || d^2 - 1. MEASURED
  (S118): 107 gears, 0 exceptions. WRITTEN (S118): K58 order law with the K59 gate.

## 12. Edges and successors

An edge n -> n' is a larger twin base n' one of whose members q = 6n' -+ 1 is a row of n at a level k >= 1
[KERNEL `succEdge`, LineSK68Succ].
- 3^k divides n' [KERNEL `edge_three`, LineSK75Chain].
- An edge is a residue condition on n mod q [KERNEL `edge_of_residue`, LineSK80Split]. It is carried by every m < n'
  with m = n mod 36n'^2 - 1 [KERNEL `edge_class`, LineSK80Split].
- The duality. Let n' = 3^j c. q is a row of X at a level 1..j iff u^(2 * 3^(j+1)) = 1 and u^6 != 1
  [KERNEL `power_duality`, LineSK81Dual]. Also u^6 = 1 iff q | (X^2 - 4)(X^2 - 1) [KERNEL `six_iff`, LineSK81Dual].
- For both members: q is a row at a level 1..j iff X is the trace of a c-th power in the group of order q -+ 1 and
  q does not divide (X^2 - 4)(X^2 - 1) [KERNEL `twin_duality`, LineSK81Dual; `power_image`, `inImage`,
  LineSK70Split].
- For X = 6n with n < n', the edge condition is the c-th power condition alone [KERNEL `edge_power`, LineSK81Dual].
  MEASURED (S120): 48 twin members q < 3000, all 60,984 residues, 0 exceptions.
- At each member, exactly 3^(j+1) - 3 residues mod q are edge residues, whatever c is. [WRITTEN, S120 section 3]:
  - the c-th powers form the subgroup of order 2 * 3^(j+1);
  - its 6 elements with u^6 = 1 have the 4 traces +-1, +-2;
  - the other 2 * 3^(j+1) - 6 elements pair as {u, 1/u} with distinct traces (`trace_eq`, LineSK70Split).
  The same count is MEASURED in every row of the S120 sweep.
- If every twin base had an edge, the twin bases would be unbounded [KERNEL `succ_unbounded`, LineSK68Succ].
- A prime pair of legs is itself an edge [KERNEL `leg_succ`, LineSK68Succ].
- MEASURED (S119): every twin base n <= 300 has an edge (55 of 55).

## 13. The open statement

+----------------------------------------------------------------------------------------------------------------+
| OPEN (S172). deepLine: for every j >= 0 there is a column y such that                                           |
|   1 - 6y and 1 + 6y are both prime, and 3^j divides y.                                                          |
| (`deepLine`, [KERNEL `deepLine`, LineSK113DeepLine; `sinkCol`, LineSK96Sink]: twin columns in the class 0 mod   |
| 3^j at every level j. No base, no tree, no window. deepLine => twinUnb [KERNEL `line_twin`].)                    |
+----------------------------------------------------------------------------------------------------------------+

Beside the box, the reach question: reachHalf n, at unboundedly many k, if a twin column of level >= k exists then one
lies in the tree of m_k [KERNEL `reachHalf`]. deepFree n iff deepLine and reachHalf n [KERNEL `deep_iff`]; given
deepFree at one base, deepFree at any base is reachHalf there [KERNEL `deep_transfer`]. reachHalf has no twin content
(C42).

What the box asks that twinUnb does not: the class 0 mod 3^j at every j. twinUnb asks a twin column above every size;
deepLine asks one with 3^j | y for every j, so the levels v_3(y) of the twin columns are unbounded (3-adically, the twin
columns accumulate at the origin 0, from both sides by the mirror y -> -y). deepLine => twinUnb, since 3^j | y and y != 0
give |y| >= 3^j [KERNEL `deep_size`, `nat_lt_three_pow`, `line_twin`]; the converse is not on the record. Kernel names
the box uses: `deepLine`, `sinkCol`, `line_twin`, `deep_size`, `nat_lt_three_pow`; producer on the record: bandOpen at
unboundedly many v [KERNEL `band_line`, `band_open_iff`]. Goal test (S172): twin columns of level >= j up to 10^7 are
280557, 93304, 30942, 10367, 3417, 1139, 370 at j = 0..6, count / estimate 0.96 to 1.00, share 3^-j within 4%
[COMPUTED count, HEURISTIC estimate]; deepLine is the generic expectation at every level.

The ray (S172, C44). deepLine at level j is the line's twin statement on the ray y = 3^j w: each gear p >= 5 strikes it
at the mirror pair w = +-(6 * 3^j)^-1 mod p, the line's two-tooth machine with separation 3^-(j+1) in place of 3^-1,
depending on j only through 9^j mod p [WRITTEN]. Below the square of a gear range q, a ray column struck by no gear 5..q
is a twin column [KERNEL `twin_iff_gears`, LineSK93Gears]; there the parity, the sign margin, the teeth and the tree drop
out (S172 section 6). Next statement: RFW, at unboundedly many j some q with the longest struck run of the ray machine
J_j(q) below the ray window W_j(q) [OPEN; RFW => deepLine WRITTEN; goal test passed at q ~ 3^j ln^2 q, HEURISTIC; test
T172 pre-registered, `session172.md` 5.4]. Record (S173): RFW stays pre-registered and OPEN, and T172 is not run. RFW
asks for a worst-case run bound below the order of the known bound (q^2), and RFW(0) at every q is FW, which gives the
twin statement (line F, `LadderMaxGap.lean`). That is the known run-bound route, and it is not aimed at.

The origin (S173, C45). On the u-line u = 6y every gear strikes u = +-1 mod p at every level. Level j is the sublattice
6 * 3^j Z through the open origin. At a range q the level-j ray is the level-0 ray dilated by 3^-j, periodic in j with
period L_q = lcm ord_p(9) [WRITTEN from K95 `strike_class`]. Gear p's offset is (1 + m p)/N_j with m = -p^-1 mod N_j
[WRITTEN]. The seven statements built on the origin are deepLine restated (FOLD, ORUN), fail their goal tests (LIFT,
HOME, COL), or are excluded by standing rules (ORB, the run-bound route; ORL, a required range). None is selected. The
shadow they share is the carry, S75's stop: the gears between a construction's controlled set and the square root of
the member. On the runs from the origin it is seen as single two-prime teeth.

The cap (S174, C46). For M >= 361 and 0 < K < M^2 some gear p with p^2 <= M does not divide K [KERNEL `cap`,
LineSK114Cap]. If every prime 5 <= p <= n divides K > 0 and n >= 19, then K >= (n + 1)^4 [KERNEL `cap_four`]. So the
lift, the images of home and their composition certify no column with a member >= 361 [KERNEL `cap_lift`, `cap_le`,
`cap_union`]. A statement through the origin controls the carry by a residue-avoiding run (the window, the run-bound
route), by a class-controlled member, or by primality (restated). The goal tests of 48-i and 48-ii all fail.

The class door (S175, C47). If every prime divisor of both members is +-1 mod Q (Q >= 5), then Q | u (written; at the
level moduli K94 `aligned_three`). Class control therefore certifies by size only the window at its modulus, from
windowFree (Q = N_j) to primality (Q = u). After C46 and C47 the gears no way controls without restating deepLine are
the level's own class gears p = N_j a + e above F_j, striking at +-a mod p (C39): the self-strike field of the level.

The old box (S122), kept with its relation to deepLine:

+----------------------------------------------------------------------------------------------------------------+
| OPEN (S122). For every base n >= 1 and every bound K there are a level k >= K and a column y such that           |
|   1 - 6y and 1 + 6y are both prime, and                                                                         |
|   1 - 6y divides a leg Y_k - 1 or Y_k + 1 of the tower of n.                                                     |
| (`levelFree n`, [KERNEL `levelFree`, LineSK83Free]: the base fixed, the level free. One base suffices for the    |
| twin statement.)                                                                                                 |
+----------------------------------------------------------------------------------------------------------------+

The chain below it, each rung with its K113 relation:
- levelFree n => keepFree n [WRITTEN, S141] => deepFree n [WRITTEN, S144]; levelFree n => deepFree n [KERNEL
  `level_deep`].
- deepFree n <=> deepLine and reachHalf n [KERNEL `deep_iff`]; so deepFree n => deepLine [KERNEL `deep_line`], and each
  rung from levelFree n to deepFree n has deepLine as its twin content.
- deepFree n => highSink n [KERNEL `deep_high`] => twinUnb [KERNEL `high_twin`]; deepLine => twinUnb [KERNEL
  `line_twin`]. highSink n and deepLine have no relation in the kernel beyond both giving twinUnb.
The forms of the statement and how they relate (S122):
- F1, `mirrorPrime n` for every n >= 1, is the box at every base [KERNEL `mirror_iff_level`, LineSK83Free]. It gives
  unbounded twin bases with no seed [KERNEL `mirror_unbounded`, LineSK83Free].
- Orbit form: the box at n holds iff every point m_j of the orbit of n (T^j(6n) = 6 m_j) has a prime-slot row at
  some level >= 1, with no "above" clause [KERNEL `level_orbit`, LineSK83Free]. A row of level k has |y| >= 3^k
  [KERNEL `col_size`, LineSK83Free], so at high levels every row lies above the base.
- F3, the base free (for every N some base, level and prime-slot row with column above N), is the statement that
  twin bases n' with 3 | n' are unbounded [KERNEL `base_three`, `three_base`, LineSK83Free]. Every prime
  q = 6n' -+ 1 with 3 | n' is a level-1 row of bases above every bound [KERNEL `row_exists`, LineSK83Free], so in F3
  the tower contributes 3 | n' and nothing else.
- The box at one base gives F3 [KERNEL `level_base`, LineSK83Free], hence unbounded twin bases
  [KERNEL `level_unbounded`, LineSK83Free].
- The previous box, mirrorPrime n at every twin base n, is an instance of F1. Only `succ_unbounded` used the twin-base
  hypothesis on the base, to start the chain. Its readings, kept below, hold for every integer n.

Readings proved equivalent to mirrorPrime n (the previous box, for any integer n):
1. rowTwinAbove n (a row above R that is a twin member) iff there is an edge n -> n' [KERNEL `chain_ab`,
   LineSK75Chain].
2. There is an edge iff mirrorPrime n [KERNEL `chain_bd`, LineSK75Chain].
3. treeTwin n (the tree of some level holds a twin column above n, one step from a leg column) iff mirrorPrime n
   [KERNEL `chain_cd`, LineSK75Chain].
4. Step-set reading: some row column x of a level >= 1, above n, whose own value is prime and whose step targets are
   only 0 and -x [KERNEL `mirror_prime_steps`, LineSK77Split, with the box]. The assembly of the two is [WRITTEN, S116].
5. Power reading: there is a twin base n' > n, n' = 3^j c with j >= 1 and 3 not dividing c, and a member
   q = 6n' -+ 1, such that 6n is the trace of a c-th power in the group of order q -+ 1.
   - Ingredients: [KERNEL `edge_power`, LineSK81Dual] for levels 1..j; [KERNEL `edge_three`, LineSK75Chain], so
     every edge level k has 3^k | n', hence k <= j; and reading 1.
   - The assembly is [WRITTEN, S120 section 4].

Strength: the box at one base implies that twin bases with 3 | n' are unbounded, with no seed
[KERNEL `level_unbounded`, LineSK83Free]. The previous box with a seed twin base implies that twin bases are unbounded
[KERNEL `succ_unbounded`, LineSK68Succ].

The chain of one-base statements (S143, S144): levelFree n => keepFree n => deepFree n => highSink n => twinUnb.
- deepFree n: for every K some k >= K with deepSink n k, the full reach tree of the leg column m_k (every column
  y with creach m_k y, T^k(6n) = 6 m_k) holds a twin column y with 3^k | y [KERNEL `deepFree`, `deepSink`,
  LineSK105Deep]. It asks for no window, no prime walk and no kept step.
- deepFree n => highSink n [KERNEL `deep_high`, LineSK105Deep]: y != 0 and 3^k | y give |y| >= 3^k
  [KERNEL `deep_size`, LineSK105Deep]. levelFree n => deepFree n [KERNEL `level_deep`, LineSK105Deep].
- keepFree n => deepFree n [WRITTEN, S144]: a kept walk is a creach walk and a kept end has level >= k.
- The reverses at one level are FALSE AS STATED: deepSink without keepSink at (34, 1); a twin column of size
  >= 3^k in R_k(n) without one of level >= k at (1, 2) (S143 trees). Between the unbounded statements, OPEN.
- The covering bound (S145): B_k(n) is the least size of a column R_k(n) misses. deepSink n k holds when a twin
  column of level >= k lies below B_k(n) [KERNEL `cover_deep`, `cover_free`, LineSK106Cover]. The run below B is
  filled through the teeth of each column [KERNEL `cover_tooth`] and B is missed with all its proper factors in the
  tree [KERNEL `miss_factor`]. The covering route leaves t_k < B_k(n) at unboundedly many k (t_k the least twin
  column of level >= k); "t_k exists for every k" alone implies twinUnb.
- The split of deepFree (S171). deepFree n holds iff (a) for every j a twin column y with 3^j | y, and (b') at
  unboundedly many k the tree of m_k holds a twin column of level >= k whenever one exists [KERNEL `deep_iff`,
  LineSK113DeepLine]. (a) alone gives twinUnb [KERNEL `line_twin`]. (a) does not depend on the base, so deepFree at
  one base makes deepFree at any base its reach half alone [KERNEL `deep_transfer`]. bandOpen at unboundedly many v
  gives (a) [KERNEL `band_line`], and then deepFree n iff reachHalf n at every base [KERNEL `band_deep`]. So the twin
  content of every rung from levelFree n to deepFree n is (a); the tree adds only the reach half.
- The side tree of a leg member L is the mirror walk of numbers: the closure of L's proper divisors under divisors
  and the partner map psi(d) = d +- 2 across 6 col(d); one web per maximal divisor L/q [PROVED, S171, PW, WU]. Its
  bound is carried by the fresh partners L/q +- 2, not by the leg's primes (SL2 FALSE AS STATED at every side with
  Omega >= 3) and not by the split of L (SL1 FALSE AS STATED, (23, 2) side + first). Measured: B ln B / |R| in 0.355 to
  0.483 at 17 trees; the web bound of a number d is about d^0.14 [MEASURED, S171]. (b) is OPEN; B_3 > t_3 at
  n = 1, 2, 7 and B_4(1) >= 89319 > t_4 = 1620 [COMPUTED]. The residue route to (b) fails its goal test: the walk's
  layers <= 4, where divisibility depends only on residues, reach 28, 58, 21, 10, 27 at five trees, below t_k at all five
  [COMPUTED, manager, S172 record].
- The detour (S146): deepSink n k holds iff the deep tree D_k(n) holds a twin column of level >= k, or a column of
  R_k(n) of level < k has a member with a divisor of class 0 in G_k = Z/3^k whose partner chain at level >= k reaches
  a twin column [WRITTEN, S146]. The return is forced at >= 3^k prime factors (Davenport) [WRITTEN]; the twin landing
  is not produced by it.
- The landing read by the window certificate (S147).
  - A member q = +-1 mod 3^(v+1) is carried on a level-v leg by exactly 3^v base classes mod q on each side, the
    elements of order 2 * 3^(v+1) or 3^(v+1) in u, where 6r = u + 1/u [WRITTEN, S147, law BS].
  - At every landing read, neither the tree's own base nor a column of the walk carries a member [MEASURED].
  - The second member is under a leg iff it is prime; the two base sets are joined only through the shared centre 6y.
  - A nearest deep twin need not lie in its own window: OWL FALSE AS STATED at k = 1, n = 232, 354, 2209, 2628.
    R_1(232) holds no own-window deep twin at all.
- The cube band (S148).
  - A divisor of a level-k leg below F_k^3 is prime or a product of two leg primes [KERNEL `regime_two`, LineSK107Band].
  - In the band, an all-deep member is composite iff w = y / 3^v lies on a tooth: p+ at abN + e(a + b), p- at
    abN + (b - a) [KERNEL `toothP_comp`, `toothP_of_deep`, `toothM_comp`, `toothM_of_deep`, LineSK110Tooth; S148, TT].
    The all-deep form of `regime_two`: an all-deep number below F_v^3 is a prime or a product of two primes +-1 mod N_v
    [KERNEL `deep_two`, LineSK110Tooth].
  - A walk step is a level-0 certificate (d divides 6x -+ 1). The landing needs a level-v base for each member, and the
    walk supplies one only by residue coincidence [MEASURED, S148].
- The double tooth (S149).
  - A level-v tower point on y's double tooth exists iff 1 + 6y divides a level-v right leg and 1 - 6y a level-v
    left leg, at any two bases [KERNEL `tooth_glue_iff`, LineSK108Glue]; with T odd, iff both members are
    all-deep at v [WRITTEN, S149]. The alignment of a left leg with a right leg at y is the two depths, glued.
  - Alignments are forced at every deep column of every level, including columns with a composite member (60, 105,
    282 = T(12)/6) [MEASURED, S149]. The aligned pair is twin iff certified: in the window, or in the band off the
    teeth [KERNEL `band_cert`, `band_conv`, LineSK110Tooth].
  - The least double-tooth base is a function of y alone; no offset from a walk object is common to two landings
    (DTO FALSE AS STATED, S149).
- The norm form of the tower's field (S150).
  - At level 1, T(X) + 1 = N(X - theta) and T(X) - 1 = N(X + theta) in K_1 = Q(theta), theta^3 = 3 theta - 1; a member
    is all-deep at 1 iff it is a norm, up to inert cubes [PROVED, S150, NF; splitting and class number 1 are prior art].
  - The aligned cone A_1: N(X - theta) - N(X + theta) = 2 - 2 Q(X), Q = -6ab + 3ac - 3b^2 + 3c^2. Each line X = m D(s, t)
    is a twisted tower 6y = A m^3 + B m whose two members are norms for every m [PROVED, S150, AC]. The integer tower
    is the line D = 1.
  - Not every level-1 twin is on A_1: EM FALSE AS STATED at 192, 798, 1668, 1860, 688902, 1871130 and four wide
    landings [S150].
- The window cone law (S151).
  - EW (<=): a point of A_v with both norms in (1, F_v^2), prime to 3 (and 5 at v = 1), is a twin column of level >= v
    [KERNEL `deep_window_twin`, LineSK109Window; splitting of primes in K_v is prior art].
  - EW (=>): every twin column of level >= v below F_v^2 is a point of A_v [MEASURED, v = 1 and 2, 0 exceptions, S151].
  - The twisted tower: S(x) = 3x^3 - 3x; S^v(m) -+ 1 = N(m theta W_v -+ theta) for every v, m; both members all-deep at
    level v [PROVED, S151, S3T, written]. A_v holds the two lines T^v and S^v through 0.
- Lines inside A_v (S152).
  - A line Z_0 + mV lies in A_v iff r = (1 - Z_0)/V and s = r - 2/V have equal characteristic polynomials except the
    constant term [PROVED, S152, LCR, written].
  - Level 1: every line of A_1 passes through 0 and every point has one; the window is covered by T, S and the 7-line
    3m(m^2 - 7) [PROVED, S152, LA1]. Level 2: no line through any level-2 window point in the searched boxes
    [LR FALSE AS STATED at v = 2, S152]; none of the 2698 window points is on a line through 0 [L20, MEASURED].
  - The level map: for X in O_1, N_2(X -+ theta_2) = N_1(T(X) -+ theta_1) [PROVED, S152, LMAP]; it carries the towers,
    not the window.
- Conics inside A_v (S153).
  - Z_0 + mV + m^2 U lies in A_v iff the roots of m^2 + (V/U) m + q_+- (q_+ = (1 + Z_0)/U, q_- = q_+ - 2/U) have equal
    characteristic polynomials except the constant [PROVED, S153, CQR]; the axis has Tr(1/U) = 0 [PROVED, S153, CAX].
  - Level 1 in closed form: A_1 is the cone z_0^2 = N(z_1 + z_2 omega), its points d (N(beta), eps beta^2) [PROVED,
    S153, CE1]; on a ruling c(d) = A d^3 - 3 N(beta) d with A = (a + b)^2 or 3(a - b)^2, beta^3 = a + b omega [PROVED,
    S153, CR1]; the conics are d phi(beta_0 + m beta_1) [PROVED, S153, CP1]; the parabolas through 30 carry 18.
  - Level 2: no conic through any searched window point in the boxes [CW2 FALSE AS STATED, S153]; the parabola along a
    tower axis is certified absent at a window point of every column [CPR FALSE AS STATED at v = 2, S153].
- The relative norm (S154).
  - Z = z + gamma, z in K_(v-1), gamma of relative trace 0 written gamma = g xi + conj (g in Q(zeta_(3^v))): N_(v/v-1)(1 +-
    Z) = sigma +- delta, sigma = 1 + 3(z^2 - N(g)), delta = z^3 + 3z - 3N(g)z + Tr(eta g^3) [PROVED, S154, RN].
  - Where sigma is a unit of norm 1, Z is in A_v iff delta/sigma is in A_(v-1), same members; at v = 1 this is CE1
    [PROVED, S154, RCN / UCN]; on sigma = 1, delta = 3d - A d^3 from z = d N(beta), g = d eps beta^2 [PROVED, S154, RCR1].
  - The slice alpha = 0 has sigma a prime norm, never a unit, in the box [SNF FALSE AS STATED, S154]; 68 window points
    off the slice are unit points and lift the A_1 points of 18, 45, 135 and 1297 [MEASURED, S154]; the column-18 point
    is 3u - lambda u^3, u = theta_1 - 1, lambda = 2 - theta_1 [LIFT18, S154].
- The lift set at beta = 1 (S155).
  - F(d) = 3d - lambda d^3 is the cube map x -> x^3 read through mu d = x - x^-1, mu^2 = -lambda [PROVED, S155, LDK];
    F_2(m(1 + theta)) = F_1(m)(1 + theta), so A_2 carries the curve with members S(S(m)) -+ 1 [PROVED, S155, LTW].
  - Off that tower the S-type lift set is the sine ratios (trivial pair) and +-(theta_1 - 1) (column 18) [MEASURED,
    [-8, 8]^3, S155, LCU_S]; no line or conic through theta_1 - 1 [MEASURED, S155, LCUR]; the T-type set has a
    non-unit point [LCU FALSE AS STATED for L_T, S155].
- The tower at every level and the lift to level 3 (S156).
  - s^(v+1) = s^(v)(1 + theta_v), s^(v) = (1 + theta_1) ... (1 + theta_(v-1)), from mu_v/mu_(v+1) = 1 + theta_v; the line
    Q s^(v+1) lies in A_v for every v, members S^(v)(k) -+ 1, every twin on it of level >= v [PROVED, S156, LTW].
  - The lift equation: (sigma, z) lifts w iff the relative discriminant is a square in O_(v-1) and a Kummer cube
    condition holds in Q(zeta_(3^v)) [PROVED, S156, LEQ]; no lift of the 254 A_2 rows of 135, 270, 378, 432 in the boxes
    [LUP_3 OPEN, S156]; LXP [FALSE AS STATED at v = 3, S156].
- Window points of A_3 (S157).
  - 809, 811 and 1619, 1621 are window points of A_3 (EW => at v = 3 for 135 and 270) [PROVED by instance, S157, EW3];
    none for 2267, 2269 and 2591, 2593 with T2 <= 300 [OPEN, S157].
  - The relative norm maps A_v onto H_(v-1): N(sigma - delta) + N(sigma + delta) = 2, sigma = 1 mod 3 [PROVED, S157, LHN];
    the found points have sigma a non-unit, so they are not UCN lifts [UCN-3 FALSE AS STATED, S157].
- Short forms across levels (S158).
  - Window points that are sums of at most six signed cosines exist at v = 1, 2, 3 (at v = 3 for 7 of the 14 window twins
    of level >= 3, among them 378 and 432) and at v = 4 on none of the 26 [LSF6 FALSE AS STATED at v = 4, S158]; the
    four-term and product forms are empty at v = 4. EW => at v = 3 for 135, 270, 378, 432, 837, 1188, 1755 [PROVED by
    instance, S157-S158].
- Unit steering (S159). P above 9719 in K_4 is principal (three six-term generators of norm +-9719) [PROVED by instance,
  S159]; steering eps pi by distance in the log-unit lattice refinds level-3 window points but finds none at v = 4 for 1620
  [LST FALSE AS STATED for the family, S159].
- Descent on the cancellation sum (S160). EW => at v = 3 holds for all 14 window twins of level >= 3 (each a window point
  of A_3 by an exact instance; with EW <= the window points of A_3 are exactly these pairs) [PROVED by instances,
  S157-S160]. At v = 4 the descent for 1620 has a floor f = 23.65 above log 9721 [LDS4 FALSE AS STATED for the bounds, S160].
- The converging statement and windowFree (record of S161, checked against the kernel text).
  - What windowFree (K87) says: for every J there are j >= J, j >= 1 and a column y != 0 with 3^j | y, both members
    |1 -+ 6y| below (6 * 3^j - 1)^2 = F_j^2, and no prime 5 <= p < F_j dividing a member (`colOpen`). Such a column is a
    window twin of level >= j: by K89 `window_deep` it is a deep twin of level j below F_j^2, and below F_j^2 a member
    with no prime factor below F_j is prime.
  - The converging statement says A_v has a window point at unboundedly many v.
    - It implies windowFree. EW <= holds at every v: a window point of A_v with members prime to 3 is a window twin of
      level >= v, by K109 `deep_window_twin` with the splitting of primes in K_v as prior art.
    - windowFree implies the converging statement exactly when EW => holds at those levels.
  - At a level where EW holds in both directions (v = 1, 2, MEASURED in the S151 box with 0 exceptions; v = 3, all 14 by
    exact instance, S160), "A_v has a window point" and "a window twin of level >= v exists below F_v^2" are one
    statement. So the converging statement is windowFree once EW => holds at every level. EW => for every v is OPEN.
  - Status after the goal test of S166: the converging statement is OPEN, with the goal test against it as a generic
    expectation from v = 5 on. Vol(W_v)/covol(O_v) <= e^-103.5 at v = 5 and tends to 0 [WCV, PROVED inequality, S166],
    so a twin window point of A_v at v >= 5 needs a named structure of O_v. EW => for every v is OPEN under the same
    test (61 window twins at v = 5, each of generic expectation 2 * 10^-53). windowFree is untouched.
- The image across levels (S161). The relative norm sends the prime pair of a window point of A_v to the pair below it;
  the class d = t_Q / t_P of the image is the class of the point mod 3^v [PROVED, S161, LCD, written; 1377 of 1377]. The
  image is a lower point times a unit pair exactly when its class carries a point of A_(v-1) [LPP FALSE AS STATED for the
  points on file, S161: images in all three classes at 107 and 269, A_1 points on file in one; 378 at step 3 -> 2].
  3 | N(delta) iff both members are prime to 3 [PROVED, S161].
- The window base orbit (S162). For a window point Z, the base X = r1 mod m1, X = -r2 mod m2 (r1, r2 the roots at which
  1 - Z, 1 + Z vanish) lies on y's double tooth; the class of S161 is one Galois orbit of 3^v of the 9^v double-tooth
  residues [PROVED, S162, LINK]. The two legs factor through Z with one shared mu: X/theta = Z + (1 - Z^2) mu,
  T^v(X) + 1 = N(1 - Z) N(1 - (1 + Z) mu), T^v(X) - 1 = -N(1 + Z) N(1 + (1 - Z) mu); the right cofactor is the mirror of
  the left [PROVED, S162, LDF; 2008 of 2008]. The tower step n -> 36n^3 - 3n carries the orbit to the image class
  [PROVED, S162, TSB]. The double tooth (S147-S149) and the prime pair (S150-S161) are one object.
- The fibre over an image (S163). Every Z in O_v is z + gbar zeta + g zeta^-1 with z in O_(v-1), g in Z[zeta_(3^v)]
  [PROVED, S163, KCI]. A_v reads N_(v-1)(sigma)(1 + e_2(delta/sigma)) = 1 in the image coordinates [PROVED, S163, A2E].
  Over one image (sigma, delta) the points of A_v are the integral points of a genus-1 curve C_(sigma,delta), the twist
  of the Galois closure of phi(Y) = (Y^3 + (sigma - 1)Y - delta)/(3(Y^2 - 1)), an unramified cubic cover of
  E: 3m^2 = F(z) [PROVED, S163, FG1, every level; F squarefree on 412 of 412 reading images]. At level 1 the same fibres
  are genus 1 and the closed form is the rationality of the cone kappa = 0; at level 2 no producer form from free
  parameters was found (T1-T4 blocked on the reading rows); OPEN: a rational multisection of A_v -> V_v.
- The chords of a fibre (S164). The third point of any parabola chord (e = +-2) through two points of A_v over one
  image lifts to K_v with the same relative norms, and to O_v when z_3 is integral [PROVED, S164, CHL / CHL+, Weil
  reciprocity; 1268 + 504 of 1772 certified; 28 integral, 16 new points of A_2]. Chords keep the pair. At level 1 the
  cone's lines are the fibres of w = u/z^3 (norm 1, degree 3) on every C_delta [PROVED, S164, RUL, CEF]; at level 2 the
  norm-one function u^2/n^3 has degree 6 and is a square only at kappa = 0 [PROVED, S164, PN6]. OPEN: a curve family in
  A_v carrying the pencil of u^2/n^3 across the images.
- The planes of w (S165). Two points have the same w = u/ubar iff g_1 = t g_2 omega^j, t in K_(v-1): the level set
  is the plane P_beta = {z + t Y_beta}, where a = Phi(1 - z, t), b = Phi(1 + z, -t), Phi(X, T) = X^3 - 3B X T^2 - Q T^3,
  kappa = z^2 - B t^2, and the plane maps to the images with degree 6 [PROVED, S165, PLN]. A K_(v-1)-root of
  n_0^3 q^2 - q_0^2 n^3 is a point on the plane over the same image, integral with the root [PROVED, S165, PRL]. Through
  every point on file the plane holds no second K_1-point of its image [MEASURED, S165, 39-i(i), 766 points, 0
  exceptions; at level 1 the section is the ruling and its mirror]. On the unit plane each hyperbola xy = kappa != 0
  carries at most one twin point up to the mirror [MEASURED, S165, UHY, file and [-5, 5]^6]. Two pairs in one class
  need no cone line [TPB FALSE AS STATED, S165, N_1(B) = 127]. OPEN: a curve in P_beta off the cone on which A_2 holds
  identically. The horizontal lines (g fixed) are not producers: 12 lines on the reading rows, D nonzero at four values
  each [MEASURED, the manager's check of S165, idea 40-i].
- The goal test (S166). disc O_v = 3^((3^v(2v + 1) - 1)/2) [PROVED, S166, DSC; conductor-discriminant]. The window
  region W_v = {|N(1 - x)|, |N(1 + x)| <= F_v^2} in R^(3^v) has Vol(W_v) <= F_v^(4s) m(s, s)^(3^v) with
  m(s, t) = Integral |1 - x|^-s |1 + x|^-t dx (beta functions), so Vol(W_v)/covol(O_v) <= e^-103.5 at v = 5 and tends
  to 0; the per-embedding sizes (m_min = 12.30 against 3^((2v+1)/4)) cross at v* = 4.07 [PROVED inequality, S166, WCV].
  Level 1: 19 window points of A_1 up to Galois and mirror, 10 of them twin points [MEASURED at N(beta) <= 10^4 and
  10^6; completeness OPEN]. The generic estimate (lattice step HEURISTIC, gate passed at level 1) is about one window
  point in all at v = 4 and 2 * 10^-53 per window twin at v = 5. Only cyclotomic points (members +-1, +-3) are known in
  the window at every level. Next: bandOpen (an aligned band column off every deep tooth, K107 with TT) and DT2.
- The band step (S167). An aligned column y = 3^v w below F_v^3 is a twin column iff w is on no tooth [KERNEL
  `band_cert`, `band_conv`, LineSK110Tooth]. bandOpen v (an aligned column of level v in (F_v^2, F_v^3) off the teeth)
  is exactly a twin column of level >= v with both members in the band [KERNEL `band_open_iff`], and bandOpen at
  unboundedly many v gives twinUnb [KERNEL `band_twin_unb`]; bandOpen itself is OPEN, MEASURED at v = 1..5 (32, 180,
  1029, 5934, 38967 columns, the manager's table). Every tooth lies within o + 1 of its origin o N, o = ab, and an
  aligned column outside every strip is a twin column [KERNEL `tooth_strip`, `zone_twin`, TZF]. In base N a band member
  reads N^2 o + N f +- 1 and the tooth is f^2 -+ 4o a square (prior art: Brillhart-Lehmer-Selfridge 1975, Theorem 5).
  DT2 (no aligned band column on two teeth) is FALSE AS STATED at v = 1, 2, 3 (y = 660, 14697, 17640, 629370); the two
  origins of a double strike are equal or adjacent, and equal origins are integer right triangles with hypotenuse the
  offset and area the origin, two positions per triangle at every level, oN + h and its mirror oN - h (3-4-5:
  w = 6N +- 5; 5-12-13: w = 30N +- 13) [PROVED, S167, DSO, written; mirror added in S168 on the manager's check]. Next: ZAL, every zone segment between the strips of origins o and o + 1, o <= N/8,
  holds an aligned column of level v (v >= 3) [OPEN; goal test passed, S167; held at v = 3, 4, 5 on the manager's
  check, 0 empty segments].
- The producer against the band (S168).
  - Both towers leave the band from level 3 on.
    - T^j(X) + 1 < F_j^3 (X in 3Z, X >= 3) iff (j = 1, X <= 15) or (j = 2, X = 3) [KERNEL `band_tower`,
      LineSK111TowerBand].
    - S^j(m) + 1 < F_j^3 (m >= 2) iff (j = 1, m <= 11) or (j = 2, m = 2) [KERNEL `band_twist`].
    - From the third step both are at least (6 * 3^j)^3.
  - T^d(X) = lambda^(3^d) + lambda^(-3^d) and S^d(m) = (mu^(3^d) + mu^(-3^d))/sqrt3, so rho_d -> infinity
    [PROVED, S168, CHB, written].
  - Own level [PROVED, S168, OWN, written]:
    - The column T^d(X)/6 has own level v_3(X) + d - 1.
    - At d = 1 the columns T(3^L u), u in {1, 2, 4, 5}, lie below F_L^3 at every L, with depth at level 1 only.
    - Each level-1 ruling gives a bounded number of own-level band columns per level.
  - No construction on the record supplies depth at a growing level with bounded rho [S168, outcome B]:
    - the A_1 constructions have depth at level 1;
    - LMAP gives no point beyond the integer tower; its size law is MISSING;
    - lifts, chords, planes, short forms and the glue take the pair.
  - WCV holds with F_v^3 as written (e^-93.4 at v = 5).
  - Next: OLE, an own-level band column of A_1 all-deep at its own level L is a point of A_L [OPEN; the test of S168
    8.5 not run, and as written it cannot return FALSE AS STATED (S169)].
- The coupling of the two members (S169).
  - One base carries both members of every all-deep column: T^L(6n) - 1 = (6y - 1)(1 + (6y + 1) j) and
    T^L(6n) + 1 = (6y + 1)(1 + (6y - 1) j) with one j [PROVED, S169, DTA, from `aligned_iff_deep` (K94),
    `tooth_glue_iff` (K108), `iter_modEq`].
  - For v_3(y) = L, both members all-deep at L below F_L^3 iff each is prime or a two-prime tooth -+1 mod N_L
    [PROVED, S169, OLD, from `prime_deep`, `deep_two` (K110)].
  - The right-deep set is the reflection w -> -w of the left-deep set; the aligned set is L_v cap (-L_v) [PROVED,
    S169, MIR, from `deep_natAbs`].
  - A polynomial whose value prime divisors are all deep at v has every irreducible factor of degree divisible by 3^v
    [WRITTEN, S169, DGB; prior art: Bauer]. The towers are the least case.
  - At one fixed base the expected number of double-tooth levels converges, about 0.59/k^2 [S169, FBD; 15, 3, 1, 0, 0
    hits over n <= 200 at k = 1..5].
  - The A_1 cone: 13, 43, 113, 292, 720 columns below 10^3..10^7; 17, 27, 31, 39, 36 at the own level, L = 1..5;
    8, 5, 5, 1 all-deep at the own level, L = 2..5 [MEASURED, manager and S169].
  - The cyclotomic units map onto F_m* at the eleven prime members of the six open OLE columns [COMPUTED, S169;
    eleven, not ten, by the S170 record].
  - OLE2, OLE at 2970 and 128520 by the complete solution of the two-unit equation u pi + u' rho = 2 in
    Q(zeta_27)^+ [OPEN; test pre-registered, S169 section 7.5, not run].
- What tells a prime member from a two-prime tooth member (S170).
  - A gear a N + e (e = +-1) strikes the member N w + s iff w = s e a mod (a N + e): its strikes are the walks from the
    window column a and its mirror -a [PROVED, K112 `gear_strike`]. Every composite all-deep member below F^3 is struck
    so, by a tooth gear a N +- 1 with a <= A_L ~ sqrt(N_L) [PROVED, K112 `band_gear_P`, `band_gear_M`]. The tooth gears
    G_L number 4, 7, 11, 14, 21 at L = 1..5.
  - An object built from depth and from the gears below F_L or not deep at L is constant on the own-level all-deep
    columns below F^3 [PROVED, S170 4.1, C40].
  - Root counts, edge counts and DTA class counts are 3^(k omega(m)): they miss the square teeth [PROVED, S170 4.2].
    B in base N_L sees only the teeth with both factors = +1 mod N_L [PROVED, S170 4.3].
  - The strike mass of G_L is at most 4(1 + ln A_L)/(N_L - 1), summable over L [PROVED, S170, TSC, C41]. The tooth
    share of the own-level aligned band columns is about 1.3 * 3^-L [MEASURED, L = 1..5].
  - Only the square condition (the factorization) and the certificate through the factored 6y separate, 0 exceptions on
    the 19 core and 891 hold-out columns; both decide a given column and produce none [COMPUTED, S170].
  - ZLO(L), every zone segment 1 <= o <= N_L/8 holds an own-level aligned column: COMPUTED, holds at L = 3, 4, 5
    (manager, S171 record: 20, 60, 182 segments, 0 empty); OPEN at unboundedly many L.

## 14. The constraints any law on the split must respect

| # | Kernel fact | Theorem, file | What a candidate law must do with it |
|---|---|---|---|
| C1 | Mod any fixed gear d the split is free; every leg has a split mod d with a target | `mod_step_total`, `split_mod_free`, `target_split_mod`, LineSK80Split | not be a congruence on leg values at a fixed modulus; such a law cannot exclude a target |
| C2 | The per-row classes (1 mod 2 * 3^(k+1), the 4AB character) leave residues mod d free | `crt_free`, LineSK80Split; `mirror_slot_class`, LineSK75Chain; `gate_character`, LineSK61Sign | not derive mirror primality from the row's class |
| C3 | A row is fixed by the base mod the row | `row_class`, LineSK79Forest; `edge_of_residue`, `edge_class`, LineSK80Split | use: read the base at the row primes, a modulus that grows with the row |
| C4 | The two readings of an edge are one set; the edge residues mod q number 3^(j+1) - 3 whatever c is (count WRITTEN, S120) | `power_duality`, `twin_duality`, `edge_power`, LineSK81Dual; `power_image`, LineSK70Split | act uniformly in the index c, since the residue count does not depend on c |
| C5 | Product relations: the cplus product of one leg, the two-leg sum 2, the next-leg polynomials | `cplus_spec`, LineSK55Mirror; `row_exchange`, `cross_sum`, LineSK77Split; `next_leg_L/R`, LineSK76Carry | use these only as relations among products; they fix no single factor |
| C6 | Pins and carry fix the level value mod a target; shared targets align by 12(t -+ t') | `hand_pin_L/R`, `carry_*`, `row_align_*`, LineSK76Carry; `mirror_pin_L/R`, LineSK75Chain | these act only on shared targets; a law on private targets needs something beyond them |
| C7 | A gear divides at most one leg of a tower; tower points carry no new rows | `legs_disjoint`, `gear_one_leg`, LineSK74Legs; `private_tower`, LineSK79Forest | respect that the tower of n reaches a gear at one level at most |
| C8 | Lucas images off the tower are never twin | `image_not_twin`, LineSK74Legs | the twin pair cannot come from a transfer value itself |
| C9 | Rows at level k have 3^(k+1) dividing q -+ 1, and edges have 3^k dividing n' | `gate_depth`, LineSK59Pair; `edge_three`, LineSK75Chain | use: the 3-depth of the target twin base bounds the level |
| C10 | A prime leg pair is an edge | `leg_succ`, LineSK68Succ; `top_tree`, LineSK67Layer | a law may use prime legs, but cannot assume them |
| C11 | The box implies unbounded twin bases | `level_unbounded`, `mirror_unbounded`, LineSK83Free; `succ_unbounded`, LineSK68Succ | carry at least that strength |
| C12 | The slot is the opposite leg at offset 6tq*; its divisors among the opposite leg are those of t; at a fixed row the base mod any other d is free | `slot_shift`, `slot_shift'`, `opposite_slot`, `opposite_slot'`, `slot_prime_leg`, `slot_free`, LineSK82Slot | use the offset; any selection beyond the tower's own divisors must act on the integers (q*, t), not on residues of the base |
| C13 | Size floor: 3^k divides y and t; |q*| and a nonzero cofactor are at least 2 * 3^(k+1) - 1; an aligned slot needs q*^2 - 2|q*| <= |L| | `tower_three`, `cofactor_depth`, `col_floor`, `leg_floor`, `align_opp_size`, `align_same_size`, LineSK83Free | a prime slot of a row above sqrt(|L|) + 1 with t != 0 is private; a law on such rows must act on the private part |
| C14 | Every prime 6n' -+ 1 with 3 dividing n' is a level-1 row of bases at every size, with legs at every size | `row_exists`, LineSK83Free | a size condition that holds for all large legs at a fixed row cannot select prime slots; it reduces to a condition on q* alone |
| C15 | Along the levels of any tower the residues mod a prime d return with a period fixed by d from the depth v_3(d^2 - 1); d is a row of no level at or above its depth; a slot divisor holds the handed-down trace again every period | `tower_return`, `tower_period`, `hand_return`, `return_no_row`, `slot_return`, `slot_return'`, LineSK84Return | a law at one base cannot rest on Y_k mod d alone: that sequence is the same periodic word at every base; it must read the row q* mod d, which is not a function of Y_k mod d |
| C16 | Below the square of the floor F_k = 6 * 3^k - 1, a divisor of a level-k leg is prime; two such divisibilities certify a twin base; every divisor of a level-k leg is +-1 mod 3^(k+1), so a column member's depth is at most v_3(y); a prime reaches every level below v_3(p^2 - 1) | `prime_floor`, `regime_prime`, `twin_cert`, `leg_class`, `leg_column`, `deep_row`, `deep_member`, `regime_twin_iff`, `cert_level`, `cert_iff`, LineSK85Regime | in the regime a law may replace primality by leg divisibility; the two depths of a column share only the ceiling v_3(y), and the deficits come from disjoint teeth of the gears below F_k |
| C17 | In the regime, a column is open under the gears 5 <= p < F_j iff both members divide level-j legs; the window is w = 1..F_j - 2 with F_(j+1) = 3 F_j + 2; an open column with 3 | w carries to the next scale and no joining gear strikes it; joining gears close exactly the members that are products of two primes >= F_j, as the smaller factor; a twin pair is open exactly on the scales [j0(y), v3(y)] | `bridge`, `window_eq`, `floor_succ`, `strike_step`, `open_mono`, `window_carry`, `three_free`, `tooth_return`, `offset_tooth`, LineSK86Window | a law that keeps one fixed column open at unboundedly many scales; the scale step reads only the gears below F_(j+1) on the two members |
| C18 | The box has a window form with no tower in its statement (windowFree), between certFree and baseFree; the maps P1 to P4 carry a strike only inside its class pair {e, -e} of (Z/N_j)*/{+-1} = Z/3^j: one whole Klein cell per pair, every other strike cut through the origin, the identity class clear of nontrivial window factorizations, the floor's teeth at columns 1 and F_j - 1 bracket the window | `cert_window`, `window_base`, `double_member`, `double_window`, `double_open`, `strike_p1`, `strike_p2`, `strike_p3`, `cell_whole`, `cut_origin`, `identity_trivial`, `floor_strike`, `floor_teeth`, `floor_cell`, `small_factor`, LineSK87Cells | a law of the maps alone that keeps a column clear; the maps preserve closed and open |
| C19 | In the regime both members are prime iff one congruence (M^2 - 1) | T^k(X) - M holds for some X, with one base carrying the two members on its two legs; a finite gear set can block a ray at every scale ({5, 7, 13, 73} blocks every w = 401 mod 33215) | `aligned_iff`, `ray_cover`, LineSK88Ray | a law that opens a ray must hold on the rays no finite gear set covers; a covering only blocks |
| C20 | Every leg and every T^j(X), X in 3Z, is a deep twin open below the floor; windowFree is exactly deep twins below F_j^2 at unboundedly many scales; exact tower values reach the window only at scale 1 (18, 198) | `tower_deep`, `window_deep`, `window_tower`, LineSK89Deep | a law for the window from scale 2 on must use centers that are tower values only modulo M^2 - 1; depth is supplied at every prime, the coupling of the two members is not |
| C21 | A prime is a row of one base at one level at most; every finite set of distinct twin columns is carried by one base; windowFree and certFree at some base differ exactly in the order of "for every r" and "there is a base" | `row_once`, `finite_rows`, `window_finite`, `cert_finite`, LineSK90Base | the Chinese remainder step decides every finite stage and no infinite one; a law for one base must locate the window part W_j(n) of its own legs |
| C22 | A prime p is a window row of base n at level j iff the point u of 6n at p has order 3^(j+1) or 2 * 3^(j+1) and p < F_j^2; a floor prime 6 * 3^j -+ 1 is a row only at levels <= j, on one side, and a window row exactly at levels k with j <= 2k + 1 | `window_order`, `floor_cap`, `floor_side`, `floor_window`, LineSK91Floor | a law for the located part must place the order of one point at primes below F_j^2 at unboundedly many levels; one prime serves one level of a base, and the conditions at different primes are joined freely |
| C23 | No finite gear list blocks the line (even on centers with one member prime), a tower, or a ray with w = 0 mod the list; a list blocks a ray iff it divides a member at every scale; a blocked line has infinitely many blockers | `line_escape`, `line_unblocked`, `tower_unblocked`, `ray_blocked_iff`, `blocker_outside`, LineSK92Block | every law modulo finitely many gears is shared by the blocked set of centers with M + 1 composite; a law that forbids blocking must use a gear range growing with the center, and the only one in the kernel is depth |
| C24 | The line without its twin centers is blocked and holds the line's classes modulo every Q with either member prime; twin iff every gear on a member has q^2 > M + 1; the side law clears half the gears from a whole tower; the stacked side law on a member is its primality | `d_blocked`, `d_classes`, `d_prime`, `line_class_need`, `twin_iff_gears`, `side_clear`, `basin_clear`, `stack_iff`, LineSK93Gears | a converging law must read the center through a growing modulus at no size cost; all-gears laws reach a member only through m \| leg(X), a congruence on X modulo the prime powers of m |
| C25 | For 6 \| M, M is aligned at k (one base carries both members) iff both members are deep at k, at every size; alignment at k forces 3^(k+1) \| M, and a twin center is aligned exactly up to v_3(M) - 1; an integer polynomial step either puts a member of M inside a member of the image (no twin image) or has a support coprime to M's outside the fixed integer (c(1)^2 - 1)(c(-1)^2 - 1); the tower step is fresh and leaves the floor square, the ray step is fresh and keeps it, the doubling inherits and is never twin; an edge's target is aligned at the edge level, and the box gives an edge from every base | `aligned_iff_deep`, `deep_mod`, `aligned_three`, `twin_level`, `aligned_twin`, `twin_out`, `poly_support`, `poly_inherit`, `inherit_twin`, `fresh_twin`, `tower_coprime`, `tower_drop`, `ray_coprime`, `ray_window`, `ray_drop`, `double_deep`, `double_not_prime`, `edge_aligned`, `box_edge`, LineSK94Carry | alignment is a property of the support; a law that carries a twin center to a larger one cannot carry its support, and a step with a fresh support reads M only through a fixed modulus (C24, A1) |
| C26 | On a ray (M_j = 6 * 3^j * w) two positions at distance d share only gears of 9^d - 1, and a gear strikes none or one class of positions mod its period P_q (the order of 9 mod q); it meets the ray of w iff 6w = +-3^j mod q (2 P_q classes of w, the orbit of 6^(-1) under w -> 3w and w -> -w), every ray it does not divide iff 2 P_q = q - 1; a gear striking position j is fresh iff P_q > j and recurring iff q \| 9^d - 1 for some d <= j, and every gear q <= 2j + 2 is recurring there (WRITTEN from `period_le_half`, `first_iff`); P_q \| (q - 1)/2, 3 does not divide P_q on the - side, 3^(k+1) \| P_q makes q deep at k, and the tower coordinate leaves the 3-part of P_q free; for every B a ray met by no gear of period <= B exists, with B + 1 consecutive positions pairwise coprime; a prime member of position i blocks the positions i + t P | `strike_class`, `dist_back`, `meets_iff_orbit`, `orbit_roots`, `meets_every_iff`, `first_iff`, `recur_iff`, `period_le_half`, `period_minus`, `period_deep`, `period_cube`, `row_three`, `period_free`, `cleared_exists`, `cleared_window`, `twin_blocks`, `window_member`, LineSK95Period | the ray splits the gears below F_j into carried (P_q <= j, read from one fixed integer per position) and fresh (P_q > j, the line's own two-class tooth at scale j); a law on a ray reaches the fresh gears only through w mod q, as on the line (C24, C25) |
| C27 | A gear q >= 5 striking a member of column x (q^2 <= 6\|x\| + 1, every strike of K92) is a step of the reach graph from x to the column of q, of smaller size; a twin column reaches only itself, its mirror and 0; every column x != 0 reaches a twin column of size at most \|x\|, smaller unless x is one; the leg tree of every level of every base holds a twin column | `strike_descends`, `strike_descends'`, `strike_step_of`, `sink_closed`, `down_step`, `twin_sink`, `twin_sink_lt`, `leg_sink`, LineSK96Sink | the end of a walk is forced and no gear can stop it, only lower it (each strike step lowers the member by a factor >= 5); a law for the box must place the twin column at depth one from the leg column (then its member is >= F_k), where the descent does not keep it |
| C28 | A floor walk of level k (prime steps and mirrors, every column with \|x\| >= 3^k) ends at a twin column or a floor stop (a column above the floor, not twin, each composite member a product of gears below F_k); floorSink n k fails iff every maximal floor walk from the leg column ends at a floor stop; the leg column is never a floor stop; levelFree n => floorFree n => highSink n => the twin statement, and the twin statement iff for every N some column reaches no twin column below N; a slot 1 mod N_k with a factor +-1 mod N_k has its cofactor in the same class and is at least F_k^2; a tower prime's slot is again 1 mod N_k; a gear below F_k is never +-1 mod N_k | `floor_end`, `maximal_end`, `floor_dichotomy`, `leg_dichotomy`, `leg_step`, `leg_not_stop`, `slot_floor`, `level_floor`, `floor_high`, `level_high`, `high_twin`, `twin_iff_reach`, `split_one`, `split_neg`, `class_floor`, `slot_no_deep`, `deep_slot`, LineSK97Floor | the floor is carried by class at the first step and by size after; the class carries it only through factors +-1 mod N_k, which need a slot >= F_k^2; the stop object is the smooth slot of a tower prime, a product of gears below F_k equal to 1 mod N_k at the size of the prime |
| C29 | The tower keeps X + 2 and X - 2 up to squares (T^k(X) +- 2 = (X +- 2) square); a row reads them by its leg: on T^k(X) + 1, (X + 2 \| r) = 1 and (X - 2 \| r) = (-3 \| r); on T^k(X) - 1, (X + 2 \| r) = (3 \| r) and (X - 2 \| r) = (-1 \| r); a gear g in the slot has (g \| r) = (2 \| g), times e (-1 \| r) when g = 3 mod 4; where X^2 - 4, X + 2 or X - 2 is one gear times a square the two meet and close a side cell (X^2 - 4 = g c^2, g = 1 mod 4: side by (2 \| g)) or a leg cell (X + 2 = g c^2: + leg for g = 5 mod 8, - leg for g = 3 mod 8); several gears close only joint classes; base 3 (gear 5, side +) and base 11 (gear 17, side -) | `tower_add_two`, `tower_sub_two`, `leg_plus`, `leg_minus`, `side_law`, `three_char`, `slot_ls`, `slot_one_four`, `slot_three_four`, `side_cell`, `side_cell_eight`, `side_cell_three`, `plus_cell`, `minus_cell`, `minus_leg_three`, `base_three_cell`, `base_eleven_cell`, LineSK98Slot | the tower fixes the characters of two numbers per base, the same at every level, and of no lower leg; the closed cells reach only the gears of X^2 - 4, at most three per base; a gear outside X^2 - 4 has an open cell on each side and each leg |
| C30 | Every character the tower fixes at its rows is one identity N = c y^d read at a row: N is a d-th power iff c is. Order 2: the square classes of X + 2 and X - 2 (the fixed points of T with their double factors), the same at every level, and the shadow y (3y -+ 1) = y^4 with y = T^(k-1)(X), new at each level; the fixed square classes are the rationals times squares in the field of the leg. Order 3^j: the cube of the value one level down, 3y -+ 1 = y^3, 3y^2 - 7 = (y^2 - 2)^3, 9 (y^2 -+ y - 1) = ((y -+ 2)(y +- 1))^3, and z^(3^j) - T^j(z) -+ 1 a 3^j-th power; the root u of order 3^(k+1) is a 3^j-th power iff 3^(k+1+j) \| r - 1. The slot fixes every character of r* modulo g; reciprocity carries order 2 to it, and order 3 not (the slot reads the norm of the Eisenstein prime above r, the cube its ratio). CL FALSE AS STATED | `tower_add_prod`, `tower_sub_prod`, `pow_class`, `pow_class_int`, `sq_plus_add`, `sq_plus_sub`, `sq_minus_add`, `sq_minus_sub`, `leg_square`, `cube_plus`, `cube_minus`, `cube_conj`, `quot_plus`, `quot_minus`, `shadow_plus`, `shadow_minus`, `not_dvd_lower`, `shadow_ls_plus`, `shadow_ls_minus`, `pow_level`, `nine_plus`, `nine_minus`, `cyc_pow`, `root_depth`, `root_three`, `slot_pow`, LineSK99Reach | the fixed squares reach the slot only jointly over the gears of odd exponent of their value at the base; the level-free ones have the base gears, the level-dependent ones odd parts of the size of T^(k-1)(X), above the floor; the 3-power laws grow with the level and the slot reads none of them |
| C31 | The slot of a tower prime of level k is the other member of its lattice column (3^k \| x); a column is a floor stop iff it is above the floor, not twin, and every prime of a composite member is below F_k; a two-gear floor stop is an inverse pair g h = sigma mod N_k, unique per sign; a floor stop stays one level to level and teeth move by 3^(-1); 4 * 9^k + 1 prime is a floor stop with slot -(2 * 3^k - 1)(2 * 3^k + 1); a prime slot holds no gear below F_k, so no closed cell of base gears below F_k removes a twin slot, while the shadow's one-gear J does at level 1 (base 1, r = 17); the least depth of the slot gears is attained twice (WRITTEN, MEASURED) | `slot_member`, `above_iff`, `gear_col`, `stop_iff`, `prod_stop`, `cell_stop`, `two_big`, `inv_unique`, `inv_eq`, `inv_flip`, `pair_sign`, `level_down`, `floor_up`, `stop_up`, `stop_neg`, `slot_step`, `twin_slot_gear`, `pow_level_minus`, LineSK100Part | the four stop objects are the floor split s = sigma A B of the slot; the laws reach A only through a complete J (base gears, or the shadow inside the floor at levels 1, 2 only); no leg gear lies in a floor-stop slot; a converging law must act on the depth profile of A |
| C32 | The depth of a number prime to 6 is the largest j with a = +-1 mod N_j; the members of a column x have depth v_3(x), the level of the column, so the column of a gear has the gear's depth as its level and the slot keeps the level; in a product of depth >= k a factor of least depth d < k has a second factor of depth <= d, and of two gears one of depth d < k forces the other to depth d; a composite slot of depth >= k below F_k^2 has no gear of depth k, so the walk goes strictly down in the window, and rises only from slots of size >= F_D^2 (least stay 23, least rise 83; k = 6, r = 19,123,127 stays); 36x^2 + 1 is a tower prime of depth 2 v_3(x) + 1 with slot the members of x; the shapes (products of members of columns w_i 3^(k-c) with 3^c \| sum e_i w_i) are slots of depth >= k for k >= 2c - 1, the four floor-cell families the order-1 two-member shapes | `pmOne`, `atDepth`, `pm_mul`, `pm_cancel`, `pm_neg`, `pm_prod`, `depth_mono`, `depth_pair`, `least_twice`, `two_depth`, `member_level`, `member_level'`, `member_prod`, `gear_level`, `lattice_above`, `step_down`, `floor_col`, `cell_walk`, LineSK101Depth | the end of a walk is a twin column whose level is the depth of its members, reached only through a gear of that depth; in the window the walk only descends; a walk ending at level e gives twins >= F_e, so "walk ends of every level" gives twinUnb; the stop object is the twin column on the lattice of level e reached from a shape or from 36x^2 + 1 |
| C33 | A kept step (to a gear of depth >= k) costs a factor F_k and leaves a cofactor of depth >= k; the slot of a prime of depth >= k is D * E, both parts of depth k, a kept step exists iff D != 1; E has its least depth at least twice with multiplicity, and a single shallow prime power q^e in it has 3 \| e (q^e keeps the exact depth of q when 3 does not divide e); a kept step from the column x lands on the twin column z iff x = -z mod \|1 - 6z\| or x = z mod \|1 + 6z\| (two teeth); the base fixes the leg mod q, not which primes divide it, and every class of n mod q holds bases with any reaching prime as a row (WRITTEN, CRT and `window_order`); the slot of a row is the other leg moved by 6 t r* (t the cofactor column), so the two legs' kept walks are tied only through d \| t, by construction only when a leg is prime | `keep_gear`, `keep_both`, `keep_step`, LineSK102Keep; `pow_lift`, `pow_keep_one`, `pow_keep`, `shallow_single`, `slot_single`, `slot_tooth`, LineSK103Shallow; K82 `slot_shift`, `opposite_slot`, `slot_prime_leg` | the keep tree reaches twin columns of level >= k with members >= F_k; at level 1 it reaches them at 230 bases <= 3000 without a row twin (209 by one step, 21 by two or three); its gap is the split of the leg read at two residues (the teeth of q and the depth class), the same object as levelFree n: ROOT as a route for keepFree n (session 143 adjudication: the verdict does not transfer to highSink n read by depth, see C34) |
| C34 | highSink n is equivalent to its reach form at one base (a column x != 0 of a leg tree all of whose reached twin columns are above N); the full reach tree R_k(n) of the leg column (every divisor of every member, every level) reaches twin columns of level >= k that the keep tree does not: by a subproduct of shallow gears that is deep (7^6 = 1 mod 18) or through a column of level 0 whose other member carries a deep twin member; a number coprime to 6 with at least 3^k + 1 prime factors has a proper divisor +-1 mod N_k (WRITTEN, law ZS) | `high_reach`, LineSK104Reach; K96 `sink_closed`, `twin_sink`; K66 `step_iff_dvd`, `creach_trans` | level 1, n <= 3000: 157 of the 169 bases without keepSink have a twin column of level >= 1 in R_1(n), 0 of 777 shortest paths prime-kept; ends up to level 7 (n = 1660, (183707, 183709), in its own window); 561 of 777 ends in their own window; 12 bases with no deep end |
| C35 | In the band (F_v^2, F_v^3) an aligned column is a twin column iff w = y / 3^v is on no tooth; bandOpen v is exactly a twin column of level >= v in the band; every tooth lies within o + 1 of its origin o N, and an aligned column outside every strip is a twin column | `deep_two`, `toothP_of_deep`, `toothM_of_deep`, `band_cert`, `band_conv`, `tooth_strip`, `zone_twin`, `band_open_iff`, `band_twin_unb`, LineSK110Tooth | not count the certificate as the producer: a law aimed at bandOpen must place an alignment (both members all-deep) in the band, in a zone segment or off the teeth; double strikes exist at every level (DSO), so it must not assume one member of an aligned band column is prime |
| C36 | The T-tower column of level j lies below F_j^3 only at j = 1 (X <= 15) and j = 2 (X = 3); the S-tower only at j = 1 (m <= 11) and j = 2 (m = 2); from level 3 both are at least (6 * 3^j)^3 | `tc_27`, `tower_cube`, `cube_floor_lt`, `band_tower`, `sc_ge`, `sc_27`, `twist_cube`, `band_twist`, LineSK111TowerBand | not take a tower column of level >= 3 as a band column of its level; a producer of bandOpen must supply depth at d with size below F_d^3, which the norm forms of degree 3^d on the record do not (S168: the A_1 cone fits the size only at its own level, with depth at level 1) |
| C37 | A polynomial whose value prime divisors are all deep at v has every irreducible factor of degree divisible by 3^v (DGB, S169) | written (Bauer: the degree-1 primes of Q(alpha) lie among the split primes of K_v, so K_v is in Q(alpha)); the towers T^v(6n) -+ 1 are the least case | not take a polynomial family of degree below 3^v as a producer of depth at v; a polynomial producer of degree 3^v has size of order t^(3^v) and leaves the band (C36) |
| C38 | Every all-deep column of level L has a base n with T^L(6n) - 1 = (6y - 1)(1 + (6y + 1) j) and T^L(6n) + 1 = (6y + 1)(1 + (6y - 1) j), one j (DTA, S169) | `aligned_iff_deep` (K94), `tooth_glue_iff` (K108), `iter_modEq` | not count the base carrying both members as a coupling beyond depth; the coupling is the primality of both members |
| C39 | A gear a N + e (e = +-1) divides N w + s iff it divides w - s e a: its strikes are the walks from the window column a and its mirror -a; every composite all-deep member below F^3 is struck so by a tooth gear with a <= A_L ~ sqrt(N_L) (GMS, S170) | `gear_coprime`, `gear_strike`, `toothP_gear`, `toothM_gear`, `band_gear_P`, `band_gear_M`, LineSK112GearMirror | not separate a prime member from a tooth member without reading the strikes of the tooth gears G_L; every object that separates on the record (the square condition, the certificate through 6y) reads them from the member given and produces no column |
| C40 | An object built from depth at L and from the strikes of gears below F_L or not deep at L is constant on the own-level all-deep columns below F^3; depth at any other level is blind too (CLS, S170) | written from `deep_two` (K110) and the definition of depth | not offer depth, alignment, the mirror, the DTA base, the towers' depth or a sieve of the non-deep gears as a separation of twin from tooth columns |
| C41 | The strike mass of the tooth gears is at most 4(1 + ln A_L)/(N_L - 1), summable over L; the tooth share of own-level aligned band columns is about 1.3 * 3^-L (TSC PROVED, TSH MEASURED at L = 1..5, S170) | written (sum over a <= A_L of 4/(a N - 1)) | not treat the teeth as a growing share of the aligned band set; the open part is the aligned column, not the teeth |
| C42 | deepFree n iff (a) and (b'); (a) alone gives twinUnb; bandOpen at unboundedly many v gives (a) (S171) | `deep_iff`, `line_twin`, `deep_transfer`, `band_line`, `band_deep`, `cover_half`, LineSK113DeepLine | not count the reach of a tree, (b) or (b'), as twin content; a law aimed at the twin statement through the tree must supply (a) |
| C43 | The side tree of a leg member is the closure of its proper divisors under divisors and psi(d) = d +- 2; its bound is carried by the fresh partners L/q +- 2 (S171, PW, WU; SL1 and SL2 FALSE AS STATED) | written from `step_iff_dvd`, `creach_div`, `creach_trans` (K66) | not read B(L) from the split of L alone; the bound is the splits of the partners d +- 2 at every node of the web, which is the coupling of the two members of one column |
| C44 | deepLine at level j is the twin statement on the ray y = 3^j w; each gear p >= 5 strikes the ray at the mirror pair w = +-(6 * 3^j)^-1 mod p (separation 3^-(j+1)), depending on j only through 9^j mod p; below q^2 a ray column struck by no gear 5..q is twin (S172) | written from `twin_iff_gears` (K93), `gear_strike` (K112), `deepLine` (K113) | read the separation 3^-(j+1) at each gear; the class 0 mod 3^j gives nothing to a gear >= 5; a worst-case covering bound at the level's own floor q = F_j fails its goal test (S172 5.3), so a covering route must leave q free |
| C45 | The origin object: on the u-line u = 6y every gear strikes u = +-1 mod p at every level; level j is the sublattice 6 * 3^j Z through the open origin; at a range q the level-j ray is the level-0 ray dilated by 3^-j mod P_q, periodic in j with period L_q = lcm ord_p(9); u -> 3^k u is a symmetry of gear p's strikes exactly when p | 9^k - 1; gear p's left offset is (1 + m p)/N_j, m = -p^-1 mod N_j; w is open on both legs iff the left leg is open at w and -w (S173); a level-j leg prime p = +-1 mod N_j divides no member at a column w with 0 < w < p - (p +- 1)/N_j other than its own column, where it is the member, and at w = p - (p +- 1)/N_j it divides the other member (strict reading, S174 record; manager's check 206 leg primes, 0 exceptions) | written from `strike_class` (K95), `twin_iff_gears` (K93), S75's law | a statement through the origin controls only the gears its construction fixes and must say how the carry (the gears from that set to the member's square root) is controlled; a lift or a home image has its least member above the square of the controlled range (LIFT, HOME); a run bound in the window zone is the run-bound route |
| C46 | The cap: for M >= 361 and 0 < K < M^2 some gear p with 5 <= p, p^2 <= M does not divide K; if every prime 5 <= p <= n divides K > 0 and n >= 19, then K >= (n + 1)^4 (S174) | `cap`, `cap_four`, `cap_dvd`, `cap_le`, `cap_lift`, `cap_union`, LineSK114Cap | a statement through the origin whose controlled set is the prime divisors of one integer K certifies no column with a member M >= 361 unless K >= (floor(sqrt M) + 1)^4; lifts, home images and their compositions certify nothing; it must say how it controls the carry otherwise: a residue-avoiding run (the window; the run-bound route), a class-controlled member, or primality (restated) |
| C47 | The class lemma: for Q >= 5, if every prime divisor of u - 1 and of u + 1 is +-1 mod Q, then Q \| u; class control certifies by size exactly the columns with Q \| u and u + 1 < (Q - 1)^2, the window at modulus Q; at Q = u it is primality (S175; 515 cases at Q <= 120, 0 exceptions) | written; at Q = N_k `aligned_three`, `twin_level`, LineSK94Carry | a statement through the class door must name its modulus and say how it excludes the class gears above Q - 1; no construction forces a 3-power class finer than its column's level, and a modulus prime to 3 must divide the column; below (Q - 1)^2 it is the window, in (F^2, F^3) the band (K110); after C46 and C47 the gears left are the level's own class gears, the self-strike field |

## 15. The shape of a law, and the missing object

- What a law has to act on.
  - By C1 and C2 it cannot be a congruence at a fixed modulus.
  - By C3 and C4 it reads the base at the row primes and is uniform in c.
  - By sections 8 and 9 the object with exactly this reach is the second layer of the leg tree: for each row x of a
    level, its step targets (the divisors of its mirror slot).
  - The box asks for a row whose second layer is trivial (reading 4).
- What the kernel has.
  - The first layer is fully described: the rows, fixed by the base mod each row (C3), with their classes (C2) and
    product relations (C5).
  - The second layer is described only through the mirror map x -> -x (`mirror_step`) and the pins (C6).
  - A pin holds for every divisor d of a mirror slot: Y = 12t - 1 mod d is an identity in d. It ties each divisor to
    the row's cofactor, but it does not select which d occur. It constrains the tower only when d is shared with
    another object of the tower.
- The missing object: a relation between a row and the divisors of its mirror slot that selects which divisors
  occur. It must not be a congruence at a fixed modulus (C1, C2), a relation among products (C5), or a pin identity
  (C6). That is, a law on the mirror-layer map (x -> divisors of 1 + 6x)
  across the rows of a level. No object in K50-K81 has that shape. It is the next object to build, in its own
  coordinate.
- Session 121 (K82) built the first such relation.
  - The slot of a row is the opposite leg shifted by 6tq* (C12). On the tower's own divisors it selects: it keeps
    exactly the opposite-leg divisors of t.
  - It produces a prime slot only at t = 0, the prime-leg edge.
  - Off the tower the slot's divisors follow the exact null (MEASURED, 991 factors).
  - The missing object narrows to a relation on the factorisation (q*, t) of a leg: between the cofactor column t
    and the primality of (Y +- 1) - 6tq*, over the rows of one leg.
- Session 122 (K83) worked that factorisation as whole numbers.
  - The tower fixes the size floor and the alignment sizes (C13); it fixes the shared part of the slot,
    gcd(slot, L_opp) = gcd(t, L_opp) and gcd(slot, L) = gcd(slot, 1 - 6t) (WRITTEN; MEASURED on 2954 rows).
  - No size condition on (q*, t) forces a prime slot beyond t = 0 and the pair (17, 19) (C14; MEASURED size bins).
  - Aligned prime slots (both members of a twin pair rows of the same level) occur at the CRT product of the two
    members' residue sets (MEASURED, 47 pairs against about 48).
  - The missing object is a law on the private part of the slot, the factors of 2 - q* that are not level-k rows of n,
    acting at one base across the levels (the box). Next test: the level of each private factor in the tower of n.
- Session 123 (K84) read one prime along the levels of one tower.
  - The level map of the slot factors follows the residue null of the bases at a fixed row (MEASURED, 5748 factors;
    the session-121 deficit is chance).
  - The orbit of a prime d along any tower returns with a period fixed by d from its depth v_3(d^2 - 1); d is a row
    only below its depth; slot divisors recur every period (C15).
  - The return is the same at every base, so it places a slot factor once it divides the slot and does not choose
    which primes divide it. d divides the slot of q* iff q* = 2 mod d. The missing object narrows to the row set of a
    level of one base read mod a fixed prime: the classes mod d of the primes q with ord(u_q) = 3^(k+1) or
    2 * 3^(k+1). Next test: the small rows of levels 1..10 of one base, their classes mod small d.
  - Record (session 124): `return_no_row` is C9 read with the depth (decided by K59 `gate_depth`); C15 stands for the
    return itself. Prior art for the return: Qureshi and Panario, the functional graph of Chebyshev polynomials over
    finite fields (arXiv 1803.06539).
- Session 124 (K85) built the certificate regime (C16).
  - Every prime of a level-k leg is at least F_k = 6 * 3^k - 1, so below F_k^2 leg divisibility is primality. The box
    has a form with no prime in its hypotheses, `certFree n`, which gives F2 and is F2 on rows below F_k^2
    (`cert_level`, `cert_iff`).
  - In the regime a column is twin iff both members divide level-j legs (`regime_twin_iff`). The two depths share only
    the ceiling v_3(y) (`leg_column`) and are exchanged by the mirror y -> -y. A deficit is a strike by a gear below F_j,
    with teeth +-(6 * 3^j)^(-1) mod p on w = y / 3^j.
  - Measured: regime prime-slot rows of one base at levels 1, 2, 5, 6 and 11 (n = 1, 2, 3, rows below 10^8).
  - Next object: the tooth pairs of the gears below F_j on the column window, scale by scale.
- Session 125 (K86) built the window of the regime as fields (C17).
  - The strike side and the witness side are one condition (`bridge`). The window is the segment 1..F_j - 2, sieved
    by the gears up to its own length. Gear p strikes at the tooth pair +-N_j^(-1) mod p (N_j = 6 * 3^j); the gear
    N - c strikes where p | c w -+ 1.
  - The scale step: column w of scale j + 1 is column 3w of scale j; open columns with 3 | w carry; joining gears act
    only as the smaller factor of a two-prime member.
  - A twin pair is open exactly on [j0(y), v3(y)]. The converging statement is an open column at every scale.
  - Next object: the inverse-class pairing a <-> -+a^(-1) mod N_j and its lift to 3 N_j.
- Session 126 (K87) built the window form and the pairing as maps (C18).
  - windowFree: the box with no tower in its statement; certFree gives it and it gives baseFree.
  - The two members of column w are an inverse pair at the doubled scale: their product is the left member of the
    square columns 6 w^2 and 2 w^2. The floor cell is its w = 1 case.
  - The maps P1 to P4 move a strike inside its class pair of Z/3^j. Each pair has one whole Klein cell; every other
    strike leaves through the origin; the fixed point e = 0 holds only trivial factorizations; the floor's teeth
    bracket the window. The two-factor law L86.4 is complete in the kernel (`small_factor`).
  - Next object: the ray of a fixed w across scales, and the gears blind to it.
- Session 127 (K88): the unstick round on C15-C18 selected the ray (C19).
  - S1: in the regime, twin iff (M^2 - 1) | T^k(X) - M for some X: one base, both members on its two legs.
  - A ray is blocked by construction when a finite gear set covers all its scales; the order of 3 mod each gear and
    whether -1 lies in <3> fix how its two teeth sit in the period. {5, 7, 13, 73} is such a set.
  - The rays 1, 3, 7 are closed to scale 40 but not covered at period <= 360 (gears < 10^6).
  - Next object: the rays no finite gear set covers.
- Session 128 (K89): the fixed point filled by the tower (C20).
  - A number is deep of scale j when its prime factors are >= 5 and +-1 mod N_j. The legs are deep at every level,
    by the order of their point in the cyclic group (E3), and so is T^j(X) for every X in 3Z.
  - windowFree is exactly: deep twins below F_j^2 at unboundedly many scales. Below F_j^2 deep means prime.
  - The exact tower values reach the window only at scale 1. From scale 2 on, a window center is a tower value only
    modulo M^2 - 1; its fibre is the next object.
- Session 129 (K90): one base (C21).
  - A row of base n at level j through a member p depends only on n mod p (2 * 3^j classes). Distinct members join
    freely by the Chinese remainder step, so every finite set of scales is carried by one base.
  - windowFree is the finite form (for every r, a base); certFree at some base is the infinite form (a base for every
    r). The step from one to the other is the open part.
  - The object for one base: W_j(n), the prime factors of its leg pair at level j in [F_j, F_j^2).
- Session 130 (K91): the located part (C22).
  - A window row of base n at level j is a prime p < F_j^2 at which the point of 6n has order 3^(j+1) or
    2 * 3^(j+1). Level j holds 2 * 3^j base classes per prime.
  - The floor primes 6 * 3^j -+ 1 serve one side each, at levels <= j, and are window rows at levels k >= (j - 1)/2.
  - The located statement Loc(n) unbounded is the small primitive divisor of the Lucas sequence of
    3n + sqrt(9n^2 - 1) along the indices 3^e and 2 * 3^e.
- Session 131 (K92): the blocker side (C23).
  - Finite gear lists block neither the line, nor a tower, nor a ray in the zero class of the list.
  - The four stop objects C19-C22 negate to sets blocked by infinitely many gears from a range that grows with the
    center. Every finite-gear law is shared by a blocked set (local indistinguishability).
  - Depth is the one growing-range law; it reaches sqrt(M + 1) only in the window, which is why the window returns.
- Session 132 (K93): the all-gears laws (C24).
  - Fixed-modulus reads cannot separate the line from the line without its twin centers (A1).
  - Depth clears a full range at exponential size. The side law clears half the gears from a whole tower at no size,
    and its stack on one member is that member's primality.
  - The stop object is the incidence m | leg(X). The aligned center (both members on one base) is the one incidence
    not read from m; it is the next test (DC).
- Session 133 (K94): the aligned center and the carry (C25).
  - Aligned at k iff both members deep at k, at every size (Hensel at simple roots, CRT). A twin center's level is
    v_3(M) - 1; the ray position caps every level.
  - Alignment is a property of the support (the primes of M^2 - 1). Every integer polynomial step either inherits a
    member of M (no twin image) or has a fresh support (M read only modulo a fixed integer). No listed step makes.
  - The ray keeps the floor square and raises the cap, with a fresh support. Next test: RS, the ray support law
    (positions i < j share only primes of 9^(j - i) - 1) and the depth of the first-appearance primes.
- Session 134 (K95): the ray and its periods (C26).
  - A gear's strikes on a ray are one class mod its period P_q, the order of 9; it meets the rays of 2 P_q classes of
    w, the orbit of 6^(-1) under w -> 3w and the mirror; every ray it does not divide iff 2 P_q = q - 1.
  - Fresh at j iff P_q > j; recurring iff q | 9^d - 1 for some d <= j, so the history of a ray up to j is one fixed
    integer; every gear q <= 2j + 2 is carried. The period's 3-part is bounded by the depth and otherwise free.
  - No law of the ray makes twin positions: the fresh gears at a window position are the line's two-class teeth at
    scale j. Next test: RC, the carried covering of a ray (which w leave infinitely many carried-free positions, and
    whether they reach the window).
- Session 135 (K96): the wall, and the twin sink (C27).
  - The four stop objects of sessions 131 to 134 are one object: the gears q >= 5 with q | M^2 - 1 and q^2 <= M + 1 at
    one center, all at once. Its emptiness at unboundedly many window centers is windowFree; at unboundedly many rows,
    levelFree n. In the reach graph it is the set of out-steps of one column.
  - Every strike is a step down the reach graph; the walk that follows strikes ends at a twin column, the only end
    points of the graph; every leg tree holds one. The end is forced and unblockable; its height is not.
  - Next test: SH, the sink height of a row (whether the mirror slot of a level-k row holds a twin column above a bound
    that grows with k).
- Session 136 (K97): the floor walk (C28).
  - Every floor walk ends at a twin column or a floor stop; floorSink fails iff every maximal one from the leg column
    ends at a floor stop; the leg column is never one. levelFree n => floorFree n => highSink n => the twin statement.
  - Rows are tower primes (+-1 mod N_k); their slots are 1 mod N_k and carry the floor only through factors +-1 mod N_k,
    which need a slot >= F_k^2; a gear below F_k can enter any slot.
  - Check: floorSink at 23 of 23 trees (n <= 10 at k = 1, 2; n <= 3 at k = 3); 40 floor stops, each one prime member and
    one product of 2 to 5 gears below F_k.
  - Next test: LW, the largest-row walk.
- Session 137 (K98): the slot law (C29).
  - The tower keeps X + 2 and X - 2 up to squares; every row reads their characters by its leg (the leg law, finer
    than the side law of K61 and K93). A gear in the slot has its character at the row fixed by reciprocity (the slot
    law). They meet at the gears of X^2 - 4 and close at most three cells per base: Pell-type bases.
  - Check: 177 rows of bases 1..12, 0 exceptions; closed cells exactly (3, 5, +), (11, 17, -), leg cells (3, 5, +),
    (7, 11, -); no lower-leg character fixed. floorSink fails at (k, n) = (1, 34), (1, 2600), (2, 11).
  - Next test: CL, the 3-power characters of the tower.
- Session 138 (K99): the reach of the tower (C30).
  - One mechanism for every fixed character: N = c y^d at a row. Order 2: X + 2, X - 2 (level-free) and the shadow
    y (3y -+ 1) (new at each level). Orders 3^j: the cube of the value one level down, growing with the level.
  - The slot carries order 2 by reciprocity and order 3 not (norm against ratio of the Eisenstein prime). CL FALSE AS
    STATED (k = 1, r = 19; k = 2, r = 109; k = 3, r = 163). Found: y^2 -+ y - 1 has the cubic character of 3.
  - Stop object: the odd part of a fixed square. Next test: SL, the small shadow.
- Session 139 (K100): the floor stop as its own part (C31).
  - The slot of a tower prime is the other member of its lattice column; the floor stop read through the slot
    (`stop_iff`); two-gear floor stops are inverse pairs mod N_k; floor stops and twins keep their kind level to level;
    the floor of level k - 1 multiplies into floor stops of level k (`cell_stop`).
  - The four stop objects of sessions 135 to 138 are one object, the floor split s = sigma A B of the slot. A prime slot
    holds no gear below F_k (`twin_slot_gear`); the separating statement FALSE AS STATED through the shadow at level 1
    (base 1, r = 17). SL decided (level 1 only). The shadow's J lies inside the floor at levels 1 and 2 only (bases
    1..12, levels 1..6).
  - Found: the depth law (the least depth of the slot gears is attained twice), MEASURED k = 1..4. Stop object: the
    depth profile of the floor-stop slot. Next test: DL, the depth law in the kernel and on the rows.
- Session 140 (K101): the walk read by depth, base left out (C32).
  - The depth law, two gears, the level of a column (= the depth of its members), the step by level and strict
    descent in the window, all PROVED in K101. The end of a walk is a twin column of level e, both members of depth e
    and at least F_e.
  - Window walks k = 1..4: 1,009 walks, every one ends below its starting level; rows rise outside the window
    (base 4, r = 13,751: level 1 to an end at level 3 through 809).
  - Shapes: products of members of the columns w_i 3^(k-c) with 3^c | sum e_i w_i are slots of depth >= k; order 1 gives
    the four floor-cell families; walks from shapes end at level k - c only at a twin member column (19 of 19).
  - Stop object: twin columns of the lattice of level e as walk ends (present at e = 0..30). Next test: the reverse
    step from a twin column of level e to the tower primes whose slot holds one of its members.
- Session 141 (K102): the unstick round, part 3 (`unstick_S.md` sections 7 to 10).
  - C19 to C32 and the stop objects of sessions 128 to 140 read together. The weak point is [L], the level read from
    a given object (12 of 14 sections); its companions are the alignment at one base (7) and the teeth (6). The reverse
    walk is the strike set (the ray tooth), a re-reading.
  - Selected: the keep tree of a base (walks from the leg column on gears of depth >= k). PROVED: a kept step costs a
    factor F_k (`keep_step`); the cofactor is deep too (`keep_both`). levelFree n => keepFree n => highSink n.
  - Test on 26 trees: the keep tree is a different object from the floor tree (5 trees at k = 2 keep the floor by size
    only); keepSink <=> some row has a prime slot at every tree (KS2 FALSE AS STATED); one kept walk of length 2 at
    (5, 2). Next test: the prime slot of a row read with the alignment at the same base.
- Session 142 (K103): the mechanism of the keep tree (C33).
  - PROVED: the shallow part of a slot (both parts at depth k; a single shallow prime power has exponent divisible by
    3, `pow_keep`); the two teeth of a twin column at a slot (`slot_tooth`). KW1(b) as first stated FALSE AS
    STATED (7^3 = 1 mod 18).
  - Level 1, n <= 3000: 230 keep-only bases, 209 with a one-step walk, 20 with two steps, one with three (n = 474).
    The reach of a twin column is the row's column on two teeth; the base's class mod q does not fix it (class 41
    mod 71 is reached at n = 3023 and 18643). The excess reach where q divides a leg is K82's cross-leg step.
  - Mirror: 124 of the 230 meet across legs, 107 through a prime leg (K82, t = 0); 17 otherwise.
  - The five level-2 stops (n = 1, 2, 7, 8, 9): every prime at which a walk stops has D = 1 (MEASURED; KW1 does
    not decide it). The row 29717551 at n = 2 has D = 757 and the kept step 29717551 -> 757; the walk stops at
    757 (slot -755 = -(5 * 151), D = 1). Of the 17 mirror meets without a prime leg, 15 are C6 instances (K76,
    K77); n = 1163 and n = 2755 (z = 3, a length-2 walk on one leg) are open cases (record points of session 143).
  - The keep tree as a route for keepFree n is ROOT: its gap is the split of the leg. Its next test (the residue 2
    of a leg modulo the rows of the other leg) was dropped in session 143 as a re-derivation of C12 (K82).
- Session 143 (K104): the chain by strength, the blocked-model filter, C33 read again (C34).
  - PROVED: `high_reach`, highSink n iff its reach form at one base. highSink n is the weakest one-base statement
    on record; highSinkV n (odd Lucas transfers) is WRITTEN between it and twinUnb.
  - The filter: the blocked model shares residues mod fixed moduli, depth without its ceiling, characters of
    fixed numbers, products and pins, single-prime existence and size labels; the one unshared input on record is
    the window certificate. C27 to C33 reject; C16/C17 pass (F-a: 0 exceptions, j = 1..5).
  - FT (the keep tree is complete for deep ends) FALSE AS STATED: 7 of 8 trees in hand, 157 of 169 level-1 bases.
    Next test: does a failing deepSink at level k carry to level k + 1 (gate: the 12 level-1 bases with no deep
    end)?
- Session 144 (K105): deepFree n in the chain, and the test DP.
  - PROVED: `deep_high` (deepFree n => highSink n), `deep_size`, `level_deep` (levelFree n => deepFree n). WRITTEN:
    keepFree n => deepFree n. The chain levelFree n => keepFree n => deepFree n => highSink n => twinUnb.
  - DP (no deep end at level k gives none at level k + 1) FALSE AS STATED at all 12 level-1 bases with no deep end:
    R_2(n) holds twin columns of level >= 2 (five trees complete; n = 23: twin row 1621 | T^2(138) + 1, column 270,
    level 3). Nine first deep ends are twin rows of the level-2 legs (C3); three are cofactor slots
    a* (2 - b*) = (2a* - 1) +- 6x (K82 `slot_shift`, factors swapped). P2 (composite or detour only) FALSE AS STATED.
  - Next test: TI, the tower inclusion creach m_(k+1) m_k (gate: the five complete level-2 trees). TI FALSE AS
    STATED (primes-ce: R_2(23), R_2(69) complete without m_1).
- Session 145 (K106): the covering bound B_k(n), the least column size missed by R_k(n).
  - PROVED: `cover_tooth` (a column is in the tree iff a tree column lies on one of its teeth), `miss_factor` (B is
    missed with every proper factor of its members inside the tree), `cover_link`, `cover_deep`, `cover_free`
    (deepFree n when, at unboundedly many k, a twin column of level >= k lies below B_k(n)).
  - The run below B is filled from above by partners (the first layer is deep) and completed by composite divisors
    deep in the walk; B is of prime kind or product kind. B_2 = 389, 1536, 15652, 37330, 23061 at n = 23, 69, 184,
    377, 422. LA (each leg's own tree covers the run) FALSE AS STATED: (2600, 1), all five level-2 trees, 2,008 of
    2,065 level-1 bases.
  - Filter: reject (covering reaches, it makes no twin pair). Left: t_k < B_k(n) at unboundedly many k, whose part
    "t_k exists for every k" implies twinUnb. Next test: the side bound B(L) of one leg member. Record point
    (S146 brief): (a) is the open statement restated; the side-bound test is not run; (b) stays OPEN.
- Session 146: the detour (leaving level k and coming back), read in the class group G_k = (Z/N_k)^*/{+-1} = Z/3^k.
  - A deep stop is a column of level >= k whose members' class sequences are minimal zero-sum sequences (at most 3^k
    factors: Law ZS, the Davenport bound). A column of level < k re-enters level >= k exactly through a divisor of
    class 0, and must when a member has >= 3^k prime factors (RZ, WRITTEN). On a shortest walk every step leaves a
    column through the partner of the member it entered by (the cwalk step), so the final run of a detour is a
    partner chain.
  - RT (every shortest detour returns straight onto the twin column) FALSE AS STATED: n = 368 and seven more of the
    97 level-1 bases with a deep end only by detour; all failures are partner tails (289 = 17^2, 361 = 19^2, ...).
  - Filter: reject (classes mod N_k, products, twin existence). Next test: the partner chain of a return.
  - Record point (S147 brief): ST and RZ WRITTEN; RT FALSE AS STATED; the filter rejects RZ (Sh2, Sh4, Sh5); the
    partner-chain test is not run (Sh2).
- Session 147: the filter applied first (unstick_S.md Part 5), then the landings read by regime_twin_iff at their
  own level v.
  - Every open item of sessions 143 to 146 is rejected, except the section 14 selection, which passes through P1 but
    had never used it in a step.
  - Base sets: 3^v classes per member on each side (BS, WRITTEN).
  - At all 14 members of the 10 landings, the bases that carry the member are neither the tree's own base nor a
    walk column. The second member is under a leg iff it is prime.
  - OWL (a nearest deep twin lies in its own window) FALSE AS STATED: n = 232, 354, 2209, 2628 of the 97 level-1
    bases. At 232 no own-window deep twin is in R_1(n) at all.
  - Next test: the cube-root window on the shared centre (idea 16a(i)) at the landings outside their own window.
- Session 148: idea 16a tested, the shared centre read from the walk.
  - K107 `regime_two` extends the certificate to the band F_k^3. TT is the side law on w (WRITTEN; 0 exceptions on
    1270 all-deep members).
  - The walk's factored part (FW) and its witnesses (CW) are FALSE AS STATED at all seven out-of-window landings.
    The walk's step supplies 6 at the landed member only; the second member's base is supplied nowhere.
  - Next: the base carrying both members (the double tooth), read against the walk's objects.
- Session 149: idea 16b(ii) tested, the base on y's double tooth read against the walk.
  - K108 `tooth_glue_iff`: the double tooth is glued from the two members' legs (Chinese remainder theorem).
  - DTO FALSE AS STATED at levels 1, 2 and 3: the least double-tooth base is fixed by the residues of the members.
  - Alignments of the two legs are forced at every deep column; the certificate (window or band off the teeth) is
    what remains.
  - Next: the aligned columns of a tower point in its band, read against the deep teeth (unstick_S.md section 22).
- Session 150: selection round on the partner's depth (unstick_S.md Part 6, section 23).
  - 22a(i) FALSE AS STATED at b = 6. The partner's depth read as a norm from the tower's field; the aligned cone A_1
    is a conic's worth of twisted towers with both members deep.
  - EM (every level-1 twin on A_1) FALSE AS STATED at 192 and nine more landings; holds at 3, 12, 30, 33, 147, 27717.
  - Next: EMU, the two member elements 2 epsilon apart for a unit epsilon.
- Session 151: the aligned set A_2; K109 `deep_window_twin`; EW (=>) measured at v = 1, 2; the twisted tower S^v.
  Next: EW (=>) at v = 3.
- Session 152: lines inside A_v; LA1 at level 1, LR FALSE AS STATED at level 2; LMAP. Next: conics inside A_2
  through a window point (unstick_S.md section 25).
- Session 153: conics inside A_v; level 1 in closed form (CE1, CR1, CP1); CW2 and CPR FALSE AS STATED at level 2.
  Next: the level-2 analog of CE1 in the isotypic coordinates of K_2 (unstick_S.md section 26).
- Session 154: the relative norm K_2 -> K_1 (RN); the unit cone reduces A_v to A_(v-1) with the same members (RCN, UCN, RCR1);
  SNF FALSE AS STATED on the slice; 68 window points lift the A_1 points of 18, 45, 135, 1297. Next: the lift set.
- Session 155: the lift set at beta = 1: the Dickson coordinate (LDK), the S^2 tower (LTW), only units off the tower (LCU_S);
  the window point theta_1 - 1 is a cross-point with the conjugate set. Next: the cross-point law LXP.
- Session 156: the tower at every level (LTW, proved: Q s^(v+1) in A_v, members S^(v)(k) -+ 1); the lift equation (LEQ);
  no lift of the level-3 columns in the boxes; LXP false at v = 3. Next: the RCR1 families forwards (idea 29-i).
- Session 157: window points of A_3 for 809, 811 and 1619, 1621 by enumeration over the pair of primes; neither is a UCN
  lift (sigma a non-unit); A_v maps onto H_(v-1). Next: the H_2 fibre of 135 and LEQ without the unit condition (idea 30-i).
- Session 158: sparse window forms reach v = 1, 2, 3 (7 of 14 columns at v = 3) and stop at v = 4 (LSF6 false); the window
  form must be multiplicative. Next: unit steering at v = 4 for 1620 (idea 31-i).
- Session 159: unit steering by distance refinds 5 level-3 window columns and misses v = 4 (log-unit covering 3.11 per
  embedding against the cap 0.153). Next: descent on f = Sum log|2 - x_J| (idea 32-i).
- Session 160: descent on f completes EW => at v = 3 (all 14 columns); at v = 4 a floor f = 23.65 above the window level.
  Next: the two-sided descent (idea 33-i).
- Session 161: the image of a window point keeps its prime pair (LCD); LPP FALSE AS STATED for the points on file.
  Next: the class set C_1(p) of 107 and 269 from CE1/CR1 (idea 34-i).
- Session 162: the shadows of S148-S161 read together; weak point the prime pair and its generators two apart; the double
  tooth and the prime pair are one object (LINK); LDF (one mu for both legs). Next: the unit image in F_(p+2)* (UQS).
- Session 163: idea 26-i; the fibre of A_2 over an image is a genus-1 curve (FG1, every level); no producer law could
  be pre-registered (T1-T4 blocked on the reading rows). Next: the level-1 fibration as the model (idea 38-i).
- Session 164: CE1 read in the fibres (RUL, CEF: the cone's lines are the fibres of w = u/z^3); CHL / CHL+ PROVED and
  tested on the 584 rows (504 of 504); no level-2 producer: u^2/n^3 has degree 6 (PN6). Next: idea 39-i.
- Session 165: the level sets of w are planes (PLN, PRL); 39-i(i) held on the test pairs (no second K_1-root); the
  unit plane's hyperbolas carry one twin point each (UHY); TPB false (class N_1(B) = 127). Next: idea 40-i.
- Session 166: the goal test. DSC and WCV PROVED (Vol(W_v)/covol(O_v) <= e^-103.5 at v = 5, tending to 0); level-1
  count 19 points; the generic estimate goes against the converging statement from v = 5 (the converging statement and
  EW => stay OPEN and need a named structure). 40-i answered by the manager. Next: bandOpen and DT2.
- Session 167: K110 `LineSK110Tooth` (the band step): the all-deep two-factor form, TT both ways, the band certificate
  and its converse, the strips of the teeth (TZF), bandOpen with band_open_iff and band_twin_unb. DT2 FALSE AS STATED
  (four columns); DSO (double strikes at equal or adjacent origins; equal origins are right triangles, two positions
  oN +- h each). Next: ZAL.
- Session 168: K111 `LineSK111TowerBand` (`band_tower`, `band_twist`: both towers leave the band from level 3). The
  producer test: outcome B. No construction on the record supplies depth at a growing level with rho bounded. The
  closed forms of the towers and the own-level law are written. WCV holds at F^3. Next: OLE.
- Session 169: the coupling devices read together. DTA (one base for both members of every all-deep column), OLD
  (own-level depth is primality or a two-prime tooth), MIR (the aligned set is L cap (-L)), DGB (polynomial producers
  of depth at v have degree divisible by 3^v; C37), FBD converges. No new coupling object passes. OLE's test of 8.5
  cannot fail as written; the unit index is 1 at the six columns. Next: OLE2 (the two-unit equation at L = 2).
- Session 170: K112 `LineSK112GearMirror` (GMS: a gear a N + e strikes at the mirror offsets +-a of its own column; every
  band tooth carries such a gear). Twenty objects tested for telling a prime member from a two-prime tooth member on the
  19 core and 891 hold-out columns: the square condition and the certificate through 6y separate (0 exceptions) and
  decide only; root, edge and class counts see omega (miss square teeth); B, fixed witnesses and strips are partial;
  depth, towers, A_v points, the unit index are blind (CLS, C40). The tooth side converges (TSC, C41). None passes.
  Next: ZLO (ZAL at the own level by segment, L = 3, 4, 5); run by the manager, holds at L = 3, 4, 5.
- Session 171: K113 `LineSK113DeepLine` (deepFree n iff (a) and the reach half; (a) gives twinUnb; bandOpen unbounded
  gives (a)). The side bound: the side tree is the mirror walk of numbers (PW); its bound is carried by the fresh
  partners of the leg's maximal divisors; SL1 and SL2 FALSE AS STATED; SL3 and WB measured. (b): B_3 > t_3 at
  n = 1, 2, 7, B_4(1) >= 89319. No law reads B from the split of L; the missing law is the split of d +- 2 given d.
  Next: ZLO(6) (an instance at one level; it decides no general step, S172 record).
- Session 172: deepLine (K113) is the box; levelFree n and the chain are kept with their K113 relations, reachHalf n
  beside the box. Goal test of deepLine passes (counts to 10^7 at j = 0..6 against the pair estimate, 0.96 to 1.00; t_1 .. t_10
  at 0.21 to 3.10 expected hits). The unstick protocol across R, Y and S points at the ray y = 3^j w with a free gear
  range (C44). Next: RFW (the ray form of FW), pre-registered with test T172; ZLO(6) stays OPEN, an instance. Record
  (S173): RFW stays OPEN and T172 is not run. It is the known run-bound route (a run bound below the order of the
  known bound; RFW(0) is FW), and it is not aimed at.
- Session 173: the origin object on the ray, at every gear at once.
  - The levels are the sublattices 6 * 3^j Z of the u-line through the open origin, and each level is the level-0
    ray dilated by 3^-j.
  - The offsets follow the Bezout form and the class law, and move by the division map. The object is periodic in
    the level with period L_q. The fold is S75's law on the ray (C45).
  - The run from the origin at j = 1..6 has 33 of 83 struck columns with one real striker, 8 of them teeth above
    range 29.
  - Seven candidates: FOLD and ORUN are restated; LIFT, HOME and COL fail their goal tests; ORB and ORL pass them but
    are excluded (the run-bound route; a required range). None is selected.
  - Shadow: the carry (S75), seen at the origin as single two-prime teeth. No kernel file.
  - Record (S174): the manager checked S173 independently; the leg-prime law is written with the strict distance
    (C45).
- Session 174: K114 `LineSK114Cap` (7 theorems: `cap_four`, `cap`, `cap_dvd`, `cap_le`, `nine_split`, `cap_lift`,
  `cap_union`; audit 1471 lines, 0 sorryAx). CAP: for M >= 361 and 0 < K < M^2 some gear p with p^2 <= M does not
  divide K; the proof is Bertrand halving to (floor(sqrt M) + 1)^4 <= K. The goal tests of 48-i(i), 48-i(ii),
  48-ii(i) and 48-ii(ii) all fail; 48-ii(i) is decided by K95 `meets_pm` and `cap_lift`, 48-ii(ii) by `cap_union`.
  C46 added. What CAP leaves: the residue-avoiding run (the window), the class-controlled member, primality.
  - Record (S175): the manager checked S174 independently (the kernel rebuild and audit, the CAP threshold counts,
    LIFT, HOME, the forced gears, the carry mass); not checked: the class spread, the band-range limit, the 30
    instances of 48-ii(ii), the text of section 13.
- Session 175: the goal tests of the class door, and the unstick protocol on C46's three ways. No kernel file.
  - The class lemma CL is PROVED (written): class control at Q forces Q | u. At the level moduli it is K94
    `aligned_three` and `twin_level`. Class control certifies by size only u + 1 < (Q - 1)^2, the window at Q (C47).
  - (a) The towers fail: class plus size certifies only at 18 and 198 (K89 `window_tower`). One tower's twin count
    converges (HEURISTIC, the class strike mass grows like k ln 3).
  - (b) The A_v door gives no route. The window twins number 6, 8, 14, 26, 61, 127 at v = 1..6, against the generic
    E_v, with tension from v = 4 (26 against 1.22). EW (=>) at v = 4 separates the two cases and stays OPEN.
  - (c) No class modulus above N_j is on record at a level-j column.
  - Protocol: every idea is restated or fails its goal test. No statement is selected. The shared shadow is the
    self-strike field of the level: rows the level's own prime members p = N_j a + e, strikes +-a mod p, first at the
    gear's own column and then at the mirror p - a (C39, C45).
