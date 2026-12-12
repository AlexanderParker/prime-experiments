# Session 135, line S: the wall made by the four stops, and the twin sink

Parent: session 134 (`session134.md`). Sessions 131 to 134 each put a law in the kernel and each ended at a stop
object: local indistinguishability (K92), the incidence m | leg(X) (K93), the support of the image against the support
of M (K94), the fresh gears of a window position (K95). This session reads the four stops and the constraints C1 to
C26 together as one wall, names new objects at the point the wall leaves open, opens one child there and runs the
child's first test.

## 0. Record points from the check of session 134

Applied to `session134.md` (section 0.2 there, and labels in place):
- section 3.1, audit names corrected: on propext alone `nine_pow`, `pos_sq`, `ray_shift`; on propext and Quot.sound
  `dist_square`, `dist_law`, `meets_neg`, `meets_mod`, `member_strikes`; the counts 40 / 5 / 3 stand;
- L95.3: "every gear q <= 2j + 2 is recurring at j" labelled WRITTEN (one line from `period_le_half`, `first_iff`);
- L95.2: the passage from the roots of x^(2P) = 1 (`orbit_roots`) to the 2 P_q classes of w labelled WRITTEN,
  computed below 100 with 0 exceptions;
- L95.7: "the carried condition is read from gcd(M_j^2 - 1, C_j)" labelled WRITTEN (the check: 0 mismatching rows of
  104);
- C1 at w = 35 (twin center at j = 11) recorded with its adjudication;
- prior art for the positions of a ray free of small-period gears: covering sets (Sierpinski, Riesel, Brier; every base
  in Brunner, Caldwell, Krywaruczenko and Lownsdale 2009).

## 0.1 Record points from the check of this session (applied in session 136)

- The depth label. Section 1 defines a strike by q^2 <= |member| and section 4.4 the depth by strike steps; the numbers
  reported (1,423 / 17,826 / 751 and the depth column of the leg table) are the depth on prime steps (every prime factor
  of a composite member). By strike steps alone: 1,423 / 17,391 / 1,186; the two depths differ at 435 columns, and in
  the leg table at k = 1, n = 3, 6, 7 and k = 2, n = 5 (2 in place of 1). The square law holds for both (the least
  prime factor of a composite member is a striking gear).
- The reach relation (`creach`) also steps to the columns of composite divisors in the class 1 mod 6
  (`step_iff_dvd`). The depth of this record and the lower bounds for H in the check are on prime steps; the kernel
  theorems `twin_sink`, `leg_sink`, `sink_closed` are on the full relation.
- L96.7: depth 3 occurs (first at 219,363 on prime steps, 125,533 on strike steps; columns to 10^6 by depth
  0 / 1 / 2 / 3: 37,915 / 914,862 / 47,210 / 13 on prime steps). The law stays WRITTEN; unboundedness stays open.
- W3, "no other constant column": the written step stands.
- L96.3 is elementary; I made no literature search for it.
- SH is taken in session 136 as statement F3, inside the walk above the floor.
## 1. Definitions

- A column is an integer x. Its members are 1 - 6x and 1 + 6x (the pair 6|x| -+ 1 up to sign); the center is
  M = 6|x|.
- A step x -> z with label k is cplus k z = -x (`cwalk`, K56). x steps to z iff 1 - 6z divides 1 + 6x
  (`step_iff_dvd`, K66). Every column steps to its mirror -x (`mirror_step`) and to 0. z is reached from x when a walk
  joins them (`creach`, K66).
- A gear q (prime, q >= 5) strikes the column x when q divides a member and q^2 <= |member| (K92 `strikes`, read on
  the member).
- A twin column is a column y != 0 with 1 - 6y and 1 + 6y both prime (in Z, so up to sign); kernel `sinkCol` (this
  session). It is the column of the twin base |y| (`twinBase`, K68).
- The leg column of level k of the base X = 6n is m_k with T^k(X) = 6 m_k (`level_six`, K54). The leg tree of the
  level is the set of columns reached from m_k (equivalently from -m_k, `legs_one_tree`, K66).

## 2. Part 1: the four fences

### 2.1 Fence K92 (LineSK92Block, session 131, C23): local indistinguishability

(a) The object: the sets of centers struck by a gear from a fixed finite list.

(b) What was tried.
- Finite lists on the line: Dirichlet escapes every list, even with one member prime (`line_escape`,
  `line_unblocked`).
- Finite lists on a tower: a list divides legs at no more than |G| levels (`tower_levels`, `tower_unblocked`).
- Finite lists on a ray: a list blocks the ray of w iff it divides a member at every scale; w = 0 modulo the list is
  never struck (`ray_period`, `ray_class`, `ray_blocked_iff`, `ray_zero_free`).
- A blocked line has a striking gear outside every finite list (`blocker_outside`).

(c) The stop: every law modulo finitely many gears is shared by a blocked set of centers. Untouched: the gears from a
range that grows with the center; the one growing-range law in the kernel is depth (K89).

(d) The shape: the outline of the gear range [5, sqrt(M + 1)] acting at one center all at once. Candidates: the
least striking gear of a center, as a map; the set of all striking gears of one center.

(e) New objects.
- E92.1, the strike as a step. A gear striking a member of column x is a step from x (or from -x) to the column of the
  gear, a column of smaller size. The object is the map "column -> column of a striking gear", iterated. It has to
  satisfy: it is defined at every column that is not a twin column, it lowers |x|, and its iteration ends.
- E92.2, the gear range supplied by the members' own size. A family of centers whose members have all their prime
  factors = +-1 mod N with N^2 > M + 1, N fixed by the construction (a certificate of Pocklington type built into the
  family). It has to satisfy: N(M)^2 > M + 1 on an unbounded family.

(f) Ways to build them.
- E92.1, way 1: the least gear (Nat.minFac of a composite member). Lemma: for a composite member N = |1 + 6x|,
  minFac N = p >= 5, p^2 <= N, and the column z of p has |z| < |x|. Check: iterate on 1 <= x <= 20000; count = 0
  columns whose iteration fails to end at a twin column.
- E92.1, way 2: as the reach relation. Lemma: every column x != 0 reaches a twin column (`creach`, strong induction on
  |x|). Check: the shortest number of strike steps to a twin column, by column.
- E92.2, way 1: Lucas index families V_n(X), whose primitive prime factors are +-1 mod n. Lemma: the size of the
  member against n^2. Check: n <= 30, X = 6. Counts if n^2 exceeds the member beyond the first scale. (C20 already
  records that exact tower values reach the window only at scale 1.)
- E92.2, way 2: ray positions with a deep member forced by w. Lemma: a condition on w that makes M_j - 1 deep at j.
  Check: Table A of session 134.

### 2.2 Fence K93 (LineSK93Gears, session 132, C24): the incidence m | leg(X)

(a) The object: the incidence between a number m (a member) and the legs of the bases, m | leg(X).

(b) What was tried.
- Fixed-modulus reads cannot separate the line from the line without its twin centers (`d_blocked`, `d_classes`,
  `d_prime`, `line_class_need`).
- Twin iff every gear on a member has q^2 > M + 1 (`twin_iff_gears`); a center divisible by every small gear is twin
  (`multiple_twin`).
- The side law clears half the gears from a whole tower (`side_clear`, `basin_clear`).
- The side laws of the bases whose legs m divides clear every gear below sqrt(m) iff m is prime (`stack_prime`,
  `stack_witness`, `stack_iff`).

(c) The stop: all-gears laws reach a member only through m | leg(X), a congruence on X modulo the prime powers of m.
Untouched: what happens after the incidence. The stack gives the primality of one member; the second member is read
by a second, independent stack.

(d) The shape: the incidence is the first step of a walk from the leg column (`leg_arrow_N`, `step_iff_dvd`). The
outline is the walk past its first step. Candidates: the chain of incidences m1 | leg, m2 | mirror slot of m1, ...;
the pair incidence (both members on one base), taken up by K94.

(e) New objects.
- E93.1, the chain of incidences. From the leg column, step to the column of a member m1 | leg; from there, to the
  column of a prime of the mirror slot of m1; and so on. It has to satisfy: it ends, and it ends at a column whose two
  members are prime.
- E93.2, the inverse incidence. For a fixed pair (m, m + 2), the set of bases and levels that carry both on legs, and
  the stacked side laws of exactly those bases. It has to satisfy: a law on the pair read through its aligned bases.

(f) Ways to build them.
- E93.1, way 1: `step_iff_dvd` with strong induction on |x|, ending at a column with no step other than 0 and the
  mirror (`mirror_prime_steps`, K77). Check: from the leg columns of bases n = 1..10, levels 1, 2.
- E93.1, way 2: the reach relation closed under negation and divisors (`creach_least`): the set of twin columns
  reached. Check: the twin columns one step from a leg column, against the floor F_k.
- E93.2, way 1: the aligned bases are a CRT set modulo m(m + 2) (`aligned_iff_deep`, `finite_rows`). The count of
  classes is fixed (C21); recorded, a count.
- E93.2, way 2: `stack_iff` applied to each member of the pair. Twin iff both stacks clear: this is `twin_iff_gears`
  read through bases, the box restated at one pair; recorded with this one line.

### 2.3 Fence K94 (LineSK94Carry, session 133, C25): the support of the image

(a) The object: the support of M^2 - 1 (the primes of the two members) and how a step M -> c(M) carries it.

(b) What was tried.
- Alignment is depth: aligned at k iff both members deep at k, any size (`aligned_iff_deep`); level at most
  v_3(M) - 1 (`aligned_three`, `twin_level`); aligned below the floor square is twin (`aligned_twin`).
- Integer polynomial steps: a prime of both supports divides (c(1)^2 - 1)(c(-1)^2 - 1) (`poly_support`); either a
  member is inherited (`poly_inherit`, `inherit_twin`: no twin image) or the support is fresh (`fresh_twin`).
- The tower, ray and doubling steps (`tower_coprime`, `ray_coprime`, `double_not_prime`, the drops).
- An edge's target is aligned (`edge_aligned`); the box gives an edge from every base (`box_edge`).

(c) The stop: an integer polynomial step either puts a member of M inside a member of the image or has a support
coprime to M's outside a fixed integer. Untouched: steps that are not polynomial images: steps into the support (to a
divisor), steps through a factorization.

(d) The shape: the outline of a step that goes into the support instead of out to a polynomial image. Candidates: the
divisor step x -> z with 1 - 6z | 1 + 6x (the reach relation), and its iteration.

(e) New objects.
- E94.1, the descent into the support. From M, step to the center of a prime of M^2 - 1: the new center's member is a
  support prime of M, so the support is carried by construction (the opposite of `fresh_twin`). It has to satisfy: the
  descent ends, and its end has both members prime.
- E94.2, the support of a twin position along its ray. The member p of a twin position i strikes the positions
  i + tP_p (`twin_blocks`, K95); the descent from such a blocked position steps to p's column, a twin column. It has
  to satisfy: the blocked positions of a ray descend to the twin positions that block them.

(f) Ways to build them.
- E94.1, way 1: kernel by `step_iff_dvd`, `step_shrink` (each non-mirror step lowers the member by a factor >= 5) and
  strong induction. Check: depths of the descent by column, 1 <= x <= 20000.
- E94.1, way 2: the least-gear descent (minFac). Check: where it ends from the leg columns.
- E94.2, way 1: lemma: on the ray of w, if p (a prime member of position i) divides a member of position j, then the
  column of M_j steps to p's column (`step_iff_dvd`), a twin column iff position i is a twin position. Check: Table A.
- E94.2, way 2: composition with `strike_class`: the blocked positions of p form one class mod P_p.

### 2.4 Fence K95 (LineSK95Period, session 134, C26): the fresh gears of a window position

(a) The object: the gears striking a window position of a ray, split into carried (P_q <= j) and fresh (P_q > j).

(b) What was tried.
- R1 to R5: the distance law and one class of positions mod P_q (`strike_class`); the meeting rule and its 2 P_q
  classes (`meets_iff_orbit`, `meets_every_iff`); fresh iff P_q > j, recurring iff q | 9^d - 1 (`first_iff`,
  `recur_iff`); period against depth (`period_deep`, `period_cube`, `period_free`); the cleared ray
  (`cleared_exists`, `cleared_window`).
- Candidates (i) to (iv) of session 134 part 4 (shared periods, cleared ray, from a twin position, period and depth).

(c) The stop: the fresh gears below F_j at a window position are the line's two-class tooth at scale j. Untouched: the
fresh gear itself after it strikes: its own column.

(d) The shape: the outline of the factorization of the members of one position: the fresh gear is a support prime,
and its column is the next place to look. Candidates: the step from the position to the striking gear's column; RC.

(e) New objects.
- E95.1, RC, the carried covering of a ray: which w leave infinitely many positions free of carried gears. Two points
  from the check of session 134: the carried gears are 20 of the 229,431 gears below the floor at j = 12; and the
  positions of a ray free of the gears of small period are the object of the covering-set work (prior art, not
  re-derived). It has to satisfy: a ray with infinitely many carried-free window positions.
- E95.2, the fresh gear as the next column. A fresh gear q striking position j is a step from the column 3^j w to q's
  column; the walk continues there. It has to satisfy: the walk from a struck position ends at a twin column.

(f) Ways to build them.
- E95.1, way 1: classes mod lcm of the carried periods (covering sets). Check: Table A rays. A count of the carried
  part; it acts on 20 of 229,431 gears at j = 12.
- E95.1, way 2: `class_free` on the cleared ray (session 134). Recorded: it removes a fixed finite set.
- E95.2, way 1: `step_iff_dvd` with the fresh gear; the same kernel object as E92.1, E93.1, E94.1.
- E95.2, way 2: read the walk's end on the rays of Table A.

### 2.5 The objects read together

E92.1, E93.1, E94.1 and E95.2 are one object: **a strike is a step down the reach graph, and the walk that follows
strikes ends.** All four fences point at it. Each fence read a strike as the end of an inquiry (the center is blocked);
in the reach graph a strike is a step to a smaller column, and the inquiry continues there. The other objects:
E92.2 (certificate families) is closed by C20 (exact tower values reach the window only at scale 1) for the tower and
is a count for the ray; E93.2 is the box restated at one pair (way 2) or a count (way 1); E94.2 is an instance of the
common object on one ray; E95.1 (RC) points at one fence only and acts on the carried part, 20 of 229,431 gears at
j = 12.

## 3. Part 2: the wall

### 3.1 W1: are the four stop objects one object?

What C23 to C26 already say: C23, a law that forbids blocking must use a gear range growing with the center; C24,
all-gears laws reach a member only through m | leg(X), and twin iff every gear on a member has q^2 > M + 1; C25,
alignment is a property of the support, and a step with a fresh support reads M only through a fixed modulus; C26, the
gears below F_j split into carried (read from one fixed integer) and fresh (the line's tooth at scale j).

The one object. For a center M = 6|x|, St(M) is the set of gears q (prime, q >= 5) with q | M^2 - 1 and
q^2 <= M + 1: all of them at once, at one center. Twin iff St(M) is empty (`twin_iff_gears`).
- K92 reads St(M) only inside a fixed finite list (local indistinguishability).
- K93 reads St(M) only through m | leg(X), one member at a time.
- K94 reads the part of St(M) carried from another center by a step, and finds it fresh outside a fixed integer.
- K95 reads St(M) on a ray as carried part plus fresh part, and the fresh part is the line's.
So the four stops are St(M), at one center, all gears below sqrt(M + 1) at once. Quantifiers: one center, every gear
of the range.

How it stands to the box (WRITTEN, from the kernel readings).
- windowFree is: for unboundedly many j, a window center at scale j with St(M) empty (`window_eq`,
  `twin_iff_gears`, `window_deep`). The same statement.
- levelFree n is: for unboundedly many k, a column y one step from the leg column of level k with St(6|y|) empty
  (`mirror_prime_steps`, `chain_cd`, treeTwin). The same statement.
So the wall is the box read at one center. In the reach graph (section 1) St(M) is the set of out-steps of the column
|x| other than 0 and the mirror (`step_iff_dvd`): the four stop objects are the out-steps of one column.

### 3.2 W2: the constraints as edges

| # | coordinate | what it forbids | what it leaves untouched |
|---|---|---|---|
| C1 | base residue mod a fixed d | a congruence on leg values at a fixed modulus excluding a target | moduli that grow |
| C2 | row class (1 mod 2 * 3^(k+1), the 4AB character) | mirror primality from the row's class | the row's integer value |
| C3 | base residue mod the row | nothing; it fixes a row by n mod q | which q occur |
| C4 | member residue (power image, index c) | a dependence on c | the member's primality |
| C5 | cplus products of a leg; two-leg sum; next-leg polynomials | single-factor conclusions from product relations | the factors |
| C6 | slot target (pins, carry) | laws on private targets from pins | the private targets |
| C7 | tower level | one gear on two legs of one tower | other towers |
| C8 | transfer value | a twin pair equal to a transfer value | tower values mod M^2 - 1 |
| C9 | tower level against 3-depth | a row above its depth | the levels below depth |
| C10 | leg | assuming prime legs | rows inside composite legs |
| C11 | strength | laws weaker than unbounded twin bases | - |
| C12 | slot offset (q*, t) | selections by residues of the base beyond the tower's own divisors | the integer pair (q*, t) |
| C13 | row size | aligned prime slots above sqrt(L) read from the shared part | the private part |
| C14 | level-1 row at every size | size conditions at a fixed row | q* itself |
| C15 | tower level mod d | laws on Y_k mod d alone (a periodic word, the same at every base) | q* mod d |
| C16 | regime (below F_k^2) | nothing; leg divisibility replaces primality | the coupling of the two depths |
| C17 | window column, scale step | - ; the step reads the gears below F_(j+1) | one column at unboundedly many scales |
| C18 | window classes Z/3^j (maps P1 to P4) | laws of the maps beyond their class pairs | the clearance of a column |
| C19 | center through one congruence; ray covering | laws that open a covered ray | the uncovered rays |
| C20 | depth (deep twins) | window centers as exact tower values beyond scale 1 | the coupling of the two members |
| C21 | one base for finite sets (CRT) | an infinite stage from the finite CRT | the window part W_j(n) |
| C22 | order of a point at primes below F_j^2 | - ; one prime serves one level of a base | which primes |
| C23 | gear lists | laws modulo finitely many gears | a range growing with the center |
| C24 | all gears; incidence m \| leg(X) | fixed-modulus reads | the joint pair; what follows the incidence |
| C25 | support under polynomial steps | polynomial steps carrying twin status | steps that are not polynomial images |
| C26 | ray position, period | ray laws reaching fresh gears beyond w mod q | the fresh gear's own column |

The same edge in two or more coordinates (WRITTEN):
- the fixed-modulus edge: C1 (base residue), C2 (row class), C15 (tower level mod d), C23 (gear lists), C24 (A1), and
  the carried part of C26. One edge: a law at a fixed modulus is shared by a blocked set.
- the locality edge: C3, C14, C21, C22. One edge: the base is read at each prime separately, and the primes join
  freely (CRT).
- the depth edge: C9, C16, C20, C25 (aligned iff deep). One edge: depth is the one growing-range law, at the tower
  level, in the regime, and on the center.
- the product edge: C5, C6, C12, C13. One edge in the slot coordinate: relations among products fix no single factor.
- the once edge: C7, C10. One edge: a gear meets a tower at one level.
- the fresh edge: C23 (`blocker_outside`), C25 (fresh support), C26 (fresh gears). One edge: the gears that decide lie
  outside every modulus the coordinate fixes.
Independent: C4 (uniform in c), C8 (transfer values), C11 (strength), C17 and C18 (the maps of the window), C19 (the
covering only blocks).

What every edge leaves untouched, read together: the continuation after a strike (C24: what follows the incidence;
C25: steps that are not polynomial images; C26: the fresh gear's own column). That is the point E92.1 to E95.2 name.

### 3.3 W3: the alignment of mirror walks

What the kernel already proves.
- Two walks with the same word w, one from a row of the left leg landing on y, one from a row of the right leg
  landing on -y: both members of y divide their legs iff (1 + 6y)(1 - 6y) | m - y, the tooth of y (`mirror_align`,
  `tooth_law`, `tooth_column`, `walk_tooth`, K64). The word, the start rows and the cofactors drop out.
- Every walk has its mirror walk with the same word, landing on -y, from a start fixed by the word
  (`word_mirror`, `mirror_walk`, K56; `mirror_center`, K64). Two different words: the start columns lie on one line
  (`two_word_line`, K56).
- Off the level pair a tooth landing has 36y^2 - 1 <= |m - y| (`tooth_size`, K64); the aligned size law
  (`align_size_law`, K57).
- A column y is aligned at level k by some base iff both members are deep at k, at every size (`aligned_iff_deep`,
  K94); a twin center is aligned exactly at the levels k <= v_3(M) - 1 (`twin_level`).

Which alignments exist at every base.
- The level pair y = m_k: the two legs themselves, at every base and every level (the tooth with j = 0,
  `tooth_cross`). It is forced.
- The unit pair y = 0 (members 1 and 1).
- No other constant column: if (36y^2 - 1) | m_k(X) - y for every base, take a base X = 6n with 1 + 6y | n; then
  T^k(X) = 0 mod 1 + 6y, so 1 + 6y | 1 and y = 0 (WRITTEN).
- Every other alignment depends on the base: by `aligned_iff_deep` it exists for the bases of a CRT set modulo
  M^2 - 1, and only when both members are deep.

Which a gear can block.
- None. Alignment is divisibility of the legs by the members; a gear dividing a member does not stop the member from
  dividing a leg. What a gear blocks is the primality of a member.
- The forced alignment (the level pair) has its primality blocked by the gears of the legs, and one gear divides the
  legs of one level at most (`legs_disjoint`, `gear_one_leg`, K74); a finite list blocks at most |G| levels
  (`tower_levels`, K92).

Whether each fence read the walk or the center.
- K92 read centers (strikes at a center).
- K93 read the incidence m | leg(X): the first step of a walk from the leg column (`leg_arrow_N`), not the walk past it.
- K94 read the aligned center: the end point of two mirror walks, through the tooth, where the word drops out.
- K95 read ray centers.
None read the walk past its first step. By `walk_tooth` the alignment condition holds nothing beyond the center, so
the walk as an object is read by none of the four. What the walk has that the center does not: after a strike it goes
on.

## 4. Part 3: the child, the twin sink

### 4.1 The choice

The object all four fences point at (section 2.5) and W2's untouched point (section 3.2): the strike as a step down the
reach graph, and the end of the walk that follows strikes. W3 adds the owner's question: an alignment that happens
and cannot be blocked. The child: **the twin sink**, the end of the descent.

How the object passes the constraints that touch it.
- C1, C2, C15, C23 (fixed modulus): the descent reads each column's members whole, at no fixed modulus.
- C5 (products): the descent uses one factor at a time, not a product relation.
- C6, C12, C13 (pins, slot, size): a step from a row's column goes into the row's mirror slot, the private part
  included.
- C7, C10 (once): the descent leaves the tower after the first step; it does not need prime legs.
- C24 (incidence): the first step is the incidence; the object is what follows it.
- C25 (support): divisor steps are not polynomial images; the support is carried by construction.
- C26 (fresh gears): a fresh gear is a step like any other gear.
- Not the box restated: the box asks for a twin column one step from a leg column above n; the child asks where every
  walk ends, at any depth.

### 4.2 Theory

A gear striking a member of column x is a step from x (or from -x through the mirror) to the column z of the gear,
and |z| < |x| (`step_iff_dvd`, `step_shrink`). A column whose only steps from x and -x are 0 and the mirror has both
members prime (`mirror_prime_steps`), so it is a twin column. Therefore a strike never ends a walk: it moves it down,
and the walk can stop only at a twin column. The mechanism: the column's size falls at every strike step, so the
descent is finite; its last column is struck by no gear, so both its members are prime.

### 4.3 Statements, with what K50 to K95 already decide

| # | statement | K50-K95 |
|---|---|---|
| S1 | every column x != 0 reaches a twin column y with \|y\| <= \|x\|; with \|y\| < \|x\| when x is not a twin column | not decided. `step_iff_dvd`, `step_shrink`, `mirror_prime_steps` give the pieces; no theorem gives the end |
| S2 | a twin column reaches only itself, its mirror and 0 (the twin columns are the sinks of the reach graph) | `top_tree` (K67) with the divisor hypotheses; the hypotheses from primality are new |
| S3 | the leg tree of every level of every base n >= 1 contains a twin column | not decided; S1 with `tc_grow` and `legs_one_tree` |
| S4 | a gear q >= 5 with q \| 1 + 6x and q^2 <= \|1 + 6x\| gives a step x -> z with \|1 - 6z\| = q and \|z\| < \|x\| (the strike is a descending step) | `step_iff_dvd` gives the step; the size and the bridge from K92's strike are new |

### 4.4 Predictions

- K1. S1 to S4 hold and are proved in the kernel (file LineSK96Sink, importing LineSK95Period).
- C1. Every column 1 <= x <= 20000 reaches a twin column: 0 exceptions (x and -x have the same reach, `legs_one_tree`
  form).
- C2. The depth d(x) (the least number of strike steps from x or -x to a twin column; 0 for a twin column): every
  depth from 0 to 4 occurs below 20000, the number of columns falls as the depth rises, and the largest depth is
  between 4 and 7.
- C3. Leg trees, bases n = 1..10, levels k = 1, 2 (legs factored completely): (i) every leg tree reaches a twin column
  (20 of 20); (ii) every twin column one step from a leg column has a member >= F_k (0 exceptions, `member_floor`);
  (iii) d(m_k) <= 2 at all 20.
- C4. The least-gear descent (at each step the least striking gear) from the leg column ends at a twin column with
  |y| <= 3 (members at most 19) in at least 15 of the 20.

### 4.5 Refutation

- S1 is refuted by a column x != 0 from which no walk reaches a twin column. S2 by a twin column reaching a fourth
  column. S3 by a level whose leg tree holds no twin column. S4 by a strike with no descending step.
- C2 is refuted if a depth from 0 to 4 is missing, if the counts do not fall, or if the largest depth is outside 4 to 7.
- C3 (iii) is refuted by a leg column at depth 3 or more. C4 by fewer than 15.
- If S1 fails, the child to open next is the set of columns with no twin sink (its first test: their members'
  factorizations).

### 4.6 Scorecard (filled in section 5)

| item | prediction | result |
|---|---|---|
| K1 | S1-S4 PROVED | held: `twin_sink`, `twin_sink_lt`, `sink_closed`, `leg_sink`, `strike_descends`, `strike_step_of` |
| C1 | 0 exceptions | held: 0 of 20000 |
| C2 | depths 0-4 occur, falling counts, max in 4-7 | FALSE AS STATED: depths 0, 1, 2 only (1423, 17826, 751 columns); largest depth 2 |
| C3 | (i) 20/20, (ii) 0 exceptions, (iii) depth <= 2 at all 20 | held: 20 of 20; 0; largest depth 2 |
| C4 | >= 15 of 20 end at \|y\| <= 3 | held: 17 of 20 |

## 5. Results

### 5.1 Kernel: LineSK96Sink

The file imports LineSK95Period: 193 lines, 1 definition (`sinkCol`), 11 theorems, no sorry, admit, native_decide or
axiom. Build history: the first two builds failed because the file was outside `namespace LineS`, where the walk
objects live (an extra import of LineSK68Succ, tried in between, was removed); one `push_neg` deprecation warning
was replaced by `not_lt`. Final build: exit 0, empty log. Audit through
K96 (`session135_axioms.txt`): 1281 lines, 0 errors, 0 sorryAx; new theorems: 10 on propext, Classical.choice and
Quot.sound, 1 on propext and Quot.sound (`sink_neg`).

| theorem | statement |
|---|---|
| `sink_neg` | the mirror of a twin column is a twin column |
| `prime_dvd_cases` | a divisor of a prime p of Z is 1, -1, p or -p |
| `sink_closed` | a twin column reaches only itself, its mirror and 0 |
| `strike_descends` | q >= 5, q \| 1 + 6x, q^2 <= 6\|x\| + 1: a step x -> z with \|1 - 6z\| = q and \|z\| < \|x\| |
| `strike_descends'` | the same for q \| 1 - 6x (through the mirror) |
| `strike_step_of` | a strike in the sense of K92 (`strikes q (6x)`, x >= 1) is a step to the column of q, of smaller size |
| `down_step` | if 1 + 6x is not prime (x != 0), its least prime factor gives a step to a nonzero column of smaller size |
| `twin_sink_aux`, `twin_sink` | every column x != 0 reaches a twin column y with \|y\| <= \|x\| |
| `twin_sink_lt` | if x is not a twin column, \|y\| < \|x\| |
| `leg_sink` | for every base n >= 1 and level k, the leg column of level k and its mirror reach one twin column |

### 5.2 Part 3, the check (`session135b_out.txt`, every table in full there)

- C1. 0 of the columns 1 <= x <= 20000 fail to reach a twin column.
- C2. The depth on prime steps (least number of steps to the column of a prime factor of a composite member, any prime factor, the mirror free; this is the depth the script computes). By strike steps alone (q^2 <= |member|) the counts are 1,423 / 17,391 / 1,186 (from the check of session 136):

| depth | columns 1..20000 | first column |
|---|---|---|
| 0 | 1423 | 1 |
| 1 | 17826 | 4 |
| 2 | 751 | 142 |

  All 751 columns at depth 2 are listed in the output with one walk each. The first: 142 (members -851 = -23 * 37,
  853) -> -6 (37, -35) -> 1 (-5, 7).
- Strike check (S4): 44,572 strikes (q^2 <= |member|) in the range; each gives a step to the column of q with smaller
  size: 0 exceptions.
- C3, leg trees of bases n = 1..10 at levels 1 and 2, legs factored completely (no cap):

| k | n | depth (prime steps) | twin columns one step from the leg | least-gear sink (members) |
|---|---|---|---|---|
| 1 | 1 | 0 | the legs 197, 199 themselves | 197, 199 |
| 1 | 2 | 1 | 19/17 | 19, 17 |
| 1 | 3 | 1 | 109/107 | 5, 7 |
| 1 | 4 | 1 | 17/19, 809/811 | 17, 19 |
| 1 | 5 | 1 | 71/73, 17/19 | 17, 19 |
| 1 | 6 | 1 | 523/521 | 7, 5 |
| 1 | 7 | 1 | 1999/1997 | 5, 7 |
| 1 | 8 | 1 | 19/17, 17/19, 73/71 | 17, 19 |
| 1 | 9 | 1 | 17/19, 19/17 | 17, 19 |
| 1 | 10 | 1 | 107/109, 19/17 | 19, 17 |
| 2 | 1 | 2 | none | 5, 7 |
| 2 | 2 | 2 | none | 5, 7 |
| 2 | 3 | 1 | 2269/2267 | 2269, 2267 |
| 2 | 4 | 1 | 109/107 | 109, 107 |
| 2 | 5 | 1 | 28372247/28372249 | 5, 7 |
| 2 | 6 | 1 | 109/107, 590483249/590483251 | 5, 7 |
| 2 | 7 | 2 | none | 5, 7 |
| 2 | 8 | 2 | none | 5, 7 |
| 2 | 9 | 2 | none | 13, 11 |
| 2 | 10 | 1 | 32833/32831 | 5, 7 |

  (i) 20 of 20 leg trees hold a twin column; (ii) every twin column one step from a leg has its leg member >= F_k
  (17 at k = 1, 53 at k = 2): 0 exceptions; (iii) largest depth 2.
- C4. The least-gear descent ends at a twin column with |y| <= 3 (members at most 19) in 17 of 20.
- The twin columns one step from a leg are levelFree witnesses at that level (the box's own form): at level 1 all 10
  bases have one (n = 1 through its own legs), at level 2, 5 of 10.

## 6. Mechanism

**A strike is a step down.** A gear q dividing a member of column x is a divisor of 1 + 6x (or of 1 - 6x, through the
mirror), and every divisor = 1 mod 6 of 1 + 6x is a step target of x (`step_iff_dvd`). The target is the column z of
q, with |1 - 6z| = q. When q strikes (q^2 at most the member), 6|z| <= q + 1 and q^2 <= 6|x| + 1, so |z| < |x|
(`strike_descends`). The strike that a fence reads as "the center is blocked" is, in the reach graph, a step to a
smaller column.

**The walk cannot be stopped, only lowered.** A column whose members are not both prime has a strike step
(`down_step`: the least prime factor of a composite member). Size falls at each such step, so every walk that follows
strikes ends; the last column has no strike, so both its members are prime (`twin_sink`). A twin column has no step
but 0 and its mirror (`sink_closed`). The twin columns are exactly the end points of the reach graph.

**Where the end lies.** Each non-mirror step lowers the member by a factor of at least 5 (`step_shrink`), and the
least-gear step by a square root. So the forced end lies below the column, with no lower bound from the construction.
In the check it is (5, 7), (11, 13) or (17, 19) in 17 of the 20 leg trees.

**Why the depth is small (WRITTEN, the square law).** A column at depth d >= 2 has a composite member (a column with
both members prime is at depth 0, and a prime member's own column is the column itself or its mirror). Every prime
factor of that member has a column of depth at least d - 1. So the member is at least the square of the least prime
whose column has depth d - 1. The least prime whose column has depth 1 is 23 (column 4: -23, 25); the least column of
depth 2 is 142, with the composite member 851 = 23 * 37 >= 23^2. The least prime whose column has depth 2 is 853
(column 142); so a column of depth 3 has a member at least 853^2 = 727,609, that is |x| >= 121,268, outside the range
of C2. Depth grows at least by squaring.

**The fences in the graph.** K92's strike, K93's incidence, K94's support prime and K95's fresh gear are each one
step of the reach graph from the center's column. Each fence stopped at the step; the walk continues from it.

## 7. Part 4, the converging question

**What the child produces.** `leg_sink`: for every base n >= 1 and every level k, a twin column in the leg tree of
level k. The hypothesis is n >= 1, nothing else; it holds at every level. It is not the box restated: the box asks for
a twin column one step from the leg column (a row), and `leg_sink` gives one at some depth.

**Does it give the box?** No. The twin column it produces may be the same small column at every level: in 17 of the
20 leg trees checked the least-gear descent ends at a column with members at most 19, and at level 2, five of ten
bases have no twin column one step from the leg. A twin column one step from a leg column has a member >= F_k
(`member_floor`), so the box asks for the sink at the top of the leg tree; the construction places it at the bottom.

**The exact object that stops it: the sink height.** For a level k of a base, H(k) is the largest twin column reachable
from the leg column. The box is: for unboundedly many k, a twin column at depth one (then |member| >= F_k). The descent
lowers the column at every strike step, so the construction decides that the walk ends, and leaves where it ends.

**Next test: SH, the sink height of a row.** For a row r of level k (|r| >= F_k) whose column is not a twin column, the
twin columns one strike step below r's column are the twin columns of the primes of its mirror slot s = 2 - r*.
The slot is 1 mod 2 * 3^(k+1) (`mirror_slot_class`, K75), and its prime factors come in inverse classes mod
2 * 3^(k+1) (C18). Decide, as a law of the construction, whether the slot of a level-k row holds a prime whose column
is a twin column above a bound that grows with k. Refutation: rows at unboundedly many levels whose slots hold only
twin columns below a fixed bound (the check above has such rows: slots with the factor 53, column 9, going to (5, 7)).

## 8. Counterpoints and adjudications

1. **C2: predicted depths up to 4 to 7, found 2.**
   - Counterpoint: the descent is so short that the forced sink is always a small twin column, and the child carries
     nothing.
   - Adjudication: the square law explains the bound: a column of depth 3 needs a member >= 853^2, outside the range;
     depth grows by squaring. The prediction is FALSE AS STATED for the range; S1 to S4 are untouched. The shortness
     is itself the finding of section 7: the forced sink lies low.
2. **`twin_sink` is elementary.**
   - Counterpoint: every prime p >= 5 has a chain p -> a prime of p -+ 2 -> ... that ends at a twin pair; nothing here
     needs the machine.
   - Adjudication: the descent is elementary; I made no literature search for it. What the machine adds is the
     reading: the strikes of K92 to K95 are steps of the reach graph (`strike_step_of`), the twin columns are its only
     end points (`sink_closed`), and the box is the depth-one case of `leg_sink`. That places the box exactly.
3. **The child is the box restated.**
   - Counterpoint: the reach graph's twin columns are the box's twin columns.
   - Adjudication: the box asks for depth one at unboundedly many levels; `leg_sink` holds at every level with no
     depth condition. It is a strictly weaker, unconditional statement, and the gap between them is H(k).
4. **W3, the forced alignment.**
   - Counterpoint: the level pair aligns at every level of every base and no gear blocks it, so by the owner's third
     direction the window is irrelevant.
   - Adjudication: the forced alignment is the legs themselves; its primality is the prime-leg question (C10), and one
     gear divides the legs of one level at most (`gear_one_leg`). Alignment is not what gears block; primality is.
     The unblockable object the kernel now has is the walk's end (`twin_sink`), and its size is open.
5. **W1, one object.**
   - Counterpoint: if the four stops are St(M) at one center and its emptiness is the box, no new object can pass the
     wall.
   - Adjudication: St(M) read all at once is the box. Read one strike at a time, it is a sequence of steps that must
     end at a twin column (`twin_sink`): a different quantifier (one step at a time, at any depth), and it passes
     C23 to C26. What it does not yet do is keep the size.

## 9. Laws (session 135)

- **L96.1 (a strike is a descending step).** A gear q >= 5 dividing a member of column x with q^2 <= 6|x| + 1 is a step
  from x to the column of q, of smaller size; in particular every strike of K92. PROVED: `strike_descends`,
  `strike_descends'`, `strike_step_of`.
- **L96.2 (the sinks).** A twin column reaches only itself, its mirror and 0; the mirror of a twin column is one.
  PROVED: `sink_closed`, `sink_neg`, `prime_dvd_cases`.
- **L96.3 (the twin sink).** Every column x != 0 reaches a twin column y with |y| <= |x|, and |y| < |x| unless x is
  one. PROVED: `down_step`, `twin_sink`, `twin_sink_lt`.
- **L96.4 (every leg tree holds a twin column).** For every base n >= 1 and every level k. PROVED: `leg_sink`.
- **L96.5 (W1).** The four stop objects are St(M), the gears q >= 5 with q | M^2 - 1 and q^2 <= M + 1 at one center,
  all at once; windowFree and levelFree n are its emptiness at unboundedly many window centers and at unboundedly many
  rows; in the reach graph St(M) is the set of out-steps of one column other than 0 and the mirror. WRITTEN, from
  `twin_iff_gears`, `window_eq`, `mirror_prime_steps`, `chain_cd`, `step_iff_dvd`.
- **L96.6 (W3).** Two mirror walks align at y iff the level column lies on the tooth of y (kernel, K64); the
  alignments at every base are the level pair and the unit pair, and no other constant column (WRITTEN); a gear blocks
  the primality of a member, never an alignment (WRITTEN from the definitions).
- **L96.7 (the square law).** A column of depth d >= 2 has a composite member at least the square of the least prime
  whose column has depth d - 1; the least columns of depth 1, 2 are 4 and 142, and depth 3 starts at |x| >= 121,268.
  WRITTEN; computed below 20000 (depths 0, 1, 2: 1423, 17826, 751).

## 10. Open items

- OPEN: the box, levelFree n for every base n >= 1.
- OPEN: SH (section 7), the sink height of a row.
- OPEN: L96.7 in the kernel; whether the depth is unbounded (depth 3 occurs: the check of session 136 finds the first column of depth 3 at 219,363 on prime steps and 125,533 on strike steps).
- OPEN: the forced-alignment statement of W3 for polynomial columns c(X) (needs the irreducibility of the legs as
  polynomials in X).
- OPEN, carried: RC (session 134), recorded as one candidate under fence K95; L95.7 as one kernel theorem; the cube
  converse of R4 (b); the items of sessions 132 and 133.

## 11. Files

- `C:/dev/primes/proofs/LineSK96Sink.lean`: 193 lines, 1 definition, 11 theorems.
- `session135_axioms.txt`: 1281 lines, 0 errors, 0 sorryAx.
- `session135b.py` and `session135b_out.txt`: C1 to C4 and the strike check; legs factored completely, no cap.
