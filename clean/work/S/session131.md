# Session 131, line S: the blocker of a set of centers

Parent: session 130 (`session130.md`). Sessions 127 to 130 each stopped on an existence statement (constraints C19 to
C22). This session reads those stop objects from the blocker side: what a set of centers must satisfy to be blocked
from some point on, and which law of the construction forbids that.

## 0. Record points from the check of session 130

- The peer rebuilt LineSK91Floor.lean (exit 0, 144 lines, 7 theorems, 2 definitions) and the audit through K91 (1147
  lines, 0 errors). It reproduced the floor primes, the 21 of 96 pairs with none, the 47 of 75 cofactors and N2 with
  3371 pairs.
- **The C4 result line was corrected in `session130.md`.**
  - The 34 counted triples (base, level, prime). At level 1, bases 8 and 9 have both 17 and 19 as rows, and 19 is not
    the least.
  - Counted per pair (base, level), there are 32, and in all 32 a same-scale floor prime is the least window row.
  - C4 as pre-registered holds.
- **The higher-scale list now includes (3, 1, 53, 2).** That is base 3, level 1, prime 53, scale 2.
- **The floor-prime convention is now stated.** "11 floor primes" counts scales 0..8, with 5 and 7 at scale 0. Scales
  1..8 have 9.

## 1. Definitions

- A **center** is M = 6m with m >= 1. Its **members** are M - 1 and M + 1.
- A **gear** is a prime q >= 5.
- q **strikes** M when q | M - 1 or q | M + 1, and q^2 <= M + 1.
- The **blocker** of M is the least gear that strikes it.
- A center has no blocker iff both members are prime. If a member is composite, it has a gear factor q with
  q^2 <= M + 1. If q strikes M and divides a prime member, then the member is q, and q^2 <= q + 2 fails for q >= 5.
- A set C of centers is **blocked from N on** when every center of C above N has a blocker. It is **blocked by G**
  when every center of C above N is struck by a gear of G.
- The four kinds of sets:
  - the **line** (all centers, or all with 3^j | m);
  - the **ray of w** (6 * 3^j * w, j >= 0);
  - the **tower of n** (T^j(6n), j >= 1);
  - the **window columns of scale j** (6 * 3^j * w < F_j^2).

## 2. Pre-registration

### 2.1 Theory

There are two mechanisms, one for each side of a blocked set.

- **Multiples of a gear product escape it.** If every gear of G divides M, then no gear of G divides M - 1 or M + 1.
  - On the line, the multiples of 6 * 3^j * P (P the product of G) form an arithmetic progression.
  - The progression -1 mod 6 * 3^j * P holds infinitely many primes (Dirichlet). So the line has centers with one
    member prime that G does not strike, above every N.
- **One gear serves one level of a tower** (`row_once`, K90). A finite G divides tower legs at no more than |G| levels.
- **On a ray, a gear strikes on periodic scales.** The scales are a periodic set of j:
  - 6 * 3^j * w = +-1 mod q depends on j mod ord_q(3) and on w mod q;
  - for q | w it never holds.
  - So a finite G blocks the ray of w from some scale on iff it covers one full period of scales, and that depends only
    on w mod P. The class w = 0 mod P is never blocked.
- **The converging question.** Every law above is a law modulo finitely many gears at a time. A set of centers can
  satisfy every such law and still be blocked. Two examples:
  - the centers whose member M + 1 is composite;
  - the centers M = q^2 - 1 with q a gear.

  So no law of this kind forbids blocking. The object that stops the converging question is the strike by gears
  that grow with M, up to sqrt(M + 1).

### 2.2 Statements, with what K50-K91 decide first

| id | statement | K50-K91 | prediction |
|---|---|---|---|
| B1 | for every finite G, depth j and bound N: a center 6 * 3^j * w > N with M - 1 prime and no gear of G dividing M + 1; same with the members exchanged | not decided (no Dirichlet step in line S) | PROVED in the kernel with Mathlib `Nat.forall_exists_prime_gt_and_zmodEq`. The center is a multiple of 6 * 3^j * P, so no gear of G divides either member |
| B2 | for every base n and finite G, the gears of G divide legs at no more than \|G\| levels; so no finite G blocks a tower | decided per gear by `row_once` (K90); the list form is not stated | PROVED: the list form, and the tower not blocked by G from any N |
| B3 | G blocks the ray of w from some scale on iff G covers every scale class mod a common period L of 3 mod the gears; the blocked w form a union of classes mod P, never all of them | decided for one instance by `ray_cover` (K88); not in general | PROVED: period and class invariance, blocked-from-some-scale iff blocked-from-scale-0 (for the divisibility part), and w = 0 mod P never struck |
| B4 | if the line is blocked from N on, then for every finite G the centers above N with blocker outside G are unbounded and include centers with one member prime; so the blockers are infinitely many | not decided | PROVED (from B1) |

### 2.3 Computed predictions (Part 2), G = {5, 7, 13, 73}, each able to fail

- **P1.** Ray of w = 401, scales 0..24. The set of gears of G dividing a member, by j mod 6:
  - 0: {5, 13}; 1: {7}; 2: {5}; 3: {13}; 4: {5, 7}; 5: {73};
  - the strike-set word has period 6;
  - every scale is struck, and q^2 <= M + 1 holds at every scale where q divides.

  Derivation: 6 * 401 = 2406 is 1 mod 5, 5 mod 7, 1 mod 13 and -3 mod 73. The orders of 3 are 4, 6, 3 and 12 mod
  5, 7, 13 and 73, and 3^6 = -1 mod 73.
- **P2.** Towers of n = 1..12, levels 1..30, modulo each gear of G:
  - 5, 7 and 13 divide a leg at no level >= 1, by `gate_depth`: 9 divides none of 4, 6, 8, 12, 14;
  - 73 divides a leg at level 1 at most, since 72 = 8 * 9;
  - each gear appears at no more than one level per base.
  - The number of bases 1..12 with 73 at level 1 is 0 to 3. This can fail.
- **P3.** Centers M = 6 * 33215 * t, t = 1..12:
  - no gear of G strikes any of them;
  - the blockers are gears >= 11;
  - blocker 11 at t = 4 and 7 (M = 3t mod 11), 17 at t = 1 (M = -t mod 17), 23 at t = 9 (M = -5t mod 23).
  - The number with no blocker is 0 to 3. Heuristic 1. This can fail.
- **P4.** The first 5 such centers with M - 1 prime each have a blocker that is a gear outside G, dividing M + 1, or
  no blocker.

### 2.4 Scorecard

| id | prediction | result |
|---|---|---|
| B1 | PROVED (Dirichlet, multiples of 6 * 3^j * P) | PROVED: `line_escape`, `line_unblocked` |
| B2 | PROVED (row_once, list form) | PROVED: `tower_levels`, `tower_unblocked` |
| B3 | PROVED (period, class, zero class) | PROVED: `ray_period`, `ray_period_mul`, `ray_class`, `period_exists`, `ray_zero_free`, `ray_unblocked`, `ray_blocked_iff` |
| B4 | PROVED (from B1) | PROVED: `blocker_outside` |
| P1 | word as above, period 6, every scale struck | held: word as predicted at all 25 scales, period 6, 0 scales unstruck, size condition at every scale |
| P2 | 5, 7, 13 never at level >= 1; 73 only at level 1; 0 to 3 bases | held: 5, 7, 13 at no level in 1..30 for any base; 73 at level 1 for base 8 only (1 base) |
| P3 | no strike by G; blockers 11 (t = 4, 7), 17 (t = 1), 23 (t = 9); 0 to 3 with none | held: 0 strikes by G; the four named blockers as predicted; 0 of 12 with none |
| P4 | blockers outside G, on M + 1 | held: t = 1, 3, 7 blocked by 17, 547, 11 on M + 1; t = 13 and 19 have no blocker (twin centers 2590770 and 3786510) |

## 3. Results

### 3.1 Kernel: LineSK92Block

The file imports LineSK91Floor and Mathlib `Mathlib.NumberTheory.LSeries.PrimesInAP` (primes in an arithmetic
progression).
- It has 287 lines, 6 definitions (`strikes`, `blockedBy`, `blockedFrom`, `lineAt`, `rayOf`, `towerOf`) and 16 theorems.
- The first build failed on two lines: an implicit prime argument for `Nat.coprime_primes`, and a cast of a list sum.
  The second build was clean.
- The audit through K92 has 1163 lines, 0 errors and 0 sorryAx.
  - 12 of the new theorems use the three standard axioms.
  - 4 use only propext and Quot.sound: `list_mem_le_sum`, `ray_period`, `ray_period_mul` and `ray_class`.

| statement | theorems |
|---|---|
| tools | `int_escape`, `nat_escape`: a modulus dividing the center divides neither member |
| B1 | `line_escape`: for a finite list G of moduli >= 2, a depth j, a bound N and s = +-1, there is w >= 1 with 6 * 3^j * w > N, 6 * 3^j * w - s prime, and no modulus of G dividing either member. `line_unblocked`: no such G blocks the line at depth j from any N |
| B2 | `tower_levels`: the moduli of G divide the legs of the tower of n at the levels of one list of length <= \|G\|. `tower_unblocked`: no finite gear list blocks the tower of a base n >= 1 |
| B3 | `ray_period`, `ray_period_mul`: q \| 3^L - 1 makes divisibility at scale j + L * k equal to divisibility at scale j. `ray_class`: it depends on w mod q. `period_exists`: a common L >= 1 exists for a list of gears. `ray_zero_free`, `ray_unblocked`: w = 0 mod every gear is never struck. `ray_blocked_iff`: G blocks the ray of w >= 1 from some N on iff G divides a member at every scale |
| B4 | `blocker_outside`: if the line at depth j is blocked from N on, then above every N' there is a center with M - 1 prime whose striking gear lies outside G and divides M + 1 |

### 3.2 The decisions

- **B1. PROVED.**
  - Mechanism: a gear that divides the center divides neither member. The multiples of 6 * 3^j * P (P the product of
    G) are such centers.
  - The members of one of them are -1 and +1 modulo P. The progression p = -1 mod 6 * 3^j * P contains primes above
    every bound.
  - Prior art: Dirichlet 1837, used through Mathlib.
  - So no finite gear set blocks the line at any depth, even on the centers with one member prime.
- **B2. PROVED.**
  - Each gear divides legs of one base at one level at most (`row_once`). A list of |G| gears therefore covers at most
    |G| levels.
  - The tower grows (`tc_grow`), so it has centers above every N at levels no gear of G touches.
- **B3. PROVED.**
  - The exact condition: G blocks the ray of w from some center on iff for every scale j some gear of G divides
    6 * 3^j * w - 1 or 6 * 3^j * w + 1 (`ray_blocked_iff`). The size condition q^2 <= M + 1 holds from the bound
    sum q^2 on.
  - By `ray_period_mul` that is a condition on one period of scales, with L a common period of 3 modulo the gears. By
    `ray_class` it is a condition on w mod each gear, so the blocked w form a union of classes mod P.
  - The class w = 0 mod P is never blocked (`ray_unblocked`), so the union is never every class.
- **B4. PROVED.**
  - If the line is blocked from N on, then for every finite G the centers of `line_escape` (M - 1 prime, no gear of G
    on either member) have blockers outside G.
  - Their blocker divides M + 1, because a gear striking a prime member would equal it and fail q^2 <= q + 2.
  - They lie above every bound. So the blockers are infinitely many gears.

### 3.3 The four stop objects negated as blocked statements

| object | negation, as "blocked from some point on" | set of centers | gears allowed as blockers |
|---|---|---|---|
| C19 (a ray no finite gear set covers carries a twin center at unboundedly many scales) | the ray of w is blocked from scale J on | 6 * 3^j * w, j >= J | gears with q^2 <= 6 * 3^j * w + 1. By `ray_blocked_iff` and the uncovered hypothesis, no finite list does it, so infinitely many gears, each striking on at most two classes of j mod ord_q(3) |
| C20 (deep twins below F_j^2 at unboundedly many scales, windowFree) | the window columns of every scale j >= J are blocked | 6 * 3^j * w < F_j^2 | gears q <= F_j. The window bound gives q^2 <= M + 1 < F_j^2. Every one of them is below the floor, where depth does not reach a window column |
| C21 (certFree n: twin columns on the legs of n at unboundedly many levels) | from level J on, at every level k, every prime p < F_k^2 dividing a leg of n has a partner member that is struck | the centers 6\|y\| whose member 1 - 6y is +-p for a window row p of n (the partner member is 1 + 6y) | gears q < F_k (`colOpen` fails), on the partner member only, since the row member is prime |
| C22 (Loc(n) unbounded) | from level J on, no gear in [F_k, F_k^2) divides a leg of n (session 132: this is a statement about where the leg factors lie, not a blocked statement; a level with both legs prime satisfies it and has no blocker) | the tower of n at levels k >= J | on the legs, only gears >= F_k^2 (`prime_floor` already removes the gears below F_k); every gear acts at one level (`row_once`) |

### 3.4 Part 2 (session131b_out.txt, in full)

**Ray of w = 401, scales 0..24.** Gears of G dividing a member, and the blocker (least gear):

| j | j mod 6 | G-gears | blocker |
|---|---|---|---|
| 0 | 0 | 5, 13 | 5 |
| 1 | 1 | 7 | 7 |
| 2 | 2 | 5 | 5 |
| 3 | 3 | 13 | 13 |
| 4 | 4 | 5, 7 | 5 |
| 5 | 5 | 73 | 73 |
| 6 | 0 | 5, 13 | 5 |
| 7 | 1 | 7 | 7 |
| 8 | 2 | 5 | 5 |
| 9 | 3 | 13 | 11 |
| 10 | 4 | 5, 7 | 5 |
| 11 | 5 | 73 | 31 |
| 12 | 0 | 5, 13 | 5 |
| 13 | 1 | 7 | 7 |
| 14 | 2 | 5 | 5 |
| 15 | 3 | 13 | 13 |
| 16 | 4 | 5, 7 | 5 |
| 17 | 5 | 73 | 61 |
| 18 | 0 | 5, 13 | 5 |
| 19 | 1 | 7 | 7 |
| 20 | 2 | 5 | 5 |
| 21 | 3 | 13 | 13 |
| 22 | 4 | 5, 7 | 5 |
| 23 | 5 | 73 | 73 |
| 24 | 0 | 5, 13 | 5 |

The strike-set word has period 6, every scale is struck by G, and q^2 <= M + 1 holds at every strike. At scales 9, 11
and 17 a smaller gear outside G (11, 31, 61) comes first, so the blocker is not always the G-gear.

**Towers mod G.** For bases 1..12 and levels 1..30:
- 5, 7 and 13 divide no leg at any level;
- 73 divides a leg at level 1 for base 8 only, and at no other level or base.

This is the cap of `gate_depth`: 3^(k+1) must divide q -+ 1, and 9 divides none of 4, 6, 8, 12, 14.

**The line, M = 6 * 33215 * t.**

| t | M | M - 1 | M + 1 | G-gears | blocker |
|---|---|---|---|---|---|
| 1 | 199290 | 199289 | 17 * 19 * 617 | none | 17 |
| 2 | 398580 | 211 * 1889 | 398581 | none | 211 |
| 3 | 597870 | 597869 | 547 * 1093 | none | 547 |
| 4 | 797160 | 11 * 72469 | 797161 | none | 11 |
| 5 | 996450 | 151 * 6599 | 59 * 16889 | none | 59 |
| 6 | 1195740 | 101 * 11839 | 1195741 | none | 101 |
| 7 | 1395030 | 1395029 | 11 * 31 * 4091 | none | 11 |
| 8 | 1594320 | 359 * 4441 | 197 * 8093 | none | 197 |
| 9 | 1793610 | 23 * 77983 | 1793611 | none | 23 |
| 10 | 1992900 | 71 * 28069 | 991 * 2011 | none | 71 |
| 11 | 2192190 | 967 * 2267 | 157 * 13963 | none | 157 |
| 12 | 2391480 | 83 * 28813 | 457 * 5233 | none | 83 |

Factorizations are complete (sympy `factorint`). 0 of 12 have no blocker.

The first 5 centers 6 * 33215 * t with M - 1 prime:
- t = 1: blocker 17, on M + 1;
- t = 3: blocker 547, on M + 1;
- t = 7: blocker 11, on M + 1;
- t = 13 (M = 2590770) and t = 19 (M = 3786510): no blocker. These are twin centers on the multiples of the product of
  G, the progression of `line_escape`.

## 4. Mechanism and the unstick reading (Part 3)

### C19: the rays no finite gear set covers

- **Object.** A ray 6 * 3^j * w such that no finite gear set divides a member at every scale. Does it carry centers
  with both members prime?
- **Tried.**
  - `aligned_iff`: a twin center on the ray is one congruence (M^2 - 1) | T^k(X) - M.
  - `ray_cover`: a finite covering exists for w = 401 mod 33215.
  - R2: rays 1, 3 and 7 are not covered at L <= 360.
- **Why it stopped.** The congruence form and the covering are both finite-gear statements. An uncovered ray passes
  every finite-gear test, and the twin question on it is the line's question on a sparse set.
- **Blocker reading.** If the ray fails from scale J on, then infinitely many gears block it.
  - Each gear q strikes the ray on at most two classes of j mod ord_q(3) (`ray_period`, `ray_class`).
  - A gear can strike scale j only once 6 * 3^j * w + 1 >= q^2.
  - The kernel says what each gear does. It says nothing about how infinitely many period sets with growing moduli
    tile the scales.
- **Idea 1: the two-teeth law per gear.**
  - Way a: prove in the kernel that q strikes the ray at exactly 0 or 2 classes mod ord_q(3) when ord_q(3) is even,
    and at 0 or 1 when it is odd.
  - Way b: write the strike set of every gear up to a bound as a bit mask over the scales. An OR of masks that leaves
    a column 0 below 3^(j/2) would be a twin center candidate.
  - What counts: an exact tooth count per gear, and a rule for which ord_q(3) can share a scale.
- **Idea 2: the order tower of 3.**
  - Gears with ord_q(3) = d come from the primitive divisors of 3^d - 1. So the blockers of a ray are organised by the
    divisors of 3^d - 1, a Lucas-type sequence again (as in C22).
  - Way a: state the strike classes of all primitive divisors of 3^d - 1 at once (they strike scales j with
    3^j = +-(6w)^(-1) mod q).
  - Way b: relate covering of the ray to the factorisation of 3^d - 1 for d | L.
  - What counts: a law placing a scale outside every gear of order <= D.

### C20: the fibre of a window center

- **Object.** At scale j, the window centers 6 * 3^j * w < F_j^2 whose members are both deep. Below F_j^2, deep
  members are prime (`gear_free_prime`, `window_deep`).
- **Tried.** `tower_deep`: every leg is deep. `window_tower`: exact tower values reach the window only at scale 1.
  Congruence transport: tower values only modulo M^2 - 1.
- **Why it stopped.** Depth is supplied at every prime separately. The coupling of the two members of one window
  center is not.
- **Blocker reading.**
  - The window of scale j blocked means every window center is struck by a gear q <= F_j.
  - Gears below the floor are free to act on window columns, since depth does not reach a window column.
  - The B1 escape (w a multiple of the gear product) leaves the window: the product of the gears below F_j is far above
    F_j^2 / (6 * 3^j). So the escape cannot be placed in the window, and the window is the one set where the finite-gear
    escape fails by size.
- **Idea 1: transport depth by congruence modulo the gears below the floor only.**
  - Way a: a window center congruent to a tower value modulo every gear q < F_j has both members free of those gears.
    State the class of such w mod each q (two classes per gear, from N2).
  - Way b: compute, per scale, the window columns surviving the gears below F_j, scale by scale with their gear masks.
  - What counts: a column located by its congruences to tower values.
- **Idea 2: the window as a ray of rays.**
  - Way a: the window columns of scale j are the rays of w < 6 * 3^j - 2 at scale j (`window_eq`, K86; corrected in session 132). Apply B3 class by class, and
    determine which w classes mod small gears survive at all scales.
  - Way b: kernel: a w class that no gear below 3^(j/2) covers at scale j.
  - What counts: a w class that stays open at unboundedly many scales.

### C21: W_j(n) and the exchange of quantifiers

- **Object.** One base carrying twin columns on its legs at unboundedly many levels.
- **Tried.** `rows_crt` and `finite_rows` (the Chinese remainder step decides every finite stage), `window_finite`,
  `cert_finite`, `finite_rows_pos`.
- **Why it stopped.** The base given by CRT changes with the number of levels asked for. The limit base exists only if
  one base satisfies all stages at once.
- **Blocker reading.**
  - certFree n fails from level J on when every window row p of n at a level k >= J has its partner member struck by a
    gear below F_k.
  - The blocked set is the partner centers of the window rows of n, and the blockers are gears below the floor F_k
    acting on the partner member only.
  - The kernel: one prime serves one level (`row_once`), any finite set of levels is carried by some base
    (`finite_rows_pos`), and nothing ties the partner's strike to the base.
- **Idea 1: an inverse limit of the CRT bases.**
  - Way a: work 3-adically. The bases carrying a fixed set of rows form a class mod the product of the rows. Ask
    whether nested classes from levels 1..k can be chosen compatibly. That is a König-type step on a finitely
    branching tree, where each level has 2 * 3^k classes per prime.
  - Way b: a kernel lemma that a compatible choice exists when every level has a row prime that avoids the earlier
    moduli.
  - What counts: a base in the inverse limit that is an integer, that is, a class that stabilises.
- **Idea 2: the partner as a mirror walk.**
  - Way a: the partner member of a row p = 1 - 6y is 1 + 6y. Through the mirror laws (K62, K64) it is the leg of a
    mirrored base. Ask whether the mirrored base's tower carries the partner as a row.
  - Way b: compute, for the rows of bases 1..12, whether the partner is a leg factor of a base related by a fixed
    offset.
  - What counts: a map from row to partner that is a construction step.

### C22: the small primitive divisor of the Lucas sequence of eps_n

- **Object.** Primes below F_k^2 at which the point of 6n has order 3^(k+1) or 2 * 3^(k+1), at unboundedly many k.
- **Tried.**
  - N1 to N4 (session 130).
  - The floor primes: each serves one level of a base, and they do not exist at every scale.
  - The cofactor maps (none) and the K84 return (a fixed prime).
- **Why it stopped.** No construction step carries a window row from level k to level k + 1. Two levels need two
  primes and two independent residue conditions.
- **Blocker reading.**
  - Loc(n) bounded means the tower of n from level J on has no leg factor in [F_k, F_k^2).
  - The kernel already removes the gears below F_k (`prime_floor`), and each gear acts at one level (`row_once`).
  - So the tower is blocked only by gears >= F_k^2. That is the one set in K50-K92 with a growing range of excluded
    gears.
- **Idea 1: the window row as the image of a floor prime.**
  - Way a: every prime 6 * 3^k * c +- 1 below F_k^2 with c < F_k^2 / N_k is a candidate. Ask, per base, which c serve
    as the level grows.
  - Way b: kernel: the floor prime of scale m serves levels ceil((m - 1)/2)..m (`floor_window`). Chain floor primes at
    scales m, 2m + 1, ...
  - What counts: a chain covering unboundedly many levels of one base.
- **Idea 2: the order of eps_n as a walk.**
  - Way a: v_3(ord_p(eps_n)) over primes p, as a function of p. Its level sets are the rows.
  - Way b: a cubic reciprocity law for whether eps_n is a cube at a floor prime.
  - What counts: a law for the 3-part at the floor primes.

### What recurs

- In all four, the negation is a set of centers blocked by infinitely many gears, drawn from a range that grows with
  the center: up to sqrt(M + 1) on rays and the line, below F_j on window columns and partners, and [F_k^2, sqrt M) on
  the tower.
- Every blocker law in K50-K92 holds modulo finitely many gears at a time: periodic classes, one level per gear, CRT
  classes, Dirichlet progressions. B1 to B4 show that no finite list blocks the line, a tower, or a ray whose w is 0
  modulo the list.
- The stop objects all sit at the exchange "for every finite gear list" to "the whole growing range at once". This is
  the quantifier exchange of session 129 (C21), now on every set of centers.

## 5. The converging question (Part 4)

**Laws that hold on the line and fail on the ray of 401 mod 33215:**
- **E (finite-gear escape).** For every finite G and N, a center above N with no gear of G dividing a member.
  - Line: PROVED (B1).
  - Ray 401: fails (`ray_cover`).
  - Tower of a base: holds (B2, `tower_unblocked`).
  - Ray no finite set covers: holds. By `ray_blocked_iff`, "uncovered by G" is exactly E for G on that ray.
  - Window columns: at scale j, w = P is a window column once 6 * 3^j * P < F_j^2, so E holds across scales (written).
- **E1 (escape with one member prime).** The center of E with M - 1 prime.
  - Line: PROVED (B1).
  - Ray 401: fails.
  - Tower, uncovered ray, window columns: OPEN on each. It asks for primes on a sparse set.
- **K (class completeness).** For every finite G, the centers above N meet every class of m mod P.
  - Line: holds.
  - Ray 401 and every ray: fails. The values m = 3^j * w meet one coset of the powers of 3.
  - Tower: fails (eventually periodic classes, and one level per gear).
  - Window columns over all scales: holds.

**None of E, E1, K forbids blocking.** Construction (written proof):
- Let B be the centers M whose member M + 1 is composite. B is blocked from 0 on, since every composite member has a
  gear q with q^2 <= M + 1.
- B satisfies E, E1 and K. Let G be a finite gear list with product P, let N be a bound, and pick a gear r not in G.
  - K: for any class a of M mod 6P, the centers M = a mod 6P with M = -1 mod r^2 form a progression. Its centers lie in
    B, in the class a, above every N.
  - E and E1: take the progression M - 1 = -1 mod 6 * 3^j * P and M - 1 = -2 mod r^2. Its residue is a unit, since r
    is odd and prime to 6P, so by Dirichlet it holds primes M - 1 above every N.
  - For those centers, M + 1 is divisible by r^2, so M is in B. P divides M, so no gear of G divides a member, and
    M - 1 is prime.
- So B and the line cannot be told apart modulo any finite set of gears, and B is blocked.

**The exact object that stops it: local indistinguishability.**
- Every law of the construction that speaks about finitely many gears at a time is shared by a blocked set. (Session 132: FALSE AS STATED for B; see section 10 and the repaired form A1 in `session132.md`.)
- A law that forbids blocking must use a gear range that grows with the center.
- K50-K92 hold exactly one growing-range law on centers: depth. (Scope, session 132: this holds for laws that clear every gear below a growing bound. `gate_character` (K61) also acts on every gear at once, without a full range.)
  - `prime_floor`: no gear below F_k divides a level-k leg.
  - `gear_free_prime` / `window_deep`: a deep member below F_j^2 is prime.
  - The depth exclusion reaches sqrt(M + 1) only in the window. There, F_j >= sqrt(M + 1), which is why a deep window
    center is a twin center.
- So the window is not a required condition. It is the one place where the kernel's growing law already reaches the
  square root, and that is why it keeps returning.

**Next test (LI-D):**
- (a) Prove local indistinguishability in the kernel: B satisfies E, E1 and K and is blocked from 0 on. This fixes the
  boundary of every finite-gear law.
- (b) Then test the one growing law on a second coordinate. Decide whether depth at scale j, a property of all gears
  at once, can be carried to a set of centers other than the tower and its window: the partner centers of C21, or the
  rays of C19.
- The prediction for (b): depth is carried only by values of T modulo M^2 - 1 (C20). On a ray it fails at the first
  scale whose center is not such a value. This can fail by exhibiting a ray with depth at two scales.

## 6. Counterpoints and adjudications

1. **B1 uses Dirichlet.**
   - Counterpoint: the brief asks for laws of the construction, and Dirichlet is outside line S.
   - Adjudication: the mechanism is the construction's own. A gear dividing the center misses both members, and the
     multiples of the gear product are a progression. Dirichlet is imported only for the prime in it. B4 needs one
     member prime, and nothing in K50-K91 supplies that.
2. **B3's "union of classes" stated through the moduli.**
   - Counterpoint: the brief asks for classes modulo the product P, and the kernel states invariance gear by gear
     (`ray_class`).
   - Adjudication: invariance under w -> w' with q | w - w' for every q of G is invariance mod P, since the
     condition at each scale asks for some q of G. The written step is one line, and the zero class is in the kernel.
3. **"No law forbids blocking" might seem to close the converging question.**
   - Counterpoint: the brief aims at a converging law.
   - Adjudication: the statement is exact. Laws modulo finitely many gears are shared with the blocked set B, which
     names the next object: a growing-range law. The kernel has one (depth), and the next test carries it to a second
     coordinate. The converging question stands at LI-D, OPEN.
4. **P3's prediction of 0 to 3 centers with no blocker**, against the heuristic 1.
   - Counterpoint: 0 of 12, while the first 5 with M - 1 prime include 2 twin centers.
   - Adjudication: P3 held as pre-registered. The two twin centers lie at t = 13 and 19, outside the 12. They are the
     escape of B1 in action: twin centers on the multiples of the product of G, the set the ray of 401 cannot reach.

## 7. Laws (session 131)

- L92.1 (B1): no finite gear list blocks the line at any depth, even on centers with one member prime. PROVED,
  `line_escape`, `line_unblocked`.
- L92.2 (B2): a gear list G divides tower legs at no more than |G| levels; no finite list blocks a tower. PROVED,
  `tower_levels`, `tower_unblocked`.
- L92.3 (B3): G blocks the ray of w from some center on iff it divides a member at every scale. The condition is
  periodic in j and a class condition on w; w = 0 mod every gear is never blocked. PROVED, `ray_blocked_iff`,
  `ray_period_mul`, `ray_class`, `period_exists`, `ray_unblocked`.
- L92.4 (B4): a blocked line has infinitely many blockers, and above every bound a blocker outside any finite list, on
  M + 1 of a center with M - 1 prime. PROVED, `blocker_outside`.
- L92.5 (local indistinguishability): the composite-member set satisfies E, E1 and K and is blocked from 0 on.
  WRITTEN (proof in section 5, Dirichlet); the kernel form is the next test. Session 132 relabels it from PROVED, the kernel label, and proves the symmetric form A1 in the kernel.

## 8. Open items

- OPEN: the box: levelFree n for every base n >= 1.
- OPEN: LI-D (section 5), the next test.
- OPEN: E1 on a tower, an uncovered ray and window columns.

## 9. Files

- `C:/dev/primes/proofs/LineSK92Block.lean`.
- `session131_axioms.txt`: 1163 lines, 0 errors.
- `session131b.py` and `session131b_out.txt`: the ray, the towers and the line. Factorizations are complete.

## 10. Record notes from the check of session 131 (added in session 132)

- **The sentence of section 5 is FALSE AS STATED for B.** The sentence: every law of the construction that speaks about
  finitely many gears at a time is shared by a blocked set.
  - Instance: `line_escape` with s = -1 is a finite-gear law (a center above N with M + 1 prime and no listed modulus
    on either member). It holds on the line, and it fails on B, which has no center with M + 1 prime.
  - Counterpoint: B was built for E, E1 (M - 1 prime) and K, and it satisfies those three.
  - Adjudication: the sentence is general and B is one-sided, so it is FALSE AS STATED. The symmetric set D (at least
    one member composite) has no such defect. The repaired form, with a definition of the class of laws, is A1 of
    session 132, where it is PROVED in the kernel.
- **The sentence was shown only for E, E1 and K.** A general form needs a definition of the class of laws, and A1
  fixes one: classes modulo a modulus Q, with either member prime.
- **The depth sentence has a scope.** It holds for laws that clear every gear below a growing bound. `gate_character`
  (K61) also acts on every gear at once: a gear q not dividing X^2 - 4 divides a leg of the tower of X only if
  (X^2 - 4 is a square mod q) iff (q = 1 mod 3).
- **The C22 negation is not a blocked statement** (section 3.3), as noted in its row.
- **C20 idea 2:** the window columns are w < 6 * 3^j - 2 (`window_eq`), corrected in section 4.
- **L92.5 is relabelled WRITTEN.**
