# Session 147, line S: a selection round with the blocked-model filter applied first

Child of S146 (`session146.md`). Written into `unstick_S.md` as Part 5 (sections 16 to 20). Date: 2026-12-14.

## 0. Record point applied

On the S146 node (TREE.md): ST and RZ WRITTEN; RT FALSE AS STATED; the filter rejects RZ (Sh2, Sh4, Sh5); the
partner-chain test reads classes modulo a fixed N_k (Sh2) and is not run.

## 1. The filter first (item 1)

Pass condition (`unstick_S.md` 12.3): the law names an input outside Sh1 to Sh6 and uses it in the step that keeps
every gear up to the square root out of both members of the end (the step that produces the twin pair). On record the
one such input is P1, depth at the end's own level v read with both members below F_v^2 (`regime_prime`,
`regime_twin_iff`, K85).

| open item (session) | converging use, one line | inputs | reaches the twin-producing step? | verdict |
|---|---|---|---|---|
| deepSink / deepFree read through R_k(n) (S144) | a twin column of level >= k in R_k(n) at unboundedly many k gives highSink n | reach by divisibility (Sh4), the twin end's existence (Sh5), its level (Sh2 without ceiling) | no: the tree reaches the end; that the end is twin is taken from the line | reject (Sh2, Sh4, Sh5) |
| covering, part (b) (S145) | B_k(n) > t_k at unboundedly many k | B is a size on the tree (Sh6); the twin column below B exists on the line (Sh5) | no: covering reaches columns, it makes no pair | reject (Sh5, Sh6) |
| the return law RZ (S146) | a column of level < k re-enters level >= k through a class-0 divisor (forced at >= 3^k factors) | classes mod a fixed N_k (Sh2), products (Sh4), the landing's twin-ness (Sh5) | no: the return lands on a deep column, twin or not | reject (Sh2, Sh4, Sh5) |
| the partner chain (S146 proposal) | the final run continues through class-0 divisors of partners | classes mod a fixed N_k (Sh2) | no, read at the fixed level k | reject (Sh2) |
| ST, the stop law (S146) | a stop is a column whose members are minimal zero-sum class sequences | Sh2; the Davenport bound is a statement about a fixed group (Sh4 in kind) | no: a stop is a non-twin end | reject (Sh2) |
| the section 14 selection: R_k(n) read by P1 at the end's own level | own-window deep ends at unboundedly many levels give highSink n and windowFree | P1 | yes, in its statement; but sessions 143 to 146 never used P1 in a step: every end was found twin by factoring, not certified | pass as stated; unused |

One more reading belongs in the table, because it is where P1 and ST meet:
- ST read at the end's own level v, in the end's own window. A member s of depth v with |s| < F_v^2 has no proper
  factor of depth v (`step_down`, K101). So in the window a deep column is a twin column or a stop with no deep step,
  and a member that divides a level-v leg is prime (`regime_prime`). This is P1. Verdict: pass, when the reading is at
  the end's own level v and both members are below F_v^2. The fixed-level class reading of S146 is the same law read
  at the wrong level, and is rejected.

## 2. The step that produces the twin pair at the landings (item 2): theory

The landings are the twin ends of the shortest detours: (34,1) 12; (2,2) 18, 72; (7,2) 18; (8,2) 72; (9,2) 18, 45;
(11,2) 72; and at the 8 level-1 bases where RT fails, 3, 12, 45, 688902, 1860.

- A landing y has level v = v_3(y) >= k. Its members p- = 6y - 1 and p+ = 6y + 1 are = -1 and = +1 mod N_v.
- The walk lands through one member (the return divisor d of S146), which divides a member of the return column. The
  return column has level < k <= v. A level-v tower point m' (6m' = T^v(6n')) has level >= v (`level_six`, K54), so
  **the return column is never a level-v tower point**: the walk never hands the landing member to a level-v leg.
  The same holds for every column of level < v on the walk.
- regime_twin_iff asks each member to divide a level-v leg of some base. For a prime member q = +-1 mod 3^(v+1) the
  bases exist (`deep_row`, K85), as classes of n' modulo q; for a member with a shallow factor they do not
  (`leg_class`). In the window, a member under a level-v leg is prime (`regime_prime`), and a deep member is under a
  leg iff its class sequence at level v is (0), one factor (`step_down`).
- What would put the second member under a leg, in the construction's own terms: the two members of y are carried by
  the two legs of one level-v tower point m' exactly when m' = y or -y modulo 36y^2 - 1 (`tooth_law`, K64: both
  members on the double tooth of y). Nothing in the walk produces such a tower point: the walk's columns of level >= v
  are the leg column, its deep descendants and the landing, and none of them is checked to lie on y's double tooth.

## 3. The shadow (item 3)

Prediction for item 2 (section 5): no landing has a certificate base that is the tree's own base or the base of a
column on the walk. If so, no on-record input passes for the step of item 2, and the shadow is this:

- **Object the blocker outlines:** the neighbour map p -> p + 2 read against the tower. The tower carries a deep prime
  p on some leg (deep_row), and it carries a whole set of bases for p; it carries nothing that moves from p to p + 2.
  The pair (p, p + 2) is certified only when both are under legs, and the two sets of bases are independent (one class
  set mod p, one mod p + 2, joined only by CRT, which is a residue).
- **Idea 16a. The shared centre: one factored number certifies both members.** The two members of y share the centre
  6y: p+ - 1 = 6y = p- + 1. P1 uses the factor 2 * 3^(v+1) of 6y for both members at once (one a Pocklington
  certificate on p+ - 1, the other a Lucas certificate on p- + 1, both from the same tower element of order
  2 * 3^(v+1)). The input is the factored part of the centre and the size of that part against the members: a size
  comparison of a known factorization with an archimedean bound, not a residue.
  - (i) The cube-root window. Brillhart-Lehmer-Selfridge certifies N when the factored part F of N - 1 exceeds
    N^(1/3), with one extra test on the representation of N in base F. Read for the pair: both members certified when
    2 * 3^(v+1) > (6y)^(1/3), with the BLS side test for each member. Counts if the side test can be read as a law on
    y's offset from the window (a fixed origin, an offset), giving a certified band beyond F_v^2.
  - (ii) The centre's full split. If the cofactor j of 6y = 2 * 3^(v+1) * j is fully factored and every prime of j
    has an element of the right order supplied by the tower or the walk, both members are certified at any size.
    Counts if the walk that lands on y supplies the split of j (the walk factors the members of the columns it
    passes, and the centre of the landing is 6y = the return member's divisor plus or minus 1).
- **Idea 16b. The archimedean coordinate of the tower.** Tower values are 2cosh(3^v theta) with 6n' = 2cosh(theta).
  A column is a level-v tower point iff its angle arccosh(3y) / 3^v is the angle of an integer base: a position, not
  a residue. The neighbour map p -> p + 2 is an archimedean shift of size 2 at the scale of the tower value.
  - (i) For each landing, the real base x_y with T^v(x_y) = 6y, and its offset from the nearest integer multiple of 6:
    counts if the landings sit at offsets that a rule from the tower's dynamics fixes (a fixed origin and offset), and
    fails if the offsets are spread like any column's.
  - (ii) The mirror of the tower point: T^v is odd, so the level-v tower points come in mirror pairs +-m'; the double
    tooth needs m' = y or -y mod 36y^2 - 1. Read the least aligned tower point of each landing as a real number
    against y (its size and offset from y): counts if it lies at a bounded real distance from y in the tower's
    coordinate, i.e. if the alignment has an archimedean origin.
- Families used: neither idea reads the level from a given object ([L]), asks one base to carry both members ([A]) or
  reads the teeth of a fixed prime ([T]); 16a reads the shared centre, 16b the archimedean place.

## 4. The selection (item 4)

**Object: the window landing certified at its own level.** Fix n and k. A window landing of R_k(n) is a column y of
R_k(n) with
- level v = v_3(y) >= k,
- both members below F_v^2 = (2 * 3^(v+1) - 1)^2,
- y reached by a walk of R_k(n).
It is certified when each member divides a level-v leg of some base; then y is a twin column by P1 (`twin_cert`,
`regime_twin_iff`, K85). In the column's own coordinate: a deep column in its own window has no deep step
(`step_down`), so it is a twin column or a stop whose two members each have one shallow factor at least; the
certificate is the reading "each member's class sequence at level v is (0)".

- **Input outside Sh1 to Sh6, and the step it is used in:** P1, in the step that makes y a twin column: each member
  is below F_v^2 and is a divisor of a level-v leg, so each is prime.
- **What it gives, if window landings of R_k(n) are certified at unboundedly many k:** deepSink n k at those k
  (`cover_deep`'s route without covering: y in R_k(n), level >= k), so deepFree n, highSink n (`deep_high`) and twinUnb
  (`high_twin`); and windowFree (the ends are window twins).
- **levelFree n:** the case of a window landing at distance 1 (a row of the leg, k = v). Nothing more.
- **Constraints and how it respects each:**
  - C16, C17: the certificate is the window law itself; the selection uses it at the end's own level, never at k.
  - C21: one base, the levels unbounded.
  - C23 and the filter: the twin-producing step is P1.
  - C27, C28: an end always exists; the selection asks for a window end and its certificate, not existence.
  - C32 (`step_down`): in the window a deep column has no deep step, so a window landing is a twin column or a stop.
    The selection reads which.
  - C33: the landing is reached through any divisor, the keep tree is not needed.
  - S144 6.2: a fixed small column serves only levels k <= v_3(y); the selection needs window landings of growing
    level.
- The selection carries its open part openly: the walk does not supply the certificate's bases (section 2); the
  first test asks whether the walk at least lands in the regime where P1 can act.

## 5. Pre-registration

### 5.1 Statements, each with whether K50-K106 decide it

| id | statement (exact hypothesis) | decided by | breaking instance |
|---|---|---|---|
| WS | For every column z of level >= k with both members below F_k^2: z has no step to a column of level >= k; so z is a twin column or a deep stop. Hence on a shortest walk a final run of level >= k continues past the return column only if that column is outside its level-k window. | K101 `step_down` | a column of level >= k in its level-k window with a proper divisor of a member = +-1 mod N_k |
| LNC | (item 2) No landing has a certificate base equal to the tree's own base at the landing's level v, and no column of level >= v on the walk is a level-v tower point other than the leg column (when v = k); the return column is never a level-v tower point. | the last clause by `level_six` (K54); the rest is not decided | a landing member dividing T^v(6n) -+ 1, or a walk column of level >= v that is a level-v tower point carrying a member of the landing |
| OWL | Window landing law. For every base n and level k at which R_k(n) holds a twin column of level >= k and D_k(n) holds none: some nearest such column (least walk distance from the leg column) lies in its own window at its own level v (both members below F_v^2). | not decided: no law in K50-K106 bounds the size of the nearest deep end | a base whose nearest twin columns of level >= k all lie outside their own windows |

WS is decided (a check). LNC's last clause is decided; the rest is a reading with a structural prediction. OWL is the
open law and the first test of the selection: whether the detours land in the regime where P1 can act.

### 5.2 Predictions

- WS: 0 exceptions (every column of level >= k in its level-k window in the six trees and the level-1 trees); every
  one of the 8 partner tails of S146 starts at a return column outside its level-1 window (n = 851: column 48 has
  member 289 = F_1^2, on the edge, not below it).
- LNC: holds at every landing of the six trees and the 8 bases (prediction: "neither" for every member).
- OWL: holds at the six trees and the 8 bases (primes-ce's landing list has an own-window column at each). Wide, level
  1, bases 1..3000, the hypothesis set (deep twin in R_1(n), none in D_1(n)): FALSE AS STATED at some base. Reason:
  at level 1 the own window holds only the columns y <= 47 of level 1 (twins 3, 12, 30, 33) and y <= 467 of level 2;
  a detour that returns through a large deep prime of a large return column lands outside, and nothing forces a
  small landing to be as near.
- What refutes: an exception to WS is a script error. OWL is refuted by one base of the hypothesis set with no nearest
  landing in its own window.
- Child if OWL is refuted: idea 16a(i), the cube-root window on the shared centre, at the landings outside their own
  window (688902 and 1860 first).

### 5.3 Scorecard (filled after the run)

| id | prediction | result | verdict |
|---|---|---|---|
| WS | 0 exceptions; the 8 tails start outside the level-1 window | 0 exceptions: 98 columns in the 14 gate trees, 31,368 in the 3,000 wide trees; the second clause is ill-formed as written and is read in section 6.1 | as predicted (decided by `step_down`) |
| LNC | "neither" at every landing | neither at all 14 members of the 10 landings; no column of level >= v on any walk except the leg column is a level-v tower point, and the leg column carries no member | as predicted |
| OWL, gate | holds at the 14 bases | holds at all 14 | as predicted |
| OWL, wide | FALSE AS STATED at some base | FALSE at 4 of the 97 bases of the hypothesis set: 232, 354, 2209, 2628 | as predicted: OWL FALSE AS STATED |

### 5.4 Method (`session147a.py`)

Uses the walk functions of `session146a.py` (imported, unchanged). For each landing y (level v): each member's base
classes at level v, S+(q) and S-(q) = {r mod q : T^v(6r) = +1 or -1 mod q}, given by their sizes and least elements;
whether the tree's own base n lies in them; whether any column of the walk is a level-v tower point (6x = T^v(6n')
for an integer n', found by integer inversion of T) and, if so, whether its legs carry a member of y. WS on every column
of level >= k of every tree read. OWL on the gate and on the wide set (level 1, n = 1..3000). Every factorization
complete (sympy, no cap).

## 6. Results (`session147a.py` -> `session147a_out.txt`, `session147a_wide.txt`; `session147b.py` -> `session147b_out.txt`)

Every factorization complete (sympy factorint, no cap). Gate trees and wide trees as in S146 (`session146a.py`
functions, unchanged).

### 6.1 WS

- 98 columns of level >= k inside the level-k window across the 14 gate trees, 31,368 across the 3,000 level-1 trees:
  0 have a step to a column of level >= k. Decided by `step_down` (K101); the count is a check of the script.
- The pre-registered second clause names "a return column outside its level-1 window", but a return column has
  level < k and the window does not apply to it. Read as intended (every column of level >= k after the last return
  and before the landing lies outside its level-k window), it holds at all 8 tails:
  - 368: 25548. 520: 3420. 746: 60 (members 359, 361), or no such column (7240 -> 20 -> 3).
  - 840: 14679. 1451: 111, or none. 1600: none. 2224: 399744, or none.
  - 851: 48, with members 287 = 7 * 41 and 289 = 17^2 = F_1^2. It sits on the edge, not below it, and it steps to 3
    through 17.
  - Each of these columns is above the window or on its edge.

### 6.2 LNC: the landings read by regime_twin_iff at their own level v

S+(q) and S-(q) are the classes r mod q with T^v(6r) = +1 or -1 mod q. Members, in full:

| landing (level) | member | S+ (size; least) | S- (size; least) | own base in S+ or S-? |
|---|---|---|---|---|
| 3 (1) | 17 | 3; 9, 12, 13 | 3; 4, 5, 8 | no at 368, 520, 746, 851, 1451, 1600, 2224 |
| 3 (1) | 19 | 3; 2, 8, 9 | 3; 10, 11, 17 | no at the same 7 bases |
| 12 (1) | 71 | 3; 5, 16, 50 | 3; 21, 55, 66 | no at 34, 368, 520, 1451 |
| 12 (1) | 73 | 3; 30, 51, 65 | 3; 8, 22, 43 | no at 34, 368, 520, 1451 |
| 18 (2) | 107 | 9; 15, 37, 48, 55, 61 | 9; 14, 30, 31, 34, 46 | no at 2, 7, 9 |
| 18 (2) | 109 | 9; 4, 6, 17, 50, 55 | 9; 23, 26, 34, 49, 54 | no at 2, 7, 9 |
| 45 (2) | 269 | 9; 20, 103, 111, 139, 146 | 9; 27, 31, 80, 112, 123 | no at 9, 840 |
| 45 (2) | 271 | 9; 61, 66, 77, 95, 97 | 9; 37, 40, 156, 163, 174 | no at 9, 840 |
| 72 (2) | 431 | 9; 83, 106, 126, 139, 157 | 9; 36, 121, 209, 245, 274 | no at 2, 8, 11 |
| 72 (2) | 433 | 9; 48, 133, 223, 240, 252 | 9; 66, 112, 128, 157, 181 | no at 2, 8, 11 |
| 1860 (1) | 11159 | 3; 3566, 7926, 10826 | 3; 333, 3233, 7593 | no at 2224 |
| 1860 (1) | 11161 | 3; 6147, 7180, 8995 | 3; 2166, 3981, 5014 | no at 2224 |
| 688902 (1) | 4133411 | 3; 685936, 1646241, 1801234 | 3; 2332177, 2487170, 3447475 | no at 1600 |
| 688902 (1) | 4133413 | 3; 287430, 1699162, 2146821 | 3; 1986592, 2434251, 3845983 | no at 1600 |

Columns on the walks:
- The only level-v tower point on any shortest walk is the leg column itself, at bases with v = k. It carries no
  member of its landing.
- At (840, 1), the landing 45 has level 2 and the leg column has level 1, so no walk column is a level-2 tower point.
- Every other column of level >= v on a walk is not a tower point at level v. Examples: 3564 at (34, 1); 15232581 at
  (2, 2); 240147 at (9, 2); 3420, 25548 and 399744 at level 1.

**Answer to item 2: every member is "neither".**
- The bases that carry a landing member are classes modulo that member: 3^v of them on each side.
- None of these is the tree's own base, and none is the base of a column on the walk.

### 6.3 OWL

- Gate: holds at all 14 bases. Every nearest landing is in its own window, except one landing at each of (1600, 1)
  and (2224, 1): 688902 and 1860 are outside, while 3 is a nearest landing at the same distance and is inside.
- Wide, level 1, n = 1..3000: the hypothesis set is the 97 bases of S146. OWL holds at 93 and is FALSE at 4.

| n | legs (class at level 1) | nearest landings (distance 3) | own-window landing in R_1(n) |
|---|---|---|---|
| 232 | 2697224111 prime; 2697224113 = 37 * 53 * 1375433 | 192 (1151, 1153), out | none: R_1(232) has 13 columns and 192 is its only twin column of level >= 1 |
| 354 | 9582156251 prime; 9582156253 = 53 * 89 * 2031409 | 612 (3671, 3673; level 2), 1668 (10007, 10009), out | 3 and 12, at distance 4 |
| 2209 | 2328310471301 prime; 2328310471303 = 53 * 43930386251 | 1871130 (11226779, 11226781), out | 3, at distance 4 |
| 2628 | 3920395017527 = 1408987 * 2782421; 3920395017529 prime | 798 (4787, 4789), out | 3, at distance 4 |

The four out-of-window walks share one shape:
- leg column -> a column of level >= 1 -> a column of level 0 -> the landing.
- The landing is entered through a prime divisor p of a member of the level-0 column. p is of class 0, so it is
  deep at level 1.
- p is the large cofactor of that member, once its small shallow factors are taken out:

| base | level-0 member | split | p |
|---|---|---|---|
| 232 | 275089 | 239 * 1151 | 1151 |
| 354, landing 612 | 18355 | 5 * 3671 | 3671 |
| 354, landing 1668 | 290203 | 29 * 10007 | 10007 |
| 2209 | 3379260479 | 7 * 43 * 11226779 | 11226779 |
| 2628 | 397487 | 83 * 4789 | 4789 |

The size of the landing is set by the size of that cofactor; nothing in the walk bounds it.

## 7. Mechanism

**The base set of one member.**
- Write 6r = u + u^-1, with u in F_q or in the norm-1 subgroup of F_{q^2}. Then T^v(6r) = u^(3^v) + u^(-3^v).
- The value is +1 iff u^(3^v) is a primitive 6th root of unity, so u has order 2 * 3^(v+1). The value is -1 iff
  u^(3^v) is a primitive cube root, so u has order 3^(v+1).
- For a prime q >= 5 with q = e mod 3^(v+1) (e = +-1), the cyclic group of order q - e holds phi(2 * 3^(v+1)) =
  2 * 3^v elements of the first order and 2 * 3^v of the second. The other group, of order q + e, holds none, since
  q + e = 2e mod 3 is prime to 3.
- Pairing u with u^-1 gives exactly 3^v classes in S+(q) and 3^v in S-(q).
- Law BS, WRITTEN (this proof; not in the kernel). Checked at all 14 members of section 6.2, 0 exceptions.
- K85 `deep_row` gives existence only. A member with a shallow prime factor has empty base sets (`leg_class`).
- In the u-coordinate, S+(q) and S-(q) are the elements of exact order 2 * 3^(v+1) and 3^(v+1), taken up to
  inversion.
- Prior art: roots of Chebyshev-Dickson polynomials over finite fields.

**What would put the second member under a leg once the first is there.**
- S(p-) and S(p+) are sets of residues modulo two different primes. Each is non-empty iff its member is prime
  (window: `regime_prime`; out of window: `leg_class` and BS).
- The one link between the two members is the shared centre: p+ - p- = 2, both around 6y.
- A single tower point carries both members iff it lies on y's double tooth, m' = +-y mod 36y^2 - 1 (`tooth_law`, K64).
- The walk supplies neither link:
  - It lands through one member, the divisor d of a member of the return column.
  - The return column has level < k <= v, so it is never a level-v tower point (`level_six`, K54).
  - The columns of level >= v on the walk are not level-v tower points (section 6.2).
- In the construction's own terms, then: once the first member is under a leg, the second member is under a leg iff
  it is prime. The two certificates are independent; they are joined only through the centre 6y. This is the open
  statement read at one column.

**Why OWL fails.**
- The landing member is a cofactor of a member of a level-0 column, and the walk does not bound its size.
- The level-1 window holds only the columns y <= 47 of level 1 (twin columns 3, 12, 30, 33) and y <= 467 of level 2.
- A walk can reach a deep twin through a large deep cofactor three steps before it reaches a small one. At 232 it never
  reaches a small one at all.

## 8. Filter, counterpoints and adjudications

**Filter verdicts.**
- OWL, BS and LNC read residues (Sh1, Sh2), products (Sh4) and the twin end's existence (Sh5). Reject.
- The selection itself (section 4) passes in its statement (P1), but its first law is FALSE AS STATED.

**Adjudication 1. OWL FALSE AS STATED.**
- Counterpoint: OWL asked for the nearest landing, but the selection needs only some own-window landing of R_k(n), at
  unboundedly many k.
- Adjudication: the weaker statement "R_1(n) holds an own-window twin column of level >= 1 whenever it holds a twin
  column of level >= 1" is FALSE AS STATED at n = 232. R_1(232) has 13 columns; its one deep twin is 192 (1151, 1153),
  above F_1^2 = 289.
- At 354, 2209 and 2628 an own-window landing (3, and also 12 at 354) lies one step further, at distance 4.
- OWL stands FALSE AS STATED. Both statements are refuted at k = 1 only.

**Adjudication 2. Level 1 as the smallest window.**
- Counterpoint: the window grows as F_k^2, about 4 * 9^(k+1), and all five level-2 trees of the gate hold OWL.
- Adjudication: OWL was stated for every k, so one level-1 base refutes it as stated.
- The level-k statement with k >= 2 is OPEN. Level 2 is the brief's ceiling, and the five complete level-2 trees all
  hold.
- The next test does not wait on it: the certificate must reach past F_v^2 (child 16a).

**Adjudication 3. LNC as a verdict on item 2.**
- Counterpoint: "neither" is read on the shortest walks only. A longer walk might pass a level-v tower point that
  carries a member.
- Adjudication: holds as a reading.
- No law in K50 to K106 puts a walk column on y's double tooth. The step "second member under a leg" is the primality
  of that member, whatever walk is read.

## 9. What it gives for deepFree n, levelFree n and twinUnb

- deepFree n: nothing new. The window landing law that would have let P1 act at the landing is FALSE AS STATED at
  level 1. Where it holds, P1 certifies a landing whose two members are already known to be prime, and the walk
  supplies neither certificate.
- levelFree n: unchanged.
- twinUnb: unchanged.
- What moved: the twin-producing step at a landing is now located exactly. It is the passage from S(p-) non-empty to
  S(p+) non-empty, across the shared centre 6y.

## 10. Laws

The names WL and NC are taken in the law register (the lander chain; the step lemma), so this session's laws are OWL,
OWL- and LNC.

| law | statement | status |
|---|---|---|
| WS | a column of level >= k with both members below F_k^2 has no step to a column of level >= k | PROVED (`step_down`, K101); checked on 98 gate columns and 31,368 wide columns, 0 exceptions |
| BS | for a prime q >= 5 with q = +-1 mod 3^(v+1): exactly 3^v classes r mod q have T^v(6r) = 1 mod q, and exactly 3^v have T^v(6r) = -1 mod q | WRITTEN (section 7); checked at 14 members, 0 exceptions |
| LNC | at the 10 landings of the 14 gate bases, no member is carried by the tree's own base or by a column of the walk | MEASURED (14 bases, 0 exceptions); its clause on the return column is PROVED (`level_six`, K54) |
| OWL | a nearest twin column of level >= k in R_k(n) lies in its own window, wherever D_k(n) holds none | FALSE AS STATED: n = 232, 354, 2209, 2628 at k = 1 |
| OWL- | R_k(n) holds an own-window twin column of level >= k whenever it holds a twin column of level >= k | FALSE AS STATED: n = 232 at k = 1 |

## 11. Open items

- **Next test, child 16a(i): the cube-root window on the shared centre.**
  - Statement: a column y of level v with members p-, p+ is a twin column iff each member passes the BLS test, using
    the tower-supplied factor F = 2 * 3^(v+1) of p+ - 1 and of p- + 1, in the band F_v^2 <= p+ < F^3.
  - The landings outside their own window come first: 192, 612, 798, 1668, 1860, 688902, 1871130.
  - Pre-register: the side condition of the BLS test, read as a law on y's offset from the window edge.
  - The next law is still not decided by K50 to K106.
- OWL at k = 2: OPEN, on the five complete level-2 trees (all hold). No higher level under the brief's limits.
- Idea 16b (the archimedean coordinate of the tower) is not yet tested.

## 12. Files

- `session147a.py`: landings, base classes, tower points on walks, WS, OWL.
  - Outputs: `session147a_out.txt` (15 kB), `session147a_wide.txt` (5 kB).
- `session147b.py`: the four OWL failures in full. Output: `session147b_out.txt` (4 kB).
- No kernel file: no new general step is proved in the kernel. BS is written, and WS is K101.
