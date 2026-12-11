# Session 106, line S: the layer law, and the twin columns whose step row the construction fixes

Parent: session 105 (walks through composite rows; the two legs are one tree, K66). Spawned by its open statement and
next test: the level-2 tree holds nearly every low column, so a reach alone carries no structure; the structure has to
come from where a twin column sits in the tree: which row it is a step of, and whether that row is fixed by the
construction.

Routing note: the brief came from the session primes-ce; primes-e8 is not listed among the live sessions, so the
report goes to the sender, as the peer instructed.

Open statement (from session 105). For every twin base n there is a level k whose one tree (the column m_k closed under
negation and signed divisors) holds a twin column y with |y| > n.

## 1. Pre-registration (written before any computation)

Coordinates as in session 105. Y_k = T^k(6n) = 6 m_k; the leg rows -N_k = 1 - 6 m_k and N'_k = 1 + 6 m_k. A step of a
row d is a signed divisor of its mirror slot 2 - d. Depth of a row: the least number of proper steps (k not 0) on a
path from a leg row (mirror steps cost nothing); the legs have depth 0. A twin column y (|1 - 6y|, |1 + 6y| prime) is
held by the tree when one of its rows is a step of a tree row; its step row is the least-depth tree row it is a step
of. A step row is construction-fixed when it is given by an identity in n and k valid for every n (a polynomial in n
for each level).

Theory.
(a) The construction-fixed rows of the tree are the two legs and the unit row 1. As polynomials in n the legs
Y_k - 1 and Y_k + 1 are the values at x = 6n of the minimal polynomials (up to sign and the substitution x = u + 1/u)
of 2cos(pi/3^(k+1)) and 2cos(2pi/3^(k+1)), irreducible of degree 3^k and primitive (constant term -+1). A signed
polynomial divisor of a leg is then 1 or the leg itself; the mirror slot of a leg is the other leg, of 1 is 1. By
the closure law (K66 `creach_least`) applied to polynomial rows, the polynomial part of the tree is {-N_k, N'_k, 1}.
So a twin column above n with a construction-fixed step row is a twin column one of whose rows divides a leg (depth
0 step row; the twin column itself at depth 0 if it is the top pair, at depth 1 otherwise).
(b) The window law. A prime row q >= 5 of level k (q | Y_k - 1 or q | Y_k + 1) has 3^(k+1) | q - 1 or q + 1 (K59
`gate_depth`), so q >= 3^(k+1) - 1. At every level k with 3^(k+1) >= X + 4 (X = 6n) every prime row of the level lies
above R, and every twin column with a leg as step row lies above R. From that level on the condition "above R" holds
by construction for these twin columns.
(c) The depth-0 statement. By (a) and (b), and K58 `level_row_classify`, a twin column with a construction-fixed step
row exists at some level k >= k0(n) iff some twin member q is a row of a level >= k0(n), iff the order of the root u of
u^2 - 6n u + 1 modulo q is 3^j or 2 * 3^j with j >= k0 + 1. In residues: q is a row of level k for the base n iff
T^k(6n) = 1 or -1 (mod q), iff 6n lies on one of the 2 * 3^k classes mod q that T^k carries to -+1 (the teeth of the
gear q). The base pair is such a pair at level 0 for every n (orders 6 and 3).
(d) The neighbor teeth. For a leg row ps with cofactor c = 1 - 6t: c (ps - 2) = (Y - 1) + 12t (right leg) or
12t - (Y + 1) (left leg) (K62 `mirror_offset(')`). For r coprime to c: r divides the twin partner 2 - ps iff r divides
(Y - 1) + 12t (resp. 12t - (Y + 1)): a tooth on the cofactor column. The construction fixes the tooth's position
modulo r only where it fixes Y modulo r: at the gates (K65) and modulo 3^(k+1) (K58).
(e) The stop object, expected. The construction fixes the legs, their residues modulo 2 * 3^(k+1) and modulo the
gates, and nothing of the order of u modulo a twin member other than the base pair. Expected status: WRITTEN (stop
object: the order of u modulo a twin member, whether it is a pure power of 3 or twice one); the forcing OPEN.

What the kernel already decides (read first).
- K66 `step_iff_dvd`, `leg_rows_reach`: the steps of a leg row are the signed divisors of the other leg. The iff
  form for the leg is not stated.
- K59 `gate_depth`, `gate_column`, `pair_gate_column`: 3^(k+1) | q -+ 1 for a row q of level k, and 3^k divides the
  column of a row of level k. The size bound q >= 3^(k+1) - 1 and the window law are not stated.
- K58 `order_law_N(')`, `level_row_classify`: rows of level k are the primes where u has order 2 * 3^(k+1) or 3^(k+1).
- K62 `mirror_offset(')`: the neighbor identity of (d). The iff form for r coprime to the cofactor is not stated.
- K64 `tooth_column`: a twin column is a row of both legs of level k iff (36y^2 - 1) | m_k - y.
- The polynomial statement (a) is not in the kernel; its integer shadow (a tree whose two top rows have only trivial
  row divisors is the top pair and the unit) is not stated.

Statements.
- L1 (leg steps). (exists k, cwalk [k] m z) iff (1 - 6z) | Y + 1, and (exists k, cwalk [k] (-m) z) iff
  (1 - 6z) | -(Y - 1), for Y = 6m. Kernel: nearly (K66). Prediction: PROVED.
- L2 (top tree shadow). If every row divisor of 1 - 6m is 1 or itself and the same for 1 + 6m, the tree of m is
  {m, -m, 0}; the tree of the unit column 0 is {0}. Kernel: no. Prediction: PROVED. The polynomial reading (a):
  WRITTEN, with the irreducibility as prior art.
- L3 (window law). A prime row q >= 5 of level k has 3^(k+1) <= q + 1; if 3^(k+1) >= X + 4 then X + 2 < q, and a twin
  column y one of whose rows is a prime row of level k has |y| > n (X = 6n). Kernel: divisibility only. Prediction:
  PROVED.
- L4 (neighbor teeth, iff form). Kernel: the identity (K62). Prediction: PROVED.
- L5 (the converging question). Theory (c), (e). Prediction: WRITTEN stop object; forcing OPEN.

Measurement predictions (checks only). Twin bases n <= 300 (55 bases).
Part A, levels 1 and 2 (tree explored by depth from the legs; level 2 stopped at 20000 rows, counts lower bounds):
- A1. Base-levels with a twin column above n whose step row is a leg: level 1 between 5 and 20 of 55; level 2 between
  3 and 20. Share of all above-R twin columns held whose step row is a leg: level 1 <= 30%, level 2 <= 5%.
- A2. Step rows other than the legs whose value is a construction value (an earlier leg, a row of the base pair):
  <= 2% of the step rows.
- A3. Step rows of depth <= 1 have signed residue 1 mod 2 * 3^(k+1): 0 exceptions. At depth >= 2 the share with
  residue 1 is near the share of that class among rows (1/3 at level 1, 1/9 at level 2), within a factor 2. Twin
  columns whose step row is a leg have 3^k | y: 0 exceptions.
- A4. Depth of the step rows of the above-R twin columns: median >= 3 at level 2.
Part B, every level at once, twin pairs (p, p + 2) with p + 2 <= 10^6 (each member q tested at every level k >= 1 with
3^(k+1) <= q + 1, by iterating T modulo q):
- B1 (validation). The members found as rows of level 1 and 2 are exactly the twin members <= 10^6 dividing the level-1
  and level-2 legs (factorizations): 0 mismatches.
- B2. Bases with a twin member above R that is a row of some level >= 1: >= 40 of 55.
- B3. Double teeth (both members of one twin pair rows of the same level, K64 `tooth_column`) above R: <= 3 of 55.
- B4. Bases whose least such level is at or beyond k0(n) (3^(k0+1) >= 6n + 4, the window law level): reported, no
  prediction.

What would refute: an exception in A3 or B1 refutes those laws as checked. A1 above its range at level 2 says the
legs carry twin columns more often than their size suggests, and the child to open is the leg's factor structure. B2
below 40 refutes that count only.

Addendum, registered after Part A and Part B and before B5 was computed. Theory (c) gives the tooth set of a gear q
in its own coordinate: the residues x mod q with T^k(x) = 1 or -1 for some k with 1 <= k <= v - 1, where
v = v_3(q - 1) or v_3(q + 1) (whichever is positive), are the values u + 1/u with the order of u equal to 3^j or 2 * 3^j,
2 <= j <= v; there are sum over j of (phi(3^j) + phi(2 * 3^j)) / 2 = 3^v - 3 of them, 2 * 3^k at level k.
- B5 (tooth count). For every twin member q <= 20000 with v >= 2, the number of residues x mod q with T^k(x) = +-1
  for some 1 <= k <= v - 1, and the number at each level k. Prediction: exactly 3^v - 3, and 2 * 3^k at level k;
  0 exceptions. What would refute: an exception refutes theory (c) as stated.

Scorecard (filled after the run).

| Item | Kernel decides already? | Prediction | Result |
|---|---|---|---|
| L1 leg steps | nearly (K66) | PROVED | PROVED (`leg_step_iff`, `leg_step_iff'`) |
| L2 top tree shadow; polynomial reading | no | PROVED; WRITTEN | PROVED (`unit_row_dvd`, `unit_tree`, `top_tree`); WRITTEN |
| L3 window law | divisibility only (K59) | PROVED | PROVED (`row_size`, `row_above`, `twin_row_above`) |
| L4 neighbor teeth | identity (K62) | PROVED | PROVED (`neighbor_tooth_R`, `neighbor_tooth_L`) |
| L5 forcing of a construction-fixed step row | no | WRITTEN stop object; OPEN | WRITTEN (stop object: the residue of 6n modulo a twin gear against the gear's teeth; `tooth_period` PROVED); forcing OPEN |
| A1 leg step rows | | level 1: 5..20; level 2: 3..20; shares <= 30%, <= 5% | 24 bases (FALSE AS STATED); 26 bases (FALSE AS STATED); shares 24.3%, 0.1% |
| A2 other construction values | | <= 2% | 0 of 81 (level 1), 0 of 26584 (level 2) |
| A3 residues | | 0 exceptions at depth <= 1; depth >= 2 near 1/3, 1/9 | 66 of 66, 237 of 237; 17.1%, 11.5%; 3^k \| y: 0 exceptions |
| A4 depth | | median >= 3 at level 2 | median 4 |
| B1 validation | | 0 mismatches | 0 |
| B2 twin member row above R, some level | | >= 40 of 55 | 45 |
| B3 double teeth above R | | <= 3 of 55 | 1 (base 1, the top pair (197, 199)) |
| B4 least level vs k0(n) | | reported | at or beyond k0 at 3 of 45 (38, 110, 213) |
| B5 tooth count 3^v - 3 | | 0 exceptions | 220 gears, 0 exceptions |

## 2. Setup

- Kernel: `C:/dev/primes/proofs/LineSK67Layer.lean`, importing `LineSK66One`; 11 theorems, built alone on one thread
  (`lake env lean --threads=1 -o`), exit 0, empty log. First build: one error (`leg_step_iff`, a rewrite that needed
  `ring` to close `1 + 6m = 6m + 1`); second build clean; `tooth_period` added and the file rebuilt clean. Name check
  before writing: none of the new names occurs in the kernel. Audit `session106_axioms.txt`: 907 theorems in 70 files,
  0 sorryAx; of the 11 new theorems, 10 rest on propext, Classical.choice and Quot.sound, 1 (`tooth_period`) on
  propext and Quot.sound.
- Script `session106.py` (Part A, Part B; output `session106_out.txt`), `session106b.py` (B5; output
  `session106b_out.txt`). Twin bases n <= 300 (55 bases).
- Part A: 0-1 search from the two leg rows (mirror step depth 0, proper step depth 1), levels 1 and 2; level 1 with
  complete factorizations, level 2 with sympy's search bound 10^7 and a stop at 20000 rows or 30 seconds (36 of 55
  trees stopped; the legs' divisors are the first rows found, so the depth-0 counts are complete, deeper counts are
  lower bounds). Construction values checked: the earlier legs' rows 1 - Y_j, 1 + Y_j (j < k) and the base-pair rows
  1 - 6n, 1 + 6n. Gates: the prime factors >= 5 of the earlier legs.
- Part B: the 8168 twin pairs with p + 2 <= 10^6; of their members, 5458 have 9 | q - 1 or q + 1 and can be rows of a
  level >= 1 (K59). Each is tested at every level 1 <= k <= v_3(q -+ 1) - 1 by iterating T modulo q from 6n.

## 3. Results

### Leg steps, the unit row, the top tree (kernel, K67)

`leg_step_iff`, `leg_step_iff'`: z is a step of the left leg row (column m) iff 1 - 6z divides Y + 1, and of the right
leg row (column -m) iff 1 - 6z divides -(Y - 1). `unit_row_dvd`: a row dividing 1 is the unit row; `unit_tree`: the
tree of the unit column is {0}. `top_tree`: if the only row divisors of 1 - 6m are 1 and itself, and the same for
1 + 6m, the tree of m is {m, -m, 0}.

The construction-fixed rows (WRITTEN). Read over the polynomial ring in n, `top_tree` gives the polynomial part of the
tree of a level: the legs Y_k - 1 and Y_k + 1, as polynomials in n, are irreducible and primitive (prior art below),
so their only signed polynomial divisors are 1 and themselves, and the closure of the leg column under negation and
signed polynomial divisors is {m_k, -m_k, 0}. The rows of a level's tree given by an identity in n are the two legs and
1. A twin column above n with a construction-fixed step row is therefore a twin column one of whose rows divides a leg
(the top pair itself when both legs are prime).

Check (A2): of the step rows that are not legs, none equals an earlier leg or a base-pair row (0 of 81 at level 1, 0
of 26584 at level 2).

### The window law (kernel, K67)

`row_size`: a prime row q >= 5 of level k has 3^(k+1) <= q + 1 (from K59 `gate_depth`, 3^(k+1) | q -+ 1).
`row_above`: at every level k with 3^(k+1) >= X + 4, every prime row of the level is above X + 2 = R.
`twin_row_above`: then every twin column y one of whose rows is a prime row of the level has |y| > n. From the level
k0(n) (the least k with 3^(k+1) >= 6n + 4) on, every twin column with a leg as step row lies above R by construction;
"above R" is no longer a condition on it.

### The neighbor teeth (kernel, K67)

`neighbor_tooth_R`, `neighbor_tooth_L`: for a split of a leg with row ps and cofactor 1 - 6t, and r coprime to the
cofactor, r divides the twin partner ps - 2 iff r divides (Y - 1) + 12t (right leg) or 12t - (Y + 1) (left leg). The
twin partner of a leg row has the prime r as a factor exactly when the cofactor column t sits on one tooth modulo r,
at t = (1 - Y)/12 or (Y + 1)/12. The construction places that tooth only where it fixes Y modulo r: at the gates (K65)
and modulo 3^(k+1) (K58).

### The teeth of a twin gear (kernel `tooth_period`; count WRITTEN and checked)

`tooth_period`: whether d divides T^k(6n) - c depends on n modulo d only. So a prime q is a row of level k for exactly
the bases n in fixed residue classes modulo q: 6n lies in T^(-k)(1) or T^(-k)(-1) modulo q. In the gear's own
coordinate these are the values u + 1/u with u of order 2 * 3^(k+1) or 3^(k+1): 2 * 3^k residues at level k, and
3^v - 3 residues over the levels 1 to v - 1, where 3^v exactly divides q - 1 or q + 1. Check (B5): 220 twin members
q <= 20000 with v >= 2, every one with exactly 3^v - 3 teeth and 2 * 3^k at level k, 0 exceptions (for example
q = 107, 109: v = 3, 6 teeth at level 1, 18 at level 2).

The level-0 teeth are the residues 1 and -1 (u of order 6 and 3). A base n is a twin base iff 6n is off the level-0
teeth of every prime q < 6n - 1; the base pair is the gear pair whose level-0 teeth 6n sits on. The higher teeth of a
gear are the T-preimages of its level-0 teeth.

### Where the twin columns above n sit (Part A)

| | level 1 | level 2 (lower bounds; 36 trees stopped) |
|---|---|---|
| above-R twin columns held | 107 | 26618 |
| with a leg as step row (construction-fixed) | 26 (24.3%) at 24 bases | 34 (0.1%) at 26 bases |
| step rows that are another construction value | 0 of 81 | 0 of 26584 |
| depth of the step row | 0: 26, 1: 40, 2: 25, 3: 13, 4: 3 (median 1) | 0: 34, 1: 203, 2: 1167, 3: 4388, 4: 8077, 5: 7112, 6: 2726, ... (median 4) |
| step rows at depth <= 1 with signed residue 1 mod 2 * 3^(k+1) | 66 of 66 | 237 of 237 |
| the same at depth >= 2 (all tree rows at depth >= 2) | 17.1% (27.9%) | 11.5% (11.0%) |
| leg-step twin columns with 3^k not dividing y | 0 | 0 |
| step rows with a gate among their steps | 0 of 107 | 1507 of 26618 |

Bases with a leg-step twin column above R: level 1: 1, 2, 3, 5, 7, 10, 32, 45, 47, 58, 72, 77, 100, 107, 135, 147,
175, 177, 205, 220, 242, 248, 278, 298 (four of them, 1, 32, 100, 278, are the top pair: both legs prime); level 2: 3,
5, 10, 12, 17, 23, 25, 33, 40, 47, 52, 58, 72, 77, 95, 107, 135, 215, 220, 248, 268, 270, 278, 283, 287, 298. At level 1
or 2: 37 of 55. Examples: base 2, (17, 19) with 19 | N_1; base 7, (1997, 1999); base 32, the top pair (7077311,
7077313); base 33 at level 2, (610924679, 610924681) and (176018980229, 176018980231).

The construction's residues act down to depth 1 and stop there: the legs' divisors and their mirrors are 1 modulo
2 * 3^(k+1) without exception; from depth 2 on the step rows carry that residue at the rate of the tree rows around
them (11.5% against 11.0% at level 2).

### The twin gears at every level (Part B)

| | Count |
|---|---|
| validation: twin members <= 10^6 found as rows of levels 1, 2 against the factorizations | 0 mismatches |
| bases with a twin member above R that is a row of some level >= 1 (q <= 10^6) | 45 of 55 |
| without | 30, 33, 100, 103, 137, 143, 170, 172, 242, 247 |
| double teeth above R (both members rows of one level) | 1: base 1, level 1, (197, 199) |
| twin-member rows by level (all bases) | 1: 77, 2: 46, 3: 26, 4: 12, 5: 6, 6: 7, 7: 1, 8: 5, 9: 6 |
| least level at or beyond k0(n) | 3 of 45 (38 at level 9, 110 at level 6, 213 at level 9) |

Union with Part A (any size at levels 1, 2; q <= 10^6 at every level): a twin column above R with a leg as step row is
found at 48 of 55 bases. Not found: 30, 103, 137, 143, 170, 172, 247.

Pre-registered: "bases with a leg-step twin column above R: level 1 between 5 and 20; level 2 between 3 and 20".
FALSE AS STATED: 24 and 26. Instance: the lists above. Counterpoint: as a share of the twin columns the tree holds,
the leg-step columns are 24.3% at level 1 and 0.1% at level 2, inside the predicted shares; four of the 24 at level 1
are top pairs. Adjudication: the counts stand as measured. A leg carries a twin factor above R at about half the bases
at each of levels 1 and 2; at level 2 those columns are a small part of what the tree holds, and they are the part the
construction fixes.

## 4. Mechanism in one paragraph

The tree of a level has exactly two construction-fixed rows, the legs, and the unit: the legs are irreducible
polynomials in n, so every other row is a divisor of a specific number. A twin column whose step row the construction
fixes is a twin pair with a member dividing a leg, that is, a twin member that is a row of the level. The construction
fixes three things about such a member: its residue (1 modulo 2 * 3^(k+1) when signed, so 3^k divides its column), its
size (3^(k+1) <= q + 1, so from the level k0(n) on it lies above R without condition), and, through `tooth_period`,
the set of bases it serves: the residues of 6n on the gear's 3^v - 3 teeth, which are the T-preimages of the level-0
teeth 1 and -1 that make the base pair. A twin base sits on the level-0 teeth of its own pair and off those of every
smaller prime; it is captured at a higher level when 6n falls on a higher tooth of a twin gear above R. Below the legs
the construction's residues act through depth 1 and then the step rows look like the tree around them.

## 5. The statement left. OPEN

Statement (one tree, from session 105). For every twin base n there is a level k whose one tree holds a twin column y
with |y| > n.

Statement (construction-fixed step row; sufficient for the one above). For every twin base n there are a level k >= 1
and a twin member q > 6n + 2 with T^k(6n) = 1 or -1 (mod q); equivalently, 6n mod q lies on one of the teeth of the twin
gear q. At levels k >= k0(n) the condition q > 6n + 2 holds by `row_above`.

Measured: 48 of 55 bases, n <= 300 (levels 1, 2 in full; every level for q <= 10^6).

Stop object (WRITTEN): the residue of 6n modulo a twin gear q against the gear's tooth set. The construction fixes each
gear's teeth (the T-preimages of 1 and -1 of depth up to v - 1, 3^v - 3 of them) and nothing that places 6n on a tooth
of a twin gear above R; the base pair is the one gear pair whose teeth the construction places 6n on, at level 0.

Next test (proposal). The tooth carry. A gear q's level-k teeth are the T-preimages of its level-(k-1) teeth. Follow
the twin base's own teeth (6n = +-1 modulo 6n -+ 1) and ask which twin gears q have a tooth that is a T-image or a
T-preimage of a residue fixed by the base pair, by the gates (Y_K = -+2 modulo an earlier row, K65) or by the order
classes; that is, look for a tooth of a twin gear above R placed by the construction itself. Record each tooth hit at
levels 1 to 9 (Part B) with the residue 6n mod q and its position in the preimage tree of +-1 modulo q.

Prior art: the legs Y_k - 1 and Y_k + 1 are the values at x = 6n of the polynomials whose roots are 2cos of the
primitive 2 * 3^(k+1)-th and 3^(k+1)-th roots of unity, irreducible over Q; the teeth are the preimages of +-1 under the
Chebyshev map, counted by the cyclic group of order q -+ 1.

## 6. Ledger

| Statement | Status |
|---|---|
| the steps of a leg row are the signed divisors of the other leg | PROVED (`leg_step_iff`, `leg_step_iff'`) |
| the unit row; a tree with trivial top divisors is the top pair and the unit | PROVED (`unit_row_dvd`, `unit_tree`, `top_tree`) |
| the construction-fixed rows of a level's tree are the two legs and 1 | WRITTEN (`top_tree` over the polynomial ring; the legs irreducible) |
| a prime row of level k has 3^(k+1) <= q + 1; above R at every level with 3^(k+1) >= 6n + 4 | PROVED (`row_size`, `row_above`, `twin_row_above`) |
| the twin partner of a leg row: r divides it iff the cofactor column is on one tooth mod r | PROVED (`neighbor_tooth_R`, `neighbor_tooth_L`) |
| a gear's rows serve fixed residue classes of n | PROVED (`tooth_period`) |
| a twin gear q has 3^v - 3 teeth, 2 * 3^k at level k | WRITTEN; MEASURED: 220 gears, 0 exceptions |
| step rows of depth <= 1 are 1 mod 2 * 3^(k+1); leg-step twin columns have 3^k \| y | MEASURED: 303 of 303; 0 exceptions (follows from K59) |
| step rows other than legs equal to a construction value | MEASURED: 0 |
| leg-step twin columns above R: level 1 5..20, level 2 3..20 | FALSE AS STATED (24; 26) |
| twin member above R that is a row of some level (q <= 10^6) | MEASURED: 45 of 55 |
| construction-fixed step row twin column above R found | MEASURED: 48 of 55 |
| double teeth above R | MEASURED: 1 (base 1, the top pair) |
| stop object: the residue of 6n modulo a twin gear against its teeth | WRITTEN |
| for every twin base n, a twin gear above R with 6n on a tooth | OPEN (next test: the tooth carry) |
| for every twin base n, some level's one tree holds a twin column above n | OPEN |
