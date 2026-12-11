# Session 104, line S: the bridge across levels

Parent: session 103 (mirror walks of the two legs; the tooth law; the bridge of a prime leg, K64). Spawned by the open
statement of session 103: the two legs of a level meet on a twin pair above R when one leg is prime (K64
`leg_bridge_N(')`); with both legs composite the meets at level 1 were 0 of 31 bases. The brief asks for the
cross-level arrow in the kernel, the condition under which a row of level k joins the walk trees of both legs of a
later level, and the mechanism that forces such a bridge at some level for every twin base, or the exact object that
stops it.

Routing note: the brief came from the session primes-ce; primes-e8 is not listed among the live sessions, so the
report goes to the sender, as the peer instructed.

Open statement (two-leg form, from session 103). For every twin base n there is a level k at which the walk trees of
N_k and N'_k reach the same twin pair above R (R = X + 2 = 6n + 2).

## 1. Pre-registration (written before any computation)

Coordinates. Level value Y_k = T^k(6n) = 6 m_k, T(x) = x^3 - 3x, left leg N_k = Y_k - 1, right leg N'_k = Y_k + 1. A row
is a signed number ps = 1 - 6x; its arrows are the rows dividing ps - 2 (K50 `arrows_of_multiplier`); a walk step
(1 - 6k)(1 - 6z) = 2 - ps is `cwalk [k] x z` (K56). Split of a leg at a row: -N_k = ps (1 - 6t) on the left,
N'_k = ps (1 - 6t) on the right; c = 1 - 6t is the cofactor, t its column.

Theory (the gate fixed by T). T(x) + 2 = (x + 2)(x - 1)^2 and T(x) - 2 = (x - 2)(x + 1)^2 (K37 `T_add_two`,
`T_sub_two`). So a row r of N_k divides Y_(k+1) + 2, and every number dividing Y + 2 divides T(Y) + 2: r divides
Y_K + 2 at every later level K > k. A row of N'_k divides Y_K - 2 at every later level. The two fixed points 2 and -2 of
T hold the level value, and with it both legs, in one residue class modulo r for ever after:
for r | Y_k - 1: -N_K = 3, N'_K = -1 (mod r); for r | Y_k + 1: -N_K = -1, N'_K = 3 (mod r), every K > k.
A row of a later leg has r as an arrow iff ps = 2 (mod r), and with the leg's residue fixed this is one class of the
cofactor: by K62 `mirror_offset(')`, c (ps - 2) = (Y_K + 2) + 3(4t - 1) on the right and
c (ps - 2) = (12t + 1) - (Y_K + 2) on the left. The cross-level arrow is a linear congruence on the cofactor column,
the same at every later level.

What the kernel already decides (read first).
- K62 `hand_low`, `hand_low'`: given an arrow r of a row of a level-k leg (r | ps - 2), r | 12t + 1 (resp. 12t - 3)
  iff r is a row of an earlier left (resp. right) leg, under r not dividing X - 2, X + 2. That is the arrow-conditioned
  reading. The row-conditioned direction (given the earlier row, the arrow iff the congruence) is not in the kernel.
- K62 `level_read`, `tc_iter_dvd_sub`: divisibility at level k + j reads at T^j of the residue. The closed statement
  "a row of N_k divides Y_K + 2 at every K > k" is a corollary not stated.
- K58 `cross_arrow_N(')`: arrows within one level between the two legs (r | 2 - ps: r | Y + 1 iff r | t).
- K64 `leg_bridge_N(')`: the bridge of a whole leg at one level.

X1 (the gate is fixed by T, every later level). r | Y_k - 1 implies r | Y_(k+j) + 2 for every j >= 1;
r | Y_k + 1 implies r | Y_(k+j) - 2 for every j >= 1. Kernel decides: one step (K37), not the closed form.
Prediction: PROVED.

X2 (the cross-level arrow, four forms, row-conditioned). For a level value Z, a number r = 1 - 6 kr, a split with
cofactor c = 1 - 6t and r coprime to c:
- r | Z + 2, right split Z + 1 = ps c: r | ps - 2 iff r | 4t - 1;
- r | Z + 2, left split -(Z - 1) = ps c: r | ps - 2 iff r | 12t + 1;
- r | Z - 2, right split: r | ps - 2 iff r | 12t + 1;
- r | Z - 2, left split: r | ps - 2 iff r | 4t - 1.
The crossed forms (a row of the left leg read on the later right leg, and the other way) are 4t = 1; the same-side
forms are 12t = -1. Kernel decides: the arrow-conditioned converse only (K62 `hand_low(')`). Prediction: PROVED.

X3 (the whole legs miss every gate). If r | Z + 2 or r | Z - 2 and r = 1 - 6kr is not a unit, then r is not an arrow of
the whole left leg (-N - 2 = -N') nor of the whole right leg (N' - 2 = N): the residues are 1 and -3. So the bridge of a
prime leg (K64) never steps directly to a row of an earlier level; the two routes are disjoint at the first step.
Kernel decides: no. Prediction: PROVED.

X4 (the cross-level bridge). Let r = 1 - 6z divide Z + 2 (a row of an earlier left leg), ps = 1 - 6x a row of the right
leg Z + 1 with cofactor column t, ps' = 1 - 6x' a row of the left leg -(Z - 1) with cofactor column t', r coprime to
both cofactors, r | 4t - 1 and r | 12t' + 1. Then every walk `cwalk w z y` from r extends by one step from each side:
there are k, k' with `cwalk (k :: w) x y` and `cwalk (k' :: w) x' y`. When ps, ps' and the walk's rows are prime, the
two legs' trees meet at every landing of r's tree. The same with r | Z - 2 and the congruences exchanged.
Kernel decides: no. Prediction: PROVED.

X5 (the converging question). Theory: the construction fixes, modulo a gate r, the residue of each later leg (X1) and
the order of the base point at each row of the later leg (K58), but no class of a single row of the later leg modulo
r. The bridge through r at level K asks for one prime row of each leg in the class 2 (mod r). Prediction: no
structural identity forces it; the stop object is the cofactor class modulo the gate (c = -1/2 on the right leg and
c = 3/2 on the left leg, for a gate r | Y_K + 2). Status expected: OPEN with that exact statement, or WRITTEN as the
stop object if no forcing appears. What would refute: an identity in the construction that puts a factor of a later
leg in the class 2 modulo a gate; the child to open then is that identity at every level.

Measurement predictions (checks only). Twin bases n <= 300 (55 bases); levels 0, 1, 2 (level 2 values below 2^97).
Gates: the primes r >= 5 dividing N_j or N'_j for j < K (level 0 rows are 6n - 1 and 6n + 1 themselves).
- C1 (X2 check). Every pair (gate r of level j < K, prime row ps >= 5 of N_K or N'_K, r coprime to the cofactor), K = 1,
  2: r | ps - 2 agrees with the congruence of X2. Prediction: 0 exceptions.
- C2 (X3 check). Gates as arrows of the whole legs N_K, N'_K: 0.
- C3 (cross-level bridges at level 2). Bases where some gate r >= 5 (a row of level 0 or 1) is an arrow of a prime row
  of N_2 and of a prime row of N'_2: prediction <= 5 of 55. Of these, bridges whose r-tree reaches a twin pair above R:
  <= 2 of 55. One-sided cross-level arrows (a gate that is an arrow of a prime row of one leg at level 2): prediction
  between 10 and 40 of 55 bases.
- C4 (the two trees at level 2, all depths). Prediction: some leg reaches a twin pair above R at level 2 at >= 45 of 55
  bases; of the 16 bases stopped at level 1, >= 12 reach above R at level 2; both legs meet above R at level 2 with
  both legs composite at <= 3 bases; with a prime leg, meet iff some leg reaches (0 exceptions, K64).
- C5 (union of levels 1 and 2). Both legs meet above R at level 1 or 2: <= 25 of 55.

What would refute: an exception in C1 or C2 refutes X2 or X3 as checked. C3 above 5 refutes the frequency reading of
X5 and opens the child: find the identity placing rows in the class 2 modulo a gate. C4 and C5 outside the predicted
counts refute those counts only.

Addendum, registered after C1 to C5 and before C6 was computed. C1 to C5 showed 0 meets above R with both legs
composite at level 2. C6 asks whether the composite trees meet at all.
- C6 (meets at any height). Base-levels (levels 1, 2) with both legs composite: the two trees share some twin pair at
  any height. Prediction: at >= 50% of them (small pairs such as (5, 7) and (11, 13) are landings of many trees). Also:
  the highest shared row of each such meet is a row of neither leg and no gate (category "other") in >= 80% of them.
  What would refute: a share below 50% says the composite trees are held apart below R as well, and the child to open
  is the separation itself.

Addendum 2, registered after C6 and before C7 was computed. The level-0 rows are the base pair itself: 6n - 1 divides
Y_K + 2 and 6n + 1 divides Y_K - 2 at every level K >= 1 (X1). So the base pair is a gate pair of every level.
- C7 (the base pair as a gate pair). At levels 1 and 2: bases where the tree of N_K or of N'_K reaches the base pair
  (6n - 1, 6n + 1) at any depth, and bases where both trees reach it. Prediction: one tree at <= 15 of 55 per level;
  both trees at <= 3 of 55 per level. The one-sided cross-level arrows of C3 listed by gate.

Scorecard (filled after the run).

| Item | Kernel decides already? | Prediction | Result |
|---|---|---|---|
| X1 gate fixed at every later level | one step (K37) | PROVED | PROVED (`gate_step_N(')`, `gate_stay_N(')`, `gate_later_N(')`) |
| X2 cross-level arrow, row-conditioned, four forms | converse only (K62 `hand_low(')`) | PROVED | PROVED (`fix_arrow_R`, `_L`, `_R'`, `_L'`; `cross_level_NR`, `_NL`, `_N'R`, `_N'L`) |
| X3 whole legs miss every gate | no | PROVED | PROVED (`gate_miss_L`, `_R`, `_L'`, `_R'`) |
| X4 cross-level bridge | no | PROVED | PROVED (`step_of_dvd`, `arrow_step`, `common_arrow`, `gate_bridge_N(')`) |
| X5 forcing of the bridge | no | OPEN or WRITTEN (stop object) | WRITTEN (stop object: the class of one row modulo the gate); forcing OPEN |
| C1 cross-level arrow check | | 0 exceptions | 2266 tests, 0 exceptions |
| C2 whole legs and gates | | 0 | 0 |
| C3 bridges at level 2 | | <= 5; above R <= 2; one-sided 10..40 | 0; 0; 12 (level 1: 0 bridges, 3 one-sided) |
| C4 trees at level 2 | | reach >= 45; stopped 16 reach >= 12; composite meets <= 3 | 53; 14; 0. Prime leg: meet iff reach, 16 of 16 |
| C5 meet at level 1 or 2 | | <= 25 | 27 (FALSE AS STATED) |
| C6 composite trees meet at any height | | >= 50%; top shared row "other" >= 80% | 69 of 70; "other" 52 of 69 = 75% (FALSE AS STATED) |
| C7 base pair as a gate pair | | one tree <= 15, both <= 3 per level | level 1: 3, 2; level 2: 6, 2 |

## 2. Setup

- Kernel: `C:/dev/primes/proofs/LineSK65Cross.lean`, importing `LineSK64Meet`; 24 theorems, built alone on one thread
  (`lean --threads=1 -o`), exit 0, empty log. First build: one error in `common_arrow` (a `subst` that renamed a
  variable), replaced by two rewrites; second build clean. Name check before writing: none of the new names occurs in
  the kernel. Audit `session104_axioms.txt`: 871 theorems in 68 files, 0 sorryAx; of the 24 new theorems, 13 rest on
  propext, Classical.choice and Quot.sound, 9 on propext and Quot.sound, 2 on propext.
- Script `session104.py`, output `session104_out.txt`. Twin bases n <= 300 (55 bases), levels 0, 1, 2 (level-2 legs up
  to 97 bits, fully factored). R = 6n + 2. Gates of level K: the primes r >= 5 dividing N_j or N'_j for some j < K; the
  level-0 rows are 6n - 1 and 6n + 1. Walk rows are primes >= 5 of the previous row's mirror slot, signed 1 mod 6.

## 3. Results

### The gate is fixed by T (kernel, K65)

`gate_later_N`: r | Y_k - 1 implies r | Y_(k+1+j) + 2 for every j. `gate_later_N'`: r | Y_k + 1 implies
r | Y_(k+1+j) - 2 for every j. Mechanism: T(x) + 2 = (x + 2)(x - 1)^2 and T(x) - 2 = (x - 2)(x + 1)^2; the first
step puts the level value on the fixed point -2 (or 2) modulo r (`gate_step_N(')`), and the fixed point holds it there
(`gate_stay_N(')`). From then on the legs sit at fixed residues modulo r: for a row of N_k, -N_K = 3 and N'_K = -1; for
a row of N'_k, -N_K = -1 and N'_K = 3 (mod r), at every K > k. A row of an earlier level is never a row of a later
leg (r >= 5 divides neither 3 nor 1).

The level-0 rows are the base pair itself: 6n - 1 divides Y_K + 2 and 6n + 1 divides Y_K - 2 at every level K >= 1. The
base twin pair is a gate pair of every level.

### The cross-level arrow (kernel, K65)

Statement (`fix_arrow_*`, read across levels in `cross_level_*`). Let r = 1 - 6 kr, a split of a leg with row ps and
cofactor c = 1 - 6t, r coprime to c.

| gate | split | r is an arrow of ps iff | cofactor class |
|---|---|---|---|
| r divides Z + 2 (a row of an earlier left leg) | right, Z + 1 = ps c | r divides 4t - 1 (crossed) | c = -1/2 (mod r) |
| r divides Z + 2 | left, -(Z - 1) = ps c | r divides 12t + 1 (same side) | c = 3/2 (mod r) |
| r divides Z - 2 (a row of an earlier right leg) | right | r divides 12t + 1 (same side) | c = 3/2 (mod r) |
| r divides Z - 2 | left | r divides 4t - 1 (crossed) | c = -1/2 (mod r) |

Mechanism: K62 `mirror_offset(')` writes c (ps - 2) as the gate value plus a multiple of the congruence, for example
c (ps - 2) = (Z + 2) + 3(4t - 1) on the right. The gate divides the first term, so the arrow is the congruence. The
condition is the same at every later level: the gate holds the leg's residue, and the arrow asks for the one class
ps = 2 (mod r), that is, one class of the cofactor.
K62 `hand_low(')` reads the converse (given the arrow, the congruence says which earlier leg r is a row of); the two
together are the cross-level arrow in both conditionings.

Check (C1). 2266 pairs (gate of level j < K, prime row of N_K or N'_K, gate coprime to the cofactor; K = 1, 2): 1128
crossed, 1138 same side; 0 exceptions.

### The whole legs miss every gate (kernel, K65)

`gate_miss_*`: a gate r = 1 - 6 kr dividing an arrow of the whole left leg (-N - 2 = -N') or of the whole right leg
(N' - 2 = N) is a unit. Modulo a gate of sign -2 the whole legs' mirror values are 1 and -3; modulo a gate of sign 2
they are -3 and 1. So the bridge of a prime leg (K64: the arrows of a whole leg are the rows of the other leg of the
same level) never steps directly to a row of an earlier level: the two bridges are disjoint at the first step. Check
(C2): 0 gates among the arrows of the whole legs at levels 1 and 2.

### The cross-level bridge (kernel, K65)

`step_of_dvd`: (1 - 6z) | 1 + 6x gives a column k with `cwalk [k] x z` (the cofactor is 1 mod 6 by itself).
`common_arrow`: a common arrow 1 - 6z of a row 1 - 6x and a row 1 - 6x' carries every walk `cwalk w z y` to walks
`cwalk (k :: w) x y` and `cwalk (k' :: w) x' y`. `gate_bridge_N`: for a row 1 - 6z of N_k, a row ps of N'_K with
4t = 1 (mod 1 - 6z) and a row ps' of N_K with 12t' = -1 (mod 1 - 6z), K = k + 1 + j, every walk from the gate extends
to both legs; `gate_bridge_N'` the same for a row of N'_k with the congruences exchanged. Condition in words: a row of
level k joins the walk trees of both legs of a later level K iff each leg of level K has a prime row in the class
2 modulo it; then the two legs meet on every twin pair the gate's tree reaches.

Check (C3), twin bases n <= 300.

| | level 1 (gates: the base pair) | level 2 (gates: base pair and level-1 rows) |
|---|---|---|
| bases with a one-sided cross-level arrow (one leg has a prime row in the class 2 modulo a gate) | 3 | 12 |
| bases with a cross-level bridge (both legs) | 0 | 0 |
| bridges whose gate tree reaches above R | 0 | 0 |

The one-sided arrows (n, leg, row, gate, gate's level): level 1: (2, left, 89, 13, 0), (5, left, 379, 29, 0),
(10, right, 307, 61, 0), each a step into the base pair. Level 2: 7 into the base pair (bases 1, 1, 2, 3, 30, 45, 52)
and 6 into level-1 rows (87: 701 to 19; 103: 269 to 271; 143: 391835881 to 19; 175: 145502278621876873 to 37;
192: 114114151 to 17; 242: 175998954901644019522114831 to 17). In 12 of 16 cases the gate is at most 61.

The base pair as a gate pair (C7). Bases whose tree of N_K or N'_K reaches the base pair (6n - 1, 6n + 1): level 1: 3
(both trees: 2, bases 2 and 5); level 2: 6 (both trees: 2, bases 1 and 45). The base pair lies just below R.

### The two trees at level 2 (C4, C5)

| | Count |
|---|---|
| bases with some leg reaching a twin pair above R at level 2 | 53 of 55 |
| of the 16 bases stopped at level 1, reaching above R at level 2 | 14 (not 87, 217) |
| bases with a prime leg at level 2 | 16 |
| bases where both legs meet above R at level 2 | 15, all with a prime leg |
| prime-leg bases at level 2 without a meet | 1 (base 87), with no leg reaching above R |
| meets above R at level 2 with both legs composite | 0 of 39 |
| meets above R at level 1 or 2 | 27 of 55 |

In every level-2 meet the highest shared row whose tree lands on a shared pair above R is a row of the composite leg of
level 2: the prime leg's tree contains it (K64 bridge). Examples: base 25, N_2 prime, the pair (809, 811); base 170,
N_2 prime, the pair (2421052937, 2421052939); base 47, N'_2 prime, the pairs (809, 811) and (5454425441, 5454425443).
Of the 31 bases with both legs composite at level 1, 7 meet at level 2 (12, 38, 47, 72, 147, 170, 268), each through a
prime leg of level 2.

Pre-registered: "both legs meet above R at level 1 or 2 at <= 25 of 55 bases". FALSE AS STATED: 27 of 55. Instance: the
union of 17 level-1 meets and 15 level-2 meets with 5 bases in both (1, 7, 18, 45, 177).
Counterpoint: with a prime leg the meet is the bridge and follows reach (16 of 16 at level 2, 24 of 24 at level 1); the
prediction undercounted prime legs at level 2 (16 of 55, against 24 at level 1).
Adjudication: the count 27 stands as measured. Every meet above R at levels 1 and 2 (32 base-levels) goes through a
prime leg; the 28 bases without a meet are 23 with no prime leg at level 1 or 2 and 5 (23, 33, 52, 87, 238) whose
prime-leg level has no reach above R.

### The composite trees meet below R (C6)

Of the 70 base-levels (levels 1, 2) with both legs composite, 69 have trees that share a twin pair at some height. The
shared pairs are small: the highest shared pair has upper member 7 (12 cases), 13 (13), 19 (24), 31 (5), 43, 61, 103,
109, 199, 229, 271, 571; all below R of their base (C4: 0 composite meets above R). The highest shared row is: a row of
one leg read by the other leg's tree (12; the same-level arrow, K58 `cross_arrow_N(')`), a gate (3), no shared row
with the two trees reaching opposite members of the pair (2; K64 `cwalk_swap`), another prime (52).

Pre-registered: "the highest shared row is 'other' in >= 80%". FALSE AS STATED: 52 of 69 (75%). Instance: the 12 meets
whose highest shared row is a row of a leg.
Counterpoint: those 12 are the same-level arrow between the two composite legs (a row r' of N' dividing the cofactor
column of a row of N); it is a bridge of the composite level, and it lands below R in all 12.
Adjudication: the composite trees converge in range (69 of 70), always below R; the junctions are low rows, of which
15 of 69 are rows of a leg or gates.

## 4. Mechanism in one paragraph

The two fixed points 2 and -2 of T are the gates of the line. A row of level k is put on the fixed point -2 (or 2) by
one step of T and stays there: from then on the level value, and with it both legs, sits in one residue class modulo
that row at every later level. A row of a later leg has the gate as an arrow iff the row is 2 modulo the gate, and with
the leg's residue fixed this is one class of the cofactor, one linear congruence on its column: 4t = 1 for the crossed
reading, 12t = -1 for the same side, the same congruence at every later level. The whole legs sit at the residues 1
and -3 modulo every gate, so the bridge of a prime leg never steps into a gate. A gate joins the two legs of a later
level iff each leg has a prime row in the class 2 modulo it; it then carries both legs to every twin pair its own tree
reaches. The construction fixes, modulo a gate, the residue of each later leg (the product of the classes of its rows)
and, at each row, the order of the base point (K58, a condition modulo powers of 3, which is coprime to the gate); it
fixes no class of a single row modulo the gate. That class is the object that stops the cross-level bridge. In range it
fired on one side 15 times and on both sides 0 times; every meet above R went through a prime leg, and the composite
trees met only below R.

## 5. The statement left. OPEN

Statement (two legs, unchanged). For every twin base n there is a level k at which the walk trees of N_k and N'_k reach
the same twin pair above R.

Proved routes to a meet (each a sufficient condition):
- the bridge of a prime leg (K64 `leg_bridge_N(')`): one leg of level k prime and some leg's tree reaching above R;
- the cross-level bridge (K65 `gate_bridge_N(')`): a row r of an earlier level, each leg of level k with a prime row in
  the class 2 modulo r, and r's tree reaching above R;
- the same-level arrow (K58 `cross_arrow_N(')`): a row of one leg dividing the cofactor column of a prime row of the
  other leg, with its tree reaching above R.

The stop object of the cross-level bridge (WRITTEN): the class of a single row of a later leg modulo the gate. The
construction holds the leg's residue and the rows' orders; the class of a row is free of both.

In range, every meet above R used the first route (32 base-levels at levels 1, 2). The data reduce the two-leg
statement, at the levels measured, to: a level with a prime leg at which some leg's tree reaches above R. Reach is
53 of 55 at level 2.

Next test (proposal). Walks through composite rows. The bridge of a whole leg, `leg_bridge_N(')`, is arithmetic and
holds at every level whether the leg is prime or not; the walk laws K55 to K65 are identities of the signed numbers
and need no primality, and a landing on a twin pair needs only the end pair prime. Allow composite intermediate rows
(every divisor 1 mod 6 of the mirror slot, not only the primes), state which kernel laws need prime rows (K50
`walk_ends`, `arrow_down_five`, K53 `stuck`), and measure whether the two legs of a level with both legs composite
meet above R through the whole leg as a composite row.

Prior art: a gate is a prime at which the base point falls on a fixed point of the Chebyshev map T (the Lucas sequence
reaches the value 2 or -2); the cross-level arrow is a linear congruence by the Chinese remainder theorem.

## 6. Ledger

| Statement | Status |
|---|---|
| a row of N_k divides Y_K + 2, a row of N'_k divides Y_K - 2, at every K > k | PROVED (`gate_later_N(')`) |
| cross-level arrow, four forms: crossed 4t = 1, same side 12t = -1 (r coprime to the cofactor) | PROVED (`fix_arrow_*`, `cross_level_*`) |
| the whole legs never have a gate as an arrow | PROVED (`gate_miss_*`) |
| a common arrow carries every walk from it to both rows; the cross-level bridge | PROVED (`step_of_dvd`, `arrow_step`, `common_arrow`, `gate_bridge_N(')`) |
| the stop object of the cross-level bridge: the class of one row modulo the gate | WRITTEN |
| cross-level arrow check | MEASURED: 2266 tests, 0 exceptions |
| gates among arrows of whole legs | MEASURED: 0 |
| cross-level bridges at levels 1, 2: <= 5 | MEASURED: 0 (one-sided: 3 and 12) |
| reach above R at level 2: >= 45 of 55; stopped bases >= 12 of 16 | MEASURED: 53; 14 |
| composite meets above R at level 2: <= 3 | MEASURED: 0 of 39 |
| prime leg at level 2: meet iff reach | MEASURED: 16 of 16 |
| meet above R at level 1 or 2: <= 25 of 55 | FALSE AS STATED (27) |
| composite trees share a twin pair at any height: >= 50% | MEASURED: 69 of 70, all below R |
| highest shared row "other" >= 80% | FALSE AS STATED (75%) |
| base pair reached by both trees: <= 3 per level | MEASURED: 2 and 2 |
| two legs meet on a twin pair above R at some level, every twin base | OPEN (next test: walks through composite rows) |
