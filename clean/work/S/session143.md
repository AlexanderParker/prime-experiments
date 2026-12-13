# Session 143, line S: the unstick round, part 4 (C33 and the stop object of session 142), with the chain by strength and the blocked-model filter

Child of session 142 (the mechanism of the keep tree). The reading itself is Part 4 of `unstick_S.md` (sections 11
to 15 there). This file holds the record points, the pre-registration, the filter check, the first test, the
results, counterpoints and adjudications, and the open items. Sections 0 to 2 were written before `session143a.py`
and `session143b.py` were written or run.

## 0. Record points applied to `session142.md`

- The sentence "the five level-2 stops are D = 1 at every prime other than a prime leg" is false at n = 2: the row
  29717551 has D = 757 != 1 and the kept step 29717551 -> 757; the walk stops at 757, whose slot -755 = -(5 * 151)
  has D = 1 (757 = 1 mod 54; 5 and 151 are not +-1 mod 54). Recorded so. D = 1 at the primes where the walks stop
  is MEASURED; KW1 does not decide it (KW1 says only that a kept step exists iff D != 1).
- Of the 17 mirror meets not through a prime leg, 15 are walks of length 1 on both legs to the same twin column, which
  the shared-target laws give (C6: `row_align_same`, `row_align_cross`, K76; `same_target`, K77). Two need a walk
  of length 2 on one leg: n = 1163 and n = 2755, both at z = 3. The 15 are recorded as C6 instances, the two as the
  open cases (split as checked by primes-ce).
- The next test of session 142 (a row d of one leg with a row r of the other leg and r* = 2 mod d) is dropped: it is
  the opposite-leg reading of the slot, C12 (`opposite_slot`, `opposite_slot'`, K82, sessions 121 and 122), a
  re-derivation.
- The verdict on the keep tree as a route gets its counterpoint and adjudication in section 6.3 here and in
  `unstick_S.md` section 13.

## 1. Definitions used here

- Base n >= 1, X = 6n, T(x) = x^3 - 3x, Y_k = T^k(X) = 6 m_k, legs Y_k -+ 1, N_k = 2 * 3^(k+1), F_k = N_k - 1.
- A column x has members 1 - 6x and 1 + 6x; its level is v_3(x). A twin column: x != 0 with both members prime
  (`sinkCol`, K96). A step x -> z: 1 - 6z divides 1 + 6x (`step_iff_dvd`, K66); x -> -x (`mirror_step`); creach is
  the reflexive-transitive closure (K66).
- Depth d(a): the largest j with a = +-1 mod N_j (`atDepth`, K101). A number is all-deep at j when every prime
  factor has depth >= j (`deep`, K89).
- Rows, slots, the keep tree K_k(n), keepSink n k, keepFree n: as in `session141.md` section 1 (rows are the prime
  factors of the legs; a prime leg is its own row; a kept step goes from a prime of depth >= k to a prime of depth
  >= k dividing its slot).
- The full reach tree R_k(n): every column x with creach m_k x. In member terms: the smallest set of pairs
  {a, 2 - a} (a = 1 mod 6) that holds the leg pair and, with every pair, the pair {d, 2 - d} of every divisor d of a
  member, signed so that d = 1 mod 6. It is the tree of `highSink` (K97). The keep tree and the floor tree (K97
  `pstep`) take prime divisors only; R_k(n) takes every divisor (the composite subproducts of the rows) and every
  descent through shallow primes (detours).
- deepSink n k: R_k(n) holds a twin column of level >= k. keepSink n k implies deepSink n k (a kept walk is a creach
  walk).

## 2. Pre-registration

### 2.1 Part 1, the chain by strength (reading; no computation)

Statements decided by the kernel are cited by name; written statements by session. Two written statements are
registered here:
- W1. highSink n is equivalent to its reach form at one base: for every N there are k and x != 0 with creach m_k x
  such that every twin column reached from x has size >= N. Decided before computing, WRITTEN: forward, take x = the
  twin column y (`sink_closed`, K96: y reaches only y, -y and 0); back, `twin_sink` (K96) gives a twin column reached
  from x, and `creach_trans` puts it in the tree of m_k.
- W2. A weaker one-base statement can be written on the base's Lucas sequence: highSinkV n, twin columns of
  unbounded size reached from the columns V_m(6n) / 6 for odd m (V_m the Lucas value, `lucV`; V_m(6n) is a multiple
  of 6 for odd m). highSink n gives highSinkV n (m = 3^k, `level_lucas`), and highSinkV n gives `twinUnb`. It reads
  the base's Lucas sequence, not only its tower.

### 2.2 Part 2, the filter check (`session143a.py`)

The filter is written in `unstick_S.md` section 12. Pre-registered verdicts on the converging use of C27 to C33:

| constraint | converging use | filter verdict, registered |
|---|---|---|
| C27 | the walk end: every column reaches a twin column | reject |
| C28 | the floor walk: floorFree n gives highSink n | reject |
| C29 | the slot law: closed cells at the gears of X^2 - 4 | reject |
| C30 | the fixed characters: order 2 and 3^j characters at the rows | reject |
| C31 | the floor split s = sigma A B | reject |
| C32 | the depth walk: walk ends of every level give twinUnb | reject |
| C33 | the keep tree: keepFree n gives highSink n with ends >= F_k | reject |
| control C16/C17 | the regime: deep at j and below F_j^2 is prime | pass |
| control C23 | a law modulo a finite gear list | reject |

The check fails if the filter passes one of C27 to C33 (the record shows each converging use shared by a blocked
instance), or rejects the C16/C17 control (the record shows the window is the one growing-range law, C23).

Two computations support the filter's two key clauses:
- F-a (the window is not shared). For j = 1..5 and every column y >= 1 with 3^j | y and 6y + 1 < F_j^2: "both members
  all-deep at j" iff "both members prime". Kernel: decided (`prime_floor`, `regime_prime`, K85, with `keep_gear`,
  K102). Prediction: 0 exceptions; the twin columns counted are the window twins that the blocked model lacks.
- F-b (depth without its ceiling is shared). For k = 1, 2: centers M = 6y with 3^k | y, both members all-deep at k,
  not twin, above F_k^2. Kernel: `tower_deep` (K89) makes T^k(X), X in 3Z, all-deep at k at every size; it does not
  name a non-twin one. Prediction: such centers exist for k = 1 and 2 (for example M = T(12) = 1692, 1691 = 19 * 89,
  1693 prime). Refuted if none exists below 10^6.

### 2.3 Part 4, the first test (`session143b.py`)

The selection is written in `unstick_S.md` section 14: the full reach tree of the leg column (the tree of the weakest
one-base statement), read through the window certificate at each reached column's own level.

FT, the keep tree is complete for deep ends. Statement: for every base n >= 1 and level k >= 1, if R_k(n) holds a
twin column of level >= k, then keepSink n k. (Composite subproducts of the rows and detours through shallow primes
add no twin end of level >= k.)
- Kernel: not decided. K66 (`creach`, `step_iff_dvd`) defines the tree; K101 `step_down` makes every walk descend in
  level inside the window, but not above it; K102 `keep_both` keeps the cofactor deep. Nothing ties the deep ends of
  R_k(n) to the prime walks.
- Prediction: FALSE. Mechanism expected: a composite subproduct d of rows of one leg is all-deep, its mirror 2 - d is
  at depth k, and its deep part can hold a member of a deep twin column that no row's slot holds.
- Refuting instance: one tree with deepSink n k and not keepSink n k.
- Trees in hand: the eight trees of sessions 141 and 142 without keepSink: (n, k) = (34, 1), (2600, 1), (1, 2),
  (2, 2), (7, 2), (8, 2), (9, 2), (11, 2). Wide check at level 1, before any adjudication: every base n = 1..3000
  without keepSink at level 1 (the 169 of session 142).
- Output per tree: the size of R_k(n), every twin column it holds with its level, and for each twin column of level
  >= k a shortest witness path (pairs from the leg pair), marked "composite" when a step goes to a composite divisor
  and "detour" when a column of level < k lies on it. Also marked: twin columns in their own window (both members
  below F_v^2, v the level).
- If FT is refuted: the child is the mechanism of the breaking instance (composite step or detour), read in its own
  coordinate. If FT holds on the whole range: the keep tree is complete for deep ends on the range, highSink n read
  by depth is keepFree n, and the child is the large shallow twin ends of R_k(n) (twin columns of level < k above a
  size growing with k).

### 2.4 Scorecard

| id | prediction | refuted by |
|---|---|---|
| W1, W2 | WRITTEN, decided | - |
| filter check | C27-C33 reject, C16/C17 pass, C23 reject | a C27-C33 converging use not shared by a blocked instance, or the window shared |
| F-a | 0 exceptions, j = 1..5 | one exception |
| F-b | non-twin all-deep centers above F_k^2 exist, k = 1, 2 | none below 10^6 |
| FT | FALSE on the trees in hand or at level 1 | holds at all eight trees and all 169 bases |

## 3. Results

### 3.1 Part 1, the chain (`unstick_S.md` section 11)

- W1 is PROVED: `high_reach` (K104, section 4). highSink n is the weakest statement on record that reads the tower of
  one base; every one-base statement of the chain implies it, and it implies `twinUnb` (`high_twin`, K97).
- W2 is WRITTEN: highSinkV n, on the base's odd Lucas transfers, lies between highSink n and twinUnb.
- Reverse arrows: six are FALSE AS STATED at one level, each with its instance (levelFree -> certFree at (5, 2);
  locFree -> certFree at (1, 2); floorFree -> levelFree at (1, 2); highSink -> floorFree at (34, 1); keepFree ->
  levelFree at (35, 1); highSink -> keepFree at (1, 2)). As statements over unboundedly many k each reverse is OPEN.
  windowFree -> certFree n, baseFree -> windowFree, baseFree -> levelFree n, twinUnb -> highSink n and
  twinUnb -> baseFree are OPEN.

### 3.2 Part 2, the filter (`session143a.py`, `session143a_out.txt`)

| id | result |
|---|---|
| filter verdicts | as registered: C27 to C33 reject, C16/C17 pass, C23 reject |
| F-a | 0 exceptions at j = 1..5; window twin columns 6, 8, 14, 26, 61 (listed in full in the output) |
| F-b | non-twin all-deep centers above F_k^2: 386 rows for k = 1, 20 rows for k = 2, all with M < 10^5 (the registered range was M < 10^6; the smaller range already has rows) |

Examples from F-b: k = 1, M = 360 (359 prime, 361 = 19^2); M = 630 (629 = 17 * 37, 631 prime). k = 2, M = 17442
(17441 = 107 * 163, 17443 prime); M = 72900 (72899 = 269 * 271, 72901 prime).

### 3.3 Part 4, FT on the trees in hand (`session143b.py`, `session143b_out.txt`)

| (n, k) | columns in R_k(n) | twin columns | of level >= k | keepSink | kinds of the shortest paths |
|---|---|---|---|---|---|
| (34, 1) | 24 | 6 | 2 | false | composite detour |
| (2600, 1) | 296 | 39 | 13 | false | composite; composite detour |
| (1, 2) | 16 | 6 | 0 | false | - |
| (2, 2) | 116 | 20 | 3 | false | composite detour |
| (7, 2) | 149 | 21 | 1 | false | composite detour |
| (8, 2) | 281 | 34 | 3 | false | composite detour |
| (9, 2) | 52 | 10 | 2 | false | composite detour |
| (11, 2) | 90 | 15 | 1 | false | composite detour |

Every twin column with its level and window mark, and every witness path, is in the output file.

### 3.4 The wide check, level 1, n = 1..3000

- Bases without keepSink at level 1: 169 (the gate of session 142, reproduced).
- With a twin column of level >= 1 in R_1(n): 157. Without: 12 (n = 23, 69, 184, 377, 422, 550, 630, 737, 856,
  1078, 2353, 2675). Their trees are small (8 columns at n = 23, 12 at n = 69).
- Kinds of the 777 shortest paths to deep ends: prime-kept 0, composite 89, composite with detour 604, detour 84.
- Levels of the deep ends: 1: 541; 2: 192; 3: 42; 4: 1; 7: 1. In their own window: 561; outside: 216.
- The level-7 end: n = 1660, column 30618 = 2 * 3^7 * 7, members (183707, 183709), in its own window
  (F_7 = 13121, F_7^2 = 172,160,641). Path from the leg column 164674651020: the row 18642413323 (column 3107068887,
  level 1), the prime 2663201903 (column 443866984, level 0), the divisor 3490435 = 5 * 13 * 53699 (column 581739,
  level 1), then 183707.
- The level-4 end: n = 1422, column 422172 (outside its own window).

## 4. Kernel: `proofs/LineSK104Reach.lean` (imports `LineSK103Shallow`, namespace `LineS`, 1 theorem)

| name | statement |
|---|---|
| `high_reach` | highSink n iff for every N some k, m with T^k(6n) = 6m and some x with creach m x, x != 0, such that every twin column y reached from x has N < \|y\| |

Proof: forward, x is the twin column itself (`sink_closed`, K96: it reaches only y, -y and 0); back, `twin_sink`
(K96) gives a twin column reached from x, and `creach_trans` (K66) puts it in the leg's tree. Build with an explicit
LEAN_PATH (`lake env` paths passed to `lean --threads=1 -o`), exit 0, empty log. Audit (`session143_axioms.txt`):
1,403 lines through K104, 0 errors, sorryAx 0; `high_reach` uses propext, Classical.choice, Quot.sound. The build
log is kept outside `work/S`.

## 5. The mechanism

1. The step reads every divisor. From a column x with member M, the tree steps to the column of every divisor
   d > 1 of M (`step_iff_dvd`, K66); that column's other member is 2 - d*. The keep tree takes one gear of depth
   >= k at a time. A deep twin member p is reached from x in two steps exactly when some divisor d of M has
   d* = 2 mod p.
2. The composite kind. A subproduct of shallow gears can be deep. At (2600, 1), 7^6 divides the member
   -10470761 = -(7^6 * 89); 7^3 = 1 mod 18 (`shallow_single`), so the column 19608 of 7^6 has level 1; its other
   member -117647 = -(71 * 1657) carries 71. The general form is WRITTEN, kernel-ready:
   - Law ZS (zero-sum step). A number M coprime to 6 with at least 3^k + 1 prime factors, counted with
     multiplicity, has a divisor d with 1 < d < M and d = +-1 mod N_k. Proof: the units mod N_k modulo +-1 form a
     group of order 3^k; among the 3^k + 1 prefix products of the first 3^k factors two are equal, and their
     quotient d is +-1 mod N_k with 1 < d <= q_1 ... q_(3^k) < M. The column of d* then has level >= k
     (`member_level`, K101).
   - Prior art: the Davenport constant of a cyclic group; on the line it is session 93's zero-sum words over
     Z/3^k.
3. The detour kind. The level of a column is not kept along a walk. At (34, 1) the leg row 21383 (column 3564, level
   4) has slot 21385 = 5 * 7 * 13 * 47, every gear of depth 0 (D = 1, the keep tree stops). The divisor
   3055 = 5 * 13 * 47 has depth 0; its column 509 has level 0; its other member -3053 = -(43 * 71) carries 71, a deep
   twin member. A column of level 0 can carry a deep prime in its other member.
4. What decides the reach. In both kinds the deep end comes from the other member 2 - d* of a subproduct's column.
   The keep tree reads the split of the leg only; R_k(n) reads the split of every 2 - d* it creates. The leg fixes the
   first split; the next splits belong to numbers the walk builds.

## 6. Decisions, counterpoints and adjudications

### 6.1 Scorecard

| id | prediction | result | verdict |
|---|---|---|---|
| W1 | WRITTEN | proved in the kernel | PROVED (`high_reach`, K104) |
| W2 | WRITTEN | - | written |
| filter check | C27-C33 reject, C16/C17 pass, C23 reject | as registered | check passed |
| F-a | 0 exceptions | 0 | as predicted; PROVED (`prime_floor`, `regime_prime`, K85) |
| F-b | such centers exist for k = 1, 2 | 386 and 20 below 10^5 | as predicted |
| FT | FALSE | 7 of 8 trees in hand, 157 of 169 level-1 bases | FT FALSE AS STATED, as predicted |
| FT mechanism | an all-deep composite subproduct whose mirror is at depth k | the composite kind at (2600, 1); 604 of 777 paths have a detour through a level-0 column | FALSE AS STATED as the only mechanism |

### 6.2 Counterpoints and adjudications

- FT. Counterpoint: most deep ends are small columns (z = 3, 12, 18: the floor cells (17, 19), (71, 73),
  (107, 109)); every column reaches some twin column (`twin_sink`, C27), and small deep twin columns are reached
  from almost anywhere, so FT failing says little about size. Adjudication: FT is FALSE AS STATED by one tree; it
  was registered as a statement about deep ends, not about size. The size content is read off the same run: 216 of
  777 deep ends lie outside their own window, and the ends reach level 7 (column 30618) from a level-1 tree. The
  keep tree is incomplete for deep ends; whether R_k(n) has own-window deep ends at unboundedly many levels is the
  next question.
- The registered mechanism. Counterpoint: the registered mechanism (an all-deep subproduct) occurs: 7^6 at
  (2600, 1). Adjudication: it occurs in the composite-only paths (89 of 777); 688 of 777 paths go through a column of
  level < 1 (detour). As the only mechanism it is FALSE AS STATED; both kinds are written in section 5.
- F-b range. Counterpoint: the script read M < 10^5, not M < 10^6. Adjudication: the prediction was existence, and
  existence holds in the smaller range; the refuting condition (none below 10^6) cannot hold.
- W1 in the kernel. Counterpoint: W1 is a restatement through K96, so it adds no route. Adjudication: it is the
  form of the weakest one-base statement with one column and a universal over its reach, the shape of
  `twin_iff_reach`; it is recorded as the reach form and adds no step.

### 6.3 The session 142 verdict on the keep tree as a route

- The verdict: keepFree n asks for the split of T^k(6n) -+ 1 with two further residue conditions, so its remaining
  gap is the root question restated.
- Counterpoint: highSink n does not read only the split of the leg. Its tree takes every divisor and every column of
  any level; FT shows it reaches deep twin columns that the keep tree does not.
- Adjudication: the verdict stands for keepFree n as stated (its gap is the same object as levelFree n). It does not
  transfer to highSink n read by depth: the route moves to R_k(n), whose ends come from the splits of the numbers
  2 - d* that the walk builds, not from the split of the leg alone. Its gap is OPEN with the next test (section 8).

## 7. What the selection gives so far

- For the weakest statement (highSink n): deepSink n 1 holds at 157 of 169 level-1 bases without keepSink, with ends
  up to level 7; own-window deep ends at unboundedly many levels from one base would give highSink n and windowFree.
- For levelFree n: nothing new; levelFree n is the one-step case.
- For twinUnb: through `high_twin`.

## 8. Open items and the next test

- CLOSED here: the record points of session 142; W1 (K104); F-a, F-b; the filter check; FT (FALSE AS STATED).
- WRITTEN, kernel-ready: Law ZS (section 5, point 2); W2 (highSinkV n).
- Measurement with no structural content: the counts of path kinds; the level histogram of the deep ends.
- OPEN on the part alone: the 12 level-1 bases with no deep end in R_1(n).
- Next test (for the next session, refuted by one base). Statement DP: "if R_k(n) holds no twin column of level
  >= k, then R_(k+1)(n) holds no twin column of level >= k + 1." The legs of (n, k + 1) are the legs of (n', k) with
  6n' = T(6n), so R_(k+1)(n) = R_k(n'); the test asks whether failing deepSink is carried up the tower of one base.
  Gate: the 12 bases above at k = 1. Predicted structure, to be pre-registered with its numbers before computing:
  FALSE AS STATED, because the split of T(6n) +- 1 is not fixed by the split of 6n +- 1 (C33's stop object). If it
  holds at all 12, the child is the mechanism that carries the failure up the tower.

## 9. Files

- `work/S/session143.md` (this file); `session143a.py` with `session143a_out.txt`; `session143b.py` with
  `session143b_out.txt` (239 kB); `session143_axioms.txt`.
- `C:/dev/primes/proofs/LineSK104Reach.lean` (imports `LineSK103Shallow`); olean written by hand; `LineSAxioms.lean`
  extended with K104.
- `session142.md`: record points applied (sections 3.5, 3.6, 5, 6.2, 7, 8).
- `unstick_S.md`: Part 4, sections 11 to 15.
