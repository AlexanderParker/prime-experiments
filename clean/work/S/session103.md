# Session 103, line S: mirror walks of the two legs landing on one twin column

Parent: session 102 (a whole walk as one trace and one offset; K63). Spawned by the written item W5 of session 102:
two walks with the same word from columns x, x' with x + x' = -2 wsg wC land on y and -y (K56 `word_mirror`), and
the column y carries both end members 1 + 6y and 1 - 6y as rows iff each end member divides its own walk offset. The
brief asks for that condition in the kernel, for the mechanism that forces a mirrored pair of walks (one from each leg)
to land with both end members prime on a column above R, or the exact object that stops it.

Routing note: the brief came from the session primes-ce; primes-e8 is not listed among the live sessions, so the
report goes to the sender, as the peer instructed.

Correction carried from the brief. Sessions 101 and 102 worked a narrowed open statement: the brief of session 102
required the walk's end member to be a twin member above R that is a gate of n. That condition came from the brief,
not from the line. The finding of session 102, section 3 (every gate is a row, so walks add a reading and the walk form
reduces to depth 0 over all levels), holds for the narrowed form only. In the original form the end member need not be
a gate of n. The peer's check (twin bases n <= 300, level 1, walks of length <= 2): 39 of 55 bases reach a twin member
above R, 35 of those 39 through an end member that is not a gate of n (base 2, path 19, 17). The walk route stands open
in its original form.

Open statement (original form). For every twin base n there is a level row p of n and a walk of arrows from p, every row
above L, ending at a twin member above R (R = X + 2 = 6n + 2). The end member need not be a gate of n.

## 1. Pre-registration (written before any computation)

Coordinates. A walk with word w = [k_1, ..., k_d] runs through columns x = x_0, ..., x_d = y with
(1 - 6k_i)(1 - 6x_i) = 2 - (1 - 6x_(i-1)): each row 1 - 6x_i divides the mirror slot of the row before, with cofactor
s_i = 1 - 6k_i. The end member is 1 + 6y, the mirror slot of the last row 1 - 6y. Left leg: -N_k = p* c with
p* = 1 - 6x, c = 1 - 6t. Right leg: N'_k = p'* c' with p'* = 1 - 6x', c' = 1 - 6t'. Y = T^k(6n) = 6 m_k.

What the kernel already decides (read first).
- K57 `align_word_N`, `align_word_N'`: each end member is a row of the opposite leg at level k iff it divides its own
  walk offset. K56 `word_mirror`, `mirror_walk`, `mirror_start_shift`: same word, x + x' = -2 wsg wC iff the ends are
  y and -y, and x' = x - 2 wsg wS y.
- K56 `align_depth0_N`: the partner q = 2 - p* of a left row divides N' iff q | t.
- K59 `pair_both`: 6m - 1 | N_k and 6m + 1 | N'_k iff both divide H_k(n, m) - m^(3^k).
- K50 `arrow_down_*`, `walk_ends`: every arrow goes down except the arrow inside a twin pair, and every walk through prime
  rows reaches a row of a twin pair. K53 `stuck`, `climb_iff_not_stopped`: from a row above L a walk reaches a twin pair
  above L iff its tree is not stopped only at stuck rows (rows whose every arrow is at most L).

M1 (the mirror alignment, part 1). With cwalk w x y, cwalk w x' (-y), the left split at p* = 1 - 6x and the right split
at p'* = 1 - 6x': (1 + 6y | N'_k and 1 - 6y | N_k) iff (1 + 6y | 2 - wE c and 1 - 6y | wE c' - 2). Kernel decides?
Yes, in two halves (K57); the joint statement is a packaging. Prediction: PROVED.

M2 (the tooth law, new). The column y carries 1 - 6y as a row of N_k and 1 + 6y as a row of N'_k iff
(1 + 6y)(1 - 6y) | Y - 6y, iff (1 + 6y)(1 - 6y) | m_k - y. Mechanism: Y - 6y = (Y - 1) + (1 - 6y) = (Y + 1) - (1 + 6y),
and the two members are coprime ((1 - 3y)(1 + 6y) - 3y(1 - 6y) = 1). So the two walk offsets of M1 are readings of one
congruence on the level column, and the word, the start rows and the cofactors c, c' drop out: the mirror alignment of
the two legs as rows is a depth-0 statement about the level column alone. Kernel decides? K59 `pair_both` is an
equivalent form through H_k; the congruence on m_k and the independence from the walk are new. Prediction: PROVED.

M3 (cross cofactors, new). If m_k - y = j (1 + 6y)(1 - 6y), then -N_k = (1 - 6y)(1 - 6 j (1 + 6y)) and
N'_k = (1 + 6y)(1 + 6 j (1 - 6y)): each leg's cofactor column at its member is the tooth index j times the other member
(t = j (1 + 6y), t' = -j (1 - 6y)). Kernel decides? K56 `align_depth0_N` gives (1 + 6y) | t only. Prediction: PROVED.

M4 (size of a tooth landing, new). If m_k != y, then 36 y^2 - 1 <= |m_k - y|. So a mirror landing as rows is either the
level pair itself (y = m_k, the exact alignment of session 102) or a column with 36 y^2 - 1 <= |m_k - y|. Prediction:
PROVED.

M5 (the center of a mirrored pair, original form, new). Same word, ends y and -y: x = xbar + wsg wS y and
x' = xbar - wsg wS y with xbar = -wsg wC, and the walk with word w from xbar lands on column 0 (row 1, the origin). In
numbers p* = c0 - 6 wsg wS y, p'* = c0 + 6 wsg wS y, c0 = 1 + 6 wsg wC. A mirrored pair is one walk of the center to the
origin plus a displacement wsg wS y carried to the two sides. Kernel decides? K56 gives the sum and the shift; the
center walk is new. Prediction: PROVED.

M6 (end members swap). In a mirrored pair the left end member 1 + 6y is the last row of the right walk, and the right
end member 1 - 6y is the last row of the left walk. So when both walks run through prime rows, both end members are
prime and the column y is a twin pair, by construction. Written (an identity).

M7 (two legs, two words, new). cwalk w x y gives cwalk (w ++ [0]) x (-y): the step with cofactor column 0 is the
two-cycle inside the twin pair. So a left walk landing on y and a right walk landing on -y exist (any two words) iff
the walk trees of the two legs reach the same twin pair (one member each, or one member and a final 0-step). Kernel:
`cwalk_swap`. Prediction: PROVED.

Measurement predictions (checks only).
- C1 (tooth law). Twin bases n <= 300 at level 1, n <= 20 at level 2. Every column y with 1 - 6y | N_k and
  1 + 6y | N'_k (enumerated from the divisors of N_k) satisfies (36y^2 - 1) | m_k - y, and conversely for the columns
  with |6y| <= 6|m_k| + 1 enumerated from the divisors of N_k; size law on all. Prediction: 0 exceptions. Landings with
  both members prime above R: only exact alignments (the level pair a twin pair); 0 others.
- C2 (same-word mirrored pairs). From every row >= 5 of N_k, every walk through prime rows of length 1, 2, 3; the right
  start p'* = 2 c0 - p* (c0 = 1 + 6 wsg wC); keep the walk when |p'*| >= 5 is a prime row of N'_k and the reflected
  walk runs through prime rows. Prediction: every kept pair lands on a twin column (0 exceptions); kept pairs above R: 0.
- C3 (two legs, two words, original form). Twin bases n <= 300 at level 1. Landing sets of the walk trees (all depths,
  prime rows >= 5) of N_1 and of N'_1, restricted to twin pairs above R. Predictions: some leg reaches a twin pair above
  R at >= 45 of 55 bases; both legs reach the same twin pair above R at <= 5 of 55 bases.

What would refute: an exception in C1 or C2; C3 outside the predicted counts refutes those counts only.

Scorecard.

| Item | Kernel decides already? | Prediction | Result |
|---|---|---|---|
| M1 mirror alignment as two offsets | yes, in halves (K57) | PROVED | PROVED (`mirror_align`) |
| M2 tooth law, word drops out | equivalent form K59 `pair_both` | PROVED | PROVED (`member_coprime`, `tooth_law`, `tooth_column`, `walk_tooth`) |
| M3 cross cofactors | partly (K56) | PROVED | PROVED (`tooth_cross`) |
| M4 size of a tooth landing | no | PROVED | PROVED (`tooth_size`) |
| M5 center walk to the origin | sum and shift (K56) | PROVED | PROVED (`center_walk`, `mirror_center`) |
| M6 end members swap | identity | written | WRITTEN; checked on 21 pairs, 0 exceptions |
| M7 two words: meet of the two trees | no | PROVED | PROVED (`cwalk_swap`); the bridge PROVED (`leg_arrow_N(')`, `leg_bridge_N(')`) |
| C1 tooth law check | | 0 exceptions; only exact alignments above R | 0 exceptions in 358 columns; above R only the 4 exact alignments |
| C2 same-word mirrored pairs | | all on twin columns; 0 above R | all 21 on twin columns; "0 above R" FALSE AS STATED (12, all zero-column words at exact alignments); 0 with a nonzero column |
| C3 two trees meet above R | | one leg >= 45/55; meet <= 5/55 | one leg 39/55 (FALSE AS STATED); meet 17/55 (FALSE AS STATED), all 17 through a prime leg |

## 2. Setup

- Kernel: `C:/dev/primes/proofs/LineSK64Meet.lean`, importing `LineSK63Word`; 16 theorems, built alone on one thread,
  exit 0, empty log, first build clean. Name check before writing: `mirror_tooth` exists in K48, so the walk form is
  named `walk_tooth`. Audit `session103_axioms.txt`: 847 theorems in 67 files, 0 sorryAx; 14 K64 theorems rest on
  propext, Classical.choice and Quot.sound, `member_coprime` on propext and Quot.sound, `cwalk_swap` on propext.
- Script `session103.py`, output `session103_out.txt`. Twin bases n <= 300 (55 bases) at level 1, n <= 20 (9 bases) at
  level 2 for C1 and C2; level 1 for C3. R = X + 2 = 6n + 2. Walk rows are primes >= 5 of the previous row's mirror
  slot, signed 1 mod 6.

## 3. Results

### The mirror alignment and the tooth law (kernel, K64)

Statement (`mirror_align`, `walk_tooth`). Let two walks have the same word w, the first from the column x of a row
p* = 1 - 6x of the left leg (-N_k = p* c, c = 1 - 6t) landing on y, the second from the column x' of a row
p'* = 1 - 6x' of the right leg (N'_k = p'* c', c' = 1 - 6t') landing on -y. Then

  (1 + 6y | N'_k and 1 - 6y | N_k)  iff  (1 + 6y | 2 - wE c and 1 - 6y | wE c' - 2)  iff  (1 + 6y)(1 - 6y) | Y - 6y.

With Y = 6 m_k (`tooth_column`): iff (1 + 6y)(1 - 6y) | m_k - y. The level column lies on the tooth of y, the
progression y + (36y^2 - 1)Z.

Mechanism. Y - 6y = (Y - 1) + (1 - 6y) = (Y + 1) - (1 + 6y): the left leg is 1 more than Y - 6y plus the lower member,
the right leg is the upper member more. The two members of one column are coprime ((1 - 3y)(1 + 6y) - 3y(1 - 6y) = 1),
so both conditions together are one congruence on the level value. The two walk offsets 2 - wE c and wE c' - 2 are two
readings of that congruence. The word, the start rows and the cofactors drop out: the mirror alignment of the two legs
as rows is a depth-0 statement about the level column alone.

Cross cofactors (`tooth_cross`). On the tooth, m_k - y = j (1 + 6y)(1 - 6y):
-N_k = (1 - 6y)(1 - 6 j (1 + 6y)) and N'_k = (1 + 6y)(1 + 6 j (1 - 6y)). Each leg's cofactor column at its member is the
tooth index j times the other member (t = j (1 + 6y), t' = -j (1 - 6y)); K56 `align_depth0_N` (1 + 6y | t) is the
first half.

Size (`tooth_size`). Off the level pair (m_k != y): 36 y^2 - 1 <= |m_k - y|. A tooth landing is either the level pair
itself (y = m_k, always a landing as divisors, a twin pair iff both legs are prime) or a column with
36 y^2 - 1 <= |m_k - y|.

Check (C1). 358 columns y (every y with 1 - 6y | N_k): the tooth congruence agrees with 1 + 6y | N'_k on all 358,
0 exceptions. 67 landings with y != 0, size law 0 exceptions. 64 of them are the level pair itself (every base and
level); both legs prime at bases 1, 32, 100, 278 (level 1): (197, 199), (7077311, 7077313), (215998199, 215998201),
(4640744627, 4640744629). The 3 others are the column y = 3 or -3, the pair (17, 19), at n = 30, 182, 192 (level 1;
j = 3009, 671913, 788865), below R. Landings above R with both members prime: the 4 exact alignments only.

### The center of a mirrored pair (kernel, K64)

`center_walk`: the walk with word w from the center column -wsg wC lands on column 0 (row 1, the origin).
`mirror_center`: a mirrored pair starts at x = -wsg wC + wsg wS y and x' = -wsg wC - wsg wS y. In numbers
p* = c0 - 6 wsg wS y and p'* = c0 + 6 wsg wS y with the center row c0 = 1 + 6 wsg wC = wE - wsg wS (K57 `wE_eq`). Along
the walk the centers c_i follow the same mirror-and-divide steps (c_i = (2 - c_(i-1)) / s_i) and end at 1; the two
walks are the reflections of each other through the centers: P'_i = 2 c_i - P_i.

End members swap (M6, written). The left end member 1 + 6y is the right walk's last row, and the right end member
1 - 6y is the left walk's last row. When both walks run through prime rows, both end members are prime and the column y
is a twin pair by construction.

Check (C2). 905 left walks of length 1, 2, 3 through prime rows: the center, c0 and the center walk to the origin hold on
all 905, and every reflected walk is a valid walk: 0 exceptions. Kept pairs (the right start 2 c0 - p* a prime row of
N'_k and every reflected row prime): 21, all on twin columns, 0 exceptions.

Pre-registered: "kept pairs above R: 0". FALSE AS STATED. Instance: base 1, level 1, left row 197 = N_1, word (0): the
right start is 2 - (-197) = 199 = N'_1, landing on the column 33 of the pair (197, 199). The 12 kept pairs above R are the
words (0), (0, 0), (0, 0, 0) at the 4 exact alignments (bases 1, 32, 100, 278).
Counterpoint: a word of zero columns is a two-cycle detour (K63 `wE_detour`); with the detours removed these 12 are the
depth-0 exact alignment, the level pair being a twin pair.
Adjudication: the exact statement that holds in range is "same-word mirrored pairs with a nonzero column in the word:
0 of 905 walks, kept or above R". The same-word pair is rigid: the left walk fixes the right start at 2 c0 - p*, one
number, which must be a prime row of the right leg.

### Two words: the meet of the two legs' trees, and the bridge (kernel, K64)

`cwalk_swap`: a walk landing on y followed by the step with column 0 lands on -y (the two-cycle inside the twin pair).
So a left walk landing on y and a right walk landing on -y exist (any two words) iff the walk trees of the two legs
reach the same twin pair.

`leg_arrow_N`, `leg_arrow_N'`, `leg_bridge_N`, `leg_bridge_N'`. The two legs of a level are themselves the two members
of the column m_k: -N_k = 1 - 6 m_k and N'_k = 1 + 6 m_k. The mirror slot of the left leg is the right leg and the mirror
slot of the right leg is the left leg. So the arrows of the whole left leg (column m_k) are the rows of N'_k, the
arrows of the whole right leg (column -m_k) are the rows of N_k, and every walk from a row of one leg extends by one step
to a walk from the whole other leg. When that leg is prime it is a row, and the extended walk runs through prime rows:
the prime leg's tree contains the other leg's tree, and the two legs converge on every twin pair the other leg reaches.

Check (C3), twin bases n <= 300 at level 1, trees of all depths.

| | Count |
|---|---|
| bases with some leg reaching a twin pair above R (any depth) | 39 of 55 |
| the same with walks of depth <= 2 (the peer's count) | 39 of 55 |
| bases where both legs reach the same twin pair above R | 17 of 55 |
| of the 17, through a prime leg (the bridge) | 17 |
| of the 17, with both legs composite | 0 |
| bases with a prime leg at level 1 | 24 |
| bases with a prime leg and no meet above R | 7 (23, 25, 33, 52, 70, 213, 238), each with no leg reaching above R |

Paths of the meets (from `session103_out.txt`): base 2, N' = 1693 prime, N = 19 * 89: left 19 -> 17, right
1693 -> 19 -> 17. Base 7, N = 73961 prime, N' = 37 * 1999: left 73961 -> 1999 -> 1997, right 1999 -> 1997. Base 283,
N prime, N' = 19 * 257667121: the pairs (2729, 2731) and (94349, 94351), each reached by both legs through 257667121.
With a prime leg, the two legs meet above R iff some leg reaches above R: 24 of 24 bases, 0 exceptions.

Pre-registered: "some leg reaches a twin pair above R at >= 45 of 55 bases". FALSE AS STATED: 39 of 55. Instance:
base 23 (and 15 others), no row of N_1 or N'_1 has a walk to a twin pair above R at any depth.
Counterpoint: every arrow outside a twin pair divides the row by at least 5 (K50 `arrow_down_five`), so the tree of a
level-1 row falls below R within a few steps; deeper walks at one level add nothing in range (39 at depth <= 2, 39 at
every depth). The 16 bases are stopped at stuck rows (K53).
Adjudication: the count 39 stands as measured. At a fixed level the depth of the walk is not the free parameter; the
open statement runs over all levels.

Pre-registered: "both legs reach the same twin pair above R at <= 5 of 55 bases". FALSE AS STATED: 17 of 55.
Counterpoint: the prediction treated the two trees as independent. They are not: the two legs are the mirror pair of
one column, and a prime leg's only arrows are the rows of the other leg (`leg_arrow_N`, K50 `arrows_of_multiplier`).
Adjudication: the meets are the bridge, 17 of 17; with both legs composite the meets are 0 of 31 bases in range.

## 4. Mechanism in one paragraph

The two legs of a level are the two members of the level column m: -N = 1 - 6m and N' = 1 + 6m, each the mirror slot
of the other. Every walk law acts on them as on any column pair. As rows: the column y carries its two members as rows
of the two legs iff the level column lies on the tooth of y, m = y mod (1 + 6y)(1 - 6y); the walk offsets of the two
legs are readings of that one congruence, and off the level pair the tooth needs |m - y| >= 36y^2 - 1. Through prime
rows: a mirrored pair with one word is one walk of the center to the origin plus a displacement carried to both sides,
its end members are each other's last rows, so it lands on a twin column by construction; the left walk fixes the
right start, and the pair is rigid. With two words: the whole left leg sees the rows of the right leg in one arrow and
the whole right leg sees the rows of the left leg. When a leg is prime this arrow is a walk step, the prime leg's tree
contains the other leg's tree, and the two legs converge on the same twin pair at every landing of the other leg. That
convergence is forced by construction and cannot be blocked; what it leaves open is the height of the landing (above R),
which K53 reads as the stuck rows of the tree.

## 5. The statement left. OPEN

Statement (two legs, original form). For every twin base n there is a level k at which the walk trees of N_k and
N'_k reach the same twin pair above R.
Proved sufficient condition (`leg_bridge_N(')`): a level k at which one leg is prime and some leg's tree reaches a twin
pair above R.
The exact object that stops the two-leg convergence: the bridge is the arrow from the whole leg; it is a walk of the
kernel at every level (`leg_bridge_N(')`) and a walk through prime rows iff the leg is prime. With both legs composite,
the arrows between the two legs are the rows of the other leg that divide a row's cofactor column (K62
`mirror_offset'`: c' (p'* - 2) = N + 12 t'), and the meets in range are 0.

Single-leg statement (original form, unchanged): for every twin base n there is a level k and a walk through prime rows
from a row of N_k or N'_k to a twin pair above R. At level 1, 16 of 55 bases n <= 300 are stopped (stuck rows, K53).

Next test (proposal). The bridge across levels. A row r of N_k divides T(Y_k) + 2 = Y_(k+1) + 2, and K52's step law
says r is an arrow of a row of N'_(k+1) with cofactor column t iff 4t = 1 mod r (12t = -1 mod r on the other side).
Kernel the cross-level bridge from the rows of level k+1 to the rows of level k, and read the 16 bases stopped at level 1
through it: which of them have a level-2 row whose tree reaches a twin pair above R, and through which arrow.

Prior art: the tooth law is the Chinese remainder theorem on the coprime pair (6y - 1, 6y + 1); the descent to a twin pair
is well-ordering (K50); the bridge is the mirror pair of the level column.

## 6. Ledger

| Statement | Status |
|---|---|
| mirror walks of the two legs align as rows iff each end member divides its own offset | PROVED (`mirror_align`) |
| that joint condition iff (1 + 6y)(1 - 6y) divides Y - 6y, iff it divides m_k - y; the word drops out | PROVED (`tooth_law`, `tooth_column`, `walk_tooth`) |
| cross cofactors on the tooth: t = j (1 + 6y), t' = -j (1 - 6y) | PROVED (`tooth_cross`) |
| off the level pair, 36 y^2 - 1 <= abs(m_k - y) | PROVED (`tooth_size`) |
| a mirrored pair is the center walk to the origin plus the displacement wsg wS y | PROVED (`center_walk`, `mirror_center`) |
| end members of a mirrored pair are each other's last rows; prime rows land on a twin column | WRITTEN (identity); 21 pairs, 0 exceptions |
| a walk to y plus the step 0 lands on -y | PROVED (`cwalk_swap`) |
| the bridge: the arrows of a whole leg are the rows of the other leg; walks extend across | PROVED (`leg_arrow_N(')`, `leg_bridge_N(')`) |
| tooth law, size law checks | MEASURED: 358 columns, 0 exceptions; 67 landings, 0 exceptions |
| same-word mirrored pairs above R: 0 | FALSE AS STATED (base 1, word (0)); with a nonzero column: 0 of 905 |
| some leg reaches above R at >= 45 of 55 | FALSE AS STATED (39 of 55; base 23 stopped) |
| both legs meet above R at <= 5 of 55 | FALSE AS STATED (17 of 55, all through a prime leg) |
| with a prime leg, meet above R iff some leg reaches above R | WRITTEN both ways (a prime leg's arrows are exactly the rows of the other leg), kernel direction `leg_bridge_N(')`; MEASURED 24 of 24, 0 exceptions |
| two legs meet on a twin pair above R at some level, every twin base | OPEN (next test: the bridge across levels) |
