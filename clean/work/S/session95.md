# Session 95, line S: alignment of the two legs at a twin pair

Parent: session 94 (the escaping branches in the mirror coordinate; K55). Spawned by the session 94 law
`landing_mirror` (two parents landing with the same cofactor on the two members of a mirror pair sit mirror about
-k_s) and by the owner's point that a mirror walk of the left leg may align with a mirror walk of the right leg by
construction. This session reads the word-level landing mirror and the twin pairs that both legs reach.

## 1. Pre-registration (written before any computation)

Coordinate as in session 94. A signed number m = 1 mod 6 sits at column k, m = 1 - 6k; carry a (+) b = a + b - 6ab;
turn k -> -k. A step r -> q with cofactor s (column k_s, s = 1 - 6 k_s) is k_s (+) k_q = -k_r, i.e.
s k_q = -k_r - k_s. A word is the list of cofactor columns (k_1, ..., k_d) of a walk, first step first.

Word constants, defined head first: S(w) = s_1 ... s_d; g(w) = (-1)^d; C([]) = 0,
C(k :: w) = -g(w) k + (1 - 6k) C(w). The end map of a word: a walk with word w from column x to column y satisfies
S(w) y = g(w) x + C(w), so A_w(x) = a_w x + b_w with a_w = g/S and b_w = C/S.

### Part 1: the word-level landing mirror

Does K50 to K55 decide it? K55 `landing_mirror` is the length-1 case (S = s, g = -1, C = -k_s, so
x + x' = -2 k_s). The kernel has no composed word.

Statement 1a (end map): every walk with word w from x to y has S(w) y = g(w) x + C(w). PROVED (kernel) predicted.
Statement 1b (composition): S(w1 ++ w2) = S(w1) S(w2), g(w1 ++ w2) = g(w1) g(w2),
C(w1 ++ w2) = g(w2) C(w1) + S(w1) C(w2); and a walk with word w1 ++ w2 is a walk with w1 followed by a walk with w2.
PROVED (kernel) predicted.
Statement 1c (word mirror): two walks with the same word w, from x to y and from x' to y', have y' = -y iff
x + x' = -2 g(w) C(w). PROVED (kernel) predicted; `landing_mirror` is the length-1 instance.
Statement 1d (backward walk, added): the backward step x = -s y - k is a polynomial, so every column y has, for
every word w, exactly one start column x with a walk of columns (all integers) from x to y. Hence the same-word
mirror start x' = -2 g C - x is always an integer, and it is the start of the backward walk from -y.
Prediction: PROVED (kernel); this settles the integrality part of the peer's F2 for every word.

### Part 2: the same-word mirror

Does K50 to K55 decide it? 1d (new) decides integrality. Whether x' holds a row, whether every column of the
backward walk from -y holds a row, and whether x' is a row of the level pair: not decided.

Statement 2a (F2 on the full trees, every walk from a level row to a twin member above L, not only the first found):
x' is an integer in every case (by 1d). Prediction for the rest: x' holds a signed prime in a minority; the whole
mirror walk holds rows at every column in fewer; x' is a row of the same level pair in 0 cases.
Refuted if x' is a level row in at least one case (instance to be read for its mechanism).

Mechanism to be stated: x' = -x - 2 g C. The mirror point -g C has |C| below |S| (to be checked), while |x| is about
|S| |y| with |y| above n; so x' sits near the turned start -x, offset by 2 g C. The turned start of a level row p
holds 2 - p*, whose factors are p's own arrows. Prediction: the v3 and size checks show no constraint that places
x' among the level rows; the level rows are the factors of N and N', which the word does not see.

Counterpoint: the owner's statement does not require the same word on both legs. Adjudication to follow Part 3.

### Part 3: the aligned pairs

Does K50 to K55 decide it? K54 `partner_tooth_N`, `partner_tooth_N'` decide when a row of N' is an arrow of a row
of N (r | t, t the column of the cofactor); that is a join of the two legs at depth 0. Nothing in the kernel ties
two walks with different words.

Statement 3a (two-word line, added before computing): for walks with words w from x to y and w' from x'' to -y,
g(w) S(w') x + g(w') S(w) x'' = -(S(w') C(w) + S(w) C(w')). PROVED (kernel) predicted. This is candidate (ii) of
the peer: the two starts lie on a line fixed by the two words together; it is a mirror about a point only when
S(w) = +-S(w').

Questions, each answered exactly on the 7 aligned pairs (both members reached, from different legs) and on the 47
members reached from both legs:
(i) are the two words related by a fixed map (same word, turned word, partner tooth at the first step)?
Prediction: no fixed map; refuted if one map ties all 7.
(ii) the two-word line 3a holds in all 7 (it is a theorem); the question is whether the line is a mirror
(S(w) = +-S(w')). Prediction: not in general.
(iii) do the two walks share a row before the landing? Prediction: for the 47 members reached from both legs,
some share a row (the legs join through the partner tooth or later), and others reach the member through
different last parents.

Facts F1 to F4 of the peer: predicted to reproduce (F3 and F4 use the full reachable sets of each leg).

### Part 4

The open statement in the alignment form and one next test.

## Setup

Twin bases n with 6n - 1, 6n + 1 prime, n <= 3000 (314 bases), level 1: x = T(6n), N = x - 1, N' = x + 1,
m1 = x / 6. The N leg starts at the primes above L dividing N, the N' leg at those dividing N'. A walk follows
arrows to rows above L and stops at a twin member above L. "Full trees": every simple walk in each leg (299 walks,
152 of depth 0 and 147 of depth >= 1; no enumeration cap was reached). Script `session95.py`, output
`session95_out.txt`.

## Part 1. The word-level landing mirror. PROVED (`LineSK56Align`)

The laws, for every word and all columns:

- `cwalk`, `wS`, `wsg`, `wC`: a walk with word w = [k_1, ..., k_d] (cofactor columns, first step first) from column
  x to column y; S(w) = s_1 ... s_d, g(w) = (-1)^d, C defined head first.
- `cwalk_affine`: S(w) y = g(w) x + C(w). The end map is A_w(x) = (g x + C)/S.
- Composition (`wS_append`, `wsg_append`, `wC_append`, `cwalk_append`): S(w1 w2) = S(w1) S(w2),
  g(w1 w2) = g(w1) g(w2), C(w1 w2) = g(w2) C(w1) + S(w1) C(w2), and a walk with word w1 w2 is a walk with w1 followed
  by a walk with w2.
- `cwalk_back`, `cwalk_start_unique`: the backward step x = -s y - k is a polynomial in y. Every column y has, for
  every word, exactly one start column with a walk of integer columns to y.
- `word_mirror`: walks with the same word from x to y and from x' to y' have y' = -y iff x + x' = -2 g(w) C(w).
  `word_mirror_one` is the length-1 case: x + x' = -2 k, which is `landing_mirror` of K55, as pre-registered.
- `mirror_walk`: the same-word mirror start x' = -2 g C - x always carries a walk of integer columns to -y.
- `mirror_start_shift`: x' = x - 2 g S y. In numbers, with P = 1 - 6x the start and P' = 1 - 6x' the mirror start,
  P' = P + 12 g S y: the mirror start is the start shifted by twice the word's product times the end column.
- `wsg_abs`, `wC_lt`: |C(w)| < |S(w)| for every word. So the mirror point -g C lies within |S| of home, and from
  S y = g x + C, |S| (|y| - 1) < |x|.

Checks: 1a on the 147 walks of depth >= 1 in the full trees, 0 exceptions; 1d (the mirror start is the start of the
backward walk from -y), 0 exceptions.

Prior art: composition of affine maps over Q; the end map is a Moebius-type product of the steps' matrices.

## Part 2. The same-word mirror

### 2.1 Results

| trees | walks of depth >= 1 | x' integer | x' holds a signed prime | whole mirror walk holds rows | x' a prime of N N' |
|---|---|---|---|---|---|
| first found (one parent per row, as session 94) | 100 | 100 | 16 | 13 | 0 |
| full (every walk in each leg) | 147 | 147 | 23 | 18 | 0 (above L and at any size) |

The peer's F1 (152 at depth 0, 100 at depth >= 1) and F2 (16, 13, 0) reproduce exactly, 0 differences.

The integrality of x' is PROVED for every word (`mirror_walk`). The rest is MEASURED.

Instances of x' holding a prime: base 2, N' leg, walk 1693 -> 19, word [15], x' = 252, number -1511 (1511 prime, not
a factor of N N' = 1691 * 1693); base 3, walk 5779 -> 109, word [9], x' = 945, number -5669; base 38, walk
33013 -> 3001, word [2], x' = 5498, number -32987.

### 2.2 Mechanism

The same-word mirror start is the start of the backward walk from the partner member -y, and
x' = -x + 2(-g C): the turned start -x shifted by twice the mirror point. Since |C| < |S| (`wC_lt`) and
|S|(|y| - 1) < |x|, the shift is small against |x|: in all 147 walks |x' + x| < |x|, so x' sits on the side of the
turned start, near it. The turned start of a level row p holds 2 - p*, whose factors are p's own arrows. In numbers
P' = P + 12 g S y (`mirror_start_shift`): the word and the landing fix P' from P exactly, and nothing in the word
refers to the factors of N and N'. A level row at x' needs P' to divide N or N'; the construction places P' near the
turned start 2 - P, a number whose factors are the arrows of P, not the rows of the level pair.

Depth: v3(x') = v3(x) in 24 of 147. By `mirror_start_shift` and `cplus_strict` style reasoning (3 does not divide
S), v3(x') = v3(x) whenever v3(y) > v3(x); the level pair's own depth v3(m1) = v3(n) + 1 (`level_pair_v3`) places no
condition on a single row's column (`split_one_low` constrains only the shallowest parts of the whole split), so
depth gives no tie between x' and the level rows.

The one case where the same-word mirror start is a level row by construction is the empty word: C = 0, x' = -x, and
the start pair is (x, -x). That is a level row of N at column x and a level row of N' at column -x, i.e. the level
pair holding a twin pair at depth 0 (Part 3).

### 2.3 Counterpoint and adjudication

Counterpoint: the owner's statement does not ask for the same word on both legs. A left-leg walk with word w and a
right-leg walk with a different word w' may land on the two members of one twin pair.

Adjudication: the same-word mirror start is a level row in 0 of 147 walks; this measures the same-word mirror only.
The two-word case is governed by `two_word_line` (Part 3) and is read on the data there. The owner's statement stands
as stated, with the same word dropped.

## Part 3. The aligned pairs

### 3.1 The seven aligned pairs

The peer's F3 and F4 reproduce exactly: 245 twin pairs above L reached; members from the N leg only 106, from the
N' leg only 99, from both legs 47; 7 pairs with both members reached.

All 7 are the level pair itself: N and N' both prime, each member reached at depth 0 from its own leg, with the
empty word on both sides.

| base n | L | level column m1 | v3(m1) | N leg walk | N' leg walk |
|---|---|---|---|---|---|
| 1 | 5 | 33 | 1 | [197], column 33 | [199], column -33 |
| 32 | 191 | 1179552 | 1 | [7077311] | [7077313] |
| 100 | 599 | 35999700 | 1 | [215998199] | [215998201] |
| 278 | 1667 | 773457438 | 1 | [4640744627] | [4640744629] |
| 1145 | 6869 | 54040447065 | 1 | [324242682389] | [324242682391] |
| 1690 | 10139 | 173765118930 | 1 | [1042590713579] | [1042590713581] |
| 2280 | 13679 | 426684665160 | 2 | [2560107990959] | [2560107990961] |

Words: empty on both legs (S = 1, g = 1, C = 0). Start columns: m1 and -m1, mirror about home. The two walks are
the level mirror pair itself.

Candidates:
(i) a fixed map between the words: on these 7 both words are empty. No two-word alignment of nonempty words occurs
in range, so no map between nonempty words is exhibited. MEASURED.
(ii) `two_word_line` (PROVED, kernel): walks with words w (to y) and w' (to -y) from x and x'' satisfy
g(w) S(w') x + g(w') S(w) x'' = -(S(w') C(w) + S(w) C(w')). The two starts lie on a line fixed by the two words
together; it is a mirror about a point iff S(w) = +-S(w'). On the 7 pairs it reads x + x'' = 0: the level pair.
(iii) a shared row: the 7 walks share no row; each is one row.

### 3.2 The depth-0 alignment law. PROVED (`align_depth0_N`, `align_depth0_N'`)

For a row p of N with -N = p* c, c = 1 - 6t, the partner q = 2 - p* (the other member of p's mirror pair) divides
N' iff q divides t. The same holds for a row p of N' and its partner dividing N.

Proof in the construction: N' = 12 t + q c (from -N = p* c and p* = 2 - q), and q is prime to 12. So q | N' iff
q | 12 t iff q | t.

So a depth-0 aligned pair is a level row p of N whose partner tooth catches its own twin partner: the partner
tooth law of K54 applied to the one row of N' that is p's mirror. The trivial case t = 0 is N = p prime; then
N' = q, the level pair is the twin pair. A depth-0 alignment with t != 0 needs q | t with |t| about N/(6p), so
p q at most about N/6; in range there are none.

### 3.3 The members reached from both legs: the legs meet only through a prime level number

| quantity | value |
|---|---|
| members reached from both legs | 47 |
| bases whose two legs share a row | 77 |
| of them, every shared row lies below a level row of one leg that the other leg reaches | 77 |
| depth at which the other leg first reaches that level row | 1 in all 101 entries |
| the entry is the partner tooth (the entered row divides t) | 101 of 101 |
| the entering level row has t = 0 (it is its whole level number, a prime) | 77 of 77 entering rows |
| entries with t != 0 | 0 |

Mechanism. When one level number, say N', is prime and N is not, N' is not a twin member above L, so its walk
continues, and its arrows are exactly the rows of N (`level_arrows_N'`, K54). The N' leg then contains the whole
N leg. Every one of the 47 members reached from both legs is reached this way: 22 lie below a level row of N
reached from N' (or the mirror), and the other 25 are themselves level rows of one leg, entered in one step from
the prime level number of the other leg. Instances: base 2 (N' = 1693 prime, N = 19 * 89): the N leg reaches 19 at
depth 0, the N' leg reaches it by 1693 -> 19. Base 18: the N leg walk 971 -> 139 and the N' leg walk
1259389 -> 971 -> 139 share 971.

So (iii) holds for every two-leg member in range: the second leg's walk is the first leg's walk entered through the
prime level number. The two legs meet through K54's tooth 0 and through nothing else on this range.

### 3.4 What ties the two walks, and where they are independent

What ties them, PROVED: for any two walks landing on the two members of one mirror pair, `two_word_line`.
For the same word, `word_mirror`. At depth 0, `align_depth0_N`: the tie is the partner tooth q | t.

Where they are independent: the two-word line fixes x'' from x once both words are chosen, but whether the column
x'' holds a row of N' (and whether every intermediate column of the backward walk holds a row) is the factorisation
of N' and of the numbers along the backward walk. These are free of the word and of x. On this range, every
alignment is the level pair itself (the empty word on both legs, t = 0 on both sides).

## Part 4. The statement left

Alignment form, OPEN. For every twin base n there are a level k, a row p of N_k, a row p' of N'_k, words w and w'
such that the backward walks with w and w' from the two members (y, -y) of a mirror pair of rows with y > n end at
p and p' (all intermediate columns holding rows). By `two_word_line` the start columns then satisfy
g S' k_p + g' S k_p' = -(S' C + S C'). At depth 0 on both legs this is `align_depth0_N`: q | t.

Reading of Part 3: a single leg reaching one twin member above L already reaches a twin pair (the member's partner
is prime by definition), so the climb statement of session 94 does not need both legs. Alignment of both legs at
one pair beyond the level pair occurs 0 times at level 1 on the 314 bases; the depth-0 law says exactly what it needs:
a level row whose partner divides the column of its cofactor.

Next test (proposal only, not started): the depth-(1, 0) alignment law. Derive, as `align_depth0_N` did at depth 0,
the exact congruence on (t, s) under which a row p of N with cofactor column t steps with cofactor s onto a twin
member A whose partner B = 2 - A* divides N' (the right leg reaching B at depth 0), prove it in the kernel, and
test it on the level-1 trees for every base to column 3000 by direct reading of t, s and N'.

## Laws (with hypotheses)

| name | statement | status |
|---|---|---|
| `cwalk_affine` | a walk with word w from x to y has S y = g x + C | PROVED |
| `wS_append`, `wsg_append`, `wC_append`, `cwalk_append` | composition of words | PROVED |
| `cwalk_back`, `cwalk_start_unique` | one start column per end column and word | PROVED |
| `word_mirror` | same word lands on (y, -y) iff x + x' = -2 g C | PROVED |
| `mirror_walk`, `mirror_start_shift` | x' = -2gC - x always walks to -y; x' = x - 2 g S y | PROVED |
| `wC_lt` | |C| < |S| for every word | PROVED |
| `two_word_line` | g S' x + g' S x'' = -(S' C + S C') | PROVED |
| `align_depth0_N`, `align_depth0_N'` | partner q of a row of N divides N' iff q | t | PROVED |
| same-word mirror start is a level row | 0 of 147 (full), 0 of 100 (first found) | MEASURED |
| legs meet only below a prime level number | 77 of 77 bases, 101 of 101 entries at depth 1 | MEASURED |
| both members of a twin pair above L reached | 7 pairs, all the level pair itself | MEASURED |

FALSE AS STATED items: none this session. The pre-registered refutation in Part 2 (x' a level row) did not occur.

Scorecard: 1a to 1d as predicted (PROVED). 2a as predicted (23 and 18 of 147; 0 level rows). 3a as predicted
(PROVED). (i) no map: as predicted. (iii): the prediction "some share a row, others through different last
parents" is corrected: all 47 come through the prime level number; the 25 counted first as separate are level rows
of one leg entered in one step from the other leg's prime level number.

## Kernel

`proofs/LineSK56Align.lean` imports `LineSK55Mirror`; 19 theorems; built alone on one thread, exit 0, empty log.
Audit (`session95_axioms.txt`): 705 theorems in 59 files, 0 sorryAx; `cwalk_append` uses no axioms; `wsg_sq`,
`wS_append`, `wsg_append`, `wC_append`, `cwalk_back`, `coprime_twelve` use propext or propext and Quot.sound; the
other 12 use propext, Classical.choice, Quot.sound.

## Ledger

| row | status | where |
|---|---|---|
| word end map and composition | PROVED | `cwalk_affine`, `wS_append`, `wsg_append`, `wC_append`, `cwalk_append` |
| word-level landing mirror | PROVED | `word_mirror`, `word_mirror_one`, `mirror_walk`, `mirror_start_shift` |
| mirror point within the word's product | PROVED | `wC_lt` |
| two-word line | PROVED | `two_word_line` |
| depth-0 alignment is the partner tooth of the own partner | PROVED | `align_depth0_N`, `align_depth0_N'` |
