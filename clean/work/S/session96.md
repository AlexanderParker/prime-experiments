# Session 96, line S: the alignment law at every depth, the size law, the one-leg form

Parent: session 95 (alignment of the two legs; K56). Spawned by the session 95 depth-0 law `align_depth0_N`
(the partner q of a row of N divides N' iff q divides the cofactor column t) and by the reading that every
alignment in range is the level pair itself. This session writes the alignment condition for a walk of any length
as one congruence, decides what size allows, and writes the one-leg landing in the same coordinates.

## 1. Pre-registration (written before any computation)

Coordinate as in sessions 94 and 95. Word w with S = wS w, g = wsg w, C = wC w; a walk from x to y has
S y = g x + C (`cwalk_affine`). A row p of N: -N = p* (1 - 6t), t the cofactor column. The walk from x = k_p lands
at column y; the number at -y is q = 1 + 6y (the partner of the end row). Alignment at depth (d, 0): q | N'.

New word constant, defined head first: E([]) = 2, E(k :: w) = 2 - (1 - 6k) E(w). It is the start number of the
backward walk with word w from the number 2 (column -1/6, the column where q = 0).

### Part 1: the alignment congruence

Do K50 to K56 decide it? K56 `cwalk_affine` gives the end map; `align_depth0_N` is the empty-word case. The
composed congruence is not in the kernel.

Statement 1a (D1, exact form): for every walk with word w from x to y, p* = 1 - 6x = E - g S q, and
E = 1 + g S + 6 g C. So p* = E mod q. Prediction: PROVED (kernel); 0 exceptions on every walk prefix.
Statement 1b (D2): for a row p of N, q | N' iff q | 2 - E (1 - 6t); for a row of N', q | N iff q | E (1 - 6t) - 2.
Prediction: PROVED (kernel); with the empty word (E = 2) it is `align_depth0_N` (q | 12 t iff q | t).
Statement 1c (D3): E (1 - 6t) = 2 forces t = 0 and E = 2. Prediction: PROVED, directly from 1 - 6t dividing 2
(|1 - 6t| >= 5 for t != 0).
Statement 1d (D3, the word part): the peer's form "E = 2 forces the empty word, by wC_lt". Prediction: FALSE AS
STATED. Instance: the word [k, 0] (second cofactor s = 1) has E = 2 - (1 - 6k)(2 - 1 * 2) = 2 for every k, with
S = 1 - 6k != 1. Corrected statement: a word with no cofactor 1 (no letter 0) and E = 2 is empty; PROVED predicted.
In walks a cofactor 1 is a step r -> q with q* = 2 - r*, i.e. r is a twin member; walks stop at twin members, so no
walk has the letter 0 (prediction: 0 occurrences). Also E = 1 + g mod 6 (2 for even length, 0 for odd).

### Part 2: the size law

Do K50 to K56 decide it? `wC_lt` bounds C by S. The kernel has no size statement for an alignment.

Statement 2a (size law): if q | N', |q| > 7 and E (1 - 6t) != 2, then (|q| - 2)(|q| - 7) <= 7 N. Derivation:
|q| <= |2 - E c| <= 2 + |E| |c| with |E| <= 7|S| - 5 (from |C| <= |S| - 1); and |S| |q| = |E - p*| <= |E| + |p|,
so |S| (|q| - 7) < |p|; multiplying, (|q| - 2)(|q| - 7) <= 7 |S| |c| (|q| - 7) <= 7 |c| |p| = 7 N. Prediction:
PROVED (kernel).

Reading: the size law leaves the band L < q < about sqrt(7N) open at every base (N is about (6n)^3, so the band's top
is about 2.6 (6n)^1.5, above L for every n). So size does not rule out t != 0 alignments at any size. Prediction:
the decision is "allowed by size above L at every n"; the congruence fixes t modulo q (one class), and the level
structure fixes t as the cofactor column of p in T(6n) - 1. An instance of the congruence with a nonempty word and
t != 0 is built by choosing the word and solving for t; the level constraint (N = T(6n) - 1 with q above L) is then
a condition on the class of n modulo p q together with n < q/6, which the congruences do not control.

### Part 3: the one-leg form

Do K50 to K56 decide it? K55 `sole_step_dvd` gives each column's depth from the previous one and the cofactor;
K56 gives y from x and w. Primality is never decided by the kernel.

Statement 3a: for a walk from a level row with word w, the start column and the word fix y exactly, hence q, the
class p* = E mod q, every v3 along the walk and the mirror point; |y| > n holds for every row above L. The only
item a landing adds is the primality of q (the split of the number at the turned end column into one part).
Prediction: holds on all 152 depth-0 and 147 depth >= 1 landings; at every non-landing walk end the same fixed
quantities hold and q is composite. Refuted by a landing where some quantity other than q's primality is not fixed
by the start column and the word.

### Part 4

The open statement sharpened, and one next test.

## Setup

Twin bases n <= 3000 (314), level 1, both legs, every simple walk to a twin end (as session 95) and every prefix of each walk,
read as a walk from its level row to its last row: 494 distinct prefixes (per base and leg). Script
`session96.py`, output `session96_out.txt`.

## Part 1. The alignment congruence. PROVED (`LineSK57Size`)

- `wE`, `wE_eq`: E(w) = 1 + g S + 6 g C, with E([]) = 2 and E(k :: w) = 2 - (1 - 6k) E(w). E is the start number of
  the backward walk with word w from the number 2.
- `walk_start_number` (D1, exact form): every walk from x to y has 1 - 6x = E - g S q, q = 1 + 6y. So the start
  number is E modulo q (`start_mod_q`). The quotient is fixed too: (p* - E)/q = -g S.
- `align_word_N` (D2): for a row p of N, -N = p* (1 - 6t), walking with w to y: q | N' iff q | 2 - E (1 - 6t).
  `align_word_N'`: for a row of N', q | N iff q | E (1 - 6t) - 2. The reason is
  N' = (2 - E c) + q g S c, with c = 1 - 6t.
- `align_word_nil`, `align_word_nil_iff`: the empty word gives 2 - 2c = 12 t, so q | t; this is `align_depth0_N`.
- `wE_six`: E = 1 + g mod 6 (2 for even length, 0 for odd).
- `align_exception` (D3, t part): E c = 2 forces t = 0 and E = 2, because 1 - 6t divides 2 and |1 - 6t| >= 5 for
  t != 0. The mod 6 argument is not needed.
- `wE_no_one`, `align_exception_word` (D3, word part, corrected): a word with no letter 0 (no cofactor 1) has
  E != 0, and E = 2 only for the empty word. So E c = 2 with no letter 0 holds exactly for (empty word, t = 0).

Checks on the 494 prefixes: E = 1 + gS + 6gC and p* = E - gSq, 0 exceptions; E = 1 + g mod 6, 0 exceptions;
q | (other level number) iff the congruence, 0 exceptions. E = 2 on 293 prefixes, all of them depth 0 (empty word).
Words with the letter 0: none.

### FALSE AS STATED: "|E_w| = 2 forces wS = 1, wC = 0 (the empty word)"

Instance: the word [k, 0] (any first cofactor, second cofactor s = 1) has E = 2 - (1 - 6k)(2 - 1 * 2) = 2, with
S = 1 - 6k: for k = 1, S = -5, C = 1, E = 2. Computed: E([k, 0]) = 2 for k = -3, ..., 3 with S = 19, 13, 7, 1, -5,
-11, -17. The mechanism: the backward walk from the number 2 through a cofactor 1 lands at 0 (2 - 1 * 2), and any
step from 0 returns to 2. So E = 2 exactly for words made of blocks (k, 0).

Counterpoint: a letter 0 is a step r -> q with q* = 2 - r*, i.e. r and q are the two members of one mirror pair of
rows: r is a twin member. A walk row r above L that is a twin member is either above L as a pair (the walk stops
there) or r = 6n + 1, whose cofactor-1 arrow is L itself, not above L. So no walk contains the letter 0 (0 of 494).

Adjudication: the peer's conclusion holds for every walk, by `align_exception_word` with the hypothesis "no letter
0", which the stop rule supplies. The statement as written (from `wC_lt` alone, for every word) is refuted by [k, 0].

## Part 2. The size law

### 2.1 The law. PROVED (`wE_abs`, `align_size_law`)

`wE_abs`: |E| <= 7|S| - 5 (from |C| <= |S| - 1, `wC_lt`).

`align_size_law`: for a row p of N walking with w to y, if q | N', |q| > 7 and E (1 - 6t) != 2, then
(|q| - 2)(|q| - 7) <= 7 |N|.

Proof in the construction: |q| <= |2 - E c| <= 2 + |E| |c| <= 2 + (7|S| - 5)|c|, so |q| - 2 <= 7 |S| |c|. And
|S| |q| = |E - p*| <= |E| + |p| <= 7|S| - 5 + |p|, so |S| (|q| - 7) <= |p|. Multiplying the two and using
|p| |c| = |N|: (|q| - 2)(|q| - 7) <= 7 |S| |c| (|q| - 7) <= 7 |c| |p| = 7 |N|.

### 2.2 The decision: size allows an alignment above L at every base

The law confines a nonempty-word or t != 0 alignment to |q| below about sqrt(7N) + 5. With N = 216 n^3 - 18 n - 1,
7N > 36 n^2 for every n >= 1, so the band L < |q| < sqrt(7N) is never empty: its top is about 2.6 (6n)^1.5.
Checked: sqrt(7N) > L at 314 of 314 bases. So the size law does not rule out a t != 0 alignment at any size.

On the data the law has nothing to act on: the 57 aligned prefixes (q dividing the other level number) are all the
empty word with t = 0, i.e. a prime level number whose partner q = 2 - p* is the other level number itself. Aligned
prefixes with t != 0: 0; with a nonempty word: 0.

### 2.3 An instance of the congruence, built by solving for t

Choose the twin pair (107, 109) at columns (18, -18), so q = 109, and one step p -> 107 with cofactor s = 91
(letter -15). Then p* = 2 - s A* = 2 + 107 * 91 = 9739 (prime), E = -180, and the congruence
109 | 2 - E (1 - 6t) fixes t = 69 mod 109. With M = -p* (1 - 6 * 69) = 4022207: M + 2 = 109 * 36901. So the pair
(M, M + 2) is aligned at depth (1, 0) with t != 0 and a nonempty word: the congruence and the size law allow it.

The level constraint. (M, M + 2) must be (T(6n) - 1, T(6n) + 1) with 107 above L, i.e. n <= 18. The congruences fix
n modulo |p| q:
- 9739 | T(6n) - 1 for n in the classes 1069, 2487, 6183 mod 9739;
- 109 | T(6n) + 1 for n in the classes 22, 90, 106 mod 109;
- together, 9 classes of n mod 1061551, the least being 40025. None is at most 18.

A first choice, (101, 103) with s = 7 and p* = 709, has no level class at all: no n has 709 | T(6n) - 1 or
103 | T(6n) + 1. The level rows sit at class +-1 mod 9 (709 = 7 mod 9, 103 = 4 mod 9); the second choice was made
with q = 1 mod 9 and s = 1 mod 18 so that p* = 1 mod 9.

Mechanism. The word and the twin pair fix p* and the class of t mod q; the level numbers fix t from n. For a given
(p, q), the n that make both level rows are a set of classes modulo |p| q (3 by 3 here), while "q above L" asks
n < q/6. The congruences place the classes; they do not place a class representative below q/6. That is the exact
point where a t != 0 alignment is decided, and it is a statement about the least representatives of the classes
of n, not about size.

Prior art: the prime factors of Y^3 - 3Y +- 1 (3 not dividing Y) are +-1 mod 9; this is the splitting law of the
cubic field of conductor 9 (session 93's class law at level 1).

## Part 3. The one-leg form

Statement: a walk from a level row p with word w lands on a twin member above L iff the number at -y,
q = 1 + 6y, is prime and |y| > n, where y = (g k_p + C)/S.

What the start column and the word fix exactly (as integers, by the kernel):
- the end column y (`cwalk_affine`), hence the end number 1 - 6y and q;
- the class p* = E mod q, with quotient -g S (`walk_start_number`);
- the 3-depth of every column along the walk (`sole_step_dvd`, step by step from k_p and the letters);
- the mirror point -g C, within |S| of home (`wC_lt`), and the same-word mirror start x' = x - 2gSy.

| reading on the 494 prefixes | count |
|---|---|
| y from the end map | 494 |
| p* = E mod q | 494 |
| 3-depth chain from k_p and the letters | 494 |
| |y| > n | 494 |
| landings (end a twin member above L): depth 0 / depth >= 1 | 152 / 147 |
| landings with q prime | 299 of 299 |
| non-landing walk ends | 195 |
| non-landing ends with q prime | 0 |

The pre-registered statement holds: given the start column and the word, the only item a landing adds is the
primality of q, the number at the turned end column. |y| > n is automatic for every row above L except 6n + 1 (at
column -n), which is never the end row of a walk here.

Counterpoint: the word is not free data. Each letter is the cofactor of the chosen part in the split of the number
at a turned column 2 - r*. So "fixed by the start column and the word" places all the splits along the walk inside
the word.

Adjudication: the one-leg landing is a chain of splits, each with a part above L, ending at a turned column whose
split has one part. Forced by the level structure: k_p (the split of the level number). Forced by the walk's own
splits: the letters. Forced by both, exactly: y, q, the class of p* mod q, the 3-depths, the mirror point. Free at the
landing: the primality of q.

## Part 4. The statement left

One-leg form, OPEN: for every twin base n there are a level k, a row p of N_k or N'_k, and a chain of splits from p
(each split with a part above L, letters w) whose end column y has q = 1 + 6y prime. Its end is fixed by
y = (g k_p + C)/S and p* = E - g S q.

Alignment form, OPEN: the same with q also dividing the other level number, which is exactly
q | 2 - E (1 - 6t) (`align_word_N`), confined to |q| < about sqrt(7 N_k) (`align_size_law`) unless the word is empty
and t = 0. For a given pair (p, q) the bases that satisfy both level conditions form classes of n modulo |p| q.
Whether one of them lies below q/6 is the open point.

Next test (proposal only, not started): the order law of the level rows. For a prime r and u a root of
z^2 - 6n z + 1 modulo r, T_k(6n) = u^(3^k) + u^(-3^k); so r | N_k iff u has order 2 * 3^(k+1), and r | N'_k iff u has
order 3^(k+1). Prove the identity and the two order statements in the kernel. Then read, for the bases in range,
which twin pairs above L are rows at some level, so that the class condition on n mod |p| q becomes a condition on
the level k for a fixed base.

## Laws (with hypotheses)

| name | statement | status |
|---|---|---|
| `wE_eq` | E = 1 + g S + 6 g C | PROVED |
| `walk_start_number`, `start_mod_q` | p* = E - g S q, so p* = E mod q | PROVED |
| `align_word_N`, `align_word_N'` | q | N' iff q | 2 - E c; q | N iff q | E c - 2 | PROVED |
| `align_word_nil`, `align_word_nil_iff` | empty word: q | t | PROVED |
| `wE_six` | E = 1 + g mod 6 | PROVED |
| `align_exception` | E c = 2 forces t = 0, E = 2 | PROVED |
| `wE_no_one`, `align_exception_word` | no letter 0: E = 2 only for the empty word | PROVED |
| `wE_abs` | |E| <= 7|S| - 5 | PROVED |
| `align_size_law` | (|q| - 2)(|q| - 7) <= 7|N| for a nontrivial alignment | PROVED |
| E = 2 forces the empty word (every word) | refuted by [k, 0] | FALSE AS STATED |
| aligned prefixes with t != 0 or a nonempty word | 0 of 57 | MEASURED |
| one-leg landing adds only q's primality | 299 landings, 195 non-landings with q composite | MEASURED |

Scorecard: 1a, 1b, 1c as predicted (PROVED). 1d: FALSE AS STATED as predicted (instance [k, 0]); corrected form
PROVED; 0 letters 0 in walks, as predicted. 2a PROVED as predicted; the decision "allowed by size above L at every
n" as predicted. 3a held on every prefix, as predicted.

## Kernel

`proofs/LineSK57Size.lean` imports `LineSK56Align`; 13 theorems; built alone on one thread, exit 0, empty log
(second build; the first, with `nlinarith` and a final `linarith` over products in `align_size_law`, reached the 580 s
limit and was replaced by an explicit `calc`). Audit (`session96_axioms.txt`): 718 theorems in 60 files, 0 sorryAx;
`align_word_nil`, `align_word_nil_iff` use propext and Quot.sound; the other 11 use propext, Classical.choice,
Quot.sound.

## Ledger

| row | status | where |
|---|---|---|
| alignment congruence at every depth | PROVED | `walk_start_number`, `align_word_N`, `align_word_N'` |
| empty word gives the depth-0 law | PROVED | `align_word_nil_iff` |
| the exception E c = 2 is (empty word, t = 0) for words with no letter 0 | PROVED | `align_exception`, `align_exception_word` |
| size law of an alignment | PROVED | `wE_abs`, `align_size_law` |
| E = 2 forces the empty word, for every word | FALSE AS STATED | instance [k, 0] |
