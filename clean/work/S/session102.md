# Session 102, line S: a whole walk of arrows as one offset on the level pair

Parent: session 101 (the hand-down along one arrow, the mirror offset 12t; K62). Spawned by the open item of
session 101: one step of a walk is one offset and one handed-down trace; the brief asks for the whole walk of any
length as one offset and one trace on the level pair, and for the words and columns at which the walk's offset
vanishes or forces a twin member above R.

Routing note: the brief came from the session primes-ce; primes-e8 is not listed among the live sessions, so the
report goes to the sender (as the peer instructed).

## 1. Pre-registration (written before any computation)

Coordinates (K56, K57). A walk with word w = [k_1, ..., k_d] runs through columns x = x_0, ..., x_d = y with
cplus(k_i, x_i) = -x_(i-1), that is (1 - 6k_i)(1 - 6x_i) = 2 - (1 - 6x_(i-1)): each row 1 - 6x_i divides the mirror slot
of the row before, with cofactor s_i = 1 - 6k_i. Word constants wS, wsg, wC (K56) and wE (K57: wE [] = 2,
wE (k :: w) = 2 - (1 - 6k) wE w). The end member of the walk is 1 + 6y, the mirror slot of the last row. K57
`walk_start_number`: 1 - 6x = wE - wsg wS (1 + 6y). A start row p* = 1 - 6x of the base n at level k on side N:
-N_k = p* (1 - 6t), c = 1 - 6t.

What K57 already gives (read first). `align_word_N`: the end member divides N'_k iff it divides 2 - wE c.
`align_exception(_word)`: wE c = 2 forces t = 0 and wE = 2, and with every k_i nonzero, w = []. `align_size_law`:
an end member above 7 dividing N'_k with wE c != 2 satisfies (r - 2)(r - 7) <= 7 |N_k|.

W1 (the walk's trace, new). Modulo the end member, p* = wE: the walk replaces the start row by wE. Identity:
T^k(X) - (1 - wE c) = wsg wS c (1 + 6y). So every divisor d of the end member reads every level of n from k up as the
levels of the one integer Z_w = 1 - wE c, and the levels below k through Z_w + 2 and Z_w - 2 (K62 `level_read`,
`hand_gate`). On side N' (N'_k = p* c): Z_w = wE c - 1. Kernel decides? Only level k on the opposite side (K57
`align_word_N`). Prediction: PROVED; 0 exceptions on the check.

W2 (the walk's offset, new). wsg wS c (1 + 6y) = N'_k - (2 - wE c): the end member times wsg wS c is the right leg
displaced by the walk offset Delta_w = 2 - wE c = Z_w + 1 (side N'). For the empty word Delta = 12t (K62
`mirror_offset`). Prediction: PROVED.

W3 (composition). wE (w1 ++ w2) = wE w1 + wsg w1 wS w1 (wE w2 - 2): each arrow is the affine map z -> 2 - s z, and a
walk is their composite applied to 2. So the offset of a long walk is the offset of its head plus the head's slope times
the tail's excess. Prediction: PROVED.

W4 (when the offset vanishes). Delta_w = 0 iff w = [] and t = 0, when every cofactor column of the word is nonzero
(decided by K57 `align_exception_word`). With zero cofactor columns allowed (a row that is its whole mirror slot), the
word [0, 0] has wE = 2: it is the pair two-cycle p -> 2 - p* -> p (K59 `pair_two_cycle`) and returns to the start.
Prediction: the offset vanishes exactly on the empty word and on words that return to the start through two-cycles,
always with t = 0.

W5 (what replaces exact alignment). For a nonempty walk the end member is a row on the right leg at level k iff it
divides the nonzero offset Delta_w (W2), and then K57's size law holds. Two walks with the same word from columns x, x'
with x + x' = -2 wsg wC land on y and -y (K56 `word_mirror`), whose end members 1 + 6y and 1 - 6y are the two slots of
the one column y: the left leg's walk and the right leg's walk land on one twin column, each reading n through its own
trace. Written.

Measurement predictions (checks only).
- C1: twin bases n <= 300 at level k = 1 (n <= 40 at k = 2); every row p >= 5 of N_k or N'_k; walks of length 0, 1, 2
  through prime rows (each next row a prime >= 5 of the previous mirror slot); every prime r >= 5 of the end member,
  r not dividing X^2 - 4 or X^2 - 1. The status of n at r (level and side) read from Z_w equals the order reading.
  Prediction: 0 exceptions.
- C2: offsets Delta_w = 0 occur only with t = 0 and the word empty or returning through two-cycles. Prediction: 0
  others.
- C3: end-member primes that are twin members above R, rows of n, reached with t != 0 or a nonempty word that does not
  return to the start. Prediction: few or none in range; each is recorded.

What would refute: an exception in C1 or C2.

Scorecard.

| Item | Kernel decides already? | Prediction | Result |
|---|---|---|---|
| W1 the walk's trace | level k opposite side only (K57) | PROVED, 0 exceptions | PROVED (`word_value('), word_level('), word_gate(')`); 0 exceptions in 1321 tests |
| W2 the walk's offset | no | PROVED | PROVED (`word_offset`, `word_offset'`) |
| W3 composition of words | no | PROVED | PROVED (`wE_append`) |
| W4 offset zero | yes for nonzero cofactor columns (K57) | exactly empty word or two-cycle returns, t = 0 | PROVED (`word_offset_zero`, `wE_two_cycle`, `wE_detour`); the wording "returns to the start" FALSE AS STATED (section 3) |
| W5 mirror pair of walks | landing yes (K56); reading no | written | WRITTEN |
| C3 twin members via t != 0 or longer walks | no | few or none | 0 new ones; every gate is a row (section 3) |

## 2. Setup

- Kernel: `C:/dev/primes/proofs/LineSK63Word.lean`, importing `LineSK62Hand`; 12 theorems, built alone on one
  thread, exit 0, empty log (first build clean; `wE_detour` added after the measurement and rebuilt clean). Audit
  `session102_axioms.txt`: 831 theorems in 66 files, 0 sorryAx; 9 K63 theorems rest on propext, Classical.choice and
  Quot.sound, `wE_append` and `wE_detour` on propext and Quot.sound, `wE_two_cycle` on propext.
- Script `session102.py`, output `session102_out.txt`. Ranges: twin bases n <= 300 at level k = 1 and n <= 20 at
  k = 2; from every row p >= 5 of N_k and N'_k, every walk of length 0, 1, 2 through prime rows (each next row a prime
  >= 5 of the previous row's mirror slot, signed 1 mod 6); every prime r >= 5 of the end member with r not dividing
  X^2 - 4 or X^2 - 1 (1321 tests). The status of n at r is taken from the order of u_n mod r.

## 3. Results

### The walk as one trace and one offset (kernel, K63)

Statement. Let a walk with word w run from the column x of a row p* = 1 - 6x of the base n (split -N_k = p* c,
c = 1 - 6t, side N) to the column y; its end member is 1 + 6y, the mirror slot of the last row.
- `word_value`: T^k(X) - (1 - wE c) = wsg wS c (1 + 6y). Modulo the end member the walk replaces the start row by wE,
  and the level value of n reads as the walk's trace Z_w = 1 - wE c.
- `word_level`: every divisor d of the end member satisfies, for every j >= 0, d | N_(k+j) iff d | T^j(Z_w) - 1 and
  d | N'_(k+j) iff d | T^j(Z_w) + 1.
- `word_gate`: for a prime r of the end member not dividing X -+ 1, X -+ 2, r is a row of n at some level >= 1 iff r
  divides Z_w + 2, Z_w - 2 or some T^j(Z_w) -+ 1. The end member's whole gate status is read from one integer built from
  the word (wE = 1 + wsg wS + 6 wsg wC, K57 `wE_eq`) and t.
- `word_offset`: wsg wS c (1 + 6y) = N'_k - (2 - wE c). The end member, times wsg wS c, is the right leg displaced by the
  walk offset Delta_w = 2 - wE c = Z_w + 1. The empty word gives Delta = 12t (K62 `mirror_offset`).
- Side N' (N'_k = p* c): Z_w = wE c - 1 and Delta_w = wE c - 2 (`word_value'`, `word_level'`, `word_gate'`,
  `word_offset'`).
- `wE_append`: wE(w1 ++ w2) = wE w1 + wsg w1 wS w1 (wE w2 - 2). Each arrow acts on the trace's coefficient by the
  mirror map z -> 2 - s z (s the step's cofactor); a walk is the composite of these maps applied to 2, so a long walk's
  offset is its head's offset plus the head's slope wsg wS times the tail's excess wE w2 - 2.

Mechanism. Every arrow is the mirror p* -> 2 - p* followed by division by a cofactor s; modulo the end member the
whole chain collapses to the affine composite of the mirrors z -> 2 - s z, and the start row reads as wE. The split
-N_k = p* c then reads -N_k = wE c, so the level value is 1 - wE c and the right leg is displaced from the end member's
multiple by 2 - wE c.

Check (C1). 1321 end-member primes on walks of length 0, 1, 2: the identity holds on all walks, and the status read from
Z_w agrees with the order reading on all 1321: 0 exceptions.

### When the offset vanishes (W4)

- `word_offset_zero` (from K57 `align_exception_word`): with every cofactor column nonzero, Delta_w = 0 iff w is empty
  and t = 0.
- `wE_two_cycle`: wE [0, 0] = 2. `wE_detour`: wE(w ++ [k, 0]) = wE w for every word w and every k. A cofactor column 0
  means the row is its whole mirror slot (a twin partner, K59 `pair_two_cycle`); a step followed by such a step is a
  detour that leaves the trace and the offset unchanged.
- Measured (C2): 63 walks with offset 0, all with t = 0 and word () or (k, 0) (25 distinct words, k from -56040495 to
  314128478322 and k = 0).

Pre-registered wording: "the offset vanishes exactly on the empty word and on words that return to the start through
two-cycles". FALSE AS STATED for the words (k, 0) with k != 0: they do not return to the start p. Instance: base 2, start
row 1693 = N'_1 (t = 0), word (15, 0): the walk goes 1693 -> 19 (a prime of 1693's mirror slot 1691 = 19 * 89) -> 17
(the whole mirror slot of 19), and ends with end member 19.
Counterpoint: the word (k, 0) returns the end member to a prime of the empty word's end member (19 divides 1691), and
`wE_detour` makes its trace and offset those of the empty word.
Adjudication: the offset is a function of the word with its two-cycle detours removed; the exact statement is
Delta_w = 0 iff t = 0 and the word reduces to the empty word under w ++ [k, 0] -> w (and [0, 0] -> []). Kernel:
`word_offset_zero` (nonzero columns), `wE_detour`, `wE_two_cycle`.

What offset 0 is. t = 0 means the row is the whole level number: N_k (or N'_k) is prime up to sign. Then its mirror slot
is the other leg exactly. The level pair is the twin slot pair (6 m_k - 1, 6 m_k + 1) at the column m_k, and 3^k | m_k
(K55 `level_pair_v3`). If both legs are prime, the level pair is a twin pair that holds n at level k by construction:
the exact alignment of the two legs is the level pair being a twin pair (base 1: m_1 = 33, the pair (197, 199)).

### What replaces exact alignment for longer walks (W5, written)

For a nonempty word with nonzero columns, or t != 0, the offset Delta_w is a nonzero integer. The end member is a row of
the right leg at level k iff it divides Delta_w (`word_offset`, K57 `align_word_N`), and then K57 `align_size_law`
gives (r - 2)(r - 7) <= 7|N_k|. At higher levels the end member is a row at level k + j iff it divides T^j(Z_w) -+ 1.
Two walks with the same word from columns x, x' with x + x' = -2 wsg wC land on y and -y (K56 `word_mirror`); their end
members 1 + 6y and 1 - 6y are the two slots of the one column y. If the first starts on the left leg (cofactor
column t) and the second on the right leg (cofactor column t'), the column y carries both members as rows of n at
level k iff 1 + 6y divides 2 - wE c and 1 - 6y divides wE c' - 2: the mirror walks of the two legs align on one twin
column exactly when each end member divides its own walk offset.

### Where the walks land (C3)

| Hits (end-member prime r a row of n at level >= 1) | Count |
|---|---|
| length 0 (r a prime of p's mirror slot) | 81 |
| length 1 or 2, r = p or r a prime of p's own mirror slot (detours) | 140 |
| length 1 or 2, new (r not p, not a prime of p's mirror slot) | 23 |
| of the new ones, twin members above R | 0 |

Every gate of n is a row of n: by definition a gate divides some N_i or N'_i with i >= 1. So a walk can only reach
rows that are already factors of some level number. The walk adds a reading (the trace Z_w and the offset Delta_w),
not a new gate. The peer's point that the twin hits of session 101 were visible at depth 0 is the general case: the
walk form of the open statement is equivalent to the depth-0 form taken over all levels.

## 4. Mechanism in one paragraph

A walk of arrows from a row p of the left leg is a chain of mirror maps z -> 2 - s z. Modulo its end member the chain
collapses to one affine map, the start row reads as wE, and the split -N_k = p* c reads as -N_k = wE c. So the end
member sees n through one integer, Z_w = 1 - wE c, at every level, and the right leg sits at the offset 2 - wE c from a
multiple of the end member. The offset is zero only when t = 0 and the word reduces to the empty word through two-cycle
detours, that is, only when the level number is itself prime and its mirror slot is the other leg; then the level pair
is the twin slot pair at the column m_k. Every other alignment is the end member dividing a nonzero offset.

## 5. The statement left. OPEN

Statement (the climb, all levels). For every twin base n there is a level i >= 1 such that N_i(n) or N'_i(n) has a
prime factor that is a twin member above R. Equivalent forms: (a) a walk from a row of n whose end member has a twin
member above R dividing the polynomial P(Z_w) of its trace; (b) exact alignment: some level pair m_i of n is a twin pair
(t = 0, offset 0).

Where it stopped: the walk laws K56 to K63 read every candidate prime through one integer and place every alignment at
an offset; they do not constrain how the level numbers T^i(6n) -+ 1 factor. The object that would stop the climb is a
twin base n none of whose level numbers N_i, N'_i (i >= 1) has a prime factor that is a twin member above R.

Next test (proposal). Exact alignment as the target: the level pair m_i is a twin pair iff both T^i(6n) - 1 and
T^i(6n) + 1 are prime. The level pairs of all bases form the tree of K60 (m_i = C_(3^i)(6n)/6). Kernel the alignment of
transfers: the offset of a transfer C_a(6n) against the level pair, and ask which transfers a of n give a level pair
whose two legs are each other's mirror slot with offset 0 on a twin column above R.

## 6. Ledger

| Statement | Status |
|---|---|
| the walk reads n at its end member through Z_w = 1 - wE c, every level | PROVED (`word_value`, `word_level`, `word_gate`, primed forms) |
| end member times wsg wS c is the right leg displaced by 2 - wE c | PROVED (`word_offset`, `word_offset'`) |
| composition of words | PROVED (`wE_append`) |
| offset zero iff t = 0 and the word reduces to empty through detours | PROVED for nonzero columns (`word_offset_zero`); detours PROVED (`wE_detour`, `wE_two_cycle`) |
| offset zero "returns to the start" | FALSE AS STATED (base 2, word (15, 0)) |
| offset 0 means the level number is prime and its mirror slot is the other leg | WRITTEN (K62 `mirror_offset` with t = 0) |
| mirror walks of the two legs land on one twin column; both members rows iff each divides its own offset | WRITTEN (K56 `word_mirror`, K63) |
| every gate is a row; walks add readings, not gates | WRITTEN (definition) |
| walk checks | MEASURED: 1321 tests, 0 exceptions; 0 new twin members via walks |
| the climb, all levels | OPEN (section 5) |

Prior art: none beyond affine maps and their composition.
