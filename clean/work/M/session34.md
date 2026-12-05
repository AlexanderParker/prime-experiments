# Session 34: line M, the self-similar map

Owner's words (2026-09-07, OWNER.md): "the exhaust's cap says nothing above Q acts inside (Q, Q^2] and the descent
through theorem (E) says turn m of the manifold at Q is the engine's window at sqrt((m+1)Q): the same object at every
scale, a self-similar map rather than an ascent." Nothing was built on it before this session. Cards used:
`research__proof__valve_existence.md` (turn, K_m(Q), y_m(Q), V6, V7, EV, TS, WS), `research__proof__theory_tree.md`
(a67, b85: "turn m of Q is the top 1/(m + 1) of the window at sqrt((m + 1) Q), exact via theorem (E)"), kernel
`MachineStack.exhaust_home_or_echo`, `open_iff_twin`, `TwinStretch.stretch_strike`, `ParabolaBundles.tr_one`.
The parabola line (R.9.4) is parked on the tree as it stands. Runs in the foreground only.

## Item 1. The two sides as objects of the two-tooth machine

Two-tooth machine on the raw line: column k has members 6k - 1 and 6k + 1 (x = 6k + 1); row p (a prime >= 5) strikes
column k when p | 6k - 1 or p | 6k + 1 (x = 2 or 0 mod p): every row at phase 0. A column is open under a row set R
when no row of R strikes it.

Side A, turn m of the manifold at Q (Q >= 3, 1 <= m <= Q - 1). Rows: every prime 5 <= p <= Q (the engine {5..q}
together with the manifold (q, Q]; the split at q plays no part in which columns are open). Columns: K_m(Q) =
[klo, khi], klo = ceil((mQ + 2)/6), khi = floor(((m + 1)Q + 1)/6), the columns with both members in
(mQ, (m + 1)Q + 1]... precisely 6k - 1 >= mQ + 1 and 6k + 1 <= (m + 1)Q + 2. Phases: 0. Strikes: p | 6k +- 1.
Side B, the engine's window at sqrt((m + 1)Q). Rows: the primes 5 <= p <= y, y = y_m(Q) the largest prime <=
sqrt((m + 1)Q + 2). Columns: the window of {5..y}, (y/6, (y'^2 - 1)/6), y' the next prime. Phases: 0. Strikes:
p | 6k +- 1.
The map Phi_(Q,m): the identity on columns, K_m(Q) into the window of y; on rows, {5..Q} -> {5..y}: the rows of
(y, Q] are dropped (y <= Q for Q >= 2).

Statements (PROVED):
- M1 (open sets). For every k in K_m(Q): k is open under {5..Q} iff k is open under {5..y}. Proof: rows of {5..y} are
  rows of {5..Q}. If p in [5, Q] divides a member n = 6k +- 1, then n > mQ >= Q >= p, so n is composite and its least
  prime factor l satisfies l^2 <= n <= (m + 1)Q + 2, l >= 5 (n prime to 6), so l <= y and row l strikes k.
- M2 (echo). Every strike of a row p in (y, Q] on K_m(Q) falls on a member whose least prime factor is a row of
  {5..y}: the dropped rows strike only where a kept row strikes (exhaust_home_or_echo with C = y, member <= y'^2 - 1).
- M3 (placement). K_m(Q) lies in the window of y: 6 klo - 1 >= mQ + 1 > y, and 6 khi + 1 <= (m + 1)Q + 2 < y'^2. Its
  share of the window is c_m/W(y) <= 1/(m + 1) (V7), equality only when (m + 1)Q + 2 = y'^2 - 1: the slice ends at or
  below the window's top and covers at most its top 1/(m + 1).
- M4 (twins). The open columns of side A are exactly the twin pairs with lower member in K_m(Q)'s range (members above
  Q, open_iff_twin with C = Q), so by M1 they are the openings of {5..y} in K_m(Q) (V6).
Converse cover: the window of y is the union over the (Q, m) with y_m(Q) = y of the slices K_m(Q), i.e. the (Q, m)
with y^2 <= (m + 1)Q + 2 < y'^2; the map is many-to-one onto windows.

### T1 (pre-registered)
`session34.py t1`: every Q in [3, 400], every m in [1, Q - 1] (79,401 turns): M1 per column, M2 per strike of a dropped
row, M3 per turn (and c_m/W(y) <= 1/(m + 1)), M4 per column (both members prime, sieve). Prediction: 0 exceptions in
each; reported: columns checked, dropped-row strikes.

## Item 2. What the map carries: C7-2 and TR

C7-2 (kernel `TwinStretch.stretch_strike`, side B form): in the twin stretch [h^2, h'^2) of h, a column whose members
have no prime factor below h is struck by row h iff one member is h m', m' prime, h <= m', h m' < h'^2; the partner is
then prime.
C7-2 on side A (statement A-C7): for a turn with y = y_m(Q) = h, on the columns of K_m(Q) with 6k + 1 >= h^2 whose
members have no prime factor below h: the column is struck by a row of [h, Q] iff one member is h m' with m' prime,
h <= m'; the rows of side A striking it are then exactly {h, m'} intersected with [5, Q] (two rows, h and the manifold
row m', when m' <= Q; one row when m' > Q, the cofactor an exhaust prime; one row when m' = h), and the partner is
prime. By M2 the second row m' is the dropped row's echo of h.
TR (kernel `ParabolaBundles.tr_one`: an odd a > W divides at most one odd number of [C - W, C + W]) on side A
(statement A-TR): the members of turn m lie in an interval of length < Q, so every row p > (Q - 1)/2 strikes at most
one member of the turn. On side B the same rows exist only up to y (y > (Q - 1)/2 needs (m + 1)Q + 2 >= ((Q + 1)/2)^2,
m >= about Q/4): the rows of ((Q - 1)/2, Q] above y are dropped, and their single strikes are echoes (M2) of rows of
{5..y} that strike the slice more than once.
### T2 (pre-registered)
`session34.py t2`, every Q in [3, 400], every m: A-C7 per eligible column (0 exceptions), with the counts of struck
columns with m' <= Q (two rows) and m' > Q (one row); A-TR per row p > (Q - 1)/2 (0 exceptions), with the number of
such rows above y that strike, and for each the multiplicity on side B of the kept row (its member's least prime
factor) in the same slice (reported: the share with multiplicity >= 2).

## Item 3. What the map does not carry

(N1) Existence over the window. WS(y) (the window of {5..y} holds an opening) is not carried to the turn: the turn is
the slice K_m(Q), at most the top 1/(m + 1) of the window, and its emptiness is compatible with openings below it.
Statement: "WS(y_m(Q)) implies turn m of Q is nonempty" is FALSE AS STATED; prediction: smallest instance (ordered by
Q, then m, with y_m >= 5) at (Q, m) = (5, 4): turn (20, 25], column 4 (23, 25) struck by row 5, while the window of 5
holds (11, 13).
(N2) Row identity. Rows above y have no image: the strike of a row p in (y, Q] is carried only as the strike of the
least prime factor of its member. Prediction: smallest instance at (Q, m) = (7, 4): member 35 = 5 x 7 in turn
(28, 35], struck by rows 5 and 7 on side A and by row 5 only on side B (y_4(7) = 5).
### T3 (pre-registered)
`session34.py t3`: scan Q in [3, 400]; the smallest instances of N1 and N2 as predicted; the number of turns with y_m
>= 5 where N1 occurs (window open, turn empty).

## T1 results (`session34.py t1`, `session34.py share`)

Q in [3, 400], every m in [1, Q - 1]: 79,799 turns, 3,555,489 columns, 626,640 strikes of dropped rows (p in (y, Q]).

| statement | exceptions |
|---|---|
| M1 open under {5..Q} iff open under {5..y_m} | 0 |
| M2 every dropped-row strike falls on a member with least prime factor in [5, y_m] | 0 |
| M3 placement: 6 klo - 1 > y_m and 6 khi + 1 < y_m'^2 | 0 |
| M4 open on side A iff both members prime | 0 |
| M3 share in columns, (m + 1) c_m <= W(y_m) + 1 | 4295 turns |
| M3 share in numbers, (m + 1) Q < y_m'^2 | 0 |

- The share bound holds in numbers: the turn (mQ, (m + 1)Q] has length Q < y'^2/(m + 1), at most the top 1/(m + 1) of
  [0, y'^2). In columns it fails by the rounding of c_m (c_m = Q/6 up to one): (m + 1)(c_m - Q/6) < m + 1, largest
  excess 240 at (Q, m) = (386, 371) (c_m = 65, W = 23,940). "c_m/W(y_m) <= 1/(m + 1)" is FALSE AS STATED in columns
  (first instance among 4295); the exact form is the number form.
Scorecard: M1, M2, M3 placement, M4 hold (0 exceptions); the column share FALSE AS STATED, the number share holds.

## T2 results (`session34.py t2`)

- A-C7 (C7-2 on side A): 251,588 eligible (Q, m, column) cells (y_m >= 5, 6k + 1 >= h^2, both members rough below h):
  0 exceptions to "struck by a row of [h, Q] iff one member is h m', m' prime >= h", 0 to "the striking rows are
  {h, m'} cut to [5, Q]", 0 to "the partner is prime". Struck cells: m' <= Q, two rows (h and the manifold row m'):
  3850; m' > Q, one row (cofactor an exhaust prime): 102; m' = h (the member h^2): 5666.
  On side A C7-2 reads: inside the stretch of y_m, a strike of the top engine row h on a rough column is a double strike
  by h and its cofactor m' whenever m' <= Q; the second row is the dropped row's echo of h (M2).
- A-TR (TR on side A): 885,725 (turn, row) pairs with p > (Q - 1)/2 striking the turn; 0 strike more than one member.
  Of these, 464,882 are dropped rows (p > y_m); for 301,767 of them (64.9%) the kept row that carries the strike
  (the member's least prime factor) strikes the slice at least twice.
Scorecard: 0 exceptions, holds.

What the map carries. M1 to M4: the open set of the turn, every strike's least prime factor (the kept row), and the
twins. C7-2 is carried with its rows doubled: the side-B single strike of h is on side A the pair of rows (h, m').
TR is carried as a statement about rows of {5..y_m} only: for the rows above y_m TR holds on side A (one strike each)
and has no side-B counterpart, the strike passing to a kept row that in 65% of the cases strikes the slice twice or
more.

## T3 results (`session34.py t3`)

- N1 (existence over the window is not carried). Smallest instance (Q, m) = (5, 4): turn (20, 25], the single column
  4 = (23, 25) struck by row 5, y_4(5) = 5, while the window (5, 49) of {5} holds openings ((11, 13) first). Over
  Q <= 400: 79,783 turns with y_m >= 5, 2824 with the window of y_m open and the turn empty. "WS(y_m(Q)) implies
  turn m of Q nonempty" FALSE AS STATED; instance (5, 4).
- N2 (row identity is not carried). Smallest instance (Q, m) = (7, 4): column 6 = (35, 37), 35 = 5 x 7, rows {5, 7} on
  side A, {5} on side B (y_4(7) = 5).
Scorecard: both smallest instances as predicted; holds.

## Laws (register)

- SM (line M, PROVED; checked 0 exceptions at Q <= 400). The self-similar map Phi_(Q,m): identity on columns, rows
  {5..Q} -> {5..y_m(Q)}, y_m the largest prime <= sqrt((m + 1)Q + 2). It carries the open set of turn m (M1), each
  strike's least prime factor (M2, echo), the placement in the window of y_m (M3, length Q < y'^2/(m + 1)), and the
  twins (M4). Kernel ingredients: MachineStack.exhaust_home_or_echo, open_iff_twin.
- SM-C7 (PROVED). C7-2 on a turn inside the stretch of h = y_m: a rough column struck by a row of [h, Q] has one
  member h m', m' prime; the striking rows are {h, m'} cut to [5, Q]; the partner is prime.
- SM-N (FALSE AS STATED, instances). The map does not carry existence over the window (N1, (Q, m) = (5, 4)) nor row
  identity above y_m (N2, (7, 4)).

## Next

Line M stands at: the map is exact on open sets, least prime factors and twins, and is many-to-one onto windows (the
window of y is the union of the slices K_m(Q) with y^2 <= (m + 1)Q + 2 < y'^2). OPEN: what the map carries between
two scales of the same object, i.e. whether a law of turn m at Q is a law of the window at y_m for every slice of that
window. Next test: compose the map with the cover, for one rung y: the slices K_m(Q) over all (Q, m) with y_m(Q) = y,
which columns of the window of y they reach (the top 1/(m + 1) for each m), and whether the bottom of the window,
below every slice, is reached at all; the first column of the window of y that no turn of any Q maps onto, if any.
