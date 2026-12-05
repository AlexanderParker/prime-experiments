# Session 35: line M, the reach and the walk of one Q

Parent: line M (session 34, law SM). Owner's check of session 34 by hand: M1 and M4 follow because a member of turn m
is above Q and at most (m + 1)Q + 1, so a strike is a composite member with least prime factor at most y_m; N1 at
(5, 4) and N2 at (7, 4) recomputed by hand; the column-form share retraction and the foreground rerun are right.
Owner's note: as built, SM is the square-root bound in the machine's words (a number up to X^2 is prime iff no prime up
to X divides it). Line M's content is "the same object at every scale"; the work aims there. Foreground only.

Notation. Turn (Q, m): the numbers (mQ, (m + 1)Q], lower members N = 6k - 1 in (mQ, (m + 1)Q], local coordinate
n = N - mQ in [1, Q]. Rung y_m(Q) = largest prime <= sqrt((m + 1)Q + 2). Rows: primes p >= 5. P_y = prod of the
primes 5..y.

## Item 1. Reach (PROVED by argument)

Statement R. A column k of the window of y (6k - 1 > y, 6k + 1 < y'^2) lies in a turn (Q, m) with y_m(Q) = y iff
12k >= y^2 + 3.
Proof. k is in K_m(Q) iff mQ <= 6k - 2 and (m + 1)Q >= 6k - 1; y_m(Q) = y iff y^2 <= (m + 1)Q + 2 < y'^2. From
mQ <= 6k - 2 and (m + 1)Q >= y^2 - 2: (m/(m + 1))(y^2 - 2) <= 6k - 2, weakest at m = 1: 6k - 2 >= (y^2 - 2)/2, i.e.
12k >= y^2 + 2, and as y^2 is odd, 12k >= y^2 + 3. Conversely at m = 1 take Q in [max((y^2 - 1)/2, 3k),
min(6k - 2, (y'^2 - 3)/2)]: nonempty when 12k >= y^2 + 3 (3k <= 6k - 2 for k >= 1; 6k <= y'^2 - 3 since 6k + 1 < y'^2
and y'^2 = 1 mod 6; (y^2 - 1)/2 <= (y'^2 - 3)/2). So the turns of rung y reach the window of y exactly from the column
of y^2/2 upward; the columns with members in (y, about y^2/2) are reached only by turns of smaller rungs. The guess
"every column is reached" is FALSE AS STATED; smallest instance: y = 5, column 2 = (11, 13) (12 x 2 = 24 < 28),
the twin of N1.
### T1 (pre-registered)
One check: every rung y = 5..61, every column of its window, reach by brute force over Q <= (y'^2 - 3)/2, m <= Q - 1,
against 12k >= y^2 + 3: 0 differences; smallest unreached column (y, k) = (5, 2).

## Item 2. The walk of one Q, and the same-object statement

(W) The walk (PROVED). In the local coordinate n, row p strikes the member N = mQ + n iff n = -mQ (mod p): row p sits
at phase phi_p(m) = -mQ mod p; the lower-member slots are n = 5 - mQ (mod 6), alignment alpha(m) = mQ mod 6. Turn
m -> m + 1: phi_p -> phi_p - Q (mod p), alpha -> alpha + Q (mod 6). Row p joins at the first m with (m + 1)Q + 2 >=
p^2, i.e. m_p = ceil((p^2 - 2)/Q) - 1, at phase -m_p Q mod p. The open pattern of turn m is
  O(Q, m) = {n in [1, Q] : n = 5 - alpha(m) mod 6, n != phi_p(m) and n + 2 != phi_p(m) mod p for every p <= y_m(Q)},
which by M1/M4 is the set of local lower members of the twins of the turn.
(S) Same object (PROVED, sufficient). Let y = y_m(Q) <= y' = y_(m')(Q'), L = min(Q, Q'). If
  mQ = m'Q' (mod 6 P_y)   (alignment and every shared row's phase agree)
and every strike of a row of (y, y'] on [1, L] in turn (Q', m') falls on a member already struck there by a row <= y
(absorption), then O(Q, m) and O(Q', m') agree on [1, L]: the two turns are one segment of the periodic machine
{5..y}, cut to the same open pattern. Two turns of one rung (y = y') are the same object on [1, L] iff mQ = m'Q'
(mod 6 P_y) is sufficient; absorption is then empty.
### T2 (pre-registered)
- (a) The walk: for every Q <= 400 and every m, O(Q, m) built from the walk (phases advanced by -Q, rows joined at
  m_p) equals the twins of the turn: 0 exceptions.
- (b) Statement S: over Q, Q' <= 150 with y < y' (different rungs), every pair meeting the hypotheses of S has equal
  patterns on [1, L]: 0 exceptions. The smallest instance with Q != Q' and at least one open column on [1, L]
  (ordered by max(Q, Q'), then min(Q, Q')): it exists with max(Q, Q') <= 60. Reported: the number of S pairs.

## Item 3. What S does not carry (pre-registered)
(N3) The next turn. If (Q, m) and (Q', m') meet S, their successors have alpha and phi_p advanced by Q and Q': the
shared phases still agree iff Q = Q' (mod 6 P_y). So for Q != Q' with |Q - Q'| < 6 P_y the same-object relation is not
carried to the next turn (and new rows join at different m). Prediction: the first S pair of T2 (b) with Q != Q'
whose successor turns (m + 1, m' + 1) have different open patterns on their common range is among the first five S
pairs in the order of T2 (b); reported with its numbers, and the share of S pairs (Q != Q') whose successors stay equal.

## T1 results (`session35.py t1`)

Rungs y = 5..61, every column of each window, reach by brute force over Q <= (y'^2 - 3)/2 and m <= Q - 1: 0
differences with 12k >= y^2 + 3. Smallest unreached column: y = 5, k = 2, members (11, 13). Unreached columns over the
17 windows: 1621. Statement R holds; "every column of the window is reached" FALSE AS STATED, instance (y, k) = (5, 2).

## T2 results (`session35.py t2`)

- (a) The walk W: 79,799 turns (Q <= 400), O(Q, m) from the walk (phases -mQ mod p advanced by -Q, alignment mQ mod 6
  advanced by Q, rows joined at m_p = ceil((p^2 - 2)/Q) - 1) equals the twins of the turn: 0 exceptions.
- (b) Statement S, Q, Q' <= 150, different rungs: 2272 pairs meet the hypotheses with Q != Q' and an open column on
  [1, L]; 0 exceptions. Code fault on the first run, corrected before the reading: the absorption check covered
  n in [1, L] and missed the upper member of the last column (n = L + 1, L + 2); that run reported 428 exceptions, all
  from the missing range; with the range [1, L + 2] the exceptions are 0.
- Smallest instance (max(Q, Q') = 9): (Q, m) = (6, 4), rung 5, turn (24, 30], and (Q', m') = (9, 6), rung 7, turn
  (54, 60]; 24 = 54 (mod 30); row 7 strikes no member of (54, 62]; on [1, 6] both have the single open column n = 5:
  the twins (29, 31) and (59, 61). Next: (8, 3) rung 5 and (9, 6) rung 7 on [1, 8], open n = 5; (11, 3) and (9, 7) on
  [1, 9], open n = 8 ((41, 43) and (71, 73)).
Scorecard: (a) and (b) hold, 0 exceptions; the smallest instance has max(Q, Q') = 9 <= 60: holds.

## T3 results (`session35.py t3`)

- Of the 2236 S pairs whose successors exist, 616 (27.5%) have equal successor patterns on [1, L].
- First pair with different successors: index 1 of the order of T2 (b) (prediction: among the first five; holds).
  (Q, m) = (8, 3), rung 5, turn (24, 32], and (Q', m') = (9, 6), rung 7, turn (54, 63], the same object on [1, 8]
  (open n = 5: (29, 31), (59, 61)); their successors (32, 40] (rung 5) and (63, 72] (rung 7) differ: no open column
  against the open column n = 8 = (71, 73). Q - Q' = -1 != 0 (mod 30).
N3 (PROVED and with instance): if two turns are the same object by S, their successors have the shared phases
advanced by Q and Q', which agree iff Q = Q' (mod 6 P_y); the same-object relation is not carried to the next turn
when Q != Q' (mod 6 P_y). Smallest instance: (8, 3) and (9, 6).

## Laws (register)

- RE (line M, PROVED; 0 differences on rungs 5..61). The turns of rung y reach the window of y exactly at the columns
  with 12k >= y^2 + 3; the window's lower part (members up to about y^2/2) is reached only by turns of smaller rungs.
- WK (line M, PROVED; 0 exceptions on 79,799 turns). The turns of one Q are a walk: row p at phase -mQ mod p in the
  local coordinate, alignment mQ mod 6, each step adding -Q to every phase and Q to the alignment, rows joining at
  m_p = ceil((p^2 - 2)/Q) - 1.
- SO (line M, PROVED, sufficient; 0 exceptions on 2272 pairs). Turns (Q, m), (Q', m') of rungs y <= y' are one segment
  of the periodic machine {5..y} on [1, min(Q, Q')] when mQ = m'Q' (mod 6 P_y) and the rows of (y, y'] are absorbed on
  [1, L + 2]; smallest instance with Q != Q': (6, 4) and (9, 6).
- N3 (line M, PROVED). The relation SO passes to the successors iff Q = Q' (mod 6 P_y); smallest instance of failure
  (8, 3) and (9, 6).

## Where line M stands

As built in session 34 the map was the square-root bound. Sessions 35 adds the walk: the turns of one Q are one
machine's phases stepped by -Q, and two turns of different scales are the same object (one segment of the periodic
machine of the smaller rung) under an exact congruence of their starts mod 6 P_y plus absorption of the rows between
the rungs. Two walks stay the same object turn after turn iff Q = Q' (mod 6 P_y), with the rows that join absorbed.
OPEN: whether that persistent tracking (Q' = Q + 6 P_y t) carries an existence statement from the smaller scale to the
larger: a turn with an opening at scale Q giving an opening at the tracking turn of Q'. Next test: for Q' = Q + 6 P_y,
the walks of Q and Q' turn by turn on the common range; the first turn where the rows joining Q' (rungs above y) are
not absorbed and an opening of Q is struck in Q', with its smallest instance.
