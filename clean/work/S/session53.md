# Session 53, line S: the open-against-struck law, one tooth first

Date: 2026-11-28. One tooth first, then the pair. No unstick round. Script: `work/S/session53.py`.
Owner's check of session 52: 0 differences (kernel `OnePrimeWalk.lean` compiled alone, axioms as reported; the
exact fractions of M1 at rows 5, 7, 11 and 5, 7 and 5..13 and one tooth 2..7; the rate of C0, least 1.0641 at
q = 19 on 5..97 and 2.1946 at q = 109 from 101 to 999,983; D3 = 101677/2409451520).

Notation: X = X_L the count of openings among L consecutive columns, a_k = P(X = k), d the share,
G(z) = E z^X, t teeth; c_k = P a_k the number of windows of the period with k openings.

## A. Owner's runs after session 52 (recorded as the owner's)

A1. IND with any row taken out. R a machine, r any row of it, M = R without r,
    D3 = E_R z^X - E_M w^X, w = z + t (1 - z)/r, z = j/20, j = 0..19, every L <= 6q + 40. One tooth, R = 2..7,
    2..11, 2..13: every row, top or not: 0 cells above zero (1,640, 2,120, 2,360 cells per row). R = 2..23, top
    row, L <= 180: 0 of 3,600. Two teeth, R = 5..11, 5..13, 5..17: the rows 5, 11, 13, 17 in any position: 0; the
    row 7: 24 of 2,120, 15 of 2,360, 15 of 2,840 cells above zero, largest at (L, z) = (10, 4/5). R = 5..29, top
    row, L <= 80: 0 of 1,600. So in one tooth the rows can be replaced by independent strikes in any order; in
    two teeth the row 7 is the only row with an exception on these machines.
A2. Two statements of session 52 are FALSE AS STATED. One tooth, first shared range, M = 2..r-, N_2 = the pairs
    of openings of the window 2r apart, nu_k = E[N_2; X = k].
    - Count by count, E(N_2 | X = k) <= C(k, 2)/r. M = 2, 3, 5, r = 7, L = 20, k = 4: 2 windows, each with one
      pair 14 apart, ratio r nu_k / (C(k, 2) a_k) = 1.1667; the windows from -9 and from -10, openings
      -7, -1, 1, 7: the pair is r and its mirror image. On this M and r the ratio is above 1 at 2 of 42 cells.
      M = 2..19, r = 23, L = 70, k = 6: 4 windows, 4 pairs, ratio 1.5333; L = 71, k = 6: 2 windows, 1.5333; no
      other of 568 cells. Each named exception is at the least count of its length. At the cells with 1,000
      windows or more the ratio is at most 0.419 (M = 2..19, r = 23, 460 cells) and 0.368 (M = 2..23, r = 29,
      752 cells; no exception at any of its 866 cells).
    - PAIR(z) at small z. r E[N_2 z^(X-2)] / E[C(X, 2) z^(X-2)] is 1.1582 at z = 1/1000, 1.0899 at z = 1/100,
      0.8934 at z = 1/20 and 0.5810 at z = 1/4 for M = 2, 3, 5, r = 7, L = 20; it is 1.1634 at z = 1/1000 for
      M = 2..19, r = 23, L = 70. The grid z = 0.25, 0.5, 0.75 does not reach it. IND holds at these cells:
      E SH / E IS is at most 0.394 on z = 1/1000 .. 3/4 and goes to 0 with z; the terms of IS beyond the first
      carry it.
    So C4 does not close on PAIR(z) or on the count-by-count form; what holds is summed over the counts.
A3. Shapes of the law of X, FALSE AS STATED, not re-run. c_k^2 >= c_(k-1) c_(k+1): one tooth rows 2..11,
    L = 100, k = 23; two teeth rows 5, 7, L = 6, k = 3. c_k / C(L, k) log-concave: one tooth rows 2..7, L = 38,
    k = 10. So the polynomial sum c_k z^k does not have only real roots.
A4. The open-against-struck law OS. T_k = d E[L - X; X >= k] - (1 - d) E[X; X >= k + 1], k >= 0; T_0 = 0.
    Reading: choose a column of the window uniformly; T_k / (L d (1 - d)) = P(at least k openings among the
    other L - 1 columns | the column is struck) - P(the same | the column is open). OS(R, L): T_k >= 0 for
    every k. Measured, 0 exceptions: one tooth rows 2..3, 2..5, 2..7 (every L of the period), 2..11 (L <= 300),
    2..13, 2..17 (L <= 200), 2..19 (L <= 90), 2..23 (L <= 180); two teeth rows 5 (period), 5..11 (every L of the
    period 385), 5..13 (L <= 300), 5..17, 5..19 (L <= 200), 5..23 (L <= 60), 5..29 (L <= 80). Two teeth rows
    5, 7: FALSE AS STATED: T_k < 0 at (L, k) = (11, 5), (12, 5), (15, 7), (17, 8), (18, 7), no other in the
    period. The size-bias law SB: U_k = L d P(X >= k) - E[X; X >= k + 1] >= 0 for every k: 0 exceptions on every
    machine above, the rows 5, 7 included. OS gives SB. The convex order of session 52: 0 exceptions on the
    same machines and lengths.
A5. Identities. (1 - d + d z) G'(z) - L d G(z) = (1 - z) sum over k >= 1 of T_k z^(k-1);
    G'(z) - L d G(z) = (1 - z) sum over k >= 1 of U_k z^(k-1). The first checked in exact fractions at z = 1/4
    and 3/2 on two teeth rows 5; 5, 7; 5..11 and one tooth rows 2..7, 2..11. TS(R, L): sum T_k z^(k-1) >= 0 at
    every z >= 0; OS gives TS; TS gives GF at every z >= 0. At the rows 5, 7 TS holds at every L <= 35 on
    z = j/20, j = 0..80. SB gives E z^X <= exp(-L d (1 - z)); at z = 0, N(L) <= P exp(-L d), which gives FW(q)
    when W d > ln P: W d / ln P is at most 1 at q = 7, 13, 19 only and at least 1.0306 (q = 23) at every other
    prime to 999,983.
A6. The recursion of T through a row. theta = t/r, d' = d (1 - theta). Easy row (r strikes every opening of
    the window at a different phase):
    T'_k = (1 - (k+1) theta) T_k + k theta T_(k+1) + d theta^2 k [(k+1) a_(k+1) + (L - k) a_k].
    Checked exactly, 0 differences in 1,236 cells (one tooth M = 2, 3, 5 with r = 7, 11; M = 2..7 with
    r = 11, 13; two teeth M = 5, 7 with r = 31; M = 5, 7, 11 with r = 37; M = 5 with r = 23; every L of the
    range); one length past the range it fails. Independent strikes in place of the row:
    T(z) becomes (1 - theta)^2 T(w). One period further: T_k at L + P equals T_(k-A) at L plus
    d (1 - d) P a_(k-A). First shared range, one tooth (2r < L <= 4r, row 2 in M):
    T'_k = (the right side above) + (1/r) { d'(L - k) nu_k - [d'(L - 2k) + k + 1] nu_(k+1) + k (1 - d') nu_(k+2) }.
    Checked exactly, 0 differences in 3,912 cells (M = 2..5 with r = 7; 2..7 with 11; 2..11 with 13; 2..13 with
    17), and T'_k >= 0 at every one, the cells of A2 included.
A7. Reading of a class. One tooth, r not a row of M: the column c + r m is open on M exactly when m is open on
    M with every phase multiplied by r^-1. So a class of the window is a window of M itself, of length
    floor(L/r) or ceil(L/r); the r classes are r windows of M whose starts are r^-1 (mod P_M) apart; m_c has
    the law of X on M at the shorter length; the row r removes one of r windows of M. Two teeth: the same rows
    with every tooth distance multiplied by r^-1, a different machine.

## 1. Pre-registration (written before any run of this session)

Every count in integers; every comparison in integers or exact fractions. Integer forms: with c_k the window
counts, T_k P^2 = A sum over j >= k of (L - j) c_j - (P - A) sum over j >= k + 1 of j c_j and
U_k P^2 = L A sum over j >= k of c_j - P sum over j >= k + 1 of j c_j, A the openings of a period.

### Checks of A1 to A7

- A1. D3 > 0 is r^(L-1) sum c_k j^k 20^(L-k) > sum c^M_k (j r + t (20 - j))^k (20 r)^(L-k). The machines and
  lengths of the owner. Prediction: 0 differences in the counts of cells above zero (0 in one tooth; row 7
  only in two teeth: 24, 15, 15; largest D3 / Room at (10, 4/5)).
- A2. The joint counts of (X, N_2) on M = 2, 3, 5 (r = 7), 2..19 (r = 23), 2..23 (r = 29), every L of the first
  shared range. Hand value before the run, M = 2, 3, 5, r = 7, L = 20: the three pairs 14 apart of the period
  are (-7, 7), (-13, 1), (-1, 13); c_4, c_5, c_6 = 2, 16, 12; P nu_4, P nu_5, P nu_6 = 2, 12, 4; ratio at k = 4:
  7 * 2 / (6 * 2) = 1.1667. Prediction: 0 differences in the named exceptions, the two bounds 0.419 and 0.368,
  the four values of PAIR(z) and the bound 0.394.
- A4. OS, SB and the convex order in integers on the owner's machines and lengths. Added: every L of the period
  at one tooth 2..11, 2..13 and two teeth 5..13, 5..17. Prediction: 0 exceptions but the five cells of the
  rows 5, 7.
- A5. The two identities proved in section 3 (B1); the first at z = 1/4 and 3/2 in exact fractions on the five
  machines of the owner, L <= 40. TS at the rows 5, 7 at the five lengths where OS fails: the polynomial
  sum T_k z^(k-1) has no real root in z > 0 (exact count of real roots), which with the period shift is TS at
  every L. W d / ln P at every prime to 999,983. Prediction: 0 differences.
- A6. The easy-row recursion in integers on the owner's seven pairs (M, r), every L of the range and one past;
  the first shared range on the owner's four pairs. Prediction: 0 differences; the cell count is of this
  session's convention (k from 1 to the largest count of M at L).
- A7. Read in section 2.

### The test on B4: the first shared range, one tooth

Machines: top rows r = 7, 11, 13, 17, 19, 23 on M = 2..r-, every L with 2r < L <= 4r, every k.
Gate: T'_k of M + r from its own distribution equals the recursion from M (T_k, a_k and nu_k), in integers,
every cell.
(a) The windows of A2.
- (7, 20, 4): prediction (the owner's reading): starts -10 and -9, openings -7, -1, 1, 7, the pair (-7, 7), the
  window centred on the mirror centre 0; every column between the openings is struck by 2, 3 or 5.
- (23, 70, 6): prediction: the four windows are two mirror pairs (a window and its image under x -> -x); each
  holds one pair 46 apart; the pair is the first and the last of the six openings; none of them is at the
  mirror centre 0 (a window of 70 columns holding -23 and 23 holds -1, 1 and at least four of the primes 29..43
  and their images: 8 openings or more).
(b) For each (r, L) and every k.
- Upper tails: r sum over j >= k of nu_j <= sum over j >= k of C(j, 2) a_j. Prediction: 0 exceptions, largest
  ratio at most 0.6. (The lower tails fail at the least counts of A2; that follows from A2.)
- T'_k >= 0 at every cell (the owner's check to r = 17; new at r = 19, 23). Prediction: holds.
- The parts: part 1 = (1 - (k+1) theta) T_k + k theta T_(k+1); part 2 = d theta^2 k [(k+1) a_(k+1) + (L - k) a_k];
  part 3 = the shared term. Prediction: part 3 < 0 at more than half of the cells with nu not all zero; the
  least of T'_k / (part 1 + part 2) over the cells with part 1 + part 2 > 0 is at least 0.3 and sits at a
  count within one of the least count of its length.
- UB, the shared term with its negative part only: theta [d'(L - 2k) + k + 1] nu_(k+1) <= part 1 + part 2.
  Prediction: holds at every cell, largest ratio at most 0.8.
Refuted by: a gate difference; an upper tail above 1; a cell with T'_k < 0; a least ratio below 0.3 or away
from the least count; UB above 1 at a cell.
Child: if UB holds, the term of B4 is nu_(k+1) alone against T_k, T_(k+1), a_k, a_(k+1); the next node is the
windows at the least count of their length and the pairs 2r apart they hold.
Test cases for any argument: one tooth M = 2, 3, 5, r = 7, L = 20, where T'_k >= 0 holds and the count-by-count
form fails at k = 4; two teeth rows 5, 7, where GF and TS hold and OS and B fail.

## 2. Results of the checks: 0 differences in the mathematics

- A1. One tooth, R = 2..7, 2..11, 2..13, every row taken out: 0 of 1,640, 2,120, 2,360 cells per row. R = 2..23,
  top row, L <= 180: 0 of 3,600. Two teeth, R = 5..11, 5..13, 5..17: rows 5, 11, 13, 17: 0; the row 7: 24 of 2,120
  (L = 10..15), 15 of 2,360 (L = 10..13), 15 of 2,840 (L = 10..13); largest D3 at (L, z) = (10, 4/5) in all
  three (3.96e-4, 1.69e-4, 1.52e-4); largest D3 / Room 0.056, 0.034, 0.028 at (10, 19/20). R = 5..29, top row,
  L <= 80: 0 of 1,600.
- A2. M = 2, 3, 5, r = 7: 42 cells, the ratio above 1 at (L, k) = (20, 4) (2 windows, 2 pairs, 1.1667) and
  (21, 4) (1 window, 1.1667), both at the least count. M = 2..19, r = 23: 568 cells, above 1 at (70, 6) (4
  windows, 4 pairs, 1.5333) and (71, 6) (2 windows), both at the least count; 460 cells with 1,000 windows or
  more, largest 0.4190. M = 2..23, r = 29: 866 cells, none above 1; 752 with 1,000 windows or more, largest
  0.3678. PAIR(z) at (7, 20): 1.1582, 1.0899, 0.8934, 0.5810 at z = 1/1000, 1/100, 1/20, 1/4; at (23, 70):
  1.1634 at z = 1/1000. E SH / E IS on z = i/1000, i = 1..750: largest 0.3960 at (7, 20) (the owner's 0.394 is
  on the owner's grid) and 0.3170 at (23, 70).
- A4. Every L of the period (integers): one tooth 2; 2, 3; 2..5; 2..7; 2..11; 2..13: OS 0 exceptions, SB 0. Two
  teeth 5: 0, 0. Two teeth 5, 7: T_k < 0 at exactly (11, 5), (12, 5), (15, 7), (17, 8), (18, 7); SB 0. Two teeth
  5..11, 5..13, 5..17 (periods 385, 5,005, 85,085): OS 0, SB 0. On the lengths: one tooth 2..17 (L <= 200),
  2..19 (L <= 178), 2..23 (L <= 180); two teeth 5..19 (L <= 200), 5..23 (L <= 178), 5..29 (L <= 80): OS 0, SB 0.
  The convex order: 0 negative coefficients on every machine and length of the list. (Added to the owner's
  ranges: the whole periods of 2..11, 2..13, 5..13, 5..17; 2..19 and 5..23 to L = 178.)
- A5. Both identities in exact fractions at z = 1/4 and 3/2, five machines, L <= 40: 800 checks, 0 differences.
  Rows 5, 7: at the five lengths with a negative T_k the polynomial sum T_k z^(k-1) has no real root in z > 0
  (exact count of real roots), so TS holds there at every z >= 0, not only on the grid. W d / ln P: 0.8438,
  0.9056, 0.9340 at q = 7, 13, 19; least elsewhere 1.0306 at q = 23, every prime to 999,983.
- A6. Easy row: 0 differences on the seven pairs (453 cells with k from 1 to the largest count of M; counting
  k = 0..L gives 1,245 on these ranges, and the owner's 1,236 if the range of M = 5, r = 23 ends at L = 7); one
  length past the range the formula fails at all seven. At M = 5, r = 23 it holds up to L = 8 = a_23 and fails
  at 9. First shared range, four pairs: 0 differences (1,042
  cells in this convention; the owner's 3,912 is the sum of L + 1 over the four ranges), T'_k >= 0 at every one.
- A7. Read: holds. The map n -> n r^-1 (mod P_M) carries the open set of M to itself (r is a unit) and the class
  c of the window to consecutive columns starting at x_c r^-1, so the window is r windows of M with starts
  r^-1 apart; their lengths are ceil(L/r) for L mod r of the classes and floor(L/r) for the others. Two teeth:
  the same rows with the tooth distances a_p r^-1, the class machine of session 50.

## 3. The build

### B1. The identities, TS, SB. PROVED for every machine

(I2) G'(z) - L d G(z) = (1 - z) sum over k >= 1 of U_k z^(k-1). The right side is
U_1 + sum over k >= 1 of (U_(k+1) - U_k) z^k; U_(k+1) - U_k = -L d a_k + (k + 1) a_(k+1) and
U_1 = a_1 - L d a_0 (U_0 = L d - E X = 0); so the coefficient of z^k is (k + 1) a_(k+1) - L d a_k at every k >= 0,
which is that of G' - L d G.
(I1) T_k = U_k - d k a_k (E[X; X >= k] = k a_k + E[X; X >= k + 1]), so
(1 - z) sum T_k z^(k-1) = G' - L d G - d (1 - z) G' = (1 - d + d z) G' - L d G. OS gives SB (U_k = T_k + d k a_k).
TS gives GF. Phi(z) = G(z) / (1 - d + d z)^L has Phi'(z) = (1 - z) T(z) / (1 - d + d z)^(L+1),
T(z) = sum T_k z^(k-1). Under TS, Phi rises on [0, 1] and falls after; Phi(1) = 1; so G(z) <= (1 - d + d z)^L at
every z >= 0. No division by G.
SB gives the exponential form. Psi(z) = G(z) e^(-L d z) has Psi' = (1 - z) U(z) e^(-L d z) with U >= 0, so
Psi <= Psi(1) = e^(-L d): E z^X <= exp(-L d (1 - z)) at every z >= 0. At z = 0: N(L) <= P exp(-L d).
The binomial has T_k = 0 at every k ((k + 1) b_(k+1) (1 - d) = d (L - k) b_k), so OS reads
E[X - L d; X >= k + 1] <= d (L - k) P(X = k): the excess of the count over its mean above k is at most what the
binomial has.
What each form gives for FW.
- The form of the lemma, N(W) <= P (1 - d)^W: FW at every q >= 5 (C0, session 52).
- The exponential form, N(W) <= P exp(-W d): FW when W d > ln P: every q >= 5 but 7, 13, 19. Proof: at the
  primes 5..97 by the values (0.844, 0.906, 0.934 at 7, 13, 19; at least 1.0306 elsewhere, least at q = 23);
  from 101 on the bound of C0 uses d only and is at least 1.746.
So SB at L = W(q) gives FW at every q but 7, 13, 19, and OS or TS at L = W(q) gives FW at every q.

### B2. OS through an easy row, an independent row, one period. PROVED, both teeth

Setting: M a machine, r a prime that is not a row of M, t teeth, theta = t/r, d' = d (1 - theta);
f_k(x) = d'(L - x)[x >= k] - (1 - d') x [x >= k + 1], so that T'_k = E f_k(X') for the count X' on M + r.
Easy row (no phase of r strikes two openings of M in the window; then t X <= r). Given the openings of M,
X' = X - 1 at t X phases and X' = X at the others: T'_k = E_M[(1 - theta X) f_k(X) + theta X f_k(X - 1)]. With
the tails A_k = P(X >= k), B_k = E[X; X >= k] and the squares, the terms in B_(k+1) cancel and
T'_k = (1 - theta) T_k + theta k [(1 - d')(k + 1) a_(k+1) - d'(L - k) a_k]
     = (1 - (k + 1) theta) T_k + k theta T_(k+1) + d theta^2 k [(k + 1) a_(k+1) + (L - k) a_k]
(the two lines differ by k theta (T_(k+1) - T_k) = k theta [(1 - d)(k + 1) a_(k+1) - d (L - k) a_k]).
OS passes: if (k + 1) theta <= 1 every term of the second line is at least 0. If (k + 1) theta > 1 >= k theta,
then k + 1 exceeds every count of M in the window (t X <= r), so a_(k+1) = 0, T_(k+1) = 0, T_k = d (L - k) a_k and
T'_k = d (L - k) a_k (1 - k theta)(1 - theta) >= 0. If k theta > 1, a_k = 0 and T'_k = 0.
Independent strikes in place of the row (each opening struck with probability theta, independently):
G becomes G(w), w = z + theta (1 - z), and 1 - d' + d' z = 1 - d + d w, so by (I1)
T_new(z) = (1 - theta)^2 T(w). TS is kept (w >= 0); OS is kept (w has coefficients at least 0 in z).
One period further: the count at L + P is the count at L plus A. So
T_k at L + P = T_(k-A) at L + d (1 - d) P a_(k-A) (the extra is d (P - A) P(X >= k - A) - (1 - d) A P(X >= k - A + 1)
with A = d P), and in generating form T_(L+P)(z) = z^A T_L(z) + d (1 - d) P z^(A-1) G_L(z). At L = P itself
T_k = d (1 - d) P [k = A]. So OS at the lengths of one period gives OS at every L, and TS likewise.
Consequences for every q (the finite machines by the integer checks of section 2).
- OS at every L, by the whole period and the shift: one tooth 2; 2, 3; 2..5; 2..7; 2..11; 2..13. Two teeth 5;
  5..11; 5..13; 5..17. TS at every L for the rows 5, 7 (the five lengths by the count of real roots), so GF
  at every L there once more.
- One tooth, every q: OS at every L <= 58. The rows p >= L/2 are easy at L (row 2 below, session 52), the rows
  below 29 are the machines 2..2 to 2..23, and OS holds on each at every L <= 58. So also TS, GF, SB and the
  product form of the lemma at every L <= 58 for every q (session 52 had GF to 46).
- Two teeth, every q: OS at every L <= 10. The rows p > 3L - 2 are easy, the rows up to 28 are the machines
  5..5 to 5..23, and OS holds on each at L <= 10 (at the rows 5, 7 the exceptions start at L = 11).

### B3. The recursion through any row, any range. PROVED (exact), both teeth

m_c = the number of openings of M in the window that the phase c of r strikes; sum over c of m_c = t X;
T'_k = E_M[(1/r) sum over c of f_k(X - m_c)]. For m >= 2,
f(x - m) = f(x) - m (f(x) - f(x - 1)) + sum over i = 0..m - 2 of (m - 1 - i) D2f(x - i),
D2f(y) = f(y) - 2 f(y - 1) + f(y - 2), and D2f_k is not zero only at three counts:
D2f_k(k) = d'(L - k), D2f_k(k + 1) = -[d'(L - 2k) + k + 1], D2f_k(k + 2) = (1 - d') k. So
T'_k = (the easy-row right side) + (1/r) { d'(L - k) V_k - [d'(L - 2k) + k + 1] V_(k+1) + k (1 - d') V_(k+2) },
V_j = the mean over the windows of M of the number of (phase c, pair of openings struck by c) with
X - b = j, b the openings struck by c between the two. The difference from the easy row is carried by the
phases with m_c >= 2. In the first shared range of one tooth b = 0 and V_j = nu_j, the owner's formula.
Checked by direct count in integers, any range (phases with three and more openings included): one tooth
M = 2, 3, 5 with r = 7 (L <= 70) and r = 11 (L <= 60), M = 3, 5 with r = 7 (L <= 40); two teeth M = 5 with r = 7
(L <= 40), M = 5, 7 with r = 11 and r = 13 (L <= 45): 3,276 cells, 0 differences.
The shared term has one negative part, at V_(k+1): the windows with k + 1 openings in which a phase strikes
two, so that the count falls from k + 1 to k - 1.

### B4. The first shared range in one tooth: the build stops here

What the recursion needs. The tails sum over j >= k of nu_j enter the shared term with alternating signs
(+, -, +, - on four consecutive tails), so a bound on the tails does not give the sign. The statement the
recursion needs is the three-term one,
[d'(L - 2k) + k + 1] nu_(k+1) <= d'(L - k) nu_k + k (1 - d') nu_(k+2) + r (part 1 + part 2),
and its one-term form UB (the two helping terms dropped):
[d'(L - 2k) + k + 1] nu_(k+1) <= (r - k - 1) T_k + k T_(k+1) + (d/r) k [(k + 1) a_(k+1) + (L - k) a_k].
The model where both sides meet: a binomial count (T = 0) with classes chosen independently
(nu_j = C(j, 2) a_j / r): then the shared term is -k (k + 1) a_(k+1) / r^2 to the first order in 1/r and part 2
is +k (k + 1) a_(k+1) / r^2. So with T = 0 the recursion needs exactly the count-by-count ratio at most 1, which
is false (A2); the room comes from T_k and T_(k+1) of M, that is from OS on M with its size, not its sign.
At the least count k_min of the length (k + 1 = k_min) T_k = 0, T_(k+1) = (1 - d) k_min a_(k_min), and UB reads
E(N_2 | X = k_min) <= k_min (k_min - 1)(1 - d') / [d'(L - 2 k_min + 2) + k_min].
What is proved about nu: its sum over the counts (the pair law, C1: r E N_2 <= E C(X, 2)); the law of one
class (A7: m_c is a count of M on 3 or 4 columns); N_2 <= X/2. None of these bounds nu_(k+1) at one count:
a window at the least count whose openings are all in pairs 2r apart (N_2 = k_min / 2) is excluded by none of
them, and it makes T'_k negative at k = k_min - 1 (the bound above is below k_min / 2 exactly when
k_min < d' L + 2, which holds at a least count).
So B4 stops at the exact term nu_(k+1) = E[N_2; X = k + 1]: the windows with k + 1 openings that hold a pair of
openings 2r apart, against T_k, T_(k+1), a_k, a_(k+1) of M. MEASURED (the test): UB holds at every cell of
r = 7..23, its largest ratio is at k + 1 = the least count at every r, and T'_k >= 0 at every cell.

### B5. The same range in the frame of C3: stops at the same windows

E SH <= E IS is sum over k of z^k [a_k Q_k(u) - r nu_k] >= 0 with u = (1 - z)/(r z) and
Q_k(u) = sum over j >= 2 of C(k, j) u^(j-2) (the whole of IS). Count by count it holds exactly when
r nu_k / a_k <= Q_k(u); Q_k(0) = C(k, 2), so at the cells of A2 it fails for u below the root of
Q_k(u) = r nu_k / a_k (at M = 2, 3, 5, r = 7, L = 20, k = 4: 6 + 4u + u^2 = 7, u = 0.236, z above 0.377) and the
larger counts pay. MEASURED: E SH / E IS at most 0.396. A proof needs the weight a_k of the least count
against the bulk, the same windows as B4.

### B6. The lift to two teeth

- B2 holds as written with t = 2 (checked at M = 5, 7 with r = 31; 5, 7, 11 with 37; 5 with 23).
- Base machines: OS at every L for the rows 5; 5..11; 5..13; 5..17 (whole period and shift). OS at every
  L <= 10 for every q. The rows 5, 7 apart: OS fails there at L = 11, 12, 15, 17, 18; TS and GF hold at every L.
- B3 holds as written with t = 2 (checked, 1,534 cells). A phase strikes two openings a_r or r - a_r apart, or
  a multiple of r apart (two phases); first from L = min(a_r, r - a_r) + 1.
- B4 lifts as it stands, with the same stop: the term is V_(k+1), the windows with k + 1 openings in which a
  phase of r strikes two. The row 7 on the row 5 shows that the term is not always small: there T'_5 < 0 at
  L = 11.

## 4. Results of the test on B4

Gate: the recursion reproduces T' of M + r from its own distribution at every cell, integers: 0 differences
in 2,392 cells (94, 208, 282, 458, 558, 792 for r = 7..23; k from 1 to the largest count of M).

(a) The windows of A2.
- (r, L, k) = (7, 20, 4): least count 4; the 2 windows with 4 openings start at -10 and -9; openings
  -7, -1, 1, 7; gaps 6, 2, 6; the pair (-7, 7); the columns between the openings are struck by 2, 3, 5, each of
  them somewhere alone. The window sits on the mirror centre 0.
- (23, 70, 6): least count 6; the 4 windows with 6 openings start at 4,557,110 and 4,557,111 and at their
  images -4,557,180 and -4,557,179 under x -> -x. Openings 4,557,121, 127, 143, 149, 151, 167; gaps 6, 16, 6, 2, 16;
  flanks 11 and 12 (or 10 and 13). The pair 46 apart is the first and the last of the six. Every row 2..19
  strikes between the openings and each is somewhere the only striker. (23, 71, 6): the windows from 4,557,110
  and from -4,557,180. Seen from the middle c = 4,557,144 of the pair the openings are
  c - 23, c - 17, c - 1, c + 5, c + 7, c + 23; c is not a mirror centre of the period.

(b) The parts, every cell.

| top row r on 2..r- | cells | T'_k < 0 | upper tails above 1; largest at (L, k) | shared term < 0 | least T' / (part 1 + part 2) at (L, k), least count | UB above 1; largest at (L, k), least count |
|---|---|---|---|---|---|---|
| 7 | 94 | 0 | 0; 0.405 at (26, 6) | 23 of 65 | 0.588 at (24, 5), 6 | 0; 0.8025 at (21, 3), 4 |
| 11 | 208 | 0 | 0; 0.379 at (42, 8) | 42 of 135 | 0.796 at (40, 8), 8 | 0; 0.471 at (35, 5), 6 |
| 13 | 282 | 0 | 0; 0.578 at (33, 10) | 54 of 210 | 0.849 at (52, 10), 8 | 0; 0.507 at (52, 7), 8 |
| 17 | 458 | 0 | 0; 0.515 at (43, 12) | 90 of 328 | 0.912 at (68, 12), 10 | 0; 0.303 at (65, 8), 9 |
| 19 | 558 | 0 | 0; 0.419 at (67, 17) | 116 of 433 | 0.938 at (76, 13), 9 | 0; 0.606 at (63, 5), 6 |
| 23 | 792 | 0 | 0; 0.504 at (77, 19) | 143 of 645 | 0.949 at (92, 15), 9 | 0; 0.637 at (71, 5), 6 |

- T'_k >= 0 at every cell (new at r = 19 and 23).
- The lower tails are above 1 at 2, 0, 0, 0, 4, 2 cells (the least counts of A2 and four cells at r = 19).
- Part 1 + part 2 is below zero at 4, 2, 2, 0, 0, 0 cells, all at k >= r - 1 (more openings than classes can
  take one each); the shared term is at least 0 there.
- The shared term takes at most 41 per cent of the first two parts at r = 7 and 5 per cent at r = 23:
  1 - ratio = 0.41, 0.20, 0.15, 0.088, 0.062, 0.051. From r = 13 on the least ratio sits in the bulk of the
  counts at the longest lengths, not at the least count.
- UB: its largest ratio is at k + 1 = the least count at every r. At (7, 21, 3): one pair in the one window
  with 4 openings against the bound 1.246.
The two cells in full (values of T' and its parts):

M = 2, 3, 5, r = 7, L = 20 (c_k = 2, 16, 12 and P nu_k = 2, 12, 4 at k = 4, 5, 6):

| k | part 1 | part 2 | part 3 | T'_k |
|---|---|---|---|---|
| 2 | 0 | 0 | +0.0147 | 0.0147 |
| 3 | 0.0838 | 0.0044 | +0.0637 | 0.1518 |
| 4 | 1.1225 | 0.0813 | -0.3488 | 0.8550 |
| 5 | 1.3333 | 0.2830 | +0.0381 | 1.6544 |
| 6 | 0 | 0.1829 | +0.0610 | 0.2438 |

M = 2..19, r = 23, L = 70: the shared term is positive at k = 4..9 and 13..17 and negative at k = 10, 11, 12
(-0.023, -0.078, -0.051 against part 1 of 1.17, 2.10, 2.15); at the least count k = 6 it is +2.2e-4 against
part 1 of 2.2e-4.

Scorecard.
- Checks: as predicted; the two small points of section 2 (0.396 for 0.394; the cell conventions).
- Gate: held. (a) (7, 20, 4): held. (23, 70, 6): held in every part (two mirror pairs; one pair each; the pair
  is the first and last opening; not at the mirror centre).
- (b) Upper tails 0 exceptions, largest at most 0.6: held (0.578). T'_k >= 0: held.
  "The shared term is negative at more than half of the cells": FALSE AS STATED (22 to 35 per cent).
  "Least ratio at least 0.3": held (0.588). "It sits within one of the least count": FALSE AS STATED from
  r = 13 on (10 against 8; 12 against 10; 13 against 9; 15 against 9).
  "UB holds": held. "Largest ratio at most 0.8": FALSE AS STATED by 0.0025 (0.8025 at r = 7).

## 5. Where line S stands

PROVED for every q (this session).
- B1: the identities (I1), (I2); OS gives SB; TS gives GF at every z >= 0; SB gives E z^X <= exp(-L d (1 - z)).
  OS or TS at L = W gives FW at every q; SB at L = W gives FW at every q but 7, 13, 19.
- B2: OS passes through an easy row (both teeth, with the recursion), through an independent row
  (T becomes (1 - theta)^2 T(w)), and from one period to every length. OS at every L <= 58 for every q in one
  tooth and at every L <= 10 for every q in two teeth; hence GF, SB and N(L) <= P (1 - d)^L there. OS at every
  L on the machines 2..2 to 2..13 and 5, 5..11, 5..13, 5..17; TS at every L on the rows 5, 7.
- B3: the recursion of T through any row at any range, with the shared term at the three counts k, k + 1, k + 2.
MEASURED.
- OS: the owner's list and the added ranges, 0 exceptions but the five cells of the rows 5, 7.
- The first shared range, top rows 7..23: T'_k >= 0 at 2,392 cells; UB at every cell, largest 0.8025.
FALSE AS STATED (owner's A2, checked): the count-by-count form; PAIR(z) at small z.
OPEN.
- The exact term where the build stops (B4): nu_(k+1) = E[N_2; X = k + 1], the windows with k + 1 openings that
  hold a pair of openings 2r apart, against T_k, T_(k+1), a_k, a_(k+1) of M: the statement UB, or the three-term
  one. At the least count: E(N_2 | X = k_min) <= k_min (k_min - 1)(1 - d') / [d'(L - 2 k_min + 2) + k_min].
- Two teeth: the same term with the pairs a_r or r - a_r apart; the row 7 on the row 5 is an exception of OS.

## 6. Next test (not run): the windows at the least count

Objects. One tooth, top rows r = 7..29 on M = 2..r- (r = 29 from the stored joint counts on 2..23), every L of
the first shared range: k_min(L); the windows with k_min openings; how many hold a pair 2r apart and how many
pairs; whether the pair is the first and last opening; their place (mirror centre or not).
Statements. LC(r): E(N_2 | X = k_min) <= k_min (k_min - 1)(1 - d') / [d'(L - 2 k_min + 2) + k_min] at every L.
UB at r = 29 at every cell (the gate of this session carries over: only M is needed).
Prediction: no window at the least count holds two pairs; where it holds one, the pair is its first and last
opening; LC holds with ratio at most 0.81 (r = 7, L = 21), at most 0.65 from r = 11 on; UB at r = 29 holds with
its largest ratio at k + 1 = the least count.
Refuted by: a least-count window with two pairs or with an inner pair; a ratio of LC above 1; UB above 1.
Child: if the pair is always the two ends, the term is a statement about k_min - 1 consecutive gaps of M that
sum to 2r inside a window with no other opening; state it in gaps and bound their number by the gap law.
