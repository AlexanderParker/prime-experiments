# Session 51, line S: the count of runs

Date: 2026-11-28. Line S moves from the longest run to the count of runs (owner). No unstick round this session.
Script: `work/S/session51.py`. Words as since session 49: approach, exception, hit.

## 0. The count form of FW (card `knowledge/docs__covering-bound-route.md`)

Coordinates. The card works in its halved coordinate with the gear 3 inside the machine: every odd prime blocks two
adjacent residues, the period is 3P and the share of exposed positions is d / 3. Its t-space (the positions gear 3
leaves open, reindexed) is the column coordinate of this folder: row p >= 5 strikes two classes a_p = 3^-1 (mod p)
apart, the period is P = prod p, the share of openings is d = prod (1 - 2/p). A gap of k columns is a gap of 3k
halved positions, so N_halved(3j) = 3 N(j), the gaps above 3j halved are the gaps above j columns, and
h_halved(3j) / d_halved = h(j) / d. Everything below is in columns, twin machine 5..q.

Objects.
- N(L) = the number of columns x of the period from which the L columns x, ..., x + L - 1 are all struck
  = the sum over the gaps g of max(0, g - L) (a gap g holds g - 1 struck columns and g - L such starts).
  N(0) = P, N(1) = P - A with A = prod (p - 2) the number of openings, and N(L) = 0 exactly when L >= F(q).
  FW(q) is N(W(q)) = 0. With one phase per row drawn uniformly, N(L) / P is the probability that L given
  consecutive columns are all struck (a column of the period is a phase vector).
- The hazard h(L) = (N(L) - N(L+1)) / N(L) = (number of gaps longer than L) / N(L): of the struck runs that
  reach the length L, the share whose next column is open. h(0) = d.
- The gear recursion (card, exact): remove one row p; the count for the rows R on a set S of columns is the mean
  over the phases of p of the count for R - p on the columns of S that p does not strike,
  c_R(S) = (1/p) sum over the phases f of c_(R-p)(S minus the strikes of p at f), where c_R(S) is the share of
  the phase vectors of R that strike all of S. It is JL read on counts: JL reads the longest run, this reads
  all runs.

What the card proves and measures (column coordinates).
- The lemma, OPEN: N(L) <= P (1 - d)^L. It follows by induction from the step law h(L) >= d at every L (card:
  "follows by induction from the single step"); the card records the step law as "verified and open".
  MEASURED on the card: the halved lemma and the halved step law exhaustively at the top rows 19, 23, 29, 31
  (4.8 million to 100 billion phase vectors), 0 exceptions, worst ratio 1.000000; the column bound for the rows
  5..7 to 5..17, 0 exceptions. PROVED on the card at four halved lengths L = 1, 3, 6, 9: the halved first step
  and the column hazards h(1), h(2), h(3) >= d, for every machine.
- MEASURED on the card, mechanism open: the least hazard over all halved lengths is the first one,
  d_halved / (1 - d_halved), for the top rows 7..23 (in columns: h(j) / d >= 1 / (1 - d/3) at every j >= 1).
  The hazard is not monotone (dips recorded on the card).
- The universal bound h(L) >= 1 / (F - L): exact, and it quotes F.
- "c(S) <= (1 - d)^|S|" is FALSE AS STATED (card: gears 3, 5 on five multiples of 5); the owner's run C below
  extends it to the peel at q = 19.
- The second moment on the card: N(L) <= P / (L d) under the hypothesis that all covariances are at most zero.
- The needed rate against d (card, halved): d / needed = 0.92, 1.02, 1.27, 1.35, 2.18, 9.14, 49.5, 2184 at the
  top rows 19, 23, 29, 43, 101, 1009, 10007, 10^6.
- Per-row conditional blocking of the next position after a covered run: "almost always below 2/q" (card,
  rows 5..13), with Lemma A proved (a phase that blocks the next position and nothing earlier is disfavoured).
- Open leads of the card: "the inductive hypothesis must be spread-aware"; "prove that min_L h(L) = h(1)".

What FW needs of the count (owner). G(q): N(a + q) <= rho N(a) for every a, with
rho = exp(-ln P / floor(W(q) / q)), about 1/400 for large q: of the struck runs that reach any length a, at most
a share rho last q columns more. G(q) gives N(k q) <= rho^k P = 1 at k = floor(W / q), so N(W) <= 1. N(L) is
even for 1 <= L < P: the mirror c -> -c carries a struck window to a struck window, and a window equal to its
mirror holds the column 0 (L odd) or the columns (P - 1)/2, (P + 1)/2 (L even), all open (session 50, mirror
centre). So N(W) <= 1 is N(W) = 0, which is FW(q).
In hazards: G(q) holds when the hazards over every q consecutive lengths satisfy
prod (1 - h(L)) <= rho; the pointwise form is h(L) >= eta(q) = 1 - rho^(1/q), about ln P / W(q), about 6/q,
against the share d, about 2.5 / ln^2 q.

## 1. Owner's runs (session 51), recorded as the owner's

Twin machine 5..q, column coordinates.

A. Hazard, q = 5..29, every L: h(L) >= d, 0 exceptions; least h/d over L >= 1 is 1.667, 1.167, 1.216, 1.200,
   1.179, 1.160, 1.146, 1.134 (at L = 1 for q = 5, at L = 2 after); h/d rises to 4.7 and 5.0 at the record
   length at 23 and 29. G(q) at q = 17, 19, 23, 29: the largest N(a + q)/N(a) is at a = 0: 0.000235, 0.000482,
   0.000192, 0.000031 against rho = 0.0034, 0.0085, 0.0030, 0.0055.
B. A struck past does not help: N(a + b) P <= N(a) N(b) for every a, b >= 1 with a + b < F, q = 11..29, 0
   exceptions; closest at (a, b) = (1, 2): 1.132, 1.092, 1.068, 1.052, 1.041, 1.035. One exception at q = 7:
   (2, 2), ratio 0.914. An argument that proves B at q = 7 is wrong.
C. Induction on rows by size alone, the peel table at q = 19. Lower machine T = the rows below the top k;
   S = an interval minus the strikes of the top k rows at one phase vector; c_T(S) = share of the phase vectors
   of T that strike all of S. Least -ln c_T(S) / |S| over every S, by k = 0..5: 0.267, 0.296, 0.333, 0.308,
   0.274, 0.229, against -ln(1 - d_T) = 0.267, 0.304, 0.352, 0.432, 0.560, 0.916. "c_T(S) <= (1 - d_T)^|S|" is
   FALSE AS STATED from k = 1 (two columns two apart, 1.0155) and by a factor 122 at k = 5. The worst S at each
   depth is what the top rows leave of a real struck run, so a bound by size alone at depth is a bound on the
   longest run. Not re-run (owner).
D. Negative association (the owner's argument). For one row p put Z_c = 1 if its phase is c. Exactly one Z_c is
   1, so the Z_c of a row are negatively associated, and the rows are independent. Column x is struck by row p
   iff Z = 1 at one of the two phases that strike x, so "every column of S is struck" is a non-decreasing
   function of the Z at the phases that strike S. Hence: if no row has a phase that strikes both a column of
   S_1 and a column of S_2 (no x in S_1, y in S_2 with x - y = 0 or +-a_p mod p), then
   P(S_1 and S_2 all struck) <= P(S_1 all struck) P(S_2 all struck), for any set of rows. Checked exactly on
   four row sets: 2,981 pairs with no shared phase, 0 above the product (largest 0.87); 18,019 pairs with a
   shared phase, 5,227 above, up to 11.6.
E. Consequence for a run of length L. The rows p > 3L + 1 have no phase that strikes the next column and a
   column of the run. So h(L) >= d_up pi_L, where d_up is the product of (1 - 2/p) over those rows and pi_L is
   the share of the runs of length at least L whose next column is struck by no row p <= 3L + 1. At q = 19 and
   23 the bound is 0.85 to 0.98 of h(L) for L <= 7, and pi_L is at least the product of (1 - 2/p) over the rows
   p <= 3L + 1 at every L (0 exceptions).

## 2. Pre-registration (written before any run of this session)

### Test 1: the checks of A, B, D, E

Routines. The gap histogram of each machine 5..q, q <= 29, by sieve (q = 29 from the stored gap sequence);
N(L) from the histogram. Gates: N(0) = P; N(1) = P - A; N(F) = 0; N(L) against the direct count of all-struck
windows on the struck array at q <= 19.
- A. Prediction: 0 differences: the eight least ratios and their lengths; h = 1 at L = F - 1, so h/d = 1/d =
  4.68 and 5.02; the four largest N(a + q)/N(a) at a = 0.
- B. Prediction: 0 differences. Hand value before the run, machine 5, 7: gaps 2, 1, 2, 2, 3, 2, 5, 1, 5, 2, 3, 2,
  2, 1, 2; N(2) = 8, N(4) = 2; N(2)^2 = 64 against N(4) P = 70, ratio 0.914.
- D. From the definition and by a second route. Route 1 (the definition): the struck array of one period; the
  count of the columns c with c + S all struck. Route 2: inclusion and exclusion over the subsets U of S with
  the per-row phase counts, sum of (-1)^|U| prod (p - nu_p(U)), nu_p(U) the number of phases of p that strike a
  column of U. Row sets: 5..7, 5..11, 5..13, 5..17, 5..19, 5..23, and the sets without the small rows 7..13,
  11..13, 17..23, 11..23. Pairs: single columns {0}, {delta}, delta = 1..60; an interval [0, L), L = 1..6,
  against one column y = L..L + 30 (the use E makes of D); two random sets of 1 to 3 columns in [0, 40) (500
  per row set, fixed seed); adjacent intervals [0, a), [a, a + b), a, b = 1..6. The owner's design of pairs is
  not on record here, so the counts are of this design. Prediction: among the pairs with no shared phase, 0
  above the product; among the pairs with a shared phase, some above. Refuted by: one pair with no shared
  phase above the product (then the argument D has a wrong step and E falls with it).
- E. pi_L from the definition at q = 7..23: the share of the run starts of length L whose next column no row
  p <= 3L + 1 strikes. Prediction: h(L) >= d_up pi_L at every L, 0 exceptions; the ratio d_up pi_L / h(L)
  within 0.85..0.98 at the lengths that have a row above 3L + 1 (L <= 5 at q = 19, L <= 7 at q = 23), and
  exactly 1 after; pi_L >= prod over p <= 3L + 1 of (1 - 2/p), 0 exceptions at q = 7..23.

### Test 2 (step 2): the first lap by the second moment

Statement. X = the number of openings among q consecutive columns. E X = q d. With R_delta = prod over the rows
of (1 - nu_p/p) / (1 - 2/p)^2 (nu_p = 2 if p | delta, 3 if p | 3 delta -+ 1, else 4),
Var X = q d (1 - d) + 2 d^2 T(q), T(q) = sum over delta = 1..q - 1 of (q - delta)(R_delta - 1), and
N(q) / P = P(X = 0) <= Var X / (q d)^2.
Gates: the pair law against the sieve at q <= 19 (every delta to 3q); Var X against the direct variance of the
window counts over the period at q <= 23; the running routine against exact fractions at q <= 97.
Run: every prime q from 5 to 10^7 (one pass: the factors of delta and of 3 delta -+ 1 by sieve; the two columns
delta = a_p and p - a_p enter when the row p enters).
Predictions. (a) T(q) < 0 at every prime q >= 11: the covariances sum below zero, so Var X < q d and the
bound is below 1 / (q d). (b) Var X / (q d)^2 <= rho(q) from a least prime q_0 between 8,000 and 20,000 on
(estimate: q d >= 1 / rho needs q / ln^2 q of about 165), with 0 exceptions from q_0 to 10^7. (c) Below q_0
the second moment is above rho at every prime 17 <= q < q_0 except possibly primes just below q_0.
Refuted by: an exception above 40,000; or T(q) > 0 at a prime above 100.
Child if (b) holds: the proof for every q above the range run (a bound on Var X for every q).

### Test 3 (step 4): the next column after a struck run, row by row

Objects. For the machine 5..q, a run start is a column x with x, ..., x + L - 1 all struck (N(L) of them); the
next column is x + L. For a row p: s_p(L) = the share of the run starts whose next column p strikes, split by
the tooth: through the class +u_p (then p also strikes the column a_p before the next one) and through the
class -u_p (then p also strikes the column p - a_p before the next one). r_p(L) = s_p(L) / (2/p). The whole
pattern of strikers of the next column is recorded (one histogram per L), so the chain is read from the same
data: f_k(L) = P(row p_k misses the next column | run, the rows before it in the order miss it) / (1 - 2/p_k).
The product of the chain over the rows p <= 3L + 1 is pi_L / prod (1 - 2/p).
Statements.
- PH0 (gate; proved in section 5 from D): a tooth whose phase strikes no column of the run has share at most
  1/p: through +u when L < a_p, through -u when L < p - a_p. Prediction: 0 exceptions.
- RS(q), the owner's row statement taken one row at a time: r_p(L) <= 1 for every row p and every L with
  N(L) > 0.
- CH(q): every chain factor f_k(L) >= 1, rows in increasing order; the same in decreasing order.
- Joint (owner's E): pi_L >= prod over p <= 3L + 1 of (1 - 2/p).
Test case, by hand before the run, machine 5, 7 (where B fails at (2, 2)): the eight run starts of length 2 are
8, 13, 14, 15, 19, 20, 21, 26; their next columns 10, 15, 16, 17, 21, 22, 23, 28 are struck by row 5 at 16, 21 and
by row 7 at 15, 22. So r_5(2) = (2/8)/(2/5) = 0.625, r_7(2) = (2/8)/(2/7) = 0.875. Length 3: starts 13, 14, 19,
20; next columns 16 (row 5), 17, 22 (row 7), 23: r_5(3) = 0.625, r_7(3) = 0.875. RS holds at the machine 5, 7 at
every length while B fails there: h(0), h(1), h(2), h(3) = 0.429, 0.6, 0.5, 0.5, and B at (2, 2) compares
(1 - h(2))(1 - h(3)) = 0.25 with (1 - h(0))(1 - h(1)) = 0.229. A statement against the row's own share 2/p does
not prove B; a statement against the rate after a shorter run would.
Predictions. PH0: 0 exceptions. RS: 0 exceptions at L <= 7 at every q <= 23; exceptions at q = 17, 19, 23 at
lengths L >= F/2, where few runs are left (at least one row above its share at some L >= 12 at q = 23). CH:
exceptions at the same lengths. Joint: 0 exceptions.
Refuted by: an exception of RS at L <= 7; or no exception of RS at all at q <= 23 (then RS for every q is the
statement of step 3 and its proof is the next node).
Child: the tooth that carries the exceptions (the dual-use tooth) and the columns of the run it strikes.

## 3. Results of test 1: the checks. 0 differences

Gates: N(0) = P, N(1) = P - A, N(F) = 0 at q = 5..29; N(L) equal to the direct count of all-struck windows at
every L, q = 5..19.

A (every number the owner's).

| q | d | least h/d over L >= 1 | at L | h/d at L = F - 1 | rho | largest N(a + q)/N(a) | at a |
|---|---|---|---|---|---|---|---|
| 5 | 0.6000 | 1.667 | 1 | 1.667 | (W < q) | | |
| 7 | 0.4286 | 1.167 | 2 | 2.333 | 0.0286 | 0 (F <= q) | |
| 11 | 0.3506 | 1.216 | 2 | 2.852 | 0.0026 | 0 (F <= q) | |
| 13 | 0.2967 | 1.200 | 2 | 3.370 | 0.0141 | 0 (F <= q) | |
| 17 | 0.2618 | 1.179 | 2 | 3.820 | 0.0034 | 0.000235 | 0 |
| 19 | 0.2342 | 1.160 | 2 | 4.269 | 0.0085 | 0.000482 | 0 |
| 23 | 0.2139 | 1.146 | 2 | 4.676 | 0.0030 | 0.000192 | 0 |
| 29 | 0.1991 | 1.134 | 2 | 5.022 | 0.0055 | 0.000031 | 0 |

h(L) >= d at every L, 0 exceptions, q = 5..29. At L = F - 1 the hazard is 1 (only the record gaps are left), so
h/d = 1/d. The card's floor 1 / (1 - d/3) = 1.250, 1.167, 1.132, 1.110, 1.096, 1.085, 1.077, 1.071 is below the
least column hazard at every q but 7, where they are equal.

B. N(a + b) P <= N(a) N(b), a, b >= 1, a + b < F: 9, 25, 72, 144, 272, 441 unordered pairs at q = 11..29, 0
exceptions; closest at (1, 2): 1.132, 1.092, 1.068, 1.052, 1.041, 1.035. q = 7: 4 pairs, one exception (2, 2),
64 against 70, ratio 0.914 (the hand value).

D. Design of this session (section 2): 782 pairs on each of ten row sets, 7,820 pairs; each count by inclusion and
exclusion, and by the definition on the struck array for every pair of nine row sets and for 34 pairs at the
rows 5..23 (7,072 pairs by both routes, 0 differences between the routes).

| rows | no shared phase: pairs, above the product, largest | shared phase: pairs, above, largest |
|---|---|---|
| 5, 7 | 43, 0, 0.700 | 739, 271, 4.38 |
| 5..11 | 28, 0, 0.838 | 754, 349, 2.39 |
| 5..13 | 23, 0, 0.898 | 759, 335, 2.21 |
| 5..17 | 18, 0, 0.927 | 764, 312, 1.94 |
| 5..19 | 13, 0, 0.945 | 769, 332, 1.81 |
| 5..23 | 8, 0, 0.957 | 774, 314, 1.58 |
| 7, 11, 13 | 77, 0, 0.782 | 705, 305, 4.53 |
| 11, 13 | 178, 0, 0.591 | 604, 180, 17.9 |
| 17, 19, 23 | 215, 0, 0.732 | 567, 216, 17.9 |
| 11..23 | 85, 0, 0.883 | 697, 306, 2.90 |
| all | 688, 0, 0.957 | 7,132, 2,920, 17.9 |

The largest ratio with no shared phase is at the pair {0}, {1} in every row set. The owner's counts (2,981 and
18,019 pairs; 0 and 5,227 above; largest 0.87 and 11.6) are of the owner's design; the statement checks on this
one: 0 pairs with no shared phase above the product.

E. h(L) >= d_up pi_L: 0 exceptions at every L, q = 7..23. The bound as a share of h(L), at the lengths that have
a row above 3L + 1:

| q | L = 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| 7 | 0.714 | | | | | | |
| 11 | 0.769 | 0.931 | 0.909 | | | | |
| 13 | 0.806 | 0.923 | 0.892 | | | | |
| 17 | 0.830 | 0.927 | 0.895 | 0.979 | 0.963 | | |
| 19 | 0.848 | 0.932 | 0.901 | 0.968 | 0.945 | | |
| 23 | 0.862 | 0.936 | 0.907 | 0.964 | 0.939 | 0.983 | 0.976 |

At q = 19 and 23: 0.848 to 0.983, the owner's 0.85 to 0.98. At q = 19 the lengths 6 and 7 have no row above
3L + 1 (19 and 22), so the bound is h(L) itself there. pi_L >= prod over p <= 3L + 1 of (1 - 2/p): 0 exceptions
at q = 7..23; the least ratio over L >= 2 is at L = 2 at every q: 1.167, 1.132, 1.108, 1.093, 1.081, 1.073.

## 4. Step 1: D and E, written out

Setting for both. A machine is a finite set R of rows. Row p has p phases; at the phase f it strikes a set
B_p(f) of columns (twin machine: the classes f and f + a_p mod p). The rows take their phases independently,
row p by any law on its phases (uniform in the machine; the proofs use no property of the law). c_R(S) is the
probability that every column of the set S is struck by a row of R; c_R of the empty set is 1, and with no row
c(S) = 0 for S not empty. A column of the period is a phase vector, so with uniform laws c_R(S) is the share of
the columns x of the period with x + S all struck.

Facts used. (i) The gear recursion: c_R(S) = sum over the phases f of p of P(f) c_(R-p)(S minus B_p(f)).
(ii) Monotone: S' inside S gives c(S') >= c(S).

**D.** Hypothesis: no row of R has a phase that strikes both a column of S_1 and a column of S_2. Then
c_R(S_1 u S_2) <= c_R(S_1) c_R(S_2).
Proof, by induction on the number of rows. With no row both sides are 1 if S_1 and S_2 are empty and 0
otherwise. Take a row p of R and write c' for c_(R-p), x = c'(S_1), y = c'(S_2). The phases of p are of three
kinds: those that strike a column of S_1, those that strike a column of S_2, and the rest; by the hypothesis the
first two kinds are disjoint. The hypothesis passes to subsets of S_1, S_2 and to R - p, so by induction, at a
phase f of the first kind c'((S_1 minus B) u S_2) <= x_f y with x_f = c'(S_1 minus B_p(f)) >= x; at a phase of
the second kind c'(S_1 u (S_2 minus B)) <= x y_f with y_f >= y; at the rest c'(S_1 u S_2) <= x y. Put
alpha = sum over the first kind of P(f)(x_f - x) >= 0 and beta = sum over the second kind of P(f)(y_f - y) >= 0.
The recursion gives c_R(S_1 u S_2) <= x y + y alpha + x beta, c_R(S_1) = x + alpha, c_R(S_2) = y + beta, so
c_R(S_1) c_R(S_2) - c_R(S_1 u S_2) >= alpha beta >= 0. QED.
Hypotheses, all of them: the rows are independent; each row is at exactly one phase; no phase of any row serves
both sets. Not used: the tooth distance, the number of teeth, the uniform law, the form of S_1 and S_2. In the
twin machine the third hypothesis reads: no x in S_1, y in S_2 and row p with x - y = 0 or +-a_p (mod p), that
is, no row divides delta (3 delta - 1)(3 delta + 1) for a difference delta = x - y.
Prior art: negative association of a one-of-p choice and its closure rules (Joag-Dev and Proschan 1983).

Consequences of D for every machine.
- D1. Two columns delta apart with no row dividing delta (9 delta^2 - 1) are struck together at most as often
  as independently; adjacent columns always (delta = 1 gives 1 * 2 * 4). So N(2) P <= N(1)^2, which is B at
  (1, 1) and the hazard at L = 1: h(1) >= d for every machine (the card has it by closed form).
- PH0. For a row p and a phase f that strikes no column of S: P(p at f | S struck) <= P(f). Proof: the weight of
  a phase g is P(g) c_(R-p)(S minus B_p(g)), and c_(R-p)(S) is the least of the second factors.
- The need of a row (exact). Fix the phases of the other rows; U = the columns of S they leave open. If U is
  empty the run is struck at every phase of p, and p strikes a given further column y at its own share 2/p. If
  U is not empty p must strike all of U (p has a column of its own in S), which leaves at most two phases. With
  n_p = P(U not empty | S struck) and lambda_p = P(p strikes y | S struck, U not empty):
  P(p strikes y | S struck) - 2/p = n_p (lambda_p - 2/p).
  A row is above or below its share only through the runs in which it has a column of its own.

**E.** Hypothesis: R = R_low u R_up, and no row of R_up has a phase that strikes both the column y and a column
of S. Then P(y open | S struck) >= d_up P(no row of R_low strikes y | S struck), d_up = the probability that no
row of R_up strikes y (prod (1 - 2/p) in the twin machine).
Proof. Fix the phases w of R_low; S'(w) = the columns of S they leave open. Given w, S is struck with
probability c_up(S'), and S is struck and y is struck by R_up with probability c_up(S' u {y}) <=
c_up(S') c_up({y}) = c_up(S')(1 - d_up) by D for the rows R_up (S' is inside S). So given w, S is struck and no
row of R_up strikes y with probability at least d_up c_up(S'). Multiply by the indicator that no row of R_low
strikes y at w and take the mean over w: P(S struck and y open) >= d_up P(S struck and R_low misses y). QED.
For a run: S = [0, L), y = L. A row p has a phase that strikes L and a column of the run exactly when p divides
delta or 3 delta -+ 1 for some delta = 1..L. Every prime p >= 5 is 3 delta - 1 or 3 delta + 1 with
delta = (p +- 1)/3, and delta <= L exactly when p <= 3L + 1; a row above 3L + 1 divides none of the numbers
delta <= L, 3 delta -+ 1 <= 3L + 1. So R_low is exactly the rows p <= 3L + 1, and
h(L) >= d_up(L) pi_L for every machine, with pi_L the share of the runs of length at least L whose next column
no row p <= 3L + 1 strikes. For a row above 3L + 1 the need identity gives r_p(L) = 1 - n_p(L): its share of
the next column falls below 2/p by exactly the share of the runs in which it has a column of its own.

Three exact forms of the hazard (each a one-line identity on the gap histogram).
- h(L) = 1 / m(L), m(L) = N(L) / (number of gaps above L) = the mean of what is left of a gap that has passed
  L columns. The lemma h(L) >= d is m(L) <= m(0) = 1/d: what is left of a gap is on average at most a whole gap.
  Prior art: the class "new better than used in expectation" of reliability theory.
- h(L) >= d is N(L + 1) P <= N(L) N(1): B at b = 1. The run and its next column are struck together at most as
  often as independently. B at b >= 2 is FALSE AS STATED at q = 7; the lemma is the case b = 1.
- h(L) / d = P(run struck | column L open) / P(run struck): seen from an opening, the L columns before it are
  all struck at least as often as L columns anywhere. Seen from an opening, row p never strikes the columns a
  multiple of p away, strikes those +-a_p (mod p) away at 1/(p - 2), and every other column at 2/(p - 2).

The recursion with a shared phase (R1, exact; checked on 486 instances with exact fractions, any row removed,
intervals and other sets). Put Delta_R(S) = c_R(S) c_R({L}) - c_R(S u {L}) (at least 0 means: S and the column
L are struck together at most as often as independently). Remove a row p; the two phases of p that strike L
are L and L - a_p; r_p = (mean of c_(R-p)(S minus B_p(f)) over those two phases) / c_R(S), the ratio of test 3.
Delta_R(S) = (1/p) sum over the p - 2 phases f that miss L of Delta_(R-p)(S minus B_p(f))
           + (2/p) d_(R-p) c_R(S) (1 - r_p).
With no shared phase r_p <= 1 by PH0 and the first sum is at least 0 by induction: that is D. With a shared
phase the row's own term has the sign of 1 - r_p, and the sets S minus B_p(f) of the first sum are no longer
intervals.

## 5. Step 2: the first lap

Statement. X = the number of openings among q consecutive columns, phases uniform. E X = q d,
Var X = q d (1 - d) + 2 d^2 T(q), T(q) = sum over delta = 1..q - 1 of (q - delta)(R_delta - 1), from the pair
law, and N(q) / P = P(X = 0) <= P(|X - q d| >= q d) <= Var X / (q d)^2. PROVED for every q (the pair law is
the product over the rows of the count of phases that miss both columns; the last step is the second-moment
inequality).
Gates: the pair law against the sieve at q = 7..19, delta = 1..3q, 0 differences; Var X by the formula equal,
as exact fractions, to the variance of the window counts over the period at q = 7..23; the running routine
against exact fractions at the primes 5..97, largest relative difference 2.6e-15.

Run: every prime 5 <= q <= 9,999,991.

| q | q d | T / q | Var X / (q d) | Var X / (q d)^2 | rho | N(q)/P |
|---|---|---|---|---|---|---|
| 17 | 4.45 | -0.72 | 0.364 | 0.0817 | 0.00343 | 0.000235 |
| 19 | 4.45 | -0.83 | 0.378 | 0.0849 | 0.00852 | 0.000482 |
| 23 | 4.92 | -0.99 | 0.363 | 0.0738 | 0.00300 | 0.000192 |
| 29 | 5.78 | -1.15 | 0.342 | 0.0592 | 0.00552 | 0.000031 |
| 31 | 5.78 | -1.21 | 0.364 | 0.0630 | 0.00786 | |
| 97 | 11.1 | -1.75 | 0.483 | 0.0433 | 0.00597 | |
| 997 | 51.8 | -3.34 | 0.601 | 0.0116 | 0.00318 | |
| 4,999 | 171.5 | -4.62 | 0.649 | 0.00378 | 0.00276 | |
| 9,973 | 292.9 | -5.21 | 0.665 | 0.00227 | 0.00260 | |
| 99,991 | 1,882.8 | -7.41 | 0.702 | 0.000373 | 0.00253 | |
| 999,983 | 13,082.6 | -9.91 | 0.728 | 0.0000556 | 0.00250 | |
| 9,999,991 | 96,124.1 | -12.75 | 0.745 | 0.00000775 | 0.00249 | |

- T(q) < 0 at every prime 5 <= q <= 9,999,991: the covariances of the openings of one lap sum below zero, so
  Var X < q d (1 - d) and P(X = 0) < 1 / (q d). Var X / (q d) is 0.36 at q = 17 and 0.745 at 9,999,991.
- Var X / (q d)^2 <= rho(q) at every prime 7,993 <= q <= 9,999,991, 0 exceptions, least margin
  (rho - bound)/rho = 0.012. The last prime with the bound above rho is 7,963. Below: the bound is above rho at
  every prime 7 <= q <= 7,963 but one, 7,867 (1,002 primes; rho moves with floor(W / q), so the crossing is not
  monotone: 7,867 holds, the 13 primes 7,873..7,963 do not). The sharper form of the same moment,
  Var X / (Var X + (q d)^2), has the same last prime 7,963.

For every q: a bound on the variance. Write the indicator "row p misses x" as (1 - 2/p) + e_p(x), E e_p = 0.
The openings count is X = sum over the sets T of rows of d_(R-T) E_T, E_T = sum over the lap of
prod over p in T of e_p(x), and the E_T of different T are uncorrelated (a row in one set only has mean 0), so
Var X = sum over T not empty of d_(R-T)^2 E(E_T^2). E(E_T^2) = sum over x, y of prod over p in T of c_p(x - y)
with c_p(delta) = P(p strikes both) - 4/p^2. On Z / m_T (m_T = prod of T) the kernel prod c_p has the Fourier
coefficients prod over p of (2/p)(1 + cos(2 pi j_p a_p / p)) for j_p not 0 and 0 otherwise: all between 0 and
prod (4/p), and 0 at the frequency 0. So E(E_T^2) <= (q mod m_T, or q if q < m_T) prod (4/p) <=
q prod over T of (4/p), and
Var X <= q (prod over the rows of ((1 - 2/p)^2 + 4/p) - d^2) = q (C_q - d^2), C_q = prod (1 + 4/p^2) < 1.4174.
PROVED for every q: N(q) / P <= (C_q - d^2) / (q d^2) < 1.4174 / (q d^2). This bound is at most rho at every
prime 5,244,203 < q <= 9,999,991 (0 exceptions; at 9,999,991: 0.00153 against 0.00249).
For q > 10^7: k = floor(W / q) >= (q - 8)/6 and ln P < 1.01624 q give rho > e^-6.0976 = 0.002248;
d = prod (1 - 1/p)^2 (1 - 1/(p - 1)^2) over the rows, with prod over p <= q of (1 - 1/p) >
e^-gamma (1 - 1/ln^2 q) / ln q, gives d > 2.4972 (1 - 1/ln^2 q)^2 / ln^2 q and q d^2 > 909 at q = 10^7,
increasing after; 1.4174 / 909 = 0.00156 < 0.002248.
Prior art, the two estimates used above 10^7: theta(x) < 1.01624 x and the lower bound for prod (1 - 1/p)
(Rosser and Schoenfeld 1962). The variance of the count of residues prime to P in an interval has this
treatment in the literature (Hausman and Shapiro 1973; Montgomery and Vaughan 1986).

The first lap, N(q) <= rho P, by range.
- q = 7, 11, 13: N(q) = 0 (F <= q). q = 17, 19, 23, 29: MEASURED on the full period (0.000235, 0.000482, 0.000192,
  0.000031 against 0.0034, 0.0085, 0.0030, 0.0055).
- q = 7,867 and every prime 7,993 <= q <= 9,999,991: by the second moment with the exact variance (a finite
  computation in floating point, 0 exceptions).
- every q > 10^7: PROVED from the variance bound and the two estimates.
- Needed below: N(q) <= rho P at the 995 primes 31 <= q <= 7,963 other than 7,867. There the pair law leaves
  P(X = 0) <= 0.063 at q = 31, against rho = 0.0079 there, and meets rho near 7,900. What would give it: the
  lemma ((1 - d)^q <= rho at q = 19 and every prime from 29 on in the table; (1 - d)^31 = 0.0017); or a moment
  above the second from the k-point law.

The pasts the first lap covers. N(a + q) <= N(q) (a struck window of a + q columns starts a struck window of
q columns) and N(a) >= P (1 - a d). With chi(q) = Var X / ((q d)^2 rho(q)): G(q) holds at every a with
a d <= 1 - chi(q). PROVED for the q of the first lap; chi = 0.51 at 19,997 (a <= 19), 0.022 at 999,983
(a <= 74), 0.0031 at 9,999,991 (a <= 103). The pasts not covered are the rare ones: N(a) / P < N(q) / (rho P).

## 6. Step 3: the gap, stated once

G(q) for a >= 1: N(a + q) <= rho N(a). In hazards: the product of 1 - h(L) over the q lengths L = a..a + q - 1
is at most rho.

What is settled. (i) The pasts with a d <= 1 - chi(q) (section 5). (ii) At a length L the rows above 3L + 1
keep their share of the next column (E), and each of them is below its share by exactly its need n_p(L).
From L >= (q - 1)/3 every row of the machine is at most 3L + 1; from L >= q every row has a whole lap of its
own inside the run.

The statement, in three strengths.
- Row by row, RS(q): each row p <= 3L + 1 strikes the next column after a struck run at most at its share
  2/p. FALSE AS STATED (test 3: the machine 5..13, L = 7, row 7 strikes the next column of 32 of the 104 runs,
  against 29.7). MEASURED for the rows longer than the run, p > L: 0 exceptions in 256 cells, q = 7..23.
- Jointly, NC(q): the run and its next column are struck together at most as often as independently,
  N(L + 1) P <= N(L) N(1), every L. This is the lemma, h(L) >= d, m(L) <= 1/d. MEASURED: q = 5..29 (owner's
  run A; here q <= 23 through pi_L as well), the card to the row 31; 0 exceptions. OPEN.
- The weakest forms that still give G. Pointwise: h(L) >= eta(q) = 1 - rho^(1/q) for every L < W(q), that is
  m(L) <= 1 / eta(q), about W / ln P, about q/6: what is left of a gap that has passed L columns is on average
  at most about q/6 columns, against the 1/d, about ln^2 q / 2.5, of the lemma. In rows, BF(kappa): in the chain
  (the rows taken in any fixed order, each row with the earlier ones confined to miss the next column), every
  row strikes the next column at most (1 + kappa) times its share, for one kappa < 3/2. The chain is exact,
  h(L) = prod over the rows of (1 - s_k), so BF(kappa) gives h(L) >= prod (1 - 2(1 + kappa)/p), which falls like
  a power of ln q while eta(q) falls like 6/q: BF(kappa) gives G(q) from some q on. The lemma is the product at
  kappa = 0; G leaves each row room up to 2.5 times its share.

Where the proof stops, exactly. D is the recursion R1 with no shared phase. With a shared phase R1 has two
terms. The row's own term (2/p) d_(R-p) c_R(S)(1 - r_p) has the sign of 1 - r_p, and r_p > 1 occurs (test 3).
The other term is the mean, over the phases of p that miss the next column, of the same quantity for the lower
machine on the run minus the strikes of p; taken one phase at a time it is negative already at the first
level: rows 5, 7, the set {0} and the column 2 (what a top row at a phase that strikes column 1 leaves of the
run [0, 2)) are struck together with probability 13/35 against 16/49 (pair law, R_2 = 56/45). So an induction
on the rows closes only for the mean over the peel, row terms and peel terms together; no statement about one
row or one peeled set at a time is true. By the need identity the whole of a row's part is in the runs where
the row has a column of its own, where its phase is forced up to two choices.

## 7. Results of test 3 (step 4): the next column, row by row

Machines 5..q, q = 7..23, every L with N(L) > 0: 526 cells (row, L). Gates: the share of the pattern "no
striker" equals h(L) at every L; the hand values at the machine 5, 7 (r_5 = 0.625, r_7 = 0.875 at L = 2 and 3).

r_p(L) = (share of the run starts of length L whose next column p strikes) / (2/p), machine 5..23:

| L | N(L) | h/d | 5 | 7 | 11 | 13 | 17 | 19 | 23 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 29,229,970 | 1.160 | 0.819 | 0.891 | 0.940 | 0.951 | 0.964 | 0.968 | 0.974 |
| 2 | 21,978,040 | 1.146 | 0.867 | 0.969 | 0.857 | 0.883 | 0.913 | 0.923 | 0.938 |
| 3 | 16,593,430 | 1.219 | 0.889 | 0.859 | 0.793 | 0.826 | 0.869 | 0.883 | 0.905 |
| 4 | 12,268,970 | 1.443 | 0.672 | 0.714 | 0.900 | 0.942 | 0.821 | 0.839 | 0.867 |
| 5 | 8,483,646 | 1.259 | 0.971 | 0.740 | 0.828 | 0.884 | 0.747 | 0.773 | 0.811 |
| 6 | 6,198,640 | 1.427 | 0.773 | 0.700 | 0.751 | 0.813 | 0.861 | 0.892 | 0.771 |
| 7 | 4,307,098 | 1.183 | 0.815 | **1.007** | 0.851 | 0.757 | 0.840 | 0.877 | 0.723 |
| 8 | 3,217,096 | 1.184 | 0.889 | 0.925 | 0.883 | 0.790 | 0.800 | 0.839 | 0.833 |
| 9 | 2,402,134 | 1.451 | 0.614 | 0.999 | 0.761 | 0.802 | 0.781 | 0.822 | 0.836 |
| 10 | 1,656,460 | 1.418 | 0.890 | 0.755 | 0.697 | 0.783 | 0.798 | 0.842 | 0.781 |
| 11 | 1,154,156 | 1.360 | 0.781 | 0.813 | **1.0001** | 0.677 | 0.800 | 0.707 | 0.759 |
| 12 | 818,378 | 1.379 | 0.776 | 0.747 | 0.957 | 0.679 | 0.834 | 0.714 | 0.770 |
| 13 | 577,092 | 1.277 | 0.910 | 0.786 | 0.856 | 0.962 | 0.682 | 0.713 | 0.708 |
| 14 | 419,518 | 1.456 | 0.576 | **1.082** | 0.733 | 0.911 | 0.647 | 0.691 | 0.726 |
| 15 | 288,900 | 1.409 | 0.836 | 0.789 | 0.926 | 0.827 | 0.716 | 0.713 | 0.752 |
| 16 | 201,824 | 1.389 | 0.773 | **1.089** | 0.882 | 0.703 | 0.577 | 0.675 | 0.754 |
| 17 | 141,884 | 1.831 | 0.646 | 0.618 | 0.710 | 0.860 | 0.820 | 0.633 | 0.752 |
| 18 | 86,328 | 1.258 | 0.965 | 0.957 | 0.867 | 0.855 | 0.896 | 0.505 | 0.675 |
| 19 | 63,098 | 1.689 | 0.533 | 0.929 | 0.860 | 0.837 | 0.772 | 0.691 | 0.628 |
| 20 | 40,308 | 1.733 | 0.834 | 0.789 | 0.672 | 0.633 | 0.908 | 0.705 | 0.538 |
| 21 | 25,370 | 1.893 | 0.671 | **1.253** | 0.525 | 0.702 | 0.915 | 0.654 | 0.599 |
| 22 | 15,100 | 2.464 | 0.525 | 0.527 | 0.882 | 0.560 | 0.558 | 0.668 | 0.433 |
| 23 | 7,144 | 1.543 | 0.955 | **1.111** | **1.075** | 0.803 | 0.691 | 0.964 | 0.914 |
| 24 | 4,786 | 2.304 | 0.425 | 0.590 | 0.827 | 0.573 | 0.567 | 0.522 | **1.201** |
| 25 | 2,428 | 1.837 | 0.838 | 0.737 | 0.852 | 0.610 | 0.725 | 0.904 | **1.179** |
| 26 | 1,474 | 2.043 | 0.667 | 0.933 | **1.246** | **1.005** | 0.675 | 0.703 | 0.570 |
| 27 | 830 | 2.670 | 0.512 | 0.396 | 0.477 | 0.658 | 0.440 | 0.641 | 0.485 |
| 28 | 356 | 1.996 | 0.808 | 0.924 | 0.927 | 0.712 | 0.454 | 0.614 | 0.162 |
| 29 | 204 | 3.346 | 0.221 | 0.309 | 0.485 | 0.574 | 0.417 | 0.326 | 0.169 |
| 30 | 58 | 2.741 | 0.776 | 0.905 | 0.569 | **1.009** | 0.586 | 0.819 | 0 |
| 31 | 24 | 2.728 | 0.521 | 0.438 | 0.458 | 0.812 | 0.354 | 0.792 | 0 |
| 32 | 10 | 2.805 | 1.000 | 0.700 | 0 | 0 | 0 | 0.950 | 0 |
| 33 | 4 | 4.676 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Findings.
- PH0 (a tooth whose phase strikes no column of the run): 0 exceptions, every cell.
- RS is FALSE AS STATED. Exceptions (r_p > 1) by machine: 0, 0, 1, 5, 10, 12 at q = 7..23, 28 of 526 cells. First:
  machine 5..13, L = 7, row 7, r = 1.077 (32 of 104 runs). Every exception has p <= L: at the rows longer than
  the run (256 cells) there is none; at the rows p <= L, 28 of 270.
- Which rows, and by how much. The lap of the row divides the run: r_7(7) = 1.077, 1.028, 1.010, 1.007 at
  q = 13, 17, 19, 23; r_7(14) = 1.182, 1.109, 1.082 at q = 17, 19, 23; r_7(21) = 1.561, 1.253 at q = 19, 23;
  r_11(11) = 1.009, 0.995, 1.0001 at q = 17, 19, 23. Largest with 1,000 runs or more: 1.253 (q = 23, L = 21,
  row 7), 1.246 (L = 26, row 11), 1.201 (L = 24, row 23). Largest of all: 1.9 (q = 19, L = 23, row 19, 40
  runs; rows 7, 11, 5 at 1.75, 1.375, 1.25 there). Most cells are below: at q = 23, 12 cells are above the
  share, 13 are at zero and 206 are between 0.16 and 1.0 of it.
- By tooth. The tooth whose phase also strikes the first column of the run is above its share 1/p, the other
  tooth of the row is below. At the first length where a tooth reaches back into the run (L = a_p or p - a_p;
  it strikes the column 0 and the next column), machine 5..23: 1.09, 1.19, 1.07, 1.12, 1.02, 1.06, 0.97 times
  1/p for the rows 5..23, the other tooth 0.65, 0.75, 0.73, 0.77, 0.70, 0.73, 0.70. When p divides L both teeth
  that strike the next column strike the column 0, and the row can pass its share.
- The need of the rows above 3L + 1 (r = 1 - n exactly), machine 5..23: row 23 has a column of its own in
  2.6, 6.2, 9.5, 13.3, 18.9, 22.9, 27.7 per cent of the runs of length 1..7; row 5 in 18.1 per cent of the
  struck columns (L = 1; by the product, 0.4 * 0.3565 / 0.7861).
- The chain, CH. Rows in increasing order: 2, 1, 3, 8, 14, 13 exceptions at q = 7..23 (41), least factor 0.833
  (q = 19, L = 23, row 5, 40 runs) and 0.853 with 1,000 runs or more (q = 17, L = 7, row 7). At every machine
  the cell (L = 2, row 7) is one: once row 5 is known to miss column 2, row 7 strikes it more than its share
  (machine 5, 7: 2 of 6 runs against 2/7; factors 0.933, 0.963, 0.974, 0.979, 0.983, 0.985). Rows in decreasing
  order (the top row first, the order of R1 and of JL): 0, 0, 1, 4, 8, 7 exceptions (20), least 0.894 (q = 19,
  L = 23, row 19, 40 runs), 0.967 with 1,000 runs or more (q = 19, L = 14, row 7); one of them at a row longer
  than the run (machine 5..13, L = 8, row 11 after row 13: 10 of 52 against 9.45). No exception at a row above
  3L + 1 in either order (the proved part). CH is FALSE AS STATED in both orders.
- Jointly: pi_L >= prod over p <= 3L + 1 of (1 - 2/p) at every L, 0 exceptions; least over L >= 2 at L = 2:
  1.167, 1.132, 1.108, 1.093, 1.081, 1.073 at q = 7..23. In the range where every row is at most 3L + 1 the
  least h/d is 1.167 (q = 7, L = 2, 3), 1.901 (11), 1.348 (13, L = 8), 1.221 (17, L = 8), 1.188 (19, L = 7),
  1.184 (23, L = 8).
- The test case. Machine 5, 7: r = 0.5, 0.7 (L = 1), 0.625, 0.875 (L = 2), 0.625, 0.875 (L = 3), 0, 0 (L = 4). RS
  holds at every length there, and B fails there at (2, 2): a statement against the row's own share does not
  give B.

Scorecard.
- Test 1: every prediction held (0 differences in A, B, E; D: 0 of 688 pairs with no shared phase above the
  product).
- Test 2: (a) T(q) < 0 held at every prime to 10^7. (b) "q_0 between 8,000 and 20,000": FALSE AS STATED by 7
  (q_0 = 7,993); 0 exceptions from 7,993 to 10^7 held. (c) held (one prime below q_0, 7,867, has the bound
  under rho).
- Test 3: PH0 held. "RS has 0 exceptions at L <= 7": FALSE AS STATED (L = 7, row 7, at q = 13, 17, 19, 23).
  "Exceptions of RS at L >= F/2 at q = 17, 19, 23": held. "CH exceptions at the same lengths": FALSE AS STATED
  (the increasing chain has one at L = 2 at every machine). Joint: held. Hand values of the test case: held.

## 8. Where line S stands

PROVED for every q (this session).
- D: the product inequality for two sets of columns with no shared phase; any rows, any strike sets, any phase
  laws. Its consequences D1 (h(1) >= d), PH0, the need identity s_p - 2/p = n_p (lambda_p - 2/p).
- E: h(L) >= d_up(L) pi_L, the rows above 3L + 1 exactly the rows with no shared phase; r_p = 1 - n_p there.
- R1: the recursion of the covariance of a set and a further column through one row.
- The forms of the hazard: h(L) = 1/m(L); the lemma is B at b = 1; N(L) is even.
- The second moment of the first lap: N(q)/P <= Var X / (q d)^2 with the exact variance, and
  Var X <= q (C_q - d^2), C_q < 1.4174. The first lap N(q) <= rho P for every q > 10^7 (with the two estimates
  of the prior-art line). G(q) at every a with a d <= 1 - chi(q).
MEASURED.
- The first lap at q = 17..29 on the full period; at q = 7,867 and every prime 7,993 <= q <= 9,999,991 by the
  exact variance (0 exceptions). T(q) < 0 at every prime to 10^7.
- NC(q) (the lemma) at q = 5..29; RS for the rows longer than the run, 256 cells, 0 exceptions; the joint
  statement on pi_L at q = 7..23.
FALSE AS STATED.
- RS(q), row by row: machine 5..13, L = 7, row 7 (32 of 104 against 29.7).
- CH(q), the chain, increasing order: machine 5, 7, L = 2, row 7 after row 5 (2 of 6 against 2/7); decreasing
  order: machine 5..13, L = 8, row 11 after row 13 (10 of 52 against 9.45).
- "One peeled set at a time": rows 5, 7, the set {0} and the column 2 (13/35 against 16/49).
OPEN.
- The first lap at the 995 primes 31 <= q <= 7,963 other than 7,867.
- G(q) for a >= 1 beyond a d <= 1 - chi(q). The exact step where the build stops: step 3. For a run of length
  L the rows p <= 3L + 1 share a phase with the run; the statement that would close it is NC(q) (jointly), or
  the weaker BF(kappa), kappa < 3/2, or the pointwise h(L) >= eta(q). The proof of D stops at the row's own
  term of R1, (2/p) d_(R-p) c_R(S)(1 - r_p): its sign is the favour of the row, r_p > 1 occurs at rows p <= L,
  and it is carried by the runs in which the row has a column of its own.

## 9. Next test (not run): the rows that are needed

Objects. For the machine 5..q, a run start of length L and a row p: p is needed when a column of the run is
struck by p alone (the other rows leave a hole). n_p(L) = the share of the run starts in which p is needed;
lambda_p(L) = among those, the share whose next column p strikes; and, for a needed row, the place of its own
column counted back from the next column, mod p (0 or +-a_p means p strikes the next column).
Gates: s_p(L) - 2/p = n_p(L)(lambda_p(L) - 2/p) in every cell; n_p(L) = 1 - r_p(L) of section 7 at the rows
above 3L + 1 (row 23 at q = 23: 0.026, 0.062, 0.095, 0.133, 0.189, 0.229, 0.277 at L = 1..7).
Statement LAM(q): at every row and every L with at least 1,000 runs, lambda_p(L) <= 1.6 * (2/p): a row that
has a column of its own in the run strikes the next column at most 1.6 times its share.
Prediction: holds at q = 13..23 (from this session: r <= 1.253 at such cells and r = 1 - n + n lambda p / 2);
n_p(L) >= 0.9 from L = 2p on and n_p(L) = 1 for every row from L = 25 at q = 23 (owner's run L of session 50:
every gap of 26 or more is locked); the own columns of a needed row sit 0 or +-a_p (mod p) back from the next
column more often than 3/p exactly in the cells where r_p > 1, and the excess is at the own columns among the
first three columns of the run.
Refuted by: lambda_p above 1.6 times the share at a cell with 1,000 runs; or r_p > 1 at a cell where the own
columns at the start of the run carry no excess.
Child: the same in the chain (the other rows confined to miss the next column), which is the form BF needs;
then the joint law of the forced phases of the needed rows at the lengths where every row is needed.
